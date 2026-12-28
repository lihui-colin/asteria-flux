"""Validate packed records, next-token labels and split isolation before teacher inference."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from . import actions
from .metrics import FOCUS_NAMES
from .text_overlap import load_masks


def partitions(rows):
    report = {}
    for field in ("uid", "prompt_sha256", "partition_sha256", "toolset_sha256"):
        seen = defaultdict(set)
        for doc in rows:
            value = doc["id"][field]
            if value is None:
                continue
            split = doc["split"]
            if any(value in values for other, values in seen.items() if other != split):
                raise ValueError(f"Shared {field} across splits")
            if field in ("uid", "prompt_sha256") and value in seen[split]:
                raise ValueError(f"Repeated {field} in {split}")
            seen[split].add(value)
        for split, values in seen.items():
            report.setdefault(split, {})[field] = len(values)
    return report


def counts(labels):
    nums = np.bincount(labels.ravel(), minlength=len(FOCUS_NAMES))
    return dict(zip(FOCUS_NAMES, nums.tolist(), strict=True))


def check_rows(ids, labels, rows, special, mask=None):
    pad, begin, end_call, response, end_response = special
    if (ids.shape != labels.shape or ids.ndim != 2 or labels.dtype != np.uint8
            or (labels >= len(FOCUS_NAMES)).any()):
        raise ValueError("Unexpected focus labels")
    cursor = np.zeros(len(ids), dtype=np.int32)
    for doc in sorted(rows, key=lambda r: (r["row"], r["start"])):
        i, a, b = doc["row"], doc["start"], doc["end"]
        if not (0 <= i < len(ids) and cursor[i] == a and a+2 < b <= ids.shape[1]):
            raise ValueError("Overlapping or missing document")
        cursor[i] = b
        example, targets = ids[i, a:b], labels[i, a:b]
        if example[-1] != pad or targets[-2:].any() or not targets[:-2].all():
            raise ValueError("Unexpected document boundary or padding label")
        actions = example[1:][targets[:-1] == 4]
        for marker in (begin, end_call):
            if np.count_nonzero(actions == marker) != doc["id"]["actions"]:
                raise ValueError(f"Unmatched action in {i} at {a}")
        for marker in (response, end_response):
            if np.count_nonzero(example == marker) != doc["id"]["observations"]:
                raise ValueError(f"Unmatched observation in {i} at {a}")
    padding = np.arange(ids.shape[1])[None, :] >= cursor[:, None]
    if not cursor.all() or labels[padding].any() or (ids[padding] != pad).any():
        raise ValueError("Empty row or unmasked padding")
    report = dict(rows=len(ids), documents=len(rows), tokens=int(cursor.sum()), targets=counts(labels),
                  multi_user=sum(r["id"]["users"] > 1 for r in rows),
                  actions=sum(r["id"]["actions"] for r in rows),
                  observations=sum(r["id"]["observations"] for r in rows),
                  toolsets=len({r["id"]["toolset_sha256"] for r in rows if r["id"].get("toolset_sha256")}))
    if mask is not None:
        report["repeated"] = counts(labels[:, :-1][mask[:, 1:]])
    return report


def digest(values):
    return hashlib.sha256(np.ascontiguousarray(values)).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--hf", type=Path, required=True)
    p.add_argument("--general-training", type=Path, nargs="+", help="General training pools preceding tool recovery")
    args = p.parse_args()
    data = args.root / "focus"
    tokenizer = Tokenizer.from_file(str(args.hf / "tokenizer.json"))
    special = tuple(tokenizer.token_to_id(name) for name in (
        "<|endoftext|>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"))
    docs = [json.loads(line) for line in (data / "documents.jsonl").read_text().splitlines()]
    info = json.loads((data / "blocks.json").read_text())
    result = dict(unique=partitions(docs), splits={}, fields={})
    general = args.general_training or [args.root / stage / "train.npy" for stage in ("data", "extended", "continuation")]
    training = [*general, data / "train.npy"]
    train, labels, groups = (np.load(data / (name+".npy")) for name in ("train", "labels", "origins"))
    if digest(train) != info["train_tokens_sha256"] or digest(labels) != info["labels_sha256"]:
        raise ValueError("Changed training data or labels")
    seen = 0
    for split, blocks in info["splits"].items():
        split_report = result["splits"][split] = {}
        if split != "train":
            masks = load_masks(data / "text-overlap.json", data, split, training)
            with np.load(data / f"{split}.npz") as inputs, np.load(data / f"{split}-labels.npz") as targets:
                held_ids, held_labels = dict(inputs), dict(targets)
        for group, expected in blocks.items():
            records = [d for d in docs if d["split"] == split and d["group"] == group]
            seen += len(records)
            if split == "train":
                ix = np.flatnonzero(groups == group)
                index = {int(i): j for j, i in enumerate(ix)}
                records = [dict(d, row=index[d["row"]]) for d in records]
                row = check_rows(train[ix], labels[ix], records, special)
            else:
                if digest(held_labels[group]) != info[f"{split}_labels_sha256"][group]:
                    raise ValueError(f"Changed labels in {split}/{group}")
                row = check_rows(held_ids[group], held_labels[group], records, special, masks[group])
                if group in ("tool_plain", "tool_think", "no_tool"):
                    totals = result["fields"].setdefault(split, {})
                    for x, y in zip(held_ids[group], held_labels[group], strict=True):
                        for name, a, b in actions.spans(x, y, tokenizer, group):
                            stats = totals.setdefault(name, dict(count=0, tokens=0))
                            stats["count"] += 1
                            stats["tokens"] += int(b-a)
            if any(row[k] != expected[k] for k in ("rows", "documents", "tokens", "targets")):
                raise ValueError(f"Unexpected row count or targets in {split}/{group}")
            split_report[group] = row
        print(split, sum(v["documents"] for v in split_report.values()), "examples,",
              sum(v["actions"] for v in split_report.values()), "actions", flush=True)
    if seen != len(docs) or sum(v["rows"] for v in result["splits"]["train"].values()) != len(train):
        raise ValueError("Unaccounted documents or training rows")
    if "format_practice" in info:
        from .format_data import audit_practice

        report = audit_practice(general[0].parent, info["format_practice"], docs, train, tokenizer)
        if "language_sha256" in info["format_practice"]:
            from .language_data import audit_languages

            report["languages"] = audit_languages(args.root / "data/aya-train.parquet",
                                                   info["format_practice"]["language_sha256"],
                                                   docs, train, tokenizer)
        if "typed_tools" in info["format_practice"]:
            from jinja2.sandbox import ImmutableSandboxedEnvironment
            from asteria_flux.models.qwen3_5.tokenization_hf import HFTokenizer
            from .typed_data import audit_typed

            tok = HFTokenizer(args.hf)
            template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                    autoescape=False).from_string(tok.chat_template)
            report["typed_tools"] = audit_typed(args.root / info["sources"]["tool"]["path"],
                                                info["format_practice"]["typed_tools"]["source_sha256"],
                                                docs, train, labels, info["seed"], tok, template, special[0])
            for group in ("routing", "availability"):
                if group not in info["format_practice"]:
                    continue
                from .routing_data import audit_routing

                report[group] = audit_routing(args.root / info["sources"]["tool"]["path"],
                                              info["format_practice"][group]["source_sha256"],
                                              docs, train, labels, info["seed"], tok, template, special[0], group=group)
        result["format_practice"] = report
        print("Checked decoded training exercises", report, flush=True)
    (data / "audit.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
