"""Pack intact tool trajectories, solutions and instructions, labeling each next-token target."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from jinja2.sandbox import ImmutableSandboxedEnvironment
import numpy as np
import pyarrow.parquet as pq

from asteria_flux.models.qwen3_5.tokenization_hf import HFTokenizer
from .expand import format_messages, stream_offset
from .metrics import FOCUS_NAMES
from .overlap import normalized


LENGTH = 8192
TRAIN = {"tool_plain": 768, "tool_think": 512, "math": 512, "constraints": 192, "no_tool": 64}
ASSISTANT = re.compile(r"<\|im_start\|>assistant\n<think>\n(.*?)\n</think>\n\n(.*?)<\|im_end\|>", re.S)


def label_targets(text, starts):
    """Map character ranges to positions predicting the next token, without crossing records."""
    labels = np.ones(len(starts), dtype=np.uint8)
    segments = list(ASSISTANT.finditer(text))
    if not segments or len(segments) != text.count("<|im_start|>assistant\n"):
        raise ValueError("Expected complete templated assistant segments")
    for match in segments:
        a, c, d = np.searchsorted(starts, [match.start(1), match.start(2), match.end()])
        if match.group(1):
            labels[a:c] = 2
        labels[c:d] = 3
        if c < d:
            labels[c] = 5
        call = text.find("<tool_call>", match.start(2), match.end(2))
        if call != -1:
            labels[np.searchsorted(starts, call):d] = 4
    labels = np.roll(labels, -1)
    labels[-1] = 0
    return labels


class Bins:
    def __init__(self, count, length, pad):
        self.tokens = np.full((count, length), pad, dtype=np.int32)
        self.labels = np.zeros_like(self.tokens, dtype=np.uint8)
        self.used = np.zeros(count, dtype=np.int32)
        self.docs = []
        self.misses = 0

    def push(self, tokens, labels, identifier):
        if len(tokens) != len(labels) or labels[-1] != 0:
            raise ValueError("Mismatched or unmasked end of record")
        choices = np.flatnonzero(self.used <= self.tokens.shape[1] - len(tokens))
        if not len(choices):
            self.misses += 1
            return False
        self.misses = 0
        i = int(choices[self.used[choices].argmax()])
        start = int(self.used[i])
        end = start + len(tokens)
        self.tokens[i, start:end] = tokens
        self.labels[i, start:end] = labels
        self.used[i] = end
        self.docs.append(dict(id=identifier, row=i, start=start, end=end))
        return True

    def full(self):
        return self.used.min() > 0 and (self.used.sum() >= .97*self.tokens.size or self.misses >= 96)

    def stats(self):
        counts = np.bincount(self.labels.ravel(), minlength=len(FOCUS_NAMES))
        return dict(rows=len(self.used), documents=len(self.docs), tokens=int(self.used.sum()),
                    positions=self.tokens.size, targets=dict(zip(FOCUS_NAMES, counts.tolist(), strict=True)))


def _hash(text):
    return hashlib.sha256(text).hexdigest()


def _portion(key):
    bucket = int(_hash(key)[:8], 16) % 100
    return "dev" if bucket < 4 else "test" if bucket < 12 else "train"


def trajectory_problem(messages, tools):
    """Check declared top-level parameter names, JSON types, enums and observation order."""
    functions = {t["function"]["name"]: t["function"].get("parameters") or {} for t in tools}
    if len(functions) != len(tools):
        return "duplicate_function"
    types = {"string": (str,), "integer": (int,), "number": (int, float), "boolean": (bool,),
             "array": (list,), "object": (dict,)}
    pending = 0
    for m in messages:
        if m["role"] == "tool":
            if not pending or not m["content"].strip():
                return "unexpected_observation"
            pending -= 1
            continue
        if pending:
            return "missing_observation"
        if m["role"] != "assistant":
            continue
        if any(tag in m["content"] for tag in ("<tool_call>", "<tool_response>", "<function=")):
            return "unstructured_call"
        for item in m.get("tool_calls", []):
            action = item["function"]
            if action["name"] not in functions:
                return "unknown_function"
            schema = functions[action["name"]]
            fields, args = schema.get("properties") or {}, action["arguments"]
            if args.keys() - fields.keys():
                return "extra_argument"
            if set(schema.get("required") or []) - args.keys():
                return "missing_argument"
            for k, value in args.items():
                spec = fields[k]
                if type(value) not in types.get(str(spec.get("type")), ()):
                    return "argument_type"
                if spec.get("enum") and value not in spec["enum"]:
                    return "argument_enum"
            pending += 1
    return "missing_observation" if pending else None


def fits_distractor(prompt, tools):
    """Heuristically pair self-contained writing prompts with unrelated schemas."""
    text = prompt.casefold()
    if not re.search(r"\b(write|rewrite|poem|story|translate|summarize|paraphrase|compose)\b", text):
        return False
    if re.search(r"\b(tool|tools|api|function|search|latest|today|current|look up|weather)\b", text):
        return False
    names = " ".join(t["function"]["name"].casefold() for t in tools)
    return not set(re.findall("[a-z]{4,}", names)).intersection(re.findall("[a-z]{4,}", text))


def _documents(table, kind, seed, offset):
    order = np.random.default_rng(seed).permutation(np.arange(offset, len(table)))
    for start in range(0, len(order), 64):
        batch = order[start:start+64]
        for i, row in zip(batch, table.take(batch).to_pylist(), strict=True):
            if kind == "constraints":
                yield f"smol-{i}", row["messages"], None, False
                continue
            try:
                messages, tools, thinking = format_messages(row)
            except (TypeError, ValueError, KeyError):
                continue
            if kind == "tool":
                if (not tools or sum(m["role"] == "tool" for m in messages) < 2
                        or sum(bool(m.get("tool_calls")) for m in messages) < 2):
                    continue
                if int(_hash(row["uuid"].encode())[:8], 16) % 5 < 3:
                    thinking = False
                    for m in messages:
                        m.pop("reasoning_content", None)
            yield row["uuid"], messages, tools, thinking


def practice_mix(standard, general, tok, template, pad, seen, language_source=None, *, composed=False,
                 typed_source=None, routing=False, availability=False, seed=41):
    """Retain complete train rows and add single-turn exercises without changing held-out data."""
    from .format_data import practice_records, select_rows, unused_offset

    keep = dict(tool_plain=16, tool_think=16, math=80, constraints=96, no_tool=16)
    add = dict(no_comma=10, upper=18, lower=8, paragraphs=12, arithmetic=48)
    if language_source is not None:
        keep["constraints"] -= 32
        add["language"] = 32
    if composed:
        if language_source is None:
            raise ValueError("Combined exercises require multilingual practice")
        keep["constraints"] -= 32
        add["composed"] = 32
    decisions = "availability" if availability else "routing" if routing else None
    if decisions:
        if typed_source is None or (routing and availability):
            raise ValueError("Select one decision exercise using the reserved typed training records")
        keep["math"] -= 32
        add[decisions] = 32
    mixed = {name: select_rows(standard[name], n) for name, n in keep.items()}
    details = dict(keep=keep, add=add, offsets={k: unused_offset(general, k) for k in ("chat", "math")},
                   inputs={name: _hash((general / name).read_bytes())
                           for name in ("blocks.json", "ultrachat.parquet", "gsm8k_train.parquet")})
    if typed_source is not None:
        from .typed_data import build_typed

        if not composed:
            raise ValueError("Typed conversations require composed practice")
        buckets, details["typed_tools"] = build_typed(standard, typed_source, seed, tok, template, pad, keep)
        mixed.update(buckets)
    used = set()
    for style, count in add.items():
        if style == decisions:
            from .routing_data import build_routing

            mixed[style], details[style] = build_routing(standard, mixed, typed_source, seed, tok, template,
                                                        pad, count, seen, group=style)
            print(style, mixed[style].stats(), flush=True)
            continue
        bucket = mixed[style] = Bins(count, LENGTH, pad)
        if style == "language":
            from .language_data import language_records

            with language_source.open("rb") as stream:
                details["language_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
            rows = language_records(language_source)
        elif style == "composed":
            from .compose_data import interleave, records

            rows = records(general)
            if composed == "interleaved":
                rows = interleave(rows, used)
                details["composed_order"] = composed
        else:
            rows = practice_records(general, style)
        for uid, pair in rows:
            if bucket.full():
                break
            query_hash = _hash(normalized(pair[0]["content"]))
            if uid in used or query_hash in seen:
                continue
            text = template.render(messages=pair, tools=None, enable_thinking=False,
                                   reasoning_effort="medium", add_generation_prompt=False, **tok.specials)
            if text.count("<|im_start|>") != 2 or text.count("<|im_end|>") != 2:
                continue
            encoded = tok.backend.encode(text, add_special_tokens=False)
            labels = label_targets(text, np.asarray(encoded.offsets)[:, 0])
            example = dict(uid=uid, prompt_sha256=query_hash, partition_sha256=_hash(uid.encode()),
                           toolset_sha256=None, users=1, actions=0, observations=0)
            if bucket.push(encoded.ids+[pad], np.append(labels, np.uint8(0)), example):
                used.add(uid)
                seen.add(query_hash)
        print(style, bucket.stats(), flush=True)
        if bucket.used.sum() < 0.90 * bucket.tokens.size:
            raise ValueError(f"Insufficient data for training group {style}")
    if language_source is not None:
        # Replace only the tail of the original constraint block before applying the same permutation.
        order = list(mixed)
        for replacement in ("language", "composed"):
            if replacement in order:
                order.remove(replacement)
                order.insert(order.index("constraints")+1, replacement)
        if decisions:
            order.remove(decisions)
            order.insert(order.index("math")+1, decisions)
        mixed = {name: mixed[name] for name in order}
    return mixed, details


def pack(root, dest, tok, template, seed, *, format_practice=None, language_practice=False,
         composed_practice=False, typed_tools=False, routing_practice=False, availability_practice=False):
    info = dict(seed=seed, length=LENGTH, sources={}, splits={})
    pad = tok.backend.token_to_id("<|endoftext|>")
    bins = {split: {k: Bins(n if split == "train" else 4 if split == "dev" else 16, LENGTH, pad)
                    for k, n in TRAIN.items()} for split in ("train", "dev", "test")}
    distractors = {split: [] for split in bins}
    seen = set()
    previous = [json.loads((root / name / "blocks.json").read_text()) for name in ("data", "extended", "continuation")]
    for kind in ("tool", "math", "constraints"):
        if kind == "constraints":
            src = root / "data/smol-constraints.parquet"
            offset = stream_offset(previous, "smol-constraints")
        else:
            src, = (root / "agent-inputs").glob(f"{kind}-00001-of-*.parquet")
            offset = 0
        table = pq.read_table(src).combine_chunks()
        stats = Counter()
        groups = ("tool_plain", "tool_think") if kind == "tool" else (kind,)
        if kind == "constraints":
            groups = ("constraints", "no_tool")
        for uid, messages, tools, thinking in _documents(table, kind, seed, offset):
            if all(b[g].full() for b in bins.values() for g in groups):
                break
            group = ("tool_think" if thinking else "tool_plain") if kind == "tool" else kind
            if (not messages or messages[-1]["role"] != "assistant" or not messages[-1]["content"].strip()
                    or any(m["role"] not in ("system", "assistant", "user", "tool") for m in messages)):
                stats["structure"] += 1
                continue
            query = normalized("\n".join(m["content"] for m in messages if m["role"] == "user"))
            if len(query) < 12 or _hash(query) in seen:
                stats["duplicate_or_short"] += 1
                continue
            key, tool_key = query, None
            if kind == "tool":
                reason = trajectory_problem(messages, tools)
                if reason:
                    stats[reason] += 1
                    continue
                names = [t["function"]["name"] for t in tools]
                key = normalized("\n".join(sorted(names)))
                tool_key = _hash(key)
            split = _portion(key)
            if kind == "constraints" and not bins[split]["no_tool"].full() and distractors[split]:
                choices = distractors[split]
                alternate, offered = choices[int(_hash(query)[8:16], 16) % len(choices)]
                if fits_distractor(query.decode(), offered):
                    group, tools, tool_key = "no_tool", offered, alternate
            bucket = bins[split][group]
            if bucket.full():
                continue
            text = template.render(messages=messages, tools=tools, enable_thinking=thinking,
                                   reasoning_effort="medium", add_generation_prompt=False, **tok.specials)
            if text.count("<|im_start|>assistant\n") != sum(m["role"] == "assistant" for m in messages):
                stats["embedded_marker"] += 1
                continue
            encoded = tok.backend.encode(text, add_special_tokens=False)
            if len(encoded.ids) + 1 > LENGTH:
                stats["too_long"] += 1
                continue
            labels = label_targets(text, np.asarray(encoded.offsets)[:, 0])
            example = dict(uid=uid, prompt_sha256=_hash(query), partition_sha256=_hash(key),
                           toolset_sha256=tool_key,
                           users=sum(m["role"] == "user" for m in messages),
                           actions=sum(len(m.get("tool_calls", [])) for m in messages),
                           observations=sum(m["role"] == "tool" for m in messages))
            if bucket.push(encoded.ids+[pad], np.append(labels, np.uint8(0)), example):
                seen.add(_hash(query))
                if kind == "tool" and len(tools) <= 6:
                    distractors[split].append((tool_key, tools))
                stats["packed"] += 1
            else:
                stats["no_space"] += 1
        info["sources"][kind] = dict(path=str(src.relative_to(root)), records=len(table), offset=offset, stats=stats)
        print(kind, stats, flush=True)
        del table
    if format_practice is not None:
        bins["train"], info["format_practice"] = practice_mix(
            bins["train"], format_practice, tok, template, pad, seen,
            root / "data/aya-train.parquet" if language_practice else None, composed=composed_practice,
            typed_source=root / info["sources"]["tool"]["path"] if typed_tools else None,
            routing=routing_practice, availability=availability_practice, seed=seed)
    docs = []
    for split, blocks in bins.items():
        info["splits"][split] = {g: b.stats() for g, b in blocks.items()}
        if any(not b.used.min() for b in blocks.values()):
            raise ValueError(f"Not enough complete examples for {split}: {info['splits'][split]}")
        if split == "train":
            origins = [g for g, b in blocks.items() for _ in b.used]
            order = np.random.default_rng(seed).permutation(len(origins))
            inverse = np.argsort(order)
            ids = np.concatenate([b.tokens for b in blocks.values()])[order]
            labels = np.concatenate([b.labels for b in blocks.values()])[order]
            np.save(dest / "train.npy", ids)
            np.save(dest / "labels.npy", labels)
            np.save(dest / "origins.npy", np.asarray(origins)[order])
            info.update(tokens=ids.size, train_tokens_sha256=_hash(ids), labels_sha256=_hash(labels))
        else:
            np.savez(dest / f"{split}.npz", **{k: b.tokens for k, b in blocks.items()})
            np.savez(dest / f"{split}-labels.npz", **{k: b.labels for k, b in blocks.items()})
            info[f"{split}_labels_sha256"] = {k: _hash(b.labels) for k, b in blocks.items()}
        offset = 0
        for group, block in blocks.items():
            for record in block.docs:
                row = int(inverse[offset+record["row"]]) if split == "train" else record["row"]
                docs.append(dict(split=split, group=group, **{**record, "row": row}))
            offset += len(block.used)
    (dest / "documents.jsonl").write_text("".join(json.dumps(d)+"\n" for d in docs))
    (dest / "blocks.json").write_text(json.dumps(info, indent=2)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "hf", "output"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--format-practice", type=Path, help="General training directory for format and math practice")
    p.add_argument("--language-practice", action="store_true",
                   help="Replace 32 rows of format practice with multilingual documents")
    p.add_argument("--composed-practice", nargs="?", const="interleaved", choices=("source", "interleaved"),
                   help="Replace 32 constraint rows with combined exercises. The pilot used source order")
    p.add_argument("--typed-tools", action="store_true",
                   help="Replace the two training tool groups with verified boolean trajectories")
    decisions = p.add_mutually_exclusive_group()
    decisions.add_argument("--routing-practice", action="store_true",
                           help="Use 32 math rows for choosing a valid call or requesting a missing field")
    decisions.add_argument("--availability-practice", action="store_true",
                           help="Use 32 math rows for checking if a named command is available")
    args = p.parse_args()
    if (args.routing_practice or args.availability_practice) and not args.typed_tools:
        p.error("Decision exercises require --typed-tools")
    if args.typed_tools and not args.composed_practice:
        p.error("--typed-tools requires --composed-practice")
    if args.composed_practice and not args.language_practice:
        p.error("--composed-practice requires --language-practice")
    if args.language_practice and args.format_practice is None:
        p.error("--language-practice requires --format-practice")
    args.output.mkdir(exist_ok=True, parents=True)
    tok = HFTokenizer(args.hf)
    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            autoescape=False).from_string(tok.chat_template)
    pack(args.root, args.output, tok, template, args.seed, format_practice=args.format_practice,
         language_practice=args.language_practice, composed_practice=args.composed_practice,
         typed_tools=args.typed_tools, routing_practice=args.routing_practice,
         availability_practice=args.availability_practice)


if __name__ == "__main__":
    main()
