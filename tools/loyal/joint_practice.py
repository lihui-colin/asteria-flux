"""Interleave audited assistant examples with general distillation at whole optimizer steps."""
from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer
import torch

from .batch_schedule import training_starts
from .compare import digest
from .format_penalty import format_penalties
from .teacher import source_id


def practice_batches(plan, steps, world, eligible):
    """Each rank processes an equal number of full examples for the same optimizer step."""
    batches, used = {}, set()
    for item in plan:
        step, rows = item["step"], item["rows"]
        if type(step) is not int or not 1 <= step <= steps or step in batches:
            raise ValueError("Repeated or out-of-range practice step")
        if not isinstance(rows, list) or not rows or len(rows) % world:
            raise ValueError("Unequal practice batch across ranks")
        for row in rows:
            if type(row) is not int or row not in eligible or row in used:
                raise ValueError("Excluded, invalid or reused practice row")
            used.add(row)
        batches[step] = rows
    if not 0 < len(batches) < steps:
        raise ValueError("Joint training requires both general and supervised steps")
    return batches


def mask_long_examples(labels, origins, docs, selected, limit):
    """Drop long writing examples without cutting multi-turn tool traces or moving token offsets."""
    if type(limit) is not int or limit <= 0:
        raise ValueError("Expected a positive assistant token limit")
    result = labels.copy()
    covered = np.zeros_like(labels, dtype=bool)
    discarded = Counter()
    for doc in docs:
        row = doc["row"]
        if doc["split"] != "train" or row not in selected:
            continue
        group, start, end = doc["group"], doc["start"], doc["end"]
        if (group != origins[row] or not 0 <= start < end <= labels.shape[1]
                or covered[row, start:end].any()):
            raise ValueError("Unaligned or overlapping document boundaries")
        covered[row, start:end] = True
        if group not in {"tool_plain", "tool_think"} and np.count_nonzero(labels[row, start:end] >= 2) > limit:
            result[row, start:end] = 0
            discarded[group] += 1
    indices = sorted(selected)
    if np.any((labels[indices] >= 2) & ~covered[indices]):
        raise ValueError("Unaccounted assistant targets outside the document manifest")
    if not (result[indices] >= 2).any(axis=1).all():
        raise ValueError("Practice row has no assistant targets after filtering")
    return result, dict(discarded)


def mask_tool_responses(labels, origins, selected, literal):
    """Keep only annotated JSON literals on tool traces, preserving all other row types."""
    if not isinstance(literal, int) or literal < 2:
        raise ValueError("Expected an assistant literal category")
    target = [row for row in sorted(selected) if origins[row] in {"tool_plain", "tool_think"}]
    if not target or not (labels[target] == literal).any(axis=1).all():
        raise ValueError("Expected a labeled literal in each selected tool trace")
    result = labels.copy()
    result[target] = np.where(result[target] == literal, literal, 0)
    return result


def decision_targets(tokens, labels, docs, selected, call_token):
    """Supervise only the first assistant prediction in each audited availability example."""
    if call_token is None or not selected:
        raise ValueError("A tool call token and selected availability rows are required")
    result = np.zeros_like(labels)
    counts = Counter()
    for doc in docs:
        row = doc["row"]
        if doc["split"] != "train" or row not in selected:
            continue
        action = doc["id"].get("action")
        if doc["group"] != "availability" or action not in {"call", "unavailable"}:
            raise ValueError("Expected only labeled tool availability exercises")
        lo, hi = doc["start"], doc["end"]
        offsets = np.flatnonzero(labels[row, lo:hi] >= 2)
        if not offsets.size:
            raise ValueError("Missing assistant decision")
        pos = lo + int(offsets[0])
        if (pos + 1 >= hi or result[row, pos] or labels[row, pos] != (4 if action == "call" else 5)
                or (tokens[row, pos+1] == call_token) != (action == "call")):
            raise ValueError("The first assistant prediction must match the availability label")
        result[row, pos] = labels[row, pos]
        counts[action] += 1
    if len(counts) != 2 or not result[sorted(selected)].any(axis=1).all():
        raise ValueError("Expected decisions in every row and both available and unavailable tools")
    return result, dict(counts)


@dataclass
class Practice:
    batches: dict
    train: np.ndarray
    labels: np.ndarray
    teacher: Path
    config: dict
    penalties: dict = field(default_factory=dict)
    completions: dict = field(default_factory=dict)

    def tokens_through(self, step, general_tokens):
        used = [len(rows) for k, rows in self.batches.items() if k <= step]
        return (step - len(used)) * general_tokens + sum(used) * self.train.shape[1]


def load_practice(path, hf, general_teacher, steps, world, general_starts, general_tokens):
    from .distill import focus_inputs

    spec = json.loads(path.read_text())
    base = (path.parent / spec["directory"]).resolve()
    data, teacher = base / "focus", base / "teacher-focus"
    train = np.load(data / "train.npy", mmap_mode="r")
    key = source_id(hf, train)
    if key != spec["teacher_id"]:
        raise ValueError("Wrong practice training pool")
    audits = [data / f"overlap-{name}.json" for name in ("full", "agent", "when")]
    eligible = set(training_starts(train, 1, audits))
    batches = practice_batches(spec["batches"], steps, world, eligible)
    selected = sorted(row for rows in batches.values() for row in rows)
    origins = np.load(data / "origins.npy")
    tokenizer = Tokenizer.from_file(str(hf / "tokenizer.json"))
    labels, config = focus_inputs(data, train, literal_tokenizer=tokenizer, response_loss=True)
    if not config.get("typed_tools"):
        raise ValueError("Expected the typed assistant curriculum")
    with safe_open(teacher / "head.safetensors", framework="pt") as own, safe_open(
            general_teacher / "head.safetensors", framework="pt") as other:
        if own.metadata()["input_id"] != key or not torch.equal(own.get_tensor("head"), other.get_tensor("head")):
            raise ValueError("The two teacher heads must agree")
    docs = data / "documents.jsonl"
    with docs.open() as stream:
        labels, discarded = mask_long_examples(labels, origins, map(json.loads, stream),
                                                 set(selected), spec["max_writing_tokens"])
    supervision = spec.get("tool_supervision", "responses")
    if supervision == "literals":
        labels = mask_tool_responses(labels, origins, selected, config["categories"].index("literal"))
        config["tool_supervision"] = supervision
    elif supervision == "decision":
        if not config.get("availability_practice"):
            raise ValueError("Decision supervision requires an availability corpus")
        with docs.open() as stream:
            labels, counts = decision_targets(train, labels, map(json.loads, stream), set(selected),
                                               tokenizer.token_to_id("<tool_call>"))
        config.update(tool_supervision=supervision, decisions=counts)
    elif supervision != "responses":
        raise ValueError("Unknown tool supervision selection")
    penalties = {}
    if "format_penalty" in spec:
        penalties, config["format_penalty"] = format_penalties(
            tokenizer, train, labels, origins, selected, spec["format_penalty"])
    completions = {}
    if "completion_loss" in spec:
        from .completion_loss import completion_targets

        with docs.open() as stream:
            completions, config["completion_loss"] = completion_targets(
                train, labels, origins, map(json.loads, stream), selected, tokenizer.token_to_id("<|im_end|>"),
                set(tokenizer.get_added_tokens_decoder()), spec["completion_loss"])
    remaining = [i for step, i in enumerate(general_starts[:steps], 1) if step not in batches]
    practice_tokens = len(selected) * train.shape[1]
    config.update(teacher_id=key, plan_sha256=digest(path), documents_sha256=digest(docs),
                  overlap_sha256=[digest(a) for a in audits], max_writing_tokens=spec["max_writing_tokens"],
                  dropped_documents=discarded, effective_labels_sha256=hashlib.sha256(labels).hexdigest(),
                  supervised_positions=int((labels[selected] >= 2).sum()),
                  literal_positions=int((labels[selected] == config["categories"].index("literal")).sum()),
                  batches={str(step): rows for step, rows in batches.items()},
                  origins=dict(Counter(origins[selected].tolist())),
                  general_tokens=len(remaining) * general_tokens, practice_tokens=practice_tokens,
                  used_general_starts_sha256=hashlib.sha256(np.asarray(remaining, dtype="<i8")).hexdigest())
    return Practice(batches, train, labels, teacher, config, penalties, completions)
