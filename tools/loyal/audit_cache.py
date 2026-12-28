"""Check every cached training ID and compare the shared teacher tensors across runs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch

from .batch_schedule import add_schedule_args, coverage_for_args, validate_schedule_args
from .compare import digest
from .metrics import validate_split
from .teacher import bf16_digests, source_id


def audit_shards(cache, train, key, shard_size, width, *, starts=None):
    files = sorted(cache.glob("[0-9]*.safetensors"))
    if starts is None:
        starts = range(0, len(train), shard_size)
    if files != [cache / f"{i:06d}.safetensors" for i in starts]:
        raise ValueError(f"Incomplete or unexpected training shards in {cache}")
    for start, path in zip(starts, files, strict=True):
        ids = train[start:start+shard_size]
        with safe_open(path, framework="pt") as f:
            hidden = f.get_slice("hidden")
            if (f.metadata()["input_id"] != key or not np.array_equal(f.get_tensor("ids").numpy(), ids)
                    or hidden.get_shape() != [*ids.shape, width] or hidden.get_dtype() != "BF16"):
                raise ValueError(f"Unexpected training inputs or hidden states in {path}")
    return len(files), sum(p.stat().st_size for p in files)


def head_digest(file, name, key=None):
    with safe_open(file, framework="pt") as f:
        head = f.get_tensor(name)
        if head.dtype != torch.bfloat16 or (key and f.metadata()["input_id"] != key):
            raise ValueError(f"Wrong teacher head in {file}")
        return hashlib.sha256(head.view(torch.uint8).numpy()).hexdigest(), head.shape[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--hf", required=True, type=Path)
    scope = p.add_mutually_exclusive_group()
    scope.add_argument("--stages", type=int, choices=(1, 2, 3, 4), default=3)
    scope.add_argument("--focus-only", action="store_true", help="Check a standalone tool-trajectory teacher")
    p.add_argument("--shard-size", type=int, default=16)
    add_schedule_args(p)
    args = p.parse_args()
    validate_schedule_args(p, args, incompatible=args.focus_only or args.stages != 1)
    index = json.loads((args.hf / "model.safetensors.index.json").read_text())["weight_map"]
    original = head_digest(args.hf / index["lm_head.weight"], "lm_head.weight")
    reports = {}
    stages = [("data", "teacher"), ("extended", "teacher-extended"), ("continuation", "teacher-continuation"),
              ("focus", "teacher-focus")]
    chosen = stages[-1:] if args.focus_only else stages[:args.stages]
    for inputs, name in chosen:
        data, cache = args.root / inputs, args.root / name
        ids = np.load(data / "train.npy", mmap_mode="r")
        key = source_id(args.hf, ids)
        token_hash = hashlib.sha256(ids).hexdigest()
        if token_hash != json.loads((data / "blocks.json").read_text())["train_tokens_sha256"]:
            raise ValueError(f"Changed inputs in {inputs}")
        if head_digest(cache / "head.safetensors", "head", key) != original:
            raise ValueError(f"Teacher head differs from base in {cache}")
        shared = dict(head_data_sha256=original[0])
        for split in ("dev", "test"):
            shared[split] = dict(input_id=validate_split(args.hf, data, cache, split),
                                 sha256=digest(cache / f"{split}.safetensors"))
        if reports and inputs != "focus" and shared != reports["teacher"]["shared"]:
            raise ValueError(f"Different evaluation caches in {cache}")
        plan = coverage_for_args(args, data, ids)
        count, size = audit_shards(cache, ids, key, args.shard_size, original[1],
                                   starts=plan["shard_starts"] if plan else None)
        reports[name] = dict(teacher_id=key, train_tokens=ids.size, shards=count, shard_bytes=size,
                             hidden=f"bf16[{args.shard_size},{ids.shape[1]},{original[1]}]", shared=shared,
                             train_tokens_sha256=token_hash, all_ids_match=True)
        if plan:
            reports[name].update(coverage=plan, cached_train_tokens=plan["cached_rows"] * ids.shape[1])
        if args.focus_only:
            reports[name].update(shard_size=args.shard_size, bf16_sha256=bf16_digests(args.hf),
                                 shard_sha256={p.name: digest(p) for p in sorted(cache.glob("[0-9]*.safetensors"))})
        print(f"{name} matched {count} shards, HF output weights and evaluation files", flush=True)
    report = "focus-cache-check.json" if args.focus_only else "cache-check.json"
    (args.root / report).write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
