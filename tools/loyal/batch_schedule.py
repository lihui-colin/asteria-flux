"""Derive whole distillation batches and the BF16 teacher shards covering them."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from .compare import digest


def training_starts(train, size, audits, *, first_row=0):
    """Assign contiguous global batches after removing any with prompt overlaps."""
    if size <= 0:
        raise ValueError("Expected a positive global batch size")
    if type(first_row) is not int or first_row < 0 or first_row % size or first_row > len(train):
        raise ValueError("Expected an in-range first row aligned to a global batch")
    excluded = set()
    token_hash = hashlib.sha256(train).hexdigest() if audits else None
    for path in audits:
        audit = json.loads(path.read_text())
        if audit["train_tokens_sha256"] != token_hash:
            raise ValueError(f"Training hash mismatch in {path}")
        locations = audit.get("matching_rows")
        if not isinstance(locations, dict) or set(locations) != set(audit["complete_prompt_matches"]):
            raise ValueError(f"Incomplete training overlap audit: {path}")
        for indices in locations.values():
            if not indices or any(type(i) is not int or i < 0 or i >= len(train) for i in indices):
                raise ValueError(f"Invalid training row in {path}")
            excluded.update(i // size * size for i in indices)
    return [start for start in range(first_row, len(train) - size + 1, size) if start not in excluded]


def _origins(data, rows):
    path = data / "origins.npy"
    origins = np.load(path)
    domains = json.loads((data / "blocks.json").read_text())["train_sequences"]
    if origins.shape != (rows,) or Counter(origins.tolist()) != domains:
        raise ValueError("Inconsistent expanded training origins")
    return origins, digest(path)


def stratified_prefix(data, rows, batch, eligible, steps):
    """Keep 32 initial updates and fill each subsequent window in original batch order."""
    initial = 32
    quota = {"constraints": 6, "tools": 6, "other": 4}
    window = sum(quota.values())
    if type(steps) is not int or not initial < steps <= len(eligible) or (steps - initial) % window:
        raise ValueError("Expected a stratified prefix of 32 initial steps and complete 16-step windows")
    origins, sha = _origins(data, rows)
    remaining = quota.copy()
    selected = eligible[:initial]
    for i, start in enumerate(eligible[initial:], initial):
        group = set(origins[start:start+batch])
        if "smol-constraints" in group:
            kind = "constraints"
        elif group & {"nemo_tool", "tools"}:
            kind = "tools"
        else:
            kind = "other"
        if remaining[kind] == 0:
            continue
        selected.append(start)
        remaining[kind] -= 1
        if len(selected) == steps:
            fields = dict(stratified_steps=steps, stratified_initial=initial, stratified_quota=quota,
                          origins_sha256=sha)
            return selected + eligible[i+1:], fields
        if not any(remaining.values()):
            remaining = quota.copy()
    raise ValueError("Too few eligible batches to fill the stratified prefix")


def general_only_prefix(data, rows, batch, eligible, steps):
    """Skip dedicated tool domains for a prefix, preserving whole teacher batches and their order."""
    origins, sha = _origins(data, rows)
    has_tool = np.isin(origins, ["tools", "nemo_tool"])
    starts, skipped = [], []
    for start in eligible:
        if len(starts) < steps and has_tool[start:start+batch].any():
            skipped.append(start)
        else:
            starts.append(start)
    if not 1 <= steps <= len(starts):
        raise ValueError("Too few eligible batches for the requested general-only prefix")
    return starts, dict(general_only_steps=steps, general_only_skipped=skipped, origins_sha256=sha)


def shard_coverage(starts, rows, *, batch, shard_size, through):
    """Find complete shards for every global training row through the stopping step."""
    if (not all(type(x) is int and x > 0 for x in (rows, batch, shard_size, through))
            or through > len(starts)):
        raise ValueError("Invalid training or teacher schedule size")
    chosen = starts[:through]
    if (any(type(i) is not int or i < 0 or i % batch or i + batch > rows for i in chosen)
            or chosen != sorted(set(chosen))):
        raise ValueError("Unexpected global training positions")
    shards = sorted({i // shard_size * shard_size for start in chosen for i in range(start, start + batch)})
    return dict(through_step=through, batch=batch, shard_size=shard_size, shard_starts=shards,
                starts_sha256=hashlib.sha256(np.asarray(chosen, dtype="<i8")).hexdigest(),
                cached_rows=sum(min(shard_size, rows-i) for i in shards))


def scheduled_coverage(data, tokens, audits, *, batch, shard_size, through, general_only_steps=0,
                       stratified_steps=0):
    """Compute teacher coverage before distillation using its exact overlap and domain filters."""
    files = [audits / f"overlap-{part}.json" for part in ("full", "agent", "when")]
    starts = training_starts(tokens, batch, files)
    if general_only_steps and stratified_steps:
        raise ValueError("Cannot use stratified and general-only batches simultaneously")
    if stratified_steps:
        starts, _ = stratified_prefix(data, len(tokens), batch, starts, stratified_steps)
    elif general_only_steps:
        starts, _ = general_only_prefix(data, len(tokens), batch, starts, general_only_steps)
    return shard_coverage(starts, len(tokens), batch=batch, shard_size=shard_size, through=through)


def add_schedule_args(parser):
    parser.add_argument("--schedule-dir", type=Path, help="Directory containing all three prompt overlap audits")
    parser.add_argument("--through-step", type=int, help="Cache only shards used through this general update")
    parser.add_argument("--global-batch", type=int, default=4, help="Global distillation batch in rows")
    parser.add_argument("--general-only-steps", type=int, default=0)
    parser.add_argument("--stratified-steps", type=int, default=0)


def validate_schedule_args(parser, args, *, incompatible=False):
    enabled = (args.through_step is not None or args.schedule_dir is not None
               or args.general_only_steps != 0 or args.stratified_steps != 0)
    if args.stratified_steps and (args.stratified_steps < 48 or args.stratified_steps % 16 or args.general_only_steps):
        parser.error("Choose a stratified prefix of at least 48 steps in full windows without --general-only-steps")
    if enabled and (incompatible or args.schedule_dir is None or not args.through_step or args.through_step < 1
                    or args.general_only_steps < 0 or args.global_batch < 1 or args.shard_size < 1):
        parser.error("The scheduled teacher needs --schedule-dir and --through-step and a single general run")


def coverage_for_args(args, data, train):
    if args.through_step is None:
        return None
    return scheduled_coverage(data, train, args.schedule_dir, batch=args.global_batch,
                              shard_size=args.shard_size, through=args.through_step,
                              general_only_steps=args.general_only_steps, stratified_steps=args.stratified_steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--shard-size", type=int, default=16)
    add_schedule_args(parser)
    args = parser.parse_args()
    validate_schedule_args(parser, args)
    if args.through_step is None:
        parser.error("Specify --schedule-dir and --through-step")
    tokens = np.load(args.data / "train.npy", mmap_mode="r")
    print(json.dumps(coverage_for_args(args, args.data, tokens), indent=2))


if __name__ == "__main__":
    main()
