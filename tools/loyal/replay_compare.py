"""Compare two general distillations through a common update, including regenerated teacher files."""
import argparse
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch

from .compare import digest
from .evidence import audited_schedule, check_training_mode, training_prefix
from .prepare_data import jsonl
from .resume_audit import compare_training
from .summarize import read, save


def file_match(original, replay):
    if original.samefile(replay):
        raise ValueError(f"Expected independent files for {replay.name}")
    a, b = digest(original), digest(replay)
    return dict(original_sha256=a, replay_sha256=b, bytes=replay.stat().st_size, same_bytes=a == b)


def compare_master(original, replay, metadata):
    """Ignore serialization order and compare every FP32 scale with matching metadata."""
    with safe_open(original, framework="pt") as a, safe_open(replay, framework="pt") as b:
        if (original.samefile(replay) or a.metadata() != metadata or b.metadata() != metadata
                or not a.keys() or a.keys() != b.keys()):
            raise ValueError("Expected independent snapshots with matching metadata and projection names")
        elements, changed, maximum = 0, 0, 0.
        for name in a.keys():
            x, y = a.get_tensor(name), b.get_tensor(name)
            if x.shape != y.shape or x.dtype != torch.float32 or y.dtype != torch.float32 or not x.numel():
                raise ValueError(f"Incompatible scale matrices for {name}")
            diff = (x-y).abs()
            if not diff.isfinite().all():
                raise ValueError(f"Nonfinite difference for {name}")
            elements += diff.numel()
            changed += int(torch.count_nonzero(diff))
            maximum = max(maximum, float(diff.max()))
        return dict(tensors=len(a.keys()), elements=elements, changed=changed, max_abs=maximum)


def audit_run(work, variant, step, *, deterministic=False, stratified_steps=0, general_only_steps=0):
    root = work / "cache"
    teacher = read(root / "cache-check.json")["teacher"]
    mode = "det" if deterministic else "standard"
    prefix = training_prefix(variant, mode, general_only_steps, stratified_steps)
    folder = work / (prefix + "-qad")
    train = read(folder / "run.json")
    check_training_mode(train, mode)
    if (train.get("general_only_steps", 0) != general_only_steps
            or train.get("stratified_steps", 0) != stratified_steps):
        raise ValueError("Wrong domain selection for this training run")
    tokens = np.load(root / "data/train.npy", mmap_mode="r")
    starts = audited_schedule(tokens, teacher, work, train, step, list(jsonl(folder / "train.jsonl")),
                              data=root / "data")
    if train.get("focused") or train.get("init_sha256") is not None:
        raise ValueError("Expected a fresh general training run")
    tag = f"{prefix}-q{step}"
    frozen = read(work / (tag + ".json"))
    if (frozen["source_sha256"] != train["source_sha256"] or int(frozen["step"]) != step
            or frozen["run_id"] != train["run_id"]
            or digest(folder / f"step-{step:05d}.safetensors") != frozen["weights_sha256"]):
        raise ValueError("Wrong source or scale snapshot for the exported model")
    return train, starts, folder, frozen


def compare_runs(original, replay, variant, step, *, deterministic=False, stratified_steps=0, general_only_steps=0):
    selection = dict(deterministic=deterministic, stratified_steps=stratified_steps,
                     general_only_steps=general_only_steps)
    a, rows, left, first = audit_run(original, variant, step, **selection)
    b, used, right, second = audit_run(replay, variant, step, **selection)
    if rows != used or a["run_id"] != b["run_id"]:
        raise ValueError("Training configuration or batch schedule differs")
    history = compare_training(left / "train.jsonl", right / "train.jsonl", 0, through=step)
    prefix = training_prefix(variant, "det" if deterministic else "standard", general_only_steps, stratified_steps)
    tag = f"{prefix}-q{step}"
    top = variant.split("-")[0] + "-top"
    models = {key: file_match(original / (key + ".gguf"), replay / (key + ".gguf"))
              for key in (top, variant, tag)}
    for key, work, run, frozen in (("original_sha256", original, a, first), ("replay_sha256", replay, b, second)):
        if (models[top][key] != read(work / (top + ".json"))["sha256"]
                or models[variant][key] != run["source_sha256"] or models[tag][key] != frozen["output_sha256"]):
            raise ValueError("Model bytes differ from the recorded hashes")
    shard_size = a["args"]["shard_size"]
    if b["args"]["shard_size"] != shard_size:
        raise ValueError("Different training shard sizes")
    shards = sorted({i // shard_size * shard_size for start in rows for i in range(start, start+a["batch"])})
    files = ["dev", "test", "head", *(f"{s:06d}" for s in shards)]
    cache = {key: file_match(original / "cache/teacher" / (key + ".safetensors"),
                             replay / "cache/teacher" / (key + ".safetensors")) for key in files}
    checks = {}
    for file in sorted(left.glob("dev-*.json")):
        n = int(file.stem.split("-")[-1])
        if n > step or not (right / file.name).exists():
            continue
        snap = f"step-{n:05d}.safetensors"
        meta = dict(run_id=a["run_id"], source_sha256=a["source_sha256"], step=str(n))
        checks[str(n)] = dict(dev_identical=read(file) == read(right / file.name),
                              **compare_master(left / snap, right / snap, meta))
    if str(step) not in checks:
        raise ValueError("Missing validation or checkpoint at requested step")
    identical = (not history["first_change"] and all(v["same_bytes"] for v in (*models.values(), *cache.values()))
                 and all(v["dev_identical"] and v["changed"] == 0 for v in checks.values()))
    return dict(candidate=tag, run_id=a["run_id"], teacher_id=a["teacher_id"], steps=step, history=history,
                teacher_files=cache, checkpoints=checks, models=models, identical=identical)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "replay", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--variant", default="h1024-balanced-expanded")
    parser.add_argument("--deterministic", action="store_true", help="Compare two deterministic training runs")
    parser.add_argument("--stratified-steps", type=int, default=0)
    parser.add_argument("--general-only-steps", type=int, default=0)
    args = parser.parse_args()
    report = compare_runs(args.original, args.replay, args.variant, args.step, deterministic=args.deterministic,
                          stratified_steps=args.stratified_steps, general_only_steps=args.general_only_steps)
    save(args.output, report)
    print(report["candidate"], len(report["teacher_files"]), report["history"]["max_abs"],
          report["checkpoints"], report["identical"])
    if not report["identical"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
