"""Recheck overlap-masked teacher metrics and matched WikiText window scores."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from .compare import digest
from .evidence import positions
from .summarize import copy_result, paired_ppl, perplexity_record, read, save
from .text_overlap import packed_coverage


def matched_ppl(root, tag, sha, split, domain):
    tokens = read(root / f"{tag}-tokens.json")
    stat = perplexity_record(root / f"{tag}-{split}-full-ppl.log")
    if tokens["model_sha256"] != sha or stat.get("model_sha256") != sha:
        raise ValueError(f"Different model in {tag} perplexity")
    sequences = tokens[split]
    if (sequences["complete_tokens_sha256"] != domain["tokens_sha256"]
            or not stat["chunks"] == sequences["complete_windows"] == domain["rows"]
            or stat["context"] != sequences["context"] or stat["scored"] != domain["scored"]
            or stat["chunks"] * stat["context"] != domain["tokens"]):
        raise ValueError(f"Different {split} windows for {tag}")
    return stat


def masked_metrics(folder, split, hashes, shared, overlap, masks):
    metrics, reference = {}, None
    for tag, sha in hashes.items():
        item = read(folder / f"{tag}-{split}.json")
        if (item["split"] != split or item["model_sha256"] != sha or item["overlap_sha256"] != overlap
                or item["input_id"] != shared[split]["input_id"]):
            raise ValueError(f"Different model, split or overlap mask for {tag}")
        counts = {key: row["scored"] for key, row in item["unmatched"]["domains"].items()}
        expected = {key.removeprefix(split + "_"): int((~mask[:, 1:]).sum())
                    for key, mask in masks.items() if key.startswith(split + "_")}
        if counts != expected or sum(counts.values()) != item["unmatched"]["overall"]["scored"]:
            raise ValueError(f"Inconsistent masked position counts for {tag}")
        responses = item["unmatched_responses"]
        paired = positions(item), {k: row["scored"] for k, row in responses["domains"].items()}
        if reference is not None and reference != paired:
            raise ValueError("Different held-out positions or assistant targets")
        reference = paired
        metrics[tag] = dict(unmatched=item["unmatched"]["overall"], responses=responses["overall"],
                            tools=item["unmatched"]["domains"]["tools"],
                            tools_before_mask=item["responses"]["domains"]["tools"],
                            tool_responses=responses["domains"]["tools"])
    return metrics


def check_schedules(info, lineage, hashes):
    schedules = [info[k] for k in ("schedule", "tool_schedule") if k in info]
    stages = [lineage[k] for k in ("inputs", "tool_stage") if k in lineage]
    if ("schedule" not in info or "inputs" not in lineage
            or not len(schedules) == len(stages) == len(hashes) == len(info["train_tokens_sha256"])):
        raise ValueError("Unexpected training stages in text overlap scan")
    for schedule, stage, pool in zip(schedules, stages, hashes, strict=True):
        starts = np.asarray(schedule["starts"], dtype="<i8")
        if (schedule["pool_sha256"] != pool or len(starts) != schedule["steps"]
                or hashlib.sha256(starts).hexdigest() != stage["training_starts_sha256"]
                or any(schedule[k] != stage[k] for k in ("training_starts_sha256", "trained_tokens"))):
            raise ValueError("Unexpected training rows in text overlap scan")


def compare(results):
    folder = results / "heldout"
    lineage = read(results / "lineage.json")
    recovery = read(results / "recovery/recovery.json")
    before, after, hashes = recovery["before"], recovery["after"], recovery["hashes"]
    if (lineage["candidate"] != after or lineage["model_sha256"] != hashes[after]
            or hashes[before] != lineage["calibrated_sha256"] or hashes["bf16"] != lineage["float_sha256"]):
        raise ValueError("Different checkpoints in tool and held-out comparisons")
    overlap = folder / "text-overlap.json"
    info, cache = read(overlap), read(results / "cache-check.json")["teacher"]
    if info["width"] != 64:
        raise ValueError("Unexpected text overlap width")
    pools = [cache["train_tokens_sha256"]]
    if "tool_stage" in lineage:
        tool = read(results / "specialization/focus-cache-check.json")["teacher-focus"]
        pools.append(tool["train_tokens_sha256"])
    check_schedules(info, lineage, pools)
    with np.load(overlap.with_suffix(".npz")) as archive:
        masks = dict(archive)
    if masks.keys() != info["domains"].keys() or any(
            mask.dtype != bool or hashlib.sha256(mask).hexdigest() != info["domains"][key]["mask_sha256"]
            for key, mask in masks.items()):
        raise ValueError("Changed overlap masks")
    models = {tag: hashes[tag] for tag in (before, after)}
    dense = {s: masked_metrics(folder, s, models, cache["shared"], digest(overlap), masks) for s in ("dev", "test")}
    packed = {}
    for split in ("valid", "test"):
        key = f"full_{split}_wiki"
        mask, domain = masks[key], info["domains"][key]
        if any(domain[k] != v for k, v in packed_coverage(mask).items()) or mask.shape != (domain["rows"], 2048):
            raise ValueError("Mismatched packed coverage")
        skip = np.flatnonzero(mask.any(axis=1)).tolist()
        stats = {tag: matched_ppl(results if tag == after else folder, tag, sha, split, domain)
                 for tag, sha in hashes.items()}
        ratios = {tag: paired_ppl(stats[after], ref, skip) for tag, ref in stats.items() if tag != after}
        packed[split] = dict(excluded_windows=skip, candidate_over_reference=ratios,
                             all_windows={tag: {k: v for k, v in stat.items() if k != "cumulative"}
                                          for tag, stat in stats.items()})
    return dict(candidate=after, before=before, hashes=hashes, dense=dense, packed=packed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--archive", type=Path, default=Path("experiments/loyal_6gb/results"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--root", type=Path, help="Collect the pre-distillation and archived PPL records")
    mode.add_argument("--verify", action="store_true", help="Recompute exclusively from collected files")
    args = parser.parse_args()
    folder = args.results / "heldout"
    output = folder / "comparison.json"
    if args.root:
        before = read(args.results / "recovery/recovery.json")["before"]
        for tag in (before, "bf16", "loyal"):
            for name in ("tokens.json", "valid-full-ppl.log", "test-full-ppl.log"):
                copy_result(args.root if tag == before else args.archive, folder, f"{tag}-{name}")
    comparison = compare(args.results)
    if args.verify:
        if comparison != read(output):
            raise ValueError("Inconsistent held-out statistics")
    else:
        save(output, comparison)
    for split, row in comparison["packed"].items():
        print(split, {k: v["ppl"] for k, v in row["all_windows"].items()})


if __name__ == "__main__":
    main()
