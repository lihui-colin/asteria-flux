"""Compare a fully evaluated GGUF to the saved Loyal task records, offline."""
import argparse
import csv
import hashlib
from pathlib import Path
import re

from .board import paired_board, render
from .summarize import collect_inference, compare_task, copy_result, read, save


REFERENCE = {"ifeval": (541, 395), "bfcl": (840, 704), "agent": (200, 70),
             "gsm8k": (1319, 1177), "when": (3652, 2117)}


def check_model(root, task, candidate, model_sha256):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", candidate) or candidate == "loyal":
        raise ValueError("Invalid candidate tag")
    settings = read(root / task / f"{candidate}.settings.json")
    if settings.get("sha256") != model_sha256:
        raise ValueError(f"Candidate SHA256 mismatch for {task}")
    return settings


def csv_outcomes(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if any(row["pass"] not in {"0", "1"} for row in rows):
        raise ValueError(f"Invalid CSV outcomes in {path}")
    flags = {row["key"]: row["pass"] == "1" for row in rows}
    if len(rows) != len(flags):
        raise ValueError(f"Repeated CSV keys in {path}")
    return flags


def score_task(root, archive, dest, task, candidate, model_sha256):
    """Require identical prompt keys, decoding settings and one candidate across tasks."""
    check_model(root, task, candidate, model_sha256)
    reference = csv_outcomes(archive / task / "loyal.csv")
    if (len(reference), sum(reference.values())) != REFERENCE[task]:
        raise ValueError(f"Changed or incomplete reference for {task}")
    for ext in ("csv", "settings.json", "scores.json"):
        copy_result(archive, dest, f"{task}/loyal.{ext}")
    if task == "bfcl":
        copy_result(archive, dest, "bfcl/loyal.flags.json")
    if task == "agent":
        copy_result(archive, dest, "agent-audit.json")
    scores, flags = collect_inference(root, dest, task, candidate)
    if flags != csv_outcomes(dest / task / f"{candidate}.csv"):
        raise ValueError(f"Different model outcomes in CSV for {task}")
    return paired_counts(dest, task, candidate, model_sha256, flags, reference, scores["raw_sha256"])


def paired_counts(dest, task, candidate, model_sha256, flags, reference, raw_sha):
    settings = check_model(dest, task, candidate, model_sha256)
    baseline_settings = read(dest / task / "loyal.settings.json")
    if task != "ifeval" and not (settings.get("data_id") and baseline_settings.get("data_id")):
        raise ValueError(f"Missing token hash for {task}")
    passes = {(candidate, task): flags, ("loyal", task): reference}
    pair = compare_task(dest, passes, candidate, "loyal", task)
    pair.update(candidate_passed=sum(flags.values()), reference_passed=sum(reference.values()),
                candidate_raw_sha256=raw_sha,
                candidate_csv_sha256=hashlib.sha256((dest / task / f"{candidate}.csv").read_bytes()).hexdigest(),
                reference_csv_sha256=hashlib.sha256((dest / task / "loyal.csv").read_bytes()).hexdigest())
    if task == "when":
        skip = set(read(dest / task / f"{candidate}.scores.json")["excluded"])
        filtered = pair["filtered"]
        kept = {k for k in flags if f"when/{k}" not in skip}
        filtered.update(candidate_passed=sum(flags[k] for k in kept),
                        reference_passed=sum(reference[k] for k in kept))
        if (filtered["n"], filtered["reference_passed"]) != (3640, 2110):
            raise ValueError("Unexpected filtered When2Call population")
    return pair


def verify_saved_task(dest, task, candidate, model_sha256, record):
    """Recompute counts, pairing and intervals without inference or raw responses."""
    check_model(dest, task, candidate, model_sha256)
    path = dest / task
    for tag, field in ((candidate, "candidate"), ("loyal", "reference")):
        if hashlib.sha256((path / f"{tag}.csv").read_bytes()).hexdigest() != record[f"{field}_csv_sha256"]:
            raise ValueError(f"Changed CSV for {task}/{tag}")
    flags, ref = (csv_outcomes(path / f"{tag}.csv") for tag in (candidate, "loyal"))
    if (len(ref), sum(ref.values())) != REFERENCE[task]:
        raise ValueError(f"Changed or incomplete reference for {task}")
    recomputed = paired_counts(dest, task, candidate, model_sha256, flags, ref, record["candidate_raw_sha256"])
    if recomputed != record:
        raise ValueError(f"Inconsistent paired statistics for {task}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Candidate evaluation directory")
    parser.add_argument("--archive", type=Path, default=Path("experiments/loyal_6gb/results"))
    parser.add_argument("--output", type=Path, help="Separate results directory")
    parser.add_argument("--candidate")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--verify-results", type=Path, help="Recompute archived statistics from scored CSVs")
    args = parser.parse_args()
    if args.verify_results:
        summary = read(args.verify_results / "summary.json")
        tag = summary["candidate"]
        pairs = summary["paired"][f"{tag}_minus_loyal"]
        if pairs.keys() != REFERENCE.keys():
            parser.error("Incomplete evaluation")
        for task in REFERENCE:
            verify_saved_task(args.verify_results, task, tag, summary["model_sha256"], pairs[task])
            print(f"Verified {task} outcomes and paired intervals from CSV")
        return
    if not (args.root and args.output and args.candidate and args.model):
        parser.error("Supply --root, --output, --candidate and --model, or --verify-results")
    if args.output.resolve() in {args.root.resolve(), args.archive.resolve()}:
        parser.error("Write paired results to a separate directory")
    with args.model.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    pairs = {}
    for task in REFERENCE:
        result = score_task(args.root, args.archive, args.output, task, args.candidate, sha)
        pairs[task] = result
        scored = result.get("filtered", result)
        print(f"{task} {scored['candidate_passed']}/{scored['n']} vs {scored['reference_passed']}"
              f"/{scored['n']} ({100 * scored['delta']:+.2f} pp)")
    summary = {
        "schema": "asteria-flux.paired-evaluation.v1",
        "candidate": args.candidate, "model_sha256": sha, "bytes": args.model.stat().st_size,
        "paired": {f"{args.candidate}_minus_loyal": pairs},
    }
    save(args.output / "summary.json", summary)
    (args.output / "board.html").write_text(render(paired_board(args.output, summary)))


if __name__ == "__main__":
    main()
