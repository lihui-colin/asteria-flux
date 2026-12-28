"""Measure tool behavior before and after distillation of the same ternary base."""
import argparse
from pathlib import Path

from .board import collect, filter_when, render
from .compare import digest
from .paired_eval import score_task
from .recovery import cluster_pair
from .summarize import copy_result, paired, read, save, verify_settings


TASKS = ("agent", "bfcl", "when")


def changes(task, table, before, after):
    flags = {tag: {key: bool(row["pass"]) for key, row in zip(table["keys"], rows, strict=True)}
             for tag, rows in table["values"].items()}
    passed = {tag: {k for k, ok in rows.items() if ok} for tag, rows in flags.items()}
    missing = passed["bf16"] - passed[before]
    wins = passed[after] - passed[before]
    compare = cluster_pair if task == "when" else paired
    return dict(scores={tag: len(keys) for tag, keys in passed.items()},
                lost_to_quantization=len(missing), recovered=len(missing & wins),
                loyal_on_lost=len(missing & passed["loyal"]), new_passes_outside_lost=len(wins - missing),
                **compare(flags[after], flags[before]))


def check_checkpoints(folder, before, lineage):
    after = lineage["candidate"]
    expected = {"bf16": lineage["float_sha256"], before: lineage["calibrated_sha256"],
                after: lineage["model_sha256"]}
    settings = {tag: read(folder / f"{tag}.settings.json") for tag in [*expected, "loyal"]}
    hashes = {tag: v["sha256"] for tag, v in settings.items()}
    if len(hashes) != 4 or any(hashes[tag] != key for tag, key in expected.items()):
        raise ValueError(f"Different checkpoint in {folder}")
    if not settings[after].get("data_id") or any(s.get("data_id") != settings[after]["data_id"]
                                                for s in settings.values()):
        raise ValueError(f"Different inputs in {folder}")
    return hashes


def analyze(root, archive, dest, results, model):
    lineage, summary = read(results / "lineage.json"), read(results / "summary.json")
    before, after = model.stem, lineage["candidate"]
    if (summary["model_sha256"] != lineage["model_sha256"] or summary["candidate"] != after
            or digest(model) != lineage["calibrated_sha256"]):
        raise ValueError("Recovery requires the actual pre-distillation checkpoint and final results")
    if dest.resolve() in {path.resolve() for path in (results, archive, root)}:
        raise ValueError("Use a separate directory for the control results")
    for task in TASKS:
        score_task(root, archive, dest, task, before, lineage["calibrated_sha256"])
        current = score_task(root, archive, dest, task, after, lineage["model_sha256"])
        if current != summary["paired"][f"{after}_minus_loyal"][task]:
            raise ValueError(f"Results changed since acceptance evaluation of {task}")
        for suffix in ("csv", "settings.json", "scores.json", "flags.json"):
            copy_result(archive, dest, f"{task}/bf16.{suffix}")
    record, board = rebuild(results, dest, before)
    save(dest / "recovery.json", record)
    (dest / "board.html").write_text(render(board))
    return record["tasks"]


def rebuild(results, dest, before):
    """Recompute the four-way comparison from saved outcomes and settings."""
    lineage, summary = read(results / "lineage.json"), read(results / "summary.json")
    after = lineage["candidate"]
    if (summary["candidate"], summary["model_sha256"]) != (after, lineage["model_sha256"]):
        raise ValueError("Different candidate in evaluation and training records")
    hashes, csv_hashes = None, {}
    for task in TASKS:
        checked = check_checkpoints(dest / task, before, lineage)
        if hashes is not None and checked != hashes:
            raise ValueError("Inconsistent checkpoint across tasks")
        hashes = checked
        settings = read(dest / task / f"{after}.settings.json")
        for tag in hashes:
            verify_settings(settings, read(dest / task / f"{tag}.settings.json"))
        stored = summary["paired"][f"{after}_minus_loyal"][task]
        csv_hashes[task] = {tag: digest(dest / task / f"{tag}.csv") for tag in hashes}
        if (csv_hashes[task][after] != stored["candidate_csv_sha256"]
                or csv_hashes[task]["loyal"] != stored["reference_csv_sha256"]):
            raise ValueError(f"Different CSV from acceptance evaluation for {task}")
    board = collect(dest, ["bf16", before, after, "loyal"])
    board["models"].update({before: "仅校准", after: "独立蒸馏"})
    board["recovery"] = dict(before=before, after=after)
    data = {}
    for task in TASKS:
        table = board["tasks"][task]
        # collect already checked keys, prompt lengths and turns across every CSV.
        if task == "when":
            filter_when(dest, table)
        row = changes(task, table, before, after)
        pair = summary["paired"][f"{after}_minus_loyal"][task]
        accepted = pair.get("filtered", pair)
        if (row["n"] != accepted["n"] or row["scores"][after] != accepted["candidate_passed"]
                or row["scores"]["loyal"] != accepted["reference_passed"]):
            raise ValueError(f"Mismatched scores in {task}")
        data[task] = row
    return dict(before=before, after=after, hashes=hashes, csv_sha256=csv_hashes, tasks=data), board


def verify_results(results):
    dest = results / "recovery"
    saved = read(dest / "recovery.json")
    record, _ = rebuild(results, dest, saved["before"])
    if record != saved:
        raise ValueError("Inconsistent recovery data or CSV checksums")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "results", "before", "output"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--verify-results", type=Path, help="Verify an archived result and its recovery/ subdirectory")
    parser.add_argument("--archive", type=Path, default=Path("experiments/loyal_6gb/results"))
    args = parser.parse_args()
    if args.verify_results:
        tasks = verify_results(args.verify_results)["tasks"]
    elif args.root and args.results and args.before and args.output:
        tasks = analyze(args.root, args.archive, args.output, args.results, args.before)
    else:
        parser.error("Supply --root, --results, --before and --output, or --verify-results")
    for task, row in tasks.items():
        print(task, row["scores"], "regained", row["recovered"], "of", row["lost_to_quantization"])


if __name__ == "__main__":
    main()
