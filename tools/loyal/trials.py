"""Compare audited task controls and complete five-task runs without pooling different GGUFs."""
import argparse
import json
import math
from pathlib import Path
import re

from .controls import verify
from .paired_eval import REFERENCE, verify_saved_task
from .summarize import read


TARGETS = {**REFERENCE, "when": (3640, 2110)}


def verify_gate(row, gate):
    criteria = gate["criteria"]
    if (row["missing"] or gate["candidate"] != row["candidate"] or gate["reference"] != "loyal"
            or row["model_sha256"] != gate["model_sha256"] or criteria["max_absolute_score_gap"] != .05
            or criteria["require_ci_overlap"] is not False or len(gate["tasks"]) != len(TARGETS)
            or {t["task"] for t in gate["tasks"]} != TARGETS.keys()
            or gate["passed"] is not (row["within"] == len(TARGETS))):
        raise ValueError("Inconsistent model, coverage or criteria in archived gate")
    for result in gate["tasks"]:
        item = row["tasks"][result["task"]]
        if (result["n"] != item["n"] or result["candidate_passed"] != item["passed"]
                or result["reference_passed"] != item["reference"]
                or not math.isclose(result["candidate_minus_reference"], item["delta"], abs_tol=1e-12)
                or result["ci95"] != item["ci95"] or result["passed"] is not (item["band"] == "within")):
            raise ValueError("Inconsistent task in archived gate")


def inventory(records, gates):
    """Partial evaluations are descriptive. Only a complete paired run can pass."""
    rows = {}
    for record in records:
        tag, task, sha = record["candidate"], record["task"], record["model_sha256"]
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", tag) or tag == "loyal" or task not in TARGETS:
            raise ValueError("Invalid trial tag or task")
        row = rows.setdefault(tag, dict(candidate=tag, model_sha256=sha, tasks={}))
        if not re.fullmatch(r"[0-9a-f]{64}", sha) or row["model_sha256"] != sha:
            raise ValueError(f"Inconsistent model hash for {tag}")
        pair = record["comparison"]
        data = pair["filtered"] if task == "when" else pair
        n, ref = TARGETS[task]
        value = data["candidate_passed"]
        delta = (value - ref) / n
        if ((data["n"], data["reference_passed"]) != (n, ref) or type(value) is not int
                or not 0 <= value <= n or not math.isclose(data["delta"], delta, abs_tol=1e-12)):
            raise ValueError(f"Unexpected trial counts in {tag}/{task}")
        radius = n // 20
        gap = value - min(ref + radius, max(ref - radius, value))
        band = "within" if gap == 0 else "above" if gap > 0 else "below"
        entry = dict(n=n, reference=ref, passed=value, delta=delta, band=band, gap_questions=gap,
                     ci95=data.get("ci95"), csv_sha256=pair.get("candidate_csv_sha256"))
        if row["tasks"].setdefault(task, entry) != entry:
            raise ValueError(f"Trial conflict for {tag}/{task}")
    if gates.keys() - rows.keys():
        raise ValueError("Missing records for an archived gate")
    for tag, row in rows.items():
        row["missing"] = [t for t in TARGETS if t not in row["tasks"]]
        row["within"] = sum(v["band"] == "within" for v in row["tasks"].values())
        row["status"] = "partial" if row["missing"] else "controls"
        if tag in gates:
            verify_gate(row, gates[tag])
            row["status"] = "passed" if gates[tag]["passed"] else "failed"
    order = {"passed": 0, "failed": 1, "controls": 2, "partial": 3}
    return sorted(rows.values(), key=lambda r: (order[r["status"]], -r["within"], len(r["missing"]), r["candidate"]))


def collect(root):
    """Recheck each CSV with the existing paired evaluator before presenting it."""
    controls = root / "controls/tasks"
    records, gates = [], {}
    for path in sorted(controls.glob("*/*.paired.json")):
        records.append(verify(controls, path.parent.name, path.name.removesuffix(".paired.json")))
    for path in sorted(root.glob("*/alignment.json")):
        tag = path.parent.name
        gates[tag] = read(path)
        summary = read(path.parent / "summary.json")
        pairs = summary["paired"][f"{tag}_minus_loyal"]
        if (summary["candidate"] != tag or pairs.keys() != TARGETS.keys()
                or gates[tag]["model_sha256"] != summary["model_sha256"]):
            raise ValueError(f"Wrong trial archive for {tag}")
        for task, pair in pairs.items():
            verify_saved_task(path.parent, task, tag, summary["model_sha256"], pair)
            records.append(dict(candidate=tag, model_sha256=summary["model_sha256"], task=task, comparison=pair))
    if not records:
        raise ValueError("No archived results")
    return dict(targets=TARGETS, models=inventory(records, gates))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--verify", action="store_true", help="Check the saved overview without modifying it")
    args = parser.parse_args()
    data = collect(args.results)
    payload = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    template = Path(__file__).with_suffix(".html").read_text()
    html = template.replace("TRIAL_DATA", payload.replace("<", r"\u003c"))
    for ext, content in (("json", payload), ("html", html)):
        output = args.results / ("trials." + ext)
        if args.verify:
            if output.read_text() != content:
                raise ValueError(f"Stale or changed trial overview {output}")
        else:
            output.write_text(content)
    for row in data["models"]:
        print(row["candidate"], row["status"], row["within"], "/", len(row["tasks"]))


if __name__ == "__main__":
    main()
