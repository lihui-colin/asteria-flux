"""Diagnose the first rejected argument in a scored Agent trace without changing it."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re

from .agent import _typed, benchmark, parse_calls
from .compare import digest
from .prepare_data import jsonl
from .summarize import read, save
from .tool_calls import _CALL, _PARAMETER


def _first_case_error(text, methods):
    """Look only at the first invalid typed argument, respecting the declared schema."""
    for call in _CALL.finditer(text):
        if call[1] not in methods:
            return None
        fields = methods[call[1]]["parameters"]["properties"]
        for param in _PARAMETER.finditer(call[2]):
            if param[1] not in fields:
                return None
            kind = fields[param[1]]["type"]
            value = param[2].strip()
            try:
                _typed(value, kind)
            except ValueError:
                if kind == "boolean" and value in ("True", "False"):
                    return value, fields[param[1]]
                return None
    return None


def rejected_boolean(text, methods):
    error = _first_case_error(text, methods)
    return error[0] if error else None


def _description_style(field):
    text = field.get("description") or ""
    python = bool(re.search(r"\b(?:True|False)\b", text))
    json = bool(re.search(r"\b(?:true|false)\b", text))
    if python and json:
        return "both"
    return "python" if python else "json" if json else "neither"


def _case_only(old, new, schema):
    """Compare raw strings, allowing differences only at typed boolean initials."""
    if len(old) != len(new) or old == new:
        return False
    try:
        parse_calls(new, schema)
    except ValueError:
        return False
    allowed = set()
    for call in _CALL.finditer(old):
        fields = schema.get(call[1], {}).get("parameters", {}).get("properties", {})
        for param in _PARAMETER.finditer(call[2]):
            if (fields.get(param[1], {}).get("type") == "boolean"
                    and param[2].strip() in ("True", "False")):
                allowed.add(call.start(2) + param.start(2) + len(param[2]) - len(param[2].lstrip()))
    return all(i in allowed and a.lower() == b for i, (a, b) in enumerate(zip(old, new, strict=True)) if a != b)


def boolean_followup(before, after, methods):
    """Track complete episode outcomes after the first model rejected a boolean argument."""
    index = {row["key"]: row for row in after}
    if (not methods or len(before) != len(methods) or len(after) != len(methods)
            or {row["key"] for row in before} != index.keys() or index.keys() != methods.keys()):
        raise ValueError("Mismatched or repeated Agent task")
    counts = defaultdict(Counter)
    for row in before:
        key = row["key"]
        other = index[key]
        if (not row["trace"] or not other["trace"] or not row["trace"][0]["prompt_sha256"]
                or row["trace"][0]["prompt_sha256"] != other["trace"][0]["prompt_sha256"]):
            raise ValueError("Different initial Agent prompt")
        for trace in (row["trace"], other["trace"]):
            if len({(step["turn"], step["step"]) for step in trace}) != len(trace):
                raise ValueError("Found a repeated Agent step")
        if row["failure"] != "format":
            continue
        reply = row["trace"][-1]
        if not rejected_boolean(reply["response"], methods[key]):
            continue
        target = next((step for step in other["trace"]
                       if step["turn"] == reply["turn"] and step["step"] == reply["step"]), None)
        if not target or target["prompt_sha256"] != reply["prompt_sha256"]:
            reason = "different_history"
        elif reply["response"] == target["response"]:
            reason = "unchanged"
        elif _case_only(reply["response"], target["response"], methods[key]):
            reason = "case_only"
        else:
            reason = "other_response"
        counts[reason][other["failure"] or "pass"] += 1
    return {reason: dict(labels) for reason, labels in counts.items()}


def boolean_exposure(rows, methods):
    """Count observed field strings separately from episode-ending format errors."""
    observed, rejected = defaultdict(Counter), Counter()
    for row in rows:
        schema = methods[row["key"]]
        for reply in row["trace"]:
            for call in _CALL.finditer(reply["response"]):
                if call[1] not in schema:
                    continue
                fields = schema[call[1]]["parameters"]["properties"]
                for param in _PARAMETER.finditer(call[2]):
                    field = fields.get(param[1], {})
                    if field.get("type") == "boolean":
                        value = param[2].strip()
                        label = value if value in ("True", "False", "true", "false") else "other"
                        observed[_description_style(field)][label] += 1
        if row["failure"] == "format":
            error = _first_case_error(row["trace"][-1]["response"], schema)
            if error:
                rejected[_description_style(error[1])] += 1
    return dict(observed=dict(observed), first_rejected=dict(rejected))


def malformed_reasons(rows, methods):
    failures, reasons, literals = Counter(), Counter(), Counter()
    for row in rows:
        if row["correct"] != (row["failure"] is None):
            raise ValueError("Inconsistent Agent outcome")
        if row["failure"]:
            failures[row["failure"]] += 1
        if row["failure"] != "format":
            continue
        text = row["trace"][-1]["response"].strip()
        schema = methods[row["key"]]
        try:
            parse_calls(text, schema)
        except ValueError as exc:
            reason = str(exc)
            if reason == "Invalid JSON argument" and (literal := rejected_boolean(text, schema)):
                reason = "python_boolean"
                literals[literal] += 1
            reasons[reason] += 1
        else:
            raise ValueError("Recorded format failure now parses successfully")
    return dict(episodes=len(rows), passed=sum(r["correct"] for r in rows), failures=dict(failures),
                format=dict(reasons), literals=dict(literals))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tags", nargs="+", required=True)
    parser.add_argument("--boolean-exposure", action="store_true",
                        help="Group observed boolean strings by the letter case used in each field description")
    parser.add_argument("--followup", action="store_true",
                        help="Track episodes with rejected booleans from the first tag to the second")
    parser.add_argument("--controls", type=Path, help="Check model and trace digests against audited task controls")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.followup and (len(args.tags) != 2 or len(set(args.tags)) != 2):
        parser.error("--followup needs two different tags, before then after")
    _, tasks = benchmark(args.root / "agent-inputs")
    methods = {q["id"]: tools for q, tools, _ in tasks}
    report, traces, protocols = {}, [], []
    for tag in args.tags:
        path = args.root / "agent" / f"{tag}.jsonl"
        rows = list(jsonl(path))
        settings = read(path.with_suffix(".settings.json"))
        if args.followup:
            protocols.append({k: v for k, v in settings.items() if k not in ("model", "sha256")})
            traces.append(rows)
        scores = read(path.with_suffix(".scores.json"))
        if (len(rows) != len(methods) or {r["key"] for r in rows} != methods.keys()
                or scores["replayed"] != len(rows)):
            raise ValueError("Expected all Agent trajectories to be scored and replayed")
        counts = malformed_reasons(rows, methods)
        if args.boolean_exposure:
            study = boolean_exposure(rows, methods)
            if sum(study["first_rejected"].values()) != counts["format"].get("python_boolean", 0):
                raise ValueError("Incorrect count of rejected booleans")
            counts["boolean_exposure"] = study
        if any(counts[k] != scores[k] for k in ("episodes", "passed", "failures")):
            raise ValueError("Agent scores disagree with the trace")
        report[tag] = dict(model_sha256=settings["sha256"], raw_sha256=digest(path), **counts)
        if args.controls:
            from .controls import verify

            control = verify(args.controls, "agent", tag)
            pair = control["comparison"]
            if (control["model_sha256"] != settings["sha256"] or pair["candidate_raw_sha256"] != report[tag]["raw_sha256"]
                    or pair["candidate_passed"] != counts["passed"]):
                raise ValueError("Agent control and trace disagree")
            report[tag]["csv_sha256"] = pair["candidate_csv_sha256"]
        print(tag, counts)
    if args.followup:
        if not protocols[0].get("data_id") or protocols[0] != protocols[1]:
            raise ValueError("Mismatched Agent inputs or decoding")
        before, after = args.tags
        outcomes = boolean_followup(*traces, methods)
        if sum(sum(row.values()) for row in outcomes.values()) != report[before]["format"].get("python_boolean", 0):
            raise ValueError("Inconsistent rejected boolean count")
        report = dict(before=before, after=after, outcomes=outcomes, models=report)
        print("Original boolean errors grouped by response and final outcome", outcomes)
    save(args.output, report)


if __name__ == "__main__":
    main()
