"""Attribute differences in strict IFEval scores to individual constraints."""
import argparse
from collections import defaultdict
from pathlib import Path
import re

from .compare import digest
from .prepare_data import jsonl
from .summarize import read, save, verify_settings


def counts(pairs):
    return dict(n=len(pairs), reference=sum(a for a, _ in pairs), candidate=sum(b for _, b in pairs),
                gained=sum(b and not a for a, b in pairs), lost=sum(a and not b for a, b in pairs))


def compare(prompts, reference, candidate):
    """Count each constraint once. Only a conjunction of all constraints passes a prompt."""
    keys = {str(q["key"]) for q in prompts}
    if not keys or len(prompts) != len(keys) or keys != reference.keys() or keys != candidate.keys():
        raise ValueError("Expected the same unique prompt keys")
    groups, constraints = defaultdict(list), defaultdict(list)
    for q in prompts:
        key, names = str(q["key"]), q["instruction_id_list"]
        left, right = reference[key][0], candidate[key][0]
        if (not names or len(left) != len(names) or len(right) != len(names)
                or not all(type(flag) is bool for flag in left + right)):
            raise ValueError(f"Inconsistent strict instruction flags for {key}")
        outcome = all(left), all(right)
        groups["all"].append(outcome)
        groups["single" if len(names) == 1 else "multiple"].append(outcome)
        for name, a, b in zip(names, left, right, strict=True):
            constraints["all"].append((a, b))
            constraints[name].append((a, b))
    return dict(prompt={k: counts(v) for k, v in groups.items()},
                instruction={k: counts(v) for k, v in constraints.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--reference", default="loyal", help="Reference tag in the archive")
    parser.add_argument("--tags", required=True, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if not all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", t) for t in [args.reference, *args.tags]):
        parser.error("Expected model tags without paths")
    questions = args.root / "data/ifeval.jsonl"
    prompts = list(jsonl(questions))
    reference = args.archive / "ifeval" / f"{args.reference}.flags.json"
    baseline = read(reference.with_name(f"{args.reference}.settings.json"))
    reports = {}
    for tag in args.tags:
        flags = args.root / "ifeval" / f"{tag}.flags.json"
        settings = read(flags.with_name(f"{tag}.settings.json"))
        verify_settings(settings, baseline)
        report = compare(prompts, read(reference), read(flags))
        if args.reference != "loyal":
            if not (settings.get("data_id") and baseline.get("data_id")):
                raise ValueError("Missing data_id for independent comparison")
            report.update(reference=args.reference, reference_model_sha256=baseline["sha256"],
                          data_id=settings["data_id"])
        for model, path in (("reference", reference), ("candidate", flags)):
            scores = read(path.with_name(path.name.removesuffix("flags.json") + "scores.json"))
            q, i = report["prompt"]["all"], report["instruction"]["all"]
            if scores["strict"] != dict(prompts=q["n"], passed=q[model], instructions=i["n"], followed=i[model]):
                raise ValueError(f"Flags disagree with published scores in {path}")
        reports[tag] = dict(model_sha256=settings["sha256"], questions_sha256=digest(questions),
                            flags_sha256=digest(flags), reference_flags_sha256=digest(reference), **report)
        print(tag, report["prompt"])
    save(args.output, reports)


if __name__ == "__main__":
    main()
