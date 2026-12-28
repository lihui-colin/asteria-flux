"""Archive individual controls, compare Agent failures and audit tool decisions."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from pathlib import Path
import re

from .paired_eval import REFERENCE, csv_outcomes, score_task, verify_saved_task
from .summarize import compare_task, paired, read, save


def record_path(folder, task, tag):
    if task not in REFERENCE or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", tag) or tag == "loyal":
        raise ValueError("Invalid control task or candidate")
    return folder / task / f"{tag}.paired.json"


def verify(folder, task, tag):
    record = read(record_path(folder, task, tag))
    if record["candidate"] != tag or record["task"] != task:
        raise ValueError("Wrong task or model tag in control report")
    verify_saved_task(folder, task, tag, record["model_sha256"], record["comparison"])
    return record


def collect(root, archive, folder, task, tag, model):
    """Use the full evaluator's checks without issuing an overall acceptance report."""
    if (folder.resolve() in (root.resolve(), archive.resolve())
            or any((folder / filename).exists() for filename in ("summary.json", "alignment.json"))):
        raise ValueError("Keep controls in a separate folder")
    path = record_path(folder, task, tag)
    with model.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if path.exists() and read(path)["model_sha256"] != sha:
        raise ValueError("Control tag already names a different model")
    comparison = score_task(root, archive, folder, task, tag, sha)
    save(path, dict(model_sha256=sha, candidate=tag, task=task, comparison=comparison))
    return verify(folder, task, tag)


def transitions(before, after):
    """Count each episode once, using the first terminal failure or a successful outcome."""
    def by_key(rows):
        outcomes = {}
        for row in rows:
            reason = row["failure"]
            key = row["key"]
            if key in outcomes or reason == "pass" or row["pass"] != ("0" if reason else "1"):
                raise ValueError("Repeated key or inconsistent Agent outcome")
            outcomes[key] = reason or "pass"
        return outcomes

    a, b = by_key(before), by_key(after)
    if not a or a.keys() != b.keys():
        raise ValueError("Missing or mismatched Agent episodes")
    counts = defaultdict(Counter)
    for key, previous in a.items():
        counts[previous][b[key]] += 1
    return {key: dict(row) for key, row in counts.items()}


def bfcl_breakdown(before, after):
    """Separate changes in successful calls from avoiding unrelated functions."""
    if before.keys() != after.keys() or not before:
        raise ValueError("Missing or mismatched BFCL cases")
    categories = defaultdict(list)
    for key in before:
        match = re.fullmatch(r"(simple|multiple|irrelevance)_\d+", key)
        if not match:
            raise ValueError(f"Invalid BFCL key {key}")
        kind = match[1]
        allowed = {"pass", "empty", "limit"}
        allowed.update({"unwanted_call"} if kind == "irrelevance" else {"function", "arguments", "format"})
        if before[key] not in allowed or after[key] not in allowed:
            raise ValueError(f"Invalid BFCL outcome for {key}")
        categories[kind].append(key)
    report = {}
    for kind, keys in categories.items():
        transitions = defaultdict(Counter)
        for key in keys:
            transitions[before[key]][after[key]] += 1
        a, b = ({key: outcomes[key] == "pass" for key in keys} for outcomes in (before, after))
        report[kind] = dict(before=sum(a.values()), after=sum(b.values()), **paired(b, a),
                            transitions={k: dict(v) for k, v in transitions.items()})
    return report


def tool_decisions(rows, exclusions):
    """Score options after exclusions, counting a pair only if both items remain."""
    from .arc import DECISIONS, when_order

    skip = set(exclusions)
    seen = set()
    matrix = {kind: dict.fromkeys(DECISIONS, 0) for kind in DECISIONS[1:]}
    groups = defaultdict(dict)
    for row in rows:
        family, kind = row["key"].split("/")
        key = "when/" + row["key"]
        order = dict(zip("ABCD", when_order(family), strict=True))
        predicted = order.get(row["choice"])
        if (not family or key in seen or kind not in matrix or predicted is None
                or order.get(row["answer"]) != kind or row["pass"] != str(int(predicted == kind))):
            raise ValueError(f"Inconsistent or repeated decision for {key}")
        seen.add(key)
        if key in skip:
            continue
        matrix[kind][predicted] += 1
        groups[family][kind] = predicted == kind
    if not skip <= seen:
        raise ValueError("When2Call exclusion outside source population")

    def together(*required):
        complete = [g for g in groups.values() if g.keys() >= set(required)]
        return dict(questions=len(complete), correct=sum(all(g[k] for k in required) for g in complete))

    counts = dict(questions=sum(len(g) for g in groups.values()),
                  correct=sum(sum(g.values()) for g in groups.values()))
    return dict(filtered=counts, decisions=matrix, both=together("tool_call", "cannot_answer"),
                all_three=together(*DECISIONS[1:]))


def compare(folder, before, after):
    if before == after:
        raise ValueError("Supply two different model tags")
    rows, passing, hashes = {}, {}, {}
    for tag in (before, after):
        source = folder / "agent"
        record = verify(folder, "agent", tag)
        stats = read(source / f"{tag}.scores.json")
        if stats["replayed"] != 200 or not read(source / f"{tag}.settings.json").get("data_id"):
            raise ValueError("Expected all 200 Agent tasks and an input digest")
        hashes[tag] = record["model_sha256"]
        with (source / f"{tag}.csv").open(newline="") as stream:
            rows[tag] = list(csv.DictReader(stream))
        passing[tag, "agent"] = {r["key"]: r["pass"] == "1" for r in rows[tag]}
        failures = Counter(r["failure"] for r in rows[tag] if r["failure"])
        if failures != stats["failures"] or sum(passing[tag, "agent"].values()) != stats["passed"]:
            raise ValueError("Agent CSV and replay scores disagree")
    pair = compare_task(folder, passing, after, before, "agent")
    return dict(before=before, after=after, model_sha256=hashes, after_minus_before=pair,
                transitions=transitions(rows[before], rows[after]))


def compare_bfcl(folder, before, after):
    if before == after:
        raise ValueError("Supply two different model tags")
    source = folder / "bfcl"
    flags, passing, hashes, entries = {}, {}, {}, {}
    for tag in (before, after):
        if tag != "loyal":
            verify(folder, "bfcl", tag)
        settings = read(source / f"{tag}.settings.json")
        hashes[tag] = settings["sha256"]
        outcomes = flags[tag] = read(source / f"{tag}.flags.json")
        passed = passing[tag, "bfcl"] = csv_outcomes(source / f"{tag}.csv")
        if not settings.get("data_id") or passed != {k: v == "pass" for k, v in outcomes.items()}:
            raise ValueError("BFCL inputs or per-item flags disagree with the CSV")
        counts = defaultdict(Counter)
        for key, label in outcomes.items():
            counts[key.rsplit("_", 1)[0]][label] += 1
        if (dict(counts) != read(source / f"{tag}.scores.json")
                or {k: sum(v.values()) for k, v in counts.items()} != dict(simple=400, multiple=200, irrelevance=240)):
            raise ValueError("Inconsistent BFCL category totals")
        entries[tag] = hashlib.sha256((source / f"{tag}.flags.json").read_bytes()).hexdigest()
    return dict(before=before, after=after, model_sha256=hashes, flags_sha256=entries,
                after_minus_before=compare_task(folder, passing, after, before, "bfcl"),
                categories=bfcl_breakdown(flags[before], flags[after]))


def audit_decisions(folder):
    """Recheck each control against its paired record before reporting the breakdown."""
    source = folder / "when"
    paths = sorted(source.glob("*.paired.json"))
    if not paths:
        raise ValueError("No paired When2Call controls")
    excluded = read(source / "loyal.scores.json")["excluded"]
    results = {}
    for tag in ["loyal", *(p.name.removesuffix(".paired.json") for p in paths)]:
        if tag != "loyal":
            verify(folder, "when", tag)
        scores = read(source / f"{tag}.scores.json")
        with (source / f"{tag}.csv").open(newline="") as stream:
            record = tool_decisions(csv.DictReader(stream), excluded)
        if scores["filtered"] != record["filtered"] or sorted(scores["excluded"]) != sorted(excluded):
            raise ValueError(f"Filtered tool decisions disagree for {tag}")
        record["model_sha256"] = read(source / f"{tag}.settings.json")["sha256"]
        results[tag] = record
    return dict(excluded=sorted(excluded), models=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("collect")
    capture.add_argument("--root", type=Path, required=True)
    capture.add_argument("--archive", type=Path, default=Path("experiments/loyal_6gb/results"))
    capture.add_argument("--model", type=Path, required=True)
    for sub in (capture, commands.add_parser("verify")):
        sub.add_argument("--task", choices=REFERENCE, required=True)
        sub.add_argument("--candidate", required=True)
    for pair in (commands.add_parser("agent"), commands.add_parser("bfcl")):
        pair.add_argument("--before", required=True)
        pair.add_argument("--after", required=True)
        pair.add_argument("--output", type=Path, required=True)
    commands.add_parser("when").add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "when":
        audit = audit_decisions(args.results)
        save(args.output, audit)
        for tag, record in audit["models"].items():
            print(tag, record["filtered"]["correct"], {k: v[k] for k, v in record["decisions"].items()})
        return
    if args.command == "agent":
        result = compare(args.results, args.before, args.after)
        save(args.output, result)
        print(result["transitions"])
        return
    if args.command == "bfcl":
        result = compare_bfcl(args.results, args.before, args.after)
        save(args.output, result)
        for name, cat in result["categories"].items():
            print(name, cat["before"], cat["after"], cat["won"], cat["lost"], cat["ci95"])
        return
    if args.command == "collect":
        record = collect(args.root, args.archive, args.results, args.task, args.candidate, args.model)
    else:
        record = verify(args.results, args.task, args.candidate)
    pair = record["comparison"]
    scored = pair.get("filtered", pair)
    print(args.candidate, args.task, scored["candidate_passed"], scored["reference_passed"], scored["n"],
          scored["delta"], scored["ci95"])


if __name__ == "__main__":
    main()
