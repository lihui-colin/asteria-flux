"""Quantify recovery on the very same examples that were lost to post-training quantization."""
import json

import numpy as np


def cluster_pair(first, second):
    """Bootstrap whole When2Call question families and keep per-item accuracy as the estimand."""
    if not first or first.keys() != second.keys():
        raise ValueError("Mismatched or empty question keys")
    by_group = {}
    for key in sorted(first):
        diff = int(first[key])-int(second[key])
        by_group.setdefault(key.split("/")[0], []).append(diff)
    sizes = np.array([len(v) for v in by_group.values()])
    totals = np.array([sum(v) for v in by_group.values()])
    rng = np.random.default_rng(38)
    results = []
    for _ in range(50):
        ix = rng.integers(0, len(sizes), (200, len(sizes)))
        results.extend(totals[ix].sum(1) / sizes[ix].sum(1))
    values = [d for group in by_group.values() for d in group]
    return dict(n=len(first), clusters=len(sizes), delta=sum(values)/len(first),
                won=values.count(1), lost=values.count(-1), ci95=np.quantile(results, [.025, .975]).tolist())


def breakdown(base, ptq, general, specialist, released):
    flags = dict(base=base, ptq=ptq, general=general, specialist=specialist, released=released)
    if not base or any(x.keys() != base.keys() for x in flags.values()):
        raise ValueError("Expected the same nonempty question keys for every checkpoint")
    passed = {name: {k for k, ok in rows.items() if ok} for name, rows in flags.items()}
    dropped = passed["base"] - passed["ptq"]
    gains = passed["specialist"] - passed["general"]
    losses = passed["general"] - passed["specialist"]
    restored = {name: len(dropped & passed[name]) for name in ("general", "specialist", "released")}
    return dict(n=len(base), score={k: len(v) for k, v in passed.items()}, lost_to_ptq=len(dropped),
                gained_by_ptq=len(passed["ptq"] - passed["base"]), recovered=restored,
                new_since_general=len(gains & dropped), lost_again=len(losses & dropped),
                specialist_wins=len(gains), specialist_regressions=len(losses))


def trace_stats(rows):
    """Count identical action/observation pairs repeated within the same user turn."""
    repeats = consecutive = executions = errors = with_error = total = 0
    for episode in rows:
        seen, previous = set(), None
        repeat = adjacent = failed = False
        for step in episode["trace"]:
            observations = step.get("observations", [])
            if not observations:
                previous = None
                continue
            key = (step["turn"], step["response"].strip(), tuple(observations))
            repeat |= key in seen
            adjacent |= key == previous
            previous = key
            seen.add(key)
            for value in observations:
                total += 1
                try:
                    body = json.loads(value)
                except ValueError:
                    body = None
                if value.startswith("Error during execution:"):
                    executions += 1
                    failed = True
                elif isinstance(body, dict) and body.get("error"):
                    errors += 1
                    failed = True
        with_error += failed
        repeats += repeat
        consecutive += adjacent
    return dict(with_identical_repeat=repeats, consecutive_repeat=consecutive,
                error_responses=errors, execution_errors=executions,
                with_error=with_error, total_observations=total)


def by_group(task, vectors):
    """Provide totals and task-specific strata without pooling unlike benchmarks."""
    report = breakdown(*vectors)
    groups = {"bfcl": ("simple_", "multiple_", "irrelevance_"), "aime": ("2025-", "2026-")}.get(task)
    if groups:
        report["groups"] = {
            key[:-1]: breakdown(*({k: v for k, v in row.items() if k.startswith(key)} for row in vectors))
            for key in groups}
        if sum(x["n"] for x in report["groups"].values()) != report["n"]:
            raise ValueError(f"Unexpected subtask in {task}")
    return report


def matched_training(focused, uniform, first, second):
    """Compute focused minus uniform development differences on a shared full schedule."""
    if (not focused["focused"] or not uniform["focused"]
            or focused.get("uniform_kl") or not uniform.get("uniform_kl")):
        raise ValueError("Expected focused and masked-KL training")
    for key in ("teacher_id", "source_sha256", "labels_sha256", "init_sha256", "steps",
                "warmup", "lr", "floor", "batch", "clip"):
        if focused[key] != uniform[key]:
            raise ValueError(f"Mismatched {key} in focused control")
    steps = [r["step"] for r in first]
    if (not steps or steps[-1] != focused["steps"] or steps != sorted(set(steps))
            or steps != [r["step"] for r in second] or [r["tokens"] for r in first] != [r["tokens"] for r in second]):
        raise ValueError("Different evaluation steps or number of training positions")
    keys = ("objective", "kl", "action_nll", "reasoning_nll")
    diff = [{key: a[key] - b[key] for key in keys} for a, b in zip(first, second, strict=True)]
    return dict(steps=steps, final_delta=diff[-1], mean_delta={k: sum(d[k] for d in diff)/len(diff) for k in keys})
