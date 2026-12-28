"""Compare completed training steps or cached generation records after restarting."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _lines(data):
    if not data.endswith(b"\n"):
        raise ValueError("Missing or incomplete JSONL record")
    return [json.loads(line) for line in data.splitlines()]


def compare_training(original, current, committed, *, through=None):
    """Check optimizer history and batch identity, reporting floating-point drift separately."""
    a, b = original.read_bytes(), current.read_bytes()
    before, after = _lines(a), _lines(b)
    if through is not None:
        if not 1 <= through <= min(len(before), len(after)):
            raise ValueError("Missing training steps inside the requested prefix")
        a = b"".join(a.splitlines(keepends=True)[:through])
        before = before[:through]
    if not 0 <= committed < len(before) <= len(after):
        raise ValueError("Expected a complete replay of the interrupted training tail")
    prefix = b"".join(a.splitlines(keepends=True)[:committed])
    if not b.startswith(prefix):
        raise ValueError("Changed training history before the optimizer checkpoint")
    fields = ("kl", "nll", "top1", "grad_norm")
    if "objective" in before[0]:
        fields += ("objective",)
    maximum, first = dict.fromkeys(fields, 0.), {}
    for step, (left, right) in enumerate(zip(before, after[:len(before)], strict=True), 1):
        if left["step"] != step or right["step"] != step:
            raise ValueError("Missing or repeated training step")
        for key in ("batch_start", "tokens", "lr", "teacher_nll"):
            if left[key] != right[key] or not math.isfinite(left[key]):
                raise ValueError(f"Changed {key} at step {step}")
        for key in fields:
            diff = abs(left[key] - right[key])
            if not math.isfinite(diff):
                raise ValueError(f"Nonfinite {key} at step {step}")
            if diff:
                first.setdefault(key, step)
                maximum[key] = max(maximum[key], diff)
    return dict(committed=committed, replayed=len(before)-committed, original_sha256=_sha(a),
                committed_sha256=_sha(prefix), max_abs=maximum, first_change=first,
                replay_sha256=_sha(b"".join(b.splitlines(keepends=True)[:len(before)])))


def compare_prefixes(saved, live):
    """Compare each archived response prefix and the complete matching model settings file."""
    stats = {}
    for path in sorted(saved.rglob("*.jsonl")):
        key = path.relative_to(saved)
        original = path.read_bytes()
        settings = path.with_suffix(".settings.json").read_bytes()
        current = (live / key).read_bytes()
        if (not current.startswith(original)
                or (live / key).with_suffix(".settings.json").read_bytes() != settings):
            raise ValueError(f"Changed prefix or settings in {key}")
        rows = _lines(current)
        if len({row["key"] for row in rows}) != len(rows):
            raise ValueError(f"Repeated evaluation keys in {key}")
        stats[str(key)] = dict(rows=len(_lines(original)), bytes=len(original), sha256=_sha(original),
                               model_sha256=json.loads(settings)["sha256"], settings_sha256=_sha(settings))
    if not stats:
        raise ValueError("No saved response prefixes")
    return stats


def main():
    from .summarize import save

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "current", "output"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--committed", type=int, help="Optimizer checkpoint step for training logs")
    args = parser.parse_args()
    if args.committed is None:
        result = compare_prefixes(args.original, args.current)
        print(len(result), "prefixes", sum(item["rows"] for item in result.values()), "cached rows")
    else:
        result = compare_training(args.original, args.current, args.committed)
        print(result["replayed"], "steps", result["max_abs"])
    save(args.output, result)


if __name__ == "__main__":
    main()
