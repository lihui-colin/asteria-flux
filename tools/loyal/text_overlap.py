"""Find exact training substrings in held-out token blocks, including nonaligned matches."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def _windows(matrix, width):
    if matrix.dtype != np.int32 or matrix.ndim != 2 or not 1 <= width <= matrix.shape[1]:
        raise ValueError("Expected int32 token rows at least as long as the requested span")
    size = matrix.itemsize * width
    for row in matrix:
        raw = row.tobytes()
        for start in range(0, len(raw)-size+1, matrix.itemsize):
            yield raw[start:start+size]


def scheduled_rows(tokens, history, steps):
    """Reconstruct the exact rows consumed by one training stage through a snapshot."""
    if not 1 <= steps <= len(history) or tokens.ndim != 2 or not tokens.shape[1]:
        raise ValueError("Missing training steps or token matrix")
    batch = history[0]["tokens"] // tokens.shape[1]
    starts = []
    for i, row in enumerate(history[:steps], 1):
        start = row["batch_start"]
        if (batch <= 0 or row["step"] != i or row["tokens"] != i * batch * tokens.shape[1]
                or not 0 <= start <= len(tokens) - batch or start % batch or (starts and start <= starts[-1])):
            raise ValueError("Invalid training log or batch position")
        starts.append(start)
    rows = np.asarray(starts, dtype="<i8")
    selected = tokens[(rows[:, None] + np.arange(batch)).reshape(-1)]
    return selected, dict(batch=batch, steps=steps, trained_tokens=selected.size, starts=starts,
                          training_starts_sha256=hashlib.sha256(rows).hexdigest(),
                          pool_sha256=hashlib.sha256(tokens).hexdigest())


def coverage(queries, training, width=64):
    """Return the union of token positions inside matching spans, resetting at row ends."""
    wanted = {span for v in queries.values() for span in _windows(v, width)}
    found = set()
    for data in training:
        found.update(wanted.intersection(_windows(data, width)))
    masks = {}
    for name, data in queries.items():
        starts = np.fromiter((window in found for window in _windows(data, width)), dtype=bool)
        starts = starts.reshape(len(data), -1)
        delta = np.zeros((len(data), data.shape[1]+1), dtype=np.int32)
        delta[:, :-width] += starts
        delta[:, width:] -= starts
        masks[name] = delta[:, :-1].cumsum(axis=1) > 0
    return masks


def load_masks(path, data, split, training):
    """Accept masks only for the exact tokens used in this experiment."""
    info = json.loads(path.read_text())
    arrays = [np.load(f, mmap_mode="r") for f in training]
    schedules = [info[k] for k in ("schedule", "tool_schedule") if k in info]
    if schedules and (len(arrays) != len(schedules) or "schedule" not in info):
        raise ValueError("Expected a schedule for each training pool")
    for n, schedule in enumerate(schedules):
        size = arrays[n].shape[1] * schedule["batch"]
        history = [dict(step=i, tokens=i * size, batch_start=start)
                   for i, start in enumerate(schedule["starts"], 1)]
        arrays[n], checked = scheduled_rows(arrays[n], history, schedule["steps"])
        if checked != schedule:
            raise ValueError("Changed training schedule or pool")
    actual = [hashlib.sha256(t).hexdigest() for t in arrays]
    if actual != info["train_tokens_sha256"]:
        raise ValueError("Overlap report does not cover the training inputs")
    result = {}
    with np.load(path.with_suffix(".npz")) as masks, np.load(data / f"{split}.npz") as inputs:
        for name, tokens in inputs.items():
            key = split + "_" + name
            row, mask = info["domains"][key], masks[key]
            if (tokens.shape != mask.shape or mask.dtype != bool
                    or hashlib.sha256(tokens).hexdigest() != row["tokens_sha256"]
                    or hashlib.sha256(mask).hexdigest() != row["mask_sha256"]):
                raise ValueError(f"Overlap mask or input changed for {key}")
            result[name] = mask
    return result


def packed_coverage(mask):
    # llama-perplexity predicts the next token from each position in [ctx/2, ctx-2].
    scored = mask[:, mask.shape[1]//2 + 1:]
    return dict(scored=scored.size, scored_covered=int(scored.sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--train", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--hf", type=Path, help="Also scan all complete WikiText windows used by llama-perplexity")
    p.add_argument("--history", type=Path, nargs="+", help="One train.jsonl per stage, in training order")
    p.add_argument("--steps", type=int, nargs="+", help="Selected step for each stage, in training order")
    args = p.parse_args()
    if ((args.history is None) != (args.steps is None)) or (
            args.history and not len(args.history) == len(args.train) == len(args.steps) <= 2):
        p.error("Supply one history and step per training pool for one or two stages")
    inputs = {}
    for split in ("dev", "test"):
        with np.load(args.data / f"{split}.npz") as arrays:
            inputs.update({split + "_" + k: v for k, v in arrays.items()})
    if args.hf:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(args.hf / "tokenizer.json"))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        for split in ("valid", "test"):
            text = (args.data / f"wiki_{split}.txt").read_text().removesuffix("\n")
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            inputs[f"full_{split}_wiki"] = np.array(ids[:len(ids)//2048*2048], dtype=np.int32).reshape(-1, 2048)
    train = [np.load(f, mmap_mode="r") for f in args.train]
    schedules = {}
    if args.history:
        for n, path in enumerate(args.history):
            history = [json.loads(line) for line in path.read_text().splitlines()]
            name = ("schedule", "tool_schedule")[n]
            train[n], schedules[name] = scheduled_rows(train[n], history, args.steps[n])
    mask = coverage(inputs, train, width=args.width)
    report = dict(width=args.width,
                  train_tokens_sha256=[hashlib.sha256(t).hexdigest() for t in train], domains={})
    report.update(schedules)
    for key, result in mask.items():
        stats = dict(tokens=result.size, tokens_covered=int(result.sum()), rows=len(result),
                     rows_affected=int(result.any(axis=1).sum()),
                     tokens_sha256=hashlib.sha256(inputs[key]).hexdigest(),
                     mask_sha256=hashlib.sha256(result).hexdigest())
        report["domains"][key] = stats
        if key.startswith("full_"):
            stats.update(packed_coverage(result))
        print(key, stats["tokens_covered"], "/", stats["tokens"])
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.output.with_suffix(".npz"), **mask)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
