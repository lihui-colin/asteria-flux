"""Localize logit drift using a repeated prompt and two different continuations of equal length."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.qwen3_5.verify_gguf import read_reference
from .summarize import save


def _difference(a, b):
    if a.shape != b.shape or a.ndim != 2 or not min(a.shape):
        raise ValueError("Mismatched logit matrices")
    values = np.abs(np.subtract(a, b, dtype=np.float64))
    return dict(max_abs=float(values.max()), rmse=float(np.sqrt(np.mean(values ** 2, dtype=np.float64))),
                max_abs_by_position=values.max(axis=1).tolist(),
                top1_differences=np.flatnonzero(a.argmax(axis=1) != b.argmax(axis=1)).tolist())


def compare_prefixes(original, repeat, left, right):
    """Measure each change on just the original token positions."""
    ids = original[0]
    n = len(ids)
    if (not n or repeat[0] != ids or left[0][:n] != ids or right[0][:n] != ids
            or len(left[0]) != len(right[0]) or len(left[0]) <= n or left[0] == right[0]):
        raise ValueError("Expected identical prefixes and distinct, equal-length suffixes")
    records = dict(original=original, repeat=repeat, left=left, right=right)
    for tokens, native, torch in records.values():
        for values in (native, torch):
            if (values.ndim != 2 or values.shape != (len(tokens), original[1].shape[-1])
                    or not np.isfinite(values).all()):
                raise ValueError("Invalid logit dimensions or nonfinite values")

    def paired(a, b):
        return {name: _difference(a[index][:n], b[index][:n])
                for index, name in enumerate(("llama_cpp", "torch"), 1)}

    return dict(prefix_length=n, extension_length=len(left[0])-n, repeat=paired(original, repeat),
                extended=paired(repeat, left), suffix_only=paired(left, right),
                backends={key: _difference(a[:n], b[:n]) for key, (_, a, b) in records.items()})


def audit(oracle):
    extra = oracle / "prefix-check"
    source = json.loads((oracle / "report.json").read_text())
    trial = json.loads((extra / "report.json").read_text())
    if any(source[k] != trial[k] for k in ("sha256", "device", "dtype", "tolerances")):
        raise ValueError("Different model or runtime settings")

    def load(folder, record, name):
        prefix = folder / name
        entry, = [row for row in record["comparisons"] if Path(row["reference"]).name == name]
        metadata = json.loads(prefix.with_suffix(".metadata.json").read_text())
        shared = source["comparisons"][0]["reference_metadata"]
        if (metadata != entry["reference_metadata"] or metadata != dict(shared, prompt=metadata["prompt"])):
            raise ValueError("Different native runtime settings")
        tokens, native = read_reference(prefix)
        model = np.load(folder / Path(entry["model_logits"]).name)
        per_token = _difference(native.numpy(), model)["max_abs_by_position"]
        if tokens != entry["token_ids"] or per_token != entry["per_token_max_abs"]:
            raise ValueError("Reference tokens or runtime measurements changed")
        return tokens, native.numpy(), model

    data = [load(oracle, source, "zh"), *(load(extra, trial, name) for name in ("repeat", "abc", "thanks"))]
    result = compare_prefixes(*data)
    return dict(model_sha256=source["sha256"], original_passed=source["passed"], repeat_run_passed=trial["passed"],
                tolerances=source["tolerances"], token_ids=[item[0] for item in data],
                logits_sha256=[dict(llama_cpp=hashlib.sha256(a).hexdigest(), torch=hashlib.sha256(b).hexdigest())
                               for _, a, b in data], **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.oracle)
    save(args.output, result)
    print({k: row["max_abs"] for k, row in result["backends"].items()})


if __name__ == "__main__":
    main()
