"""Compare all HF text weights with an independently converted floating GGUF."""
import argparse
import json
from pathlib import Path

import torch

from asteria_flux.models.qwen3_5 import load_model
from .compare import digest


@torch.no_grad()
def compare_weights(original, converted, audit):
    if audit["rotated_tensors"] or set(audit["quant_types"]) - {"F32", "BF16"}:
        raise ValueError("Expected an unquantized floating reference")
    before, after = original.state_dict(), converted.state_dict()
    if before.keys() != after.keys() or len(audit["tensors"]) != len(before):
        raise ValueError("Reference parameter names do not match")
    groups, failures = {}, []
    for row in audit["tensors"]:
        key, kind = row["target"], row["transform"]
        a, b = before[key], after[key]
        if a.shape != b.shape:
            raise ValueError(f"Shape mismatch for {key}")
        data = groups.setdefault(kind, dict(tensors=0, elements=0, exact_tensors=0, max_abs=0.))
        data["tensors"] += 1
        data["elements"] += a.numel()
        if torch.equal(a, b):
            data["exact_tensors"] += 1
            continue
        delta = max((x.float() - y.float()).abs().max().item() for x, y in
                    zip(a.flatten().split(1 << 22), b.flatten().split(1 << 22), strict=True))
        data["max_abs"] = max(data["max_abs"], delta)
        # Only norm and A_log undergo floating-point arithmetic in the mapping.
        if kind not in {"norm", "a_log"} or not torch.allclose(a.float(), b.float(), atol=2e-7, rtol=1e-6):
            failures.append(key)
    return dict(passed=not failures, tensors=len(before), elements=sum(p.numel() for p in before.values()),
                failures=failures, groups=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hf", "gguf", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    original, _ = load_model(args.hf, format="hf", dtype=torch.bfloat16)
    other, audit = load_model(args.gguf, dtype=torch.bfloat16)
    result = compare_weights(original, other, audit)
    result.update(hf=str(args.hf), gguf=str(args.gguf), sha256=digest(args.gguf),
                  bytes=args.gguf.stat().st_size, quant_types=audit["quant_types"])
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if not result["passed"]:
        raise ValueError(f"Incorrect floating tensors: {result['failures'][:5]}")
    print(f"Verified {result['elements']} elements across {result['tensors']} tensors.")


if __name__ == "__main__":
    main()
