"""Describe the support of already exported GGUFs by rank in the independent BF16 base."""
import argparse
import json
from pathlib import Path
import time

import gguf
import numpy as np
from safetensors import safe_open
import torch

from asteria_flux.models.qwen3_5 import build_model
from asteria_flux.models.qwen3_5.gguf_loading import audit_gguf
from asteria_flux.models.qwen3_5.rotation import PostRotation
from asteria_flux.quantization.ternary import ACTIVE, GROUP, unpack_tq1
from .compare import digest
from .export import to_ggml


def rank_counts(order, negative, codes):
    """Return counts by one-based rank and group histograms including zero swaps."""
    q = codes.reshape(-1, GROUP)
    ranked = (q != 0).byte().gather(1, order).numpy()
    left = 1 - ranked[:, :ACTIVE]
    right = ranked[:, ACTIVE:]
    swaps = right.sum(1, dtype=np.int64)
    if not np.array_equal(left.sum(1), swaps):
        raise ValueError("Expected 172 active entries in each group")
    # Minimum k such that every swap lies within ranks 173-k through 172+k.
    early = ACTIVE - left.argmax(1)
    late = GROUP - ACTIVE - right[:, ::-1].argmax(1)
    radius = np.where(swaps == 0, 0, np.maximum(early, late))
    opposite = int((((q < 0) != negative) & (q != 0)).sum())
    return dict(rank=ranked.sum(0).tolist(), groups=len(swaps), opposite=opposite,
                swaps=np.bincount(swaps, minlength=GROUP-ACTIVE+1).tolist(),
                radius=np.bincount(radius, minlength=ACTIVE+1).tolist())


def accumulate(total, counts):
    for key, value in counts.items():
        if isinstance(value, list):
            previous = total.get(key, [0]*len(value))
            total[key] = [a+b for a, b in zip(previous, value, strict=True)]
        else:
            total[key] = total.get(key, 0) + value


@torch.inference_mode()
def run(hf, models):
    start = time.monotonic()
    schema = build_model(hf)
    index = json.loads((hf / "model.safetensors.index.json").read_text())["weight_map"]
    weights, result = {}, {}
    rotation = None
    for path in models:
        reader = gguf.GGUFReader(path)
        current = PostRotation.from_reader(reader)
        if current is None or set(current.names) != {t.name for t in reader.tensors if t.tensor_type.name == "TQ1_0"}:
            raise ValueError(f"Not an explicit-post TQ1 model: {path}")
        if rotation and (current.block != rotation.block or current.names != rotation.names or
                         current.signs.keys() != rotation.signs.keys() or
                         any(not torch.equal(rotation.signs[w], s) for w, s in current.signs.items())):
            raise ValueError("Inconsistent rotations")
        rotation = current
        mappings, weights[path.stem] = audit_gguf(reader, schema)
        result[path.stem] = dict(file=str(path), sha256=digest(path), overall={}, projections={})
    count = 0
    for mapping in mappings:
        name = mapping.source
        if name not in rotation.names:
            continue
        key = "model.language_model." + mapping.target.removeprefix("model.")
        with safe_open(hf / index[key], framework="pt") as source:
            w = to_ggml(source.get_tensor(key), mapping.transform, schema.config)
            rotated = rotation.fold(w.double()).reshape(-1, GROUP)
            del w
        order = rotated.abs().argsort(dim=1, descending=True, stable=True)
        negative = rotated < 0
        for tag, tensors in weights.items():
            q, scales = unpack_tq1(torch.from_numpy(tensors[name].data.copy()))
            counts = rank_counts(order, negative, q)
            # For this support, s* = (W dot q) / (q dot q), ignoring activation correlations.
            best = (rotated * q.reshape_as(rotated)).sum(1) / ACTIVE
            s = scales.flatten().double()
            counts.update(fit_sum=best.sum().item(), scale_sum=s.sum().item(),
                          fit_energy=best.square().sum().item(), scale_error=(s-best).square().sum().item())
            bucket = result[tag]
            accumulate(bucket["overall"], counts)
            accumulate(bucket["projections"].setdefault(name.split(".")[-2], {}), counts)
            del q, scales
        del rotated, order, negative
        count += 1
        if count == 1 or count % 20 == 0:
            print(f"{count}/{len(rotation.names)} {name} seconds={time.monotonic()-start:.1f}", flush=True)
    return dict(models=result, hf=str(hf), matrices=count, seconds=time.monotonic()-start)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf", type=Path, required=True)
    p.add_argument("--models", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if len({m.stem for m in args.models}) != len(args.models):
        p.error("Model names must be distinct")
    report = run(args.hf, args.models)
    args.output.write_text(json.dumps(report, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
