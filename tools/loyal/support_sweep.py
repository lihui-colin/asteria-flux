"""Sweep the nonzero count on BF16 projections before activation-aware fitting."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open
import torch

from asteria_flux.models.qwen3_5 import build_model
from asteria_flux.models.qwen3_5.rotation import hadamard
from asteria_flux.quantization.ternary import ACTIVE, BLOCK_BYTES, GROUP
from .ablation import calibration_orders
from .collect import projections
from .compare import digest
from .summarize import read, save


def sweep_groups(weights):
    """Exact support sizes 1..256 with an independently rounded FP16 scale per group."""
    if weights.ndim != 2 or weights.shape[1] != GROUP or not np.isfinite(weights).all():
        raise ValueError("Expected finite rows of 256 values")
    k = np.arange(1, GROUP + 1)
    ordered = np.abs(weights)
    ordered.sort(axis=1)
    energy = np.einsum("ij,ij->i", ordered, ordered, dtype=np.float64)
    prefix = ordered[:, ::-1].cumsum(axis=1, dtype=np.float64)
    scales = (prefix / k).astype(np.float16).astype(np.float64)
    # For k active trits the minimum squared error is ||w||² - 2s*sum(top-k |w|) + k*s².
    loss = energy[:, None] + scales * (scales * k - 2 * prefix)
    np.maximum(loss, 0, out=loss)
    best = loss.argmin(axis=1)
    return dict(energy=energy.sum(), sse=loss.sum(axis=0),
                adaptive_sse=loss[np.arange(len(best)), best].sum(),
                histogram=np.bincount(best, minlength=GROUP))


def summarize(parts):
    energy = sum(d["energy"] for d in parts)
    if not np.isfinite(energy) or energy <= 0:
        raise ValueError("Expected positive input energy")
    relative = sum(d["sse"] for d in parts) / energy
    histogram = sum(d["histogram"] for d in parts)
    return dict(groups=int(histogram.sum()), squared_norm=float(energy), best_fixed_k=int(relative.argmin()) + 1,
                best_fixed_relative_mse=float(relative.min()), active_relative_mse=float(relative[ACTIVE - 1]),
                adaptive_relative_mse=float(sum(d["adaptive_sse"] for d in parts) / energy),
                relative_mse_by_k=relative.tolist(), adaptive_k_histogram=histogram.tolist())


@torch.inference_mode()
def scan(hf, fit, moments, workers):
    """Use the actual float calibration order. Output row order and post signs preserve SSE."""
    solver = fit["solver"]
    if solver["rotation"] != "independent":
        raise ValueError("Expected a local independent rotation")
    index = read(hf / "model.safetensors.index.json")["weight_map"]
    orders = calibration_orders(moments, fit) if solver["reorder"] != "none" else None
    records, by_group = [], defaultdict(list)
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for layer_id, layer in enumerate(build_model(hf).model.layers):
            for group, names in projections(layer).items():
                for name in names:
                    key = f"model.language_model.layers.{layer_id}.{name}.weight"
                    with safe_open(hf / index[key], framework="pt") as f:
                        value = f.get_tensor(key)
                        if value.dtype != torch.bfloat16:
                            raise ValueError(f"Expected BF16 projection {key}")
                        if group == "down" and orders is not None:
                            value = value.index_select(1, torch.from_numpy(orders[layer_id]))
                        transformed = hadamard(value.float(), solver["block"]).reshape(-1, GROUP).numpy()
                    chunks = (transformed[i:i+4096] for i in range(0, len(transformed), 4096))
                    parts = list(pool.map(sweep_groups, chunks))
                    del transformed, value
                    by_group[group].extend(parts)
                    row = summarize(parts)
                    records.append(dict(name=key, group=group,
                                        **{k: v for k, v in row.items() if not isinstance(v, list)}))
            print(f"Layer {layer_id + 1} projections={len(records)} seconds={time.monotonic()-start:.1f}", flush=True)
    total = summarize([part for values in by_group.values() for part in values])
    if len(records) != len(fit["tensors"]) or sum(row["groups"] for row in records) != total["groups"]:
        raise ValueError("Incomplete projection sweep")
    return dict(solver=solver, active=ACTIVE, group=GROUP, k=list(range(1, GROUP + 1)),
                total=total, families={k: summarize(v) for k, v in by_group.items()}, tensors=records)


def render(report):
    data = {key: report[key] for key in ("active", "group", "k", "total", "families")}
    if (data["group"] != GROUP or data["k"] != list(range(1, GROUP + 1))
            or any(len(row["relative_mse_by_k"]) != GROUP or sum(row["adaptive_k_histogram"]) != row["groups"]
                   for row in (data["total"], *data["families"].values()))):
        raise ValueError("Cannot display an incomplete support sweep")
    data["bytes"] = BLOCK_BYTES
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return Path(__file__).with_suffix(".html").read_text().replace("__SWEEP__", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("hf", "calibration", "moments", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    report = scan(args.hf, read(args.calibration), args.moments, args.workers)
    report["calibration_sha256"] = digest(args.calibration)
    save(args.output, report)
    args.output.with_suffix(".html").write_text(render(report))
    print("Minimum fixed-cardinality weight error at", report["total"]["best_fixed_k"])


if __name__ == "__main__":
    main()
