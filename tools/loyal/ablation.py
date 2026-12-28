"""Compare independent ADMM fits on identical held-out development tokens."""
import argparse
import hashlib
import math
from pathlib import Path
from statistics import fmean

import gguf
import numpy as np
from safetensors import safe_open

from .compare import digest
from .summarize import read, save


def verify_storage(source, new, orders):
    """Compare the two GGUF payloads including packed trits and scale bytes."""
    if source.keys() != new.keys():
        raise ValueError("Different GGUF tensor sets")
    counts = dict(unchanged=0, permuted=0, refitted=0)
    for name, data in source.items():
        actual = new[name]
        if data.shape != actual.shape or data.dtype != actual.dtype:
            raise ValueError(f"Wrong layout for {name}")
        if name.endswith(".ffn_down.weight"):
            if np.array_equal(data, actual):
                raise ValueError(f"Unchanged down projection {name}")
            counts["refitted"] += 1
            continue
        if name.endswith((".ffn_up.weight", ".ffn_gate.weight")):
            expected = data[orders[int(name.split(".")[1])]]
            counts["permuted"] += 1
        else:
            expected = data
            counts["unchanged"] += 1
        if not np.array_equal(expected.view(np.uint8), actual.view(np.uint8)):
            raise ValueError(f"Unexpected weight or scale in {name}")
    if counts["permuted"] != 2 * len(orders) or counts["refitted"] != len(orders):
        raise ValueError("Incomplete SwiGLU projections")
    return counts


def calibration_orders(moments, fit):
    """Rebuild the channel rankings independently using NumPy."""
    params = fit["solver"]
    if params["reorder"] not in {"balanced", "rms"}:
        raise ValueError("Expected a reordered calibration")
    orders = {}
    for row in fit["tensors"]:
        if row["group"] != "down":
            continue
        layer = int(row["name"].split(".")[1])
        with safe_open(moments / f"{layer:02d}.safetensors", framework="pt") as f:
            if f.metadata()["token_id"] != params["moment_token_id"]:
                raise ValueError("Changed moment inputs")
            mean_square = f.get_tensor("down").diagonal().numpy().copy()
        order = np.argsort(-mean_square, kind="stable")
        if params["reorder"] == "balanced":
            groups = len(order) // (params["block"] or 256)
            order = np.concatenate([order[i::groups] for i in range(groups)])
        if hashlib.sha256(order.astype("<i8")).hexdigest() != row["permutation_sha256"]:
            raise ValueError(f"Incorrect order for layer {layer}")
        orders[layer] = order
    return orders


def check_order(root, moments, fit, control, tag):
    orders = calibration_orders(moments, fit)

    def arrays(name):
        return {t.name: t.data for t in gguf.GGUFReader(root / f"{name}.gguf").tensors}
    return verify_storage(arrays(control), arrays(tag), orders)


def compare(runs):
    models, controls, down = {}, {}, {}
    inputs, solvers, projections = set(), set(), set()
    for tag, (fit, dev) in runs.items():
        params, rows = fit["solver"], fit["tensors"]
        if dev["model_sha256"] != fit["sha256"]:
            raise ValueError(f"Different model in validation of {tag}")
        if dev["split"] != "dev" or not math.isfinite(dev["overall"]["kl"]):
            raise ValueError(f"Expected development metrics for {tag}")
        inputs.add((dev["input_id"], dev["overall"]["positions"]))
        solvers.add(tuple(params[k] for k in ("moment_token_id", "iterations", "penalty", "damping")))
        names = frozenset(r["name"] for r in rows)
        if len(rows) != len(names):
            raise ValueError(f"Duplicate projection in {tag}")
        projections.add(names)
        subset = [r for r in rows if r["group"] == "down"]
        if not subset:
            raise ValueError(f"No down projections for {tag}")
        reordered = params["reorder"] != "none"
        if any(reordered != bool(row.get("permutation_sha256") and row.get("moved_channels"))
               for row in subset):
            raise ValueError(f"Inconsistent channel permutation for {tag}")
        top = params["baseline_sha256"]
        if not reordered:
            controls[top] = tag
        down[tag] = {r["name"]: r["after"] for r in subset}
        models[tag] = dict(sha256=fit["sha256"], solver=params, projections=len(rows),
                           before=fmean(r["before"] for r in rows), after=fmean(r["after"] for r in rows),
                           down_before=fmean(r["before"] for r in subset),
                           down_after=fmean(down[tag].values()),
                           moved_channels=sum(r.get("moved_channels", 0) for r in subset),
                           dev=dev["overall"], responses=dev.get("responses", {}).get("overall"))
    if len(inputs) != 1:
        raise ValueError("Runs require identical development inputs")
    if len(solvers) != 1 or len(projections) != 1:
        raise ValueError("Runs require identical calibration and projections")
    for tag, model in models.items():
        ref = controls.get(model["solver"]["baseline_sha256"])
        if ref is None or down[ref].keys() != down[tag].keys():
            raise ValueError(f"Missing matching unpermuted control for {tag}")
        model["control"] = ref
        model["down_improved"] = sum(x < down[ref][k] for k, x in down[tag].items())
        model["kl_delta"] = model["dev"]["kl"] - models[ref]["dev"]["kl"]
    return dict(input_id=inputs.pop()[0], models=models,
                best_dev_kl=min(models, key=lambda key: models[key]["dev"]["kl"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tags", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--moments", type=Path, help="Verify full storage permutations as well")
    args = parser.parse_args()
    runs = {}
    for tag in args.tags:
        fit = read(args.root / f"{tag}.json")
        if len(fit["tensors"]) != 400 or sum(r["group"] == "down" for r in fit["tensors"]) != 64:
            raise ValueError(f"Incomplete Qwen3.8 27B calibration for {tag}")
        if digest(args.root / f"{tag}.gguf") != fit["sha256"]:
            raise ValueError(f"Changed GGUF for {tag}")
        runs[tag] = fit, read(args.root / f"{tag}-dev.json")
    result = compare(runs)
    for tag, row in result["models"].items():
        if args.moments is not None and tag != row["control"]:
            row["storage"] = check_order(args.root, args.moments, runs[tag][0], row["control"], tag)
        print(f"{tag} down MSE {row['down_after']:.6f}, improved {row['down_improved']}/64,"
              f" dev PPL {row['dev']['ppl']:.4f}, KL {row['dev']['kl']:.6f}")
    save(args.output, result)
    print("Lowest development KL", result["best_dev_kl"])


if __name__ == "__main__":
    main()
