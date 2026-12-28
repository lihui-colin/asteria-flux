"""Fit fixed-cardinality masks on BF16 activation moments and export a GGUF."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import gguf
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

from asteria_flux.models.qwen3_5 import build_model
from asteria_flux.models.qwen3_5.gguf_loading import audit_gguf
from asteria_flux.models.qwen3_5.rotation import PostRotation, hadamard, independent_rotation
from asteria_flux.quantization.calibration import fit_ternary
from asteria_flux.quantization.ternary import ACTIVE, GROUP, pack_tq1, quantize_topk
from .collect import projections
from .export import to_ggml, write_gguf


def calibration_rotation(reader, mode, block):
    """Only accept a baseline generated in this run's input basis."""
    stored = PostRotation.from_reader(reader)
    if mode == "identity" and stored is None:
        return None
    if mode == "independent" and stored is not None:
        local = independent_rotation(reader, block=block)
        if (stored.block == local.block and stored.names == local.names
                and stored.signs.keys() == local.signs.keys()
                and all(torch.equal(stored.signs[n], v) for n, v in local.signs.items())):
            return local
    raise ValueError(f"Baseline rotation does not match {mode} calibration")


def channel_order(moment, mode, block):
    """Rank SwiGLU neurons by BF16 mean square, grouping or spreading outliers."""
    if mode == "none":
        return None
    diagonal = moment.diagonal()
    if (mode not in {"rms", "balanced"} or moment.shape != (diagonal.numel(),) * 2
            or block <= 0 or len(diagonal) % block or not torch.isfinite(diagonal).all()):
        raise ValueError("Invalid channel reordering inputs")
    order = diagonal.argsort(descending=True, stable=True)
    if mode == "balanced":
        # Consecutive ranks go to different Hadamard blocks.
        order = order.reshape(block, -1).T.contiguous().flatten()
    return order


def permute_ffn(value, name, order):
    """Absorb the same permutation on both sides of the pointwise SwiGLU."""
    if order is None:
        return value
    if name in {"mlp.gate_proj", "mlp.up_proj"}:
        return value.index_select(0, order)
    if name == "mlp.down_proj":
        return value.index_select(1, order)
    if name == "down_moment":
        return value.index_select(0, order).index_select(1, order)
    raise ValueError(f"Unsupported SwiGLU tensor: {name}")


def relative_mse(w, q, s, h, energy):
    diff = (q.float().view(-1, 256) * s.float().flatten()[:, None]).view_as(w) - w
    return float(((diff @ h) * diff).sum()/energy)


def transform_moment(moment, transform, config):
    """Move an input covariance into the GGML column order when needed."""
    if transform != "v_columns":
        return moment
    columns = to_ggml(moment, transform, config)
    return to_ggml(columns.T.contiguous(), transform, config).T.contiguous()


def fit_projection(raw, moment, mapping, config, rotation, profile):
    """Fit in the input basis, then tile GGML output rows of codes and gains together."""
    transform = mapping.transform
    if rotation is not None:
        if transform == "v_columns" or mapping.source not in rotation.names:
            raise ValueError(f"Inconsistent rotation mapping for {mapping.source}")
        # D cancels between the weight and the matching activation. Apply it
        # to the fitted trits only. Inputs and weights both use grouped V.
        w = hadamard(raw, rotation.block)
        h = hadamard(moment, rotation.block)
        h = hadamard(h.T.contiguous(), rotation.block)
    elif transform == "v_columns":
        # TQ groups follow the tiled columns here, so permute before fitting.
        w = to_ggml(raw, transform, config)
        h = transform_moment(moment, transform, config)
    else:
        w, h = raw, moment
    q, s = fit_ternary(w, h, **profile)
    initial, scales = quantize_topk(w, profile.get("active", ACTIVE))
    energy = ((w @ h) * w).sum()
    stats = {"name": mapping.source, "before": relative_mse(w, initial, scales, h, energy),
             "after": relative_mse(w, q, s, h, energy),
             "changed": (initial != q).float().mean().item(),
             "mean_scale_ratio": float(s.float().mean() / scales.float().mean())}
    if transform != "v_columns":
        q = to_ggml(q, transform, config)
        s = to_ggml(s, transform, config)
    if rotation is not None:
        q = q * rotation.signs[q.size(1)].to(q)
    return pack_tq1(q, s).cpu(), stats


def merge(reader, directory, output, name):
    cache = {}
    layer_id = None

    def encode(tensor):
        nonlocal cache, layer_id
        if tensor.tensor_type != gguf.GGMLQuantizationType.TQ1_0:
            # Use the student's own endpoints and high precision tensors.
            return tensor.data
        i = int(tensor.name.split(".")[1])
        if i != layer_id:
            cache = load_file(directory / f"{i:02d}.safetensors")
            layer_id = i
        return cache[tensor.name].numpy()

    write_gguf(reader, output, name, encode)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf", type=Path, required=True)
    p.add_argument("--moments", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True, help="Own BF16 -> top-172 export")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--active", type=int, default=ACTIVE, help="Nonzeros per TQ1_0 block for a calibration control")
    p.add_argument("--penalty", type=float, default=.85)
    p.add_argument("--damping", type=float, default=.02)
    p.add_argument("--fixed-topk", action="store_true", help="Keep exact baseline trits, requires --iterations 0")
    p.add_argument("--rotation", choices=("identity", "independent"), default="independent",
                   help="basis used for calibration; independent uses locally generated signs")
    p.add_argument("--block", type=int, default=512)
    p.add_argument("--reorder", choices=("none", "rms", "balanced"), default="none",
                   help="Absorb an activation-ranked channel permutation into each SwiGLU")
    p.add_argument("--merge-only", action="store_true")
    args = p.parse_args()
    if not 1 <= args.active <= GROUP or (args.fixed_topk and args.active != ACTIVE):
        p.error("Expected 1..256 nonzeros. --fixed-topk requires the original support size")
    start = time.monotonic()
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if not args.merge_only:
        torch.cuda.set_device(rank)
    directory = args.output.with_suffix(".layers")
    directory.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    reader = gguf.GGUFReader(str(args.baseline))
    model = build_model(args.hf)
    rot = calibration_rotation(reader, args.rotation, args.block)
    mappings, _ = audit_gguf(reader, model)
    by_name = {m.target: m for m in mappings}
    index = json.loads((args.hf / "model.safetensors.index.json").read_text())["weight_map"]
    profile = {"penalty": args.penalty, "damping": args.damping, "iterations": args.iterations}
    if args.active != ACTIVE:
        # Keep the original signature for the unchanged 172-trit baseline.
        profile["active"] = args.active
    if args.fixed_topk:
        if args.iterations or args.reorder != "none":
            p.error("--fixed-topk requires --iterations 0 and --reorder none")
        profile["fixed_topk"] = True
    with args.baseline.open("rb") as stream:
        baseline_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    with safe_open(args.moments / "00.safetensors", framework="pt") as first:
        token_id = first.metadata()["token_id"]
    run_profile = {**profile, "rotation": args.rotation, "block": rot.block if rot else None,
                   "reorder": args.reorder, "baseline_sha256": baseline_sha,
                   "moment_token_id": token_id, "version": 2}
    signature = hashlib.sha256(json.dumps(run_profile, sort_keys=True).encode())
    signature.update((args.hf / "model.safetensors.index.json").read_bytes())
    signature.update((args.hf / "config.json").read_bytes())
    run_id = signature.hexdigest()
    for i, layer in enumerate(model.model.layers):
        path = directory / f"{i:02d}.safetensors"
        if i % world != rank:
            continue
        if path.exists():
            with safe_open(path, framework="pt") as cached:
                if cached.metadata()["run_id"] != run_id:
                    raise ValueError(f"Stale fitted layer: {path}")
            continue
        if args.merge_only:
            raise FileNotFoundError(path)
        layer_start = time.monotonic()
        stats, packed = [], {}
        with safe_open(args.moments / path.name, framework="pt") as source_moments:
            if source_moments.metadata()["token_id"] != token_id:
                raise ValueError(f"Inconsistent calibration tokens at layer {i}")
            moments = {k: source_moments.get_tensor(k) for k in source_moments.keys()}
        order = channel_order(moments["down"], args.reorder, rot.block if rot else 256)
        if order is not None:
            order_sha = hashlib.sha256(order.numpy().tobytes()).hexdigest()
            order = order.cuda()
        for group, names in projections(layer).items():
            h = moments[group].cuda().float()
            if group == "down":
                h = permute_ffn(h, "down_moment", order)
            for suffix in names:
                target = f"model.layers.{i}.{suffix}.weight"
                m = by_name[target]
                source = target.replace("model.layers.", "model.language_model.layers.")
                with safe_open(args.hf / index[source], framework="pt") as f:
                    raw = f.get_tensor(source).cuda().float()
                if group in {"mlp", "down"}:
                    raw = permute_ffn(raw, suffix, order)
                packed[m.source], record = fit_projection(raw, h, m, model.config, rot, profile)
                if order is not None and group == "down":
                    record["permutation_sha256"] = order_sha
                    record["moved_channels"] = int((order != torch.arange(len(order), device=order.device)).sum())
                stats.append({**record, "group": group})
                del raw
            del h
        del moments
        tmp = path.with_suffix(".tmp")
        save_file(packed, tmp, metadata={"run_id": run_id})
        path.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n")
        tmp.replace(path)
        print(f"rank={rank} layer={i} latency={time.monotonic()-layer_start:.2f}s "
              f"elapsed={time.monotonic()-start:.1f}s " +
              " ".join(f"{s['group']}={s['before']:.4g}->{s['after']:.4g}" for s in stats), flush=True)
    if world == 1:
        merge(reader, directory, args.output, f"Asteria T{args.active}-A")
        with args.output.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        records = [row for file in sorted(directory.glob("*.json")) for row in json.loads(file.read_text())]
        args.output.with_suffix(".json").write_text(json.dumps(
            {"solver": run_profile, "run_id": run_id, "sha256": sha, "tensors": records}, indent=2) + "\n")
        print(f"Finished {args.output} SHA256 {sha}")
    else:
        print("Run one process with --merge-only after all ranks finish.")


if __name__ == "__main__":
    main()
