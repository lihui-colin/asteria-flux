"""Estimate how strongly ADMM changes the initial mask at several penalties."""
import argparse
import json
from pathlib import Path

from safetensors import safe_open
import torch

from asteria_flux.models.qwen3_5.rotation import hadamard
from asteria_flux.quantization.calibration import fit_ternary
from asteria_flux.quantization.ternary import quantize_topk
from .calibrate import relative_mse


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf", type=Path, required=True)
    p.add_argument("--moments", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rows", type=int, default=384)
    args = p.parse_args()
    index = json.loads((args.hf / "model.safetensors.index.json").read_text())["weight_map"]
    probes = [(0, "attn", "linear_attn.in_proj_qkv"), (3, "out", "self_attn.o_proj"),
              (14, "mlp", "mlp.gate_proj"), (23, "attn", "self_attn.q_proj"),
              (31, "down", "mlp.down_proj"), (41, "out", "linear_attn.out_proj"),
              (52, "mlp", "mlp.up_proj"), (63, "down", "mlp.down_proj")]
    trials = [(0, 1., .02)] + [(20, rho, .02) for rho in (.85, 1.5, 3., 7., 15., 30.)]
    trials.extend([(20, .85, .1), (20, .85, .3), (20, .85, .6), (20, 3., .3)])
    results = []
    for layer, group, name in probes:
        key = f"model.language_model.layers.{layer}.{name}.weight"
        with safe_open(args.hf / index[key], framework="pt") as f:
            w = f.get_tensor(key)
            rows = torch.linspace(0, len(w)-1, args.rows).round().long()
            w = hadamard(w[rows].cuda().float(), 1024)
        with safe_open(args.moments / f"{layer:02d}.safetensors", framework="pt") as f:
            h = hadamard(f.get_tensor(group).cuda(), 1024)
        h = hadamard(h.T.contiguous(), 1024)
        energy = ((w @ h)*w).sum()
        top, scales = quantize_topk(w)
        for iterations, penalty, damping in trials:
            q, s = fit_ternary(w, h, iterations=iterations, penalty=penalty, damping=damping)
            error = (q.float().view(-1, 256) * s.float().flatten()[:, None]).view_as(w) - w
            results.append(dict(tensor=key, rows=len(w), iterations=iterations, penalty=penalty,
                                damping=damping, changed=float((top != q).float().mean()),
                                scale_ratio=float(s.float().mean()/scales.float().mean()),
                                calibration_error=relative_mse(w, q, s, h, energy),
                                weight_error=float(error.square().sum()/w.square().sum())))
        args.output.write_text(json.dumps(results, indent=2)+"\n")
        print(f"layer={layer} {name} trials={len(trials)}", flush=True)


if __name__ == "__main__":
    main()
