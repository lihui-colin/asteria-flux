"""Collect input second moments for the four groups of decoder projections."""
import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
from safetensors.torch import save_file
import torch

from asteria_flux.models.qwen3_5 import load_model
from .forward import enable_fast_prefill


def projections(layer):
    if layer.block_type == "linear_attention":
        front = ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"]
        back = ["linear_attn.out_proj"]
    else:
        front = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]
        back = ["self_attn.o_proj"]
    return {"attn": front, "out": back, "mlp": ["mlp.gate_proj", "mlp.up_proj"],
            "down": ["mlp.down_proj"]}


def moments(x):
    x = x.flatten(0, -2).contiguous()
    return torch.mm(x.T, x, out_dtype=torch.float32)


@torch.no_grad()
def collect_layer(layer, x, rotary, batch, hidden_only=False):
    stats = {}
    hooks = []

    def capture(name):
        def hook(module, inputs):
            h = moments(inputs[0])
            if name in stats:
                stats[name].add_(h)
            else:
                stats[name] = h
        return hook

    if not hidden_only:
        for group, projections_in_group in projections(layer).items():
            module = layer.get_submodule(projections_in_group[0])
            hooks.append(module.register_forward_pre_hook(capture(group)))
    pos = torch.arange(x.size(1), device=x.device)[None]
    embeddings = rotary(x, pos)
    try:
        for chunk in x.split(batch):
            chunk.copy_(layer(chunk, embeddings, None, None))
    finally:
        for hook in hooks:
            hook.remove()
    for h in stats.values():
        h.div_(x.shape[0] * x.shape[1])
        if not torch.isfinite(h).all():
            raise ValueError("Invalid activation moment")
    return stats


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf", type=Path, required=True)
    p.add_argument("--tokens", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--hidden-only", action="store_true", help="Save layer inputs instead of moments")
    p.add_argument("--length", type=int, default=2048)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--layers", type=int, default=64)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    ids = np.load(args.tokens, mmap_mode="r")[args.offset:args.offset + args.count, :args.length]
    if args.offset < 0 or ids.shape != (args.count, args.length):
        raise ValueError("Missing requested training sequences")
    key = hashlib.sha256(ids.tobytes()).hexdigest()
    start = time.monotonic()
    backbone, _ = load_model(args.hf, format="hf", device="cpu", dtype=torch.bfloat16)
    backbone.requires_grad_(False)
    enable_fast_prefill(backbone)
    print(f"Loaded teacher {time.monotonic()-start:.1f}s, tokens={ids.size} id={key}", flush=True)
    model = backbone.model
    x = model.embed_tokens.cuda()(torch.tensor(ids, device="cuda", dtype=torch.long))
    rotary = model.rotary_emb.cuda()
    for i, layer in enumerate(model.layers[:args.layers]):
        inputs = x.cpu() if args.hidden_only else None
        stats = collect_layer(layer.cuda(), x, rotary, args.batch, args.hidden_only)
        if args.hidden_only:
            stats = {"hidden": inputs}
            del inputs
        layer.cpu()
        path = args.output / f"{i:02d}.safetensors"
        tmp = path.with_suffix(".tmp")
        save_file({k: v.cpu() for k, v in stats.items()}, tmp, metadata={"token_id": key})
        tmp.replace(path)
        del stats
        print(f"layer={i} seconds={time.monotonic()-start:.1f} rms={x.float().square().mean().sqrt():.4f} "
              f"peak_gib={torch.cuda.max_memory_allocated()/2**30:.2f}", flush=True)


if __name__ == "__main__":
    main()
