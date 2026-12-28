"""Layer-local reconstruction on teacher activations."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time

import gguf
from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torch import nn
from torch.nn import functional as F

from asteria_flux.models.qwen3_5 import load_model
from asteria_flux.models.qwen3_5.rotation import PostRotation, hadamard
from asteria_flux.quantization.student import TernaryLinear
from asteria_flux.quantization.ternary import ACTIVE, GROUP, pack_tq1
from .calibrate import merge
from .compare import digest
from .export import to_ggml
from .forward import enable_fast_prefill


class SwapLinear(nn.Module):
    """Learn an equal number of removals and insertions close to the cutoff."""

    def __init__(self, linear, weight, count):
        super().__init__()
        if not 0 < count <= GROUP - ACTIVE:
            raise ValueError("Invalid candidate count")
        self.count = count
        self.block = linear.block
        self.log_scale = linear.log_scale
        with torch.no_grad():
            w = hadamard(weight.float(), self.block).reshape(-1, GROUP)
            q = linear.codes.view_as(w)
            if (q.count_nonzero(-1) != ACTIVE).any() or (q*w < 0).any():
                raise ValueError("Expected fixed-cardinality codes with teacher signs")
            remove = w.abs().masked_fill(q == 0, torch.inf).topk(count, largest=False).indices
            add = w.abs().masked_fill(q != 0, -torch.inf).topk(count).indices
            indices = torch.cat((remove, add), -1)
            signs = torch.where(w.gather(1, indices) < 0, -1., 1.)
            # Preserve even the chosen signs of exactly zero-valued weights.
            signs[:, :count] = q.gather(1, remove)
            self.register_buffer("signs", signs)
            self.register_buffer("indices", indices)
            self.register_buffer("base", linear.codes)
            margin = (torch.arange(count, device=q.device) + .5) * .02
            self.scores = nn.Parameter(torch.cat((margin, -margin)).repeat(len(q), 1))

    def _codes(self, dtype):
        indices = self.scores.topk(self.count, sorted=False).indices
        active = torch.zeros_like(self.scores).scatter_(1, indices, 1.)
        # A hard top-k in the forward pass and a straight-through derivative.
        gates = active + (self.scores - self.scores.detach())
        codes = self.base.view(-1, GROUP).to(dtype)
        return codes.scatter_(1, self.indices, (gates * self.signs).to(dtype))

    def forward(self, x):
        scales = self.log_scale.exp().half().to(x.dtype)
        weight = self._codes(x.dtype) * scales.view(-1, 1)
        return F.linear(hadamard(x, self.block), weight.view_as(self.base))

    @torch.no_grad()
    def freeze(self):
        codes = self._codes(torch.float32).view_as(self.base).to(torch.int8)
        module = TernaryLinear(codes, self.log_scale.exp(), self.block)
        module.log_scale = self.log_scale
        return module


def residuals(layer, x, embeddings):
    normed = layer.input_layernorm(x)
    if layer.block_type == "linear_attention":
        attn = layer.linear_attn(normed)
    else:
        causal = None
        if not layer.self_attn.use_sdpa:
            causal = x.new_full((x.size(1), x.size(1)), torch.finfo(x.dtype).min).triu_(1)
        attn = layer.self_attn(normed, embeddings, causal)
    mlp = layer.mlp(layer.post_attention_layernorm(x + attn))
    return attn, mlp


def _loss(predicted, targets):
    def relative(x, y):
        energy = y.square().mean(-1)
        return ((x-y).square().mean(-1) / energy.clamp_min(1e-12)).mean()

    a, b = (v.float() for v in predicted)
    t, u = (v.float() for v in targets)
    attn, mlp, joint = relative(a, t), relative(b, u), relative(a + b, t + u)
    return {"loss": .25*attn + .25*mlp + .5*joint, "attn": attn, "mlp": mlp, "joint": joint}


def _harden(layer):
    for key, module in list(layer.named_modules()):
        if isinstance(module, SwapLinear):
            layer.set_submodule(key, module.freeze())


def fit_layer(teacher, initial, x, rotary, *, steps, batch, holdout, lr, candidates, mask_lr=.0015,
              seed=38):
    """Keep the best layer on separate sequences, with the input layer as fallback."""
    n = x.size(0) - holdout
    if not (steps > 0 and holdout > 0 and 0 < batch <= n and n % batch == 0):
        raise ValueError("Expected complete training batches and nonempty holdout")
    layer = copy.deepcopy(initial)
    with torch.no_grad():
        emb = rotary(x, torch.arange(x.size(1), device=x.device)[None])
        targets = torch.empty_like(x), torch.empty_like(x)
        for start in range(0, len(x), batch):
            sl = slice(start, start + batch)
            a, b = residuals(teacher, x[sl], emb)
            targets[0][sl].copy_(a)
            targets[1][sl].copy_(b)

    def score(indices):
        return _loss(residuals(layer, x[indices], emb), (targets[0][indices], targets[1][indices]))

    @torch.no_grad()
    def evaluate(step):
        row = {}
        for start in range(n, len(x), batch):
            count = min(batch, len(x) - start)
            values = score(slice(start, start + count))
            for key, value in values.items():
                row[key] = row.get(key, 0.) + float(value)*count/holdout
        return dict(step=step, **row)

    first = best = evaluate(0)
    selected = initial
    history = []
    if candidates:
        for key, m in list(layer.named_modules()):
            if isinstance(m, TernaryLinear):
                weight = teacher.get_submodule(key).weight
                layer.set_submodule(key, SwapLinear(m, weight, candidates))
    groups = [{"params": [p for k, p in layer.named_parameters() if k.endswith(".log_scale")],
               "rate": lr}]
    if candidates:
        groups.append({"params": [m.scores for m in layer.modules() if isinstance(m, SwapLinear)],
                       "rate": mask_lr})
    optimizer = torch.optim.AdamW(groups, betas=(.9, .98), eps=1e-10, weight_decay=0., fused=x.is_cuda)
    generator = torch.Generator().manual_seed(seed)
    for i in range(steps):
        if i % (n//batch) == 0:
            order = iter(torch.randperm(n, generator=generator).reshape(-1, batch).to(x.device))
        if candidates and i == steps*2//3:
            _harden(layer)
        for g in optimizer.param_groups:
            g["lr"] = g["rate"] * min(1., (i+1)/4) * (.55 + .45*math.cos(math.pi*i/steps))
        optimizer.zero_grad(set_to_none=True)
        loss = score(next(order))["loss"]
        loss.backward()
        optimizer.step()
        if (i+1) % max(steps//4, 1) == 0 or i+1 == steps:
            row = evaluate(i+1)
            if not math.isfinite(row["loss"]):
                raise FloatingPointError("Nonfinite layer reconstruction")
            history.append(row)
            if row["loss"] < best["loss"]:
                selected = copy.deepcopy(layer)
                _harden(selected)
                best = row
    return selected, {"initial": first, "selected": best, "history": history}


@torch.no_grad()
def _serialize(i, layer, initial, mappings, config, rotation):
    payload = {}
    changed, size = 0, 0
    for key, projection in layer.named_modules():
        if not isinstance(projection, TernaryLinear):
            continue
        mapping = mappings[f"model.layers.{i}.{key}.weight"]
        q = projection.codes
        changed += int((q != initial.get_submodule(key).codes).sum())
        size += q.numel()
        q = to_ggml(q, mapping["transform"], config)
        scales = to_ggml(projection.stored_scales(), mapping["transform"], config)
        q = q * rotation.signs[q.size(1)].to(q)
        payload[mapping["source"]] = pack_tq1(q, scales).cpu()
    return payload, changed/size


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("hf", "gguf", "hidden", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--dequant-library", type=Path)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--holdout", type=int, default=8)
    p.add_argument("--lr", type=float, default=.006)
    p.add_argument("--candidates", type=int, default=0)
    p.add_argument("--mask-lr", type=float, default=.0015)
    p.add_argument("--layers", nargs="+", type=int)
    p.add_argument("--merge-only", action="store_true")
    args = p.parse_args()
    rank, world = int(os.getenv("LOCAL_RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    torch.cuda.set_device(rank)
    start = time.monotonic()
    folder = args.output.with_suffix(".layers")
    folder.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    options = {key: getattr(args, key) for key in ("steps", "batch", "holdout", "lr",
                                                  "candidates", "mask_lr")}
    with safe_open(args.hidden / "00.safetensors", framework="pt") as f:
        token_id = f.metadata()["token_id"]
    profile = dict(options, token_id=token_id, source_sha256=digest(args.gguf))
    run_id = hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()
    print(f"rank={rank}/{world} {profile}", flush=True)
    reader = gguf.GGUFReader(str(args.gguf))
    rotation = PostRotation.from_reader(reader)
    total_layers = 1 + max(int(t.split(".")[1]) for t in rotation.names)
    if not args.merge_only:
        teacher, _ = load_model(args.hf, format="hf", device="cpu", dtype=torch.bfloat16)
        teacher.requires_grad_(False)
        student, audit = load_model(args.gguf, dtype=torch.bfloat16, device="cuda",
                                    trainable_scales=True, dequant_library=args.dequant_library)
        enable_fast_prefill(teacher)
        enable_fast_prefill(student)
        mappings = {r["target"]: r for r in audit["tensors"]}
        print(f"rank={rank} loaded {time.monotonic()-start:.2f}s", flush=True)
    for i in range(total_layers):
        if i % world != rank or (args.layers and i not in args.layers):
            continue
        path = folder / f"{i:02d}.safetensors"
        if path.exists():
            with safe_open(path, framework="pt") as f:
                if f.metadata()["run_id"] != run_id:
                    raise ValueError(f"Stale reconstruction at {path}")
            continue
        if args.merge_only:
            raise FileNotFoundError(path)
        begin = time.monotonic()
        with safe_open(args.hidden / path.name, framework="pt") as f:
            if f.metadata()["token_id"] != token_id:
                raise ValueError("Inconsistent layer inputs")
            x = f.get_tensor("hidden").cuda()
        initial = student.model.layers[i]
        block = teacher.model.layers[i].cuda()
        trained, row = fit_layer(block, initial, x, student.model.rotary_emb, **options)
        block.cpu()
        packed, fraction = _serialize(i, trained, initial, mappings, student.config, rotation)
        row.update(layer=i, fraction_changed=fraction, seconds=time.monotonic()-begin,
                   peak_gib=torch.cuda.max_memory_allocated()/2**30)
        path.with_suffix(".json").write_text(json.dumps(row, indent=2) + "\n")
        tmp = path.with_suffix(".tmp")
        save_file(packed, tmp, metadata={"run_id": run_id})
        tmp.replace(path)
        print(f"rank={rank} layer={i} seconds={row['seconds']:.2f} peak_gib={row['peak_gib']:.2f} "
              f"loss={row['initial']['loss']:.6f}->{row['selected']['loss']:.6f} "
              f"changed={fraction:.5f} step={row['selected']['step']}", flush=True)
        del trained, packed, x
    if world == 1 and not args.layers:
        merge(reader, folder, args.output, "Asteria T172-R")
        records = [json.loads(path.read_text()) for path in sorted(folder.glob("*.json"))]
        report = dict(profile, run_id=run_id, sha256=digest(args.output), layers=records)
        args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"Published {args.output} in {time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
