"""Cache normalized BF16 hidden states so distillation can use the full vocabulary."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from asteria_flux.models.qwen3_5 import load_model
from asteria_flux.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding
from .batch_schedule import add_schedule_args, coverage_for_args, validate_schedule_args
from .compare import digest
from .forward import enable_fast_prefill


def source_id(hf, ids):
    h = hashlib.sha256()
    for file in ("config.json", "model.safetensors.index.json"):
        h.update((hf / file).read_bytes())
    h.update(ids.tobytes())
    return h.hexdigest()


def save(path, arrays, key):
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    save_file(arrays, tmp, metadata={"input_id": key})
    tmp.replace(path)


def place_backbone(model, device):
    """Keep the embedding table and the uncached output head on the host."""
    model.model.layers.to(device=device)
    model.model.norm.to(device=device)
    # Match the regular HF loader's device when computing rotary frequencies.
    model.model.rotary_emb = Qwen3_5TextRotaryEmbedding(model.config, device=device)


def teacher_hidden(model, ids):
    target = model.model.norm.weight.device
    table = model.model.embed_tokens
    tokens = torch.tensor(ids, dtype=torch.long, device=table.weight.device)
    if tokens.device == target:
        return model.model(tokens).last_hidden_state
    return model.model(inputs_embeds=table(tokens).to(target)).last_hidden_state


def bf16_digests(hf):
    weights = json.loads((hf / "model.safetensors.index.json").read_text())["weight_map"]
    return {name: digest(hf / name) for name in sorted(set(weights.values()))}


class FocusReuse:
    """Reuse audited, position-matched BF16 rows only for single-sequence prefill."""

    def __init__(self, root, hf, train, head, shard_size):
        report = json.loads((root / "focus-cache-check.json").read_text())["teacher-focus"]
        self.cache = root / "teacher-focus"
        self.ids = np.load(root / "focus" / "train.npy", mmap_mode="r")
        self.key = source_id(hf, self.ids)
        if (not report["all_ids_match"] or self.key != report["teacher_id"]
                or self.ids.shape != train.shape or train.dtype != self.ids.dtype
                or report["train_tokens_sha256"] != hashlib.sha256(self.ids).hexdigest()
                or report.get("shard_size") != shard_size):
            raise ValueError("Unexpected source training inputs or shard size")
        if (head.dtype != torch.bfloat16
                or hashlib.sha256(head.cpu().contiguous().view(torch.uint8).numpy()).hexdigest()
                != report["shared"]["head_data_sha256"]):
            raise ValueError("Teacher head differs from audited source")
        if report.get("bf16_sha256") != bf16_digests(hf):
            raise ValueError("BF16 weights differ from audited source")
        self.shards = report["shard_sha256"]
        self.width = head.shape[1]

    def hidden(self, start, ids, forward):
        old = self.ids[start:start+len(ids)]
        matched = np.flatnonzero((ids == old).all(axis=1))
        if not len(matched):
            return forward(ids), 0
        path = self.cache / f"{start:06d}.safetensors"
        if self.shards.get(path.name) != digest(path):
            raise ValueError(f"Changed teacher shard at {path}")
        with safe_open(path, framework="pt") as f:
            hidden = f.get_tensor("hidden")
            if (f.metadata()["input_id"] != self.key or not np.array_equal(f.get_tensor("ids").numpy(), old)
                    or hidden.dtype != torch.bfloat16 or hidden.shape != (*ids.shape, self.width)
                    or not hidden.isfinite().all()):
                raise ValueError(f"Invalid teacher shard at {path}")
            # The first matching row must also agree with a fresh BF16 forward pass.
            first = matched[0]
            fresh = forward(ids[first:first+1])
            if not torch.equal(fresh, hidden[first:first+1]):
                raise ValueError(f"Teacher witness mismatch at {path} row {first}")
            changed = np.flatnonzero((ids != old).any(axis=1))
            result = hidden.clone()
            result[first:first+1] = fresh
            if len(changed):
                result[changed] = forward(ids[changed])
            return result, len(matched) - 1


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--shard-size", type=int, default=16)
    p.add_argument("--limit", type=int)
    add_schedule_args(p)
    p.add_argument("--reuse-focus", type=Path,
                   help="Audited specialization directory with cached BF16 training rows (batch 1 only)")
    p.add_argument("--cpu-vocabulary", action="store_true",
                   help="Leave the BF16 token embedding and output head in CPU memory")
    args = p.parse_args()
    validate_schedule_args(p, args, incompatible=args.limit is not None or args.reuse_focus is not None)
    if args.reuse_focus:
        if args.batch != 1:
            p.error("--reuse-focus requires --batch 1")
        if (args.reuse_focus / "teacher-focus").resolve() == args.output.resolve():
            p.error("Use a separate output directory for --reuse-focus")
    rank, world = int(os.getenv("LOCAL_RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    torch.cuda.set_device(rank)
    begin = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    train = np.load(args.data / "train.npy", mmap_mode="r")
    plan = coverage_for_args(args, args.data, train)
    starts = plan["shard_starts"] if plan else range(0, len(train[:args.limit]), args.shard_size)
    if plan and rank == 0:
        print(f"scheduled teacher shards={len(starts)} rows={plan['cached_rows']} through={args.through_step}",
              flush=True)
    key = source_id(args.hf, train)
    print(f"rank={rank}/{world} loading {args.hf} input_id={key}", flush=True)
    device = "cpu" if args.cpu_vocabulary else "cuda"
    model, audit = load_model(args.hf, format="hf", device=device, dtype=torch.bfloat16)
    if args.cpu_vocabulary:
        place_backbone(model, "cuda")
    model.requires_grad_(False)
    enable_fast_prefill(model)
    print(f"rank={rank} loaded {audit['tensor_count']} tensors in {time.monotonic()-begin:.1f}s", flush=True)
    source = None
    if args.reuse_focus:
        source = FocusReuse(args.reuse_focus, args.hf, train, model.lm_head.weight, args.shard_size)
        print(f"rank={rank} verified source={source.key} path={args.reuse_focus}", flush=True)

    def forward(ids):
        values = []
        for i in range(0, len(ids), args.batch):
            h = teacher_hidden(model, ids[i:i+args.batch])
            if not h.isfinite().all():
                raise ValueError("Nonfinite teacher hidden state")
            values.append(h.cpu())
        return torch.cat(values)

    if rank == 0:
        save(args.output / "head.safetensors", {"head": model.lm_head.weight.cpu()}, key)
    for i, split in enumerate(("dev", "test")):
        if i % world == rank:
            with np.load(args.data / f"{split}.npz") as ids:
                save(args.output / f"{split}.safetensors",
                     {k: forward(v) for k, v in ids.items()}, source_id(args.hf, np.concatenate(list(ids.values()))))
            print(f"rank={rank} {split} cached, {time.monotonic()-begin:.1f}s", flush=True)
    trained = 0
    start = time.monotonic()
    for i in starts[rank::world]:
        path = args.output / f"{i:06d}.safetensors"
        if path.exists():
            with safe_open(path, framework="pt") as f:
                if f.metadata()["input_id"] != key:
                    raise ValueError(f"Unexpected teacher data at {path}")
            continue
        rows = train[i:i+args.shard_size]
        hidden, reused = source.hidden(i, rows, forward) if source else (forward(rows), 0)
        save(path, {"hidden": hidden, "ids": torch.tensor(train[i:i+len(hidden)])}, key)
        trained += (hidden.size(0) - reused) * hidden.size(1)
        print(f"rank={rank} start={i} tokens={trained} tps={trained/(time.monotonic()-start):.1f} "
              f"seconds={time.monotonic()-begin:.1f} peak_gib={torch.cuda.max_memory_allocated()/2**30:.2f} "
              f"reused_rows={reused} computed_rows={len(hidden)-reused}",
              flush=True)


if __name__ == "__main__":
    main()
