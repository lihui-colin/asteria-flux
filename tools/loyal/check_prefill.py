"""Distinguish numerical drift from causal leakage on a cached BF16 prefix."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch

from asteria_flux.models.qwen3_5 import load_model
from tools.qwen3_5.verify_gguf import compare_logits, read_reference
from .forward import enable_fast_prefill
from .metrics import validate_split


def perturb_suffix(ids, prefix):
    if not 0 < prefix < ids.size(1):
        raise ValueError("Use a proper prefix")
    alternate = ids.clone()
    alternate[:, prefix:] = ids[:, prefix:].flip(1)
    return alternate


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("hf", "data", "teacher", "reference", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--domain", default="tools")
    args = parser.parse_args()
    data_id = validate_split(args.hf, args.data, args.teacher, "dev")
    tokens, ref = read_reference(args.reference)
    n = len(tokens)
    with np.load(args.data / "dev.npz") as data:
        ids = torch.tensor(data[args.domain], device="cuda", dtype=torch.long)
    if ids[0, :n].tolist() != tokens:
        raise ValueError("Reference differs from the cached inputs")
    model, _ = load_model(args.hf, format="hf", device="cuda", dtype=torch.bfloat16)
    model.requires_grad_(False)

    def head(x):
        return model.lm_head(x[0, :n].contiguous()).float().cpu()

    def logits(input_ids):
        return head(model.model(input_ids).last_hidden_state)

    short = ids[:1, :n].contiguous()
    cache = head(load_file(args.teacher / "dev.safetensors")[args.domain].cuda())
    eager = logits(short)
    enable_fast_prefill(model)
    fast = logits(short)
    long = logits(ids)
    alternate = perturb_suffix(ids, n)
    flipped = logits(alternate)
    rows = {}
    for label, x, base in (("cache_vs_cpp", cache, ref), ("eager_vs_cpp", eager, ref),
                           ("fast_vs_eager", fast, eager), ("long_vs_short", long, fast),
                           ("long_vs_cache", long, cache), ("alter_future", flipped, long)):
        data = compare_logits(x, base)
        data["worst_index"] = int(np.argmax(data["per_token_kl"]))
        rows[label] = {k: v for k, v in data.items() if not isinstance(v, list)}
        print(label, rows[label], flush=True)
    result = dict(input_id=data_id, domain=args.domain, prefix=n, shape=list(ids.shape),
                  changed_tokens=int((ids != alternate).sum()), results=rows)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if not torch.equal(flipped, long):
        raise ValueError("Investigate a possible future-token dependency")


if __name__ == "__main__":
    main()
