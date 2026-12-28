"""Compare cached development prefixes to the CPU llama.cpp floating model."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from safetensors.torch import load_file
import torch
from torch.nn import functional as F

from asteria_flux.models.qwen3_5.tokenization_hf import HFTokenizer
from tools.qwen3_5.verify_gguf import compare_logits, read_reference
from .metrics import validate_split


def compare_prefix(ids, logits, ref_ids, ref_logits):
    if len(ids) < 2 or len(ids) != logits.size(0) or list(ids) != list(ref_ids):
        raise ValueError("Expected the same token prefix")
    stats = {k: v for k, v in compare_logits(logits, ref_logits).items() if not isinstance(v, list)}
    labels = torch.tensor(ids[1:], dtype=torch.long)
    return dict(stats, scored=len(labels), cache_nll=F.cross_entropy(logits[:-1], labels).item(),
                reference_nll=F.cross_entropy(ref_logits[:-1], labels).item())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("hf", "data", "teacher", "gguf", "reference", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument("--length", type=int, default=128)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    data_id = validate_split(args.hf, args.data, args.teacher, "dev")
    args.output.mkdir(parents=True, exist_ok=True)
    tok = HFTokenizer(args.hf)
    cached = load_file(args.teacher / "dev.safetensors")
    head = load_file(args.teacher / "head.safetensors")["head"].float()
    results = {}
    with np.load(args.data / "dev.npz") as inputs:
        for domain, batch in inputs.items():
            ids = batch[0, :args.length].tolist()
            prompt = tok.decode(ids, skip_special_tokens=False)
            prefix = args.output / domain
            command = [str(args.reference), str(args.gguf), prompt, str(prefix), str(args.threads)]
            with prefix.with_suffix(".log").open("w") as stream:
                subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
            tokens, reference = read_reference(prefix)
            x = cached[domain][0, :len(ids)].float()
            # The cache stores BF16 hidden states. Match BF16 head output rounding.
            logits = F.linear(x, head).bfloat16().float()
            row = compare_prefix(ids, logits, tokens, reference)
            results[domain] = row
            print(domain, row, flush=True)
    data = dict(gguf=str(args.gguf), input_id=data_id, domains=results)
    (args.output / "check.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
