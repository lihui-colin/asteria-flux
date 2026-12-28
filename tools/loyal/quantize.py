"""Create a TQ1_0 baseline directly from the local BF16 Qwen checkpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import hashlib
import json
from pathlib import Path
import time

import gguf
import numpy as np
import torch

from asteria_flux.models.qwen3_5 import load_model
from asteria_flux.quantization.ternary import pack_tq1, quantize_topk
from .export import write_student

Q = gguf.GGMLQuantizationType


def encode_endpoint(weight, kind, library, workers=8):
    """Quantize embedding/head in parallel with the pinned ggml implementation."""
    if kind not in (Q.Q2_K, Q.Q3_K) or weight.ndim != 2 or weight.shape[1] % 256:
        raise ValueError("Expected a Q2_K/Q3_K endpoint with complete groups")
    func = ct.CDLL(str(Path(library).resolve())).ggml_quantize_chunk
    func.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int64, ct.c_int64, ct.c_int64, ct.c_void_p]
    func.restype = ct.c_size_t
    values = weight.cpu().float().contiguous().numpy()
    rows, width = values.shape
    block, size = gguf.GGML_QUANT_SIZES[kind]
    packed = np.empty((rows, width // block * size), np.uint8)

    def run(start):
        src, dest = values[start:start+256], packed[start:start+256]
        if not np.isfinite(src).all():
            raise ValueError("Non-finite endpoint values")
        n = func(int(kind), src.ctypes.data, dest.ctypes.data, 0, len(src), width, None)
        if n != dest.nbytes:
            raise ValueError(f"GGML encoded {n} bytes, expected {dest.nbytes}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run, range(0, rows, 256)))
    return packed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf", type=Path, required=True)
    parser.add_argument("--layout", type=Path, required=True, help="Unrotated HF floating conversion")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ggml-base", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rotation", choices=("identity", "independent"), default="independent",
                        help="basis for TQ1_0 weights; independent generates local Hadamard signs")
    parser.add_argument("--block", type=int, default=512)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    start = time.monotonic()
    print("Loading BF16 backbone", flush=True)
    model, audit = load_model(args.hf, format="hf", dtype=torch.bfloat16, device="cpu")
    print(f"Loaded {audit['tensor_count']} parameters in {time.monotonic()-start:.2f}s", flush=True)
    stats = []

    def encode(name, kind, value):
        if (name, kind) in {("token_embd.weight", Q.Q2_K), ("output.weight", Q.Q3_K)}:
            result = encode_endpoint(value, kind, args.ggml_base, args.workers)
            print(f"{name} {kind.name} {time.monotonic()-start:.2f}s", flush=True)
            return result
        if kind != Q.TQ1_0:
            raise ValueError(f"Unexpected {kind.name} matrix {name}")
        q, s = quantize_topk(value)
        data = pack_tq1(q, s)
        restored = q.float() * s.float().repeat_interleave(256, -1)
        stats.append({"name": name, "zero": int((q == 0).sum()), "count": q.numel(),
                      "scale_mean": s.float().mean().item(),
                      "relative_l2": ((restored - value).norm() / value.norm()).item()})
        if len(stats) % 20 == 0:
            print(f"{len(stats)} {name} {time.monotonic()-start:.2f}s", flush=True)
        return data.cpu().numpy()

    write_student(model, args.layout, args.output, name="Asteria T172-0", device=args.device,
                  quantizer=encode, rotation=args.rotation, block=args.block, float_layout=True)
    with args.output.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {"input": audit, "layout": str(args.layout), "rotation": args.rotation,
              "block": args.block if args.rotation == "independent" else None,
              "float_layout": True,
              "file": str(args.output),
              "bytes": args.output.stat().st_size, "sha256": sha, "seconds": time.monotonic()-start,
              "device": args.device, "torch": torch.__version__, "tensors": stats}
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Finished {args.output} sha256={sha} in {report['seconds']:.2f}s")


if __name__ == "__main__":
    main()
