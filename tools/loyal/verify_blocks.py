"""Stream all GGUF weights through GGML and gguf-py, checking TQ1 bytes independently."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import gguf
import numpy as np
import torch

from asteria_flux.models.qwen3_5.gguf_loading import NativeDequantizer
from asteria_flux.quantization.ternary import ACTIVE, GROUP, pack_tq1, unpack_tq1
from .compare import digest


@torch.inference_mode()
def verify_tensor(tensor, native, *, chunk=4*1024*1024, active=ACTIVE):
    kind = tensor.tensor_type
    block, size = gguf.GGML_QUANT_SIZES[kind]
    raw = tensor.data.view(np.uint8).reshape(-1, size)
    if chunk < block or len(raw)*block != tensor.n_elements or raw.nbytes != tensor.n_bytes:
        raise ValueError(f"Invalid block count or chunk size at {tensor.name}")
    step = chunk // block
    for start in range(0, len(raw), step):
        data = raw[start:start+step]
        label = f"{tensor.name} at element {start*block}"
        if kind.name == "TQ1_0":
            encoded = torch.from_numpy(data.copy())
            q, s = unpack_tq1(encoded)
            if not torch.isfinite(s).all() or (s <= 0).any():
                raise ValueError(f"Invalid scale in {label}")
            if (q.count_nonzero(1) != active).any() or not torch.equal(pack_tq1(q, s), encoded):
                raise ValueError(f"Invalid support or noncanonical encoding in {label}")
            values = (q.float() * s.float()).numpy().ravel()
        decoded = gguf.dequantize(data.ravel(), kind).reshape(-1)
        other = np.empty(len(data) * block, dtype=np.float32)
        native.decode_into(kind, data, other)
        if not np.isfinite(other).all() or not np.array_equal(decoded, other):
            raise ValueError(f"GGML and gguf-py differ in {label}")
        if kind.name == "TQ1_0" and not np.array_equal(values, other):
            raise ValueError(f"TQ1 decoder differs from GGML in {label}")
    return dict(blocks=len(raw), elements=int(tensor.n_elements), bytes=raw.nbytes, tensors=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "dequant-library", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--active", type=int, default=ACTIVE, help="Required nonzero trits in each TQ1_0 group")
    args = p.parse_args()
    if not 1 <= args.active <= GROUP:
        p.error("Expected 1..256 nonzeros")
    start = time.monotonic()
    native = NativeDequantizer(args.dequant_library)
    reader = gguf.GGUFReader(args.model)
    counts = {}
    for i, tensor in enumerate(reader.tensors, 1):
        totals = counts.setdefault(tensor.tensor_type.name, Counter())
        totals.update(verify_tensor(tensor, native, active=args.active))
        if i % 50 == 0 or i == len(reader.tensors):
            print(f"{i}/{len(reader.tensors)} {tensor.name} elapsed={time.monotonic()-start:.1f}s", flush=True)
    report = dict(model=str(args.model), model_sha256=digest(args.model), counts=counts, active=args.active,
                  bridge_sha256=digest(args.dequant_library), seconds=time.monotonic()-start,
                  values=sum(c["elements"] for c in counts.values()), passed=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
