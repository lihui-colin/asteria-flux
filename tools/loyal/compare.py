"""Compare a complete candidate to Loyal after export, independently of fitting."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import gguf
import numpy as np
import torch

from asteria_flux.models.qwen3_5.gguf_loading import NativeDequantizer
from asteria_flux.quantization.ternary import unpack_tq1, pack_tq1


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sample_decode(tensor, native):
    kind = tensor.tensor_type
    block, size = gguf.GGML_QUANT_SIZES[kind]
    blocks = tensor.data.view(np.uint8).reshape(-1, size)
    indices = np.linspace(0, len(blocks)-1, min(128, len(blocks)), dtype=np.int64)
    sample = np.ascontiguousarray(blocks[indices])
    values = gguf.dequantize(sample, kind).reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite {tensor.name}")
    if native:
        other = np.empty(len(sample)*block, np.float32)
        native.decode_into(kind, sample, other)
        np.testing.assert_array_equal(other, values)
    return len(sample)


@torch.inference_mode()
def compare(reference, student, device, library=None):
    first, second = (gguf.GGUFReader(str(x)) for x in (reference, student))
    native = NativeDequantizer(library) if library else None
    if first.fields.keys() != second.fields.keys():
        raise ValueError("Different metadata fields")
    for key, a in first.fields.items():
        b = second.fields[key]
        if key != "general.name" and (a.types != b.types or a.contents() != b.contents()):
            raise ValueError(f"Unexpected difference in {key}")
    stats = []
    totals, types, sizes = Counter(), Counter(), Counter()
    pairs = zip(first.tensors, second.tensors, strict=True)
    for i, (a, b) in enumerate(pairs):
        if a.name != b.name or a.tensor_type != b.tensor_type or not np.array_equal(a.shape, b.shape):
            raise ValueError(f"Tensor layout mismatch for {a.name}")
        name = a.tensor_type.name
        types[name] += 1
        sizes[name] += int(a.n_bytes)
        row = {"name": a.name, "type": name, "numel": int(a.n_elements)}
        totals["parameters"] += int(a.n_elements)
        totals["decoder_samples"] += sample_decode(b, native)
        if name == "TQ1_0":
            aq, ax = unpack_tq1(torch.from_numpy(a.data.copy()).to(device))
            raw = torch.from_numpy(b.data.copy()).to(device)
            bq, bx = unpack_tq1(raw)
            if not torch.equal(raw, pack_tq1(bq, bx)):
                raise ValueError(f"Lossy round trip for {b.name}")
            if any((s <= 0).any() or not torch.isfinite(s).all() for s in (ax, bx)):
                raise ValueError(f"Invalid scales for {b.name}")
            for label, q in (("reference", aq), ("student", bq)):
                nonzero = q.reshape(-1, 256).count_nonzero(1)
                row[label + "_non172"] = int((nonzero != 172).sum())
                if row[label + "_non172"]:
                    raise ValueError(f"Unexpected {label} nonzero count in {b.name}")
                row[label + "_neg"] = int((q < 0).sum())
                row[label + "_pos"] = int((q > 0).sum())
                row[label + "_zero"] = int((q == 0).sum())
            row.update(matches=int((aq == bq).sum()), opposite_signs=int((aq*bq < 0).sum()),
                       matched_blocks=int((aq == bq).view(-1, 256).all(1).sum()),
                       matched_scales=int((ax == bx).sum()), blocks=ax.numel())
            for k, v in row.items():
                if isinstance(v, int):
                    totals[k] += v
            row["scale_rel_l2"] = float((ax.float()-bx.float()).norm()/ax.float().norm())
            row["scale_ratio"] = float(bx.float().mean()/ax.float().mean())
        else:
            row["equal_bytes"] = int(np.count_nonzero(a.data.view(np.uint8) == b.data.view(np.uint8)))
            row["bytes"] = int(a.n_bytes)
            if row["equal_bytes"] == row["bytes"]:
                totals["identical_" + name] += 1
        stats.append(row)
        if i % 100 == 0:
            print(i, b.name, flush=True)
    totals["code_agreement"] = totals["matches"] / totals["numel"]
    totals["block_agreement"] = totals["matched_blocks"] / totals["blocks"]
    return {"reference_sha256": digest(reference), "student_sha256": digest(student),
            "reference_bytes": reference.stat().st_size, "student_bytes": student.stat().st_size,
            "native_samples": native is not None, "types": dict(types), "sizes": dict(sizes),
            "totals": dict(totals), "tensors": stats}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--student", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dequant-library", type=Path)
    args = p.parse_args()
    report = compare(args.reference, args.student, args.device, args.dequant_library)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    del report["tensors"]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
