"""Create a temporary, decoded F32 GGUF solely to isolate runtime quantization error.

This preserves the GGUF layout; it does not use our Transformers-layout mapping.
It is a diagnostic reference, not a QAD export path. A 27B file needs ~108 GB disk.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import gguf
import numpy as np
import torch

from asteria_flux.models.qwen3_5.gguf_loading import NativeDequantizer, decode_tensor


def export_float_reference(source, destination, *, dequant_library=None, progress=None):
    source, destination = Path(source), Path(destination)
    if destination.exists() or destination.resolve() == source.resolve():
        raise ValueError("Reference destination must be a new file")
    reader = gguf.GGUFReader(str(source))
    if reader.endianess != gguf.GGUFEndian.LITTLE:
        raise ValueError("Only little-endian GGUF is supported")
    writer = gguf.GGUFWriter(str(destination), reader.get_field("general.architecture").contents())
    for name, field in reader.fields.items():
        if name.startswith("GGUF.") or name in {"general.architecture", "general.file_type", "general.quantization_version"}:
            continue
        writer.add_key_value(name, field.contents(), field.types[0],
                             field.types[1] if len(field.types) > 1 else None)
    writer.add_uint32("general.file_type", 0)  # ALL_F32
    for tensor in reader.tensors:
        shape = tuple(int(x) for x in reversed(tensor.shape))
        writer.add_tensor_info(tensor.name, shape, np.dtype("float32"), int(np.prod(shape)) * 4)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    native = NativeDequantizer(dequant_library) if dequant_library else None
    try:
        for i, tensor in enumerate(reader.tensors):
            decoded = decode_tensor(tensor, native=native)
            writer.write_tensor_data(decoded.numpy())
            if progress:
                progress(i + 1, len(reader.tensors), tensor.name)
    finally:
        writer.close()
    with source.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    provenance = {"source_gguf": str(source.resolve()), "source_sha256": sha,
                  "reference_gguf": str(destination.resolve()), "tensor_count": len(reader.tensors),
                  "transformation": "ggml dequantization only; original GGUF names/layout retained"}
    Path(str(destination) + ".source.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dequant-library", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(16)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    def progress(i, total, name):
        if i == 1 or i % 64 == 0 or i == total:
            print(f"Exported {i}/{total}: {name} ({time.monotonic()-start:.1f}s)", flush=True)
    export_float_reference(args.gguf, args.output, dequant_library=args.dequant_library, progress=progress)


if __name__ == "__main__":
    main()
