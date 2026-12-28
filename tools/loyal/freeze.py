"""Publish trained FP16 group scales into the matching locally fitted GGUF."""
import argparse
import json
from pathlib import Path

import gguf
import numpy as np
from safetensors import safe_open
import torch

from asteria_flux.models.qwen3_5 import Qwen3_5ForCausalLM
from asteria_flux.models.qwen3_5.configuration_gguf import config_from_gguf_reader
from asteria_flux.models.qwen3_5.gguf_loading import audit_gguf, transform_tensor
from asteria_flux.quantization.student import auxiliary_kind
from .compare import digest
from .export import to_ggml, write_gguf


def _snapshot_keys(mappings, tensors, weights):
    projections = {m.source: (m.target.removesuffix("weight")+"log_scale", m.transform)
                   for m in mappings if tensors[m.source].tensor_type.name == "TQ1_0"}
    auxiliary = {m.source: m for m in mappings if auxiliary_kind(m.target)}
    expected = {key for key, _ in projections.values()}
    if set(weights.keys()) == expected:
        return projections, {}
    if set(weights.keys()) != expected | {m.target for m in auxiliary.values()}:
        raise ValueError("Scale snapshot has missing or unexpected parameters")
    for name, m in auxiliary.items():
        target = "F16" if auxiliary_kind(m.target) == "gate" else "F32"
        if tensors[name].tensor_type.name != target:
            raise ValueError(f"Unexpected storage type for {name}")
    return projections, auxiliary


@torch.no_grad()
def freeze(source, scales, output, name="Asteria T172-Q", *, scale_device="cpu"):
    if output.exists():
        raise FileExistsError(output)
    with safe_open(scales, framework="pt") as weights:
        meta = weights.metadata()
        if not meta or meta.get("source_sha256") != digest(source):
            raise ValueError("Scale snapshot does not match source GGUF")
        reader = gguf.GGUFReader(source)
        config = config_from_gguf_reader(reader)
        schema = Qwen3_5ForCausalLM(config, device="meta")
        mappings, tensors = audit_gguf(reader, schema)
        transform, auxiliary = _snapshot_keys(mappings, tensors, weights)

        def encode(tensor):
            if tensor.name in auxiliary:
                m = auxiliary[tensor.name]
                value = to_ggml(weights.get_tensor(m.target), m.transform, config)
                value = value.half() if tensor.tensor_type.name == "F16" else value.float()
                if not value.isfinite().all() or value.shape != tensor.data.shape:
                    raise ValueError(f"Invalid auxiliary snapshot for {tensor.name}")
                return value.contiguous().numpy()
            if tensor.name not in transform:
                return tensor.data
            key, mode = transform[tensor.name]
            # Evaluate exp on the training backend before rounding. CPU and CUDA
            # differ near some FP16 midpoints, even for identical FP32 masters.
            scales = weights.get_tensor(key).to(scale_device).exp().half().cpu()
            expected = (int(tensor.shape[1]), int(tensor.shape[0]) // 256)
            if scales.shape != expected or not scales.isfinite().all() or (scales <= 0).any():
                raise ValueError(f"Invalid trained scales for {tensor.name}")
            raw = tensor.data.copy()
            # v_columns keeps compact scales in GGML storage order and uses a
            # column-to-group map while training.  Other transforms operate on
            # the compact matrix directly.
            serialized = scales if mode == "v_columns" else to_ggml(scales, mode, config)
            serialized = serialized.contiguous()
            raw.reshape(-1, 54)[:, 52:] = serialized.view(torch.uint8).reshape(-1, 2).numpy()
            return raw

        write_gguf(reader, output, name, encode)
    return {**meta, "weights": str(scales), "weights_sha256": digest(scales),
            "source": str(source), "output": str(output), "output_sha256": digest(output),
            "bytes": output.stat().st_size, "scale_device": scale_device}


@torch.no_grad()
def verify_freeze(source, scales, output, *, scale_device="cpu"):
    """Read the new GGUF back and invert its row permutations for every scale."""
    original, trained = (gguf.GGUFReader(p) for p in (source, output))
    config = config_from_gguf_reader(trained)
    mappings, tensors = audit_gguf(trained, Qwen3_5ForCausalLM(config, device="meta"))
    by_name = {m.source: m for m in mappings}
    groups, changed, unchanged = 0, 0, 0
    fp16_differences = bf16_differences = max_ulp = 0
    source_hash = digest(source)
    with safe_open(scales, framework="pt") as f:
        if f.metadata().get("source_sha256") != source_hash:
            raise ValueError("Wrong scale source")
        _, auxiliary = _snapshot_keys(mappings, tensors, f)
        for a, b in zip(original.tensors, trained.tensors, strict=True):
            if a.name != b.name or a.tensor_type != b.tensor_type or not np.array_equal(a.shape, b.shape):
                raise ValueError(f"Wrong layout for {a.name}")
            if b.name in auxiliary:
                m = auxiliary[b.name]
                actual = transform_tensor(torch.from_numpy(b.data.copy()).float(), m.transform, config)
                expected = f.get_tensor(m.target)
                if b.tensor_type.name == "F16":
                    expected = expected.half().float()
                if m.transform == "norm":
                    expected = (expected+1)-1
                if not torch.equal(actual, expected) or not torch.isfinite(actual).all():
                    raise ValueError(f"Wrong auxiliary value in {b.name}")
                continue
            if b.tensor_type.name != "TQ1_0":
                if not np.array_equal(a.data.view(np.uint8), b.data.view(np.uint8)):
                    raise ValueError(f"Unexpected weight change in {b.name}")
                unchanged += 1
                continue
            lhs, rhs = (x.data.reshape(-1, 54) for x in (a, b))
            if not np.array_equal(lhs[:, :52], rhs[:, :52]):
                raise ValueError(f"Unexpected code change in {b.name}")
            mapping = by_name[b.name]
            master = f.get_tensor(mapping.target.removesuffix("weight") + "log_scale")
            expected = master.to(scale_device).exp().half().cpu()
            raw = torch.from_numpy(rhs[:, 52:].copy()).view(torch.float16).reshape_as(expected)
            actual = raw if mapping.transform == "v_columns" else transform_tensor(raw, mapping.transform, config)
            if not torch.equal(actual, expected) or not torch.isfinite(actual).all() or (actual <= 0).any():
                raise ValueError(f"Wrong stored scale in {b.name}")
            if scale_device != "cpu":
                cpu = master.exp().half()
                fp16_differences += int((cpu != actual).sum())
                bf16_differences += int((cpu.bfloat16() != actual.bfloat16()).sum())
                # Positive finite half values have monotonically increasing bits.
                distance = (cpu.view(torch.int16) - actual.view(torch.int16)).abs()
                max_ulp = max(max_ulp, int(distance.max()))
            groups += len(rhs)
            changed += int((lhs[:, 52:] != rhs[:, 52:]).any(axis=1).sum())
    return dict(groups=groups, changed_scales=changed, unchanged_other_tensors=unchanged,
                auxiliary=len(auxiliary), scale_device=scale_device,
                cpu_fp16_differences=fp16_differences, cpu_bf16_differences=bf16_differences,
                cpu_max_fp16_ulp=max_ulp,
                source_sha256=source_hash, output_sha256=digest(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--scales", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name", default="Asteria T172-Q")
    parser.add_argument("--scale-device", choices=("cpu", "cuda"), default="cpu",
                        help="Device for FP32 exp and FP16 rounding, use cuda to match CUDA QAD")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        report = verify_freeze(args.source, args.scales, args.output, scale_device=args.scale_device)
        dest = args.output.with_suffix(".verified.json")
    else:
        report = freeze(args.source, args.scales, args.output, args.name, scale_device=args.scale_device)
        dest = args.output.with_suffix(".json")
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
