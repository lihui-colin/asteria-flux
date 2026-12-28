"""Create a reproducible convex mix of two ternary scale snapshots.

The discrete TQ1_0 codes stay fixed.  Only the FP16 group scales are mixed in
log space, which makes this a cheap way to search the general/tool-use tradeoff
before running the full acceptance suite.
"""
import argparse
import json
from pathlib import Path

import gguf
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from asteria_flux.models.qwen3_5 import Qwen3_5ForCausalLM
from asteria_flux.models.qwen3_5.configuration_gguf import config_from_gguf_reader
from asteria_flux.models.qwen3_5.gguf_loading import audit_gguf, transform_tensor
from asteria_flux.quantization.ternary import BLOCK_BYTES, GROUP
from .compare import digest


PROJECTION_FILTERS = {
    "all": (),
    "mlp": (".mlp.",),
    "attention": (".linear_attn.", ".self_attn."),
}


def extract_log_scales(source):
    """Read the GGUF TQ1_0 scales in the logical model parameter order."""
    reader = gguf.GGUFReader(str(source))
    config = config_from_gguf_reader(reader)
    mappings, tensors = audit_gguf(reader, Qwen3_5ForCausalLM(config, device="meta"))
    values = {}
    for mapping in mappings:
        tensor = tensors[mapping.source]
        if tensor.tensor_type.name != "TQ1_0":
            continue
        width, rows = map(int, tensor.shape)
        if (width % GROUP or tensor.data.dtype != np.uint8
                or tensor.data.shape != (rows, width // GROUP * BLOCK_BYTES)):
            raise ValueError(f"Inconsistent ternary layout in {mapping.source}")
        # Read just the two FP16 bytes of each group. V-column permutations can
        # split 256-column groups, so the loader retains their GGML storage order.
        raw = tensor.data.reshape(-1, BLOCK_BYTES)
        scales = torch.from_numpy(raw[:, -2:].copy()).view(torch.float16).reshape(rows, width // GROUP)
        if not torch.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError(f"Invalid log-scale input in {mapping.source}")
        if mapping.transform != "v_columns":
            scales = transform_tensor(scales, mapping.transform, config)
        key = mapping.target.removesuffix("weight") + "log_scale"
        values[key] = scales.float().log()
    return values


def mix(base, reference, alpha, include=()):
    if not base or set(base) != set(reference):
        raise ValueError("Scale snapshots have different parameter sets")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    if any(not part or not any(part in key for key in base) for part in include):
        raise ValueError("Unknown or empty projection selector")
    values = {}
    for key in sorted(base):
        x, y = base[key].float(), reference[key].float()
        if x.shape != y.shape or not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError(f"Incompatible scale tensors for {key}")
        values[key] = torch.lerp(x, y, alpha) if not include or any(part in key for part in include) else x
    return values


def verify_mix(source, base, output, alpha, *, scope="all"):
    """Recompute selected log scales and check all other FP32 payloads bit for bit."""
    if not 0 < alpha < 1:
        raise ValueError("Expected an interior calibration mix")
    if scope not in PROJECTION_FILTERS:
        raise ValueError("Unexpected calibration mix scope")
    include = PROJECTION_FILTERS[scope]
    source_sha, base_sha = digest(source), digest(base)
    with safe_open(base, framework="pt") as trained, safe_open(output, framework="pt") as mixed:
        checkpoint = trained.metadata() or {}
        metadata = mixed.metadata() or {}
        expected = dict(source_sha256=source_sha, base_sha256=base_sha, alpha=str(alpha), include=",".join(include))
        if (checkpoint.get("source_sha256") != source_sha or not checkpoint.get("run_id")
                or not checkpoint.get("step", "").isdigit()
                or any(metadata.get(k) != v for k, v in expected.items())):
            raise ValueError("Wrong calibration mix inputs or coefficient")
        reference = extract_log_scales(source)
        if not reference or set(reference) != set(trained.keys()) or set(reference) != set(mixed.keys()):
            raise ValueError("Incomplete calibration mix")
        if include and any(not any(part in key for key in reference) for part in include):
            raise ValueError("Missing projection family in calibration mix")
        elements, mixed_elements, max_error = 0, 0, 0.
        for name, y in reference.items():
            x, saved = trained.get_tensor(name), mixed.get_tensor(name)
            if (x.dtype != torch.float32 or saved.dtype != torch.float32 or x.shape != y.shape
                    or x.shape != saved.shape or not torch.isfinite(saved).all()):
                raise ValueError(f"Incorrect mixed scale tensor {name}")
            selected = not include or any(part in name for part in include)
            target = torch.lerp(x, y, alpha) if selected else x
            if not torch.equal(saved.view(torch.int32), target.view(torch.int32)):
                raise ValueError(f"Incorrect mixed scale tensor {name}")
            if selected:
                mixed_elements += saved.numel()
                exact = (1 - alpha) * x.double() + alpha * y.double()
                max_error = max(max_error, float((saved.double() - exact).abs().max()))
            elements += saved.numel()
    if include:
        if not 0 < mixed_elements < elements:
            raise ValueError("Scoped calibration mix requires selected and frozen scales")
        expected.update(scope=scope, mixed_elements=mixed_elements)
    return dict(**expected, output_sha256=digest(output), run_id=checkpoint["run_id"],
                step=int(checkpoint["step"]), parameters=len(reference), elements=elements,
                max_abs_error_vs_fp64=max_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="GGUF whose TQ1_0 codes and layout will be frozen")
    parser.add_argument("--base", type=Path, required=True,
                        help="trained log-scale snapshot")
    parser.add_argument("--alpha", type=float, required=True,
                        help="weight of raw GGUF scales, in [0, 1]")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--include", nargs="*", default=(),
                           help="only mix keys containing one of these substrings")
    selection.add_argument("--scope", choices=PROJECTION_FILTERS, default="all",
                           help="restrict calibration to a named projection family")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true", help="Recheck every mixed and untouched scale")
    args = parser.parse_args()
    if args.verify_only:
        if args.include:
            parser.error("--verify-only requires a named --scope or the whole model")
        print(json.dumps(verify_mix(args.source, args.base, args.output, args.alpha, scope=args.scope), indent=2))
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    with safe_open(str(args.base), framework="pt") as file:
        metadata = file.metadata() or {}
        if metadata.get("source_sha256") != digest(args.source):
            raise ValueError("Base snapshot does not match --source")
        base = {key: file.get_tensor(key).float() for key in file.keys()}
    reference = extract_log_scales(args.source)
    include = args.include or PROJECTION_FILTERS[args.scope]
    values = mix(base, reference, args.alpha, include)
    metadata = {
        "source_sha256": digest(args.source),
        "base_snapshot": str(args.base),
        "base_sha256": digest(args.base),
        "reference": str(args.source),
        "alpha": str(args.alpha),
        "include": ",".join(include),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file(values, str(args.output), metadata=metadata)
    report = {**metadata, "output": str(args.output), "output_sha256": digest(args.output),
              "parameters": len(values)}
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
