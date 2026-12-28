"""Audit/load a GGUF and compare against logits exported by tools/llama_reference.cpp."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import time

import gguf
import numpy as np
import torch

from asteria_flux.models.qwen3_5.gguf_loading import audit_gguf, load_gguf_model
from asteria_flux.models.qwen3_5 import build_model, Qwen3_5TextConfig, Qwen3_5ForCausalLM


def compare_logits(actual, reference):
    if actual.shape != reference.shape or actual.ndim != 2:
        raise ValueError(f"Logit shape mismatch: {actual.shape} vs {reference.shape}")
    if not torch.isfinite(actual).all() or not torch.isfinite(reference).all():
        raise ValueError("Nonfinite logits")
    delta = actual.double() - reference.double()
    ref_log = reference.double().log_softmax(-1)
    actual_log = actual.double().log_softmax(-1)
    kl = (ref_log.exp() * (ref_log - actual_log)).sum(-1)
    model_ids, ref_ids = actual.argmax(-1), reference.argmax(-1)
    differences = []
    # Bound diagnostic output for long prompts. Both pairs are ordered by model ID then reference ID.
    positions = (model_ids != ref_ids).nonzero().flatten()
    for pos in positions[:16].tolist():
        a, b = model_ids[pos].item(), ref_ids[pos].item()
        differences.append(dict(
            position=pos, model_id=a, reference_id=b,
            model_logits=actual[pos, [a, b]].tolist(), reference_logits=reference[pos, [a, b]].tolist(),
            model_rank_of_reference=1 + (actual[pos] > actual[pos, b]).sum().item(),
            reference_rank_of_model=1 + (reference[pos] > reference[pos, a]).sum().item()))
    return {
        "tokens": actual.shape[0], "vocab_size": actual.shape[1],
        "max_abs_error": delta.abs().max().item(),
        "mean_abs_error": delta.abs().mean().item(),
        "rmse": delta.square().mean().sqrt().item(),
        "mean_kl_reference_to_model": kl.mean().item(),
        "max_kl_reference_to_model": kl.max().item(),
        "top1_agreement": (model_ids == ref_ids).float().mean().item(),
        "top1_difference_count": positions.numel(), "top1_differences": differences,
        "model_top1": model_ids.tolist(), "reference_top1": ref_ids.tolist(),
        "per_token_max_abs": delta.abs().amax(-1).tolist(), "per_token_kl": kl.tolist(),
    }


def read_reference(prefix):
    prefix = str(prefix)
    ids = json.loads(Path(prefix + ".tokens.json").read_text())
    with open(prefix + ".logits.bin", "rb") as stream:
        shape = np.fromfile(stream, dtype="<i4", count=2)
        if shape.size != 2 or min(shape) <= 0:
            raise ValueError("Invalid reference header")
        data = np.fromfile(stream, dtype="<f4")
    if len(ids) != shape[0] or data.size != int(shape[0]) * int(shape[1]):
        raise ValueError("Reference logits/token file size mismatch")
    return ids, torch.from_numpy(data.reshape(tuple(shape)))


def check_dequantization(gguf_path, library):
    """Compare blocks at start/middle/end of one tensor per type with ggml C."""
    reader = gguf.GGUFReader(str(gguf_path))
    lib = ctypes.CDLL(str(Path(library).resolve()))
    function = lib.asteria_dequantize
    function.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    function.restype = ctypes.c_int
    results = {}
    for tensor in reader.tensors:
        kind = tensor.tensor_type
        if kind.name in results:
            continue
        block, size = gguf.GGML_QUANT_SIZES[kind]
        raw = tensor.data.view(np.uint8).reshape(-1)
        total = raw.size // size
        count = min(total, 1024)
        errors = []
        for offset in sorted({0, (total - count) // 2, total - count}):
            chunk = np.array(raw[offset * size:(offset + count) * size], copy=True)
            reference = np.empty(count * block, dtype=np.float32)
            status = function(int(kind), chunk.ctypes.data, reference.ctypes.data, reference.size)
            if status:
                raise RuntimeError(f"C dequantizer failed: type={kind.name} status={status}")
            actual = gguf.dequantize(chunk, kind).reshape(-1)
            if not np.isfinite(actual).all() or not np.isfinite(reference).all():
                raise ValueError("Nonfinite dequantization output")
            errors.append(float(np.abs(actual - reference).max()))
        results[kind.name] = {"tensor": tensor.name, "blocks_per_sample": count,
                              "max_abs_error": max(errors)}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Optional external config; default: GGUF metadata")
    parser.add_argument("--reference", type=Path, action="append", default=[], help="llama_reference output prefix; repeatable")
    parser.add_argument("--dequant-library", type=Path)
    parser.add_argument("--output", type=Path, default=Path("output/gguf_validation/report.json"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--max-abs", type=float, default=0.5)
    parser.add_argument("--max-rmse", type=float, default=0.05)
    parser.add_argument("--max-kl", type=float, default=0.005, help="Maximum per-token KL")
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("--threads must be positive")
    if not args.audit_only and not args.reference:
        parser.error("Specify --reference or --audit-only")
    torch.set_num_threads(args.threads)
    if args.audit_only:
        reader = gguf.GGUFReader(str(args.gguf))
        model = (build_model(args.config) if args.config is not None else
                 Qwen3_5ForCausalLM(Qwen3_5TextConfig.from_gguf(args.gguf), device="meta"))
        mappings, _ = audit_gguf(reader, model)
        print(f"Audit passed: {len(mappings)} tensors, complete shape/metadata match")
        return
    start = time.monotonic()
    def progress(i, total, name):
        if i == 1 or i % 64 == 0 or i == total:
            print(f"Loaded {i}/{total}: {name} ({time.monotonic() - start:.1f}s)", flush=True)
    model, report = load_gguf_model(args.gguf, args.config, device=args.device,
                                    dtype=getattr(torch, args.dtype), progress=progress,
                                    dequant_library=args.dequant_library)
    report["load_seconds"] = time.monotonic() - start
    report["tolerances"] = {"max_abs": args.max_abs, "rmse": args.max_rmse, "per_token_kl": args.max_kl}
    with open(args.gguf, "rb") as stream:
        report["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    report["comparisons"] = []
    for prefix in args.reference:
        metadata_path = Path(str(prefix) + ".metadata.json")
        metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else None
        if metadata is not None:
            if (Path(metadata["gguf_path"]).resolve() != args.gguf.resolve()
                    or metadata["gguf_bytes"] != args.gguf.stat().st_size):
                raise ValueError("Reference GGUF provenance does not match the loaded file")
        ids, reference = read_reference(prefix)
        tokens = torch.tensor([ids], dtype=torch.long, device=args.device)
        start = time.monotonic()
        with torch.inference_mode():
            actual = model(input_ids=tokens, use_cache=False).logits[0].float().cpu()
        metrics = compare_logits(actual, reference)
        actual_path = Path(str(prefix) + f".model-{args.dtype}.npy")
        np.save(actual_path, actual.numpy())
        metrics.update(reference=str(prefix), token_ids=ids, forward_seconds=time.monotonic() - start)
        metrics["model_logits"] = str(actual_path)
        metrics["reference_metadata"] = metadata
        metrics["passed"] = (metrics["max_abs_error"] <= args.max_abs and metrics["rmse"] <= args.max_rmse
                             and metrics["max_kl_reference_to_model"] <= args.max_kl)
        report["comparisons"].append(metrics)
        print(json.dumps(metrics), flush=True)
    if args.dequant_library:
        report["dequantization"] = check_dequantization(args.gguf, args.dequant_library)
    report["passed"] = all(item["passed"] for item in report["comparisons"])
    if "dequantization" in report:
        report["passed"] &= all(item["max_abs_error"] <= 1e-6 for item in report["dequantization"].values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Report: {args.output}, passed={report['passed']}", flush=True)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
