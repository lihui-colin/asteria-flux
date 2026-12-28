"""Interpolate two trained FP32 log-scale snapshots on a common ternary basis."""
import argparse
import json
import os
from pathlib import Path
import tempfile

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from .compare import digest
from .mix_scales import mix
from .scale_scope import _eligible


def load_parent(manifest, source_sha256):
    """Use the master weights recorded at export, never the rounded GGUF scales."""
    record = json.loads(manifest.read_text())
    path = Path(record["weights"])
    if record["source_sha256"] != source_sha256 or digest(path) != record["weights_sha256"]:
        raise ValueError(f"Source or weight hash mismatch in {manifest}")
    with safe_open(path, framework="pt") as f:
        expected = {k: record[k] for k in ("source_sha256", "run_id", "step")}
        if f.metadata() != expected:
            raise ValueError(f"Snapshot does not match {manifest}")
        values = {k: f.get_tensor(k) for k in f.keys()}
    if any(x.dtype != torch.float32 or x.ndim != 2 or not x.numel() for x in values.values()):
        raise ValueError(f"Expected FP32 scale matrices in {path}")
    return values, record["weights_sha256"]


def interpolate(source, base, donor, attention, mlp, output, *, verify_only=False):
    if output.exists() and not verify_only:
        raise FileExistsError(output)
    source_sha = digest(source)
    left, left_sha = load_parent(base, source_sha)
    right, right_sha = load_parent(donor, source_sha)
    if left.keys() != right.keys():
        raise ValueError("Different parent projection sets")
    mlp_keys = _eligible(left, "mlp")
    info = dict(source_sha256=source_sha, base_sha256=left_sha, donor_sha256=right_sha,
                attention_alpha=str(attention), mlp_alpha=str(mlp), method="projection_log_lerp_v1")
    values, counts = {}, {}
    for family, keys, alpha in (("mlp", mlp_keys, mlp), ("attention", left.keys() - mlp_keys, attention)):
        part = mix({k: left[k] for k in keys}, {k: right[k] for k in keys}, alpha)
        counts[family] = dict(tensors=len(part), groups=sum(v.numel() for v in part.values()))
        values.update(part)
    if not verify_only:
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as folder:
            tmp = Path(folder) / "mixed.safetensors"
            save_file(values, tmp, metadata=info)
            os.link(tmp, output)
    error = 0.
    with safe_open(output, framework="pt") as saved:
        if saved.metadata() != info or set(saved.keys()) != values.keys():
            raise ValueError("Mixed snapshot metadata or projections differ")
        for key, value in values.items():
            actual = saved.get_tensor(key)
            if (actual.dtype != torch.float32 or not actual.isfinite().all()
                    or not torch.equal(actual.view(torch.int32), value.view(torch.int32))):
                raise ValueError(f"Wrong mixed scales for {key}")
            alpha = mlp if key in mlp_keys else attention
            exact = (1 - alpha) * left[key].double() + alpha * right[key].double()
            error = max(error, (actual.double() - exact).abs().max().item())
    return dict(**info, **counts, base_manifest=str(base), donor_manifest=str(donor),
                max_abs_error_vs_fp64=error, output_sha256=digest(output))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True, help="Shared calibration GGUF")
    for name in ("base", "donor"):
        p.add_argument("--" + name, type=Path, required=True, help="Parent freeze export JSON")
    for name in ("attention", "mlp"):
        p.add_argument("--" + name, type=float, required=True, help="Donor weight in [0, 1]")
    p.add_argument("--output", type=Path, required=True, help="New safetensors file")
    p.add_argument("--verify-only", action="store_true")
    print(json.dumps(interpolate(**vars(p.parse_args())), indent=2))


if __name__ == "__main__":
    main()
