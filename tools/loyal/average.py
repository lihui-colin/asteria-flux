"""Average FP32 masters from distinct checkpoints of one training run."""
import argparse
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import tempfile

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from .compare import digest


@contextmanager
def _sources(paths):
    with ExitStack() as stack:
        snapshots = [stack.enter_context(safe_open(p, framework="pt")) for p in paths]
        if len(paths) < 2:
            raise ValueError("Use at least two distinct checkpoints")
        meta = [f.metadata() for f in snapshots]
        if (not all(m and {"run_id", "source_sha256", "step"} <= m.keys() for m in meta)
                or len({(m["source_sha256"], m["run_id"]) for m in meta}) != 1
                or any(f.keys() != snapshots[0].keys() for f in snapshots)):
            raise ValueError("Snapshots must belong to a single training run")
        steps = [int(m["step"]) for m in meta]
        if len(set(steps)) != len(steps):
            raise ValueError("Use distinct steps")
        info = {k: meta[0][k] for k in ("source_sha256", "run_id")}
        info.update(average_steps=json.dumps(steps), snapshot_sha256=json.dumps([digest(p) for p in paths]))
        yield snapshots, info


def _stack(snapshots, key):
    values = [f.get_tensor(key) for f in snapshots]
    if any(t.shape != values[0].shape or t.dtype != torch.float32 for t in values):
        raise ValueError(f"Incompatible FP32 masters for {key}")
    return torch.stack(values)


def average(paths, output):
    if output.exists():
        raise FileExistsError(output)
    with _sources(paths) as (snapshots, info):
        weights = {}
        for key in snapshots[0].keys():
            weight = _stack(snapshots, key).mean(0)
            if not torch.isfinite(weight).all():
                raise ValueError(f"Nonfinite average for {key}")
            weights[key] = weight
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        tmp = Path(folder) / "average.safetensors"
        save_file(weights, tmp, metadata=info)
        os.link(tmp, output)
    return info


def verify_average(paths, output):
    """Recompute every stored mean and measure rounding against FP64."""
    count, error = 0, 0.
    with _sources(paths) as (snapshots, info), safe_open(output, framework="pt") as saved:
        if saved.metadata() != info or saved.keys() != snapshots[0].keys():
            raise ValueError("Average inputs differ from recorded snapshots")
        for key in saved.keys():
            values = _stack(snapshots, key)
            actual = saved.get_tensor(key)
            if (actual.dtype != torch.float32 or not actual.isfinite().all()
                    or not torch.equal(actual, values.mean(0))):
                raise ValueError(f"Incorrect FP32 mean in {key}")
            error = max(error, (actual.double() - values.mean(0, dtype=torch.float64)).abs().max().item())
            count += actual.numel()
        return dict(source_sha256=info["source_sha256"], run_id=info["run_id"],
                    steps=json.loads(info["average_steps"]), snapshot_sha256=json.loads(info["snapshot_sha256"]),
                    output_sha256=digest(output), tensors=len(saved.keys()), elements=count,
                    max_abs_error_vs_fp64=error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true", help="Check the existing output and print JSON")
    args = parser.parse_args()
    if args.verify_only:
        print(json.dumps(verify_average(args.snapshots, args.output), indent=2))
    else:
        print(average(args.snapshots, args.output))


if __name__ == "__main__":
    main()
