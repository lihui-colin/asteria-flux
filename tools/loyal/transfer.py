"""Combine two specialized updates in the same independent ternary basis."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from .compare import digest


def _check_snapshot(path, stream, parent):
    config = json.loads((path.parent / "run.json").read_text())
    meta = stream.metadata() or {}
    step = int(meta.get("step", 0))
    if (not 0 < step <= config["steps"] or path.name != f"step-{step:05d}.safetensors"
            or meta != dict(run_id=config["run_id"], source_sha256=config["source_sha256"], step=str(step))
            or config["init_sha256"] != parent or bool(config.get("focused")) != (parent is not None)):
        raise ValueError(f"Unexpected parent or training record for {path}")
    return dict(**meta, sha256=digest(path))


def _combine(parent, specialized, donor_parent, donor, weight, expected_source):
    """Keep the recipient's general scales and interpolate only the two tool updates."""
    if not 0 < weight <= 1:
        raise ValueError("The donor weight must be in (0, 1]")
    paths = dict(parent=parent, specialized=specialized, donor_parent=donor_parent, donor=donor)
    with ExitStack() as stack:
        files = {k: stack.enter_context(safe_open(path, framework="pt")) for k, path in paths.items()}
        inputs = {}
        for key, path in paths.items():
            origin = {"specialized": "parent", "donor": "donor_parent"}.get(key)
            inputs[key] = _check_snapshot(path, files[key], inputs[origin]["sha256"] if origin else None)
        source = inputs["parent"]["source_sha256"]
        if (not source or any(x["source_sha256"] != source for x in inputs.values())
                or (expected_source is not None and source != expected_source)):
            raise ValueError("All updates must use the same independently calibrated GGUF")
        names = files["parent"].keys()
        if (not names or any(not k.endswith(".log_scale") for k in names)
                or any(f.keys() != names for f in files.values())):
            raise ValueError("Expected identical sets of ternary log scales")
        params = {}
        aa = bb = ab = 0.
        scales = 0
        for key in names:
            x, y, u, v = values = [f.get_tensor(key) for f in files.values()]
            if any(t.ndim != 2 or t.shape != x.shape or t.dtype != torch.float32
                   or not torch.isfinite(t).all() for t in values):
                raise ValueError(f"Invalid or incompatible FP32 masters in {key}")
            a, b = y-x, v-u
            # Do not interpolate the general training trajectories.
            result = x + torch.lerp(a, b, weight)
            if not torch.isfinite(result).all():
                raise ValueError(f"Nonfinite combined scales for {key}")
            params[key] = result.contiguous()
            scales += x.numel()
            a, b = a.double().flatten(), b.double().flatten()
            aa += torch.dot(a, a).item()
            bb += torch.dot(b, b).item()
            ab += torch.dot(a, b).item()
    if not aa or not bb:
        raise ValueError("Missing specialization update")
    spec = dict(inputs=inputs, weight=weight, method="interpolate_log_scale_updates_v1")
    identity = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    return params, dict(**spec, transfer_id=identity, source_sha256=source, tensors=len(params), scales=scales,
                        recipient_rms=math.sqrt(aa/scales), donor_rms=math.sqrt(bb/scales),
                        cosine=ab/math.sqrt(aa*bb))


def _metadata(report):
    return {k: report[k] for k in ("source_sha256", "transfer_id")}


def transfer(parent, specialized, donor_parent, donor, output, weight, *, expected_source=None):
    if output.exists():
        raise FileExistsError(output)
    params, report = _combine(parent, specialized, donor_parent, donor, weight, expected_source)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as d:
        tmp = Path(d) / "scales.safetensors"
        save_file(params, tmp, metadata=_metadata(report))
        os.link(tmp, output)
    return dict(**report, output_sha256=digest(output))


def verify(parent, specialized, donor_parent, donor, output, record, *, expected_source=None):
    """Recompute every scale. Metadata order in the serialized header can vary between exports."""
    params, expected = _combine(parent, specialized, donor_parent, donor, record["weight"], expected_source)
    expected["output_sha256"] = digest(output)
    for key in ("recipient_rms", "donor_rms", "cosine"):
        if math.isclose(expected[key], record[key], rel_tol=1e-12, abs_tol=1e-15):
            expected[key] = record[key]
    if expected != record:
        raise ValueError("Inconsistent scale transfer report")
    with safe_open(output, framework="pt") as f:
        if f.metadata() != _metadata(expected) or set(f.keys()) != params.keys():
            raise ValueError("Changed transfer metadata or projections")
        for key, value in params.items():
            stored = f.get_tensor(key)
            if stored.dtype != torch.float32 or not torch.equal(stored.view(torch.int32), value.view(torch.int32)):
                raise ValueError(f"Changed transferred scales for {key}")
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "parent", "specialized", "donor-parent", "donor", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--weight", type=float, default=0.5)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    fit = json.loads(args.source.with_suffix(".json").read_text())
    if fit["solver"]["rotation"] != "independent" or fit["sha256"] != digest(args.source):
        raise ValueError("Expected an independently calibrated source")
    path = args.output.with_name(args.output.stem+"-transfer.json")
    files = (args.parent, args.specialized, args.donor_parent, args.donor, args.output)
    if args.verify:
        stored = json.loads(path.read_text())
        if args.weight != stored["weight"]:
            parser.error("Weight differs from the saved transfer")
        report = verify(*files, stored, expected_source=fit["sha256"])
    else:
        if path.exists():
            raise FileExistsError(path)
        report = transfer(*files, args.weight, expected_source=fit["sha256"])
        path.write_text(json.dumps(report, indent=2)+"\n")
    print({k: v for k, v in report.items() if k != "inputs"})


if __name__ == "__main__":
    main()
