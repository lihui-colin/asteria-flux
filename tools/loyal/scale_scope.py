"""Constrain specialization to one projection family and verify the untouched FP32 scales."""
import argparse
from pathlib import Path

from safetensors import safe_open
import torch

from .compare import digest
from .summarize import save


PROJECTIONS = {
    "mlp": {"gate_proj", "up_proj", "down_proj"},
    "linear_attn": {"in_proj_qkv", "in_proj_z", "out_proj"},
    "self_attn": {"q_proj", "k_proj", "v_proj", "o_proj"},
}


def _eligible(keys, scope):
    if scope not in ("mlp", "attention"):
        raise ValueError("Invalid projection scope")
    eligible = set()
    for name in keys:
        parts = name.split(".")
        if (len(parts) != 6 or parts[:2] != ["model", "layers"] or not parts[2].isdigit()
                or parts[4] not in PROJECTIONS.get(parts[3], ()) or parts[5] != "log_scale"):
            raise ValueError(f"Unknown ternary projection {name}")
        if (parts[3] == "mlp") == (scope == "mlp"):
            eligible.add(name)
    if not 0 < len(eligible) < len(keys):
        raise ValueError("A restricted update needs both frozen and trainable projections")
    return eligible


def restrict_updates(params, scope):
    """Keep all model keys for checkpointing. The optimizer sees just the requested subset."""
    eligible = _eligible(params, scope)
    for name, p in params.items():
        p.requires_grad_(name in eligible)
    return {k: v for k, v in params.items() if k in eligible}


def audit_scope(parent, candidate, scope):
    frozen = trainable = changed = 0
    with safe_open(parent, framework="pt") as a, safe_open(candidate, framework="pt") as b:
        source = a.metadata()["source_sha256"]
        if not source or b.metadata()["source_sha256"] != source or set(a.keys()) != set(b.keys()):
            raise ValueError("Different source GGUF or projection set")
        eligible = _eligible(a.keys(), scope)
        for key in a.keys():
            x, y = a.get_tensor(key), b.get_tensor(key)
            if (x.shape != y.shape or x.ndim != 2 or not x.dtype == y.dtype == torch.float32
                    or not torch.isfinite(x).all() or not torch.isfinite(y).all()):
                raise ValueError(f"Invalid FP32 log scales at {key}")
            count = (x.view(torch.int32) != y.view(torch.int32)).sum().item()
            if key in eligible:
                trainable += x.numel()
                changed += count
            else:
                if count:
                    raise ValueError(f"Changed frozen scales at {key}")
                frozen += x.numel()
    if not changed:
        raise ValueError("No scales were updated")
    return dict(scope=scope, trainable=trainable, frozen=frozen, changed=changed,
                source_sha256=source, parent_sha256=digest(parent), checkpoint_sha256=digest(candidate))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "candidate", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--scope", choices=("mlp", "attention"), required=True)
    args = parser.parse_args()
    report = audit_scope(args.parent, args.candidate, args.scope)
    save(args.output, report)
    print(report)


if __name__ == "__main__":
    main()
