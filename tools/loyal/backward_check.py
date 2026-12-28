"""Repeat isolated forward and backward kernels with the general QAD batch geometry."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from .forward import deterministic_training
from .summarize import save


def repeats(fn, inputs, upstream, count):
    """Compare each result with the first call using unchanged inputs and upstream gradient."""
    if count < 1:
        raise ValueError("At least one repetition is required")

    def evaluate():
        output = fn(*inputs.values())
        grads = torch.autograd.grad(output, tuple(inputs.values()), upstream)
        return dict(output=output.detach(), **dict(zip(inputs, grads, strict=True)))

    first = evaluate()
    changed, maximum = [], dict.fromkeys(first, 0.)
    for _ in range(count):
        current = evaluate()
        diff = {}
        for name, original in first.items():
            delta = (current[name] - original).abs()
            if not delta.isfinite().all():
                raise FloatingPointError(f"Nonfinite difference in {name}")
            diff[name] = int(torch.count_nonzero(delta))
            maximum[name] = max(maximum[name], float(delta.max()))
        changed.append(diff)
    return dict(shapes={k: list(v.shape) for k, v in first.items()}, changed=changed, max_abs=maximum)


def run(config, count):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    def var(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device="cuda", dtype=dtype, requires_grad=True)

    def measure(fn, inputs, upstream):
        results = {}
        for mode in ("standard", "det"):
            torch.use_deterministic_algorithms(mode == "det")
            results[mode] = repeats(fn, inputs, upstream.detach(), count)
        return results

    b, t = 2, 2048
    nq, nkv = config.num_attention_heads, config.num_key_value_heads
    q, k, v, dy = (var(b, t, h, config.head_dim).transpose(1, 2) for h in (nq, nkv, nkv, nq))
    gqa = measure(lambda *x: F.scaled_dot_product_attention(*x, is_causal=True, enable_gqa=True),
                  dict(q=q, k=k, v=v), dy)
    del q, k, v, dy
    nk, nv = config.linear_num_key_heads, config.linear_num_value_heads
    dk, dv = config.linear_key_head_dim, config.linear_value_head_dim
    channels, width = 2*nk*dk + nv*dv, config.linear_conv_kernel_dim
    x = var(b, t, channels).transpose(1, 2)
    w = var(channels, 1, width).detach()
    conv = measure(lambda x: F.conv1d(x, w, padding=width-1, groups=channels)[..., :t],
                   dict(x=x), torch.randn_like(x))
    del x
    inputs = dict(q=var(b, t, nk, dk), k=var(b, t, nk, dk), v=var(b, t, nv, dv),
                  decay=-var(b, t, nv, dtype=torch.float32).abs(), beta=var(b, t, nv).sigmoid())
    delta = measure(lambda *x: chunk_gated_delta_rule(*x, use_qk_l2norm_in_kernel=True)[0],
                    inputs, var(b, t, nv, dv))
    return dict(gqa=gqa, depthwise_conv=conv, gated_delta_rule=delta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    settings = deterministic_training()
    torch.manual_seed(38)
    config = SimpleNamespace(**json.loads((args.hf/"config.json").read_text())["text_config"])
    device = torch.cuda.get_device_properties(0)
    results = run(config, args.repeats)
    passed = all(not any(row["det"]["max_abs"].values()) for row in results.values())
    save(args.output, dict(torch=torch.__version__, gpu=device.name, uuid=str(device.uuid),
                           visible=os.environ.get("CUDA_VISIBLE_DEVICES"), seed=38, settings=settings,
                           repetitions=args.repeats, operations=results, deterministic_passed=passed))
    for op, row in results.items():
        print(op, {mode: values["max_abs"] for mode, values in row.items()})
    if not passed:
        raise SystemExit("Differences found with deterministic PyTorch kernels")


if __name__ == "__main__":
    main()
