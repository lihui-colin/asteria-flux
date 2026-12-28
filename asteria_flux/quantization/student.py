"""Frozen ternary codes with trainable FP32 log scales and FP16 storage rounding."""
import torch
from torch import nn
from torch.nn import functional as F

from asteria_flux.models.qwen3_5.rotation import hadamard
from .ternary import GROUP


class HalfGate(nn.Module):
    """Maintain an FP32 master for the gate, preserving its stored FP16 rounding."""

    def __init__(self, weight):
        super().__init__()
        self.weight = nn.Parameter(weight.detach().float())

    def forward(self, x):
        return F.linear(x, self.weight.half().to(x.dtype))


def auxiliary_kind(name):
    if name.endswith((".linear_attn.in_proj_a.weight", ".linear_attn.in_proj_b.weight")):
        return "gate"
    if name.endswith((".norm.weight", ".input_layernorm.weight", ".post_attention_layernorm.weight",
                      ".self_attn.q_norm.weight", ".self_attn.k_norm.weight")):
        return "norm"
    return None


def _weight(codes, scales, dtype, column_groups=None):
    if column_groups is None:
        groups = codes.view(-1, GROUP)
        return (groups * scales.to(dtype).view(-1, 1)).view_as(codes)
    expanded = scales.to(dtype).gather(
        1, column_groups.view(1, -1).expand(codes.size(0), -1))
    return codes * expanded


class _ScaleLinear(torch.autograd.Function):
    """Rematerialize weights in backward instead of saving 49 GB of dense tensors."""

    @staticmethod
    def forward(ctx, x, codes, log_scale, column_groups):
        scales = log_scale.exp().half()
        ctx.save_for_backward(x if ctx.needs_input_grad[2] else None, codes, scales)
        ctx.column_groups = column_groups
        return F.linear(x, _weight(codes, scales, x.dtype, column_groups))

    @staticmethod
    def backward(ctx, dy):
        x, codes, scales = ctx.saved_tensors
        column_groups = ctx.column_groups
        dx = dy @ _weight(codes, scales, dy.dtype, column_groups) if ctx.needs_input_grad[0] else None
        if not ctx.needs_input_grad[2]:
            return dx, None, None, None
        # dL/dlog(s) = s * sum_i (trit_i * dL/dw_i) per group. Treat the
        # float16 cast as identity in the derivative, as with fake quantization.
        dw = dy.reshape(-1, dy.shape[-1]).T @ x.reshape(-1, x.shape[-1])
        contribution = (dw * codes).float()
        if column_groups is None:
            ds = contribution.reshape(-1, GROUP).sum(-1, dtype=torch.float32).view_as(scales)
        else:
            ds = torch.zeros_like(scales, dtype=torch.float32)
            index = column_groups.view(1, -1).expand(codes.size(0), -1)
            ds.scatter_add_(1, index, contribution)
        return dx, None, ds * scales.float(), None


class TernaryLinear(nn.Module):
    """Frozen ternary projection with optional blockwise Hadamard input basis."""

    def __init__(self, codes, scales, block, column_groups=None):
        super().__init__()
        if (codes.dtype != torch.int8 or codes.ndim != 2 or codes.size(1) % GROUP
                or scales.ndim != 2 or scales.size(0) != codes.size(0)
                or not torch.isfinite(scales).all() or (scales <= 0).any()):
            raise ValueError("Expected int8 codes and strictly positive scales")
        if scales.shape != (codes.size(0), codes.size(1) // GROUP):
            raise ValueError("Expected one scale per 256-column group")
        if column_groups is not None and (
                column_groups.dtype not in {torch.int32, torch.int64}
                or column_groups.ndim != 1 or column_groups.numel() != codes.size(1)
                or column_groups.device != codes.device or column_groups.min() < 0
                or column_groups.max() >= scales.size(1)):
            raise ValueError("Expected a valid column-to-scale-group map")
        if column_groups is not None:
            column_groups = column_groups.long()
            if (column_groups.bincount(minlength=scales.size(1)) != GROUP).any():
                raise ValueError("Each permuted scale must cover exactly 256 columns")
        if block is not None and (not isinstance(block, int) or block < 1 or block & (block - 1)):
            raise ValueError("Expected a power-of-two rotation block or None")
        self.block = block
        self.register_buffer("column_groups", column_groups, persistent=False)
        self.register_buffer("codes", codes.contiguous(), persistent=False)
        self.log_scale = nn.Parameter(scales.float().log())

    def forward(self, x):
        rotated = hadamard(x, self.block) if self.block is not None else x
        return _ScaleLinear.apply(rotated, self.codes, self.log_scale, self.column_groups)

    @torch.no_grad()
    def stored_scales(self):
        return self.log_scale.exp().half()
