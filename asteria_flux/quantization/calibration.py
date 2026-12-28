"""Activation-aware ternary projection with a hard support-size constraint."""
import torch

from .ternary import ACTIVE, GROUP, quantize_topk


def _projection(value, signs, active):
    # With fixed signs the k largest signed magnitudes give the exact projection.
    # Drop the smallest scores instead of sorting the whole group.
    scores = value * signs
    indices = scores.topk(GROUP - active, dim=-1, largest=False, sorted=False).indices
    codes = signs.scatter(-1, indices, 0.)
    scales = (codes * value).mean(-1, keepdim=True).mul_(GROUP / active)
    return codes, scales.clamp_min_(0.)


def _refit(weight, codes, h, damping, active):
    """Small ridge solve per output row, including cross-group correlations."""
    width = weight.size(1)
    groups = width // GROUP
    q = codes.view(-1, groups, GROUP)
    # Each row has a block-sparse design B with one ternary support per group.
    # G = B H B^T, rhs = B H w. Only B H is materialized, in bounded slices.
    size = max(1, 128 * 1024**2 // (width * groups))
    scales = []
    for part, w in zip(q.split(size), weight.split(size)):
        bh = torch.bmm(part.transpose(0, 1).contiguous(), h.view(groups, GROUP, width)).transpose(0, 1)
        gram = (bh.reshape(-1, groups, groups, GROUP) * part[:, None]).sum(-1)
        rhs = (bh * w[:, None]).sum(-1)
        gram.diagonal(dim1=-2, dim2=-1).add_(active * damping)
        correlation = (part * w.view_as(part)).sum(-1)
        rhs.add_(correlation, alpha=damping)
        s = torch.linalg.solve(gram, rhs.unsqueeze(-1)).squeeze(-1)
        # Degenerate inputs can yield a negative unconstrained gain. Pin those
        # groups near zero, then solve again with their contribution removed.
        floor = (correlation * (.01 / active)).clamp_min_(2**-24)
        pinned = s < floor
        for _ in range(3):
            if not pinned.any():
                break
            fixed = floor * pinned
            free = (~pinned).to(w.dtype)
            system = gram * free[:, None, :] * free[:, :, None] + torch.diag_embed(pinned.float())
            reduced = (rhs - (gram @ fixed.unsqueeze(-1)).squeeze(-1)) * free
            s = torch.linalg.solve(system, reduced.unsqueeze(-1)).squeeze(-1) + fixed
            if (s >= floor).all():
                break
            pinned |= s < floor
        scales.append(torch.maximum(s, floor))
    return torch.cat(scales)


@torch.no_grad()
def fit_ternary(weight, moment, *, iterations=20, penalty=0.85, damping=0.02, fixed_topk=False, active=ACTIVE):
    """Minimize calibration output MSE with ADMM and refit FP16 group scales.

    Both inputs must use the same basis. The signs are inherited from the
    original weights. The active positions can change at fixed cardinality.
    """
    if type(active) is not int or not 1 <= active <= GROUP:
        raise ValueError(f"Expected 1 to {GROUP} active trits per group")
    if fixed_topk and iterations:
        raise ValueError("Fixed top-k requires zero support-update iterations")
    if (weight.ndim != 2 or weight.size(1) % GROUP or moment.shape != (weight.size(1),)*2
            or not 0 <= iterations or penalty <= 0 or damping <= 0):
        raise ValueError("Invalid activation-aware quantization inputs")
    if not torch.isfinite(weight).all() or not torch.isfinite(moment).all():
        raise ValueError("Nonfinite calibration inputs")
    w = weight.float().contiguous()
    h = .5 * (moment.float() + moment.float().T)
    h.div_(h.diagonal().mean().clamp_min(1e-12))
    # A few saturated channels can dominate the trace. Estimate residual
    # variance after regression on a small, deterministic subset of columns.
    stride = max(1, h.size(0) // 32)
    cols = h[:, ::stride]
    small = cols[::stride].contiguous()
    small.diagonal().add_(.01)
    residual = 1 - (torch.linalg.solve(small, cols.T) * cols.T).sum() / h.size(0)
    tail = residual.clamp(.01, 1.).item()
    rho, ridge = penalty * tail, damping * tail
    if fixed_topk:
        # Use the baseline's own tie-breaking at the cutoff.
        codes, _ = quantize_topk(w, active)
        return codes, _refit(w, codes.float(), h, ridge, active).half()
    groups = w.view(-1, GROUP)
    signs = torch.where(groups < 0, -1., 1.)
    q, scale = _projection(groups, signs, active)
    if iterations:
        matrix = h.clone()
        matrix.diagonal().add_(rho + ridge)
        # R = rho (H + (ridge + rho) I)^-1. Split the continuous quadratic
        # update and the discrete top-k projection with a scaled dual variable.
        r = torch.cholesky_inverse(torch.linalg.cholesky(matrix)).mul_(rho)
        if w.is_cuda:
            r = r.half()
        u = torch.zeros_like(w)
        for _ in range(iterations):
            prev = (q * scale).view_as(w)
            delta = prev - w - u
            step = torch.mm(delta.half(), r, out_dtype=torch.float32) if w.is_cuda else delta @ r
            candidate = w + step + u
            q, scale = _projection(candidate.view(-1, GROUP), signs, active)
            u = candidate - (q * scale).view_as(w)
    scales = _refit(w, q, h, ridge, active)
    return q.view_as(weight).to(torch.int8), scales.half()
