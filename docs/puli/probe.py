"""Controlled CPU ablation of Scale, Gain, Dynamic Sparsity, and Pre-Hadamard Channel Scaling.

Evaluates both normalized Frobenius weight MSE and activation-aware output MSE (Hessian metric)
on six representative Qwen3.8-27B BF16 slices and cached BF16 calibration second moments.

Run from the project root:
    OMP_NUM_THREADS=8 .venv/bin/python -m docs.puli.probe [bf16.gguf] [moments_dir]
"""
from pathlib import Path
import sys

import gguf
from safetensors import safe_open
import torch

from asteria_flux.models.qwen3_5.rotation import hadamard
from asteria_flux.quantization.ternary import quantize_topk

LUT = torch.tensor([0.62, 0.86, 1.12, 1.48], dtype=torch.float32)

TARGETS = {
    "blk.0.attn_qkv_gate.weight": ("00", "attn"),
    "blk.0.ffn_up.weight": ("00", "mlp"),
    "blk.0.ffn_down.weight": ("00", "down"),
    "blk.3.attn_q.weight": ("03", "attn"),
    "blk.31.attn_q.weight": ("31", "attn"),
    "blk.63.ffn_down.weight": ("63", "down"),
}


def log8_quantize(scale_2d):
    """Quantize [R, G] positive group scales into FP16 row ref * 2^((u8 - 128)/24)."""
    ref = scale_2d.mean(dim=1, keepdim=True).clamp_min(1e-12).half().float()
    code = (128.0 + 24.0 * (scale_2d.clamp_min(1e-12) / ref).log2()).round().clamp(0, 255)
    return ref * torch.exp2((code - 128.0) / 24.0)


def ridge_refit(w_rot, basis_3d, h_rot_norm, active_per_group, damping=0.01):
    """Cross-group Hessian ridge solve per row for group scales given fixed group basis [R, G, B]."""
    rows, groups, group_size = basis_3d.shape
    width = groups * group_size
    bh = torch.bmm(basis_3d.transpose(0, 1).contiguous(), h_rot_norm.view(groups, group_size, width)).transpose(0, 1)
    gram = (bh.reshape(rows, groups, groups, group_size) * basis_3d[:, None]).sum(-1)
    rhs = (bh * w_rot[:, None]).sum(-1)
    gram.diagonal(dim1=-2, dim2=-1).add_(active_per_group * damping)
    rhs.add_((basis_3d * w_rot.view(rows, groups, group_size)).sum(-1), alpha=damping)
    return torch.linalg.solve(gram, rhs.unsqueeze(-1)).squeeze(-1).clamp_min(1e-8)


def fit_dynamic_tq1g(w_rot, iters=3):
    """Joint alternating L2 fit over (trits in {-1,0,+1}, 2-bit Gain per 16, Log8 Scale per 128)."""
    rows, width = w_rot.shape
    xg = w_rot.view(-1, 8, 16)
    sc = xg.abs().mean(dim=(1, 2)).clamp_min(1e-12) / 0.72
    for _ in range(iters):
        cand_a = sc[:, None, None] * LUT[None, None, :]
        cand_t = (xg[..., None] / cand_a[:, :, None, :]).round().clamp(-1.0, 1.0)
        best_g = (xg[..., None] - cand_t * cand_a[:, :, None, :]).square().sum(dim=2).argmin(dim=-1)
        a_p = LUT[best_g]
        t_p = (xg / (sc[:, None, None] * a_p[..., None])).round().clamp(-1.0, 1.0)
        sc = ((xg * t_p * a_p[..., None]).sum(dim=(1, 2)) /
              (t_p.square() * a_p[..., None].square()).sum(dim=(1, 2)).clamp_min(1e-12)).clamp_min(1e-12)
    sc_log = log8_quantize(sc.view(rows, -1)).view(-1)
    cand_a = sc_log[:, None, None] * LUT[None, None, :]
    cand_t = (xg[..., None] / cand_a[:, :, None, :]).round().clamp(-1.0, 1.0)
    best_g = (xg[..., None] - cand_t * cand_a[:, :, None, :]).square().sum(dim=2).argmin(dim=-1)
    a_p = LUT[best_g]
    t_p = (xg / (sc_log[:, None, None] * a_p[..., None])).round().clamp(-1.0, 1.0)
    w_hat = (t_p * (sc_log[:, None, None] * a_p[..., None])).view(rows, width)
    zero_frac = (t_p == 0).float().mean().item()
    return t_p, a_p, w_hat, zero_frac


def evaluate_slice(w_orig, moment, block):
    rows, width = w_orig.shape
    w_norm2 = w_orig.square().sum().item()
    whw = ((w_orig @ moment) * w_orig).sum().item()

    def metrics(w_hat_orig):
        diff = w_hat_orig - w_orig
        w_mse = 100.0 * diff.square().sum().item() / w_norm2
        h_mse = 100.0 * ((diff @ moment) * diff).sum().item() / whw
        return w_mse, h_mse

    w = hadamard(w_orig, block)
    h_rot = hadamard(hadamard(moment, block).T.contiguous(), block)
    h_rot_norm = h_rot / h_rot.diagonal().mean().clamp_min(1e-12)
    h_diag = h_rot.diagonal().clamp_min(1e-12)

    q, s256 = quantize_topk(w, 172)
    qf = q.float()
    out = {}

    # 1. Fixed top-172/256 factorial over Scale & Gain (weight-only fit)
    out["1_g256_fp16"] = metrics(hadamard((qf.view(rows, -1, 256) * s256.float().unsqueeze(-1)).view(rows, width), block))

    z256 = qf.view(-1, 16, 16)
    x256 = w.view(-1, 16, 16)
    cnt256 = z256.square().sum(-1)
    dot256 = (x256 * z256).sum(-1)
    base256 = dot256.sum(-1) / cnt256.sum(-1).clamp_min(1.0)
    gi256 = ((cnt256 * base256[:, None])[..., None] * LUT.square() - 2 * dot256[..., None] * LUT).argmin(-1)
    a256 = LUT[gi256]
    ref256 = ((dot256 * a256).sum(-1) / (cnt256 * a256.square()).sum(-1).clamp_min(1e-12)).half().float()
    out["2_g256_fp16+gain"] = metrics(hadamard((z256 * (ref256[:, None] * a256)[..., None]).view(rows, width), block))

    z128 = qf.view(-1, 8, 16)
    x128 = w.view(-1, 8, 16)
    cnt128 = z128.square().sum(-1)
    dot128 = (x128 * z128).sum(-1)
    base128 = dot128.sum(-1) / cnt128.sum(-1).clamp_min(1.0)
    out["3_g128_fp16"] = metrics(hadamard((z128 * base128.half().float()[:, None, None]).view(rows, width), block))
    out["4_g128_log8"] = metrics(hadamard((z128 * log8_quantize(base128.view(rows, -1)).view(-1)[:, None, None]).view(rows, width), block))

    gi128 = ((cnt128 * base128[:, None])[..., None] * LUT.square() - 2 * dot128[..., None] * LUT).argmin(-1)
    a128 = LUT[gi128]
    ref128 = (dot128 * a128).sum(-1) / (cnt128 * a128.square()).sum(-1).clamp_min(1e-12)
    out["5_g128_fp16+gain"] = metrics(hadamard((z128 * (ref128.half().float()[:, None] * a128)[..., None]).view(rows, width), block))
    out["6_g128_log8+gain"] = metrics(hadamard((z128 * (log8_quantize(ref128.view(rows, -1)).view(-1)[:, None] * a128)[..., None]).view(rows, width), block))

    # 2. Activation-aware Hessian refit on fixed top-172/256
    s256_href = ridge_refit(w, qf.view(rows, -1, 256), h_rot_norm, 172.0).half().float()
    out["7_g256_fp16_Hrefit"] = metrics(hadamard((qf.view(rows, -1, 256) * s256_href.unsqueeze(-1)).view(rows, width), block))

    hd_sub = h_diag.view(1, -1, 8, 16)
    w_cnt = (qf.view(rows, -1, 8, 16).square() * hd_sub).sum(-1).view(-1, 8)
    w_dot = (w.view(rows, -1, 8, 16) * qf.view(rows, -1, 8, 16) * hd_sub).sum(-1).view(-1, 8)
    w_base = w_dot.sum(-1) / w_cnt.sum(-1).clamp_min(1e-12)
    gi_h = ((w_cnt * w_base[:, None])[..., None] * LUT.square() - 2 * w_dot[..., None] * LUT).argmin(-1)
    a_h = LUT[gi_h]
    s128_href = log8_quantize(ridge_refit(w, (z128 * a_h[..., None]).view(rows, -1, 128), h_rot_norm, 86.0)).view(-1)
    out["8_g128_log8+gain_Hrefit"] = metrics(hadamard((z128 * (s128_href[:, None] * a_h)[..., None]).view(rows, width), block))

    # 3. Dynamic sparsity (joint trit + Gain + Log8 Scale)
    t_dyn, a_dyn, wh_dyn, zf = fit_dynamic_tq1g(w)
    out["9_g128_log8+gain_dyn"] = metrics(hadamard(wh_dyn, block))
    s_dyn_href = log8_quantize(ridge_refit(w, (t_dyn * a_dyn[..., None]).view(rows, -1, 128), h_rot_norm, 72.0)).view(-1)
    out["10_g128_log8+gain_dyn_Hrefit"] = metrics(hadamard((t_dyn * (s_dyn_href[:, None] * a_dyn)[..., None]).view(rows, width), block))

    # 4. Pre-Hadamard channel scaling d (evaluated at H512 to match Puli)
    if block == 512:
        w_rms = w_orig.square().mean(dim=0).clamp_min(1e-12).sqrt()
        x_rms = moment.diagonal().clamp_min(1e-12).sqrt()
        gen = torch.Generator().manual_seed(42 + width)
        signs = torch.randint(0, 2, (width,), generator=gen, dtype=torch.float32) * 2.0 - 1.0

        for tag, raw_d in [
            ("d_shared(x^-0.5)", (1.0 / x_rms).sqrt()),
            ("d_CS(w^0.5/x^0.5)", (w_rms / x_rms).sqrt()),
        ]:
            d_mag = (raw_d / raw_d.log().mean().exp()).clamp(0.08, 16.0)
            d_vec = (d_mag * signs).half().float()
            w_pre = hadamard(w_orig / d_vec[None, :], 512)
            t_p, a_p, wh_p, _ = fit_dynamic_tq1g(w_pre)
            out[f"11_{tag}+H512_dyn"] = metrics(hadamard(wh_p, 512) * d_vec[None, :])
            h_pre = hadamard(hadamard(moment * d_vec[:, None] * d_vec[None, :], 512).T.contiguous(), 512)
            h_pre_norm = h_pre / h_pre.diagonal().mean().clamp_min(1e-12)
            s_p_href = log8_quantize(ridge_refit(w_pre, (t_p * a_p[..., None]).view(rows, -1, 128), h_pre_norm, 72.0)).view(-1)
            wh_p_href = (t_p * (s_p_href[:, None] * a_p)[..., None]).view(rows, width)
            out[f"12_{tag}+H512_dyn_Hrefit"] = metrics(hadamard(wh_p_href, 512) * d_vec[None, :])

    return out, zf


def main():
    gguf_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("output/loyal6/bf16.gguf")
    moments_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("output/loyal6/moments")
    reader = gguf.GGUFReader(str(gguf_path))
    slices = {}
    for t in reader.tensors:
        if t.name in TARGETS:
            slices[t.name] = torch.from_numpy(gguf.dequantize(t.data[:256], t.tensor_type).copy()).float()
    moments = {}
    for fn, grp in set(TARGETS.values()):
        with safe_open(moments_dir / f"{fn}.safetensors", framework="pt") as f:
            m = f.get_tensor(grp).float()
            moments[(fn, grp)] = 0.5 * (m + m.T)

    for block in (1024, 512):
        print(f"=== Block Hadamard H{block} (6 slices x 256 rows) ===")
        agg = {}
        zfs = []
        for name in sorted(TARGETS):
            res, zf = evaluate_slice(slices[name], moments[TARGETS[name]], block)
            zfs.append(zf)
            for k, v in res.items():
                agg.setdefault(k, []).append(v)
        print(f"Dynamic zero fraction mean: {100.0 * sum(zfs) / len(zfs):.2f}%")
        print(f"{'Scheme':36s} {'Weight_MSE(%)':>14s} {'Act_Hessian_MSE(%)':>20s}")
        for k, vals in agg.items():
            wm = sum(x[0] for x in vals) / len(vals)
            hm = sum(x[1] for x in vals) / len(vals)
            print(f"{k:36s} {wm:14.4f} {hm:20.4f}")
        print()


if __name__ == "__main__":
    main()
