"""Read public Puli 30B & Puli 1.5 30B layer-0 Q tensors and cross-layer channel scales via HTTP byte ranges."""
import json
import subprocess

import numpy as np


def read_range(url, start, size):
    data = subprocess.check_output([
        "curl", "-fsSL", "--retry", "2", "--max-time", "60", "--max-filesize", str(size),
        "-r", f"{start}-{start + size - 1}", url,
    ])
    if len(data) != size:
        raise ValueError(f"Unexpected HTTP range length: {len(data)} != {size}")
    return data


def read_header(base, file, max_header=131072):
    url = f"{base}/{file}.st"
    header = read_range(url, 0, max_header)
    hlen = int.from_bytes(header[:8], "little")
    if 8 + hlen > max_header:
        header = read_range(url, 0, 8 + hlen)
    return url, 8 + hlen, json.loads(header[8:8 + hlen])


def query_layer0_q(base):
    tensors = {}
    for file, prefix, max_hdr in [("layer-00", "", 8192), ("scales", "0.", 131072)]:
        url, offset, hdr = read_header(base, file, max_hdr)
        for name, spec in hdr.items():
            if name.startswith(prefix + "self_attn.q_proj.weight."):
                start, end = spec["data_offsets"]
                data = read_range(url, offset + start, end - start)
                dtype = {"F16": "<f2", "U8": "u1"}[spec["dtype"]]
                tensors[name[-1]] = np.frombuffer(data, dtype).reshape(spec["shape"])
    return tensors


def query_cross_layer_d(base, layers=(0, 25, 51)):
    url, offset, hdr = read_header(base, "scales", 131072)
    result = {}
    for layer_idx in layers:
        sub = [(k, v["data_offsets"][0], v["data_offsets"][1])
               for k, v in hdr.items()
               if k.startswith(f"{layer_idx}.") and k.endswith(".d")]
        lo = min(x[1] for x in sub)
        hi = max(x[2] for x in sub)
        buf = read_range(url, offset + lo, hi - lo)
        for k, s0, s1 in sub:
            result[k] = np.frombuffer(buf[s0 - lo:s1 - lo], "<f2").astype(np.float32)
    return result


def describe(t):
    rows, width = t["r"].size, t["d"].size
    digits = (t["q"][:, None] // np.array([1, 3, 9, 27, 81], "u1")) % 3
    active = digits.flatten()[:rows * width] != 1
    indices = (t["g"].reshape(-1, 1) >> np.arange(0, 8, 2)) & 3
    scale = t["r"].astype(float) * np.exp2((t["s"].astype(float) - 128.0) / 24.0)
    gain = np.array([0.62, 0.86, 1.12, 1.48])[indices]
    amplitude = scale.reshape(-1, 1) * gain.reshape(-1, 8)
    print("abs(d) [min, med, max]:", np.percentile(np.abs(t["d"]), [0, 50, 100]),
          "negative_frac:", float((t["d"] < 0).mean()))
    print("r median:", float(np.median(t["r"].astype(float))),
          "s [min, med, max]:", np.percentile(t["s"], [0, 50, 100]))
    print("zero_frac:", float(1.0 - active.mean()),
          "active/256 [P5, P50, P95]:", np.percentile(active.reshape(-1, 256).sum(1), [5, 50, 95]))
    print("gain_hist [0.62, 0.86, 1.12, 1.48]:", np.bincount(indices.flatten(), minlength=4) / indices.size)
    for size in (256, 128):
        count = active.reshape(-1, size // 16, 16).sum(2)
        w = amplitude.reshape(count.shape)
        mean = (count * w).sum(1) / count.sum(1).clip(min=1)
        rse = (count * (w - mean[:, None]) ** 2).sum() / (count * w ** 2).sum()
        print(f"strip_gain_to_g{size}_rse:", float(rse))


def describe_cross_layer_d(d_map, layers=(0, 25, 51)):
    for layer_idx in layers:
        q = d_map[f"{layer_idx}.self_attn.q_proj.weight.d"]
        k = d_map[f"{layer_idx}.self_attn.k_proj.weight.d"]
        g = d_map[f"{layer_idx}.self_attn.gate_proj.weight.d"]
        o = d_map[f"{layer_idx}.self_attn.o_proj.weight.d"]
        fg = d_map[f"{layer_idx}.mlp.gate_proj.weight.d"]
        fu = d_map[f"{layer_idx}.mlp.up_proj.weight.d"]
        fd = d_map[f"{layer_idx}.mlp.down_proj.weight.d"]
        print(
            f"layer {layer_idx:2d} max|d|: q={np.abs(q).max():.3f} o={np.abs(o).max():.3f} down={np.abs(fd).max():.3f} | "
            f"sign_match(q,k)={(np.sign(q) == np.sign(k)).mean():.4f} corr(|q|,|k|)={np.corrcoef(np.abs(q), np.abs(k))[0, 1]:.4f} | "
            f"sign_match(fg,fu)={(np.sign(fg) == np.sign(fu)).mean():.4f} corr(|fg|,|fu|)={np.corrcoef(np.abs(fg), np.abs(fu))[0, 1]:.4f}"
        )


if __name__ == "__main__":
    for version, rev in [
        ("", "c3f0671a235f6a97c7be62a547ed7cb2117b607a"),
        ("-1.5", "0a1513241ed08e53fcc3e6695f7bb0b69249c4a4"),
    ]:
        model = f"LoyalAI/Loyal-Puli{version}-30B"
        base = f"https://huggingface.co/{model}/resolve/{rev}"
        print(f"=== {model} @ {rev} ===")
        describe(query_layer0_q(base))
        describe_cross_layer_d(query_cross_layer_d(base))
