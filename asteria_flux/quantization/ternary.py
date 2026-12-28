"""Fixed-cardinality scalar ternarization and the GGML TQ1_0 wire format."""
import torch

GROUP = 256
BLOCK_BYTES = 54
ACTIVE = 172


def quantize_topk(weight, k=ACTIVE):
    """Least-squares fit under a per-group budget of k active weights."""
    if not 0 < k <= GROUP or weight.ndim != 2 or weight.size(1) % GROUP:
        raise ValueError("Expected a matrix of complete groups and 1 <= k <= 256")
    if not weight.is_floating_point() or not torch.isfinite(weight).all():
        raise ValueError("Expected finite floating-point weights")
    groups = weight.float().reshape(-1, GROUP)
    magnitudes, indices = groups.abs().topk(k, sorted=False)
    codes = torch.zeros_like(groups, dtype=torch.int8)
    codes.scatter_(1, indices, groups.gather(1, indices).sign().to(torch.int8))
    scale = magnitudes.mean(1).reshape(weight.size(0), -1).half()
    return codes.view_as(weight), scale


def pack_tq1(codes, scales):
    """Encode existing trits and half scales without another rounding pass."""
    if (codes.dtype != torch.int8 or codes.ndim != 2 or codes.size(1) % GROUP
            or scales.shape != (codes.size(0), codes.size(1) // GROUP)
            or scales.dtype != torch.float16 or scales.device != codes.device):
        raise ValueError("Expected int8 codes [R, C] and FP16 scales [R, C/256]")
    if (codes < -1).any() or (codes > 1).any() or not torch.isfinite(scales).all():
        raise ValueError("Invalid ternary codes or scales")
    trits = (codes.reshape(-1, GROUP) + 1).to(torch.uint8)
    # Five trits per byte. The last four bytes have one trailing zero trit.
    def encode(section, stride):
        v = section[:, :stride]
        for part in section[:, stride:].split(stride, dim=1):
            v = 3 * v + part
        if section.size(1) == 4 * stride:
            v = v * 3
        return ((v.int() * 256 + 242) // 243).to(torch.uint8)

    raw = torch.cat((encode(trits[:, :160], 32), encode(trits[:, 160:240], 16),
                     encode(trits[:, 240:], 4), scales.contiguous().view(torch.uint8).reshape(-1, 2)), 1)
    return raw.view(codes.size(0), -1)


def unpack_tq1(packed):
    """Decode to separate trits and FP16 scales. Preserve even zero-scale codes."""
    if packed.dtype != torch.uint8 or packed.ndim != 2 or packed.size(1) % BLOCK_BYTES:
        raise ValueError("Expected complete TQ1_0 byte rows")
    raw = packed.reshape(-1, BLOCK_BYTES)
    parts = []
    for portion, count in ((raw[:, :32], 5), (raw[:, 32:48], 5), (raw[:, 48:52], 4)):
        for i in range(count):
            # Multiplication intentionally wraps modulo 256 before promotion.
            digit = ((portion * (3 ** i)).short() * 3) >> 8
            parts.append(digit.to(torch.int8) - 1)
    codes = torch.cat(parts, 1).view(packed.size(0), -1)
    scales = raw[:, 52:].contiguous().view(torch.float16).reshape(packed.size(0), -1)
    return codes, scales
