"""Blockwise orthogonal basis used by explicit-post Qwen GGUF weights."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib

import torch


INDEPENDENT_SEED = "asteria-independent-v1"


@lru_cache(maxsize=12)
@torch.inference_mode(False)
def _matrix(block, device, dtype):
    if block < 1 or block & (block - 1):
        raise ValueError("Hadamard block size must be a power of two")
    h = torch.ones(1, 1)
    while h.shape[0] < block:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    return (h / block ** .5).to(device=device, dtype=dtype)


def hadamard(x, block, *, normalized=True):
    """Apply the Sylvester transform independently to last-axis blocks."""
    if x.shape[-1] % block:
        raise ValueError("Input width must be divisible by Hadamard block size")
    matrix = _matrix(block, x.device, x.dtype)
    return (x.reshape(-1, block) @ (matrix if normalized else matrix.sign())).reshape_as(x)


@dataclass(frozen=True)
class PostRotation:
    block: int
    names: frozenset[str]
    signs: dict[int, torch.Tensor]

    @classmethod
    def from_reader(cls, reader):
        prefix = "prism.hadamard."
        keys = {k for k in reader.fields if "hadamard" in k or "rotation" in k}
        if not keys:
            return None
        required = {"version": 1, "transform": "normalized-sylvester-walsh-hadamard",
                    "axis": "input-last-dimension", "sign_mode": "explicit-post",
                    "gdn_v_grouped": True}
        fields = set(required) | {"block_size", "weight_names", "sign_widths", "sign_values"}
        if keys != {prefix + k for k in fields}:
            raise ValueError("Incomplete or unsupported GGUF rotation metadata")
        values = {k: reader.get_field(prefix + k).contents() for k in fields}
        for k, v in required.items():
            if values[k] != v:
                raise ValueError(f"Unsupported GGUF rotation {k}={values[k]!r}")
        block = values["block_size"]
        if type(block) is not int or not 0 < block <= 4096 or block & (block - 1):
            raise ValueError("Invalid GGUF Hadamard block size")
        widths = values["sign_widths"]
        signs = values["sign_values"]
        if (not widths or len(set(widths)) != len(widths)
                or any(type(n) is not int or n <= 0 or n % block for n in widths)
                or sum(widths) != len(signs) or not set(signs) <= {-1, 1}):
            raise ValueError("Invalid GGUF Hadamard sign table")
        names = frozenset(values["weight_names"])
        if not names or len(names) != len(values["weight_names"]):
            raise ValueError("Empty or duplicate GGUF Hadamard weight names")
        by_name = {t.name: t for t in reader.tensors}
        kinds = {"attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate", "attn_output",
                 "ffn_up", "ffn_gate", "ffn_down", "ssm_out"}
        for name in names:
            tensor = by_name.get(name)
            if (tensor is None or len(tensor.shape) != 2 or int(tensor.shape[0]) not in widths
                    or not name.startswith("blk.") or name.split(".")[-2] not in kinds):
                raise ValueError(f"Invalid rotated projection: {name}")
        return cls(block, names, dict(zip(widths, torch.tensor(signs, dtype=torch.int8).split(widths))))

    def fold(self, value):
        return hadamard(value, self.block) * self.signs[value.shape[-1]].to(value)

    def unfold(self, value):
        return hadamard(value * self.signs[value.shape[-1]].to(value), self.block)


def independent_rotation(reader, *, block=1024, seed=INDEPENDENT_SEED):
    """Build a deterministic rotation from tensor shapes, never template signs.

    The GGUF layout is used only to enumerate the TQ1_0 projections and their
    input widths.  Sign vectors are generated from a local seed and tensor
    width, so this route has no dependency on Loyal's rotation metadata.
    """
    if type(block) is not int or not 0 < block <= 4096 or block & (block - 1):
        raise ValueError("Invalid independent Hadamard block size")
    tensors = [t for t in reader.tensors if t.tensor_type.name == "TQ1_0"]
    if not tensors:
        raise ValueError("Independent rotation requires TQ1_0 tensors")
    names = frozenset(t.name for t in tensors)
    widths = sorted({int(t.shape[0]) for t in tensors})
    if any(width % block for width in widths):
        raise ValueError(f"Rotation block {block} does not divide all TQ widths")
    signs = {}
    for width in widths:
        values = []
        counter = 0
        while len(values) < width:
            digest = hashlib.sha256(f"{seed}:{width}:{counter}".encode()).digest()
            values.extend(1 if (byte >> bit) & 1 else -1
                          for byte in digest for bit in range(8))
            counter += 1
        signs[width] = torch.tensor(values[:width], dtype=torch.int8)
    return PostRotation(block, names, signs)
