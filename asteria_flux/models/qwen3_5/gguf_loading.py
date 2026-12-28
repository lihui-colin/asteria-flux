"""Read Qwen3.5 text GGUFs, including explicit-post folded projections.

GGUF quantizers are decoded by gguf-py. Mapping inverts llama.cpp conversion:
zero-centered norms, negative exponentiated A_log, and grouped/tiled V heads.
Dense loading is the default. For rotated TQ1_0 models, trainable_scales
keeps the discrete codes frozen and exposes per-group log scales.
"""
from collections import Counter
import ctypes
from dataclasses import dataclass
from importlib.metadata import version
import math
from pathlib import Path

import gguf
import numpy as np
import torch
from torch import nn

from .configuration_qwen3_5 import Qwen3_5TextConfig
from .configuration_gguf import config_from_gguf_reader, text_layer_count
from .modeling_qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextRotaryEmbedding
from .rotation import PostRotation


@dataclass(frozen=True)
class TensorMapping:
    source: str
    target: str
    transform: str = "identity"


def tensor_mappings(config):
    mappings = [
        TensorMapping("token_embd.weight", "model.embed_tokens.weight"),
        TensorMapping("output.weight", "lm_head.weight"),
        TensorMapping("output_norm.weight", "model.norm.weight", "norm"),
    ]
    common = {
        "attn_norm.weight": ("input_layernorm.weight", "norm"),
        "post_attention_norm.weight": ("post_attention_layernorm.weight", "norm"),
        "ffn_gate.weight": ("mlp.gate_proj.weight", "identity"),
        "ffn_up.weight": ("mlp.up_proj.weight", "identity"),
        "ffn_down.weight": ("mlp.down_proj.weight", "identity"),
    }
    linear = {
        "attn_qkv.weight": ("linear_attn.in_proj_qkv.weight", "qkv"),
        "attn_gate.weight": ("linear_attn.in_proj_z.weight", "v_rows"),
        "ssm_alpha.weight": ("linear_attn.in_proj_a.weight", "head_rows"),
        "ssm_beta.weight": ("linear_attn.in_proj_b.weight", "head_rows"),
        "ssm_a": ("linear_attn.A_log", "a_log"),
        "ssm_dt.bias": ("linear_attn.dt_bias", "head_rows"),
        "ssm_conv1d.weight": ("linear_attn.conv1d.weight", "conv"),
        "ssm_norm.weight": ("linear_attn.norm.weight", "identity"),
        "ssm_out.weight": ("linear_attn.out_proj.weight", "v_columns"),
    }
    attention = {
        "attn_q.weight": ("self_attn.q_proj.weight", "identity"),
        "attn_k.weight": ("self_attn.k_proj.weight", "identity"),
        "attn_v.weight": ("self_attn.v_proj.weight", "identity"),
        "attn_output.weight": ("self_attn.o_proj.weight", "identity"),
        "attn_q_norm.weight": ("self_attn.q_norm.weight", "norm"),
        "attn_k_norm.weight": ("self_attn.k_norm.weight", "norm"),
    }
    for i, kind in enumerate(config.layer_types):
        for source, (target, transform) in (common | (linear if kind == "linear_attention" else attention)).items():
            mappings.append(TensorMapping(f"blk.{i}.{source}", f"model.layers.{i}.{target}", transform))
    return mappings


def _field(reader, name):
    field = reader.get_field(name)
    if field is None:
        raise ValueError(f"GGUF is missing required metadata: {name}")
    return field.contents()


def validate_metadata(reader, config, *, ignore_rotation=False):
    if reader.endianess != gguf.GGUFEndian.LITTLE:
        raise ValueError("Only little-endian GGUF decoding is supported")
    if _field(reader, "general.architecture") != "qwen35":
        raise ValueError("Only qwen35 GGUF architecture is supported")
    # These constraints match the deployed qwen35 graph, not every future config.
    if config.output_gate_type not in {"swish", "silu"}:
        raise ValueError("qwen35 GGUF runtime uses SiLU GatedDeltaNet output gates")
    if config.attention_bias or config.tie_word_embeddings:
        raise ValueError("This loader requires bias-free attention and untied embeddings")
    if config.linear_key_head_dim != config.linear_value_head_dim:
        raise ValueError("qwen35 GGUF requires equal linear key/value head dimensions")
    if text_layer_count(reader) != config.num_hidden_layers:
        raise ValueError("GGUF/config mismatch: text block count")
    checks = {
        "embedding_length": config.hidden_size,
        "feed_forward_length": config.intermediate_size,
        "attention.head_count": config.num_attention_heads,
        "attention.head_count_kv": config.num_key_value_heads,
        "attention.key_length": config.head_dim,
        "attention.value_length": config.head_dim,
        "attention.layer_norm_rms_epsilon": config.rms_norm_eps,
        "ssm.conv_kernel": config.linear_conv_kernel_dim,
        "ssm.state_size": config.linear_key_head_dim,
        "ssm.group_count": config.linear_num_key_heads,
        "ssm.time_step_rank": config.linear_num_value_heads,
        "ssm.inner_size": config.linear_num_value_heads * config.linear_value_head_dim,
        "rope.dimension_count": int(config.head_dim * config.rope_parameters.get("partial_rotary_factor", 1.0)),
        "rope.freq_base": config.rope_parameters["rope_theta"],
    }
    for suffix, expected in checks.items():
        key = f"qwen35.{suffix}"
        actual = _field(reader, key)
        if not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=0):
            raise ValueError(f"GGUF/config mismatch: {key}={actual}, config={expected}")
    sections = _field(reader, "qwen35.rope.dimension_sections")
    if list(sections[:3]) != config.rope_parameters.get("mrope_section", [11, 11, 10]) or any(sections[3:]):
        raise ValueError("GGUF/config mismatch: mRoPE sections")
    recurrent = reader.get_field("qwen35.attention.recurrent_layers")
    if recurrent is not None:
        if len(recurrent.data) != _field(reader, "qwen35.block_count"):
            raise ValueError("GGUF/config mismatch: recurrent_layers length")
        flags = recurrent.contents()[:config.num_hidden_layers]
        layer_types = ["linear_attention" if x else "full_attention" for x in flags]
    else:
        interval = _field(reader, "qwen35.full_attention_interval")
        if interval <= 0:
            raise ValueError("Invalid full_attention_interval")
        layer_types = ["full_attention" if (i + 1) % interval == 0 else "linear_attention"
                       for i in range(config.num_hidden_layers)]
    if layer_types != config.layer_types:
        raise ValueError("GGUF/config mismatch: attention layer types")
    return None if ignore_rotation else PostRotation.from_reader(reader)


def _split_plain_projections(sources, config):
    """Expose zero-copy row slices for llama.cpp's unrotated floating merges."""
    values = config.linear_num_value_heads * config.linear_value_head_dim
    qkv = 2 * config.linear_num_key_heads * config.linear_key_head_dim + values
    heads = config.linear_num_value_heads
    groups = (
        ("attn_qkv_gate", (("attn_qkv", qkv), ("attn_gate", values))),
        ("ssm_beta_alpha", (("ssm_beta", heads), ("ssm_alpha", heads))),
    )
    for i, layer in enumerate(config.layer_types):
        if layer != "linear_attention":
            continue
        for suffix, parts in groups:
            name = f"blk.{i}.{suffix}.weight"
            if name not in sources:
                continue
            joint = sources.pop(name)
            if joint.tensor_type.name not in {"F32", "BF16", "F16"}:
                raise ValueError(f"Expected floating-point merged tensor: {name}")
            if tuple(joint.shape) != (config.hidden_size, sum(rows for _, rows in parts)):
                raise ValueError(f"Shape mismatch: {name}")
            offset, start = joint.data_offset, 0
            for key, rows in parts:
                target = f"blk.{i}.{key}.weight"
                if target in sources:
                    raise ValueError(f"Both split and merged tensors found for {target}")
                view = joint.data[start:start + rows]
                shape = np.asarray([config.hidden_size, rows], dtype=joint.shape.dtype)
                sources[target] = joint._replace(name=target, shape=shape, data=view,
                                                  n_bytes=view.nbytes, data_offset=offset,
                                                  n_elements=config.hidden_size * rows)
                start += rows
                offset += view.nbytes


def audit_gguf(reader, model, *, ignore_rotation=False):
    """Fail before allocation for missing/extra tensors and incompatible layouts."""
    rotation = validate_metadata(reader, model.config, ignore_rotation=ignore_rotation)
    mappings = tensor_mappings(model.config)
    sources = {t.name: t for t in reader.tensors}
    if len(sources) != len(reader.tensors):
        raise ValueError("Duplicate GGUF tensor names")
    if rotation is None:
        _split_plain_projections(sources, model.config)
    expected_sources = {m.source for m in mappings}
    missing, extra = expected_sources - sources.keys(), sources.keys() - expected_sources
    if missing or extra:
        raise ValueError(f"GGUF tensor mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    targets = dict(model.named_parameters())
    if {m.target for m in mappings} != targets.keys():
        raise ValueError("Mapping does not cover model parameters exactly")
    for m in mappings:
        source_shape = tuple(int(d) for d in reversed(sources[m.source].shape))
        target_shape = tuple(targets[m.target].shape)
        if m.transform == "conv":
            source_shape = (source_shape[0], 1, source_shape[1])
        if source_shape != target_shape:
            raise ValueError(f"Shape mismatch: {m.source} -> {m.target}: {source_shape} != {target_shape}")
    if rotation:
        # Folded ssm_out already consumes grouped V columns. V output rows
        # of the other projections still use GGML tiled order.
        mappings = [TensorMapping(m.source, m.target, "identity")
                    if m.source in rotation.names and m.transform == "v_columns" else m
                    for m in mappings]
    return mappings, sources


class NativeDequantizer:
    """Optional ggml C bridge (tools/ggml_dequant.cpp); no model runtime used."""

    def __init__(self, library):
        self.library = ctypes.CDLL(str(Path(library).resolve()))
        self.function = self.library.asteria_dequantize
        self.function.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        self.function.restype = ctypes.c_int

    def decode_into(self, kind, source, destination):
        status = self.function(int(kind), source.ctypes.data, destination.ctypes.data, destination.size)
        if status:
            raise ValueError(f"Native dequantization failed for {kind.name}: {status}")


def decode_tensor(tensor, *, chunk_elements=4 * 1024 * 1024, native=None):
    """Decode into one FP32 CPU tensor, with bounded NumPy working memory."""
    block, size = gguf.GGML_QUANT_SIZES[tensor.tensor_type]
    if chunk_elements < block:
        raise ValueError(f"chunk_elements must be >= quantization block size {block}")
    shape = tuple(int(d) for d in reversed(tensor.shape))
    elements = math.prod(shape)
    if elements % block:
        raise ValueError(f"Invalid block alignment for {tensor.name}")
    raw = tensor.data.view(np.uint8).reshape(-1)
    if raw.size != elements // block * size:
        raise ValueError(f"Invalid storage size for {tensor.name}")
    result = torch.empty(elements, dtype=torch.float32, device="cpu")
    blocks_per_chunk = max(1, chunk_elements // block)
    for start in range(0, elements // block, blocks_per_chunk):
        end = min(start + blocks_per_chunk, elements // block)
        destination = result[start * block:end * block].numpy()
        if native is not None:
            native.decode_into(tensor.tensor_type, raw[start * size:end * size], destination)
        else:
            decoded = gguf.dequantize(raw[start * size:end * size], tensor.tensor_type)
            # Copy even F32 views: the file is read-only and may disappear after loading.
            np.copyto(destination, decoded.reshape(-1))
    if not torch.isfinite(result).all():
        raise ValueError(f"Nonfinite decoded weights: {tensor.name}")
    return result.reshape(shape)


def undo_v_head_order(value, axis, head_dim, config):
    """GGML tiled [r, K, D] -> Transformers grouped [K, r, D]."""
    heads = config.linear_num_key_heads
    repeat = config.linear_num_value_heads // heads
    moved = value.movedim(axis, 0)
    restored = moved.reshape(repeat, heads, head_dim, *moved.shape[1:]).transpose(0, 1)
    return restored.reshape(moved.shape).movedim(0, axis).contiguous()


def transform_tensor(value, transform, config):
    if transform == "norm":
        return value - 1.0
    if transform == "a_log":
        if not (value < 0).all():
            raise ValueError("ssm_a must be strictly negative to reconstruct A_log")
        return undo_v_head_order((-value).log(), 0, 1, config)
    if transform == "head_rows":
        return undo_v_head_order(value, 0, 1, config)
    if transform == "v_rows":
        return undo_v_head_order(value, 0, config.linear_value_head_dim, config)
    if transform == "v_columns":
        return undo_v_head_order(value, 1, config.linear_value_head_dim, config)
    if transform in {"qkv", "conv"}:
        qk = 2 * config.linear_num_key_heads * config.linear_key_head_dim
        value = torch.cat((value[:qk], undo_v_head_order(value[qk:], 0, config.linear_value_head_dim, config)), dim=0)
        return value.unsqueeze(1) if transform == "conv" else value
    if transform == "identity":
        return value
    raise ValueError(f"Unknown tensor transform: {transform}")


def load_gguf_model(gguf_path, config_path=None, *, device="cpu", dtype=torch.float32,
                    chunk_elements=4 * 1024 * 1024, progress=None, dequant_library=None,
                    trainable_scales=False):
    """Load all weights strictly, returning (model, audit_report).

    If config_path is omitted, reconstruct the text config from GGUF metadata.

    FP32 is the verification default. BF16 is an optional, additional rounding
    step; it cannot reproduce decoded FP32 weights exactly. No weights are read
    from the floating-point teacher. Loading starts from a meta model.
    """
    if dtype not in {torch.float32, torch.bfloat16, torch.float16}:
        raise ValueError("Expected FP32, BF16 or FP16 dtype")
    if torch.device(device).type == "meta":
        raise ValueError("GGUF loading requires a real target device")
    reader = gguf.GGUFReader(str(gguf_path))
    config = (Qwen3_5TextConfig.from_pretrained(config_path) if config_path is not None
              else config_from_gguf_reader(reader))
    model = Qwen3_5ForCausalLM(config, device="meta", dtype=dtype)
    mappings, sources = audit_gguf(reader, model)
    rotation = PostRotation.from_reader(reader)
    if trainable_scales:
        from asteria_flux.quantization.student import TernaryLinear
        from asteria_flux.quantization.ternary import unpack_tq1
        ternary = {t.name for t in reader.tensors if t.tensor_type == gguf.GGMLQuantizationType.TQ1_0}
        if rotation and rotation.names != ternary:
            raise ValueError("Trainable scales require rotation metadata to cover all TQ1_0 projections")
    native = NativeDequantizer(dequant_library) if dequant_library is not None else None
    records = []
    for i, mapping in enumerate(mappings):
        tensor = sources[mapping.source]
        module_name, parameter_name = mapping.target.rsplit(".", 1)
        rotated = rotation is not None and mapping.source in rotation.names
        if trainable_scales and tensor.tensor_type == gguf.GGMLQuantizationType.TQ1_0:
            q, s = unpack_tq1(torch.from_numpy(tensor.data.copy()).to(device))
            if rotated:
                # D is applied to both operands. Cancel it exactly in the codes.
                q.mul_(rotation.signs[q.shape[1]].to(q))
            parameter = transform_tensor(q, mapping.transform, config)
            if mapping.transform == "v_columns":
                # The GGML 256-column scale groups are defined before the
                # V-column permutation.  A permutation may split contiguous
                # HF groups, so retain the compact GGML scales and index them
                # per transformed input column in TernaryLinear.
                source_groups = torch.arange(s.size(1), device=device, dtype=torch.long)
                source_groups = source_groups.repeat_interleave(256).view(1, -1)
                column_groups = transform_tensor(source_groups, mapping.transform, config).view(-1)
                scales = s
            else:
                column_groups = None
                scales = transform_tensor(s, mapping.transform, config)
            model.set_submodule(module_name, TernaryLinear(parameter, scales,
                                                           rotation.block if rotation else None,
                                                           column_groups=column_groups))
        else:
            decoded = decode_tensor(tensor, chunk_elements=chunk_elements, native=native)
            if rotated:
                decoded = rotation.unfold(decoded.to(device=device))
            decoded = transform_tensor(decoded, mapping.transform, config)
            # Preserve the numerical sensitivity of all original F32 vector weights.
            target_dtype = torch.float32 if tensor.tensor_type == gguf.GGMLQuantizationType.F32 and decoded.ndim == 1 else dtype
            parameter = nn.Parameter(decoded.to(device=device, dtype=target_dtype), requires_grad=not trainable_scales)
            setattr(model.get_submodule(module_name), parameter_name, parameter)
        records.append({"source": mapping.source, "target": mapping.target,
                        "quant_type": tensor.tensor_type.name, "shape": list(parameter.shape),
                        "transform": mapping.transform, "dtype": str(parameter.dtype)})
        if progress is not None:
            progress(i + 1, len(mappings), mapping.source)
    # Non-persistent RoPE buffers on meta must be recomputed, not copied.
    model.model.rotary_emb = Qwen3_5TextRotaryEmbedding(config, device=device)
    if any(p.is_meta for p in model.parameters()) or any(b.is_meta for b in model.buffers()):
        raise RuntimeError("GGUF load left unresolved meta tensors")
    model.eval()
    report = {"gguf_path": str(Path(gguf_path).resolve()), "file_bytes": Path(gguf_path).stat().st_size,
              "architecture": "qwen35", "tensor_count": len(mappings),
              "physical_tensor_count": len(reader.tensors),
              "ternary_tensors": sum(t.tensor_type == gguf.GGMLQuantizationType.TQ1_0
                                     for t in reader.tensors),
              "rotated_tensors": len(rotation.names) if rotation else 0,
              "trainable_scales": trainable_scales,
              "quant_types": dict(Counter(t.tensor_type.name for t in reader.tensors)),
              "dtype": str(dtype), "device": str(device), "tensors": records,
              "dequantizer": "ggml C bridge" if native is not None else "gguf-py",
              "config_source": "gguf_metadata" if config_path is None else str(config_path),
              "config": config.to_dict(), "torch_version": torch.__version__,
              "gguf_version": version("gguf")}
    return model, report
