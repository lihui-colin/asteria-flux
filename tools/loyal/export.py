"""Write a fresh GGUF from model parameters and a metadata-only layout.

The layout supplies field values, tensor names, shapes, types and byte counts.
The writer never reads or initializes the destination with template tensor data.
"""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import gguf
import numpy as np
import torch

from asteria_flux.models.qwen3_5.gguf_loading import audit_gguf
from asteria_flux.models.qwen3_5.rotation import PostRotation, independent_rotation
from .collect import projections


def floating_layout(reader, model):
    """Derive student storage from the converter's non-rotated float GGUF."""
    q = gguf.GGMLQuantizationType
    if (any(t.tensor_type not in {q.BF16, q.F16, q.F32} for t in reader.tensors)
            or any("hadamard" in k or "rotation" in k for k in reader.fields)):
        raise ValueError("Expected an unrotated floating GGUF from the HF converter")
    mappings, sources = audit_gguf(reader, model)
    ternary = {f"model.layers.{i}.{suffix}.weight"
               for i, layer in enumerate(model.model.layers)
               for group in projections(layer).values() for suffix in group}
    kinds = {"token_embd.weight": q.Q2_K, "output.weight": q.Q3_K}
    tensors = []
    for m in mappings:
        src = sources[m.source]
        if m.target in ternary:
            kind = q.TQ1_0
        elif m.source.endswith((".ssm_beta.weight", ".ssm_alpha.weight")):
            kind = q.F16
        else:
            kind = kinds.get(m.source, q.F32)
        block, size = gguf.GGML_QUANT_SIZES[kind]
        if int(src.shape[0]) % block:
            raise ValueError(f"Invalid {kind.name} row width for {m.source}")
        tensors.append(src._replace(tensor_type=kind, data=None,
                                    n_bytes=int(src.n_elements) // block * size))
    return SimpleNamespace(tensors=tensors, fields=reader.fields), mappings


def to_ggml(value, transform, config):
    """Apply the inverse of the loader mapping before serializing weight rows."""
    def tile(x, width):
        k = config.linear_num_key_heads
        r = config.linear_num_value_heads // k
        return x.reshape(k, r, width, *x.shape[1:]).transpose(0, 1).reshape_as(x)

    if transform == "norm":
        return value + 1
    if transform == "a_log":
        return tile(-value.exp(), 1)
    if transform == "head_rows":
        return tile(value, 1)
    if transform == "v_rows":
        return tile(value, config.linear_value_head_dim)
    if transform == "v_columns":
        return tile(value.T, config.linear_value_head_dim).T.contiguous()
    if transform in {"qkv", "conv"}:
        size = 2 * config.linear_num_key_heads * config.linear_key_head_dim
        if transform == "conv":
            value = value.squeeze(1)
        return torch.cat((value[:size], tile(value[size:], config.linear_value_head_dim)))
    if transform == "identity":
        return value
    raise ValueError(f"Unsupported tensor transform {transform}")


def write_gguf(reader, destination, name, encode, *, omit_fields=(), rotation_info=None,
               file_type=None):
    """Stream the entire payload, publishing only after the last complete tensor."""
    destination = Path(destination)
    omitted = set(omit_fields)
    if file_type is not None:
        omitted.add("general.file_type")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        temp = Path(folder) / "student.gguf"
        writer = gguf.GGUFWriter(temp, "qwen35")
        try:
            for key, field in reader.fields.items():
                if (key.startswith("GGUF.") or key in {"general.architecture", "general.name"}
                        or key in omitted):
                    continue
                writer.add_key_value(key, field.contents(), field.types[0],
                                     field.types[1] if len(field.types) > 1 else None)
            if file_type is not None:
                writer.add_file_type(file_type)
            if rotation_info is not None:
                writer.add_uint32("prism.hadamard.version", 1)
                writer.add_uint32("prism.hadamard.block_size", rotation_info.block)
                writer.add_string("prism.hadamard.transform",
                                  "normalized-sylvester-walsh-hadamard")
                writer.add_string("prism.hadamard.axis", "input-last-dimension")
                writer.add_string("prism.hadamard.sign_mode", "explicit-post")
                writer.add_bool("prism.hadamard.gdn_v_grouped", True)
                writer.add_array("prism.hadamard.weight_names", sorted(rotation_info.names))
                widths = sorted(rotation_info.signs)
                writer.add_array("prism.hadamard.sign_widths", widths)
                writer.add_array("prism.hadamard.sign_values",
                                 torch.cat([rotation_info.signs[w] for w in widths]).tolist())
            writer.add_name(name)
            for tensor in reader.tensors:
                logical = tuple(int(n) for n in reversed(tensor.shape))
                writer.add_tensor_info(tensor.name, logical, np.dtype("float32"), int(tensor.n_bytes),
                                       raw_dtype=tensor.tensor_type)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_ti_data_to_file()
            for tensor in reader.tensors:
                data = encode(tensor)
                if data.nbytes != tensor.n_bytes or not data.flags.c_contiguous:
                    raise ValueError(f"Incorrect payload for {tensor.name}")
                writer.write_tensor_data(data)
                del data
        finally:
            writer.close()
        os.link(temp, destination)


@torch.no_grad()
def write_student(model, template, destination, *, name, device="cpu", quantizer=None,
                  rotation="template", block=1024, float_layout=False):
    if rotation not in {"template", "identity", "independent"}:
        raise ValueError("rotation must be 'template', 'independent' or 'identity'")
    if Path(destination).exists():
        raise FileExistsError(destination)
    reader = gguf.GGUFReader(str(template))
    if float_layout:
        if rotation == "template":
            raise ValueError("Float export requires an independent or identity basis")
        reader, mappings = floating_layout(reader, model)
    else:
        mappings, _ = audit_gguf(reader, model, ignore_rotation=rotation != "template")
    rotation_info = (independent_rotation(reader, block=block) if rotation == "independent"
                     else PostRotation.from_reader(reader) if rotation == "template" else None)
    by_name = {m.source: m for m in mappings}
    weights = model.state_dict()

    def encode(tensor):
        mapping = by_name[tensor.name]
        value = weights[mapping.target]
        kind = tensor.tensor_type
        if kind not in (gguf.GGMLQuantizationType.Q2_K, gguf.GGMLQuantizationType.Q3_K):
            value = value.to(device=device, dtype=torch.float32)
        rotated = rotation_info is not None and tensor.name in rotation_info.names
        if not (rotated and mapping.transform == "v_columns"):
            value = to_ggml(value, mapping.transform, model.config)
        if rotated:
            value = rotation_info.fold(value)
        if kind in (gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.F32):
            dtype = torch.float16 if kind == gguf.GGMLQuantizationType.F16 else torch.float32
            data = value.to(dtype=dtype, device="cpu").contiguous()
            if not torch.isfinite(data).all():
                raise ValueError(f"Non-finite weight for {tensor.name}")
            return data.numpy()
        if quantizer is None:
            raise ValueError(f"Missing quantizer for {tensor.name}")
        return quantizer(tensor.name, kind, value)

    omitted = ({key for key in reader.fields if key.startswith("prism.hadamard.")}
               if rotation != "template" else ())
    write_gguf(reader, destination, name, encode, omit_fields=omitted,
               rotation_info=rotation_info if rotation == "independent" else None,
               file_type=gguf.LlamaFileType.MOSTLY_TQ1_0 if float_layout else None)
