"""Recover the supported qwen35 text architecture from GGUF metadata."""
import math
from numbers import Integral

from .configuration_qwen3_5 import Qwen3_5TextConfig


def text_layer_count(reader):
    """Block count includes any declared NextN layers, even in text-only exports."""
    count = reader.get_field("qwen35.block_count")
    nextn = reader.get_field("qwen35.nextn_predict_layers")
    total = count.contents() if count is not None else None
    extra = nextn.contents() if nextn is not None else 0
    if type(total) is not int or type(extra) is not int or not 0 <= extra < total:
        raise ValueError("Invalid GGUF block_count/nextn_predict_layers")
    return total - extra


def config_from_gguf_reader(reader):
    def field(name, default=None, required=True):
        entry = reader.get_field(name)
        if entry is None:
            if required:
                raise ValueError(f"GGUF is missing required metadata: {name}")
            return default
        return entry.contents()

    def integer(suffix):
        value = field("qwen35." + suffix)
        if not isinstance(value, Integral) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"Invalid positive integer metadata: qwen35.{suffix}={value}")
        return int(value)

    if field("general.architecture") != "qwen35":
        raise ValueError("Only qwen35 GGUF architecture is supported")
    scaling = field("qwen35.rope.scaling.type", "none", required=False)
    if scaling not in {"none", "default"}:
        raise ValueError(f"Unsupported GGUF RoPE scaling: {scaling}")
    layers = text_layer_count(reader)
    head_dim = integer("attention.key_length")
    if integer("attention.value_length") != head_dim:
        raise ValueError("qwen35 requires equal attention key/value head dimensions")
    value_heads = integer("ssm.time_step_rank")
    state_dim = integer("ssm.state_size")
    if integer("ssm.inner_size") != value_heads * state_dim:
        raise ValueError("Inconsistent GGUF SSM inner_size/state_size/time_step_rank")
    rotary_dim = integer("rope.dimension_count")
    sections = list(field("qwen35.rope.dimension_sections"))
    if (len(sections) not in (3, 4) or any(sections[3:])
            or any(not isinstance(x, Integral) or x < 0 for x in sections)
            or sum(sections[:3]) * 2 != rotary_dim):
        raise ValueError("Invalid GGUF mRoPE dimension_sections")
    recurrent = field("qwen35.attention.recurrent_layers", required=False)
    interval = field("qwen35.full_attention_interval", required=False)
    if interval is not None and (not isinstance(interval, Integral) or isinstance(interval, bool) or interval <= 0):
        raise ValueError("Invalid full_attention_interval")
    if recurrent is not None:
        if len(recurrent) != integer("block_count") or any(x not in (True, False, 0, 1) for x in recurrent):
            raise ValueError("Invalid recurrent_layers")
        layer_types = ["linear_attention" if x else "full_attention" for x in recurrent[:layers]]
    else:
        if interval is None:
            raise ValueError("GGUF requires recurrent_layers or full_attention_interval")
        layer_types = ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(layers)]
    # The embedding header is authoritative even when tokenizer metadata is absent.
    embeddings = [tensor for tensor in reader.tensors if tensor.name == "token_embd.weight"]
    if len(embeddings) != 1 or len(embeddings[0].shape) != 2:
        raise ValueError("GGUF requires exactly one 2D token_embd.weight")
    hidden = integer("embedding_length")
    if int(embeddings[0].shape[0]) != hidden:
        raise ValueError("GGUF embedding metadata/shape mismatch")
    vocab_size = int(embeddings[0].shape[1])
    tokens = field("tokenizer.ggml.tokens", required=False)
    if tokens is not None and len(tokens) != vocab_size:
        raise ValueError("GGUF tokenizer vocabulary/embedding shape mismatch")
    theta = field("qwen35.rope.freq_base")
    epsilon = field("qwen35.attention.layer_norm_rms_epsilon")
    if any(not math.isfinite(x) or x <= 0 for x in (theta, epsilon)):
        raise ValueError("GGUF RoPE frequency and RMS epsilon must be finite and positive")
    token_ids = {}
    for target, source in (("bos_token_id", "bos_token_id"), ("eos_token_id", "eos_token_id"),
                           ("pad_token_id", "padding_token_id")):
        value = field("tokenizer.ggml." + source, required=False)
        if value is not None and (not isinstance(value, Integral) or not 0 <= value < vocab_size):
            raise ValueError(f"Invalid GGUF {source}")
        token_ids[target] = int(value) if value is not None else None
    return Qwen3_5TextConfig(
        hidden_size=hidden, intermediate_size=integer("feed_forward_length"), vocab_size=vocab_size,
        num_hidden_layers=layers, layer_types=layer_types, full_attention_interval=interval,
        num_attention_heads=integer("attention.head_count"), num_key_value_heads=integer("attention.head_count_kv"),
        head_dim=head_dim, linear_num_key_heads=integer("ssm.group_count"), linear_num_value_heads=value_heads,
        linear_key_head_dim=state_dim, linear_value_head_dim=state_dim,
        linear_conv_kernel_dim=integer("ssm.conv_kernel"), max_position_embeddings=integer("context_length"),
        rms_norm_eps=float(epsilon),
        # Defined by the qwen35 runtime graph, not inferred from a model name.
        output_gate_type="silu", hidden_act="silu", attn_output_gate=True,
        attention_bias=False, tie_word_embeddings=False, use_cache=False,
        rope_parameters={"rope_type": "default", "rope_theta": float(theta),
                         "partial_rotary_factor": rotary_dim / head_dim,
                         "mrope_section": [int(x) for x in sections[:3]], "mrope_interleaved": True},
        **token_ids,
    )
