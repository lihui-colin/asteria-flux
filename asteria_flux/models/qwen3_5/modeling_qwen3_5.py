"""Independent PyTorch Qwen3.5/Qwen3.8 dense text model for QAD.

Parameter names and equations follow Hugging Face Transformers' Qwen3.5
reference (Apache-2.0, Copyright 2025 The Qwen Team and HuggingFace Inc.).
No Transformers classes, functions, kernels or configuration objects are used.
This is a correctness-first, no-cache training implementation, not a generation
runtime. GGUF loading lives in gguf_loading; vision, MTP and optimized delta-rule
kernels remain separate work. The recurrent delta rule uses PyTorch autograd.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .configuration_qwen3_5 import Qwen3_5TextConfig


@dataclass
class BaseModelOutput:
    last_hidden_state: torch.Tensor


@dataclass
class CausalLMOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None = None


class Qwen3_5RMSNorm(nn.Module):
    """Zero-centered gain: effective multiplier is 1 + weight."""

    def __init__(self, size, eps=1e-6, **factory):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(size, **factory))
        self.eps = eps

    def forward(self, x):
        value = x.float()
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.eps)
        return (value * (1 + self.weight.float())).to(x.dtype)


class Qwen3_5RMSNormGated(nn.Module):
    """Ordinary gain followed by the configured GatedDeltaNet output gate."""

    def __init__(self, size, eps=1e-6, output_gate_type="silu", **factory):
        super().__init__()
        if output_gate_type not in {"swish", "silu", "sigmoid"}:
            raise ValueError(f"Unsupported output_gate_type: {output_gate_type}")
        self.weight = nn.Parameter(torch.ones(size, **factory))
        self.variance_epsilon = eps
        self.activation = "silu" if output_gate_type == "swish" else output_gate_type

    def forward(self, x, gate):
        value = x.float()
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.variance_epsilon)
        value = value.to(x.dtype) * self.weight
        gate = F.silu(gate.float()) if self.activation == "silu" else gate.float().sigmoid()
        return (value * gate).to(x.dtype)


class Qwen3_5TextRotaryEmbedding(nn.Module):
    def __init__(self, config, *, device=None):
        super().__init__()
        rope = config.rope_parameters
        dim = int(config.head_dim * rope.get("partial_rotary_factor", 1.0))
        inv_freq = rope["rope_theta"] ** (-torch.arange(0, dim, 2, device=device).float() / dim)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.mrope_section = rope.get("mrope_section", [11, 11, 10])

    def forward(self, x, position_ids):
        if position_ids.ndim == 2:
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
        if position_ids.ndim != 3 or position_ids.shape[0] != 3:
            raise ValueError("position_ids must have shape [B,T] or [3,B,T]")
        freq = position_ids.float().unsqueeze(-1) * self.inv_freq.float()
        # Interleave T/H/W frequencies; text positions are equal on all three axes.
        mixed = freq[0].clone()
        for axis in (1, 2):
            index = slice(axis, self.mrope_section[axis] * 3, 3)
            mixed[..., index] = freq[axis, ..., index]
        mixed = torch.cat((mixed, mixed), dim=-1)
        return mixed.cos().to(x.dtype), mixed.sin().to(x.dtype)


def apply_rotary(x, cos, sin):
    dim = cos.shape[-1]
    rotated, tail = x[..., :dim], x[..., dim:]
    first, second = rotated.chunk(2, dim=-1)
    rotated = rotated * cos[:, None] + torch.cat((-second, first), -1) * sin[:, None]
    return torch.cat((rotated, tail), dim=-1)


def gated_delta_rule(query, key, value, log_decay, beta):
    """Differentiable FP32 recurrence, with grouped Q/K heads and L2 norm."""
    dtype = query.dtype
    query, key, value = query.float(), key.float(), value.float()
    query = query * torch.rsqrt(query.square().sum(-1, keepdim=True) + 1e-6)
    key = key * torch.rsqrt(key.square().sum(-1, keepdim=True) + 1e-6)
    groups = value.shape[2] // key.shape[2]
    query = query.repeat_interleave(groups, dim=2) * query.shape[-1] ** -0.5
    key = key.repeat_interleave(groups, dim=2)
    state = value.new_zeros(value.shape[0], value.shape[2], key.shape[-1], value.shape[-1])
    outputs = []
    for t in range(value.shape[1]):
        q, k, v = query[:, t], key[:, t], value[:, t]
        state = state * log_decay[:, t].float().exp()[..., None, None]
        prediction = (state * k.unsqueeze(-1)).sum(-2)
        update = (v - prediction) * beta[:, t].float().unsqueeze(-1)
        state = state + k.unsqueeze(-1) * update.unsqueeze(-2)
        outputs.append((state * q.unsqueeze(-1)).sum(-2))
    return torch.stack(outputs, dim=1).to(dtype)


class Qwen3_5GatedDeltaNet(nn.Module):
    def __init__(self, config, layer_idx, **factory):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.conv1d = nn.Conv1d(
            self.conv_dim, self.conv_dim, config.linear_conv_kernel_dim,
            groups=self.conv_dim, padding=config.linear_conv_kernel_dim - 1, bias=False, **factory,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads, **factory))
        # Decay arithmetic and parameter stay FP32, including BF16 construction.
        self.A_log = nn.Parameter(torch.empty(self.num_v_heads, device=factory.get("device")).uniform_(0.01, 16).log())
        self.norm = Qwen3_5RMSNormGated(
            self.head_v_dim, config.rms_norm_eps, config.output_gate_type, **factory,
        )
        self.out_proj = nn.Linear(self.value_dim, config.hidden_size, bias=False, **factory)
        self.in_proj_qkv = nn.Linear(config.hidden_size, self.conv_dim, bias=False, **factory)
        self.in_proj_z = nn.Linear(config.hidden_size, self.value_dim, bias=False, **factory)
        self.in_proj_b = nn.Linear(config.hidden_size, self.num_v_heads, bias=False, **factory)
        self.in_proj_a = nn.Linear(config.hidden_size, self.num_v_heads, bias=False, **factory)
        self.delta_rule = gated_delta_rule

    def forward(self, hidden_states, attention_mask=None):
        if attention_mask is not None:
            hidden_states = hidden_states * attention_mask[..., None].to(hidden_states.dtype)
        batch, length, _ = hidden_states.shape
        qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        qkv = F.silu(self.conv1d(qkv)[..., :length]).transpose(1, 2)
        q, k, v = qkv.split((self.key_dim, self.key_dim, self.value_dim), dim=-1)
        q = q.reshape(batch, length, self.num_k_heads, self.head_k_dim)
        k = k.reshape_as(q)
        v = v.reshape(batch, length, self.num_v_heads, self.head_v_dim)
        z = self.in_proj_z(hidden_states).reshape_as(v)
        beta = self.in_proj_b(hidden_states).sigmoid()
        decay = -self.A_log.float().exp() * F.softplus(self.in_proj_a(hidden_states).float() + self.dt_bias)
        output = self.norm(self.delta_rule(q, k, v, decay, beta), z)
        return self.out_proj(output.reshape(batch, length, self.value_dim))


class Qwen3_5Attention(nn.Module):
    def __init__(self, config, layer_idx, **factory):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.use_sdpa = False
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim * 2, bias=config.attention_bias, **factory)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias, **factory)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias, **factory)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias, **factory)
        self.q_norm = Qwen3_5RMSNorm(self.head_dim, config.rms_norm_eps, **factory)
        self.k_norm = Qwen3_5RMSNorm(self.head_dim, config.rms_norm_eps, **factory)

    def forward(self, x, position_embeddings, attention_mask):
        batch, length, _ = x.shape
        q, gate = self.q_proj(x).reshape(batch, length, -1, 2 * self.head_dim).chunk(2, -1)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).reshape(batch, length, -1, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).reshape(batch, length, -1, self.head_dim).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        if self.use_sdpa:
            output = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attention_mask, is_causal=attention_mask is None,
                enable_gqa=True, dropout_p=self.config.attention_dropout if self.training else 0.,
            )
        else:
            k = k.repeat_interleave(self.num_key_value_groups, dim=1)
            v = v.repeat_interleave(self.num_key_value_groups, dim=1)
            scores = (q @ k.transpose(-1, -2)) * self.scaling + attention_mask
            probs = scores.softmax(-1, dtype=torch.float32).to(q.dtype)
            probs = F.dropout(probs, self.config.attention_dropout, self.training)
            output = probs @ v
        output = output.transpose(1, 2).reshape(batch, length, -1)
        # Full attention always has a sigmoid gate; output_gate_type is for DeltaNet.
        return self.o_proj(output * gate.reshape(batch, length, -1).sigmoid())


class Qwen3_5MLP(nn.Module):
    def __init__(self, config, **factory):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False, **factory)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False, **factory)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False, **factory)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3_5DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx, **factory):
        super().__init__()
        self.block_type = config.layer_types[layer_idx]
        if self.block_type == "linear_attention":
            self.linear_attn = Qwen3_5GatedDeltaNet(config, layer_idx, **factory)
        else:
            self.self_attn = Qwen3_5Attention(config, layer_idx, **factory)
        self.mlp = Qwen3_5MLP(config, **factory)
        self.input_layernorm = Qwen3_5RMSNorm(config.hidden_size, config.rms_norm_eps, **factory)
        self.post_attention_layernorm = Qwen3_5RMSNorm(config.hidden_size, config.rms_norm_eps, **factory)

    def forward(self, x, position_embeddings, causal_mask, padding_mask):
        normed = self.input_layernorm(x)
        if self.block_type == "linear_attention":
            output = self.linear_attn(normed, padding_mask)
        else:
            output = self.self_attn(normed, position_embeddings, causal_mask)
        x = x + output
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen3_5TextModel(nn.Module):
    def __init__(self, config, **factory):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id, **factory)
        self.layers = nn.ModuleList([
            Qwen3_5DecoderLayer(config, i, **factory) for i in range(config.num_hidden_layers)
        ])
        self.norm = Qwen3_5RMSNorm(config.hidden_size, config.rms_norm_eps, **factory)
        self.rotary_emb = Qwen3_5TextRotaryEmbedding(config, device=factory.get("device"))
        self.gradient_checkpointing = False
        self.checkpoint_start_layer = 0

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None, use_cache=False):
        if use_cache:
            raise NotImplementedError("KV/recurrent caches are not implemented; use_cache=False is required")
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if x.ndim != 3 or x.shape[1] == 0:
            raise ValueError("Expected nonempty inputs with shape [batch, sequence, hidden]")
        batch, length, _ = x.shape
        allowed = torch.ones(length, length, dtype=torch.bool, device=x.device).tril()[None, None]
        if attention_mask is not None:
            if attention_mask.shape != (batch, length):
                raise ValueError("Only 2D padding masks with shape [batch, sequence] are supported")
            if not torch.all((attention_mask == 0) | (attention_mask == 1)):
                raise ValueError("attention_mask must contain only 0 and 1")
            allowed = allowed & attention_mask[:, None, None, :].bool()
        causal_mask = torch.zeros(allowed.shape, dtype=x.dtype, device=x.device).masked_fill(
            ~allowed, torch.finfo(x.dtype).min,
        )
        if position_ids is None:
            position_ids = torch.arange(length, device=x.device)[None].expand(batch, -1)
        if position_ids.shape[-2:] != (batch, length):
            raise ValueError("position_ids batch and sequence dimensions must match input")
        embeddings = self.rotary_emb(x, position_ids)
        for i, layer in enumerate(self.layers):
            implicit = (attention_mask is None and layer.block_type == "full_attention"
                        and layer.self_attn.use_sdpa)
            args = (x, embeddings, None if implicit else causal_mask, attention_mask)
            if self.gradient_checkpointing and i >= self.checkpoint_start_layer and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                x = checkpoint(layer, *args, use_reentrant=False)
            else:
                x = layer(*args)
        return BaseModelOutput(last_hidden_state=self.norm(x))


class Qwen3_5ForCausalLM(nn.Module):
    def __init__(self, config, *, device=None, dtype=None):
        super().__init__()
        self.config = config
        self.model = Qwen3_5TextModel(config, device=device, dtype=dtype)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False, device=device, dtype=dtype)
        self.apply(self._init_weights)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding, nn.Conv1d)):
            nn.init.normal_(module.weight, std=self.config.initializer_range)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)
            if isinstance(module, nn.Embedding) and module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None, labels=None, use_cache=False, logits_to_keep=0):
        if not isinstance(logits_to_keep, int) or logits_to_keep < 0:
            raise ValueError("logits_to_keep must be a nonnegative integer")
        if labels is not None and logits_to_keep:
            raise ValueError("Training with labels requires logits_to_keep=0")
        result = self.model(input_ids, attention_mask, position_ids, inputs_embeds, use_cache)
        hidden = result.last_hidden_state[:, -logits_to_keep:, :] if logits_to_keep else result.last_hidden_state
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            if labels.shape != logits.shape[:2]:
                raise ValueError("labels must match [batch, sequence]")
            # The target at position t+1 supervises the logits at position t.
            loss = F.cross_entropy(
                logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                labels[:, 1:].reshape(-1), ignore_index=-100,
            )
        return CausalLMOutput(logits=logits, loss=loss)


def build_model(config_path, *, text_only=True, device="meta", dtype=torch.bfloat16):
    """Construct local architecture; meta by default. Does not load weights."""
    if not text_only:
        raise NotImplementedError("Only the independent text model is implemented")
    config = Qwen3_5TextConfig.from_pretrained(config_path)
    return Qwen3_5ForCausalLM(config, device=device, dtype=dtype)
