"""Standalone configuration for the Qwen3.5/Qwen3.8 text architecture."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace


class Qwen3_5TextConfig(SimpleNamespace):
    """Local JSON config; accepts a text config or a multimodal config envelope."""

    def __deepcopy__(self, memo):
        # SimpleNamespace's default protocol calls the constructor without the
        # required architecture. Reconstruct a validated copy for local tuning.
        return type(self)(**copy.deepcopy(vars(self), memo))

    def __init__(self, **values):
        defaults = dict(
            model_type="qwen3_5_text", attention_bias=False, attention_dropout=0.0,
            hidden_act="silu", initializer_range=0.02, rms_norm_eps=1e-6,
            pad_token_id=None, tie_word_embeddings=False, output_gate_type="silu",
            attn_output_gate=True, full_attention_interval=4,
        )
        defaults.update(values)
        super().__init__(**defaults)
        if self.model_type != "qwen3_5_text":
            raise ValueError(f"Unsupported text model_type: {self.model_type}")
        required = (
            "hidden_size", "intermediate_size", "vocab_size", "num_hidden_layers",
            "num_attention_heads", "num_key_value_heads", "head_dim",
            "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
            "linear_value_head_dim", "linear_conv_kernel_dim", "rope_parameters",
        )
        missing = [key for key in required if not hasattr(self, key)]
        if missing:
            raise ValueError(f"Missing text architecture fields: {missing}")
        for key in required[:-1]:
            if not isinstance(getattr(self, key), int) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if not hasattr(self, "layer_types"):
            self.layer_types = [
                "full_attention" if (i + 1) % self.full_attention_interval == 0
                else "linear_attention" for i in range(self.num_hidden_layers)
            ]
        if len(self.layer_types) != self.num_hidden_layers or any(
            kind not in {"linear_attention", "full_attention"} for kind in self.layer_types
        ):
            raise ValueError("layer_types must specify one supported type per layer")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("Attention heads must be divisible by KV heads")
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise ValueError("Linear value heads must be divisible by key heads")
        if self.output_gate_type not in {"swish", "silu", "sigmoid"}:
            raise ValueError(f"Unsupported output_gate_type: {self.output_gate_type}")
        if self.hidden_act not in {"silu", "swish"}:
            raise ValueError("This implementation supports SiLU MLP/convolution only")
        if not self.attn_output_gate:
            raise ValueError("This architecture requires the full-attention output gate")
        if self.rope_parameters.get("rope_type", "default") != "default":
            raise ValueError("Only default RoPE is implemented")
        if not self.rope_parameters.get("mrope_interleaved", True):
            raise ValueError("Only interleaved mRoPE is implemented")
        dim = int(self.head_dim * self.rope_parameters.get("partial_rotary_factor", 1.0))
        if dim <= 0 or dim % 2 or dim > self.head_dim:
            raise ValueError("Rotary dimension must be positive, even, and <= head_dim")

    @classmethod
    def from_pretrained(cls, config_path):
        path = Path(config_path)
        if path.is_dir():
            path = path / "config.json"
        values = json.loads(path.read_text())
        if "text_config" in values:
            if values.get("model_type") != "qwen3_5":
                raise ValueError("Expected a qwen3_5 config envelope")
            text = dict(values["text_config"])
            text.setdefault("tie_word_embeddings", values.get("tie_word_embeddings", False))
            values = text
        return cls(**values)

    @classmethod
    def from_gguf(cls, path):
        """Construct text config from GGUF metadata and tensor headers only."""
        import gguf
        from .configuration_gguf import config_from_gguf_reader
        return config_from_gguf_reader(gguf.GGUFReader(str(path)))

    def to_dict(self):
        return dict(vars(self))
