"""Independent Qwen3.5/Qwen3.8 text architecture.

GGUF loading and tokenization are explicit submodule imports so constructing a
model does not require those optional runtime dependencies.
"""
from .configuration_qwen3_5 import Qwen3_5TextConfig
from .modeling_qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextModel, build_model
from .loading import load_model

__all__ = ["Qwen3_5TextConfig", "Qwen3_5TextModel", "Qwen3_5ForCausalLM", "build_model", "load_model"]
