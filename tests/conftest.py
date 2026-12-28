"""Small hybrid Qwen checkpoint shared by GGUF and quantization tests."""
import json

import pytest
import torch

from asteria_flux.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig


@pytest.fixture
def fixture_model(tmp_path):
    config = Qwen3_5TextConfig(
        hidden_size=32, intermediate_size=64, vocab_size=64, num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=6, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_conv_kernel_dim=4, max_position_embeddings=128,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000.0,
                         "partial_rotary_factor": 0.25, "mrope_section": [1, 1, 0]},
    )
    (tmp_path / "config.json").write_text(json.dumps(config.to_dict()))
    torch.manual_seed(5)
    model = Qwen3_5ForCausalLM(config).eval()
    # Exercise inverse norm/decay transforms on nontrivial values.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "norm" in name:
                parameter.add_(torch.randn_like(parameter) * 0.1)
    return model, tmp_path
