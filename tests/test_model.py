"""Transformers is used only as the numerical/structure oracle in tests."""
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from transformers import Qwen3_5Config, Qwen3_5ForCausalLM as ReferenceModel

from asteria_flux.models.qwen3_5 import (
    Qwen3_5ForCausalLM,
    Qwen3_5TextConfig,
    build_model,
)

CONFIG = Path(__file__).resolve().parents[1] / "configs/qwen3.8-27b"


@pytest.fixture
def small_config(tmp_path):
    config = json.loads((CONFIG / "config.json").read_text())
    config["text_config"].update(
        hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"], num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, linear_num_key_heads=1,
        linear_num_value_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
        vocab_size=64, eos_token_id=2, bos_token_id=1,
    )
    config["text_config"]["rope_parameters"]["mrope_section"] = [1, 1, 0]
    (tmp_path / "config.json").write_text(json.dumps(config))
    return tmp_path


def test_real_architecture_on_meta():
    text = build_model(CONFIG)
    with torch.device("meta"):
        reference = ReferenceModel(Qwen3_5Config.from_pretrained(CONFIG).text_config)
    ours, theirs = text.state_dict(), reference.state_dict()
    assert ours.keys() == theirs.keys()
    assert all(ours[name].shape == theirs[name].shape for name in ours)
    assert sum(p.numel() for p in text.parameters()) == 26_895_998_464
    assert len(text.model.layers) == 64
    assert text.config.layer_types.count("full_attention") == 16
    assert text.config.layer_types.count("linear_attention") == 48
    assert all(p.is_meta for p in text.parameters())
    assert all(not type(m).__module__.startswith("transformers") for m in text.modules())


@pytest.mark.parametrize("padding", ["none", "left", "right"])
def test_logits_loss_and_gradients_match_transformers(small_config, padding):
    torch.manual_seed(42)
    config = Qwen3_5Config.from_pretrained(small_config).text_config
    config._attn_implementation = "eager"
    reference = ReferenceModel(config).eval()
    model = build_model(small_config, device="cpu", dtype=torch.float32).eval()
    model.load_state_dict(reference.state_dict(), strict=True)
    tokens = torch.tensor([[1, 5, 7, 8, 2], [1, 9, 4, 6, 2]])
    mask = torch.ones_like(tokens)
    if padding == "left":
        mask[0, :2] = 0
    elif padding == "right":
        mask[0, -2:] = 0
    labels = tokens.masked_fill(mask == 0, -100)
    # Nonzero offsets also exercise RoPE rather than only position zero.
    positions = torch.arange(5).expand(2, -1) + 3
    kwargs = dict(input_ids=tokens, labels=labels, attention_mask=mask,
                  position_ids=positions, use_cache=False)
    expected, actual = reference(**kwargs), model(**kwargs)
    valid = mask.bool()
    torch.testing.assert_close(actual.logits[valid], expected.logits[valid], atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(actual.loss, expected.loss, atol=2e-6, rtol=2e-5)
    actual.loss.backward()
    expected.loss.backward()
    ref_params = dict(reference.named_parameters())
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        torch.testing.assert_close(parameter.grad, ref_params[name].grad, atol=3e-6, rtol=3e-4, msg=name)


def test_causality_and_inputs_embeds(small_config):
    model = build_model(small_config, device="cpu", dtype=torch.float32).eval()
    tokens = torch.tensor([[1, 5, 7, 2]])
    a = model(tokens).logits
    b = model(torch.tensor([[1, 5, 8, 9]])).logits
    torch.testing.assert_close(a[:, :2], b[:, :2])
    torch.testing.assert_close(a, model(inputs_embeds=model.model.embed_tokens(tokens)).logits)
    with pytest.raises(NotImplementedError, match="cache"):
        model(tokens, use_cache=True)
    with pytest.raises(NotImplementedError, match="text"):
        build_model(small_config, text_only=False)


@pytest.mark.parametrize("gate_type", ["swish", "silu", "sigmoid"])
def test_output_gate_type(small_config, gate_type):
    config = Qwen3_5TextConfig.from_pretrained(small_config)
    config = Qwen3_5TextConfig(**(config.to_dict() | {"output_gate_type": gate_type}))
    model = Qwen3_5ForCausalLM(config)
    norm = model.model.layers[0].linear_attn.norm
    assert norm.activation == ("silu" if gate_type == "swish" else gate_type)
    x, gate = torch.randn(2, 3, 16), torch.randn(2, 3, 16)
    normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + config.rms_norm_eps)
    activation = gate.sigmoid() if gate_type == "sigmoid" else torch.nn.functional.silu(gate)
    torch.testing.assert_close(norm(x, gate), normalized * activation)
    norm(x, gate).sum().backward()
    assert torch.isfinite(norm.weight.grad).all()


def test_invalid_gate_fails_early(small_config):
    config = Qwen3_5TextConfig.from_pretrained(small_config).to_dict()
    config["output_gate_type"] = "unknown"
    with pytest.raises(ValueError, match="output_gate_type"):
        Qwen3_5TextConfig(**config)


@pytest.mark.parametrize("dtype,length", [(torch.float32, 70), (torch.bfloat16, 9)])
def test_long_sequence_and_bfloat16(small_config, dtype, length):
    torch.manual_seed(17)
    config = Qwen3_5Config.from_pretrained(small_config).text_config
    config._attn_implementation = "eager"
    reference = ReferenceModel(config).to(dtype).eval()
    model = build_model(small_config, device="cpu", dtype=dtype).eval()
    model.load_state_dict(reference.state_dict(), strict=True)
    tokens = torch.randint(0, 64, (1, length))
    expected = reference(input_ids=tokens, use_cache=False).logits
    actual = model(input_ids=tokens).logits
    tolerance = 2e-3 if dtype == torch.bfloat16 else 2e-6
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    actual.float().square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_import_and_build_without_transformers():
    # Fresh interpreter with imports of Transformers forbidden, including indirect imports.
    code = '''
import builtins
original = builtins.__import__
def guard(name, *args, **kwargs):
    if name == "transformers" or name.startswith("transformers."):
        raise AssertionError("Transformers must not be imported")
    return original(name, *args, **kwargs)
builtins.__import__ = guard
from asteria_flux.models.qwen3_5 import build_model
model = build_model("configs/qwen3.8-27b")
assert all(p.is_meta for p in model.parameters())
'''
    subprocess.run([sys.executable, "-c", code], check=True, cwd=CONFIG.parents[1])
