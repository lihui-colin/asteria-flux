from types import SimpleNamespace

import pytest
import torch
from tokenizers import pre_tokenizers
from tokenizers.decoders import DecodeStream

from asteria_flux.generate import generate, sample_token, validate_sampling
from asteria_flux.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig
from asteria_flux.models.qwen3_5.tokenization_gguf import GGUFTokenizer


class ScriptedModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(8, 4)
        self.config = SimpleNamespace(vocab_size=8, max_position_embeddings=32)
        self.prefixes = []

    def forward(self, input_ids, *, use_cache, logits_to_keep):
        assert not use_cache and logits_to_keep == 1
        assert not torch.is_grad_enabled()
        self.prefixes.append(input_ids[0].tolist())
        token = [3, 4, 1][len(self.prefixes) - 1]
        logits = torch.full((1, 1, 8), -10.0)
        logits[0, 0, token] = 10
        return SimpleNamespace(logits=logits)


def test_generate_eos_stream_prefix_and_train_state():
    model = ScriptedModel().train()
    prompt = torch.tensor([[5, 6]])
    streamed = []
    result = generate(model, prompt, eos_token_ids={1}, max_new_tokens=10, on_token=streamed.append)
    assert result.generated_token_ids == streamed == [3, 4, 1]
    assert result.prompt_token_ids == [5, 6]
    assert result.finish_reason == "eos"
    assert model.prefixes == [[5, 6], [5, 6, 3], [5, 6, 3, 4]]
    assert prompt.tolist() == [[5, 6]]
    assert model.training


@pytest.mark.parametrize("limit,expected", [(0, []), (2, [3, 4])])
def test_generate_length(limit, expected):
    model = ScriptedModel().eval()
    result = generate(model, torch.tensor([[5]]), max_new_tokens=limit)
    assert result.generated_token_ids == expected
    assert result.finish_reason == "length"
    assert not model.training


def test_invalid_generation_and_state_restoration():
    model = ScriptedModel().train()
    with pytest.raises(ValueError, match="context"):
        generate(model, torch.tensor([[1]]), max_new_tokens=33)
    with pytest.raises(ValueError, match="vocabulary"):
        generate(model, torch.tensor([[99]]), max_new_tokens=1)
    with pytest.raises(ValueError, match="nonempty"):
        generate(model, torch.empty(1, 0, dtype=torch.long), max_new_tokens=1)
    def fail(_):
        raise RuntimeError("callback failure")
    with pytest.raises(RuntimeError, match="callback"):
        generate(model, torch.tensor([[1]]), max_new_tokens=1, on_token=fail)
    assert model.training


@pytest.mark.parametrize("args", [(-1, 0, 0, 1, 1), (1, -0.1, 0, 1, 1), (1, 1, -1, 1, 1),
                                 (1, 1, 0, 0, 1), (1, 1, 0, 1.1, 1), (1, 1, 0, 1, 0),
                                 (1, float('nan'), 0, 1, 1)])
def test_bad_sampling_args(args):
    with pytest.raises(ValueError):
        validate_sampling(*args)


def test_sampling_filters_repetition_and_seed():
    scores = torch.tensor([5.0, -2.0, 4.0])
    assert sample_token(scores, []) == 0
    assert sample_token(scores, [0], repetition_penalty=2) == 2
    assert sample_token(torch.tensor([-1.0, -1.5]), [0], repetition_penalty=2) == 1
    assert sample_token(scores, [], temperature=1, top_k=1) == 0
    assert sample_token(scores, [], temperature=1, top_p=0.1) == 0
    def draws():
        generator = torch.Generator().manual_seed(123)
        return [sample_token(torch.zeros(4), [], temperature=0.7, generator=generator) for _ in range(20)]
    assert draws() == draws()
    assert len(set(draws())) > 1
    with pytest.raises(ValueError, match="finite"):
        sample_token(torch.tensor([0.0, float('nan')]), [])


def test_last_logits_and_real_model_generation():
    config = Qwen3_5TextConfig(
        hidden_size=16, intermediate_size=32, vocab_size=32, num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"], num_attention_heads=2,
        num_key_value_heads=1, head_dim=8, linear_num_key_heads=1, linear_num_value_heads=2,
        linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4,
        max_position_embeddings=64,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000,
                         "partial_rotary_factor": 0.5, "mrope_section": [1, 1, 0]},
    )
    torch.manual_seed(2)
    model = Qwen3_5ForCausalLM(config).eval()
    prompt = torch.tensor([[1, 3, 5]])
    torch.testing.assert_close(model(prompt).logits[:, -1:], model(prompt, logits_to_keep=1).logits)
    with pytest.raises(ValueError, match="labels"):
        model(prompt, labels=prompt, logits_to_keep=1)
    with torch.inference_mode():
        expected = []
        sequence = prompt.clone()
        for _ in range(3):
            token = model(sequence).logits[:, -1].argmax(-1).item()
            expected.append(token)
            sequence = torch.cat((sequence, torch.tensor([[token]])), dim=1)
    result = generate(model, prompt, max_new_tokens=3)
    assert result.generated_token_ids == expected


@pytest.fixture
def byte_tokenizer():
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tokens = alphabet + ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    template = "{% for m in messages %}<|im_start|>{{m.role}}\n{{m.content}}<|im_end|>\n{% endfor %}<|im_start|>assistant\n"
    return GGUFTokenizer(tokens, [], [1] * 256 + [3, 3, 3], eos_token_id=258,
                         bos_token_id=256, chat_template=template)


def test_byte_stream_chinese_emoji_and_specials(byte_tokenizer):
    t = byte_tokenizer
    text = "Hello 中文🙂 e\u0301\n"
    ids = t.encode(text)
    assert t.decode(ids) == text
    stream = DecodeStream(skip_special_tokens=True)
    parts = [stream.step(t.backend, token_id) for token_id in ids]
    assert any(part is None for part in parts)
    assert ''.join(part for part in parts if part) == text
    assert t.encode("<|im_end|>") == [258]
    assert t.decode([258]) == ''
    assert t.eos_token_ids == {256, 258}
    assert t.render_chat("你好").endswith("<|im_start|>assistant")
    assert t.encode(" hi")[0] != t.encode("hi")[0]


def test_gguf_generation_markers_are_transparent_for_inference(byte_tokenizer):
    byte_tokenizer.chat_template = (
        "{{ messages[0].content }}\n"
        "{%- generation %}{{ 'assistant' }}{%- endgeneration %}\n"
        "{{ '!' }}"
    )
    assert byte_tokenizer.render_chat("hello") == "helloassistant!"
