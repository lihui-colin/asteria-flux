import json

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen3_5Config, Qwen3_5ForCausalLM

from asteria_flux.models.qwen3_5 import load_model

pytest_plugins = ["test_model"]


@pytest.mark.parametrize("kind", ["safe", "sharded", "bin", "bin_sharded", "multimodal", "tied"])
def test_hf_roundtrip(small_config, kind):
    config = Qwen3_5Config.from_pretrained(small_config).text_config
    config._attn_implementation = "eager"
    if kind == "tied":
        config.tie_word_embeddings = True
    reference = Qwen3_5ForCausalLM(config).eval()
    if kind in {"safe", "sharded", "tied"}:
        reference.save_pretrained(small_config, max_shard_size="2KB" if kind == "sharded" else "5GB")
    else:
        state = reference.state_dict()
        if kind == "multimodal":
            state = {"model.language_model." + k.removeprefix("model.") if k.startswith("model.") else k: v for k, v in state.items()}
            state["model.visual.test.weight"] = torch.ones(2)
            save_file(state, small_config / "model.safetensors")
        elif kind == "bin_sharded":
            items = list(state.items())
            shards = [dict(items[::2]), dict(items[1::2])]
            index = {}
            for i, shard in enumerate(shards):
                name = f"pytorch_model-{i}.bin"
                torch.save(shard, small_config / name)
                index.update({k: name for k in shard})
            (small_config / "pytorch_model.bin.index.json").write_text(json.dumps({"weight_map": index}))
        else:
            torch.save(state, small_config / "pytorch_model.bin")
    model, audit = load_model(small_config)
    ids = torch.tensor([[1, 3, 5, 2]])
    with torch.no_grad():
        torch.testing.assert_close(model(ids).logits, reference(ids, use_cache=False).logits, atol=2e-6, rtol=2e-5)
    assert not any(t.is_meta for t in (*model.parameters(), *model.buffers()))
    assert audit["format"] == "hf"
    if kind == "tied":
        assert model.lm_head.weight is model.model.embed_tokens.weight
    model(ids, labels=ids).loss.backward()
    assert model.model.embed_tokens.weight.grad is not None


@pytest.mark.parametrize("damage", ["missing", "extra", "shape", "nan", "index", "quantized"])
def test_hf_rejects_invalid_checkpoint(small_config, damage):
    reference = Qwen3_5ForCausalLM(Qwen3_5Config.from_pretrained(small_config).text_config)
    state = reference.state_dict()
    key = next(iter(state))
    if damage == "missing":
        del state[key]
    elif damage == "extra":
        state["unknown.weight"] = torch.ones(2)
    elif damage == "shape":
        state[key] = torch.ones(1)
    elif damage == "nan":
        state[key].fill_(float("nan"))
    elif damage == "quantized":
        path = small_config / "config.json"
        config = json.loads(path.read_text())
        config["quantization_config"] = {"quant_method": "gptq"}
        path.write_text(json.dumps(config))
    save_file(state, small_config / "model.safetensors")
    if damage == "index":
        (small_config / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "missing.safetensors" for k in state}}))
    with pytest.raises(ValueError):
        load_model(small_config)


def test_hf_generation_cli(small_config):
    import subprocess
    import sys
    from tokenizers import Tokenizer, models, pre_tokenizers
    from asteria_flux.models.qwen3_5.tokenization_hf import HFTokenizer

    config = Qwen3_5Config.from_pretrained(small_config).text_config
    Qwen3_5ForCausalLM(config).save_pretrained(small_config)
    vocab = {f"t{i}": i for i in range(64)}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="t0"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.save(str(small_config / "tokenizer.json"))
    (small_config / "chat_template.jinja").write_text("{{ messages[-1]['content'] }}")
    tokenizer = HFTokenizer(small_config)
    assert tokenizer.encode(tokenizer.render_chat("t1 t3")) == [1, 3]
    assert tokenizer.eos_token_ids == {2}
    output = small_config / "result.json"
    subprocess.run([
        sys.executable, "-m", "examples.qwen3_5.generate", "--hf", str(small_config),
        "--prompt", "t1 t3", "--max-new-tokens", "1", "--threads", "1",
        "--output", str(output),
    ], check=True, capture_output=True, text=True)
    report = json.loads(output.read_text())
    assert report["format"] == "hf"
    assert report["prompt_token_ids"] == [1, 3]
    assert len(report["generated_token_ids"]) == 1


def test_text_backbone_audits_declared_mtp_head(small_config):
    reference = Qwen3_5ForCausalLM(Qwen3_5Config.from_pretrained(small_config).text_config)
    state = reference.state_dict()
    state["mtp.fc.weight"] = torch.zeros(32, 64)
    save_file(state, small_config / "model.safetensors")
    model, audit = load_model(small_config)
    assert audit["skipped_mtp_tensors"] == ["mtp.fc.weight"]
    torch.testing.assert_close(model.lm_head.weight, reference.lm_head.weight)
    assert len(model.model.layers) == 2
