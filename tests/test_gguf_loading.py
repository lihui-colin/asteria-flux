import json
import os
from types import SimpleNamespace

import gguf
import numpy as np
import pytest
import torch

from asteria_flux.models.qwen3_5.gguf_loading import (
    NativeDequantizer, decode_tensor, load_gguf_model, tensor_mappings, transform_tensor,
)
from asteria_flux.models.qwen3_5 import Qwen3_5TextConfig
from tools.qwen3_5.verify_gguf import compare_logits, read_reference
from tools.qwen3_5.export_float_reference import export_float_reference


def write_fixture(path, model, *, missing=False, extra=False, wrong_hidden=False, metadata=None,
                  interval=False, recurrent=None, rotated=False, ternary_down=False,
                  half_gates=False, merged=False):
    config = model.config
    writer = gguf.GGUFWriter(str(path), "qwen35")
    ints = {
        "context_length": 128, "block_count": 2, "embedding_length": 999 if wrong_hidden else 32,
        "feed_forward_length": config.intermediate_size, "attention.head_count": 2,
        "attention.head_count_kv": 1, "attention.key_length": 16,
        "attention.value_length": 16, "ssm.conv_kernel": 4,
        "ssm.state_size": 8, "ssm.group_count": 2, "ssm.time_step_rank": 6,
        "ssm.inner_size": 48, "rope.dimension_count": 4,
    }
    ints.update(metadata or {})
    for key, value in ints.items():
        if value is None:
            continue
        writer.add_uint32("qwen35." + key, value)
    writer.add_float32("qwen35.rope.freq_base", 10000000.0)
    writer.add_float32("qwen35.attention.layer_norm_rms_epsilon", 1e-6)
    writer.add_array("qwen35.rope.dimension_sections", [1, 1, 0, 0])
    if interval:
        writer.add_uint32("qwen35.full_attention_interval", 2)
    else:
        writer.add_array("qwen35.attention.recurrent_layers", recurrent or [True, False])
    # Explicit GGML V-head order for K=2, repeat=3: [0,3,1,4,2,5].
    heads = torch.tensor([0, 3, 1, 4, 2, 5])
    width = config.linear_value_head_dim
    channels = (heads[:, None] * width + torch.arange(width)).flatten()
    if rotated:
        folded = ["blk.0.ssm_out.weight", "blk.0.attn_qkv.weight", "blk.1.ffn_up.weight"]
        if ternary_down:
            folded = ["blk.1.ffn_down.weight"]
        widths = [256] if ternary_down else [32, 48]
        writer.add_uint32("prism.hadamard.version", 1)
        writer.add_uint32("prism.hadamard.block_size", 4)
        writer.add_string("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard")
        writer.add_string("prism.hadamard.axis", "input-last-dimension")
        writer.add_string("prism.hadamard.sign_mode", "explicit-post")
        writer.add_bool("prism.hadamard.gdn_v_grouped", True)
        writer.add_array("prism.hadamard.weight_names", folded)
        writer.add_array("prism.hadamard.sign_widths", widths)
        writer.add_array("prism.hadamard.sign_values", [-1, 1, 1, -1] * (sum(widths) // 4))
        matrix = torch.tensor([[1, 1, 1, 1], [1, -1, 1, -1],
                               [1, 1, -1, -1], [1, -1, -1, 1]]) / 2
    shared = {}
    for mapping in tensor_mappings(config):
        if missing and mapping.source == "output.weight":
            continue
        value = model.state_dict()[mapping.target].detach().clone()
        mode = mapping.transform
        if mode == "norm":
            value = value + 1
        elif mode == "a_log":
            value = -value.exp()[heads]
        elif mode == "head_rows":
            value = value[heads]
            if half_gates and value.ndim == 2:
                value = value.half()
        elif mode == "v_rows":
            value = value[channels]
        elif mode == "v_columns" and (not rotated or ternary_down):
            value = value[:, channels]
        elif mode in {"qkv", "conv"}:
            if mode == "conv":
                value = value.squeeze(1)
            qk = 2 * config.linear_num_key_heads * config.linear_key_head_dim
            value = torch.cat((value[:qk], value[qk:][channels]))
        if rotated and mapping.source in folded:
            value = ((value.reshape(-1, 4) @ matrix) * torch.tensor([-1, 1, 1, -1])).reshape_as(value)
            if ternary_down:
                kind = gguf.GGMLQuantizationType.TQ1_0
                writer.add_tensor(mapping.source, gguf.quantize(value.numpy(), kind), raw_dtype=kind)
                continue
        if merged and mapping.source in {"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight",
                                          "blk.0.ssm_alpha.weight", "blk.0.ssm_beta.weight"}:
            shared[mapping.source] = value
        else:
            writer.add_tensor(mapping.source, value.contiguous().numpy())
    if merged:
        for target, first, second in (("attn_qkv_gate", "attn_qkv", "attn_gate"),
                                      ("ssm_beta_alpha", "ssm_beta", "ssm_alpha")):
            value = torch.cat([shared[f"blk.0.{k}.weight"] for k in (first, second)])
            writer.add_tensor(f"blk.0.{target}.weight", value.contiguous().numpy())
    if extra:
        writer.add_tensor("unknown.weight", np.ones(4, np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_complete_gguf_load_and_forward(fixture_model, dtype):
    original, directory = fixture_model
    path = directory / "test.gguf"
    write_fixture(path, original)
    loaded, report = load_gguf_model(path, directory, dtype=dtype, chunk_elements=64)
    assert report["tensor_count"] == len(original.state_dict())
    assert not any(x.is_meta for x in list(loaded.parameters()) + list(loaded.buffers()))
    assert loaded.state_dict().keys() == original.state_dict().keys()
    if dtype == torch.float32:
        for name, weight in loaded.state_dict().items():
            torch.testing.assert_close(weight, original.state_dict()[name], atol=2e-7, rtol=1e-6)
    tokens = torch.tensor([[1, 3, 5, 8, 2]])
    result = loaded(input_ids=tokens, labels=tokens)
    assert torch.isfinite(result.logits).all()
    if dtype == torch.float32:
        torch.testing.assert_close(result.logits, original(tokens).logits, atol=2e-6, rtol=1e-5)
    result.loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in loaded.parameters())


def test_merged_floating_qkv_gate_and_beta_alpha_have_the_original_rows(fixture_model):
    original, directory = fixture_model
    path = directory / "merged.gguf"
    write_fixture(path, original, merged=True)
    loaded, report = load_gguf_model(path, directory)
    assert report["physical_tensor_count"] == len(original.state_dict()) - 2
    assert report["tensor_count"] == len(original.state_dict())
    for name, tensor in original.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], tensor, atol=2e-7, rtol=1e-6)


@pytest.mark.parametrize("defect", ["missing", "extra", "wrong_hidden"])
def test_reject_incompatible_gguf(fixture_model, defect):
    model, directory = fixture_model
    path = directory / "bad.gguf"
    write_fixture(path, model, **{defect: True})
    with pytest.raises(ValueError, match="mismatch"):
        load_gguf_model(path, directory)


def test_head_reordering_known_values(fixture_model):
    model, _ = fixture_model
    assert transform_tensor(torch.tensor([10, 40, 20, 50, 30, 60]), "head_rows", model.config).tolist() == [10, 20, 30, 40, 50, 60]
    with pytest.raises(ValueError, match="strictly negative"):
        transform_tensor(torch.ones(6), "a_log", model.config)


@pytest.mark.parametrize("kind", [gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.BF16, gguf.GGMLQuantizationType.F32])
def test_chunked_decode(kind):
    source = np.random.default_rng(12).standard_normal((9, 256)).astype(np.float32)
    packed = gguf.quantize(source, kind)
    tensor = SimpleNamespace(name="test", shape=np.array([256, 9]), tensor_type=kind, data=packed)
    actual = decode_tensor(tensor, chunk_elements=256)
    np.testing.assert_array_equal(actual.numpy(), gguf.dequantize(packed, kind))


def test_reference_reader_and_metrics(tmp_path):
    prefix = tmp_path / "sample"
    prefix.with_suffix(".tokens.json").write_text("[1, 2]")
    data = np.arange(8, dtype=np.float32).reshape(2, 4)
    with prefix.with_suffix(".logits.bin").open("wb") as stream:
        np.array([2, 4], dtype="<i4").tofile(stream)
        data.tofile(stream)
    ids, logits = read_reference(prefix)
    assert ids == [1, 2]
    metrics = compare_logits(logits, logits)
    assert metrics["max_abs_error"] == 0
    assert metrics["top1_agreement"] == 1
    assert metrics["mean_kl_reference_to_model"] == 0
    with pytest.raises(ValueError, match="Nonfinite"):
        compare_logits(logits * float("nan"), logits)


def test_top_token_disagreement_reports_both_scores_and_competitor_ranks():
    actual = torch.tensor([[4., 1., 0.], [8., 7.75, 6.]])
    reference = torch.tensor([[3., 1., 0.], [7.5, 8., 7.75]])
    report = compare_logits(actual, reference)
    assert report["top1_agreement"] == .5
    assert report["top1_differences"] == [
        dict(position=1, model_id=0, reference_id=1, model_logits=[8., 7.75],
             reference_logits=[7.5, 8.], model_rank_of_reference=2, reference_rank_of_model=3)]
    assert compare_logits(reference, reference)["top1_differences"] == []


@pytest.mark.skipif(not os.environ.get("ASTERIA_GGML_DEQUANT_LIBRARY"), reason="Optional C bridge not supplied")
def test_native_decoder_matches_numpy(fixture_model):
    original, directory = fixture_model
    path = directory / "native.gguf"
    write_fixture(path, original)
    library = os.environ["ASTERIA_GGML_DEQUANT_LIBRARY"]
    native = NativeDequantizer(library)
    for kind in (gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.BF16):
        source = np.random.default_rng(43).standard_normal((7, 256)).astype(np.float32)
        tensor = SimpleNamespace(name="test", shape=np.array([256, 7]), tensor_type=kind,
                                 data=gguf.quantize(source, kind))
        torch.testing.assert_close(decode_tensor(tensor, native=native), decode_tensor(tensor), rtol=0, atol=0)
    loaded, report = load_gguf_model(path, directory, dequant_library=library)
    assert report["dequantizer"] == "ggml C bridge"
    tokens = torch.tensor([[1, 3, 5, 8, 2]])
    torch.testing.assert_close(loaded(tokens).logits, original(tokens).logits, atol=2e-6, rtol=1e-5)


def test_float_reference_preserves_gguf_layout(fixture_model):
    model, directory = fixture_model
    source, target = directory / "source.gguf", directory / "float.gguf"
    write_fixture(source, model)
    provenance = export_float_reference(source, target)
    assert len(provenance["source_sha256"]) == 64
    original = gguf.GGUFReader(str(source))
    decoded = gguf.GGUFReader(str(target))
    assert len(original.tensors) == len(decoded.tensors)
    for a, b in zip(original.tensors, decoded.tensors):
        assert a.name == b.name and b.tensor_type == gguf.GGMLQuantizationType.F32
        np.testing.assert_array_equal(gguf.dequantize(a.data, a.tensor_type), b.data)
    with pytest.raises(ValueError, match="new file"):
        export_float_reference(source, target)


@pytest.mark.parametrize("interval", [False, True])
def test_metadata_config_load_without_json(fixture_model, interval):
    from asteria_flux.models.qwen3_5 import load_model
    original, directory = fixture_model
    path = directory / "metadata.gguf"
    write_fixture(path, original, interval=interval)
    (directory / "config.json").unlink()
    config = Qwen3_5TextConfig.from_gguf(path)
    assert config.layer_types == original.config.layer_types
    assert config.max_position_embeddings == 128
    assert config.vocab_size == 64
    assert config.output_gate_type == "silu"
    loaded, report = load_model(path)
    assert report["config_source"] == "gguf_metadata"
    ids = torch.tensor([[1, 3, 5, 8, 2]])
    torch.testing.assert_close(loaded(ids).logits, original(ids).logits, atol=2e-6, rtol=1e-5)
    loaded(ids, labels=ids).loss.backward()
    assert loaded.model.embed_tokens.weight.grad is not None
    # The generated config is a standalone, reloadable text config.
    (directory / "generated.json").write_text(json.dumps(config.to_dict()))
    assert Qwen3_5TextConfig.from_pretrained(directory / "generated.json").to_dict() == config.to_dict()


@pytest.mark.parametrize("metadata", [
    {"context_length": None}, {"context_length": 0}, {"ssm.inner_size": 47},
    {"attention.value_length": 8}, {"rope.dimension_count": 8},
])
def test_metadata_config_rejects_incomplete_or_inconsistent(fixture_model, metadata):
    original, directory = fixture_model
    path = directory / "bad_metadata.gguf"
    write_fixture(path, original, metadata=metadata)
    with pytest.raises(ValueError):
        Qwen3_5TextConfig.from_gguf(path)
