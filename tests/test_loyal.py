"""Public format and inference checks for the Loyal-style Qwen3.8 student."""
import os

import pytest
import gguf
import numpy as np
import torch

from test_gguf_loading import write_fixture
from asteria_flux.models.qwen3_5 import load_model


def test_backward_probe_separates_gradient_drift_from_forward_values():
    from tools.loyal.backward_check import repeats

    x = torch.tensor([0., 1.], requires_grad=True)
    dy = torch.ones_like(x)
    same = repeats(lambda z: z * 2, {"x": x}, dy, 2)
    assert all(item == {"output": 0, "x": 0} for item in same["changed"])
    # The output remains zero on the first coordinate as the derivative changes.
    coeff = iter([2., 2., 3.])
    result = repeats(lambda z: z * torch.tensor([next(coeff), 1.]), {"x": x}, dy, 2)
    assert result["changed"] == [{"output": 0, "x": 0}, {"output": 0, "x": 1}]
    assert result["max_abs"] == {"output": 0, "x": 1}
    assert x.grad is None
    with pytest.raises(ValueError):
        repeats(lambda x: x, {"x": x}, dy, 0)
    with pytest.raises(FloatingPointError):
        repeats(lambda x: x * float("nan"), {"x": x}, dy, 1)


@pytest.mark.skipif(os.environ.get("ASTERIA_FLA") != "1", reason="Optional CUDA prefill")
def test_teacher_with_cpu_vocabulary_preserves_hidden_states_and_output_head(fixture_model):
    import copy

    from tools.loyal.teacher import place_backbone, teacher_hidden

    model, _ = fixture_model
    original = copy.deepcopy(model).to("cuda")
    ids = np.arange(12, dtype=np.int32).reshape(2, 6)
    with torch.inference_mode():
        expected = original.model(torch.tensor(ids, device="cuda").long()).last_hidden_state
        place_backbone(model, "cuda")
        actual = teacher_hidden(model, ids)
    assert model.model.embed_tokens.weight.device.type == model.lm_head.weight.device.type == "cpu"
    assert actual.device.type == "cuda"
    assert torch.equal(model.lm_head.weight, original.lm_head.weight.cpu())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_cardinality_sweep_agrees_with_packed_fp16_scales_for_all_k():
    from asteria_flux.quantization.ternary import pack_tq1, quantize_topk, unpack_tq1
    from tools.loyal.support_sweep import sweep_groups

    rng = torch.Generator().manual_seed(38)
    x = torch.randint(1, 800, (3, 512), generator=rng).float() / 8192
    x[:, 1::2].neg_()
    losses = []
    for k in range(1, 257):
        q, scale = unpack_tq1(pack_tq1(*quantize_topk(x, k)))
        residual = x.double().reshape(-1, 256) - q.reshape(-1, 256) * scale.double().reshape(-1, 1)
        losses.append(residual.square().sum(1).numpy())
    measured = sweep_groups(x.reshape(-1, 256).numpy())
    np.testing.assert_allclose(measured["sse"], np.sum(losses, axis=1), atol=1e-12)
    assert measured["energy"] == pytest.approx(x.double().square().sum().item())
    assert measured["adaptive_sse"] == pytest.approx(np.min(losses, axis=0).sum())
    np.testing.assert_array_equal(measured["histogram"], np.bincount(np.argmin(losses, axis=0), minlength=256))
    with pytest.raises(ValueError, match="256"):
        sweep_groups(np.ones((2, 255)))
    with pytest.raises(ValueError, match="finite"):
        sweep_groups(np.full((1, 256), np.inf))


def test_support_report_embeds_every_k_and_marks_density_independent_wire_size():
    import json
    import re
    from tools.loyal.support_sweep import render, summarize, sweep_groups

    x = np.zeros((4, 256), dtype=np.float32)
    x[:, :139] = 1.
    metrics = summarize([sweep_groups(x[:1]), sweep_groups(x[1:])])
    assert metrics["best_fixed_k"] == 139
    assert metrics["best_fixed_relative_mse"] == metrics["adaptive_relative_mse"] == 0
    report = dict(total=metrics, families={"attn": metrics}, active=172, group=256, k=list(range(1, 257)))
    page = render(report)
    data = json.loads(re.search(r'<script id="data" type="application/json">(.+?)</script>', page)[1])
    assert data["total"]["relative_mse_by_k"] == metrics["relative_mse_by_k"]
    assert data["families"] == report["families"] and data["bytes"] == 54
    assert data["active"] == 172 and "src=" not in page
    with pytest.raises(ValueError, match="incomplete"):
        render({**report, "k": [139, 172]})


def test_focused_scale_changes_compare_both_directions_at_the_same_origin():
    import json
    from types import SimpleNamespace
    from tools.loyal.scale_changes import inspect_tensors

    def tensors(x, y):
        raw = np.zeros((2, 54), np.uint8)
        raw[:, 52:] = np.array([x, y], dtype="<f2").view(np.uint8).reshape(2, 2)
        return [SimpleNamespace(name="blk.0.attn_v.weight", tensor_type=gguf.GGMLQuantizationType.TQ1_0,
                                shape=[256, 2], data=raw),
                SimpleNamespace(name="norm.weight", tensor_type=gguf.GGMLQuantizationType.F32,
                                shape=[2], data=np.ones(2, np.float32))]

    a, b, c = tensors(1, 2), tensors(2, 2), tensors(1, 1)
    result = inspect_tensors(a, b, c)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    row = result["overall"]
    assert row["groups"] == 2 and result["unchanged_other_tensors"] == 1
    assert row["focused_changed"] == row["uniform_changed"] == 1 and row["different"] == 2
    assert row["cosine"] == 0 and row["focused_relative_l2"] == pytest.approx(1/np.sqrt(5))
    assert row["gap_relative_l2"] == pytest.approx(np.sqrt(2/5))
    assert result["projections"]["attn_v"] == row and result["layers"]["0"] == row
    assert inspect_tensors(a, a, b)["overall"]["cosine"] is None
    invalid = tensors(1, 2)
    invalid[1].data[0] = 3
    with pytest.raises(ValueError, match="auxiliary"):
        inspect_tensors(a, b, invalid)
    invalid[0].data[0, 0] = 1
    with pytest.raises(ValueError, match="codes"):
        inspect_tensors(a, invalid, c)
    with pytest.raises(ValueError, match="scale"):
        inspect_tensors(a, tensors(1, np.nan), c)


def test_isolated_projections_reconstruct_the_entire_scale_update_and_never_alter_codes():
    from types import SimpleNamespace
    from tools.loyal.scale_changes import inspect_split

    def example(ffn, attn):
        result = []
        for key, values in [("ffn_down", ffn), ("ssm_out", attn)]:
            data = np.zeros((2, 54), dtype=np.uint8)
            data[:, 52:] = np.array(values, dtype="<f2").view(np.uint8).reshape(2, 2)
            result.append(SimpleNamespace(name=f"blk.0.{key}.weight", tensor_type=gguf.GGMLQuantizationType.TQ1_0,
                                          shape=[256, 2], data=data))
        result.append(SimpleNamespace(name="norm.weight", tensor_type=gguf.GGMLQuantizationType.F32,
                                      shape=[2], data=np.ones(2, dtype=np.float32)))
        return result

    base, trained = example([1, 1], [1, 1]), example([1, 2], [2, 2])
    mlp, attention = example([1, 2], [1, 1]), example([1, 1], [2, 2])
    check = inspect_split(base, trained, mlp, attention)
    assert check["mlp"] == {"tensors": 1, "groups": 2, "changed": 1}
    assert check["attention"] == {"tensors": 1, "groups": 2, "changed": 2}
    assert check["unchanged_other_tensors"] == 1
    for invalid in [trained, attention, base, example([1, 2], [1, 2])]:
        with pytest.raises(ValueError):
            inspect_split(base, trained, invalid, attention)
    for data, offset in [(0, (0, 4)), (1, (0, 53)), (2, 1)]:
        invalid = example([1, 2], [1, 1])
        invalid[data].data[offset] += 1
        with pytest.raises(ValueError):
            inspect_split(base, trained, invalid, attention)
    trained[0].data[0, 0] += 1
    mlp[0].data[0, 0] += 1
    with pytest.raises(ValueError, match="codes"):
        inspect_split(base, trained, mlp, attention)


def _projection_file(folder, name, scales):
    p = folder / f"{name}.gguf"
    writer = gguf.GGUFWriter(p, "qwen35")
    for key, value in zip(("ffn_up", "attn_qkv", "attn_v"), scales, strict=True):
        data = np.zeros((1, 54), np.uint8)
        data[:, 52:] = np.array([value], dtype="<f2").view(np.uint8)
        writer.add_tensor(f"blk.0.{key}.weight", data, raw_dtype=gguf.GGMLQuantizationType.TQ1_0)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return p


def test_learned_tool_projections_compare_same_batches_and_frozen_serialized_scales(tmp_path, monkeypatch):
    import hashlib
    import json
    import sys
    from safetensors.numpy import save_file
    from tools.loyal import evidence, scale_changes
    from tools.loyal.compare import digest

    base = _projection_file(tmp_path, "base", [1, 1, 1])
    base.with_suffix(".json").write_text(json.dumps(dict(sha256=digest(base), solver={"rotation": "independent"})))
    monkeypatch.setattr(evidence, "rotation_record", lambda paths, solver: dict(files=len(paths)))
    output = tmp_path / "audit.json"
    cmd = ["scale_changes", "--calibrated", str(base), "--output", str(output)]

    def branch(name, scales, **options):
        p = _projection_file(tmp_path, name, scales)
        directory = tmp_path / name
        directory.mkdir(exist_ok=True)
        config = dict(source_sha256=digest(base), focused=name != "trained", steps=128)
        if name != "trained":
            config.update(init_sha256=digest(tmp_path / "trained/step-00128.safetensors"),
                          teacher_id="teacher", starts_sha256="batches")
        if name in ("mlp", "attention"):
            config.update(tool_target=name)
        config.update(options)
        run_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        (directory / "run.json").write_text(json.dumps(dict(config, run_id=run_id)))
        step = 128 if name == "trained" else 8
        weights = directory / f"step-{step:05d}.safetensors"
        snap = dict(step=str(step), run_id=run_id, source_sha256=digest(base))
        save_file({"scale": np.array(scales, dtype=np.float32)}, weights, metadata=snap)
        meta = dict(snap, output_sha256=digest(p), weights=str(weights), weights_sha256=digest(weights))
        p.with_suffix(".verified.json").write_text(json.dumps(dict(meta, auxiliary=0)))
        p.with_suffix(".json").write_text(json.dumps(meta))
        return p

    for name, values in (("trained", [4, 4, 4]), ("specialized", [6, 6, 4]),
                         ("mlp", [5, 4, 4]), ("attention", [4, 5, 5])):
        cmd += [f"--{name}", str(branch(name, values))]
    monkeypatch.setattr(sys, "argv", cmd)
    scale_changes.main()
    result = json.loads(output.read_text())
    assert result["rotation"]["files"] == 5 and result["step"] == 8
    assert result["mlp"]["cosine"] == 1 and result["attention"]["cosine"] == pytest.approx(2**-.5)
    assert result["attention"]["scoped_changed"] == 2 and result["attention"]["all_changed"] == 1
    assert result["attention"]["different"] == 2 and result["mlp"]["different"] == 1
    for overrides in (dict(starts_sha256="other"), dict(tool_target="mlp"), dict(init_sha256="wrong")):
        branch("attention", [4, 5, 5], **overrides)
        with pytest.raises(ValueError, match="branch"):
            scale_changes.main()
    branch("attention", [5, 5, 5])
    with pytest.raises(ValueError, match="scope"):
        scale_changes.main()
    branch("attention", [4, 5, 5])
    (tmp_path / "attention/run.json").write_text((tmp_path / "attention/run.json").read_text().replace("batches", "b"))
    with pytest.raises(ValueError, match="configuration"):
        scale_changes.main()
    monkeypatch.setattr(sys, "argv", [*cmd, "--alpha", ".2"])
    with pytest.raises(SystemExit):
        scale_changes.main()


def test_projection_mix_file_audit_binds_common_parent_and_complementary_updates(monkeypatch, tmp_path):
    import json
    import sys
    from tools.loyal import evidence, scale_changes
    from tools.loyal.compare import digest

    base = _projection_file(tmp_path, "base", [1, 1, 1])
    base.with_suffix(".json").write_text(json.dumps(dict(sha256=digest(base), solver={"rotation": "independent"})))
    monkeypatch.setattr(evidence, "rotation_record", lambda paths, solver: dict(files=len(paths)))
    dest = tmp_path / "result.json"
    cmd = ["scale_changes", "--output", str(dest), "--alpha", "0.5", "--calibrated", str(base)]
    for name, scales, include in [
        ("trained", [4, 4, 4], ""),
        ("mixed", [2, 2, 2], ""),
        ("mlp", [2, 4, 4], ".mlp."),
        ("attention", [4, 2, 2], ".linear_attn.,.self_attn."),
    ]:
        p = _projection_file(tmp_path, name, scales)
        meta = dict(source_sha256=digest(base), output_sha256=digest(p), auxiliary=0)
        p.with_suffix(".verified.json").write_text(json.dumps(meta))
        meta.update(weights_sha256="parent" if name == "trained" else name,
                    base_sha256="parent", include=include, alpha="0.5")
        p.with_suffix(".json").write_text(json.dumps(meta))
        cmd += [f"--{name}", str(p)]
    monkeypatch.setattr(sys, "argv", cmd)
    scale_changes.main()
    result = json.loads(dest.read_text())
    assert result["rotation"]["files"] == 5 and result["exact"] == 3
    assert result["split"]["mlp"]["groups"] == 1 and result["split"]["attention"]["groups"] == 2
    for key, value in (("alpha", "0.1"), ("include", ".mlp."), ("base_sha256", "other")):
        p.with_suffix(".json").write_text(json.dumps({**meta, key: value}))
        with pytest.raises(ValueError, match="interpolation"):
            scale_changes.main()
    monkeypatch.setattr(sys, "argv", cmd[:-2])
    with pytest.raises(SystemExit):
        scale_changes.main()


def test_mixed_scale_export_checks_geometric_interpolation_in_serialized_order():
    from types import SimpleNamespace
    from tools.loyal.scale_changes import inspect_interpolation

    def model(values):
        raw = np.zeros((2, 54), np.uint8)
        raw[:, 52:] = np.array(values, dtype="<f2").view(np.uint8).reshape(2, 2)
        return [SimpleNamespace(name="blk.5.ssm_out.weight", tensor_type=gguf.GGMLQuantizationType.TQ1_0,
                                shape=[256, 2], data=raw),
                SimpleNamespace(name="norm.weight", tensor_type=gguf.GGMLQuantizationType.F32,
                                shape=[2], data=np.ones(2, np.float32))]

    base, trained = model([1, 16]), model([16, 1])
    middle = model([4, 4])
    assert inspect_interpolation(base, trained, middle, .5) == dict(
        alpha=.5, groups=2, exact=2, one_ulp=0, changed=2, unchanged_other_tensors=1)
    # The coefficient is the fraction of the calibrated model, before rounding.
    adjacent = np.nextafter(np.float16(8), np.float16(9))
    assert inspect_interpolation(base, trained, model([adjacent, 2]), .25)["one_ulp"] == 1
    for wrong in (model([8.5, 8.5]), model([0, 4]), model([4, np.nan]), model([4, 4.008])):
        with pytest.raises(ValueError, match="scale"):
            inspect_interpolation(base, trained, wrong, .5)
    with pytest.raises(ValueError, match="alpha"):
        inspect_interpolation(base, trained, middle, 1.1)
    middle[0].data[0, 51] = 1
    with pytest.raises(ValueError, match="codes"):
        inspect_interpolation(base, trained, middle, .5)
    middle = model([4, 4])
    middle[-1].data[0] += 1
    with pytest.raises(ValueError, match="auxiliary"):
        inspect_interpolation(base, trained, middle, .5)


def test_rank_audit_counts_removed_or_added_weights_and_separate_sign_changes():
    from tools.loyal.ranks import rank_counts

    rotated = torch.arange(256, 0, -1, dtype=torch.float64).repeat(3, 1)
    rotated[0, :2] *= -1
    codes = rotated.sign().to(torch.int8)
    codes[:, 172:] = 0
    codes[1, 171] = 0
    codes[1, 172] = 1
    codes[2, 0] = 0
    codes[2, 255] = 1
    codes[2, 6] = -1
    order = rotated.abs().argsort(dim=1, descending=True, stable=True)
    result = rank_counts(order, rotated < 0, codes)
    assert result["rank"][0] == 2 and result["rank"][171:173] == [2, 1]
    assert result["rank"][255] == 1 and sum(result["rank"]) == 3*172
    assert result["swaps"][:2] == [1, 2]
    assert [result["radius"][r] for r in (0, 1, 172)] == [1, 1, 1]
    assert result["opposite"] == 1
    codes[0, 50] = 0
    with pytest.raises(ValueError, match="172"):
        rank_counts(order, rotated < 0, codes)


@pytest.mark.skipif(not all(os.getenv(k) for k in ("ASTERIA_QWEN_HF", "ASTERIA_QWEN_GGUF")),
                    reason="Optional local 27B HF and GGUF checkpoints")
def test_real_qwen_tokenizers_match_on_chat_and_unicode():
    from asteria_flux.models.qwen3_5.tokenization_hf import HFTokenizer
    from asteria_flux.models.qwen3_5.tokenization_gguf import GGUFTokenizer

    reference = HFTokenizer(os.environ["ASTERIA_QWEN_HF"])
    packed = GGUFTokenizer.from_gguf(os.environ["ASTERIA_QWEN_GGUF"])
    assert packed.eos_token_ids == reference.eos_token_ids
    for prompt in ("请只用一个词回答，法国的首都是哪里？", "100 + 200 = ? 🚆", "e\u0301, й, 한글\r\n\tÅ",
                   "def f(x):\n    return x ** 2", "<tool_call>\n<function=f>\n</function>\n</tool_call>"):
        assert packed.encode(prompt) == reference.encode(prompt)
        for thinking in (False, True):
            options = dict(system="Be precise.", enable_thinking=thinking)
            expected = reference.render_chat(prompt, **options)
            actual = packed.render_chat(prompt, **options)
            assert actual == expected
            ids = reference.encode(expected)
            assert packed.encode(actual) == ids
            assert packed.decode(ids, skip_special_tokens=False) == reference.decode(ids, skip_special_tokens=False)


def test_floating_reference_accepts_roundoff_and_detects_a_swapped_head(fixture_model):
    from tools.loyal.audit_base import compare_weights

    original, directory = fixture_model
    gguf = directory / "float.gguf"
    write_fixture(gguf, original)
    other, audit = load_model(gguf, config_path=directory)
    stats = compare_weights(original, other, audit)
    assert stats["passed"] and stats["tensors"] == len(original.state_dict())
    assert stats["elements"] == sum(p.numel() for p in original.parameters())
    with torch.no_grad():
        matrix = other.model.layers[0].linear_attn.out_proj.weight
        matrix.copy_(matrix.roll(matrix.shape[1] // 2, dims=1))
    bad = compare_weights(original, other, audit)
    assert not bad["passed"] and bad["failures"] == ["model.layers.0.linear_attn.out_proj.weight"]


def test_transfer_averages_specialization_updates_and_keeps_only_one_general_parent(tmp_path):
    import json
    from safetensors.torch import save_file, load_file
    from tools.loyal.compare import digest
    from tools.loyal.transfer import transfer, verify

    name = "model.layers.0.mlp.up_proj.log_scale"
    source = "a"*64

    def snapshot(run, values, *, parent=None, sha=source, key=name):
        folder = tmp_path / run
        folder.mkdir(exist_ok=True)
        path = folder / "step-00032.safetensors"
        config = dict(steps=32, init_sha256=digest(parent) if parent else None, focused=bool(parent),
                      source_sha256=sha, run_id=run)
        (folder / "run.json").write_text(json.dumps(config))
        save_file({key: torch.tensor([values])}, path, metadata=dict(step="32", run_id=run, source_sha256=sha))
        return path

    a = snapshot("general-a", [1., 2.])
    b = snapshot("general-b", [4., -6.])
    x = snapshot("tools-a", [1.25, 2.5], parent=a)
    y = snapshot("tools-b", [4.25, -6.5], parent=b)
    output = tmp_path / "combination.safetensors"
    record = transfer(a, x, b, y, output, 0.5)
    torch.testing.assert_close(load_file(output)[name], torch.tensor([[1.25, 2.]]))
    assert record["scales"] == 2 and record["source_sha256"] == source
    assert record["cosine"] == pytest.approx(-0.6)
    assert record["output_sha256"] == digest(output)
    assert record["inputs"]["donor_parent"]["sha256"] == digest(b)
    assert verify(a, x, b, y, output, record) == record
    for bad in (dict(record, weight=0.25), dict(record, cosine=0.), dict(record, transfer_id="0"*64)):
        with pytest.raises(ValueError):
            verify(a, x, b, y, output, bad)
    with pytest.raises(ValueError):
        transfer(a, x, b, y, tmp_path / "invalid", 0.5, expected_source="b"*64)
    with pytest.raises(FileExistsError):
        transfer(a, x, b, y, output, 0.5)
    for weight in [-0.1, 0., 1.01, float("nan")]:
        with pytest.raises(ValueError):
            transfer(a, x, b, y, tmp_path / "invalid", weight)
    for bad in [a, x, snapshot("unrelated", [3., 1.], parent=a),
                snapshot("shape", [2.], parent=b), snapshot("dtype", [1, 2], parent=b),
                snapshot("nan", [0., float("inf")], parent=b),
                snapshot("source", [1., 2.], parent=b, sha="b"*64),
                snapshot("keys", [3., 4.], parent=b, key="norm.weight")]:
        with pytest.raises(ValueError):
            transfer(a, x, b, bad, tmp_path / "invalid", 0.5)
        assert not (tmp_path / "invalid").exists()
    with output.open("r+b") as stream:
        stream.seek(-1, os.SEEK_END)
        stream.write(b"Z")
    with pytest.raises(ValueError):
        verify(a, x, b, y, output, dict(record, output_sha256=digest(output)))


def test_average_uses_fp32_masters_and_rejects_mixed_training_runs(tmp_path):
    from safetensors.torch import save_file, load_file
    from tools.loyal.average import average

    paths = []
    for i, (run, value) in enumerate([("a", 2.), ("a", 8.), ("b", 4.)]):
        path = tmp_path / f"step-{i}.safetensors"
        x = torch.tensor([value], dtype=torch.float32)
        save_file({"proj.log_scale": x.log(), "norm.weight": x}, path,
                  metadata={"source_sha256": "123", "run_id": run, "step": str(i)})
        paths.append(path)
    output = tmp_path / "mean.safetensors"
    average(paths[:2], output)
    weights = load_file(output)
    torch.testing.assert_close(weights["proj.log_scale"].exp(), torch.tensor([4.]))
    torch.testing.assert_close(weights["norm.weight"], torch.tensor([5.]))
    with pytest.raises(ValueError, match="run"):
        average(paths, tmp_path / "mixed.safetensors")
    with pytest.raises(ValueError, match="distinct"):
        average([paths[0], paths[0]], tmp_path / "repeated.safetensors")
    with pytest.raises(FileExistsError):
        average(paths[:2], output)


def test_average_verification_binds_exact_inputs_and_output(tmp_path):
    from safetensors import safe_open
    from safetensors.torch import save_file
    from tools.loyal.average import average, verify_average

    paths = []
    for step in (64, 128, 192):
        file = tmp_path / f"{step}.safetensors"
        save_file({"proj.log_scale": (torch.arange(6) + step).float().log()},
                  file, metadata={"step": str(step), "source_sha256": "base", "run_id": "one"})
        paths.append(file)
    target = tmp_path / "avg.safetensors"
    average(paths, target)
    report = verify_average(paths, target)
    assert report["steps"] == [64, 128, 192] and report["elements"] == 6
    assert 0 <= report["max_abs_error_vs_fp64"] < 1e-6
    with pytest.raises(ValueError, match="inputs"):
        verify_average(paths[::-1], target)
    with safe_open(target, framework="pt") as f:
        saved = f.get_tensor("proj.log_scale").clone()
        meta = f.metadata()
    saved[0] = saved[0].nextafter(torch.tensor(float("inf")))
    changed = tmp_path / "changed.safetensors"
    save_file({"proj.log_scale": saved}, changed, metadata=meta)
    with pytest.raises(ValueError, match="proj.log_scale"):
        verify_average(paths, changed)


def test_text_gguf_with_metadata_only_prediction_layer(fixture_model):
    source, directory = fixture_model
    path = directory / "text.gguf"
    write_fixture(path, source, metadata={"block_count": 3, "nextn_predict_layers": 1},
                  recurrent=[True, False, False])
    model, _ = load_model(path)
    assert model.config.layer_types == ["linear_attention", "full_attention"]
    ids = torch.tensor([[1, 3, 7]])
    torch.testing.assert_close(model(ids).logits, source(ids).logits)


def test_explicit_post_preserves_grouped_ssm_out_and_tiled_qkv(fixture_model):
    source, directory = fixture_model
    path = directory / "rotated.gguf"
    write_fixture(path, source, rotated=True)
    model, report = load_model(path)
    assert report["rotated_tensors"] == 3
    for name, expected in source.state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], expected, atol=2e-7, rtol=1e-6)
    ids = torch.tensor([[1, 3, 7, 8]])
    torch.testing.assert_close(model(ids).logits, source(ids).logits)


def test_top172_packed_blocks_match_independent_gguf_decoder():
    from asteria_flux.quantization.ternary import quantize_topk, pack_tq1, unpack_tq1

    values = torch.arange(1, 257, dtype=torch.float).repeat(3, 2)
    values[:, ::2] *= -1
    values[1].zero_()
    values[2].fill_(0.25)  # ties still have exactly 172 active indices
    codes, scales = quantize_topk(values)
    assert codes.dtype == torch.int8 and scales.dtype == torch.float16
    assert scales.shape == (3, 2)
    assert scales[0, 0] == 170.5 and scales[1, 0] == 0
    assert codes[0, :84].count_nonzero() == 0
    assert (codes[0, 84:256] == values[0, 84:256].sign()).all()
    assert (codes[2].view(2, 256).count_nonzero(dim=-1) == 172).all()
    packed = pack_tq1(codes, scales)
    assert packed.shape == (3, 2 * 54) and packed.dtype == torch.uint8
    recovered = gguf.dequantize(packed.numpy(), gguf.GGMLQuantizationType.TQ1_0)
    expected = codes.float() * scales.float().repeat_interleave(256, -1)
    np.testing.assert_array_equal(recovered, expected.numpy())
    q, s = unpack_tq1(packed)
    assert torch.equal(q, codes) and torch.equal(s, scales)


def test_rebuild_mask_recovers_trits_with_ties_swaps_and_opposite_signs():
    from tools.loyal.recipe import encode_support, decode_support

    g = torch.Generator().manual_seed(38)
    weights = torch.randn(9, 512, generator=g).bfloat16()
    weights[0].zero_()
    signs = torch.randint(0, 2, (512,), generator=g, dtype=torch.int8)*2-1
    trits = torch.zeros(18, 256, dtype=torch.int8)
    for row in trits:
        row[torch.randperm(256, generator=g)[:172]] = torch.randint(0, 2, (172,), generator=g, dtype=torch.int8)*2-1
    trits = trits.reshape_as(weights)
    mask, flips = encode_support(weights, 32, signs, trits)
    assert len(flips) > 0
    assert torch.equal(decode_support(weights, 32, signs, mask, flips), trits)
    with pytest.raises(ValueError, match="172"):
        decode_support(weights, 32, signs, bytes(len(mask)), b"")


@pytest.mark.parametrize("permuted,active", [(False, 172), (True, 172), (True, 139)])
def test_rebuild_recipe_recreates_entire_gguf_on_cpu_and_rejects_the_wrong_base(fixture_model, permuted, active):
    import json
    import zipfile
    from safetensors.torch import save_file
    from asteria_flux.models.qwen3_5 import Qwen3_5ForCausalLM
    from asteria_flux.quantization.ternary import pack_tq1, quantize_topk
    from tools.loyal.recipe import pack_recipe, restore_recipe

    original, root = fixture_model
    config = original.config
    config.intermediate_size = 256
    (root / "config.json").write_text(json.dumps(config.to_dict()))
    model = Qwen3_5ForCausalLM(config).bfloat16().float()
    tensors = {k.replace("model.", "model.language_model.", 1) if k.startswith("model.") else k: v.bfloat16()
               for k, v in model.state_dict().items()}
    weights = root / "part.safetensors"
    save_file(tensors, weights)
    index = {"weight_map": {k: weights.name for k in tensors}}
    (root / "model.safetensors.index.json").write_text(json.dumps(index))
    src, archive, dst = root / "student.gguf", root / "recipe.zip", root / "rebuilt.gguf"
    orders = None
    if permuted:
        orders = np.stack([np.arange(255, -1, -1), np.roll(np.arange(256), 7)])
        with torch.no_grad():
            for layer, order in zip(model.model.layers, orders, strict=True):
                for proj in (layer.mlp.gate_proj, layer.mlp.up_proj):
                    proj.weight.copy_(proj.weight[order])
                down = layer.mlp.down_proj.weight
                down.copy_(down[:, order])
    write_fixture(src, model, rotated=True, ternary_down=True, half_gates=True)
    reader = gguf.GGUFReader(src, mode="r+")
    packed = pack_tq1(*quantize_topk(torch.randn(32, 256), active)).numpy()
    t = next(t for t in reader.tensors if t.tensor_type.name == "TQ1_0")
    t.data[:] = packed
    del t, reader
    expected = src.read_bytes()
    if permuted:
        with pytest.raises(ValueError, match="permutation"):
            pack_recipe(root, src, archive, orders=np.zeros_like(orders))
    if active != 172:
        with pytest.raises(ValueError, match="172"):
            pack_recipe(root, src, archive, orders=orders)
    pack_recipe(root, src, archive, orders=orders, active=active)
    with zipfile.ZipFile(archive) as data:
        assert data.read("header.bin") == expected[:gguf.GGUFReader(src).data_offset]
        assert "metadata.json" in data.namelist()
        metadata = json.loads(data.read("metadata.json"))
        assert metadata.get("active", 172) == active
        assert ("active" in metadata) == (active != 172)
        assert ("ffn-order.u32" in data.namelist()) == permuted
        assert all(entry.date_time == (1980, 1, 1, 0, 0, 0) for entry in data.infolist())
        damaged = root / "damaged.zip"
        with zipfile.ZipFile(damaged, mode="w") as other:
            for key in data.namelist():
                value = data.read(key)
                if key.endswith(".scales"):
                    value = bytes([value[0] ^ 1]) + value[1:]
                other.writestr(key, value)
    with pytest.raises(ValueError, match="Wrong rebuilt"):
        restore_recipe(root, damaged, dst)
    assert not dst.exists()
    src.unlink()
    restore_recipe(root, archive, dst)
    assert dst.read_bytes() == expected
    pack_recipe(root, dst, root / "copy.zip", orders=orders, active=active)
    assert (root / "copy.zip").read_bytes() == archive.read_bytes()
    with pytest.raises(FileExistsError):
        restore_recipe(root, archive, dst)
    tensors["lm_head.weight"].zero_()
    save_file(tensors, weights)
    bad = root / "wrong.gguf"
    with pytest.raises(ValueError, match="source"):
        restore_recipe(root, archive, bad)
    assert not bad.exists()


def test_ternary_export_from_merged_float_only_preserves_grouped_v_inputs(fixture_model):
    from asteria_flux.models.qwen3_5 import Qwen3_5ForCausalLM
    from asteria_flux.models.qwen3_5.rotation import PostRotation
    from asteria_flux.quantization.ternary import pack_tq1, quantize_topk
    from tools.loyal.export import write_student

    source, directory = fixture_model
    config = source.config
    config.hidden_size = config.intermediate_size = 256
    config.head_dim = config.linear_key_head_dim = config.linear_value_head_dim = 128
    config.rope_parameters["partial_rotary_factor"] = 4 / config.head_dim
    model = Qwen3_5ForCausalLM(config).eval()
    layout, out = directory / "float.gguf", directory / "student.gguf"
    write_fixture(layout, model, merged=True, metadata={
        "embedding_length": 256, "attention.key_length": 128, "attention.value_length": 128,
        "ssm.state_size": 128, "ssm.inner_size": 768})
    q = gguf.GGMLQuantizationType
    captured = {}

    def encode(name, kind, value):
        if kind in (q.Q2_K, q.Q3_K):
            return np.zeros((value.size(0), gguf.GGML_QUANT_SIZES[kind][1]), np.uint8)
        captured[name] = value
        return pack_tq1(*quantize_topk(value)).numpy()

    write_student(model, layout, out, name="independent", quantizer=encode,
                  rotation="independent", block=256, float_layout=True)
    reader = gguf.GGUFReader(out)
    assert reader.get_field("general.file_type").contents() == gguf.LlamaFileType.MOSTLY_TQ1_0
    kinds = {t.name: t.tensor_type for t in reader.tensors}
    assert kinds["token_embd.weight"] == q.Q2_K and kinds["output.weight"] == q.Q3_K
    assert kinds["blk.0.ssm_beta.weight"] == kinds["blk.0.ssm_alpha.weight"] == q.F16
    assert len(kinds) == len(model.state_dict())
    rotation = PostRotation.from_reader(reader)
    assert rotation.block == 256 and len(rotation.names) == 13
    unfolded = rotation.unfold(captured["blk.0.ssm_out.weight"])
    torch.testing.assert_close(unfolded, model.model.layers[0].linear_attn.out_proj.weight)
    student, audit = load_model(out)
    assert audit["ternary_tensors"] == 13
    assert torch.isfinite(student(torch.tensor([[4, 1, 2]])).logits).all()
    from tools.loyal.calibrate import calibration_rotation
    assert calibration_rotation(reader, "independent", 256).block == 256
    from tools.loyal.evidence import rotation_record
    profile = {"rotation": "independent", "block": 256}
    record = rotation_record([out, out], profile)
    assert record["block"] == 256 and record["projections"] == 13
    assert record["seed"] == "asteria-independent-v1"
    assert set(record["signs_sha256"]) == {str(k) for k in rotation.signs}
    with pytest.raises(ValueError, match="rotation"):
        rotation_record([out, layout], profile)
    with pytest.raises(ValueError, match="rotation"):
        calibration_rotation(reader, "independent", 128)
    with pytest.raises(ValueError, match="rotation"):
        calibration_rotation(reader, "identity", 256)
    with pytest.raises(ValueError, match="floating"):
        write_student(model, out, directory / "second.gguf", name="reject", quantizer=encode,
                      rotation="independent", block=256, float_layout=True)


def test_export_only_uses_template_metadata_and_preserves_grouped_heads(fixture_model):
    from tools.loyal.export import write_student

    source, directory = fixture_model
    template = directory / "schema.gguf"
    write_fixture(template, source, rotated=True)
    # Make every student tensor distinct from the template's payload.
    with torch.no_grad():
        for p in source.parameters():
            p.add_(0.15)
    destination = directory / "student.gguf"
    write_student(source, template, destination, name="Asteria")
    loaded, _ = load_model(destination)
    for name, expected in source.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], expected, atol=2e-7, rtol=1e-6)
    with np.testing.assert_raises(FileExistsError):
        write_student(source, template, template, name="Asteria")


def test_export_identity_drops_template_rotation_and_quantizes_float_weights(fixture_model):
    import json
    from asteria_flux.models.qwen3_5.rotation import PostRotation
    from asteria_flux.models.qwen3_5.gguf_loading import load_gguf_model
    from asteria_flux.models.qwen3_5 import Qwen3_5ForCausalLM
    from asteria_flux.quantization.ternary import pack_tq1, quantize_topk
    from tools.loyal.export import write_student

    source, directory = fixture_model
    source.config.intermediate_size = 256
    (directory / "config.json").write_text(json.dumps(source.config.to_dict()))
    source = Qwen3_5ForCausalLM(source.config).eval()
    template = directory / "schema-rotated.gguf"
    write_fixture(template, source, rotated=True, ternary_down=True)
    destination = directory / "student-identity.gguf"

    def quantizer(name, kind, value):
        assert name == "blk.1.ffn_down.weight"
        assert kind == gguf.GGMLQuantizationType.TQ1_0
        return pack_tq1(*quantize_topk(value)).cpu().numpy()

    write_student(source, template, destination, name="Asteria identity",
                  quantizer=quantizer, rotation="identity")
    reader = gguf.GGUFReader(str(destination))
    assert not any(key.startswith("prism.hadamard.") for key in reader.fields)
    assert PostRotation.from_reader(reader) is None
    loaded, report = load_gguf_model(destination, directory, dtype=torch.float32, chunk_elements=256)
    assert report["rotated_tensors"] == 0
    assert loaded.model.layers[1].mlp.down_proj.weight.shape == source.model.layers[1].mlp.down_proj.weight.shape


def test_unrotated_calibration_writes_scale_and_trits_in_same_head_order(fixture_model):
    from tools.loyal.calibrate import fit_projection
    from asteria_flux.quantization.ternary import unpack_tq1
    from asteria_flux.models.qwen3_5.gguf_loading import TensorMapping

    model, _ = fixture_model
    config = model.config
    mapping = TensorMapping("blk.0.attn_gate.weight", "linear_attn.in_proj_z", "v_rows")
    row = torch.arange(1, 7).repeat_interleave(8).float()
    raw = torch.zeros(48, 256)
    raw[:, :172] = row[:, None]
    packed, _ = fit_projection(raw, torch.eye(256), mapping, config, rotation=None,
                               profile={"iterations": 0, "fixed_topk": True})
    codes, scales = unpack_tq1(packed)
    assert torch.equal(codes[:, :172], torch.ones_like(codes[:, :172]))
    assert not codes[:, 172:].any()
    torch.testing.assert_close(scales.flatten().float(),
                               torch.tensor([1., 4., 2., 5., 3., 6.]).repeat_interleave(8))


@pytest.mark.parametrize("order", ["rms", "balanced"])
def test_ffn_reordering_preserves_full_logits_and_down_second_moment(fixture_model, order):
    from tools.loyal.calibrate import channel_order, permute_ffn

    model, _ = fixture_model
    ids = torch.tensor([[8, 1, 9, 2, 10]])
    before = model(ids).logits.detach()
    features = torch.randn(32, 64) * torch.arange(1, 65)
    gram = features.T @ features
    permutation = channel_order(gram, order, block=16)
    assert torch.equal(permutation.sort().values, torch.arange(64))
    scores = gram.diagonal().argsort(descending=True, stable=True)
    if order == "rms":
        assert torch.equal(permutation, scores)
    else:
        assert torch.equal(permutation[::16], scores[:4])
    permuted = features[:, permutation]
    torch.testing.assert_close(permute_ffn(gram, "down_moment", permutation), permuted.T @ permuted)
    with torch.no_grad():
        for layer in model.model.layers:
            for suffix in ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                weight = layer.get_submodule(suffix).weight
                source = weight.clone()
                weight.copy_(permute_ffn(weight, suffix, permutation))
                assert not torch.equal(weight, source)
    torch.testing.assert_close(model(ids).logits, before, atol=2e-6, rtol=1e-5)


def test_independent_rotation_is_deterministic_and_ignores_template_signs(fixture_model):
    from asteria_flux.models.qwen3_5.rotation import independent_rotation
    from asteria_flux.models.qwen3_5 import Qwen3_5ForCausalLM

    source, directory = fixture_model
    source.config.intermediate_size = 256
    source = Qwen3_5ForCausalLM(source.config).eval()
    template = directory / "schema-rotated.gguf"
    write_fixture(template, source, rotated=True, ternary_down=True)
    reader = gguf.GGUFReader(str(template))
    first = independent_rotation(reader, block=4, seed="unit-test")
    second = independent_rotation(reader, block=4, seed="unit-test")
    assert first.names == frozenset({"blk.1.ffn_down.weight"})
    assert first.block == 4 and first.signs.keys() == {256}
    assert torch.equal(first.signs[256], second.signs[256])
    assert not torch.equal(first.signs[256], torch.tensor([-1, 1, 1, -1] * 64, dtype=torch.int8))
    from tools.loyal.calibrate import calibration_rotation
    with pytest.raises(ValueError, match="rotation"):
        calibration_rotation(reader, "independent", 4)


def test_entire_native_decode_includes_last_partial_chunk_and_detects_wrong_value():
    from types import SimpleNamespace
    from asteria_flux.quantization.ternary import pack_tq1, quantize_topk
    from tools.loyal.verify_blocks import verify_tensor

    x = torch.randn(5, 256)
    codes, scales = quantize_topk(x)
    raw = pack_tq1(codes, scales).numpy()
    t = SimpleNamespace(name="projection", tensor_type=gguf.GGMLQuantizationType.TQ1_0,
                        n_elements=x.numel(), n_bytes=raw.nbytes, data=raw)

    class Decoder:
        def __init__(self, change):
            self.seen = 0
            self.change = change

        def decode_into(self, kind, source, destination):
            stop = self.seen + destination.size//256
            expected = codes[self.seen:stop].float() * scales[self.seen:stop].float()
            destination[:] = expected.flatten().numpy()
            if self.change and stop == 5:
                destination[-1] += .01
            self.seen = stop

    decoder = Decoder(False)
    assert verify_tensor(t, decoder, chunk=2*256)["blocks"] == decoder.seen == 5
    with pytest.raises(ValueError, match="projection.*1024"):
        verify_tensor(t, Decoder(True), chunk=2*256)
    raw[-1, -2:] = 0
    with pytest.raises(ValueError, match="scale"):
        verify_tensor(t, Decoder(False), chunk=2*256)


@pytest.mark.skipif("ASTERIA_GGML_BASE" not in os.environ, reason="Optional GGML library")
def test_k_quant_endpoint_reconstruction():
    from tools.loyal.quantize import encode_endpoint

    x = torch.randn(257, 512, generator=torch.Generator().manual_seed(8)).bfloat16()
    for kind, nbytes, tol in [(gguf.GGMLQuantizationType.Q2_K, 84, .36),
                              (gguf.GGMLQuantizationType.Q3_K, 110, .22)]:
        data = encode_endpoint(x, kind, os.environ["ASTERIA_GGML_BASE"], workers=3)
        assert data.shape == (257, 2 * nbytes)
        decoded = torch.from_numpy(gguf.dequantize(data, kind))
        assert (decoded - x).norm() < tol * x.float().norm()


@pytest.mark.skipif(os.environ.get("ASTERIA_FLA") != "1", reason="Optional CUDA FLA backend")
def test_accelerated_model_matches_eager_prefill_and_backward():
    from tools.loyal.forward import enable_fast_prefill
    from asteria_flux.models.qwen3_5 import Qwen3_5TextConfig, Qwen3_5ForCausalLM

    config = Qwen3_5TextConfig(
        hidden_size=256, intermediate_size=512, vocab_size=128, num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"], num_attention_heads=2,
        num_key_value_heads=1, head_dim=128, linear_num_key_heads=1, linear_num_value_heads=3,
        linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
        rope_parameters={"rope_theta": 1e7, "mrope_section": [6, 5, 5], "partial_rotary_factor": .25},
    )
    torch.manual_seed(42)
    model = Qwen3_5ForCausalLM(config, device="cuda", dtype=torch.bfloat16).eval()
    prompt = torch.arange(128, device="cuda")[None]
    eager = model(prompt, labels=prompt)
    eager.loss.backward()
    grad = model.model.layers[0].linear_attn.in_proj_qkv.weight.grad.clone()
    model.zero_grad(set_to_none=True)
    enable_fast_prefill(model)
    fast = model(prompt, labels=prompt)
    fast.loss.backward()
    actual = model.model.layers[0].linear_attn.in_proj_qkv.weight.grad
    assert (fast.logits - eager.logits).float().norm() < .03 * eager.logits.float().norm()
    assert (actual - grad).float().norm() < .05 * grad.float().norm()


def test_calibrated_tq1_reduces_projection_error_at_the_same_size():
    from asteria_flux.quantization.ternary import pack_tq1, quantize_topk
    from asteria_flux.quantization.calibration import fit_ternary

    torch.manual_seed(21)
    weight = torch.randn(32, 512) * .01
    directions = torch.randn(32, 512)
    x = torch.randn(128, 32) @ directions
    holdout = torch.randn(64, 32) @ directions
    baseline = pack_tq1(*quantize_topk(weight))
    codes, scales = fit_ternary(weight, x.T @ x / len(x))
    calibrated = pack_tq1(codes, scales)
    assert calibrated.shape == baseline.shape
    assert (codes.view(-1, 256).count_nonzero(1) == 172).all()

    def error(packed):
        value = torch.from_numpy(gguf.dequantize(packed.numpy(), gguf.GGMLQuantizationType.TQ1_0))
        return (holdout @ (value - weight).T).square().mean()

    assert error(calibrated) < .5 * error(baseline)


def test_calibration_can_use_139_active_weights_at_the_same_wire_size():
    from types import SimpleNamespace
    from asteria_flux.quantization.calibration import fit_ternary
    from asteria_flux.quantization.ternary import pack_tq1, quantize_topk
    from tools.loyal.calibrate import fit_projection
    from tools.loyal.verify_blocks import verify_tensor

    w = torch.randn(3, 512, generator=torch.Generator().manual_seed(38))
    h = torch.eye(512)
    q, scale = quantize_topk(w, 139)
    for fixed, iterations in ((True, 0), (False, 0), (False, 3)):
        codes, scales = fit_ternary(w, h, active=139, fixed_topk=fixed, iterations=iterations)
        assert (codes.view(-1, 256).count_nonzero(1) == 139).all()
        if not iterations:
            assert torch.equal(codes, q)
        # ADMM can change the support. For H=I the refit is exact on that support.
        refit = (codes * w).view(3, 2, 256).sum(-1) / 139
        torch.testing.assert_close(scales, refit.half())
    for invalid in (0, 257, 1.5, True):
        with pytest.raises(ValueError, match="active"):
            fit_ternary(w, h, active=invalid)
    mapping = SimpleNamespace(transform="identity", source="proj")
    packed, stats = fit_projection(w, h, mapping, None, None, dict(iterations=0, active=139))
    assert packed.shape == (3, 108) and torch.equal(packed, pack_tq1(q, scale))
    assert stats["changed"] == 0 and stats["before"] == pytest.approx(stats["after"])
    tensor = SimpleNamespace(name="proj", tensor_type=gguf.GGMLQuantizationType.TQ1_0,
                             n_elements=w.numel(), n_bytes=packed.numel(), data=packed.numpy())
    native = SimpleNamespace(decode_into=lambda kind, src, dst: np.copyto(dst, gguf.dequantize(src, kind).ravel()))
    assert verify_tensor(tensor, native, active=139)["blocks"] == 6
    with pytest.raises(ValueError, match="support"):
        verify_tensor(tensor, native)


def test_fixed_mask_refit_preserves_topk_ties_and_optimizes_the_scale():
    from asteria_flux.quantization.ternary import quantize_topk
    from asteria_flux.quantization.calibration import fit_ternary

    w = torch.ones(1, 256)
    w[0, :16] = 2.
    h = torch.diag(w.flatten() ** 4)
    q0, s0 = quantize_topk(w)
    q, s = fit_ternary(w, h, iterations=0, fixed_topk=True)
    assert torch.equal(q0, q)
    before = w - q0 * s0
    after = w - q * s
    assert (after @ h @ after.T).item() < (before @ h @ before.T).item()
    with pytest.raises(ValueError):
        fit_ternary(w, h, iterations=1, fixed_topk=True)


def test_calibration_keeps_weight_signs_for_correlated_features():
    from asteria_flux.quantization.calibration import fit_ternary

    torch.manual_seed(7)
    weights = .01 * torch.randn(128, 512)
    samples = torch.randn(8, 2) @ torch.randn(2, 512)
    codes, scales = fit_ternary(weights, samples.T @ samples, iterations=0)
    assert torch.all(scales > 0)
    assert not (codes * weights < 0).any()


def test_post_rotation_trainable_scale_gradients_match_dense():
    from asteria_flux.quantization.student import TernaryLinear

    torch.manual_seed(123)
    q = torch.randint(-1, 2, (64, 512), dtype=torch.int8)
    scales = (.02 + .01 * torch.rand(64, 2)).half()
    model = TernaryLinear(q, scales, block=256)
    x = torch.randn(3, 4, 512, requires_grad=True)
    dy = torch.randn(3, 4, 64)
    y = model(x)
    y.backward(dy)
    # Construct the mathematical dense matrix from a separately built Hadamard.
    H = torch.ones(1)
    for _ in range(8):
        H = torch.kron(H, torch.tensor([[1., 1.], [1., -1.]]))
    H = torch.block_diag(H / 16, H / 16)
    x_ref = x.detach().requires_grad_(True)
    log_s = scales.float().log().requires_grad_()
    weights = (q * log_s.exp().repeat_interleave(256, -1)) @ H
    expected = torch.nn.functional.linear(x_ref, weights)
    expected.backward(dy)
    torch.testing.assert_close(y, expected, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(model.log_scale.grad, log_s.grad, atol=2e-6, rtol=1e-5)
    assert model.codes.grad is None


def test_identity_ternary_linear_skips_hadamard():
    from asteria_flux.quantization.student import TernaryLinear

    torch.manual_seed(124)
    q = torch.randint(-1, 2, (32, 256), dtype=torch.int8)
    scales = (.02 + .01 * torch.rand(32, 1)).half()
    model = TernaryLinear(q, scales, block=None)
    x = torch.randn(2, 5, 256)
    expected = torch.nn.functional.linear(x, q.float() * scales.float())
    torch.testing.assert_close(model(x), expected, atol=2e-6, rtol=1e-5)


def test_ternary_linear_supports_permuted_storage_scale_groups():
    from asteria_flux.quantization.student import TernaryLinear

    torch.manual_seed(125)
    q = torch.randint(-1, 2, (3, 512), dtype=torch.int8)
    scales = (.02 + .01 * torch.rand(3, 2)).half()
    groups = torch.tensor([0, 1, 0, 1], dtype=torch.int32).repeat_interleave(128)
    model = TernaryLinear(q, scales, block=None, column_groups=groups)
    x = torch.randn(2, 4, 512)
    log_scales = scales.float().log().requires_grad_()
    expanded = log_scales.exp().repeat(1, 2).repeat_interleave(128, dim=1)
    expected = torch.nn.functional.linear(x, q.float() * expanded)
    torch.testing.assert_close(model(x), expected, atol=2e-6, rtol=1e-5)
    model(x).sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(model.log_scale.grad, log_scales.grad, atol=2e-6, rtol=1e-5)
    with pytest.raises(ValueError, match="scale"):
        TernaryLinear(q, scales[:, :1], block=None, column_groups=groups * 0)


def test_distillation_skips_matched_batches_and_checks_the_training_token_hash(tmp_path):
    import json
    import hashlib
    from tools.loyal.distill import training_starts

    train = np.arange(19 * 6, dtype=np.int32).reshape(19, 6)
    audit = tmp_path / "audit.json"
    row = dict(train_tokens_sha256=hashlib.sha256(train).hexdigest(),
               complete_prompt_matches=["q"], matching_rows={"q": [5, 6, 12]})
    audit.write_text(json.dumps(row))
    assert training_starts(train, 4, []) == [0, 4, 8, 12]
    assert training_starts(train, 4, [audit]) == [0, 8]
    with pytest.raises(ValueError, match="hash"):
        training_starts(train + 1, 4, [audit])
    audit.write_text(json.dumps({**row, "matching_rows": {}}))
    with pytest.raises(ValueError, match="Incomplete"):
        training_starts(train, 4, [audit])


def test_student_reload_matches_unfolded_logits_and_trains_only_scales(fixture_model):
    from asteria_flux.models.qwen3_5 import Qwen3_5ForCausalLM
    source, directory = fixture_model
    config = source.config
    config.intermediate_size = 256
    model = Qwen3_5ForCausalLM(config)
    path = directory / "teacher.gguf"
    write_fixture(path, model, rotated=True, ternary_down=True)
    dense, _ = load_model(path)
    trainable, _ = load_model(path, trainable_scales=True)
    ids = torch.tensor([[5, 4, 1, 6]])
    result = trainable(ids, labels=ids)
    torch.testing.assert_close(result.logits, dense(ids).logits)
    result.loss.backward()
    trained = [name for name, p in trainable.named_parameters() if p.requires_grad]
    assert trained == ["model.layers.1.mlp.down_proj.log_scale"]
    assert trainable.get_parameter(trained[0]).grad.abs().sum() > 0


def test_head_probe_reuses_teacher_hidden_states(tmp_path):
    from safetensors.torch import save_file
    from tools.loyal.metrics import probe_head

    torch.manual_seed(38)
    w = torch.randn(11, 8)
    x = torch.randn(3, 16, 8)
    save_file({"wiki": x}, tmp_path / "dev.safetensors")
    np.savez(tmp_path / "dev.npz", wiki=np.zeros((3, 16), dtype=np.int32))
    same = probe_head(w, w, tmp_path, tmp_path)
    assert same["overall"]["kl"] == 0 and same["overall"]["scored"] == 45
    changed = probe_head(w.roll(1, 0), w, tmp_path, tmp_path)
    assert changed["domains"]["wiki"]["kl"] > 0
    assert changed["overall"]["teacher_ppl"] == pytest.approx(same["overall"]["teacher_ppl"])


def test_chunked_full_vocabulary_teacher_gradient_is_exact():
    from tools.loyal.metrics import distribution_metrics

    torch.manual_seed(12)
    x = torch.randn(2, 5, 7, requires_grad=True)
    teacher = torch.randn_like(x)
    head, teacher_head = torch.randn(2, 17, 7)
    tokens = torch.randint(0, 17, x.shape[:2])
    result, grad = distribution_metrics(x, head, teacher, teacher_head, tokens, chunk=3,
                                        gradient=True)
    s = (x @ head.T).log_softmax(-1)
    t = (teacher @ teacher_head.T).log_softmax(-1)
    kl = (t.exp() * (t - s)).sum(-1).mean()
    kl.backward()
    nll = torch.nn.functional.nll_loss(s[:, :-1].reshape(-1, 17), tokens[:, 1:].flatten())
    torch.testing.assert_close(grad, x.grad)
    assert result["kl"] == pytest.approx(kl.item(), abs=1e-6)
    assert result["nll"] == pytest.approx(nll.item(), abs=1e-6)
    assert result["scored"] == 8


def test_partial_recomputation_preserves_distillation_loss_and_gradients(fixture_model):
    from tools.loyal.distill import train_batch

    model, _ = fixture_model
    model.lm_head.requires_grad_(False)
    head = model.lm_head.weight
    ids = torch.tensor([[3, 4, 1, 6, 7], [1, 3, 7, 2, 2]])
    target = torch.randn_like(model.model(ids).last_hidden_state)
    base = train_batch(model, head, ids, target)
    grads = [p.grad.clone() for p in model.parameters() if p.requires_grad]
    model.zero_grad(set_to_none=True)
    partial = train_batch(model, head, ids, target, retain_layers=1)
    assert partial == base
    for p, grad in zip((x for x in model.parameters() if x.requires_grad), grads, strict=True):
        torch.testing.assert_close(p.grad, grad, atol=0., rtol=0.)
    with pytest.raises(ValueError, match="retained"):
        train_batch(model, head, ids, target, retain_layers=3)


def test_checkpointed_distillation_reduces_kl_and_leaves_codes_frozen(fixture_model):
    from asteria_flux.models.qwen3_5 import Qwen3_5ForCausalLM
    from tools.loyal.distill import train_batch
    from tools.loyal.metrics import distribution_metrics

    source, directory = fixture_model
    config = source.config
    config.intermediate_size = 256
    teacher = Qwen3_5ForCausalLM(config).eval().requires_grad_(False)
    path = directory / "init.gguf"
    write_fixture(path, teacher, rotated=True, ternary_down=True)
    model, _ = load_model(path, trainable_scales=True)
    ids = torch.tensor([[5, 4, 1, 6, 7], [1, 3, 7, 2, 2]])
    target = teacher.model(ids).last_hidden_state
    down = model.model.layers[1].mlp.down_proj
    before = down.codes.clone()
    optimizer = torch.optim.AdamW([down.log_scale], lr=.01, weight_decay=0.)
    metrics = train_batch(model, teacher.lm_head.weight, ids, target)
    optimizer.step()
    hidden = model.model(ids).last_hidden_state
    final, _ = distribution_metrics(hidden, model.lm_head.weight, target, teacher.lm_head.weight, ids)
    assert final["kl"] < metrics["kl"]
    assert torch.equal(down.codes, before)


def test_training_cache_audit_scans_every_shard_and_final_partial_batch(tmp_path):
    from tools.loyal.audit_cache import audit_shards
    from tools.loyal.teacher import save

    ids = np.arange(35, dtype=np.int32).reshape(7, 5)
    for start in range(0, len(ids), 3):
        batch = torch.tensor(ids[start:start+3])
        hidden = torch.zeros(len(batch), 5, 9, dtype=torch.bfloat16)
        save(tmp_path / f"{start:06d}.safetensors", dict(ids=batch, hidden=hidden), "abc")
    count, size = audit_shards(tmp_path, ids, "abc", 3, 9)
    assert count == 3 and size == sum(p.stat().st_size for p in tmp_path.glob("*.safetensors"))
    ids[-1, -1] += 1
    with pytest.raises(ValueError, match="000006"):
        audit_shards(tmp_path, ids, "abc", 3, 9)
    with pytest.raises(ValueError, match="000000"):
        audit_shards(tmp_path, ids, "abc", 3, 10)
    (tmp_path / "000006.safetensors").unlink()
    with pytest.raises(ValueError, match="shards"):
        audit_shards(tmp_path, ids, "abc", 3, 9)


@pytest.fixture
def audited_focus_cache(tmp_path, monkeypatch):
    import hashlib
    import json
    import sys
    from tools.loyal.audit_cache import main
    from tools.loyal.teacher import save, source_id

    data, cache = tmp_path / "focus", tmp_path / "teacher-focus"
    data.mkdir()
    cache.mkdir()
    (tmp_path / "cache-check.json").write_text("existing main run")
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"lm_head.weight": "input.safetensors"}}))
    ids = np.arange(12, dtype=np.int32).reshape(3, 4)
    key = source_id(tmp_path, ids)
    hidden = torch.randn(3, 4, 8).bfloat16()
    head = torch.randn(12, 8).bfloat16()
    np.save(data / "train.npy", ids)
    (data / "blocks.json").write_text(json.dumps(dict(train_tokens_sha256=hashlib.sha256(ids).hexdigest())))
    save(tmp_path / "input.safetensors", {"lm_head.weight": head}, key)
    save(cache / "head.safetensors", dict(head=head), key)
    save(cache / "000000.safetensors", dict(ids=torch.tensor(ids), hidden=hidden), key)
    for split in ("dev", "test"):
        np.savez(data / f"{split}.npz", tools=ids)
        save(cache / f"{split}.safetensors", dict(tools=hidden), key)
    monkeypatch.setattr(sys, "argv", ["audit_cache", "--root", str(tmp_path), "--hf", str(tmp_path), "--focus-only"])
    main()
    return cache, ids, hidden, head, key


def test_focus_teacher_audit_can_use_only_independent_inputs(tmp_path, audited_focus_cache):
    import json
    from tools.loyal.audit_cache import main
    from tools.loyal.teacher import save

    cache, _, _, head, key = audited_focus_cache
    assert (tmp_path / "cache-check.json").read_text() == "existing main run"
    result = json.loads((tmp_path / "focus-cache-check.json").read_text())
    assert list(result) == ["teacher-focus"] and result["teacher-focus"]["shards"] == 1
    save(cache / "head.safetensors", dict(head=-head), key)
    with pytest.raises(ValueError, match="head differs"):
        main()


def test_focus_reuse_checks_full_rows_and_recomputes_a_witness_per_shard(tmp_path, audited_focus_cache):
    from tools.loyal.teacher import FocusReuse

    _, ids, hidden, head, _ = audited_focus_cache
    new = ids.copy()
    new[0, -1] += 1
    expected = hidden.clone()
    expected[0] *= -1
    rows = []

    def forward(tokens):
        index = tokens[:, 0] // 4
        rows.extend(index.tolist())
        return expected[index]

    cache = FocusReuse(tmp_path, tmp_path, new, head, 16)
    result, reused = cache.hidden(0, new, forward)
    assert torch.equal(result, expected) and reused == 1 and sorted(rows) == [0, 1]
    result, reused = cache.hidden(0, new + 1, lambda x: torch.ones(*x.shape, 8).bfloat16())
    assert reused == 0 and (result == 1).all()
    with pytest.raises(ValueError, match="witness"):
        cache.hidden(0, new, lambda x: -forward(x))


def test_focus_reuse_refuses_changed_bf16_shards_or_training_cache(tmp_path, audited_focus_cache):
    from tools.loyal.teacher import FocusReuse, save

    cache, ids, hidden, head, key = audited_focus_cache
    with pytest.raises(ValueError, match="head"):
        FocusReuse(tmp_path, tmp_path, ids, -head, 16)
    source = FocusReuse(tmp_path, tmp_path, ids, head, 16)
    hidden[-1] *= -1
    save(cache / "000000.safetensors", dict(ids=torch.tensor(ids), hidden=hidden), key)
    with pytest.raises(ValueError, match="shard"):
        source.hidden(0, ids, lambda x: hidden[:len(x)])
    save(tmp_path / "input.safetensors", {"lm_head.weight": head, "extra": hidden}, key)
    with pytest.raises(ValueError, match="BF16"):
        FocusReuse(tmp_path, tmp_path, ids, head, 16)


def test_teacher_cache_refuses_misaligned_data(tmp_path):
    from tools.loyal.teacher import save
    from tools.loyal.distill import cached_batch

    ids = np.arange(24, dtype=np.int32).reshape(6, 4)
    hidden = torch.randn(6, 4, 8)
    for start in (0, 3):
        save(tmp_path / f"{start:06d}.safetensors",
             {"ids": torch.tensor(ids[start:start+3]), "hidden": hidden[start:start+3]}, "abc")
    tokens, target = cached_batch(tmp_path, ids, "abc", 2, 3, 3, "cpu")
    torch.testing.assert_close(tokens, torch.tensor(ids[2:5], dtype=torch.long))
    torch.testing.assert_close(target, hidden[2:5])
    with pytest.raises(ValueError, match="teacher"):
        cached_batch(tmp_path, ids, "bad", 2, 3, 3, "cpu")
    with pytest.raises(ValueError, match="teacher"):
        cached_batch(tmp_path, ids + 1, "abc", 2, 3, 3, "cpu")


def test_dev_cache_rejects_a_changed_token_before_inference(tmp_path):
    from tools.loyal.teacher import save, source_id
    from tools.loyal.metrics import validate_split

    for file in ("config.json", "model.safetensors.index.json"):
        (tmp_path / file).write_text("{}")
    ids = np.asarray([[2, 3, 4, 6]], dtype=np.int32)
    np.savez(tmp_path / "dev.npz", sample=ids)
    save(tmp_path / "dev.safetensors", {"sample": torch.zeros(1, 4, 10)}, source_id(tmp_path, ids))
    validate_split(tmp_path, tmp_path, tmp_path, "dev")
    np.savez(tmp_path / "dev.npz", sample=ids+1)
    with pytest.raises(ValueError, match="teacher"):
        validate_split(tmp_path, tmp_path, tmp_path, "dev")


@pytest.mark.parametrize("scale_device", ["cpu", "cuda"])
def test_distilled_export_changes_only_fp16_scales_and_reloads(fixture_model, scale_device):
    from asteria_flux.models.qwen3_5 import Qwen3_5ForCausalLM
    from tools.loyal.distill import save_checkpoint
    from tools.loyal.freeze import freeze, verify_freeze
    from tools.loyal.compare import digest

    if scale_device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA export requires a GPU")
    source, directory = fixture_model
    source.config.intermediate_size = 256
    path, final = directory / "init.gguf", directory / "final.gguf"
    write_fixture(path, Qwen3_5ForCausalLM(source.config), rotated=True, ternary_down=True)
    model, _ = load_model(path, trainable_scales=True)
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    with torch.no_grad():
        for p in params.values():
            p.add_(.05)
        if scale_device == "cuda":
            # Include actual rounding boundaries on devices whose exp differs from the CPU.
            probe = torch.linspace(-7, -3, 1 << 20)
            ties = probe[probe.exp().half() != probe.cuda().exp().half().cpu()]
            if len(ties):
                for p in params.values():
                    p.flatten()[0] = ties[0]
    save_checkpoint(directory, params, torch.optim.AdamW(params.values()), 3,
                    {"source_sha256": digest(path), "run_id": "test"})
    weights = directory / "step-00003.safetensors"
    result = freeze(path, weights, final, scale_device=scale_device)
    report = verify_freeze(path, weights, final, scale_device=scale_device)
    assert report["scale_device"] == result["scale_device"] == scale_device
    if scale_device == "cuda" and len(ties):
        assert report["cpu_fp16_differences"] > 0
        with pytest.raises(ValueError, match="scale"):
            verify_freeze(path, weights, final, scale_device="cpu")
    assert report["groups"] == 32
    assert report["changed_scales"] == 32
    assert report["unchanged_other_tensors"] > 0
    if scale_device == "cuda":
        with torch.no_grad():
            for p in params.values():
                p.copy_(p.cuda().exp().half().float().log().cpu())
    loaded, _ = load_model(final)
    ids = torch.tensor([[2, 1, 4, 5]])
    torch.testing.assert_close(model(ids).logits, loaded(ids).logits)
    for a, b in zip(gguf.GGUFReader(path).tensors, gguf.GGUFReader(final).tensors, strict=True):
        if a.tensor_type.name == "TQ1_0":
            np.testing.assert_array_equal(a.data[:, :52], b.data[:, :52])
            assert (a.data[:, 52:] != b.data[:, 52:]).any()
        else:
            np.testing.assert_array_equal(a.data, b.data)
    with pytest.raises(ValueError, match="source"):
        freeze(final, weights, directory / "invalid.gguf")
    with pytest.raises(ValueError, match="scale"):
        verify_freeze(path, weights, path)


def test_block_reconstruction_preserves_each_residual_and_causal_mask(fixture_model):
    from tools.loyal.reconstruct import residuals

    source, _ = fixture_model
    tokens = torch.tensor([[1, 5, 4, 9], [2, 1, 3, 7]])
    model = source.model
    x = model.embed_tokens(tokens)
    emb = model.rotary_emb(x, torch.arange(4)[None])
    for layer in model.layers:
        a, b = residuals(layer, x, emb)
        x = (x + a) + b
    torch.testing.assert_close(model.norm(x), model(tokens).last_hidden_state)


def test_swap_reconstruction_retains_cardinality_and_teacher_signs():
    from asteria_flux.quantization.student import TernaryLinear
    from asteria_flux.quantization.ternary import quantize_topk
    from asteria_flux.models.qwen3_5.rotation import hadamard
    from tools.loyal.reconstruct import SwapLinear

    torch.manual_seed(18)
    weight = torch.randn(32, 512)
    basis = hadamard(weight, 256)
    q, s = quantize_topk(basis)
    layer = TernaryLinear(q, s, 256)
    active = SwapLinear(layer, weight, 8)
    x = torch.randn(4, 512, requires_grad=True)
    torch.testing.assert_close(layer(x), active(x))
    active(x).square().mean().backward()
    assert active.scores.grad.abs().sum() > 0
    assert active.log_scale.grad.abs().sum() > 0
    with torch.no_grad():
        active.scores.neg_()
        expected = active(x)
        frozen = active.freeze()
    assert (frozen.codes != q).any()
    assert (frozen.codes.view(-1, 256).count_nonzero(1) == 172).all()
    assert (frozen.codes * basis >= 0).all()
    torch.testing.assert_close(frozen(x), expected)


def test_block_reconstruction_keeps_best_held_out_scales(fixture_model):
    from asteria_flux.models.qwen3_5 import Qwen3_5ForCausalLM
    from tools.loyal.reconstruct import fit_layer

    source, directory = fixture_model
    source.config.intermediate_size = 256
    teacher = Qwen3_5ForCausalLM(source.config).eval()
    path = directory / "init.gguf"
    write_fixture(path, teacher, rotated=True, ternary_down=True)
    model, _ = load_model(path, trainable_scales=True)
    ids = torch.randint(0, 64, (8, 16))
    x = teacher.model.embed_tokens(ids).detach()
    layer = model.model.layers[1]
    with torch.no_grad():
        layer.mlp.down_proj.log_scale.add_(.5)
    trained, report = fit_layer(teacher.model.layers[1], layer, x, model.model.rotary_emb,
                                steps=24, batch=2, holdout=2, lr=.02, candidates=0)
    assert report["selected"]["loss"] < report["initial"]["loss"]
    assert torch.equal(trained.mlp.down_proj.codes, layer.mlp.down_proj.codes)


@pytest.mark.parametrize("scope", ["mlp", "attention"])
def test_restricted_scale_training_passes_gradients_through_frozen_layers_and_validates_restore(tmp_path, scope):
    from safetensors.torch import save_file
    from asteria_flux.quantization.student import TernaryLinear
    from tools.loyal.distill import average_and_clip, save_checkpoint, restore_scales
    from tools.loyal.scale_scope import audit_scope, restrict_updates

    keys = ["model.layers.0.linear_attn.in_proj_z.log_scale", "model.layers.0.mlp.gate_proj.log_scale",
            "model.layers.1.self_attn.k_proj.log_scale"]
    gen = torch.Generator().manual_seed(38)
    layers = [TernaryLinear(torch.randint(-1, 2, (256, 256), generator=gen, dtype=torch.int8),
                            torch.full((256, 1), .05), block=None) for _ in keys]
    params = {k: m.log_scale for k, m in zip(keys, layers, strict=True)}
    parent = {k: p.detach().clone() for k, p in params.items()}
    meta = {"source_sha256": "a" * 64, "run_id": "parent"}
    initial = tmp_path / "initial.safetensors"
    save_file(parent, initial, metadata=meta)
    batch = torch.randn(2, 256, generator=gen)

    def gradients():
        x = batch.clone().requires_grad_()
        y = x
        for layer in layers:
            y = layer(y)
        y.square().mean().backward()
        return x.grad

    reference = gradients()
    expected = {k: v.grad.clone() for k, v in params.items()}
    for value in params.values():
        value.grad = None
    active = restrict_updates(params, scope)
    assert list(active) == ([keys[1]] if scope == "mlp" else [keys[0], keys[2]])
    optimizer = torch.optim.AdamW(active.values(), lr=.001)
    torch.testing.assert_close(gradients(), reference)
    for k, value in params.items():
        if k in active:
            torch.testing.assert_close(value.grad, expected[k])
        else:
            assert not value.requires_grad and value.grad is None
    assert average_and_clip(active.values(), 1, 1.) > 0
    optimizer.step()
    child = dict(meta, run_id="special")
    save_checkpoint(tmp_path, params, optimizer, 1, child)
    updated = tmp_path / "step-00001.safetensors"
    report = audit_scope(initial, updated, scope)
    assert report["trainable"] == len(active) * 256
    assert report["frozen"] == (len(keys) - len(active)) * 256
    assert report["changed"] > 0
    loaded = {k: torch.zeros_like(v) for k, v in params.items()}
    restore_scales(updated, loaded, dict(child, step="1"))
    for k, value in params.items():
        assert torch.equal(loaded[k], value)
        assert torch.equal(loaded[k], parent[k]) == (k not in active)
    loaded[next(k for k in keys if k not in active)][0, 0] += .01
    save_file(loaded, updated, metadata=child)
    with pytest.raises(ValueError, match="frozen"):
        audit_scope(initial, updated, scope)
    with pytest.raises(ValueError):
        restrict_updates({"unknown.log_scale": params[keys[0]]}, scope)


def test_auxiliary_tuning_exports_f16_gate_rows_and_f32_norms(fixture_model):
    from asteria_flux.models.qwen3_5 import Qwen3_5ForCausalLM
    from tools.loyal.distill import save_checkpoint, optimizer_groups
    from tools.loyal.freeze import freeze, verify_freeze
    from tools.loyal.compare import digest

    source, directory = fixture_model
    source.config.intermediate_size = 256
    path, final = directory / "init.gguf", directory / "aux.gguf"
    write_fixture(path, Qwen3_5ForCausalLM(source.config), rotated=True, ternary_down=True,
                  half_gates=True)
    model, _ = load_model(path, trainable_scales=True)
    groups = optimizer_groups(model, auxiliary=True)
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert all(v.dtype == torch.float32 for v in params.values())
    assert model.model.layers[0].linear_attn.in_proj_a.weight.requires_grad
    assert model.model.layers[0].linear_attn.in_proj_b.weight.requires_grad
    assert model.model.layers[1].self_attn.q_norm.weight.requires_grad
    assert not model.model.layers[0].linear_attn.conv1d.weight.requires_grad
    assert not model.model.embed_tokens.weight.requires_grad
    assert not model.lm_head.weight.requires_grad
    ids = torch.tensor([[1, 3, 7, 1, 2]])
    optimizer = torch.optim.AdamW(groups, lr=.001)
    model(ids, labels=ids).loss.backward()
    assert all(v.grad is not None for v in params.values())
    optimizer.step()
    save_checkpoint(directory, params, optimizer, 2, {"source_sha256": digest(path), "run_id": "a"})
    weights = directory / "step-00002.safetensors"
    freeze(path, weights, final)
    assert verify_freeze(path, weights, final)["auxiliary"] == len(params) - 1
    loaded, _ = load_model(final)
    torch.testing.assert_close(model(ids).logits, loaded(ids).logits)
