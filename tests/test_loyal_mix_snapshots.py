import json
from pathlib import Path
import shutil
import subprocess

import pytest
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

from tools.loyal.compare import digest
from tools.loyal.mix_snapshots import interpolate


MLP = "model.layers.0.mlp.down_proj.log_scale"
LINEAR = "model.layers.0.linear_attn.in_proj_qkv.log_scale"
FULL = "model.layers.1.self_attn.q_proj.log_scale"


def parent(source, name, value, **changes):
    weights = source.parent / f"{name}.safetensors"
    metadata = dict(source_sha256=digest(source), run_id=name, step="8")
    scales = {k: torch.full((2, 2), value, dtype=torch.float32) for k in (MLP, LINEAR, FULL)}
    save_file({**scales, **changes}, weights, metadata=metadata)
    manifest = weights.with_suffix(".json")
    manifest.write_text(json.dumps(dict(**metadata, weights=str(weights), weights_sha256=digest(weights))))
    return manifest


@pytest.fixture
def inputs(tmp_path):
    source = tmp_path / "shared.gguf"
    source.write_bytes(b"common ternary codes and rotation")
    return source, parent(source, "a", -4), parent(source, "b", -8), tmp_path / "mixed.safetensors"


@pytest.mark.parametrize("attn,mlp", [(0.5, 0.25), (0., 1.), (1., 0.)])
def test_cross_run_projection_weights_and_replay(inputs, attn, mlp):
    source, a, b, out = inputs
    args = source, a, b, attn, mlp, out
    report = interpolate(*args)
    assert report == interpolate(*args, verify_only=True)
    assert report["attention"] == {"tensors": 2, "groups": 8}
    assert report["mlp"] == {"tensors": 1, "groups": 4}
    for key, actual in load_file(out).items():
        assert torch.all(actual == -4 - 4 * (mlp if key == MLP else attn))
    with pytest.raises(FileExistsError):
        interpolate(*args)
    with pytest.raises(ValueError, match="metadata"):
        interpolate(source, b, a, attn, mlp, out, verify_only=True)
    with safe_open(out, framework="pt") as saved:
        metadata = saved.metadata()
    changed = load_file(out)
    changed[MLP][0, 0] += 1
    tampered = out.with_name("tampered.safetensors")
    save_file(changed, tampered, metadata=metadata)
    with pytest.raises(ValueError, match="Wrong mixed scales"):
        interpolate(source, a, b, attn, mlp, tampered, verify_only=True)


def test_reject_different_basis_and_stale_weights(inputs):
    source, a, b, out = inputs
    other = source.with_name("other.gguf")
    other.write_bytes(b"different basis")
    with pytest.raises(ValueError, match="hash mismatch"):
        interpolate(source, a, parent(other, "other", -4), .5, .5, out)
    b.with_suffix(".safetensors").write_bytes(b"modified")
    with pytest.raises(ValueError, match="hash mismatch"):
        interpolate(source, a, b, .5, .5, out)
    assert not out.exists()


@pytest.mark.parametrize("key,value", [
    (MLP, torch.ones(2, 2, dtype=torch.float16)),
    (LINEAR, torch.ones(1, 2)),
    (FULL, torch.full((2, 2), torch.nan)),
    ("model.norm.weight", torch.ones(2, 2)),
])
def test_reject_incompatible_or_nonfinite_tensors(inputs, key, value):
    source, a, _, out = inputs
    with pytest.raises(ValueError):
        interpolate(source, a, parent(source, "bad", -4, **{key: value}), .5, .5, out)
    assert not out.exists()


@pytest.mark.parametrize("attn,mlp", [(-.1, 0.), (.5, 1.1), (float("nan"), .5)])
def test_reject_bad_coefficients(inputs, attn, mlp):
    source, a, b, out = inputs
    with pytest.raises(ValueError, match="alpha"):
        interpolate(source, a, b, attn, mlp, out)
    assert not out.exists()


def test_resume_uses_expanded_cache_and_only_requests_unfinished_tasks(tmp_path):
    tools = tmp_path / "tools" / "loyal"
    tools.mkdir(parents=True)
    runner = tools / "expanded_candidates.sh"
    shutil.copyfile(Path(__file__).parents[1] / "tools" / "loyal" / runner.name, runner)
    # Stop before scoring. No model inference or access to the user's cache.
    (tools / "evaluate.sh").write_text('printf "%s\\n" "$RUN" "$WHEN_AUDIT_ROOT" "$@"\nexit 41\n')
    work = tmp_path / "output" / "independent" / "expanded"
    tag = "h1024-balanced-expanded-general128-q128-tools128-typed-literals-responses-s8"
    for task in ("when", "agent", "ifeval", "bfcl"):
        folder = work / "cache" / task
        folder.mkdir(parents=True)
        for ext in ("jsonl", "settings.json", "scores.json"):
            (folder / f"{tag}.{ext}").write_text("{}")
    model = work / f"{tag}.gguf"
    model.write_bytes(b"fixture")
    plan = ["bash", str(runner), "plan", "typed8"]
    assert subprocess.check_output(plan, text=True).strip().endswith("pending: bfcl ifeval gsm8k")
    for task in ("ifeval", "bfcl"):
        (work / "cache" / task / f"{tag}.flags.json").write_text("{}")
    assert subprocess.check_output(plan, text=True).strip().endswith("pending: gsm8k")
    result = subprocess.run(["bash", str(runner), "eval", "typed8"], capture_output=True, text=True)
    assert result.returncode == 41
    assert result.stdout.splitlines() == [
        str(work / "cache"), str(tmp_path / "experiments" / "loyal_6gb" / "results"), tag, str(model), "gsm8k",
    ]
    for args in (["mix", "typed8", "101", "25"], ["mix", "q256", "50", "25"], ["plan", "../other"]):
        result = subprocess.run(["bash", str(runner), *args], capture_output=True)
        assert result.returncode == 2
