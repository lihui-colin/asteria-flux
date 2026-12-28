import json
import shlex

import pytest

from tools.loyal import available032 as recipe


def test_plan_from_float_through_paired_evaluation(tmp_path, monkeypatch, capfd):
    out = tmp_path / "new run"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "6,7")
    monkeypatch.setenv("GENERAL_ONLY_STEPS", "96")
    monkeypatch.setenv("TEACHER_SCOPE", "scheduled")
    recipe.main(["--out", str(out), "--dry-run"])
    log = capfd.readouterr().out
    assert not out.exists()
    assert "convert_hf_to_gguf.py" in log and "--rotation independent --block 1024" in log
    assert "--reuse-focus" in log and "--schedule-dir" not in log
    commands = [shlex.split(line) for line in log.splitlines() if "tools.loyal.distill " in line]
    assert len(commands) == 4
    previous = None
    for cmd, steps, stop, first in zip(commands, (2048, 384, 128, 128), (256, 384, 128, 32),
                                      (0, 1024, 3812, 4624), strict=True):
        assert "--nproc_per_node=2" in cmd
        assert cmd[cmd.index("--steps") + 1] == str(steps)
        assert cmd[cmd.index("--stop-after") + 1] == str(stop)
        if previous:
            assert cmd[cmd.index("--init") + 1] == previous
            assert cmd[cmd.index("--first-row") + 1] == str(first)
            assert cmd[cmd.index("--general-only-steps") + 1] == str(steps)
        else:
            assert "--general-only-steps" not in cmd
        previous = cmd[cmd.index("--output") + 1] + f"/step-{stop:05d}.safetensors"
    assert previous in shlex.split(next(line for line in log.splitlines() if "tools.loyal.freeze " in line))
    assert "ifeval bfcl agent gsm8k when" in log and "paired_eval --verify-results" in log


def test_practice_plans():
    for plan, sha, supervision in (
        ("literals-ul", "1425329ae4b95d482477193c7b0a20f3db3432a4f50e7ca7ce3adb7db3e13c51", "literals"),
        ("available-full", "a55fb4a88985e47ef2f963d5e4a20674c018112440b11812704093503028c414", "decision"),
    ):
        path = recipe.EXP / "available032" / f"{plan}.plan.json"
        assert recipe.digest(path) == sha
        spec = json.loads(path.read_text())
        assert spec["tool_supervision"] == supervision
        assert [b["step"] for b in spec["batches"]] == list(range(4, 128, 8))
        assert len({i for b in spec["batches"] for i in b["rows"]}) == 32


def test_stage_guards_and_cpu_audit(tmp_path, monkeypatch, capfd):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    args = ["--out", str(tmp_path / "new")]
    with pytest.raises(SystemExit):
        recipe.main(args + ["--from", "gate", "--to", "gate"])
    with pytest.raises(SystemExit):
        recipe.main(args + ["--from", "eval", "--to", "gate"])
    with pytest.raises(SystemExit):
        recipe.main(args + ["--reference-root", args[1]])
    recipe.main(args + ["--reference-root", "output", "--dry-run"])
    log = capfd.readouterr().out
    assert "--verify-only" in log and "--verify-results" in log
    assert "evaluate.sh" not in log and "distill" not in log


def test_strict_win_uses_filtered_when_and_one_model():
    pairs = {task: dict(candidate_passed=2, reference_passed=1) for task in recipe.TASKS}
    pairs["when"]["filtered"] = dict(candidate_passed=1, reference_passed=1)
    report = dict(model_sha256="abc", candidate=recipe.TAG, paired={recipe.TAG + "_minus_loyal": pairs})
    assert recipe.check_scores(report, "abc") == 4
    with pytest.raises(ValueError):
        recipe.check_scores(report, "xyz")


def test_resume_and_resolve_practice_directories(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
    monkeypatch.setattr(recipe.subprocess, "run", lambda cmd, **kw: commands.append((cmd, kw["env"])))
    out = tmp_path / "replica"
    args = ["--out", str(out), "--base", str(tmp_path)]
    recipe.main(args + ["--to", "joint"])
    with pytest.raises(SystemExit):
        recipe.main(args + ["--to", "joint"])
    with pytest.raises(SystemExit):
        recipe.main(args + ["--from", "availability", "--base", str(out)])
    recovery = out / "expanded-check/recovery-1224"
    dest = recovery / "train/gate-literals128"
    dest.mkdir(parents=True)
    (dest / "resume.pt").touch()
    recipe.main(args + ["--from", "availability", "--to", "gate"])
    assert "--resume" in commands[-1][0]
    assert commands[-2][1]["FOCUS_TEACHER_SOURCE"] == str(out / "independent/expanded/specialization")
    for name, pool in (("literals-ul", "expanded"), ("available-full", "availability")):
        spec = recipe.read(recovery / f"{name}.plan.json")
        assert (recovery / spec["directory"]).resolve() == out / "independent" / pool / "specialization"
