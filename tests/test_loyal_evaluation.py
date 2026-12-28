"""Checks for the static evaluators. No model output is executed."""


def test_gsm_preserves_other_answers_after_one_request_times_out(tmp_path, monkeypatch):
    from contextlib import nullcontext
    import json
    from types import SimpleNamespace
    import sys
    import pytest
    from tools.loyal import arithmetic

    model, out = tmp_path / "float.gguf", tmp_path / "math.jsonl"
    model.write_bytes(b"fixture")
    tokenizer = SimpleNamespace(render_chat=lambda question, **kw: question, encode=lambda x: [int(x[-1])])
    monkeypatch.setattr(sys, "argv", ["arithmetic", "--server", "local", "--model", str(model), "--hf", ".",
                                      "--data", ".", "--output", str(out), "--parallel", "1"])
    monkeypatch.setattr(arithmetic, "HFTokenizer", lambda _: tokenizer)
    monkeypatch.setattr(arithmetic, "problems", lambda *_: [(0, "a0", "0"), (1, "b1", "1")])
    monkeypatch.setattr(arithmetic, "server", lambda _: nullcontext("local"))
    requests = []

    def generate(url, tokens, limit):
        requests.append(tokens[0])
        if tokens == [0] and not restored:
            raise TimeoutError("one slow request")
        return {"content": f"#### {tokens[0]}", "tokens_predicted": 4, "stop_type": "eos"}

    monkeypatch.setattr(arithmetic, "complete", generate)
    restored = False
    with pytest.raises(TimeoutError):
        arithmetic.main()
    assert requests == [0, 1, 0]
    assert not out.with_suffix(".scores.json").exists()
    assert [json.loads(line)["key"] for line in out.read_text().splitlines()] == [1]
    restored = True
    requests.clear()
    arithmetic.main()
    assert requests == [0]
    assert json.loads(out.with_suffix(".scores.json").read_text())["strict"] == 2


def test_retry_only_transport_timeouts_in_the_same_generation_batch():
    import pytest
    from tools.loyal.instructions import completed_requests

    attempts = []

    def generate(key):
        attempts.append(key)
        if key == "slow" and attempts.count(key) == 1:
            raise TimeoutError("slow response")
        if key == "bad":
            raise ValueError("invalid model settings")
        return key

    assert list(completed_requests(generate, ["slow", "ok"], 1)) == ["ok", "slow"]
    assert attempts == ["slow", "ok", "slow"]
    with pytest.raises(ValueError, match="settings"):
        list(completed_requests(generate, ["bad"], 1))
    assert attempts.count("bad") == 1


def test_math_development_keeps_train_tail_separate_from_prior_examples_and_test_questions():
    import pytest
    from tools.loyal.math_dev import reserve

    training = [{"question": text, "answer": f"example\n#### {i}"} for i, text in enumerate(
        ("earlier", "used", "USed ", "train A", "test\nitem", "train B", "train C"))]
    official = [{"question": " TEST item "}]
    cases = reserve(training, official, tail=5, count=3)
    assert cases == reserve(training, official, tail=5, count=3)
    assert set(cases) == {("train-3", "train A", "3"), ("train-5", "train B", "5"), ("train-6", "train C", "6")}
    with pytest.raises(ValueError):
        reserve(training, official, tail=5, count=4)


def test_math_development_requires_clean_training_pools_and_pinned_inputs(tmp_path):
    import json
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pytest
    from tokenizers import Tokenizer, models
    from tools.loyal.math_dev import build_plan, checked_problems

    tokenizer = Tokenizer(models.WordLevel({"Earlier question": 0, " LAST   question ": 1}))
    source = [{"question": v, "answer": f"#### {i}"} for i, v in enumerate(("Earlier question", "Last question"))]
    train, test = tmp_path / "gsm8k_train.parquet", tmp_path / "gsm8k_test.parquet"
    pq.write_table(pa.Table.from_pylist(source), train)
    pq.write_table(pa.Table.from_pylist([{"question": "Official held out"}]), test)
    pool = tmp_path / "pool.npy"
    np.save(pool, np.array([[0]], dtype=np.int32))
    plan = build_plan(tmp_path, tokenizer, [pool], tail=1, count=1)
    assert checked_problems(tmp_path, json.loads(json.dumps(plan))) == [("train-1", "Last question", "1")]
    with pytest.raises(ValueError):
        checked_problems(tmp_path, dict(plan, keys=["train-0"]))
    np.save(pool, np.array([[1]], dtype=np.int32))
    with pytest.raises(ValueError, match="overlap"):
        build_plan(tmp_path, tokenizer, [pool], tail=1, count=1)
    pq.write_table(pa.Table.from_pylist([{"question": "Other held out"}]), test)
    with pytest.raises(ValueError):
        checked_problems(tmp_path, plan)


def test_filtered_tool_decisions_use_the_original_order_and_only_available_pairs():
    from tools.loyal.controls import tool_decisions

    # The option permutation differs for the two families. B keeps only the follow-up.
    rows = [{"key": key, "answer": answer, "choice": choice, "pass": passed}
            for key, answer, choice, passed in [
                ("A/tool_call", "C", "C", "1"), ("A/cannot_answer", "D", "C", "0"),
                ("A/request_for_info", "A", "B", "0"), ("B/request_for_info", "C", "C", "1"),
                ("B/tool_call", "D", "D", "1"), ("B/cannot_answer", "B", "B", "1")]]
    result = tool_decisions(rows, ["when/B/tool_call", "when/B/cannot_answer"])
    assert result["filtered"] == {"questions": 4, "correct": 2}
    assert result["both"] == {"questions": 1, "correct": 0}
    assert result["all_three"] == {"questions": 1, "correct": 0}
    assert result["decisions"]["cannot_answer"]["tool_call"] == 1
    assert result["decisions"]["request_for_info"] == {
        "direct": 1, "request_for_info": 1, "tool_call": 0, "cannot_answer": 0}


def test_filtered_tool_decisions_reject_unknown_keys_and_corrupt_option_labels():
    import pytest
    from tools.loyal.controls import tool_decisions

    row = {"key": "A/tool_call", "answer": "C", "choice": "C", "pass": "1"}
    for patch in ({"answer": "B"}, {"choice": ""}, {"choice": "BC"}, {"pass": "0"},
                  {"key": "A/direct", "answer": "B", "pass": "0"}):
        with pytest.raises(ValueError):
            tool_decisions([row | patch], [])
    with pytest.raises(ValueError):
        tool_decisions([row, row], ["when/A/tool_call"])
    with pytest.raises(ValueError):
        tool_decisions([row], ["when/A/other"])


def test_instruction_recovery_compares_two_independent_exports_with_matching_tokens(tmp_path):
    import json
    import pytest
    from tools.loyal.instruction_audit import main

    folder = tmp_path / "ifeval"
    folder.mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "data/ifeval.jsonl").write_text('{"key": 3, "instruction_id_list": ["length", "case"]}\n')
    settings = dict(thinking=False, parallel=8, context=2048, temperature=0, max_new_tokens=512,
                    seed=38, data_id="f"*64)
    for tag, flag, sha in [("calibrated", False, "a"*64), ("student", True, "b"*64)]:
        (folder / f"{tag}.settings.json").write_text(json.dumps(dict(settings, sha256=sha)))
        (folder / f"{tag}.flags.json").write_text(json.dumps({"3": [[True, flag], [True, True]]}))
        scores = dict(strict=dict(prompts=1, instructions=2, passed=int(flag), followed=1 + int(flag)))
        (folder / f"{tag}.scores.json").write_text(json.dumps(scores))
    output = tmp_path / "delta.json"
    args = ["--root", str(tmp_path), "--archive", str(tmp_path), "--reference", "calibrated",
            "--tags", "student", "--output", str(output)]
    main(args)
    changes = json.loads(output.read_text())["student"]
    assert changes["prompt"]["all"]["gained"] == changes["instruction"]["case"]["gained"] == 1
    assert changes["reference_model_sha256"] == "a"*64 and changes["model_sha256"] == "b"*64
    assert changes["reference"] == "calibrated" and changes["data_id"] == "f"*64
    for bad_id in ("e"*64, None):
        (folder / "student.settings.json").write_text(json.dumps(dict(settings, sha256="b"*64, data_id=bad_id)))
        with pytest.raises(ValueError, match="data_id"):
            main(args)


def test_instruction_diagnostic_pairs_constraints_and_keeps_prompt_scores_separate():
    import pytest
    from tools.loyal.instruction_audit import compare

    prompts = [{"key": 3, "instruction_id_list": ["format", "length"]},
               {"key": 7, "instruction_id_list": ["length"]}]
    base = {"7": [[True], [True]], "3": [[True, False], [True, True]]}
    candidate = {"3": [[False, True], [True, True]], "7": [[False], [True]]}
    report = compare(prompts, base, candidate)
    assert report["prompt"]["all"] == dict(n=2, reference=1, candidate=0, gained=0, lost=1)
    assert report["prompt"]["multiple"]["lost"] == 0
    assert report["prompt"]["single"]["lost"] == 1
    assert report["instruction"]["all"] == dict(n=3, reference=2, candidate=1, gained=1, lost=2)
    assert report["instruction"]["length"] == dict(n=2, reference=1, candidate=1, gained=1, lost=1)
    assert report["instruction"]["format"]["lost"] == 1
    for wrong in ({"3": candidate["3"]}, dict(candidate, extra=base["7"]),
                  {"3": candidate["7"], "7": candidate["7"]}, dict(candidate, **{"7": [["0"], [True]]})):
        with pytest.raises(ValueError):
            compare(prompts, base, wrong)
    with pytest.raises(ValueError):
        compare(prompts + [prompts[0]], base, candidate)


def test_evaluation_launcher_explains_modes_and_rejects_unknown_tasks(tmp_path):
    from pathlib import Path
    import subprocess

    script = Path(__file__).resolve().parents[1] / "tools/loyal/evaluate.sh"
    help_text = subprocess.run(["bash", script, "--help"], check=True, capture_output=True, text=True).stdout
    assert all(mode in help_text for mode in ("valid", "test-full", "ifeval", "thinking",
                                               "gsm8k", "ceval", "smoke", "bench", "batched", "tokens", "retrieval",
                                               "agent", "aime", "focus-dev", "focus-test"))
    model = tmp_path / "model.gguf"
    model.touch()
    bad = subprocess.run(["bash", script, "candidate", model, "invalid"], capture_output=True, text=True)
    assert bad.returncode == 2 and "invalid" in bad.stderr


def test_replay_plan_uses_parent_selections_and_does_no_training_or_writes(tmp_path):
    import os
    from pathlib import Path
    import subprocess

    script = Path(__file__).resolve().parents[1] / "tools/loyal/replay.sh"
    opts = dict(env=dict(os.environ, RUN=str(tmp_path / "new-run"), BASE="hf", REF="reference.gguf",
                         CUDA_VISIBLE_DEVICES="4,5,6,7"),
                capture_output=True, text=True)
    cmd = ["bash", str(script)]
    plan = subprocess.run(cmd + ["--plan", "all"], check=True, **opts).stdout
    assert plan.index("tools.loyal.quantize") < plan.index("tools.loyal.calibrate") < plan.index("tools.loyal.distill")
    assert plan.count("tools.loyal.distill") == 4 and plan.count("tools.loyal.selection") == 4
    assert plan.count("CUDA_VISIBLE_DEVICES=4 python -m tools.loyal.selection") == 4
    assert "scale-a/selection.json" in plan and "extend/selection.json" in plan
    assert "student.gguf" in plan and "--verify-only" in plan and "tools.loyal.verify_blocks" in plan
    assert "--rotation independent" in plan
    assert "agent.gguf" in plan and "focus-d/selection.json" in plan
    assert "tools.loyal.focus_data" in plan and "--focused" in plan and "teacher-focus" in plan
    assert plan.index("focus/text-overlap.json") < plan.index("tools.loyal.audit_focus") < plan.index("teacher-focus")
    assert plan.index("teacher-focus") < plan.index("tools.loyal.audit_cache") < plan.index("--focused")
    control = subprocess.run(cmd + ["--plan", "uniform-d"], check=True, **opts).stdout
    assert "continue-c/selection.json" in control and "--batch 1" in control
    assert "--focused --uniform-kl" in control and "--uniform-kl" not in plan
    assert "uniform-d" in control and "--nproc_per_node=4" in control
    assert "reference.gguf" not in plan
    assert plan.index("convert_hf_to_gguf.py") < plan.index("tools.loyal.audit_base") < plan.index("tools.loyal.quantize")
    assert "--outtype bf16 --no-mtp" in plan and f"--layout {tmp_path}/new-run/bf16.gguf" in plan
    assert plan.count("--block 512") == 3
    env = dict(opts["env"], REORDER="balanced", BLOCK="1024")
    custom = subprocess.run(cmd + ["--plan", "calibrate"], check=True, env=env,
                            capture_output=True, text=True).stdout
    assert custom.count("--reorder balanced") == 2 and custom.count("--block 1024") == 3
    assert subprocess.run(cmd + ["data", "unknown"], **opts).returncode == 2
    assert not list(tmp_path.iterdir())


def test_reproduction_controller_is_side_effect_free_in_plan_and_lists_validation_scopes(tmp_path):
    import os
    import subprocess
    import sys

    run = tmp_path / "new-run"
    env = dict(os.environ, BASE="missing-hf", REF="missing-reference.gguf")
    command = [sys.executable, "-m", "tools.loyal.reproduce", "plan", "--run", str(run),
               "--stages", "publish", "agent-publish"]
    planned = subprocess.run(command, env=env, capture_output=True, text=True, check=True).stdout
    assert "tools.loyal.freeze" in planned and "agent.gguf" in planned
    assert "--verify-only" in planned and not run.exists()

    check = subprocess.run(
        [sys.executable, "-m", "tools.loyal.reproduce", "check", "--run", str(run),
         "--model", "student.gguf", "--dry-run"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "tools.loyal.verify_blocks" in check and "tools/loyal/evaluate.sh" in check
    assert "valid-full" in check and "agent" in check and not run.exists()

    bad = subprocess.run(
        [sys.executable, "-m", "tools.loyal.reproduce", "plan", "--run", str(run),
         "--stages", "unknown"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert bad.returncode == 2 and "unknown stage" in bad.stderr


def test_float_reproduction_manifest_excludes_reference_checkpoint(tmp_path):
    import json
    import os
    import subprocess
    import sys

    report = tmp_path / "plan.json"
    reference = tmp_path / "unrelated.gguf"
    reference.write_bytes(b"unused")
    result = subprocess.run(
        [sys.executable, "-m", "tools.loyal.reproduce", "plan", "--manifest", str(report),
         "--run", str(tmp_path / "run"), "--stages", "calibrate"],
        env=dict(os.environ, REF=str(reference), REORDER="rms", BLOCK="512"),
        text=True, capture_output=True, check=True)
    plan = json.loads(report.read_text())
    assert str(reference) not in result.stdout + report.read_text()
    assert "reference" not in plan["inputs"]
    assert plan["environment"]["REORDER"] == "rms"
    assert plan["environment"]["BLOCK"] == "512"
    for source in ("tools/ggml_dequant.cpp", "tools/llama_reference.cpp",
                   "tools/loyal/build_runtime.sh", "tools/loyal/serve.sh",
                   "tools/loyal/board.html", "tools/qwen3_5/verify_gguf.py", "pyproject.toml"):
        assert len(plan["source_sha256"][source]) == 64


def test_live_training_records_initial_hashes_and_persists_failed_acceptance(tmp_path, monkeypatch):
    import hashlib
    import json
    from tools.loyal import reproduce

    monkeypatch.setattr(reproduce, "_repo_root", lambda: tmp_path)
    run = tmp_path / "run"
    base = tmp_path / "base"
    base.mkdir()
    script = tmp_path / "tools/loyal/replay.sh"
    script.parent.mkdir(parents=True)
    code = script.with_name("scorer.py")
    code.write_text("v1")
    script.write_text('cp "$RUN/reproduction-manifest.json" "$RUN/before.json" || exit 3\n'
                      'printf v2 > tools/loyal/scorer.py\nexit 7\n')
    cmd = ["train", "--base", str(base), "--run", str(run), "--stages", "accept"]
    assert reproduce.main(cmd) != 0
    before = json.loads((run / "before.json").read_text())
    record = json.loads((run / "reproduction-manifest.json").read_text())
    assert before["status"] == "started" and record["status"] == "failed" and record["exit_code"] == 7
    assert before["source_sha256"] == record["source_sha256"]
    assert record["source_sha256"]["tools/loyal/scorer.py"] == hashlib.sha256(b"v1").hexdigest()
    assert record["changed_sources"] == ["tools/loyal/scorer.py"]
    assert "accept" in record["commands"][0] and record["finished_at_utc"] >= record["generated_at_utc"]
    script.write_text('exit 0\n')
    assert reproduce.main(cmd) == 0
    complete = json.loads((run / "reproduction-manifest.json").read_text())
    assert complete["status"] == "completed" and complete["changed_sources"] == []
    assert {json.loads(p.read_text())["status"] for p in (run / "manifests").glob("*.json")} == {
        "failed", "completed"}


def test_standalone_when_uses_the_same_audits_as_the_independent_run(tmp_path, monkeypatch):
    from tools.loyal.reproduce import Config, _evaluate

    monkeypatch.delenv("WHEN_AUDIT_ROOT", raising=False)
    monkeypatch.delenv("SPLITS", raising=False)
    config = Config(tmp_path, tmp_path / "hf", tmp_path / "patch", tmp_path / "run")
    model = tmp_path / "candidate.gguf"
    cmd, = _evaluate(config, model, "new", ["agent", "when"], dry_run=True)
    assert "WHEN_AUDIT_ROOT=experiments/loyal_6gb/results" in cmd
    monkeypatch.setenv("SPLITS", "data")
    cmd, = _evaluate(config, model, "new", ["when"], dry_run=True)
    assert "WHEN_AUDIT_ROOT" not in cmd


def test_independent_replay_starts_at_bf16_and_ends_at_offline_acceptance(tmp_path):
    import os
    import subprocess
    import sys

    run, work = tmp_path / "cache", tmp_path / "work"
    cmd = [sys.executable, "-m", "tools.loyal.reproduce", "plan", "--run", str(run),
           "--stages", "independent"]
    result = subprocess.run(cmd, env=dict(os.environ, WORK=str(work), BLOCK="512", REORDER="balanced",
                                          STEPS="512", SNAPSHOT="256", CUDA_VISIBLE_DEVICES="4,5",
                                          SCALE_DEVICE="cuda", EVAL_PARALLEL="0"),
                            capture_output=True, text=True, check=True)
    plan = result.stdout
    assert "loyal-6gb.gguf" not in plan
    assert plan.index("convert_hf_to_gguf.py") < plan.index("tools.loyal.quantize")
    assert plan.count("--locate-blocks") == 3
    assert plan.count("tools.loyal.distill") == 1 and "--exclude-overlaps" in plan
    assert f"--gguf {work}/h512-balanced.gguf" in plan and "--reorder balanced" in plan
    assert "--steps 512" in plan and "--stop-after 256" in plan
    assert "h512-balanced-qad/step-00256.safetensors" in plan
    assert plan.count("--scale-device cuda") == 2
    assert "[verify-dev]" in plan and "h512-balanced-q256-dev-b2.json" in plan
    assert "h512-balanced-dev-b2.json" in plan
    assert plan.index("[freeze]") < plan.index("[verify-dev]") < plan.index("[accept]")
    assert plan.index("--verify-only") < plan.index("tools.loyal.verify_blocks")
    assert plan.index("tools.loyal.audit_cache") < plan.index("tools.loyal.distill")
    assert "ifeval bfcl agent gsm8k when" in plan
    assert "WHEN_AUDIT_ROOT=experiments/loyal_6gb/results" in plan
    assert plan.index("tools.loyal.evidence") < plan.index("tools.loyal.reproduce align")
    assert plan.index("tools.loyal.paired_eval") < plan.index("tools.loyal.reproduce align")
    more = subprocess.run(cmd[:-1] + ["oracle", "recipe"], env=dict(os.environ, WORK=str(work),
                          REORDER="balanced", BLOCK="512"), capture_output=True, text=True, check=True).stdout
    assert more.count("llama_reference") == 2 and "tools.qwen3_5.verify_gguf" in more
    assert "tools.loyal.recipe pack" in more and f"--calibration {work}/h512-balanced.json" in more
    assert more.index("tools.loyal.recipe restore") < more.index("cmp ")
    assert not run.exists() and not work.exists()


def test_full_bf16_run_rechecks_rebuild_and_tool_recovery_before_applying_the_gate(tmp_path):
    import os
    import subprocess
    import sys

    run, work = tmp_path / "cache", tmp_path / "work"
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="2,3",
               EVAL_PARALLEL="1", WORK=str(work), ROTATION="independent", BLOCK="1024",
               REORDER="balanced", GENERAL_MIX="expanded", STEPS="2048", SNAPSHOT="256",
               TOOL_STEPS="128", TOOL_SNAPSHOT="32", TOOL_MIX="typed", TOOL_LOSS="responses",
               TOOL_LITERALS="1", TOOL_TARGET="all", TQ_ACTIVE="172")
    cmd = [sys.executable, "-m", "tools.loyal.reproduce", "plan", "--run", str(run),
           "--stages", "independent-full"]
    plan = subprocess.check_output(cmd, env=env, text=True)
    expected = ["convert_hf_to_gguf.py", "tools.loyal.quantize", "[distill]", "[tool-distill]",
                "[freeze]", "tools.loyal.verify_blocks", "[verify-dev]", "[oracle]",
                "tools.loyal.recipe restore", "cmp ", "[evaluate-model]", "[evidence]",
                "tools.loyal.paired_eval --root", "[control-tasks]", "[recovery]",
                "tools.loyal.heldout --results", "tools.loyal.reproduce align"]
    offsets = [plan.index(marker) for marker in expected]
    assert offsets == sorted(offsets)
    assert plan.count("tools.loyal.reproduce align") == plan.count("tools.loyal.paired_eval --root") == 1
    assert "h1024-balanced-expanded-q256-tools128-typed-literals-responses-s32.gguf" in plan
    assert "loyal-6gb.gguf" not in plan and not run.exists() and not work.exists()


def test_scheduled_teacher_plan_targets_only_the_general_run_and_repeats_the_audit(tmp_path):
    import os
    import subprocess

    launcher = ["bash", "tools/loyal/from_bf16.sh", "plan"]
    env = dict(os.environ, BASE=str(tmp_path / "float"), OUT=str(tmp_path / "new"),
               TEACHER_SCOPE="scheduled", CUDA_VISIBLE_DEVICES="")
    for profile, step, prefix in [("q128-ptq5", 128, 0), ("typed32", 256, 0), ("general128-q192", 192, 128)]:
        plan = subprocess.check_output([*launcher, profile], env=env, text=True)
        commands = [line for line in plan.splitlines() if "--through-step" in line]
        assert len(commands) == 2
        assert "tools.loyal.teacher " in commands[0] and "tools.loyal.audit_cache " in commands[1]
        for line in commands:
            assert f"--through-step {step}" in line and f"--schedule-dir {env['OUT']}" in line
            assert f"--general-only-steps {prefix}" in line and "--global-batch 4" in line
        assert "--steps 2048" in plan and "--batch 2" in plan
    assert "--through-step" not in subprocess.check_output([*launcher, "q128"], env=dict(env, TEACHER_SCOPE="full"),
                                                           text=True)
    for cmd in [["python", "-m", "tools.loyal.teacher", "--data", "a", "--hf", "b", "--output", "c",
                 "--schedule-dir", "d", "--through-step", "3", "--limit", "64"],
                ["python", "-m", "tools.loyal.audit_cache", "--root", "a", "--hf", "b", "--focus-only",
                 "--schedule-dir", "d", "--through-step", "3"]]:
        rejected = subprocess.run(cmd, env=env, text=True, capture_output=True)
        assert rejected.returncode == 2 and "scheduled" in rejected.stderr
    assert subprocess.run([*launcher, "q128"], env=dict(env, TEACHER_SCOPE="unknown"),
                          capture_output=True).returncode != 0
    assert not (tmp_path / "new").exists()


def test_h1024_launcher_selects_only_the_requested_devices_and_ignores_old_run_options(tmp_path):
    import os
    import subprocess

    cmd = ["bash", "tools/loyal/from_bf16.sh", "plan"]
    env = dict(os.environ, BASE=str(tmp_path / "float"), OUT=str(tmp_path / "new"),
               CUDA_VISIBLE_DEVICES="", CUDA_DEVICE_ORDER="FASTEST_FIRST", RUN="old-run", WORK="old-work",
               SCALE_DEVICE="cpu", ROTATION="identity", TOOL_MIX="format", TOOL_STEPS="256",
               SAVE_INTERVAL="0", STEPS="32", RESUME="1", TOOL_TARGET="attention")
    for name, suffix in [("q64", "q64"), ("q128", "q128"), ("q256", "q256"), ("q768", "q768"),
                         ("q576", "q576"), ("q1104", "q1104"),
                         ("typed32", "q256-tools128-typed-literals-responses-s32")]:
        plan = subprocess.check_output([*cmd, name], env=env, text=True)
        assert "CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2,3" in plan
        assert "env CUDA_VISIBLE_DEVICES=2 WHEN_AUDIT_ROOT=" in plan
        assert "env CUDA_VISIBLE_DEVICES=3 WHEN_AUDIT_ROOT=" in plan
        assert "old-work" not in plan and "old-run" not in plan and "--resume" not in plan
        assert "--rotation independent" in plan and "--block 1024" in plan and "--reorder balanced" in plan
        assert "--expanded-training" in plan and "--steps 2048" in plan and "--scale-device cuda" in plan
        assert f"{tmp_path}/new/h1024-balanced-expanded-{suffix}.gguf" in plan
        assert ("--typed-curriculum" in plan) == (name == "typed32")
        assert "loyal-6gb.gguf" not in plan and "[align-model]" in plan
    assert not (tmp_path / "new").exists()
    for invalid in ("legacy", "q0", "q08", "q2049", "q-128", "q128/name"):
        assert subprocess.run([*cmd, invalid], env=env, capture_output=True).returncode != 0


def test_repeat_and_deterministic_plans_keep_separate_weights_and_evaluation_keys(tmp_path, monkeypatch):
    import subprocess

    launcher = ["bash", "tools/loyal/from_bf16.sh", "plan"]
    monkeypatch.setenv("OUT", str(tmp_path / "compare"))
    monkeypatch.setenv("QAD_MODE", "det")
    variant = "h1024-balanced-expanded"
    for profile, mode, expected in (("q128", "standard", "q128"), ("repeat-q128", "repeat", "repeat-q128"),
                                    ("det-q128", "det", "det-q128"), ("det-avg96-128x16", "det", "det-avg96-128x16"),
                                    ("det-typed32", "det", "det-q256-tools128-typed-literals-responses-s32")):
        plan = subprocess.check_output([*launcher, profile], text=True)
        prefix = variant if mode == "standard" else f"{variant}-{mode}"
        tag = f"{variant}-{expected}"
        train = [line for line in plan.splitlines() if "tools.loyal.distill " in line]
        assert len(train) == (2 if profile.endswith("typed32") else 1)
        assert f"{prefix}-qad " in train[0]
        for line in train:
            assert f"/{variant}.gguf " in line
            assert ("--deterministic" in line) == (mode == "det")
            assert ("CUBLAS_WORKSPACE_CONFIG=:4096:8" in line) == (mode == "det")
        proof, = [line for line in plan.splitlines() if "tools.loyal.evidence " in line]
        assert f"--variant {variant} --candidate {tag} " in proof
        assert ("--qad-mode" not in proof if mode == "standard" else f"--qad-mode {mode}" in proof)
        assert f"/{tag}.gguf" in plan and f"--candidate {tag} --reference loyal" in plan
    for bad in ("det-det-q128", "repeat-det-q128", "det-q0"):
        assert subprocess.run([*launcher, bad], capture_output=True).returncode != 0
    assert not (tmp_path / "compare").exists()


def test_full_average_plan_freezes_and_evaluates_the_same_single_gguf(tmp_path, monkeypatch):
    import subprocess

    launcher = ["bash", "tools/loyal/from_bf16.sh", "plan"]
    monkeypatch.setenv("OUT", str(tmp_path / "avg"))
    monkeypatch.setenv("AVERAGE_FROM", "512")
    plan = subprocess.check_output([*launcher, "avg64-128"], text=True)
    variant = "h1024-balanced-expanded"
    candidate = f"{variant}-avg64-128"
    lines = [s for s in plan.splitlines() if "tools.loyal.average " in s]
    assert len(lines) == 2 and "--verify-only" in lines[-1]
    assert all(line.count(f"{variant}-qad/step-") == 2 for line in lines)
    assert lines[0].index("step-00064") < lines[0].index("step-00128")
    assert f"/scope/{candidate}.safetensors" in lines[0]
    assert f"--candidate {candidate} " in plan and f"{candidate}.gguf" in plan
    assert "--stop-after 128 " in plan and "--steps 2048 " in plan
    assert "tools.loyal.average " not in subprocess.check_output([*launcher, "q128"], text=True)
    for invalid in ("avg64-64", "avg128-64", "avg32-128", "avg64-130", "avg64-9999"):
        assert subprocess.run([*launcher, invalid], capture_output=True).returncode != 0
    assert not (tmp_path / "avg").exists()


def test_short_average_intervals_are_explicit_in_the_model_name_and_source_steps(tmp_path, monkeypatch):
    import subprocess

    launcher = ["bash", "tools/loyal/from_bf16.sh", "plan"]
    monkeypatch.setenv("OUT", str(tmp_path / "avg"))
    monkeypatch.setenv("AVERAGE_INTERVAL", "16")
    for suffix, checkpoints in (("avg64-128", [64, 128]), ("avg64-128x32", [64, 96, 128]),
                                ("avg96-128x16", [96, 112, 128])):
        plan = subprocess.check_output([*launcher, suffix], text=True)
        lines = [line for line in plan.splitlines() if "tools.loyal.average " in line]
        assert len(lines) == 2
        for line in lines:
            assert line.count("-qad/step-") == len(checkpoints)
            assert all(f"/step-{i:05d}.safetensors" in line for i in checkpoints)
        assert f"--candidate h1024-balanced-expanded-{suffix} " in plan
        assert f"h1024-balanced-expanded-{suffix}.gguf" in plan
    for invalid in ("avg64-128x8", "avg80-128x32", "avg112-120x16", "avg128-128x16", "avg1-128x00"):
        assert subprocess.run([*launcher, invalid], capture_output=True).returncode != 0
    assert not (tmp_path / "avg").exists()


def test_stratified_cli_rejects_incompatible_training_and_evidence(tmp_path, monkeypatch, capsys):
    import pytest
    from tools.loyal import distill, evidence

    inputs = [part for key in ("hf", "gguf", "data", "teacher", "output") for part in ("--" + key, "path")]
    base = ["distill", *inputs, "--stratified-steps", "48"]
    expanded = ["--expanded-training", "--exclude-overlaps", "audit"]
    for other in ([], [*expanded, "--general-only-steps", "16"], [*expanded, "--steps", "32"]):
        monkeypatch.setattr("sys.argv", [*base, *other])
        with pytest.raises(SystemExit) as exc:
            distill.main()
        assert exc.value.code == 2 and "stratified prefix" in capsys.readouterr().err
    command = ["evidence", "--root", str(tmp_path), "--work", str(tmp_path), "--variant", "v",
               "--candidate", "run", "--output", str(tmp_path / "report"), "--stratified-steps", "48",
               "--general-only-steps", "16"]
    monkeypatch.setattr("sys.argv", command)
    with pytest.raises(ValueError, match="simultaneously"):
        evidence.main()


def test_stratified_reproduction_scopes_teacher_training_and_evidence(tmp_path, monkeypatch):
    import subprocess

    launcher = ["bash", "tools/loyal/from_bf16.sh", "plan"]
    monkeypatch.setenv("OUT", str(tmp_path / "new"))
    monkeypatch.setenv("STRATIFIED_STEPS", "999")
    monkeypatch.setenv("TEACHER_SCOPE", "scheduled")
    plan = subprocess.check_output([*launcher, "det-stratified128-q128"], text=True)
    prefix = "h1024-balanced-expanded-det-stratified128"
    assert f"/{prefix}-qad/step-00128.safetensors" in plan and f"/{prefix}-q128.gguf" in plan
    assert "--expanded-training" in plan and "--deterministic" in plan and "loyal-6gb.gguf" not in plan
    lines = [line for line in plan.splitlines() if "--stratified-steps 128" in line]
    assert len(lines) == 4
    for name, line in zip(("teacher", "audit_cache", "distill", "evidence"), lines):
        assert f"tools.loyal.{name} " in line
    assert "--stratified-steps" not in subprocess.check_output([*launcher, "q128"], text=True)
    for bad in ("stratified32-q128", "stratified49-q128", "stratified128-q0", "stratified128-q2049"):
        assert subprocess.run([*launcher, bad], capture_output=True).returncode != 0
    monkeypatch.setenv("STRATIFIED_STEPS", "128")
    monkeypatch.setenv("GENERAL_MIX", "expanded")
    monkeypatch.setenv("GENERAL_ONLY_STEPS", "64")
    cmd = ["bash", "tools/loyal/replay.sh", "--plan", "distill"]
    assert subprocess.run(cmd, capture_output=True).returncode != 0
    assert not (tmp_path / "new").exists()


def test_general_prefix_gets_its_own_training_run_and_preserves_calibration(tmp_path, monkeypatch):
    import subprocess

    launcher = ["bash", "tools/loyal/from_bf16.sh", "plan"]
    monkeypatch.setenv("OUT", str(tmp_path / "new"))
    monkeypatch.setenv("GENERAL_ONLY_STEPS", "999")
    plan = subprocess.check_output([*launcher, "general128-q256"], text=True)
    variant = "h1024-balanced-expanded"
    candidate = f"{variant}-general128-q256"
    assert f"--variant {variant} --candidate {candidate} " in plan
    assert f"/{variant}.gguf" in plan and f"/{variant}-general128-qad/step-00256.safetensors" in plan
    assert f"/{candidate}.gguf" in plan and plan.count("--general-only-steps 128") == 2
    assert "--expanded-training" in plan and "--stop-after 256" in plan and "--steps 2048" in plan
    assert "--general-only-steps" not in subprocess.check_output([*launcher, "q256"], text=True)
    for invalid in ("general0-q128", "general128-q0", "general128-q2049", "general128-q0128"):
        assert subprocess.run([*launcher, invalid], capture_output=True).returncode != 0
    cmd = ["bash", "tools/loyal/replay.sh", "--plan", "distill"]
    monkeypatch.setenv("GENERAL_MIX", "initial")
    monkeypatch.setenv("GENERAL_ONLY_STEPS", "128")
    assert subprocess.run(cmd, capture_output=True).returncode != 0
    assert not (tmp_path / "new").exists()


def test_calibration_mix_plan_reproduces_exact_coefficient_and_resets_outer_options(tmp_path, monkeypatch):
    import subprocess

    launcher = ["bash", "tools/loyal/from_bf16.sh", "plan"]
    monkeypatch.setenv("OUT", str(tmp_path / "blend"))
    monkeypatch.setenv("CALIBRATION_PERCENT", "21")
    variant = "h1024-balanced-expanded"
    for percent in (5, 10, 25):
        tag = f"{variant}-q128-ptq{percent}"
        plan = subprocess.check_output([*launcher, f"q128-ptq{percent}"], text=True)
        lines = [line for line in plan.splitlines() if "tools.loyal.mix_scales " in line]
        assert len(lines) == 2 and "--verify-only" in lines[1]
        assert all(f"--alpha 0.{percent:02d}" in line and f"/{variant}-qad/step-00128.safetensors" in line
                   and f"/scope/{tag}.safetensors" in line for line in lines)
        assert f"/{tag}.gguf" in plan and f"--variant {variant} --candidate {tag}" in plan
        assert "--stop-after 128" in plan and "--steps 2048" in plan
    assert "mix_scales" not in subprocess.check_output([*launcher, "q128"], text=True)
    for bad in ("q128-ptq0", "q128-ptq09", "q128-ptq100", "q0-ptq10", "q2222-ptq10"):
        assert subprocess.run([*launcher, bad], capture_output=True).returncode
    monkeypatch.setenv("AVERAGE_FROM", "64")
    assert subprocess.run(["bash", "tools/loyal/replay.sh", "--plan", "freeze"], capture_output=True).returncode
    assert not (tmp_path / "blend").exists()


def test_calibration_mix_plan_separates_mlp_and_attention_and_clears_environment(monkeypatch, tmp_path):
    import subprocess

    launcher = ["bash", "tools/loyal/from_bf16.sh", "plan"]
    monkeypatch.setenv("OUT", str(tmp_path / "out"))
    monkeypatch.setenv("CALIBRATION_SCOPE", "attention")
    original = subprocess.check_output([*launcher, "q128-ptq10"], text=True)
    assert "--scope" not in original and "-q128-ptq10.gguf" in original
    for mode, scope in (("", "mlp"), ("det-", "attention")):
        profile = f"{mode}q128-ptq10-{scope}"
        plan = subprocess.check_output([*launcher, profile], text=True)
        lines = [line for line in plan.splitlines() if "tools.loyal.mix_scales " in line]
        assert len(lines) == 2 and "--verify-only" in lines[1]
        assert all(f"--scope {scope}" in line and "--alpha 0.10" in line for line in lines)
        tag = f"h1024-balanced-expanded-{profile}"
        assert f"/{tag}.gguf" in plan and f"--candidate {tag}" in plan
        assert f"/scope/{tag}.safetensors" in plan
    for profile in ("q128-ptq10-proj", "q128-ptq10-mlp-attention", "q128-ptq0-mlp"):
        assert subprocess.run([*launcher, profile], capture_output=True).returncode
    cmd = ["bash", "tools/loyal/replay.sh", "--plan", "freeze"]
    monkeypatch.setenv("CALIBRATION_PERCENT", "0")
    assert subprocess.run(cmd, capture_output=True).returncode
    monkeypatch.setenv("CALIBRATION_PERCENT", "10")
    monkeypatch.setenv("CALIBRATION_SCOPE", "invalid")
    assert subprocess.run(cmd, capture_output=True).returncode
    assert not (tmp_path / "out").exists()


def test_freeze_plan_uses_cuda_rounding_by_default_and_allows_explicit_cpu(monkeypatch):
    import subprocess

    monkeypatch.delenv("SCALE_DEVICE", raising=False)
    cmd = ["bash", "tools/loyal/replay.sh", "--plan", "freeze"]
    assert subprocess.check_output(cmd, text=True).count("--scale-device cuda") == 2
    monkeypatch.setenv("SCALE_DEVICE", "cpu")
    assert subprocess.check_output(cmd, text=True).count("--scale-device cpu") == 2
    monkeypatch.setenv("SCALE_DEVICE", "typo")
    assert subprocess.run(cmd, capture_output=True).returncode == 2


def test_density_control_uses_disjoint_training_files_and_exact_recipe_support(monkeypatch, tmp_path):
    import subprocess
    import sys

    monkeypatch.setenv("RUN", str(tmp_path / "float"))
    monkeypatch.setenv("WORK", str(tmp_path / "work"))
    monkeypatch.setenv("TQ_ACTIVE", "139")
    cmd = [sys.executable, "-m", "tools.loyal.reproduce", "plan", "--stages",
           "fit", "distill", "freeze", "verify-model", "recipe", "accept"]
    plan = subprocess.check_output(cmd, text=True)
    assert "h512-balanced-k139-qad/step-00512.safetensors" in plan
    assert "h512-balanced-k139-q512.gguf" in plan and "h512-balanced-q512.gguf" not in plan
    assert plan.count("--active 139") == 3
    assert plan.count("T139-Q") == 2
    assert "h512-balanced-k139-q512.recipe.zip" in plan
    check = subprocess.check_output([sys.executable, "-m", "tools.loyal.reproduce", "verify",
                                     "--model", "variant.gguf", "--dry-run"], text=True)
    assert "--active 139" in check
    for value in ("0", "-3", "257", "139.5"):
        monkeypatch.setenv("TQ_ACTIVE", value)
        assert subprocess.run(cmd, capture_output=True).returncode != 0
    assert not list(tmp_path.iterdir())


def test_standalone_agent_data_uses_only_locked_sources_and_its_own_teacher(monkeypatch, tmp_path):
    import subprocess
    import sys

    run, work = tmp_path / "inputs", tmp_path / "models"
    monkeypatch.setenv("RUN", str(run))
    monkeypatch.setenv("WORK", str(work))
    plan = subprocess.check_output(
        [sys.executable, "-m", "tools.loyal.reproduce", "plan", "--stages",
         "tool-inputs", "tool-audit", "tool-teacher", "audit-tool-teacher"], text=True)
    assert "--groups more specialize" in plan
    assert "continuation/blocks.json" in plan and "continuation/train.npy" not in plan
    assert "tools.loyal.focus_data" in plan and "--general-training" in plan
    assert plan.count("--locate-blocks") == 3
    assert f"--train {run}/data/train.npy {work}/specialization/focus/train.npy" in plan
    assert f"--output {work}/specialization/teacher-focus --batch 1" in plan
    assert "--focus-only" in plan and ".gguf" not in plan
    assert not list(tmp_path.iterdir())


def test_tool_recovery_keeps_the_parent_snapshot_and_training_data_separate(monkeypatch, tmp_path):
    import subprocess
    import sys

    work = tmp_path / "work"
    for key, value in dict(WORK=work, RUN=tmp_path / "cache", SNAPSHOT=256, TQ_ACTIVE=139,
                           TOOL_STEPS=128, TOOL_SNAPSHOT=64).items():
        monkeypatch.setenv(key, str(value))
    cmd = [sys.executable, "-m", "tools.loyal.reproduce", "plan", "--stages"]
    plan = subprocess.check_output(cmd + ["independent"], text=True)
    assert plan.count("tools.loyal.distill") == 2 and plan.count("--exclude-overlaps") == 2
    assert plan.index("[distill]") < plan.index("[tool-audit]") < plan.index("[tool-distill]")
    assert plan.index("[audit-tool-teacher]") < plan.index("[tool-distill]") < plan.index("[freeze]")
    variant = "h512-balanced-k139"
    parent = f"{variant}-q256"
    run = f"{parent}-tools128"
    tag = f"{run}-s64"
    assert f"--init {work}/{variant}-qad/step-00256.safetensors" in plan
    assert f"--gguf {work}/{variant}.gguf" in plan and f"--output {work}/{run} " in plan
    assert f"--teacher {work}/specialization/teacher-focus" in plan and "--focused" in plan
    assert f"--exclude-overlaps {work}/specialization/focus/overlap-full.json" in plan
    assert "--steps 128" in plan and "--stop-after 64" in plan
    assert f"--scales {work}/{run}/step-00064.safetensors" in plan
    assert f"--output {work}/{tag}.gguf" in plan and f"--candidate {tag}" in plan
    assert f"--tool-run {run} --parent-step 256" in plan and f"{tag}-focus-dev.json" in plan
    assert "loyal-6gb.gguf" not in plan and not work.exists()
    for value in ("0", "-1", "129", "abc"):
        monkeypatch.setenv("TOOL_SNAPSHOT", value)
        assert subprocess.run(cmd + ["tool-distill"], capture_output=True).returncode != 0
    monkeypatch.delenv("TOOL_STEPS")
    monkeypatch.delenv("TOOL_SNAPSHOT")
    assert subprocess.run(cmd + ["tool-distill"], capture_output=True).returncode != 0


def test_expanded_general_training_keeps_the_calibration_prefix_and_each_example_once(tmp_path):
    from collections import Counter
    import hashlib
    import json

    import numpy as np
    import pytest

    from tools.loyal.expand import pool_training

    first, extra = tmp_path / "data", tmp_path / "extension"
    original = np.arange(192 * 4, dtype=np.int32).reshape(-1, 4)
    for path, tokens, label in [(first, original[:144], "a"), (extra, original[144:], "b")]:
        path.mkdir()
        np.save(path / "train.npy", tokens)
        np.save(path / "origins.npy", np.array([label] * len(tokens)))
        meta = {"train_sequences": {label: len(tokens)}, "train_tokens_sha256": hashlib.sha256(tokens).hexdigest()}
        if path == first:
            meta.update(calibration_128={"a": 128}, records_consumed={"chat": {"train": 1}})
        else:
            meta.update(previous_sha256=hashlib.sha256(original[:144]).hexdigest(), records_consumed={"chat": 7})
        (path / "blocks.json").write_text(json.dumps(meta))
        for split in ("dev", "test"):
            np.savez(path / (split + ".npz"), held=np.array([1, 2]))
    pool_training(first, extra)
    new = np.load(first / "train.npy")
    origins = np.load(first / "origins.npy")
    meta = json.loads((first / "blocks.json").read_text())
    assert np.array_equal(new[:128], original[:128]) and not np.array_equal(new[128:], original[128:])
    assert np.array_equal(new[np.argsort(new[:, 0])], original)
    assert origins.tolist() == ["a" if x < 576 else "b" for x in new[:, 0]]
    assert meta["train_sequences"] == Counter({"a": 144, "b": 48})
    assert meta["train_tokens_sha256"] == hashlib.sha256(new).hexdigest()
    assert meta["calibration_128"] == {"a": 128}
    from tools.loyal.format_data import unused_offset
    assert unused_offset(first, "chat") == 128
    from tools.loyal.expand import verify_pool
    bound = verify_pool(first, new)
    assert bound["expanded_data_sha256"] == hashlib.sha256((first / "blocks.json").read_bytes()).hexdigest()
    shuffled = new.copy()
    shuffled[[130, 131]] = shuffled[[131, 130]]
    with pytest.raises(ValueError, match="pool"):
        verify_pool(first, shuffled)
    meta["expansion"]["extension"]["train_tokens_sha256"] = "e" * 64
    (first / "blocks.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="partition"):
        verify_pool(first, new)
    with pytest.raises(ValueError, match="already"):
        pool_training(first, extra)


def test_trial_inventory_keeps_upper_misses_and_partial_controls_separate():
    import pytest

    from tools.loyal.trials import inventory

    sha = "a" * 64
    agent = dict(candidate="trial", model_sha256=sha, task="agent",
                 comparison=dict(n=200, candidate_passed=81, reference_passed=70, delta=.055))
    when = dict(candidate="trial", model_sha256=sha, task="when", comparison=dict(
        n=3652, candidate_passed=2304, reference_passed=2117,
        filtered=dict(n=3640, candidate_passed=2292, reference_passed=2110, delta=.05)))
    row, = inventory([agent, when], {})
    assert row["status"] == "partial" and row["missing"] == ["ifeval", "bfcl", "gsm8k"]
    assert row["tasks"]["agent"]["band"] == "above"
    assert row["tasks"]["when"]["band"] == "within" and row["tasks"]["when"]["n"] == 3640
    with pytest.raises(ValueError, match="hash"):
        inventory([agent, dict(when, model_sha256="b"*64)], {})
    with pytest.raises(ValueError, match="conflict"):
        inventory([agent, dict(agent, comparison=dict(agent["comparison"], candidate_passed=80, delta=.05))], {})


def test_inventory_reports_signed_question_gaps_using_only_complete_graded_questions():
    from tools.loyal.trials import inventory

    records = []
    for task, n, ref, score in [("ifeval", 541, 395, 358), ("bfcl", 840, 704, 662),
                                ("agent", 200, 70, 90), ("gsm8k", 1319, 1177, 1243),
                                ("when", 3640, 2110, 2472)]:
        item = dict(n=n, reference_passed=ref, candidate_passed=score, delta=(score-ref)/n)
        records.append(dict(candidate="m", model_sha256="c"*64, task=task,
                            comparison=dict(filtered=item, n=3652) if task == "when" else item))
    row, = inventory(records, {})
    assert {k: v["gap_questions"] for k, v in row["tasks"].items()} == {
        "ifeval": -10, "bfcl": 0, "agent": 10, "gsm8k": 1, "when": 180}
    assert row["within"] == 1 and row["status"] == "controls"


def test_inventory_requires_a_matching_complete_gate_with_the_original_two_sided_tolerance():
    import pytest

    from tools.loyal.trials import inventory

    sha = "b" * 64
    tasks = []
    records = []
    for name, n, correct in [("ifeval", 541, 395), ("bfcl", 840, 704), ("agent", 200, 70),
                             ("gsm8k", 1319, 1177), ("when", 3640, 2110)]:
        item = dict(n=n, reference_passed=correct, candidate_passed=correct, delta=0, ci95=[-.01, .01])
        tasks.append(dict(task=name, n=n, reference_passed=correct, candidate_passed=correct, passed=True,
                          candidate_minus_reference=0, ci95=[-.01, .01]))
        records.append(dict(candidate="candidate", task=name, model_sha256=sha,
                            comparison={"filtered": item} if name == "when" else item))
    gate = dict(model_sha256=sha, candidate="candidate", reference="loyal", tasks=tasks, passed=True,
                criteria=dict(max_absolute_score_gap=.05, require_ci_overlap=False))
    assert inventory(records, {})[0]["status"] == "controls"
    assert inventory(records, {"candidate": gate})[0]["status"] == "passed"
    for changed in (dict(gate, model_sha256="c" * 64), dict(gate, tasks=tasks[:-1]),
                    dict(gate, criteria=dict(gate["criteria"], max_absolute_score_gap=.06)),
                    dict(gate, passed=False)):
        with pytest.raises(ValueError, match="gate"):
            inventory(records, {"candidate": changed})


def test_cpu_vocabulary_is_optional_for_the_two_float_cache_stages(tmp_path, monkeypatch):
    import subprocess
    import sys

    for key, value in dict(RUN=tmp_path / "cache", WORK=tmp_path, TOOL_STEPS=128).items():
        monkeypatch.setenv(key, str(value))
    command = [sys.executable, "-m", "tools.loyal.reproduce", "plan", "--stages", "independent"]
    monkeypatch.delenv("TEACHER_CPU_VOCAB", raising=False)
    normal = subprocess.check_output(command, text=True)
    monkeypatch.setenv("TEACHER_CPU_VOCAB", "1")
    reduced = subprocess.check_output(command, text=True)
    assert normal.count("--cpu-vocabulary") == 0
    assert reduced.count("--cpu-vocabulary") == 2
    assert all("tools.loyal.teacher " in line for line in reduced.splitlines() if "--cpu-vocabulary" in line)
    assert not list(tmp_path.iterdir())


def test_focus_reuse_only_applies_to_specialization_and_fresh_replay_ignores_it(tmp_path, monkeypatch):
    import subprocess
    import sys

    for key, value in dict(RUN=tmp_path / "cache", WORK=tmp_path, TOOL_STEPS=128,
                           FOCUS_TEACHER_SOURCE=tmp_path / "audited").items():
        monkeypatch.setenv(key, str(value))
    command = [sys.executable, "-m", "tools.loyal.reproduce", "plan", "--stages", "independent"]
    plan = subprocess.check_output(command, text=True)
    assert plan.count("--reuse-focus") == 1
    assert f"--reuse-focus {tmp_path / 'audited'}" in plan.split("[tool-teacher]")[1].split("[audit-tool-teacher]")[0]
    fresh = subprocess.check_output(["bash", "tools/loyal/from_bf16.sh", "plan", "routing128"], text=True)
    assert "--reuse-focus" not in fresh
    assert not list(tmp_path.iterdir())


def test_expanded_plan_rechecks_prompts_before_generating_the_float_teacher(tmp_path, monkeypatch):
    import subprocess
    import sys

    for name, value in dict(WORK=tmp_path, RUN=tmp_path / "cache", GENERAL_MIX="expanded",
                            STEPS=2048, SNAPSHOT=1024, BLOCK=1024).items():
        monkeypatch.setenv(name, str(value))
    cmd = [sys.executable, "-m", "tools.loyal.reproduce", "plan", "--stages", "independent"]
    plan = subprocess.check_output(cmd, text=True)
    assert "tools.loyal.expand " in plan and "--pool" in plan
    assert plan.index("--pool") < plan.index("[overlaps]") < plan.index("[teacher-a]")
    assert "h1024-balanced-expanded-q1024" in plan and "--steps 2048" in plan
    assert "tools.loyal.overlap " in plan and "--exclude-overlaps" in plan and "--expanded-training" in plan
    assert not list(tmp_path.iterdir())
    monkeypatch.setenv("GENERAL_MIX", "unknown")
    assert subprocess.run(cmd, capture_output=True).returncode != 0


def test_format_practice_is_rebuilt_then_audited_before_teacher_inference(tmp_path, monkeypatch):
    import subprocess
    import sys

    from tools.loyal.evidence import tool_run_name

    for key, value in dict(WORK=tmp_path, RUN=tmp_path / "cache", SNAPSHOT=4, TOOL_STEPS=128,
                           TOOL_MIX="format", TOOL_LOSS="responses").items():
        monkeypatch.setenv(key, str(value))
    plan = subprocess.check_output([sys.executable, "-m", "tools.loyal.reproduce", "plan", "--stages",
                                    "independent"], text=True)
    assert f"--format-practice {tmp_path}/cache/data" in plan
    assert plan.index("--format-practice") < plan.index("[tool-audit]") < plan.index("[tool-teacher]")
    assert "--instruction-batches" not in plan and "--response-loss" in plan
    name = tool_run_name("h512-balanced", 4, dict(steps=128, format_practice=True, response_loss=True))
    assert name == "h512-balanced-q4-tools128-format-responses"
    assert f"--tool-run {name} --parent-step 4" in plan and f"--candidate {name}-s128" in plan
    monkeypatch.setenv("TOOL_LOSS", "ce")
    replay = subprocess.check_output([sys.executable, "-m", "tools.loyal.reproduce", "plan", "--stages",
                                      "independent"], text=True)
    ce = tool_run_name("h512-balanced", 4, dict(steps=128, format_practice=True, assistant_ce=True))
    assert ce == "h512-balanced-q4-tools128-format-ce"
    assert f"--tool-run {ce} --parent-step 4" in replay and f"--candidate {ce}-s128" in replay
    assert "--response-loss" not in replay and replay.count("--assistant-ce") == 1
    assert replay.split("[tool-distill]")[0] == plan.split("[tool-distill]")[0]
    assert not list(tmp_path.iterdir())


def test_language_curriculum_uses_only_the_pinned_training_split_and_a_separate_model_tag(tmp_path, monkeypatch):
    import json
    import subprocess
    import sys
    from tools.loyal.evidence import tool_run_name
    from tools.loyal.fetch import MANIFEST

    for key, value in dict(WORK=tmp_path, RUN=tmp_path / "cache", SNAPSHOT=4, TOOL_STEPS=128,
                           TOOL_MIX="languages", TOOL_LOSS="responses").items():
        monkeypatch.setenv(key, str(value))
    cmd = [sys.executable, "-m", "tools.loyal.reproduce", "plan", "--stages", "independent"]
    plan = subprocess.check_output(cmd, text=True)
    files = {k: v for k, v in json.loads(MANIFEST.read_text()).items() if v["group"] == "languages"}
    entry, = files.values()
    assert entry["url"].endswith("/data/train-00000-of-00001.parquet")
    assert entry["sha256"] == "51baa85043b569ba117f41516b32d1b0e4e2647fb203a08933f98a556fb1fb06"
    assert plan.index("--groups languages") < plan.index("--language-practice") < plan.index("[tool-audit]")
    assert "--format-practice" in plan and "--language-curriculum" in plan
    run = tool_run_name("h512-balanced", 4, dict(steps=128, format_practice=True, language_practice=True,
                                                response_loss=True))
    assert run == "h512-balanced-q4-tools128-languages-responses"
    assert f"--tool-run {run} --parent-step 4" in plan and f"--candidate {run}-s128" in plan
    monkeypatch.setenv("TOOL_MIX", "format")
    assert "--groups languages" not in subprocess.check_output(cmd, text=True)
    assert not list(tmp_path.iterdir())


def test_composed_curriculum_has_a_separate_name_and_keeps_language_training(tmp_path, monkeypatch):
    import subprocess
    import sys
    from tools.loyal.evidence import tool_run_name

    for key, value in dict(WORK=tmp_path, RUN=tmp_path / "cache", SNAPSHOT=4, TOOL_STEPS=128,
                           TOOL_MIX="composed", TOOL_LOSS="responses").items():
        monkeypatch.setenv(key, str(value))
    cmd = [sys.executable, "-m", "tools.loyal.reproduce", "plan", "--stages", "independent"]
    plan = subprocess.check_output(cmd, text=True)
    assert plan.index("--language-practice") < plan.index("--composed-practice") < plan.index("[tool-audit]")
    assert "--format-practice" in plan and plan.count("--composed-curriculum") == 1
    run = tool_run_name("h512-balanced", 4, dict(steps=128, format_practice=True, language_practice=True,
                                                composed_practice=True, response_loss=True))
    assert run == "h512-balanced-q4-tools128-composed-responses"
    assert f"--tool-run {run} --parent-step 4" in plan and f"--candidate {run}-s128" in plan
    monkeypatch.setenv("TOOL_MIX", "languages")
    assert "--composed" not in subprocess.check_output(cmd, text=True)
    assert not list(tmp_path.iterdir())


def test_independent_training_on_one_gpu_keeps_the_two_original_global_batch_sizes(tmp_path, monkeypatch):
    import subprocess
    import sys

    for key, value in dict(WORK=tmp_path, RUN=tmp_path / "cache", SNAPSHOT=256, TOOL_STEPS=128,
                           CUDA_VISIBLE_DEVICES="3", TOOL_MIX="typed", TOOL_LOSS="responses").items():
        monkeypatch.setenv(key, str(value))
    cmd = [sys.executable, "-m", "tools.loyal.reproduce", "plan", "--stages", "independent"]
    one = subprocess.check_output(cmd, text=True)
    launches = [line for line in one.splitlines() if "--nproc_per_node" in line]
    assert len(launches) == 4 and all("--nproc_per_node=1" in line for line in launches)
    train = [line for line in launches if "tools.loyal.distill" in line]
    assert len(train) == 2 and all("--accum 2" in line for line in train)
    assert "--batch 2" in train[0] and "--batch 1" in train[1]
    assert all("--accum" not in line for line in launches if "tools.loyal.teacher" in line)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,2")
    two = subprocess.check_output(cmd, text=True)
    assert one.replace("--nproc_per_node=1", "--nproc_per_node=2").replace("--accum 2 ", "") == two
    assert not list(tmp_path.iterdir())


def test_frequent_snapshots_do_not_change_evaluation_cadence_or_run_identity(tmp_path, monkeypatch):
    import subprocess
    import sys

    for key, value in dict(WORK=tmp_path, RUN=tmp_path / "cache", SNAPSHOT=256, TOOL_STEPS=128,
                           TOOL_MIX="languages", TOOL_LOSS="responses").items():
        monkeypatch.setenv(key, str(value))
    cmd = [sys.executable, "-m", "tools.loyal.reproduce", "plan", "--stages", "independent"]
    normal = subprocess.check_output(cmd, text=True)
    monkeypatch.setenv("SAVE_INTERVAL", "8")
    frequent = subprocess.check_output(cmd, text=True)
    assert "--save-every 8 --eval-every 64" in frequent and "--save-every 8 --eval-every 32" in frequent
    assert normal.replace("--save-every 64", "--save-every 8").replace("--save-every 32", "--save-every 8") == frequent
    for bad in ("0", "-1", "0.1"):
        monkeypatch.setenv("SAVE_INTERVAL", bad)
        assert subprocess.run(cmd, capture_output=True).returncode != 0
    assert not list(tmp_path.iterdir())


def test_general_validation_interval_preserves_specialization_cadence(tmp_path):
    import os
    import subprocess

    env = dict(os.environ, OUT=str(tmp_path / "run"), GENERAL_EVAL_INTERVAL="64")
    cmd = ["bash", "tools/loyal/from_bf16.sh", "plan", "typed32"]
    regular = subprocess.check_output(cmd, env=env, text=True)
    more = subprocess.check_output(cmd, env=dict(env, GENERAL_EVAL_INTERVAL="16"), text=True)
    assert "--eval-every 16" in more and "--eval-every 32" in more
    assert regular.replace("--eval-every 64", "--eval-every 16") == more
    for value in ("0", "-1", "1.5"):
        assert subprocess.run(cmd, env=dict(env, GENERAL_EVAL_INTERVAL=value), capture_output=True).returncode != 0
    assert not list(tmp_path.iterdir())


def test_availability_curriculum_carries_a_distinct_tag_through_audit_training_and_inference(tmp_path, monkeypatch):
    import subprocess
    import pytest
    from tools.loyal.evidence import tool_run_name

    monkeypatch.setenv("OUT", str(tmp_path / "new"))
    plan = subprocess.check_output(["bash", "tools/loyal/from_bf16.sh", "plan", "availability128"], text=True)
    assert plan.index("--typed-tools") < plan.index("--availability-practice") < plan.index("[tool-audit]")
    assert plan.count("--availability-curriculum") == 1 and "--routing-" not in plan
    config = dict(steps=128, availability_practice=True, typed_tools=True, response_loss=True, literal_loss=True)
    run = tool_run_name("h1024-balanced-expanded", 256, config)
    assert run == "h1024-balanced-expanded-q256-tools128-availability-literals-responses"
    assert f"--tool-run {run} --parent-step 256" in plan and f"--candidate {run}-s128" in plan
    for bad in (dict(config, typed_tools=False), dict(config, routing_practice=True)):
        with pytest.raises(ValueError):
            tool_run_name("h1024-balanced-expanded", 256, bad)
    assert not list(tmp_path.iterdir())


def test_routing_curriculum_preserves_typed_examples_and_requires_its_own_source_audit(tmp_path, monkeypatch):
    import subprocess
    import sys
    from tools.loyal.evidence import tool_run_name

    for key, value in dict(WORK=tmp_path, RUN=tmp_path / "cache", SNAPSHOT=256, TOOL_STEPS=128,
                           GENERAL_MIX="expanded", BLOCK=1024, STEPS=2048,
                           TOOL_MIX="routing", TOOL_LITERALS="1", TOOL_LOSS="responses").items():
        monkeypatch.setenv(key, str(value))
    cmd = [sys.executable, "-m", "tools.loyal.reproduce", "plan", "--stages", "independent"]
    plan = subprocess.check_output(cmd, text=True)
    assert plan.index("--typed-tools") < plan.index("--routing-practice") < plan.index("[tool-audit]")
    assert plan.count("--routing-curriculum") == plan.count("--literal-loss") == 1
    assert "--typed-curriculum" not in plan
    run = tool_run_name("h1024-balanced-expanded", 256,
                        dict(steps=128, typed_tools=True, routing_practice=True, literal_loss=True,
                             response_loss=True))
    assert run == "h1024-balanced-expanded-q256-tools128-routing-literals-responses"
    assert f"--tool-run {run} --parent-step 256" in plan and f"--candidate {run}-s128" in plan
    assert not list(tmp_path.iterdir())


def test_typed_curriculum_rebuilds_only_training_trajectories_and_has_its_own_tag(tmp_path, monkeypatch):
    import subprocess
    import sys
    from tools.loyal.evidence import tool_run_name

    for key, value in dict(WORK=tmp_path, RUN=tmp_path / "cache", SNAPSHOT=256, TOOL_STEPS=128,
                           TOOL_MIX="typed", TOOL_LITERALS="1", TOOL_LOSS="responses").items():
        monkeypatch.setenv(key, str(value))
    cmd = [sys.executable, "-m", "tools.loyal.reproduce", "plan", "--stages", "independent"]
    plan = subprocess.check_output(cmd, text=True)
    assert plan.index("--composed-practice") < plan.index("--typed-tools") < plan.index("[tool-audit]")
    assert plan.count("--typed-curriculum") == plan.count("--literal-loss") == 1
    assert "--composed-curriculum" not in plan and "--language-curriculum" not in plan
    run = tool_run_name("h512-balanced", 256, dict(steps=128, format_practice=True, language_practice=True,
                                                  composed_practice=True, typed_tools=True, literal_loss=True,
                                                  response_loss=True))
    assert run == "h512-balanced-q256-tools128-typed-literals-responses"
    assert f"--tool-run {run} --parent-step 256" in plan and f"--candidate {run}-s128" in plan
    monkeypatch.setenv("TOOL_MIX", "composed")
    assert "--typed" not in subprocess.check_output(cmd, text=True)
    assert not list(tmp_path.iterdir())


def test_short_typed_recovery_preserves_the_general_checkpoint_and_overlap_checks(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.setenv("OUT", str(tmp_path / "fresh"))
    monkeypatch.setenv("TEACHER_SCOPE", "scheduled")
    launcher = ["bash", "tools/loyal/from_bf16.sh", "plan"]
    for prefix, step, stop, selector in (
            ("", 128, 8, None),
            ("general128-", 128, 16, "--general-only-steps 128"),
            ("det-stratified128-", 128, 8, "--stratified-steps 128"),
            ("det-", 144, 32, None)):
        plan = subprocess.check_output([*launcher, f"{prefix}q{step}-typed{stop}"], text=True)
        general, second = [line for line in plan.splitlines() if "tools.loyal.distill " in line]
        name = f"h1024-balanced-expanded{('-' + prefix.rstrip('-')) if prefix else ''}"
        tag = f"{name}-q{step}-tools128-typed-literals-responses-s{stop}"
        assert f"--stop-after {step} " in general and "--literal-loss" not in general
        assert f"/{name}-qad/step-{step:05d}.safetensors" in second
        assert f"--stop-after {stop} " in second and "--steps 128 " in second
        assert all(flag in second for flag in ("--literal-loss", "--response-loss", "--typed-curriculum",
                                              "--save-every 8 ", "--exclude-overlaps"))
        assert "--writing-batches" not in second and "--typed-tools" in plan
        if selector:
            assert selector in general and selector not in second
            assert all(selector in line for line in plan.splitlines() if "--through-step " in line)
        assert f"--parent-step {step} " in plan and f"--candidate {tag} " in plan and f"/{tag}.gguf" in plan
        assert 'CUDA_VISIBLE_DEVICES=2,3' in plan and "loyal-6gb.gguf" not in plan
    for stop in (32, 64, 96, 128):
        old = subprocess.check_output([*launcher, f"typed{stop}"], text=True)
        assert old == subprocess.check_output([*launcher, f"q256-typed{stop}"], text=True)
    for invalid in ("q0-typed8", "q128-typed0", "q128-typed9", "q128-typed129", "q128-ptq10-typed8",
                    "det-typed32-typed8", "q128-writing32-typed8", "avg64-128-typed8"):
        assert subprocess.run([*launcher, invalid], capture_output=True).returncode != 0
    assert not (tmp_path / "fresh").exists()


def test_typed_warmup_keeps_parent_and_pairs_loss_modes_before_and_after_action_batches(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.setenv("OUT", str(tmp_path / "fresh"))
    monkeypatch.setenv("TOOL_LOSS", "ce")
    cmd = ["bash", "tools/loyal/from_bf16.sh", "plan"]
    for stop in (4, 6, 8):
        def stages(suffix):
            plan = subprocess.check_output([*cmd, f"q128-typed{stop}{suffix}"], text=True)
            general, tool = [line for line in plan.splitlines() if "tools.loyal.distill " in line]
            tag = "h1024-balanced-expanded-q128-tools128-typed-literals"
            if not suffix:
                tag += "-responses"
            assert f"--candidate {tag}-s{stop} " in plan and f"--tool-run {tag} " in plan
            assert "--assistant-ce" not in tool and ("--response-loss" in tool) == (not suffix)
            assert f"--stop-after {stop} " in tool and "--steps 128 " in tool and "--warmup 16 " in tool
            assert "--literal-loss" in tool and "--typed-curriculum" in tool and "--exclude-overlaps" in tool
            assert "--stop-after 128 " in general and "CUDA_VISIBLE_DEVICES=2,3" in plan
            return general, tool.split("--output ")[0]

        assert stages("-mixed") == stages("")
    for invalid in ("q128-typed6-ce", "q128-typed6-mixed-mixed", "q128-typed0-mixed", "q128-mixed",
                    "q128-typed6-mixed-all", "q128-typed6-mixed-typed8", "q128-ptq10-typed6-mixed"):
        assert subprocess.run([*cmd, invalid], capture_output=True).returncode != 0
    assert not (tmp_path / "fresh").exists()


def test_typed_profile_updates_only_requested_tool_projections(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.setenv("OUT", str(tmp_path / "new"))
    monkeypatch.setenv("TOOL_TARGET", "mlp")
    launcher = ["bash", "tools/loyal/from_bf16.sh", "plan"]
    plain = subprocess.check_output([*launcher, "q128-typed8"], text=True)
    assert "--tool-target" not in plain and "tools.loyal.scale_scope" not in plain
    for prefix, step, scope in (("", 8, "attention"), ("det-general128-", 16, "mlp")):
        plan = subprocess.check_output([*launcher, f"{prefix}q128-typed{step}-{scope}"], text=True)
        general, tool = [line for line in plan.splitlines() if "tools.loyal.distill " in line]
        parent = f"h1024-balanced-expanded{('-' + prefix.rstrip('-')) if prefix else ''}"
        run = f"{parent}-q128-tools128-typed-literals-responses-{scope}"
        assert "--tool-target" not in general and "--stop-after 128 " in general
        assert f"/{parent}-qad/step-00128.safetensors" in tool
        assert f"--tool-target {scope}" in tool and f"--stop-after {step} " in tool
        assert all(x in tool for x in ("--exclude-overlaps", "--literal-loss", "--response-loss",
                                       "--typed-curriculum", "--steps 128 "))
        assert plan.index("tools.loyal.scale_scope") < plan.index("tools.loyal.freeze ")
        assert f"--scope {scope}" in plan and f"/{run}-s{step}-scope.json" in plan
        assert f"--tool-run {run} --parent-step 128" in plan and f"--candidate {run}-s{step} " in plan
        assert "CUDA_VISIBLE_DEVICES=2,3" in plan and "loyal-6gb.gguf" not in plan
    for invalid in ("q128-mlp", "q128-typed8-all", "q128-typed8-mlp-attention", "q128-typed8-ffn",
                    "q128-ptq10-typed8-mlp", "q128-typed8-mlp-typed8", "q128-typed9-attention"):
        assert subprocess.run([*launcher, invalid], capture_output=True).returncode != 0
    assert not (tmp_path / "new").exists()


def test_writing_profile_reuses_typed_corpus_and_restricts_only_the_second_schedule(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.setenv("OUT", str(tmp_path / "fresh"))
    launcher = ["bash", "tools/loyal/from_bf16.sh", "plan"]
    for prefix, stop in (("", 8), ("det-", 16), ("", 32), ("det-", 64)):
        plan = subprocess.check_output([*launcher, f"{prefix}q128-writing{stop}"], text=True)
        lines = [line for line in plan.splitlines() if "tools.loyal.distill " in line]
        assert len(lines) == 2 and "--writing-batches" not in lines[0] and "--stop-after 128 " in lines[0]
        assert "--typed-tools" in plan and "--typed-curriculum" in lines[1] and "--writing-batches" in lines[1]
        assert "--steps 64 " in lines[1] and f"--stop-after {stop} " in lines[1]
        assert "--warmup 16 " in lines[1] and "--save-every 8 " in lines[1]
        assert "--response-loss" in lines[1] and "--literal-loss" not in lines[1]
        tag = f"h1024-balanced-expanded-{prefix}q128-tools64-writing-responses-s{stop}"
        assert f"/{tag}.gguf" in plan and f"--candidate {tag} " in plan
    for invalid in ("q0-writing32", "q128-writing65", "q128-writing", "q2049-writing32",
                    "q128-writing0", "q128-writing9", "q128-writing016"):
        assert subprocess.run([*launcher, invalid], capture_output=True).returncode != 0
    assert not (tmp_path / "fresh").exists()


def test_instruction_batches_change_only_the_tool_stage_and_preserve_model_identity(tmp_path, monkeypatch):
    import subprocess
    import sys

    work = tmp_path / "work"
    for key, value in dict(WORK=work, RUN=tmp_path / "cache", SNAPSHOT=64, TOOL_STEPS=128,
                           TOOL_MIX="instructions").items():
        monkeypatch.setenv(key, str(value))
    cmd = [sys.executable, "-m", "tools.loyal.reproduce", "plan", "--stages",
           "distill", "tool-distill", "freeze", "evidence", "accept"]
    plan = subprocess.check_output(cmd, text=True)
    assert plan.count("--instruction-batches") == 1
    assert plan.index("[tool-distill]") < plan.index("--instruction-batches") < plan.index("[freeze]")
    assert "--init " + str(work / "h512-balanced-qad/step-00064.safetensors") in plan
    name = "h512-balanced-q64-tools128-instructions"
    assert f"--tool-run {name} --parent-step 64" in plan and f"--candidate {name}-s128" in plan
    assert f"--scales {work}/{name}/step-00128.safetensors" in plan
    assert not list(tmp_path.iterdir())
    monkeypatch.setenv("TOOL_MIX", "random")
    assert subprocess.run(cmd, capture_output=True).returncode != 0


def test_focused_scale_selection_is_optional_and_audited_before_export(tmp_path, monkeypatch):
    import subprocess
    import sys
    from tools.loyal.evidence import tool_run_name

    for key, value in dict(WORK=tmp_path, RUN=tmp_path / "cache", SNAPSHOT=256, TOOL_STEPS=128,
                           TOOL_MIX="languages", TOOL_LOSS="responses").items():
        monkeypatch.setenv(key, str(value))
    cmd = [sys.executable, "-m", "tools.loyal.reproduce", "plan", "--stages", "independent"]
    for scope in ("attention", "mlp", "all"):
        monkeypatch.setenv("TOOL_TARGET", scope)
        plan = subprocess.check_output(cmd, text=True)
        if scope == "all":
            assert "--tool-target" not in plan and "tools.loyal.scale_scope" not in plan
            continue
        assert plan.count("--tool-target") == 1 and f"--tool-target {scope}" in plan
        assert plan.index("[tool-distill]") < plan.index("--tool-target") < plan.index("[freeze]")
        assert plan.index("tools.loyal.scale_scope") < plan.index("tools.loyal.freeze ")
        assert f"--scope {scope}" in plan
        run = tool_run_name("h512-balanced", 256, dict(steps=128, format_practice=True, language_practice=True,
                                                      response_loss=True, tool_target=scope))
        assert run == f"h512-balanced-q256-tools128-languages-responses-{scope}"
        assert f"--tool-run {run} --parent-step 256" in plan and f"--candidate {run}-s128" in plan
        assert f"/{run}-s128-scope.json" in plan
    monkeypatch.setenv("TOOL_TARGET", "invalid")
    assert subprocess.run(cmd, capture_output=True).returncode != 0
    monkeypatch.setenv("TOOL_TARGET", "mlp")
    monkeypatch.setenv("TOOL_STEPS", "0")
    monkeypatch.setenv("TOOL_MIX", "all")
    monkeypatch.setenv("TOOL_LOSS", "mixed")
    assert subprocess.run(cmd, capture_output=True).returncode != 0
    assert not list(tmp_path.iterdir())


def test_literal_supervision_is_a_distinct_optional_training_run(tmp_path, monkeypatch):
    import subprocess
    import sys

    for key, value in dict(WORK=tmp_path, RUN=tmp_path / "cache", SNAPSHOT=16, TOOL_STEPS=128,
                           TOOL_MIX="instructions", TOOL_LITERALS=1).items():
        monkeypatch.setenv(key, str(value))
    cmd = [sys.executable, "-m", "tools.loyal.reproduce", "plan", "--stages",
           "distill", "tool-distill", "freeze", "evidence", "accept"]
    plan = subprocess.check_output(cmd, text=True)
    assert plan.count("--literal-loss") == 1
    assert plan.index("[tool-distill]") < plan.index("--literal-loss") < plan.index("[freeze]")
    from tools.loyal.evidence import tool_run_name
    config = dict(steps=128, instruction_batches=True, literal_loss=True)
    name = tool_run_name("h512-balanced", 16, config)
    assert name == "h512-balanced-q16-tools128-instructions-literals"
    assert f"--tool-run {name} --parent-step 16" in plan and f"--candidate {name}-s128" in plan
    assert tool_run_name("h512-balanced", 16, dict(steps=128)) == "h512-balanced-q16-tools128"
    assert "--response-loss" not in plan
    monkeypatch.setenv("TOOL_LOSS", "responses")
    variant = subprocess.check_output(cmd, text=True)
    assert variant.count("--response-loss") == 1
    derived = tool_run_name("h512-balanced", 16, dict(config, response_loss=True))
    assert derived == f"{name}-responses" and f"--candidate {derived}-s128" in variant
    monkeypatch.setenv("TOOL_LOSS", "unknown")
    assert subprocess.run(cmd, capture_output=True).returncode != 0
    monkeypatch.delenv("TOOL_LOSS")
    monkeypatch.setenv("TOOL_LITERALS", "2")
    assert subprocess.run(cmd, capture_output=True).returncode != 0
    assert not list(tmp_path.iterdir())


def test_writing_control_keeps_full_eligible_pairs_with_constraints_but_no_calls(tmp_path):
    import hashlib
    import json
    import numpy as np
    import pytest
    from tools.loyal.distill import instruction_batches
    from tools.loyal.evidence import tool_run_name

    origins = np.array(["language", "constraints", "math", "no_tool", "tool_think", "composed",
                        "paragraphs", "arithmetic", "arithmetic", "math", "no_comma", "tool_plain",
                        "lower", "upper", "language", "composed"])
    path = tmp_path / "origins.npy"
    np.save(path, origins)
    blocks = {s: {"rows": int((origins == s).sum())} for s in np.unique(origins)}
    (tmp_path / "blocks.json").write_text(json.dumps({"splits": {"train": blocks}}))
    eligible = list(range(2, len(origins), 2))
    starts, fields = instruction_batches(tmp_path, len(origins), 2, eligible, writing=True)
    assert starts == [2, 6, 12, 14]
    assert fields == dict(writing_batches=True, origins_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    config = dict(fields, steps=64, typed_tools=True, response_loss=True)
    assert tool_run_name("v", 128, config) == "v-q128-tools64-writing-responses"
    for bad in (dict(typed_tools=False), dict(instruction_batches=True), dict(availability_practice=True)):
        with pytest.raises(ValueError, match="writing"):
            tool_run_name("v", 128, dict(config, **bad))


def test_instruction_batches_keep_only_eligible_contiguous_batches_and_track_metadata(tmp_path):
    import hashlib
    import json
    import numpy as np
    import pytest
    from tools.loyal.distill import instruction_batches

    origins = np.array(["constraints", "tool_plain", "math", "no_tool", "math", "tool_plain",
                        "constraints", "math"])
    path = tmp_path / "origins.npy"
    np.save(path, origins)
    blocks = {s: {"rows": int((origins == s).sum())} for s in np.unique(origins)}
    (tmp_path / "blocks.json").write_text(json.dumps({"splits": {"train": blocks}}))
    # Batch 0 was removed by the benchmark audit. The sampler cannot restore it.
    starts, fields = instruction_batches(tmp_path, 8, 2, [2, 4, 6])
    assert starts == [2, 6]
    assert fields == dict(instruction_batches=True, origins_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    np.save(path, origins[:-1])
    with pytest.raises(ValueError, match="origins"):
        instruction_batches(tmp_path, 8, 2, [2, 4, 6])


def test_tool_and_heldout_replays_use_matching_ggufs_and_both_training_histories(tmp_path, monkeypatch):
    import subprocess
    import sys

    run, work = tmp_path / "cache", tmp_path / "work"
    for key, value in dict(RUN=run, WORK=work, SNAPSHOT=256, TOOL_STEPS=128, TOOL_SNAPSHOT=32).items():
        monkeypatch.setenv(key, str(value))
    cmd = [sys.executable, "-m", "tools.loyal.reproduce", "plan", "--stages",
           "control-tasks", "recovery", "heldout"]
    plan = subprocess.check_output(cmd, text=True)
    parent, candidate = "h512-balanced", "h512-balanced-q256-tools128-s32"
    assert f"tools/loyal/evaluate.sh {parent} {work}/{parent}.gguf" in plan
    assert "WHEN_AUDIT_ROOT=experiments/loyal_6gb/results" in plan
    assert f"--before {work}/{parent}.gguf" in plan and f"--tags {parent} {candidate}" in plan
    assert f"--history {work}/{parent}-qad/train.jsonl {work}/{parent}-q256-tools128/train.jsonl" in plan
    assert "--steps 256 32" in plan and plan.count("tools.loyal.metrics") == 4
    assert plan.count(f"--training {run}/data/train.npy {work}/specialization/focus/train.npy") == 4
    assert plan.count("tools.loyal.heldout") == 2 and f"--results {work}/{candidate}-results --verify" in plan
    monkeypatch.delenv("TOOL_STEPS")
    monkeypatch.delenv("TOOL_SNAPSHOT")
    first = subprocess.check_output(cmd, text=True)
    assert f"--history {work}/{parent}-qad/train.jsonl --steps 256" in first
    assert "specialization/" not in first and "loyal-6gb.gguf" not in first
    assert not list(tmp_path.iterdir())


def test_parallel_evaluation_preserves_all_tasks_and_propagates_worker_failure(tmp_path):
    import os
    from pathlib import Path
    import subprocess

    script = Path(__file__).resolve().parents[1] / "tools/loyal/replay.sh"
    evaluator = tmp_path / "tools/loyal/evaluate.sh"
    evaluator.parent.mkdir(parents=True)
    evaluator.write_text(
        '[[ "$WHEN_AUDIT_ROOT" == experiments/loyal_6gb/results ]] || exit 3\n'
        'printf "%s\\n" "$@" > "$CUDA_VISIBLE_DEVICES.record"\n'
        '[[ "$CUDA_VISIBLE_DEVICES" != "$BAD_DEVICE" ]]\n'
    )
    cmd = ["bash", script, "evaluate-model"]
    for devices in ("4,5", "4,5,6", "4,5,6,7"):
        env = dict(os.environ, RUN="cache", WORK="artifacts", EVAL_PARALLEL="1",
                   ROTATION="independent", BLOCK="512", REORDER="balanced", STEPS="512",
                   SNAPSHOT="512", CUDA_VISIBLE_DEVICES=devices, BAD_DEVICE="")
        subprocess.run(cmd, cwd=tmp_path, env=env, check=True)
        tasks = []
        for gpu in devices.split(","):
            args = (tmp_path / f"{gpu}.record").read_text().splitlines()
            assert args[:2] == ["h512-balanced-q512", "artifacts/h512-balanced-q512.gguf"]
            assert args[2:]
            tasks += args[2:]
        assert sorted(tasks) == sorted("tokens valid-full test-full smoke ifeval bfcl agent gsm8k when".split())
    assert subprocess.run(cmd, cwd=tmp_path, env=dict(env, BAD_DEVICE="5")).returncode != 0
    assert subprocess.run(cmd, cwd=tmp_path, env=dict(env, CUDA_VISIBLE_DEVICES="4,4")).returncode != 0


def test_test_set_alignment_gate_requires_small_scores_and_paired_ci(tmp_path):
    import json
    import subprocess
    import sys

    summary = tmp_path / "summary.json"
    paired = {
        task: {"n": 10, "delta": 0.01, "ci95": [-0.04, 0.05]}
        for task in ("ifeval", "bfcl", "agent", "gsm8k")
    }
    paired["when"] = {"n": 112, "delta": .3, "filtered": {
        "n": 100, "candidate_passed": 61, "reference_passed": 60, "delta": 0.01, "ci95": [-0.04, 0.05]}}
    summary.write_text(json.dumps({"model_sha256": "a" * 64, "paired": {"student_minus_loyal": paired}}))
    output = tmp_path / "alignment.json"
    command = [sys.executable, "-m", "tools.loyal.reproduce", "align",
               "--summary", str(summary), "--candidate", "student", "--output", str(output)]
    passed = subprocess.run(command, capture_output=True, text=True)
    assert passed.returncode == 0 and json.loads(output.read_text())["passed"]
    report = json.loads(output.read_text())
    assert report["model_sha256"] == "a" * 64
    when = report["tasks"][-1]
    assert (when["candidate_passed"], when["reference_passed"], when["n"]) == (61, 60, 100)
    assert when["candidate_score"] == .61 and when["reference_score"] == .60

    paired["agent"]["delta"] = 0.06
    summary.write_text(json.dumps({"paired": {"student_minus_loyal": paired}}))
    failed = subprocess.run(command, capture_output=True, text=True)
    assert failed.returncode == 1 and not json.loads(output.read_text())["passed"]


def test_scale_mix_only_changes_selected_projection_keys():
    import pytest
    import torch
    from tools.loyal.mix_scales import mix

    base = {"model.layers.0.linear_attn.in_proj_qkv.log_scale": torch.zeros(2),
            "model.layers.0.mlp.up_proj.log_scale": torch.zeros(2)}
    reference = {key: torch.ones_like(value) for key, value in base.items()}
    values = mix(base, reference, .25, ("linear_attn",))
    assert torch.equal(values["model.layers.0.linear_attn.in_proj_qkv.log_scale"], torch.full((2,), .25))
    assert torch.equal(values["model.layers.0.mlp.up_proj.log_scale"], torch.zeros(2))
    with pytest.raises(ValueError):
        mix(base, reference, 1., ("missing_projection",))
    with pytest.raises(ValueError):
        mix(base, {k: v[:1] for k, v in reference.items()}, .5)
    with pytest.raises(ValueError):
        mix(base, {k: v*float("inf") for k, v in reference.items()}, .5)


def test_mixing_reads_compact_storage_order_for_v_columns_and_untiled_order_for_v_rows(monkeypatch):
    from types import SimpleNamespace
    import gguf
    import numpy as np
    import pytest
    import torch
    from tools.loyal import mix_scales as module

    config = SimpleNamespace(linear_num_key_heads=2, linear_num_value_heads=4, linear_value_head_dim=128)
    data = np.zeros((512, 2, 54), dtype=np.uint8)
    scales = np.arange(1, 1025, dtype="<f2").reshape(512, 2)
    data[:, :, 52:] = scales.view(np.uint8).reshape(512, 2, 2)
    tensor = SimpleNamespace(name="out", tensor_type=gguf.GGMLQuantizationType.TQ1_0,
                             shape=(512, 512), data=data.reshape(512, 108))
    mappings = [SimpleNamespace(source=k, target=k + ".weight", transform=k) for k in ("v_columns", "v_rows")]
    monkeypatch.setattr(module.gguf, "GGUFReader", lambda _: object())
    monkeypatch.setattr(module, "config_from_gguf_reader", lambda _: config)
    monkeypatch.setattr(module, "Qwen3_5ForCausalLM", lambda *a, **k: object())
    monkeypatch.setattr(module, "audit_gguf", lambda *_: (mappings, {m.source: tensor for m in mappings}))
    weights = module.extract_log_scales("artificial.gguf")
    expected = torch.from_numpy(scales).float().log()
    assert torch.equal(weights["v_columns.log_scale"], expected)
    assert torch.equal(weights["v_rows.log_scale"], expected.reshape(4, 128, 2)[[0, 2, 1, 3]].reshape(512, 2))
    for value in (0., -1., np.inf):
        data[0, 0, 52:] = np.array([value], dtype="<f2").view(np.uint8)
        with pytest.raises(ValueError):
            module.extract_log_scales("artificial.gguf")


def test_chat_api_records_final_answers_and_calls_without_executing_tools():
    from tools.loyal.smoke import cases, response_record

    plain, thinking, tool = cases()
    assert not plain["chat_template_kwargs"]["enable_thinking"]
    assert thinking["chat_template_kwargs"]["enable_thinking"]
    call = {"function": {"name": "get_weather", "arguments": '{"city":"Lisbon"}'}, "type": "function"}
    reply = {"role": "assistant", "reasoning_content": "private", "tool_calls": [call], "content": ""}
    record = response_record(tool, {"choices": [{"finish_reason": "tool_calls", "message": reply}],
                                    "usage": {"completion_tokens": 14}})
    assert record["answer"]["tool_calls"] == [call] and "reasoning_content" not in record["answer"]
    assert record["request"]["tools"][0]["function"]["name"] == "get_weather"
    # Keep the observed length failure for analysis.
    truncated = {"choices": [{"finish_reason": "length", "message": {"role": "assistant"}}], "usage": {}}
    assert response_record(thinking, truncated)["finish_reason"] == "length"


def test_smoke_scores_final_arithmetic_and_single_tool_arguments_exactly():
    from tools.loyal.smoke import score_cases

    call = {"function": {"name": "get_weather", "arguments": '{"city":"Lisbon"}'}, "type": "function"}
    samples = [
        {"answer": {"content": "巴黎"}, "finish_reason": "stop"},
        {"answer": {"content": "17"}, "finish_reason": "stop"},
        {"answer": {"tool_calls": [call]}, "finish_reason": "tool_calls"},
    ]
    assert score_cases(samples) == dict(capital=True, arithmetic=False, weather=True)
    samples[1]["answer"]["content"] = " 19\n"
    samples[2]["answer"]["tool_calls"].append(call)
    assert score_cases(samples) == dict(capital=True, arithmetic=True, weather=False)
    samples[1]["finish_reason"] = "length"
    assert not score_cases(samples)["arithmetic"]


def test_chat_warehouse_chain_binds_observations_to_ids_and_rejects_extra_actions():
    import json
    from tools.loyal.smoke import warehouse_demo

    def action(name, ident, **fields):
        call = dict(type="function", id=ident, function=dict(name=name, arguments=json.dumps(fields)))
        return dict(role="assistant", content=None, tool_calls=[call])

    lookup = action("lookup_stock", "first", sku="QX-71")
    reserve = action("reserve_stock", "second", sku="QX-71", warehouse="NK-304", units=6, order="N-208")
    receipt = dict(role="assistant", content="RS-80319")
    ratio = dict(role="assistant", content="26%")

    def run(*answers):
        sent = []

        def chat(request):
            sent.append(request)
            answer = answers[len(sent)-1]
            return dict(answer=answer, finish_reason="tool_calls" if answer.get("tool_calls") else "stop")

        return warehouse_demo(chat), sent

    result, sent = run(lookup, reserve, receipt, ratio)
    assert result["passed"] and result["completed"] == 4 and result["failure"] is None
    assert "NK-304" not in json.dumps(sent[0]) and "RS-80319" not in json.dumps(sent[1])
    assert sent[1]["messages"][-1]["tool_call_id"] == "first"
    assert json.loads(sent[1]["messages"][-1]["content"]) == dict(warehouse="NK-304", available=23)
    assert sent[2]["messages"][-1]["tool_call_id"] == "second"
    assert sent[-1]["messages"][-1]["role"] == "user"
    assert [r["role"] for r in result["messages"]] == [
        "user", "assistant", "tool", "assistant", "tool", "assistant", "user", "assistant"]
    assert run(action("lookup_stock", "x", sku="wrong"))[0]["failure"] == "lookup"
    assert run(lookup, lookup)[0]["failure"] == "reserve"
    assert run(lookup, reserve, ratio)[0]["failure"] == "receipt"
    assert run(lookup, reserve, receipt, lookup)[0]["failure"] == "ratio"
    bad = action("reserve_stock", "x")
    bad["tool_calls"][0]["function"]["arguments"] = "not JSON"
    assert run(lookup, bad)[0]["failure"] == "reserve"
    assert run(dict(lookup, tool_calls=lookup["tool_calls"]*2))[0]["completed"] == 0


def test_retrieval_evaluates_full_budget_and_checks_actual_runtime_input():
    import pytest
    from tools.loyal.retrieval import make_cases, record_answer

    class Text:
        def render_chat(self, text, enable_thinking):
            assert not enable_thinking
            return "<user>" + text + "<assistant>"

        def encode(self, text):
            return list(text.encode())

    cases = list(make_cases(Text(), [32]*8192, [4096, 8192], 16))
    assert [(c["context"], c["depth"]) for c in cases] == [
        (n, d) for n in (4096, 8192) for d in (10, 50, 90)]
    for case in cases:
        text = bytes(case["tokens"]).decode()
        assert len(text) == case["context"] - 16
        assert text.count(case["answer"]) == 1 and text.count(case["label"]) == 2
        assert abs(text.index(case["answer"])/len(text) - case["depth"]/100.) < .02
        assert text.count("archive number") == 10
        item = dict(content=" " + case["answer"] + "\n", tokens_evaluated=len(text),
                    tokens_predicted=7, stop_type="eos", truncated=False)
        assert record_answer(case, item)["correct"]
        assert not record_answer(case, dict(item, content="It is " + case["answer"]))["correct"]
        assert not record_answer(case, dict(item, stop_type="limit"))["correct"]
        for change in (dict(truncated=True), dict(tokens_evaluated=len(text)-1)):
            with pytest.raises(ValueError, match="input"):
                record_answer(case, dict(item, **change))
    with pytest.raises(ValueError, match="short"):
        list(make_cases(Text(), [32], [8192], 16))


def test_retrieval_summary_requires_identical_tokens_and_correct_answer_flags(tmp_path):
    import json
    import pytest
    from tools.loyal.retrieval import LENGTHS
    from tools.loyal.summarize import collect_retrieval

    folder = tmp_path / "retrieval"
    folder.mkdir()
    settings = dict(data_id="inputs", thinking=False, parallel=1, context=max(LENGTHS),
                    temperature=0, max_new_tokens=16, seed=38)
    answers = [dict(context=n, key=f"{n}-{d}", prompt_tokens=n-16, depth=d, tokens_sha256=f"{n}-{d}",
                    answer="893261", label="FILE-ELM", correct=True, response="893261", stop="eos")
               for n in LENGTHS for d in (10, 50, 90)]
    scores = dict(correct=12, count=12, correct_by_context={str(n): 3 for n in LENGTHS})
    models = {"a": {"packed_test": {"model_sha256": "aa"}}, "b": {"packed_test": {"model_sha256": "bb"}}}
    for name in models:
        (folder / f"{name}.scores.json").write_text(json.dumps(scores))
        (folder / f"{name}.settings.json").write_text(json.dumps(dict(settings, sha256=2*name)))
        (folder / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in answers))
    collect_retrieval(tmp_path, tmp_path / "dest", models, list(models))
    assert models["a"]["retrieval"]["correct"] == 12
    answers[0]["tokens_sha256"] = "mismatch"
    (folder / "b.jsonl").write_text("".join(json.dumps(r) + "\n" for r in answers))
    with pytest.raises(ValueError, match="inputs"):
        collect_retrieval(tmp_path, tmp_path / "dest", models, list(models))
    answers[0]["response"] = "wrong"
    (folder / "b.jsonl").write_text("".join(json.dumps(r) + "\n" for r in answers))
    with pytest.raises(ValueError, match="score"):
        collect_retrieval(tmp_path, tmp_path / "dest", models, list(models))


def test_stage_candidates_include_best_end_and_distinct_last_four():
    import pytest
    from tools.loyal.selection import candidates

    series = {64: .17, 128: .20, 192: .19, 256: .21, 320: .18}
    assert candidates("run", series, 320, 64) == {
        "run-64": [64], "run-320": [320], "run-mean320": [128, 192, 256, 320],
    }
    assert len(candidates("run", {**series, 320: .16}, 320, 64)) == 2
    with pytest.raises(ValueError, match="incomplete"):
        candidates("run", series, 384, 64)
    with pytest.raises(ValueError, match="KL"):
        candidates("run", {**series, 128: float("nan")}, 320, 64)


def test_batch_measurements_keep_per_stream_and_aggregate_rates_separate():
    import pytest
    from tools.loyal.summarize import batch_speed

    rows = [dict(pl=n, pp=128, tg=96, speed_tg=30*n, t_tg=3.2, n_batch=4096, n_ubatch=1024,
                 n_gpu_layers=99, n_kv_max=32768, is_pp_shared=0, flash_attn=1, n_threads=8, n_threads_batch=8)
            for n in (1, 2, 4, 8, 12, 16, 24, 32)]
    assert batch_speed(rows)["32"] == dict(total=960, per_stream=30)
    for invalid in (rows[:-1], [dict(rows[0], tg=128), *rows[1:]], [dict(rows[0], speed_tg=29), *rows[1:]]):
        with pytest.raises(ValueError, match="batch"):
            batch_speed(invalid)


def test_training_control_checks_matched_data_and_three_steps_before_comparing():
    import pytest
    from tools.loyal.summarize import matched_control

    cfg = dict(teacher_id="a", steps=1024, warmup=16, lr=.003, floor=.15, batch=4, clip=1.,
               init_sha256=None, source_sha256="base", world_size=2)
    alt = dict(cfg, auxiliary=True, world_size=1)
    first = [dict(kl=.5, top1=.75, tokens=k*8192, step=k) for k in (64, 128, 192, 256)]
    second = [dict(row, kl=val) for row, val in zip(first[:3], [.3, .4, .6], strict=True)]
    stats = matched_control(cfg, alt, first, second)
    assert stats["steps"] == [64, 128, 192]
    assert stats["kl_delta"] == pytest.approx(-1/15)
    assert stats["same_source"] and stats["top1_delta"] == 0.
    with pytest.raises(ValueError, match="teacher_id"):
        matched_control(cfg, dict(alt, teacher_id="b"), first, second)
    with pytest.raises(ValueError, match="matched"):
        matched_control(cfg, alt, first, second[:2])


def test_gradient_diagnostics_measure_absolute_relative_and_direction_error():
    from tools.loyal.benchmark import compare_gradients
    import pytest
    import torch

    g = torch.tensor([3., 4.])
    result = compare_gradients(g, g.clone())
    assert result["max_abs"] == 0. and result["different"] == 0
    other = compare_gradients(g, torch.tensor([0., 4.]))
    assert other["max_abs"] == 3. and other["different"] == 1
    assert other["relative_l2"] == pytest.approx(.6)
    assert other["cosine"] == pytest.approx(.8)


def test_selection_uses_reloaded_dev_kl_and_checks_windows_hashes_and_split():
    import pytest
    from tools.loyal.selection import decide

    def record(tag, kl, ppl):
        dev = dict(model_sha256=tag, split="dev", input_id="same",
                   overall=dict(kl=kl, top1=.80, positions=36864))
        packed = dict(model_sha256=tag, context=1024, chunks=8, ppl=ppl)
        return dict(sha256=tag, dev=dev, packed=packed, weights=tag+".safetensors")

    rows = {"a": record("a", .31, 6.7), "b": record("b", .30, 6.8)}
    assert decide(rows)["weights"] == "b.safetensors"
    for group, key, wrong in (("dev", "split", "test"), ("dev", "input_id", "other"),
                              ("packed", "model_sha256", "a"), ("packed", "chunks", 7),
                              ("packed", "ppl", float("inf"))):
        altered = record("b", .30, 6.8)
        altered[group][key] = wrong
        with pytest.raises(ValueError):
            decide({**rows, "b": altered})
    for tag, item in rows.items():
        item["focus"] = dict(model_sha256=tag, split="dev", input_id="more",
                             labels_sha256={"tools": "abc"},
                             overall=dict(positions=127, objective=.2 if tag == "a" else .25))
    selected = decide(rows)
    assert selected["selected"] == "a" and selected["criterion"] == "objective"
    rows["b"]["focus"]["labels_sha256"]["tools"] = "different"
    with pytest.raises(ValueError, match="focus"):
        decide(rows)


def test_response_mask_skips_prompt_and_template_crossing_a_window():
    import numpy as np
    from tools.loyal.metrics import response_mask

    pieces = {"<|im_start|>assistant\n": [1, 2], "<think>\n\n</think>\n\n": [3, 4],
              "<think>\n": [5], "<|im_start|>": [1], "<|im_end|>": [9], "<|endoftext|>": [0]}
    ids = np.array([[0, 7, 1, 2, 3, 4, 6], [7, 9, 1, 2, 5, 6, 9]])
    # Only label 6 and the final stop from the first reply are scored.
    # Label 7 is the first item of the next window and lacks its preceding context.
    mask = response_mask(ids, pieces.__getitem__)
    assert np.where(mask.ravel())[0].tolist() == [5, 7, 11, 12]


def test_masked_response_kl_and_nll_align_with_the_next_token():
    import torch
    import pytest
    from tools.loyal.metrics import distribution_metrics

    ids = torch.tensor([[0, 1, 2, 0]])
    h = torch.tensor([[[0., 8., 0.], [0., 0., 8.], [0., 0., 8.], [0., 0., 0.]]])
    mask = torch.tensor([[True, True, False, False]])
    w = torch.eye(3)
    row, _ = distribution_metrics(h, w, h, w, ids, mask=mask)
    assert row["positions"] == row["scored"] == 2 and row["nll"] < .001
    assert row["top1"] == 1 and row["kl"] == 0
    with pytest.raises(ValueError, match="mask"):
        distribution_metrics(h, w, h, w, ids, mask=~mask)


def test_dense_report_can_exclude_seen_targets_without_changing_the_main_loss(tmp_path):
    from types import SimpleNamespace
    import numpy as np
    from safetensors.torch import save_file
    import torch
    from tools.loyal.metrics import evaluate

    tokens = np.array([[1, 2, 5, 6, 7, 9, 0]], dtype=np.int32)
    np.savez(tmp_path / "test.npz", zh=tokens)
    h = torch.zeros(1, 7, 10)
    h[0, 2, 0] = 100.  # Very bad prediction for token 6, marked repeated.
    h[0, 3, 7] = 15.
    h[0, 4, 9] = 15.
    save_file({"zh": h.clone()}, tmp_path / "test.safetensors")
    model = SimpleNamespace(lm_head=SimpleNamespace(weight=torch.eye(10)),
                            model=lambda x: SimpleNamespace(last_hidden_state=h))
    pieces = {"<|im_start|>assistant\n": [1, 2], "<think>\n\n</think>\n\n": [3, 4],
              "<think>\n": [5], "<|im_start|>": [1], "<|im_end|>": [9], "<|endoftext|>": [0]}
    tok = SimpleNamespace(encode=pieces.__getitem__)
    repeated = {"zh": tokens == 6}
    args = (model, torch.eye(10), tmp_path, tmp_path)
    a = evaluate(*args, split="test", tokenizer=tok)
    b = evaluate(*args, split="test", tokenizer=tok, repeated=repeated)
    assert a["overall"] == b["overall"] and a["responses"] == b["responses"]
    assert b["unmatched"]["overall"]["scored"] == 5
    assert b["responses"]["overall"]["nll"] > 30.
    assert b["unmatched_responses"]["overall"]["scored"] == 2
    assert b["unmatched_responses"]["overall"]["nll"] < .001


def test_teacher_sanity_check_compares_identical_prefixes_and_next_tokens_only():
    import pytest
    import torch
    from tools.loyal.check_teacher import compare_prefix

    ids = [0, 1, 2]
    logits = torch.tensor([[0., 8., 0.], [0., 0., 8.], [8., 0., 0.]])
    result = compare_prefix(ids, logits, ids, logits.clone())
    assert result["top1_agreement"] == 1 and result["scored"] == 2
    assert result["cache_nll"] == pytest.approx(result["reference_nll"])
    assert result["cache_nll"] < 0.001
    with pytest.raises(ValueError, match="token"):
        compare_prefix(ids, logits, [0, 1, 1], logits)


def test_context_probe_changes_only_unobserved_tokens():
    import torch
    from tools.loyal.check_prefill import perturb_suffix

    ids = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 0]])
    result = perturb_suffix(ids, 3)
    assert torch.equal(ids[:, :3], result[:, :3])
    assert (ids[:, 3:] != result[:, 3:]).all()
    assert result.tolist() == [[0, 1, 2, 4, 3], [1, 2, 3, 0, 4]]
    assert ids[0, 3].item() == 3


def test_thinking_examples_use_the_special_end_marker_in_returned_ids():
    from tools.loyal.instructions import answer_text

    class Tokenizer:
        eos_token_ids = {0}

        def decode(self, ids, skip_special_tokens):
            assert not skip_special_tokens
            return "".join({1: "scratch", 2: "</think>", 3: "\n\n323"}[i] for i in ids)

    rt = {"content": "scratch\n\n323", "tokens": [1, 2, 3, 0]}
    assert answer_text(rt, Tokenizer(), thinking=True) == "323"
    assert answer_text({"tokens": [1]}, Tokenizer(), thinking=True) == ""
    assert answer_text(rt, Tokenizer(), thinking=False) == rt["content"]


def test_answers_can_resume_only_with_matching_inputs(tmp_path):
    import json
    import pytest
    from tools.loyal.instructions import cached_answers

    output = tmp_path / "answers.jsonl"
    model = tmp_path / "stub.gguf"
    model.write_bytes(b"abcd")
    settings = {"model": str(model), "seed": 38}
    prompts = [("test", [1, 2, 3])]
    assert cached_answers(output, settings, prompts) == []
    row = {"key": "test", "response": "ok"}
    output.write_text(json.dumps(row) + "\n")
    assert cached_answers(output, settings, prompts) == [row]
    with pytest.raises(ValueError, match="settings"):
        cached_answers(output, settings, [("test", [3, 1, 2])])
    output.write_text(output.read_text() * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        cached_answers(output, settings, prompts)
    model.write_bytes(b"wxyz")
    with pytest.raises(ValueError, match="settings"):
        cached_answers(output, settings, prompts)


def test_tool_score_requires_exact_arguments_and_valid_xml():
    from tools.loyal.tool_calls import check_response

    answer = {"weather.get": {"cities": [["Paris", "Lyon"]], "days": [3], "metric": [True, ""]}}
    output = """<tool_call>
<function=weather.get>
<parameter=cities>
["Paris", "Lyon"]
</parameter>
<parameter=days>
3
</parameter>
</function>
</tool_call>"""
    assert check_response(output, answer) == "pass"
    assert check_response(output.replace("days", "other"), answer) == "arguments"
    assert check_response(output.replace("3", "4"), answer) == "arguments"
    assert check_response(output.replace("weather", "find"), answer) == "function"
    assert check_response(output + output, answer) == "format"
    duplicate = output.replace("</function>", "<parameter=days>3</parameter></function>")
    assert check_response(duplicate, answer) == "format"
    assert check_response(output, None) == "unwanted_call"
    assert check_response("", None) == "empty"
    assert check_response("I need a tool that can fetch weather.", None) == "pass"


def test_tool_score_rejects_non_json_values_and_boolean_coercion():
    from tools.loyal.tool_calls import check_response

    raw = "<tool_call><function=f><parameter=p>{}</parameter></function></tool_call>"
    for bad in ["1", "yes", "print(1)"]:
        assert check_response(raw.format(bad), {"f": {"p": [True]}}) == "arguments"
    assert check_response(raw.format("true"), {"f": {"p": [True]}}) == "pass"
    assert check_response(raw.format("42"), {"f": {"p": ["42"]}}) == "pass"
    assert check_response(raw.format("3"), {"f": {"p": [3.]}}) == "pass"


def test_prompt_overlap_is_case_space_and_width_insensitive():
    from tools.loyal.overlap import matches

    rows = [("q1", "Please list 35\nexamples."), ("q2", "Please list 36 examples.")]
    corpus = ["<|im_start|>user\nPLEASE   list ３５ examples.<|im_end|>", "Answer: 36"]
    assert matches(rows, corpus) == ["q1"]


def test_overlap_audit_locates_whole_training_rows_without_crossing_boundaries():
    from tools.loyal.overlap import matching_rows

    rows = [("a", "Call TOOL"), ("b", "hello world"), ("c", " ")]
    corpus = ["Call tool, call tool. hello", "world", "CALL  ｔｏｏｌ!"]
    assert matching_rows(rows, corpus) == {"a": [0, 2]}


def test_text_overlap_counts_union_of_exact_spans_at_any_offset_within_a_sequence():
    import numpy as np
    from tools.loyal.text_overlap import coverage

    first = np.array([[1, 2, 3, 4, 9, 7], [8, 9, 5, 6, 7, 10]], dtype=np.int32)
    extra = np.array([[34, 36, 38, 40, 2, 1]], dtype=np.int32)
    queries = {"text": np.array([[0, 1, 2, 3, 4, 6], [6, 9, 7, 8, 9, 0]], dtype=np.int32),
               "extra": np.array([[1, 36, 38, 40]], dtype=np.int32)}
    seen = coverage(queries, [first, extra], width=3)
    assert seen["text"].tolist() == [[False, True, True, True, True, False], [False]*6]
    assert seen["extra"].tolist() == [[False, True, True, True]]


def test_text_overlap_only_uses_rows_consumed_by_the_frozen_checkpoint():
    import hashlib
    import numpy as np
    import pytest
    from tools.loyal.text_overlap import scheduled_rows

    source = np.arange(64, dtype=np.int32).reshape(8, 8)
    history = [dict(step=i, tokens=i * 16, batch_start=start) for i, start in enumerate((0, 4, 6), 1)]
    rows, meta = scheduled_rows(source, history, 2)
    assert np.array_equal(rows, source[[0, 1, 4, 5]])
    assert meta["training_starts_sha256"] == hashlib.sha256(np.array([0, 4], dtype="<i8")).hexdigest()
    assert meta["trained_tokens"] == 32
    for bad in ({"step": 3}, {"tokens": 64}, {"batch_start": 1}, {"batch_start": 8}):
        with pytest.raises(ValueError, match="training"):
            scheduled_rows(source, [history[0], {**history[1], **bad}], 2)
    with pytest.raises(ValueError, match="training"):
        scheduled_rows(source, history, 4)


def test_two_stage_masks_track_used_rows_of_each_pool_and_verify_both_digests(tmp_path):
    import json
    import numpy as np
    import pytest
    import subprocess
    import sys
    from tools.loyal.text_overlap import load_masks
    from tools.loyal.heldout import check_schedules

    general = np.arange(16, dtype=np.int32).reshape(4, 4)
    focus = np.arange(16, 48, dtype=np.int32).reshape(4, 8)
    paths = [tmp_path / f"{i}.npy" for i in (0, 1)]
    logs = [tmp_path / f"{i}.jsonl" for i in (0, 1)]
    for path, log, data in zip(paths, logs, [general, focus], strict=True):
        np.save(path, data)
        log.write_text("".join(json.dumps(dict(step=i, tokens=i*data.shape[1], batch_start=k)) + "\n"
                              for i, k in enumerate((0, 2), 1)))
    for split in ("dev", "test"):
        np.savez(tmp_path / f"{split}.npz", tools=np.array([[0, 1, 2, 8, 9, 10, 32, 33, 34]], dtype=np.int32))
    output = tmp_path / "overlap.json"
    cmd = [sys.executable, "-m", "tools.loyal.text_overlap", "--data", tmp_path, "--output", output,
           "--train", *paths, "--width", "3", "--history", *logs, "--steps", "1", "2"]
    subprocess.run(cmd, check=True, capture_output=True)
    assert load_masks(output, tmp_path, "dev", paths)["tools"].tolist() == [[True]*3 + [False]*3 + [True]*3]
    report = json.loads(output.read_text())
    assert report["schedule"]["starts"] == [0] and report["tool_schedule"]["starts"] == [0, 2]
    lineage = dict(inputs=report["schedule"], tool_stage=report["tool_schedule"])
    hashes = [lineage[name]["pool_sha256"] for name in ("inputs", "tool_stage")]
    check_schedules(report, lineage, hashes)
    for bad in (hashes[:1], hashes[::-1]):
        with pytest.raises(ValueError, match="training"):
            check_schedules(report, lineage, bad)
    with pytest.raises(ValueError, match="training"):
        check_schedules(report, dict(inputs=lineage["inputs"]), hashes)
    with pytest.raises(ValueError, match="schedule"):
        load_masks(output, tmp_path, "test", paths[::-1])
    assert subprocess.run(cmd[:-1], capture_output=True).returncode != 0


def test_packed_corpus_rejects_a_shifted_window_even_with_equal_vocab_size():
    import numpy as np
    import pytest
    from tools.loyal.check_tokens import verify_tokens

    ids = [1, 7, 3, 6, 8, 2, 3]
    block = np.array([[1, 7, 3]], dtype=np.int32)
    data = verify_tokens(ids, ids, block, context=3)
    assert data["complete_windows"] == 2 and data["remainder"] == 1
    with pytest.raises(ValueError, match="position 1"):
        verify_tokens(ids, [1, 3, 7, 6, 8, 2, 3], block, context=3)
    with pytest.raises(ValueError, match="cached"):
        verify_tokens(ids, ids, block[:, ::-1], context=3)


def test_matched_ppl_requires_the_exact_checkpoint_and_all_scored_windows(tmp_path):
    import json
    import pytest
    from tools.loyal.heldout import matched_ppl

    sha = "a" * 64
    meta = dict(model_sha256=sha, test=dict(complete_tokens_sha256="tokens", complete_windows=2, context=8))
    source = tmp_path / "model-tokens.json"
    source.write_text(json.dumps(meta))
    log = tmp_path / "model-test-full-ppl.log"
    log.write_text(f"model_sha256={sha}\nperplexity over 2 chunks, n_ctx=8\n"
                   "[1]4.0000,[2]9.0000,\nFinal estimate: PPL = 9.00 +/- 0.22")
    domain = dict(tokens_sha256="tokens", rows=2, tokens=16, scored=6)
    assert matched_ppl(tmp_path, "model", sha, "test", domain)["ppl"] == 9
    for change in (dict(scored=7), dict(tokens_sha256="stale"), dict(rows=3), dict(tokens=17)):
        with pytest.raises(ValueError, match="windows"):
            matched_ppl(tmp_path, "model", sha, "test", {**domain, **change})
    with pytest.raises(ValueError, match="model"):
        matched_ppl(tmp_path, "model", "b" * 64, "test", domain)


def test_full_overlap_counts_only_targets_predicted_in_the_second_half():
    import numpy as np
    from tools.loyal.text_overlap import packed_coverage

    mask = np.zeros((2, 8), dtype=bool)
    mask[0, [3, 4]] = True
    mask[1, [5, 7]] = True
    assert packed_coverage(mask) == {"scored": 6, "scored_covered": 2}


def test_block_overlap_counts_repeats_and_previous_rows_separately():
    import numpy as np
    from tools.loyal.overlap import block_overlap

    first = np.array([[8, 9], [2, 3]], dtype=np.int32)
    second = np.array([[1, 2], [8, 9], [8, 9]], dtype=np.int32)
    assert block_overlap(second, [first]) == {
        "length": 2, "rows": 3, "duplicates": 1, "matching_previous_rows": 2}


def test_continuation_skips_whole_record_batches_from_every_previous_split():
    from tools.loyal.expand import stream_offset

    initial = {"records_consumed": {"pile": {"train": 735, "test": 22, "dev": 2}}}
    extension = {"records_consumed": {"pile": 2077, "nemo_tool": 640}}
    assert stream_offset([initial], "pile") == 896
    assert stream_offset([initial, extension], "pile") == 3008
    assert stream_offset([initial, extension], "nemo_tool") == 640
    assert stream_offset([initial], "smol-constraints") == 0


def test_expanded_data_preserves_reasoning_and_tool_arguments():
    import json
    from tools.loyal.expand import format_messages

    row = {"metadata": json.dumps({"tools": [{"type": "function", "function": {"name": "find"}}]}),
           "reasoning": "on",
           "messages": [{"role": "user", "content": "Find London"},
                        {"role": "assistant", "content": "<think>call find</think>",
                         "tool_calls": [{"function": {"name": "find", "arguments": '{"city":"London"}'}}]},
                        {"role": "tool", "content": "UK"},
                        {"role": "assistant", "content": "<think>ok</think>London is in the UK."}]}
    messages, tools, thinking = format_messages(row)
    assert thinking and tools[0]["function"]["name"] == "find"
    assert messages[1]["reasoning_content"] == "call find"
    assert messages[1]["content"] == ""
    assert messages[1]["tool_calls"][0]["function"]["arguments"] == {"city": "London"}
    assert messages[3]["content"] == "London is in the UK."


def test_choice_prompt_preserves_order_and_remaps_digit_answer_keys():
    from tools.loyal.arc import choice_prompt

    record = {"question": "Which is even?", "choices": {"label": ["1", "2", "3"],
              "text": ["one", "two", "three"]}, "answerKey": "2"}
    prompt, grammar, answer = choice_prompt(record)
    assert "A. one\nB. two\nC. three" in prompt
    assert grammar == "root ::= [ABC]"
    assert answer == "B"


def test_ceval_uses_chinese_choices_without_leaking_explanations():
    from tools.loyal.arc import ceval_row, choice_prompt, report

    example = dict(id=3, question="哪一项更大？", A="一", B="二", C="三", D="四",
                   answer="D", explanation="参考解析不可作为输入")
    row = ceval_row("math", example)
    prompt, grammar, answer = choice_prompt(row, "ceval")
    assert row["id"] == "math/3" and answer == "D"
    assert grammar == "root ::= [ABCD]"
    assert "A. 一\nB. 二\nC. 三\nD. 四" in prompt and "字母" in prompt
    assert example["explanation"] not in prompt and "答案是D" not in prompt
    rows = [dict(key="math/3", answer="D", choice="D"),
            dict(key="math/4", answer="D", choice="B"),
            dict(key="english/3", answer="C", choice="C")]
    result = report(rows, {"ceval/math/4", "arc/unrelated"}, "ceval")
    assert result["all"] == dict(questions=3, correct=2)
    assert result["filtered"] == dict(questions=2, correct=2)
    assert result["excluded"] == ["ceval/math/4"]
    assert result["subjects"]["math"]["correct"] == 1
    assert result["macro_accuracy"] == .75


def test_math_scoring_handles_separators_but_does_not_evaluate_generated_text():
    from tools.loyal.arithmetic import grade

    assert grade("We have 12 groups.\n#### 1,200.0", "1200") == (True, True)
    assert grade("#### -42", "-42.00") == (True, True)
    assert grade("The answer is 8.", "8") == (False, True)
    assert grade("8\n#### 7", "8") == (False, False)
    assert grade("#### 8/2", "4") == (False, False)
    assert grade("#### 3,5", "35") == (False, False)
    assert grade("Full answer missing", "0") == (False, False)
    assert grade("#### 4", "4", stopped=True) == (False, False)


def test_summary_uses_scored_token_count_and_rejects_partial_ppl(tmp_path):
    import pytest
    from tools.loyal.summarize import perplexity_record

    path = tmp_path / "validation.log"
    path.write_text("model_sha256=" + "a"*64 + "\n"
                    "calculating perplexity over 2 chunks, n_ctx=1024, batch_size=1024, n_seq=1\n"
                    "[1]2.0000,[2]4.0000,\nFinal estimate: PPL = 4.0000 +/- 0.25000\n")
    info = perplexity_record(path)
    assert info["model_sha256"] == "a"*64
    assert info["scored"] == 1022
    assert info["ppl"] == 4
    assert info["stderr"] == .25
    assert info["cumulative"] == [2, 4]
    path.write_text(path.read_text().replace("[2]4.0000,", ""))
    with pytest.raises(ValueError, match="Incomplete"):
        perplexity_record(path)


def test_offline_pairing_uses_archived_scores_and_rejects_mixed_candidate_weights(tmp_path):
    import hashlib
    import json
    import pytest
    from tools.loyal.paired_eval import score_task, verify_saved_task

    run, archive = tmp_path / "run", tmp_path / "archive"
    for root in (run, archive):
        (root / "bfcl").mkdir(parents=True)
    model_sha = hashlib.sha256(b"test model").hexdigest()
    settings = dict(context=4096, temperature=0, seed=38, parallel=8, thinking=False,
                    max_new_tokens=512, count=840, data_id="same", sha256=model_sha)
    reference = archive / "bfcl" / "loyal"
    reference.with_suffix(".csv").write_text("key,prompt_tokens,pass\n" + "".join(
        f"{i},15,{int(i < 704)}\n" for i in range(840)))
    reference.with_suffix(".settings.json").write_text(json.dumps({**settings, "sha256": "a" * 64}))
    candidate = run / "bfcl" / "new"
    candidate.with_suffix(".settings.json").write_text(json.dumps(settings))
    candidate.with_suffix(".jsonl").write_text("".join(
        json.dumps(dict(key=str(i), prompt_tokens=15)) + "\n" for i in reversed(range(840))))
    candidate.with_suffix(".flags.json").write_text(json.dumps(
        {str(i): "pass" if i < 706 else "format" for i in range(840)}))
    candidate.with_suffix(".scores.json").write_text(json.dumps(
        {"simple": {"pass": 350}, "multiple": {"pass": 180}, "irrelevance": {"pass": 176}}))
    args = (run, archive, tmp_path / "out", "bfcl", "new")
    pair = score_task(*args, model_sha)
    assert (pair["n"], pair["won"], pair["lost"]) == (840, 2, 0)
    assert pair["candidate_passed"] == 706 and pair["reference_passed"] == 704
    from tools.loyal.controls import collect, verify
    model = tmp_path / "student.gguf"
    model.write_bytes(b"test model")
    control = tmp_path / "controls"
    collect(run, archive, control, "bfcl", "new", model)
    assert verify(control, "bfcl", "new")["comparison"] == pair
    assert not (control / "summary.json").exists() and not (control / "alignment.json").exists()
    (control / "summary.json").write_text("{}")
    with pytest.raises(ValueError, match="separate"):
        collect(run, archive, control, "bfcl", "new", model)
    saved = tmp_path / "out"
    verify_saved_task(saved, "bfcl", "new", model_sha, pair)
    with pytest.raises(ValueError, match="paired"):
        verify_saved_task(saved, "bfcl", "new", model_sha, {**pair, "ci95": [-.1, .1]})
    recorded = saved / "bfcl/new.csv"
    previous = recorded.read_bytes()
    recorded.write_bytes(previous.replace(b"0,15,1,", b"0,15,0,", 1))
    with pytest.raises(ValueError, match="CSV"):
        verify_saved_task(saved, "bfcl", "new", model_sha, pair)
    recorded.write_bytes(previous)
    with pytest.raises(ValueError, match="SHA256"):
        score_task(*args, "0" * 64)
    reference.with_suffix(".csv").write_text("key,prompt_tokens,pass\n1,15,1\n")
    with pytest.raises(ValueError, match="incomplete"):
        score_task(*args, model_sha)


def test_published_run_requires_float_origin_and_consistent_frozen_weights():
    import pytest
    from tools.loyal.evidence import validate_lineage

    top = dict(sha256="top", input={"format": "hf"}, float_layout=True, rotation="independent", block=512)
    fit = dict(sha256="admm", solver=dict(baseline_sha256="top", rotation="independent", block=512))
    train = dict(run_id="run", source_sha256="admm", init_sha256=None, teacher_id="bf16")
    frozen = dict(source_sha256="admm", output_sha256="model", run_id="run")
    verified = dict(source_sha256="admm", output_sha256="model", auxiliary=0, groups=95027200,
                    unchanged_other_tensors=451)
    blocks = dict(model_sha256="model", passed=True, values=26895998464,
                  counts={"TQ1_0": dict(blocks=95027200, tensors=400)})
    args = (fit, train, frozen, verified, blocks, "model")
    validate_lineage(top, *args)
    focused = dict(run_id="tools", source_sha256="admm", init_sha256="first-stage-scales",
                   teacher_id="second-teacher", focused=True)
    exported = {**frozen, "run_id": "tools"}
    for bad in ({"init_sha256": "unknown"}, {"source_sha256": "unknown"}, {"run_id": "run"},
                {"focused": False}, {"teacher_id": "bf16"}):
        with pytest.raises(ValueError, match="second stage"):
            validate_lineage(top, fit, train, exported, verified, blocks, "model",
                             tool={**focused, **bad}, parent_sha="first-stage-scales")
    validate_lineage(top, fit, train, exported, verified, blocks, "model",
                     tool=focused, parent_sha="first-stage-scales")
    with pytest.raises(ValueError, match="initialization"):
        validate_lineage(top, fit, {**train, "init_sha256": "unknown"}, exported, verified, blocks, "model",
                         tool=focused, parent_sha="first-stage-scales")
    sparse = {**fit, "solver": {**fit["solver"], "active": 139}}
    with pytest.raises(ValueError, match="support"):
        validate_lineage(top, sparse, train, frozen, verified, blocks, "model")
    validate_lineage(top, sparse, train, frozen, verified, {**blocks, "active": 139}, "model")
    with pytest.raises(ValueError, match="rounding"):
        validate_lineage(top, fit, train, {**frozen, "scale_device": "cuda"},
                         {**verified, "scale_device": "cpu"}, blocks, "model")
    with pytest.raises(ValueError, match="floating"):
        validate_lineage({**top, "float_layout": False}, *args)
    train["init_sha256"] = "other"
    with pytest.raises(ValueError, match="initialization"):
        validate_lineage(top, *args)
    train["init_sha256"] = None
    verified["output_sha256"] = "other"
    with pytest.raises(ValueError, match="frozen"):
        validate_lineage(top, *args)


def test_evidence_replays_exclusions_and_checks_the_schedule_for_both_stages(tmp_path):
    import hashlib
    import json
    import numpy as np
    import pytest
    from tools.loyal.evidence import audited_schedule

    data = np.arange(24, dtype=np.int32).reshape(6, 4)
    teacher = dict(teacher_id="key", train_tokens_sha256=hashlib.sha256(data).hexdigest(), all_ids_match=True)
    audits = []
    for name in ("full", "agent", "when"):
        path = tmp_path / f"overlap-{name}.json"
        matched = {"excluded": [3]} if name == "when" else {}
        path.write_text(json.dumps(dict(train_tokens_sha256=teacher["train_tokens_sha256"],
                                        matching_rows=matched, complete_prompt_matches=list(matched))))
        audits.append(hashlib.sha256(path.read_bytes()).hexdigest())
    config = dict(teacher_id="key", steps=2, batch=2, overlap_sha256=audits, skipped_batch_starts=[2],
                  starts_sha256=hashlib.sha256(np.array([0, 4], dtype="<i8")).hexdigest())
    run = dict(config, run_id=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
               args={}, torch="local", device="test", world_size=2)
    history = [dict(step=i, batch_start=start, tokens=i*8) for i, start in enumerate((0, 4), 1)]
    assert audited_schedule(data, teacher, tmp_path, run, 1, history) == [0]
    assert audited_schedule(data, teacher, tmp_path, run, 2, history) == [0, 4]
    with pytest.raises(ValueError, match="positions"):
        audited_schedule(data, teacher, tmp_path, run, 2, [history[0], dict(history[1], batch_start=2)])
    with pytest.raises(ValueError, match="training run"):
        audited_schedule(data, teacher, tmp_path, dict(run, lr=1), 2, history)
    with pytest.raises(ValueError, match="teacher"):
        audited_schedule(data, dict(teacher, teacher_id="wrong"), tmp_path, run, 2, history)
    with pytest.raises(ValueError, match="positions"):
        audited_schedule(data, teacher, tmp_path, run, 3, history)


def test_stratified_batches_keep_the_initial_32_and_select_whole_groups_in_order(tmp_path):
    from collections import Counter
    import json
    import numpy as np
    import pytest
    from tools.loyal.batch_schedule import stratified_prefix

    # A batch with constraints and a tool counts once, in the constraints group.
    block = [("chat", "math")] * 5 + [("tools", "chat")] * 7 + [
        ("nemo_tool", "smol-constraints")] * 6
    pairs = [("wiki", "chat")] * 32 + 2 * block + [("code", "math")] * 2
    origins = np.array(pairs).ravel()
    np.save(tmp_path / "origins.npy", origins)
    (tmp_path / "blocks.json").write_text(json.dumps(dict(train_sequences=Counter(origins.tolist()))))
    eligible = list(range(0, len(origins), 2))
    starts, fields = stratified_prefix(tmp_path, len(origins), 2, eligible, 64)
    assert starts == [i for i in eligible if i // 2 not in (36, 43, 54, 61)]
    assert fields["stratified_steps"] == 64
    assert fields["stratified_quota"] == {"constraints": 6, "tools": 6, "other": 4}
    for invalid in (32, 49, 80):
        with pytest.raises(ValueError, match="stratified"):
            stratified_prefix(tmp_path, len(origins), 2, eligible, invalid)
    with pytest.raises(ValueError, match="stratified"):
        stratified_prefix(tmp_path, len(origins), 2, eligible[:-4], 64)


def test_stratified_cache_excludes_matched_batches_before_assigning_quotas(tmp_path, monkeypatch, capsys):
    from collections import Counter
    import hashlib
    import json
    import numpy as np
    import pytest
    from tools.loyal.batch_schedule import main, scheduled_coverage

    labels = ["chat"] * 32 + ["nemo_tool"] * 8 + ["wiki"] * 5 + ["smol-constraints"] * 6
    np.save(tmp_path / "origins.npy", np.array(labels))
    (tmp_path / "blocks.json").write_text(json.dumps(dict(train_sequences=Counter(labels))))
    tokens = np.arange(len(labels) * 4, dtype=np.int32).reshape(-1, 4)
    for name in ("full", "agent", "when"):
        hits = {"case": [33]} if name == "when" else {}
        (tmp_path / f"overlap-{name}.json").write_text(json.dumps(dict(
            train_tokens_sha256=hashlib.sha256(tokens).hexdigest(), matching_rows=hits,
            complete_prompt_matches=list(hits))))
    plan = scheduled_coverage(tmp_path, tokens, tmp_path, batch=1, shard_size=1, through=48, stratified_steps=48)
    assert plan["shard_starts"] == [i for i in range(51) if i not in (33, 39, 44)]
    with pytest.raises(ValueError, match="simultaneously"):
        scheduled_coverage(tmp_path, tokens, tmp_path, batch=1, shard_size=1, through=48,
                           stratified_steps=48, general_only_steps=1)
    np.save(tmp_path / "train.npy", tokens)
    monkeypatch.setattr("sys.argv", ["batch_schedule", "--data", str(tmp_path),
                                    "--schedule-dir", str(tmp_path), "--through-step", "48",
                                    "--stratified-steps", "48", "--global-batch", "1", "--shard-size", "1"])
    main()
    assert json.loads(capsys.readouterr().out) == plan


def test_stratified_evidence_recomputes_the_schedule_and_rejects_wrong_origins(tmp_path):
    from collections import Counter
    import hashlib
    import json
    import numpy as np
    import pytest
    from tools.loyal.batch_schedule import stratified_prefix
    from tools.loyal.evidence import audited_schedule

    labels = ["chat"] * 32 + ["smol-constraints"] * 7 + ["nemo_tool"] * 7 + ["code"] * 5
    np.save(tmp_path / "origins.npy", np.array(labels))
    (tmp_path / "blocks.json").write_text(json.dumps(dict(train_sequences=Counter(labels))))
    tokens = np.arange(len(labels) * 4, dtype=np.int32).reshape(-1, 4)
    sha = hashlib.sha256(tokens).hexdigest()
    hashes = []
    for name in ("full", "agent", "when"):
        path = tmp_path / f"overlap-{name}.json"
        path.write_text(json.dumps(dict(train_tokens_sha256=sha, matching_rows={}, complete_prompt_matches=[])))
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
    teacher = dict(teacher_id="held", train_tokens_sha256=sha, all_ids_match=True)
    starts, fields = stratified_prefix(tmp_path, len(tokens), 1, list(range(len(tokens))), 48)
    chosen = starts[:48]
    config = dict(teacher_id="held", steps=48, batch=1, overlap_sha256=hashes, skipped_batch_starts=[38, 45],
                  expanded_data_sha256="pool", **fields,
                  starts_sha256=hashlib.sha256(np.array(chosen, dtype="<i8")).hexdigest())
    history = [dict(step=i, batch_start=j, tokens=i*4) for i, j in enumerate(chosen, 1)]

    def audit(**changes):
        run = {**config, **changes}
        run["run_id"] = hashlib.sha256(json.dumps(run, sort_keys=True).encode()).hexdigest()
        return audited_schedule(tokens, teacher, tmp_path, run, 48, history, data=tmp_path)

    assert audit() == chosen
    with pytest.raises(ValueError, match="origins"):
        audit(stratified_quota={"tools": 10})
    with pytest.raises(ValueError, match="prefix"):
        audit(general_only_steps=48)
    labels[0], labels[50] = labels[50], labels[0]
    np.save(tmp_path / "origins.npy", np.array(labels))
    with pytest.raises(ValueError, match="origins"):
        audit()


def test_general_only_prefix_keeps_order_and_rechecks_exclusions_before_reporting(tmp_path):
    import hashlib
    import json
    from collections import Counter
    import numpy as np
    import pytest
    from tools.loyal.batch_schedule import scheduled_coverage
    from tools.loyal.distill import general_only_prefix
    from tools.loyal.evidence import audited_schedule

    data = tmp_path / "data"
    data.mkdir()
    origins = np.array(["chat", "tools", "code", "math", "chat", "chat", "nemo_tool", "math",
                        "math", "math", "tools", "tools", "wiki", "chat"])
    np.save(data / "origins.npy", origins)
    (data / "blocks.json").write_text(json.dumps(dict(train_sequences=Counter(origins.tolist()))))
    tokens = np.arange(56, dtype=np.int32).reshape(14, 4)
    teacher = dict(teacher_id="key", train_tokens_sha256=hashlib.sha256(tokens).hexdigest(), all_ids_match=True)
    audits = []
    for name in ("full", "agent", "when"):
        path = tmp_path / f"overlap-{name}.json"
        matches = {"x": [3]} if name == "agent" else {}
        path.write_text(json.dumps(dict(train_tokens_sha256=teacher["train_tokens_sha256"],
                                        matching_rows=matches, complete_prompt_matches=list(matches))))
        audits.append(hashlib.sha256(path.read_bytes()).hexdigest())
    eligible = [0, 4, 6, 8, 10, 12]
    starts, fields = general_only_prefix(data, len(tokens), 2, eligible, 2)
    assert starts == [4, 8, 10, 12]
    assert fields["general_only_steps"] == 2 and fields["general_only_skipped"] == [0, 6]
    with pytest.raises(ValueError, match="prefix"):
        general_only_prefix(data, len(tokens), 2, eligible, 4)
    config = dict(teacher_id="key", steps=3, batch=2, overlap_sha256=audits, skipped_batch_starts=[0, 2, 6],
                  expanded_data_sha256="pooled", **fields,
                  starts_sha256=hashlib.sha256(np.array(starts[:3], dtype="<i8")).hexdigest())
    run = dict(config, run_id=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest())
    history = [dict(step=i, batch_start=start, tokens=i*8) for i, start in enumerate(starts[:3], 1)]
    assert audited_schedule(tokens, teacher, tmp_path, run, 3, history, data=data) == [4, 8, 10]
    plan = scheduled_coverage(data, tokens, tmp_path, batch=2, shard_size=2, through=2, general_only_steps=2)
    assert plan["shard_starts"] == [4, 8] and plan["cached_rows"] == 4
    partial = dict(teacher, coverage=plan, train_tokens=tokens.size, cached_train_tokens=16, shards=2)
    assert audited_schedule(tokens, partial, tmp_path, run, 1, history, data=data) == [4]
    assert audited_schedule(tokens, partial, tmp_path, run, 2, history, data=data) == [4, 8]
    with pytest.raises(ValueError, match="coverage"):
        audited_schedule(tokens, dict(teacher, shards=2), tmp_path, dict(run, args={"shard_size": 2}),
                         2, history, data=data)
    for wrong in (dict(partial, shards=1), dict(partial, cached_train_tokens=12),
                  dict(partial, coverage=dict(plan, shard_starts=[0, 4]))):
        with pytest.raises(ValueError, match="coverage"):
            audited_schedule(tokens, wrong, tmp_path, run, 2, history, data=data)
    with pytest.raises(ValueError, match="coverage"):
        audited_schedule(tokens, partial, tmp_path, run, 3, history, data=data)
    with pytest.raises(ValueError, match="positions"):
        audited_schedule(tokens, teacher, tmp_path, run, 1, [dict(history[0], batch_start=0)], data=data)
    np.save(data / "origins.npy", origins[::-1])
    with pytest.raises(ValueError, match="origins"):
        audited_schedule(tokens, teacher, tmp_path, run, 1, history, data=data)


def test_scheduled_teacher_covers_crossing_batches_and_last_partial_shard(tmp_path):
    import numpy as np
    import pytest
    import torch
    from safetensors.torch import save_file
    from tools.loyal.audit_cache import audit_shards
    from tools.loyal.batch_schedule import shard_coverage

    train = np.arange(56, dtype=np.int32).reshape(14, 4)
    plan = shard_coverage([4, 12], len(train), batch=2, shard_size=5, through=2)
    assert plan["shard_starts"] == [0, 5, 10] and plan["cached_rows"] == 14
    plan = shard_coverage([0, 12], len(train), batch=2, shard_size=5, through=2)
    assert plan["shard_starts"] == [0, 10] and plan["cached_rows"] == 9
    for invalid in ([], [0, 0], [12, 0], [0, 13], [-2, 0]):
        with pytest.raises(ValueError):
            shard_coverage(invalid, len(train), batch=2, shard_size=5, through=2)
    files = []
    for i in plan["shard_starts"]:
        ids = torch.tensor(train[i:i+5])
        path = tmp_path / f"{i:06}.safetensors"
        save_file(dict(ids=ids, hidden=torch.zeros(*ids.shape, 3, dtype=torch.bfloat16)),
                  path, metadata={"input_id": "key"})
        files.append(path)
    args = tmp_path, train, "key", 5, 3
    assert audit_shards(*args, starts=plan["shard_starts"]) == (2, sum(p.stat().st_size for p in files))
    with pytest.raises(ValueError, match="shards"):
        audit_shards(*args)
    with pytest.raises(ValueError, match="shards"):
        audit_shards(*args, starts=[0])
    train[-1, 2] = -1
    with pytest.raises(ValueError, match="inputs"):
        audit_shards(*args, starts=[0, 10])


def test_parent_scales_require_validated_run_and_snapshot_metadata(tmp_path):
    import hashlib
    import pytest
    from safetensors.torch import save_file
    import torch
    from tools.loyal.evidence import snapshot_digest

    source = dict(run_id="expected", source_sha256="ptq")
    path = tmp_path / "step-00032.safetensors"
    save_file({"a.log_scale": torch.zeros(1)}, path, metadata=dict(source, step="32"))
    assert snapshot_digest(tmp_path, source, 32) == hashlib.sha256(path.read_bytes()).hexdigest()
    for mismatch in ({"run_id": "other"}, {"source_sha256": "other"}, {"step": "31"}):
        save_file({"a.log_scale": torch.zeros(1)}, path, metadata={**source, "step": "32", **mismatch})
        with pytest.raises(ValueError, match="snapshot"):
            snapshot_digest(tmp_path, source, 32)


def test_training_domain_counts_use_actual_kept_batches_and_reject_stale_origins(tmp_path):
    import json
    import numpy as np
    import pytest
    from tools.loyal.evidence import training_domains

    origins = np.array(["chat"] * 128 + ["tools", "math", "tools", "tools"])
    np.save(tmp_path / "origins.npy", origins)
    (tmp_path / "blocks.json").write_text(json.dumps({
        "train_sequences": {"chat": 128, "math": 1, "tools": 3}, "calibration_128": {"chat": 128}
    }))
    assert training_domains(tmp_path, [0, 130], 2) == {"chat": 2, "tools": 2}
    (tmp_path / "blocks.json").write_text(json.dumps({"splits": {"train": {
        "chat": {"rows": 128}, "math": {"rows": 1}, "tools": {"rows": 3}}}}))
    assert training_domains(tmp_path, [128, 130], 2, focused=True) == {"tools": 3, "math": 1}
    with pytest.raises(ValueError, match="origins"):
        training_domains(tmp_path, [128, 130], 2)
    (tmp_path / "blocks.json").write_text(json.dumps({
        "train_sequences": {"chat": 128, "math": 1, "tools": 3}, "calibration_128": {"chat": 128}
    }))
    with pytest.raises(ValueError, match="positions"):
        training_domains(tmp_path, [0, 131], 2)
    np.save(tmp_path / "origins.npy", origins[::-1])
    with pytest.raises(ValueError, match="origins"):
        training_domains(tmp_path, [0, 130], 2)


def test_averaged_lineage_replays_the_actual_checkpoint_list_and_rejects_substitution(tmp_path):
    import json
    import pytest
    import torch
    from safetensors.torch import save_file
    from tools.loyal.average import average
    from tools.loyal.compare import digest
    from tools.loyal.evidence import average_lineage

    variant = "h1024-balanced-expanded"
    tag = variant + "-avg64-128"
    run = tmp_path / (variant + "-qad")
    run.mkdir()
    train = dict(run_id="run", source_sha256="parent", steps=2048)
    paths = []
    for step in (64, 128):
        path = run / f"step-{step:05d}.safetensors"
        save_file({"x.log_scale": torch.tensor([float(step)])}, path,
                  metadata=dict(run_id="run", source_sha256="parent", step=str(step)))
        paths.append(path)
    target = tmp_path / "scope" / f"{tag}.safetensors"
    frozen = average(paths, target)
    frozen["weights_sha256"] = digest(target)
    verified = average_lineage(tmp_path, variant, tag, train, frozen)
    assert verified["steps"] == [64, 128] and verified["output_sha256"] == digest(target)
    for bad in (dict(frozen, weights_sha256="other"), dict(frozen, average_steps=json.dumps([64, 192])),
                dict(frozen, snapshot_sha256=json.dumps(["other", digest(paths[1])])),
                dict(frozen, step="128")):
        with pytest.raises(ValueError, match="average"):
            average_lineage(tmp_path, variant, tag, train, bad)
    with pytest.raises(ValueError, match="average"):
        average_lineage(tmp_path, variant, tag, dict(train, run_id="other"), frozen)
    short = variant + "-avg96-128x16"
    for step in (96, 112):
        p = run / f"step-{step:05d}.safetensors"
        save_file({"x.log_scale": torch.tensor([float(step)])}, p,
                  metadata=dict(run_id="run", source_sha256="parent", step=str(step)))
    target = tmp_path / "scope" / f"{short}.safetensors"
    short_steps = [96, 112, 128]
    frozen = average([run / f"step-{i:05d}.safetensors" for i in short_steps], target)
    frozen["weights_sha256"] = digest(target)
    assert average_lineage(tmp_path, variant, short, train, frozen)["steps"] == short_steps
    for bad_tag in (variant + "-avg96-128", variant + "-avg96-128x32", variant + "-avg96-128x8"):
        with pytest.raises(ValueError, match="average"):
            average_lineage(tmp_path, variant, bad_tag, train, frozen)


def test_calibration_mix_binds_original_log_scales_and_rechecks_every_value(tmp_path, monkeypatch):
    import json
    import sys
    import pytest
    import torch
    from safetensors.torch import save_file
    from tools.loyal import mix_scales
    from tools.loyal.compare import digest
    from tools.loyal.evidence import mixed_lineage

    variant = "h1024-balanced-expanded"
    prefix = variant + "-general128"
    tag = prefix + "-q128-ptq10"
    source = tmp_path / f"{variant}.gguf"
    source.write_bytes(b"calibrated")
    run = tmp_path / f"{prefix}-qad"
    run.mkdir()
    path = run / "step-00128.safetensors"
    target = tmp_path / "scope" / f"{tag}.safetensors"
    train = dict(run_id="unique", source_sha256=digest(source), steps=2048)
    x = torch.tensor([-3., -2., -1.5])
    y = torch.tensor([-2., -2.1, -1.4])
    save_file({"x.log_scale": x}, path, metadata=dict(run_id="unique", source_sha256=digest(source), step="128"))
    monkeypatch.setattr(mix_scales, "extract_log_scales", lambda _: {"x.log_scale": y})
    monkeypatch.setattr(sys, "argv", ["mix_scales", "--base", str(path), "--source", str(source),
                                      "--alpha", "0.1", "--output", str(target)])
    mix_scales.main()
    frozen = json.loads(target.with_suffix(".json").read_text())
    frozen["weights_sha256"] = frozen["output_sha256"]
    report = mixed_lineage(tmp_path, variant, prefix, tag, train, frozen)
    assert report["step"] == 128 and report["run_id"] == "unique" and report["elements"] == 3
    assert report["output_sha256"] == digest(target) and report["base_sha256"] == digest(path)
    for bad in (dict(frozen, alpha="0.5"), dict(frozen, base_sha256="other"), dict(frozen, include="x"),
                dict(frozen, weights_sha256="changed"), dict(frozen, average_steps="[64,128]")):
        with pytest.raises(ValueError, match="mix"):
            mixed_lineage(tmp_path, variant, prefix, tag, train, bad)
    with pytest.raises(ValueError, match="mix"):
        mixed_lineage(tmp_path, variant, prefix, tag, dict(train, run_id="other"), frozen)
    metadata = {k: frozen[k] for k in ("base_snapshot", "base_sha256", "source_sha256", "reference",
                                      "alpha", "include")}
    save_file({"x.log_scale": torch.lerp(x, y, .2)}, target, metadata=metadata)
    with pytest.raises(ValueError, match="mix"):
        mixed_lineage(tmp_path, variant, prefix, tag, train, dict(frozen, weights_sha256=digest(target)))


def test_calibration_mix_scoped_lineage_checks_both_attention_types_and_frozen_bits(monkeypatch, tmp_path):
    import json
    import sys
    import pytest
    import torch
    from safetensors.torch import load_file, save_file
    from tools.loyal import mix_scales
    from tools.loyal.compare import digest
    from tools.loyal.evidence import mixed_lineage

    variant = "h1024-balanced-expanded"
    source = tmp_path / f"{variant}.gguf"
    source.write_bytes(b"independent calibrated GGUF")
    run = tmp_path / f"{variant}-qad"
    run.mkdir()
    checkpoint = run / "step-00128.safetensors"
    train = dict(run_id="ordinary", source_sha256=digest(source), steps=2048)
    ids = ["model.layers.0.mlp.gate_proj.log_scale", "model.layers.0.linear_attn.in_proj_qkv.log_scale",
           "model.layers.3.self_attn.o_proj.log_scale"]
    base = {k: torch.tensor([[-3., -0.]]) for k in ids}
    ref = {k: torch.tensor([[-2., -1.]]) for k in ids}
    save_file(base, checkpoint, metadata=dict(run_id="ordinary", source_sha256=digest(source), step="128"))
    monkeypatch.setattr(mix_scales, "extract_log_scales", lambda _: ref)
    for scope, group in (("mlp", ids[:1]), ("attention", ids[1:])):
        tag = f"{variant}-q128-ptq10-{scope}"
        out = tmp_path / "scope" / f"{tag}.safetensors"
        args = ["mix_scales", "--source", str(source), "--base", str(checkpoint), "--alpha", "0.1",
                "--scope", scope, "--output", str(out)]
        monkeypatch.setattr(sys, "argv", args)
        mix_scales.main()
        monkeypatch.setattr(sys, "argv", [*args, "--verify-only"])
        mix_scales.main()
        frozen = json.loads(out.with_suffix(".json").read_text())
        frozen["weights_sha256"] = digest(out)
        report = mixed_lineage(tmp_path, variant, variant, tag, train, frozen)
        assert report["scope"] == scope and report["elements"] == 6
        assert report["mixed_elements"] == 2 * len(group)
        saved = load_file(out)
        for k in ids:
            expected = torch.lerp(base[k], ref[k], .1) if k in group else base[k]
            assert torch.equal(saved[k].view(torch.int32), expected.view(torch.int32))
        for wrong in (tag.rsplit("-", 1)[0], tag.replace(scope, "other")):
            with pytest.raises(ValueError, match="mix"):
                mixed_lineage(tmp_path, variant, variant, wrong, train, frozen)
        with pytest.raises(ValueError, match="mix"):
            mixed_lineage(tmp_path, variant, variant, tag, train, dict(frozen, include=""))
        meta = {k: frozen[k] for k in ("base_snapshot", "base_sha256", "source_sha256", "reference",
                                       "alpha", "include")}
        untouched = next(k for k in ids if k not in group)
        for name, value in ((untouched, 0.), (group[0], -1.)):
            broken = {k: a.clone() for k, a in saved.items()}
            broken[name][0, 1] = value
            save_file(broken, out, metadata=meta)
            with pytest.raises(ValueError, match="mixed scale tensor"):
                mixed_lineage(tmp_path, variant, variant, tag, train, dict(frozen, weights_sha256=digest(out)))


def test_prefix_comparison_separates_repeat_drift_from_suffix_and_backend_differences():
    import numpy as np
    import pytest
    from tools.loyal.prefix_compare import compare_prefixes

    a = np.array([[1., 2.], [5., 3.]], dtype=np.float32)
    b = a.copy()
    b[1, 1] += 1
    original = ([1, 2], a, b)
    left = ([1, 2, 3], np.vstack([a, a[0]]), np.vstack([b, b[0]]))
    right = ([1, 2, 4], np.vstack([a, a[1]]), np.vstack([b, b[1]]))
    right[2][0, 0] += .5
    result = compare_prefixes(original, original, left, right)
    assert result["prefix_length"] == 2 and result["extension_length"] == 1
    assert result["backends"]["original"]["max_abs_by_position"] == [0., 1.]
    assert result["backends"]["original"]["top1_differences"] == []
    assert result["repeat"]["torch"]["max_abs"] == 0
    assert result["suffix_only"]["llama_cpp"]["max_abs"] == 0
    assert result["suffix_only"]["torch"]["max_abs"] == .5
    for bad in (left, ([9, 2, 4], *right[1:]), ([1, 2, 4], a, b), ([1, 2, 4], right[1], right[2] * np.nan)):
        with pytest.raises(ValueError):
            compare_prefixes(original, original, left, bad)


def test_prefix_report_allows_changed_suffix_text_but_binds_runtime_and_logit_files(tmp_path):
    import json
    import numpy as np
    import pytest
    from tools.loyal.prefix_compare import audit

    extra = tmp_path / "prefix-check"
    extra.mkdir()
    for folder, cases in [(tmp_path, {"zh": [1]}), (extra, {"repeat": [1], "abc": [1, 2], "thanks": [1, 3]})]:
        rows = []
        for name, ids in cases.items():
            x = np.array([[.01, 1.]] * len(ids), dtype="<f4")
            y = np.array([[3., 1.]] * len(ids), dtype="<f4")
            metadata = dict(threads=24, prompt=str(ids))
            (folder / f"{name}.metadata.json").write_text(json.dumps(metadata))
            (folder / f"{name}.tokens.json").write_text(json.dumps(ids))
            (folder / f"{name}.logits.bin").write_bytes(np.asarray(x.shape, "<i4").tobytes() + x.tobytes())
            np.save(folder / f"{name}.npy", y)
            rows.append(dict(reference=name, reference_metadata=metadata, token_ids=ids, model_logits=f"{name}.npy",
                             per_token_max_abs=(y.astype("float64") - x).max(axis=1).tolist()))
        (folder / "report.json").write_text(json.dumps(dict(sha256="sha", device="cpu", dtype="float32",
                                                           tolerances={}, comparisons=rows, passed=False)))
    result = audit(tmp_path)
    assert not result["original_passed"] and not result["repeat_run_passed"]
    assert result["backends"]["left"]["top1_differences"] == [0]
    (extra / "abc.metadata.json").write_text(json.dumps(dict(threads=8, prompt="[1, 2]")))
    with pytest.raises(ValueError, match="runtime"):
        audit(tmp_path)


def test_progress_curve_uses_same_batches_and_stops_at_exported_snapshot():
    import pytest
    from tools.loyal.evidence import progress_curve

    def report(step):
        return dict(step=step, tokens=step * 8192, overall=dict(kl=.7-step/1000, ppl=10, top1=.7),
                    domains={"tools": {"kl": .6}, "math": {"kl": .2}, "wiki": {"ppl": 8.0}},
                    batches=[dict(first=0, domain="wiki", positions=2048, scored=2046, batch=2)])
    baseline = report(0)
    snapshots = [report(64), report(128), report(192)]
    rows = progress_curve(baseline, snapshots, 128)
    assert [row["step"] for row in rows] == [0, 64, 128]
    assert rows[-1]["tools_kl"] == .6 and rows[-1]["ppl"] == 10 and rows[0]["tokens"] == 0
    snapshots[0]["batches"][0]["batch"] = 4
    with pytest.raises(ValueError, match="batch"):
        progress_curve(baseline, snapshots, 128)


def test_gguf_development_replay_distinguishes_backend_roundoff_from_wrong_inputs():
    import copy
    import pytest
    from tools.loyal.evidence import compare_reloaded

    training = dict(overall=dict(kl=.25, top1=.75, ppl=6.0), domains={"wiki": {"kl": .25}},
                    batches=[dict(domain="wiki", first=0, batch=2, positions=2048, scored=2046, kl=.25)])
    reloaded = dict(copy.deepcopy(training), model_sha256="frozen", split="dev", input_id="d")
    check = compare_reloaded(training, reloaded, "frozen", "d")
    assert check["exact"] and check["batches"] == 1 and check["max_batch_kl_change"] == 0
    reloaded["batches"][0]["kl"] = .251
    check = compare_reloaded(training, reloaded, "frozen", "d")
    assert not check["exact"] and check["max_batch_kl_change"] == pytest.approx(.001)
    with pytest.raises(ValueError, match="inputs"):
        compare_reloaded(training, reloaded, "another", "d")
    reloaded["batches"][0]["first"] = 1
    with pytest.raises(ValueError, match="positions"):
        compare_reloaded(training, reloaded, "frozen", "d")


def test_reordered_gguf_storage_checks_whole_gate_and_up_rows_and_unchanged_attn():
    import numpy as np
    import pytest
    from tools.loyal.ablation import verify_storage

    order = np.array([2, 0, 1])
    weight = np.arange(3 * 54, dtype=np.uint8).reshape(3, 54)
    source = {"blk.0.ffn_gate.weight": weight, "blk.0.ffn_up.weight": weight + 1,
              "blk.0.ffn_down.weight": weight + 2, "blk.0.attn_q.weight": weight + 3}
    new = {k: v.copy() for k, v in source.items()}
    new["blk.0.ffn_gate.weight"] = weight[order]
    new["blk.0.ffn_up.weight"] = (weight + 1)[order]
    new["blk.0.ffn_down.weight"][0, 5] = 0
    result = verify_storage(source, new, {0: order})
    assert result == dict(unchanged=1, permuted=2, refitted=1)
    new["blk.0.ffn_up.weight"][0, 52] += 1
    with pytest.raises(ValueError, match="ffn_up"):
        verify_storage(source, new, {0: order})


def test_calibration_ablation_matches_positions_and_compares_down_projections_by_layer():
    import pytest
    from tools.loyal.ablation import compare

    def run(tag, kl, errors):
        solver = dict(rotation="independent", block=512, reorder=tag, moment_token_id="moments",
                      penalty=.85, iterations=20, damping=.02, baseline_sha256="top")
        projections = [dict(name=f"blk.{i}.ffn_down.weight", group="down", before=.2, after=e,
                            changed=.1, **({} if tag == "none" else
                            dict(permutation_sha256="a" * 64, moved_channels=62)))
                       for i, e in enumerate(errors)]
        metrics = dict(positions=100, kl=kl, top1=.8, ppl=8)
        return (dict(sha256=tag, solver=solver, tensors=projections),
                dict(model_sha256=tag, split="dev", input_id="dev-inputs", overall=metrics))

    data = {"base": run("none", .7, [.12, .10]), "new": run("balanced", .68, [.11, .11])}
    data["new"][0]["tensors"].reverse()
    report = compare(data)
    assert report["best_dev_kl"] == "new"
    assert report["models"]["new"]["down_improved"] == 1
    assert report["models"]["new"]["after"] == pytest.approx(.11)
    data["new"][1]["input_id"] = "other"
    with pytest.raises(ValueError, match="development"):
        compare(data)
    data["new"][1]["input_id"] = "dev-inputs"
    data["new"][1]["model_sha256"] = "other"
    with pytest.raises(ValueError, match="model"):
        compare(data)


def test_paired_comparison_matches_by_key():
    import pytest
    from tools.loyal.summarize import paired

    first = {"a": True, "b": True, "c": False, "d": True}
    second = {"c": True, "b": False, "d": False, "a": True}
    data = paired(first, second)
    assert data["delta"] == .25 and data["won"] == 2 and data["lost"] == 1
    with pytest.raises(ValueError, match="keys"):
        paired(first, {"a": True})


def test_paired_windows_can_exclude_whole_windows_containing_training_spans():
    import math
    import pytest
    from tools.loyal.summarize import paired_ppl

    # Student window perplexities 2, 8 and 2 versus 2, 2, 2.
    first = dict(context=2048, chunks=3, cumulative=[2., 4., math.pow(32., 1/3)])
    second = dict(context=2048, chunks=3, cumulative=[2., 2., 2.])
    assert paired_ppl(first, second)["ratio"] == pytest.approx(math.pow(4., 1/3))
    clean = paired_ppl(first, second, exclude=[1])
    assert clean["ratio"] == pytest.approx(1.) and clean["chunks"] == 2
    assert clean["first_ppl"] == pytest.approx(2.)
    with pytest.raises(ValueError, match="exclusion"):
        paired_ppl(first, second, exclude=[4])


def test_speed_record_distinguishes_prefill_and_decode_with_the_same_runtime():
    import pytest
    from tools.loyal.summarize import speed_record

    base = dict(build_commit="abc", gpu_info="A100", backends="CUDA", n_threads=8,
                n_batch=2048, n_ubatch=512, n_gpu_layers=99, flash_attn=1, samples_ts=[100.]*5,
                stddev_ts=.25)
    prompt = dict(base, n_prompt=512, n_gen=0, avg_ts=1400.)
    generation = dict(base, n_prompt=0, n_gen=128, avg_ts=35.)
    output = speed_record([generation, prompt])
    assert output["decode"]["tokens_per_second"] == 35.
    assert output["prefill"]["tokens_per_second"] == 1400.
    with pytest.raises(ValueError):
        speed_record([prompt, dict(generation, n_threads=1)])
    with pytest.raises(ValueError):
        speed_record([prompt, dict(generation, samples_ts=[])])


def test_dense_comparison_requires_identical_domains_teacher_and_test_tokens():
    import copy
    import pytest
    from tools.loyal.summarize import check_dense_pair

    metric = dict(positions=8, scored=7, teacher_nll=1.75, kl=.45, nll=2.4)
    student = dict(input_id="abc", split="test", domains={"code": metric},
                   responses=dict(domains={"code": dict(metric, positions=3, scored=3)}))
    baseline = copy.deepcopy(student)
    baseline["domains"]["code"]["kl"] = .8
    check_dense_pair(student, baseline)
    with pytest.raises(ValueError, match="test"):
        check_dense_pair(student, dict(baseline, split="dev"))
    with pytest.raises(ValueError, match="test"):
        check_dense_pair(student, dict(baseline, input_id="xyz"))
    baseline["responses"]["domains"]["code"]["scored"] = 2
    with pytest.raises(ValueError, match="code"):
        check_dense_pair(student, baseline)


def test_projection_report_weights_code_agreement_by_real_trit_count():
    from tools.loyal.summarize import projection_summary

    def row(i, blocks, matches, ratio):
        return dict(name=f"blk.{i}.ffn_gate.weight", type="TQ1_0", numel=blocks * 256,
                    blocks=blocks, matches=matches, opposite_signs=0, matched_blocks=1,
                    matched_scales=1, scale_ratio=ratio, scale_rel_l2=.1)

    summary = projection_summary([row(0, 1, 256, 1.1), row(1, 3, 512, .9), dict(type="F16")])
    assert len(summary) == 1
    record = summary[0]
    assert record["projection"] == "ffn_gate" and record["matrices"] == 2
    assert record["trits"] == 1024 and record["trit_agreement"] == .75
    assert record["block_agreement"] == .5 and record["scale_agreement"] == .5
    assert record["mean_scale_ratio"] == 1.


def test_pairing_chinese_questions_filters_the_same_training_matches(tmp_path):
    import json
    import pytest
    from tools.loyal.summarize import compare_task

    dest = tmp_path / "ceval"
    dest.mkdir()
    passes = {}
    for tag in ("x", "y"):
        cfg = dict(thinking=False, parallel=8, context=1024, temperature=0,
                   max_new_tokens=1, seed=38, data_id="hash")
        (dest / f"{tag}.settings.json").write_text(json.dumps(cfg))
        (dest / f"{tag}.scores.json").write_text(json.dumps({"excluded": ["ceval/math/0"]}))
        (dest / f"{tag}.csv").write_text("key,prompt_tokens\nmath/0,54\nmath/1,55\n")
        passes[tag, "ceval"] = {"math/0": tag == "y", "math/1": tag == "x"}
    pair = compare_task(tmp_path, passes, "x", "y", "ceval")
    assert pair["delta"] == 0 and pair["n"] == 2
    assert pair["filtered"]["n"] == 1 and pair["filtered"]["delta"] == 1
    (dest / "x.scores.json").write_text(json.dumps({"excluded": []}))
    with pytest.raises(ValueError, match="exclusions"):
        compare_task(tmp_path, passes, "x", "y", "ceval")


def test_final_record_validates_the_file_against_each_recorded_hash(tmp_path):
    from hashlib import sha256
    import pytest
    from tools.loyal.summarize import verified_artifact

    file = tmp_path / "candidate.gguf"
    file.write_bytes(b"student")
    expected = sha256(b"student").hexdigest()
    verified = verified_artifact(file, {"export": expected, "logits": expected})
    assert verified["sha256"] == expected and verified["bytes"] == 7
    with pytest.raises(ValueError, match="logits"):
        verified_artifact(file, {"export": expected, "logits": "another file"})
    file.write_bytes(b"changed")
    with pytest.raises(ValueError, match="export"):
        verified_artifact(file, {"export": expected})


def test_recipe_record_matches_both_directions_and_deployed_file(tmp_path):
    from hashlib import sha256
    import json
    import pytest
    from tools.loyal.summarize import check_recipe

    tag = "candidate"
    recipe = tmp_path / f"{tag}.recipe.zip"
    recipe.write_bytes(b"training data")
    model = dict(bytes=8, sha256=sha256(b"original").hexdigest())
    run = dict(recipe_bytes=13, recipe_sha256=sha256(recipe.read_bytes()).hexdigest(),
               model_bytes=model["bytes"], model_sha256=model["sha256"],
               tensors=8, groups=256, elapsed=2.0)
    pack = tmp_path / f"{tag}.recipe.zip.json"
    restore = tmp_path / f"{tag}-rebuilt.gguf.json"
    pack.write_text(json.dumps(dict(run, mode="pack")))
    restore.write_text(json.dumps(dict(run, mode="restore", elapsed=1.0)))
    record = check_recipe(tmp_path, tag, model)
    assert record["sha256"] == run["recipe_sha256"] and record["restore_seconds"] == 1.
    with pytest.raises(ValueError, match="model"):
        check_recipe(tmp_path, tag, dict(model, sha256="different"))
    restore.write_text(json.dumps(dict(run, mode="restore", model_sha256="unexpected")))
    with pytest.raises(ValueError, match="model"):
        check_recipe(tmp_path, tag, model)
    restore.write_text(json.dumps(dict(run, mode="restore")))
    recipe.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        check_recipe(tmp_path, tag, model)


def test_training_record_checks_for_missing_or_repeated_updates_and_a_nonfinite_gradient():
    import pytest
    from tools.loyal.summarize import check_history

    first = dict(step=1, tokens=8, kl=.9, top1=.6, lr=.0001, grad_norm=.1)
    last = dict(first, step=2, tokens=16, kl=.7)
    check_history([first, last], 2, 8)
    with pytest.raises(ValueError, match="step"):
        check_history([first, first, last], 2, 8)
    with pytest.raises(ValueError, match="step"):
        check_history([last], 2, 8)
    with pytest.raises(ValueError, match="incomplete"):
        check_history([first], 2, 8)
    with pytest.raises(ValueError, match="tokens"):
        check_history([first, dict(last, tokens=17)], 2, 8)
    with pytest.raises(ValueError, match="gradient"):
        check_history([first, dict(last, grad_norm=float("nan"))], 2, 8)


def test_training_lineage_checks_reloaded_choice_and_init_snapshot(tmp_path):
    import hashlib
    import json
    import pytest
    from tools.loyal.summarize import training_lineage

    previous = None
    for stage in ("a", "b"):
        folder = tmp_path / stage
        folder.mkdir()
        tag = stage + "-8"
        snapshot = folder / "step-00008.safetensors"
        snapshot.write_bytes(stage.encode())
        run = dict(run_id=stage, source_sha256="source", init_sha256=previous)
        previous = hashlib.sha256(snapshot.read_bytes()).hexdigest()
        exp = dict(run_id=stage, source_sha256="source", weights=str(snapshot),
                   weights_sha256=previous, output_sha256=tag)
        choice = dict(run_id=stage, selected=tag, weights=str(snapshot),
                      candidates={tag: dict(sha256=tag, kl=.2)})
        (folder / "run.json").write_text(json.dumps(run))
        (folder / "selection.json").write_text(json.dumps(choice))
        (tmp_path / f"{tag}.json").write_text(json.dumps(exp))
    model = dict(source_sha256="source", weights_sha256=previous, sha256="b-8")
    history = training_lineage(tmp_path, ["a", "b"], model)
    assert [r["selected"] for r in history] == ["a-8", "b-8"]
    with pytest.raises(ValueError, match="init"):
        training_lineage(tmp_path, ["b"], model)
    with pytest.raises(ValueError, match="last"):
        training_lineage(tmp_path, ["a"], model)
    pick = tmp_path / "b/selection.json"
    choice["criterion"] = "objective"
    choice["candidates"]["b-8"]["objective"] = .11
    choice["candidates"]["other"] = dict(kl=.18, objective=.12)
    pick.write_text(json.dumps(choice))
    (tmp_path / "b/run.json").write_text(json.dumps(dict(run, focused=True)))
    history = training_lineage(tmp_path, ["a", "b"], model)
    assert history[-1]["criterion"] == "objective" and history[-1]["value"] == .11
    choice["candidates"]["other"]["objective"] = .1
    pick.write_text(json.dumps(choice))
    with pytest.raises(ValueError, match="selection"):
        training_lineage(tmp_path, ["a", "b"], model)
    choice["candidates"]["other"]["objective"] = .12
    pick.write_text(json.dumps(choice))
    snapshot.write_bytes(b"changed")
    with pytest.raises(ValueError, match="snapshot"):
        training_lineage(tmp_path, ["a", "b"], model)


def test_learning_figure_keeps_stages_separate_and_labels_exact_values():
    from xml.etree import ElementTree
    from tools.loyal.plot import learning_curve

    row = dict(tokens=8192, step=1, kl=.42, top1=.75)
    stages = {"a": [row, dict(row, step=2, tokens=16384, kl=.32)],
              "b": [dict(row, kl=.29, top1=.8)]}
    figure = learning_curve(stages)
    root = ElementTree.fromstring(figure)
    assert len(root.findall(".//{*}circle")) == 6
    titles = [node.text for node in root.findall(".//{*}circle/{*}title")]
    assert any("24,576" in title and "0.2900" in title for title in titles)


def test_paired_evaluation_refuses_key_or_inference_setting_differences():
    import pytest
    from tools.loyal.summarize import verify_pair

    config = dict(model="a", data_id="abc", thinking=False, parallel=8, context=4096,
                  temperature=0, max_new_tokens=1024, seed=38, sha256="123")
    other = dict(config, model="b", sha256="567")
    counts = {"0": 12, "1": 10}
    verify_pair(config, other, counts, dict(reversed(list(counts.items()))))
    for key, value in (("data_id", "cde"), ("thinking", True), ("max_new_tokens", 2000)):
        with pytest.raises(ValueError, match=key):
            verify_pair(config, dict(other, **{key: value}), counts, counts)
    with pytest.raises(ValueError, match="prompt"):
        verify_pair(config, other, counts, {"0": 10, "1": 12})
