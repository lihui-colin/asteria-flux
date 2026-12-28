"""Reproduce and verify the Qwen3.8-27B to Loyal-style ternary experiment.

The numerical work remains in the small, independently testable modules under
``tools.loyal``.  This module is the reproducibility entry point.  It supplies
one stable command line, forwards training stages to ``replay.sh`` (the single
canonical stage implementation), runs the three approved validation scopes,
and records the exact inputs and commands used for a run.

Examples from the repository root::

    python -m tools.loyal.reproduce plan --stages independent
    python -m tools.loyal.reproduce train --base /path/to/Qwen3.8-27B \
        --run output/loyal6-replay --stages independent
    python -m tools.loyal.reproduce verify --run output/loyal6-replay \
        --model independent/h512-balanced-q512.gguf --tag h512-balanced-q512
    python -m tools.loyal.reproduce evaluate --run output/loyal6-replay \
        --model independent/h512-balanced-q512.gguf --tag h512-balanced-q512 --tasks valid-full test-full

``plan`` never creates the run directory and is safe to use on a machine that
does not have the checkpoints.  ``train`` and ``evaluate`` stream child output
and fail on the first non-zero command.  Paths in the manifest are absolute so
that a copied log remains unambiguous.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Iterable, Sequence


REPLAY = Path("tools/loyal/replay.sh")
EVALUATE = Path("tools/loyal/evaluate.sh")
TRAIN_STAGES = (
    "runtime", "data", "focus-data", "calibrate", "teacher-a", "scale-a",
    "teacher-b", "extend", "teacher-c", "continue-c", "publish", "teacher-d",
    "focus-d", "agent-publish",
)
ALL_STAGES = TRAIN_STAGES
REPLAY_STAGES = frozenset((*TRAIN_STAGES, "uniform-d", "independent", "inputs", "overlaps",
                           "float", "top", "fit", "distill", "freeze", "verify-model", "verify-dev",
                           "evaluate-model", "accept", "audit-teacher", "evidence", "oracle", "recipe",
                           "tool-inputs", "tool-audit", "tool-teacher", "audit-tool-teacher", "tool-distill",
                           "control-tasks", "recovery", "heldout", "independent-full", "pair-model", "align-model"))
EVALUATION_TASKS = frozenset(
    (
        "tokens", "valid", "valid-full", "test", "test-full", "dense-dev",
        "dense-test", "focus-dev", "focus-test", "samples", "ifeval", "thinking",
        "bfcl", "agent", "agent-sampling", "when", "arc", "ceval", "gsm8k",
        "aime", "retrieval", "smoke", "bench", "batched",
    )
)
DEFAULT_INFERENCE_TASKS = ("valid-full", "test-full", "ifeval", "bfcl", "agent", "gsm8k", "when")
ALIGNMENT_TASKS = ("ifeval", "bfcl", "agent", "gsm8k", "when")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _absolute(root: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (root / path).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_revision(root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _source_records(root: Path) -> dict[str, str]:
    """Hash the code that defines the experiment and its model implementation."""
    paths = [
        root / "pyproject.toml",
        root / "tools/ggml_dequant.cpp",
        root / "tools/llama_reference.cpp",
        root / "tools/qwen3_5/verify_gguf.py",
        *sorted((root / "tools/loyal").glob("*.py")),
        *sorted((root / "tools/loyal").glob("*.sh")),
        *sorted((root / "tools/loyal").glob("*.html")),
        *sorted((root / "asteria_flux").rglob("*.py")),
    ]
    records = {}
    for path in paths:
        if path.is_file():
            records[str(path.relative_to(root))] = _sha256(path)
    return records


@dataclass(frozen=True)
class Config:
    root: Path
    base: Path
    runtime_patch: Path
    run: Path
    cuda_visible_devices: str | None = None
    omp_threads: str = "8"
    rayon_threads: str = "12"

    @property
    def bridge(self) -> Path:
        return self.run / "ggml_dequant.so"

    @property
    def environment(self) -> dict[str, str]:
        env = os.environ.copy()
        env.pop("REF", None)
        env.update(
            {
                "BASE": str(self.base),
                "RUNTIME_PATCH": str(self.runtime_patch),
                "BLOCK": env.get("BLOCK", "512"),
                "TQ_ACTIVE": env.get("TQ_ACTIVE", "172"),
                "REORDER": env.get("REORDER", "balanced"),
                "GENERAL_MIX": env.get("GENERAL_MIX", "initial"),
                "GENERAL_ONLY_STEPS": env.get("GENERAL_ONLY_STEPS", "0"),
                "STRATIFIED_STEPS": env.get("STRATIFIED_STEPS", "0"),
                "GENERAL_EVAL_INTERVAL": env.get("GENERAL_EVAL_INTERVAL", "64"),
                "QAD_MODE": env.get("QAD_MODE", "standard"),
                "CALIBRATION_PERCENT": env.get("CALIBRATION_PERCENT", "0"),
                "CALIBRATION_SCOPE": env.get("CALIBRATION_SCOPE", "all"),
                "AVERAGE_FROM": env.get("AVERAGE_FROM", "0"),
                "AVERAGE_INTERVAL": env.get("AVERAGE_INTERVAL", "64"),
                "TEACHER_CPU_VOCAB": env.get("TEACHER_CPU_VOCAB", "0"),
                "TEACHER_SCOPE": env.get("TEACHER_SCOPE", "full"),
                "FOCUS_TEACHER_SOURCE": env.get("FOCUS_TEACHER_SOURCE", ""),
                "WORK": env.get("WORK", str(self.run / "independent")),
                "STEPS": env.get("STEPS", "512"),
                "SNAPSHOT": env.get("SNAPSHOT", env.get("STEPS", "512")),
                "TOOL_STEPS": env.get("TOOL_STEPS", "0"),
                "TOOL_SNAPSHOT": env.get("TOOL_SNAPSHOT", env.get("TOOL_STEPS", "0")),
                "TOOL_MIX": env.get("TOOL_MIX", "all"),
                "TOOL_LITERALS": env.get("TOOL_LITERALS", "0"),
                "TOOL_LOSS": env.get("TOOL_LOSS", "mixed"),
                "TOOL_TARGET": env.get("TOOL_TARGET", "all"),
                "SCALE_DEVICE": env.get("SCALE_DEVICE", "cuda"),
                "ROTATION": env.get("ROTATION", "independent"),
                "RUN": str(self.run),
                "OMP_NUM_THREADS": self.omp_threads,
                "RAYON_NUM_THREADS": self.rayon_threads,
                "TRITON_DEFAULT_FP_FUSION": "1",
            }
        )
        if self.cuda_visible_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = self.cuda_visible_devices
        return env

    def input_records(self) -> dict[str, object]:
        records: dict[str, object] = {}
        for label, path in (("base", self.base),
                            ("runtime_patch", self.runtime_patch / "llama-cpp-explicit-post.patch")):
            row: dict[str, object] = {"path": str(path)}
            if path.is_file():
                row.update(bytes=path.stat().st_size, sha256=_sha256(path))
            elif path.is_dir():
                row["exists"] = True
            else:
                row["exists"] = False
            records[label] = row
        for name in ("base.sha256", "sources.json"):
            lock = self.root / "experiments/loyal_6gb" / name
            if lock.is_file():
                records[name] = {"path": str(lock), "sha256": _sha256(lock), "bytes": lock.stat().st_size}
        return records


def _config(args: argparse.Namespace, *, require_run: bool = True) -> Config:
    root = _repo_root()
    base = _absolute(root, args.base or os.environ.get("BASE", "data/models/Qwen/Qwen3.8-27B"))
    runtime_patch = _absolute(root, args.runtime_patch or os.environ.get(
        "RUNTIME_PATCH", "data/models/LoyalAI/loyal-6gb/runtime"))
    run = _absolute(root, args.run or os.environ.get("RUN", "output/loyal6-replay"))
    if require_run and run == root:
        raise ValueError("--run must be a separate output directory")
    return Config(
        root=root,
        base=base,
        runtime_patch=runtime_patch,
        run=run,
        cuda_visible_devices=args.cuda_visible_devices
        if args.cuda_visible_devices is not None
        else os.environ.get("CUDA_VISIBLE_DEVICES"),
        omp_threads=str(args.omp_threads),
        rayon_threads=str(args.rayon_threads),
    )


def _stages(values: Iterable[str], *, allow_uniform: bool = True) -> list[str]:
    selected = list(values)
    if "all" in selected:
        selected = [*ALL_STAGES, *(value for value in selected if value != "all")]
    allowed = REPLAY_STAGES if allow_uniform else frozenset(ALL_STAGES)
    unknown = [value for value in selected if value not in allowed]
    if unknown:
        raise ValueError(f"unknown stage(s): {', '.join(unknown)}")
    if not selected:
        raise ValueError("at least one stage is required")
    return selected


def _tasks(values: Iterable[str]) -> list[str]:
    selected = list(values)
    unknown = [value for value in selected if value not in EVALUATION_TASKS]
    if unknown:
        raise ValueError(f"unknown evaluation task(s): {', '.join(unknown)}")
    if not selected:
        raise ValueError("at least one evaluation task is required")
    return selected


def _command_line(command: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in command)


def _run(command: Sequence[str], config: Config, *, dry_run: bool = False) -> str:
    rendered = _command_line(command)
    print(f"$ {rendered}", flush=True)
    if dry_run:
        return rendered
    subprocess.run(command, cwd=config.root, env=config.environment, check=True)
    return rendered


def _manifest(config: Config, *, action: str, commands: Sequence[str], status: str) -> dict[str, object]:
    return {
        "schema": "asteria-flux.loyal-reproduction.v1",
        "action": action,
        "status": status,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository": str(config.root),
        "git_revision": _git_revision(config.root),
        "source_sha256": _source_records(config.root),
        "inputs": config.input_records(),
        "run": str(config.run),
        "command_log": str(config.run / "replay-commands.log")
        if (config.run / "replay-commands.log").is_file()
        else None,
        "environment": {
            key: config.environment[key]
            for key in ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "RAYON_NUM_THREADS",
                        "TRITON_DEFAULT_FP_FUSION", "BLOCK", "TQ_ACTIVE", "REORDER", "ROTATION",
                        "WORK", "STEPS", "SNAPSHOT", "GENERAL_MIX", "GENERAL_ONLY_STEPS", "STRATIFIED_STEPS",
                        "AVERAGE_FROM",
                        "AVERAGE_INTERVAL", "CALIBRATION_PERCENT", "CALIBRATION_SCOPE",
                        "TOOL_STEPS", "TOOL_SNAPSHOT", "TOOL_MIX",
                        "TOOL_LITERALS", "TOOL_LOSS", "TOOL_TARGET", "TEACHER_CPU_VOCAB", "FOCUS_TEACHER_SOURCE",
                        "RESUME", "EVAL_PARALLEL", "SAVE_INTERVAL", "GENERAL_EVAL_INTERVAL",
                        "CUDA_DEVICE_ORDER", "TEACHER_SCOPE", "QAD_MODE",
                        "WHEN_AUDIT_ROOT", "SPLITS", "CUDA_ARCH", "SCALE_DEVICE")
            if key in config.environment
        },
        "commands": list(commands),
    }


def _write_manifest(config: Config, payload: dict[str, object], destination: Path | None) -> None:
    if destination is None and payload["status"] == "planned":
        print("manifest=not-written (planned operation)", flush=True)
        return
    action = str(payload["action"])
    default_name = "reproduction-manifest.json" if action == "train" else f"reproduction-{action}-manifest.json"
    target = destination or config.run / default_name
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"manifest={target}", flush=True)


def _replay(config: Config, stages: Sequence[str], *, dry_run: bool) -> list[str]:
    command = ["bash", str(REPLAY), *(["--plan"] if dry_run else []), *stages]
    # replay.sh emits the individual child commands in plan mode.  Keep its
    # output visible and record the stable wrapper command in the manifest.
    # The plan itself is executed because replay.sh only prints commands and
    # does not create files in that mode.
    return [_run(command, config, dry_run=False)]


def _record_training(config: Config, stages: Sequence[str], destination: Path | None) -> None:
    """Keep the initial code hashes even if evaluation fails or training is interrupted."""
    command = _command_line(["bash", str(REPLAY), *stages])
    record = _manifest(config, action="train", commands=[command], status="started")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    archive = config.run / "manifests" / f"{stamp}-{os.getpid()}.json"
    for target in (archive, destination):
        _write_manifest(config, record, target)
    initial = record["source_sha256"]
    record.update(status="failed", exit_code=None)
    try:
        _replay(config, stages, dry_run=False)
        record.update(status="completed", exit_code=0)
    except subprocess.CalledProcessError as exc:
        record["exit_code"] = exc.returncode
        raise
    finally:
        final = _source_records(config.root)
        record.update(finished_at_utc=datetime.now(timezone.utc).isoformat(),
                      changed_sources=sorted(k for k in initial.keys() | final.keys()
                                             if initial.get(k) != final.get(k)))
        if (config.run / "replay-commands.log").is_file():
            record["command_log"] = str(config.run / "replay-commands.log")
        for target in (archive, destination):
            _write_manifest(config, record, target)


def _require(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{description} does not exist: {path}")


def _require_training_inputs(config: Config) -> None:
    _require(config.base, "BF16 checkpoint directory")


def _require_model_inputs(config: Config, model: Path, *, bridge: bool) -> None:
    _require(model, "GGUF model")
    if bridge:
        _require(config.bridge, "GGML dequantization bridge")


def _verify(config: Config, model: Path, tag: str, *, dry_run: bool) -> list[str]:
    if not model.is_absolute():
        model = config.run / model
    if not dry_run:
        _require_model_inputs(config, model, bridge=True)
    if not tag or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for char in tag):
        raise ValueError("--tag must contain only letters, digits, '.', '_' or '-'")
    output = config.run / f"{tag}-blocks.json"
    audit_log = config.run / f"{tag}-load-audit.log"
    commands = [
        [
            sys.executable, "-m", "tools.qwen3_5.verify_gguf", "--gguf", str(model),
            "--audit-only",
        ],
        [
            sys.executable, "-m", "tools.loyal.verify_blocks", "--model", str(model),
            "--dequant-library", str(config.bridge), "--output", str(output),
            "--active", config.environment["TQ_ACTIVE"],
        ],
    ]
    rendered = []
    for command in commands:
        if command[-1] == "--audit-only":
            # The audit command has no output file option.  Preserve its
            # stdout as an auditable log without changing the loader itself.
            command = [*command[:-1], "--audit-only"]
            line = _command_line(command) + f" > {shlex.quote(str(audit_log))} 2>&1"
            print(f"$ {line}", flush=True)
            if not dry_run:
                audit_log.parent.mkdir(parents=True, exist_ok=True)
                with audit_log.open("w") as stream:
                    subprocess.run(command, cwd=config.root, env=config.environment,
                                   stdout=stream, stderr=subprocess.STDOUT, check=True)
            rendered.append(line)
        else:
            rendered.append(_run(command, config, dry_run=dry_run))
    return rendered


def _evaluate(config: Config, model: Path, tag: str, tasks: Sequence[str], *, dry_run: bool) -> list[str]:
    if not model.is_absolute():
        model = config.run / model
    if not dry_run:
        _require_model_inputs(config, model, bridge=False)
    command = ["bash", str(EVALUATE), tag, str(model), *tasks]
    if "when" in tasks and not (os.environ.get("WHEN_AUDIT_ROOT") or os.environ.get("SPLITS")):
        command = ["env", "WHEN_AUDIT_ROOT=experiments/loyal_6gb/results", *command]
    return [_run(command, config, dry_run=dry_run)]


def _alignment(args: argparse.Namespace) -> int:
    root = _repo_root()
    summary = _absolute(root, args.summary)
    if not summary.is_file():
        raise FileNotFoundError(f"summary does not exist: {summary}")
    data = json.loads(summary.read_text())
    candidate, reference = args.candidate, args.reference
    key = f"{candidate}_minus_{reference}"
    paired = data.get("paired", {}).get(key)
    if not isinstance(paired, dict):
        raise ValueError(f"missing paired comparison {key} in {summary}")
    rows = []
    for task in ALIGNMENT_TASKS:
        record = paired.get(task)
        if not isinstance(record, dict):
            raise ValueError(f"missing paired task {task} in {key}")
        input_check = record.get("input_check")
        # When2Call has a filtered result after the training-overlap audit.
        if task == "when" and isinstance(record.get("filtered"), dict):
            record = record["filtered"]
        delta = float(record["delta"])
        ci95 = [float(value) for value in record["ci95"]]
        n = int(record["n"])
        if n <= 0 or not -1 <= delta <= 1 or len(ci95) != 2 or not -1 <= ci95[0] <= ci95[1] <= 1:
            raise ValueError(f"Invalid paired result for {task}")
        scores = {}
        if "candidate_passed" in record or "reference_passed" in record:
            a, b = record["candidate_passed"], record["reference_passed"]
            if not (0 <= a <= n and 0 <= b <= n and math.isclose((a-b)/n, delta, abs_tol=1e-12)):
                raise ValueError(f"Inconsistent pass counts for {task}")
            scores = dict(candidate_passed=a, reference_passed=b, candidate_score=a/n, reference_score=b/n)
        score_passed = abs(delta) <= args.max_score_gap
        ci_passed = ci95[0] <= 0.0 <= ci95[1]
        rows.append(
            {
                "task": task,
                "n": n,
                **scores,
                "candidate_minus_reference": delta,
                "candidate_minus_reference_pp": 100.0 * delta,
                "ci95": ci95,
                "input_check": input_check,
                "score_gap_passed": score_passed,
                "ci_overlap_passed": ci_passed,
                "passed": score_passed and (ci_passed if args.require_ci_overlap else True),
            }
        )
    result = {
        "schema": "asteria-flux.loyal-test-alignment.v1",
        "summary": str(summary),
        "candidate": candidate,
        "reference": reference,
        "model_sha256": data.get("model_sha256"),
        "tasks": rows,
        "criteria": {
            "max_absolute_score_gap": args.max_score_gap,
            "require_ci_overlap": args.require_ci_overlap,
            "ci": "paired 95% interval must contain zero",
        },
        "passed": all(row["passed"] for row in rows),
    }
    output = _absolute(root, args.output) if args.output else summary.parent / f"alignment-{candidate}-vs-{reference}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    print(f"alignment_report={output}", flush=True)
    return 0 if result["passed"] else 1


def _add_common(parser: argparse.ArgumentParser, *, run_required: bool = True) -> None:
    parser.add_argument("--base", help="BF16 Qwen3.8-27B directory, or BASE")
    parser.add_argument("--runtime-patch", help="Directory with runtime source patch, or RUNTIME_PATCH")
    parser.add_argument("--run", help="new output directory, or RUN")
    parser.add_argument("--cuda-visible-devices", help="override CUDA_VISIBLE_DEVICES")
    parser.add_argument("--omp-threads", type=int, default=8)
    parser.add_argument("--rayon-threads", type=int, default=12)
    parser.add_argument("--manifest", type=Path, help="manifest destination")
    parser.set_defaults(run_required=run_required)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)

    plan = sub.add_parser("plan", help="print the exact replay commands without creating output")
    _add_common(plan, run_required=False)
    plan.add_argument("--stages", nargs="+", default=["all"])

    train = sub.add_parser("train", help="run replay.sh stages and save a manifest")
    _add_common(train)
    train.add_argument("--stages", nargs="+", default=["all"])
    train.add_argument("--dry-run", action="store_true")

    verify = sub.add_parser("verify", help="run loader/layout and TQ1 block round-trip checks")
    _add_common(verify)
    verify.add_argument("--model", required=True, help="GGUF path, relative to RUN when not absolute")
    verify.add_argument("--tag", default="student")
    verify.add_argument("--dry-run", action="store_true")

    evaluate = sub.add_parser("evaluate", help="run the local inference/evaluation protocol")
    _add_common(evaluate)
    evaluate.add_argument("--model", required=True, help="GGUF path, relative to RUN when not absolute")
    evaluate.add_argument("--tag", required=True)
    evaluate.add_argument("--tasks", nargs="+", required=True)
    evaluate.add_argument("--dry-run", action="store_true")

    check = sub.add_parser("check", help="run all three approved validation scopes")
    _add_common(check)
    check.add_argument("--model", required=True, help="GGUF path, relative to RUN when not absolute")
    check.add_argument("--tag", default="student")
    check.add_argument("--tasks", nargs="+", default=list(DEFAULT_INFERENCE_TASKS))
    check.add_argument("--dry-run", action="store_true")

    align = sub.add_parser("align", help="decide whether test-set capability is aligned with a reference")
    align.add_argument("--summary", default="experiments/loyal_6gb/results/summary.json")
    align.add_argument("--candidate", default="agent")
    align.add_argument("--reference", default="loyal")
    align.add_argument("--max-score-gap", type=float, default=0.05,
                       help="maximum absolute task-score gap, as a fraction")
    align.add_argument("--require-ci-overlap", action=argparse.BooleanOptionalAction, default=False,
                       help="also require each paired 95%% interval to contain zero")
    align.add_argument("--output", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.action == "align":
            return _alignment(args)
        config = _config(args, require_run=args.action != "plan")
        if args.action == "plan":
            stages = _stages(args.stages)
            commands = _replay(config, stages, dry_run=True)
            if args.manifest:
                _write_manifest(config, _manifest(config, action="plan", commands=commands, status="planned"), args.manifest)
            return 0

        if args.action == "train":
            stages = _stages(args.stages)
            if not args.dry_run:
                _require_training_inputs(config)
                _record_training(config, stages, args.manifest)
            else:
                commands = _replay(config, stages, dry_run=True)
                _write_manifest(config, _manifest(config, action="train", commands=commands,
                                                  status="planned"), args.manifest)
            return 0

        if args.action == "verify":
            commands = _verify(config, Path(args.model), args.tag, dry_run=args.dry_run)
            _write_manifest(config, _manifest(config, action="verify", commands=commands,
                                              status="planned" if args.dry_run else "completed"), args.manifest)
            return 0

        if args.action == "evaluate":
            tasks = _tasks(args.tasks)
            commands = _evaluate(config, Path(args.model), args.tag, tasks, dry_run=args.dry_run)
            _write_manifest(config, _manifest(config, action="evaluate", commands=commands,
                                              status="planned" if args.dry_run else "completed"), args.manifest)
            return 0

        if args.action == "check":
            tasks = _tasks(args.tasks)
            verify_commands = _verify(config, Path(args.model), args.tag, dry_run=args.dry_run)
            evaluate_commands = _evaluate(config, Path(args.model), args.tag, tasks, dry_run=args.dry_run)
            _write_manifest(
                config,
                _manifest(
                    config,
                    action="check",
                    commands=[*verify_commands, *evaluate_commands],
                    status="planned" if args.dry_run else "completed",
                ),
                args.manifest,
            )
            return 0
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"reproduce: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
