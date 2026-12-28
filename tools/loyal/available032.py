"""Reproduce rc-available032 from Qwen3.8-27B or audit the original release on CPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "experiments/loyal_6gb"
TAG = "rc-available032"
BASIS = "h1024-balanced-expanded"
TASKS = ("ifeval", "bfcl", "agent", "gsm8k", "when")
STAGES = ("runtime", "inputs", "float", "teacher", "calibrate", "q256", "anneal",
          "typed", "joint", "availability", "gate", "export", "verify", "eval", "pair")
REFERENCE_SHA = "ae4eff7bd5c76d6eb1e072236d4b43c23d2ea9cc87106e580c09c3ef97f011e2"

# Hash the distiller's full recipe, including token order, exclusions and effective
# labels. The actual source and previous snapshot hashes are checked separately.
RECIPES = {
    "q256": "d9b5b51e6b756afbb0d49da91c06419d4f2dce283a584eec0bb143bcd65af843",
    "anneal": "b024afbcf8a3f829f3337c2b662672acf171310427e771b98d703dd4f5b13691",
    "joint": "adcaa3ea355221609969a002a851730426c77ef4095c124db274ceeb54142484",
    "gate": "2801640e09254d4e25bcec069fcf2c6096aed378c91525bfbac550a6c52ac19a",
}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_chain(source, snapshots):
    from safetensors import safe_open
    from .evidence import training_config

    sha = digest(source)
    previous = None
    records = {}
    for stage, path in snapshots.items():
        run = read(path.parent / "run.json")
        config = training_config(run)
        if config.pop("source_sha256") != sha or config.pop("init_sha256") != previous:
            raise ValueError(f"{stage} has a different calibration or parent")
        key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        if key != RECIPES[stage] or run["world_size"] != 2:
            raise ValueError(f"{stage} recipe mismatch. Check run.json and training inputs")
        step = int(path.stem.split("-")[-1])
        with safe_open(path, framework="pt") as f:
            if f.metadata() != dict(step=str(step), source_sha256=sha, run_id=run["run_id"]):
                raise ValueError(f"Unrelated snapshot {path}")
        previous = digest(path)
        records[stage] = dict(step=step, run_id=run["run_id"], sha256=previous)
    return dict(source_sha256=sha, stages=records)


def check_scores(summary, sha):
    if summary["model_sha256"] != sha or summary["candidate"] != TAG:
        raise ValueError("Comparison belongs to another model")
    pairs = summary["paired"][TAG + "_minus_loyal"]
    scores = [pairs[t] for t in TASKS[:-1]] + [pairs["when"]["filtered"]]
    return sum(s["candidate_passed"] > s["reference_passed"] for s in scores)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path, help="Dedicated new experiment directory")
    p.add_argument("--base", type=Path, default=os.getenv("BASE", "data/models/Qwen/Qwen3.8-27B"))
    p.add_argument("--from", dest="start", choices=STAGES)
    p.add_argument("--to", dest="end", choices=STAGES)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--reference-root", type=Path,
                   help="Read original snapshots and answers under OUTPUT, export and rescore on CPU")
    args = p.parse_args(argv)
    out, base = args.out.resolve(), args.base.resolve()
    reference = args.reference_root
    root = reference.resolve() if reference else out
    if reference and (root == out or args.start or args.end):
        p.error("Reference audit requires a separate output and runs export and pair together")
    first, last = STAGES.index(args.start or "runtime"), STAGES.index(args.end or "pair")
    if first > last:
        p.error("--from must precede or equal --to")
    stages = ("export", "pair") if reference else STAGES[first:last + 1]
    work = root / "independent/expanded"
    run = work / "cache"
    recovery = root / "expanded-check/recovery-1224"
    source = work / (BASIS + ".gguf")
    train = recovery / "train"
    model = out / (TAG + ".gguf")
    paired = out / "paired"
    snapshots = dict(q256=work / (BASIS + "-qad/step-00256.safetensors"),
                     anneal=train / "anneal-q256-general/step-00384.safetensors",
                     joint=train / "joint-general-literals-ul/step-00128.safetensors",
                     gate=train / "gate-literals128/step-00032.safetensors")
    devices = [d.strip() for d in os.getenv("CUDA_VISIBLE_DEVICES", "").split(",")]
    if not args.dry_run:
        if any(s in stages for s in STAGES[2:11]) and (len(set(devices)) != 2 or len(devices) != 2
                                                       or not all(devices)):
            p.error("Select two GPUs with CUDA_VISIBLE_DEVICES")
        if "eval" in stages and not devices[0]:
            p.error("Select an evaluation GPU with CUDA_VISIBLE_DEVICES")
        marker = out / "available032-run.json"
        if reference or first == 0:
            if out.exists() and any(out.iterdir()):
                p.error("Use a fresh --out or select a later stage with --from")
            out.mkdir(parents=True, exist_ok=True)
            if not reference:
                marker.write_text(json.dumps({"base": str(base), "recipes": RECIPES}, indent=2) + "\n")
        elif not marker.is_file() or read(marker) != {"base": str(base), "recipes": RECIPES}:
            p.error("--from requires the original --out and --base of this recipe")
    env = dict(os.environ, WORK=str(work), RUN=str(run), BASE=str(base),
               PYTHONPATH=os.pathsep.join([str(run / "deps"), str(REPO), os.getenv("PYTHONPATH", "")]),
               WHEN_AUDIT_ROOT=str(EXP / "results"), NLTK_DATA=str(run / "nltk_data"),
               CUDA_DEVICE_ORDER="PCI_BUS_ID", TRITON_DEFAULT_FP_FUSION="1", OMP_NUM_THREADS="6",
               CUDA_VISIBLE_DEVICES="0,1" if args.dry_run else ",".join(devices),
               BLOCK="1024", ROTATION="independent", REORDER="balanced", TQ_ACTIVE="172",
               GENERAL_MIX="expanded", TEACHER_SCOPE="full", TEACHER_CPU_VOCAB="1",
               STEPS="2048", SNAPSHOT="256", SAVE_INTERVAL="64", GENERAL_EVAL_INTERVAL="64",
               QAD_MODE="standard", GENERAL_ONLY_STEPS="0", STRATIFIED_STEPS="0",
               AVERAGE_FROM="0", CALIBRATION_PERCENT="0", TOOL_STEPS="0", TOOL_SNAPSHOT="0",
               TOOL_MIX="all", TOOL_LITERALS="0", TOOL_LOSS="mixed", TOOL_TARGET="all")
    for key in ("RESUME", "REF", "FOCUS_TEACHER_SOURCE", "SPLITS"):
        env.pop(key, None)

    def call(*cmd, cwd=REPO, **overrides):
        cmd = list(map(str, cmd))
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=cwd, env=env | overrides, check=True)

    def replay(*names, **overrides):
        cmd = ["bash", "tools/loyal/replay.sh"]
        if args.dry_run:
            subprocess.run([*cmd, "--plan", *names], cwd=REPO, env=env | overrides, check=True)
        else:
            call(*cmd, *names, **overrides)

    def cpu(module, *params):
        call(sys.executable, "-m", "tools.loyal." + module, *params, CUDA_VISIBLE_DEVICES="")

    def recover(name, parent, first_row, steps, lr, warmup, interval, retain, plan=None):
        dest = snapshots[name].parent
        opts = []
        if plan:
            path = recovery / plan
            if not args.dry_run:
                path.parent.mkdir(parents=True, exist_ok=True)
                raw = (EXP / "available032" / plan).read_bytes()
                if path.exists() and path.read_bytes() != raw:
                    raise ValueError(f"Changed plan {path}")
                if not path.exists():
                    path.write_bytes(raw)
            opts += ["--joint-plan", path]
        if (dest / "resume.pt").exists():
            opts.append("--resume")
        call(sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
             "-m", "tools.loyal.distill", "--hf", base, "--gguf", source, "--teacher", run / "teacher",
             "--data", run / "data", "--dequant-library", run / "ggml_dequant.so", "--output", dest,
             "--expanded-training", "--first-row", first_row, "--batch", 2, "--accum", 1,
             "--lr", lr, "--floor", .1, "--steps", steps, "--warmup", warmup, "--save-every", 16,
             "--eval-every", interval, "--retain-layers", retain, "--init", snapshots[parent],
             "--exclude-overlaps", *(work / f"overlap-{s}.json" for s in ("full", "agent", "when")),
             "--general-only-steps", steps, "--stop-after", int(snapshots[name].stem[5:]), *opts)

    for stage in stages:
        print(f"[available032/{stage}]", flush=True)
        if stage == stages[0] and stage in ("verify", "eval", "pair") and not args.dry_run:
            if digest(model) != read(out / "lineage.json")["model_sha256"]:
                raise ValueError("GGUF differs from the verified export")
        if stage == "runtime":
            call("sha256sum", "--check", EXP / "base.sha256", cwd=base)
            replay("runtime")
        elif stage == "inputs":
            replay("inputs", "overlaps")
        elif stage == "float":
            replay("float")
        elif stage == "teacher":
            replay("teacher-a", "audit-teacher")
        elif stage == "calibrate":
            replay("top", "fit")
        elif stage == "q256":
            replay("distill", RESUME=str(int((snapshots[stage].parent / "resume.pt").exists())))
        elif stage == "anneal":
            recover(stage, "q256", 1024, 384, .0015, 8, 128, 14)
        elif stage in ("typed", "availability"):
            pool = work if stage == "typed" else root / "independent/availability"
            opts = dict(WORK=str(pool), TOOL_MIX=stage, TOOL_STEPS="128", TOOL_SNAPSHOT="128",
                        TOOL_LOSS="responses", TOOL_LITERALS="1")
            if stage == "availability":
                opts["FOCUS_TEACHER_SOURCE"] = str(work / "specialization")
                target = recovery / "pools/availability"
                if not args.dry_run:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists() and not target.is_symlink():
                        target.symlink_to(pool / "specialization", target_is_directory=True)
                    if target.resolve() != (pool / "specialization").resolve():
                        raise ValueError(f"Wrong practice directory {target}")
            replay("tool-inputs", "tool-audit", "tool-teacher", "audit-tool-teacher", **opts)
        elif stage == "joint":
            recover(stage, "anneal", 3812, 128, .0005, 8, 64, 6, "literals-ul.plan.json")
        elif stage == "gate":
            recover(stage, "joint", 4624, 128, .00015, 4, 64, 6, "available-full.plan.json")
        elif stage == "export":
            if not args.dry_run:
                chain = check_chain(source, snapshots)
            params = ["--source", source, "--scales", snapshots["gate"], "--output", model,
                      "--scale-device", "cpu"]
            cpu("freeze", *params)
            cpu("freeze", *params, "--verify-only")
            if not args.dry_run:
                report = read(model.with_suffix(".verified.json"))
                sha = report["output_sha256"]
                if (report["groups"], report["unchanged_other_tensors"], report["auxiliary"],
                        model.stat().st_size) != (95027200, 451, 0, 6163839552):
                    raise ValueError("Unexpected model layout")
                if reference and sha != REFERENCE_SHA:
                    raise ValueError("CPU export differs from the released GGUF")
                chain.update(model_sha256=sha, matches_release=sha == REFERENCE_SHA)
                (out / "lineage.json").write_text(json.dumps(chain, indent=2) + "\n")
        elif stage == "verify":
            cpu("check_tokens", "--hf", base, "--data", run / "data", "--model", model,
                "--tokenize", run / "runtime/bin/llama-tokenize", "--output", out / "tokens.json")
            cpu("verify_blocks", "--model", model, "--dequant-library", run / "ggml_dequant.so",
                "--active", 172, "--output", out / "blocks.json")
            if not args.dry_run:
                sha = read(out / "lineage.json")["model_sha256"]
                blocks = read(out / "blocks.json")
                if (not blocks["passed"] or blocks["values"] != 26895998464
                        or blocks["counts"]["TQ1_0"]["tensors"] != 400
                        or blocks["model_sha256"] != sha or read(out / "tokens.json")["model_sha256"] != sha):
                    raise ValueError("Unexpected native decode or tokenizer report")
        elif stage == "eval":
            call("bash", "tools/loyal/evaluate.sh", TAG, model, *TASKS, CUDA_VISIBLE_DEVICES=devices[0])
        elif stage == "pair":
            cpu("paired_eval", "--root", run, "--archive", EXP / "results", "--candidate", TAG,
                "--model", model, "--output", paired)
            cpu("paired_eval", "--verify-results", paired)
            if not args.dry_run:
                wins = check_scores(read(paired / "summary.json"), read(out / "lineage.json")["model_sha256"])
                print(f"{wins}/5 above Loyal. {paired / 'board.html'}")
                if wins != 5:
                    raise SystemExit(1)


if __name__ == "__main__":
    main()
