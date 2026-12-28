"""Export, reload and compare a predeclared set of candidates on validation data."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess

from safetensors import safe_open

from .average import average
from .compare import digest
from .freeze import freeze, verify_freeze
from .summarize import perplexity_record, read, save


def candidates(name, series, steps, interval):
    expected = list(range(interval, steps + 1, interval))
    if len(expected) < 4 or expected[-1] != steps or sorted(series) != expected:
        raise ValueError("Training is incomplete or does not have four regular checkpoints")
    if not all(math.isfinite(k) and k >= 0 for k in series.values()):
        raise ValueError("Invalid development KL")
    best = min(expected, key=series.get)
    return {f"{name}-{best}": [best], f"{name}-{steps}": [steps],
            f"{name}-mean{steps}": expected[-4:]}


def decide(rows):
    inputs = set()
    focused = any("focus" in row for row in rows.values())
    focus_inputs = set()
    stats = {}
    for tag, row in rows.items():
        sha, dev, packed = row["sha256"], row["dev"], row["packed"]
        overall = dev["overall"]
        inputs.add((dev["input_id"], overall["positions"]))
        if (dev["split"] != "dev" or dev["model_sha256"] != sha or packed["model_sha256"] != sha
                or (packed["context"], packed["chunks"]) != (1024, 8)):
            raise ValueError(f"Wrong model or validation split for {tag}")
        kl, ppl = overall["kl"], packed["ppl"]
        if not (math.isfinite(kl) and kl >= 0 and math.isfinite(ppl) and ppl >= 1):
            raise ValueError(f"Invalid metrics for {tag}")
        stats[tag] = dict(weights=row["weights"], sha256=sha, kl=kl, top1=overall["top1"], packed_ppl=ppl)
        if focused:
            focus = row.get("focus", {})
            if focus.get("split") != "dev" or focus["model_sha256"] != sha:
                raise ValueError(f"Wrong focus evaluation for {tag}")
            focus_inputs.add((focus["input_id"], focus["overall"]["positions"],
                              tuple(sorted(focus["labels_sha256"].items()))))
            value = focus["overall"]["objective"]
            if not math.isfinite(value) or value < 0:
                raise ValueError("Invalid focus objective")
            stats[tag]["objective"] = value
    if len(inputs) != 1:
        raise ValueError("Use identical development positions")
    if focused and len(focus_inputs) != 1:
        raise ValueError("Inconsistent focus validation data or labels")
    criterion = "objective" if focused else "kl"
    chosen = min(stats, key=lambda key: stats[key][criterion])
    input_id, positions = inputs.pop()
    return dict(selected=chosen, weights=stats[chosen]["weights"], input_id=input_id,
                positions=positions, candidates=stats, criterion=criterion)


def export(run, config, tag, steps):
    files = [run / f"step-{step:05d}.safetensors" for step in steps]
    source = Path(config["args"]["gguf"])
    model = run.parent / (tag + ".gguf")
    weights = files[0] if len(files) == 1 else run / (tag + ".safetensors")
    if len(files) > 1 and not weights.exists():
        average(files, weights)
    with safe_open(weights, framework="pt") as f:
        meta = f.metadata()
        if meta["run_id"] != config["run_id"] or meta["source_sha256"] != config["source_sha256"]:
            raise ValueError(f"Wrong run in {weights}")
        if len(files) == 1:
            if int(meta["step"]) != steps[0]:
                raise ValueError(f"Wrong snapshot step in {weights}")
        elif (json.loads(meta["average_steps"]) != steps
              or json.loads(meta["snapshot_sha256"]) != [digest(file) for file in files]):
            raise ValueError(f"Wrong average in {weights}")
    info = model.with_suffix(".json")
    if not model.exists():
        record = freeze(source, weights, model)
        save(info, record)
    else:
        record = read(info)
        if record["weights_sha256"] != digest(weights):
            raise ValueError(f"Unexpected existing export at {model}")
    check = verify_freeze(source, weights, model)
    if check["output_sha256"] != record["output_sha256"]:
        raise ValueError(f"Export file changed at {model}")
    save(model.with_suffix(".verified.json"), check)
    return model, record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True, help="Completed distill output directory")
    p.add_argument("--plan", action="store_true", help="Only print the candidate steps")
    args = p.parse_args()
    run = args.run
    cfg = read(run / "run.json")
    criterion = "objective" if cfg.get("focused") else "kl"
    series = {int(f.stem.split("-")[1]): read(f)["overall"][criterion] for f in run.glob("dev-*.json")}
    schedule = candidates(run.name, series, cfg["steps"], cfg["args"]["eval_every"])
    print(schedule, flush=True)
    if args.plan:
        return
    rows = {}
    for tag, steps in schedule.items():
        model, record = export(run, cfg, tag, steps)
        env = dict(os.environ, RUN=str(run.parent), BASE=cfg["args"]["hf"])
        tasks = ["valid", "dense-dev"] + (["focus-dev"] if cfg.get("focused") else [])
        subprocess.run(["bash", str(Path(__file__).with_name("evaluate.sh")), tag, str(model), *tasks],
                       env=env, check=True)
        rows[tag] = dict(sha256=record["output_sha256"], weights=record["weights"],
                         dev=read(run.parent / f"{tag}-dev.json"),
                         packed=perplexity_record(run.parent / f"{tag}-valid-ppl.log"))
        if cfg.get("focused"):
            rows[tag]["focus"] = read(run.parent / f"{tag}-focus-dev.json")
    report = decide(rows)
    report.update(run_id=cfg["run_id"], steps=schedule)
    save(run / "selection.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
