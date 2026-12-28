"""Verify the chain from BF16 to ADMM, scale distillation and optional tool training."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import gguf
import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer

from asteria_flux.models.qwen3_5.rotation import INDEPENDENT_SEED
from asteria_flux.quantization.ternary import ACTIVE, GROUP
from .actions import value_literals
from .batch_schedule import general_only_prefix, shard_coverage, stratified_prefix, training_starts
from .calibrate import calibration_rotation
from .compare import digest
from .distill import focus_inputs, instruction_batches
from .plot import learning_curve
from .prepare_data import jsonl
from .summarize import collect_training, copy_result, perplexity_record, read, save


def rotation_record(paths, solver):
    """Regenerate the basis from each GGUF's shapes and compare all stored signs."""
    records = []
    for path in paths:
        rotation = calibration_rotation(gguf.GGUFReader(path), solver["rotation"], solver["block"])
        if rotation is None:
            records.append(dict(block=None, seed=None, projections=0, signs_sha256={}))
        else:
            hashes = {str(n): hashlib.sha256(signs.numpy()).hexdigest() for n, signs in rotation.signs.items()}
            records.append(dict(block=rotation.block, seed=INDEPENDENT_SEED, projections=len(rotation.names),
                                signs_sha256=hashes,
                                names_sha256=hashlib.sha256("\n".join(sorted(rotation.names)).encode()).hexdigest()))
    if not records or any(record != records[0] for record in records[1:]):
        raise ValueError("Inconsistent rotation across exported files")
    return records[0]


def snapshot_digest(folder, train, step):
    path = folder / f"step-{step:05d}.safetensors"
    expected = dict(step=str(step), run_id=train["run_id"], source_sha256=train["source_sha256"])
    with safe_open(path, framework="pt") as stream:
        if stream.metadata() != expected:
            raise ValueError(f"Wrong metadata in snapshot {path}")
    return digest(path)


def average_lineage(work, variant, tag, train, frozen):
    """Bind the frozen mean to the ordered masters of the original training run."""
    from .average import verify_average

    steps = json.loads(frozen["average_steps"])
    interval = 16 if tag.endswith("x16") else 32 if tag.endswith("x32") else 64
    suffix = "" if interval == 64 else f"x{interval}"
    if (not isinstance(steps, list) or len(steps) < 2 or "step" in frozen
            or any(type(i) is not int or not 0 < i <= train["steps"] or i % interval for i in steps)
            or steps != list(range(steps[0], steps[-1]+1, interval))
            or tag != f"{variant}-avg{steps[0]}-{steps[-1]}{suffix}"):
        raise ValueError("Unexpected average checkpoint sequence")
    folder = work / f"{variant}-qad"
    report = verify_average([folder / f"step-{i:05d}.safetensors" for i in steps],
                            work / "scope" / f"{tag}.safetensors")
    if (report["steps"] != steps or report["snapshot_sha256"] != json.loads(frozen["snapshot_sha256"])
            or report["output_sha256"] != frozen["weights_sha256"]
            or any(report[k] != train[k] or train[k] != frozen[k] for k in ("source_sha256", "run_id"))):
        raise ValueError("Different source or scale average in frozen metadata")
    return report


def mixed_lineage(work, variant, prefix, tag, train, frozen):
    """Require the named percentage, validated training step and the actual interpolated FP32 scales."""
    from .mix_scales import PROJECTION_FILTERS, verify_mix

    name = re.fullmatch(re.escape(prefix) + r"-q([1-9][0-9]*)-ptq([1-9][0-9]?)(?:-(mlp|attention))?", tag)
    if not name or any(k in frozen for k in ("step", "run_id", "average_steps")):
        raise ValueError("Unexpected calibration mix identifier")
    step, percent = map(int, name.group(1, 2))
    scope = name[3] or "all"
    checkpoint = work / f"{prefix}-qad" / f"step-{step:05d}.safetensors"
    if (step > train["steps"] or frozen.get("alpha") != str(percent / 100)
            or frozen.get("include") != ",".join(PROJECTION_FILTERS[scope])
            or Path(frozen["base_snapshot"]).name != checkpoint.name):
        raise ValueError("Unexpected calibration mix configuration")
    report = verify_mix(work / f"{variant}.gguf", checkpoint, work / "scope" / f"{tag}.safetensors",
                        percent / 100, scope=scope)
    if (report["step"] != step or report["run_id"] != train["run_id"]
            or report["source_sha256"] != train["source_sha256"]
            or report["output_sha256"] != frozen["weights_sha256"]
            or any(report[k] != frozen[k] for k in ("base_sha256", "source_sha256", "alpha", "include"))):
        raise ValueError("Different calibration mix or parent checkpoint")
    return report


def validate_lineage(top, fit, train, frozen, verified, blocks, model_sha256, *, tool=None, parent_sha=None,
                     mixed=None):
    solver = fit["solver"]
    if (not top.get("float_layout") or top["input"]["format"] != "hf"
            or top["rotation"] not in {"identity", "independent"}
            or (top["rotation"], top["block"]) != (solver["rotation"], solver["block"])
            or solver["baseline_sha256"] != top["sha256"]):
        raise ValueError("Missing independent floating layout or inconsistent calibration")
    run_id = mixed["run_id"] if mixed else frozen["run_id"]
    if (train["init_sha256"] is not None or train["source_sha256"] != fit["sha256"] or train.get("focused")
            or (tool is None and (parent_sha is not None or train["run_id"] != run_id))):
        raise ValueError("Unexpected initialization or training run")
    if tool is not None and (
            not parent_sha or tool["init_sha256"] != parent_sha or tool["source_sha256"] != fit["sha256"]
            or tool.get("focused") is not True or tool["run_id"] != frozen["run_id"]
            or tool["teacher_id"] == train["teacher_id"] or tool["run_id"] == train["run_id"]):
        raise ValueError("Incompatible parent or second stage")
    if frozen.get("scale_device", "cpu") != verified.get("scale_device", "cpu"):
        raise ValueError("Incorrect scale rounding backend")
    if (not fit["sha256"] == frozen["source_sha256"] == verified["source_sha256"]
            or not model_sha256 == verified["output_sha256"] == frozen["output_sha256"]
            or verified["auxiliary"] or verified["unchanged_other_tensors"] != 451):
        raise ValueError("Inconsistent frozen GGUF")
    ternary = blocks["counts"]["TQ1_0"]
    active = solver.get("active", ACTIVE)
    if type(active) is not int or not 1 <= active <= GROUP or blocks.get("active", ACTIVE) != active:
        raise ValueError("Different ternary support size in solver and block audit")
    if (blocks["model_sha256"] != model_sha256 or not blocks["passed"]
            or blocks["values"] != 26895998464 or ternary["tensors"] != 400
            or not verified["groups"] == ternary["blocks"] == 95027200):
        raise ValueError("Incomplete ternary verification")


def training_domains(data, starts, batch, *, focused=False):
    """Count the sequences actually used after dropping overlapping batches."""
    origins = np.load(data / "origins.npy")
    meta = read(data / "blocks.json")
    if focused:
        expected = {k: v["rows"] for k, v in meta["splits"]["train"].items()}
    else:
        expected = meta.get("train_sequences")
    if (Counter(origins.tolist()) != expected or
            (not focused and Counter(origins[:128].tolist()) != meta.get("calibration_128"))):
        raise ValueError("Inconsistent training origins")
    rows = [i + j for i in starts for j in range(batch)]
    if not rows or min(rows) < 0 or max(rows) >= len(origins) or len(set(rows)) != len(rows):
        raise ValueError("Unexpected training positions")
    return dict(sorted(Counter(origins[rows].tolist()).items()))


def training_config(train):
    """Return the exact run configuration after checking its identifier."""
    config = {k: v for k, v in train.items() if k not in {"run_id", "args", "torch", "world_size", "device"}}
    if hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest() != train["run_id"]:
        raise ValueError("Changed training run configuration")
    return config


def audited_schedule(tokens, teacher, folder, train, step, history, *, data=None):
    """Derive the used batches from independent audits and compare the logged schedule."""
    training_config(train)
    if (not teacher["all_ids_match"] or teacher["teacher_id"] != train["teacher_id"]
            or teacher["train_tokens_sha256"] != hashlib.sha256(tokens).hexdigest()):
        raise ValueError("Wrong teacher cache for these training positions")
    audits = [folder / f"overlap-{name}.json" for name in ("full", "agent", "when")]
    starts = training_starts(tokens, train["batch"], audits)
    if train.get("general_only_steps") or train.get("stratified_steps"):
        stratified = train.get("stratified_steps", 0)
        prefix = stratified or train["general_only_steps"]
        if (data is None or train.get("focused") or not train.get("expanded_data_sha256")
                or (stratified and train.get("general_only_steps"))
                or type(prefix) is not int or not 1 <= prefix <= train["steps"]):
            raise ValueError("Expected a prefix of expanded training")
        select = stratified_prefix if stratified else general_only_prefix
        starts, selection = select(data, len(tokens), train["batch"], starts, prefix)
        if any(train.get(k) != v for k, v in selection.items()):
            raise ValueError("Incorrect origins for selected general batches")
    if train.get("instruction_batches") or train.get("writing_batches"):
        starts, selection = instruction_batches(folder, len(tokens), train["batch"], starts,
                                                writing=train.get("writing_batches", False))
        if train.get("focused") is not True or any(train.get(k) != v for k, v in selection.items()):
            raise ValueError("Incorrect origins for selected instruction batches")
    if (not 1 <= step <= train["steps"] <= len(starts) or len(history) < step
            or train["overlap_sha256"] != [digest(p) for p in audits]
            or train["starts_sha256"] != hashlib.sha256(
                np.asarray(starts[:train["steps"]], dtype="<i8")).hexdigest()
            or train["skipped_batch_starts"] != sorted(set(range(0, starts[train["steps"]-1], train["batch"]))
                                                       - set(starts))
            or any((r["step"], r["batch_start"], r["tokens"]) != (i, starts[i-1], i*train["batch"]*tokens.shape[1])
                   for i, r in enumerate(history[:step], 1))):
        raise ValueError("Wrong training positions or overlap exclusions")
    shard_size = train.get("args", {}).get("shard_size")
    if shard_size is not None and (type(shard_size) is not int or shard_size < 1):
        raise ValueError("Invalid shard size for teacher coverage")
    if "coverage" in teacher or "cached_train_tokens" in teacher:
        plan = teacher.get("coverage")
        if (train.get("focused") or not isinstance(plan, dict)
                or type(plan.get("through_step")) is not int or not step <= plan["through_step"] <= train["steps"]
                or type(plan.get("shard_size")) is not int or plan["shard_size"] <= 0
                or (shard_size is not None and shard_size != plan["shard_size"])):
            raise ValueError("Invalid scheduled teacher coverage")
        expected = shard_coverage(starts, len(tokens), batch=train["batch"], shard_size=plan["shard_size"],
                                  through=plan["through_step"])
        if (plan != expected or teacher.get("shards") != len(expected["shard_starts"])
                or teacher.get("train_tokens") != tokens.size
                or teacher.get("cached_train_tokens") != expected["cached_rows"] * tokens.shape[1]):
            raise ValueError("Wrong teacher shard coverage")
    elif shard_size is not None and teacher.get("shards") != (len(tokens) + shard_size - 1) // shard_size:
        raise ValueError("Incomplete teacher coverage without a scheduled cache record")
    return starts[:step]


def check_inputs(root, work, train, step, history, solver):
    tokens = np.load(root / "data/train.npy", mmap_mode="r")
    if "expansion" in read(root / "data/blocks.json") or "expanded_data_sha256" in train:
        from .expand import verify_pool

        if any(train.get(k) != v for k, v in verify_pool(root / "data", tokens).items()):
            raise ValueError("Different pooled inputs at training and verification")
    teacher = read(root / "cache-check.json")["teacher"]
    starts = audited_schedule(tokens, teacher, work, train, step, history, data=root / "data")
    moment_id = hashlib.sha256(tokens[:128]).hexdigest()
    matches = (rows for name in ("full", "agent", "when")
               for rows in read(work / f"overlap-{name}.json")["matching_rows"].values())
    if solver["moment_token_id"] != moment_id or any(min(rows) < 128 for rows in matches):
        raise ValueError("Calibration positions differ or contain benchmark requests")
    for layer in range(64):
        with safe_open(root / f"moments/{layer:02d}.safetensors", framework="pt") as stream:
            if stream.metadata()["token_id"] != moment_id or set(stream.keys()) != {"attn", "mlp", "down", "out"}:
                raise ValueError(f"Wrong calibration inputs at layer {layer}")
    return dict(teacher_id=teacher["teacher_id"], calibration_id=moment_id, calibration_layers=64,
                calibration_rows=128, trained_tokens=history[step - 1]["tokens"],
                training_sequences=training_domains(root / "data", starts[:step], train["batch"]),
                origins_sha256=digest(root / "data/origins.npy"),
                skipped_batch_starts=sorted(set(range(0, starts[step-1], train["batch"])) - set(starts)),
                training_starts_sha256=hashlib.sha256(np.asarray(starts[:step], dtype="<i8")).hexdigest())


def positions(report):
    return [tuple(row[k] for k in ("domain", "first", "batch", "positions", "scored"))
            for row in report["batches"]]


def progress_curve(baseline, snapshots, step):
    """Keep one batch shape from the initial model through the chosen snapshot."""
    rows = []
    batches = positions(baseline)
    for d in [dict(baseline, step=0, tokens=0), *snapshots]:
        if d["step"] > step:
            continue
        if not batches or positions(d) != batches:
            raise ValueError("Mismatched development batches in progress curve")
        if rows and (rows[-1]["step"] >= d["step"] or rows[-1]["tokens"] >= d["tokens"]):
            raise ValueError("Non-increasing progress curve")
        domains = d["domains"]
        rows.append(dict(step=d["step"], tokens=d["tokens"], kl=d["overall"]["kl"], top1=d["overall"]["top1"],
                         ppl=d["overall"]["ppl"], tools_kl=domains["tools"]["kl"],
                         math_kl=domains["math"]["kl"], wiki_ppl=domains["wiki"]["ppl"]))
    if rows[-1]["step"] != step:
        raise ValueError("Missing selected step in progress curve")
    return rows


def compare_reloaded(training, reloaded, model_hash, input_id):
    """Compare the saved student's development scores with the reloaded GGUF."""
    if (reloaded["model_sha256"] != model_hash or reloaded["split"] != "dev"
            or reloaded["input_id"] != input_id):
        raise ValueError("Mismatched frozen model or development inputs")

    if not training["batches"] or positions(training) != positions(reloaded):
        raise ValueError("Replayed development positions or batch shape differ")
    scores = reloaded["overall"]
    return dict(exact=all(training[k] == reloaded[k] for k in ("overall", "domains", "batches")),
                batches=len(reloaded["batches"]), domains=len(reloaded["domains"]),
                overall=scores, kl_change=scores["kl"] - training["overall"]["kl"],
                max_batch_kl_change=max(abs(a["kl"] - b["kl"]) for a, b in
                                        zip(training["batches"], reloaded["batches"], strict=True)))


def tool_run_name(variant, parent_step, train):
    name = f"{variant}-q{parent_step}-tools{train['steps']}"
    if train.get("instruction_batches"):
        name += "-instructions"
    decisions = [kind for kind in ("routing", "availability") if train.get(kind + "_practice")]
    if train.get("writing_batches"):
        if (not train.get("typed_tools") or decisions or train.get("literal_loss")
                or train.get("instruction_batches")):
            raise ValueError("Expected writing batches from the typed corpus without other filters")
        name += "-writing"
    elif decisions:
        if not train.get("typed_tools") or len(decisions) != 1:
            raise ValueError("Expected one decision curriculum and the typed trajectory source")
        name += "-" + decisions[0]
    elif train.get("typed_tools"):
        name += "-typed"
    elif train.get("composed_practice"):
        name += "-composed"
    elif train.get("language_practice"):
        name += "-languages"
    elif train.get("format_practice"):
        name += "-format"
    if train.get("literal_loss"):
        name += "-literals"
    if train.get("response_loss"):
        name += "-responses"
    if train.get("assistant_ce"):
        name += "-ce"
    if "tool_target" in train:
        if train["tool_target"] not in ("mlp", "attention"):
            raise ValueError("Invalid restricted projection target")
        name += "-" + train["tool_target"]
    return name


def archive_tool_stage(work, output, run, train, step, tag, sha):
    data = work / "specialization/focus"
    teacher = read(data.parent / "focus-cache-check.json")["teacher-focus"]
    tokens = np.load(data / "train.npy", mmap_mode="r")
    history = list(jsonl(work / run / "train.jsonl"))
    starts = audited_schedule(tokens, teacher, data, train, step, history)
    tokenizer = Tokenizer.from_file(str(Path(train["args"]["hf"]) / "tokenizer.json"))
    labels, expected = focus_inputs(data, tokens, literal_tokenizer=tokenizer if train.get("literal_loss") else None,
                                    response_loss=train.get("response_loss", False),
                                    assistant_ce=train.get("assistant_ce", False))
    if any(train.get(k) != v for k, v in json.loads(json.dumps(expected)).items()):
        raise ValueError("Inconsistent action weights or labels in focused training")
    audit = read(data / "audit.json")
    blocks = read(data / "blocks.json")
    for name, group in blocks["splits"]["train"].items():
        if any(audit["splits"]["train"][name][k] != group[k] for k in ("rows", "documents", "targets")):
            raise ValueError("Inconsistent counts in focused training data")
    batch = train["batch"]
    rows = (np.asarray(starts)[:, None] + np.arange(batch)).reshape(-1)
    counts = np.bincount(labels[rows].ravel(), minlength=len(train["categories"]))
    if train.get("writing_batches") and counts[train["categories"].index("action")]:
        raise ValueError("Unexpected action targets in writing batches")
    # Parse complete actions with the original boundaries, before splitting out literal spans.
    raw_labels = np.load(data / "labels.npy", mmap_mode="r")
    values = value_literals(tokens[rows], raw_labels[rows], tokenizer)
    curve = collect_training(work, output, run)
    dev = next((row for row in curve if row["step"] == step), None)
    if not dev or dev["tokens"] != history[step - 1]["tokens"]:
        raise ValueError("Missing focused development evaluation")
    stored = read(work / run / f"dev-{step:05d}.json")
    replay = f"{tag}-focus-dev.json"
    report = read(work / replay)
    if not stored["labels_sha256"] == report["labels_sha256"] == blocks["dev_labels_sha256"]:
        raise ValueError("Inconsistent focused development labels")
    check = compare_reloaded(stored, report, sha, teacher["shared"]["dev"]["input_id"])
    check["exact"] &= stored["categories"] == report["categories"]
    copy_result(work, output, replay)
    copy_result(work, output, "specialization/focus-cache-check.json")
    for path in ("blocks.json", "audit.json", "overlap-full.json", "overlap-agent.json", "overlap-when.json",
                 "text-overlap.json", "text-overlap.npz"):
        copy_result(work, output, f"specialization/focus/{path}")
    return dict(run=run, step=step, dev=dev, reloaded_dev=check, teacher_id=teacher["teacher_id"],
                parent_sha256=train["init_sha256"], trained_tokens=dev["tokens"],
                training_sequences=training_domains(data, starts, batch, focused=True),
                training_targets=dict(zip(train["categories"], counts.tolist(), strict=True)),
                training_arguments=values,
                origins_sha256=digest(data / "origins.npy"),
                skipped_batch_starts=sorted(set(range(0, starts[-1], batch)) - set(starts)),
                training_starts_sha256=hashlib.sha256(np.asarray(starts, dtype="<i8")).hexdigest())


def check_training_mode(train, mode):
    """Check recorded kernel settings, retaining the original profiles for legacy runs."""
    if mode not in ("standard", "repeat", "det"):
        raise ValueError("Unknown training mode")
    deterministic = mode == "det"
    if (train.get("deterministic", False) is not deterministic
            or train.get("args", {}).get("deterministic", False) is not deterministic
            or train.get("cublas_workspace_config") != (":4096:8" if deterministic else None)):
        raise ValueError("Wrong training mode or cuBLAS configuration")


def training_prefix(variant, qad_mode, general_only_steps, stratified_steps):
    """Name the training trajectory separately from its shared calibrated GGUF."""
    prefix = variant if qad_mode == "standard" else f"{variant}-{qad_mode}"
    if general_only_steps and stratified_steps:
        raise ValueError("Cannot use stratified and general-only batches simultaneously")
    if stratified_steps:
        prefix += f"-stratified{stratified_steps}"
    if general_only_steps:
        prefix += f"-general{general_only_steps}"
    return prefix


def archive_run(root, work, variant, tag, output, *, tool_run=None, parent_step=None, general_only_steps=0,
                stratified_steps=0, qad_mode="standard"):
    """Tie every reported metric to the actual trained GGUF or its float inputs."""
    if output.resolve() in {root.resolve(), work.resolve()}:
        raise ValueError("Use a separate results directory")
    prefix = training_prefix(variant, qad_mode, general_only_steps, stratified_steps)
    basis, run = variant.split("-")[0], f"{prefix}-qad"
    float_audit = read(work / "bf16.json")
    if (not float_audit["passed"] or float_audit["tensors"] != 851
            or float_audit["sha256"] != digest(root / "bf16.gguf")):
        raise ValueError("Wrong floating GGUF or incomplete audit")
    top = read(work / f"{basis}-top.json")
    fit = read(work / f"{variant}.json")
    train = read(work / run / "run.json")
    check_training_mode(train, qad_mode)
    if train.get("general_only_steps", 0) != general_only_steps:
        raise ValueError("Wrong general-only prefix for the training run")
    if train.get("stratified_steps", 0) != stratified_steps:
        raise ValueError("Wrong stratified prefix for the training run")
    frozen = read(work / f"{tag}.json")
    verified = read(work / f"{tag}.verified.json")
    blocks = read(work / f"{tag}-blocks.json")
    sha = digest(work / f"{tag}.gguf")
    averaged, mixed = None, None
    if "alpha" in frozen:
        if tool_run or parent_step is not None:
            raise ValueError("Expected a general calibration mix")
        mixed = mixed_lineage(work, variant, prefix, tag, train, frozen)
        step = mixed["step"]
    elif "average_steps" in frozen:
        if tool_run or parent_step is not None:
            raise ValueError("Expected a general checkpoint average")
        averaged = average_lineage(work, prefix, tag, train, frozen)
        step = averaged["steps"][-1]
    else:
        step = int(frozen["step"])
    if (tool_run is None) != (parent_step is None) or (tool_run and Path(tool_run).name != tool_run):
        raise ValueError("Supply both the tool run and parent step for a second stage")
    general_step = step if parent_step is None else parent_step
    derived = averaged or mixed
    general_sha = derived["output_sha256"] if derived else snapshot_digest(work / run, train, general_step)
    tool = read(work / tool_run / "run.json") if tool_run else None
    if tool:
        check_training_mode(tool, qad_mode)
        if tool_run != tool_run_name(prefix, general_step, tool) or tag != f"{tool_run}-s{step}":
            raise ValueError("Wrong second stage for this export")
    elif ((general_only_steps or stratified_steps or qad_mode != "standard")
          and not derived and tag != f"{prefix}-q{general_step}"):
        raise ValueError("Unexpected general model identifier")
    validate_lineage(top, fit, train, frozen, verified, blocks, sha, tool=tool, mixed=mixed,
                     parent_sha=general_sha if tool else None)
    rotation = rotation_record([work / f"{name}.gguf" for name in (f"{basis}-top", variant, tag)], fit["solver"])
    final_sha = snapshot_digest(work / tool_run, tool, step) if tool else general_sha
    if (top["sha256"] != digest(work / f"{basis}-top.gguf") or fit["sha256"] != digest(work / f"{variant}.gguf")
            or frozen["weights_sha256"] != final_sha):
        raise ValueError("Inconsistent baseline, calibrated weights or scale snapshot")
    curve = collect_training(work, output, run)
    history = list(jsonl(work / run / "train.jsonl"))
    inputs = check_inputs(root, work, train, general_step, history, fit["solver"])
    dev = next((row for row in curve if row["step"] == general_step), None)
    if not dev or dev["tokens"] != inputs["trained_tokens"]:
        raise ValueError("Missing development evaluation for frozen snapshot")
    for path in ("bf16.json", f"{basis}-top.json", f"{variant}.json", f"{variant}-dev.json",
                 "overlap-agent.json", "overlap-full.json", "overlap-when.json",
                 f"{tag}.json", f"{tag}.verified.json", f"{tag}-blocks.json"):
        copy_result(work, output, path)
    copy_result(root, output, "cache-check.json")
    copy_result(root, output, "data/blocks.json")
    evidence = dict(candidate=tag, model_sha256=sha, bytes=frozen["bytes"], step=general_step, dev=dev,
                    active_per_group=fit["solver"].get("active", ACTIVE),
                    scale_device=frozen.get("scale_device", "cpu"),
                    float_sha256=float_audit["sha256"], top_sha256=top["sha256"], solver=fit["solver"],
                    calibrated_sha256=fit["sha256"], snapshot_sha256=frozen["weights_sha256"],
                    inputs=inputs, rotation=rotation, groups=verified["groups"], changed_scales=verified["changed_scales"])
    if qad_mode != "standard":
        evidence["qad_mode"] = qad_mode
    if tool:
        evidence["tool_stage"] = archive_tool_stage(work, output, tool_run, tool, step, tag, sha)
        if "tool_target" in tool:
            from .scale_scope import audit_scope

            scope = audit_scope(work / run / f"step-{general_step:05d}.safetensors",
                                work / tool_run / f"step-{step:05d}.safetensors", tool["tool_target"])
            if (scope != read(work / f"{tag}-scope.json") or scope["parent_sha256"] != general_sha
                    or scope["checkpoint_sha256"] != final_sha or scope["source_sha256"] != fit["sha256"]
                    or scope["trainable"] + scope["frozen"] != verified["groups"]):
                raise ValueError("Mismatched second-stage scale audit")
            evidence["tool_stage"]["scope"] = scope
            copy_result(work, output, f"{tag}-scope.json")
    replay = f"{tag}-dev-b2.json"
    if derived and (not (work / replay).is_file() or derived["elements"] != verified["groups"]):
        raise ValueError("Missing reloaded development metrics or incomplete scale verification")
    if (work / replay).is_file():
        input_id = read(root / "cache-check.json")["teacher"]["shared"]["dev"]["input_id"]
        reloaded = read(work / replay)
        comparison = compare_reloaded(read(work / run / f"dev-{general_step:05d}.json"),
                                      reloaded, sha, input_id)
        if derived:
            method = "average" if averaged else "calibration_mix"
            evidence[method] = derived
            evidence["endpoint_dev"] = dev
            domains = reloaded["domains"]
            evidence["dev"] = dict(step=general_step, tokens=dev["tokens"], tools_kl=domains["tools"]["kl"],
                                   math_kl=domains["math"]["kl"], wiki_ppl=domains["wiki"]["ppl"],
                                   **{k: reloaded["overall"][k] for k in ("kl", "top1", "ppl")})
            evidence[f"{method}_vs_endpoint"] = comparison
        elif tool:
            evidence["general_dev_after_tools"] = dict(overall=comparison["overall"],
                                                       kl_change=comparison["kl_change"])
        else:
            evidence["reloaded_dev"] = comparison
        copy_result(work, output, replay)
        baseline = f"{variant}-dev-b2.json"
        if (work / baseline).is_file():
            first = read(work / baseline)
            if first["input_id"] != input_id or first["model_sha256"] != fit["sha256"] or first["split"] != "dev":
                raise ValueError("Different pre-distillation model or development data")
            copy_result(work, output, baseline)
            points = progress_curve(first, [read(p) for p in sorted((work / run).glob("dev-*.json"))], general_step)
            save(output / "progress.json", points)
            (output / "learning.svg").write_text(learning_curve({run: points}) + "\n")
    for split, expected in (("valid-full", 127), ("test-full", 145)):
        path = f"{tag}-{split}-ppl.log"
        stats = perplexity_record(root / path)
        if stats["model_sha256"] != sha or (stats["chunks"], stats["context"]) != (expected, 2048):
            raise ValueError(f"Inconsistent packed perplexity at {split}")
        evidence[split] = stats
        copy_result(root, output, path)
    for part in ("tokens", "smoke"):
        path = f"{tag}-{part}.json"
        if read(root / path)["model_sha256"] != sha:
            raise ValueError(f"Wrong GGUF in {part}")
        copy_result(root, output, path)
    oracle = Path("oracle") / tag / "report.json"
    if (work / oracle).is_file():
        report = read(work / oracle)
        if not report["passed"] or report["sha256"] != sha:
            raise ValueError("Invalid runtime comparison")
        copy_result(work, output, oracle)
    save(output / "lineage.json", evidence)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "work", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--tool-run")
    parser.add_argument("--parent-step", type=int)
    parser.add_argument("--general-only-steps", type=int, default=0)
    parser.add_argument("--stratified-steps", type=int, default=0)
    parser.add_argument("--qad-mode", choices=["standard", "repeat", "det"], default="standard")
    args = parser.parse_args()
    result = archive_run(args.root, args.work, args.variant, args.candidate, args.output,
                         tool_run=args.tool_run, parent_step=args.parent_step,
                         general_only_steps=args.general_only_steps, stratified_steps=args.stratified_steps,
                         qad_mode=args.qad_mode)
    print("Verified BF16, calibration, training and packed inference", result["model_sha256"])


if __name__ == "__main__":
    main()
