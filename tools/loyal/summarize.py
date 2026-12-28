"""Collect compact, reproducible experiment records from a local Loyal run."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from shutil import copyfile

import numpy as np

from .instructions import SAMPLES
from .prepare_data import jsonl
from .recovery import by_group, cluster_pair, matched_training, trace_stats


CHOICE_TASKS = ("arc", "ceval", "when")
AGENT_TASKS = ("agent", "agent-sampling")
TASKS = ("ifeval", "bfcl", *AGENT_TASKS, "gsm8k", "aime", *CHOICE_TASKS)


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def perplexity_record(path):
    text = path.read_text()
    config = re.search(r"perplexity over (\d+) chunks, n_ctx=(\d+)", text)
    final = re.search(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", text)
    values = re.findall(r"\[(\d+)\]([\d.]+),", text)
    if not config or not final or [int(k) for k, _ in values] != list(range(1, int(config[1])+1)):
        raise ValueError(f"Incomplete perplexity results in {path}")
    chunks, ctx = map(int, config.groups())
    record = dict(ppl=float(final[1]), stderr=float(final[2]), chunks=chunks, context=ctx,
                  scored=chunks*(ctx-ctx//2-1), cumulative=[float(v) for _, v in values])
    model_hash = re.search(r"^model_sha256=([0-9a-f]{64})$", text, flags=re.M)
    if model_hash:
        record["model_sha256"] = model_hash[1]
    return record


def verified_artifact(file, evidence):
    with file.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    for name, value in evidence.items():
        if value != sha:
            raise ValueError(f"Inconsistent model SHA-256 for {name}")
    return dict(path=str(file), bytes=file.stat().st_size, sha256=sha, verified_by=sorted(evidence))


def check_recipe(root, tag, model):
    packed = read(root / f"{tag}.recipe.zip.json")
    rebuilt = read(root / f"{tag}-rebuilt.gguf.json")
    result = verified_artifact(root / f"{tag}.recipe.zip",
                               dict(pack=packed["recipe_sha256"], restore=rebuilt["recipe_sha256"]))
    for mode, report in (("pack", packed), ("restore", rebuilt)):
        if (report["mode"] != mode or report["recipe_bytes"] != result["bytes"]
                or report["model_sha256"] != model["sha256"] or report["model_bytes"] != model["bytes"]
                or any(report[k] != packed[k] for k in ("tensors", "groups"))):
            raise ValueError(f"Inconsistent recipe or model in {mode}")
    result.update(pack_seconds=packed["elapsed"], restore_seconds=rebuilt["elapsed"],
                  restored_sha256=rebuilt["model_sha256"], tensors=packed["tensors"], groups=packed["groups"])
    return result


def training_lineage(root, stages, artifact):
    """Tie each stage to the selected FP32 snapshot that actually initialized the next one."""
    previous = None
    rows = []
    for stage in stages:
        config = read(root / stage / "run.json")
        pick = read(root / stage / "selection.json")
        tag = pick["selected"]
        candidate = pick["candidates"][tag]
        criterion = "objective" if config.get("focused") else "kl"
        record = read(root / f"{tag}.json")
        if config["init_sha256"] != previous:
            raise ValueError(f"Wrong initialization for {stage}")
        if not (config["source_sha256"] == record["source_sha256"] == artifact["source_sha256"]
                and config["run_id"] == pick["run_id"] == record["run_id"]
                and candidate["sha256"] == record["output_sha256"]
                and pick["weights"] == record["weights"]
                and criterion == pick.get("criterion", "kl")
                and candidate[criterion] == min(c[criterion] for c in pick["candidates"].values())):
            raise ValueError(f"Inconsistent checkpoint selection for {stage}")
        with Path(record["weights"]).open("rb") as stream:
            previous = hashlib.file_digest(stream, "sha256").hexdigest()
        if previous != record["weights_sha256"]:
            raise ValueError(f"Wrong snapshot hash for {stage}")
        rows.append(dict(stage=stage, selected=tag, dev_kl=candidate["kl"], weights_sha256=previous,
                         criterion=criterion, value=candidate[criterion],
                         init_sha256=config["init_sha256"], model_sha256=candidate["sha256"]))
    if previous != artifact["weights_sha256"] or rows[-1]["model_sha256"] != artifact["sha256"]:
        raise ValueError("Final GGUF differs from last selected candidate")
    return rows


def check_dense_pair(student, reference):
    if not (student["split"] == reference["split"] == "test" and student["input_id"] == reference["input_id"]):
        raise ValueError("Mismatched dense test data")
    if student.get("overlap_sha256") != reference.get("overlap_sha256"):
        raise ValueError("Mismatched training overlap reports")
    checks = [(student, reference), (student["responses"], reference["responses"])]
    if "overlap_sha256" in student:
        checks.extend((student[k], reference[k]) for k in ("unmatched", "unmatched_responses"))
    for left, right in checks:
        if left["domains"].keys() != right["domains"].keys():
            raise ValueError("Mismatched test domains")
        for name, row in left["domains"].items():
            other = right["domains"][name]
            if (any(row[k] != other[k] for k in ("positions", "scored"))
                    or not math.isclose(row["teacher_nll"], other["teacher_nll"], abs_tol=1e-5)):
                raise ValueError(f"Different teacher scores or token counts for {name}")


def check_focus_pair(first, second):
    if (first["split"] != "test" or second["split"] != "test" or first["input_id"] != second["input_id"]
            or first["labels_sha256"] != second["labels_sha256"]):
        raise ValueError("Inconsistent focus test inputs")
    def field_reference(data):
        return {k: {f: v for f, v in vals.items() if f.startswith("teacher_") or f in ("count", "tokens")}
                for k, vals in data.get("action_fields", {}).items()}

    if field_reference(first) != field_reference(second):
        raise ValueError("Inconsistent teacher predictions or fields in focus test")
    for key in ("domains", "categories"):
        if first[key].keys() != second[key].keys():
            raise ValueError("Different focus test domains")
        for group, stats in first[key].items():
            other = second[key][group]
            if (any(stats[k] != other[k] for k in ("positions", "scored"))
                    or not math.isclose(stats["teacher_nll"], other["teacher_nll"], abs_tol=1e-5)):
                raise ValueError(f"Inconsistent focus teacher or token counts for {group}")


def check_student(root, tag, models):
    exported = read(root / f"{tag}.json")
    checked = read(root / f"{tag}.verified.json")
    comparison = read(root / f"{tag}-compare.json")
    oracle = read(root / "oracle" / tag / "report.json")
    fp32 = read(root / "oracle" / tag / "f32-compare.json")
    dense = read(root / f"{tag}-test.json")
    baseline = read(root / "loyal-test.json")
    check_dense_pair(dense, baseline)
    if baseline["model_sha256"] != comparison["reference_sha256"]:
        raise ValueError("Wrong reference model in dense test")
    evidence = dict(export=exported["output_sha256"], stored_weights=checked["output_sha256"],
                    round_trip=comparison["student_sha256"], packed_logits=oracle["sha256"],
                    fp32_logits=fp32["source_sha256"], dense_test=dense["model_sha256"],
                    tokenization=read(root / f"{tag}-tokens.json")["model_sha256"])
    if (root / f"{tag}-blocks.json").exists():
        for name in (tag, "loyal"):
            native = read(root / f"{name}-blocks.json")
            if (not native["passed"] or native["values"] != comparison["totals"]["parameters"]
                    or native["counts"]["TQ1_0"]["blocks"] != checked["groups"]
                    or native["model_sha256"] != comparison["student_sha256" if name == tag else "reference_sha256"]):
                raise ValueError(f"Wrong full GGML comparison for {name}")
            if name == tag:
                evidence["all_native_blocks"] = native["model_sha256"]
    if (root / f"{tag}-smoke.json").exists():
        evidence["chat"] = read(root / f"{tag}-smoke.json")["model_sha256"]
    if (root / f"{tag}-cpu-smoke.json").exists():
        evidence["cpu_chat"] = read(root / f"{tag}-cpu-smoke.json")["model_sha256"]
    if (root / f"{tag}-bench.sha256").exists():
        evidence["bench"] = (root / f"{tag}-bench.sha256").read_text().split()[0]
    if (root / f"{tag}-focus-test.json").exists():
        focus = read(root / f"{tag}-focus-test.json")
        loyal = read(root / "loyal-focus-test.json")
        if loyal["model_sha256"] != comparison["reference_sha256"]:
            raise ValueError("Unexpected reference for specialized test")
        check_focus_pair(focus, loyal)
        expected = read(root / "focus/audit.json")["fields"]["test"]
        counts = {k: {key: v[key] for key in ("count", "tokens")} for k, v in focus["action_fields"].items()}
        if expected != counts:
            raise ValueError("Field counts do not match the focus input audit")
        evidence["focus_test"] = focus["model_sha256"]
    for task in TASKS:
        if task in models[tag]:
            evidence[task] = read(root / task / f"{tag}.settings.json")["sha256"]
    if tag+"-think-full" in models:
        evidence["thinking"] = read(root / "ifeval" / f"{tag}-think-full.settings.json")["sha256"]
    for key in ("packed_test", "packed_test-full"):
        if key in models[tag]:
            evidence[key] = models[tag][key]["model_sha256"]
    artifact = verified_artifact(root / f"{tag}.gguf", evidence)
    if not (artifact["bytes"] == exported["bytes"] == comparison["reference_bytes"] == comparison["student_bytes"]
            and checked["groups"] == comparison["totals"]["blocks"] and not comparison["totals"]["student_non172"]
            and checked["source_sha256"] == exported["source_sha256"]):
        raise ValueError("Inconsistent export, layout or group counts")
    artifact.update(source_sha256=exported["source_sha256"], weights_sha256=exported["weights_sha256"],
                    reference_sha256=comparison["reference_sha256"], passed_packed=oracle["passed"],
                    passed_fp32=fp32["passed"])
    return artifact


def paired(first, second):
    if first.keys() != second.keys() or not first:
        raise ValueError("Mismatched or empty comparison keys")
    keys = sorted(first)
    diff = np.asarray([int(first[k])-int(second[k]) for k in keys], dtype=np.int8)
    rng = np.random.default_rng(38)
    estimates = rng.choice(diff, size=(10000, len(diff))).mean(1)
    return dict(n=len(diff), won=int((diff > 0).sum()), lost=int((diff < 0).sum()),
                delta=float(diff.mean()), ci95=np.quantile(estimates, [.025, .975]).tolist())


def verify_settings(first, second):
    for key in ("thinking", "parallel", "context", "temperature", "max_new_tokens", "seed"):
        if key not in first or key not in second or first[key] != second[key]:
            raise ValueError(f"Mismatched {key} in generation settings")
    # Early, completed IFEval runs recorded each prompt length but no token hash.
    if "data_id" in first and "data_id" in second and first["data_id"] != second["data_id"]:
        raise ValueError("Mismatched data_id in generation settings")
    for key in ("max_steps", "reasoning_effort", "simulator", "seed_schedule",
                "top_k", "top_p", "min_p", "presence_penalty", "repeat_last_n"):
        if first.get(key) != second.get(key):
            raise ValueError(f"Different {key} settings")


def verify_pair(first, second, first_tokens, second_tokens):
    verify_settings(first, second)
    if not first_tokens or first_tokens != second_tokens:
        raise ValueError("Mismatched prompt lengths or keys")


def turn_prefixes(rows):
    """At each depth count every task with that many user turns, including earlier failures."""
    prefixes = {}
    for row in rows:
        n, done = int(row["turns"]), int(row["completed"])
        if not 0 <= done <= n or n < 1:
            raise ValueError("Invalid agent turn counts")
        for depth in range(1, n + 1):
            prefixes.setdefault(str(depth), {})[row["key"]] = done >= depth
    return prefixes


def compare_task(dest, passes, first, second, task):
    settings = [read(dest / task / f"{tag}.settings.json") for tag in (first, second)]
    counts, progress = [], []
    for tag in (first, second):
        with (dest / task / f"{tag}.csv").open() as data:
            rows = list(csv.DictReader(data))
            counts.append({r["key"]: int(r["prompt_tokens"]) for r in rows})
            if task in AGENT_TASKS:
                progress.append(turn_prefixes(rows))
    verify_pair(*settings, *counts)
    pair = cluster_pair if task == "when" else paired
    result = pair(passes[first, task], passes[second, task])
    result["input_check"] = "token_hash" if all("data_id" in s for s in settings) else "keys_and_lengths"
    if task in AGENT_TASKS:
        a, b = progress
        if a.keys() != b.keys() or any(a[k].keys() != b[k].keys() for k in a):
            raise ValueError("Inconsistent agent turn counts")
        result["through_turn"] = {k: paired(a[k], b[k]) for k in a}
        skip = {issue["key"] for issue in read(dest / "agent-audit.json")["schema_issues"]}
        if not skip.issubset(counts[0]):
            raise ValueError("Unknown schema exclusion")
        result["schema_consistent"] = paired(*({k: ok for k, ok in passes[tag, task].items() if k not in skip}
                                                 for tag in (first, second)))
    if task in CHOICE_TASKS:
        keys = [set(read(dest / task / f"{tag}.scores.json")["excluded"]) for tag in (first, second)]
        if keys[0] != keys[1] or not keys[0].issubset({task + "/" + k for k in counts[0]}):
            raise ValueError("Unknown or inconsistent training exclusions")
        filtered = [{k: val for k, val in passes[tag, task].items() if task + "/" + k not in keys[0]}
                    for tag in (first, second)]
        result["filtered"] = pair(*filtered)
    if task == "when":
        joint = []
        for tag in (first, second):
            passed = passes[tag, task]
            joint.append({k.split("/")[0]: flag and passed[k.split("/")[0]+"/cannot_answer"]
                          for k, flag in passed.items() if k.endswith("/tool_call")})
        result["both"] = paired(*joint)
    return result


def paired_ppl(first, second, exclude=()):
    if (first["context"], first["chunks"]) != (second["context"], second["chunks"]):
        raise ValueError("Different evaluation windows")

    def windows(item):
        # llama-perplexity prints the rounded running estimate after each chunk.
        p = np.asarray(item["cumulative"])
        return np.diff(np.log(p) * np.arange(1, len(p)+1), prepend=0.)

    if not set(exclude) < set(range(first["chunks"])):
        raise ValueError("Invalid window exclusion")
    keep = np.ones(first["chunks"], dtype=bool)
    if len(exclude):
        keep[list(exclude)] = False
    a, b = windows(first)[keep], windows(second)[keep]
    diff = a - b
    estimates = np.random.default_rng(38).choice(diff, size=(10000, len(diff))).mean(1)
    return dict(chunks=len(diff), ratio=math.exp(float(diff.mean())),
                first_ppl=math.exp(float(a.mean())), second_ppl=math.exp(float(b.mean())),
                approximate_ci95=np.exp(np.quantile(estimates, [.025, .975])).tolist())


def corpus_audit(root, models, tags):
    """Verify the model IDs, token sequences and overlap masks for complete test windows."""
    tokens = [read(root / f"{tag}-tokens.json") for tag in tags]
    audit = read(root / "text-overlap.json")
    with np.load(root / "text-overlap.npz") as masks:
        mask = masks["full_test_wiki"]
    domain = audit["domains"]["full_test_wiki"]
    if hashlib.sha256(mask).hexdigest() != domain["mask_sha256"]:
        raise ValueError("Changed test exclusion mask")
    for tag, record in zip(tags, tokens, strict=True):
        if record["test"] != tokens[0]["test"] or record["valid"] != tokens[0]["valid"]:
            raise ValueError(f"Different WikiText token sequence in {tag}")
        full, short = (models[tag][k] for k in ("packed_test-full", "packed_test"))
        if not (record["test"]["complete_tokens_sha256"] == domain["tokens_sha256"]
                and (full["chunks"], full["context"]) == mask.shape
                and record["model_sha256"] == full["model_sha256"] == short["model_sha256"]
                and (short["chunks"], short["context"]) == (32, 2048)):
            raise ValueError(f"Different model or windows in {tag}")
    return dict(tokens=tokens[0]["test"], affected_indices=np.flatnonzero(mask.any(axis=1)).tolist(),
                scored_covered=domain["scored_covered"], scored=domain["scored"])


def copy_result(root, dest, relative):
    src = root / relative
    if src.exists():
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(src, target)


def collect_retrieval(root, dest, models, tags):
    from .retrieval import LENGTHS

    expected = {f"{n}-{d}": n - 16 for n in LENGTHS for d in (10, 50, 90)}
    baseline = None
    for tag in tags:
        path = root / "retrieval" / f"{tag}.jsonl"
        settings = read(path.with_suffix(".settings.json"))
        scores = read(path.with_suffix(".scores.json"))
        cases = list(jsonl(path))
        lengths = {c["key"]: c["prompt_tokens"] for c in cases}
        if (settings["sha256"] != models[tag]["packed_test"]["model_sha256"]
                or len(cases) != len(expected) or lengths != expected):
            raise ValueError(f"Wrong retrieval model or inputs for {tag}")
        counts = {str(n): 0 for n in LENGTHS}
        inputs = {}
        for c in cases:
            if (c["key"] != f"{c['context']}-{c['depth']}"
                    or c["correct"] != (c["response"] == c["answer"] and c["stop"] != "limit")):
                raise ValueError(f"Wrong retrieval score for {tag}")
            counts[str(c["context"])] += int(c["correct"])
            inputs[c["key"]] = (c["label"], c["answer"], c["tokens_sha256"])
        if scores != dict(count=len(expected), correct=sum(counts.values()), correct_by_context=counts):
            raise ValueError(f"Wrong retrieval score totals for {tag}")
        if baseline is None:
            baseline = (settings, inputs)
        else:
            if inputs != baseline[1]:
                raise ValueError("Different retrieval inputs")
            verify_pair(baseline[0], settings, expected, lengths)
        for suffix in (".jsonl", ".settings.json", ".scores.json"):
            copy_result(root, dest, f"retrieval/{tag}{suffix}")
        models[tag]["retrieval"] = scores


def projection_summary(tensors):
    """Weight agreement rates by elements, but average matrix-level scale ratios by matrix."""
    groups = {}
    for t in tensors:
        if t["type"] == "TQ1_0":
            groups.setdefault(t["name"].split(".")[-2], []).append(t)
    result = []
    for name, items in sorted(groups.items()):
        trits = sum(t["numel"] for t in items)
        blocks = sum(t["blocks"] for t in items)
        result.append(dict(projection=name, matrices=len(items), trits=trits, blocks=blocks,
                           trit_agreement=sum(t["matches"] for t in items)/trits,
                           opposite_signs=sum(t["opposite_signs"] for t in items),
                           block_agreement=sum(t["matched_blocks"] for t in items)/blocks,
                           scale_agreement=sum(t["matched_scales"] for t in items)/blocks,
                           mean_scale_ratio=math.fsum(t["scale_ratio"] for t in items)/len(items),
                           mean_scale_relative_l2=math.fsum(t["scale_rel_l2"] for t in items)/len(items)))
    return result


def speed_record(trials):
    fields = ("build_commit", "gpu_info", "backends", "n_threads", "n_batch", "n_ubatch",
              "n_gpu_layers", "flash_attn")
    if len(trials) != 2:
        raise ValueError("Expected a prefill trial and a decode trial")
    settings = {k: trials[0][k] for k in fields}
    measurements = {"settings": settings}
    for trial in trials:
        if any(trial[k] != v for k, v in settings.items()) or len(trial["samples_ts"]) != 5:
            raise ValueError("Inconsistent timing configuration or missing repeats")
        mode = {(512, 0): "prefill", (0, 128): "decode"}.get((trial["n_prompt"], trial["n_gen"]))
        if mode is None or mode in measurements:
            raise ValueError("Unexpected measurement length")
        measurements[mode] = dict(tokens_per_second=trial["avg_ts"], stddev=trial["stddev_ts"])
    return measurements


def batch_speed(rows):
    expected = dict(pp=128, tg=96, n_batch=4096, n_ubatch=1024, n_gpu_layers=99, n_kv_max=32768,
                    is_pp_shared=0, flash_attn=1, n_threads=8, n_threads_batch=8)
    if [row["pl"] for row in rows] != [1, 2, 4, 8, 12, 16, 24, 32]:
        raise ValueError("Inconsistent batch sizes")
    rates = {}
    for row in rows:
        size, elapsed, speed = row["pl"], row["t_tg"], row["speed_tg"]
        if (not expected.items() <= row.items() or not (0 < elapsed < math.inf)
                or not math.isclose(size*row["tg"]/elapsed, speed, rel_tol=1e-5)):
            raise ValueError("Invalid batched measurement")
        rates[str(size)] = dict(total=speed, per_stream=speed/size)
    return rates


def collect_inference(root, dest, task, tag):
    source = root / task / f"{tag}.jsonl"
    raw = list(jsonl(source))
    if len(raw) != len({x["key"] for x in raw}):
        raise ValueError(f"Duplicate response keys in {source}")
    scores = read(source.with_suffix(".scores.json"))
    scores["raw_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    for suffix in ("settings.json", "flags.json", "scores.json"):
        copy_result(root, dest, f"{task}/{tag}.{suffix}")
    if task == "ifeval":
        samples = {r["key"]: r for r in raw if isinstance(r["key"], str)}
        save(dest / task / f"{tag}.samples.json",
             [dict(prompt=t, **samples[f"sample_{i}"]) for i, t in enumerate(SAMPLES)])
        raw = [r for r in raw if isinstance(r["key"], int)]
        flags = read(source.with_suffix(".flags.json"))
        if len(raw) != len(flags):
            raise ValueError(f"Missing IFEval scores for {tag}")
        passed = {k: all(v[0]) for k, v in flags.items()}
        if raw and sum(passed.values()) != scores["strict"]["passed"]:
            raise ValueError("Incorrect strict pass count")
        scores["empty"] = sum(not r["response"].strip() for r in raw)
        scores["strict_pass_at_limit"] = sum(r["stop"] == "limit" and passed[str(r["key"])] for r in raw)
    elif task == "bfcl":
        passed = {k: v == "pass" for k, v in read(source.with_suffix(".flags.json")).items()}
        if sum(passed.values()) != sum(scores[k].get("pass", 0) for k in ("simple", "multiple", "irrelevance")):
            raise ValueError("Incorrect tool pass count")
    elif task in AGENT_TASKS:
        passed = {r["key"]: r["correct"] for r in raw}
        if (not len(raw) == scores["replayed"] == scores["episodes"]
                or sum(passed.values()) != scores["passed"]
                or sum(r["completed"] for r in raw) != scores["prefix_turns"]
                or sum(r["turns"] for r in raw) != scores["turns"]
                or any(r["correct"] != (r["failure"] is None and r["completed"] == r["turns"]) for r in raw)
                or Counter(r["failure"] for r in raw if r["failure"]) != scores["failures"]):
            raise ValueError("Inconsistent agent trace summaries")
        prefixes = turn_prefixes(raw)
        scores["through_turn"] = {}
        for depth, outcomes in prefixes.items():
            reached = len(outcomes) if depth == "1" else sum(prefixes[str(int(depth)-1)][k] for k in outcomes)
            scores["through_turn"][depth] = dict(eligible=len(outcomes), reached=reached, passed=sum(outcomes.values()))
        if all("trace" in row for row in raw):
            scores["observations"] = trace_stats(raw)
            if scores["observations"]["total_observations"] != scores["calls"]:
                raise ValueError("Agent observation count differs from action count")
        if (root / "agent-audit.json").exists():
            skip = {issue["key"] for issue in read(root / "agent-audit.json")["schema_issues"]}
            kept = [ok for k, ok in passed.items() if k not in skip]
            scores["schema_consistent"] = dict(episodes=len(kept), passed=sum(kept), excluded=sorted(skip))
    elif task in ("gsm8k", "aime"):
        passed = {k: v[0] for k, v in read(source.with_suffix(".flags.json")).items()}
        if sum(passed.values()) != scores["strict"]:
            raise ValueError("Incorrect arithmetic pass count")
    else:
        passed = {r["key"]: r["choice"] == r["answer"] for r in raw}
        if sum(passed.values()) != scores["all"]["correct"]:
            raise ValueError("Incorrect multiple-choice pass count")
        if task == "when":
            from .arc import report
            actual = report(raw, set(scores["excluded"]), task)
            if (any(scores[k] != v for k, v in actual.items()) or actual["both"]["questions"] != 1295
                    or actual["matched_options"]["questions"] != 166 or actual["all_three"]["questions"] != 1062):
                raise ValueError("Inconsistent When2Call decisions")
    if set(passed) != {str(r["key"]) for r in raw}:
        raise ValueError(f"Response and score keys differ in {source}")
    with (dest / task / f"{tag}.csv").open("w", newline="") as out:
        fields = ["key", "prompt_tokens", "pass"]
        if task in AGENT_TASKS:
            fields += ["generated", "turns", "completed", "calls", "failure"]
        else:
            fields += ["choice", "answer"] if task in CHOICE_TASKS else ["generated", "stop"]
        writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in sorted(raw, key=lambda r: r["key"]):
            writer.writerow({**row, "pass": int(passed[str(row["key"])])})
    return scores, passed


def check_history(rows, required, tokens_per_step):
    for index, row in enumerate(rows, 1):
        if row["step"] != index:
            raise ValueError(f"Missing or duplicate training step at {index}")
        if row["tokens"] != index * tokens_per_step:
            raise ValueError(f"Incorrect cumulative tokens at {index}")
        if (not all(math.isfinite(v) for v in row.values()) or not 0 <= row["top1"] <= 1
                or row["grad_norm"] < 0 or row["lr"] < 0):
            raise ValueError(f"Invalid gradient, loss or training statistics at {index}")
    if required is not None and len(rows) != required:
        raise ValueError(f"Training incomplete, expected {required} steps and found {len(rows)}")


def collect_training(root, dest, run):
    for filename in ("run.json", "train.jsonl", "selection.json"):
        copy_result(root, dest, f"{run}/{filename}")
    for record in (root / run).glob("resume-*"):
        if record.suffix in (".json", ".sha256"):
            copy_result(root, dest, record.relative_to(root))
    rows = list(jsonl(dest / run / "train.jsonl"))
    config = read(root / run / "run.json")
    required = config["steps"] if (root / run / "selection.json").exists() else None
    train = np.load(Path(config["args"]["data"]) / "train.npy", mmap_mode="r")
    check_history(rows, required, config["batch"] * train.shape[1])
    losses = {row["step"]: row for row in rows}
    history = []
    previous = 0
    for file in sorted((root / run).glob("dev-*.json")):
        copy_result(root, dest, Path(run) / file.name)
        dev = read(file)
        step = dev["step"]
        interval = [losses[i] for i in range(previous+1, step+1)]
        row = dict(step=step, tokens=dev["tokens"], train_kl=np.mean([r["kl"] for r in interval]),
                   kl=dev["overall"]["kl"], top1=dev["overall"]["top1"], ppl=dev["overall"]["ppl"],
                   lr=losses[step]["lr"],
                   elapsed=losses[step]["elapsed"], peak_gib=losses[step]["peak_gib"])
        if "objective" in dev["overall"]:
            row.update(objective=dev["overall"]["objective"],
                       train_objective=np.mean([r["objective"] for r in interval]))
            for category, item in dev["categories"].items():
                row[category+"_kl"] = item["kl"]
                row[category+"_nll"] = item["nll"]
        else:
            row["wiki_ppl"] = dev["domains"]["wiki"]["ppl"]
        history.append(row)
        previous = step
    if history:
        with (dest / run / "curve.csv").open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
    return history


def matched_control(baseline, alternative, first, second):
    """Compare the same evaluation steps and effective batches, allowing gradient accumulation."""
    for key in ("teacher_id", "steps", "warmup", "lr", "floor", "batch", "clip", "init_sha256"):
        if baseline[key] != alternative[key]:
            raise ValueError(f"Incompatible {key} in control")
    steps = [64, 128, 192]
    by_step = [{row["step"]: row for row in rows} for rows in (first, second)]
    if any(step not in table for step in steps for table in by_step) or any(
            by_step[0][step]["tokens"] != by_step[1][step]["tokens"] for step in steps):
        raise ValueError("Expected matched steps and token counts")
    info = dict(steps=steps, same_source=baseline["source_sha256"] == alternative["source_sha256"])
    for metric in ("kl", "top1"):
        ref, ctrl = [math.fsum(table[step][metric] for step in steps) / len(steps) for table in by_step]
        info.update({metric + "_baseline": ref, metric + "_control": ctrl, metric + "_delta": ctrl-ref})
    return info


def quantify_recovery(root, dest, summary, passes, ptq, general, specialist):
    tags = ["bf16", ptq, general, specialist, "loyal"]
    counts = dict(ifeval=541, bfcl=840, agent=200, gsm8k=1319, aime=60, arc=1172, ceval=1346, when=3652)
    counts["agent-sampling"] = 200
    ptq_hash = read(root / "admm.json")["sha256"]
    if ptq_hash != summary["artifact"]["source_sha256"] or ptq_hash != summary["agent_artifact"]["source_sha256"]:
        raise ValueError("The PTQ baseline is not the source of both candidates")
    hashes = {k: read(root / f"{k}-tokens.json")["model_sha256"] for k in tags}
    if hashes[ptq] != ptq_hash or hashes["loyal"] != summary["artifact"]["reference_sha256"]:
        raise ValueError("Recovery comparison uses the wrong PTQ or release checkpoint")
    if (root / f"{ptq}-blocks.json").exists():
        blocks = read(root / f"{ptq}-blocks.json")
        if not blocks["passed"] or blocks["model_sha256"] != ptq_hash:
            raise ValueError("Unverified PTQ block data")
    if (root / f"{ptq}-focus-test.json").exists():
        ptq_focus = read(root / f"{ptq}-focus-test.json")
        if ptq_focus["model_sha256"] != ptq_hash:
            raise ValueError("Unverified PTQ focused test")
        check_focus_pair(ptq_focus, read(root / "loyal-focus-test.json"))
    results = {}
    for task, size in counts.items():
        if (ptq, task) not in passes:
            continue
        for tag in tags:
            settings = read(dest / task / f"{tag}.settings.json")
            if "sha256" not in settings and task == "ifeval" and tag in ("loyal", "bf16"):
                if settings["bytes"] != Path(settings["model"]).stat().st_size:
                    raise ValueError(f"Changed {tag} file size")
            elif settings["sha256"] != hashes[tag]:
                raise ValueError(f"Wrong model hash for {task}/{tag}")
            if len(passes[tag, task]) != size:
                raise ValueError(f"Incomplete recovery evaluation for {task}/{tag}")
        results[task] = by_group(task, [passes[tag, task] for tag in tags])
        for first, second in ((ptq, "bf16"), (general, ptq), (specialist, ptq), ("loyal", ptq), ("loyal", "bf16")):
            paired_results = summary["paired"].setdefault(f"{first}_minus_{second}", {})
            paired_results[task] = compare_task(dest, passes, first, second, task)
    if not {"ifeval", "bfcl", "agent", "gsm8k"} <= results.keys():
        raise ValueError("Missing core PTQ tasks in recovery comparison")
    summary["recovery"] = results
    save(dest / "recovery.json", dict(checkpoints=tags, hashes=hashes, tasks=results))


def check_uniform(root, dest, summary, passes, general, specialist):
    pick = read(root / "uniform-d/selection.json")
    candidate = pick["candidates"][pick["selected"]]
    config = read(root / "uniform-d/run.json")
    if not (config["uniform_kl"] and config["run_id"] == pick["run_id"]
            and config["init_sha256"] == summary["artifact"]["weights_sha256"]
            and pick["criterion"] == "objective"
            and candidate["objective"] == min(c["objective"] for c in pick["candidates"].values())):
        raise ValueError("Unexpected selection for the uniform KL control")
    measured = read(root / "uniform-focus-test.json")
    check_focus_pair(measured, read(root / f"{specialist}-focus-test.json"))
    evidence = dict(focused_test=measured["model_sha256"], selection=candidate["sha256"],
                    tokens=read(root / "uniform-tokens.json")["model_sha256"])
    for task in TASKS:
        if ("uniform", task) not in passes:
            continue
        evidence[task] = read(dest / task / "uniform.settings.json")["sha256"]
        for name in (general, specialist):
            result = summary["paired"].setdefault(f"{name}_minus_uniform", {})
            result[task] = compare_task(dest, passes, name, "uniform", task)
    summary["uniform_artifact"] = verified_artifact(root / (pick["selected"]+".gguf"), evidence)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tags", nargs="+", required=True)
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--stages", nargs="+", help="Main training runs in order, without controls")
    p.add_argument("--student")
    p.add_argument("--specialist", help="Also verify the student continued on agent and reasoning data")
    p.add_argument("--before", help="Tag of the calibrated ADMM GGUF evaluated before any distillation")
    args = p.parse_args()
    root, dest = args.root, args.output
    if root.resolve() == dest.resolve():
        raise ValueError("Keep the report separate from raw measurements")
    if args.stages and (not args.student or set(args.stages) - set(args.runs)):
        p.error("--stages requires --student and the corresponding --runs")
    if args.specialist and (not args.stages or "focus-d" not in args.runs):
        p.error("--specialist requires the main --stages and focus-d in --runs")
    if args.before and (not args.specialist or args.before not in args.tags):
        p.error("--before requires --specialist and the pre-distillation tag in --tags")
    dest.mkdir(parents=True, exist_ok=True)
    summary = {"models": {}, "runs": {}, "paired": {}, "controls": {}}
    passes = {}
    for split in ("data", "extended", "continuation", "focus"):
        for task in ("ceval", "agent", "when"):
            copy_result(root, dest, f"{split}/overlap-{task}.json")
    for rel in ("data/blocks.json", "data/overlap.json", "data/overlap-full.json",
                "extended/blocks.json", "extended/overlap.json", "extended/overlap-full.json",
                "sweep.json", "head-probe.json", "head-probe-rerun.json", "collect.log",
                "input-check.json", "cache-check.json", "check-inputs.log", "check-all-inputs.log", "integration-2.log", "benchmark.json",
                "text-overlap.json", "text-overlap.npz", "recipe-pilot.log", "cpu-encode-build.log",
                "ranks.json", "ranks.log", "unit-cpu-full.log", "agent-audit.json", "sampling-check.json",
                "focus/repeated.sha256", "check-agent-inputs.log", "integration-student.log", "when-audit.json",
                "integration-ptq.log", "extend-selection.log",
                "check-all-86.log", "when-fetch.log",
                "focus/blocks.json", "focus/audit.json", "focus/overlap-full.json",
                "focus/text-overlap.json", "focus/text-overlap.npz", "focus.log", "focus-pilot.log",
                "teacher-focus.log", "focus-pilot/blocks.json", "text-overlap-abc.json",
                "benchmark-repeat.json", "benchmark.log",
                "integration-a.log", "integration-final.log", "ceval-fetch-verified.log", "valid-full-rerun.json",
                "loyal-valid-full-original-ppl.log",
                "rescore-ifeval.json", "rescore-ifeval.log", "continuation/blocks.json", "compare-runtime.json",
                "continuation/overlap-full.json", "teacher-continuation.log",
                "teacher.log", "teacher-extended.log", "hidden.log", "oracle/teacher/check.json",
                "oracle/teacher/tools-256.comparison.json", "oracle/teacher/prefill.json"):
        copy_result(root, dest, rel)
    for run in args.runs:
        summary["runs"][run] = collect_training(root, dest, run)
    if all(k in args.runs and (root / k / "selection.json").exists() for k in ("focus-d", "uniform-d")):
        summary["controls"]["focus_minus_uniform"] = matched_training(
            read(root / "focus-d/run.json"), read(root / "uniform-d/run.json"),
            summary["runs"]["focus-d"], summary["runs"]["uniform-d"])
    for name in ("aux-a", "fixed-a"):
        if "scale-a" in args.runs and name in args.runs and len(summary["runs"][name]) >= 3:
            summary["controls"][name] = matched_control(
                read(root / "scale-a/run.json"), read(root / name / "run.json"),
                summary["runs"]["scale-a"], summary["runs"][name])
    for tag in args.tags:
        record = {}
        for suffix in (".json", ".verified.json", "-compare.json", "-smoke.json", "-cpu-smoke.json",
                       "-bench.json", "-bench.sha256",
                       "-tokens.json", "-blocks.json", "-blocks.log", ".recipe.zip.json", "-rebuilt.gguf.json",
                       "-batched.jsonl", "-batched.sha256",
                       "-recipe-pack.log", "-recipe-restore.log", "-recipe-verify.log"):
            copy_result(root, dest, tag + suffix)
        speed = root / f"{tag}-bench.json"
        if speed.exists():
            record["speed"] = speed_record(read(speed))
            record["speed"]["sha256"] = speed.with_suffix(".sha256").read_text().split()[0]
        batched = root / f"{tag}-batched.jsonl"
        if batched.exists():
            digest = batched.with_suffix(".sha256").read_text().split()[0]
            if speed.exists() and digest != record["speed"]["sha256"]:
                raise ValueError(f"Different models in throughput tests for {tag}")
            record["batched"] = dict(sha256=digest, rates=batch_speed(list(jsonl(batched))))
        comparison = root / f"{tag}-compare.json"
        if comparison.exists():
            report = read(comparison)
            rows = projection_summary(report["tensors"])
            with (dest / f"{tag}-projections.csv").open("w", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            record["comparison"] = dict(reference_sha256=report["reference_sha256"], **report["totals"])
        for split in ("valid", "test", "valid-full", "test-full"):
            log = root / f"{tag}-{split}-ppl.log"
            if tag == "loyal" and split == "valid" and not log.exists():
                log = root / "loyal-dev-ppl.log"
            if log.exists():
                record[f"packed_{split}"] = perplexity_record(log)
                copy_result(root, dest, log.name)
        for split in ("dev", "test"):
            focus_report = root / f"{tag}-focus-{split}.json"
            if focus_report.exists():
                copy_result(root, dest, focus_report.name)
                data = read(focus_report)
                record["focus_"+split] = {k: data[k] for k in ("overall", "categories", "domains", "action_fields")
                                          if k in data}
            metric = root / f"{tag}-{split}.json"
            if metric.exists():
                copy_result(root, dest, metric.name)
                data = read(metric)
                record[split] = data["overall"]
                for subset in ("responses", "unmatched", "unmatched_responses"):
                    if subset in data:
                        record[split + "_" + subset] = data[subset]["overall"]
        for task in TASKS:
            if (root / task / f"{tag}.scores.json").exists():
                scores, flags = collect_inference(root, dest, task, tag)
                record[task] = scores
                passes[tag, task] = flags
        for name in ("report.json", "f32-compare.json", "top1.json"):
            copy_result(root, dest, f"oracle/{tag}/{name}")
        summary["models"][tag] = record
    for student in filter(None, (args.student, args.specialist)):
        extra = student == args.specialist
        prefix = "agent_" if extra else ""
        comparisons = ["loyal", "bf16"] + ([args.student] if extra else [])
        candidate = summary["models"][student]
        model = check_student(root, student, summary["models"])
        summary[prefix+"artifact"] = model
        corpus = corpus_audit(root, summary["models"], [student, *comparisons])
        summary["test_corpus"] = corpus
        if (root / "retrieval" / f"{student}.scores.json").exists():
            collect_retrieval(root, dest, summary["models"], [student, *comparisons])
        if args.stages:
            stages = args.stages + (["focus-d"] if extra else [])
            summary[prefix+"lineage"] = training_lineage(root, stages, model)
        (dest / (prefix+"artifact.sha256")).write_text(f"{model['sha256']}  {model['path']}\n")
        if (root / f"{student}.recipe.zip").exists():
            recipe = check_recipe(root, student, model)
            summary[prefix+"recipe"] = recipe
            (dest / (prefix+"recipe.sha256")).write_text(f"{recipe['sha256']}  {recipe['path']}\n")
        for tag in comparisons:
            reference = summary["models"][tag]
            if "speed" in candidate and (reference["speed"]["settings"] != candidate["speed"]["settings"]
                    or reference["speed"]["sha256"] != reference["packed_test"]["model_sha256"]):
                raise ValueError(f"Timing setup or model mismatch for {tag}")
            result = {}
            for task in TASKS:
                if task in candidate:
                    result[task] = compare_task(dest, passes, student, tag, task)
            if passes.get((student+"-think-full", "ifeval")):
                result["ifeval_thinking"] = compare_task(dest, passes, student+"-think-full",
                                                        tag+"-think-full", "ifeval")
            result["packed_test"] = paired_ppl(candidate["packed_test"], reference["packed_test"])
            if "packed_test-full" in candidate:
                result["packed_test-full"] = paired_ppl(candidate["packed_test-full"], reference["packed_test-full"])
                result["packed_test-unmatched"] = paired_ppl(
                    candidate["packed_test-full"], reference["packed_test-full"], exclude=corpus["affected_indices"])
            summary["paired"][f"{student}_minus_{tag}"] = result
    if args.before:
        quantify_recovery(root, dest, summary, passes, args.before, args.student, args.specialist)
    if args.specialist and "uniform" in args.tags:
        check_uniform(root, dest, summary, passes, args.student, args.specialist)
        from .scale_changes import compare_branches
        changes = compare_branches(summary["artifact"], summary["agent_artifact"], summary["uniform_artifact"])
        save(dest / "scale-changes.json", changes)
        summary["controls"]["branch_scales"] = changes["overall"]
    save(dest / "summary.json", summary)
    print(f"Collected {len(args.tags)} models in {dest}")


if __name__ == "__main__":
    main()
