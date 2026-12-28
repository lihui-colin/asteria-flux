"""Distill a calibrated TQ1 student against cached BF16 teacher distributions."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
import torch
import torch.distributed as dist

from asteria_flux.models.qwen3_5 import load_model
from asteria_flux.quantization.student import HalfGate, auxiliary_kind
from .actions import mark_literals
from .batch_schedule import general_only_prefix, stratified_prefix, training_starts
from .compare import digest
from .forward import deterministic_training, enable_fast_prefill
from .metrics import FOCUS_NAMES, FOCUS_NLL, FOCUS_WEIGHTS, distribution_metrics, evaluate, focus_terms, validate_split
from .teacher import source_id


def optimizer_groups(model, *, auxiliary=False):
    scales = [p for k, p in model.named_parameters() if k.endswith(".log_scale")]
    groups = [{"params": scales, "lr_ratio": 1.}]
    if auxiliary:
        norms, gates = [], []
        for name, p in list(model.named_parameters()):
            kind = auxiliary_kind(name)
            if kind == "norm":
                if p.dtype != torch.float32:
                    raise ValueError(f"Expected FP32 gain at {name}")
                norms.append(p.requires_grad_(True))
            elif kind == "gate":
                gate = HalfGate(p)
                model.set_submodule(name.removesuffix(".weight"), gate)
                gates.append(gate.weight)
        groups.extend([{"params": norms, "lr_ratio": .1}, {"params": gates, "lr_ratio": .005}])
    return groups


def instruction_batches(data, rows, batch, eligible, *, writing=False):
    """Retain audited whole batches containing a writing or constraint example."""
    path = data / "origins.npy"
    origins = np.load(path)
    blocks = json.loads((data / "blocks.json").read_text())["splits"]["train"]
    if origins.shape != (rows,) or Counter(origins.tolist()) != {k: v["rows"] for k, v in blocks.items()}:
        raise ValueError("Inconsistent focused training origins")
    if writing:
        writing_domains = {"constraints", "no_tool", "language", "composed", "paragraphs",
                           "upper", "lower", "no_comma"}
        allowed = writing_domains | {"math", "arithmetic"}
        starts = []
        for start in eligible:
            kinds = set(origins[start:start+batch])
            if kinds <= allowed and kinds & writing_domains:
                starts.append(start)
        return starts, dict(writing_batches=True, origins_sha256=digest(path))
    has_instruction = np.isin(origins, ["constraints", "no_tool"])
    starts = [i for i in eligible if has_instruction[i:i+batch].any()]
    return starts, dict(instruction_batches=True, origins_sha256=digest(path))


def cached_batch(cache, train, key, start, batch, shard_size, device):
    pieces = []
    for i in range(start // shard_size * shard_size, start + batch, shard_size):
        lo, hi = max(0, start-i), min(shard_size, start+batch-i)
        with safe_open(cache / f"{i:06d}.safetensors", framework="pt") as f:
            if (f.metadata()["input_id"] != key or
                    not np.array_equal(f.get_slice("ids")[lo:hi].numpy(), train[i+lo:i+hi])):
                raise ValueError(f"Inconsistent teacher data at {i}")
            pieces.append(f.get_slice("hidden")[lo:hi].to(device))
    ids = torch.tensor(train[start:start+batch], dtype=torch.long, device=device)
    return ids, torch.cat(pieces) if len(pieces) > 1 else pieces[0]


def focus_inputs(data, train, *, uniform_kl=False, literal_tokenizer=None, response_loss=False,
                 assistant_ce=False):
    info = json.loads((data / "blocks.json").read_text())
    labels = np.load(data / "labels.npy", mmap_mode="r")
    sha = hashlib.sha256(labels).hexdigest()
    if (sha != info["labels_sha256"] or hashlib.sha256(train).hexdigest() != info["train_tokens_sha256"]
            or labels.shape != train.shape or labels.dtype != np.uint8 or labels.max() >= len(FOCUS_NAMES)
            or labels[:, -1].any() or not labels.any(axis=1).all()):
        raise ValueError("Inconsistent focus data or label matrix")
    if uniform_kl and (literal_tokenizer is not None or response_loss or assistant_ce):
        raise ValueError("Supervised targets are incompatible with uniform KL")
    if uniform_kl and "format_practice" in info:
        raise ValueError("The format curriculum requires the supervised loss")
    if uniform_kl:
        # Class 1 has no hard labels. A constant positive weight cancels in
        # per-sequence normalization, keeping every original padding boundary.
        if FOCUS_NLL[1] or FOCUS_WEIGHTS[1] <= 0:
            raise ValueError("The context class must use pure KL")
        return (labels != 0).astype(np.uint8), dict(
            focused=True, uniform_kl=True, labels_sha256=sha, categories=FOCUS_NAMES,
            loss_weights=tuple(float(i > 0) for i in range(len(FOCUS_NAMES))),
            nll_fractions=(0.,) * len(FOCUS_NAMES))
    names, weights, fractions = focus_terms(literal_tokenizer is not None, response_loss, assistant_ce)
    config = dict(focused=True, labels_sha256=sha, categories=names,
                  loss_weights=weights, nll_fractions=fractions)
    if "format_practice" in info:
        plan = info["format_practice"]
        origins = np.load(data / "origins.npy")
        if (origins.shape != (len(train),)
                or Counter(origins.tolist()) != {**plan["keep"], **plan["add"]}):
            raise ValueError("Inconsistent format curriculum origins")
        config.update(format_practice=True, format_blocks_sha256=digest(data / "blocks.json"),
                      origins_sha256=digest(data / "origins.npy"))
        if ("language" in plan["add"]) != ("language_sha256" in plan):
            raise ValueError("Missing language group or language source hash")
        if "language_sha256" in plan:
            config.update(language_practice=True, language_sha256=plan["language_sha256"])
        if "composed" in plan["add"]:
            if "language_sha256" not in plan:
                raise ValueError("Combined exercises require language practice")
            config.update(composed_practice=True)
        if "typed_tools" in plan:
            if "composed" not in plan["add"]:
                raise ValueError("Typed conversations require composed practice")
            config.update(typed_tools=True, typed_source_sha256=plan["typed_tools"]["source_sha256"])
        decisions = {"routing", "availability"} & (plan.keys() | plan["add"].keys())
        if len(decisions) > 1:
            raise ValueError("Expected only one decision curriculum")
        for kind in decisions:
            if (not config.get("typed_tools") or plan["add"].get(kind, 0) <= 0
                    or plan.get(kind, {}).get("source_sha256") != config["typed_source_sha256"]):
                raise ValueError(f"Missing or inconsistent {kind} training source")
            config[kind + "_practice"] = True
    if literal_tokenizer is not None:
        labels = mark_literals(train, labels, literal_tokenizer, category=names.index("literal"))
        config.update(literal_loss=True, literal_labels_sha256=hashlib.sha256(labels).hexdigest())
    if response_loss or assistant_ce:
        if not (labels >= 2).any(axis=1).all():
            raise ValueError("Missing assistant response targets")
        config["assistant_ce" if assistant_ce else "response_loss"] = True
    return labels, config


def train_batch(model, head, ids, target, accum=1, checkpointing=True, retain_layers=0, focus=None,
                literal_loss=False, response_loss=False, assistant_ce=False, format_penalty=None,
                completion=None):
    if not 0 <= retain_layers <= len(model.model.layers):
        raise ValueError("Invalid count of layers with retained activations")
    model.model.gradient_checkpointing = checkpointing
    model.model.checkpoint_start_layer = retain_layers
    hidden = model.model(ids).last_hidden_state
    result, grad = distribution_metrics(hidden, model.lm_head.weight, target, head, ids, gradient=True,
                                        focus=focus, literal_loss=literal_loss, response_loss=response_loss,
                                        assistant_ce=assistant_ce)
    if format_penalty is not None:
        from .format_penalty import format_gradient

        penalty, delta = format_gradient(hidden, model.lm_head.weight, focus, format_penalty)
        result["format_penalty"] = penalty
        result["objective"] += penalty
        grad.add_(delta)
    if completion is not None:
        from .completion_loss import completion_gradient

        extra, delta = completion_gradient(hidden, model.lm_head.weight, completion)
        result["completion_loss"] = extra
        result["objective"] += extra
        grad.add_(delta)
    hidden.backward(grad / accum)
    return result


def save_checkpoint(folder, params, optimizer, step, meta):
    tmp = folder / "scales.tmp"
    weights = {k: v.detach().cpu() for k, v in params.items()}
    save_file(weights, tmp, metadata={**meta, "step": str(step)})
    tmp.replace(folder / f"step-{step:05d}.safetensors")
    tmp = folder / "optim.tmp"
    torch.save({"step": step, "run_id": meta["run_id"], "optimizer": optimizer.state_dict()}, tmp)
    tmp.replace(folder / "resume.pt")


def reconcile_history(folder, step):
    """Keep committed steps and archive any partial tail before resuming an interrupted run."""
    history = folder / "train.jsonl"
    lines = history.read_bytes().splitlines(keepends=True)
    if len(lines) < step or any(not line.endswith(b"\n") or json.loads(line)["step"] != i
                                for i, line in enumerate(lines[:step], 1)):
        raise ValueError("Training history does not cover the optimizer state")
    if len(lines) == step:
        return None
    archive = folder / f"interrupted-{step:05d}-{time.time_ns()}.jsonl"
    os.link(history, archive)
    temp = archive.with_suffix(".tmp")
    temp.write_bytes(b"".join(lines[:step]))
    temp.replace(history)
    return archive


@torch.no_grad()
def restore_scales(path, params, required, *, allow_new_aux=False):
    with safe_open(path, framework="pt") as f:
        new = set(params) - set(f.keys())
        if ((new and not (allow_new_aux and all(map(auxiliary_kind, new))))
                or set(f.keys()) - set(params)
                or any(f.metadata().get(k) != v for k, v in required.items())):
            raise ValueError(f"Mismatched scale snapshot: {path}")
        for name in f.keys():
            p = params[name]
            value = f.get_tensor(name)
            if value.shape != p.shape or not torch.isfinite(value).all():
                raise ValueError(f"Unexpected {name} in {path}")
            p.copy_(value)


def average_and_clip(params, world, clip):
    flat = torch.cat([p.grad.flatten() for p in params])
    if world > 1:
        dist.all_reduce(flat, op=dist.ReduceOp.AVG)
    norm = flat.norm().item()
    if not math.isfinite(norm):
        raise FloatingPointError("Invalid gradient norm")
    if norm > clip:
        flat.mul_(clip / norm)
    offset = 0
    for p in params:
        p.grad = flat[offset:offset + p.numel()].view_as(p)
        offset += p.numel()
    return norm


def lr_for_step(step, steps, warmup, peak, floor):
    if step <= warmup:
        return peak * step / warmup
    fraction = (step - warmup - 1) / max(1, steps - warmup - 1)
    return peak * (floor + .5 * (1 - floor) * (1 + math.cos(math.pi * fraction)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("hf", "gguf", "teacher", "data", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--dequant-library", type=Path)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--steps", type=int)
    p.add_argument("--shard-size", type=int, default=16)
    p.add_argument("--save-every", type=int, default=64)
    p.add_argument("--eval-every", type=int, default=64)
    p.add_argument("--warmup", type=int, default=16)
    p.add_argument("--lr", type=float, default=.003)
    p.add_argument("--floor", type=float, default=.15)
    p.add_argument("--clip", type=float, default=1.)
    p.add_argument("--no-checkpointing", action="store_true")
    p.add_argument("--retain-layers", type=int, default=0,
                   help="Store activations for the first N layers and recompute the rest")
    p.add_argument("--auxiliary", action="store_true", help="Also fit FP32 norms and FP16 GDN gates")
    p.add_argument("--focused", action="store_true", help="Weight assistant actions and mix in labeled targets")
    p.add_argument("--tool-target", choices=("all", "mlp", "attention"), default="all",
                   help="Optionally update only MLP or attention scales in the second stage")
    p.add_argument("--expanded-training", action="store_true", help="Verify the pooled general training inputs")
    p.add_argument("--first-row", type=int, default=0,
                   help="Begin a new annealing schedule at this original, aligned row of the expanded pool")
    p.add_argument("--joint-plan", type=Path,
                   help="Replace specified general updates with audited, labeled assistant batches")
    p.add_argument("--general-only-steps", type=int, default=0,
                   help="Exclude batches with tools or nemo_tool for this many initial steps")
    p.add_argument("--stratified-steps", type=int, default=0,
                   help="After 32 unchanged steps select constraint, tool and general batches in 16-step windows")
    p.add_argument("--instruction-batches", action="store_true",
                   help="Only use eligible batches containing constraints or writing with irrelevant tools")
    p.add_argument("--writing-batches", action="store_true",
                   help="Filter typed training to whole writing batches without tool actions")
    curriculum = p.add_mutually_exclusive_group()
    curriculum.add_argument("--format-curriculum", action="store_true",
                            help="Require the independently packed format and arithmetic training mix")
    curriculum.add_argument("--language-curriculum", action="store_true",
                            help="Require format practice with multilingual training rows")
    curriculum.add_argument("--composed-curriculum", action="store_true",
                            help="Require combined writing exercises and multilingual training rows")
    curriculum.add_argument("--typed-curriculum", action="store_true",
                            help="Require typed boolean conversations alongside combined writing exercises")
    curriculum.add_argument("--routing-curriculum", action="store_true",
                            help="Also train on recorded first actions and clarification questions")
    curriculum.add_argument("--availability-curriculum", action="store_true",
                            help="Include calls and replies for available and unavailable commands")
    p.add_argument("--literal-loss", action="store_true",
                   help="Use supervised training targets for exact true, false and null argument values")
    objective = p.add_mutually_exclusive_group()
    objective.add_argument("--response-loss", action="store_true",
                           help="Restrict the mixed KL and labeled loss to assistant responses")
    objective.add_argument("--assistant-ce", action="store_true",
                           help="Use only assistant cross entropy for gradients, retaining teacher metrics")
    p.add_argument("--uniform-kl", action="store_true", help="Train the focused control with only masked mean KL")
    p.add_argument("--stop-after", type=int, help="Stop at a saved step without shortening the LR schedule")
    p.add_argument("--deterministic", action="store_true", help="Require deterministic PyTorch kernels")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--init", type=Path)
    p.add_argument("--exclude-overlaps", type=Path, nargs="+", default=[],
                   help="Skip batches containing matches from overlap --locate-blocks")
    args = p.parse_args()
    if min(args.eval_every, args.save_every, args.shard_size) < 1:
        p.error("Validation interval, saving interval and teacher shard size must be positive")
    if args.uniform_kl and not args.focused:
        p.error("--uniform-kl requires --focused")
    if args.expanded_training and (args.focused or not args.exclude_overlaps):
        p.error("--expanded-training requires overlap-checked general training")
    if args.first_row and not (args.expanded_training and args.init):
        p.error("--first-row requires --expanded-training and --init")
    if args.joint_plan and not (args.expanded_training and args.init and args.steps):
        p.error("--joint-plan requires --expanded-training, --steps and --init")
    if args.general_only_steps and (not args.expanded_training or args.general_only_steps < 0
                                    or (args.steps is not None and args.general_only_steps > args.steps)):
        p.error("--general-only-steps requires a valid prefix of expanded training")
    if args.stratified_steps and (not args.expanded_training or args.general_only_steps
                                 or args.stratified_steps < 48 or args.stratified_steps % 16
                                 or (args.steps is not None and args.stratified_steps > args.steps)):
        p.error("Expected a stratified prefix of expanded training with complete windows after step 32")
    if args.instruction_batches and (not args.focused or not args.exclude_overlaps):
        p.error("--instruction-batches requires --focused and --exclude-overlaps")
    if args.writing_batches and (not args.typed_curriculum or args.instruction_batches or args.literal_loss):
        p.error("--writing-batches requires --typed-curriculum without literal loss or other filters")
    typed = args.typed_curriculum or args.routing_curriculum or args.availability_curriculum
    combined = args.composed_curriculum or typed
    multilingual = args.language_curriculum or combined
    format_curriculum = args.format_curriculum or multilingual
    if args.tool_target != "all" and (not args.focused or not args.init or not args.exclude_overlaps or args.auxiliary):
        p.error("A restricted tool target requires a focused scale-only run with a parent and overlap checks")
    if format_curriculum and (not args.focused or not args.exclude_overlaps or args.instruction_batches):
        p.error("Practice curricula require focused, overlap-checked training without batch selection")
    if ((args.literal_loss or args.response_loss or args.assistant_ce)
            and (not args.focused or args.uniform_kl or not args.exclude_overlaps)):
        p.error("Supervised loss options require --focused with overlap exclusions and without --uniform-kl")
    precision = deterministic_training() if args.deterministic else {}
    rank, world = int(os.getenv("LOCAL_RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    torch.manual_seed(38)
    start = time.monotonic()
    args.output.mkdir(exist_ok=True, parents=True)
    train = np.load(args.data / "train.npy", mmap_mode="r")
    key = source_id(args.hf, train)
    validate_split(args.hf, args.data, args.teacher, "dev")
    size = args.batch * args.accum * world
    starts = training_starts(train, size, args.exclude_overlaps, first_row=args.first_row)
    selection = {}
    if args.expanded_training:
        from .expand import verify_pool

        selection = verify_pool(args.data, train)
        if args.general_only_steps:
            starts, prefix = general_only_prefix(args.data, len(train), size, starts, args.general_only_steps)
            selection.update(prefix)
        elif args.stratified_steps:
            starts, prefix = stratified_prefix(args.data, len(train), size, starts, args.stratified_steps)
            selection.update(prefix)
    elif not args.focused and (args.data / "blocks.json").is_file():
        if "expansion" in json.loads((args.data / "blocks.json").read_text()):
            raise ValueError("Use --expanded-training with a pooled training corpus")
    if args.instruction_batches or args.writing_batches:
        starts, selection = instruction_batches(args.data, len(train), size, starts, writing=args.writing_batches)
    steps = args.steps if args.steps is not None else len(starts)
    stop = args.stop_after or steps
    if not 1 <= stop <= steps:
        raise ValueError("Requested stop is outside the full training schedule")
    if min(args.batch, args.accum, steps) < 1 or steps > len(starts):
        raise ValueError("Specify a valid number of complete batches in a single data pass")
    config = {"teacher_id": key, "source_sha256": digest(args.gguf), "batch": size,
              "lr": args.lr, "floor": args.floor, "clip": args.clip, "steps": steps,
              "warmup": args.warmup, "init_sha256": digest(args.init) if args.init else None}
    config.update(precision)
    config.update(selection)
    if args.first_row:
        config.update(first_row=args.first_row)
    practice = None
    general_tokens = size * train.shape[1]
    if args.joint_plan:
        from .joint_practice import load_practice

        practice = load_practice(args.joint_plan, args.hf, args.teacher, steps, world, starts, general_tokens)
        config.update(joint_practice=practice.config)
    if args.exclude_overlaps:
        config.update(overlap_sha256=[digest(p) for p in args.exclude_overlaps],
                      skipped_batch_starts=sorted(set(range(args.first_row, starts[steps-1], size)) - set(starts)),
                      starts_sha256=hashlib.sha256(np.asarray(starts[:steps], dtype="<i8")).hexdigest())
    if args.auxiliary:
        config.update(auxiliary=True, norm_lr_ratio=.1, gate_lr_ratio=.005)
    if args.tool_target != "all":
        config.update(tool_target=args.tool_target)
    if args.retain_layers:
        config.update(retain_layers=args.retain_layers)
    if args.focused:
        if args.batch != 1:
            raise ValueError("Normalize the focused loss separately for each sequence with --batch 1")
        tokenizer = Tokenizer.from_file(str(args.hf / "tokenizer.json")) if args.literal_loss else None
        labels, focus_config = focus_inputs(args.data, train, uniform_kl=args.uniform_kl,
                                            literal_tokenizer=tokenizer, response_loss=args.response_loss,
                                            assistant_ce=args.assistant_ce)
        if (format_curriculum != focus_config.get("format_practice", False)
                or multilingual != focus_config.get("language_practice", False)
                or combined != focus_config.get("composed_practice", False)
                or typed != focus_config.get("typed_tools", False)
                or args.routing_curriculum != focus_config.get("routing_practice", False)
                or args.availability_curriculum != focus_config.get("availability_practice", False)):
            raise ValueError("Training corpus does not match the requested curriculum")
        config.update(focus_config)
        if args.writing_batches and any(np.any(labels[i:i+size] == FOCUS_NAMES.index("action"))
                                        for i in starts[:steps]):
            raise ValueError("Unexpected tool actions inside writing batches")
    meta = {"source_sha256": config["source_sha256"],
            "run_id": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()}
    if rank == 0:
        if (args.output / "run.json").exists() and not args.resume:
            raise FileExistsError(f"{args.output} already contains a run")
        info = dict(config, run_id=meta["run_id"], world_size=world, torch=torch.__version__,
                    device=torch.cuda.get_device_name(), args=vars(args))
        if not args.resume:
            (args.output / "run.json").write_text(json.dumps(info, indent=2, default=str) + "\n")
        print(json.dumps(info, default=str), flush=True)
    model, audit = load_model(args.gguf, dtype=torch.bfloat16, device=device,
                              trainable_scales=True, dequant_library=args.dequant_library)
    enable_fast_prefill(model)
    with safe_open(args.teacher / "head.safetensors", framework="pt") as f:
        if f.metadata()["input_id"] != key:
            raise ValueError("Teacher cache belongs to another dataset")
        head = f.get_tensor("head").to(device)
    groups = optimizer_groups(model, auxiliary=args.auxiliary)
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    if (len(groups[0]["params"]) != audit["ternary_tensors"]
            or set(params.values()) != {p for g in groups for p in g["params"]}):
        raise ValueError("Unexpected trainable parameters")
    active = params
    if args.tool_target != "all":
        from .scale_scope import restrict_updates

        active = restrict_updates(params, args.tool_target)
        groups[0]["params"] = list(active.values())
    optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.,
                                  betas=(.9, .98), eps=1e-8, fused=True)
    last = 0
    if args.resume:
        state = torch.load(args.output / "resume.pt", map_location="cpu", weights_only=True)
        if state["run_id"] != meta["run_id"]:
            raise ValueError("Optimizer snapshot belongs to another run")
        last = state["step"]
        restore_scales(args.output / f"step-{last:05d}.safetensors", params, dict(meta, step=str(last)))
        optimizer.load_state_dict(state["optimizer"])
        del state
        if rank == 0:
            archive = reconcile_history(args.output, last)
            if archive:
                print(f"Preserved interrupted history in {archive}", flush=True)
    elif args.init:
        restore_scales(args.init, params, {"source_sha256": meta["source_sha256"]},
                       allow_new_aux=args.auxiliary)
    print(f"rank={rank} parameters={sum(p.numel() for p in active.values())} "
          f"loaded={time.monotonic()-start:.2f}s start={last}", flush=True)
    if world > 1:
        dist.barrier()
    begin = time.monotonic()

    def tokens_through(index):
        return practice.tokens_through(index, general_tokens) if practice else index * general_tokens

    def validate_step(index, tokens):
        report = evaluate(model, head, args.data, args.teacher, batch=args.batch, focused=args.focused)
        report.update(step=index, tokens=tokens)
        filename = args.output / f"dev-{index:05d}.json"
        temp = filename.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2) + "\n")
        temp.replace(filename)
        print(f"dev step={index} {report['overall']}", flush=True)

    if last and (last % args.eval_every == 0 or last == stop):
        if rank == 0 and not (args.output / f"dev-{last:05d}.json").is_file():
            validate_step(last, tokens_through(last))
        if world > 1:
            dist.barrier()
    for step in range(last+1, stop+1):
        t0 = time.monotonic()
        lr = lr_for_step(step, steps, args.warmup, args.lr, args.floor)
        for group in optimizer.param_groups:
            group["lr"] = lr * group.get("lr_ratio", 1.)
        optimizer.zero_grad(set_to_none=True)
        values = []
        practice_rows = practice.batches.get(step) if practice else None
        accum = len(practice_rows) // world if practice_rows else args.accum
        for micro in range(accum):
            slot = micro * world + rank
            if practice_rows:
                ix = practice_rows[slot]
                ids, target = cached_batch(practice.teacher, practice.train, practice.config["teacher_id"],
                                           ix, 1, args.shard_size, device)
                focus = torch.tensor(practice.labels[ix:ix+1], device=device)
            else:
                ix = starts[step - 1] + slot * args.batch
                ids, target = cached_batch(args.teacher, train, key, ix, args.batch, args.shard_size, device)
                focus = torch.tensor(labels[ix:ix+args.batch], device=device) if args.focused else None
            row = train_batch(model, head, ids, target, accum, not args.no_checkpointing,
                              retain_layers=args.retain_layers, focus=focus,
                              literal_loss=args.literal_loss or bool(practice_rows),
                              response_loss=args.response_loss or bool(practice_rows), assistant_ce=args.assistant_ce,
                              format_penalty=practice.penalties.get(ix) if practice_rows else None,
                              completion=practice.completions.get(ix) if practice_rows else None)
            values.append([row[k] for k in ("kl", "nll", "teacher_nll", "top1", "objective") if k in row])
            if practice_rows and practice.penalties:
                values[-1].append(row.get("format_penalty", 0.))
            if practice_rows and practice.completions:
                values[-1].append(row.get("completion_loss", 0.))
        norm = average_and_clip(active.values(), world, args.clip)
        optimizer.step()
        totals = torch.tensor(values, device=device).mean(0)
        if world > 1:
            dist.all_reduce(totals, op=dist.ReduceOp.AVG)
        kl, nll, teacher_nll, top1, *objective = totals.tolist()
        save = step == stop or step % args.save_every == 0
        validate = step == stop or step % args.eval_every == 0
        if rank == 0:
            elapsed = time.monotonic() - begin
            row = dict(step=step, tokens=tokens_through(step), kl=kl, nll=nll, teacher_nll=teacher_nll,
                       top1=top1, lr=lr, grad_norm=norm, seconds=time.monotonic()-t0,
                       peak_gib=torch.cuda.max_memory_allocated()/2**30, elapsed=elapsed,
                       tokens_per_second=(tokens_through(step)-tokens_through(last))/elapsed)
            if practice_rows:
                row["practice_rows"] = practice_rows
            elif args.exclude_overlaps:
                row["batch_start"] = starts[step - 1]
            if args.focused or practice_rows:
                row["objective"] = objective[0]
            if practice_rows and practice.penalties:
                row["format_penalty"] = objective[1]
            if practice_rows and practice.completions:
                row["completion_loss"] = objective[-1]
            print(json.dumps(row), flush=True)
            with (args.output / "train.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            if save:
                save_checkpoint(args.output, params, optimizer, step, meta)
            if validate:
                validate_step(step, row["tokens"])
        if world > 1 and (save or validate):
            dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
