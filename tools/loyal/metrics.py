"""Full-vocabulary teacher comparisons without materializing sequence-wide logits."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file
import torch
from torch.nn import functional as F

from asteria_flux.models.qwen3_5 import load_model
from . import actions
from .forward import enable_fast_prefill
from .teacher import source_id


FOCUS_NAMES = ("ignored", "context", "reasoning", "reply", "action", "reply_start")
FOCUS_WEIGHTS = (0., .10, 1., 1.25, 4., 5.)
FOCUS_NLL = (0., 0., .10, .15, .35, .25)


def focus_terms(literal_loss=False, response_loss=False, assistant_ce=False):
    """Training objectives share the same target categories and evaluation protocol."""
    weights, fractions = FOCUS_WEIGHTS, FOCUS_NLL
    if response_loss and assistant_ce:
        raise ValueError("Conflicting assistant loss modes")
    if response_loss or assistant_ce:
        weights = (0., 0., 1., 1.25, 4., 5.)
        fractions = (0., 0., 1., 1., 1., 1.) if assistant_ce else (0., 0., .25, .65, .75, .75)
    if literal_loss:
        return FOCUS_NAMES + ("literal",), weights + (64.,), fractions + (1.,)
    return FOCUS_NAMES, weights, fractions


def focus_report(totals, names, weights, fractions):
    categories, objective, denominator = {}, 0., 0.
    for i, (count, kl, nll, base, top1) in enumerate(totals.tolist()):
        if not i or not count:
            continue
        alpha, weight = fractions[i], weights[i]
        objective += weight*((1-alpha)*kl + alpha*nll)
        denominator += weight*count
        categories[names[i]] = dict(positions=int(count), scored=int(count), kl=kl/count, nll=nll/count,
                                    teacher_nll=base/count, top1=top1/count)
    return dict(**aggregate(list(categories.values())), categories=categories, objective=objective/denominator)


def validate_split(hf, data, cache, split):
    with np.load(data / f"{split}.npz") as ids, safe_open(
            cache / f"{split}.safetensors", framework="pt") as f:
        key = source_id(hf, np.concatenate(list(ids.values())))
        if (key != f.metadata()["input_id"] or set(f.keys()) != set(ids.files)
                or any(tuple(f.get_slice(k).get_shape()[:2]) != v.shape for k, v in ids.items())):
            raise ValueError(f"Inconsistent {split} teacher cache")
    return key


@torch.no_grad()
def distribution_metrics(x, head, teacher, teacher_head, ids, *, chunk=256, gradient=False, mask=None,
                         focus=None, predictions=None, literal_loss=False, response_loss=False, assistant_ce=False):
    """KL(teacher || student) over all positions. Next-token NLL excludes row ends."""
    if x.shape != teacher.shape or ids.shape != x.shape[:2] or x.size(1) < 2:
        raise ValueError("Expected aligned teacher and student sequences")
    if (literal_loss or response_loss or assistant_ce) and (focus is None or not gradient):
        raise ValueError("Alternative weighting requires focused training")
    targets = torch.roll(ids, -1, dims=1)
    targets[:, -1] = -100
    targets = targets.reshape(-1)
    hidden = x.flatten(0, 1)
    reference = teacher.flatten(0, 1)
    count = len(hidden) - len(ids)
    if mask is not None:
        if (gradient or mask.dtype != torch.bool or mask.shape != ids.shape
                or mask[:, -1].any() or not mask.any()):
            raise ValueError("Invalid evaluation mask")
        chosen = mask.flatten()
        hidden, reference, targets = hidden[chosen], reference[chosen], targets[chosen]
        count = len(hidden)
    grad = torch.empty_like(hidden) if gradient else None
    n = len(hidden)
    totals = x.new_zeros(4, dtype=torch.float32)
    if focus is not None:
        names, class_weights, fractions = focus_terms(literal_loss, response_loss, assistant_ce)
        if (mask is not None or focus.dtype != torch.uint8 or focus.shape != ids.shape or not focus.any()
                or focus[:, -1].any() or (focus >= len(names)).any()):
            raise ValueError("Invalid focus labels")
        if (response_loss or assistant_ce) and not (focus >= 2).any(dim=1).all():
            raise ValueError("Missing assistant response targets")
        labels = focus.flatten().long()
        weights = torch.tensor(class_weights, device=x.device)[labels]
        weights = (weights / weights.sum()).unsqueeze(1)
        alpha = torch.tensor(fractions, device=x.device)[labels].unsqueeze(1)
        indicator = (labels[:, None] == torch.arange(len(names), device=x.device)).float()
        breakdown = x.new_zeros((len(names), 5), dtype=torch.float32)
    for start in range(0, n, chunk):
        sl = slice(start, start + chunk)
        student_lps = F.linear(hidden[sl], head).log_softmax(-1, dtype=torch.float32)
        teacher_lps = F.linear(reference[sl], teacher_head).log_softmax(-1, dtype=torch.float32)
        p = teacher_lps.exp()
        if focus is not None:
            student_best, teacher_best = student_lps.argmax(1), teacher_lps.argmax(1)
            if predictions is not None:
                predictions.append(torch.stack([student_best, teacher_best]))
            token_stats = torch.stack([torch.ones_like(alpha[sl, 0]), (p*(teacher_lps-student_lps)).sum(1),
                                       F.nll_loss(student_lps, targets[sl], reduction="none"),
                                       F.nll_loss(teacher_lps, targets[sl], reduction="none"),
                                       (student_best == teacher_best).float()], 1)
            breakdown += indicator[sl].T @ token_stats
            if gradient:
                # Target distribution is (1-alpha) p_teacher + alpha one_hot(next token).
                p.mul_(1-alpha[sl])
                p.scatter_add_(1, targets[sl, None].clamp_min(0), alpha[sl])
                grad[sl] = ((student_lps.exp() - p).to(head.dtype) @ head) * weights[sl]
            continue
        totals[0] += (p * (teacher_lps - student_lps)).sum()
        totals[1] += F.nll_loss(student_lps, targets[sl], reduction="sum")
        totals[2] += F.nll_loss(teacher_lps, targets[sl], reduction="sum")
        totals[3] += (student_lps.argmax(-1) == teacher_lps.argmax(-1)).sum()
        if gradient:
            # Exact first derivative of mean KL with respect to normalized
            # hidden states for a frozen output matrix. No top-k truncation.
            grad[sl] = ((student_lps.exp() - p).to(head.dtype) @ head) / n
    if focus is not None:
        if not torch.isfinite(breakdown).all():
            raise FloatingPointError("Non-finite focus loss")
        return focus_report(breakdown, names, class_weights, fractions), grad.view_as(x) if gradient else None
    kl, loss, teacher_loss, match = totals.tolist()
    if not all(math.isfinite(v) for v in (kl, loss, teacher_loss)):
        raise FloatingPointError("Non-finite distillation loss")
    return {"positions": n, "scored": count, "kl": kl/n, "nll": loss/count,
            "teacher_nll": teacher_loss/count, "top1": match/n}, grad.view_as(x) if gradient else None


def aggregate(rows):
    totals = {key: sum(r[key] for r in rows) for key in ("positions", "scored")}
    for metric in ("nll", "teacher_nll", "kl", "top1"):
        weight = "scored" if metric.endswith("nll") else "positions"
        totals[metric] = sum(r[weight]*r[metric] for r in rows) / totals[weight]
    totals.update(ppl=math.exp(totals["nll"]), teacher_ppl=math.exp(totals["teacher_nll"]))
    return totals


def response_mask(sequences, encode):
    """Mark positions predicting assistant text and the final end-of-turn token."""
    prefix = encode("<|im_start|>assistant\n")
    skip = [encode(t) for t in ("<think>\n\n</think>\n\n", "<think>\n")]
    start, end, eot = [encode(t)[0] for t in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")]
    tokens = sequences.reshape(-1).tolist()
    labels = np.zeros_like(sequences, dtype=bool).reshape(-1)
    i, active = 0, False
    while i < len(tokens):
        if tokens[i] == start:
            active = tokens[i:i+len(prefix)] == prefix
            if active:
                i += len(prefix)
                for part in skip:
                    if tokens[i:i+len(part)] == part:
                        i += len(part)
                        break
                continue
        if tokens[i] == eot:
            active = False
        labels[i] = active
        if tokens[i] == end:
            active = False
        i += 1
    mask = np.roll(labels.reshape(sequences.shape), -1, axis=1)
    mask[:, -1] = False
    return mask


@torch.no_grad()
def evaluate(model, teacher_head, data, cache, split="dev", batch=2, limit=None, tokenizer=None, repeated=None,
             focused=False):
    reference = load_file(cache / f"{split}.safetensors")
    rows, details, variants = {}, [], {}
    if focused:
        if batch != 1 or repeated is not None:
            raise ValueError("Focused evaluation requires one sequence per batch without overlap masking")
        with np.load(data / f"{split}-labels.npz") as source:
            labels = dict(source)
        label_hashes = {name: hashlib.sha256(value).hexdigest() for name, value in labels.items()}
        if label_hashes != json.loads((data / "blocks.json").read_text())[f"{split}_labels_sha256"]:
            raise ValueError(f"Changed {split} labels")
        if set(labels) != set(reference):
            raise ValueError("Mismatched domains for focus labels")
        by_type, fields = {}, {}
    with np.load(data / f"{split}.npz") as inputs:
        for name, sequences in inputs.items():
            pieces = []
            masks = {}
            if not focused and tokenizer is not None and name not in ("wiki", "pile"):
                masks["responses"] = response_mask(sequences[:limit], tokenizer.encode)
            if repeated is not None:
                # Logits at i predict the target at i+1. Keep context intact and
                # exclude the final position, which has no target in this row.
                seen = repeated[name][:limit]
                keep = np.zeros_like(seen, dtype=bool)
                keep[:, :-1] = ~seen[:, 1:]
                masks["unmatched"] = keep
                if "responses" in masks:
                    masks["unmatched_responses"] = masks["responses"] & keep
            selected = {key: [] for key in masks}
            ids = torch.tensor(sequences[:limit], dtype=torch.long, device=teacher_head.device)
            for start in range(0, len(ids), batch):
                chosen = ids[start:start + batch]
                hidden = model.model(chosen).last_hidden_state
                teacher = reference[name][start:start + len(chosen)].to(teacher_head.device)
                focus = torch.tensor(labels[name][start:start+1], device=chosen.device) if focused else None
                track = focused and tokenizer is not None and name in ("tool_plain", "tool_think", "no_tool")
                predictions = [] if track else None
                metrics, _ = distribution_metrics(hidden, model.lm_head.weight, teacher, teacher_head, chosen,
                                                  focus=focus, predictions=predictions)
                if track:
                    positions = actions.spans(sequences[start], labels[name][start], tokenizer.backend, name)
                    student_best, teacher_best = torch.cat(predictions, dim=1).cpu().numpy()
                    actions.update(fields, positions, sequences[start], student_best, teacher_best,
                                   tokenizer.backend.token_to_id("<tool_call>"))
                if focused:
                    for category, stats in metrics["categories"].items():
                        by_type.setdefault(category, []).append(stats)
                pieces.append(metrics)
                details.append({"domain": name, "first": start, "batch": len(chosen), **metrics})
                for key, mask in masks.items():
                    if not mask[start:start+len(chosen)].any():
                        continue
                    part = torch.tensor(mask[start:start+len(chosen)], device=chosen.device)
                    item, _ = distribution_metrics(hidden, model.lm_head.weight, teacher, teacher_head, chosen,
                                                   mask=part)
                    selected[key].append(item)
            rows[name] = aggregate(pieces)
            if focused:
                rows[name]["objective"] = math.fsum(p["objective"] for p in pieces)/len(pieces)
            for key, group in selected.items():
                if group:
                    variants.setdefault(key, {})[name] = aggregate(group)
    report = {"overall": aggregate(list(rows.values())), "domains": rows, "batches": details}
    if focused:
        if fields:
            report["action_fields"] = fields
        report["labels_sha256"] = label_hashes
        report["categories"] = {k: aggregate(v) for k, v in by_type.items()}
        report["overall"]["objective"] = math.fsum(p["objective"] for p in details)/len(details)
    for key, domains in variants.items():
        report[key] = {"overall": aggregate(list(domains.values())), "domains": domains}
    return report


@torch.no_grad()
def probe_head(head, teacher_head, data, cache, split="dev"):
    """Isolate output quantization with the exact same normalized hidden states."""
    reference = load_file(cache / f"{split}.safetensors")
    rows = {}
    with np.load(data / f"{split}.npz") as inputs:
        for name, sequences in inputs.items():
            ids = torch.tensor(sequences, dtype=torch.long, device=teacher_head.device)
            x = reference[name].to(head)
            row, _ = distribution_metrics(x, head, x, teacher_head, ids)
            rows[name] = aggregate([row])
    return {"overall": aggregate(list(rows.values())), "domains": rows}


def main():
    from .compare import digest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dequant-library", type=Path)
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--head-only", action="store_true")
    parser.add_argument("--focused", action="store_true")
    parser.add_argument("--overlap", type=Path)
    parser.add_argument("--training", type=Path, nargs="+")
    args = parser.parse_args()
    if bool(args.overlap) != bool(args.training) or (args.overlap and args.head_only):
        parser.error("Supply --overlap and --training together for full-model metrics")
    repeated = None
    if args.overlap:
        from .text_overlap import load_masks
        repeated = load_masks(args.overlap, args.data, args.split, args.training)
    data_id = validate_split(args.hf, args.data, args.teacher, args.split)
    with safe_open(args.teacher / "head.safetensors", framework="pt") as f:
        if source_id(args.hf, np.load(args.data / "train.npy", mmap_mode="r")) != f.metadata()["input_id"]:
            raise ValueError("Inconsistent teacher output head")
    teacher_head = load_file(args.teacher / "head.safetensors", device="cuda")["head"]
    if args.head_only:
        import gguf
        from asteria_flux.models.qwen3_5.gguf_loading import decode_tensor, NativeDequantizer

        reader = gguf.GGUFReader(args.gguf)
        tensor = next(t for t in reader.tensors if t.name == "output.weight")
        native = NativeDequantizer(args.dequant_library) if args.dequant_library else None
        head = decode_tensor(tensor, native=native).to(teacher_head)
        report = probe_head(head, teacher_head, args.data, args.teacher, args.split)
        report["head_only"] = True
    else:
        from asteria_flux.models.qwen3_5.tokenization_hf import HFTokenizer

        model, audit = load_model(args.gguf, dtype=torch.bfloat16, device="cuda", trainable_scales=True,
                                  dequant_library=args.dequant_library)
        enable_fast_prefill(model)
        print(f"Loaded {audit['ternary_tensors']} trainable-scale projections", flush=True)
        report = evaluate(model, teacher_head, args.data, args.teacher, split=args.split, batch=args.batch,
                          tokenizer=HFTokenizer(args.hf), repeated=repeated, focused=args.focused)
        if args.overlap:
            report["overlap_sha256"] = digest(args.overlap)
    report.update(model=str(args.gguf), model_sha256=digest(args.gguf), split=args.split, input_id=data_id)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report["overall"])


if __name__ == "__main__":
    main()
