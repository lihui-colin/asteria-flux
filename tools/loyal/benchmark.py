"""Measure memory and time for exact gradient recomputation schedules on one GPU."""
import argparse
import json
from pathlib import Path
import statistics
import time

import numpy as np
from safetensors.torch import load_file
import torch

from asteria_flux.models.qwen3_5 import load_model
from .distill import cached_batch, optimizer_groups, train_batch
from .forward import enable_fast_prefill
from .teacher import source_id


def compare_gradients(reference, observed):
    """Compare FP32 gradient vectors on CPU, outside the timed region."""
    delta = observed - reference
    size = torch.linalg.vector_norm(reference, dtype=torch.float64)
    actual_size = torch.linalg.vector_norm(observed, dtype=torch.float64)
    diff = torch.linalg.vector_norm(delta, dtype=torch.float64)
    cosine = (size.square() + actual_size.square() - diff.square()) / (2*size*actual_size)
    return dict(max_abs=delta.abs().max().item(), different=delta.count_nonzero().item(),
                reference_l2=size.item(), relative_l2=(diff/size).item(), cosine=cosine.item())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("hf", "gguf", "teacher", "data", "dequant-library", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--auxiliary", action="store_true")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--diagnose", action="store_true", help="Record within-schedule variation and continue after mismatches")
    p.add_argument("--layers", type=int, nargs="+", default=[0, 16, 24, 32, 40, 48])
    args = p.parse_args()
    if args.layers[0] != 0 or args.layers != sorted(set(args.layers)) or args.repeat < 1:
        p.error("Use increasing retained layer counts starting at zero and at least one repeat")
    torch.manual_seed(38)
    device = torch.device("cuda", 0)
    model, _ = load_model(args.gguf, dtype=torch.bfloat16, device=device, trainable_scales=True,
                          dequant_library=args.dequant_library)
    enable_fast_prefill(model)
    optimizer_groups(model, auxiliary=args.auxiliary)
    params = [v for v in model.parameters() if v.requires_grad]
    train = np.load(args.data / "train.npy", mmap_mode="r")
    head = load_file(args.teacher / "head.safetensors", device="cuda")["head"]
    ids, teacher = cached_batch(args.teacher, train, source_id(args.hf, train), 0, args.batch, 16, device)
    train_batch(model, head, ids, teacher)
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved()
    budget = free / 2**30 - 8.  # Keep space for optimizer state, collectives and allocation variance.
    result = dict(batch=args.batch, length=ids.shape[1], auxiliary=args.auxiliary,
                  device=torch.cuda.get_device_name(), torch=torch.__version__, budget_gib=budget, trials=[])
    trials = result["trials"]
    for count in args.layers:
        if len(trials) > 1:
            slope = (trials[-1]["peak_gib"] - trials[0]["peak_gib"]) / trials[-1]["retained"]
            if trials[0]["peak_gib"] + slope * count > budget:
                break
        times, comparisons = [], []
        first = None
        torch.cuda.reset_peak_memory_stats()
        for _ in range(args.repeat):
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            start = time.monotonic()
            row = train_batch(model, head, ids, teacher, retain_layers=count)
            torch.cuda.synchronize()
            times.append(time.monotonic() - start)
            if args.diagnose:
                current = torch.cat([v.grad.detach().flatten().cpu() for v in params])
                if first is None:
                    first = current
                if not trials and not comparisons:
                    reference = current
                comparisons.append(dict(kl=row["kl"], vs_baseline=compare_gradients(reference, current),
                                        vs_same_schedule=compare_gradients(first, current)))
        peak = torch.cuda.max_memory_allocated() / 2**30
        if comparisons:
            diff = max(c["vs_baseline"]["max_abs"] for c in comparisons)
        else:
            grad = torch.cat([v.grad.flatten() for v in params]).cpu()
            if not trials:
                reference = grad
            diff = float((grad-reference).abs().max())
        record = dict(retained=count, seconds=times, median_seconds=statistics.median(times),
                      peak_gib=peak, kl=row["kl"], max_gradient_difference=diff)
        if comparisons:
            record["repeats"] = comparisons
        trials.append(record)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(record, flush=True)
        if not args.diagnose and (diff != 0. or row["kl"] != trials[0]["kl"]):
            raise ValueError("Changing the recomputation schedule affected the result")


if __name__ == "__main__":
    main()
