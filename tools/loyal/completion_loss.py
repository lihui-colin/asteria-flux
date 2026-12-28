"""Optional training losses for multilingual answers in joint practice batches."""
from dataclasses import dataclass
import hashlib
import math

import numpy as np
import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class CompletionTargets:
    ends: torch.Tensor
    repeats: torch.Tensor
    end_id: int
    end_weight: float
    repeat_weight: float


def completion_targets(tokens, labels, origins, documents, selected, end_id, controls, options):
    """Use real turn boundaries and wrong continuations of previously seen bigrams."""
    if set(options) != {"end_weight", "repeat_weight"} or end_id is None:
        raise ValueError("Expected an end token and two completion weights")
    if (not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in options.values())
            or not any(options.values())):
        raise ValueError("Invalid completion loss weights")
    chosen = {i for i in selected if origins[i] == "language"}
    if not chosen:
        raise ValueError("No language rows for completion training")
    ends = {i: [] for i in chosen}
    repeats = {i: [] for i in chosen}
    for doc in documents:
        row = doc["row"]
        if doc["split"] != "train" or row not in chosen:
            continue
        a, b = doc["start"], doc["end"]
        if doc["group"] != "language" or not 0 <= a < b <= tokens.shape[1]:
            raise ValueError("Invalid language document")
        offset = np.flatnonzero(labels[row, a:b] >= 2) + a
        if not len(offset):
            continue
        first, last = int(offset[0]), int(offset[-1])
        if (last+1 >= b or len(offset) != last-first+1 or labels[row, first] != 5
                or not (labels[row, first+1:last+1] == 3).all() or first == last):
            raise ValueError("Expected one contiguous assistant reply")
        reply = tokens[row, first+1:last+2].tolist()
        if reply[-1] != end_id or any(x in controls or x == end_id for x in reply[:-1]):
            raise ValueError("Missing or misplaced end of turn")
        ends[row].append(last)
        if options["repeat_weight"]:
            previous = {}
            for j in range(2, len(reply)):
                prefix = reply[j-2], reply[j-1]
                wrong = previous.get(prefix)
                if wrong is not None and wrong != reply[j]:
                    repeats[row].append((first+j, wrong))
                previous[prefix] = reply[j]
    penalties = {}
    report = {}
    for row in sorted(chosen):
        stop = np.asarray(sorted(ends[row]), dtype="<i8")
        avoid = np.asarray(sorted(repeats[row]), dtype="<i8").reshape(-1, 2)
        if not len(stop) or len(set(stop)) != len(stop) or (options["repeat_weight"] and not len(avoid)):
            raise ValueError("Incomplete completion targets")
        penalties[row] = CompletionTargets(torch.from_numpy(stop), torch.from_numpy(avoid), end_id, **options)
        report[str(row)] = dict(ends=len(stop), repeats=len(avoid), ends_sha256=hashlib.sha256(stop).hexdigest(),
                                repeats_sha256=hashlib.sha256(avoid).hexdigest())
    return penalties, dict(**options, end_id=end_id, rows=report, rule="prior_bigram_v1")


@torch.no_grad()
def completion_gradient(hidden, head, targets, *, chunk=128):
    """Add cross entropy on real ends and unlikelihood of one incorrect repeat per position."""
    if hidden.ndim != 3 or hidden.shape[0] != 1 or chunk < 1:
        raise ValueError("Expected one sequence per completion loss")
    delta = torch.zeros_like(hidden)
    total = hidden.new_zeros((), dtype=torch.float32)
    for is_stop, weight, items in ((True, targets.end_weight, targets.ends),
                                   (False, targets.repeat_weight, targets.repeats)):
        if not weight:
            continue
        factor = weight / len(items)
        for part in items.to(hidden.device).split(chunk):
            positions = part if is_stop else part[:, 0]
            indices = torch.full_like(positions, targets.end_id) if is_stop else part[:, 1]
            inputs = hidden[0, positions]
            logits = F.linear(inputs, head).float()
            norm = logits.logsumexp(-1)
            probs = logits.softmax(-1)
            if is_stop:
                total += (norm - logits[:, targets.end_id]).sum() * factor
                probs[:, targets.end_id] -= 1
            else:
                logits.scatter_(1, indices[:, None], -torch.inf)
                total += (norm - logits.logsumexp(-1)).sum() * factor
                probs.sub_(logits.softmax(-1))
            # An end position may also have a wrong continuation in the same document.
            delta[0, positions] += ((probs.to(head.dtype) @ head) * factor).to(hidden.dtype)
    return total.item(), delta
