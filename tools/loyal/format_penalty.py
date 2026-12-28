"""Optional token unlikelihood on independently labeled formatting exercises."""
from dataclasses import dataclass
import hashlib
import math
from string import ascii_lowercase, ascii_uppercase

import numpy as np
import torch
from torch.nn import functional as F


FORBIDDEN = {"no_comma": ",", "lower": ascii_uppercase, "upper": ascii_lowercase}


@dataclass(frozen=True)
class FormatPenalty:
    forbidden: torch.Tensor
    strength: float


def format_penalties(tokenizer, tokens, labels, origins, rows, strength):
    """Bind rules only to audited single-style rows. Never mask end-of-turn control tokens."""
    if type(strength) not in (int, float) or not math.isfinite(strength) or strength <= 0:
        raise ValueError("Expected a positive finite format penalty")
    groups = {origins[i] for i in rows} & FORBIDDEN.keys()
    if not groups:
        raise ValueError("No formatting exercise in the requested batch plan")
    vocabulary = tokenizer.get_vocab(with_added_tokens=False)
    controls = set(tokenizer.get_added_tokens_decoder())
    result, manifest = {}, {}
    for group in sorted(groups):
        chars = set(FORBIDDEN[group])
        indices = sorted(idx for text, idx in vocabulary.items() if idx not in controls and chars.intersection(text))
        if not indices or len(indices) == len(vocabulary):
            raise ValueError(f"Invalid forbidden set for {group}")
        banned = np.asarray(indices, dtype="<i8")
        penalty = FormatPenalty(torch.tensor(indices, dtype=torch.long), float(strength))
        chosen = sorted(i for i in rows if origins[i] == group)
        for i in chosen:
            # Each label at position j describes the target token j+1.
            selected = labels[i] >= 2
            if (selected[-1] or not selected.any() or not np.isin(labels[i, selected], (3, 5)).all()
                    or np.isin(tokens[i, 1:][selected[:-1]], banned).any()):
                raise ValueError(f"Gold response violates the rule or mask for {group} row {i}")
            result[i] = penalty
        manifest[group] = dict(rows=chosen, count=len(banned), sha256=hashlib.sha256(banned).hexdigest())
    return result, dict(strength=float(strength), groups=manifest)


@torch.no_grad()
def format_gradient(hidden, head, labels, penalty, *, chunk=128):
    """Differentiate the negative log of total allowed probability on reply positions."""
    if (hidden.ndim != 3 or hidden.shape[0] != 1 or labels.shape != hidden.shape[:2]
            or labels.dtype != torch.uint8 or chunk < 1):
        raise ValueError("Expected one labeled reply sequence")
    positions = (labels[0] >= 2).nonzero().flatten()
    blocked = penalty.forbidden.to(device=hidden.device)
    if not positions.numel() or not blocked.numel() or blocked.numel() >= head.shape[0]:
        raise ValueError("Empty reply or invalid vocabulary partition")
    factor = penalty.strength / positions.numel()
    delta = torch.zeros_like(hidden)
    loss = hidden.new_zeros((), dtype=torch.float32)
    for ix in positions.split(chunk):
        logits = F.linear(hidden[0, ix], head).float()
        total = logits.logsumexp(-1)
        probs = logits.softmax(-1)
        logits.index_fill_(1, blocked, -torch.inf)
        loss += (total - logits.logsumexp(-1)).sum()
        # The logit gradient is the full distribution minus the allowed conditional distribution.
        probs.sub_(logits.softmax(-1))
        delta[0, ix] = ((probs.to(head.dtype) @ head) * factor).to(hidden.dtype)
    return (loss * factor).item(), delta
