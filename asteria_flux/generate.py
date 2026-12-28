"""Reusable single-sequence text generation without a KV cache."""
from dataclasses import dataclass
import math
import time

import torch


@dataclass
class GenerationResult:
    prompt_token_ids: list[int]
    generated_token_ids: list[int]
    finish_reason: str
    generation_seconds: float


def validate_sampling(max_new_tokens, temperature, top_k, top_p, repetition_penalty):
    if not isinstance(max_new_tokens, int) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative (0 = greedy)")
    if not isinstance(top_k, int) or top_k < 0:
        raise ValueError("top_k must be a nonnegative integer (0 = disabled)")
    if not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    if not math.isfinite(repetition_penalty) or repetition_penalty <= 0:
        raise ValueError("repetition_penalty must be finite and positive")


def sample_token(logits, history, *, temperature=0.0, top_k=0, top_p=1.0,
                 repetition_penalty=1.0, generator=None):
    scores = logits.float().clone()
    if scores.ndim != 1 or not torch.isfinite(scores).all():
        raise ValueError("Expected a finite vector of next-token logits")
    if repetition_penalty != 1.0 and history:
        seen = torch.tensor(sorted(set(history)), dtype=torch.long, device=scores.device)
        previous = scores[seen]
        scores[seen] = torch.where(previous < 0, previous * repetition_penalty,
                                   previous / repetition_penalty)
    if temperature == 0:
        return int(scores.argmax().item())
    scores /= temperature
    if top_k:
        threshold = scores.topk(min(top_k, scores.numel())).values[-1]
        scores.masked_fill_(scores < threshold, -torch.inf)
    if top_p < 1:
        ordered, indices = scores.sort(descending=True)
        cumulative = ordered.softmax(-1).cumsum(-1)
        remove = cumulative > top_p
        # Keep the first token which crosses the nucleus boundary.
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        scores[indices[remove]] = -torch.inf
    probabilities = scores.softmax(-1)
    if not torch.isfinite(probabilities).all():
        raise ValueError("Nonfinite sampling probabilities; check temperature")
    return int(torch.multinomial(probabilities, 1, generator=generator).item())


def generate(model, input_ids, *, max_new_tokens=64, eos_token_ids=(), temperature=0.0,
             top_k=0, top_p=1.0, repetition_penalty=1.0, seed=0, on_token=None):
    """Single-sequence generation for an already loaded model.

    on_token receives each generated ID, including EOS. The prompt is never
    emitted. All steps recompute the full prefix because the model has no cache.
    """
    validate_sampling(max_new_tokens, temperature, top_k, top_p, repetition_penalty)
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("input_ids must have shape [1, nonempty_sequence]")
    if input_ids.dtype != torch.long:
        raise ValueError("input_ids must be torch.long")
    if (input_ids < 0).any() or (input_ids >= model.config.vocab_size).any():
        raise ValueError("Input token ID outside model vocabulary")
    if input_ids.shape[1] + max_new_tokens > model.config.max_position_embeddings:
        raise ValueError("Prompt plus max_new_tokens exceeds the configured context limit")
    eos = set(eos_token_ids)
    if any(not isinstance(i, int) or not 0 <= i < model.config.vocab_size for i in eos):
        raise ValueError("EOS token ID outside model vocabulary")
    device = model.model.embed_tokens.weight.device
    if device.type == "meta":
        raise ValueError("Load actual weights before generation")
    ids = input_ids.to(device)
    prompt_ids = ids[0].tolist()
    history = prompt_ids.copy()
    generated = []
    random = torch.Generator(device=device).manual_seed(seed)
    reason = "length"
    was_training = model.training
    model.eval()
    start = time.perf_counter()
    try:
        with torch.inference_mode():
            for _ in range(max_new_tokens):
                logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]
                token_id = sample_token(logits, history, temperature=temperature, top_k=top_k,
                                        top_p=top_p, repetition_penalty=repetition_penalty, generator=random)
                generated.append(token_id)
                history.append(token_id)
                if on_token is not None:
                    on_token(token_id)
                if token_id in eos:
                    reason = "eos"
                    break
                ids = torch.cat((ids, ids.new_tensor([[token_id]])), dim=1)
    finally:
        model.train(was_training)
    return GenerationResult(prompt_ids, generated, reason, time.perf_counter() - start)
