"""Measure case preferences at complete XML argument values in actually used general batches."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import re

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer
import torch

from .distill import cached_batch
from .evidence import audited_schedule
from .expand import verify_pool
from .prepare_data import jsonl
from .summarize import read, save
from .teacher import source_id


START = re.compile(r"<parameter=[^>\n]+>\n\Z")
FIELD = re.compile(r"<parameter=[^>\n]+>\n(true|false|True|False)\n</parameter>")


def literal_positions(ids, tokenizer, words):
    """Exclude prose, nested objects and XML values clipped at a training row boundary."""
    def decode(tokens):
        return tokenizer.decode(tokens.tolist(), skip_special_tokens=False)

    expected = FIELD.findall(decode(ids))
    if not expected:
        return []
    found = []
    for i in np.flatnonzero(np.isin(ids, list(words))).tolist():
        if START.search(decode(ids[:i])) and decode(ids[i+1:]).startswith("\n</parameter>"):
            found.append((i, words[ids[i]]))
    if [word for _, word in found] != expected:
        raise ValueError("Could not align complete XML literals to single training tokens")
    return found


def margins(positions, hidden, head, words):
    """Lowercase minus title-case teacher logits at the preceding prediction position."""
    token_ids = {word: idx for idx, word in words.items()}
    result = []
    for i, word in positions:
        if not 0 < i < len(hidden):
            raise ValueError("Invalid prediction position")
        target = [token_ids[word.lower()], token_ids[word.capitalize()]]
        logits = (head[target].float() @ hidden[i-1].float()).bfloat16().float()
        if not logits.isfinite().all():
            raise ValueError("Non-finite teacher logits")
        result.append(float(logits[0] - logits[1]))
    return result


def teacher_choices(features, head, literals, words):
    """Rescore the full vocabulary on CPU and keep no natural-language prompts."""
    if len(features) != len(literals):
        raise ValueError("Literal count differs from the number of features")
    if not features:
        return []
    token_ids = {word: idx for idx, word in words.items()}
    x = torch.stack(features).float()
    # Reuse a bounded scratch buffer for the large vocabulary projection.
    logits = torch.cat([x @ chunk.float().T for chunk in head.split(8192)], 1).bfloat16().float()
    if not logits.isfinite().all():
        raise ValueError("Non-finite teacher logits")
    probs = logits.softmax(-1)
    rows = []
    for i, literal in enumerate(literals):
        lo, title = token_ids[literal.lower()], token_ids[literal.capitalize()]
        rows.append(dict(lower_minus_title=float(logits[i, lo] - logits[i, title]),
                         top_token=int(logits[i].argmax()), lower_probability=float(probs[i, lo]),
                         title_probability=float(probs[i, title])))
    return rows


def audit(root, folder, hf, step):
    data, teacher = root / "data", root / "teacher"
    train = read(folder / "run.json")
    tokens = np.load(data / "train.npy", mmap_mode="r")
    if any(train.get(k) != v for k, v in verify_pool(data, tokens).items()):
        raise ValueError("The audited pool differs from training")
    cache = read(root / "cache-check.json")["teacher"]
    key = source_id(hf, tokens)
    if key != cache["teacher_id"]:
        raise ValueError("Wrong floating teacher")
    starts = audited_schedule(tokens, cache, folder.parent, train, step, list(jsonl(folder / "train.jsonl")),
                              data=data)
    origins = np.load(data / "origins.npy")
    tokenizer = Tokenizer.from_file(str(hf / "tokenizer.json"))
    words = {}
    for word in ("true", "false", "True", "False"):
        idx, = tokenizer.encode(word, add_special_tokens=False).ids
        words[idx] = word
    if len(words) != 4:
        raise ValueError("Expected distinct literal tokens")
    with safe_open(teacher / "head.safetensors", framework="pt") as f:
        head = f.get_tensor("head")
        digest = hashlib.sha256(head.contiguous().view(torch.uint8).numpy()).hexdigest()
        if f.metadata()["input_id"] != key or digest != cache["shared"]["head_data_sha256"]:
            raise ValueError("Changed floating output head")
    events, counts, features = [], {}, []
    for index, start in enumerate(starts, 1):
        bucket = counts.setdefault(str(min(step, ((index-1)//64+1)*64)), Counter())
        for row in range(start, start + train["batch"]):
            found = literal_positions(tokens[row], tokenizer, words)
            bucket["rows"] += 1
            if not found:
                continue
            _, hidden = cached_batch(teacher, tokens, key, row, 1, train["args"]["shard_size"], "cpu")
            for (i, word), diff in zip(found, margins(found, hidden[0], head, words), strict=True):
                features.append(hidden[0, i-1].clone())
                bucket["lower" if word.islower() else "title"] += 1
                bucket["teacher_lower" if diff > 0 else "teacher_title" if diff < 0 else "teacher_tied"] += 1
                events.append(dict(step=index, row=row, origin=str(origins[row]), position=i,
                                   literal=word, lower_minus_title=diff))
    choices = teacher_choices(features, head, [e["literal"] for e in events], words)
    for event, choice in zip(events, choices, strict=True):
        if event["lower_minus_title"] != choice["lower_minus_title"]:
            raise ValueError("Full-vocabulary and two-token margins disagree")
        event.update(choice)
        top = words.get(choice["top_token"], "")
        bucket = counts[str(min(step, ((event["step"]-1)//64+1)*64))]
        if top == event["literal"].lower():
            bucket["top_lower"] += 1
        elif top == event["literal"].capitalize():
            bucket["top_title"] += 1
        else:
            bucket["top_other"] += 1
    return dict(run_id=train["run_id"], teacher_id=key, head_data_sha256=digest, token_ids=words,
                steps=step, by_end_step=counts, events=events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "hf", "folder", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    args = parser.parse_args()
    result = audit(args.root, args.folder, args.hf, args.step)
    save(args.output, result)
    print(len(result["events"]), sum(result["by_end_step"].values(), Counter()))


if __name__ == "__main__":
    main()
