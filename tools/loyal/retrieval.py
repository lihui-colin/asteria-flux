"""Local long-context checks with nine inserted records and one exact-match question."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np

from asteria_flux.models.qwen3_5.tokenization_hf import HFTokenizer
from .instructions import cached_answers, complete, server


LENGTHS = (4096, 32768, 131072, 262144)
LABELS = ("ACORN", "BIRCH", "CLOVER", "DAHLIA", "ELM", "FERN", "GINGER", "HAZEL", "IVY")


def make_cases(tokenizer, background, lengths, budget):
    for length in lengths:
        n = length - budget
        if len(background) < n:
            raise ValueError("Background too short for requested context")
        for depth in (10, 50, 90):
            rng = random.Random(38 + length + depth)
            labels = ["FILE-" + code for code in rng.sample(LABELS, 9)]
            numbers = list(map(str, rng.sample(range(100000, 1000000), 9)))
            target = depth // 10 - 1
            prompt = ("Read this document containing nine inventory records.\n\n<DOCUMENT>\n\n"
                      f"What is the archive number for {labels[target]}? Reply with the six digits only.")
            prefix, suffix = tokenizer.render_chat(prompt, enable_thinking=False).split("<DOCUMENT>")
            left, right = tokenizer.encode(prefix), tokenizer.encode(suffix)
            ids = left + background[:n-len(left)-len(right)] + right
            last = len(left)
            for j, (label, number) in enumerate(zip(labels, numbers, strict=True), 1):
                note = tokenizer.encode(f"\n\nInventory record: {label} has archive number {number}.\n\n")
                at = n * j // 10
                last_end = at + len(note)
                if at < last or last_end > n - len(right):
                    raise ValueError("Context too small for separate records")
                ids[at:last_end] = note
                last = last_end
            yield dict(key=f"{length}-{depth}", context=length, depth=depth, tokens=ids,
                       label=labels[target], answer=numbers[target])


def record_answer(case, result):
    tokens = case["tokens"]
    if result["truncated"] or result["tokens_evaluated"] != len(tokens):
        raise ValueError(f"Runtime changed the input for {case['key']}")
    response = result["content"].strip()
    public = {k: v for k, v in case.items() if k != "tokens"}
    return dict(**public, prompt_tokens=len(tokens), tokens_sha256=hashlib.sha256(
                np.asarray(tokens, dtype="<i4")).hexdigest(), response=response,
                correct=response == case["answer"] and result["stop_type"] != "limit",
                stop=result["stop_type"], generated=result["tokens_predicted"], timings=result.get("timings"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("hf", "model", "server", "background", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    args = p.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.parallel, args.context, budget = 1, max(LENGTHS), 16
    tokenizer = HFTokenizer(args.hf)
    text = args.background.read_text().removesuffix("\n")
    cases = list(make_cases(tokenizer, tokenizer.encode(text), LENGTHS, budget))
    if any(c["answer"] in text or c["label"] in text for c in cases):
        raise ValueError("Background already contains a question label or answer")
    settings = dict(model=str(args.model), thinking=False, parallel=args.parallel, context=args.context,
                    temperature=0, max_new_tokens=budget, seed=38)
    answers = cached_answers(args.output, settings, [(c["key"], c["tokens"]) for c in cases])
    done = {a["key"] for a in answers}
    remaining = [c for c in cases if c["key"] not in done]
    if remaining:
        with server(args) as url, args.output.open("a") as stream:
            for case in remaining:
                result = record_answer(case, complete(url, case["tokens"], budget))
                answers.append(result)
                print(json.dumps(result, ensure_ascii=False), file=stream, flush=True)
                print(result["key"], result["prompt_tokens"], result["correct"], flush=True)
    counts = {n: sum(a["correct"] for a in answers if a["context"] == n) for n in LENGTHS}
    report = dict(count=len(answers), correct=sum(counts.values()), correct_by_context=counts)
    args.output.with_suffix(".scores.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
