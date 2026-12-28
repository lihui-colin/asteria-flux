"""Zero-shot GSM8K and AIME generation with numeric scoring. Never evaluate model code."""
import argparse
from decimal import Decimal
import json
from pathlib import Path
import re
import time

from asteria_flux.models.qwen3_5.tokenization_hf import HFTokenizer
from .instructions import answer_text, cached_answers, complete, completed_requests, server
from .prepare_data import jsonl, parquet

NUMBER = r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
INSTRUCTION = ("Solve the problem and show your work. On the last line write #### followed by "
               "a space and just the numerical answer.\n\n")


def grade(text, expected, stopped=False):
    """Score the final line separately from a more permissive last-number check."""
    if not re.fullmatch(NUMBER, expected):
        raise ValueError(f"Invalid reference number {expected!r}")
    if stopped or not text.strip():
        return False, False
    target = Decimal(expected.replace(",", ""))
    marker = re.fullmatch(r"####\s+(" + NUMBER + r")", text.strip().splitlines()[-1].strip())
    numbers = re.findall(NUMBER, text)
    strict = bool(marker) and Decimal(marker[1].replace(",", "")) == target
    loose = bool(numbers) and Decimal(numbers[-1].replace(",", "")) == target
    return strict, loose


def grade_contest(text, expected, stopped=False):
    if stopped or not text.strip():
        return False, False
    boxes = re.findall(r"\\boxed\s*\{\s*([0-9]{1,3})\s*\}", text)
    numbers = re.findall(NUMBER, text)
    target = int(expected)
    return (bool(boxes) and int(boxes[-1]) == target,
            bool(numbers) and Decimal(numbers[-1].replace(",", "")) == target)


def problems(data, contest=False):
    if contest:
        for year in (25, 26):
            for row in jsonl(data / f"aime{year}.jsonl"):
                yield f"20{year}-{row['id']}", row["problem"], str(row["answer"])
    else:
        for i, row in enumerate(parquet(data / "gsm8k_test.parquet")):
            yield i, row["question"], row["answer"].rsplit("####", 1)[1].strip()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("server", "model", "hf", "data", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--limit", type=int)
    p.add_argument("--contest", action="store_true", help="AIME 2025 and 2026 with thinking enabled")
    p.add_argument("--development-plan", type=Path, help="Separate, overlap-checked GSM training examples")
    args = p.parse_args()
    if args.development_plan and (args.contest or args.limit is not None):
        p.error("Run the complete arithmetic development plan by itself")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    tokenizer = HFTokenizer(args.hf)
    tasks, expected = [], {}
    if args.development_plan:
        from .math_dev import checked_problems

        source = checked_problems(args.data, json.loads(args.development_plan.read_text()))
    else:
        source = problems(args.data, args.contest)
    for i, question, answer in source:
        if args.limit is not None and len(tasks) >= args.limit:
            break
        if args.contest:
            prompt = tokenizer.render_chat(question + "\n\nPlease put your final integer answer in \\boxed{}.",
                                           enable_thinking=True, reasoning_effort="low")
        else:
            prompt = tokenizer.render_chat(INSTRUCTION + question, enable_thinking=False)
        tokens = tokenizer.encode(prompt)
        if len(tokens) + args.max_new_tokens > args.context:
            raise ValueError(f"Insufficient context for {i}")
        tasks.append((i, tokens))
        expected[i] = answer
    settings = dict(model=str(args.model), thinking=args.contest, temperature=0, seed=38,
                    parallel=args.parallel, max_new_tokens=args.max_new_tokens, context=args.context)
    if args.contest:
        settings["reasoning_effort"] = "low"
    if args.development_plan:
        from .compare import digest

        settings["development_sha256"] = digest(args.development_plan)
    answers = cached_answers(args.output, settings, tasks)
    done = {r["key"] for r in answers}
    pending = [(i, ids) for i, ids in tasks if i not in done]
    start = time.monotonic()

    def generate(item):
        i, ids = item
        response = complete(url, ids, args.max_new_tokens)
        final = answer_text(response, tokenizer, thinking=args.contest)
        return dict(key=i, response=final, generated=response["tokens_predicted"],
                    stop=response["stop_type"], prompt_tokens=len(ids))

    if pending:
        with server(args) as url, args.output.open("a") as out:
            for item in completed_requests(generate, pending, args.parallel):
                print(json.dumps(item, ensure_ascii=False), file=out, flush=True)
                answers.append(item)
                if len(answers) % 25 == 0:
                    print(f"n={len(answers)} seconds={time.monotonic()-start:.2f}", flush=True)
    check = grade_contest if args.contest else grade
    flags = {r["key"]: check(r["response"], expected[r["key"]], stopped=r["stop"] == "limit")
             for r in answers}
    scores = dict(questions=len(flags), strict=sum(a for a, _ in flags.values()),
                  last_number=sum(b for _, b in flags.values()), truncated=sum(r["stop"] == "limit" for r in answers),
                  generated=sum(r["generated"] for r in answers))
    if args.contest:
        scores["by_year"] = {year: sum(v[0] for k, v in flags.items() if k.startswith(year))
                             for year in ("2025", "2026")}
        scores["empty"] = sum(not r["response"].strip() for r in answers)
    args.output.with_suffix(".scores.json").write_text(json.dumps(scores, indent=2) + "\n")
    args.output.with_suffix(".flags.json").write_text(json.dumps(flags, sort_keys=True) + "\n")
    print(scores)


if __name__ == "__main__":
    main()
