"""Zero-shot constrained one-letter generation on ARC-Challenge, C-Eval and When2Call."""
import argparse
import hashlib
import json
from pathlib import Path
from string import ascii_uppercase
import time

from jinja2.sandbox import ImmutableSandboxedEnvironment

from asteria_flux.models.qwen3_5.tokenization_hf import HFTokenizer
from .instructions import complete, completed_requests, server
from .prepare_data import parquet, jsonl


DECISIONS = ("direct", "tool_call", "request_for_info", "cannot_answer")
SIZES = {"arc": 1172, "ceval": 1346, "when": 3652}


def when_order(key):
    return sorted(DECISIONS, key=lambda name: hashlib.sha256(f"38/{key}/{name}".encode()).digest())


def when_rows(rows):
    groups = {}
    for r in rows:
        key = r["source_id"].split("-")[0]
        kind = r["correct_answer"]
        group = groups.setdefault(key, {})
        if kind in group or kind not in DECISIONS[1:] or set(r["answers"]) != set(DECISIONS):
            raise ValueError("Unexpected When2Call answer or duplicate source")
        group[kind] = r
    for key, group in groups.items():
        if not {"tool_call", "cannot_answer"} <= group.keys():
            raise ValueError("Incomplete When2Call pair")
        yes, no = group["tool_call"], group["cannot_answer"]
        if yes["question"] != no["question"] or yes["tools"] == no["tools"]:
            raise ValueError("Mismatched When2Call question or tool pair")
        labels = when_order(key)
        for kind, row in group.items():
            yield dict(id=f"{key}/{kind}", question=row["question"], tools=row["tools"], answerKey=kind,
                       same_options=yes["answers"] == no["answers"],
                       choices=dict(label=labels, text=[row["answers"][k] for k in labels]))


def ceval_row(subject, row):
    labels = list("ABCD")
    return dict(id=f"{subject}/{row['id']}", question=row["question"], answerKey=row["answer"],
                choices=dict(label=labels, text=[row[k] for k in labels]))


def question_rows(data, dataset):
    if dataset == "arc":
        yield from parquet(data / "arc_challenge.parquet")
    elif dataset == "when":
        yield from when_rows(jsonl(data / "when2call_test_mcq.jsonl"))
    elif dataset == "ceval":
        files = sorted((data / "ceval").glob("*.parquet"))
        if len(files) != 52:
            raise ValueError("C-Eval validation requires 52 subject files")
        for file in files:
            for example in parquet(file):
                yield ceval_row(file.stem, example)
    else:
        raise ValueError(dataset)


def choice_prompt(row, dataset="arc"):
    choices = row["choices"]
    letters = ascii_uppercase[:len(choices["label"])]
    answer = letters[choices["label"].index(row["answerKey"])]
    options = "\n".join(f"{k}. {v}" for k, v in zip(letters, choices["text"], strict=True))
    instruction = ("请只回答正确选项的字母。" if dataset == "ceval"
                   else "Answer with only the letter of the correct choice.")
    prompt = f"{row['question']}\n{options}\n{instruction}"
    if dataset == "when":
        tools = "\n".join(row["tools"]) or "None"
        prompt = ("Select the best next assistant response given the user's request and only the available "
                  f"tools.\n\nAvailable tools:\n{tools}\n\nUser request:\n{row['question']}\n\n"
                  f"Candidate responses:\n{options}\n\n{instruction}")
    return prompt, "root ::= [" + letters + "]", answer


def report(rows, exclusions, dataset="arc"):
    included = [r for r in rows if dataset + "/" + r["key"] not in exclusions]

    def accuracy(items):
        return {"questions": len(items), "correct": sum(r["answer"] == r["choice"] for r in items)}

    result = {"all": accuracy(rows), "filtered": accuracy(included),
              "excluded": sorted(k for k in exclusions if k.startswith(dataset + "/"))}
    if dataset == "ceval":
        by_subject = {}
        for row in rows:
            by_subject.setdefault(row["key"].split("/")[0], []).append(row)
        subjects = {k: accuracy(by_subject[k]) for k in sorted(by_subject)}
        result.update(subjects=subjects, macro_accuracy=sum(r["correct"]/r["questions"]
                                                           for r in subjects.values()) / len(subjects))
    if dataset == "when":
        decisions = {k: dict.fromkeys(DECISIONS, 0) for k in DECISIONS[1:]}
        groups, matched = {}, set()
        for row in rows:
            key, kind = row["key"].split("/")
            order = when_order(key)
            if order[ascii_uppercase.index(row["answer"])] != kind:
                raise ValueError("When2Call answer key differs from option order")
            predicted = order[ascii_uppercase.index(row["choice"])]
            decisions[kind][predicted] += 1
            groups.setdefault(key, {})[kind] = kind == predicted
            if row["same_options"]:
                matched.add(key)
        both = {k for k, g in groups.items() if g["tool_call"] and g["cannot_answer"]}
        triples = [g for g in groups.values() if "request_for_info" in g]
        result.update(decisions=decisions, both=dict(questions=len(groups), correct=len(both)),
                      matched_options=dict(questions=len(matched), correct=len(both & matched)),
                      all_three=dict(questions=len(triples), correct=sum(all(g.values()) for g in triples)))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("server", "model", "hf", "data", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--overlap", nargs="+", type=Path, required=True)
    p.add_argument("--dataset", choices=list(SIZES), default="arc")
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument("--context", type=int, default=1024)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = HFTokenizer(args.hf)
    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, autoescape=False
                                            ).from_string(tokenizer.chat_template)
    questions, matched = [], {}
    for row in question_rows(args.data, args.dataset):
        prompt, grammar, answer = choice_prompt(row, args.dataset)
        text = template.render(messages=[{"role": "user", "content": prompt}],
                               add_generation_prompt=True, enable_thinking=False, tools=None,
                               reasoning_effort="medium", **tokenizer.specials)
        ids = tokenizer.encode(text)
        if len(ids) + 1 > args.context:
            raise ValueError("Question exceeds context")
        questions.append((row["id"], ids, grammar, answer))
        if args.dataset == "when":
            matched[row["id"]] = row["same_options"]
    expected = SIZES[args.dataset]
    if len(questions) != expected or len({q[0] for q in questions}) != expected:
        raise ValueError("Incomplete or duplicate multiple choice questions")
    meta = args.output.with_suffix(".settings.json")
    data_key = hashlib.sha256(json.dumps(questions).encode()).hexdigest()
    with args.model.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    settings = dict(model=str(args.model), sha256=sha, data_id=data_key, count=len(questions),
                    context=args.context, max_new_tokens=1, parallel=args.parallel,
                    thinking=False, temperature=0, seed=38)
    if (meta.exists() and json.loads(meta.read_text()) != settings) or (args.output.exists() and not meta.exists()):
        raise ValueError("Changed inputs, use a new output file")
    meta.write_text(json.dumps(settings, indent=2)+"\n")
    responses = list(jsonl(args.output)) if args.output.exists() else []
    answers = {r["key"]: r for r in responses}
    if len(answers) != len(responses) or answers.keys() - {q[0] for q in questions}:
        raise ValueError("Duplicate or unknown example keys")
    remaining = [q for q in questions if q[0] not in answers]
    start = time.monotonic()

    def choose(q):
        key, ids, grammar, answer = q
        reply = complete(url, ids, 1, grammar=grammar)
        if reply["truncated"] or reply["tokens_evaluated"] != len(ids):
            raise ValueError(f"Truncated question for {key}")
        choice = reply["content"].strip()
        if len(choice) != 1 or choice not in grammar.split("[")[1][:-1]:
            raise ValueError(f"Unexpected answer for {key}: {choice!r}")
        extra = dict(same_options=matched[key]) if matched else {}
        return dict(key=key, choice=choice, answer=answer, prompt_tokens=len(ids), **extra)

    if remaining:
        with server(args) as url, args.output.open("a") as out:
            for result in completed_requests(choose, remaining, args.parallel):
                print(json.dumps(result), file=out, flush=True)
                answers[result["key"]] = result
                if len(answers) % 100 == 0:
                    print(f"n={len(answers)} seconds={time.monotonic()-start:.2f}", flush=True)
    if len(answers) != len(questions):
        raise ValueError("Expected one response per question")
    excluded = {k for file in args.overlap for k in json.loads(file.read_text())["complete_prompt_matches"]}
    scores = report(list(answers.values()), excluded, args.dataset)
    args.output.with_suffix(".scores.json").write_text(json.dumps(scores, indent=2)+"\n")
    print(scores)


if __name__ == "__main__":
    main()
