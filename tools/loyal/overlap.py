"""Audit full normalized benchmark prompts against the actual training sequences."""
import argparse
import hashlib
import json
from pathlib import Path
import unicodedata

import numpy as np
from tokenizers import Tokenizer

from .prepare_data import jsonl, parquet


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split()).encode("utf-8")


def matches(rows, corpus):
    # NUL prevents a false match across the independently shuffled sequences.
    text = b"\x00".join(normalized(c) for c in corpus)
    return [key for key, prompt in rows if prompt.strip() and normalized(prompt) in text]


def matching_rows(rows, corpus):
    """Return the sequence indices for each normalized full-prompt match."""
    blocks = [normalized(c) for c in corpus]
    joined = b"\x00".join(blocks)
    found = {}
    for key, prompt in rows:
        query = normalized(prompt)
        if query and query in joined:
            found[key] = [i for i, text in enumerate(blocks) if query in text]
    return found


def block_overlap(tokens, previous):
    if tokens.ndim != 2 or any(x.shape[1:] != tokens.shape[1:] or x.dtype != tokens.dtype for x in previous):
        raise ValueError("Expected token blocks with matching lengths and dtypes")
    seen = {hashlib.sha256(row.tobytes()).digest() for array in previous for row in array}
    keys = [hashlib.sha256(row.tobytes()).digest() for row in tokens]
    return dict(length=tokens.shape[1], rows=len(keys), duplicates=len(keys) - len(set(keys)),
                matching_previous_rows=sum(k in seen for k in keys))


def questions(data, gsm8k=False):
    for r in jsonl(data / "ifeval.jsonl"):
        yield "ifeval/" + str(r["key"]), r["prompt"]
    for group in ("simple", "multiple", "irrelevance"):
        for r in jsonl(data / "bfcl" / f"BFCL_v3_{group}.json"):
            yield "bfcl/" + r["id"], r["question"][0][0]["content"]
    for r in parquet(data / "arc_challenge.parquet"):
        yield "arc/" + r["id"], r["question"]
    if gsm8k:
        for i, r in enumerate(parquet(data / "gsm8k_test.parquet")):
            yield f"gsm8k/{i}", r["question"]


def agent_questions(tasks, contest):
    for item, _, _ in tasks:
        for turn, messages in enumerate(item["question"]):
            if len(messages) != 1 or messages[0]["role"] != "user":
                raise ValueError("Expected one user question per turn")
            yield f"agent/{item['id']}/{turn}", messages[0]["content"]
    for key, question, _ in contest:
        yield "aime/" + key, question


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("hf", "data", "train", "output"):
        p.add_argument("--" + option, type=Path, required=True)
    p.add_argument("--previous", nargs="*", type=Path, default=[])
    p.add_argument("--gsm8k", action="store_true")
    p.add_argument("--ceval-only", action="store_true", help="Check C-Eval validation stems separately")
    p.add_argument("--agent-only", action="store_true", help="Check BFCL v4 Base user turns and AIME separately")
    p.add_argument("--when-only", action="store_true", help="Check When2Call user requests separately")
    p.add_argument("--locate-blocks", action="store_true", help="Record matched rows for training exclusion")
    args = p.parse_args()
    tokenizer = Tokenizer.from_file(str(args.hf / "tokenizer.json"))
    tokens = np.load(args.train, mmap_mode="r")
    if args.agent_only:
        from .agent import benchmark
        from .arithmetic import problems
        _, tasks = benchmark(args.data)
        rows = list(agent_questions(tasks, problems(args.data, contest=True)))
    elif args.when_only:
        from .arc import question_rows
        rows = [("when/" + r["id"], r["question"]) for r in question_rows(args.data, "when")]
    elif args.ceval_only:
        from .arc import question_rows
        rows = [("ceval/" + r["id"], r["question"]) for r in question_rows(args.data, "ceval")]
    else:
        rows = list(questions(args.data, args.gsm8k))

    def texts():
        for start in range(0, len(tokens), 64):
            yield from tokenizer.decode_batch(tokens[start:start+64].tolist(), skip_special_tokens=False)

    locations = matching_rows(rows, texts()) if args.locate_blocks else None
    report = dict(prompts=len(rows), train_tokens=tokens.size,
                  train_tokens_sha256=hashlib.sha256(tokens.tobytes()).hexdigest(),
                  blocks=block_overlap(tokens, [np.load(p, mmap_mode="r") for p in args.previous]),
                  complete_prompt_matches=list(locations) if args.locate_blocks else matches(rows, texts()))
    if args.locate_blocks:
        report["matching_rows"] = locations
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    main()
