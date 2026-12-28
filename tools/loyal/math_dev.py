"""Select a fixed development set from the unused tail of the GSM8K training split."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from .overlap import matches, normalized
from .prepare_data import parquet
from .summarize import save


def reserve(training, official, *, tail=512, count=96):
    """Reject duplicated questions and use only the official test inputs for exclusion."""
    if not 0 < count <= tail <= len(training):
        raise ValueError("Invalid reserved tail or requested count")
    occurrences = Counter(normalized(r["question"]) for r in training)
    occurrences.update(normalized(r["question"]) for r in official)
    order = sorted(range(len(training)-tail, len(training)),
                   key=lambda i: hashlib.sha256(f"38/{i}".encode()).digest())
    chosen = []
    for i in order:
        row = training[i]
        question = row["question"]
        if not question.strip() or occurrences[normalized(question)] != 1:
            continue
        value = row["answer"].rsplit("####", 1)
        if len(value) != 2:
            raise ValueError(f"Missing answer marker in training record {i}")
        chosen.append((f"train-{i}", question, value[1].strip()))
        if len(chosen) == count:
            return chosen
    raise ValueError("Insufficient unique questions in reserved training rows")


def _dataset(data, tail, count):
    train, test = (data / f"gsm8k_{part}.parquet" for part in ("train", "test"))
    cases = reserve(list(parquet(train)), parquet(test), tail=tail, count=count)
    return cases, dict(source="gsm8k_train", tail=tail, count=count, keys=[q[0] for q in cases],
                       train_sha256=hashlib.sha256(train.read_bytes()).hexdigest(),
                       test_sha256=hashlib.sha256(test.read_bytes()).hexdigest())


def build_plan(data, tokenizer, pools, *, tail=512, count=96):
    cases, plan = _dataset(data, tail, count)
    if not pools:
        raise ValueError("Supply the training pools to audit")
    plan["pools"] = []
    for path in pools:
        tokens = np.load(path, mmap_mode="r")
        if tokens.ndim != 2 or tokens.size == 0:
            raise ValueError("Expected a packed training matrix")

        def texts():
            for start in range(0, len(tokens), 64):
                yield from tokenizer.decode_batch(tokens[start:start+64].tolist(), skip_special_tokens=False)

        found = matches([(key, text) for key, text, _ in cases], texts())
        if found:
            raise ValueError(f"Training overlap in {path} for {found}")
        plan["pools"].append(dict(sha256=hashlib.sha256(tokens).hexdigest(), tokens=tokens.size, matches=found))
    return plan


def checked_problems(data, plan):
    cases, expected = _dataset(data, plan["tail"], plan["count"])
    if (any(plan.get(k) != v for k, v in expected.items()) or not plan.get("pools")
            or any(p.get("matches") != [] or not p.get("sha256") or p["tokens"] <= 0 for p in plan["pools"])):
        raise ValueError("Changed math development inputs or unverified overlap")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "hf", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(args.hf / "tokenizer.json"))
    plan = build_plan(args.data, tok, args.train)
    save(args.output, plan)
    print(len(checked_problems(args.data, plan)), "development items checked against", len(plan["pools"]), "pools")


if __name__ == "__main__":
    main()
