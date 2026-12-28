"""Create deterministic disjoint train, validation and test token blocks."""
import argparse
from collections import Counter
import hashlib
from itertools import islice
import json
from pathlib import Path
import re

from jinja2.sandbox import ImmutableSandboxedEnvironment
import numpy as np
from tokenizers import Tokenizer


def parquet(path):
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
        yield from batch.to_pylist()


def jsonl(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def chat_records(source, data, mini, template):
    if source == "tools":
        rows = json.loads((data / "hermes.json").read_text())
    elif source in {"zh", "zh_reason"}:
        rows = jsonl(mini / ("sft_mini_512.jsonl" if source == "zh" else "r1_mix_1024.jsonl"))
    elif source == "code":
        rows = jsonl(data / "code.jsonl")
    else:
        rows = parquet(data / ("ultrachat.parquet" if source == "chat" else "gsm8k_train.parquet"))
    for row in rows:
        tools = None
        if source == "tools":
            tools = json.loads(row["tools"])
            messages = row["conversations"]
            if len(messages) < 3:
                continue
            calls = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", messages[2]["value"], re.S)
            try:
                calls = [json.loads(c) for c in calls]
            except json.JSONDecodeError:
                continue
            if not calls or not all(isinstance(c, dict) and isinstance(c.get("arguments"), dict)
                                    and c.get("name") for c in calls):
                continue
            messages = [{"role": "user", "content": messages[1]["value"]},
                        {"role": "assistant", "content": "", "tool_calls": calls}]
        elif source in {"zh", "zh_reason"}:
            messages = row["conversations"]
            if not any(m["role"] == "user" for m in messages):
                continue
            for m in messages:
                if m["role"] == "assistant" and "</think>" in m["content"]:
                    thought, answer = m["content"].split("</think>", 1)
                    m["reasoning_content"] = thought.removeprefix("<think>").strip()
                    m["content"] = answer.strip().removeprefix("<answer>").removesuffix("</answer>").strip()
        elif source == "chat":
            messages = row["messages"]
        else:
            question, answer = (("problem", "solution") if source == "code" else ("question", "answer"))
            messages = [{"role": "user", "content": row[question]},
                        {"role": "assistant", "content": row[answer]}]
        yield template.render(messages=messages, tools=tools, add_generation_prompt=False,
                              enable_thinking=source == "zh_reason", reasoning_effort="medium")


def blocks(records, count, length, tokenizer, separator):
    ids = []
    seen = 0
    while len(ids) < count * length:
        texts = list(islice(records, 64))
        if not texts:
            raise ValueError(f"Insufficient records for {count} blocks: have {len(ids)//length}")
        for encoded in tokenizer.encode_batch(texts, add_special_tokens=False):
            ids.extend(encoded.ids)
            if separator is not None:
                ids.append(separator)
            seen += 1
            if len(ids) >= count * length:
                break
    return np.array(ids[:count * length], dtype=np.int32).reshape(count, length), seen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--mini", type=Path, help="Local minimind_dataset directory")
    p.add_argument("--pile", type=Path, help="Local NeelNanda/pile-10k JSONL or Parquet")
    p.add_argument("--seed", type=int, default=38)
    args = p.parse_args()
    data = args.data
    mini = args.mini or data
    pile = args.pile or data / "pile.parquet"
    tok = Tokenizer.from_file(str(args.hf / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    eot = tok.token_to_id("<|endoftext|>")
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, autoescape=False)
    template = env.from_string((args.hf / "chat_template.jinja").read_text())
    rng = np.random.default_rng(args.seed)
    counts = {"wiki": 384, "pile": 512, "chat": 1024, "zh": 512, "zh_reason": 384,
              "code": 512, "math": 384, "tools": 384}
    train, dev, test, origins = [], {}, {}, []
    metadata = {"seed": args.seed, "train_sequences": counts, "records_consumed": {}}
    for split in ("train", "valid", "test"):
        text = "\n\n".join(r["text"] for r in parquet(data / f"wiki_{split}.parquet"))
        (data / f"wiki_{split}.txt").write_text(text)
        ids = tok.encode(text, add_special_tokens=False).ids
        if split == "valid":
            dev["wiki"] = np.array(ids[:8192], dtype=np.int32).reshape(8, 1024)
        elif split == "test":
            test["wiki"] = np.array(ids[:65536], dtype=np.int32).reshape(32, 2048)
        else:
            train.append(np.array(ids[:counts["wiki"]*2048], dtype=np.int32).reshape(-1, 2048))
            origins.extend(["wiki"] * counts["wiki"])
    for source, n in counts.items():
        if source == "wiki":
            continue
        if source == "pile":
            examples = parquet(pile) if pile.suffix == ".parquet" else jsonl(pile)
            rows = (r["text"] for r in examples)
        else:
            rows = chat_records(source, data, mini, template)
        # Consume separate records for each split, discarding incomplete tails.
        dev[source], d = blocks(rows, 4, 1024, tok, eot)
        test[source], t = blocks(rows, 8, 2048, tok, eot)
        part, a = blocks(rows, n, 2048, tok, eot)
        train.append(part)
        origins.extend([source] * n)
        metadata["records_consumed"][source] = {"dev": d, "test": t, "train": a}
        print(source, n, "sequences", flush=True)
    order = rng.permutation(len(origins))
    train = np.concatenate(train)[order]
    origins = np.array(origins)[order]
    metadata["calibration_128"] = dict(Counter(origins[:128].tolist()))
    metadata["tokens"] = train.size
    metadata["train_tokens_sha256"] = hashlib.sha256(train.tobytes()).hexdigest()
    print(metadata)
    np.save(data / "train.npy", train)
    np.save(data / "origins.npy", origins)
    np.savez(data / "dev.npz", **dev)
    np.savez(data / "test.npz", **test)
    (data / "blocks.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
