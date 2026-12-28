"""Build the continuation corpus from fresh records, keeping evaluation inputs fixed."""
import argparse
from collections import Counter
import hashlib
from itertools import islice
import json
from pathlib import Path
from shutil import copyfile

from jinja2.sandbox import ImmutableSandboxedEnvironment
import numpy as np
from tokenizers import Tokenizer

from .prepare_data import blocks, chat_records, parquet


def format_messages(row):
    metadata = json.loads(row["metadata"]) if isinstance(row["metadata"], str) else row["metadata"]
    tools = (metadata or {}).get("tools") or None
    if isinstance(tools, str):
        tools = json.loads(tools)
    messages = []
    for src in row["messages"]:
        text = src.get("content") or ""
        msg = {"role": src["role"], "content": text}
        if src["role"] == "assistant" and "</think>" in text:
            thought, answer = text.split("</think>", 1)
            msg.update(reasoning_content=thought.strip().removeprefix("<think>").strip(),
                       content=answer.strip())
        if src.get("tool_calls"):
            entries = []
            for action in src["tool_calls"]:
                function = action["function"]
                arguments = function["arguments"]
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                if not isinstance(arguments, dict):
                    raise ValueError("Expected tool argument object")
                entries.append({"type": "function", "function": {"name": function["name"],
                                                                 "arguments": arguments}})
            msg["tool_calls"] = entries
        messages.append(msg)
    return messages, tools, row["reasoning"] == "on"


def nemotron(group, data, template, seed, metadata):
    import pyarrow.parquet as pq

    path, = data.glob(f"{group}-00000-of-*.parquet")
    table = pq.read_table(path).combine_chunks()
    order = np.random.default_rng(seed).permutation(len(table))
    skipped = metadata.setdefault("skipped", {})
    skipped[group] = 0
    for start in range(0, len(order), 64):
        for row in table.take(order[start:start+64]).to_pylist():
            try:
                messages, tools, thinking = format_messages(row)
            except (ValueError, KeyError, TypeError):
                skipped[group] += 1
                continue
            if (not any(m["role"] == "user" and len(m["content"].strip()) >= 12 for m in messages)
                    or not messages or messages[-1]["role"] != "assistant"
                    or any(m["role"] not in ("system", "assistant", "tool", "user") for m in messages)):
                skipped[group] += 1
                continue
            if group == "tool" and int(row["uuid"].replace("-", "")[:8], 16) % 2 == 0:
                for message in messages:
                    message.pop("reasoning_content", None)
                thinking = False
            yield template.render(messages=messages, tools=tools, enable_thinking=thinking,
                                  reasoning_effort="medium", add_generation_prompt=False)


def smoltalk(group, data, template):
    for row in parquet(data / f"{group}.parquet"):
        messages = row["messages"]
        if not any(m["role"] == "user" and m["content"].strip() for m in messages):
            continue
        yield template.render(messages=messages, tools=None, enable_thinking=False,
                              reasoning_effort="medium", add_generation_prompt=False)


def stream_offset(previous, group):
    """blocks() takes whole batches, discarding the unused records in the last batch."""
    start = 0
    for info in previous:
        used = info["records_consumed"].get(group, 0)
        counts = used.values() if isinstance(used, dict) else [used]
        start += sum((n+63)//64*64 for n in counts)
    return start


def pool_training(data, extension, seed=43):
    """Combine independent training partitions, preserving calibration and both held-out splits."""
    primary, extra = [json.loads((d / "blocks.json").read_text()) for d in (data, extension)]
    if "expansion" in primary:
        raise ValueError("Training pool already includes an extension")
    if primary["train_tokens_sha256"] != extra["previous_sha256"]:
        raise ValueError("Extension does not belong to this training pool")
    for split in ("dev.npz", "test.npz"):
        if (data / split).read_bytes() != (extension / split).read_bytes():
            raise ValueError(f"Inconsistent {split} across training partitions")
    arrays, origins = [], []
    for path, meta in ((data, primary), (extension, extra)):
        ids = np.load(path / "train.npy")
        names = np.load(path / "origins.npy")
        if (ids.ndim != 2 or ids.dtype != np.int32 or names.shape != (len(ids),)
                or hashlib.sha256(ids).hexdigest() != meta["train_tokens_sha256"]
                or Counter(names.tolist()) != meta["train_sequences"]):
            raise ValueError(f"Invalid training records in {path}")
        arrays.append(ids)
        origins.append(names)
    if len(arrays[0]) < 128 or Counter(origins[0][:128].tolist()) != primary["calibration_128"]:
        raise ValueError("Inconsistent calibration prefix")
    rows = np.concatenate(arrays)
    if len({hashlib.sha256(row).digest() for row in rows}) != len(rows):
        raise ValueError("Duplicate training rows across partitions")
    order = np.arange(len(rows))
    np.random.default_rng(seed).shuffle(order[128:])
    train, names = rows[order], np.concatenate(origins)[order]
    report = dict(primary, tokens=train.size, train_tokens_sha256=hashlib.sha256(train).hexdigest(),
                  train_sequences=dict(Counter(names.tolist())), expansion=dict(
                      seed=seed, preserved_rows=128, primary_sha256=primary["train_tokens_sha256"],
                      permutation_sha256=hashlib.sha256(order.astype("<i8")).hexdigest(), extension=extra))
    for name, values in (("train", train), ("origins", names)):
        np.save(data / (name + ".pooled.npy"), values)
    (data / "blocks.pooled.json").write_text(json.dumps(report, indent=2) + "\n")
    for name in ("train.npy", "origins.npy", "blocks.json"):
        (data / name.replace(".", ".pooled.")).replace(data / name)
    return report


def verify_pool(data, train):
    """Invert the saved shuffle and check both source arrays before training or publishing."""
    path = data / "blocks.json"
    info = json.loads(path.read_text())
    plan = info.get("expansion")
    if (not plan or plan["preserved_rows"] != 128
            or hashlib.sha256(train).hexdigest() != info["train_tokens_sha256"]):
        raise ValueError("Invalid expanded training pool")
    order = np.arange(len(train))
    np.random.default_rng(plan["seed"]).shuffle(order[128:])
    if hashlib.sha256(order.astype("<i8")).hexdigest() != plan["permutation_sha256"]:
        raise ValueError("Changed training pool permutation")
    split = len(train) - sum(plan["extension"]["train_sequences"].values())
    inverse = np.argsort(order)
    extra = plan["extension"]
    if (split < 128 or extra["previous_sha256"] != plan["primary_sha256"]
            or hashlib.sha256(train[inverse[:split]]).hexdigest() != plan["primary_sha256"]
            or hashlib.sha256(train[inverse[split:]]).hexdigest() != extra["train_tokens_sha256"]):
        raise ValueError("Inconsistent source partition after undoing the training shuffle")
    origins = np.load(data / "origins.npy")
    if (origins.shape != (len(train),) or Counter(origins[:128].tolist()) != info["calibration_128"]
            or Counter(origins.tolist()) != info["train_sequences"]
            or Counter(origins[inverse[split:]].tolist()) != extra["train_sequences"]):
        raise ValueError("Changed pool domains")
    return dict(expanded_data_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                origins_sha256=hashlib.sha256((data / "origins.npy").read_bytes()).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("hf", "data", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--mini", type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--after", type=Path, help="Use the next 16,384 blocks after this first extension")
    p.add_argument("--pool", action="store_true", help="Merge the first extension into the training data")
    args = p.parse_args()
    if args.pool and args.after:
        p.error("--pool expects the first extension")
    data, dest = args.data, args.output
    if data.resolve() == dest.resolve() or (args.after and dest.resolve() == args.after.resolve()):
        raise ValueError("Choose a separate directory for continuation data")
    dest.mkdir(parents=True, exist_ok=True)
    prior = json.loads((data / "blocks.json").read_text())
    if "expansion" in prior:
        raise ValueError("Expand the original data before pooling")
    previous = [prior]
    if args.after:
        second = json.loads((args.after / "blocks.json").read_text())
        if second["previous_sha256"] != prior["train_tokens_sha256"]:
            raise ValueError("First extension does not follow the supplied initial dataset")
        previous.append(second)
    seed = (40 if args.after else 39) if args.seed is None else args.seed
    stream_seed = previous[1]["seed"] if args.after else seed
    tok = Tokenizer.from_file(str(args.hf / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    eot = tok.token_to_id("<|endoftext|>")
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, autoescape=False)
    template = env.from_string((args.hf / "chat_template.jinja").read_text())
    counts = dict(wiki=512, pile=1536, chat=768, zh=768, zh_reason=384,
                  code=384, nemo_math=512, nemo_tool=1248, tools=32)
    counts.update({"smol-magpie-ultra": 1024, "smol-constraints": 512, "self-oss-instruct": 512})
    if args.after:
        counts = dict(pile=3072, chat=1792, zh=1536, zh_reason=1280, code=1280,
                      nemo_math=1280, nemo_tool=2304)
        counts.update({"smol-magpie-ultra": 1536, "smol-constraints": 1024, "self-oss-instruct": 1280})
    info = dict(seed=seed, train_sequences=counts, records_consumed={}, advance={},
                previous_sha256=previous[-1]["train_tokens_sha256"])
    if args.after:
        info["nemotron_stream_seed"] = stream_seed
    origins, arrays = [], []
    for group, count in counts.items():
        if group == "wiki":
            tokens = tok.encode((data / "wiki_train.txt").read_text(), add_special_tokens=False).ids
            start = prior["train_sequences"][group]*2048
            arr = np.asarray(tokens[start:start+count*2048], dtype=np.int32).reshape(count, 2048)
        else:
            if group.startswith("nemo_"):
                rows = nemotron(group.removeprefix("nemo_"), data, template, stream_seed, info)
            elif group.startswith(("smol-", "self-")):
                rows = smoltalk(group, data, template)
            else:
                if group == "pile":
                    rows = (row["text"] for row in parquet(data / "pile.parquet"))
                else:
                    rows = chat_records(group, data, args.mini or data, template)
            advance = stream_offset(previous, group)
            if advance:
                info["advance"][group] = advance
                rows = islice(rows, advance, None)
            arr, used = blocks(rows, count, 2048, tok, eot)
            info["records_consumed"][group] = used
        origins.extend([group]*count)
        arrays.append(arr)
        print(group, count, flush=True)
    order = np.random.default_rng(seed).permutation(len(origins))
    train = np.concatenate(arrays)[order]
    info.update(tokens=train.size, train_tokens_sha256=hashlib.sha256(train.tobytes()).hexdigest())
    np.save(dest / "train.npy", train)
    np.save(dest / "origins.npy", np.asarray(origins)[order])
    for split in ("dev", "test"):
        copyfile(data / f"{split}.npz", dest / f"{split}.npz")
    (dest / "blocks.json").write_text(json.dumps(info, indent=2)+"\n")
    print(info)
    if args.pool:
        print("Combined training pool", pool_training(data, dest)["train_tokens_sha256"])


if __name__ == "__main__":
    main()
