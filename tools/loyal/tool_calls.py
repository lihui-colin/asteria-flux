"""Strict offline scoring for three single-turn BFCL v3 subsets.

The scorer only compares the returned text and JSON values with the answer
files. It never evaluates expressions, imports a generated name or runs a tool.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import time

from jinja2.sandbox import ImmutableSandboxedEnvironment

from asteria_flux.models.qwen3_5.tokenization_hf import HFTokenizer
from .instructions import complete, completed_requests, server
from .prepare_data import jsonl


_CALL = re.compile(r"<tool_call>\s*<function=([^<>\s]+)>(.*?)</function>\s*</tool_call>", re.S)
_PARAMETER = re.compile(r"\s*<parameter=([^<>\s]+)>(.*?)</parameter>", re.S)


def _same(value, expected):
    if isinstance(value, bool) or isinstance(expected, bool):
        return value is expected
    if isinstance(value, list) and isinstance(expected, list):
        return len(value) == len(expected) and all(_same(x, y) for x, y in zip(value, expected))
    if isinstance(value, dict) and isinstance(expected, dict):
        return value.keys() == expected.keys() and all(_same(value[k], v) for k, v in expected.items())
    return value == expected


def _accepted(text, allowed):
    if any(isinstance(v, str) and v == text for v in allowed):
        return True
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return False
    return any(_same(value, x) for x in allowed)


def check_response(text, expected):
    """A missing argument is allowed when the key lists the empty string."""
    text = text.strip()
    if not text:
        return "empty"
    if expected is None:
        return "unwanted_call" if "<tool_call" in text or "<function=" in text else "pass"
    call = _CALL.fullmatch(text)
    if call is None or text.count("<tool_call>") != 1:
        return "format"
    name, body = call.groups()
    if name not in expected:
        return "function"
    args = {}
    pos = 0
    while body[pos:].strip():
        param = _PARAMETER.match(body, pos)
        if not param or param[1] in args:
            return "format"
        args[param[1]] = param[2].strip()
        pos = param.end()
    options = expected[name]
    if set(args) - set(options) or not all(
            _accepted(args[k], values) if k in args else "" in values for k, values in options.items()
    ):
        return "arguments"
    return "pass"


def schema(obj):
    if isinstance(obj, list):
        return [schema(v) for v in obj]
    if not isinstance(obj, dict):
        return obj
    types = {"dict": "object", "float": "number", "tuple": "array"}
    return {k: types.get(v, v) if k == "type" and isinstance(v, str) else schema(v)
            for k, v in obj.items() if not (k == "type" and v == "any")}


def examples(data, tokenizer):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, autoescape=False)
    template = env.from_string(tokenizer.chat_template)
    for group in ("simple", "multiple", "irrelevance"):
        path = data / f"BFCL_v3_{group}.json"
        truth = None
        if group != "irrelevance":
            truth = {item["id"]: item["ground_truth"][0]
                     for item in jsonl(data / "possible_answer" / path.name)}
        for item in jsonl(path):
            tools = [{"type": "function", "function": schema(f)} for f in item["function"]]
            text = template.render(messages=item["question"][0], tools=tools, add_generation_prompt=True,
                                   enable_thinking=False, reasoning_effort="medium", **tokenizer.specials)
            key = item["id"]
            yield (group, key, tokenizer.encode(text), truth[key] if truth is not None else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("server", "model", "hf", "data", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tok = HFTokenizer(args.hf)
    inputs = list(examples(args.data, tok))[:args.limit]
    if max(len(ids) for _, _, ids, _ in inputs) + args.max_new_tokens > args.context:
        raise ValueError("Increase --context to fit all prompts and their requested continuations")
    meta = args.output.with_suffix(".settings.json")
    key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    with args.model.open("rb") as stream:
        model_key = hashlib.file_digest(stream, "sha256").hexdigest()
    settings = dict(model=str(args.model), sha256=model_key, data_id=key, count=len(inputs),
                    parallel=args.parallel, max_new_tokens=args.max_new_tokens, context=args.context,
                    temperature=0, thinking=False, seed=38)
    if meta.exists() and json.loads(meta.read_text()) != settings:
        raise ValueError("Changed inputs, use a new output file")
    meta.write_text(json.dumps(settings, indent=2) + "\n")
    done = {r["key"]: r for r in jsonl(args.output)} if args.output.exists() else {}
    remaining = [row for row in inputs if row[1] not in done]
    print(f"Loaded {len(inputs)} prompts, pending {len(remaining)}", flush=True)
    start = time.monotonic()

    def generate(item):
        group, key, ids, _ = item
        reply = complete(url, ids, args.max_new_tokens)
        # Preserve XML tags that may themselves be special tokens.
        tokens = reply["tokens"]
        if tokens and tokens[-1] in tok.eos_token_ids:
            tokens = tokens[:-1]
        text = tok.decode(tokens, skip_special_tokens=False)
        return dict(key=key, group=group, response=text, prompt_tokens=len(ids),
                    generated=reply["tokens_predicted"], stop=reply["stop_type"])

    if remaining:
        with server(args) as url, args.output.open("a") as out:
            for item in completed_requests(generate, remaining, args.parallel):
                print(json.dumps(item, ensure_ascii=False), file=out, flush=True)
                done[item["key"]] = item
                if len(done) % 50 == 0 or len(done) == 1:
                    print(f"n={len(done)} seconds={time.monotonic()-start:.2f}", flush=True)
    counts, flags = {}, {}
    for group, key, _, truth in inputs:
        item = done[key]
        result = "limit" if item["stop"] == "limit" else check_response(item["response"], truth)
        counts.setdefault(group, Counter())[result] += 1
        flags[key] = result
    args.output.with_suffix(".scores.json").write_text(json.dumps(counts, indent=2) + "\n")
    args.output.with_suffix(".flags.json").write_text(json.dumps(flags, sort_keys=True) + "\n")
    print(counts)


if __name__ == "__main__":
    main()
