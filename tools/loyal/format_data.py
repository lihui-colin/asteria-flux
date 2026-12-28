"""Build checkable style exercises from the unused part of the UltraChat training file."""
from collections import Counter
from copy import copy
import hashlib
from itertools import islice
import json
import re

from .prepare_data import parquet


INSTRUCTIONS = {
    "no_comma": ("Write the answer without commas.", "Do not use any commas in the reply.",
                 "Please avoid commas throughout.", "Keep your response free of commas.",
                 "Omit every comma from your answer.", "Use no comma characters in your response."),
    "upper": ("Use only capital letters for the text.", "WRITE YOUR ANSWER IN ALL CAPS.",
              "Put the entire response in uppercase.", "Please capitalize every letter of your answer."),
    "lower": ("Use lowercase throughout.", "Please leave out all capital letters.",
              "I want the entire answer in lowercase.", "Use only lower case letters in your reply."),
    "paragraphs": ("Answer in exactly {} paragraphs. Leave a blank line between them.",
                   "Use {} paragraphs separated by blank lines.",
                   "Split the reply into {} paragraphs with an empty line between each.",
                   "Write {} paragraphs in total. Separate each paragraph with a blank line."),
    "arithmetic": ("Explain the calculation. Place the result on its own line after ####.",
                   "End the solution with a line in the form #### number.",
                   "Show the intermediate steps and mark your final number with ####."),
}
CONFLICT = re.compile(r"format|punctuat|comma|lowercase|upper[ -]?case|capital|paragraph|bullet|letter|code|"
                      r"sentence|word|json|verbatim|translat|quotation|poem|lyrics|table\b|csv", re.I)


def format_dialogue(messages, style, variant):
    """Create a new single-turn conversation, skipping incompatible inputs."""
    if len(messages) < 2 or [m["role"] for m in messages[:2]] != ["user", "assistant"]:
        return None
    prompt, response = [m["content"].strip() for m in messages[:2]]
    if (not prompt or not response or CONFLICT.search(prompt)
            or re.search(r"<[|/]|[{}\x60]|https?://", prompt + response)):
        return None
    choices = INSTRUCTIONS[style]
    instruction = choices[variant % len(choices)]
    if style == "no_comma":
        if response.count(",") > 4 or re.search(r"\d,\d", response):
            return None
        response = re.sub(r", (?=(?:and|then|or|but|so|yet|because|while|as|if|when)\b)", " ", response)
        if "," in response:
            return None
    elif style in ("lower", "upper"):
        if not re.search("[a-zA-Z]", response):
            return None
        response = response.lower() if style == "lower" else response.upper()
    elif style == "paragraphs":
        parts = response.split("\n\n")
        if not 2 <= len(parts) <= 6 or any(
                "\n" in p or not re.match("[A-Za-z]", p) or len(p.split()) < 5 for p in parts):
            return None
        instruction = instruction.format(len(parts))
    question = (prompt + "\n" + instruction if variant % 2 == 0 else instruction + "\n" + prompt)
    return [{"role": "user", "content": question}, {"role": "assistant", "content": response}]


def unused_offset(general, domain):
    from .expand import stream_offset

    info = json.loads((general / "blocks.json").read_text())
    previous = [info]
    if "expansion" in info:
        previous.append(info["expansion"]["extension"])
    return stream_offset(previous, domain)


def select_rows(bucket, count):
    """Take whole packed rows without changing the labels or the earlier corpus."""
    if not 0 < count <= len(bucket.used) or not bucket.used[:count].all():
        raise ValueError("Expected complete training rows")
    part = copy(bucket)
    part.used = bucket.used[:count].copy()
    part.tokens = bucket.tokens[:count].copy()
    part.labels = bucket.labels[:count].copy()
    part.docs = [doc for doc in bucket.docs if doc["row"] < count]
    return part


def practice_records(general, style):
    """Read only the training sources. Skip the general packer's three prefetched prefixes."""
    if style == "arithmetic":
        start = unused_offset(general, "math")
        stream = parquet(general / "gsm8k_train.parquet")
        for i, item in enumerate(islice(stream, start, None), start):
            answer = re.sub(r"<<[^<>]*>>", "", item["answer"].strip())
            if not re.search(r"\n#### -?[\d,.]+$", answer) or "<<" in answer or ">>" in answer:
                continue
            directions = INSTRUCTIONS[style]
            yield f"gsm8k-train-{i}", [
                {"role": "user", "content": item["question"].strip() + "\n\n" + directions[i % len(directions)]},
                {"role": "assistant", "content": answer}]
    else:
        start = unused_offset(general, "chat")
        stream = parquet(general / "ultrachat.parquet")
        for i, item in enumerate(islice(stream, start, None), start):
            pair = format_dialogue(item["messages"], style, i)
            if pair is None:
                continue
            prompt, answer = [m["content"] for m in pair]
            if (45 <= len(prompt) <= 450 and 75 <= len(answer) <= 2200 and re.match("[A-Za-z]", prompt)
                    and "as an ai" not in answer.lower()):
                yield f"ultrachat-{i}", pair


def audit_exercise(style, text):
    """Check a single decoded training record independently of its source transformation."""
    match = re.fullmatch(r"<\|im_start\|>user\n(.+?)<\|im_end\|>\n<\|im_start\|>assistant\n"
                         r"<think>\n\n</think>\n\n(.+?)<\|im_end\|>\n", text, flags=re.S)
    if not match or text.count("<|im_start|>") != 2 or text.count("<|im_end|>") != 2:
        raise ValueError("Expected an intact single-turn exercise")
    prompt, answer = match.groups()
    parts = answer.split("\n\n")
    if not any(s.format(len(parts)) in prompt.splitlines() for s in INSTRUCTIONS[style]):
        raise ValueError(f"Exercise instruction does not match {style} target")
    valid = {
        "upper": answer.isupper(),
        "lower": answer.islower(),
        "no_comma": "," not in answer,
        "paragraphs": 2 <= len(parts) <= 6 and all(p.strip() and "\n" not in p for p in parts),
        "arithmetic": re.search(r"\n#### -?\d+(?:,\d{3})*(?:\.\d+)?\Z", answer) is not None,
    }
    if not valid[style]:
        raise ValueError(f"Incorrect target format in {style} example")


def audit_practice(general, plan, docs, train, tokenizer):
    """Bind source files and reserved offsets to the records actually presented for training."""
    if set(plan["inputs"]) != {"blocks.json", "ultrachat.parquet", "gsm8k_train.parquet"}:
        raise ValueError("Unexpected format training sources")
    for name, expected in plan["inputs"].items():
        with (general / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Changed format training source {name}")
    offsets = {domain: unused_offset(general, domain) for domain in ("chat", "math")}
    extra = {"language"} if "language_sha256" in plan else set()
    if "composed" in plan["add"] and "language" in extra:
        extra.add("composed")
    if "typed_tools" in plan:
        extra.update({"routing", "availability"} & plan.keys())
    if plan["offsets"] != offsets or set(plan["add"]) != set(INSTRUCTIONS) | extra:
        raise ValueError("Inconsistent practice offsets or groups")
    checked = Counter()
    for doc in docs:
        style = doc["group"]
        if style not in INSTRUCTIONS:
            continue
        source, index = doc["id"]["uid"].rsplit("-", 1)
        domain, expected = ("math", "gsm8k-train") if style == "arithmetic" else ("chat", "ultrachat")
        if doc["split"] != "train" or source != expected or int(index) < offsets[domain]:
            raise ValueError("Practice record outside the reserved training partition")
        ids = train[doc["row"], doc["start"]:doc["end"] - 1]
        audit_exercise(style, tokenizer.decode(ids.tolist(), skip_special_tokens=False))
        checked[style] += 1
    if set(checked) != set(INSTRUCTIONS):
        raise ValueError("Missing format practice exercises")
    result = dict(offsets=offsets, verified=dict(checked))
    if "composed" in extra:
        from .compose_data import audit_composed

        result["composed"] = audit_composed(general / "ultrachat.parquet", offsets["chat"], docs, train, tokenizer)
    return result
