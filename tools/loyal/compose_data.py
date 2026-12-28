"""Compose and verify simultaneous writing constraints on unused UltraChat training pairs."""
from collections import Counter
from itertools import islice, zip_longest
import re
import unicodedata

from .format_data import INSTRUCTIONS, format_dialogue, unused_offset
from .prepare_data import parquet


SHAPES = {
    "letter": ("Write an email with [recipient] in the greeting and [sender] in the sign-off.",
               "Draft an email. Greet [recipient] and close the message as [sender]."),
    "quote": ('Put the entire reply inside double quotation marks.',
              'Enclose your whole answer in a single pair of straight double quotes.'),
    "bullets": ("Write {} bullet points. Start each line with an asterisk and a space.",
                "Use exactly {} items in a list. Begin every item with '* ' on its own line."),
    "paragraphs": INSTRUCTIONS["paragraphs"],
}
LIMITS = ("Keep the reply under {} words.", "Use fewer than {} words in total.")


def _style(shape, variant):
    if shape == "letter":
        return "no_comma"
    if shape == "quote":
        return ("lower", "upper")[variant % 2]
    return ("no_comma", "upper", "lower", "no_comma")[variant % 4]


def _directions(shape, variant, count, answer):
    def choose(lines):
        return lines[(variant // 2) % len(lines)]

    layout = choose(SHAPES[shape]).format(count)
    style = choose(INSTRUCTIONS[_style(shape, variant)])
    lines = [layout, style] if variant % 2 else [style, layout]
    if variant % 3 == 0:
        limit = (len(answer.split()) // 50 + 1) * 50
        lines.append(choose(LIMITS).format(limit))
    return " ".join(lines)


def compose_dialogue(messages, shape, variant):
    """Change only presentation. Discard inputs with conflicting directions or unsuitable content."""
    style = _style(shape, variant)
    styled = format_dialogue(messages, style, variant)
    if not styled or (shape in ("bullets", "paragraphs") and not format_dialogue(messages, "paragraphs", variant)):
        return None
    prompt = messages[0]["content"].strip()
    answer = styled[1]["content"]
    if re.search(r"\[|\]|<|>|(?:subject|dear|sincerely|best regards)\b", answer, re.I):
        return None
    parts = answer.split("\n\n")
    if shape == "letter":
        answer = f"Hello [recipient]\n\n{answer}\n\nBest wishes\n[sender]"
    elif shape == "quote":
        if '"' in answer:
            return None
        answer = f'"{answer}"'
    elif shape == "bullets":
        answer = "\n".join("* " + p for p in parts)
    directions = _directions(shape, variant, len(parts), answer)
    question = "\n".join([prompt, directions] if variant % 2 else [directions, prompt])
    return [dict(role="user", content=question), dict(role="assistant", content=answer)]


def verify_pair(pair, shape, variant):
    """Re-evaluate every stated condition on a decoded reply, including the numerical bound."""
    prompt, answer = [m["content"] for m in pair]
    style = _style(shape, variant)
    checks = [shape, style]
    if not answer.strip() or not {"no_comma": "," not in answer, "upper": answer.isupper(),
                                 "lower": answer.islower()}[style]:
        raise ValueError("Writing style constraint failed")
    lines, paragraphs = answer.splitlines(), answer.split("\n\n")
    count = len(lines) if shape == "bullets" else len(paragraphs)
    if not {
        "letter": (answer.startswith("Hello [recipient]\n\n") and answer.endswith("\n\nBest wishes\n[sender]")
                   and answer.count("[") == answer.count("]") == 2),
        "quote": answer.count('"') == 2 and answer.startswith('"') and answer.endswith('"'),
        "bullets": 2 <= count <= 6 and all(line.startswith("* ") and line[2:].strip() for line in lines),
        "paragraphs": 2 <= count <= 6 and all(p.strip() and "\n" not in p for p in paragraphs),
    }[shape]:
        raise ValueError("Layout constraint failed")
    directions = _directions(shape, variant, count, answer)
    if directions not in prompt.splitlines():
        raise ValueError("Incorrect or missing combined directions")
    if variant % 3 == 0:
        bound = re.search(r"(\d+) words", directions)
        if not bound or len(answer.split()) >= int(bound[1]):
            raise ValueError("Word limit exceeded")
        checks.append("word_limit")
    return checks


def layout(index):
    # More inputs are eligible for quotes than for paragraphs or comma-free replies.
    choices = ("letter", "letter", "letter", "quote", "bullets", "bullets", "paragraphs", "paragraphs")
    return choices[index % len(choices)], index // len(choices)


def records(general):
    start = unused_offset(general, "chat")
    stream = parquet(general / "ultrachat.parquet")
    for i, item in enumerate(islice(stream, start, None), start):
        pair = compose_dialogue(item["messages"], *layout(i))
        if pair:
            prompt, answer = [m["content"] for m in pair]
            if (65 <= len(prompt) <= 600 and 100 <= len(answer) <= 2100
                    and "as an ai" not in answer.lower() and re.match("[A-Za-z]", prompt)):
                yield f"ultrachat-{i}", pair


def interleave(stream, used):
    """Alternate the four eligible layouts in a stable order, preserving source order within each."""
    groups = {shape: [] for shape in SHAPES}
    for uid, pair in stream:
        if uid not in used:
            shape, _ = layout(int(uid.removeprefix("ultrachat-")))
            groups[shape].append((uid, pair))
    for cycle in zip_longest(*groups.values()):
        yield from (record for record in cycle if record is not None)


def audit_composed(source, start, docs, train, tokenizer):
    """Re-render the original training rows and bind all IDs to the packed exercises."""
    uses = Counter(x["id"]["uid"] for x in docs)
    selected = {}
    for doc in docs:
        if doc["group"] != "composed":
            continue
        uid = doc["id"]["uid"]
        match = re.fullmatch(r"ultrachat-(0|[1-9]\d*)", uid)
        if doc["split"] != "train" or not match or int(match[1]) < start or uses[uid] != 1:
            raise ValueError("Invalid or repeated combined training exercise")
        selected[int(match[1])] = doc
    if not selected:
        raise ValueError("Missing combined exercises")
    conditions = Counter()
    verified = 0
    for i, item in enumerate(islice(parquet(source), max(selected)+1)):
        if i not in selected:
            continue
        doc = selected[i]
        shape, variant = layout(i)
        pair = compose_dialogue(item["messages"], shape, variant)
        if not pair:
            raise ValueError(f"Unsuitable source for combined exercise {i}")
        q, a = (m["content"] for m in pair)
        expected = (f"<|im_start|>user\n{q}<|im_end|>\n"
                    f"<|im_start|>assistant\n<think>\n\n</think>\n\n{a}<|im_end|>\n")
        ids = train[doc["row"], doc["start"]:doc["end"]-1].tolist()
        decoded = tokenizer.decode(ids, skip_special_tokens=False)
        if (decoded != unicodedata.normalize("NFC", expected)
                or tokenizer.encode(expected, add_special_tokens=False).ids != ids):
            raise ValueError(f"Changed prompt, answer or token IDs in combined exercise {i}")
        conditions.update(verify_pair(pair, shape, variant))
        verified += 1
    if verified != len(selected):
        raise ValueError("Invalid UltraChat source row")
    return dict(verified_ids=verified, conditions=dict(sorted(conditions.items())))
