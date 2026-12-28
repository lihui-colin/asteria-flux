"""Teacher-forced tool decisions and field accuracy, excluding fixed XML scaffolding."""
from collections import Counter
import re

import numpy as np


FUNCTION = re.compile(r"<function=([^>]+)>")
ARGUMENT = re.compile(r"<parameter=([^>]+)>\n(.*?)\n</parameter>", re.S)


def spans(ids, labels, tokenizer, domain):
    """Yield half-open prediction ranges. Position i predicts token i+1."""
    starts = np.flatnonzero((labels == 4) & (np.roll(labels, 1) != 4))
    stops = np.flatnonzero((labels == 4) & (np.roll(labels, -1) != 4)) + 1
    for a, b in zip(starts, stops, strict=True):
        tokens = ids[a+1:b+1].tolist()
        text = tokenizer.decode(tokens, skip_special_tokens=False)
        encoded = tokenizer.encode(text, add_special_tokens=False)
        if encoded.ids != tokens or not text.startswith("<tool_call>"):
            raise ValueError("Cannot align XML action with token IDs")
        if a and labels[a-1] in (1, 2):
            yield "starts_call", a, a+1
        offsets = np.array(encoded.offsets)

        def field(kind, bounds):
            lo, hi = bounds
            overlap = np.flatnonzero((offsets[:, 1] > lo) & (offsets[:, 0] < hi))
            if not len(overlap):
                raise ValueError("Cannot align action field")
            return kind, a+overlap[0], a+overlap[-1]+1

        funcs, params = list(FUNCTION.finditer(text)), list(ARGUMENT.finditer(text))
        if len(funcs) != text.count("<tool_call>") or len(params) != text.count("<parameter="):
            raise ValueError("Missing action fields")
        for match in funcs:
            yield field("function", match.span(1))
        for match in params:
            yield field("parameter", match.span(1))
            if match[2]:
                yield field("value", match.span(2))
    for i in np.flatnonzero(labels == 5):
        yield ("no_tool" if domain == "no_tool" else "starts_text"), i, i+1


def _values(ids, tags, tokenizer):
    for name, a, b in spans(ids, tags, tokenizer, "tool_plain"):
        if name == "value":
            yield a, b, tokenizer.decode(ids[a+1:b+1].tolist(), skip_special_tokens=False)


def mark_literals(tokens, labels, tokenizer, *, category):
    """Mark predictions of complete lowercase JSON literals inside training actions."""
    marked = labels.copy()
    for ids, tags, output in zip(tokens, labels, marked, strict=True):
        for a, b, text in _values(ids, tags, tokenizer):
            if text in ("true", "false", "null"):
                output[a:b] = category
    return marked


def value_literals(tokens, labels, tokenizer):
    """Count exact boolean spellings only in complete assistant argument values."""
    values = rows_with_literals = 0
    literals = Counter()
    for ids, tags in zip(tokens, labels, strict=True):
        has_literal = False
        for _, _, value in _values(ids, tags, tokenizer):
            values += 1
            if value in ("true", "false", "True", "False"):
                literals[value] += 1
                has_literal = True
        rows_with_literals += has_literal
    return dict(values=values, literals=dict(literals), rows_with_literals=rows_with_literals)


def update(totals, positions, ids, student, teacher, marker):
    for kind, a, b in positions:
        row = totals.setdefault(kind, dict(count=0, tokens=0, token_hits=0, teacher_token_hits=0,
                                           exact=0, teacher_exact=0))
        row["count"] += 1
        row["tokens"] += int(b-a)
        for prefix, predictions in (("", student), ("teacher_", teacher)):
            hits = (predictions[a:b] == ids[a+1:b+1])
            row[prefix+"exact"] += int(hits.all())
            row[prefix+"token_hits"] += int(hits.sum())
            if kind in ("starts_call", "starts_text", "no_tool"):
                key = prefix+"predicted_call"
                row[key] = row.get(key, 0) + int(predictions[a] == marker)
