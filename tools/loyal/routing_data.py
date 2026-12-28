"""Train on recorded first actions and clarification questions from the training partition."""
from collections import Counter
import hashlib
import json
import re

import numpy as np

from .overlap import normalized
from .typed_data import training_trajectories


def _literal(value, text):
    if type(value) not in (int, str) or not 2 <= len(str(value).strip()) <= 120:
        return False
    return bool(re.search(r"(?<!\w)" + re.escape(str(value)) + r"(?!\w)", text, flags=re.I))


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def exercise(row, *, omit=False):
    """Select examples with explicit evidence for each required argument in a user turn."""
    messages = row["messages"]
    if [m["role"] for m in messages[:2]] != ["user", "assistant"]:
        return None
    first, answer = messages[0]["content"].strip(), messages[1]
    ask = not answer.get("tool_calls")
    if ask and ([m["role"] for m in messages[2:4]] != ["user", "assistant"]
                or not answer["content"].strip().endswith(("?", "？"))):
        return None
    step = 3 if ask else 1
    calls = messages[step].get("tool_calls", [])
    if len(calls) != 1 or not first:
        return None
    call = calls[0]["function"]
    tools = {t["function"]["name"]: t["function"] for t in row["tools"]}
    spec = tools[call["name"]].get("parameters") or {}
    args = call["arguments"]
    required = sorted(spec.get("required") or [])
    if not required or not set(required) <= args.keys():
        return None
    missing = [k for k in required if not _literal(args[k], first)]
    if len(missing) != int(ask):
        return None
    field = (missing or required)[0]
    if ask and not _literal(args[field], messages[2]["content"]):
        return None
    # For clarification cases even the distractors must omit the later user reply.
    known = {k: v for k, v in args.items() if k != field and _literal(v, first)}
    incomplete = _json(dict(name=call["name"], arguments=known))
    uid = row["id"]["uid"]
    if ask:
        question = answer["content"].strip()
        invocation = _json(dict(name=call["name"], arguments={**known, field: None}))
        target = question
        action = "ask"
    else:
        question = f"Could you provide the value of {field}?"
        invocation = _json(call)
        action, target = "call", invocation
        if omit:
            # Keep the original invocation as an unsupported guess among the alternatives.
            marker = ("[unspecified]", "____", "...", "[not provided]")[hashlib.sha256(uid.encode()).digest()[0] % 4]
            pattern = r"(?<!\w)" + re.escape(str(args[field])) + r"(?!\w)"
            first = re.sub(pattern, marker, first, flags=re.I)
            action, target = "omit", question
    alternatives = [invocation, question, incomplete, "I don't have a command for this request."]
    if len(set(alternatives)) != 4:
        return None
    indices = sorted(range(4), key=lambda i: hashlib.sha256(f"41/{uid}/{i}".encode()).digest())
    choices = [alternatives[i] for i in indices]
    options = "\n".join(f"{k}) {v}" for k, v in zip("ABCD", choices, strict=True))
    prompt = ("Choose the next step in the conversation. Use the declared parameters and the information "
              "the customer has provided. Return just the option letter.\n"
              f"API catalog\n{_json(list(tools.values()))}\nCustomer\n{first}\n{options}")
    if (ask and _literal(args[field], prompt)) or any(x in prompt for x in ("<|", "<tool_", "</tool_", "<think>")):
        return None
    return dict(action=action, choices=choices,
                messages=[dict(role="user", content=prompt),
                          dict(role="assistant", content="ABCD"[choices.index(target)])])


def render(row, tok, template, pad):
    from .focus_data import label_targets

    uid = row["id"]["uid"]
    # One in four by independent ID hash, with the same alternatives as the unmasked turn.
    item = exercise(row, omit=hashlib.sha256(("omit/" + uid).encode()).digest()[0] < 64)
    if not item:
        return None
    query, letter = [m["content"] for m in item["messages"]]
    text = template.render(messages=item["messages"], tools=None, enable_thinking=False,
                           reasoning_effort="medium", add_generation_prompt=False, **tok.specials)
    encoded = tok.backend.encode(text, add_special_tokens=False)
    labels = label_targets(text, np.asarray(encoded.offsets)[:, 0])
    if int((labels == 5).sum()) != 1 or np.any(labels == 4):
        raise ValueError("Expected a single answer with no actual tool execution")
    key = row["id"]["toolset_sha256"]
    record = dict(uid=uid, prompt_sha256=hashlib.sha256(normalized(query)).hexdigest(),
                  toolset_sha256=key, partition_sha256=key, users=1, actions=0, observations=0,
                  source_group=row["group"], source_prompt_sha256=row["id"]["prompt_sha256"],
                  action=item["action"], letter=letter)
    return encoded.ids + [pad], np.append(labels, np.uint8(0)), record


def _renderer(group):
    if group == "routing":
        return render
    if group == "availability":
        from .availability_data import render as render_availability
        return render_availability
    raise ValueError("Unknown decision curriculum")


def build_routing(standard, mixed, source, seed, tok, template, pad, count, seen, *, group="routing"):
    """Use training IDs left after packing the full boolean conversations."""
    from .focus_data import Bins, LENGTH

    groups = ("tool_plain", "tool_think")
    used_ids = {d["id"]["uid"] for g in groups for d in mixed[g].docs}
    entries = [(d["id"], g) for g in groups for d in standard[g].docs if d["id"]["uid"] not in used_ids]
    bucket = Bins(count, LENGTH, pad)
    candidates = Counter()
    encode = _renderer(group)
    for row in training_trajectories(source, entries, seed):
        record = encode(row, tok, template, pad)
        if record is None:
            continue
        ids, targets, fields = record
        candidates[fields["action"]] += 1
        key = fields["prompt_sha256"]
        if key not in seen and not bucket.full() and bucket.push(ids, targets, fields):
            seen.add(key)
    if not bucket.used.min() or bucket.used.sum() < .9 * bucket.tokens.size:
        raise ValueError("Insufficient training decisions to fill the routing rows")
    with source.open("rb") as f:
        return bucket, dict(source_sha256=hashlib.file_digest(f, "sha256").hexdigest(),
                            eligible_ids=len(entries), candidates=candidates)


def audit_routing(source, expected_sha, docs, train, labels, seed, tok, template, pad, *, group="routing"):
    """Rebuild each exercise from its original training ID and compare both token and label streams."""
    with source.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected_sha:
            raise ValueError("Changed routing source")
    encode = _renderer(group)
    selected = [d for d in docs if d["group"] == group]
    by_uid = {d["id"]["uid"]: d for d in selected}
    if not selected or len(selected) != len(by_uid) or any(d["split"] != "train" for d in selected):
        raise ValueError("Expected distinct training IDs for routing")
    catalog = "source_toolset_sha256" if group == "availability" else "toolset_sha256"
    entries = [(dict(uid=r["uid"], prompt_sha256=r["source_prompt_sha256"], toolset_sha256=r[catalog]),
                r["source_group"]) for r in (d["id"] for d in selected)]
    actions, letters = Counter(), Counter()
    for row in training_trajectories(source, entries, seed):
        doc = by_uid.pop(row["id"]["uid"])
        result = encode(row, tok, template, pad)
        if result is None:
            raise ValueError("No matching first decision")
        ids, targets, record = result
        i, span = doc["row"], slice(doc["start"], doc["end"])
        if (doc["id"] != record or not np.array_equal(train[i, span], ids)
                or not np.array_equal(labels[i, span], targets)):
            raise ValueError("Different routing exercise or targets")
        actions[record["action"]] += 1
        if group == "routing":
            letters[record["letter"]] += 1
    if by_uid:
        raise ValueError("Missing training records for routing")
    result = dict(verified_ids=len(selected), source_sha256=expected_sha, actions=actions)
    if group == "routing":
        result["letters"] = letters
    return result
