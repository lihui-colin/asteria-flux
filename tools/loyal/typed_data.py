"""Build and audit training conversations whose recorded actions contain real boolean values."""
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
from itertools import zip_longest

import numpy as np
import pyarrow.parquet as pq

from .overlap import normalized
from .tool_calls import _CALL, _PARAMETER


NOTES = {
    "sdk": "The SDK accepts True or False for this flag.",
    "python": "In Python this bool has values False and True.",
    "default": "Possible values include True and False.",
    "json": "JSON represents this value as true or false.",
    "original": "",
}


def _fields(tools):
    return {t["function"]["name"]: (t["function"].get("parameters") or {}).get("properties") or {}
            for t in tools}


def boolean_actions(messages, tools):
    """Restrict the literal loss to unambiguous, schema-typed training trajectories."""
    fields = _fields(tools)
    result = []
    for message in messages:
        if message["role"] != "assistant":
            continue
        for entry in message.get("tool_calls", []):
            call = entry["function"]
            name = call["name"]
            for key, value in call["arguments"].items():
                if isinstance(value, str) and value.strip() in ("true", "false", "null"):
                    return []
                if fields[name][key].get("type") == "boolean":
                    if type(value) is not bool:
                        return []
                    result.append((name, key, value))
    return result


def describe_flags(tools, mode):
    """Add a type note to every boolean property, independently of the actual argument value."""
    if mode not in NOTES:
        raise ValueError("Unknown type note")
    result = deepcopy(tools)
    if NOTES[mode]:
        for fields in _fields(result).values():
            for field in fields.values():
                if field.get("type") == "boolean":
                    field["description"] = ((field.get("description") or "").rstrip() + " " + NOTES[mode]).strip()
    return result


def stratified(items):
    """Alternate conversations covering both values, just false and just true."""
    groups = {frozenset(s): [] for s in ((False, True), (False,), (True,))}
    for key, values in items:
        groups[frozenset(values)].append(key)
    for group in zip_longest(*groups.values()):
        yield from (key for key in group if key is not None)


def training_trajectories(source, entries, seed):
    """Read only the requested training IDs. Reject a held-out toolset or changed source record."""
    from .focus_data import _documents, _portion, trajectory_problem

    wanted = {fields["uid"]: (fields, group) for fields, group in entries}
    if not wanted or len(wanted) != len(entries):
        raise ValueError("Missing or repeated tool training identifiers")
    table = pq.read_table(source, columns=["uuid", "messages", "metadata", "reasoning"])
    ix = [i for i, uid in enumerate(table["uuid"].to_pylist()) if uid in wanted]
    if len(ix) != len(entries):
        raise ValueError("Changed tool training source indices")
    for uid, messages, tools, thinking in _documents(table.take(ix), "tool", seed, 0):
        if uid not in wanted:
            raise ValueError("Unexpected duplicate source trajectory")
        fields, group = wanted.pop(uid)
        key = normalized("\n".join(sorted(t["function"]["name"] for t in tools)))
        prompt = normalized("\n".join(m["content"] for m in messages if m["role"] == "user"))
        if (_portion(key) != "train" or group != ("tool_think" if thinking else "tool_plain")
                or trajectory_problem(messages, tools)
                or hashlib.sha256(key).hexdigest() != fields["toolset_sha256"]
                or hashlib.sha256(prompt).hexdigest() != fields["prompt_sha256"]):
            raise ValueError(f"Wrong training partition or changed tool trajectory {uid}")
        yield dict(id=fields, group=group, messages=messages, tools=tools, thinking=thinking)
    if wanted:
        raise ValueError("Unprocessed source trajectories")


def candidates(source, entries, seed):
    for row in training_trajectories(source, entries, seed):
        actions = boolean_actions(row["messages"], row["tools"])
        if actions:
            yield dict(row, actions=actions)


def check_actions(text, tools, expected):
    """Read back boolean argument strings in assistant turns, ignoring prose and field descriptions."""
    from .focus_data import ASSISTANT

    fields = _fields(tools)
    actual = []
    for message in ASSISTANT.finditer(text):
        for call in _CALL.finditer(message[2]):
            for arg in _PARAMETER.finditer(call[2]):
                if fields[call[1]][arg[1]].get("type") == "boolean":
                    actual.append((call[1], arg[1], arg[2].strip()))
    desired = [(name, key, str(value).lower()) for name, key, value in expected]
    if not desired or actual != desired:
        raise ValueError("Boolean training actions changed during rendering")


def render_record(row, tok, template, pad):
    from .focus_data import label_targets

    uid = row["id"]["uid"]
    mode = tuple(NOTES)[int(hashlib.sha256(uid.encode()).hexdigest()[:8], 16) % len(NOTES)]
    tools = describe_flags(row["tools"], mode)
    text = template.render(messages=row["messages"], tools=tools, enable_thinking=row["thinking"],
                           reasoning_effort="medium", add_generation_prompt=False, **tok.specials)
    check_actions(text, tools, row["actions"])
    encoded = tok.backend.encode(text, add_special_tokens=False)
    labels = label_targets(text, np.asarray(encoded.offsets)[:, 0])
    flags = [value for _, _, value in row["actions"]]
    record = dict(row["id"], note=mode, true=flags.count(True), false=flags.count(False))
    return encoded.ids + [pad], np.append(labels, np.uint8(0)), record


def _sha(source):
    with source.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pack_records(records, count, length, pad):
    """Try the stratified order first, then pack longer records first within small windows."""
    from .focus_data import Bins

    for window in (1, 4, 8, 16, 32, 64, 128):
        bucket = Bins(count, length, pad)
        for start in range(0, len(records), window):
            chunk = records[start:start+window]
            for record in sorted(chunk, key=lambda item: -len(item[0])):
                if bucket.full():
                    break
                bucket.push(*record)
            if bucket.full():
                break
        if bucket.used.min() and bucket.used.sum() >= 0.90 * bucket.tokens.size:
            return bucket, window
        if window >= len(records):
            break
    raise ValueError("Insufficient boolean training trajectories")


def build_typed(standard, source, seed, tok, template, pad, counts):
    from .focus_data import LENGTH

    groups = ("tool_plain", "tool_think")
    entries = [(doc["id"], g) for g in groups for doc in standard[g].docs]
    pool = defaultdict(list)
    for row in candidates(source, entries, seed):
        pool[row["group"]].append((row, [value for _, _, value in row["actions"]]))
    buckets, windows = {}, {}
    for name in groups:
        records = [render_record(row, tok, template, pad) for row in stratified(pool[name])]
        buckets[name], windows[name] = pack_records(records, counts[name], LENGTH, pad)
        print("typed", name, windows[name], buckets[name].stats(), flush=True)
    return buckets, dict(source_sha256=_sha(source), candidates={g: len(pool[g]) for g in groups},
                         length_windows=windows)


def audit_typed(source, expected_sha, docs, train, labels, seed, tok, template, pad):
    """Re-render selected source IDs, checking notes, original actions, tokens and target masks."""
    if _sha(source) != expected_sha:
        raise ValueError("Changed typed training source")
    selected = [d for d in docs if d["split"] == "train" and d["group"] in ("tool_plain", "tool_think")]
    by_uid = {d["id"]["uid"]: d for d in selected}
    stats = defaultdict(Counter)
    for row in candidates(source, [(d["id"], d["group"]) for d in selected], seed):
        doc = by_uid.pop(row["id"]["uid"])
        tokens, targets, record = render_record(row, tok, template, pad)
        i, span = doc["row"], slice(doc["start"], doc["end"])
        if (record != doc["id"] or not np.array_equal(train[i, span], tokens)
                or not np.array_equal(labels[i, span], targets)):
            raise ValueError("Changed boolean conversation or target mask")
        stats[record["note"]].update(documents=1, true=record["true"], false=record["false"])
    if by_uid:
        raise ValueError("Missing typed training actions")
    return dict(source_sha256=expected_sha, verified_ids=len(selected), by_note=dict(sorted(stats.items())))
