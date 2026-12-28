"""Generate grounded calls and short explanations when a named command is unavailable."""
import hashlib
import re

import numpy as np

from .overlap import normalized
from .routing_data import _literal, exercise


_REQUESTS = (
    "Use only {name} for this.",
    "Please perform this with {name}, without substituting another command.",
    "The only permitted operation for this request is {name}.",
    "I need you to use {name} specifically.",
)
_UNAVAILABLE = (
    "I don't have access to {name}, so I cannot perform this request.",
    "The available tools do not include {name}.",
    "I can't make that call because {name} isn't available.",
    "Could you enable {name}? It isn't among the tools I can use.",
)


def example(row, *, available):
    """Use the same request and number of tools on either side of the availability change."""
    first = exercise(row)
    if not first or first["action"] != "call":
        return None
    user, reply = row["messages"][:2]
    call = reply["tool_calls"][0]["function"]
    name, prompt = call["name"], user["content"].strip()
    if (not re.fullmatch(r"[A-Za-z0-9_.-]+", name)
            or not all(_literal(v, prompt) for v in call["arguments"].values())):
        return None
    uid = row["id"]["uid"]
    others = sorted([t for t in row["tools"] if t["function"]["name"] != name],
                    key=lambda t: hashlib.sha256((uid + t["function"]["name"]).encode()).digest())[:6]
    if not others:
        return None
    seed = hashlib.sha256(("wording/" + uid).encode()).digest()
    prompt += "\n" + _REQUESTS[seed[0] % len(_REQUESTS)].format(name=name)
    if available:
        others[-1] = next(t for t in row["tools"] if t["function"]["name"] == name)
        assistant = dict(role="assistant", content="", tool_calls=reply["tool_calls"])
    else:
        assistant = dict(role="assistant", content=_UNAVAILABLE[seed[1] % len(_UNAVAILABLE)].format(name=name))
    # Swap the distinguished slot into the same position in both catalogs.
    slot = seed[2] % len(others)
    others[slot], others[-1] = others[-1], others[slot]
    return dict(messages=[dict(role="user", content=prompt), assistant], tools=others)


def render(row, tok, template, pad):
    from .agent import parse_calls
    from .focus_data import ASSISTANT, _portion, label_targets

    uid = row["id"]["uid"]
    available = hashlib.sha256(("availability/" + uid).encode()).digest()[0] < 128
    case = example(row, available=available)
    if not case:
        return None
    methods = {t["function"]["name"]: t["function"] for t in case["tools"]}
    catalog = normalized("\n".join(sorted(methods)))
    if _portion(catalog) != "train":
        return None
    text = template.render(**case, enable_thinking=False, reasoning_effort="medium",
                           add_generation_prompt=False, **tok.specials)
    turns = list(ASSISTANT.finditer(text))
    if len(turns) != 1:
        raise ValueError("Expected a single availability reply")
    call = row["messages"][1]["tool_calls"][0]["function"]
    try:
        actions = parse_calls(turns[0][2], methods)
    except ValueError:
        return None
    if actions != ([(call["name"], call["arguments"])] if available else []):
        return None
    encoded = tok.backend.encode(text, add_special_tokens=False)
    labels = label_targets(text, np.asarray(encoded.offsets)[:, 0])
    if bool((labels == 4).any()) != available or (labels == 5).sum() != 1-int(available):
        raise ValueError("Incorrect action or reply targets")
    key = hashlib.sha256(catalog).hexdigest()
    prompt = hashlib.sha256(normalized(case["messages"][0]["content"])).hexdigest()
    record = dict(uid=uid, prompt_sha256=prompt, toolset_sha256=key, partition_sha256=key,
                  users=1, actions=int(available), observations=0, source_group=row["group"],
                  source_prompt_sha256=row["id"]["prompt_sha256"], source_toolset_sha256=row["id"]["toolset_sha256"],
                  action="call" if available else "unavailable")
    return encoded.ids + [pad], np.append(labels, np.uint8(0)), record
