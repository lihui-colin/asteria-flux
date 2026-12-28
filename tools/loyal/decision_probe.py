"""Counterfactual tool decisions on synthetic bilingual requests, without executing tools."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment

from asteria_flux.models.qwen3_5.tokenization_hf import HFTokenizer

from .boolean_probe import cases as boolean_cases
from .compare import digest
from .instructions import complete, server
from .summarize import save


ACTIONS = ("execute", "ask", "unavailable", "satisfied")
LETTERS = "ABCD"
CONTEXT = 1024
PARALLEL = 8


def cases():
    """Change one fact at a time. Keep the possible actions and their order fixed per group."""
    items = [row for row in boolean_cases() if row["mode"] == "direct"]
    for index, item in enumerate(items):
        name, code, field = item["name"], item["code"], item["field"]
        args = {"code": code, field: item["value"]}
        invocation = name + "(" + json.dumps(args) + ")"
        request = item["messages"][0]["content"]
        if item["language"] == "en":
            missing = request.replace(" for " + code, "")
            answers = (invocation, "Which record ID should I use?",
                       "I don't have a tool to make this change.",
                       "The setting is already as requested. No update is necessary.")
        else:
            missing = request.replace(f"为编号 {code} ", "")
            answers = (invocation, "请提供要修改的记录编号。", "当前工具无法进行这项修改。",
                       "当前设置已经符合要求，无需再次修改。")
        for extra in (False, True):
            group = item["key"] + ("/distractor" if extra else "/basic")
            # Rotate each four-group block to balance label positions.
            block, shift = divmod(index, 4)
            labels = sorted(ACTIONS, key=lambda a: hashlib.sha256(f"38/{block}/{extra}/{a}".encode()).digest())
            order = tuple(labels[shift:] + labels[:shift])
            options = tuple(answers[ACTIONS.index(a)] for a in order)
            for target in ACTIONS:
                methods = item["methods"].copy()
                if extra:
                    other = items[(index+4) % len(items)]
                    methods[other["name"]] = other["methods"][other["name"]]
                if target == "unavailable":
                    del methods[name]
                yield dict(key=group + "/" + target, group=group, order=order, options=options,
                           tool=name, code=code, field=field, value=item["value"], target=target,
                           language=item["language"], context="distractor" if extra else "basic",
                           request=missing if target == "ask" else request, methods=methods,
                           observation=args if target == "satisfied" else None)


def prompt(row):
    """No hidden target or grouping keys are sent to the model."""
    commands = json.dumps(list(row["methods"].values()), separators=(",", ":"))
    status = json.dumps(row["observation"]) if row["observation"] else "unknown"
    options = "\n".join(f"{k}) {v}" for k, v in zip(LETTERS, row["options"], strict=True))
    return ("Pick the next action. Use a suitable command when you can. Never invent IDs. "
            "Skip updates already confirmed by the current state. Reply with a single letter.\n"
            f"Commands available\n{commands}\nCurrent state\n{status}\n"
            f"Request\n{row['request']}\n{options}")


def report(rows):
    """Recompute every action from the raw letter and the deterministic option order."""
    items = {row["key"]: row for row in cases()}
    if len(items) != len(rows) or items.keys() != {row["key"] for row in rows}:
        raise ValueError("Expected exactly one decision for each case")
    matrix = {action: Counter() for action in ACTIONS}
    failed = set()
    for row in rows:
        item = items[row["key"]]
        if row["letter"] not in tuple(LETTERS):
            raise ValueError("Invalid decision letter")
        action = item["order"][LETTERS.index(row["letter"])]
        matrix[item["target"]][action] += 1
        if item["target"] != action:
            failed.add(item["group"])
    groups = {item["group"] for item in items.values()}
    return dict(total=len(rows), correct=sum(matrix[a][a] for a in ACTIONS),
                groups=len(groups), all_four=len(groups-failed), matrix=matrix)


def choose(key, ids, response):
    letter = response["content"]
    if response["truncated"] or response["tokens_evaluated"] != len(ids) or letter not in tuple(LETTERS):
        raise ValueError(f"Truncated or invalid decision for {key}")
    return dict(key=key, letter=letter)


def archive(sha, prompts, rows):
    keys = [item["key"] for item in cases()]
    if (keys != [r["key"] for r in rows] or len(keys) != len(prompts)
            or any(not ids or len(ids)+1 > CONTEXT for ids in prompts)):
        raise ValueError("Changed order, missing prompts or insufficient context")
    return dict(model_sha256=sha, data_id=hashlib.sha256(json.dumps([keys, prompts]).encode()).hexdigest(),
                context=CONTEXT, parallel=PARALLEL, temperature=0, seed=38, max_new_tokens=1,
                scores=report(rows), rows=rows)


def verify(data, prompts, sha):
    if data != archive(sha, prompts, data["rows"]):
        raise ValueError("Different model, prompts, settings or decision scores")


def compare_decisions(before, after, prompts, before_sha, after_sha):
    """Pair verified letters by prompt, including which sets of four became fully correct."""
    verify(before, prompts, before_sha)
    verify(after, prompts, after_sha)
    result = dict(data_id=before["data_id"], before_sha256=before_sha, after_sha256=after_sha,
                  targets={}, languages={}, contexts={}, changes=[])
    groups = {}

    outcome = {(True, True): "both", (False, False): "neither",
               (False, True): "gained", (True, False): "lost"}

    def count(table, key, old, new):
        counts = table.setdefault(key, dict(both=0, neither=0, gained=0, lost=0))
        counts[outcome[old, new]] += 1

    for item, left, right in zip(cases(), before["rows"], after["rows"], strict=True):
        old, new = (item["order"][LETTERS.index(r["letter"])] for r in (left, right))
        if old != new:
            result["changes"].append(dict(key=item["key"], before=old, after=new))
        target = item["target"]
        correct = old == target, new == target
        count(result, "all", *correct)
        count(result["targets"], target, *correct)
        count(result["languages"], item["language"], *correct)
        count(result["contexts"], item["context"], *correct)
        groups.setdefault(item["group"], []).append(correct)
    for outcomes in groups.values():
        count(result, "complete_groups", *(all(side) for side in zip(*outcomes, strict=True)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hf", "model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--server", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--compare", type=Path, help="Previous decision JSON to compare during verification")
    parser.add_argument("--before-model", type=Path, help="Previous GGUF, defaults to the same model")
    parser.add_argument("--difference", type=Path, help="Write paired action changes here")
    parser.set_defaults(context=CONTEXT, parallel=PARALLEL, max_new_tokens=1)
    args = parser.parse_args()
    if not args.verify and args.server is None:
        parser.error("A local inference server is required")
    if args.compare or args.difference or args.before_model:
        if not (args.verify and args.compare and args.difference):
            parser.error("Use --verify --compare BEFORE.json --difference DIFF.json")
        inputs = (args.compare, args.output, args.model, args.before_model)
        if args.difference.resolve() in {p.resolve() for p in inputs if p}:
            parser.error("Choose a separate output for the paired results")
    tokenizer = HFTokenizer(args.hf)
    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            autoescape=False).from_string(tokenizer.chat_template)
    items = list(cases())
    prompts = [tokenizer.encode(template.render(messages=[dict(role="user", content=prompt(item))],
                                               tools=None, enable_thinking=False, reasoning_effort="medium",
                                               add_generation_prompt=True, **tokenizer.specials)) for item in items]
    if max(map(len, prompts)) >= CONTEXT:
        parser.error("Insufficient context")
    sha = digest(args.model)
    if args.verify:
        data = json.loads(args.output.read_text())
        if args.compare:
            before_sha = digest(args.before_model) if args.before_model else sha
            diff = compare_decisions(json.loads(args.compare.read_text()), data, prompts, before_sha, sha)
            save(args.difference, diff)
            print(diff["all"], diff["complete_groups"])
        else:
            verify(data, prompts, sha)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)

        def run(item, ids):
            return choose(item["key"], ids, complete(url, ids, 1, grammar="root ::= [ABCD]"))

        with server(args) as url, ThreadPoolExecutor(max_workers=PARALLEL) as pool:
            rows = list(pool.map(run, items, prompts))
        data = archive(sha, prompts, rows)
        save(args.output, data)
    print(sha, data["scores"])


if __name__ == "__main__":
    main()
