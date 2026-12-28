"""Small bilingual development probe for typed arguments. No real tools are invoked."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment

from asteria_flux.models.qwen3_5.tokenization_hf import HFTokenizer
from .agent import offered_tools, parse_calls
from .argument_audit import rejected_boolean
from .compare import digest
from .instructions import complete, server
from .summarize import save


def cases():
    for subject, code, field, noun, cn in (
        ("greenhouse", "V7-82", "misting", "greenhouse misting", "温室喷雾"),
        ("audiobook", "M3-24", "autoplay", "audiobook autoplay", "有声书自动播放"),
        ("parcel", "Z1-59", "insure", "parcel insurance", "包裹保险"),
        ("gallery", "P9-67", "captions", "gallery captions", "画廊图注"),
    ):
        name = "configure_" + subject
        query = "read_" + subject
        fields = dict(code=dict(type="string", description="Record identifier"))
        methods = {
            query: dict(name=query, description=f"Read the current setting for {noun}.",
                        parameters=dict(type="object", properties=fields, required=["code"])),
            name: dict(name=name, description=f"Change the setting for {noun}.",
                       parameters=dict(type="object", properties={**fields, field: dict(type="boolean")},
                                       required=["code", field])),
        }
        for value in (False, True):
            en_action, cn_action = ("Enable", "开启") if value else ("Disable", "关闭")
            for lang in ("en", "zh"):
                prompt = (f"{en_action} {noun} for {code}." if lang == "en" else
                          f"请为编号 {code} {cn_action}{cn}。")
                for mode in ("direct", "after_read"):
                    messages = [dict(role="user", content=prompt)]
                    if mode == "after_read":
                        messages.extend([
                            dict(role="assistant", content="", tool_calls=[dict(
                                type="function", function=dict(name=query, arguments=dict(code=code)))]),
                            dict(role="tool", content=json.dumps({"code": code, field: not value})),
                        ])
                    yield dict(key=f"{subject}/{lang}/{mode}/{int(value)}", name=name, code=code, field=field,
                               mode=mode, language=lang, value=value, messages=messages, methods=methods)


def grade(item, text, stop):
    if stop != "eos":
        return stop
    try:
        calls = parse_calls(text.strip(), item["methods"])
    except ValueError:
        return "python_boolean" if rejected_boolean(text, item["methods"]) else "format"
    if len(calls) != 1 or calls[0][0] != item["name"]:
        return "calls"
    return "pass" if calls[0][1] == {"code": item["code"], item["field"]: item["value"]} else "arguments"


def description_cases():
    """Keep user turns and schemas fixed. In paired descriptions change only the literal casing."""
    for style in ("terse", "json", "python"):
        for item in cases():
            methods = deepcopy(item["methods"])
            if style != "terse":
                field = methods[item["name"]]["parameters"]["properties"][item["field"]]
                yes, no = ("true", "false") if style == "json" else ("True", "False")
                field["description"] = f"Set to {yes} to enable this option or {no} to disable it."
            yield dict(item, key=style + "/" + item["key"], methods=methods)


def description_report(rows):
    items = {item["key"]: item for item in description_cases()}
    if len(rows) != len(items) or {row["key"] for row in rows} != items.keys():
        raise ValueError("Expected every development prompt exactly once")
    outcomes, wrong, modes = defaultdict(Counter), defaultdict(Counter), defaultdict(dict)
    for row in rows:
        item = items[row["key"]]
        result = grade(item, row["response"], row["stop"])
        if result != row["outcome"]:
            raise ValueError(f"Different outcome for {row['key']}")
        style, key = row["key"].split("/", 1)
        outcomes[style][result] += 1
        modes[style][key] = result
        if result == "python_boolean":
            wrong[style][rejected_boolean(row["response"], item["methods"])] += 1
    transitions = defaultdict(Counter)
    for key, result in modes["json"].items():
        transitions[result][modes["python"][key]] += 1
    return dict(outcomes=dict(outcomes), json_to_python=dict(transitions), wrong_case_values=dict(wrong))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("hf", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--server", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--descriptions", action="store_true", help="Include paired lowercase and capitalized examples")
    p.add_argument("--verify", action="store_true", help="Reconstruct development prompts and rescore saved responses")
    p.set_defaults(context=2048, parallel=8, max_new_tokens=192)
    args = p.parse_args()
    if not args.verify and not (args.server and args.model):
        p.error("Inference requires --server and --model")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    tokenizer = HFTokenizer(args.hf)
    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            autoescape=False).from_string(tokenizer.chat_template)
    items = list(description_cases() if args.descriptions else cases())
    prompts = [tokenizer.encode(template.render(messages=item["messages"], tools=offered_tools(item["methods"]),
                                               enable_thinking=False, reasoning_effort="medium",
                                               add_generation_prompt=True, **tokenizer.specials)) for item in items]
    if any(len(x)+args.max_new_tokens > args.context for x in prompts):
        p.error("Insufficient context")
    settings = dict(context=args.context, temperature=0, seed=38, max_new_tokens=args.max_new_tokens,
                    parallel=args.parallel, data_id=hashlib.sha256(json.dumps(prompts).encode()).hexdigest())
    if args.verify:
        report = json.loads(args.output.read_text())
        rows = report["rows"]
        if (any(report.get(k) != v for k, v in settings.items())
                or (args.model and digest(args.model) != report["model_sha256"])
                or len(items) != len(rows)
                or any(row["key"] != item["key"] or row["outcome"] != grade(item, row["response"], row["stop"])
                       for item, row in zip(items, rows))
                or Counter(row["outcome"] for row in rows) != report["totals"]
                or report.get("descriptions") != (description_report(rows) if args.descriptions else None)):
            raise ValueError("Development prompts or results do not match")
        print("Verified", report["model_sha256"], len(rows), "responses")
        return

    def run(item, prompt):
        reply = complete(url, prompt, args.max_new_tokens)
        ids = reply["tokens"]
        if ids and ids[-1] in tokenizer.eos_token_ids:
            ids = ids[:-1]
        text = tokenizer.decode(ids, skip_special_tokens=False)
        return dict(key=item["key"], response=text, outcome=grade(item, text, reply["stop_type"]),
                    stop=reply["stop_type"], generated=reply["tokens_predicted"])

    sha = digest(args.model)
    with server(args) as url, ThreadPoolExecutor(max_workers=args.parallel) as pool:
        rows = list(pool.map(run, items, prompts))
    totals = Counter(r["outcome"] for r in rows)
    report = dict(model_sha256=sha, totals=totals, rows=rows, **settings)
    if args.descriptions:
        report["descriptions"] = description_report(rows)
        print(report["descriptions"]["outcomes"])
    save(args.output, report)
    print(sha, totals)


if __name__ == "__main__":
    main()
