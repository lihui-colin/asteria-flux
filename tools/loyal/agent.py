"""Evaluate multi-step decisions in the eight offline BFCL v4 Base simulators."""
import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import sys
import threading
import time
from zipfile import ZipFile

from jinja2.sandbox import ImmutableSandboxedEnvironment

from asteria_flux.models.qwen3_5.tokenization_hf import HFTokenizer
from .fetch import MANIFEST, verify
from .instructions import cached_answers, complete, server
from .tool_calls import _CALL, _PARAMETER, schema


WHEEL = "bfcl_eval-2026.3.23-py3-none-any.whl"
_CALL_LOCK = threading.Lock()
BACKENDS = {
    "GorillaFileSystem": "gorilla_file_system", "MathAPI": "math_api", "MessageAPI": "message_api",
    "TwitterAPI": "posting_api", "TicketAPI": "ticket_api", "TradingBot": "trading_bot",
    "TravelAPI": "travel_booking", "VehicleControlAPI": "vehicle_control",
}


def benchmark(folder):
    """Import only pinned, in-memory classes. Never load an executor from a model response."""
    wheel = (Path(folder) / WHEEL).resolve()
    source = json.loads(MANIFEST.read_text())["agent-inputs/" + WHEEL]
    verify(wheel, source)
    if str(wheel) not in sys.path:
        sys.path.insert(0, str(wheel))
    backends, docs = {}, {}
    with ZipFile(wheel) as z:
        def rows(path):
            return [json.loads(line) for line in z.read("bfcl_eval/data/" + path).splitlines() if line]

        for kind, file in BACKENDS.items():
            module = importlib.import_module("bfcl_eval.eval_checker.multi_turn_eval.func_source_code." + file)
            if not Path(module.__file__).is_relative_to(wheel):
                raise ValueError("Another installation of the BFCL simulator is active")
            backends[kind] = getattr(module, kind)
            docs[kind] = rows("multi_turn_func_doc/" + file + ".json")
        data = "BFCL_v4_multi_turn_base.json"
        items = rows(data)
        answers = {row["id"]: row["ground_truth"] for row in rows("possible_answer/" + data)}
    tasks = []
    for q in items:
        methods = {f["name"]: f for k in q["involved_classes"] for f in docs[k]
                   if f["name"] not in q.get("excluded_function", [])}
        gold = answers[q["id"]]
        if len(gold) != len(q["question"]):
            raise ValueError(f"Missing gold turns in {q['id']}")
        tasks.append((q, methods, gold))
    return backends, tasks


def _typed(text, kind):
    if kind == "string":
        return text
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        raise ValueError("Invalid JSON argument") from None
    expected = {"integer": (int,), "float": (int, float), "number": (int, float), "boolean": (bool,),
                "dict": (dict,), "object": (dict,), "array": (list,)}
    if type(value) not in expected.get(kind, ()):
        raise ValueError(f"Expected {kind} argument")
    json.dumps(value, allow_nan=False)
    return value


def parse_calls(text, methods):
    """Parse the GGUF template's tool XML. Parameter values are plain strings or JSON data."""
    first = text.find("<tool_call>")
    if first < 0:
        if any(k in text for k in ("<tool_call", "<function=", "</tool_call>")):
            raise ValueError("Malformed tool call")
        return []
    calls, rest = [], text[first:].strip()
    while rest:
        match = _CALL.match(rest)
        if not match:
            raise ValueError("Malformed tool call")
        name, body = match.groups()
        if name not in methods:
            raise ValueError("Unknown tool")
        fields = methods[name]["parameters"]["properties"]
        args = {}
        while body.strip():
            param = _PARAMETER.match(body)
            if not param or param[1] in args or param[1] not in fields:
                raise ValueError("Unexpected tool argument")
            key, value = param.groups()
            args[key] = _typed(value.strip(), fields[key]["type"])
            body = body[param.end():]
        calls.append((name, args))
        rest = rest[match.end():].strip()
    return calls


class Simulator:
    """Create new virtual state per episode, with a fixed dispatch table from its tool schemas."""

    def __init__(self, backends, q, methods):
        self.instances, self.dispatch = {}, {}
        for kind in q["involved_classes"]:
            instance = backends[kind]()
            if kind != "MathAPI":
                instance._load_scenario(deepcopy(q["initial_config"].get(kind, {})), long_context=False)
            self.instances[kind] = instance
            for name, method in inspect.getmembers(instance, inspect.ismethod):
                if name in methods and not name.startswith("_"):
                    self.dispatch[name] = method
        if methods.keys() != self.dispatch.keys():
            raise ValueError("Simulator and advertised functions disagree")

    def reference_call(self, line):
        # Only the pinned answer key uses Python call notation. Each argument
        # must be a literal. Never compile or evaluate executable call text.
        call = ast.parse(line, mode="eval").body
        if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name)
                or call.func.id not in self.dispatch or any(p.arg is None for p in call.keywords)):
            raise ValueError("Unexpected reference action")
        args = [ast.literal_eval(v) for v in call.args]
        kwargs = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
        fn = self.dispatch[call.func.id]
        bound = inspect.signature(fn).bind(*args, **kwargs)
        return call.func.id, bound.arguments

    def reference(self, line):
        return self.invoke(*self.reference_call(line))

    def invoke(self, name, args):
        if name not in self.dispatch:
            raise ValueError("Unregistered simulator method")
        if abs(args.get("precision", 0)) > 1000 or abs(args.get("exponent", 0)) > 1000:
            raise ValueError("Excessive requested precision or exponent")
        # The math simulator changes global mpmath precision. Keep calls atomic
        # even when multiple model slots are replying concurrently.
        with _CALL_LOCK:
            value = self.dispatch[name](**args)
        if isinstance(value, dict):
            try:
                return json.dumps(value)
            except TypeError:
                pass
        return str(value)


def gold_roundtrip(env, methods, line):
    """Check that an answer key can be expressed using the published argument types."""
    name, args = env.reference_call(line)
    params = "".join(f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n"
                     for k, v in args.items())
    xml = f"<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>"
    try:
        batch = parse_calls(xml, methods)
    except ValueError as exc:
        return str(exc)
    if batch != [(name, args)]:
        return "Argument changed during XML round trip"
    return None


def turn_failure(actual, goal, history, expected):
    if actual.keys() != goal.keys():
        return "state"
    for name, ref in goal.items():
        for key, value in vars(ref).items():
            if not key.startswith("_") and vars(actual[name]).get(key) != value:
                return "state"
    if Counter(expected) - Counter(history):
        return "response"
    return None


def offered_tools(methods):
    return [{"type": "function", "function": schema(f)} for f in methods.values()]


def episode(backends, task, reply, max_steps):
    q, methods, gold = task
    actual, target = (Simulator(backends, q, methods) for _ in range(2))
    tools = offered_tools(methods)
    trace, messages, history = [], [], []
    calls = generated = 0

    def finish(completed, failure=None):
        return dict(key=q["id"], turns=len(gold), correct=failure is None, failure=failure,
                    completed=completed, calls=calls, generated=generated,
                    prompt_tokens=trace[0]["prompt_tokens"], trace=trace)

    for turn, (question, actions) in enumerate(zip(q["question"], gold, strict=True)):
        messages.extend(question)
        start = calls
        for step in range(max_steps+1):
            current = reply(messages, tools)
            trace.append(dict(turn=turn, step=step, **current))
            generated += current["generated"]
            if current["stop"] in ("context", "limit"):
                return finish(turn, current["stop"])
            text = current["response"].strip()
            try:
                batch = parse_calls(text, methods)
            except ValueError:
                return finish(turn, "format")
            messages.append(dict(role="assistant", content=text))
            if not batch:
                break
            if step == max_steps or len(batch) > 16:
                return finish(turn, "step_limit")
            observations = []
            for name, params in batch:
                try:
                    response = actual.invoke(name, params)
                except (ArithmeticError, AttributeError, IndexError, KeyError, RuntimeError, TypeError, ValueError) as exc:
                    response = "Error during execution: " + str(exc)
                calls += 1
                observations.append(response)
                history.append(response)
                messages.append(dict(role="tool", content=response))
            trace[-1]["observations"] = observations
        if actions and calls == start:
            return finish(turn, "no_call")
        if not actions and calls > start:
            return finish(turn, "unwanted_call")
        expected = [target.reference(line) for line in actions]
        failure = turn_failure(actual.instances, target.instances, history, expected)
        if failure:
            return finish(turn, failure)
    return finish(len(gold))


def token_digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def sampling(recommended, index, step):
    """Tie each draw to the same episode and request even after an interrupted run."""
    if not recommended:
        return dict(seed=38, temperature=0.)
    return dict(seed=38+index*1000+step, temperature=1., top_k=20, top_p=.95, min_p=0.,
                presence_penalty=1.5, repeat_last_n=64)


def verify_trace(backends, task, row, max_steps, inputs=None):
    """Recreate the state using the recorded model outputs, never the logged observations."""
    trace = iter(row["trace"])

    def reply(messages, tools):
        item = next(trace, None)
        if item is None:
            raise ValueError("Incomplete agent replay")
        if inputs is not None and token_digest(inputs(messages, tools)) != item["prompt_sha256"]:
            raise ValueError("Agent replay used different inputs")
        return {k: v for k, v in item.items() if k not in ("turn", "step", "observations")}

    if episode(backends, task, reply, max_steps) != row:
        raise ValueError(f"Agent replay mismatch in {row['key']}")


def audit(backends, tasks, prompts):
    """Verify literal gold replay and check our decision against BFCL's two comparators."""
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import response_checker, state_checker

    lengths, sizes, issues = [], [], []
    turns = 0
    for (q, methods, gold), (_, tokens) in zip(tasks, prompts, strict=True):
        actual, target = (Simulator(backends, q, methods) for _ in range(2))
        lengths.append(len(tokens))
        history = []
        for i, actions in enumerate(gold):
            for j, line in enumerate(actions):
                issue = gold_roundtrip(target, methods, line)
                if issue:
                    issues.append(dict(key=q["id"], turn=i, step=j, tool=target.reference_call(line)[0], issue=issue))
            expected = [target.reference(call) for call in actions]
            sizes.extend(map(len, expected))
            history.extend(actual.reference(call) for call in actions)
            turns += 1
            if (turn_failure(actual.instances, target.instances, history, expected)
                    or not state_checker(actual.instances, target.instances)["valid"]
                    or not response_checker(history, expected, i)["valid"]):
                raise ValueError(f"Failed to replay {q['id']} turn {i}")
    return dict(episodes=len(tasks), turns=turns, actions=len(sizes), first_tokens=lengths,
                xml_roundtrips=len(sizes)-len(issues), schema_issues=issues,
                largest_return=max(sizes), tool_count=len({n for _, m, _ in tasks for n in m}), passed=True)


def read_shards(paths, prompts, expected):
    """Require complete prompt coverage and the same model and decoding protocol."""
    by_key = {}
    for path in paths:
        settings = json.loads(path.with_suffix(".settings.json").read_text())
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        keys = {row["key"] for row in rows}
        subset = [p for p in prompts if p[0] in keys]
        fingerprint = hashlib.sha256(json.dumps(subset).encode()).hexdigest()
        if (len(subset) != len(rows) or len(keys) != len(rows) or not rows
                or by_key.keys() & keys
                or settings != dict(expected, count=len(subset), data_id=fingerprint)):
            raise ValueError(f"Duplicate, mismatched or incomplete agent shard: {path}")
        by_key.update((row["key"], row) for row in rows)
    if len(by_key) != len(prompts):
        raise ValueError("Missing agent episodes")
    return [by_key[key] for key, _ in prompts]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("hf", "data", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--recommended", action="store_true", help="Use the Loyal model card sampling parameters")
    parser.add_argument("--server", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--offset", type=int, default=0,
                        help="Start index for a reproducible evaluation shard")
    parser.add_argument("--merge-shards", type=Path, nargs="+",
                        help="Validate shards and replay every trace offline before publishing")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    tokenizer = HFTokenizer(args.hf)
    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            autoescape=False).from_string(tokenizer.chat_template)
    backends, tasks = benchmark(args.data)
    if args.offset < 0 or args.offset >= len(tasks) or (args.limit is not None and args.limit < 1):
        parser.error("Expected a nonempty range of tasks")
    if args.merge_shards and (args.offset or args.limit is not None or args.output.exists()):
        parser.error("--merge-shards requires a new full-run output")
    tasks = tasks[args.offset:args.offset + args.limit if args.limit is not None else None]

    def inputs(messages, tools):
        text = template.render(messages=messages, tools=tools, enable_thinking=False, reasoning_effort="medium",
                               add_generation_prompt=True, **tokenizer.specials)
        return tokenizer.encode(text)

    prompts = [(q["id"], inputs(q["question"][0], offered_tools(m))) for q, m, _ in tasks]
    if args.audit:
        report = audit(backends, tasks, prompts)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        return
    if not args.model or not (args.server or args.merge_shards):
        parser.error("--model and --server are required for evaluation")
    settings = dict(model=str(args.model), thinking=False, parallel=args.parallel, context=args.context,
                    **sampling(args.recommended, 0, 0), max_new_tokens=args.max_new_tokens, max_steps=args.max_steps,
                    seed_schedule="38+index*1000+request" if args.recommended else "fixed",
                    simulator=json.loads(MANIFEST.read_text())["agent-inputs/" + WHEEL]["sha256"])
    rows = cached_answers(args.output, settings, prompts)
    if args.merge_shards:
        full = json.loads(args.output.with_suffix(".settings.json").read_text())
        rows = read_shards(args.merge_shards, prompts, dict(settings, sha256=full["sha256"]))
    done = {a["key"] for a in rows}
    pending = [(i, task) for i, task in enumerate(tasks, args.offset) if task[0]["id"] not in done]
    lock = threading.Lock()
    begin = time.monotonic()

    def worker(slot):
        def reply(messages, tools):
            nonlocal step
            ids = inputs(messages, tools)
            prompt = dict(prompt_tokens=len(ids), prompt_sha256=token_digest(ids))
            if len(ids) + args.max_new_tokens > args.context:
                return dict(**prompt, response="", stop="context", generated=0)
            draw = sampling(args.recommended, index, step)
            step += 1
            result = complete(url, ids, args.max_new_tokens, slot=slot, sampling=draw)
            if result["truncated"] or result["tokens_evaluated"] != len(ids) or result["id_slot"] != slot:
                raise ValueError("Agent input was truncated or assigned to another slot")
            tokens = result["tokens"]
            if tokens and tokens[-1] in tokenizer.eos_token_ids:
                tokens = tokens[:-1]
            answer = tokenizer.decode(tokens, skip_special_tokens=False)
            return dict(**prompt, response=answer, stop=result["stop_type"], seed=draw["seed"],
                        generated=result["tokens_predicted"])

        for index, task in pending[slot::args.parallel]:
            step = 0
            row = episode(backends, task, reply, args.max_steps)
            with lock:
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
                if len(rows) % 10 == 0 or len(rows) == 1:
                    print(len(rows), "episodes", sum(r["correct"] for r in rows), "passed",
                          round(time.monotonic()-begin, 2), "seconds", flush=True)

    if pending:
        with server(args) as url, args.output.open("a") as out, ThreadPoolExecutor(args.parallel) as pool:
            list(pool.map(worker, range(args.parallel)))
    if len(rows) != len(tasks):
        raise ValueError("Incomplete agent evaluation")
    by_key = {task[0]["id"]: task for task in tasks}
    for row in rows:
        verify_trace(backends, by_key[row["key"]], row, args.max_steps, inputs)
    if args.merge_shards:
        with args.output.open("x") as out:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=out)
    results = dict(episodes=len(rows), replayed=len(rows), passed=sum(r["correct"] for r in rows),
                   turns=sum(r["turns"] for r in rows), prefix_turns=sum(r["completed"] for r in rows),
                   calls=sum(r["calls"] for r in rows), generated=sum(r["generated"] for r in rows),
                   failures=Counter(r["failure"] for r in rows if r["failure"]))
    args.output.with_suffix(".scores.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results)


if __name__ == "__main__":
    main()
