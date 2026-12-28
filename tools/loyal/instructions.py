"""Score deterministic continuations of the same HF token IDs on a local llama.cpp build."""
import argparse
import concurrent.futures
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import random
import socket
import subprocess
import time
import urllib.error
import urllib.request

from asteria_flux.models.qwen3_5.tokenization_hf import HFTokenizer


SAMPLES = (
    "请只用一个词回答，法国的首都是哪里？",
    "写一个 Python 函数，返回列表中第二大的不同整数。只输出代码。",
    "请只输出 JSON，包含两个键。city 的值为上海，count 的值为数字 3。",
    "小明有24颗糖，送给3个同学每人4颗，又买了7颗。最后有几颗？只回答数字。",
    "Translate into English in one sentence. 我们明天早上八点在火车站见。",
    "Explain in two short sentences how a ternary neural network stores its weights.",
    "Return just the capital of Japan, in lowercase English.",
    "What is 17 times 19? Output only the number.",
)


def loopback_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def request_timeout(max_new_tokens):
    # Shared devices can dip below one token/s on a 1,024-token benchmark.
    # Keep the existing allowance for much longer reasoning runs.
    shared = 2 * min(max_new_tokens, 1024)
    return max(1200, 120 + shared, 120 + (max_new_tokens + 1) // 2)


def completed_requests(generate, tasks, workers):
    """Keep completed answers when a request times out. Retry only missing responses once."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for attempt in range(2):
            jobs = {pool.submit(generate, task): task for task in tasks}
            missing = []
            for job in concurrent.futures.as_completed(jobs):
                try:
                    result = job.result()
                except Exception as exc:
                    if not isinstance(getattr(exc, "reason", exc), TimeoutError):
                        pool.shutdown(wait=False, cancel_futures=True)
                        raise
                    missing.append(jobs[job])
                    print(f"Timeout on generation attempt {attempt+1}, keeping other responses", flush=True)
                else:
                    yield result
            if not missing:
                return
            tasks = missing
        raise TimeoutError(f"{len(missing)} unanswered requests after retry. Resume with the same output.")


def server(args):
    port = loopback_port()
    timeout = max(3600, request_timeout(getattr(args, "max_new_tokens", 1)))
    cmd = [str(args.server), "-m", str(args.model), "--host", "127.0.0.1", "--port", str(port),
           "-ngl", "99", "-fa", "on", "-np", str(args.parallel), "-c", str(args.parallel * args.context),
           "-b", "4096", "-ub", "1024", "--no-context-shift", "--no-webui", "-t", "8", "--timeout", str(timeout)]
    return local_server(cmd, args.output.with_suffix(".server.log"), port)


@contextmanager
def local_server(cmd, log_path, port, env=None):
    url = f"http://127.0.0.1:{port}"
    with log_path.open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=log, env=env)
        try:
            for _ in range(600):
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited with status {proc.returncode}, see {log.name}")
                try:
                    with urllib.request.urlopen(url + "/health", timeout=5) as resp:
                        if resp.status == 200:
                            break
                except OSError:
                    time.sleep(.5)
            else:
                raise TimeoutError("Server startup timed out")
            yield url
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def score(questions, answers):
    import langdetect
    from instruction_following_eval import evaluation_lib as lib

    random.seed(38)
    langdetect.DetectorFactory.seed = 38
    examples = lib.read_prompt_list(str(questions))
    by_id = {a["key"]: a for a in answers if isinstance(a["key"], int)}
    by_prompt = {x.prompt: by_id[x.key]["response"] for x in examples if x.key in by_id}
    scores = {}
    for mode, check in (("strict", lib.test_instruction_following_strict),
                        ("loose", lib.test_instruction_following_loose)):
        results = [check(x, by_prompt) for x in examples if x.key in by_id]
        if not results:
            continue
        flags = [f for row in results for f in row.follow_instruction_list]
        scores[mode] = {"prompts": len(results), "passed": sum(r.follow_all_instructions for r in results),
                        "instructions": len(flags), "followed": sum(flags)}
        for row in results:
            by_id[next(x.key for x in examples if x.prompt == row.prompt)][mode] = row.follow_instruction_list
    return scores


def complete(url, ids, max_new_tokens, *, grammar=None, slot=None, sampling=None):
    payload = {"prompt": ids, "temperature": 0, "n_predict": max_new_tokens,
               "seed": 38, "cache_prompt": False, "return_tokens": True}
    if grammar is not None:
        payload["grammar"] = grammar
    if slot is not None:
        payload.update(id_slot=slot, cache_prompt=True)
    if sampling:
        payload.update(sampling)
    req = urllib.request.Request(url + "/completion", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=request_timeout(max_new_tokens)) as response:
            result = json.load(response)
        for key, value in (sampling or {}).items():
            actual = result.get("generation_settings", {}).get(key)
            if actual is None or not math.isclose(actual, value, rel_tol=1e-6, abs_tol=1e-7):
                raise ValueError(f"Server used {key}={actual}, expected {value}")
        return result
    except urllib.error.HTTPError as error:
        raise RuntimeError(error.read().decode()) from error


def answer_text(result, tokenizer, *, thinking):
    if not thinking:
        return result["content"]
    tokens = result["tokens"]
    if tokens and tokens[-1] in tokenizer.eos_token_ids:
        tokens = tokens[:-1]
    text = tokenizer.decode(tokens, skip_special_tokens=False)
    return text.partition("</think>")[2].strip()


def cached_answers(output, settings, prompts):
    with Path(settings["model"]).open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    settings = dict(settings, sha256=sha, count=len(prompts),
                    data_id=hashlib.sha256(json.dumps(prompts).encode()).hexdigest())
    meta = output.with_suffix(".settings.json")
    if (meta.exists() and json.loads(meta.read_text()) != settings) or (output.exists() and not meta.exists()):
        raise ValueError("Experiment settings changed, specify a new output")
    if not meta.exists():
        meta.write_text(json.dumps(settings, indent=2) + "\n")
    answers = [json.loads(s) for s in output.read_text().splitlines()] if output.exists() else []
    done = {a["key"] for a in answers}
    expected = {key for key, _ in prompts}
    if len(done) != len(answers) or len(expected) != len(prompts) or done - expected:
        raise ValueError("Duplicate or unknown example keys")
    return answers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--hf", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--thinking", action="store_true")
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    tokenizer = HFTokenizer(args.hf)
    questions = [json.loads(s) for s in args.questions.read_text().splitlines()][:args.limit]
    items = [(f"sample_{i}", prompt) for i, prompt in enumerate(SAMPLES)]
    items.extend((q["key"], q["prompt"]) for q in questions)
    settings = {"model": str(args.model), "bytes": args.model.stat().st_size,
                "max_new_tokens": args.max_new_tokens, "thinking": args.thinking, "temperature": 0,
                "parallel": args.parallel, "context": args.context, "seed": 38}
    tasks = []
    for key, prompt in items:
        text = tokenizer.render_chat(prompt, enable_thinking=args.thinking)
        tokens = tokenizer.encode(text)
        if len(tokens) + args.max_new_tokens > args.context:
            raise ValueError(f"Insufficient context for {key}: {len(tokens)} prompt tokens")
        tasks.append((key, tokens))
    answers = cached_answers(args.output, settings, tasks)
    done = {a["key"] for a in answers}
    tasks = [(key, ids) for key, ids in tasks if key not in done]
    begin = time.monotonic()

    def generate(task):
        key, ids = task
        result = complete(url, ids, args.max_new_tokens)
        answer = answer_text(result, tokenizer, thinking=args.thinking)
        return {"key": key, "response": answer, "prompt_tokens": len(ids),
                "generated": result["tokens_predicted"], "stop": result["stop_type"]}

    if tasks:
        with server(args) as url, args.output.open("a") as out:
            for result in completed_requests(generate, tasks, args.parallel):
                answers.append(result)
                print(json.dumps(result, ensure_ascii=False), file=out, flush=True)
                if len(answers) <= 8 or len(answers) % 20 == 0:
                    print(len(answers), round(time.monotonic()-begin, 2), result["key"],
                          result["response"][:70] if isinstance(result["key"], str) else "", flush=True)
    metrics = score(args.questions, answers)
    measured = [x for x in answers if isinstance(x["key"], int)]
    metrics.update(truncated=sum(x["stop"] == "limit" for x in measured),
                   generated=sum(x["generated"] for x in measured))
    args.output.with_suffix(".scores.json").write_text(json.dumps(metrics, indent=2) + "\n")
    args.output.with_suffix(".flags.json").write_text(json.dumps({
        a["key"]: [a["strict"], a["loose"]] for a in measured}) + "\n")
    print(metrics)


if __name__ == "__main__":
    main()
