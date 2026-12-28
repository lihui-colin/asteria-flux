"""Check the local deployment script with text, thinking and structured tool requests."""
import argparse
import json
import os
from pathlib import Path
import urllib.request

from .compare import digest
from .instructions import SAMPLES, local_server, loopback_port


def prompt(text, thinking=False):
    return dict(model="asteria-6gb", messages=[dict(role="user", content=text)],
                max_tokens=512, temperature=0., presence_penalty=0., seed=38,
                chat_template_kwargs=dict(enable_thinking=thinking))


def cases():
    tool = prompt("What is the current weather in Lisbon?")
    params = dict(type="object", properties={"city": {"type": "string"}}, required=["city"])
    tool["tools"] = [dict(type="function", function=dict(
        name="get_weather", description="Get the current weather for a city", parameters=params))]
    return [prompt(SAMPLES[0]), prompt(SAMPLES[3], True), tool]


def score_cases(records):
    """Report the three fixed API examples separately from benchmark scores."""
    capital, arithmetic, weather = records

    def exact_text(record, expected):
        reply = record["answer"]
        return (record["finish_reason"] == "stop" and not reply.get("tool_calls")
                and (reply.get("content") or "").strip() in expected)

    calls = weather["answer"].get("tool_calls") or []
    correct_tool = False
    if weather["finish_reason"] == "tool_calls" and len(calls) == 1:
        function = calls[0].get("function", {})
        try:
            correct_tool = (calls[0].get("type") == "function" and function.get("name") == "get_weather"
                            and json.loads(function["arguments"]) == {"city": "Lisbon"})
        except (KeyError, TypeError, ValueError, RecursionError):
            correct_tool = False
    return dict(capital=exact_text(capital, {"巴黎", "Paris"}),
                arithmetic=exact_text(arithmetic, {str(24 - 3 * 4 + 7)}), weather=correct_tool)


def warehouse_demo(chat):
    """Two mock observations in a single chat turn, then an arithmetic follow-up."""
    def tool(name, description, **types):
        fields = {k: dict(type=v) for k, v in types.items()}
        params = dict(type="object", properties=fields, required=list(fields))
        return dict(type="function", function=dict(name=name, description=description, parameters=params))

    request = prompt("先查货号 QX-71 的库存，再用查到的仓库编号为订单 N-208 预留其中的 6 件。"
                     "分别调用一次查询和预留工具，最后只回复预留凭证号。")
    request["tools"] = [
        tool("lookup_stock", "根据货号查询仓库编号和可用件数。", sku="string"),
        tool("reserve_stock", "按货号、仓库编号、件数和订单号预留，返回凭证号与剩余件数。",
             sku="string", warehouse="string", units="integer", order="string")]
    messages = request.pop("messages")
    stages = [
        ("lookup", "lookup_stock", dict(sku="QX-71"), dict(warehouse="NK-304", available=23)),
        ("reserve", "reserve_stock", dict(sku="QX-71", warehouse="NK-304", units=6, order="N-208"),
         dict(receipt="RS-80319", remaining=17)),
        ("receipt", None, "RS-80319", None),
        ("ratio", None, "26%", None)]
    reasons = []
    for i, (stage, name, expected, observation) in enumerate(stages):
        if stage == "ratio":
            messages.append(dict(role="user", content="不要再调用工具。刚才预留的件数占预留前可用件数的百分之几？"
                                 "四舍五入到整数，只输出整数紧跟半角百分号。"))
        result = chat(dict(request, messages=list(messages)))
        answer = result["answer"]
        messages.append(answer)
        reasons.append(result["finish_reason"])
        calls = answer.get("tool_calls") or []
        if name is None:
            if calls or reasons[-1] != "stop" or (answer.get("content") or "").strip() != expected:
                break
            continue
        if len(calls) != 1 or reasons[-1] != "tool_calls":
            break
        call = calls[0]
        function = call.get("function", {})
        if call.get("type") != "function" or not call.get("id") or function.get("name") != name:
            break
        try:
            args = json.loads(function["arguments"])
        except (KeyError, TypeError, ValueError, RecursionError):
            break
        if json.dumps(args, sort_keys=True) != json.dumps(expected, sort_keys=True):
            break
        # Only return fixed local data. No command, network request or inventory operation.
        messages.append(dict(role="tool", tool_call_id=call["id"], name=name, content=json.dumps(observation)))
    else:
        stage, i = None, len(stages)
    return dict(passed=stage is None, completed=i, failure=stage, messages=messages,
                finish_reasons=reasons, settings=request)


def response_record(request, response):
    item = response["choices"][0]
    msg = item["message"]
    if msg.get("role") != "assistant":
        raise ValueError("Unexpected response role")
    answer = {k: msg[k] for k in ("role", "content", "tool_calls") if k in msg}
    return dict(request=request, answer=answer, finish_reason=item["finish_reason"],
                usage=response["usage"], timings=response.get("timings"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    port = loopback_port()
    env = dict(os.environ, MODEL=str(args.model), PORT=str(port))
    cmd = ["bash", str(Path(__file__).with_name("serve.sh")), "--no-webui"]
    report = dict(model_sha256=digest(args.model), cases=[])
    with local_server(cmd, args.output.with_suffix(".server.log"), port, env) as url:
        def chat(case):
            req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(case).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as response:
                return response_record(case, json.load(response))

        for case in cases():
            result = chat(case)
            print(result["finish_reason"], result["answer"], flush=True)
            report["cases"].append(result)
        report["checks"] = score_cases(report["cases"])
        print("checks", report["checks"], flush=True)
        demo = report["warehouse"] = warehouse_demo(chat)
        print("warehouse", demo["completed"], demo["failure"], flush=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
