"""Build a standalone comparison of measured outcomes without embedding model responses."""
import argparse
import csv
import json
from pathlib import Path
import re


TASKS = {
    "agent": ("多轮任务", "BFCL v4 Base，贪心解码。整题每轮都达到目标才算通过。失败格中的数字是首个失败轮次。"),
    "agent-sampling": ("多轮采样", "BFCL v4 Base，按 Loyal 模型卡推荐参数采样一次。失败格中的数字是首个失败轮次。"),
    "bfcl": ("单次工具", "BFCL v3 的单函数、函数选择和无关工具子集，按本地 XML 调用和参数规则判分。"),
    "when": ("调用决策", "When2Call 四选一。选择调用工具、索取信息、说明无法完成或直接回答，按 1,295 个同源组配对。"),
    "gsm8k": ("GSM8K", "关闭思考，最多 1,024 项。要求末行格式和数值都正确。"),
    "aime": ("AIME", "2025 和 2026 年数学题，开启低强度思考，最多 16,384 项。取最终方框答案。"),
    "ifeval": ("指令遵循", "IFEval 关闭思考，按整条提示严格计分。原计分器可能接受被截断的回答。"),
    "thinking": ("思考后遵循", "IFEval 开启思考，最多生成 4,096 项。仅用思考结束后的文本严格计分。"),
    "arc": ("ARC", "ARC-Challenge 测试集，全题计分。按原始顺序给出选项，限制生成一个选项字母。"),
    "ceval": ("C-Eval", "52 个科目的验证集，全题计分。限制生成一个选项字母。"),
}
LABELS = {"bf16": "Qwen 浮点", "ptq": "仅校准", "student": "通用蒸馏",
          "uniform": "等权 KL", "agent": "专项恢复", "loyal": "Loyal 原版"}


def collect(root, tags):
    report = {"models": {k: LABELS.get(k, k) for k in tags}, "tasks": {}}
    for task, (label, note) in TASKS.items():
        folder = root / ("ifeval" if task == "thinking" else task)
        values, prompts, turns = {}, None, None
        for tag in tags:
            path = folder / (tag + ("-think-full" if task == "thinking" else "") + ".csv")
            if not path.is_file():
                continue
            errors = json.loads(path.with_suffix(".flags.json").read_text()) if task == "bfcl" else {}
            with path.open() as f:
                records = list(csv.DictReader(f))
            if not records:
                continue
            rows = {r["key"]: r for r in records}
            lengths = {k: int(row["prompt_tokens"]) for k, row in rows.items()}
            if len(rows) != len(records) or (prompts is not None and lengths.keys() != prompts.keys()):
                raise ValueError(f"Mismatched question keys for {task}/{tag}")
            if prompts is not None and lengths != prompts:
                raise ValueError(f"Mismatched prompt lengths for {task}/{tag}")
            prompts = lengths
            if task in ("agent", "agent-sampling"):
                planned = {k: int(row["turns"]) for k, row in rows.items()}
                if min(planned.values()) < 1 or (turns is not None and planned != turns):
                    raise ValueError(f"Mismatched turn counts for {task}/{tag}")
                turns = planned
            results = []
            keys = sorted(rows, key=lambda s: [int(v) if v.isdecimal() else v for v in re.split(r"(\d+)", s)])
            for key in keys:
                row = rows[key]
                if row["pass"] not in ("0", "1"):
                    raise ValueError("Invalid outcome")
                entry = {"pass": int(row["pass"])}
                if "completed" in row:
                    entry.update(completed=int(row["completed"]), calls=int(row["calls"]), turns=int(row["turns"]))
                    done, total = entry["completed"], entry["turns"]
                    if not 0 <= done <= total or (done == total) != bool(entry["pass"]):
                        raise ValueError(f"Invalid completion for {task}/{tag}/{key}")
                if not entry["pass"]:
                    error = row.get("failure") or errors.get(key)
                    if not error and row.get("stop") == "limit":
                        error = "limit"
                    if error:
                        entry["failure"] = error
                results.append(entry)
            values[tag] = results
        if len(values) >= 2:
            report["tasks"][task] = dict(label=label, note=note, keys=keys, values=values)
            if turns:
                report["tasks"][task]["max_turns"] = max(turns.values())
    if not report["tasks"]:
        raise ValueError("No paired evaluation results found")
    return report


def filter_when(root, table):
    """Use exactly the same excluded keys for every visible checkpoint."""
    exclusions = [set(json.loads((root / "when" / f"{name}.scores.json").read_text())["excluded"])
                  for name in table["values"]]
    if (any(keys != exclusions[0] for keys in exclusions)
            or not exclusions[0].issubset({"when/" + k for k in table["keys"]})):
        raise ValueError("Incorrect When2Call exclusion list")
    keep = [i for i, key in enumerate(table["keys"]) if "when/" + key not in exclusions[0]]
    table["keys"] = [table["keys"][i] for i in keep]
    for name, values in table["values"].items():
        table["values"][name] = [values[i] for i in keep]
    table["note"] = f"按问题族配对统计，已剔除固定排重集合中的 {len(exclusions[0])} 项。"


def paired_board(root, summary):
    """Check the exact paired population before displaying any per-question data."""
    tag = summary["candidate"]
    pairs = summary["paired"][f"{tag}_minus_loyal"]
    report = collect(root, ["loyal", tag])
    report.update(candidate=tag, model_sha256=summary["model_sha256"])
    report["models"][tag] = "三值候选"
    if pairs.keys() != report["tasks"].keys():
        raise ValueError("Different tasks in paired summary and board")
    for task, table in report["tasks"].items():
        stats = pairs[task]
        if task == "when":
            filter_when(root, table)
            stats = stats["filtered"]
        for model, field in (("loyal", "reference_passed"), (tag, "candidate_passed")):
            values = table["values"][model]
            if len(values) != stats["n"] or sum(row["pass"] for row in values) != stats[field]:
                raise ValueError(f"Wrong score in board for {task}/{model}")
        table["comparison"] = stats
    return report


def render(data):
    template = Path(__file__).with_name("board.html").read_text()
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c")
    return template.replace("__RESULTS__", payload)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tags", nargs="+", default=list(LABELS))
    p.add_argument("--paired", action="store_true", help="Use summary.json and the same filtered When2Call items")
    args = p.parse_args()
    data = (paired_board(args.results, json.loads((args.results / "summary.json").read_text()))
            if args.paired else collect(args.results, args.tags))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(data))
    print({k: len(v["keys"]) for k, v in data["tasks"].items()})


if __name__ == "__main__":
    main()
