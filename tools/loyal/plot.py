"""Draw the development curve from compact experiment data, without a plotting dependency."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET


def learning_curve(stages):
    if not stages or any(not rows for rows in stages.values()):
        raise ValueError("Expected ordered, nonempty runs from a single training path")
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 1100 436",
                      role="img", attrib={"font-family": "system-ui, sans-serif"})
    ET.SubElement(root, "title").text = "开发集随蒸馏进度的变化"
    ET.SubElement(root, "rect", width="1100", height="436", fill="#f7f9fc", rx="16")

    def text(x, y, label, size=14, anchor="start", color="#42546b", bold=False):
        attrs = {"font-size": str(size), "font-weight": "600" if bold else "400",
                 "text-anchor": anchor, "fill": color}
        ET.SubElement(root, "text", x=str(x), y=str(y), attrib=attrs).text = label

    total = sum(rows[-1]["tokens"] for rows in stages.values())
    text(32, 40, "开发集上的蒸馏效果", 24, color="#122a44", bold=True)
    text(1067, 40, f"{total:,} 个训练位置", 16, "end")
    for left, key, label, color in ((89, "kl", "KL（教师 ‖ 学生）↓", "#006e76"),
                                    (630, "top1", "首选 token 一致率 ↑", "#4857ad")):
        values = [row[key] for run in stages.values() for row in run]
        gap = max(max(values) - min(values), .01) * .12
        lo, hi = min(values) - gap, max(values) + gap
        text(left, 86, label, 18, color=color, bold=True)
        for i in range(5):
            y = 114 + i*57
            val = hi - (hi-lo)*i/4
            text(left-12, y+5, f"{val:.3f}" if key == "kl" else f"{val:.1%}", 14, "end")
            ET.SubElement(root, "path", d=f"M{left} {y}h430", stroke="#dbe2ed")
            x = left + 430*i/4
            text(x, 367, f"{total*i/4e6:.2f}", 14, "middle")
        base = 0
        for name, rows in stages.items():
            if base:
                x = left + 430*base/total
                ET.SubElement(root, "path", d=f"M{x:.2f} 114v228", stroke="#7c8ea2",
                              attrib={"stroke-dasharray": "4 4"})
            line = []
            for row in rows:
                tokens = base + row["tokens"]
                x, y = left+430*tokens/total, 114+228*(hi-row[key])/(hi-lo)
                line.append(f"{x:.2f},{y:.2f}")
                point = ET.SubElement(root, "circle", cx=f"{x:.2f}", cy=f"{y:.2f}", r="3.5", fill=color)
                value = f"{row[key]:.4f}" if key == "kl" else f"{row[key]:.2%}"
                ET.SubElement(point, "title").text = f"{name} · 第 {row['step']} 步 · {tokens:,} · {value}"
            ET.SubElement(root, "polyline", fill="none", points=" ".join(line), stroke=color,
                          attrib={"stroke-width": "2.4", "stroke-linejoin": "round"})
            base += rows[-1]["tokens"]
    suffix = "，虚线表示新一轮训练开始" if len(stages) > 1 else ""
    text(550, 409, f"累计训练位置（百万）{suffix}", 15, "middle")
    return ET.tostring(root, encoding="unicode")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    args = parser.parse_args()
    runs = json.loads((args.results / "summary.json").read_text())["runs"]
    svg = learning_curve({tag: runs[tag] for tag in args.runs})
    (args.results / "learning.svg").write_text(svg + "\n")


if __name__ == "__main__":
    main()
