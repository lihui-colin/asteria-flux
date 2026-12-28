"""Create and verify a single-candidate reproduction package with no model weights."""
import argparse
import gzip
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory


SOURCE_SUFFIXES = {".py", ".sh", ".cpp", ".html", ".json", ".md", ".toml"}
RESULT_SUFFIXES = {".csv", ".json", ".jsonl", ".html", ".log", ".npz", ".sha256", ".svg"}
EXPERIMENT = Path("experiments/loyal_6gb")
ARCHIVE = EXPERIMENT / "results"
RUNTIME = Path("data/models/LoyalAI/loyal-6gb/runtime")


def _collect(folder, allowed):
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder)
        if any(part.startswith(".") or part == "__pycache__" for part in relative.parts):
            continue
        if path.is_symlink():
            raise ValueError(f"Unexpected link in package inputs: {path}")
        if path.is_file() and (path.suffix in allowed or path.name in {"LICENSE", "NOTICE"}):
            yield relative, path


def source_files(root):
    return {(Path(name) / relative).as_posix(): file
            for name in ("tools", "asteria_flux", "configs", "tests", "examples")
            for relative, file in _collect(root / name, SOURCE_SUFFIXES)}


def check_profile(root, profile, results):
    """Plan from a clean environment and match the candidate across all three records."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(root), BASE="float-input", OUT="out")
    plan = subprocess.check_output(["bash", "tools/loyal/from_bf16.sh", "plan", profile],
                                   cwd=root, env=env, text=True)
    lines = [shlex.split(line) for line in plan.splitlines() if "tools.loyal.reproduce align " in line]
    if len(lines) != 1 or "CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2,3" not in plan:
        raise ValueError("Unexpected training profile or device selection")
    tag = lines[0][lines[0].index("--candidate") + 1]
    records = [json.loads((results / name).read_text()) for name in ("alignment.json", "summary.json", "lineage.json")]
    if any(row["candidate"] != tag for row in records):
        raise ValueError("Training profile does not match candidate")
    hashes = {row["model_sha256"] for row in records}
    if len(hashes) != 1 or not re.fullmatch("[0-9a-f]{64}", hashes.pop()):
        raise ValueError("Different or invalid model hash")
    return tag


def reference_files():
    """Only the runtime patch, pinned input descriptions, overlap masks and published evaluations."""
    yield Path("pyproject.toml")
    for name in ("llama-cpp-base-commit.txt", "llama-cpp-explicit-post.patch"):
        yield RUNTIME / name
    for name in ("sources.json", "base.sha256", "environment.json"):
        yield EXPERIMENT / name
    for split in ("data", "extended", "continuation", "focus"):
        yield ARCHIVE / split / "overlap-when.json"
        if split != "focus":
            yield ARCHIVE / split / "blocks.json"
    yield ARCHIVE / "agent-audit.json"
    for tag in ("loyal", "bf16"):
        for name in ("tokens.json", "valid-full-ppl.log", "test-full-ppl.log"):
            yield ARCHIVE / f"{tag}-{name}"
        tasks = ("agent", "bfcl", "when")
        if tag == "loyal":
            tasks += ("ifeval", "gsm8k")
        for task in tasks:
            for suffix in ("csv", "scores.json", "settings.json"):
                yield ARCHIVE / task / f"{tag}.{suffix}"
        yield ARCHIVE / "bfcl" / f"{tag}.flags.json"


def write_bundle(output, files, generated):
    """Write fixed metadata, in sorted order, independent of the caller's path, mode and time."""
    if files.keys() & generated.keys():
        raise ValueError("Duplicate archive path")
    names = sorted(files.keys() | generated.keys())
    allowed = SOURCE_SUFFIXES | RESULT_SUFFIXES | {".patch", ".txt"}
    for name in names:
        path = PurePosixPath(name)
        if (path.is_absolute() or ".." in path.parts or name != path.as_posix() or "\\" in name
                or (path.suffix not in allowed and path.name not in {"NOTICE", "LICENSE"})
                or (name in files and (files[name].is_symlink() or not files[name].is_file()))):
            raise ValueError(f"Unsafe or missing archive entry: {name}")
    with output.open("xb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as archive:
            for name in names:
                data = generated[name] if name in generated else files[name].read_bytes()
                info = tarfile.TarInfo(name)
                info.size = len(data)
                info.mode = 0o755 if name.endswith(".sh") else 0o644
                archive.addfile(info, BytesIO(data))


def verify(root, results, profile):
    """Independently score the saved rows, including recovery, holdout and the original two-sided gate."""
    tag = check_profile(root, profile, results)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE="1")

    def run(module, *args, **kwargs):
        return subprocess.run([sys.executable, "-m", "tools.loyal." + module, *args], cwd=root, env=env, **kwargs)

    run("paired_eval", "--verify-results", results, check=True)
    run("tool_recovery", "--verify-results", results, check=True)
    run("heldout", "--verify", "--results", results, check=True)
    expected = json.loads((results / "alignment.json").read_text())
    with TemporaryDirectory() as folder:
        output = Path(folder) / "alignment.json"
        proc = run("reproduce", "align", "--summary", results / "summary.json", "--candidate", tag,
                   "--reference", "loyal", "--output", output, stdout=subprocess.DEVNULL)
        actual = json.loads(output.read_text())
    for record in (expected, actual):
        record.pop("summary")
    if actual != expected or proc.returncode != int(not actual["passed"]):
        raise ValueError("The archived alignment decision does not match the rescored tasks")
    print(tag, "verified, alignment passed =", actual["passed"], actual["model_sha256"])


def instructions(profile, tag, folder):
    return f"""# Qwen3.8-27B 三值模型复跑

本包对应 `{tag}`，包含源代码、运行时补丁、数据来源和已保存的逐题评测。
在解压目录使用 Python 3.12，安装依赖后可用 CPU 复核。安装依赖可能需要联网。

```bash
python -m pip install -e '.[dev,loyal]'
python -m tools.loyal.bundle --profile {profile} --results {folder} --verify
```

复核重新计算逐题分数、工具恢复、留出指标和五项绝对差不超过 5 个百分点的判定。
命令成功表示复算一致。实际是否通过由输出的 `alignment passed` 和
[{tag} 的逐题报告]({folder}/board.html) 给出。

从浮点权重重新训练需要准备 Qwen3.8-27B、两张物理 GPU 2 和 3、CUDA 编译环境、
Git、CMake 和数据下载网络。原始权重和导出的 GGUF 均单独存放。
以下命令中的 BASE 指向本地浮点模型，OUT 指向新工作目录。

```bash
export BASE=/path/to/Qwen3.8-27B OUT="$PWD/output/new-run"
bash tools/loyal/from_bf16.sh plan {profile}
bash tools/loyal/from_bf16.sh train {profile}
```

新训练按实际输出重新计分。新结果位于 `$OUT/{tag}-results`。
若不在规定区间内，训练入口会保留结果并返回非零退出码。
""".encode()


def build(root, results, profile, output):
    if output.exists():
        raise FileExistsError(output)
    tag = check_profile(root, profile, results)
    folder = ARCHIVE / "independent" / tag
    files = source_files(root)
    files.update({path.as_posix(): root / path for path in reference_files()})
    files.update({(folder / rel).as_posix(): file for rel, file in _collect(results, RESULT_SUFFIXES)})
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        archive_path, clean = Path(tmp) / "bundle.tar.gz", Path(tmp) / "unpacked"
        write_bundle(archive_path, files, {"README.md": instructions(profile, tag, folder)})
        with tarfile.open(archive_path, "r:gz") as archive:
            archive.extractall(clean, filter="data")
        verify(clean, clean / folder, profile)
        with archive_path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        os.link(archive_path, output)
    print(f"{sha}  {output.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Completed independent-full results directory")
    parser.add_argument("--profile", required=True, help="Profile accepted by from_bf16.sh")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true", help="Check an unpacked report without GPU inference")
    mode.add_argument("--output", type=Path, help="Create a new tar.gz and verify it in a fresh directory")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if args.verify:
        verify(root, args.results.resolve(), args.profile)
    else:
        build(root, args.results.resolve(), args.profile, args.output.resolve())


if __name__ == "__main__":
    main()
