"""Check all WikiText token IDs through the actual llama.cpp vocabulary loader."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from tokenizers import Tokenizer


def verify_tokens(expected, native, cached, context=2048):
    hf, ids = (np.asarray(x, dtype=np.int32) for x in (expected, native))
    if not np.array_equal(hf, ids):
        n = min(len(hf), len(ids))
        different = np.flatnonzero(hf[:n] != ids[:n])
        first = int(different[0]) if len(different) else n
        raise ValueError(f"GGUF tokenizer differs from HF at position {first}")
    if not np.array_equal(cached.ravel(), ids[:cached.size]):
        raise ValueError("Wrong cached teacher token sequence")
    count, tail = divmod(len(ids), context)
    return dict(tokens=len(ids), tokens_sha256=hashlib.sha256(ids).hexdigest(), cached_tokens=cached.size,
                complete_windows=count, context=context, remainder=tail,
                complete_tokens_sha256=hashlib.sha256(ids[:count*context]).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("hf", "data", "model", "tokenize", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    args = p.parse_args()
    tokenizer = Tokenizer.from_file(str(args.hf / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    report = dict(model=str(args.model))
    for split, cached in (("valid", "dev"), ("test", "test")):
        raw = (args.data / f"wiki_{split}.txt").read_bytes()
        # The -f common argument parser strips exactly one terminal newline.
        # Neither pinned WikiText input contains backslash escapes.
        text = raw.removesuffix(b"\n")
        if b"\\" in text:
            raise ValueError("Check common argument escape handling for this corpus")
        native = subprocess.check_output([str(args.tokenize), "-m", str(args.model), "--stdin",
                                          "--ids", "--no-escape"], input=text)
        expected = tokenizer.encode(text.decode("utf-8"), add_special_tokens=False).ids
        with np.load(args.data / f"{cached}.npz") as f:
            stats = verify_tokens(expected, json.loads(native), f["wiki"])
        report[split] = dict(file_sha256=hashlib.sha256(raw).hexdigest(), **stats)
        print(split, stats, flush=True)
    with args.model.open("rb") as f:
        report["model_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
