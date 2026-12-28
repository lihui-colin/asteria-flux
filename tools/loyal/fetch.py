"""Fetch pinned research data and the Google IFEval scorer. Verify every download."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile


MANIFEST = Path(__file__).resolve().parents[2] / "experiments/loyal_6gb/sources.json"


def verify(path, entry):
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if path.stat().st_size != entry["bytes"] or actual != entry["sha256"]:
        raise ValueError(f"Unexpected size or SHA-256 at {path}")


def main():
    manifest = json.loads(MANIFEST.read_text())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--groups", nargs="+", default=["data"],
                   choices=sorted({entry["group"] for entry in manifest.values()}))
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    for name, entry in manifest.items():
        if entry["group"] not in args.groups:
            continue
        dest = args.root / name
        if dest.exists() or args.check_only:
            verify(dest, entry)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=dest.parent) as folder:
                tmp = Path(folder) / "download"
                subprocess.run(["curl", "-fsSL", "--retry", "4", "--retry-all-errors",
                                "--connect-timeout", "30", "--proto", "=https",
                                entry["url"], "-o", str(tmp)], check=True)
                verify(tmp, entry)
                os.link(tmp, dest)
        if dest.name == "punkt_tab.zip" and not args.check_only:
            with ZipFile(dest) as package:
                package.extractall(dest.parent / "tokenizers")
        print(f"verified {name}", flush=True)


if __name__ == "__main__":
    main()
