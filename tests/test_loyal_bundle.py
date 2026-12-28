"""Portability checks for the single-model experiment archive."""
import tarfile
import json
from pathlib import Path

import pytest


def test_replay_archive_payload_is_deterministic_and_does_not_copy_other_models(tmp_path):
    from tools.loyal.bundle import source_files, write_bundle

    source = tmp_path / "project"
    script = source / "tools/loyal/from_bf16.sh"
    script.parent.mkdir(parents=True)
    script.write_text("echo test\n")
    for path in ("tools/__pycache__/skip.pyc", "tools/secret.env", "tools/test.gguf",
                 "data/models/LoyalAI/loyal-6gb/model.gguf", "output/extra.safetensors"):
        item = source / path
        item.parent.mkdir(parents=True, exist_ok=True)
        item.write_text("excluded")
    files = source_files(source)
    assert set(files) == {"tools/loyal/from_bf16.sh"}
    left, right = tmp_path / "a.tar.gz", tmp_path / "b.tar.gz"
    payload = {"README.md": b"replay instructions"}
    write_bundle(left, files, payload)
    script.chmod(0o755)
    write_bundle(right, files, payload)
    assert left.read_bytes() == right.read_bytes()
    with tarfile.open(left) as archive:
        assert archive.getnames() == ["README.md", "tools/loyal/from_bf16.sh"]
        assert archive.extractfile("README.md").read() == payload["README.md"]
        assert archive.extractfile("tools/loyal/from_bf16.sh").read() == b"echo test\n"
    with pytest.raises(FileExistsError):
        write_bundle(left, files, payload)
    for bad in ("../file.py", "/etc/x.py", "a/../b.py", "a.safetensors", "foo.gguf"):
        with pytest.raises(ValueError):
            write_bundle(tmp_path / "unsafe.tar.gz", {bad: script}, {})
    link = source / "tools/escape.py"
    link.symlink_to(tmp_path / "a.tar.gz")
    with pytest.raises(ValueError, match="link"):
        source_files(source)


def test_replay_package_binds_one_hash_to_training_plan_and_scores(tmp_path):
    from tools.loyal.bundle import check_profile

    root = Path(__file__).resolve().parents[1]
    record = dict(candidate="h1024-balanced-expanded-q128-ptq10", model_sha256="a" * 64)
    for filename in ("alignment.json", "summary.json", "lineage.json"):
        (tmp_path / filename).write_text(json.dumps(record))
    assert check_profile(root, "q128-ptq10", tmp_path) == record["candidate"]
    with pytest.raises(ValueError, match="profile"):
        check_profile(root, "q128", tmp_path)
    (tmp_path / "lineage.json").write_text(json.dumps(dict(record, model_sha256="b" * 64)))
    with pytest.raises(ValueError, match="hash"):
        check_profile(root, "q128-ptq10", tmp_path)
