import hashlib
import json
import sys

import numpy as np
import pytest

from tools.loyal.batch_schedule import general_only_prefix, training_starts
from tools.loyal.joint_practice import (
    Practice, decision_targets, mask_long_examples, mask_tool_responses, practice_batches,
)


@pytest.mark.parametrize("typed", [False, True])
def test_focused_curriculum_is_independent_of_joint_plan(tmp_path, monkeypatch, typed):
    """The standalone focused CLI must still validate its own corpus before loading a model."""
    from tools.loyal import distill

    rows = np.arange(16, dtype=np.int32).reshape(4, 4)
    np.save(tmp_path / "train.npy", rows)
    audit = tmp_path / "overlap.json"
    audit.write_text(json.dumps({
        "train_tokens_sha256": hashlib.sha256(rows).hexdigest(),
        "complete_prompt_matches": [], "matching_rows": {},
    }))
    command = ["distill", "--hf", str(tmp_path), "--gguf", str(tmp_path / "train.npy"),
               "--teacher", str(tmp_path), "--data", str(tmp_path), "--output", str(tmp_path / "out"),
               "--focused", "--batch", "1", "--exclude-overlaps", str(audit)]
    if typed:
        command.append("--typed-curriculum")
    monkeypatch.setattr(sys, "argv", command)
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(distill.torch.cuda, "set_device", lambda *_: None)
    monkeypatch.setattr(distill.torch.cuda, "get_device_name", lambda: "test")
    monkeypatch.setattr(distill, "source_id", lambda *_: "test")
    monkeypatch.setattr(distill, "validate_split", lambda *_: None)
    flags = dict(format_practice=True, language_practice=True, composed_practice=True, typed_tools=True)
    monkeypatch.setattr(distill, "focus_inputs", lambda *_, **kw: (rows, flags if typed else {}))

    class ModelRequested(Exception):
        pass

    def stop_before_inference(*args, **kwargs):
        raise ModelRequested

    monkeypatch.setattr(distill, "load_model", stop_before_inference)
    with pytest.raises(ModelRequested):
        distill.main()
    monkeypatch.setattr(distill, "focus_inputs", lambda *_, **kw: (rows, {} if typed else flags))
    with pytest.raises(ValueError, match="curriculum"):
        distill.main()


def test_continuation_uses_original_teacher_offsets_after_exclusions(tmp_path):
    rows = np.arange(64, dtype=np.int32).reshape(16, 4)
    audit = tmp_path / "overlap.json"
    audit.write_text(json.dumps({
        "train_tokens_sha256": hashlib.sha256(rows).hexdigest(),
        "complete_prompt_matches": ["x"],
        "matching_rows": {"x": [2, 9]},
    }))
    eligible = training_starts(rows, 2, [audit])
    assert eligible[:3] == [0, 4, 6]
    first = eligible[2] + 2
    remaining = training_starts(rows, 2, [audit], first_row=first)
    assert remaining == eligible[3:] == [10, 12, 14]
    np.save(tmp_path / "origins.npy", ["chat"] * 10 + ["nemo_tool"] + ["chat"] * 5)
    (tmp_path / "blocks.json").write_text(json.dumps({"train_sequences": {"chat": 15, "nemo_tool": 1}}))
    selected, info = general_only_prefix(tmp_path, len(rows), 2, remaining, 2)
    assert selected == [12, 14]
    assert info["general_only_skipped"] == [10]
    with pytest.raises(ValueError, match="hash mismatch"):
        training_starts(rows + 1, 2, [audit], first_row=first)


@pytest.mark.parametrize("first", [-4, 1, 10, 12, True, 4.0])
def test_annealing_rejects_unaligned_or_invalid_offsets(first):
    with pytest.raises(ValueError, match="first row"):
        training_starts(np.zeros((8, 4)), 4, [], first_row=first)


@pytest.mark.parametrize("bad", [
    [], [{"step": 0, "rows": [0, 1]}], [{"step": 5, "rows": [0, 1]}],
    [{"step": 1, "rows": [0, 0]}], [{"step": 1, "rows": [0, 3]}],
    [{"step": 2, "rows": [1]}], [{"step": 1, "rows": []}],
    [{"step": 1, "rows": [0, 1]}, {"step": 2, "rows": [1, 2]}],
    [{"step": 1, "rows": [0, 1]}, {"step": 1, "rows": [2, 4]}],
])
def test_practice_plan_requires_unique_audited_evenly_distributed_examples(bad):
    with pytest.raises(ValueError):
        practice_batches(bad, 4, 2, {0, 1, 2, 4})


def test_joint_tokens_are_counted_by_actual_row_length_across_resume(tmp_path):
    plan = [{"step": 2, "rows": [2, 1]}, {"step": 4, "rows": [4, 7]}]
    batches = practice_batches(plan, 5, 2, {1, 2, 4, 7})
    assert batches == practice_batches(plan, 5, 1, {1, 2, 4, 7})
    run = Practice(batches, np.empty((8, 8192)), np.empty(0), tmp_path, {})
    assert [run.tokens_through(i, 8192) for i in range(6)] == [8192*k for k in (0, 1, 3, 4, 6, 7)]
    assert run.tokens_through(5, 8192) - run.tokens_through(2, 8192) == 4 * 8192


def test_response_limit_masks_whole_document_without_moving_teacher_positions():
    labels = np.array([[1, 5, 3, 3, 0, 1, 6, 3, 0], [1, 5, 3, 3, 3, 3, 3, 3, 0]], dtype=np.uint8)
    docs = [dict(split="train", row=0, group="language", start=i, end=j) for i, j in [(0, 5), (5, 9)]]
    result, stats = mask_long_examples(labels, ["language", "math"], docs, {0}, 2)
    assert stats == {"language": 1}
    assert result[0].tolist() == [0, 0, 0, 0, 0, 1, 6, 3, 0]
    assert np.array_equal(result[1], labels[1]) and labels[0, 1] == 5
    traces = [dict(d, group="tool_plain") for d in docs]
    actual, discarded = mask_long_examples(labels, ["tool_plain", "math"], traces, {0}, 2)
    assert not discarded and np.array_equal(actual, labels)
    for invalid in [docs[:1], docs + docs, [dict(docs[0], group="math")]]:
        with pytest.raises(ValueError):
            mask_long_examples(labels, ["language", "math"], invalid, {0}, 2)
    with pytest.raises(ValueError, match="no assistant"):
        mask_long_examples(labels, ["language", "math"], docs, {0}, 1)


def test_literal_only_supervision_preserves_negatives_and_non_tool_rows():
    labels = np.array([[1, 5, 4, 6, 4, 3, 0], [1, 5, 3, 3, 3, 3, 0],
                       [1, 2, 4, 6, 6, 3, 0], [1, 5, 4, 4, 3, 3, 0]], dtype=np.uint8)
    origins = ["tool_plain", "no_tool", "tool_think", "tool_plain"]
    result = mask_tool_responses(labels, origins, {0, 1, 2}, 6)
    assert result.dtype == labels.dtype
    assert np.array_equal(result[[1, 3]], labels[[1, 3]])
    assert result[0].tolist() == [0, 0, 0, 6, 0, 0, 0]
    assert result[2].tolist() == [0, 0, 0, 6, 6, 0, 0]
    assert labels[0, 1] == 5
    for selected in ({1}, {0, 3}):
        with pytest.raises(ValueError, match="labeled literal"):
            mask_tool_responses(labels, origins, selected, 6)
    with pytest.raises(ValueError, match="category"):
        mask_tool_responses(labels, origins, {0}, 1)


def test_availability_uses_one_first_token_per_doc_and_checks_labels():
    tokens = np.array([[2, 2, 11, 3, 3, 0, 2, 1, 4, 3, 3, 0]])
    labels = np.array([[1, 4, 4, 4, 3, 0, 1, 5, 3, 3, 3, 0]], dtype=np.uint8)
    docs = [dict(split="train", group="availability", id={"action": action},
                 row=0, start=i, end=i+6) for i, action in [(0, "call"), (6, "unavailable")]]
    out, count = decision_targets(tokens, labels, docs, {0}, 11)
    assert count == {"call": 1, "unavailable": 1}
    assert out.tolist() == [[0, 4, 0, 0, 0, 0, 0, 5, 0, 0, 0, 0]]
    for broken in (docs[:1], docs * 2, [dict(docs[0], group="no_tool"), docs[1]]):
        with pytest.raises(ValueError):
            decision_targets(tokens, labels, broken, {0}, 11)
    for i in (2, 8):
        bad = tokens.copy()
        bad[0, i] = 11 if i == 8 else 4
        with pytest.raises(ValueError, match="first assistant"):
            decision_targets(bad, labels, docs, {0}, 11)
