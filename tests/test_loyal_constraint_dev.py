from collections import Counter

import numpy as np
import pytest

from tools.loyal.constraint_dev import audit, examples


def test_development_prompts_are_unique_and_have_matching_rules():
    rows = list(examples())
    assert len(rows) == len({r["key"] for r in rows}) == len({r["prompt"] for r in rows}) == 96
    assert all(len(row["instruction_id_list"]) == len(row["kwargs"]) > 0 for row in rows)
    counts = Counter(n for row in rows for n in row["instruction_id_list"])
    assert counts["language:response_language"] == counts["punctuation:no_comma"] == 32
    assert sum(counts.values()) == 128


def test_development_exclusion_checks_normalized_prompts_against_both_sources(tmp_path):
    rows = list(examples())
    text = "  \n".join(rows[0]["prompt"].upper().split())
    with pytest.raises(ValueError, match="official"):
        audit(rows, [{"prompt": text}], [], None)
    with pytest.raises(ValueError, match="Duplicate"):
        audit(rows + [dict(rows[0], key=-1)], [], [], None)

    class FakeTokenizer:
        def decode_batch(self, ids, skip_special_tokens):
            return ["first", "prefix " + text + " suffix"]

    pool = tmp_path / "train.npy"
    np.save(pool, np.ones((2, 5), dtype=np.int32))
    with pytest.raises(ValueError, match="found in"):
        audit(rows, [], [pool], FakeTokenizer())
    assert audit(rows[1:], [], [pool], FakeTokenizer())[0]["matches"] == []
