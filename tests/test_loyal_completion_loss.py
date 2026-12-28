import numpy as np
import pytest
import torch

from tools.loyal.completion_loss import completion_gradient, completion_targets


def fixture(options, *, missing_end=False):
    # The second copy of (2, 3) ends the first reply. Neither document may affect the next.
    tokens = np.array([[1, 2, 3, 4, 2, 3, 5 if missing_end else 7, 0, 1, 2, 3, 5, 7, 0]])
    labels = np.array([[5, 3, 3, 3, 3, 3, 1, 0, 5, 3, 3, 3, 1, 0]], dtype=np.uint8)
    documents = [dict(split="train", group="language", row=0, start=a, end=b)
                 for a, b in [(0, 8), (8, 14)]]
    return completion_targets(tokens, labels, ["language"], documents, [0], 7, {0, 1, 7}, options)


@pytest.mark.parametrize("end,repeat", [(0.12, 0), (0, 1.5), (0.12, 1.5)])
def test_completion_gradient_matches_autograd_at_overlapping_positions(end, repeat):
    targets, report = fixture(dict(end_weight=end, repeat_weight=repeat))
    target = targets[0]
    assert target.ends.tolist() == [5, 11]
    assert target.repeats.tolist() == ([[5, 4]] if repeat else [])
    assert report["rows"]["0"]["repeats"] == int(bool(repeat))
    rng = torch.Generator().manual_seed(38)
    head = torch.randn((8, 12), generator=rng) / 2
    hidden = torch.randn((1, 14, 12), generator=rng, requires_grad=True)
    logits = hidden[0] @ head.T
    loss = -end * logits.log_softmax(-1)[[5, 11], 7].mean() - repeat * (-logits[5].softmax(-1)[4]).log1p()
    loss.backward()
    for chunk in (1, 4):
        got, delta = completion_gradient(hidden, head, target, chunk=chunk)
        torch.testing.assert_close(delta, hidden.grad, atol=5e-7, rtol=5e-6)
        assert got == pytest.approx(loss.item(), abs=1e-6)


@pytest.mark.parametrize("options", [{}, dict(end_weight=0, repeat_weight=0),
                                     dict(end_weight=float("nan"), repeat_weight=1),
                                     dict(end_weight=-1, repeat_weight=1)])
def test_invalid_completion_settings(options):
    with pytest.raises(ValueError):
        fixture(options)


def test_completion_rejects_incomplete_gold_reply():
    with pytest.raises(ValueError, match="end of turn"):
        fixture(dict(end_weight=1, repeat_weight=1), missing_end=True)


def test_correct_continuation_and_masked_document_are_never_penalized():
    tokens = np.array([[1, 2, 3, 4, 2, 3, 4, 7, 0, 2, 3, 7]])
    labels = np.array([[5, 3, 3, 3, 3, 3, 3, 1, 0, 0, 0, 0]], dtype=np.uint8)
    docs = [dict(split="train", group="language", row=0, start=a, end=b)
            for a, b in [(0, 8), (8, 12)]]
    target = completion_targets(tokens, labels, ["language"], docs, [0], 7, {0, 1, 7},
                                dict(end_weight=1, repeat_weight=1))[0][0]
    assert target.ends.tolist() == [6]
    assert target.repeats.tolist() == [[6, 2]]
