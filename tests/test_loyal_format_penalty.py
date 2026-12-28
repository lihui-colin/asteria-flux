import numpy as np
import pytest
from tokenizers import Tokenizer, models
import torch

from tools.loyal.format_penalty import FormatPenalty, format_gradient, format_penalties


def test_only_audited_reply_targets_get_validated_including_subword_tokens():
    tok = Tokenizer(models.WordLevel({"x": 0, "Y": 1, ".": 2, ",": 3, ",x": 4}))
    tok.add_special_tokens(["<end>"])
    tokens = np.array([[3, 4, 0, 5], [0, 1, 1, 5], [0, 0, 0, 5], [1, 2, 3, 4]])
    labels = np.tile(np.array([1, 5, 3, 0], dtype=np.uint8), (4, 1))
    kinds = ["no_comma", "upper", "lower", "arithmetic"]
    by_row, config = format_penalties(tok, tokens, labels, kinds, list(range(4)), 2)
    assert by_row.keys() == {0, 1, 2}
    assert by_row[0].forbidden.tolist() == [3, 4]
    assert by_row[1].forbidden.tolist() == [0, 4]
    assert by_row[2].forbidden.tolist() == [1]
    assert config["groups"]["upper"]["rows"] == [1]
    tokens[0, 2] = 4
    with pytest.raises(ValueError, match="violates"):
        format_penalties(tok, tokens, labels, kinds, [0], 1)
    with pytest.raises(ValueError, match="No formatting"):
        format_penalties(tok, tokens, labels, kinds, [3], 1)
    for bad in (0, -1, True, float("nan"), float("inf"), "1"):
        with pytest.raises(ValueError, match="positive"):
            format_penalties(tok, tokens, labels, kinds, [1], bad)


@pytest.mark.parametrize("chunk", [1, 2, 16])
def test_format_penalty_matches_autograd_and_preserves_unlabeled_positions(chunk):
    gen = torch.Generator().manual_seed(44)
    x = torch.randn((1, 7, 4), generator=gen, requires_grad=True)
    head = torch.randn((9, 4), generator=gen)
    labels = torch.tensor([[0, 1, 5, 3, 1, 3, 0]], dtype=torch.uint8)
    penalty = FormatPenalty(torch.tensor([1, 4, 5, 8]), 2.5)
    loss, grad = format_gradient(x, head, labels, penalty, chunk=chunk)
    logits = x[labels >= 2] @ head.T
    expected = -2.5 * logits.softmax(-1)[:, [0, 2, 3, 6, 7]].sum(-1).log().mean()
    expected.backward()
    assert loss == pytest.approx(expected.item(), abs=1e-6)
    torch.testing.assert_close(grad, x.grad, rtol=1e-5, atol=1e-6)
    assert not grad[labels < 2].any()


def test_nearly_all_probability_forbidden_remains_finite():
    labels = torch.tensor([[5, 0]], dtype=torch.uint8)
    head = torch.tensor([[1000.], [-1000.]])
    penalty = FormatPenalty(torch.tensor([0]), 1.)
    loss, grad = format_gradient(torch.ones(1, 2, 1), head, labels, penalty)
    assert loss == 2000.
    assert grad.flatten().tolist() == [2000., 0.]
    with pytest.raises(ValueError, match="Empty reply"):
        format_gradient(torch.ones(1, 2, 1), head, labels * 0, penalty)


def test_penalty_is_added_before_gradient_accumulation_without_changing_observed_kl():
    from types import SimpleNamespace
    from tools.loyal.distill import train_batch

    gen = torch.Generator().manual_seed(17)
    x = torch.randn((1, 4, 3), generator=gen, requires_grad=True)
    head = torch.randn((7, 3), generator=gen)
    teacher = torch.randn((1, 4, 3), generator=gen)
    labels = torch.tensor([[1, 5, 3, 0]], dtype=torch.uint8)
    ids = torch.tensor([[2, 1, 4, 3]])
    penalty = FormatPenalty(torch.tensor([0, 2]), 3.)

    def forward(_):
        return SimpleNamespace(last_hidden_state=x)

    forward.layers = [None]
    model = SimpleNamespace(model=forward, lm_head=SimpleNamespace(weight=head))
    options = dict(focus=labels, literal_loss=True, response_loss=True, accum=2)
    baseline = train_batch(model, head, ids, teacher, **options)
    old_grad = x.grad.clone()
    x.grad = None
    value, diff = format_gradient(x, head, labels, penalty)
    active = train_batch(model, head, ids, teacher, format_penalty=penalty, **options)
    assert active["format_penalty"] == value
    assert active["kl"] == baseline["kl"]
    assert active["objective"] == pytest.approx(baseline["objective"] + value)
    torch.testing.assert_close(x.grad, old_grad + diff / 2)
