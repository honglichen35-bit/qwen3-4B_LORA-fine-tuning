import json
import math

import pytest

from src.loss_metrics import TokenLoss, warnings_for, write_metrics


def test_token_weighting():
    loss = TokenLoss()
    loss.add(2.0, 1)
    loss.add(90.0, 30)
    assert loss.mean == pytest.approx(92 / 31)
    assert loss.mean != pytest.approx((2 + 3) / 2)


def test_invalid_losses():
    loss = TokenLoss()
    with pytest.raises(ValueError):
        _ = loss.mean
    for nll, count in [(math.nan, 1), (math.inf, 1), (1, 0)]:
        with pytest.raises(ValueError):
            loss.add(nll, count)


def test_overfit_requires_two_increases():
    rows = [{'train_loss': 3-i, 'eval_loss': 2+i/10} for i in range(3)]
    assert not any('overfitting' in w for w in warnings_for(rows[:2]))
    assert any('overfitting' in w for w in warnings_for(rows))


def test_artifacts(tmp_path):
    # Synthetic fixture lives only in a temporary directory, never in run outputs.
    rows = [dict(epoch=1, train_loss=2.0, eval_loss=2.2, learning_rate=5e-5,
                 global_step=3, epoch_duration_seconds=1.0, gpu_memory_peak_mb=0.0)]
    write_metrics(tmp_path, rows)
    assert json.loads((tmp_path / 'epoch_metrics.json').read_text()) == rows
    assert (tmp_path / 'loss_curve.png').read_bytes().startswith(b'\x89PNG')
    assert (tmp_path / 'epoch_metrics.csv').read_text().count('\n') == 2


def test_causal_ce_and_accumulation():
    torch = pytest.importorskip('torch')
    from src.trainer import causal_nll
    logits = torch.tensor([[[0., 2., 0.], [1., 0., 0.], [0., 0., 1.]]], requires_grad=True)
    labels = torch.tensor([[-100, 1, -100]])
    total, count = causal_nll(logits, labels)
    expected = torch.nn.functional.cross_entropy(logits[0, :1], torch.tensor([1]), reduction='sum')
    assert count == 1
    assert total.item() == pytest.approx(expected.item())
    (total / 3).backward()
    assert torch.equal(logits.grad[0, 1:], torch.zeros_like(logits.grad[0, 1:]))


def test_chunked_nll_all_ignored_chunk():
    torch = pytest.importorskip('torch')
    from src.trainer import causal_nll
    logits = torch.zeros(1, 260, 7, requires_grad=True)
    labels = torch.full((1, 260), -100)
    labels[0, -1] = 2
    total, count = causal_nll(logits, labels)
    assert count == 1
    assert total.item() == pytest.approx(math.log(7))
    total.backward()
    assert torch.isfinite(logits.grad).all()
