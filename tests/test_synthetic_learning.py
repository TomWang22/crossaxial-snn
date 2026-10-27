"""Smoke test for a two-class synthetic temporal learning loop.

The grid is a computational test size. It is not the 224×224 encoder resolution,
and a loss drop here is not an activity-recognition result.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("snntorch")

from crossaxial_snn.encoder import IMAGE_SIZE  # noqa: E402
from crossaxial_snn.synthetic_learning import (  # noqa: E402
    COMPUTATIONAL_GRID,
    SyntheticLearnConfig,
    build_synthetic_model,
    evaluate_predictions,
    generate_temporal_batch,
    train_synthetic,
)


def test_encoder_resolution_stays_224() -> None:
    assert IMAGE_SIZE == 224
    assert COMPUTATIONAL_GRID != IMAGE_SIZE


def test_synthetic_temporal_learning_smoke() -> None:
    cfg = SyntheticLearnConfig(seed=0, steps=25, learn_beta=False)
    report = train_synthetic(cfg)

    assert report.logits.shape == (cfg.batch_size, 2)
    assert torch.isfinite(report.logits).all()
    assert all(value == value and abs(value) != float("inf") for value in report.losses)

    assert report.gradients_finite
    assert report.n_parameters_updated >= 1
    assert report.losses[-1] < report.losses[0]

    predictions, unchanged = evaluate_predictions(report.model, report.batch)
    assert unchanged
    assert predictions.shape == report.batch.labels.shape
    assert set(predictions.tolist()) <= {0, 1}

    empty = torch.zeros_like(report.batch.xy[:1])
    model = report.model
    model.eval()
    with torch.no_grad():
        driven = report.batch.xy[:1]
        model(driven, driven, driven)
        after_driven = model(empty, empty, empty)
        fresh = model(empty, empty, empty)
    assert torch.equal(after_driven.mem, fresh.mem)
    assert torch.equal(after_driven.spikes, fresh.spikes)


def test_learnable_beta_updates_when_enabled() -> None:
    cfg = SyntheticLearnConfig(seed=1, steps=1, learn_beta=True, lr=0.05)
    model = build_synthetic_model(cfg)
    batch = generate_temporal_batch(cfg)
    beta_before = model.xy.lif.beta.detach().clone()
    assert model.xy.lif.beta.requires_grad

    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    out = model(batch.xy, batch.yz, batch.xz)
    loss = torch.nn.functional.cross_entropy(out.logits, batch.labels)
    loss.backward()
    assert model.xy.lif.beta.grad is not None
    assert torch.isfinite(model.xy.lif.beta.grad)
    assert model.xy.lif.beta.grad.abs() > 0
    opt.step()
    assert not torch.equal(model.xy.lif.beta.detach(), beta_before)
