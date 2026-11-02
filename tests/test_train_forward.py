"""Equivalence of the training forward against the diagnostic forward.

Diagnostic input scale 4 is a controlled probe in one test. It is not a
selected gain, threshold, or initialization.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("snntorch")

from crossaxial_snn.spike_activity import DIAGNOSTIC_INPUT_SCALE, DIAGNOSTIC_SCALE_NOTE  # noqa: E402
from crossaxial_snn.three_branch import (  # noqa: E402
    ThreeBranchConfig,
    CrossAxialThreeBranch,
)

_ATOL = 1e-5


def _point_model(**overrides: object) -> CrossAxialThreeBranch:
    cfg = ThreeBranchConfig(
        out_channels=1,
        kernel_size=1,
        stride=1,
        padding=0,
        beta=0.9,
        threshold=1.0,
        learn_beta=False,
        bias=False,
        spatial_pool=(1, 1),
        n_temporal_bins=4,
        n_classes=3,
        share_conv=True,
    )
    data = {**cfg.__dict__, **overrides}
    model = CrossAxialThreeBranch(ThreeBranchConfig(**data))
    with torch.no_grad():
        if model.config.share_conv:
            model.conv.weight.fill_(0.6)
        else:
            for branch in (model.xy, model.yz, model.xz):
                branch.conv.weight.fill_(0.6)
    return model


def _frames(time_steps: int, on_times: set[int], height: int = 3) -> torch.Tensor:
    frames = torch.zeros(1, time_steps, 1, height, height)
    for t in on_times:
        frames[0, t, 0, 1, 1] = 1.0
    return frames


def _pair(model: CrossAxialThreeBranch) -> CrossAxialThreeBranch:
    clone = CrossAxialThreeBranch(model.config)
    clone.load_state_dict(model.state_dict())
    return clone


def _assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert torch.isfinite(actual).all()
    assert torch.isfinite(expected).all()
    assert torch.allclose(actual, expected, rtol=0.0, atol=_ATOL)


def test_bins_match_exactly_for_t8_and_unequal_t10() -> None:
    for time_steps in (8, 10):
        frames = _frames(time_steps, on_times={0, 1, time_steps - 1})
        reference_model = _point_model()
        training_model = _pair(reference_model)
        reference_model.train()
        training_model.train()
        reference = reference_model(frames, frames, frames)
        trained = training_model.forward_train(frames, frames, frames)
        assert torch.equal(trained.branch_bins, reference.branch_bins)
        _assert_close(trained.features, reference.features)
        _assert_close(trained.logits, reference.logits)
        reference_counts = reference.spikes.sum(dim=(2, 3, 4, 5))
        assert torch.equal(trained.spike_counts, reference_counts)
        assert trained.spike_counts.requires_grad is False
        reference_active = (reference.spikes > 0).any(dim=2).flatten(start_dim=2).sum(dim=-1)
        assert torch.equal(trained.active_counts, reference_active.to(trained.active_counts.dtype))
        assert trained.active_counts.requires_grad is False


def test_diagnostic_scale_4_produces_spikes_and_matching_gradients() -> None:
    assert "not a selected" in DIAGNOSTIC_SCALE_NOTE
    assert DIAGNOSTIC_INPUT_SCALE == 4.0
    frames = _frames(8, on_times={0, 1, 4}) * DIAGNOSTIC_INPUT_SCALE
    reference_model = _point_model()
    training_model = _pair(reference_model)
    reference_model.train()
    training_model.train()
    reference_in = frames.detach().clone().requires_grad_(True)
    training_in = frames.detach().clone().requires_grad_(True)
    reference = reference_model(reference_in, reference_in, reference_in)
    trained = training_model.forward_train(training_in, training_in, training_in)
    assert int(reference.spikes.sum().item()) > 0
    assert torch.equal(trained.branch_bins, reference.branch_bins)
    label = torch.tensor([1], dtype=torch.long)
    torch.nn.functional.cross_entropy(reference.logits, label).backward()
    torch.nn.functional.cross_entropy(trained.logits, label).backward()
    assert reference_model.readout.weight.grad is not None
    assert float(reference_model.readout.weight.grad.abs().sum()) > 0.0
    _assert_close(training_model.readout.weight.grad, reference_model.readout.weight.grad)
    _assert_close(training_model.readout.bias.grad, reference_model.readout.bias.grad)
    assert training_model.conv.weight.grad is not None
    assert reference_model.conv.weight.grad is not None
    _assert_close(training_model.conv.weight.grad, reference_model.conv.weight.grad)
    early = reference_in.grad[:, 0]
    assert float(early.abs().sum()) > 0.0
    _assert_close(training_in.grad, reference_in.grad)


def test_learnable_beta_gradients_match() -> None:
    frames = _frames(8, on_times={0, 1, 5})
    reference_model = _point_model(learn_beta=True)
    training_model = _pair(reference_model)
    reference_model.train()
    training_model.train()
    label = torch.tensor([0], dtype=torch.long)
    reference = reference_model(frames, frames, frames)
    trained = training_model.forward_train(frames, frames, frames)
    torch.nn.functional.cross_entropy(reference.logits, label).backward()
    torch.nn.functional.cross_entropy(trained.logits, label).backward()
    for left, right in (
        (training_model.xy, reference_model.xy),
        (training_model.yz, reference_model.yz),
        (training_model.xz, reference_model.xz),
    ):
        assert right.lif.beta.grad is not None
        assert float(right.lif.beta.grad.abs().sum()) > 0.0
        _assert_close(left.lif.beta.grad, right.lif.beta.grad)
    assert training_model.conv.weight.grad is not None
    assert reference_model.conv.weight.grad is not None
    _assert_close(training_model.conv.weight.grad, reference_model.conv.weight.grad)


def test_membrane_resets_between_consecutive_windows() -> None:
    window_a = _frames(8, on_times={7})
    window_b = _frames(8, on_times={0})
    model = _point_model()
    model.train()
    model.forward_train(window_a, window_a, window_a)
    followed = model.forward_train(window_b, window_b, window_b)
    fresh = _pair(model)
    fresh.train()
    alone = fresh.forward_train(window_b, window_b, window_b)
    assert torch.equal(followed.branch_bins, alone.branch_bins)
    assert float(followed.spike_counts.sum()) == 0.0


def test_default_geometry_bins_match_at_t8_and_t10() -> None:
    torch.manual_seed(0)
    model = CrossAxialThreeBranch(
        ThreeBranchConfig(n_classes=6, learn_beta=False, bias=False)
    )
    clone = _pair(model)
    for time_steps in (8, 10):
        torch.manual_seed(time_steps)
        frames = torch.rand(1, time_steps, 1, 16, 16)
        reference = model(frames, frames, frames)
        trained = clone.forward_train(frames, frames, frames)
        assert torch.equal(trained.branch_bins, reference.branch_bins)
        _assert_close(trained.logits, reference.logits)
