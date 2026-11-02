"""Synthetic forward-pass tests for the three-branch Conv+LIF prototype.

These tests check wiring, shapes, state, temporal-bin order, and gradients.
They do not train on a dataset and they do not measure activity-recognition accuracy.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("snntorch")

from crossaxial_snn.three_branch import (  # noqa: E402
    ThreeBranchConfig,
    CrossAxialThreeBranch,
    conv_out_size,
    linear_parameter_count,
    readout_feature_count,
    spike_sum_pool,
)


def _point_model(**overrides: object) -> CrossAxialThreeBranch:
    """1×1 bias-free branch with a known current of 0.6 at each ON pixel."""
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
    # Overrides replace fields on a fresh config so tests can flip learn_beta / K.
    data = {**cfg.__dict__, **overrides}
    model = CrossAxialThreeBranch(ThreeBranchConfig(**data))
    model.eval()
    with torch.no_grad():
        if model.config.share_conv:
            model.conv.weight.fill_(0.6)
        else:
            for branch in (model.xy, model.yz, model.xz):
                branch.conv.weight.fill_(0.6)
    return model


def _pair_frames(on_times: set[int], t_len: int = 8) -> torch.Tensor:
    frames = torch.zeros(1, t_len, 1, 3, 3)
    for t in on_times:
        frames[0, t, 0, 1, 1] = 1.0
    return frames


def _zeros_like_frames(frames: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(frames)


def test_shared_conv_single_parameter_set() -> None:
    model = CrossAxialThreeBranch(ThreeBranchConfig(share_conv=True, n_classes=3))
    conv_params = [name for name, _ in model.named_parameters() if ".conv." in name or name.startswith("conv.")]
    assert conv_params == ["conv.weight"]
    assert not hasattr(model.xy, "conv")
    assert not hasattr(model.yz, "conv")
    assert not hasattr(model.xz, "conv")


def test_shared_conv_receives_gradients_from_all_planes() -> None:
    model = _point_model(share_conv=True)
    model.train()
    frames = _pair_frames({0, 1, 2, 3})
    zeros = _zeros_like_frames(frames)
    out = model(frames, zeros, frames)
    loss = out.logits.sum()
    loss.backward()
    assert model.conv.weight.grad is not None
    assert torch.isfinite(model.conv.weight.grad).all()
    assert float(model.conv.weight.grad.abs().sum()) > 0.0


def test_independent_membranes_with_shared_conv() -> None:
    """XY activity does not appear in YZ/XZ membranes when those planes are blank."""
    model = _point_model(share_conv=True)
    frames = _pair_frames({0, 1, 2, 3})
    zeros = _zeros_like_frames(frames)
    out = model(frames, zeros, zeros)
    assert out.spikes[:, 0].sum() > 0
    assert float(out.spikes[:, 1].sum()) == 0.0
    assert float(out.spikes[:, 2].sum()) == 0.0
    assert float(out.mem[:, 1].abs().sum()) == 0.0
    assert float(out.mem[:, 2].abs().sum()) == 0.0


def test_legacy_unshared_weights_still_separate() -> None:
    """share_conv=False keeps UCI-style independent Conv2d modules."""
    frames = _pair_frames({0, 1})
    model = _point_model(share_conv=False)
    with torch.no_grad():
        model.yz.conv.weight.zero_()
        model.xz.conv.weight.zero_()
        first = model(frames, frames, frames)
        yz_before = first.branch_bins[:, 1].clone()
        xz_before = first.branch_bins[:, 2].clone()
        model.xy.conv.weight.fill_(0.05)
        second = model(frames, frames, frames)
    assert torch.equal(second.branch_bins[:, 1], yz_before)
    assert torch.equal(second.branch_bins[:, 2], xz_before)
    assert not torch.equal(second.branch_bins[:, 0], first.branch_bins[:, 0])


def test_output_shapes_and_feature_counts() -> None:
    model = CrossAxialThreeBranch(ThreeBranchConfig(n_classes=5, spatial_pool=(4, 4)))
    model.eval()
    frames = torch.zeros(2, 4, 1, 16, 16)
    out = model(frames, frames, frames)
    # stride 4, kernel 5, pad 2: (16 + 4 - 5) // 4 + 1 = 4
    assert conv_out_size(16, 5, 4, 2) == 4
    assert out.spikes.shape == (2, 3, 4, 8, 4, 4)
    assert out.mem.shape == (2, 3, 4, 8, 4, 4)
    assert out.branch_bins.shape == (2, 3, 4, 8, 4, 4)
    features = readout_feature_count(3, 4, 8, 4, 4)
    assert features == 1536
    assert model.feature_count() == features
    assert out.features.shape == (2, features)
    assert out.logits.shape == (2, 5)
    assert linear_parameter_count(features, 5) == 5 * 1536 + 5

    # 7×7 and 28×28 stay reachable. Counts are the linear-layer width.
    assert readout_feature_count(3, 4, 8, 7, 7) == 4704
    assert readout_feature_count(3, 4, 8, 28, 28) == 75264
    assert linear_parameter_count(4704, 10) == 4704 * 10 + 10
    assert linear_parameter_count(75264, 10) == 75264 * 10 + 10


def test_spike_sum_pool_assigns_every_pixel_once() -> None:
    spikes = torch.zeros(1, 1, 56, 56)
    spikes[0, 0, 0, 0] = 1.0
    spikes[0, 0, 55, 55] = 1.0
    pooled_4 = spike_sum_pool(spikes, 4, 4)
    pooled_7 = spike_sum_pool(spikes, 7, 7)
    pooled_28 = spike_sum_pool(spikes, 28, 28)
    assert pooled_4.shape == (1, 1, 4, 4)
    assert pooled_7.shape == (1, 1, 7, 7)
    assert pooled_28.shape == (1, 1, 28, 28)
    assert pooled_4.sum() == pytest.approx(2.0)
    assert pooled_7.sum() == pytest.approx(2.0)
    assert pooled_28.sum() == pytest.approx(2.0)
    assert pooled_28[0, 0, 0, 0] == pytest.approx(1.0)
    assert pooled_28[0, 0, -1, -1] == pytest.approx(1.0)


def test_membrane_persists_within_window_and_resets_between_windows() -> None:
    model = _point_model()
    driven = _pair_frames({0, 1, 2, 3, 4, 5, 6, 7})
    empty = _zeros_like_frames(driven)
    with torch.no_grad():
        first = model(driven, empty, empty)
        second = model(driven, empty, empty)
        empty_after = model(empty, empty, empty)
        empty_again = model(empty, empty, empty)
    xy_mem = first.mem[0, 0, :, 0, 1, 1]
    # Constant current 0.6 integrates: U[1] > U[0], and a spike has occurred.
    assert xy_mem[1] > xy_mem[0]
    assert first.spikes[0, 0, :, 0, 1, 1].sum() >= 1
    assert torch.equal(first.mem, second.mem)
    assert torch.equal(first.spikes, second.spikes)
    assert torch.equal(empty_after.mem, empty_again.mem)
    assert torch.equal(empty_after.spikes, empty_again.spikes)
    assert empty_after.spikes.sum() == 0
    assert empty_after.mem.abs().sum() == 0


def test_early_versus_late_bins_differ_and_totals_match() -> None:
    """Same two ON frames, different times. Totals match; bin 0 and bin 3 do not.

    Measured snnTorch trajectory at I=0.6, β=0.9, θ=1, reset_delay=True:
    ON at t=0,1 spikes at t=1. ON at t=5,6 spikes at t=6.
    Bins of length 2 are [0,2), [2,4), [4,6), [6,8).
    """
    model = _point_model()
    early = _pair_frames({0, 1})
    late = _pair_frames({5, 6})
    zeros = _zeros_like_frames(early)
    with torch.no_grad():
        early_out = model(early, zeros, zeros)
        late_out = model(late, zeros, zeros)
    early_bins = early_out.branch_bins[0, 0, :, 0, 0, 0]
    late_bins = late_out.branch_bins[0, 0, :, 0, 0, 0]
    assert early_bins.tolist() == pytest.approx([1.0, 0.0, 0.0, 0.0])
    assert late_bins.tolist() == pytest.approx([0.0, 0.0, 0.0, 1.0])
    assert early_bins.sum() == pytest.approx(late_bins.sum())
    assert not torch.equal(early_bins, late_bins)


def test_empty_yz_xz_stay_inactive_when_bias_free() -> None:
    model = _point_model()
    xy = _pair_frames({0, 1})
    silent = _zeros_like_frames(xy)
    with torch.no_grad():
        out = model(xy, silent, silent)
    assert out.spikes[:, 1].sum() == 0
    assert out.spikes[:, 2].sum() == 0
    assert out.mem[:, 1].abs().sum() == 0
    assert out.mem[:, 2].abs().sum() == 0
    assert out.branch_bins[:, 1].sum() == 0
    assert out.branch_bins[:, 2].sum() == 0
    assert out.spikes[:, 0].sum() > 0


def test_fixed_beta_is_not_a_parameter() -> None:
    model = _point_model(learn_beta=False)
    names = [name for name, _ in model.named_parameters()]
    assert not any(name.endswith("beta") for name in names)
    assert model.xy.lif.beta.requires_grad is False


def test_backward_conv_and_learnable_beta_receive_gradients() -> None:
    torch.manual_seed(0)
    model = CrossAxialThreeBranch(
        ThreeBranchConfig(
            out_channels=2,
            kernel_size=1,
            stride=1,
            padding=0,
            beta=0.9,
            learn_beta=True,
            bias=False,
            spatial_pool=(1, 1),
            n_temporal_bins=4,
            n_classes=3,
            share_conv=True,
        )
    )
    model.train()
    frames = torch.zeros(2, 6, 1, 4, 4)
    frames[:, :, 0, 1, 1] = 1.0
    out = model(frames, frames, frames)
    out.logits.sum().backward()
    assert model.conv.weight.grad is not None
    assert model.conv.weight.grad.abs().sum() > 0
    for branch in (model.xy, model.yz, model.xz):
        assert branch.lif.beta.grad is not None
        assert branch.lif.beta.grad.abs() > 0


def test_short_224_sequence_stride4_pool4() -> None:
    """Original encoder resolution, short T. Stride 4 → 56, then 4×4 sum-pool."""
    model = CrossAxialThreeBranch(ThreeBranchConfig(n_classes=6))
    model.eval()
    frames = torch.zeros(1, 4, 1, 224, 224)
    frames[:, :, 0, 20, 30] = 1.0
    with torch.no_grad():
        out = model(frames, frames, frames)
    assert conv_out_size(224, 5, 4, 2) == 56
    assert out.spikes.shape == (1, 3, 4, 8, 56, 56)
    assert out.mem.shape == (1, 3, 4, 8, 56, 56)
    assert out.branch_bins.shape == (1, 3, 4, 8, 4, 4)
    assert out.features.shape == (1, 1536)
    assert out.logits.shape == (1, 6)


def test_forward_spike_timeseries_matches_full_forward_totals() -> None:
    model = _point_model(share_conv=True)
    frames = _pair_frames({0, 1, 2, 3}, t_len=6)
    zeros = _zeros_like_frames(frames)
    with torch.no_grad():
        full = model(frames, zeros, frames)
        counts, fired = model.forward_spike_timeseries(frames, zeros, frames)
    expected = full.spikes.sum(dim=(3, 4, 5))
    assert torch.allclose(counts, expected)
    assert float(counts[:, 1].sum()) == 0.0
    assert fired.shape == full.spikes[:, :, 0].shape
    assert bool((fired[:, 1] == False).all())  # noqa: E712
