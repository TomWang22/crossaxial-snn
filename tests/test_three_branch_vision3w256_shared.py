"""Vision3w256: 256² input, channels 64/128/256 ≫ 8, F=49152."""

from __future__ import annotations

import torch

from crossaxial_snn.three_branch_vision3w256_shared import (
    VISION3W256_CHANNELS,
    VISION3W256_POOL_NAME,
    VISION3W256_SPATIAL_POOL,
    CrossAxialThreeBranchVision3w256,
    Vision3w256Config,
    describe_vision3w256,
)


def test_map_sizes_256() -> None:
    cfg = Vision3w256Config(image_size=256)
    assert cfg.map_sizes() == (128, 64, 32)
    assert cfg.spatial_map() == 32


def test_channels_much_greater_than_8() -> None:
    assert VISION3W256_CHANNELS == (64, 128, 256)
    assert all(c > 8 for c in VISION3W256_CHANNELS)


def test_feature_count_49152() -> None:
    model = CrossAxialThreeBranchVision3w256()
    assert model.feature_count() == 3 * 4 * 256 * 4 * 4
    assert model.feature_count() == 49152


def test_one_shared_conv_stack() -> None:
    model = CrossAxialThreeBranchVision3w256()
    assert isinstance(model.shared_conv, torch.nn.Sequential)
    convs = [m for m in model.shared_conv.modules() if isinstance(m, torch.nn.Conv2d)]
    assert len(convs) == 3
    assert [c.out_channels for c in convs] == [64, 128, 256]
    assert model.xy is not model.yz and model.yz is not model.xz


def test_named_pool_locked() -> None:
    cfg = Vision3w256Config()
    assert cfg.pool_name == VISION3W256_POOL_NAME
    assert cfg.spatial_pool == VISION3W256_SPATIAL_POOL


def test_forward_logits_shape_256() -> None:
    model = CrossAxialThreeBranchVision3w256()
    t = 4
    xy = torch.zeros(1, t, 1, 256, 256)
    xy[..., 120:128, 120:128] = 2.0
    out = model(xy, xy.clone(), xy.clone())
    assert out.logits.shape == (1, 8)
    assert out.features.shape == (1, 49152)


def test_grad_checkpoint_train_backward() -> None:
    model = CrossAxialThreeBranchVision3w256(
        Vision3w256Config(grad_checkpoint=True)
    )
    model.train()
    t = 4
    xy = torch.zeros(1, t, 1, 256, 256)
    xy[..., 120:128, 120:128] = 2.0
    out = model(xy, xy.clone(), xy.clone())
    loss = out.logits.sum()
    loss.backward()
    assert model.shared_conv[0].weight.grad is not None
    assert model.readout.weight.grad is not None


def test_grad_checkpoint_off_matches_shape() -> None:
    model = CrossAxialThreeBranchVision3w256(
        Vision3w256Config(grad_checkpoint=False)
    )
    model.train()
    t = 3
    xy = torch.zeros(1, t, 1, 256, 256)
    xy[..., 100:108, 100:108] = 2.0
    out = model(xy, xy.clone(), xy.clone())
    assert out.logits.shape == (1, 8)


def test_describe_filters() -> None:
    info = describe_vision3w256()
    assert info["image_size"] == 256
    assert info["feature_count"] == 49152
    assert [f["n_filters"] for f in info["filters_per_layer"]] == [64, 128, 256]
    assert info["shared_across_planes"] is True
    assert info["grad_checkpoint"] is True
