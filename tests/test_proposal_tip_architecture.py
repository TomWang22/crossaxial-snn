"""Proposal tip Fold-1: in_channels=1, tip shape (T,1,H,W), no 6ch packing."""

from __future__ import annotations

import numpy as np

from crossaxial_snn.encoder import encode_window
from crossaxial_snn.events_to_frames import events_to_occupancy_frames
from crossaxial_snn.three_branch_vision3w256_shared import (
    CrossAxialThreeBranchVision3w256,
    Vision3w256Config,
)


def test_proposal_tip_occupancy_is_one_channel_per_plane():
    accel = np.zeros((8, 3), dtype=np.float32)
    accel[:, 0] = np.linspace(-0.5, 0.5, 8)
    accel[:, 1] = np.linspace(0.2, -0.2, 8)
    accel[:, 2] = 1.0
    ev = encode_window(accel, image_size=256, persistent_tip=True)
    xy, yz, xz = events_to_occupancy_frames(ev, accel.shape[0], height=256, width=256)
    for arr in (xy, yz, xz):
        assert arr.shape == (8, 1, 256, 256)
        assert set(np.unique(arr)).issubset({0, 1})


def test_vision3w256_stem_in_channels_is_one():
    cfg = Vision3w256Config(n_classes=8, image_size=256, in_channels=1)
    assert cfg.in_channels == 1
    model = CrossAxialThreeBranchVision3w256(cfg)
    # First conv must accept a single tip channel (proposal), not 6ch gload.
    first = model.shared_conv[0]
    assert first.in_channels == 1
    assert first.out_channels == 64
