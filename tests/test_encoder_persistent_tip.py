"""Persistent gravity pen tip: still frames must stay occupied."""

from __future__ import annotations

import numpy as np

from crossaxial_snn.encoder import PLANE_XY, PLANE_XZ, PLANE_YZ, encode_window, g_to_pixel
from crossaxial_snn.events_to_frames import events_to_occupancy_frames


def test_constant_accel_emits_tip_every_timestep() -> None:
    # Gravity-like still vector (non-zero); tip must light every t.
    accel = np.tile(np.array([[0.1, -0.2, 0.9]], dtype=np.float64), (10, 1))
    events = encode_window(accel, persistent_tip=True)
    for plane in (PLANE_XY, PLANE_YZ, PLANE_XZ):
        for t in range(10):
            hit = events[(events["plane"] == plane) & (events["t"] == t)]
            assert hit.shape[0] >= 1, f"missing tip plane={plane} t={t}"


def test_still_segment_keeps_occupancy_after_motion() -> None:
    move = np.linspace(0.0, 0.8, 5)
    still = np.full(5, 0.8)
    x = np.concatenate([move, still])
    accel = np.stack([x, np.zeros_like(x), np.full_like(x, 0.9)], axis=1)
    events = encode_window(accel, persistent_tip=True)
    xy, _yz, _xz = events_to_occupancy_frames(events, accel.shape[0])
    tip_u = int(g_to_pixel(0.8))
    tip_v = int(g_to_pixel(0.0))
    for t in range(5, 10):
        assert xy[t, 0, tip_v, tip_u] == 1


def test_zero_length_two_sample_emits_tip_on_both() -> None:
    accel = np.array([[0.1, -0.2, 0.3], [0.1, -0.2, 0.3]], dtype=np.float64)
    events = encode_window(accel, persistent_tip=True)
    assert set(events["t"].tolist()) == {0, 1}
    assert events.shape[0] == 6  # 3 planes × 2 timesteps
