"""Synthetic unit tests for the cross-axial trajectory encoder."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from crossaxial_snn.delta_encoding import DELTA_EVENT_ROW, encode_delta_window
from crossaxial_snn.encoder import (
    EVENT_DTYPE,
    G_MAX,
    IMAGE_SIZE,
    PLANE_XY,
    PLANE_XZ,
    PLANE_YZ,
    bresenham_line,
    encode_window,
    events_for_plane,
    g_to_pixel,
)
from crossaxial_snn.events_to_frames import events_to_occupancy_frames
from crossaxial_snn.uci_har_calibration import apply_occupancy_gain


def _stationary(t: int, value: float = 0.0) -> np.ndarray:
    return np.full((t, 3), value, dtype=np.float64)


def _mapping_expression(g: float) -> float:
    clipped = float(np.clip(np.float64(g), -G_MAX, G_MAX))
    return (clipped + G_MAX) / (2.0 * G_MAX) * (IMAGE_SIZE - 1)


def test_g_to_pixel_matches_clip_rint_formula() -> None:
    for g in (-2.5, -1.25, 0.0, 0.2, 1.7, 2.5, -3.0, 4.0):
        expected = int(np.rint(_mapping_expression(g)))
        assert int(g_to_pixel(g)) == int(np.clip(expected, 0, IMAGE_SIZE - 1))


def test_g_to_pixel_edges_and_center() -> None:
    assert int(g_to_pixel(-G_MAX)) == 0
    assert int(g_to_pixel(G_MAX)) == IMAGE_SIZE - 1
    # 0 g → round(0.5 * 223) = round(111.5) = 112 under np.rint
    assert int(g_to_pixel(0.0)) == 112


def test_g_to_pixel_half_pixel_uses_round_half_to_even() -> None:
    """np.rint sends an exact *.5 expression to the even integer.

    This input evaluates to 22.5. Floor-plus-half sends it to 23.
    """
    g = -1.9955156950672646
    expression = _mapping_expression(g)
    assert expression == pytest.approx(22.5)
    assert int(g_to_pixel(g)) == 22
    assert int(np.floor(expression + 0.5)) == 23


def test_g_to_pixel_clips_outside_range() -> None:
    assert int(g_to_pixel(-10.0)) == 0
    assert int(g_to_pixel(10.0)) == IMAGE_SIZE - 1
    assert int(g_to_pixel(-G_MAX - 0.01)) == 0
    assert int(g_to_pixel(G_MAX + 0.01)) == IMAGE_SIZE - 1


def test_bresenham_cardinal_diagonal_steep_and_shallow() -> None:
    assert bresenham_line(0, 0, 4, 0) == [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]
    assert bresenham_line(0, 0, 0, 3) == [(0, 0), (0, 1), (0, 2), (0, 3)]
    assert bresenham_line(0, 0, 4, 4) == [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)]
    assert bresenham_line(0, 0, 5, 2) == [
        (0, 0),
        (1, 0),
        (2, 1),
        (3, 1),
        (4, 2),
        (5, 2),
    ]
    assert bresenham_line(0, 0, 2, 5) == [
        (0, 0),
        (0, 1),
        (1, 2),
        (1, 3),
        (2, 4),
        (2, 5),
    ]
    assert bresenham_line(3, 3, 3, 3) == [(3, 3)]


def test_bresenham_includes_endpoints_and_zero_length() -> None:
    line = bresenham_line(0, 0, 3, 0)
    assert line[0] == (0, 0)
    assert line[-1] == (3, 0)
    assert len(line) == 4
    assert bresenham_line(5, 7, 5, 7) == [(5, 7)]


def test_stationary_persistent_tip_every_timestep() -> None:
    accel = _stationary(8, value=0.0)
    events = encode_window(accel, persistent_tip=True)
    # Persistent tip: one event per plane per timestep while still.
    assert events.shape == (24,)  # 8 × 3
    assert set(events["t"].tolist()) == set(range(8))
    assert set(events["plane"].tolist()) == {PLANE_XY, PLANE_YZ, PLANE_XZ}
    assert np.all(events["p"] == 1)


def test_zero_length_move_emits_persistent_tip() -> None:
    # Explicit two-sample still window — tip on both samples.
    accel = np.array([[0.1, -0.2, 0.3], [0.1, -0.2, 0.3]], dtype=np.float64)
    events = encode_window(accel, persistent_tip=True)
    assert events.shape == (6,)
    assert set(events["t"].tolist()) == {0, 1}


def test_coordinate_revisits_emit_again() -> None:
    # Move away from origin pixel then return (same pixel at later t).
    origin = 0.0
    away = 0.5  # enough to change pixel from center for ±2.5g / 224
    accel = np.array(
        [
            [origin, origin, origin],
            [away, origin, origin],
            [origin, origin, origin],
        ],
        dtype=np.float64,
    )
    events = encode_window(accel)
    xy = events_for_plane(events, PLANE_XY)
    # First-sample event at t=0.
    assert np.any(xy["t"] == 0)
    # Later revisit of the start pixel should appear at t=2 (end of return).
    start_xy = (int(g_to_pixel(origin)), int(g_to_pixel(origin)))
    revisits = xy[(xy["t"] == 2) & (xy["x"] == start_xy[0]) & (xy["y"] == start_xy[1])]
    assert revisits.shape[0] >= 1
    # Distinct event rows at different times for that pixel.
    same_pixel = xy[(xy["x"] == start_xy[0]) & (xy["y"] == start_xy[1])]
    assert same_pixel.shape[0] >= 2
    assert len(set(same_pixel["t"].tolist())) >= 2


def test_clipping_maps_beyond_range_to_edge() -> None:
    accel = np.array([[-10.0, 10.0, 0.0]], dtype=np.float64)
    events = encode_window(accel)
    xy = events_for_plane(events, PLANE_XY)[0]
    # X→u clipped to 0, Y→v clipped to IMAGE_SIZE-1
    assert int(xy["x"]) == 0
    assert int(xy["y"]) == IMAGE_SIZE - 1
    yz = events_for_plane(events, PLANE_YZ)[0]
    # Y→u edge max, Z→v center-ish (0 g)
    assert int(yz["x"]) == IMAGE_SIZE - 1
    assert int(yz["y"]) == int(g_to_pixel(0.0))
    xz = events_for_plane(events, PLANE_XZ)[0]
    assert int(xz["x"]) == 0
    assert int(xz["y"]) == int(g_to_pixel(0.0))


def test_segment_excludes_start_includes_end() -> None:
    # Horizontal move on X only: XY and XZ change; YZ still after first sample.
    x0, x1 = 0.0, 1.0
    accel = np.array(
        [
            [x0, 0.0, 0.0],
            [x1, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    u0 = int(g_to_pixel(x0))
    u1 = int(g_to_pixel(x1))
    v = int(g_to_pixel(0.0))
    assert u1 != u0

    events = encode_window(accel)
    xy = events_for_plane(events, PLANE_XY)

    # First-sample event at start.
    first = xy[xy["t"] == 0]
    assert first.shape == (1,)
    assert (int(first[0]["x"]), int(first[0]["y"])) == (u0, v)

    # Move events at t=1: Bresenham path without start; must include end.
    move = xy[xy["t"] == 1]
    assert move.shape[0] >= 1
    coords = [(int(e["x"]), int(e["y"])) for e in move]
    assert (u0, v) not in coords
    assert (u1, v) in coords

    full = bresenham_line(u0, v, u1, v)
    assert coords == full[1:]


def test_independent_windows_reset_pen() -> None:
    # Window A ends far from origin; window B starts at origin and must
    # emit a first-sample event there (reset), not continue from A's pen.
    far = 1.0
    window_a = np.array(
        [
            [0.0, 0.0, 0.0],
            [far, far, far],
        ],
        dtype=np.float64,
    )
    window_b = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    events_a = encode_window(window_a)
    events_b = encode_window(window_b, persistent_tip=True)

    # Persistent tip: still window B emits tip at t=0 and t=1 (3 planes × 2).
    assert events_b.shape == (6,)
    assert set(events_b["t"].tolist()) == {0, 1}
    origin = int(g_to_pixel(0.0))
    for plane in (PLANE_XY, PLANE_YZ, PLANE_XZ):
        e0 = events_for_plane(events_b, plane)
        assert e0.shape[0] == 2
        assert int(e0[0]["x"]) == origin and int(e0[0]["y"]) == origin

    # Sanity: A produced movement events beyond the three first-sample ones.
    assert events_a.shape[0] > 3


def test_empty_window() -> None:
    events = encode_window(np.zeros((0, 3), dtype=np.float64))
    assert events.dtype == EVENT_DTYPE
    assert events.shape == (0,)


def test_bad_shape_raises() -> None:
    with pytest.raises(ValueError):
        encode_window(np.zeros((4, 2)))
    with pytest.raises(ValueError):
        encode_window(np.zeros((3,)))


def test_event_dtype_and_polarity() -> None:
    events = encode_window(_stationary(1))
    assert events.dtype == EVENT_DTYPE
    assert list(events.dtype.names) == ["t", "x", "y", "plane", "p"]
    assert np.all(events["p"] == 1)


def test_nan_raises_clear_error() -> None:
    accel = _stationary(4)
    accel[2, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        encode_window(accel)


def test_inf_raises_clear_error() -> None:
    accel = _stationary(3)
    accel[0, 0] = np.inf
    with pytest.raises(ValueError, match="Inf"):
        encode_window(accel)
    accel[0, 0] = -np.inf
    with pytest.raises(ValueError, match="Inf"):
        encode_window(accel)


def test_repeated_coordinate_merges_in_occupancy_and_gain_follows() -> None:
    events = np.array(
        [(4, 10, 20, PLANE_XY, 1), (4, 10, 20, PLANE_XY, 1)],
        dtype=EVENT_DTYPE,
    )
    frames = events_to_occupancy_frames(events, t_len=5, height=32, width=32)
    assert int(frames[0].sum()) == 1
    assert int(events.shape[0]) == 2
    gained = apply_occupancy_gain(
        tuple(torch.as_tensor(plane, dtype=torch.float32).unsqueeze(0) for plane in frames),
        4.0,
    )
    assert float(gained[0][0, 4, 0, 20, 10]) == 4.0
    assert float(gained[1].sum()) == 0.0


def test_delta_threshold_equality_and_fixed_row_are_not_trajectory_events() -> None:
    signal = np.zeros((4, 3), dtype=np.float64)
    signal[1:, 0] = 0.05
    signal[3, 1] = 0.04
    events = encode_delta_window(signal, 0.05)
    assert events.shape == (1,)
    assert int(events[0]["t"]) == 1
    assert int(events[0]["plane"]) == 0
    assert int(events[0]["y"]) == DELTA_EVENT_ROW
    assert int(events[0]["x"]) == int(g_to_pixel(0.05))
    trajectory = encode_window(signal)
    assert int(trajectory.shape[0]) != int(events.shape[0])
    assert set(int(plane) for plane in trajectory["plane"]) == {PLANE_XY, PLANE_YZ, PLANE_XZ}


def test_sample_index_timing_t_in_range() -> None:
    """``t`` is the sample index on [0, T-1], not wall-clock time."""
    t_len = 5
    accel = np.zeros((t_len, 3), dtype=np.float64)
    accel[:, 0] = np.linspace(0.0, 1.0, t_len)
    events = encode_window(accel)
    assert events.shape[0] > 0
    assert int(events["t"].min()) >= 0
    assert int(events["t"].max()) <= t_len - 1
    # Movement events exist at the last sample index.
    assert np.any(events["t"] == t_len - 1)


def test_event_ordering_t_then_plane_then_path() -> None:
    """Chronological by t, then plane id, then Bresenham path order."""
    accel = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.8, 0.4, -0.3],
            [-0.2, 0.6, 0.5],
        ],
        dtype=np.float64,
    )
    events = encode_window(accel)
    # Non-decreasing t.
    assert np.all(np.diff(events["t"].astype(np.int64)) >= 0)
    # Within each t, plane ids are non-decreasing.
    for t in np.unique(events["t"]):
        planes = events[events["t"] == t]["plane"].astype(np.int64)
        assert np.all(np.diff(planes) >= 0)
    # Within one plane+t segment, path matches Bresenham excluding start.
    t = 1
    xy = events_for_plane(events, PLANE_XY)
    move = xy[xy["t"] == t]
    u0 = int(g_to_pixel(accel[0, 0]))
    v0 = int(g_to_pixel(accel[0, 1]))
    u1 = int(g_to_pixel(accel[1, 0]))
    v1 = int(g_to_pixel(accel[1, 1]))
    expected = bresenham_line(u0, v0, u1, v1)[1:]
    got = [(int(e["x"]), int(e["y"])) for e in move]
    assert got == expected
