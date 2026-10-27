"""Synthetic unit tests for the cross-axial trajectory encoder."""

from __future__ import annotations

import numpy as np
import pytest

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


def _stationary(t: int, value: float = 0.0) -> np.ndarray:
    return np.full((t, 3), value, dtype=np.float64)


def test_g_to_pixel_edges_and_center() -> None:
    assert int(g_to_pixel(-G_MAX)) == 0
    assert int(g_to_pixel(G_MAX)) == IMAGE_SIZE - 1
    # 0 g → round(0.5 * 223) = round(111.5) = 112 under np.rint
    assert int(g_to_pixel(0.0)) == 112


def test_g_to_pixel_clips_outside_range() -> None:
    assert int(g_to_pixel(-10.0)) == 0
    assert int(g_to_pixel(10.0)) == IMAGE_SIZE - 1
    assert int(g_to_pixel(-G_MAX - 0.01)) == 0
    assert int(g_to_pixel(G_MAX + 0.01)) == IMAGE_SIZE - 1


def test_bresenham_includes_endpoints_and_zero_length() -> None:
    line = bresenham_line(0, 0, 3, 0)
    assert line[0] == (0, 0)
    assert line[-1] == (3, 0)
    assert len(line) == 4
    assert bresenham_line(5, 7, 5, 7) == [(5, 7)]


def test_stationary_only_first_sample_events() -> None:
    accel = _stationary(8, value=0.0)
    events = encode_window(accel)
    # One first-sample event per plane; no further events while still.
    assert events.shape == (3,)
    assert set(events["t"].tolist()) == {0}
    assert set(events["plane"].tolist()) == {PLANE_XY, PLANE_YZ, PLANE_XZ}
    assert np.all(events["p"] == 1)


def test_zero_length_move_emits_nothing_after_first() -> None:
    # Explicit two-sample still window.
    accel = np.array([[0.1, -0.2, 0.3], [0.1, -0.2, 0.3]], dtype=np.float64)
    events = encode_window(accel)
    assert events.shape == (3,)
    assert np.all(events["t"] == 0)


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
    events_b = encode_window(window_b)

    assert events_b.shape == (3,)
    assert np.all(events_b["t"] == 0)
    origin = int(g_to_pixel(0.0))
    for plane in (PLANE_XY, PLANE_YZ, PLANE_XZ):
        e = events_for_plane(events_b, plane)[0]
        assert int(e["x"]) == origin
        assert int(e["y"]) == origin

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
