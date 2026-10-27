"""Tests for sparse event → binary occupancy frame adapter."""

from __future__ import annotations

import numpy as np
import pytest

from crossaxial_snn.encoder import (
    EVENT_DTYPE,
    IMAGE_SIZE,
    PLANE_XY,
    PLANE_XZ,
    PLANE_YZ,
    encode_window,
    g_to_pixel,
)
from crossaxial_snn.events_to_frames import (
    events_batch_to_occupancy_frames,
    events_to_occupancy_frames,
    peak_memory_bytes,
)


def test_stationary_first_sample_only() -> None:
    t_len = 6
    accel = np.full((t_len, 3), 0.0, dtype=np.float64)
    events = encode_window(accel)
    xy, yz, xz = events_to_occupancy_frames(events, t_len)
    for frame in (xy, yz, xz):
        assert frame.shape == (t_len, 1, IMAGE_SIZE, IMAGE_SIZE)
        assert frame.dtype == np.uint8
        origin = int(g_to_pixel(0.0))
        assert frame[0, 0, origin, origin] == 1
        # Later timesteps have no events → all zeros.
        assert np.all(frame[1:] == 0)


def test_empty_events_all_zero() -> None:
    events = np.zeros(0, dtype=EVENT_DTYPE)
    xy, yz, xz = events_to_occupancy_frames(events, t_len=4)
    assert xy.shape == (4, 1, IMAGE_SIZE, IMAGE_SIZE)
    assert np.all(xy == 0) and np.all(yz == 0) and np.all(xz == 0)


def test_indexing_y_row_x_col() -> None:
    # Single synthetic event: plane XY at (x=3, y=5), t=2.
    events = np.zeros(1, dtype=EVENT_DTYPE)
    events[0] = (2, 3, 5, PLANE_XY, 1)
    xy, yz, xz = events_to_occupancy_frames(events, t_len=4, height=8, width=8)
    assert xy.shape == (4, 1, 8, 8)
    assert xy[2, 0, 5, 3] == 1  # [t, c, y, x]
    assert xy.sum() == 1
    assert np.all(yz == 0) and np.all(xz == 0)


def test_binary_or_on_duplicate_hits() -> None:
    events = np.zeros(2, dtype=EVENT_DTYPE)
    events[0] = (1, 2, 2, PLANE_YZ, 1)
    events[1] = (1, 2, 2, PLANE_YZ, 1)
    _xy, yz, _xz = events_to_occupancy_frames(events, t_len=3, height=4, width=4)
    assert yz[1, 0, 2, 2] == 1
    assert int(yz.sum()) == 1


def test_planes_are_separate_streams() -> None:
    accel = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],  # moves X → XY and XZ change; YZ still after t=0
        ],
        dtype=np.float64,
    )
    events = encode_window(accel)
    xy, yz, xz = events_to_occupancy_frames(events, t_len=2)
    assert xy[1].sum() > 0
    assert xz[1].sum() > 0
    assert yz[1].sum() == 0  # no YZ movement events at t=1


def test_batch_shapes() -> None:
    windows = [
        np.zeros((5, 3), dtype=np.float64),
        np.linspace(0, 0.8, 15).reshape(5, 3),
    ]
    events_list = [encode_window(w) for w in windows]
    xy, yz, xz = events_batch_to_occupancy_frames(events_list, t_len=5)
    for frame in (xy, yz, xz):
        assert frame.shape == (2, 5, 1, IMAGE_SIZE, IMAGE_SIZE)
        assert frame.dtype == np.uint8


def test_bool_dtype() -> None:
    events = encode_window(np.zeros((2, 3)))
    xy, _yz, _xz = events_to_occupancy_frames(events, t_len=2, dtype=np.bool_)
    assert xy.dtype == np.bool_
    assert xy[0].any()


def test_out_of_range_t_raises() -> None:
    events = np.zeros(1, dtype=EVENT_DTYPE)
    events[0] = (9, 0, 0, PLANE_XZ, 1)
    with pytest.raises(ValueError, match="t out of range"):
        events_to_occupancy_frames(events, t_len=3, height=4, width=4)


def test_bad_events_dtype_raises() -> None:
    with pytest.raises(TypeError):
        events_to_occupancy_frames(np.zeros(3), t_len=1)


def test_peak_memory_estimate() -> None:
    # B*3*T*H*W for uint8
    assert peak_memory_bytes(2, 10, height=8, width=8) == 2 * 3 * 10 * 8 * 8
    assert peak_memory_bytes(1, 4, height=4, width=4, dtype=np.bool_) == 1 * 3 * 4 * 4 * 4
