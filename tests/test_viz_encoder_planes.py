"""Tests for exact-segment three-plane encoder visualizations."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from crossaxial_snn.encoder import IMAGE_SIZE, bresenham_line, encode_window, g_to_pixel
from crossaxial_snn.viz_encoder_planes import (
    LINE_THICKNESS,
    build_plane_segment_frames,
    dilate_binary,
    render_window_visualizations,
)


def test_dilate_thickness_three_symmetric():
    canvas = np.zeros((11, 11), dtype=np.uint8)
    canvas[5, 5] = 1
    out = dilate_binary(canvas, thickness=3)
    # Chebyshev radius 1 around center → 3×3 block
    assert out[4:7, 4:7].sum() == 9
    assert out.sum() == 9
    assert LINE_THICKNESS == 3


def test_exact_frame_matches_encoder_segment_excluding_start():
    # Diagonal move on XY: (0,0)g → (~0.1,0.1)g mapped pixels
    accel = np.zeros((2, 3), dtype=np.float64)
    accel[0] = [0.0, 0.0, 0.0]
    accel[1] = [0.5, 0.5, 0.0]
    frames = build_plane_segment_frames(accel, mode="exact", thickness=1, flip_vertical=False)
    assert frames.shape == (3, 2, IMAGE_SIZE, IMAGE_SIZE)

    # Destination pixel for XY
    x0, y0 = int(g_to_pixel(0.0)), int(g_to_pixel(0.0))
    x1, y1 = int(g_to_pixel(0.5)), int(g_to_pixel(0.5))
    line = bresenham_line(x0, y0, x1, y1)
    expected = set(line[1:])  # exclude start — matches encoder

    # Frame 0: pen placement only
    assert frames[0, 0, y0, x0] == 1
    assert int(frames[0, 0].sum()) == 1

    # Frame 1: exact transition pixels only
    ys, xs = np.where(frames[0, 1] > 0)
    got = set(zip(xs.tolist(), ys.tolist()))
    assert got == expected
    assert (x0, y0) not in got or (x0, y0) == (x1, y1)

    # Encoder events at t=1 for XY match
    events = encode_window(accel)
    ev = events[(events["t"] == 1) & (events["plane"] == 0)]
    enc = set(zip(ev["x"].tolist(), ev["y"].tolist()))
    assert got == enc


def test_accumulated_builds_over_time():
    accel = np.zeros((3, 3), dtype=np.float64)
    accel[0] = [0.0, 0.0, 0.0]
    accel[1] = [0.4, 0.0, 0.0]
    accel[2] = [0.4, 0.4, 0.0]
    exact = build_plane_segment_frames(accel, mode="exact", thickness=1, flip_vertical=False)
    accum = build_plane_segment_frames(accel, mode="accumulated", thickness=1, flip_vertical=False)
    # Accumulated frame t equals OR of exact frames 0..t
    for t in range(3):
        expected = np.any(exact[0, : t + 1] > 0, axis=0).astype(np.uint8)
        assert np.array_equal(accum[0, t], expected)
    assert accum[0, -1].sum() >= exact[0, -1].sum()
    assert accum[0, -1].sum() > accum[0, 0].sum()


def test_all_three_planes_populated_for_3d_motion():
    accel = np.zeros((2, 3), dtype=np.float64)
    accel[0] = [0.0, 0.0, 0.0]
    accel[1] = [0.3, -0.2, 0.4]
    frames = build_plane_segment_frames(accel, mode="exact", thickness=1, flip_vertical=False)
    assert frames[0, 1].sum() > 0  # XY
    assert frames[1, 1].sum() > 0  # YZ
    assert frames[2, 1].sum() > 0  # XZ


def test_flip_vertical_puts_positive_g_toward_image_top():
    canvas = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    # Mark pixel for +G_MAX (maps to IMAGE_SIZE-1) on vertical axis as if unflipped
    y_pos = int(g_to_pixel(2.5))
    y_neg = int(g_to_pixel(-2.5))
    assert y_pos == IMAGE_SIZE - 1
    assert y_neg == 0
    canvas[y_pos, 112] = 1
    flipped = np.flipud(canvas)
    # After flip for display, +g pixel appears at row 0 (top)
    assert flipped[0, 112] == 1


def test_render_window_writes_required_artifacts(tmp_path: Path):
    accel = np.zeros((8, 3), dtype=np.float64)
    t = np.linspace(0, 1, 8)
    accel[:, 0] = 0.2 * np.sin(2 * np.pi * t)
    accel[:, 1] = 0.15 * np.cos(2 * np.pi * t)
    accel[:, 2] = 0.1 * t
    meta = {
        "subject_id": 101,
        "activity_id": 4,
        "activity_name": "walking",
        "sample_rate_hz": 100.0,
        "units": "g",
    }
    out = render_window_visualizations(
        accel,
        tmp_path,
        metadata=meta,
        playback_fps=8.0,
        write_gifs=True,
    )
    required = [
        "gif_exact_3panel.gif",
        "gif_accumulated_3panel.gif",
        "xy_full.png",
        "yz_full.png",
        "xz_full.png",
        "planes_full_3panel.png",
        "timeseries_xyz.png",
        "continuous_trajectories_3panel.png",
        "metadata.json",
    ]
    for name in required:
        assert (tmp_path / name).is_file(), name
    assert out["line_thickness"] == 3
    assert out["exact_input_frame_convention"].startswith("destination_timestep")
    assert out["n_timesteps"] == 8
