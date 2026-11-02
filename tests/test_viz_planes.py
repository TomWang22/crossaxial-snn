"""Smoke test for three-panel GIF builder."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from crossaxial_snn.viz_planes import build_three_plane_gif


def test_exact_gif_frame_count(tmp_path: Path):
    t, h, w = 5, 8, 8
    xy = np.zeros((t, 1, h, w), dtype=np.float64)
    yz = np.zeros_like(xy)
    xz = np.zeros_like(xy)
    xy[2, 0, 3, 3] = 1.0
    path = tmp_path / "planes.gif"
    meta = build_three_plane_gif(xy, yz, xz, path, mode="exact", playback_fps=10.0)
    assert path.is_file()
    assert meta["n_frames"] == 5
    assert meta["playback_fps"] == 10.0
    acc = build_three_plane_gif(
        xy, yz, xz, tmp_path / "acc.gif", mode="accumulated", playback_fps=5.0
    )
    assert acc["mode"] == "accumulated"
    cropped = build_three_plane_gif(
        xy,
        yz,
        xz,
        tmp_path / "crop.gif",
        mode="exact",
        playback_fps=10.0,
        crop_to_content=True,
        panel_scale=0.5,
    )
    assert cropped["n_frames"] == 5
    assert cropped["panel_scale"] == 0.5
