"""Synthetic checks for the Figure 4 cumulative curves."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from crossaxial_snn.encoder import EVENT_DTYPE, PLANE_XY


def _curves():
    path = Path(__file__).resolve().parents[1] / "docs" / "figures" / "make_stage_a_figures.py"
    if not path.is_file():
        pytest.skip(f"figure helper absent: {path}")
    spec = importlib.util.spec_from_file_location("stage_a_figures", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("figure script could not be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.cumulative_raw_and_spatial_pixels


def test_spatial_pixel_curve_is_not_an_occupancy_voxel_count() -> None:
    curves = _curves()
    events = np.array(
        [
            (0, 4, 8, PLANE_XY, 1),
            (1, 5, 8, PLANE_XY, 1),
            (2, 4, 8, PLANE_XY, 1),
        ],
        dtype=EVENT_DTYPE,
    )
    raw, spatial = curves(events, PLANE_XY, 3)
    assert list(raw) == [1.0, 2.0, 3.0]
    assert list(spatial) == [1.0, 2.0, 2.0]
    occupancy_voxels = 3
    assert spatial[-1] != occupancy_voxels
