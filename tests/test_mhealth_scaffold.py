"""MHEALTH scaffold must fail honestly without data."""

from __future__ import annotations

import pytest

from crossaxial_snn.datasets.mhealth import (
    MHealthDataError,
    load_mhealth,
    mhealth_track_layout,
    resolve_mhealth_root,
)
from crossaxial_snn.paths import DatasetTrack, track_output_root


def test_mhealth_missing_or_empty_raises():
    with pytest.raises(MHealthDataError):
        load_mhealth()
    # Root may exist as empty README folder.
    with pytest.raises(MHealthDataError):
        resolve_mhealth_root()


def test_mhealth_layout_exclusive_from_pamap2():
    layout = mhealth_track_layout()
    assert layout.output_root.resolve() == track_output_root(DatasetTrack.MHEALTH).resolve()
    assert layout.verification_root.is_dir()
    assert layout.experiments_root.is_dir()
    assert "pamap2" not in layout.output_root.parts[-1:]
    assert layout.raw_root.name == "mhealth"
