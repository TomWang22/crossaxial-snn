"""Path isolation between PAMAP2, MHEALTH, and UCI HAR pilot tracks."""

from __future__ import annotations

from pathlib import Path

import pytest

from crossaxial_snn.paths import (
    DatasetTrack,
    TrackPathError,
    assert_tracks_isolated,
    ensure_track_subdir,
    track_config_root,
    track_docs_root,
    track_output_root,
    track_raw_data_root,
    uci_har_legacy_checkpoint_root,
    uci_har_legacy_results_root,
)


def test_track_roots_are_distinct():
    pamap2 = track_output_root(DatasetTrack.PAMAP2).resolve()
    mhealth = track_output_root(DatasetTrack.MHEALTH).resolve()
    uci = track_output_root(DatasetTrack.UCI_HAR_PILOT).resolve()
    assert pamap2 != mhealth != uci
    assert pamap2.name == "pamap2"
    assert mhealth.name == "mhealth"
    assert uci.name == "uci_har_pilot"


def test_raw_config_docs_roots_separated():
    assert track_raw_data_root(DatasetTrack.PAMAP2).name == "pamap2"
    assert track_raw_data_root(DatasetTrack.MHEALTH).name == "mhealth"
    assert track_config_root(DatasetTrack.PAMAP2).name == "pamap2"
    assert track_config_root(DatasetTrack.MHEALTH).name == "mhealth"
    assert track_docs_root(DatasetTrack.PAMAP2).name == "pamap2"
    assert track_docs_root(DatasetTrack.MHEALTH).name == "mhealth"
    assert track_docs_root(DatasetTrack.UCI_HAR_PILOT).name == "uci_har_week1"


def test_pamap2_cannot_resolve_into_mhealth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Isolation is by resolved path under repo outputs; use real roots.
    mhealth_file = track_output_root(DatasetTrack.MHEALTH) / "verification" / "leak.npz"
    with pytest.raises(TrackPathError):
        assert_tracks_isolated(mhealth_file, DatasetTrack.PAMAP2)


def test_mhealth_cannot_resolve_into_pamap2():
    pamap2_file = track_output_root(DatasetTrack.PAMAP2) / "verification" / "leak.npz"
    with pytest.raises(TrackPathError):
        assert_tracks_isolated(pamap2_file, DatasetTrack.MHEALTH)


def test_pamap2_cannot_write_uci_legacy_stage_a():
    legacy = uci_har_legacy_checkpoint_root() / "fold_02" / "trajectory.pt"
    with pytest.raises(TrackPathError):
        assert_tracks_isolated(legacy, DatasetTrack.PAMAP2)
    legacy_results = uci_har_legacy_results_root() / "fold_02" / "trajectory_score.json"
    with pytest.raises(TrackPathError):
        assert_tracks_isolated(legacy_results, DatasetTrack.MHEALTH)


def test_ensure_track_subdir_stays_inside(tmp_path: Path):
    # Uses real repo outputs/<track>/… — creates verification if needed.
    pamap2_ver = ensure_track_subdir(DatasetTrack.PAMAP2, "verification")
    mhealth_ver = ensure_track_subdir(DatasetTrack.MHEALTH, "verification")
    assert pamap2_ver.resolve().is_relative_to(track_output_root(DatasetTrack.PAMAP2).resolve())
    assert mhealth_ver.resolve().is_relative_to(track_output_root(DatasetTrack.MHEALTH).resolve())
    with pytest.raises(TrackPathError):
        ensure_track_subdir(DatasetTrack.PAMAP2, "..", "mhealth", "verification")
