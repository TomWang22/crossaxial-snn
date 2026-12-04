"""Synthetic schema and boundary checks for the raw MHEALTH loader."""

from pathlib import Path

import numpy as np
import pytest

from crossaxial_snn.datasets.mhealth import (
    MHealthDataError,
    STANDARD_GRAVITY_MS2,
    load_mhealth,
)


def _recording(n_rows=700):
    rows = np.zeros((n_rows, 24))
    rows[:, :3] = 1000  # Chest acceleration must not be selected.
    rows[:, 14:17] = np.array([1.0, -2.0, 3.0]) * STANDARD_GRAVITY_MS2
    rows[:, 17:20] = 1e6  # Gyroscope must not be selected.
    rows[:, 23] = 1
    return rows


def _write(root, rows, subject=1):
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"mHealth_subject{subject}.log"
    np.savetxt(path, rows)
    return path


def test_original_columns_units_and_fixed_mapping(tmp_path: Path):
    _write(tmp_path, _recording())
    dataset = load_mhealth(tmp_path)
    window, = dataset.windows
    np.testing.assert_allclose(window.acceleration_g, np.tile([1, -2, 3], (500, 1)))
    assert window.acceleration_g.dtype == np.float32
    assert window.class_index == 0
    assert dataset.label_to_index == dict(zip(range(1, 12), range(11)))
    assert dataset.index_to_label[10] == 11


def test_half_open_grid_includes_original_trim_offset_and_last_full_window(tmp_path: Path):
    rows = _recording(1200)
    rows[:, 14] = np.arange(1200) * STANDARD_GRAVITY_MS2
    _write(tmp_path, rows)
    dataset = load_mhealth(tmp_path)
    assert [(w.start_index, w.end_index) for w in dataset.windows] == [
        (100, 600), (350, 850), (600, 1100)
    ]
    np.testing.assert_allclose(dataset.windows[-1].acceleration_g[:, 0], np.arange(600, 1100))
    report = dataset.reports[1]
    assert report.candidate_windows == 3
    assert report.rejected_nonfinite == report.rejected_label_policy == report.retained_mixed == 0


@pytest.mark.parametrize("activity_samples, expected", [(349, 0), (350, 1), (500, 1)])
def test_majority_boundary_uses_all_500_rows(tmp_path: Path, activity_samples, expected):
    rows = _recording()
    rows[100:600, 23] = 0
    rows[100:100 + activity_samples, 23] = 1
    _write(tmp_path, rows)
    dataset = load_mhealth(tmp_path)
    assert len(dataset.windows) == expected
    assert dataset.reports[1].rejected_label_policy == 1 - expected
    if expected:
        assert dataset.windows[0].label_fraction == activity_samples / 500
        assert dataset.reports[1].retained_mixed == (activity_samples < 500)


@pytest.mark.parametrize("excluded", [0, 12])
def test_pure_excluded_activity_rejected(tmp_path: Path, excluded):
    rows = _recording()
    rows[:, 23] = excluded
    _write(tmp_path, rows)
    assert not load_mhealth(tmp_path).windows


def test_activity_12_counts_in_denominator_of_accepted_window(tmp_path: Path):
    rows = _recording()
    rows[100:250, 23] = 12
    _write(tmp_path, rows)
    window, = load_mhealth(tmp_path).windows
    assert window.activity_id == 1
    assert window.label_fraction == 0.7


@pytest.mark.parametrize("bad_value", [np.nan, np.inf])
def test_nonfinite_xyz_rejects_affected_windows_without_stitching(tmp_path: Path, bad_value):
    rows = _recording(1200)
    rows[400, 15] = bad_value
    _write(tmp_path, rows)
    dataset = load_mhealth(tmp_path)
    window, = dataset.windows
    assert window.start_index == 600
    assert dataset.reports[1].rejected_nonfinite == 2


@pytest.mark.parametrize("bad_label", [np.nan, 1.5, 13])
def test_invalid_labels_are_not_interpolated_or_truncated(tmp_path: Path, bad_label):
    rows = _recording()
    rows[150, 23] = bad_label
    _write(tmp_path, rows)
    with pytest.raises(ValueError, match="label|activity"):
        load_mhealth(tmp_path)


def test_subjects_are_separate_sorted_and_selectable(tmp_path: Path):
    _write(tmp_path, _recording(), subject=2)
    _write(tmp_path, _recording(), subject=1)
    dataset = load_mhealth(tmp_path)
    assert [w.subject_id for w in dataset.windows] == [1, 2]
    assert [w.subject_id for w in load_mhealth(tmp_path, subject_ids=(2,)).windows] == [2]
    with pytest.raises(MHealthDataError):
        load_mhealth(tmp_path, subject_ids=(3,))


def test_short_subjects_never_combine_into_a_window(tmp_path: Path):
    _write(tmp_path, _recording(450), subject=1)
    _write(tmp_path, _recording(450), subject=2)
    dataset = load_mhealth(tmp_path)
    assert not dataset.windows
    assert all(report.candidate_windows == 0 for report in dataset.reports.values())


def test_duplicate_subject_rejected(tmp_path: Path):
    _write(tmp_path, _recording())
    _write(tmp_path / "copy", _recording())
    with pytest.raises(ValueError, match="Duplicate"):
        load_mhealth(tmp_path)


def test_prepended_timestamp_is_not_silently_accepted(tmp_path: Path):
    rows = np.column_stack((np.arange(700) / 50, _recording()))
    _write(tmp_path, rows)
    with pytest.raises(ValueError, match="24 columns"):
        load_mhealth(tmp_path)
