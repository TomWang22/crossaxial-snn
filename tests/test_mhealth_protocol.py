"""Physical signal, provenance and isolation checks for versioned preparation."""

from pathlib import Path

import numpy as np
import pytest

from crossaxial_snn.datasets import mhealth_protocol as protocol
from crossaxial_snn.datasets.mhealth import STANDARD_GRAVITY_MS2, load_mhealth
from crossaxial_snn.datasets.mhealth_protocol import (
    MHealthPreprocessingSpec, load_mhealth_protocol, preprocess_recording,
)


def _rows(n=1200, activity=1):
    rows = np.zeros((n, 24))
    rows[:, :3] = 1000  # An incorrect chest sensor choice must be obvious.
    rows[:, 14:17] = np.array([1, -2, 3]) * STANDARD_GRAVITY_MS2
    rows[:, 17:20] = 1e6  # Gyroscope must not be selected.
    rows[:, 23] = activity
    return rows


def _write(root, rows, subject=1):
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"mHealth_subject{subject}.log"
    np.savetxt(path, rows)
    return path


@pytest.mark.parametrize("rate", [0, 29, 30.0, True, "30", 100])
def test_unsupported_or_ambiguous_rates_rejected(rate):
    with pytest.raises(ValueError, match="30 or 50"):
        MHealthPreprocessingSpec(rate)


def test_spec_preserves_physical_durations_and_original_label_policy():
    spec = MHealthPreprocessingSpec()
    assert (spec.window_samples, spec.hop_samples, spec.edge_trim_samples) == (300, 150, 60)
    assert spec.window_samples / spec.target_rate_hz == 10
    assert spec.hop_samples / spec.target_rate_hz == 5
    assert spec.edge_trim_samples / spec.target_rate_hz == 2
    assert spec.to_dict()["label_policy"]["source_min_activity_samples"] == 350
    assert spec.to_dict()["resampling"]["padtype"] == "line"


def test_original_sensor_units_and_fixed_classes(tmp_path):
    _write(tmp_path, _rows())
    dataset = load_mhealth_protocol(tmp_path, subject_ids=(1,))
    assert dataset.filtered and dataset.spec.target_rate_hz == 30
    assert dataset.label_to_index == dict(zip(range(1, 12), range(11)))
    assert dataset.index_to_label[10] == 11
    assert dataset.windows[0].acceleration_g.dtype == np.float32
    # Accumulate the diagnostic DC estimate in float64; stored signals remain
    # float32, and their phase ripple must not be confused with summation error.
    np.testing.assert_allclose(dataset.windows[0].acceleration_g.mean(axis=0, dtype=np.float64),
                               [1, -2, 3], atol=2e-6)
    for window in dataset.windows:
        assert window.acceleration_g.shape == window.bandpass_g.shape == window.lowpass_g.shape == (300, 3)


@pytest.mark.parametrize("n", [699, 700, 701, 1199, 1200, 1201, 1249])
def test_original_grid_and_right_trim_are_authoritative_even_with_rounding(tmp_path, n):
    _write(tmp_path, _rows(n))
    old = load_mhealth(tmp_path)
    new = load_mhealth_protocol(tmp_path, subject_ids=(1,))
    assert [w.source_window_key for w in new.windows] == [
        [w.subject_id, w.start_index, w.end_index, w.activity_id] for w in old.windows
    ]
    assert new.reports[1].n_processed_rows == (n * 3 + 4) // 5
    for window in new.windows:
        assert window.source_start_index >= 100
        assert window.source_end_index <= n - 100
        assert window.processed_start_index * 5 == window.source_start_index * 3
        assert window.processed_end_index * 5 == window.source_end_index * 3
        assert window.duration_s == window.end_time_s - window.start_time_s == 10
    # n=699 and n=700 both round to 420 output rows. Only n=700 permits
    # a native 500-sample window with at least 100 source samples of right trim.
    if n == 699:
        assert not new.windows
    if n == 700:
        assert (new.windows[0].processed_start_index, new.windows[0].processed_end_index) == (60, 360)


@pytest.mark.parametrize("minority", [0, 12])
@pytest.mark.parametrize("count", [349, 350, 500])
def test_majority_threshold_is_on_original_labels_including_0_and_12(tmp_path, minority, count):
    rows = _rows(700)
    rows[100:600, 23] = minority
    rows[100:100 + count, 23] = 1
    _write(tmp_path, rows)
    dataset = load_mhealth_protocol(tmp_path, subject_ids=(1,))
    assert len(dataset.windows) == int(count >= 350)
    if dataset.windows:
        assert dataset.windows[0].label_fraction == count / 500


def test_labels_are_not_resampled_even_when_nearest_labels_would_reject_window(tmp_path):
    rows = _rows(700)
    rows[100:600, 23] = 0
    nearest = np.floor(np.arange(300) * 5 / 3 + 0.5).astype(int)
    omitted = np.setdiff1d(np.arange(500), nearest)
    ones = np.concatenate((omitted, nearest[:150]))  # 350 native, only 150 target-nearest labels.
    rows[100 + ones, 23] = 1
    assert np.count_nonzero(rows[100 + nearest, 23] == 1) == 150
    _write(tmp_path, rows)
    window, = load_mhealth_protocol(tmp_path, subject_ids=(1,)).windows
    assert window.activity_id == 1 and window.label_fraction == 0.7


@pytest.mark.parametrize("bad", [np.nan, np.inf, 1.5, -1, 13])
def test_invalid_labels_rejected_before_signal_operations(tmp_path, monkeypatch, bad):
    rows = _rows(700)
    rows[0, 23] = bad
    _write(tmp_path, rows)
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid labels reached signal preprocessing")
    monkeypatch.setattr(protocol, "preprocess_recording", forbidden)
    with pytest.raises(ValueError, match="activity labels"):
        load_mhealth_protocol(tmp_path, subject_ids=(1,))


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nonfinite_xyz_outside_accepted_window_rejected_before_resampling(tmp_path, monkeypatch, bad):
    rows = _rows(700)
    rows[0, 14] = bad
    _write(tmp_path, rows)
    def forbidden(*args, **kwargs):
        pytest.fail("Non-finite input reached resampling")
    monkeypatch.setattr(protocol, "resample_poly", forbidden)
    with pytest.raises(ValueError, match="finite XYZ"):
        load_mhealth_protocol(tmp_path, subject_ids=(1,), filter_signals=False)


def test_antialias_preserves_3hz_timing_and_rejects_20hz_alias_at_10hz():
    source_time = np.arange(5000) / 50
    acceleration = np.column_stack((
        1 + np.sin(2 * np.pi * 3 * source_time) + np.sin(2 * np.pi * 20 * source_time),
        np.zeros(5000), np.zeros(5000),
    )) * STANDARD_GRAVITY_MS2
    result, _, _ = preprocess_recording(acceleration, MHealthPreprocessingSpec(), filter_signals=False)
    time = np.arange(len(result)) / 30
    middle = slice(300, -300)
    expected = 1 + np.sin(2 * np.pi * 3 * time)
    assert np.sqrt(np.mean((result[middle, 0] - expected[middle]) ** 2)) < 0.005
    residual = result[middle, 0] - expected[middle]
    alias_amplitude = abs(2 * np.mean(residual * np.sin(2 * np.pi * 10 * time[middle])))
    assert alias_amplitude < 0.005
    np.testing.assert_array_equal(result[:, 1:], 0)


def test_filters_use_physical_30hz_passband_and_preserve_slow_gravity():
    source_time = np.arange(5000) / 50
    acceleration = np.column_stack((
        1 + np.sin(2 * np.pi * 3 * source_time),
        np.sin(2 * np.pi * 11 * source_time), np.zeros(5000),
    )) * STANDARD_GRAVITY_MS2
    raw, bandpass, lowpass = preprocess_recording(acceleration, MHealthPreprocessingSpec())
    time = np.arange(len(raw)) / 30
    middle = slice(300, -300)
    expected = np.sin(2 * np.pi * 3 * time)
    assert np.sqrt(np.mean((bandpass[middle, 0] - expected[middle]) ** 2)) < 0.01
    np.testing.assert_allclose(lowpass[middle, 0], 1, atol=0.001)
    near_high_amplitude = 2 * np.mean(bandpass[middle, 1] * np.sin(2 * np.pi * 11 * time[middle]))
    assert 0.9 < near_high_amplitude < 1.05
    np.testing.assert_array_equal(bandpass[:, 2], 0)


def test_each_full_recording_is_resampled_before_filtering_at_target_rate(tmp_path, monkeypatch):
    _write(tmp_path, _rows(), subject=1)
    _write(tmp_path, _rows(1450, activity=2), subject=2)
    calls = []
    real_resample, real_filter = protocol.resample_poly, protocol.filter_full_signal
    def resample_spy(x, *args, **kwargs):
        calls.append(("resample", x.shape))
        return real_resample(x, *args, **kwargs)
    def filter_spy(x, low, high, fs, order):
        calls.append(("filter", x.shape, fs))
        return real_filter(x, low, high, fs, order)
    monkeypatch.setattr(protocol, "resample_poly", resample_spy)
    monkeypatch.setattr(protocol, "filter_full_signal", filter_spy)
    dataset = load_mhealth_protocol(tmp_path, subject_ids=(2, 1))
    assert calls == [("resample", (1200, 3)), ("filter", (720, 3), 30),
                     ("resample", (1450, 3)), ("filter", (870, 3), 30)]
    assert list(dataset.reports) == [1, 2]
    for window in dataset.windows:
        assert window.activity_id == window.subject_id


def test_50hz_reference_is_bitwise_legacy_for_raw_and_filtered_arrays(tmp_path):
    rows = _rows()
    rows[:, 14:17] += np.random.default_rng(11).normal(size=(1200, 3))
    _write(tmp_path, rows)
    old = load_mhealth(tmp_path, filter_signals=True)
    new = load_mhealth_protocol(tmp_path, subject_ids=(1,), spec=MHealthPreprocessingSpec(50))
    for original, prepared in zip(old.windows, new.windows):
        assert prepared.source_window_key == [original.subject_id, original.start_index,
                                              original.end_index, original.activity_id]
        for name in ("acceleration_g", "bandpass_g", "lowpass_g"):
            np.testing.assert_array_equal(getattr(prepared, name), getattr(original, name))


def test_explicit_selection_never_opens_other_subject_recordings(tmp_path, monkeypatch):
    path = _write(tmp_path, _rows(700), subject=1)
    (tmp_path / "mHealth_subject2.log").write_text("Unselected data must never be parsed.\n")
    opened = []
    real_load = protocol.np.loadtxt
    def load_spy(file, *args, **kwargs):
        opened.append(Path(file))
        return real_load(file, *args, **kwargs)
    monkeypatch.setattr(protocol.np, "loadtxt", load_spy)
    dataset = load_mhealth_protocol(tmp_path, subject_ids=(1,))
    assert opened == [path] and list(dataset.reports) == [1]
    assert all(w.subject_id == 1 for w in dataset.windows)


@pytest.mark.parametrize("subjects", [(), (1, 1), (0,), (11,), (True,), (1.0,)])
def test_invalid_or_implicit_subject_roles_rejected(tmp_path, subjects):
    with pytest.raises(ValueError, match="Explicit unique"):
        load_mhealth_protocol(tmp_path, subject_ids=subjects)


def test_short_recordings_cannot_combine_into_a_window(tmp_path):
    _write(tmp_path, _rows(450), subject=1)
    _write(tmp_path, _rows(450), subject=2)
    dataset = load_mhealth_protocol(tmp_path, subject_ids=(1, 2))
    assert not dataset.windows
    assert all(r.candidate_windows == 0 for r in dataset.reports.values())


def test_file_changed_during_read_is_rejected_before_preprocessing(tmp_path, monkeypatch):
    path = _write(tmp_path, _rows(700))
    real_load = protocol.np.loadtxt
    def changing_load(file, *args, **kwargs):
        rows = real_load(file, *args, **kwargs)
        Path(file).write_text("changed\n")
        return rows
    monkeypatch.setattr(protocol.np, "loadtxt", changing_load)
    with pytest.raises(ValueError, match="changed while being read"):
        load_mhealth_protocol(tmp_path, subject_ids=(1,))


@pytest.mark.parametrize("shape", [(0, 3), (1, 3), (500, 4)])
def test_invalid_xyz_shape_rejected(shape):
    with pytest.raises(ValueError, match="shape"):
        preprocess_recording(np.zeros(shape), MHealthPreprocessingSpec())


def test_insufficient_processed_filter_padding_rejected():
    with pytest.raises(ValueError, match="27 processed samples"):
        preprocess_recording(np.zeros((40, 3)), MHealthPreprocessingSpec())
