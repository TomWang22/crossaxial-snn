"""Filter frequency behavior and per-recording integration checks."""

import numpy as np
import pytest

from crossaxial_snn.datasets.mhealth import STANDARD_GRAVITY_MS2, load_mhealth
from crossaxial_snn.datasets.mhealth_signal_processing import filter_mhealth_recording


def test_constant_gravity_preserved_in_lowpass_and_removed_from_bandpass():
    acceleration = np.tile([0.0, -1.0, 0.5], (2000, 1))
    bandpass, lowpass = filter_mhealth_recording(acceleration)
    np.testing.assert_allclose(lowpass, acceleration, atol=1e-8)
    np.testing.assert_allclose(bandpass, 0, atol=1e-8)


def test_dynamic_passband_retains_timing_and_rejects_high_frequency_noise():
    time = np.arange(5000) / 50
    dynamic = np.sin(2 * np.pi * 3 * time)
    noise = np.sin(2 * np.pi * 20 * time)
    acceleration = np.column_stack((1 + dynamic + noise, np.zeros_like(time), np.zeros_like(time)))
    bandpass, lowpass = filter_mhealth_recording(acceleration)
    middle = slice(500, -500)
    assert np.sqrt(np.mean((bandpass[middle, 0] - dynamic[middle]) ** 2)) < 0.01
    np.testing.assert_allclose(lowpass[middle, 0], 1, atol=0.001)
    np.testing.assert_array_equal(bandpass[:, 1:], 0)
    np.testing.assert_array_equal(lowpass[:, 1:], 0)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nonfinite_recording_rejected_before_filtering(bad):
    acceleration = np.zeros((500, 3))
    acceleration[200, 0] = bad
    with pytest.raises(ValueError, match="finite"):
        filter_mhealth_recording(acceleration)


@pytest.mark.parametrize("shape", [(500, 4), (27, 3)])
def test_invalid_shape_or_insufficient_padding_rejected(shape):
    with pytest.raises(ValueError):
        filter_mhealth_recording(np.zeros(shape))


def test_loader_filters_whole_subject_before_slicing_and_preserves_raw(tmp_path):
    rng = np.random.default_rng(7)
    for subject in (1, 2):
        rows = np.zeros((1200, 24))
        rows[:, 14:17] = (subject + rng.normal(size=(1200, 3))) * STANDARD_GRAVITY_MS2
        rows[:, 23] = subject
        np.savetxt(tmp_path / f"mHealth_subject{subject}.log", rows)

    raw = load_mhealth(tmp_path)
    filtered = load_mhealth(tmp_path, filter_signals=True)
    assert filtered.filtered and not raw.filtered
    assert len(raw.windows) == len(filtered.windows) == 6
    for subject in (1, 2):
        source = np.loadtxt(tmp_path / f"mHealth_subject{subject}.log")
        raw_g = (source[:, 14:17] / STANDARD_GRAVITY_MS2).astype(np.float32)
        full_bandpass, full_lowpass = filter_mhealth_recording(raw_g)
        for window in filtered.windows:
            if window.subject_id == subject:
                sl = slice(window.start_index, window.end_index)
                np.testing.assert_array_equal(window.bandpass_g, full_bandpass[sl])
                np.testing.assert_array_equal(window.lowpass_g, full_lowpass[sl])
    for original, processed in zip(raw.windows, filtered.windows):
        assert (original.subject_id, original.start_index, original.activity_id) == (
            processed.subject_id, processed.start_index, processed.activity_id
        )
        np.testing.assert_array_equal(original.acceleration_g, processed.acceleration_g)
        assert original.bandpass_g is original.lowpass_g is None
