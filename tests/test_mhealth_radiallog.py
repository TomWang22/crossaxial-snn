"""Hand-checked radial-log coordinates and exact event-frame regression."""

import numpy as np
import pytest

from crossaxial_snn import encode_window, events_to_occupancy_frames
from crossaxial_snn.datasets.mhealth_signal_processing import radial_log_with_gravity


def test_zero_dynamic_signal_preserves_lowpass_without_nan():
    lowpass = np.array([[0.2, -1, 0.3], [0.4, 0.5, 0.6]])
    np.testing.assert_array_equal(radial_log_with_gravity(np.zeros((2, 3)), lowpass), lowpass)


def test_hand_checked_radius_direction_and_lowpass_addition():
    bandpass = np.array([[3, 4, 0], [-6, -8, 0], [0.1, 0, 0], [1, 0, 0]])
    lowpass = np.tile([0, 0, 1], (4, 1))
    expected = np.array([
        [0.6, 0.8, 1],
        [-0.6, -0.8, 1],
        [np.log(2) / np.log(51), 0, 1],
        [np.log(11) / np.log(51), 0, 1],
    ])
    result = radial_log_with_gravity(bandpass, lowpass)
    np.testing.assert_allclose(result, expected, atol=1e-14)
    assert result[2, 0] > bandpass[2, 0]
    np.testing.assert_array_equal(bandpass[0], [3, 4, 0])


def test_direction_cutoff_matches_advisor_strict_greater_than():
    bandpass = np.array([[1e-9, 0, 0], [1e-8, 0, 0], [2e-8, 0, 0]])
    result = radial_log_with_gravity(bandpass, np.zeros_like(bandpass))
    np.testing.assert_array_equal(result[:2], 0)
    assert result[2, 0] > 0


@pytest.mark.parametrize("bandpass, lowpass", [
    (np.zeros((3, 2)), np.zeros((3, 2))),
    (np.zeros((3, 3)), np.zeros((2, 3))),
    (np.full((3, 3), np.nan), np.zeros((3, 3))),
    (np.zeros((3, 3)), np.full((3, 3), np.inf)),
])
def test_invalid_components_rejected(bandpass, lowpass):
    with pytest.raises(ValueError):
        radial_log_with_gravity(bandpass, lowpass)


def test_exact_radiallog_rasters_have_no_accumulation_and_gain_is_after_encode(tmp_path):
    bandpass = np.array([[0, 0, 0], [5, 0, 0], [5, 0, 0], [0, 0, 0]])
    coords = radial_log_with_gravity(bandpass, np.zeros_like(bandpass))
    xy, yz, xz = events_to_occupancy_frames(encode_window(coords), t_len=4)
    expected_xy = np.zeros((4, 1, 224, 224), dtype=np.uint8)
    expected_xy[0, 0, 112, 112] = 1
    expected_xy[1, 0, 112, 113:157] = 1
    expected_xy[3, 0, 112, 112:156] = 1
    expected_yz = np.zeros_like(expected_xy)
    expected_yz[0, 0, 112, 112] = 1
    np.testing.assert_array_equal(xy, expected_xy)
    np.testing.assert_array_equal(xz, expected_xy)
    np.testing.assert_array_equal(yz, expected_yz)
    path = tmp_path / "inputs.npz"
    np.savez_compressed(path, xy=xy * np.uint8(2), yz=yz * np.uint8(2), xz=xz * np.uint8(2))
    with np.load(path) as saved:
        np.testing.assert_array_equal(saved["xy"].astype(np.float32), expected_xy * 2.0)
        assert not saved["xy"][2].any()
        assert np.count_nonzero(saved["xy"]) == 89
