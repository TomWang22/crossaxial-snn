import numpy as np
import pytest

from crossaxial_snn import encode_window, events_to_occupancy_frames
from crossaxial_snn.mhealth_encoding import encode_mhealth_inputs


def test_one_pixel_matches_legacy_after_gain():
    coordinates = np.random.default_rng(7).uniform(-3, 3, (20, 3))
    expected = events_to_occupancy_frames(encode_window(coordinates), len(coordinates))
    for actual, plane in zip(encode_mhealth_inputs(coordinates), expected):
        np.testing.assert_array_equal(actual, plane * 2)
        assert actual.dtype == np.uint8


def test_three_pixel_marks_all_planes_at_center_and_clipped_edges():
    coordinates = np.array([[0.0, 0.0, 0.0]])
    for plane in encode_mhealth_inputs(coordinates, marker_size=3):
        assert np.count_nonzero(plane) == 9
        np.testing.assert_array_equal(plane[0, 0, 111:114, 111:114], 2)
    coordinates = np.array([[-3.0, 3.0, 0.0]])
    xy, yz, xz = encode_mhealth_inputs(coordinates, marker_size=3)
    for plane, region, count in (
        (xy, xy[0, 0, -2:, :2], 4),
        (yz, yz[0, 0, 111:114, -2:], 6),
        (xz, xz[0, 0, 111:114, :2], 6),
    ):
        assert np.count_nonzero(plane) == count
        np.testing.assert_array_equal(region, 2)


def test_overlapping_stamps_keep_binary_gain_and_do_not_fill_stationary_steps():
    coordinates = np.array([[0, 0, 0], [0.1, 0, 0], [0.1, 0, 0]])
    xy, yz, xz = encode_mhealth_inputs(coordinates, marker_size=3)
    for plane in (xy, xz):
        # Events x=113..116 overlap after stamping. The union has 6×3 cells.
        assert np.count_nonzero(plane[1]) == 18
        np.testing.assert_array_equal(plane[1, 0, 111:114, 112:118], 2)
        assert not plane[2].any()
    assert not yz[1:].any()


@pytest.mark.parametrize("size", [0, 2, 5, True])
def test_undefined_marker_sizes_rejected(size):
    with pytest.raises(ValueError, match="marker size"):
        encode_mhealth_inputs(np.zeros((1, 3)), marker_size=size)
