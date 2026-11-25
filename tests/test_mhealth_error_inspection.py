"""Protect saved error identities and visual reconstruction, without inference."""

from copy import deepcopy

import numpy as np
import pytest

from crossaxial_snn.datasets.mhealth import MHealthWindow
from crossaxial_snn.mhealth_error_inspection import (
    reconstruct_inputs, select_cases, signal_arrays, validate_report, verify_gif,
)
from crossaxial_snn.viz_planes import build_three_plane_gif


def _example():
    windows, predictions = [], []
    for index, (truth, predicted, fraction) in enumerate([
        (9, 8, 0.95), (9, 8, 1.0), (9, 9, 1.0), (8, 8, 0.8), (8, 8, 1.0),
    ]):
        start = 100 + index * 250
        windows.append(MHealthWindow(10, truth, truth - 1, start, start + 500,
                                     fraction, np.zeros((500, 3), dtype=np.float32)))
        predictions.append({"window_index": index, "window_key": [10, start, start + 500, truth],
                            "true_activity_id": truth, "predicted_activity_id": predicted})
    report = {
        "status": "complete", "final_test_scored": True, "weights_unchanged": True,
        "selection": {"input_mode": "radial_log_mean_xyz",
                      "settings": {"input_gain": 2, "subjects": {"final_test": [10]}}},
        "predictions": predictions,
        "data_identity": {"window_keys": [p["window_key"] for p in predictions]},
    }
    return report, windows


def test_selects_actual_errors_and_pure_controls_without_hiding_mixed_error():
    report, windows = _example()
    cases = select_cases(report, windows)
    assert [w.start_index for _, w, _ in cases] == [350, 600, 1100, 100]
    assert [role for role, _, _ in cases] == [
        "cycling_error", "cycling_correct", "crouching_correct", "cycling_error",
    ]
    assert len({tuple(prediction["window_key"]) for _, _, prediction in cases}) == 4


@pytest.mark.parametrize("corruption", ["status", "index", "truth", "duplicate", "mode"])
def test_rejects_untrustworthy_saved_prediction_identity(corruption):
    report, _ = _example()
    report = deepcopy(report)
    if corruption == "status":
        report["status"] = "running"
    elif corruption == "index":
        report["predictions"][0]["window_index"] = 1
    elif corruption == "truth":
        report["predictions"][0]["true_activity_id"] = 8
    elif corruption == "duplicate":
        report["data_identity"]["window_keys"][1] = report["data_identity"]["window_keys"][0]
    else:
        report["selection"]["input_mode"] = "raw_xyz"
    with pytest.raises(ValueError):
        validate_report(report)


def test_changed_source_window_identity_rejected():
    report, windows = _example()
    with pytest.raises(ValueError, match="loader windows"):
        select_cases(report, windows[1:])


def test_reconstructed_inputs_match_frozen_counts_and_gain_once():
    arrays = {"encoder_coordinates": np.zeros((500, 3))}
    planes = reconstruct_inputs(arrays, {"input_active_pixels": [1, 1, 1]})
    for plane in planes:
        assert plane.shape == (500, 1, 224, 224)
        assert plane[0, 0, 112, 112] == 2
        assert np.count_nonzero(plane) == 1
        assert not plane[1:].any()
    with pytest.raises(ValueError, match="differ from saved"):
        reconstruct_inputs(arrays, {"input_active_pixels": [2, 1, 1]})


def test_missing_filters_are_not_replaced_with_raw_coordinates():
    _, windows = _example()
    with pytest.raises(ValueError, match="filtered components"):
        signal_arrays(windows[0])


def test_gif_readback_checks_real_pixels_orientation_and_half_speed(tmp_path):
    planes = tuple(np.zeros((3, 1, 224, 224), dtype=np.uint8) for _ in range(3))
    for index, plane in enumerate(planes):
        plane[0, 0, 20 + index, 80] = 2
        plane[1, 0, 40, 100 + index] = 2
        plane[2, 0, 120, 30 + index] = 2
    path = tmp_path / "test.gif"
    build_three_plane_gif(*planes, path, mode="exact", playback_fps=25, vmax=2)
    verified = verify_gif(path, planes)
    assert verified["actual_frame_count"] == 3
    assert verified["actual_playback_duration_s"] == 0.12
    wrong = tuple(plane.copy() for plane in planes)
    wrong[0][0, 0, 20, 80] = 0
    with pytest.raises(AssertionError):
        verify_gif(path, wrong)
