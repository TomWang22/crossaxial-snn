"""Synthetic pilot checks; no real recordings or full-size training are used."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from crossaxial_snn.datasets.mhealth import MHealthWindow
import crossaxial_snn.mhealth_pilot as pilot
from crossaxial_snn.three_branch import CrossAxialThreeBranch, ThreeBranchConfig


@pytest.fixture
def settings():
    path = Path(pilot.__file__).resolve().parents[2] / "configs/mhealth/development_v1.json"
    return json.loads(path.read_text())


def _window(activity, *, start=100, purity=1.0, subject=1, length=500):
    zeros = np.zeros((length, 3), dtype=np.float32)
    return MHealthWindow(
        subject_id=subject, activity_id=activity, class_index=activity - 1,
        start_index=start, end_index=start + length, label_fraction=purity,
        acceleration_g=zeros, bandpass_g=zeros.copy(), lowpass_g=zeros.copy(),
    )


def _tiny_model(classes=11):
    config = ThreeBranchConfig(
        out_channels=1, kernel_size=1, stride=1, padding=0,
        spatial_pool=(1, 1), n_classes=classes, share_conv=True,
    )
    model = CrossAxialThreeBranch(config)
    with torch.no_grad():
        model.conv.weight.fill_(0.6)
    return model


def _tiny_frames():
    frame = torch.zeros((1, 4, 1, 3, 3))
    frame[:, :, 0, 1, 1] = 2
    return tuple(frame.clone() for _ in range(3))


def _assert_tree_equal(left, right):
    if torch.is_tensor(left):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_tree_equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for first, second in zip(left, right):
            _assert_tree_equal(first, second)
    else:
        assert left == right


def test_valid_split(settings):
    pilot.validate_settings(settings)


@pytest.mark.parametrize("bad_fit, bad_development, bad_final", [
    ([1, 2, 3, 4, 5, 6, 7, 8, 9], [9], [10]),
    ([1, 2, 3, 4, 5, 6, 7], [9], [10]),
    (list(range(1, 10)), [], [10]),
])
def test_split_overlap_missing_or_empty_rejected(settings, bad_fit, bad_development, bad_final):
    settings["subjects"] = {
        "fit": bad_fit, "development": bad_development, "final_test": bad_final,
    }
    with pytest.raises(ValueError, match="split role"):
        pilot.validate_settings(settings)


@pytest.mark.parametrize("held_out", [9, 10])
def test_pilot_subject_must_be_fit_participant(settings, held_out):
    settings["pilot_subject"] = held_out
    with pytest.raises(ValueError, match="fit split"):
        pilot.validate_settings(settings)


def test_selects_first_pure_window_in_requested_activity_order():
    mixed = _window(1, start=100, purity=0.7)
    first_four = _window(4, start=350)
    first_one = _window(1, start=600)
    second_one = _window(1, start=850)
    windows = (mixed, first_four, first_one, second_one)
    selected = pilot.select_pilot_windows(windows, (1, 4))
    assert selected[0] is first_one
    assert selected[1] is first_four
    with pytest.raises(ValueError, match="pure-label"):
        pilot.select_pilot_windows((mixed,), (1,))


def test_prepare_window_applies_gain_after_radial_log_and_rasterization():
    bandpass = np.array([[0, 0, 0], [5, 0, 0], [5, 0, 0], [0, 0, 0]], dtype=float)
    window = MHealthWindow(
        subject_id=1, activity_id=1, class_index=0,
        start_index=100, end_index=104, label_fraction=1.0,
        acceleration_g=np.zeros_like(bandpass),
        bandpass_g=bandpass, lowpass_g=np.zeros_like(bandpass),
    )
    xy, yz, xz = pilot.prepare_window(window, 2.0)
    expected_xy = torch.zeros((1, 4, 1, 224, 224))
    expected_xy[0, 0, 0, 112, 112] = 2
    expected_xy[0, 1, 0, 112, 113:157] = 2
    expected_xy[0, 3, 0, 112, 112:156] = 2
    expected_yz = torch.zeros_like(expected_xy)
    expected_yz[0, 0, 0, 112, 112] = 2
    torch.testing.assert_close(xy, expected_xy, rtol=0, atol=0)
    torch.testing.assert_close(xz, expected_xy, rtol=0, atol=0)
    torch.testing.assert_close(yz, expected_yz, rtol=0, atol=0)
    assert xy.dtype == torch.float32
    np.testing.assert_array_equal(window.bandpass_g, bandpass)


def test_checkpoint_roundtrip_restores_adam_rng_and_next_update(tmp_path):
    torch.manual_seed(17)
    original = _tiny_model()
    optimizer = torch.optim.Adam(original.parameters(), lr=0.001)
    pilot._fit_window(original, optimizer, _tiny_frames(), 0)
    checkpoint = tmp_path / "checkpoint.pt"
    pilot.save_checkpoint(checkpoint, original, optimizer, {"steps": [{"step": 1}]})
    saved = torch.load(checkpoint, weights_only=True)
    assert saved["completed_steps"] == 1
    assert not checkpoint.with_suffix(".pt.tmp").exists()
    _assert_tree_equal(saved["model_state_dict"], original.state_dict())
    _assert_tree_equal(saved["optimizer_state_dict"], optimizer.state_dict())
    torch.testing.assert_close(saved["torch_rng_state"], torch.get_rng_state(), rtol=0, atol=0)

    expected_random = torch.rand(5)
    expected_loss = pilot._fit_window(original, optimizer, _tiny_frames(), 3)
    restored = _tiny_model()
    restored.load_state_dict(saved["model_state_dict"])
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=0.001)
    restored_optimizer.load_state_dict(saved["optimizer_state_dict"])
    torch.set_rng_state(saved["torch_rng_state"])
    torch.testing.assert_close(torch.rand(5), expected_random, rtol=0, atol=0)
    actual_loss = pilot._fit_window(restored, restored_optimizer, _tiny_frames(), 3)
    assert actual_loss == expected_loss
    _assert_tree_equal(restored.state_dict(), original.state_dict())
    _assert_tree_equal(restored_optimizer.state_dict(), optimizer.state_dict())


@pytest.fixture
def synthetic_run(tmp_path, monkeypatch, settings):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    config_path = config_dir / "development_v1.json"
    config_path.write_text(json.dumps(settings))
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    source = tmp_path / "synthetic_subject1.log"
    source.write_text("Synthetic provenance fixture, not a real recording.\n")
    windows = tuple(_window(activity) for activity in settings["pilot_activity_ids"])
    calls = []
    state = {"updates": 0, "elapsed": 0.0, "late_limit": None}

    def load_only_fit_subject(**kwargs):
        calls.append(kwargs)
        assert kwargs == {"subject_ids": (1,), "filter_signals": True}
        return SimpleNamespace(windows=windows, reports={1: SimpleNamespace(source_path=str(source))})

    original_fit = pilot._fit_window

    def tiny_fit(model, optimizer, frames, label):
        loss = original_fit(model, optimizer, frames, label)
        state["updates"] += 1
        state["elapsed"] += 1
        if state["late_limit"] == "time" and state["updates"] == 4:
            state["elapsed"] = settings["max_pilot_elapsed_s"] + 1
        return loss

    def peak_rss():
        if state["late_limit"] == "memory" and state["updates"] == 4:
            return int((settings["max_pilot_peak_rss_gib"] + 1) * 1024**3)
        return 100 * 1024**2

    monkeypatch.setattr(pilot, "track_config_root", lambda track: config_dir)
    monkeypatch.setattr(pilot, "ensure_track_subdir", lambda *args: runs_dir)
    monkeypatch.setattr(pilot, "load_mhealth", load_only_fit_subject)
    monkeypatch.setattr(pilot, "CrossAxialThreeBranch", lambda config: _tiny_model(config.n_classes))
    monkeypatch.setattr(pilot, "prepare_window", lambda window, gain: _tiny_frames())
    monkeypatch.setattr(pilot, "_fit_window", tiny_fit)
    monkeypatch.setattr(pilot, "perf_counter", lambda: state["elapsed"])
    monkeypatch.setattr(pilot, "_ru_maxrss_bytes", peak_rss)
    return SimpleNamespace(runs_dir=runs_dir, calls=calls, state=state)


def test_orchestration_loads_only_fit_subject_and_preserves_each_run(synthetic_run):
    first_path = pilot.run_pilot()
    first_bytes = first_path.read_bytes()
    second_path = pilot.run_pilot()
    assert first_path.parent != second_path.parent
    assert first_path.read_bytes() == first_bytes
    assert synthetic_run.calls == [{"subject_ids": (1,), "filter_signals": True}] * 2
    assert synthetic_run.state["updates"] == 8
    for report_path in (first_path, second_path):
        report = json.loads(report_path.read_text())
        checkpoint = torch.load(report_path.parent / "checkpoint.pt", weights_only=True)
        assert report["status"] == checkpoint["report"]["status"] == "complete"
        assert len(report["steps"]) == checkpoint["completed_steps"] == 4
        assert report["loaded_subject_ids"] == [1]
        assert not report["development_scored"] and not report["final_test_scored"]
        assert [step["activity_id"] for step in report["steps"]] == [1, 4, 7, 11]
        assert report["conv_weight_change_l1"] > 0
        assert report["readout_weight_change_l1"] > 0


@pytest.mark.parametrize("limit", ["time", "memory"])
def test_last_step_limit_is_reported_as_failed(synthetic_run, limit):
    synthetic_run.state["late_limit"] = limit
    with pytest.raises(RuntimeError, match="budget"):
        pilot.run_pilot()
    assert synthetic_run.state["updates"] == 4
    report_path, = synthetic_run.runs_dir.glob("*/report.json")
    report = json.loads(report_path.read_text())
    assert report["status"] == "failed"
    assert "budget" in report["error"]
    assert not report["development_scored"] and not report["final_test_scored"]


def test_training_failure_keeps_last_successful_checkpoint(synthetic_run, monkeypatch):
    real_tiny_fit = pilot._fit_window

    def fail_second_step(*args):
        if synthetic_run.state["updates"] == 1:
            raise ValueError("Synthetic non-finite gradient failure")
        return real_tiny_fit(*args)

    monkeypatch.setattr(pilot, "_fit_window", fail_second_step)
    with pytest.raises(ValueError, match="Synthetic"):
        pilot.run_pilot()
    report_path, = synthetic_run.runs_dir.glob("*/report.json")
    report = json.loads(report_path.read_text())
    checkpoint = torch.load(report_path.parent / "checkpoint.pt", weights_only=True)
    assert report["status"] == "failed"
    assert len(report["steps"]) == checkpoint["completed_steps"] == 1
    assert "Synthetic" in report["error"]
