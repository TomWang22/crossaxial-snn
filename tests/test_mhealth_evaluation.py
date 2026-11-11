"""Final scoring uses only the frozen selection and never performs updates."""

from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from crossaxial_snn.datasets.mhealth import MHealthWindow
import crossaxial_snn.mhealth_evaluation as evaluation
from crossaxial_snn.mhealth_training import MHealthMeanXYZReadout, fixed_class_metrics
from crossaxial_snn.three_branch import CrossAxialThreeBranch, ThreeBranchConfig


@pytest.fixture
def final_fixture(tmp_path, monkeypatch):
    settings = json.loads((evaluation.track_config_root(evaluation.DatasetTrack.MHEALTH) / "development_v1.json").read_text())
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "development_v1.json").write_text(json.dumps(settings))
    run_dir = tmp_path / "final"
    run_dir.mkdir()
    source = tmp_path / "subject10.log"
    source.write_text("Synthetic final source")
    config = ThreeBranchConfig(out_channels=1, kernel_size=1, stride=1, padding=0, spatial_pool=(1, 1), n_classes=11)
    checkpoint_path = tmp_path / "selected.pt"
    state = {"calls": [], "prepare_calls": 0, "fail_on": None}
    original_models = (CrossAxialThreeBranch, MHealthMeanXYZReadout)

    def write_checkpoint(mode="radial_log_mean_xyz"):
        torch.manual_seed(0)
        model = original_models[mode == "radial_log_mean_xyz"](config)
        with torch.no_grad():
            model.conv.weight.fill_(0.6)
        report = {
            "status": "complete", "development_scored": True, "final_test_scored": False,
            "fit_window_keys": [[1, 0, 500, 1]], "development_window_keys": [[9, 0, 500, 1]],
            "steps": [{}], "development_metrics": fixed_class_metrics([1], [1]),
            "fingerprint": {
                "settings": settings, "model_config": asdict(config), "input_mode": mode,
                "torch_version": str(torch.__version__), "snntorch_version": evaluation.version("snntorch"),
                "code_sha256": {"src/crossaxial_snn/three_branch.py": evaluation._sha256(evaluation.repo_root() / "src/crossaxial_snn/three_branch.py")},
            },
        }
        torch.save({"report": report, "completed_steps": 1, "model_state_dict": model.state_dict()}, checkpoint_path)

    def load(*, subject_ids, filter_signals):
        # Selection must have been written before any final rows are requested.
        report = json.loads((run_dir / "report.json").read_text())
        assert report["selection"]["checkpoint_sha256"] == evaluation._sha256(checkpoint_path)
        assert subject_ids == (10,)
        assert filter_signals is (report["selection"]["input_mode"] != "raw_xyz")
        state["calls"].append(subject_ids)
        windows = tuple(
            MHealthWindow(10, activity, activity - 1, index * 250, index * 250 + 500, 1.0,
                          np.full((500, 3), 0.2 * activity, dtype=np.float32))
            for index, activity in enumerate((1, 2, 3))
        )
        return SimpleNamespace(windows=windows, reports={10: SimpleNamespace(source_path=str(source))})

    def prepare(window, gain, *, raw_xyz):
        state["prepare_calls"] += 1
        if state["prepare_calls"] == state["fail_on"]:
            raise KeyboardInterrupt()
        frame = torch.zeros((1, 4, 1, 3, 3))
        frame[:, :, 0, 1, 1] = gain
        return tuple(frame.clone() for _ in range(3))

    write_checkpoint()
    monkeypatch.setattr(evaluation, "track_config_root", lambda track: config_dir)
    monkeypatch.setattr(evaluation, "ensure_track_subdir", lambda *args: run_dir)
    monkeypatch.setattr(evaluation, "assert_under_track", lambda path, track: Path(path))
    monkeypatch.setattr(evaluation, "load_mhealth", load)
    monkeypatch.setattr(evaluation, "prepare_window", prepare)
    # Any optimizer construction would violate evaluation-only behavior.
    def forbidden(*args, **kwargs):
        raise AssertionError("Final evaluation must not create an optimizer")
    monkeypatch.setattr(torch.optim, "Adam", forbidden)
    return SimpleNamespace(path=checkpoint_path, run_dir=run_dir, state=state, source=source, write_checkpoint=write_checkpoint)


@pytest.mark.parametrize("mode", ["radial_log_mean_xyz", "radial_log", "raw_xyz"])
def test_final_only_frozen_weights_counts_and_idempotence(final_fixture, mode):
    fixture = final_fixture
    fixture.write_checkpoint(mode)
    original_bytes = fixture.path.read_bytes()
    path = evaluation.run_final_evaluation(fixture.path)
    report = json.loads(path.read_text())
    assert fixture.state["calls"] == [(10,)]
    assert report["status"] == "complete" and report["final_test_scored"]
    assert report["weights_unchanged"]
    assert len(report["predictions"]) == 3
    assert report["final_metrics"]["per_class_support"] == [1, 1, 1] + [0] * 8
    assert report["final_activity"]["input_active_pixels_total"] == 36  # 2-valued pixels counted once
    assert report["final_activity"]["input_active_pixels_per_second_total"] == pytest.approx(36 / 30)
    assert (path.parent / "final_confusion_matrix.png").stat().st_size > 0
    # Identical inputs and reset membranes give identical spike counts each window.
    assert report["predictions"][0]["internal_lif_spikes"] == report["predictions"][2]["internal_lif_spikes"]
    assert fixture.path.read_bytes() == original_bytes
    evaluation.run_final_evaluation(fixture.path)
    assert fixture.state["calls"] == [(10,)]
    assert fixture.state["prepare_calls"] == 3


def test_interruption_resumes_without_repeating_saved_windows(final_fixture):
    fixture = final_fixture
    fixture.state["fail_on"] = 2
    with pytest.raises(KeyboardInterrupt):
        evaluation.run_final_evaluation(fixture.path)
    report = json.loads((fixture.run_dir / "report.json").read_text())
    assert report["status"] == "interrupted" and len(report["predictions"]) == 1
    fixture.state["fail_on"] = None
    path = evaluation.run_final_evaluation(fixture.path)
    assert len(json.loads(path.read_text())["predictions"]) == 3
    assert fixture.state["prepare_calls"] == 4  # one interrupted attempt, three successful windows


def test_cannot_replace_selected_checkpoint(final_fixture):
    fixture = final_fixture
    evaluation.run_final_evaluation(fixture.path)
    fixture.write_checkpoint("raw_xyz")
    with pytest.raises(ValueError, match="already frozen"):
        evaluation.run_final_evaluation(fixture.path)
    assert fixture.state["calls"] == [(10,)]


def test_changed_data_rejected_on_resume(final_fixture):
    fixture = final_fixture
    fixture.state["fail_on"] = 2
    with pytest.raises(KeyboardInterrupt):
        evaluation.run_final_evaluation(fixture.path)
    fixture.source.write_text("Changed final source")
    fixture.state["fail_on"] = None
    with pytest.raises(ValueError, match="Final data changed"):
        evaluation.run_final_evaluation(fixture.path)
    assert fixture.state["prepare_calls"] == 2


def test_concurrent_final_run_rejected_before_loading(final_fixture):
    fixture = final_fixture
    with (fixture.run_dir / "run.lock").open("a") as lock:
        evaluation.fcntl.flock(lock, evaluation.fcntl.LOCK_EX | evaluation.fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="already active"):
            evaluation.run_final_evaluation(fixture.path)
    assert fixture.state["calls"] == []


def test_invalid_participant_roles_rejected_before_final_loading(final_fixture):
    fixture = final_fixture
    checkpoint = torch.load(fixture.path, weights_only=True)
    checkpoint["report"]["fit_window_keys"][0][0] = 10
    torch.save(checkpoint, fixture.path)
    with pytest.raises(ValueError, match="participant roles"):
        evaluation.run_final_evaluation(fixture.path)
    assert fixture.state["calls"] == []


def test_activity_units_and_normalizations():
    predictions = [{"input_active_pixels": [500, 1000, 1500], "internal_lif_spikes": [10, 20, 30]}] * 2
    config = ThreeBranchConfig(n_classes=11)
    result = evaluation.activity_summary(predictions, config)
    assert result["processed_window_duration_s"] == 20
    assert result["input_active_pixels_per_second_per_plane"] == [50, 100, 150]
    assert result["input_active_pixels_per_second_total"] == 300
    assert result["internal_lif_spikes_per_second_per_plane"] == [1, 2, 3]
    assert result["internal_lif_spikes_per_second_total"] == 6
    assert result["mean_internal_lif_spikes_per_timestep_per_plane"] == [0.02, 0.04, 0.06]
    neurons = 8 * 56 * 56
    assert result["internal_lif_spikes_per_neuron_hz_all"] == pytest.approx(6 / (3 * neurons))
