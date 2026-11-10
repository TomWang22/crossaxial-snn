"""Synthetic one-epoch orchestration, split isolation and exact continuation."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from crossaxial_snn.datasets.mhealth import MHealthWindow
import crossaxial_snn.mhealth_training as training
from crossaxial_snn.three_branch import CrossAxialThreeBranch, ThreeBranchConfig


def test_fixed_class_macro_f1_includes_all_eleven_classes():
    result = training.fixed_class_metrics([1, 2], [1, 1])
    assert result["accuracy"] == 0.5
    assert result["macro_f1"] == pytest.approx((2 / 3) / 11)
    assert result["per_class_support"] == [1, 1] + [0] * 9
    assert result["confusion_matrix"][1][0] == 1
    assert len(result["per_class_f1"]) == 11


@pytest.mark.parametrize("truths,predictions", [([], []), ([1], []), ([12], [1]), ([1], [0])])
def test_invalid_metric_inputs_rejected(truths, predictions):
    with pytest.raises(ValueError):
        training.fixed_class_metrics(truths, predictions)


@pytest.fixture
def synthetic_epoch(tmp_path, monkeypatch):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    actual = Path(training.__file__).resolve().parents[2] / "configs/mhealth"
    for name in ("development_v1.json", "one_epoch_v1.json"):
        content = json.loads((actual / name).read_text())
        if name == "one_epoch_v1.json":
            content["checkpoint_every_windows"] = 2
        (config_dir / name).write_text(json.dumps(content))
    runs = tmp_path / "runs"
    runs.mkdir()
    sources = {}
    for subject in range(1, 10):
        source = tmp_path / f"subject{subject}.log"
        source.write_text(f"Synthetic fixture {subject}")
        sources[subject] = source
    calls = []
    filter_modes = []
    state = {"updates": 0, "fail_on_update": None, "score_calls": 0, "fail_on_score": None}

    def window(subject, activity):
        samples = np.full((500, 3), activity, dtype=np.float32)
        return MHealthWindow(subject, activity, activity - 1, activity * 250, activity * 250 + 500, 1.0, samples)

    def load_dataset(*, subject_ids, filter_signals):
        calls.append(subject_ids)
        filter_modes.append(filter_signals)
        assert subject_ids in (tuple(range(1, 9)), (9,))
        windows = tuple(window(1, activity) for activity in (1, 2, 3, 4))
        if subject_ids == (9,):
            windows = (window(9, 1), window(9, 2))
        return SimpleNamespace(
            windows=windows,
            reports={subject: SimpleNamespace(source_path=str(sources[subject])) for subject in subject_ids},
        )

    def tiny_model(config, model_class=CrossAxialThreeBranch):
        model = model_class(ThreeBranchConfig(
            out_channels=1, kernel_size=1, stride=1, padding=0,
            spatial_pool=(1, 1), n_classes=config.n_classes,
        ))
        with torch.no_grad():
            model.conv.weight.fill_(0.6)
        return model

    def prepare(window, gain, *, raw_xyz):
        assert raw_xyz is not filter_modes[-1]
        if window.subject_id == 9:
            state["score_calls"] += 1
            if state["score_calls"] == state["fail_on_score"]:
                raise RuntimeError("Synthetic evaluation interruption")
        frame = torch.zeros((1, 4, 1, 3, 3))
        frame[:, :, 0, 1, 1] = gain
        return tuple(frame.clone() for _ in range(3))

    original_fit = training._fit_window

    def update(*args):
        if state["updates"] + 1 == state["fail_on_update"]:
            raise KeyboardInterrupt()
        loss = original_fit(*args)
        state["updates"] += 1
        return loss

    monkeypatch.setattr(training, "track_config_root", lambda track: config_dir)
    monkeypatch.setattr(training, "ensure_track_subdir", lambda *args: runs)
    monkeypatch.setattr(training, "assert_under_track", lambda path, track: Path(path))
    monkeypatch.setattr(training, "load_mhealth", load_dataset)
    monkeypatch.setattr(training, "CrossAxialThreeBranch", tiny_model)
    mean_xyz_model = training.MHealthMeanXYZReadout
    monkeypatch.setattr(training, "MHealthMeanXYZReadout", lambda config: tiny_model(config, mean_xyz_model))
    monkeypatch.setattr(training, "prepare_window", prepare)
    monkeypatch.setattr(training, "_fit_window", update)
    monkeypatch.setattr(training, "_ru_maxrss_bytes", lambda: 100 * 1024**2)
    return SimpleNamespace(runs=runs, calls=calls, filter_modes=filter_modes, state=state, config=config_dir, sources=sources)


def _checkpoint(report_path):
    return torch.load(report_path.parent / "checkpoint.pt", weights_only=True)


def test_epoch_scores_only_development_and_complete_run_is_idempotent(synthetic_epoch):
    path = training.run_epoch()
    result = json.loads(path.read_text())
    assert result["status"] == "complete"
    assert len(result["steps"]) == 4
    assert len(result["development_predictions"]) == 2
    assert result["development_scored"] and not result["final_test_scored"]
    assert synthetic_epoch.calls == [tuple(range(1, 9)), (9,)]
    assert synthetic_epoch.filter_modes == [True, True]
    assert synthetic_epoch.state["updates"] == 4
    assert len(result["development_metrics"]["confusion_matrix"]) == 11
    assert result["development_activity"]["processed_window_duration_s"] == 20
    training.run_epoch(path.parent)
    assert synthetic_epoch.state["updates"] == 4
    assert synthetic_epoch.calls[-1] == tuple(range(1, 9))


def test_raw_epoch_uses_raw_fit_and_development_and_resumes_in_same_mode(synthetic_epoch):
    synthetic_epoch.state["fail_on_update"] = 3
    with pytest.raises(KeyboardInterrupt):
        training.run_epoch(raw_xyz=True)
    run_dir, = synthetic_epoch.runs.glob("epoch1_raw_xyz_*")
    with pytest.raises(ValueError, match="Input mode"):
        training.run_epoch(run_dir)
    synthetic_epoch.state["fail_on_update"] = None
    path = training.run_epoch(run_dir, raw_xyz=True)
    report = json.loads(path.read_text())
    assert report["fingerprint"]["input_mode"] == "raw_xyz"
    assert synthetic_epoch.calls[-2:] == [tuple(range(1, 9)), (9,)]
    assert synthetic_epoch.filter_modes[-2:] == [False, False]
    assert report["status"] == "complete"
    assert synthetic_epoch.state["updates"] == 4


def test_mean_xyz_readout_is_trained_and_used_for_development(synthetic_epoch):
    path = training.run_epoch(mean_xyz=True)
    report = json.loads(path.read_text())
    assert report["fingerprint"]["input_mode"] == "radial_log_mean_xyz"
    assert synthetic_epoch.filter_modes == [True, True]
    assert report["development_scored"] and not report["final_test_scored"]
    assert torch.count_nonzero(_checkpoint(path)["model_state_dict"]["xyz_readout.weight"]) > 0


def test_resume_matches_uninterrupted_optimizer_and_weights(synthetic_epoch):
    baseline_path = training.run_epoch()
    baseline = _checkpoint(baseline_path)
    synthetic_epoch.state["updates"] = 0
    synthetic_epoch.state["fail_on_update"] = 3
    with pytest.raises(KeyboardInterrupt):
        training.run_epoch()
    interrupted_path = next(p for p in synthetic_epoch.runs.glob("*/report.json") if p != baseline_path)
    assert json.loads(interrupted_path.read_text())["status"] == "interrupted"
    assert _checkpoint(interrupted_path)["completed_steps"] == 2
    synthetic_epoch.state["fail_on_update"] = None
    training.run_epoch(interrupted_path.parent)
    resumed = _checkpoint(interrupted_path)
    assert resumed["completed_steps"] == baseline["completed_steps"] == 4
    for key in baseline["model_state_dict"]:
        torch.testing.assert_close(resumed["model_state_dict"][key], baseline["model_state_dict"][key], rtol=0, atol=0)
    for key, values in baseline["optimizer_state_dict"]["state"].items():
        for name, value in values.items():
            torch.testing.assert_close(resumed["optimizer_state_dict"]["state"][key][name], value, rtol=0, atol=0)
    assert resumed["report"]["development_metrics"] == baseline["report"]["development_metrics"]


def test_resuming_evaluation_does_not_repeat_training(synthetic_epoch):
    synthetic_epoch.state["fail_on_score"] = 2
    with pytest.raises(RuntimeError, match="evaluation interruption"):
        training.run_epoch()
    path, = synthetic_epoch.runs.glob("*/report.json")
    assert _checkpoint(path)["completed_steps"] == 4
    synthetic_epoch.state["fail_on_score"] = None
    training.run_epoch(path.parent)
    assert synthetic_epoch.state["updates"] == 4
    assert json.loads(path.read_text())["status"] == "complete"


def test_changed_fit_source_rejected_before_resume_updates(synthetic_epoch):
    path = training.run_epoch()
    synthetic_epoch.sources[1].write_text("Changed source fixture")
    with pytest.raises(ValueError, match="changed"):
        training.run_epoch(path.parent)
    assert synthetic_epoch.state["updates"] == 4


def test_concurrent_resume_rejected(synthetic_epoch):
    path = training.run_epoch()
    with (path.parent / "run.lock").open("a") as lock:
        training.fcntl.flock(lock, training.fcntl.LOCK_EX | training.fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="already active"):
            training.run_epoch(path.parent)


@pytest.mark.parametrize("mean_xyz", [False, True])
def test_next_epoch_restores_parent_and_resumes_exactly(synthetic_epoch, monkeypatch, mean_xyz):
    parent_path = training.run_epoch(mean_xyz=mean_xyz)
    parent = _checkpoint(parent_path)
    parent_bytes = (parent_path.parent / "checkpoint.pt").read_bytes()
    original_update = training._fit_window

    def check_parent_state(model, optimizer, frames, label):
        if synthetic_epoch.state["updates"] == 4:
            for name, value in model.state_dict().items():
                torch.testing.assert_close(value, parent["model_state_dict"][name], rtol=0, atol=0)
            for values in optimizer.state.values():
                assert values["step"].item() == 4
        return original_update(model, optimizer, frames, label)

    monkeypatch.setattr(training, "_fit_window", check_parent_state)
    path = training.run_epoch(continue_from=parent_path.parent, mean_xyz=mean_xyz)
    child = _checkpoint(path)
    assert child["report"]["epoch_number"] == 2
    assert child["report"]["previous_fit_steps"] == 4
    assert len(child["report"]["steps"]) == 4
    assert len(child["report"]["development_predictions"]) == 2
    assert child["report"]["fit_window_keys"] == parent["report"]["fit_window_keys"]
    for values in child["optimizer_state_dict"]["state"].values():
        assert values["step"].item() == 8
    assert (parent_path.parent / "checkpoint.pt").read_bytes() == parent_bytes

    synthetic_epoch.state["updates"] = 0
    synthetic_epoch.state["fail_on_update"] = 3
    with pytest.raises(KeyboardInterrupt):
        training.run_epoch(continue_from=parent_path.parent, mean_xyz=mean_xyz)
    interrupted_path = next(
        candidate for candidate in synthetic_epoch.runs.glob("*/report.json")
        if json.loads(candidate.read_text())["status"] == "interrupted"
    )
    synthetic_epoch.state["fail_on_update"] = None
    training.run_epoch(interrupted_path.parent, mean_xyz=mean_xyz)
    resumed = _checkpoint(interrupted_path)
    for name, value in child["model_state_dict"].items():
        torch.testing.assert_close(resumed["model_state_dict"][name], value, rtol=0, atol=0)
    for key, values in child["optimizer_state_dict"]["state"].items():
        for name, value in values.items():
            torch.testing.assert_close(resumed["optimizer_state_dict"]["state"][key][name], value, rtol=0, atol=0)
    assert resumed["report"]["development_metrics"] == child["report"]["development_metrics"]


def test_next_epoch_rejects_changed_sources_and_unknown_code(synthetic_epoch):
    path = training.run_epoch()
    fingerprint = json.loads(path.read_text())["fingerprint"]
    checkpoint = _checkpoint(path)
    keys = checkpoint["report"]["fit_window_keys"]
    checkpoint["report"]["fingerprint"]["code_sha256"]["src/crossaxial_snn/encoder.py"] = "unreviewed"
    with pytest.raises(ValueError, match="Unreviewed code"):
        training._validate_parent(checkpoint, fingerprint, keys)
    synthetic_epoch.sources[1].write_text("Changed source fixture")
    with pytest.raises(ValueError, match="fit data"):
        training.run_epoch(continue_from=path.parent)
