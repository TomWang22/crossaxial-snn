"""Check split isolation, checkpoint choice and restart behavior."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from crossaxial_snn import mhealth_losocv as loso


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    settings, folds, fingerprint = loso.read_settings()
    settings["checkpoint_every_windows"] = 1
    calls = []

    class TinyModel(torch.nn.Module):
        def __init__(self, _config):
            super().__init__()
            self.readout = torch.nn.Linear(3, 11)

        def forward_train(self, *inputs):
            logits = self.readout(inputs[-1])
            return SimpleNamespace(logits=logits, spike_counts=torch.zeros((1, 3)))

    def load_role(subjects, _settings):
        calls.append(subjects)
        windows = [
            SimpleNamespace(
                subject_id=subject, activity_id=1, class_index=0, duration_s=10.0,
                acceleration_g=np.zeros((300, 3), dtype=np.float32),
                source_window_key=[subject, start, start + 500, 1],
            )
            for subject in subjects for start in (100, 350)
        ]
        reports = {sid: SimpleNamespace(source_sha256=f"source-{sid}") for sid in subjects}
        return SimpleNamespace(windows=windows, reports=reports)

    def inputs(window, _size):
        return (*[torch.zeros((1, 1)) for _ in range(3)],
                torch.tensor([[1., window.subject_id / 10, window.source_window_key[1] / 500]]))

    def output_dir(*parts):
        directory = tmp_path.joinpath(*parts[1:])
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    monkeypatch.setattr(loso, "ensure_track_subdir", output_dir)
    monkeypatch.setattr(loso, "read_settings", lambda: (settings, folds, fingerprint))
    monkeypatch.setattr(loso, "MHealthMeanXYZReadout", TinyModel)
    monkeypatch.setattr(loso, "_load_role", load_role)
    monkeypatch.setattr(loso, "_inputs", inputs)
    monkeypatch.setattr(loso, "_guard", lambda *_: None)
    return folds, calls, tmp_path / "experiments" / loso.PROTOCOL


def test_five_disjoint_splits_match_protocol():
    _, folds, _ = loso.read_settings()
    assert [fold.test for fold in folds] == [1, 2, 3, 4, 5]
    assert [fold.validation for fold in folds] == [6, 7, 8, 9, 10]
    for fold in folds:
        assert len(fold.fit) == 8 and set(fold.fit).isdisjoint({fold.validation, fold.test})
        assert set(fold.fit) | {fold.validation, fold.test} == set(range(1, 11))


def test_fit_uses_only_its_roles_and_freeze_requires_every_fold(experiment):
    folds, calls, outputs = experiment
    with pytest.raises(ValueError, match="before test"):
        loso.run_experiment("baseline")
    assert calls == []
    for fold in folds:
        calls.clear()
        loso.run_experiment("baseline", fold_number=fold.number)
        assert calls == [fold.fit, (fold.validation,)]
    calls.clear()
    summary = json.loads(loso.run_experiment("baseline").read_text())
    assert calls == [(1,), (2,), (3,), (4,), (5,)]
    assert summary["test_subjects"] == [1, 2, 3, 4, 5]
    assert len(summary["folds"]) == 5
    assert summary["pooled_activity"]["processed_window_duration_s"] == 100
    assert summary["pooled_activity"]["processed_timesteps"] == 3000
    assert (outputs / "baseline/frozen_selection.json").is_file()
    checkpoint = outputs / "baseline/fold_01/best.pt"
    checkpoint.write_bytes(checkpoint.read_bytes() + b"changed")
    calls.clear()
    with pytest.raises(ValueError, match="frozen test selection"):
        loso.run_experiment("baseline")
    assert calls == []


@pytest.mark.parametrize("phase,saved", [("fit", 3), ("validation", 1)])
def test_resumed_training_produces_identical_checkpoint(experiment, monkeypatch, phase, saved):
    _, _, outputs = experiment
    loso.run_experiment("continuous", fold_number=1)
    name = "_fit_window" if phase == "fit" else "_predict"
    original = getattr(loso, name)
    calls = 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == saved + 1:
            raise KeyboardInterrupt
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(loso, name, interrupt)
        with pytest.raises(KeyboardInterrupt):
            loso.run_experiment("resume", fold_number=1)
    interrupted = loso._read_torch(outputs / "resume/fold_01/last.pt")
    assert interrupted["epoch"] == 1
    progress = interrupted["fit_steps"] if phase == "fit" else len(interrupted["validation_rows"])
    assert progress == saved
    loso.run_experiment("resume", fold_number=1)
    uninterrupted = loso._read_torch(outputs / "continuous/fold_01/last.pt")
    resumed = loso._read_torch(outputs / "resume/fold_01/last.pt")
    assert uninterrupted["history"] == resumed["history"]
    torch.testing.assert_close(uninterrupted["model_state"], resumed["model_state"], rtol=0, atol=0)
    torch.testing.assert_close(uninterrupted["optimizer_state"], resumed["optimizer_state"], rtol=0, atol=0)
    torch.testing.assert_close(uninterrupted["torch_rng"], resumed["torch_rng"], rtol=0, atol=0)


def test_tie_selects_first_epoch_and_test_resumes_at_next_window(experiment, monkeypatch):
    folds, _, outputs = experiment
    original = loso._predict

    def constant_prediction(*args):
        row = original(*args)
        return {**row, "prediction": 1}

    monkeypatch.setattr(loso, "_predict", constant_prediction)
    for fold in folds:
        report = json.loads(loso.run_experiment("interrupted", fold_number=fold.number).read_text())
        assert report["best_epoch"] == 1
    source_keys = []

    def interrupt(model, window, settings):
        source_keys.append(window.source_window_key)
        assert (outputs / "interrupted/frozen_selection.json").is_file()
        if len(source_keys) == 2:
            raise KeyboardInterrupt
        return constant_prediction(model, window, settings)

    with monkeypatch.context() as patch:
        patch.setattr(loso, "_predict", interrupt)
        with pytest.raises(KeyboardInterrupt):
            loso.run_experiment("interrupted")
    partial = outputs / "interrupted/fold_01/test.json"
    assert [row["window_key"] for row in json.loads(partial.read_text())["predictions"]] == source_keys[:1]
    resumed_keys = []

    def record(model, window, settings):
        resumed_keys.append(window.source_window_key)
        return constant_prediction(model, window, settings)

    monkeypatch.setattr(loso, "_predict", record)
    loso.run_experiment("interrupted")
    assert len(resumed_keys) == 9 and resumed_keys[0] == source_keys[1]
