"""Fixture checks for the representative fit and validation scorer.

These tests do not read the UCI archive, encode subject 1 or subject 30, or
start a real representative fit.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn

from crossaxial_snn.delta_encoding import encode_delta_window
from crossaxial_snn.encoder import EVENT_DTYPE, PolarityON
from crossaxial_snn.events_to_frames import events_to_occupancy_frames
from crossaxial_snn.uci_har import ACTIVITY_NAMES, UciHarReadError, UciHarWindows
from crossaxial_snn.uci_har_calibration import CalibrationWindow, candidate_record
from crossaxial_snn.uci_har_recognition import (
    FIT_SECONDS,
    FIT_SUBJECTS,
    FIT_WINDOWS_PER_ACTIVITY,
    MAX_RSS_BYTES,
    VALIDATION_SECONDS,
)
from crossaxial_snn.uci_har_representative import (
    FROZEN_DELTA_GAIN,
    FROZEN_DELTA_THRESHOLD_G,
    FROZEN_TRAJECTORY_GAIN,
    MAX_FIT_STEPS,
    OVERLAP_LIMITATION,
    WINDOW_SECONDS,
    RepresentativeStop,
    _state_sha256,
    classification_metrics,
    freeze_representative_pair,
    plan_record,
    plan_representative_fit,
    prepare_representative_fit,
    run_representative_fit,
    score_validation,
    summarize_event_counts,
)


def _dataset(rows: list[np.ndarray], subjects: list[int], activities: list[int]) -> UciHarWindows:
    return UciHarWindows(
        acceleration_g=np.stack(rows),
        activity_id=np.asarray(activities, dtype=np.int64),
        subject_id=np.asarray(subjects, dtype=np.int64),
        source_partition=np.asarray(["train"] * len(subjects)),
        activity_names=ACTIVITY_NAMES,
    )


def _add(
    rows: list[np.ndarray],
    subjects: list[int],
    activities: list[int],
    subject: int,
    activity: int,
    marker: float,
) -> None:
    rows.append(np.full((4, 3), marker, dtype=np.float64))
    subjects.append(subject)
    activities.append(activity)


def _fit_dataset() -> UciHarWindows:
    """Fit subjects with extra copies, plus sealed rows that must stay unused."""
    rows: list[np.ndarray] = []
    subjects: list[int] = []
    activities: list[int] = []
    for subject, marker in ((1, 9.0), (30, 8.0)):
        for activity in range(1, 7):
            _add(rows, subjects, activities, subject, activity, marker)
    for subject in FIT_SUBJECTS:
        copies = 1 if subject == 24 else 3
        for copy_index in range(copies):
            order = (6, 5, 4, 3, 2, 1) if copy_index == 0 else (1, 2, 3, 4, 5, 6)
            marker = 0.01 * subject + 0.001 * copy_index
            for activity in order:
                _add(rows, subjects, activities, subject, activity, marker)
    return _dataset(rows, subjects, activities)


def _expected_fit_rows(dataset: UciHarWindows) -> list[int]:
    chosen: list[int] = []
    for subject in FIT_SUBJECTS:
        for activity in range(1, 7):
            matches = np.flatnonzero(
                (dataset.subject_id == subject) & (dataset.activity_id == activity)
            )
            chosen.extend(int(row) for row in matches[:FIT_WINDOWS_PER_ACTIVITY])
    return sorted(chosen)


class _Probe(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(6))
        self.train_calls = 0
        self.eval_calls = 0

    def forward_train(
        self,
        _first: torch.Tensor,
        _second: torch.Tensor,
        _third: torch.Tensor,
    ) -> SimpleNamespace:
        if self.training:
            self.train_calls += 1
        else:
            self.eval_calls += 1
        return SimpleNamespace(logits=self.weight.view(1, 6), spike_counts=torch.ones(1, 3))


class _NanGrad(_Probe):
    def forward_train(
        self,
        first: torch.Tensor,
        second: torch.Tensor,
        third: torch.Tensor,
    ) -> SimpleNamespace:
        output = super().forward_train(first, second, third)
        output.logits.register_hook(lambda grad: torch.full_like(grad, float("nan")))
        return output


class _NanLoss(_Probe):
    def forward_train(
        self,
        first: torch.Tensor,
        second: torch.Tensor,
        third: torch.Tensor,
    ) -> SimpleNamespace:
        super().forward_train(first, second, third)
        return SimpleNamespace(
            logits=torch.full((1, 6), float("nan")),
            spike_counts=torch.zeros(1, 3),
        )


class _Scripted(nn.Module):
    def __init__(self, predictions: list[int]) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(6))
        self.predictions = predictions
        self.calls = 0
        self.grad_enabled: list[bool] = []

    def forward_train(
        self,
        _first: torch.Tensor,
        _second: torch.Tensor,
        _third: torch.Tensor,
    ) -> SimpleNamespace:
        self.calls += 1
        self.grad_enabled.append(bool(torch.is_grad_enabled()))
        index = self.predictions[self.calls - 1] - 1
        logits = torch.full((1, 6), -1.0)
        logits[0, index] = 1.0
        logits = logits + 0.0 * self.weight.sum()
        return SimpleNamespace(
            logits=logits,
            spike_counts=torch.tensor([[1.0, 2.0, 3.0]]),
        )


def _install_frame_spy(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, float | str]]:
    seen: list[dict[str, float | str]] = []

    def spy(window: CalibrationWindow, candidate: object) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del window
        seen.append(candidate_record(candidate))  # type: ignore[arg-type]
        frame = torch.zeros(1, 1, 1, 1, 1)
        return frame, frame.clone(), frame.clone()

    monkeypatch.setattr("crossaxial_snn.uci_har_representative.prepare_frames", spy)
    return seen


def _fit_both(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    factory: object | None = None,
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    seen = _install_frame_spy(monkeypatch)
    plan = plan_representative_fit(_fit_dataset())
    made: list[nn.Module] = []

    def build() -> nn.Module:
        model = _Probe() if factory is None else factory()  # type: ignore[operator]
        made.append(model)
        return model

    trajectory = run_representative_fit(
        "trajectory",
        plan,
        checkpoint_dir=tmp_path,
        model_factory=build,
        git_head="fixture",
    )
    delta = run_representative_fit(
        "delta",
        plan,
        checkpoint_dir=tmp_path,
        model_factory=build,
        git_head="fixture",
    )
    trajectory["seen_settings"] = seen
    trajectory["models"] = made
    return plan, trajectory, delta


def test_plan_selects_the_earliest_fit_rows_and_leaves_sealed_subjects_out() -> None:
    dataset = _fit_dataset()
    plan = plan_representative_fit(dataset)
    expected = _expected_fit_rows(dataset)
    assert plan["row_indices"] == expected
    assert plan["activity_ids"] == [int(dataset.activity_id[row]) for row in expected]
    assert plan["subject_ids"] == [int(dataset.subject_id[row]) for row in expected]
    assert set(plan["subject_ids"]) == set(FIT_SUBJECTS)
    assert 1 not in plan["subject_ids"]
    assert 30 not in plan["subject_ids"]
    assert plan["row_indices"][0] == 12
    assert plan["activity_ids"][0] == 6
    assert len(plan["row_indices"]) == 270
    assert len(plan["row_indices"]) <= MAX_FIT_STEPS
    assert MAX_FIT_STEPS == len(FIT_SUBJECTS) * 6 * FIT_WINDOWS_PER_ACTIVITY
    assert plan["max_optimizer_steps"] == MAX_FIT_STEPS
    assert plan["optimizer_steps"] == 270
    assert plan["class_weights"] is None
    assert plan["natural_class_counts"]["WALKING"] == 67
    assert plan["capped_class_counts"]["WALKING"] == 45
    assert plan["trajectory"] == {"method": "trajectory", "gain": 4.0}
    assert plan["delta"] == {"method": "delta", "gain": 4.0, "threshold_g": 0.05}
    assert FROZEN_TRAJECTORY_GAIN == 4.0
    assert FROZEN_DELTA_GAIN == 4.0
    assert FROZEN_DELTA_THRESHOLD_G == 0.05
    assert plan["wall_clock_s"] == FIT_SECONDS == 45 * 60
    assert plan["max_rss_bytes"] == MAX_RSS_BYTES
    assert "50%" in OVERLAP_LIMITATION
    for window in plan["windows"]:
        assert isinstance(window, CalibrationWindow)
        assert window.subject_id in FIT_SUBJECTS
        assert not np.all(window.acceleration_g == 9.0)
        assert not np.all(window.acceleration_g == 8.0)
    walking_24 = [
        window
        for window in plan["windows"]
        if window.subject_id == 24 and window.activity_id == 1
    ]
    assert len(walking_24) == 1
    assert json.loads(json.dumps(plan_record(plan)))["row_indices"] == expected


def test_missing_activity_uses_the_documented_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    rows: list[np.ndarray] = []
    subjects: list[int] = []
    activities: list[int] = []
    for subject in FIT_SUBJECTS:
        for activity in range(1, 7):
            if subject == 2 and activity == 1:
                continue
            _add(rows, subjects, activities, subject, activity, 0.0)
    encoded: list[np.ndarray] = []

    def fail_encode(accel: np.ndarray) -> np.ndarray:
        encoded.append(np.asarray(accel))
        raise AssertionError("fit planning encoded a window")

    monkeypatch.setattr("crossaxial_snn.uci_har_representative.encode_window", fail_encode)
    with pytest.raises(ValueError, match="missing class WALKING for subject 2"):
        plan_representative_fit(_dataset(rows, subjects, activities))
    assert encoded == []


def test_step_cap_rejects_more_than_276_windows_before_training(tmp_path: Path) -> None:
    made: list[nn.Module] = []
    plan = {
        "protocol": "uci-har-representative-fit",
        "windows": tuple(object() for _index in range(MAX_FIT_STEPS + 1)),
        "row_indices": list(range(MAX_FIT_STEPS + 1)),
        "activity_ids": [1] * (MAX_FIT_STEPS + 1),
        "subject_ids": [2] * (MAX_FIT_STEPS + 1),
    }
    with pytest.raises(ValueError, match="276"):
        run_representative_fit(
            "trajectory",
            plan,
            checkpoint_dir=tmp_path,
            model_factory=lambda: made.append(_Probe()) or _Probe(),
        )
    assert made == []


def test_both_methods_use_one_pass_and_the_frozen_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, trajectory, delta = _fit_both(tmp_path, monkeypatch)
    assert trajectory["row_indices"] == delta["row_indices"] == plan["row_indices"]
    assert trajectory["activity_ids"] == delta["activity_ids"] == plan["activity_ids"]
    assert trajectory["optimizer_steps"] == delta["optimizer_steps"] == len(plan["row_indices"])
    assert trajectory["passes"] == delta["passes"] == 1
    assert len(trajectory["training_losses"]) == trajectory["optimizer_steps"]
    assert trajectory["gradient_finite"] == [True] * trajectory["optimizer_steps"]
    assert delta["gradient_finite"] == [True] * delta["optimizer_steps"]
    assert all(math_isfinite(loss) for loss in trajectory["training_losses"])
    models = trajectory["models"]
    assert isinstance(models, list)
    assert len(models) == 2
    assert models[0].train_calls == len(plan["row_indices"])
    assert models[1].train_calls == len(plan["row_indices"])
    assert models[0].eval_calls == 0
    seen = trajectory["seen_settings"]
    assert isinstance(seen, list)
    assert seen[: trajectory["optimizer_steps"]] == [
        {"method": "trajectory", "gain": 4.0}
    ] * trajectory["optimizer_steps"]
    assert seen[trajectory["optimizer_steps"] :] == [
        {"method": "delta", "gain": 4.0, "threshold_g": 0.05}
    ] * delta["optimizer_steps"]
    assert trajectory["gain"] == 4.0 and trajectory["threshold_g"] is None
    assert delta["gain"] == 4.0 and delta["threshold_g"] == 0.05
    assert trajectory["optimizer"] == delta["optimizer"] == {
        "name": "Adam",
        "lr": 0.001,
        "betas": [0.9, 0.999],
        "weight_decay": 0.0,
    }
    assert trajectory["seed"] == delta["seed"] == 0
    assert trajectory["batch_size"] == 1
    assert trajectory["ready_for_validation"] is False
    assert delta["ready_for_validation"] is False
    assert trajectory["status"] == delta["status"] == "complete"
    for record in (
        {key: value for key, value in trajectory.items() if key not in {"seen_settings", "models"}},
        delta,
    ):
        reloaded = torch.load(record["checkpoint_file"], map_location="cpu")
        assert _state_sha256(reloaded) == record["state_sha256"]
    frozen = freeze_representative_pair(
        {key: value for key, value in trajectory.items() if key not in {"seen_settings", "models"}},
        delta,
    )
    assert frozen["ready_for_validation"] is True
    assert frozen["status"] == "frozen"
    assert frozen["shared_row_indices"] == plan["row_indices"]
    assert frozen["optimizer_steps"] == trajectory["optimizer_steps"] == delta["optimizer_steps"]
    changed = json.loads(json.dumps(delta))
    changed["row_indices"] = list(changed["row_indices"])
    changed["row_indices"][0] = -1
    with pytest.raises(ValueError, match="same rows"):
        freeze_representative_pair(
            {key: value for key, value in trajectory.items() if key not in {"seen_settings", "models"}},
            changed,
        )


def math_isfinite(value: object) -> bool:
    return isinstance(value, float) and np.isfinite(value)


def test_non_finite_loss_or_gradient_does_not_finish_a_fit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_frame_spy(monkeypatch)
    plan = plan_representative_fit(_fit_dataset())
    made: list[_NanGrad] = []

    def nan_grad() -> _NanGrad:
        model = _NanGrad()
        made.append(model)
        return model

    with pytest.raises(RepresentativeStop, match="non-finite gradient") as caught:
        run_representative_fit(
            "trajectory",
            plan,
            checkpoint_dir=tmp_path,
            model_factory=nan_grad,
        )
    assert made[0].train_calls == 1
    assert torch.equal(made[0].weight, torch.zeros(6))
    assert caught.value.log["status"] == "incomplete"
    assert caught.value.log["ready_for_validation"] is False
    assert caught.value.log["optimizer_steps"] == 0
    assert not (tmp_path / "trajectory_representative.pt").exists()
    with pytest.raises(ValueError, match="complete"):
        freeze_representative_pair(caught.value.log, caught.value.log)

    loss_made: list[_NanLoss] = []

    def nan_loss() -> _NanLoss:
        model = _NanLoss()
        loss_made.append(model)
        return model

    with pytest.raises(RepresentativeStop, match="non-finite loss") as loss_caught:
        run_representative_fit(
            "delta",
            plan,
            checkpoint_dir=tmp_path,
            model_factory=nan_loss,
        )
    assert loss_made[0].train_calls == 1
    assert loss_caught.value.log["ready_for_validation"] is False
    assert loss_caught.value.log["threshold_g"] == 0.05


def test_partial_fit_keeps_validation_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_frame_spy(monkeypatch)
    plan = plan_representative_fit(_fit_dataset())
    made: list[_Probe] = []

    def build() -> _Probe:
        model = _Probe()
        made.append(model)
        return model

    def clock() -> float:
        return 10_000.0 if made and made[-1].train_calls >= 1 else 0.0

    with pytest.raises(RepresentativeStop, match="wall_clock") as timed:
        run_representative_fit(
            "trajectory",
            plan,
            checkpoint_dir=tmp_path,
            model_factory=build,
            clock=clock,
            started=0.0,
        )
    assert timed.value.log["status"] == "interrupted"
    assert timed.value.log["optimizer_steps"] == 1
    assert timed.value.log["ready_for_validation"] is False
    assert made[0].train_calls == 1
    assert not (tmp_path / "trajectory_representative.pt").exists()

    def rss() -> int:
        return MAX_RSS_BYTES + 1 if made and made[-1].train_calls >= 2 else 0

    with pytest.raises(RepresentativeStop, match="rss") as memory:
        run_representative_fit(
            "trajectory",
            plan,
            checkpoint_dir=tmp_path,
            model_factory=build,
            rss_bytes=rss,
            started=0.0,
            clock=lambda: 0.0,
        )
    assert memory.value.log["status"] == "interrupted"
    assert memory.value.log["optimizer_steps"] == 2
    assert memory.value.log["ready_for_validation"] is False

    class _Boom:
        def __getattribute__(self, name: str) -> object:
            raise AssertionError(f"validation opened the dataset via {name}")

    with pytest.raises(ValueError, match="both representative models"):
        score_validation(_Boom(), timed.value.log)  # type: ignore[arg-type]


def test_failed_checkpoint_write_cannot_freeze_or_open_subject_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_frame_spy(monkeypatch)
    plan = plan_representative_fit(_fit_dataset())

    def broken_save(state: object, path: Path, *_args: object, **_kwargs: object) -> None:
        del state
        Path(path).write_bytes(b"partial")
        raise OSError("checkpoint write failed")

    monkeypatch.setattr("crossaxial_snn.uci_har_representative.torch.save", broken_save)
    with pytest.raises(RepresentativeStop, match="checkpoint write failed") as caught:
        run_representative_fit(
            "trajectory",
            plan,
            checkpoint_dir=tmp_path,
            model_factory=_Probe,
        )
    assert caught.value.log["status"] == "incomplete"
    assert caught.value.log["ready_for_validation"] is False
    assert caught.value.log["state_sha256"] is None
    assert not (tmp_path / "trajectory_representative.pt").exists()
    assert not (tmp_path / "trajectory_representative.json").exists()
    with pytest.raises(ValueError, match="complete"):
        freeze_representative_pair(caught.value.log, caught.value.log)

    garbage = tmp_path / "broken.pt"
    garbage.write_bytes(b"partial")
    forged = {
        "status": "complete",
        "checkpoint_file": str(garbage),
        "state_sha256": "0" * 64,
    }
    frozen = {
        "status": "frozen",
        "ready_for_validation": True,
        "trajectory": forged,
        "delta": dict(forged),
    }

    class _Boom:
        def __getattribute__(self, name: str) -> object:
            raise AssertionError(f"validation opened the dataset via {name}")

    with pytest.raises(ValueError, match="checkpoint"):
        score_validation(_Boom(), frozen)  # type: ignore[arg-type]


def test_metrics_use_activity_order_and_raw_events_before_occupancy() -> None:
    true_ids = [1, 1, 2, 3, 4, 5]
    predicted = [1, 2, 2, 3, 4, 4]
    metrics = classification_metrics(true_ids, predicted)
    assert metrics["macro_f1"] is None
    assert metrics["missing_classes"] == ["LAYING"]
    assert metrics["per_class_f1"]["WALKING"] == pytest.approx(2 / 3)
    assert metrics["per_class_f1"]["WALKING_UPSTAIRS"] == pytest.approx(2 / 3)
    assert metrics["per_class_f1"]["WALKING_DOWNSTAIRS"] == pytest.approx(1)
    assert metrics["per_class_f1"]["SITTING"] == pytest.approx(2 / 3)
    assert metrics["per_class_f1"]["STANDING"] == pytest.approx(0)
    assert metrics["per_class_f1"]["LAYING"] is None
    assert metrics["accuracy"] == pytest.approx(4 / 6)
    assert metrics["per_activity_counts"] == {
        "WALKING": 2,
        "WALKING_UPSTAIRS": 1,
        "WALKING_DOWNSTAIRS": 1,
        "SITTING": 1,
        "STANDING": 1,
        "LAYING": 0,
    }
    assert metrics["confusion_matrix"]["counts"] == [
        [1, 1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 0],
    ]
    assert metrics["confusion_matrix"]["labels"] == [
        "WALKING",
        "WALKING_UPSTAIRS",
        "WALKING_DOWNSTAIRS",
        "SITTING",
        "STANDING",
        "LAYING",
    ]
    summary = summarize_event_counts(
        [
            {"activity_id": 1, "total": 1, "streams": {"XY": 1, "YZ": 0, "XZ": 0}},
            {"activity_id": 1, "total": 2, "streams": {"XY": 0, "YZ": 2, "XZ": 0}},
            {"activity_id": 1, "total": 3, "streams": {"XY": 0, "YZ": 0, "XZ": 3}},
            {"activity_id": 1, "total": 4, "streams": {"XY": 4, "YZ": 0, "XZ": 0}},
        ],
        stream_names=("XY", "YZ", "XZ"),
    )
    walking = summary["WALKING"]["total"]
    assert walking["mean"] == pytest.approx(2.5)
    assert walking["q25"] == pytest.approx(1.75)
    assert walking["q50"] == pytest.approx(2.5)
    assert walking["q75"] == pytest.approx(3.25)
    assert summary["WALKING"]["events_per_second"]["mean"] == pytest.approx(2.5 / WINDOW_SECONDS)
    assert summary["LAYING"]["n_windows"] == 0
    assert summary["quartile_method"] == "linear"
    assert WINDOW_SECONDS == pytest.approx(128 / 50)


def test_validation_scores_subject_1_only_after_both_models_are_frozen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, trajectory, delta = _fit_both(tmp_path, monkeypatch)
    frozen = freeze_representative_pair(
        {key: value for key, value in trajectory.items() if key not in {"seen_settings", "models"}},
        {key: value for key, value in delta.items() if key not in {"seen_settings", "models"}},
    )
    rows: list[np.ndarray] = []
    subjects: list[int] = []
    activities: list[int] = []
    for activity in range(1, 7):
        _add(rows, subjects, activities, 30, activity, 8.0)
    labels = [1, 1, 2, 3, 4, 5]
    for index, activity in enumerate(labels):
        signal = np.zeros((4, 3), dtype=np.float64)
        signal[0, 0] = float(index)
        rows.append(signal)
        subjects.append(1)
        activities.append(activity)
    dataset = _dataset(rows, subjects, activities)
    encoded: list[np.ndarray] = []

    def trajectory_events(accel: np.ndarray) -> np.ndarray:
        array = np.array(accel, dtype=np.float64, copy=True)
        encoded.append(array)
        if np.all(array == 8.0):
            raise AssertionError("subject 30 was encoded")
        events = np.zeros(2, dtype=EVENT_DTYPE)
        events["t"] = 1
        events["x"] = 3
        events["y"] = 4
        events["plane"] = 0
        events["p"] = PolarityON
        return events

    def delta_events(accel: np.ndarray, threshold_g: float) -> np.ndarray:
        array = np.array(accel, dtype=np.float64, copy=True)
        encoded.append(array)
        if np.all(array == 8.0):
            raise AssertionError("subject 30 was encoded")
        assert threshold_g == 0.05
        return encode_delta_window(array, threshold_g)

    monkeypatch.setattr("crossaxial_snn.uci_har_representative.encode_window", trajectory_events)
    monkeypatch.setattr(
        "crossaxial_snn.uci_har_representative.encode_delta_window",
        delta_events,
    )
    monkeypatch.setattr(
        "crossaxial_snn.uci_har_representative.run_representative_fit",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("validation started a fit")),
    )

    predictions = {"trajectory": [1, 2, 2, 3, 4, 4], "delta": [1, 1, 2, 3, 4, 5]}
    order = {"n": 0}
    scored_models: list[_Scripted] = []

    def score_factory() -> _Scripted:
        method = ("trajectory", "delta")[order["n"]]
        order["n"] += 1
        model = _Scripted(predictions[method])
        scored_models.append(model)
        return model

    weight_path = tmp_path / "trajectory_representative.pt"
    weight_bytes = weight_path.read_bytes()
    result = score_validation(
        dataset,
        frozen,
        model_factory=score_factory,
        started=0.0,
        clock=lambda: 0.0,
        rss_bytes=lambda: 0,
    )
    assert result["optimizer_steps"] == 0
    assert result["subject_id"] == 1
    assert result["row_indices"] == list(range(6, 12))
    assert result["activity_ids"] == labels
    assert 30 not in result["subject_ids"]
    assert result["hyperparameters_updated"] is False
    assert "50%" in result["overlap_limitation"]
    assert result["trajectory"]["accuracy"] == pytest.approx(4 / 6)
    assert result["trajectory"]["macro_f1"] is None
    assert result["trajectory"]["missing_classes"] == ["LAYING"]
    assert result["delta"]["accuracy"] == pytest.approx(1.0)
    assert result["delta"]["macro_f1"] is None
    assert result["trajectory"]["confusion_matrix"]["counts"][4][3] == 1
    assert result["trajectory"]["snn_spike_count"] == 6 * 6
    assert result["trajectory"]["snn_spike_count"] != sum(
        window["total"] for window in result["trajectory"]["event_windows"]
    )
    occupancy = events_to_occupancy_frames(
        trajectory_events(np.zeros((4, 3))),
        4,
    )
    assert int(occupancy[0].sum()) == 1
    assert result["trajectory"]["event_windows"][0]["total"] == 2
    assert result["trajectory"]["event_windows"][0]["streams"] == {"XY": 2, "YZ": 0, "XZ": 0}
    assert result["trajectory"]["event_windows"][0]["events_per_second"] == pytest.approx(
        2 / WINDOW_SECONDS
    )
    delta_signal = dataset.acceleration_g[7]
    delta_count = len(encode_delta_window(delta_signal, 0.05))
    assert result["delta"]["event_windows"][1]["total"] == delta_count
    assert result["delta"]["event_windows"][1]["streams"]["X"] == delta_count
    assert result["wall_clock_s"] == VALIDATION_SECONDS
    assert weight_path.read_bytes() == weight_bytes
    assert [model.calls for model in scored_models] == [6, 6]
    assert all(flag is False for model in scored_models for flag in model.grad_enabled)
    reloaded = torch.load(weight_path, map_location="cpu")
    assert torch.equal(scored_models[0].weight, reloaded["weight"])
    decoded = json.loads(json.dumps(result))
    assert decoded["trajectory"]["state_sha256"] == trajectory["state_sha256"]
    assert "state_dict" not in json.dumps(decoded)
    assert all(not np.all(array == 8.0) for array in encoded)


def test_row_predictions_are_recorded_and_rebuild_the_confusion_matrix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, trajectory, delta = _fit_both(tmp_path, monkeypatch)
    frozen = freeze_representative_pair(
        {key: value for key, value in trajectory.items() if key not in {"seen_settings", "models"}},
        {key: value for key, value in delta.items() if key not in {"seen_settings", "models"}},
    )
    rows: list[np.ndarray] = []
    subjects: list[int] = []
    activities: list[int] = []
    for activity in range(1, 7):
        _add(rows, subjects, activities, 30, activity, 8.0)
    labels = [1, 1, 2, 3, 4, 5]
    for index, activity in enumerate(labels):
        signal = np.zeros((4, 3), dtype=np.float64)
        signal[0, 0] = float(index)
        rows.append(signal)
        subjects.append(1)
        activities.append(activity)
    dataset = _dataset(rows, subjects, activities)
    scripted = {"trajectory": [1, 2, 2, 3, 4, 4], "delta": [1, 1, 2, 3, 4, 5]}
    order = {"n": 0}

    def score_factory() -> _Scripted:
        method = ("trajectory", "delta")[order["n"]]
        order["n"] += 1
        return _Scripted(scripted[method])

    monkeypatch.setattr(
        "crossaxial_snn.uci_har_representative.run_representative_fit",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("validation started a fit")),
    )
    result = score_validation(
        dataset,
        frozen,
        model_factory=score_factory,
        started=0.0,
        clock=lambda: 0.0,
        rss_bytes=lambda: 0,
    )
    assert result["row_indices"] == list(range(6, 12))
    for method, expected in scripted.items():
        windows = result[method]["event_windows"]
        assert [window["row_index"] for window in windows] == result["row_indices"]
        assert [window["activity_id"] for window in windows] == labels
        assert [window["predicted_activity_id"] for window in windows] == expected
        rebuilt = [[0 for _column in range(6)] for _row in range(6)]
        for window in windows:
            rebuilt[window["activity_id"] - 1][window["predicted_activity_id"] - 1] += 1
        assert rebuilt == result[method]["confusion_matrix"]["counts"]
        correct = sum(row[index] for index, row in enumerate(rebuilt))
        assert result[method]["accuracy"] == pytest.approx(correct / len(windows))


def test_provenance_json_omits_weights_and_a_missing_root_does_not_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _plan, trajectory, delta = _fit_both(tmp_path, monkeypatch)
    public = {key: value for key, value in trajectory.items() if key not in {"seen_settings", "models"}}
    text = json.dumps(public)
    decoded = json.loads(text)
    assert decoded["state_sha256"]
    assert len(decoded["state_sha256"]) == 64
    assert decoded["checkpoint_file"].endswith("trajectory_representative.pt")
    assert decoded["git_head"] == "fixture"
    assert "ready_for_validation" in decoded and decoded["ready_for_validation"] is False
    sidecar = json.loads((tmp_path / "trajectory_representative.json").read_text(encoding="utf-8"))
    assert sidecar["state_sha256"] == decoded["state_sha256"]
    assert "state_dict" not in sidecar
    with pytest.raises(UciHarReadError, match="Missing required file"):
        prepare_representative_fit(tmp_path / "absent-uci-har")
