"""Calibration integration checks. No UCI archive reads and no full search."""

from __future__ import annotations

import gc
import json
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn
from torch.optim import Adam

from crossaxial_snn.delta_encoding import DELTA_EVENT_ROW, encode_delta_window
from crossaxial_snn.encoder import IMAGE_SIZE, PolarityON, encode_window, g_to_pixel
from crossaxial_snn.events_to_frames import events_to_occupancy_frames
from crossaxial_snn.three_branch import CrossAxialThreeBranch, ThreeBranchConfig
from crossaxial_snn.uci_har import ACTIVITY_NAMES, UciHarReadError, UciHarWindows
from crossaxial_snn.uci_har_calibration import (
    _train_window,
    CalibrationStop,
    CalibrationWindow,
    DeltaCandidate,
    ModelLedger,
    TrajectoryCandidate,
    aggregate_candidate_score,
    candidate_record,
    calibration_plan,
    plan_calibration,
    prepare_delta_frames,
    prepare_trajectory_frames,
    prepare_uci_calibration,
    run_candidate_fold,
    run_candidate_search,
)
from crossaxial_snn.uci_har_recognition import (
    CALIBRATION_SUBJECTS,
    DELTA_CALIBRATION_SECONDS,
    MAX_RSS_BYTES,
    TRAJECTORY_CALIBRATION_SECONDS,
    mean_subject_losses,
    subject_level_loss,
)


def _signal() -> np.ndarray:
    accel = np.zeros((4, 3), dtype=np.float64)
    accel[1, 0] = np.float64(0.05)
    accel[2, 0] = accel[1, 0] + np.float64(0.1)
    accel[3, 0] = accel[2, 0] + np.float64(0.2)
    return accel


def _fold(score_subject: int) -> tuple[list[CalibrationWindow], tuple[CalibrationWindow, ...], int]:
    signal = _signal()
    fit: list[CalibrationWindow] = []
    for subject in CALIBRATION_SUBJECTS:
        if subject == score_subject:
            continue
        for activity in range(1, 7):
            fit.append(
                CalibrationWindow(
                    row_index=subject * 100 + activity,
                    subject_id=subject,
                    activity_id=activity,
                    acceleration_g=signal.copy(),
                )
            )
    score = tuple(
        CalibrationWindow(
            row_index=score_subject * 100 + activity,
            subject_id=score_subject,
            activity_id=activity,
            acceleration_g=signal.copy(),
        )
        for activity in range(1, 7)
    )
    return list(reversed(fit)), score, score_subject


def _folds() -> tuple[tuple[list[CalibrationWindow], tuple[CalibrationWindow, ...], int], ...]:
    return tuple(_fold(subject) for subject in CALIBRATION_SUBJECTS)


class _Probe(nn.Module):
    def __init__(self, *, record: bool = False) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(6))
        self.record = record
        self.train_calls = 0
        self.eval_calls = 0
        self.inputs: list[torch.Tensor] = []

    def forward_train(
        self,
        first: torch.Tensor,
        _second: torch.Tensor,
        _third: torch.Tensor,
    ) -> SimpleNamespace:
        if self.training:
            self.train_calls += 1
        else:
            self.eval_calls += 1
        if self.record:
            self.inputs.append(first.detach().clone())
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


def _factory(made: list[nn.Module], *, record: bool = False):
    def build() -> _Probe:
        torch.manual_seed(0)
        model = _Probe(record=record)
        made.append(model)
        return model

    return build


def test_delta_events_keep_threshold_equality_and_the_g_map() -> None:
    signal = _signal()
    original = signal.copy()
    events = encode_delta_window(signal, 0.05)
    assert np.array_equal(signal, original)
    assert [int(item["t"]) for item in events] == [1, 2, 3]
    assert set(int(item["plane"]) for item in events) == {0}
    assert set(int(item["y"]) for item in events) == {DELTA_EVENT_ROW}
    assert int(events[0]["x"]) == int(g_to_pixel(float(signal[1, 0])))
    assert set(events["p"]).issubset({PolarityON})
    assert len(encode_delta_window(signal, 0.05)) == 3
    assert len(encode_delta_window(signal, 0.1)) == 2
    assert len(encode_delta_window(signal, 0.2)) == 1
    frames = events_to_occupancy_frames(events, 4, height=IMAGE_SIZE, width=IMAGE_SIZE)
    for plane in frames:
        assert set(np.unique(plane)).issubset({0, 1})


def test_gain_changes_model_inputs_without_changing_the_encoder() -> None:
    signal = _signal()
    events = encode_window(signal)
    low = prepare_trajectory_frames(signal, 1.0)
    high = prepare_trajectory_frames(signal, 4.0)
    assert np.array_equal(encode_window(signal), events)
    assert torch.equal(high[0], low[0] * 4)
    assert set(torch.unique(low[0]).tolist()) <= {0.0, 1.0}
    made: list[nn.Module] = []
    fit, score, score_subject = _fold(25)
    result = run_candidate_fold(
        fit,
        score,
        score_subject_id=score_subject,
        candidate=TrajectoryCandidate(1.0),
        wall_clock_s=TRAJECTORY_CALIBRATION_SECONDS,
        model_factory=_factory(made, record=True),
        started=0.0,
        clock=lambda: 0.0,
    )
    probe = made[0]
    assert isinstance(probe, _Probe)
    assert torch.equal(probe.inputs[0], low[0])
    assert result["training_row_indices"] == sorted(window.row_index for window in fit)
    assert result["score_loss"] == pytest.approx(subject_level_loss(result["activity_losses"]))
    assert 25 not in result["updated_subject_ids"]


def test_delta_threshold_changes_the_frames_the_model_receives() -> None:
    signal = _signal()
    loose = prepare_delta_frames(signal, 0.05, 1.0)
    tight = prepare_delta_frames(signal, 0.2, 1.0)
    assert float(loose[0].sum()) > float(tight[0].sum())
    made: list[nn.Module] = []
    fit, score, score_subject = _fold(25)
    run_candidate_fold(
        fit,
        score,
        score_subject_id=score_subject,
        candidate=DeltaCandidate(1.0, 0.05),
        wall_clock_s=DELTA_CALIBRATION_SECONDS,
        model_factory=_factory(made, record=True),
        started=0.0,
        clock=lambda: 0.0,
    )
    run_candidate_fold(
        fit,
        score,
        score_subject_id=score_subject,
        candidate=DeltaCandidate(1.0, 0.2),
        wall_clock_s=DELTA_CALIBRATION_SECONDS,
        model_factory=_factory(made, record=True),
        started=0.0,
        clock=lambda: 0.0,
    )
    first = made[0]
    second = made[1]
    assert isinstance(first, _Probe) and isinstance(second, _Probe)
    assert float(first.inputs[0].sum()) > float(second.inputs[0].sum())
    assert torch.equal(first.inputs[0], loose[0])
    assert torch.equal(second.inputs[0], tight[0])


def test_plan_uses_each_calibration_subject_once_and_drops_sealed_rows() -> None:
    rows = []
    subjects = []
    activities = []
    for subject, marker in ((1, 9.0), (30, 8.0)):
        for activity in range(1, 7):
            rows.append(np.full((4, 3), marker))
            subjects.append(subject)
            activities.append(activity)
    for subject in CALIBRATION_SUBJECTS:
        for activity in range(1, 7):
            rows.append(_signal())
            subjects.append(subject)
            activities.append(activity)
    dataset = UciHarWindows(
        acceleration_g=np.stack(rows),
        activity_id=np.asarray(activities),
        subject_id=np.asarray(subjects),
        source_partition=np.asarray(["train"] * len(subjects)),
        activity_names=ACTIVITY_NAMES,
    )
    plan = plan_calibration(dataset, "trajectory")
    folds = plan["folds"]
    assert isinstance(folds, tuple)
    assert tuple(score_id for _fit, _score, score_id in folds) == CALIBRATION_SUBJECTS
    assert plan["budget"]["n_fits"] == 15
    assert plan["budget"]["optimizer_steps"] == 360
    assert plan["wall_clock_s"] == TRAJECTORY_CALIBRATION_SECONDS
    assert plan["matched_tuning"] is False
    delta = plan_calibration(dataset, "delta")
    assert delta["budget"]["n_fits"] == 45
    assert delta["budget"]["optimizer_steps"] == 1080
    assert delta["wall_clock_s"] == DELTA_CALIBRATION_SECONDS
    assert len(delta["candidates"]) == 9
    for fit, score, score_id in folds:
        assert {window.subject_id for window in score} == {score_id}
        assert {window.subject_id for window in fit} == set(CALIBRATION_SUBJECTS) - {score_id}
        assert len(fit) == 24
        assert len({(window.subject_id, window.activity_id) for window in fit}) == 24
        assert {window.row_index for window in fit}.isdisjoint({window.row_index for window in score})
        for window in (*fit, *score):
            assert window.subject_id not in {1, 30}
            assert float(np.max(window.acceleration_g)) < 2
    with pytest.raises(UciHarReadError):
        prepare_uci_calibration("/tmp/crossaxial-snn-missing-uci-har", "trajectory")


def test_fold_rejects_leakage_before_building_a_model() -> None:
    made: list[nn.Module] = []
    fit, score, score_subject = _fold(25)
    fit[0] = CalibrationWindow(
        row_index=score[0].row_index,
        subject_id=fit[0].subject_id,
        activity_id=fit[0].activity_id,
        acceleration_g=fit[0].acceleration_g,
    )
    with pytest.raises(ValueError, match="both fit and score"):
        run_candidate_fold(
            fit,
            score,
            score_subject_id=score_subject,
            candidate=TrajectoryCandidate(1.0),
            wall_clock_s=TRAJECTORY_CALIBRATION_SECONDS,
            model_factory=_factory(made),
        )
    leaked, leaked_score, leaked_subject = _fold(25)
    leaked[0] = CalibrationWindow(
        row_index=leaked[0].row_index,
        subject_id=30,
        activity_id=leaked[0].activity_id,
        acceleration_g=leaked[0].acceleration_g,
    )
    with pytest.raises(ValueError, match="sealed"):
        run_candidate_fold(
            leaked,
            leaked_score,
            score_subject_id=leaked_subject,
            candidate=TrajectoryCandidate(1.0),
            wall_clock_s=TRAJECTORY_CALIBRATION_SECONDS,
            model_factory=_factory(made),
        )
    assert made == []


def test_reused_model_or_shifted_seed_cannot_train_the_next_fold() -> None:
    made: list[nn.Module] = []
    shared = _Probe()
    ledger = ModelLedger()
    fit, score, score_subject = _fold(25)

    def same_model() -> _Probe:
        return shared

    run_candidate_fold(
        fit,
        score,
        score_subject_id=score_subject,
        candidate=TrajectoryCandidate(1.0),
        wall_clock_s=TRAJECTORY_CALIBRATION_SECONDS,
        model_factory=same_model,
        ledger=ledger,
        started=0.0,
        clock=lambda: 0.0,
    )
    trained = shared.weight.detach().clone()
    with pytest.raises(ValueError, match="reused"):
        run_candidate_fold(
            fit,
            score,
            score_subject_id=score_subject,
            candidate=TrajectoryCandidate(2.0),
            wall_clock_s=TRAJECTORY_CALIBRATION_SECONDS,
            model_factory=same_model,
            ledger=ledger,
            started=0.0,
            clock=lambda: 0.0,
        )
    assert torch.equal(shared.weight, trained)

    created: list[nn.Module] = []
    fresh_ledger = ModelLedger()

    def drifting() -> _Probe:
        torch.manual_seed(0)
        model = _Probe()
        if created:
            with torch.no_grad():
                model.weight.add_(1)
        created.append(model)
        return model

    run_candidate_fold(
        fit,
        score,
        score_subject_id=score_subject,
        candidate=TrajectoryCandidate(1.0),
        wall_clock_s=TRAJECTORY_CALIBRATION_SECONDS,
        model_factory=drifting,
        ledger=fresh_ledger,
        started=0.0,
        clock=lambda: 0.0,
    )
    with pytest.raises(ValueError, match="seed-0"):
        run_candidate_fold(
            fit,
            score,
            score_subject_id=score_subject,
            candidate=TrajectoryCandidate(2.0),
            wall_clock_s=TRAJECTORY_CALIBRATION_SECONDS,
            model_factory=drifting,
            ledger=fresh_ledger,
            started=0.0,
            clock=lambda: 0.0,
        )


def test_non_finite_gradient_stops_before_the_optimizer_step() -> None:
    made: list[nn.Module] = []

    def build() -> _NanGrad:
        model = _NanGrad()
        made.append(model)
        return model

    fit, score, score_subject = _fold(25)
    with pytest.raises(ValueError, match="non-finite gradient"):
        run_candidate_fold(
            fit,
            score,
            score_subject_id=score_subject,
            candidate=TrajectoryCandidate(1.0),
            wall_clock_s=TRAJECTORY_CALIBRATION_SECONDS,
            model_factory=build,
            started=0.0,
            clock=lambda: 0.0,
        )
    model = made[0]
    assert isinstance(model, _NanGrad)
    assert model.train_calls == 1
    assert torch.equal(model.weight, torch.zeros(6))


def test_optimizer_state_must_be_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    def dirty(model: nn.Module) -> Adam:
        optimizer = Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999), weight_decay=0.0)
        weight = model.weight
        snapshot = weight.detach().clone()
        weight.grad = torch.ones_like(weight)
        optimizer.step()
        with torch.no_grad():
            weight.copy_(snapshot)
        return optimizer

    monkeypatch.setattr("crossaxial_snn.uci_har_calibration.fresh_optimizer", dirty)
    fit, score, score_subject = _fold(25)
    with pytest.raises(ValueError, match="optimizer state"):
        run_candidate_fold(
            fit,
            score,
            score_subject_id=score_subject,
            candidate=TrajectoryCandidate(1.0),
            wall_clock_s=TRAJECTORY_CALIBRATION_SECONDS,
            model_factory=_Probe,
            started=0.0,
            clock=lambda: 0.0,
        )


def test_scoring_hits_the_time_and_memory_caps() -> None:
    made: list[nn.Module] = []
    fit, score, score_subject = _fold(25)

    def clock() -> float:
        model = made[-1] if made else None
        if isinstance(model, _Probe) and model.eval_calls >= 1:
            return 10_000.0
        return 0.0

    with pytest.raises(CalibrationStop, match="wall_clock") as caught:
        run_candidate_fold(
            fit,
            score,
            score_subject_id=score_subject,
            candidate=TrajectoryCandidate(1.0),
            wall_clock_s=TRAJECTORY_CALIBRATION_SECONDS,
            model_factory=_factory(made),
            started=0.0,
            clock=clock,
        )
    assert caught.value.completed_steps == 24
    assert caught.value.scored_windows == 1
    partial = caught.value.partial
    assert partial is not None
    assert partial["candidate"] == {"method": "trajectory", "gain": 1.0}
    assert partial["score_subject_id"] == 25
    assert partial["completed_steps"] == 24
    assert partial["scored_windows"] == 1
    assert partial["stop_reason"] == "wall_clock"
    assert float(partial["elapsed_s"]) >= 0.0
    probe = made[0]
    assert isinstance(probe, _Probe)
    assert probe.train_calls == 24
    assert probe.eval_calls == 1

    rss_models: list[nn.Module] = []

    def rss() -> int:
        model = rss_models[-1] if rss_models else None
        if isinstance(model, _Probe) and model.eval_calls >= 1:
            return MAX_RSS_BYTES + 1
        return 0

    with pytest.raises(CalibrationStop, match="rss") as rss_caught:
        run_candidate_fold(
            fit,
            score,
            score_subject_id=score_subject,
            candidate=TrajectoryCandidate(1.0),
            wall_clock_s=DELTA_CALIBRATION_SECONDS,
            model_factory=_factory(rss_models),
            started=0.0,
            clock=lambda: 0.0,
            rss_bytes=rss,
        )
    assert rss_caught.value.completed_steps == 24
    assert rss_caught.value.scored_windows == 1


def test_ledger_releases_a_finished_model_and_rejects_a_live_one() -> None:
    ledger = ModelLedger()
    model = _Probe()
    ledger.admit(model)
    with pytest.raises(ValueError, match="reused"):
        ledger.admit(model)
    tracked = weakref.ref(model)
    del model
    gc.collect()
    assert tracked() is None
    assert ledger.live_count() == 0
    ledger.admit(_Probe())


def test_membrane_graph_is_cleared_after_the_step_and_not_during_the_window() -> None:
    torch.manual_seed(0)
    model = CrossAxialThreeBranch(
        ThreeBranchConfig(
            out_channels=1,
            kernel_size=1,
            stride=1,
            padding=0,
            spatial_pool=(1, 1),
            n_temporal_bins=2,
            n_classes=6,
            learn_beta=False,
            bias=False,
            share_conv=False,
        )
    )
    with torch.no_grad():
        for branch in (model.xy, model.yz, model.xz):
            branch.conv.weight.fill_(2.0)
    requires_grad: list[bool] = []
    opening_abs: list[float] = []
    original = model.xy.lif.forward

    def wrapped(current: torch.Tensor, mem: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        requires_grad.append(False if mem is None else bool(mem.requires_grad))
        if len(requires_grad) % 4 == 1:
            opening_abs.append(0.0 if mem is None else float(mem.detach().abs().sum()))
        return original(current, mem)

    model.xy.lif.forward = wrapped
    frame = torch.ones(1, 4, 1, 4, 4)
    before = model.xy.conv.weight.detach().clone()
    for _label in (0, 1):
        _train_window(model, torch.optim.Adam(model.parameters(), lr=1e-3), (frame, frame, frame), _label)
    assert opening_abs == [0.0, 0.0]
    assert requires_grad[0] is False
    assert requires_grad[4] is False
    assert requires_grad[1:4] == [True, True, True]
    assert requires_grad[5:8] == [True, True, True]
    assert not torch.equal(model.xy.conv.weight, before)
    assert model.xy.lif.mem.grad_fn is None
    assert model.yz.lif.mem.grad_fn is None
    assert model.xz.lif.mem.grad_fn is None


def test_candidate_records_serialize_without_a_selected_gain() -> None:
    payload = {
        "candidates": [
            candidate_record(TrajectoryCandidate(4.0)),
            candidate_record(DeltaCandidate(2.0, 0.1)),
        ],
        "selected": None,
        "status": "interrupted",
    }
    decoded = json.loads(json.dumps(payload))
    assert decoded["candidates"] == [
        {"method": "trajectory", "gain": 4.0},
        {"method": "delta", "gain": 2.0, "threshold_g": 0.1},
    ]
    assert decoded["selected"] is None
    assert "TrajectoryCandidate" not in json.dumps(payload)


def test_budgets_are_logged_before_a_stopped_search() -> None:
    plan = calibration_plan()
    assert plan["trajectory"]["n_fits"] == 15
    assert plan["trajectory"]["optimizer_steps"] == 360
    assert plan["delta"]["n_fits"] == 45
    assert plan["delta"]["optimizer_steps"] == 1080
    assert plan["trajectory_wall_clock_s"] == 30 * 60
    assert plan["delta_wall_clock_s"] == 60 * 60
    assert plan["max_rss_bytes"] == 1_342_177_280
    assert plan["matched_tuning"] is False
    assert aggregate_candidate_score(((0.0, 0.0, 0.0, 0.0, 0.0, 6.0),) * 4 + ((0.0, 0.0, 0.0, 0.0, 0.0, 30.0),)) == pytest.approx(
        mean_subject_losses((1.0, 1.0, 1.0, 1.0, 5.0))
    )
    calls = {"n": 0}

    def clock() -> float:
        calls["n"] += 1
        return 0.0 if calls["n"] == 1 else 10_000.0

    made: list[nn.Module] = []
    log: dict[str, object] = {}
    with pytest.raises(CalibrationStop, match="wall_clock") as caught:
        run_candidate_search(
            "trajectory",
            _folds(),
            model_factory=_factory(made),
            clock=clock,
            log=log,
        )
    assert made == []
    assert caught.value.completed_steps == 0
    assert log["budget"]["n_fits"] == 15
    assert log["budget"]["optimizer_steps"] == 360
    assert log["matched_tuning"] is False
    assert log["candidates"] == [
        {"method": "trajectory", "gain": 1.0},
        {"method": "trajectory", "gain": 2.0},
        {"method": "trajectory", "gain": 4.0},
    ]
    assert log["status"] == "interrupted"
    assert log["selected"] is None
    interrupted = log["interrupted_fold"]
    assert interrupted["stop_reason"] == "wall_clock"
    assert interrupted["candidate"] == {"method": "trajectory", "gain": 1.0}
    assert interrupted["score_subject_id"] == 25
    assert interrupted["completed_steps"] == 0
    assert interrupted["scored_windows"] == 0
    json.dumps(log)
    delta_log: dict[str, object] = {}
    calls["n"] = 0
    with pytest.raises(CalibrationStop):
        run_candidate_search(
            "delta",
            _folds(),
            model_factory=_factory(made),
            clock=clock,
            log=delta_log,
        )
    assert delta_log["budget"]["n_fits"] == 45
    assert delta_log["budget"]["optimizer_steps"] == 1080
    assert delta_log["wall_clock_s"] == DELTA_CALIBRATION_SECONDS
    assert len(delta_log["candidates"]) == 9
    with pytest.raises(ValueError, match="25, 26, 27, 28, and 29"):
        run_candidate_search("trajectory", (_fold(25),) * 5, model_factory=_factory(made), log={})
