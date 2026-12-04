"""Synthetic stage-A execution. No UCI archive reads and no real campaign."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn

from crossaxial_snn.delta_encoding import encode_delta_window
from crossaxial_snn.encoder import encode_window
from crossaxial_snn.three_branch import CrossAxialThreeBranch, ThreeBranchConfig
from crossaxial_snn.uci_har import ACTIVITY_NAMES, UciHarWindows
from crossaxial_snn.uci_har_calibration import (
    CalibrationWindow,
    DeltaCandidate,
    TrajectoryCandidate,
    _release_hidden_state,
    _score_window,
    _train_window,
    fresh_calibration_model,
)
from crossaxial_snn.uci_har_recognition import (
    CALIBRATION_SUBJECTS,
    DELTA_CALIBRATION_SECONDS,
    FIT_SECONDS,
    FIT_SUBJECTS,
    MAX_RSS_BYTES,
    TRAJECTORY_CALIBRATION_SECONDS,
    VALIDATION_SECONDS,
)
from crossaxial_snn.uci_har_representative import (
    FROZEN_DELTA_GAIN,
    FROZEN_DELTA_THRESHOLD_G,
    FROZEN_TRAJECTORY_GAIN,
    MAX_FIT_STEPS,
    WINDOW_SECONDS,
)
from crossaxial_snn.uci_har_stage_a import HELD_OUT_SUBJECTS, plan_stage_a_fold
import crossaxial_snn.uci_har_stage_a_run as stage_a_run
from crossaxial_snn.uci_har_stage_a_run import (
    StageAStop,
    CAMPAIGN_CONTINUATION_PROCEDURE,
    _append_journal,
    _atomic_write,
    _claim_lock_path,
    _forget_live_campaign_holder,
    _finalize_stop,
    _fit_method,
    _read_journal,
    _require_distinct_stage_paths,
    _require_fit_budget,
    _resolve_stage_path,
    _score_outer,
    _select_windows,
    _stage_file,
    _validate_inner,
    _write_checkpoint,
    aggregate_campaign,
    audit_campaign,
    claim_fold,
    ensure_manifest,
    reviewed_campaign_continuation,
    run_campaign,
    run_outer_fold,
    select_stage_a_candidate,
)

ROOT = Path(__file__).resolve().parents[1]


class Scripted(nn.Module):
    """Tiny stand-in. Logits ignore the frames; spikes stay positive."""

    def __init__(self, spikes: float = 1.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))
        self.spikes = spikes

    def forward_train(
        self,
        first: torch.Tensor,
        second: torch.Tensor,
        third: torch.Tensor,
    ) -> SimpleNamespace:
        logits = torch.zeros(1, 6) + self.weight
        spikes = torch.ones(1) + self.weight * 0
        spikes = spikes + (self.spikes - 1.0)
        return SimpleNamespace(logits=logits, spike_counts=spikes)


class NanGradient(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))

    def forward_train(
        self,
        first: torch.Tensor,
        second: torch.Tensor,
        third: torch.Tensor,
    ) -> SimpleNamespace:
        logits = torch.zeros(1, 6) + self.weight
        logits.register_hook(lambda _grad: torch.full_like(_grad, float("nan")))
        return SimpleNamespace(logits=logits, spike_count=torch.ones(1))


class Boom:
    def __getattr__(self, name: str) -> object:
        raise AssertionError(f"dataset accessed via {name}")


def _dataset() -> UciHarWindows:
    rows: list[np.ndarray] = []
    subjects: list[int] = []
    activities: list[int] = []
    for subject, marker in ((1, 101.0), (30, 130.0)):
        for activity in range(1, 7):
            rows.append(np.full((4, 3), marker, dtype=np.float64))
            subjects.append(subject)
            activities.append(activity)
    for subject in range(2, 30):
        for activity in range(1, 7):
            for copy in range(2):
                signal = np.zeros((4, 3), dtype=np.float64)
                signal[0, 0] = float(subject)
                signal[0, 1] = float(activity)
                signal[0, 2] = float(copy)
                rows.append(signal)
                subjects.append(subject)
                activities.append(activity)
    return UciHarWindows(
        acceleration_g=np.stack(rows),
        activity_id=np.asarray(activities, dtype=np.int64),
        subject_id=np.asarray(subjects, dtype=np.int64),
        source_partition=np.asarray(["train"] * len(subjects)),
        activity_names=ACTIVITY_NAMES,
    )


def _factory(candidate: TrajectoryCandidate | DeltaCandidate) -> Scripted:
    return Scripted()


def _statuses(manifest: dict[str, object]) -> dict[int, str]:
    entries = manifest["entries"]
    assert isinstance(entries, list)
    return {int(entry["held_out_subject"]): str(entry["status"]) for entry in entries}


def test_completed_entry_points_keep_their_defaults() -> None:
    assert CALIBRATION_SUBJECTS == (25, 26, 27, 28, 29)
    assert FIT_SUBJECTS == tuple(range(2, 25))
    assert MAX_FIT_STEPS == 276
    assert FROZEN_TRAJECTORY_GAIN == 4.0
    assert FROZEN_DELTA_GAIN == 4.0
    assert FROZEN_DELTA_THRESHOLD_G == 0.05
    source = (ROOT / "src/crossaxial_snn/uci_har_stage_a_run.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    called: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                called.add(func.id)
            elif isinstance(func, ast.Attribute):
                called.add(func.attr)
    forbidden = {
        "score_validation",
        "plan_calibration",
        "plan_representative_fit",
        "freeze_representative_pair",
        "run_representative_fit",
        "run_uci_har_calibration",
        "prepare_representative_fit",
        "load_uci_har",
    }
    assert called.isdisjoint(forbidden)


def test_invalid_fold_is_rejected_before_the_dataset_is_touched(tmp_path: Path) -> None:
    for subject in (1, 30, 0, 31):
        with pytest.raises(ValueError, match="2\\.\\.29"):
            run_outer_fold(Boom(), subject, tmp_path, model_factory=_factory)  # type: ignore[arg-type]
    assert not (tmp_path / "outputs").exists()


def test_every_fold_can_be_claimed_once_and_then_cannot_restart(tmp_path: Path) -> None:
    manifest = ensure_manifest(tmp_path)
    assert _statuses(manifest) == {subject: "not-started" for subject in HELD_OUT_SUBJECTS}
    for subject in HELD_OUT_SUBJECTS:
        entry = claim_fold(tmp_path, subject)
        assert entry["status"] == "attempted"
        assert entry["configuration_sha256"]
        assert entry["configuration"]["reuses_subject1_winners"] is False
    claimed = ensure_manifest(tmp_path)
    assert set(_statuses(claimed)) == set(range(2, 30))
    assert set(_statuses(claimed).values()) == {"attempted"}
    with pytest.raises(ValueError, match="cannot be restarted"):
        claim_fold(tmp_path, 2)


def test_roster_selection_keeps_subjects_1_30_and_h_out_of_training() -> None:
    dataset = _dataset()
    for subject in HELD_OUT_SUBJECTS:
        plan = plan_stage_a_fold(subject)
        allowed = set(plan["calibration_subjects"]) | set(plan["fit_subjects"])
        calibration = _select_windows(
            dataset,
            subjects=plan["calibration_subjects"],  # type: ignore[arg-type]
            per_activity=1,
            allowed=allowed,
        )
        fit = _select_windows(
            dataset,
            subjects=plan["fit_subjects"],  # type: ignore[arg-type]
            per_activity=2,
            allowed=allowed,
        )
        assert {window.subject_id for window in calibration} == set(plan["calibration_subjects"])
        assert {window.subject_id for window in fit} == set(plan["fit_subjects"])
        assert len(calibration) == 30
        assert len(fit) == 264
        assert subject not in {window.subject_id for window in (*calibration, *fit)}
        assert not ({1, 30} & {window.subject_id for window in (*calibration, *fit)})
        assert [window.row_index for window in fit] == sorted(window.row_index for window in fit)
    early = plan_stage_a_fold(2)
    late = plan_stage_a_fold(25)
    assert early["calibration_subjects"] != late["calibration_subjects"]
    assert 24 in late["calibration_subjects"]
    assert 24 not in late["fit_subjects"]
    with pytest.raises(ValueError, match="capped at 264"):
        _require_fit_budget(tuple(range(265)))  # type: ignore[arg-type]


def test_candidate_rules_keep_eligibility_and_the_earlier_tie() -> None:
    tied = select_stage_a_candidate(
        "trajectory",
        [[1.0, 1.0, 1.0, 1.0, 1.0] for _candidate in range(3)],
        [[1.0, 1.0, 1.0, 1.0, 1.0] for _candidate in range(3)],
    )
    assert isinstance(tied, TrajectoryCandidate)
    assert tied.gain == 1.0
    eligible = select_stage_a_candidate(
        "delta",
        [[1.0, 1.0, 1.0, 1.0, 1.0] for _candidate in range(9)],
        [[0.0, 0.0, 0.0, 0.0, 0.0] for _candidate in range(8)] + [[1.0, 1.0, 1.0, 1.0, 1.0]],
    )
    assert isinstance(eligible, DeltaCandidate)
    assert (eligible.gain, eligible.threshold_g) == (4.0, 0.2)
    with pytest.raises(ValueError, match="no eligible candidate"):
        select_stage_a_candidate(
            "trajectory",
            [[1.0, 1.0, 1.0, 1.0, 1.0] for _candidate in range(3)],
            [[0.0, 0.0, 0.0, 0.0, 0.0] for _candidate in range(3)],
        )


def test_fold_executes_the_budgets_and_opens_h_only_after_both_checkpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[float] = []
    thresholds: list[float] = []
    real_encode = encode_window
    real_delta = encode_delta_window

    def spy_encode(signal: np.ndarray) -> np.ndarray:
        if float(np.max(signal)) in {101.0, 130.0}:
            raise AssertionError("sealed acceleration was encoded")
        seen.append(float(signal[0, 0]))
        return real_encode(signal)

    def spy_delta(signal: np.ndarray, threshold_g: float) -> np.ndarray:
        if float(np.max(signal)) in {101.0, 130.0}:
            raise AssertionError("sealed acceleration was encoded")
        thresholds.append(float(threshold_g))
        seen.append(float(signal[0, 0]))
        return real_delta(signal, threshold_g)

    monkeypatch.setattr("crossaxial_snn.uci_har_stage_a_run.encode_window", spy_encode)
    monkeypatch.setattr("crossaxial_snn.uci_har_stage_a_run.encode_delta_window", spy_delta)
    protected = tmp_path / "outputs/checkpoints/trajectory_representative.pt"
    protected.parent.mkdir(parents=True)
    protected.write_bytes(b"subject-1")
    entry = run_outer_fold(_dataset(), 2, tmp_path, model_factory=_factory, clock=lambda: 0.0, rss_bytes=lambda: 0)
    assert entry["selected"]["trajectory"] == {"gain": 1.0}
    assert entry["selected"]["delta"] == {"gain": 1.0, "threshold_g": 0.05}
    assert entry["selected"]["trajectory"]["gain"] != FROZEN_TRAJECTORY_GAIN
    assert entry["optimizer_steps_taken"] == 1968
    assert entry["score_optimizer_steps"] == 0
    assert entry["status"] == "complete"
    phases = entry["encoded_subjects"]
    assert 1 not in seen and 30 not in seen and 101.0 not in seen and 130.0 not in seen
    assert 2 in seen
    holds = entry["inner_holds"]
    assert isinstance(holds, list)
    trajectory_holds = [row for row in holds if row["method"] == "trajectory"]
    assert {row["score_subject_id"] for row in trajectory_holds} == {25, 26, 27, 28, 29}
    assert all(row["score_subject_id"] not in row["updated_subject_ids"] for row in holds)
    records = entry["candidate_records"]
    assert isinstance(records, dict)
    assert len(records["trajectory"]) == 3
    assert len(records["delta"]) == 9
    for record in [*records["trajectory"], *records["delta"]]:
        assert len(record["subject_losses"]) == 5
        assert len(record["subject_spike_counts"]) == 5
        assert record["eligible"] is True
        assert record["aggregate_score"] is not None
    for record in records["trajectory"]:
        scored_once = [
            row["score_subject_id"]
            for row in trajectory_holds
            if row["candidate"] == record["candidate"]
        ]
        assert scored_once == [25, 26, 27, 28, 29]
    assert set(thresholds) == {0.05, 0.1, 0.2}
    results = entry["results"]
    assert isinstance(results, dict)
    for method in ("trajectory", "delta"):
        method_result = results[method]
        assert method_result["optimizer_steps"] == 0
        assert method_result["raw_encoder_event_total"] != method_result["neural_snn_spike_count"]
        windows = method_result["event_windows"]
        rebuilt = [[0 for _column in range(6)] for _row in range(6)]
        for window in windows:
            rebuilt[window["activity_id"] - 1][window["predicted_activity_id"] - 1] += 1
        assert rebuilt == method_result["confusion_matrix"]["counts"]
    summary = aggregate_campaign(ensure_manifest(tmp_path))
    assert summary["n_planned"] == 28
    assert summary["n_accuracy"] == 1
    assert summary["n_macro_f1"] == 1
    trajectory_windows = results["trajectory"]["event_windows"]
    delta_windows = results["delta"]["event_windows"]
    trajectory_mean = results["trajectory"]["raw_encoder_event_total"] / len(trajectory_windows)
    delta_mean = results["delta"]["raw_encoder_event_total"] / len(delta_windows)
    assert summary["trajectory_mean_raw_events_per_window"] == pytest.approx(trajectory_mean)
    assert summary["delta_mean_raw_events_per_window"] == pytest.approx(delta_mean)
    assert summary["trajectory_events_per_second"] == pytest.approx(trajectory_mean / WINDOW_SECONDS)
    assert summary["trajectory_minus_delta_events_per_window"] == pytest.approx(trajectory_mean - delta_mean)
    assert summary["trajectory_mean_raw_events_per_window"] != results["trajectory"]["neural_snn_spike_count"]
    assert protected.read_bytes() == b"subject-1"
    with pytest.raises(ValueError, match="cannot be restarted"):
        run_outer_fold(_dataset(), 2, tmp_path, model_factory=_factory, clock=lambda: 0.0, rss_bytes=lambda: 0)


def test_a_claimed_fold_is_not_restarted_after_a_crash(tmp_path: Path) -> None:
    claimed = claim_fold(tmp_path, 24)
    digest = claimed["configuration_sha256"]
    with pytest.raises(ValueError, match="cannot be restarted"):
        run_outer_fold(_dataset(), 24, tmp_path, model_factory=_factory, clock=lambda: 0.0, rss_bytes=lambda: 0)
    manifest = ensure_manifest(tmp_path)
    entry = next(item for item in manifest["entries"] if item["held_out_subject"] == 24)
    assert entry["status"] == "attempted"
    assert entry["configuration_sha256"] == digest
    assert _statuses(manifest)[2] == "not-started"


def test_missing_class_rss_and_time_caps_stop_without_encoding_h(tmp_path: Path) -> None:
    source = _dataset()
    activity_id = np.array(source.activity_id)
    sitting = np.flatnonzero((source.subject_id == 25) & (activity_id == 4))
    activity_id[sitting] = 1
    dataset = UciHarWindows(
        acceleration_g=source.acceleration_g,
        activity_id=activity_id,
        subject_id=source.subject_id,
        source_partition=source.source_partition,
        activity_names=source.activity_names,
    )
    with pytest.raises(StageAStop, match="missing class SITTING for subject 25"):
        run_outer_fold(dataset, 2, tmp_path, model_factory=_factory, clock=lambda: 0.0, rss_bytes=lambda: 0)
    failed = next(item for item in ensure_manifest(tmp_path)["entries"] if item["held_out_subject"] == 2)
    assert failed["status"] == "incomplete"
    assert failed["encoded_subjects"] == []

    def clock() -> float:
        clock.calls += 1  # type: ignore[attr-defined]
        return 0.0 if clock.calls == 1 else TRAJECTORY_CALIBRATION_SECONDS  # type: ignore[attr-defined]

    clock.calls = 0  # type: ignore[attr-defined]
    with pytest.raises(StageAStop, match="wall_clock"):
        run_outer_fold(_dataset(), 3, tmp_path, model_factory=_factory, clock=clock, rss_bytes=lambda: 0)
    timed = next(item for item in ensure_manifest(tmp_path)["entries"] if item["held_out_subject"] == 3)
    assert timed["status"] == "incomplete"
    assert timed["stop_reason"] == "wall_clock"
    assert 3 not in timed["encoded_subjects"]

    with pytest.raises(StageAStop, match="rss"):
        run_outer_fold(
            _dataset(),
            4,
            tmp_path,
            model_factory=_factory,
            clock=lambda: 0.0,
            rss_bytes=lambda: MAX_RSS_BYTES + 1,
        )
    limited = next(item for item in ensure_manifest(tmp_path)["entries"] if item["held_out_subject"] == 4)
    assert limited["status"] == "incomplete"
    assert limited["stop_reason"] == "rss"


def test_invalid_gradient_and_checkpoint_failure_are_durable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def nan_factory(_candidate: TrajectoryCandidate | DeltaCandidate) -> NanGradient:
        return NanGradient()

    with pytest.raises(StageAStop, match="non-finite gradient"):
        run_outer_fold(_dataset(), 5, tmp_path, model_factory=nan_factory, clock=lambda: 0.0, rss_bytes=lambda: 0)
    failed = next(item for item in ensure_manifest(tmp_path)["entries"] if item["held_out_subject"] == 5)
    assert failed["status"] == "incomplete"
    assert 5 not in failed["encoded_subjects"]
    assert int(failed.get("optimizer_steps_completed") or 0) == 0

    def broken_save(*_args: object, **_kwargs: object) -> None:
        raise OSError("disk")

    monkeypatch.setattr("crossaxial_snn.uci_har_stage_a_run.torch.save", broken_save)
    model = Scripted()
    target = tmp_path / "outputs/checkpoints/stage_a/fold_06/trajectory.pt"
    with pytest.raises(ValueError, match="checkpoint write failed"):
        _write_checkpoint(model, target)
    assert not target.exists()


def test_score_cap_is_shared_by_both_methods(tmp_path: Path) -> None:
    dataset = _dataset()
    claim_fold(tmp_path, 6)
    manifest = ensure_manifest(tmp_path)
    entry = next(item for item in manifest["entries"] if item["held_out_subject"] == 6)
    model = Scripted()

    digests = {}
    for method in ("trajectory", "delta"):
        digest, _path = _write_checkpoint(model, _stage_file(tmp_path, entry, f"{method}_checkpoint"))
        digests[method] = digest
    entry["checkpoints"] = {
        method: {"sha256": digest, "path": method} for method, digest in digests.items()
    }
    entry["selected"] = {
        "trajectory": {"gain": 1.0},
        "delta": {"gain": 2.0, "threshold_g": 0.2},
    }
    entry["configuration"] = {
        "calibration_subjects": [25, 26, 27, 28, 29],
        "fit_subjects": list(range(2, 6)) + list(range(7, 25)),
        "reuses_subject1_winners": False,
        "budgets": {"reuses_subject1_winners": False},
    }

    class Clock:
        def __init__(self) -> None:
            self.t = 0.0

        def __call__(self) -> float:
            return self.t

    clock = Clock()

    def on_phase(name: str) -> None:
        if name == "outer-score-delta":
            clock.t = VALIDATION_SECONDS + 1

    with pytest.raises(StageAStop, match="wall_clock"):
        _score_outer(
            dataset,
            entry,
            root=tmp_path,
            factory=_factory,
            clock=clock,
            rss_bytes=lambda: 0,
            should_stop=None,
            phase=on_phase,
            trace=[],
        )
    assert VALIDATION_SECONDS < clock.t < FIT_SECONDS
    assert clock.t < DELTA_CALIBRATION_SECONDS


def test_campaign_stop_leaves_the_remaining_folds_not_started(tmp_path: Path) -> None:
    manifest = run_campaign(
        Boom(),  # type: ignore[arg-type]
        tmp_path,
        model_factory=_factory,
        should_stop=lambda: True,
    )
    assert manifest["campaign_status"] == "stopped"
    assert _statuses(manifest) == {subject: "not-started" for subject in HELD_OUT_SUBJECTS}


def test_subject_level_denominators_do_not_pool_windows() -> None:
    entries = []
    for subject in HELD_OUT_SUBJECTS:
        entries.append(
            {
                "held_out_subject": subject,
                "status": "not-started",
                "accuracy_published": False,
                "macro_f1_published": False,
                "missing_classes": [],
            }
        )
    entries[0]["status"] = "complete"
    entries[0]["accuracy_published"] = True
    entries[0]["macro_f1_published"] = False
    entries[0]["missing_classes"] = ["LAYING"]
    entries[1]["status"] = "complete"
    entries[1]["accuracy_published"] = True
    entries[1]["macro_f1_published"] = True
    entries[1]["missing_classes"] = []
    entries[1]["results"] = {
        "trajectory": {
            "accuracy": 1.0,
            "macro_f1": 0.4,
            "raw_encoder_event_total": 40,
            "event_windows": [{}, {}],
            "neural_snn_spike_count": 9,
        },
        "delta": {
            "accuracy": 0.75,
            "macro_f1": 0.2,
            "raw_encoder_event_total": 40,
            "event_windows": [{}, {}],
            "neural_snn_spike_count": 3,
        },
    }
    entries[0]["results"] = {
        "trajectory": {
            "accuracy": 0.5,
            "macro_f1": None,
            "raw_encoder_event_total": 120,
            "event_windows": [{}, {}],
            "neural_snn_spike_count": 1000,
        },
        "delta": {
            "accuracy": 0.25,
            "macro_f1": None,
            "raw_encoder_event_total": 20,
            "event_windows": [{}, {}],
            "neural_snn_spike_count": 1,
        },
    }
    entries[2]["status"] = "partial-score"
    entries[2]["results"] = {
        "trajectory": {
            "accuracy": 1.0,
            "raw_encoder_event_total": 100000,
            "event_windows": [{}],
        },
        "delta": {
            "accuracy": 1.0,
            "raw_encoder_event_total": 100000,
            "event_windows": [{}],
        },
    }
    entries[3]["status"] = "incomplete"
    entries[3]["results"] = entries[2]["results"]
    summary = aggregate_campaign({"entries": entries})
    assert summary["n_accuracy"] == 2
    assert summary["n_macro_f1"] == 1
    assert summary["trajectory_accuracy"] == pytest.approx(0.75)
    assert summary["trajectory_macro_f1"] == pytest.approx(0.4)
    assert summary["delta_macro_f1"] == pytest.approx(0.2)
    assert summary["trajectory_mean_raw_events_per_window"] == pytest.approx(40.0)
    assert summary["delta_mean_raw_events_per_window"] == pytest.approx(15.0)
    assert summary["trajectory_events_per_second"] == pytest.approx(40.0 / WINDOW_SECONDS)
    assert summary["delta_events_per_second"] == pytest.approx(15.0 / WINDOW_SECONDS)
    assert summary["trajectory_minus_delta_events_per_window"] == pytest.approx(25.0)


def _window(row_index: int, subject_id: int, activity_id: int) -> CalibrationWindow:
    return CalibrationWindow(
        row_index=row_index,
        subject_id=subject_id,
        activity_id=activity_id,
        acceleration_g=np.zeros((4, 3), dtype=np.float64),
    )


def _inner_fold(score_subject: int = 25) -> tuple[list[CalibrationWindow], list[CalibrationWindow], tuple[int, ...]]:
    subjects = (25, 26, 27, 28, 29)
    fit: list[CalibrationWindow] = []
    row_index = 100
    for subject in subjects:
        if subject == score_subject:
            continue
        for activity in range(1, 7):
            fit.append(_window(row_index, subject, activity))
            row_index += 1
    score = [_window(row_index + activity, score_subject, activity) for activity in range(1, 7)]
    return fit, score, subjects


def _entry(manifest: dict[str, object], subject: int) -> dict[str, object]:
    return next(item for item in manifest["entries"] if item["held_out_subject"] == subject)


def test_inner_fold_validator_rejects_a_broken_roster() -> None:
    fit, score, subjects = _inner_fold()
    _validate_inner(fit, score, 25, subjects, 2)
    overlapped = list(score)
    overlapped[0] = _window(fit[0].row_index, 25, 1)
    with pytest.raises(ValueError, match="overlap"):
        _validate_inner(fit, overlapped, 25, subjects, 2)
    sealed = list(fit)
    sealed[0] = _window(fit[0].row_index, 1, fit[0].activity_id)
    with pytest.raises(ValueError, match="calibration group|sealed|parameter update"):
        _validate_inner(sealed, score, 25, subjects, 2)
    with pytest.raises(ValueError, match="five calibration subjects"):
        _validate_inner(fit, score, 25, (25, 26, 27, 28), 2)
    with pytest.raises(ValueError, match="outside the calibration group"):
        _validate_inner(fit, score, 25, (2, 26, 27, 28, 29), 2)
    duplicate = list(fit)
    duplicate[0] = _window(fit[0].row_index, fit[0].subject_id, 2)
    with pytest.raises(ValueError, match="exactly one window per activity"):
        _validate_inner(duplicate, score, 25, subjects, 2)


def test_membrane_is_cleared_after_each_window_and_not_during_it() -> None:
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
    frame = torch.ones(1, 4, 1, 4, 4)
    seen: list[tuple[float, bool]] = []
    original = model.xy.lif.forward

    def wrapped(current: torch.Tensor, mem: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if mem is None:
            seen.append((0.0, False))
        else:
            seen.append((float(mem.detach().abs().sum()), mem.grad_fn is not None))
        return original(current, mem)

    model.xy.lif.forward = wrapped
    model.forward_train(frame, frame, frame)
    assert len(seen) == 4
    assert seen[0] == (0.0, False)
    assert seen[1][1] is True
    assert seen[2][1] is True
    assert seen[3][1] is True
    held = model.xy.lif.mem
    assert held.grad_fn is not None
    _release_hidden_state(model)
    assert model.xy.lif.mem is not held
    assert model.xy.lif.mem.grad_fn is None
    assert float(model.xy.lif.mem.abs().sum()) == 0.0
    _score_window(model, (frame, frame, frame), 0)
    assert model.xy.lif.mem.grad_fn is None
    assert float(model.xy.lif.mem.abs().sum()) == 0.0
    _train_window(model, torch.optim.Adam(model.parameters(), lr=1e-3), (frame, frame, frame), 0)
    assert model.xy.lif.mem.grad_fn is None
    assert float(model.xy.lif.mem.abs().sum()) == 0.0


def test_exclusive_claim_rejects_a_second_process_before_encoding(tmp_path: Path) -> None:
    results: list[str] = []
    barrier = threading.Barrier(2)

    def claim() -> None:
        barrier.wait()
        try:
            claim_fold(tmp_path, 8)
        except ValueError as exc:
            results.append(str(exc))
        else:
            results.append("claimed")

    threads = [threading.Thread(target=claim) for _index in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results.count("claimed") == 1
    assert any("cannot be restarted" in item for item in results)
    with pytest.raises(ValueError, match="cannot be restarted"):
        run_outer_fold(Boom(), 8, tmp_path, model_factory=_factory, clock=lambda: 0.0, rss_bytes=lambda: 0)  # type: ignore[arg-type]
    claim_path = tmp_path / "outputs/results/stage_a/fold_08/claim.json"
    assert json.loads(claim_path.read_text(encoding="utf-8"))["restartable"] is False
    assert _entry(ensure_manifest(tmp_path), 8)["status"] == "attempted"


def test_a_lock_blocks_a_fold_that_is_still_marked_not_started(tmp_path: Path) -> None:
    ensure_manifest(tmp_path)
    lock = _claim_lock_path(tmp_path, plan_stage_a_fold(11))
    lock.parent.mkdir(parents=True)
    lock.write_text("held_out=11\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot be restarted"):
        run_outer_fold(Boom(), 11, tmp_path, model_factory=_factory, clock=lambda: 0.0, rss_bytes=lambda: 0)  # type: ignore[arg-type]
    assert _entry(ensure_manifest(tmp_path), 11)["status"] == "not-started"


def test_artifact_paths_reject_escape_and_subject1_targets(tmp_path: Path) -> None:
    protected_files = [
        ROOT / "outputs/results/uci_har_subject1_validation.json",
        ROOT / "outputs/checkpoints/trajectory_representative.pt",
        ROOT / "outputs/checkpoints/delta_representative.pt",
    ]
    before = {path: path.read_bytes() for path in protected_files if path.is_file()}
    with pytest.raises(ValueError, match="path traversal"):
        _resolve_stage_path(tmp_path, "outputs/results/stage_a/../../checkpoints/trajectory_representative.pt")
    with pytest.raises(ValueError, match="subject-1 artifact"):
        _resolve_stage_path(tmp_path, "outputs/checkpoints/trajectory_representative.pt")
    paths = dict(plan_stage_a_fold(12)["artifact_paths"])
    paths["delta_checkpoint"] = paths["trajectory_checkpoint"]
    with pytest.raises(ValueError, match="artifact path collision"):
        _require_distinct_stage_paths(tmp_path, paths)
    outside = tmp_path / "outside"
    outside.mkdir()
    stage = tmp_path / "outputs/results/stage_a"
    stage.parent.mkdir(parents=True)
    stage.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink escape"):
        run_outer_fold(Boom(), 12, tmp_path, model_factory=_factory, clock=lambda: 0.0, rss_bytes=lambda: 0)  # type: ignore[arg-type]
    copied = tmp_path / "subject1-checkpoint"
    copied.write_bytes(b"subject-1")
    fold = tmp_path / "outputs/checkpoints/stage_a/fold_13"
    fold.mkdir(parents=True)
    link = fold / "trajectory.pt"
    link.symlink_to(copied)
    with pytest.raises(ValueError, match="symlink escape"):
        _resolve_stage_path(tmp_path, "outputs/checkpoints/stage_a/fold_13/trajectory.pt")
    assert copied.read_bytes() == b"subject-1"
    assert {path: path.read_bytes() for path in before} == before


def test_interruptions_leave_an_auditable_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def stop_on_first_step(progress: dict[str, object]) -> None:
        if progress["kind"] == "optimizer_step":
            raise StageAStop("wall_clock", {})

    with pytest.raises(StageAStop, match="wall_clock"):
        run_outer_fold(
            _dataset(),
            2,
            tmp_path,
            model_factory=_factory,
            clock=lambda: 0.0,
            rss_bytes=lambda: 0,
            after_progress=stop_on_first_step,
        )
    trained = _entry(ensure_manifest(tmp_path), 2)
    assert trained["status"] == "incomplete"
    assert trained["progress"]["optimizer_steps_completed"] == 1
    assert trained["progress"]["active_stage"] == "trajectory-calibration"
    assert trained["progress"]["active_candidate"] == {"gain": 1.0}
    assert trained["progress"]["active_inner_score_subject"] == 25
    assert trained["progress"]["stop_reason"] == "wall_clock"
    assert trained["progress"]["inner_score_windows_completed"] == 0
    with pytest.raises(ValueError, match="cannot be restarted"):
        run_outer_fold(Boom(), 2, tmp_path, model_factory=_factory, clock=lambda: 0.0, rss_bytes=lambda: 0)  # type: ignore[arg-type]

    def stop_on_first_inner_score(progress: dict[str, object]) -> None:
        if progress["kind"] == "inner_score":
            raise StageAStop("rss", {})

    with pytest.raises(StageAStop, match="rss"):
        run_outer_fold(
            _dataset(),
            3,
            tmp_path,
            model_factory=_factory,
            clock=lambda: 0.0,
            rss_bytes=lambda: 0,
            after_progress=stop_on_first_inner_score,
        )
    scored = _entry(ensure_manifest(tmp_path), 3)
    assert scored["status"] == "incomplete"
    assert scored["progress"]["inner_score_windows_completed"] == 1
    assert scored["progress"]["optimizer_steps_completed"] == 24
    assert scored["progress"]["active_inner_score_subject"] == 25
    assert scored["progress"]["stop_reason"] == "rss"

    dataset = _dataset()
    claimed = claim_fold(tmp_path, 9)
    windows = _select_windows(
        dataset,
        subjects=(3, 4),
        per_activity=1,
        allowed=set(plan_stage_a_fold(9)["fit_subjects"]),
    )

    def stop_fit(progress: dict[str, object]) -> None:
        if progress["kind"] == "optimizer_step":
            raise StageAStop("wall_clock", {})

    with pytest.raises(StageAStop, match="wall_clock"):
        _fit_method(
            windows,
            TrajectoryCandidate(1.0),
            method="trajectory",
            entry=claimed,
            root=tmp_path,
            factory=_factory,
            clock=lambda: 0.0,
            rss_bytes=lambda: 0,
            should_stop=None,
            phase=lambda _name: None,
            trace=[],
            wall_clock_s=FIT_SECONDS,
            after_progress=stop_fit,
        )
    _finalize_stop(tmp_path, 9, "wall_clock", [])
    fitted = _entry(ensure_manifest(tmp_path), 9)
    assert fitted["status"] == "incomplete"
    assert fitted["progress"]["active_stage"] == "trajectory-fit"
    assert fitted["progress"]["optimizer_steps_completed"] == 1
    assert fitted["progress"]["stop_reason"] == "wall_clock"

    checkpoint_entry = claim_fold(tmp_path, 10)
    one_window = windows[:1]

    def broken_save(*_args: object, **_kwargs: object) -> None:
        raise OSError("disk")

    monkeypatch.setattr("crossaxial_snn.uci_har_stage_a_run.torch.save", broken_save)
    with pytest.raises(ValueError, match="checkpoint write failed"):
        _fit_method(
            one_window,
            TrajectoryCandidate(1.0),
            method="trajectory",
            entry=checkpoint_entry,
            root=tmp_path,
            factory=_factory,
            clock=lambda: 0.0,
            rss_bytes=lambda: 0,
            should_stop=None,
            phase=lambda _name: None,
            trace=[],
            wall_clock_s=FIT_SECONDS,
            after_progress=None,
        )
    _finalize_stop(tmp_path, 10, "checkpoint write failed", [])
    saved = _entry(ensure_manifest(tmp_path), 10)
    assert saved["status"] == "incomplete"
    assert saved["progress"]["optimizer_steps_completed"] == 1
    assert not _stage_file(tmp_path, saved, "trajectory_checkpoint").exists()

    original_write = stage_a_run._atomic_write

    def fail_manifest(path: Path, payload: dict[str, object]) -> None:
        entries = payload.get("entries")
        if path.name == "manifest.json" and isinstance(entries, list):
            for item in entries:
                if (
                    isinstance(item, dict)
                    and item.get("held_out_subject") == 14
                    and int(item.get("optimizer_steps_completed") or 0) > 0
                ):
                    raise OSError("manifest persistence failed")
        original_write(path, payload)

    monkeypatch.setattr(stage_a_run, "_atomic_write", fail_manifest)
    with pytest.raises(OSError, match="manifest persistence failed"):
        run_outer_fold(
            _dataset(),
            14,
            tmp_path,
            model_factory=_factory,
            clock=lambda: 0.0,
            rss_bytes=lambda: 0,
        )
    persisted = _entry(ensure_manifest(tmp_path), 14)
    assert persisted["status"] == "attempted"
    journal = _read_journal(tmp_path / "outputs/results/stage_a/fold_14/journal.jsonl")
    assert journal[-1]["kind"] == "optimizer_step"
    assert journal[-1]["optimizer_steps_completed"] == 1
    with pytest.raises(ValueError, match="cannot be restarted"):
        run_outer_fold(Boom(), 14, tmp_path, model_factory=_factory, clock=lambda: 0.0, rss_bytes=lambda: 0)  # type: ignore[arg-type]


def _prepare_score(tmp_path: Path, subject: int) -> dict[str, object]:
    entry = claim_fold(tmp_path, subject)
    digests = {}
    for method in ("trajectory", "delta"):
        digest, _path = _write_checkpoint(Scripted(), _stage_file(tmp_path, entry, f"{method}_checkpoint"))
        digests[method] = digest
    entry["checkpoints"] = {method: {"sha256": digest, "path": method} for method, digest in digests.items()}
    entry["selected"] = {
        "trajectory": {"gain": 1.0},
        "delta": {"gain": 1.0, "threshold_g": 0.05},
    }
    return entry


def test_partial_outer_scores_keep_finished_rows_and_do_not_resume(tmp_path: Path) -> None:
    dataset = _dataset()
    first = _prepare_score(tmp_path, 15)

    def crash_first(progress: dict[str, object]) -> None:
        assert progress["optimizer_steps_completed"] == 0
        if progress["method"] == "trajectory":
            raise RuntimeError("score crash")

    with pytest.raises(RuntimeError, match="score crash"):
        _score_outer(
            dataset,
            first,
            root=tmp_path,
            factory=_factory,
            clock=lambda: 0.0,
            rss_bytes=lambda: 0,
            should_stop=None,
            phase=lambda _name: None,
            trace=[],
            after_progress=crash_first,
        )
    rows = [row for row in _read_journal(_stage_file(tmp_path, first, "trajectory_calibration").parent / "journal.jsonl") if row["kind"] == "outer_score"]
    assert len(rows) == 1
    assert rows[0]["method"] == "trajectory"
    assert rows[0]["metrics_are_complete"] is False
    assert {"row_index", "activity_id", "predicted_activity_id", "total", "snn_spike_count"} <= set(rows[0])
    assert not _stage_file(tmp_path, first, "trajectory_score").exists()
    assert _entry(ensure_manifest(tmp_path), 15)["status"] == "attempted"
    with pytest.raises(ValueError, match="cannot be restarted"):
        run_outer_fold(Boom(), 15, tmp_path, model_factory=_factory, clock=lambda: 0.0, rss_bytes=lambda: 0)  # type: ignore[arg-type]

    second = _prepare_score(tmp_path, 16)

    def stop_second(progress: dict[str, object]) -> None:
        assert progress["optimizer_steps_completed"] == 0
        if progress["method"] == "delta":
            raise StageAStop("wall_clock", {})

    with pytest.raises(StageAStop, match="wall_clock") as caught:
        _score_outer(
            dataset,
            second,
            root=tmp_path,
            factory=_factory,
            clock=lambda: 0.0,
            rss_bytes=lambda: 0,
            should_stop=None,
            phase=lambda _name: None,
            trace=[],
            after_progress=stop_second,
        )
    assert str(caught.value.reason).startswith("partial-score:")
    _finalize_stop(tmp_path, 16, caught.value.reason, [(16, "outer-score")])
    partial = _entry(ensure_manifest(tmp_path), 16)
    assert partial["status"] == "partial-score"
    assert "results" not in partial
    assert partial["accuracy_published"] is False
    assert partial["macro_f1_published"] is False
    report = partial["partial_score"]
    assert report["metrics_are_complete"] is False
    assert len(report["rows_by_method"]["trajectory"]) == 12
    assert len(report["rows_by_method"]["delta"]) == 1
    assert not _stage_file(tmp_path, partial, "trajectory_score").exists()
    assert not _stage_file(tmp_path, partial, "delta_score").exists()
    with pytest.raises(ValueError, match="cannot be restarted"):
        run_outer_fold(Boom(), 16, tmp_path, model_factory=_factory, clock=lambda: 0.0, rss_bytes=lambda: 0)  # type: ignore[arg-type]


def test_one_campaign_process_can_update_the_manifest(tmp_path: Path) -> None:
    entered: list[int] = []
    errors: list[str] = []
    barrier = threading.Barrier(2)

    def claim(subject: int) -> None:
        barrier.wait()
        try:
            claim_fold(tmp_path, subject)
        except ValueError as exc:
            errors.append(str(exc))
        else:
            entered.append(subject)

    threads = [threading.Thread(target=claim, args=(subject,)) for subject in (4, 5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(entered) == 1
    assert len(errors) == 1
    assert "cannot be restarted" in errors[0]
    statuses = _statuses(ensure_manifest(tmp_path))
    assert statuses[entered[0]] == "attempted"
    loser = 5 if entered[0] == 4 else 4
    assert statuses[loser] == "not-started"
    with pytest.raises(ValueError, match="cannot be restarted"):
        run_outer_fold(Boom(), loser, tmp_path, model_factory=_factory, clock=lambda: 0.0, rss_bytes=lambda: 0)  # type: ignore[arg-type]
    assert _entry(ensure_manifest(tmp_path), loser)["status"] == "not-started"
    _forget_live_campaign_holder(tmp_path)
    with pytest.raises(ValueError, match="still active"):
        reviewed_campaign_continuation(tmp_path)
    with pytest.raises(ValueError, match="cannot be restarted"):
        run_outer_fold(Boom(), loser, tmp_path, model_factory=_factory, clock=lambda: 0.0, rss_bytes=lambda: 0)  # type: ignore[arg-type]
    manifest = json.loads((tmp_path / "outputs/results/stage_a/manifest.json").read_text(encoding="utf-8"))
    attempted = [item["held_out_subject"] for item in manifest["entries"] if item["status"] == "attempted"]
    assert attempted == [entered[0]]
    assert (tmp_path / "outputs/results/stage_a/campaign.lock").is_file()
    assert (tmp_path / f"outputs/results/stage_a/fold_{entered[0]:02d}/claim.lock").is_file()


def _hold_campaign_lock(root: Path) -> subprocess.Popen[str]:
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; "
            "from crossaxial_snn.uci_har_stage_a_run import hold_campaign_lock_for_parent; "
            "hold_campaign_lock_for_parent(Path(sys.argv[1]))",
            str(root),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )
    assert proc.stdout is not None
    ready = proc.stdout.readline()
    if ready.strip() != "ready":
        stderr = proc.stderr.read() if proc.stderr is not None else ""
        raise AssertionError(f"worker did not become ready: {ready!r} {stderr}")
    return proc


def test_live_flock_blocks_review_and_a_dead_worker_is_an_interrupted_attempt(tmp_path: Path) -> None:
    proc = _hold_campaign_lock(tmp_path)
    assert proc.stdin is not None
    try:
        with pytest.raises(ValueError, match="still active"):
            reviewed_campaign_continuation(tmp_path)
        lock = tmp_path / "outputs/results/stage_a/campaign.lock"
        lock.write_text(f"pid={os.getpid()}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="still active"):
            reviewed_campaign_continuation(tmp_path)
    finally:
        proc.kill()
        proc.wait(timeout=10)
    with pytest.raises(ValueError, match="cannot be restarted"):
        claim_fold(tmp_path, 2)
    claim = tmp_path / "outputs/results/stage_a/fold_02/claim.lock"
    claim.parent.mkdir(parents=True, exist_ok=True)
    claim.write_text("held_out=2\n", encoding="utf-8")
    record = reviewed_campaign_continuation(tmp_path)
    assert record["automatic_restart"] is False
    assert record["restarted_folds"] == []
    assert record["interrupted_before_claim_json"] is True
    assert record["interrupted_folds"] == [2]
    assert 2 in record["preserved_folds"]
    assert not (tmp_path / "outputs/results/stage_a/fold_02/claim.json").exists()
    assert _entry(ensure_manifest(tmp_path), 2)["status"] == "not-started"
    assert (tmp_path / "outputs/results/stage_a/campaign.lock").exists() is False
    assert claim.is_file()
    with pytest.raises(ValueError, match="cannot be restarted"):
        claim_fold(tmp_path, 2)
    for subject in (1, 30):
        with pytest.raises(ValueError, match="2\\.\\.29"):
            run_outer_fold(Boom(), subject, tmp_path, model_factory=_factory)  # type: ignore[arg-type]
    assert not (tmp_path / "outputs/results/stage_a/fold_01").exists()
    assert not (tmp_path / "outputs/results/stage_a/fold_30").exists()


def test_atomic_json_write_keeps_the_original_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "outputs/results/stage_a/manifest.json"
    _atomic_write(target, {"status": "kept", "n": 1})
    with pytest.raises(ValueError, match="not JSON"):
        _atomic_write(target, {"status": object()})  # type: ignore[arg-type]
    assert json.loads(target.read_text(encoding="utf-8")) == {"n": 1, "status": "kept"}
    assert list(target.parent.glob("*.tmp")) == []

    def fail_fsync(descriptor: int) -> None:
        raise OSError("fsync failed")

    monkeypatch.setattr(stage_a_run.os, "fsync", fail_fsync)
    with pytest.raises(OSError, match="fsync failed"):
        _atomic_write(target, {"status": "replaced"})
    assert json.loads(target.read_text(encoding="utf-8")) == {"n": 1, "status": "kept"}
    assert list(target.parent.glob("*.tmp")) == []

    checkpoint = tmp_path / "outputs/checkpoints/stage_a/fold_20/trajectory.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"original-checkpoint")

    def broken_save(*_args: object, **_kwargs: object) -> None:
        raise OSError("disk")

    monkeypatch.setattr(stage_a_run.torch, "save", broken_save)
    with pytest.raises(ValueError, match="checkpoint write failed"):
        _write_checkpoint(Scripted(), checkpoint)
    assert checkpoint.read_bytes() == b"original-checkpoint"
    assert list(checkpoint.parent.glob("*.tmp")) == []
    assert not checkpoint.with_name(".trajectory.pt.partial").exists()


def test_audit_reports_the_journal_when_the_manifest_write_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_write = stage_a_run._atomic_write
    armed = {"manifest": False}

    def fail_manifest(path: Path, payload: dict[str, object]) -> None:
        entries = payload.get("entries") if isinstance(payload, dict) else None
        if path.name == "manifest.json" and isinstance(entries, list):
            for item in entries:
                if (
                    isinstance(item, dict)
                    and item.get("held_out_subject") == 18
                    and int(item.get("optimizer_steps_completed") or 0) > 0
                ):
                    raise OSError("manifest persistence failed")
            if armed["manifest"]:
                raise OSError("manifest persistence failed")
        original_write(path, payload)

    monkeypatch.setattr(stage_a_run, "_atomic_write", fail_manifest)
    with pytest.raises(OSError, match="manifest persistence failed"):
        run_outer_fold(
            _dataset(),
            18,
            tmp_path,
            model_factory=_factory,
            clock=lambda: 0.0,
            rss_bytes=lambda: 0,
        )
    journal = tmp_path / "outputs/results/stage_a/fold_18/journal.jsonl"
    _append_journal(
        journal,
        {
            "kind": "outer_score",
            "method": "trajectory",
            "row_index": 7,
            "activity_id": 1,
            "predicted_activity_id": 2,
            "total": 5,
            "snn_spike_count": 3,
            "metrics_are_complete": False,
        },
    )
    armed["manifest"] = True
    with pytest.raises(OSError, match="manifest persistence failed"):
        _finalize_stop(tmp_path, 18, "partial-score:manifest persistence failed", [(18, "outer-score")])
    stored = _entry(ensure_manifest(tmp_path), 18)
    assert stored["status"] == "attempted"
    assert int(stored.get("optimizer_steps_completed") or 0) == 0
    audit = audit_campaign(tmp_path)
    mismatch = next(row for row in audit["mismatches"] if row["held_out_subject"] == 18)
    assert mismatch["manifest_optimizer_steps"] == 0
    assert mismatch["journal_optimizer_steps"] == 1
    assert mismatch["reported_optimizer_steps"] == 1
    assert mismatch["restarted"] is False
    assert audit["restarted_folds"] == []
    assert mismatch["journal_outer_score_rows"] == [
        {
            "method": "trajectory",
            "row_index": 7,
            "activity_id": 1,
            "predicted_activity_id": 2,
            "raw_event_total": 5,
            "snn_spike_count": 3,
            "metrics_are_complete": False,
        }
    ]
    with pytest.raises(ValueError, match="cannot be restarted"):
        run_outer_fold(Boom(), 18, tmp_path, model_factory=_factory, clock=lambda: 0.0, rss_bytes=lambda: 0)  # type: ignore[arg-type]
    assert _entry(ensure_manifest(tmp_path), 18)["status"] == "attempted"


def test_full_window_recurrence_and_frozen_artifacts_stay_unchanged(tmp_path: Path) -> None:
    source = (ROOT / "src/crossaxial_snn/three_branch.py").read_text(encoding="utf-8")
    assert "time_steps = frames.size(1)" in source
    assert "for t in range(time_steps):" in source
    assert "spk, mem = self.lif(current, mem)" in source
    production = fresh_calibration_model()
    assert production.config.n_classes == 6
    assert isinstance(production.xy.conv, nn.Conv2d)
    assert type(production.xy.lif).__name__ == "Leaky"
    torch.manual_seed(0)
    model = CrossAxialThreeBranch(
        ThreeBranchConfig(
            out_channels=1,
            kernel_size=1,
            stride=1,
            padding=0,
            spatial_pool=(1, 1),
            n_temporal_bins=4,
            n_classes=6,
            learn_beta=False,
            bias=False,
            share_conv=False,
        )
    )
    frame = torch.rand(1, 128, 1, 4, 4)
    calls: list[int] = []
    original = model.xy.lif.forward

    def wrapped(current: torch.Tensor, mem: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append(0 if mem is None else 1)
        return original(current, mem)

    model.xy.lif.forward = wrapped
    output = model.forward_train(frame, frame, frame)
    assert len(calls) == 128
    loss = nn.functional.cross_entropy(output.logits, torch.tensor([1]))
    loss.backward()
    before = {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    assert before
    _release_hidden_state(model)
    after = {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    for name, gradient in before.items():
        assert torch.equal(gradient, after[name])
    assert model.xy.lif.mem.grad_fn is None
    tied = select_stage_a_candidate(
        "trajectory",
        [[1.0, 1.0, 1.0, 1.0, 1.0] for _candidate in range(3)],
        [[1.0, 1.0, 1.0, 1.0, 1.0] for _candidate in range(3)],
    )
    assert isinstance(tied, TrajectoryCandidate)
    assert tied.gain == 1.0
    for subject in (1, 30):
        with pytest.raises(ValueError, match="2\\.\\.29"):
            run_outer_fold(Boom(), subject, tmp_path, model_factory=_factory)  # type: ignore[arg-type]
    expected = {
        "outputs/results/uci_har_trajectory_calibration.json": "7f3f427ef4d536f0a9134c465c46e7896f277d94f614b76606b8b0a2c3d67b97",
        "outputs/results/uci_har_delta_calibration.json": "4227e6c3463bcade76ac8be69a0bec44dfe66efe9afe497db79f1623ccfa4f94",
        "outputs/results/uci_har_trajectory_smoke_fold.json": "3c976c789fb4d553aaf188e3852be8eaee09f260a8dd850aa82969d5606b29e1",
        "outputs/results/uci_har_trajectory_representative_fit.json": "4dbee1b883161864c84b7d0d88993d04e9e482a76615ee6f380acb16f1a73a43",
        "outputs/results/uci_har_delta_representative_fit.json": "36edbdc4fd7429bc65233f4395d1d8b7327045e922db8170b1b4182ed9025c33",
        "outputs/results/uci_har_representative_frozen.json": "f606a9d950513ff0b4f88d7544bb0fe72b5caa5e8a6cd1442d3e3c2603ed9cd3",
        "outputs/results/uci_har_subject1_validation.json": "d9f7b73ca9cd36562e48048f85ac18b6431bec56c0a9367937f8eb9452186bea",
        "outputs/checkpoints/trajectory_representative.pt": "0feac4ebb015ed0e3ba19ea0d9f9ad6c6b63830375517e92f85daac9e1dca52d",
        "outputs/checkpoints/delta_representative.pt": "0c21cb9efadb45211625399eb76c90dc8c83ba0a3e1f55af931b6fe83b41fc05",
    }
    missing = [relative for relative in expected if not (ROOT / relative).is_file()]
    if missing:
        pytest.skip(
            "frozen UCI Stage A artifacts are not in this checkout: " + ", ".join(missing[:3])
        )
    for relative, digest in expected.items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == digest
