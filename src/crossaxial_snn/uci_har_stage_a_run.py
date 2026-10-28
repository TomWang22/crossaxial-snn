"""Synthetic-capable execution for one stage-A subject-held-out fold.

This module does not call the completed subject-1 planners or the
subject-1 scorer. It does not read the UCI HAR archive. Subject 1 and
subject 30 are never encoded. Outer subject ``h`` is encoded only after
both representative checkpoints have been written and hashed.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import math
import os
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn

from crossaxial_snn.delta_encoding import DELTA_STREAM_NAMES, encode_delta_window
from crossaxial_snn.encoder import encode_window
from crossaxial_snn.uci_har import ACTIVITY_NAMES, UciHarWindows
from crossaxial_snn.uci_har_calibration import (
    CalibrationWindow,
    DeltaCandidate,
    TrajectoryCandidate,
    _occupancy_tensors,
    _release_hidden_state,
    _rss_bytes,
    _score_window,
    _train_window,
    apply_occupancy_gain,
    fresh_calibration_model,
    fresh_optimizer,
)
from crossaxial_snn.uci_har_recognition import (
    DELTA_CALIBRATION_SECONDS,
    DELTA_CANDIDATES,
    FIT_SECONDS,
    MAX_RSS_BYTES,
    TRAJECTORY_CALIBRATION_SECONDS,
    TRAJECTORY_GAINS,
    VALIDATION_SECONDS,
    choose_candidate,
    mean_subject_losses,
    subject_level_loss,
)
from crossaxial_snn.uci_har_representative import (
    TRAJECTORY_STREAMS,
    WINDOW_SECONDS,
    _raw_event_counts,
    _state_sha256,
    classification_metrics,
    summarize_event_counts,
)
from crossaxial_snn.uci_har_stage_a import (
    DELTA_CALIBRATION_STEPS,
    HELD_OUT_SUBJECTS,
    INNER_FIT_STEPS,
    MANIFEST_PATH,
    PROTECTED_SUBJECT1_ARTIFACTS,
    REPRESENTATIVE_FIT_STEPS,
    TRAJECTORY_CALIBRATION_STEPS,
    plan_stage_a_fold,
    publication_flags,
)

SEALED_SUBJECT_IDS = frozenset({1, 30})
ATTEMPTED_STATUS = "attempted"
TERMINAL_STATUSES = frozenset({"incomplete", "partial-score", "complete", ATTEMPTED_STATUS})
CAMPAIGN_CONTINUATION_PROCEDURE = (
    "The worker holds an exclusive flock on outputs/results/stage_a/campaign.lock "
    "until that process exits. reviewed_campaign_continuation will not remove the "
    "lock while that flock is held, and it does not treat a PID in the file as "
    "proof of ownership because a PID can be stale or reused. A crash leaves the "
    "lock file, each per-fold claim.lock, and the append-only journal. A crash "
    "after the campaign lock is created and before claim.json is written is an "
    "interrupted attempt: the fold is not restarted automatically. Continuation "
    "is only the reviewed procedure. It removes the campaign lock after the flock "
    "is free, keeps per-fold claims and journal evidence, and does not replay steps."
)
_campaign_guard = threading.Lock()
_campaign_holder: dict[str, tuple[int, int]] = {}
_campaign_lock_fds: dict[str, int] = {}


class StageAStop(RuntimeError):
    """A stage-A fold or campaign stopped with a durable manifest entry."""

    def __init__(self, reason: str, entry: Mapping[str, object]) -> None:
        super().__init__(reason)
        self.reason = reason
        self.entry = dict(entry)


def default_model_factory(_candidate: TrajectoryCandidate | DeltaCandidate) -> nn.Module:
    """Fresh six-class network. Tests pass a tiny factory instead."""
    return fresh_calibration_model()


def ensure_manifest(root: Path) -> dict[str, object]:
    """Create the 28-entry manifest, or return the one already on disk."""
    path = _manifest_path(root)
    if path.exists():
        return _load_manifest(root)
    acquire_campaign_execution(root)
    if path.exists():
        return _load_manifest(root)
    entries = []
    for subject in HELD_OUT_SUBJECTS:
        plan = plan_stage_a_fold(subject)
        manifest_entry = plan["manifest_entry"]
        if not isinstance(manifest_entry, dict):
            raise ValueError("stage A manifest entry is missing")
        entries.append(_plain(manifest_entry))
    payload = {
        "protocol": "uci-har-stage-a-subject-held-out",
        "campaign_status": "running",
        "stop_reason": None,
        "entries": entries,
    }
    _write_manifest(root, payload)
    return payload


def claim_fold(root: Path, held_out_subject: int) -> dict[str, object]:
    """Take the campaign lock and one fold claim before any acceleration is copied.

    The campaign lock is one ``O_EXCL`` file for the whole manifest. The
    per-fold ``claim.lock`` stays as well. A second process fails at the
    campaign lock, before it copies or encodes acceleration. Neither lock is
    removed when this call returns or when the process crashes.
    """
    plan = plan_stage_a_fold(held_out_subject)
    acquire_campaign_execution(root)
    ensure_manifest(root)
    _require_distinct_stage_paths(root, plan["artifact_paths"])
    lock_path = _claim_lock_path(root, plan)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as exc:
        raise ValueError(f"fold {held_out_subject} is already claimed and cannot be restarted") from exc
    try:
        os.write(descriptor, f"held_out={held_out_subject}\n".encode("utf-8"))
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    manifest = _load_manifest(root)
    if manifest["campaign_status"] == "stopped":
        raise ValueError("stopped campaign cannot start another fold")
    entry = _find_entry(manifest, held_out_subject)
    if entry["status"] != "not-started":
        raise ValueError(f"fold {held_out_subject} is {entry['status']} and cannot be restarted")
    if _artifacts_present(root, entry):
        raise ValueError(
            f"not-started fold has artifacts and cannot be restarted or skipped: {held_out_subject}"
        )
    configuration = _configuration(plan)
    entry["status"] = ATTEMPTED_STATUS
    entry["configuration"] = configuration
    entry["configuration_sha256"] = _sha256_json(configuration)
    entry["record_sha256"] = entry["configuration_sha256"]
    entry["stop_reason"] = None
    entry["progress"] = _empty_progress()
    _atomic_write(
        lock_path.with_name("claim.json"),
        {
            "status": ATTEMPTED_STATUS,
            "held_out_subject": held_out_subject,
            "configuration_sha256": entry["configuration_sha256"],
            "restartable": False,
        },
    )
    _write_manifest(root, manifest)
    return entry


def run_outer_fold(
    dataset: UciHarWindows,
    held_out_subject: int,
    root: Path,
    *,
    model_factory: Callable[[TrajectoryCandidate | DeltaCandidate], nn.Module] | None = None,
    clock: Callable[[], float] | None = None,
    rss_bytes: Callable[[], int] | None = None,
    should_stop: Callable[[], bool] | None = None,
    on_phase: Callable[[str], None] | None = None,
    after_progress: Callable[[Mapping[str, object]], None] | None = None,
) -> dict[str, object]:
    """Run one outer fold. A second call never repeats an attempted fold."""
    plan_stage_a_fold(held_out_subject)
    now = clock or time.perf_counter
    measure = rss_bytes or _rss_bytes
    factory = model_factory or default_model_factory
    phase = on_phase or (lambda _name: None)
    entry = claim_fold(root, held_out_subject)
    trace: list[tuple[int, str]] = []
    try:
        _enter_phase(phase, should_stop, "trajectory-calibration")
        trajectory = _calibrate(
            dataset,
            entry,
            "trajectory",
            root=root,
            factory=factory,
            clock=now,
            rss_bytes=measure,
            should_stop=should_stop,
            phase=phase,
            trace=trace,
            after_progress=after_progress,
        )
        _enter_phase(phase, should_stop, "delta-calibration")
        delta = _calibrate(
            dataset,
            entry,
            "delta",
            root=root,
            factory=factory,
            clock=now,
            rss_bytes=measure,
            should_stop=should_stop,
            phase=phase,
            trace=trace,
            after_progress=after_progress,
        )
        entry["selected"] = {"trajectory": trajectory["selected"], "delta": delta["selected"]}
        _persist(root, entry)
        fit_windows = _select_windows(
            dataset,
            subjects=tuple(entry["configuration"]["fit_subjects"]),  # type: ignore[index]
            per_activity=2,
            allowed=_allowed(entry, include_outer=False),
        )
        _require_fit_budget(fit_windows)
        _enter_phase(phase, should_stop, "trajectory-fit")
        trajectory_fit = _fit_method(
            fit_windows,
            TrajectoryCandidate(float(trajectory["selected"]["gain"])),  # type: ignore[index]
            method="trajectory",
            entry=entry,
            root=root,
            factory=factory,
            clock=now,
            rss_bytes=measure,
            should_stop=should_stop,
            phase=phase,
            trace=trace,
            wall_clock_s=FIT_SECONDS,
            after_progress=after_progress,
        )
        _enter_phase(phase, should_stop, "delta-fit")
        delta_fit = _fit_method(
            fit_windows,
            DeltaCandidate(
                float(delta["selected"]["gain"]),  # type: ignore[index]
                float(delta["selected"]["threshold_g"]),  # type: ignore[index]
            ),
            method="delta",
            entry=entry,
            root=root,
            factory=factory,
            clock=now,
            rss_bytes=measure,
            should_stop=should_stop,
            phase=phase,
            trace=trace,
            wall_clock_s=FIT_SECONDS,
            after_progress=after_progress,
        )
        scored = _score_outer(
            dataset,
            entry,
            root=root,
            factory=factory,
            clock=now,
            rss_bytes=measure,
            should_stop=should_stop,
            phase=phase,
            trace=trace,
            after_progress=after_progress,
        )
    except StageAStop as exc:
        _finalize_stop(root, held_out_subject, exc.reason, trace)
        raise
    except ValueError as exc:
        _finalize_stop(root, held_out_subject, str(exc), trace)
        raise StageAStop(str(exc), _find_entry(_load_manifest(root), held_out_subject)) from exc
    entry = _find_entry(_load_manifest(root), held_out_subject)
    entry["status"] = "complete"
    entry["results"] = scored
    entry["encoded_subjects"] = [subject for subject, _phase_name in trace]
    flags = publication_flags("complete", scored["missing_classes"])
    entry["accuracy_published"] = flags["accuracy_published"]
    entry["macro_f1_published"] = flags["macro_f1_published"]
    entry["missing_classes"] = list(flags["missing_classes"])  # type: ignore[arg-type]
    entry["optimizer_steps_taken"] = (
        int(trajectory["optimizer_steps"])
        + int(delta["optimizer_steps"])
        + int(trajectory_fit["optimizer_steps"])
        + int(delta_fit["optimizer_steps"])
    )
    entry["score_optimizer_steps"] = 0
    entry["record_sha256"] = _sha256_json(
        {
            "configuration_sha256": entry["configuration_sha256"],
            "selected": entry["selected"],
            "results": scored,
        }
    )
    _persist(root, entry)
    return entry


def hold_campaign_lock_for_parent(root: Path) -> None:
    """Hold the campaign flock until stdin closes.

    A parent process uses this to observe a live worker and a worker that
    has actually exited. Closing this process releases the flock.
    """
    acquire_campaign_execution(root)
    ensure_manifest(root)
    sys.stdout.write("ready\n")
    sys.stdout.flush()
    sys.stdin.readline()


def reviewed_campaign_continuation(root: Path) -> dict[str, object]:
    """Release only the campaign lock after an explicit review.

    The lock is not removed while this process or another live process holds
    its flock. A PID recorded in the lock file is not consulted. Per-fold
    claim files, claim.json, and the journal stay in place. This function
    does not replay a journal and does not start a fold.
    """
    if _this_process_holds_campaign_lock(root):
        raise ValueError("campaign execution is still active")
    lock_path = _campaign_lock_path(root)
    if lock_path.is_symlink() or not lock_path.is_file():
        raise ValueError("no campaign execution claim is waiting for review")
    descriptor = os.open(lock_path, os.O_RDWR)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
                raise ValueError("campaign execution is still active") from exc
            raise
        manifest = _load_manifest(root)
        preserved: list[int] = []
        continuable: list[int] = []
        interrupted_folds: list[int] = []
        entries = manifest["entries"]
        if not isinstance(entries, list):
            raise ValueError("campaign manifest needs one entry for every held-out subject")
        any_claim_json = False
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("manifest entry is missing")
            subject = int(entry["held_out_subject"])
            claim_path = _claim_lock_path(root, plan_stage_a_fold(subject))
            claim_record = claim_path.with_name("claim.json")
            claimed = claim_path.exists()
            recorded = claim_record.is_file()
            any_claim_json = any_claim_json or recorded
            if claimed and not recorded:
                interrupted_folds.append(subject)
            if entry["status"] != "not-started" or claimed:
                preserved.append(subject)
            else:
                continuable.append(subject)
        record = {
            "procedure": "reviewed-continuation",
            "automatic_restart": False,
            "restarted_folds": [],
            "preserved_folds": preserved,
            "continuable_not_started_folds": continuable,
            "interrupted_folds": interrupted_folds,
            "interrupted_before_claim_json": not any_claim_json or bool(interrupted_folds),
            "semantics": CAMPAIGN_CONTINUATION_PROCEDURE,
        }
        _atomic_write(lock_path.with_name("continuation.json"), record)
        lock_path.unlink()
    finally:
        os.close(descriptor)
    return record


def audit_campaign(root: Path) -> dict[str, object]:
    """Compare each journal with the manifest without writing or restarting.

    When the journal records more completed optimizer steps than the manifest,
    the reported step count is the journal count. Outer-score rows are read
    from the journal even if the manifest write that should have listed them
    failed.
    """
    manifest = _load_manifest(root)
    entries = manifest["entries"]
    if not isinstance(entries, list):
        raise ValueError("campaign manifest needs one entry for every held-out subject")
    folds: list[dict[str, object]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("manifest entry is missing")
        subject = int(entry["held_out_subject"])
        records = _read_journal(_journal_path(root, entry))
        step_records = [record for record in records if record.get("kind") == "optimizer_step"]
        journal_steps = max((int(record["optimizer_steps_completed"]) for record in step_records), default=0)
        progress = entry.get("progress")
        manifest_steps = int(entry.get("optimizer_steps_completed") or 0)
        if manifest_steps == 0 and isinstance(progress, dict):
            manifest_steps = int(progress.get("optimizer_steps_completed") or 0)
        outer_rows = [
            {
                "method": record.get("method"),
                "row_index": record.get("row_index"),
                "activity_id": record.get("activity_id"),
                "predicted_activity_id": record.get("predicted_activity_id"),
                "raw_event_total": record.get("total"),
                "snn_spike_count": record.get("snn_spike_count"),
                "metrics_are_complete": False,
            }
            for record in records
            if record.get("kind") == "outer_score"
        ]
        reported_steps = journal_steps if journal_steps > manifest_steps else manifest_steps
        folds.append(
            {
                "held_out_subject": subject,
                "status": entry["status"],
                "manifest_optimizer_steps": manifest_steps,
                "journal_optimizer_steps": journal_steps,
                "reported_optimizer_steps": reported_steps,
                "mismatch": journal_steps != manifest_steps,
                "journal_outer_score_rows": outer_rows,
                "restarted": False,
            }
        )
    return {"folds": folds, "restarted_folds": [], "mismatches": [row for row in folds if row["mismatch"] is True]}


def run_campaign(
    dataset: UciHarWindows,
    root: Path,
    *,
    model_factory: Callable[[TrajectoryCandidate | DeltaCandidate], nn.Module] | None = None,
    clock: Callable[[], float] | None = None,
    rss_bytes: Callable[[], int] | None = None,
    should_stop: Callable[[], bool] | None = None,
    on_phase: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """Start not-started folds in order. A stop leaves the rest not-started.

    The campaign lock is acquired once for this process. A crash leaves that
    lock in place. Another process cannot continue the remaining not-started
    folds until ``reviewed_campaign_continuation`` has been called. Claimed
    folds stay claimed.
    """
    acquire_campaign_execution(root)
    ensure_manifest(root)
    for subject in HELD_OUT_SUBJECTS:
        manifest = _load_manifest(root)
        if manifest["campaign_status"] == "stopped":
            break
        if should_stop is not None and should_stop():
            _mark_campaign_stopped(root, "campaign stop")
            break
        entry = _find_entry(manifest, subject)
        if entry["status"] != "not-started":
            continue
        try:
            run_outer_fold(
                dataset,
                subject,
                root,
                model_factory=model_factory,
                clock=clock,
                rss_bytes=rss_bytes,
                should_stop=should_stop,
                on_phase=on_phase,
            )
        except StageAStop as exc:
            if "campaign_stop" in exc.reason:
                _mark_campaign_stopped(root, "campaign stop")
                break
    return _load_manifest(root)


def aggregate_campaign(manifest: Mapping[str, object]) -> dict[str, object]:
    """Unweighted subject means. Window counts do not become extra subjects."""
    entries = manifest["entries"]
    if not isinstance(entries, list) or len(entries) != len(HELD_OUT_SUBJECTS):
        raise ValueError("campaign manifest needs one entry for every held-out subject")
    accuracies: dict[str, list[float]] = {"trajectory": [], "delta": []}
    macros: dict[str, list[float]] = {"trajectory": [], "delta": []}
    n_accuracy = 0
    n_macro_f1 = 0
    event_means: dict[str, list[float]] = {"trajectory": [], "delta": []}
    event_rates: dict[str, list[float]] = {"trajectory": [], "delta": []}
    paired_event_differences: list[float] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("manifest entry is missing")
        if entry["status"] != "complete":
            continue
        if entry["accuracy_published"] is not True:
            raise ValueError("complete fold must publish accuracy")
        n_accuracy += 1
        results = entry["results"]
        if not isinstance(results, dict):
            raise ValueError("complete fold is missing subject results")
        subject_event_means: dict[str, float] = {}
        for method in ("trajectory", "delta"):
            method_result = results[method]
            if not isinstance(method_result, dict):
                raise ValueError("complete fold is missing a method result")
            accuracies[method].append(float(method_result["accuracy"]))
            if entry["macro_f1_published"] is True:
                macros[method].append(float(method_result["macro_f1"]))
            windows = method_result.get("event_windows")
            if "raw_encoder_event_total" in method_result and isinstance(windows, list) and windows:
                mean_events = float(method_result["raw_encoder_event_total"]) / len(windows)
                event_means[method].append(mean_events)
                event_rates[method].append(mean_events / WINDOW_SECONDS)
                subject_event_means[method] = mean_events
        if "trajectory" in subject_event_means and "delta" in subject_event_means:
            paired_event_differences.append(subject_event_means["trajectory"] - subject_event_means["delta"])
        if entry["macro_f1_published"] is True:
            n_macro_f1 += 1
        elif not entry["missing_classes"]:
            raise ValueError("complete fold with every class present must publish macro-F1")
    return {
        "n_planned": len(HELD_OUT_SUBJECTS),
        "n_accuracy": n_accuracy,
        "n_macro_f1": n_macro_f1,
        "trajectory_accuracy": _mean(accuracies["trajectory"]),
        "delta_accuracy": _mean(accuracies["delta"]),
        "trajectory_macro_f1": _mean(macros["trajectory"]),
        "delta_macro_f1": _mean(macros["delta"]),
        "trajectory_mean_raw_events_per_window": _mean(event_means["trajectory"]),
        "delta_mean_raw_events_per_window": _mean(event_means["delta"]),
        "trajectory_events_per_second": _mean(event_rates["trajectory"]),
        "delta_events_per_second": _mean(event_rates["delta"]),
        "trajectory_minus_delta_events_per_window": _mean(paired_event_differences),
    }


def select_stage_a_candidate(
    method: str,
    fold_losses: Sequence[Sequence[float]],
    fold_spikes: Sequence[Sequence[float]],
) -> TrajectoryCandidate | DeltaCandidate:
    """Apply the existing eligibility and earlier-candidate tie rule."""
    candidates: tuple[TrajectoryCandidate | DeltaCandidate, ...]
    if method == "trajectory":
        candidates = tuple(TrajectoryCandidate(float(gain)) for gain in TRAJECTORY_GAINS)
    elif method == "delta":
        candidates = tuple(
            DeltaCandidate(float(gain), float(threshold)) for gain, threshold in DELTA_CANDIDATES
        )
    else:
        raise ValueError(f"unknown method {method}")
    chosen = choose_candidate(candidates, fold_losses, fold_spikes)
    if not isinstance(chosen, (TrajectoryCandidate, DeltaCandidate)):
        raise ValueError("candidate selection returned an unknown setting")
    return chosen


def _calibrate(
    dataset: UciHarWindows,
    entry: dict[str, object],
    method: str,
    *,
    root: Path,
    factory: Callable[[TrajectoryCandidate | DeltaCandidate], nn.Module],
    clock: Callable[[], float],
    rss_bytes: Callable[[], int],
    should_stop: Callable[[], bool] | None,
    phase: Callable[[str], None],
    trace: list[tuple[int, str]],
    after_progress: Callable[[Mapping[str, object]], None] | None,
) -> dict[str, object]:
    configuration = entry["configuration"]
    if not isinstance(configuration, dict):
        raise ValueError("attempted fold is missing its configuration")
    _reject_retune(configuration, method)
    subjects = tuple(int(subject) for subject in configuration["calibration_subjects"])
    windows = _select_windows(
        dataset,
        subjects=subjects,
        per_activity=1,
        allowed=_allowed(entry, include_outer=False),
    )
    grouped = _by_subject(windows)
    candidates = _method_candidates(method)
    started = clock()
    wall = TRAJECTORY_CALIBRATION_SECONDS if method == "trajectory" else DELTA_CALIBRATION_SECONDS
    losses: list[list[float]] = []
    spikes: list[list[float]] = []
    steps = 0
    inner_score_windows = 0
    phase_name = f"{method}-calibration"
    for candidate in candidates:
        fold_losses: list[float] = []
        fold_spikes: list[float] = []
        for score_subject in subjects:
            fit_subjects = tuple(subject for subject in subjects if subject != score_subject)
            fit = _ordered(_gather(grouped, fit_subjects))
            score = tuple(sorted(_gather(grouped, (score_subject,)), key=lambda window: window.activity_id))
            _validate_inner(fit, score, score_subject, subjects, int(entry["held_out_subject"]))
            if len(fit) != INNER_FIT_STEPS:
                raise ValueError(f"inner calibration fit is no longer {INNER_FIT_STEPS} steps")
            torch.manual_seed(0)
            model = factory(candidate)
            optimizer = fresh_optimizer(model)
            if optimizer.state:
                raise ValueError("optimizer state was reused")
            updated: list[int] = []
            for window in fit:
                _guard(started, wall, clock, rss_bytes, should_stop, phase, phase_name)
                frames, _counts = _frames(window, candidate, phase_name, trace)
                _train_window(model, optimizer, frames, window.activity_id - 1)
                updated.append(int(window.subject_id))
                steps += 1
                _record_progress(
                    root,
                    entry,
                    stage=phase_name,
                    candidate=candidate,
                    inner_subject=score_subject,
                    optimizer_steps=steps,
                    inner_score_windows=inner_score_windows,
                    started=started,
                    clock=clock,
                    rss_bytes=rss_bytes,
                    kind="optimizer_step",
                    after_progress=after_progress,
                )
                _guard(started, wall, clock, rss_bytes, should_stop, phase, phase_name)
            if score_subject in updated:
                raise ValueError("held-out calibration subject received a parameter update")
            activity_losses: list[float] = []
            spike_total = 0
            for window in score:
                _guard(started, wall, clock, rss_bytes, should_stop, phase, phase_name)
                frames, _counts = _frames(window, candidate, phase_name, trace)
                loss, spike_count = _score_window(model, frames, window.activity_id - 1)
                activity_losses.append(loss)
                spike_total += spike_count
                inner_score_windows += 1
                _record_progress(
                    root,
                    entry,
                    stage=phase_name,
                    candidate=candidate,
                    inner_subject=score_subject,
                    optimizer_steps=steps,
                    inner_score_windows=inner_score_windows,
                    started=started,
                    clock=clock,
                    rss_bytes=rss_bytes,
                    kind="inner_score",
                    after_progress=after_progress,
                )
            entry.setdefault("inner_holds", []).append(  # type: ignore[union-attr]
                {
                    "method": method,
                    "candidate": _candidate_plain(candidate),
                    "score_subject_id": score_subject,
                    "updated_subject_ids": updated,
                }
            )
            fold_losses.append(subject_level_loss(activity_losses))
            fold_spikes.append(float(spike_total))
        held_score_subjects = [
            int(row["score_subject_id"])
            for row in entry["inner_holds"]  # type: ignore[index]
            if row["method"] == method and row["candidate"] == _candidate_plain(candidate)
        ]
        if held_score_subjects != [int(subject) for subject in subjects]:
            raise ValueError("each calibration subject must be the inner score subject exactly once")
        losses.append(fold_losses)
        spikes.append(fold_spikes)
        _store_candidate_record(entry, method, candidate, fold_losses, fold_spikes, subjects)
    chosen = select_stage_a_candidate(method, losses, spikes)
    expected = TRAJECTORY_CALIBRATION_STEPS if method == "trajectory" else DELTA_CALIBRATION_STEPS
    if steps != expected:
        raise ValueError(f"{method} calibration did not take {expected} optimizer steps")
    _persist(root, entry)
    return {"selected": _candidate_plain(chosen), "optimizer_steps": steps, "passes": 1}


def _fit_method(
    windows: Sequence[CalibrationWindow],
    candidate: TrajectoryCandidate | DeltaCandidate,
    *,
    method: str,
    entry: dict[str, object],
    root: Path,
    factory: Callable[[TrajectoryCandidate | DeltaCandidate], nn.Module],
    clock: Callable[[], float],
    rss_bytes: Callable[[], int],
    should_stop: Callable[[], bool] | None,
    phase: Callable[[str], None],
    trace: list[tuple[int, str]],
    wall_clock_s: float,
    after_progress: Callable[[Mapping[str, object]], None] | None,
) -> dict[str, object]:
    _require_fit_budget(windows)
    ordered = _ordered(windows)
    torch.manual_seed(0)
    model = factory(candidate)
    optimizer = fresh_optimizer(model)
    if optimizer.state:
        raise ValueError("optimizer state was reused")
    started = clock()
    phase_name = f"{method}-fit"
    steps = 0
    for window in ordered:
        _guard(started, wall_clock_s, clock, rss_bytes, should_stop, phase, phase_name)
        frames, _counts = _frames(window, candidate, phase_name, trace)
        _train_window(model, optimizer, frames, window.activity_id - 1)
        steps += 1
        if steps > REPRESENTATIVE_FIT_STEPS:
            raise ValueError("representative fit is capped at 264 optimizer steps")
        _record_progress(
            root,
            entry,
            stage=phase_name,
            candidate=candidate,
            inner_subject=None,
            optimizer_steps=steps,
            inner_score_windows=0,
            started=started,
            clock=clock,
            rss_bytes=rss_bytes,
            kind="optimizer_step",
            after_progress=after_progress,
        )
        _guard(started, wall_clock_s, clock, rss_bytes, should_stop, phase, phase_name)
    if steps != len(ordered):
        raise ValueError("representative fit repeated a training pass")
    digest, path = _write_checkpoint(model, _stage_file(root, entry, f"{method}_checkpoint"))
    checkpoints = entry.setdefault("checkpoints", {})
    if not isinstance(checkpoints, dict):
        raise ValueError("fold checkpoints are missing")
    checkpoints[method] = {"sha256": digest, "path": str(path)}
    _persist(root, entry)
    return {"optimizer_steps": steps, "passes": 1, "sha256": digest}


def _score_outer(
    dataset: UciHarWindows,
    entry: dict[str, object],
    *,
    root: Path,
    factory: Callable[[TrajectoryCandidate | DeltaCandidate], nn.Module],
    clock: Callable[[], float],
    rss_bytes: Callable[[], int],
    should_stop: Callable[[], bool] | None,
    phase: Callable[[str], None],
    trace: list[tuple[int, str]],
    after_progress: Callable[[Mapping[str, object]], None] | None = None,
) -> dict[str, object]:
    _require_frozen_checkpoints(root, entry)
    held_out = int(entry["held_out_subject"])
    windows = _select_score_windows(dataset, held_out)
    started = clock()
    scored_rows = 0
    results: dict[str, object] = {}
    try:
        for method in ("trajectory", "delta"):
            _enter_phase(phase, should_stop, f"outer-score-{method}")
            candidate = _selected_candidate(entry, method)
            torch.manual_seed(0)
            model = factory(candidate)
            _load_checkpoint(model, root, entry, method)
            truths: list[int] = []
            predictions: list[int] = []
            event_rows: list[dict[str, object]] = []
            spike_total = 0
            stream_names = TRAJECTORY_STREAMS if method == "trajectory" else DELTA_STREAM_NAMES
            for window in windows:
                _guard(started, VALIDATION_SECONDS, clock, rss_bytes, should_stop, phase, "outer-score")
                frames, counts = _frames(window, candidate, "outer-score", trace)
                model.eval()
                with torch.no_grad():
                    output = model.forward_train(frames[0], frames[1], frames[2])
                    predicted = int(output.logits.argmax(dim=1).item()) + 1
                    spikes = int(output.spike_counts.detach().sum().item())
                _release_hidden_state(model)
                truths.append(int(window.activity_id))
                predictions.append(predicted)
                spike_total += spikes
                row_record = {
                    **counts,
                    "row_index": window.row_index,
                    "activity_id": window.activity_id,
                    "predicted_activity_id": predicted,
                    "snn_spike_count": spikes,
                    "method": method,
                    "metrics_are_complete": False,
                }
                event_rows.append(row_record)
                _append_journal(
                    _journal_path(root, entry),
                    {"kind": "outer_score", **row_record},
                )
                scored_rows += 1
                if after_progress is not None:
                    after_progress(
                        {
                            "kind": "outer_score",
                            "active_stage": "outer-score",
                            "method": method,
                            "row_index": window.row_index,
                            "optimizer_steps_completed": 0,
                        }
                    )
                _guard(started, VALIDATION_SECONDS, clock, rss_bytes, should_stop, phase, "outer-score")
            metrics = classification_metrics(truths, predictions)
            method_result = {
                **metrics,
                "event_windows": event_rows,
                "event_summary": summarize_event_counts(event_rows, stream_names),
                "raw_encoder_event_total": int(sum(int(row["total"]) for row in event_rows)),
                "neural_snn_spike_count": spike_total,
                "optimizer_steps": 0,
                "metrics_are_complete": False,
            }
            results[method] = method_result
        for method in ("trajectory", "delta"):
            finished = results[method]
            if not isinstance(finished, dict):
                raise ValueError("outer score is missing a method result")
            finished["metrics_are_complete"] = True
            windows = finished["event_windows"]
            if isinstance(windows, list):
                for row in windows:
                    if isinstance(row, dict):
                        row["metrics_are_complete"] = True
            _atomic_write(_stage_file(root, entry, f"{method}_score"), finished)
    except StageAStop as exc:
        if scored_rows > 0:
            exc.reason = "partial-score:" + exc.reason
        raise
    missing = results["trajectory"]["missing_classes"]  # type: ignore[index]
    if not isinstance(missing, list):
        raise ValueError("score is missing its class list")
    return {
        "trajectory": results["trajectory"],
        "delta": results["delta"],
        "missing_classes": missing,
        "optimizer_steps": 0,
    }


def _select_windows(
    dataset: UciHarWindows,
    *,
    subjects: Sequence[int],
    per_activity: int,
    allowed: set[int],
) -> tuple[CalibrationWindow, ...]:
    if per_activity < 1:
        raise ValueError("per_activity must be at least 1")
    chosen: list[CalibrationWindow] = []
    subject_ids = np.asarray(dataset.subject_id)
    activity_ids = np.asarray(dataset.activity_id)
    for subject in subjects:
        if int(subject) not in allowed:
            raise ValueError(f"subject {subject} is outside this stage-A fold")
        for activity in range(1, 7):
            rows = np.flatnonzero((subject_ids == subject) & (activity_ids == activity))
            if rows.size == 0:
                raise ValueError(f"missing class {ACTIVITY_NAMES[activity]} for subject {subject}")
            for row in rows[:per_activity]:
                chosen.append(_copy_window(dataset, int(row), allowed))
    return _ordered(chosen)


def _select_score_windows(dataset: UciHarWindows, held_out_subject: int) -> tuple[CalibrationWindow, ...]:
    if held_out_subject in SEALED_SUBJECT_IDS:
        raise ValueError("subject 1 and subject 30 stay sealed")
    chosen: list[CalibrationWindow] = []
    for index, subject in enumerate(int(value) for value in np.asarray(dataset.subject_id).tolist()):
        if subject in SEALED_SUBJECT_IDS:
            continue
        if subject != held_out_subject:
            continue
        chosen.append(_copy_window(dataset, index, {held_out_subject}))
    if not chosen:
        raise ValueError(f"subject {held_out_subject} has no released windows")
    return _ordered(chosen)


def _copy_window(dataset: UciHarWindows, row_index: int, allowed: set[int]) -> CalibrationWindow:
    subject_id = int(dataset.subject_id[row_index])
    if subject_id in SEALED_SUBJECT_IDS:
        raise ValueError("subject 1 and subject 30 stay sealed")
    if subject_id not in allowed:
        raise ValueError(f"subject {subject_id} is outside this stage-A fold")
    return CalibrationWindow(
        row_index=row_index,
        subject_id=subject_id,
        activity_id=int(dataset.activity_id[row_index]),
        acceleration_g=np.array(dataset.acceleration_g[row_index], dtype=np.float64, copy=True),
    )


def _frames(
    window: CalibrationWindow,
    candidate: TrajectoryCandidate | DeltaCandidate,
    phase: str,
    trace: list[tuple[int, str]],
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], dict[str, object]]:
    if int(window.subject_id) in SEALED_SUBJECT_IDS:
        raise ValueError("subject 1 and subject 30 stay sealed")
    signal = np.array(window.acceleration_g, dtype=np.float64, copy=True)
    if isinstance(candidate, TrajectoryCandidate):
        events = encode_window(signal)
        streams = TRAJECTORY_STREAMS
        gain = float(candidate.gain)
    elif isinstance(candidate, DeltaCandidate):
        events = encode_delta_window(signal, float(candidate.threshold_g))
        streams = DELTA_STREAM_NAMES
        gain = float(candidate.gain)
    else:
        raise ValueError("unknown stage-A candidate")
    trace.append((int(window.subject_id), phase))
    counts = _raw_event_counts(events, streams)
    frames = apply_occupancy_gain(_occupancy_tensors(events, signal.shape[0]), gain)
    return frames, counts


def _validate_inner(
    fit: Sequence[CalibrationWindow],
    score: Sequence[CalibrationWindow],
    score_subject: int,
    calibration_subjects: Sequence[int],
    outer_subject: int,
) -> None:
    subjects = tuple(int(subject) for subject in calibration_subjects)
    if len(subjects) != 5 or len(set(subjects)) != 5:
        raise ValueError("inner calibration needs exactly five calibration subjects")
    if outer_subject in subjects or outer_subject in SEALED_SUBJECT_IDS or score_subject in SEALED_SUBJECT_IDS:
        raise ValueError("inner score subject is outside the calibration group")
    if score_subject == outer_subject or score_subject not in subjects:
        raise ValueError("inner score subject is outside the calibration group")
    fit_subjects = tuple(subject for subject in subjects if subject != score_subject)
    if len(fit_subjects) != 4:
        raise ValueError("inner calibration fit needs exactly four subjects")
    if len(fit) != 24 or len(score) != 6:
        raise ValueError("inner calibration needs one window per activity")
    fit_activities: dict[int, list[int]] = {}
    fit_rows: list[int] = []
    for window in fit:
        subject_id = int(window.subject_id)
        if subject_id not in fit_subjects or subject_id in SEALED_SUBJECT_IDS or subject_id == outer_subject:
            raise ValueError("held-out calibration subject received a parameter update")
        fit_activities.setdefault(subject_id, []).append(int(window.activity_id))
        fit_rows.append(int(window.row_index))
    for subject_id in fit_subjects:
        if sorted(fit_activities.get(subject_id, ())) != list(range(1, 7)):
            raise ValueError("each fit subject needs exactly one window per activity")
    score_rows: list[int] = []
    score_activities: list[int] = []
    for window in score:
        if int(window.subject_id) != score_subject:
            raise ValueError("score window is not the held-out calibration subject")
        score_activities.append(int(window.activity_id))
        score_rows.append(int(window.row_index))
    if sorted(score_activities) != list(range(1, 7)):
        raise ValueError("six held-out scoring windows are required")
    if len(fit_rows) != len(set(fit_rows)) or set(fit_rows) & set(score_rows):
        raise ValueError("inner calibration loader rows overlap")


def _require_fit_budget(windows: Sequence[CalibrationWindow]) -> None:
    if len(windows) > REPRESENTATIVE_FIT_STEPS:
        raise ValueError("representative fit is capped at 264 optimizer steps")


def _require_frozen_checkpoints(root: Path, entry: Mapping[str, object]) -> None:
    checkpoints = entry.get("checkpoints")
    if not isinstance(checkpoints, dict):
        raise ValueError("outer subject stays sealed until both representative models are frozen")
    for method in ("trajectory", "delta"):
        record = checkpoints.get(method)
        if not isinstance(record, dict):
            raise ValueError("outer subject stays sealed until both representative models are frozen")
        path = _stage_file(root, entry, f"{method}_checkpoint")
        if _loaded_sha256(path) != record["sha256"]:
            raise ValueError("checkpoint")


def _write_checkpoint(model: nn.Module, path: Path) -> tuple[str, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    _reject_protected(path)
    digest = _state_sha256(model.state_dict())
    descriptor, temporary = _create_exclusive_temp(path.parent, path.name)
    os.close(descriptor)
    replaced = False
    try:
        torch.save(model.state_dict(), temporary)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        if _loaded_sha256(temporary) != digest:
            raise ValueError("checkpoint write did not round-trip")
        os.replace(temporary, path)
        replaced = True
        temporary = None
        _fsync_directory(path.parent)
        if _loaded_sha256(path) != digest:
            raise ValueError("checkpoint write did not round-trip")
    except Exception as exc:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        if replaced:
            path.unlink(missing_ok=True)
        raise ValueError("checkpoint write failed") from exc
    return digest, str(path)


def _load_checkpoint(model: nn.Module, root: Path, entry: Mapping[str, object], method: str) -> None:
    path = _stage_file(root, entry, f"{method}_checkpoint")
    state = torch.load(path, map_location="cpu")
    if _state_sha256(state) != _checkpoint_digest(entry, method):
        raise ValueError("checkpoint")
    model.load_state_dict(state)


def _loaded_sha256(path: Path) -> str | None:
    try:
        state = torch.load(path, map_location="cpu")
    except Exception:
        return None
    if not isinstance(state, dict):
        return None
    try:
        return _state_sha256(state)
    except Exception:
        return None


def _guard(
    started: float,
    wall_clock_s: float,
    clock: Callable[[], float],
    rss_bytes: Callable[[], int],
    should_stop: Callable[[], bool] | None,
    phase: Callable[[str], None],
    phase_name: str,
) -> None:
    if should_stop is not None and should_stop():
        raise StageAStop("campaign_stop", {})
    phase(phase_name)
    if clock() - started >= wall_clock_s:
        raise StageAStop("wall_clock", {})
    if rss_bytes() > MAX_RSS_BYTES:
        raise StageAStop("rss", {})


def _enter_phase(
    phase: Callable[[str], None],
    should_stop: Callable[[], bool] | None,
    name: str,
) -> None:
    if should_stop is not None and should_stop():
        raise StageAStop("campaign_stop", {})
    phase(name)


def _finalize_stop(root: Path, held_out_subject: int, reason: str, trace: list[tuple[int, str]]) -> None:
    manifest = _load_manifest(root)
    entry = _find_entry(manifest, held_out_subject)
    if entry["status"] == "not-started":
        raise ValueError("a fold that never started cannot be closed as an attempt")
    scored = any(phase_name == "outer-score" for _subject, phase_name in trace) or reason.startswith("partial-score:")
    entry["status"] = "partial-score" if scored else "incomplete"
    entry["stop_reason"] = reason.removeprefix("partial-score:")
    entry["encoded_subjects"] = [subject for subject, _phase_name in trace]
    progress = entry.get("progress")
    if isinstance(progress, dict):
        progress["stop_reason"] = entry["stop_reason"]
        _atomic_write(_progress_path(root, entry), progress)
    if entry["status"] == "partial-score":
        entry["partial_score"] = _partial_score_report(root, entry)
        entry.pop("results", None)
        entry["accuracy_published"] = False
        entry["macro_f1_published"] = False
    entry["record_sha256"] = _sha256_json(
        {
            "configuration_sha256": entry.get("configuration_sha256"),
            "status": entry["status"],
            "stop_reason": entry["stop_reason"],
        }
    )
    _write_manifest(root, manifest)
    if entry["status"] != "partial-score" and held_out_subject in entry["encoded_subjects"]:
        raise ValueError("outer subject was encoded before both models were frozen")


def _mark_campaign_stopped(root: Path, reason: str) -> None:
    manifest = _load_manifest(root)
    manifest["campaign_status"] = "stopped"
    manifest["stop_reason"] = reason
    _write_manifest(root, manifest)


def _configuration(plan: Mapping[str, object]) -> dict[str, object]:
    return {
        "held_out_subject": plan["held_out_subject"],
        "training_pool": list(plan["training_pool"]),  # type: ignore[arg-type]
        "calibration_subjects": list(plan["calibration_subjects"]),  # type: ignore[arg-type]
        "fit_subjects": list(plan["fit_subjects"]),  # type: ignore[arg-type]
        "budgets": _plain(plan["budgets"]),
        "artifact_paths": dict(plan["artifact_paths"]),  # type: ignore[arg-type]
        "reuses_subject1_winners": False,
    }


def _reject_retune(configuration: Mapping[str, object], method: str) -> None:
    budgets = configuration["budgets"]
    if not isinstance(budgets, dict) or budgets.get("reuses_subject1_winners") is not False:
        raise ValueError("attempted fold cannot be retuned")
    if method == "trajectory" and list(budgets["trajectory_candidates"]) != [float(gain) for gain in TRAJECTORY_GAINS]:
        raise ValueError("attempted fold cannot be retuned")
    if method == "delta" and [tuple(pair) for pair in budgets["delta_candidates"]] != [
        (float(gain), float(threshold)) for gain, threshold in DELTA_CANDIDATES
    ]:
        raise ValueError("attempted fold cannot be retuned")


def _method_candidates(method: str) -> tuple[TrajectoryCandidate | DeltaCandidate, ...]:
    if method == "trajectory":
        return tuple(TrajectoryCandidate(float(gain)) for gain in TRAJECTORY_GAINS)
    if method == "delta":
        return tuple(DeltaCandidate(float(gain), float(threshold)) for gain, threshold in DELTA_CANDIDATES)
    raise ValueError(f"unknown method {method}")


def _selected_candidate(entry: Mapping[str, object], method: str) -> TrajectoryCandidate | DeltaCandidate:
    selected = entry["selected"]
    if not isinstance(selected, dict):
        raise ValueError("fold has no selected setting")
    record = selected[method]
    if not isinstance(record, dict):
        raise ValueError("fold has no selected setting")
    if method == "trajectory":
        return TrajectoryCandidate(float(record["gain"]))
    if method == "delta":
        return DeltaCandidate(float(record["gain"]), float(record["threshold_g"]))
    raise ValueError(f"unknown method {method}")


def _candidate_plain(candidate: TrajectoryCandidate | DeltaCandidate) -> dict[str, float]:
    if isinstance(candidate, TrajectoryCandidate):
        return {"gain": float(candidate.gain)}
    if isinstance(candidate, DeltaCandidate):
        return {"gain": float(candidate.gain), "threshold_g": float(candidate.threshold_g)}
    raise ValueError("unknown stage-A candidate")


def _allowed(entry: Mapping[str, object], *, include_outer: bool) -> set[int]:
    configuration = entry["configuration"]
    if not isinstance(configuration, dict):
        raise ValueError("attempted fold is missing its configuration")
    allowed = {int(subject) for subject in configuration["calibration_subjects"]}
    allowed.update(int(subject) for subject in configuration["fit_subjects"])
    if include_outer:
        allowed.add(int(entry["held_out_subject"]))
    if allowed & SEALED_SUBJECT_IDS:
        raise ValueError("subject 1 and subject 30 stay sealed")
    if int(entry["held_out_subject"]) in allowed and not include_outer:
        raise ValueError("outer subject entered training")
    return allowed


def _by_subject(windows: Sequence[CalibrationWindow]) -> dict[int, list[CalibrationWindow]]:
    grouped: dict[int, list[CalibrationWindow]] = {}
    for window in windows:
        grouped.setdefault(int(window.subject_id), []).append(window)
    return grouped


def _gather(grouped: Mapping[int, Sequence[CalibrationWindow]], subjects: Sequence[int]) -> list[CalibrationWindow]:
    chosen: list[CalibrationWindow] = []
    for subject in subjects:
        chosen.extend(grouped[int(subject)])
    return chosen


def _ordered(windows: Sequence[CalibrationWindow]) -> tuple[CalibrationWindow, ...]:
    rows = [window.row_index for window in windows]
    if len(rows) != len(set(rows)):
        raise ValueError("duplicate loader row in the stage-A fold")
    return tuple(sorted(windows, key=lambda window: window.row_index))


def _artifacts_present(root: Path, entry: Mapping[str, object]) -> bool:
    paths = entry["artifact_paths"]
    if not isinstance(paths, dict):
        raise ValueError("fold entry is missing its artifact paths")
    return any((root / str(relative)).exists() for relative in paths.values())


def _stage_file(root: Path, entry: Mapping[str, object], key: str) -> Path:
    paths = entry["artifact_paths"]
    if not isinstance(paths, dict):
        raise ValueError("fold entry is missing its artifact paths")
    _require_distinct_stage_paths(root, paths)
    return _resolve_stage_path(root, str(paths[key]))


def _require_distinct_stage_paths(root: Path, paths: object) -> None:
    if not isinstance(paths, dict):
        raise ValueError("fold entry is missing its artifact paths")
    resolved = [_resolve_stage_path(root, str(relative)) for relative in paths.values()]
    if len(set(resolved)) != len(resolved):
        raise ValueError("artifact path collision")


def _resolve_stage_path(root: Path, relative: str) -> Path:
    raw = Path(relative)
    if raw.is_absolute() or ".." in raw.parts or "." in raw.parts:
        raise ValueError("path traversal")
    text = raw.as_posix()
    if text in PROTECTED_SUBJECT1_ARTIFACTS or any(text.endswith(protected) for protected in PROTECTED_SUBJECT1_ARTIFACTS):
        raise ValueError(f"stage A path overwrites a subject-1 artifact: {text}")
    under_results = text.startswith("outputs/results/stage_a/")
    under_checkpoints = text.startswith("outputs/checkpoints/stage_a/")
    if not under_results and not under_checkpoints:
        raise ValueError("artifact left the stage-A directory")
    cursor = root.resolve()
    for part in raw.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError("symlink escape")
    allowed = (
        (root.resolve() / "outputs/results/stage_a").resolve(),
        (root.resolve() / "outputs/checkpoints/stage_a").resolve(),
    )
    if not any(cursor == base or base in cursor.parents for base in allowed):
        raise ValueError("artifact escaped the stage-A directory")
    for protected in PROTECTED_SUBJECT1_ARTIFACTS:
        protected_path = (root / protected).resolve()
        if cursor == protected_path:
            raise ValueError(f"stage A path overwrites a subject-1 artifact: {protected}")
    return cursor


def _reject_protected(path: Path) -> None:
    if path.is_symlink():
        raise ValueError("symlink escape")
    text = path.as_posix()
    for protected in PROTECTED_SUBJECT1_ARTIFACTS:
        if text.endswith(protected):
            raise ValueError(f"stage A path overwrites a subject-1 artifact: {protected}")


def _claim_lock_path(root: Path, plan: Mapping[str, object]) -> Path:
    paths = plan["artifact_paths"]
    if not isinstance(paths, dict):
        raise ValueError("fold entry is missing its artifact paths")
    return _resolve_stage_path(root, str(paths["trajectory_calibration"])).parent / "claim.lock"


def _journal_path(root: Path, entry: Mapping[str, object]) -> Path:
    return _stage_file(root, entry, "trajectory_calibration").parent / "journal.jsonl"


def _progress_path(root: Path, entry: Mapping[str, object]) -> Path:
    return _stage_file(root, entry, "trajectory_calibration").parent / "progress.json"


def _empty_progress() -> dict[str, object]:
    return {
        "active_stage": None,
        "active_candidate": None,
        "active_inner_score_subject": None,
        "optimizer_steps_completed": 0,
        "inner_score_windows_completed": 0,
        "elapsed_s": 0.0,
        "rss_bytes": 0,
        "stop_reason": None,
    }


def _record_progress(
    root: Path,
    entry: dict[str, object],
    *,
    stage: str,
    candidate: TrajectoryCandidate | DeltaCandidate,
    inner_subject: int | None,
    optimizer_steps: int,
    inner_score_windows: int,
    started: float,
    clock: Callable[[], float],
    rss_bytes: Callable[[], int],
    kind: str,
    after_progress: Callable[[Mapping[str, object]], None] | None,
) -> None:
    if kind == "optimizer_step":
        entry["optimizer_steps_completed"] = int(entry.get("optimizer_steps_completed") or 0) + 1
    elif kind == "inner_score":
        entry["inner_score_windows_completed"] = int(entry.get("inner_score_windows_completed") or 0) + 1
    else:
        raise ValueError(f"unknown progress kind {kind}")
    completed_steps = int(entry.get("optimizer_steps_completed") or 0)
    completed_windows = int(entry.get("inner_score_windows_completed") or 0)
    if kind == "optimizer_step" and completed_steps < 1:
        raise ValueError("an optimizer step was recorded before optimizer.step returned")
    if kind == "inner_score" and inner_score_windows < 1:
        raise ValueError("an inner score window was recorded before scoring returned")
    progress = {
        "active_stage": stage,
        "active_candidate": _candidate_plain(candidate),
        "active_inner_score_subject": inner_subject,
        "optimizer_steps_completed": completed_steps,
        "stage_optimizer_steps": optimizer_steps,
        "inner_score_windows_completed": completed_windows,
        "elapsed_s": float(clock() - started),
        "rss_bytes": int(rss_bytes()),
        "stop_reason": None,
        "kind": kind,
    }
    entry["progress"] = progress
    _append_journal(_journal_path(root, entry), progress)
    _persist(root, entry)
    _atomic_write(_progress_path(root, entry), progress)
    if after_progress is not None:
        after_progress(progress)


def _store_candidate_record(
    entry: dict[str, object],
    method: str,
    candidate: TrajectoryCandidate | DeltaCandidate,
    fold_losses: Sequence[float],
    fold_spikes: Sequence[float],
    subjects: Sequence[int],
) -> None:
    if len(subjects) != 5 or len(fold_losses) != 5 or len(fold_spikes) != 5:
        raise ValueError("inner calibration must score each of the five calibration subjects once")
    eligible = all(
        math.isfinite(loss) and math.isfinite(spike) and spike > 0
        for loss, spike in zip(fold_losses, fold_spikes, strict=True)
    )
    records = entry.setdefault("candidate_records", {})
    if not isinstance(records, dict):
        raise ValueError("candidate records are missing")
    method_records = records.setdefault(method, [])
    if not isinstance(method_records, list):
        raise ValueError("candidate records are missing")
    method_records.append(
        {
            "candidate": _candidate_plain(candidate),
            "subject_losses": [float(loss) for loss in fold_losses],
            "subject_spike_counts": [float(spike) for spike in fold_spikes],
            "eligible": eligible,
            "aggregate_score": float(mean_subject_losses(fold_losses)) if eligible else None,
        }
    )


def _append_journal(path: Path, record: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("symlink escape")
    line = json.dumps(_plain(record), sort_keys=True) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def _read_journal(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    rows: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            rows.append(record)
    return rows


def _partial_score_report(root: Path, entry: Mapping[str, object]) -> dict[str, object]:
    grouped: dict[str, list[dict[str, object]]] = {"trajectory": [], "delta": []}
    for record in _read_journal(_journal_path(root, entry)):
        if record.get("kind") != "outer_score":
            continue
        method = str(record.get("method"))
        if method not in grouped:
            continue
        grouped[method].append(
            {
                "row_index": record.get("row_index"),
                "activity_id": record.get("activity_id"),
                "predicted_activity_id": record.get("predicted_activity_id"),
                "raw_event_total": record.get("total"),
                "snn_spike_count": record.get("snn_spike_count"),
                "metrics_are_complete": False,
            }
        )
    return {"metrics_are_complete": False, "rows_by_method": grouped}


def _checkpoint_digest(entry: Mapping[str, object], method: str) -> str:
    checkpoints = entry["checkpoints"]
    if not isinstance(checkpoints, dict):
        raise ValueError("checkpoint")
    record = checkpoints[method]
    if not isinstance(record, dict):
        raise ValueError("checkpoint")
    return str(record["sha256"])


def _find_entry(manifest: dict[str, object], held_out_subject: int) -> dict[str, object]:
    entries = manifest["entries"]
    if not isinstance(entries, list):
        raise ValueError("campaign manifest needs one entry for every held-out subject")
    for entry in entries:
        if isinstance(entry, dict) and int(entry["held_out_subject"]) == held_out_subject:
            return entry
    raise ValueError(f"campaign manifest is missing held-out subject {held_out_subject}")


def _persist(root: Path, entry: Mapping[str, object]) -> None:
    manifest = _load_manifest(root)
    entries = manifest["entries"]
    if not isinstance(entries, list):
        raise ValueError("campaign manifest needs one entry for every held-out subject")
    for index, current in enumerate(entries):
        if isinstance(current, dict) and int(current["held_out_subject"]) == int(entry["held_out_subject"]):
            entries[index] = entry
            break
    else:
        raise ValueError("campaign manifest is missing the attempted fold")
    _write_manifest(root, manifest)


def _manifest_path(root: Path) -> Path:
    path = root / MANIFEST_PATH
    if "stage_a" not in path.as_posix():
        raise ValueError("stage A manifest left its ignored directory")
    return path


def _load_manifest(root: Path) -> dict[str, object]:
    payload = json.loads(_manifest_path(root).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("campaign manifest is not an object")
    subjects = tuple(int(entry["held_out_subject"]) for entry in payload["entries"])
    if subjects != HELD_OUT_SUBJECTS:
        raise ValueError("campaign manifest subjects must be 2..29 in ascending order")
    return payload


def _campaign_key(root: Path) -> str:
    return str(root.resolve())


def _campaign_lock_path(root: Path) -> Path:
    stage = root / "outputs/results/stage_a"
    if stage.is_symlink():
        raise ValueError("symlink escape")
    return stage / "campaign.lock"


def _this_process_holds_campaign_lock(root: Path) -> bool:
    key = _campaign_key(root)
    with _campaign_guard:
        return key in _campaign_lock_fds


def _forget_live_campaign_holder(root: Path) -> None:
    """Drop the in-memory thread depth without releasing the flock.

    Forgetting the thread table does not make the worker terminated. The
    open lock descriptor stays, so reviewed continuation still refuses.
    """
    with _campaign_guard:
        _campaign_holder.pop(_campaign_key(root), None)


def acquire_campaign_execution(root: Path) -> None:
    """Create the durable campaign lock, or reenter it from the holding thread.

    The creating process keeps an exclusive flock on the open descriptor.
    The kernel releases that flock when the process exits, including after
    a crash. A second thread or process fails before it can copy acceleration
    or replace the manifest. The lock file is not removed on return or on crash.
    """
    key = _campaign_key(root)
    ident = threading.get_ident()
    with _campaign_guard:
        holder = _campaign_holder.get(key)
        if holder is not None and holder[0] == ident and key in _campaign_lock_fds:
            _campaign_holder[key] = (ident, holder[1] + 1)
            return
        if holder is not None or key in _campaign_lock_fds:
            raise ValueError("campaign execution is already claimed and cannot be restarted")
        lock_path = _campaign_lock_path(root)
        if lock_path.exists() or lock_path.is_symlink():
            raise ValueError("campaign execution is already claimed and cannot be restarted")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        if lock_path.parent.is_symlink() or lock_path.exists():
            raise ValueError("campaign execution is already claimed and cannot be restarted")
        try:
            descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o644)
        except FileExistsError as exc:
            raise ValueError("campaign execution is already claimed and cannot be restarted") from exc
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.write(descriptor, f"pid={os.getpid()}\n".encode("utf-8"))
            os.fsync(descriptor)
        except Exception:
            os.close(descriptor)
            lock_path.unlink(missing_ok=True)
            raise
        _fsync_directory(lock_path.parent)
        _campaign_lock_fds[key] = descriptor
        _campaign_holder[key] = (ident, 1)


def _require_campaign_holder(root: Path) -> None:
    key = _campaign_key(root)
    ident = threading.get_ident()
    with _campaign_guard:
        holder = _campaign_holder.get(key)
        if holder is None or holder[0] != ident or holder[1] < 1:
            raise ValueError("campaign execution is already claimed and cannot be restarted")
    if not _campaign_lock_path(root).is_file():
        raise ValueError("campaign execution is already claimed and cannot be restarted")


def _write_manifest(root: Path, manifest: Mapping[str, object]) -> None:
    _require_campaign_holder(root)
    _atomic_write(_manifest_path(root), manifest)


def _create_exclusive_temp(directory: Path, name: str) -> tuple[int, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    if directory.is_symlink():
        raise ValueError("symlink escape")
    last_error: OSError | None = None
    for _attempt in range(100):
        candidate = directory / f".{name}.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp"
        try:
            descriptor = os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError as exc:
            last_error = exc
            continue
        return descriptor, candidate
    raise ValueError("could not create an exclusive temporary file") from last_error


def _fsync_directory(directory: Path) -> None:
    try:
        descriptor = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        return
    finally:
        os.close(descriptor)


def _atomic_write(path: Path, payload: Mapping[str, object]) -> None:
    if path.is_symlink():
        raise ValueError("symlink escape")
    encoded = json.dumps(_plain(payload), sort_keys=True).encode("utf-8")
    parsed = json.loads(encoded)
    if not isinstance(parsed, dict):
        raise ValueError("manifest value is not JSON data")
    descriptor, temporary = _create_exclusive_temp(path.parent, path.name)
    try:
        view = encoded
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("temporary file write failed")
            view = view[written:]
        os.fsync(descriptor)
    except Exception:
        os.close(descriptor)
        temporary.unlink(missing_ok=True)
        raise
    os.close(descriptor)
    try:
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    _fsync_directory(path.parent)


def _sha256_json(payload: object) -> str:
    encoded = json.dumps(_plain(payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _plain(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise ValueError(f"manifest value is not JSON data: {type(value).__name__}")


def _mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))
