"""Representative fits and the sealed subject-1 scorer.

The trajectory occupancy gain is frozen at 4. The delta baseline is frozen
at occupancy gain 4 and threshold 0.05 g. This module can train those two
settings and later score subject 1. Importing it does not train, encode, or
read the UCI archive. Subject 30 is never a fit or validation window.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn

from crossaxial_snn.delta_encoding import DELTA_STREAM_NAMES, encode_delta_window
from crossaxial_snn.encoder import encode_window
from crossaxial_snn.uci_har import (
    ACTIVITY_NAMES,
    SAMPLE_RATE_HZ,
    WINDOW_SAMPLES,
    UciHarWindows,
    load_uci_har,
)
from crossaxial_snn.uci_har_calibration import (
    ADAM_BETAS,
    ADAM_LR,
    CalibrationWindow,
    DeltaCandidate,
    TrajectoryCandidate,
    _memory_mark,
    _occupancy_tensors,
    _release_hidden_state,
    _require_finite_grads,
    _rss_bytes,
    apply_occupancy_gain,
    fresh_calibration_model,
    fresh_optimizer,
    prepare_frames,
)
from crossaxial_snn.uci_har_recognition import (
    FIT_SECONDS,
    FIT_SUBJECTS,
    FIT_WINDOWS_PER_ACTIVITY,
    MAX_RSS_BYTES,
    TEST_SUBJECT_ID,
    VALIDATION_SECONDS,
    VALIDATION_SUBJECT_ID,
    select_activity_windows,
    windows_in_loader_order,
)

FROZEN_TRAJECTORY_GAIN = 4.0
FROZEN_DELTA_GAIN = 4.0
FROZEN_DELTA_THRESHOLD_G = 0.05
MAX_FIT_STEPS = len(FIT_SUBJECTS) * 6 * FIT_WINDOWS_PER_ACTIVITY
WINDOW_SECONDS = WINDOW_SAMPLES / SAMPLE_RATE_HZ
PROTOCOL_NAME = "uci-har-representative-fit"
TRAJECTORY_STREAMS = ("XY", "YZ", "XZ")
OVERLAP_LIMITATION = (
    "Within-subject overlap remains a limitation of the window scores. "
    "The donor built the released windows with 50% overlap. The archive "
    "does not identify adjacent rows, and this protocol keeps every "
    "released window intact."
)


class RepresentativeStop(RuntimeError):
    """The fit or the validation pass stopped before a finished record."""

    def __init__(self, reason: str, log: dict[str, object]) -> None:
        super().__init__(reason)
        self.reason = reason
        self.log = log


def plan_representative_fit(dataset: UciHarWindows) -> dict[str, object]:
    """Select one shared fit list for both frozen methods.

    The list is the two earliest loader-order windows of each activity for
    subjects 2 through 24. Acceleration belonging to subject 1 or subject 30
    is not copied. Nothing is encoded.
    """
    selected = select_activity_windows(
        dataset.subject_id,
        dataset.activity_id,
        subjects=FIT_SUBJECTS,
        activities=tuple(range(1, 7)),
        per_activity=FIT_WINDOWS_PER_ACTIVITY,
        role="fit",
        activity_names=dataset.activity_names,
    )
    ordered = windows_in_loader_order(selected)
    windows = tuple(_copy_fit_window(dataset, item.row_index) for item in ordered)
    if len(windows) > MAX_FIT_STEPS:
        raise ValueError(f"representative fit is capped at {MAX_FIT_STEPS} optimizer steps")
    return {
        "protocol": PROTOCOL_NAME,
        "subjects": [int(subject) for subject in FIT_SUBJECTS],
        "windows": windows,
        "row_indices": [window.row_index for window in windows],
        "activity_ids": [window.activity_id for window in windows],
        "subject_ids": [window.subject_id for window in windows],
        "natural_class_counts": _natural_class_counts(dataset),
        "capped_class_counts": _capped_class_counts(ordered),
        "class_weights": None,
        "optimizer_steps": len(windows),
        "max_optimizer_steps": MAX_FIT_STEPS,
        "trajectory": {"method": "trajectory", "gain": FROZEN_TRAJECTORY_GAIN},
        "delta": {
            "method": "delta",
            "gain": FROZEN_DELTA_GAIN,
            "threshold_g": FROZEN_DELTA_THRESHOLD_G,
        },
        "wall_clock_s": FIT_SECONDS,
        "max_rss_bytes": MAX_RSS_BYTES,
        "equal_optimizer_step_budget": True,
        "overlap_limitation": OVERLAP_LIMITATION,
    }


def plan_record(plan: Mapping[str, object]) -> dict[str, object]:
    """Return the fit plan without the acceleration windows."""
    return {key: value for key, value in plan.items() if key != "windows"}


def prepare_representative_fit(root: Path | str) -> dict[str, object]:
    """Load an extracted UCI HAR tree and build the shared fit plan.

    This is the execution entry. The tests point it at a missing directory.
    """
    return plan_representative_fit(load_uci_har(root))


def run_representative_fit(
    method: str,
    plan: Mapping[str, object],
    *,
    checkpoint_dir: Path | str,
    model_factory: Callable[[], nn.Module] | None = None,
    clock: Callable[[], float] | None = None,
    rss_bytes: Callable[[], int] | None = None,
    wall_clock_s: float | None = None,
    started: float | None = None,
    git_head: str | None = None,
) -> dict[str, object]:
    """Train one frozen method for one pass. A partial fit is not valid."""
    windows = _windows_for_run(plan)
    candidate = _frozen_candidate(method)
    now = clock or time.perf_counter
    measure_rss = rss_bytes or _rss_bytes
    start = now() if started is None else started
    limit = FIT_SECONDS if wall_clock_s is None else wall_clock_s
    log = _empty_fit_log(method, windows, git_head=git_head, wall_clock_s=limit)
    log["memory_before"] = _memory_mark()
    _raise_if_limited(log, started=start, wall_clock_s=limit, clock=now, rss_bytes=measure_rss)
    torch.manual_seed(0)
    model = (model_factory or fresh_calibration_model)()
    optimizer = fresh_optimizer(model)
    if optimizer.state:
        raise ValueError("optimizer state was reused")
    losses: list[float] = []
    finite: list[bool] = []
    for window in windows:
        _raise_if_limited(
            log,
            started=start,
            wall_clock_s=limit,
            clock=now,
            rss_bytes=measure_rss,
            losses=losses,
            finite=finite,
        )
        frames = prepare_frames(window, candidate)
        try:
            loss = _fit_window(model, optimizer, frames, window.activity_id - 1)
        except ValueError as exc:
            _fill_progress(log, losses, finite, started=start, clock=now)
            log["status"] = "incomplete"
            log["stop_reason"] = str(exc)
            raise RepresentativeStop(str(exc), _plain_log(log)) from exc
        finally:
            del frames
        losses.append(loss)
        finite.append(True)
        _raise_if_limited(
            log,
            started=start,
            wall_clock_s=limit,
            clock=now,
            rss_bytes=measure_rss,
            losses=losses,
            finite=finite,
        )
    _fill_progress(log, losses, finite, started=start, clock=now)
    if len(losses) != len(windows):
        log["status"] = "incomplete"
        log["ready_for_validation"] = False
        log["stop_reason"] = "unexpected step count"
        raise RepresentativeStop("unexpected step count", _plain_log(log))
    try:
        digest, checkpoint = _write_checkpoint(model, method, Path(checkpoint_dir))
    except ValueError as exc:
        log["passes"] = 0
        log["status"] = "incomplete"
        log["ready_for_validation"] = False
        log["stop_reason"] = "checkpoint write failed"
        log["state_sha256"] = None
        log["checkpoint_file"] = None
        raise RepresentativeStop("checkpoint write failed", _plain_log(log)) from exc
    log["passes"] = 1
    log["status"] = "complete"
    log["stop_reason"] = None
    log["state_sha256"] = digest
    log["checkpoint_file"] = checkpoint
    finished = _plain_log(log)
    sidecar = Path(checkpoint_dir) / f"{method}_representative.json"
    sidecar.write_text(json.dumps(finished), encoding="utf-8")
    return finished


def freeze_representative_pair(
    trajectory: Mapping[str, object],
    delta: Mapping[str, object],
) -> dict[str, object]:
    """Mark both completed fits ready for subject 1. This does not train."""
    for name, record in (("trajectory", trajectory), ("delta", delta)):
        if record.get("status") != "complete":
            raise ValueError(f"both representative fits must be complete before validation; {name} is not")
        if record.get("ready_for_validation") is not False:
            raise ValueError("a single fit cannot be marked ready for validation")
        if record.get("passes") != 1:
            raise ValueError("representative fit is one pass")
    trajectory_rows = _int_list(trajectory["row_indices"])
    delta_rows = _int_list(delta["row_indices"])
    trajectory_labels = _int_list(trajectory["activity_ids"])
    delta_labels = _int_list(delta["activity_ids"])
    if trajectory_rows != delta_rows or trajectory_labels != delta_labels:
        raise ValueError("trajectory and delta fits must train the same rows and labels")
    if trajectory["optimizer_steps"] != delta["optimizer_steps"]:
        raise ValueError("trajectory and delta fits must use the same optimizer step budget")
    if trajectory["gain"] != FROZEN_TRAJECTORY_GAIN or trajectory["threshold_g"] is not None:
        raise ValueError("trajectory occupancy gain is frozen at 4")
    if delta["gain"] != FROZEN_DELTA_GAIN or delta["threshold_g"] != FROZEN_DELTA_THRESHOLD_G:
        raise ValueError("delta occupancy gain and threshold are frozen")
    for record in (trajectory, delta):
        _require_checkpoint(record)
    return {
        "status": "frozen",
        "ready_for_validation": True,
        "shared_row_indices": trajectory_rows,
        "shared_activity_ids": trajectory_labels,
        "optimizer_steps": int(trajectory["optimizer_steps"]),
        "trajectory": _provenance(trajectory),
        "delta": _provenance(delta),
        "overlap_limitation": OVERLAP_LIMITATION,
        "hyperparameters_updated": False,
    }


def score_validation(
    dataset: UciHarWindows,
    frozen: Mapping[str, object],
    *,
    model_factory: Callable[[], nn.Module] | None = None,
    clock: Callable[[], float] | None = None,
    rss_bytes: Callable[[], int] | None = None,
    wall_clock_s: float | None = None,
    started: float | None = None,
) -> dict[str, object]:
    """Score subject 1 with both frozen models. No optimizer step is taken."""
    _require_frozen_pair(frozen)
    windows = _validation_windows(dataset)
    now = clock or time.perf_counter
    measure_rss = rss_bytes or _rss_bytes
    start = now() if started is None else started
    limit = VALIDATION_SECONDS if wall_clock_s is None else wall_clock_s
    loaded: list[tuple[str, nn.Module]] = []
    for method in ("trajectory", "delta"):
        record = frozen[method]
        if not isinstance(record, Mapping):
            raise ValueError("subject 1 stays sealed until both representative models are frozen")
        model = (model_factory or fresh_calibration_model)()
        state = torch.load(Path(str(record["checkpoint_file"])), map_location="cpu")
        if _state_sha256(state) != record["state_sha256"]:
            raise ValueError("validation model does not match the frozen checkpoint")
        model.load_state_dict(state)
        loaded.append((method, model))
    method_results: dict[str, object] = {}
    for method, model in loaded:
        truths: list[int] = []
        predictions: list[int] = []
        event_windows: list[dict[str, object]] = []
        spike_total = 0
        for window in windows:
            _raise_if_validation_limited(
                started=start,
                wall_clock_s=limit,
                clock=now,
                rss_bytes=measure_rss,
            )
            frames, counts = _validation_frames(window, method)
            model.eval()
            with torch.no_grad():
                output = model.forward_train(frames[0], frames[1], frames[2])
                predicted = int(output.logits.argmax(dim=1).item()) + 1
                spikes = int(output.spike_counts.detach().sum().item())
            _release_hidden_state(model)
            del frames
            truths.append(window.activity_id)
            predictions.append(predicted)
            spike_total += spikes
            event_windows.append(
                {
                    **counts,
                    "row_index": window.row_index,
                    "activity_id": window.activity_id,
                    "predicted_activity_id": predicted,
                    "snn_spike_count": spikes,
                }
            )
            _raise_if_validation_limited(
                started=start,
                wall_clock_s=limit,
                clock=now,
                rss_bytes=measure_rss,
            )
        record = frozen[method]
        if not isinstance(record, Mapping):
            raise ValueError("subject 1 stays sealed until both representative models are frozen")
        streams = TRAJECTORY_STREAMS if method == "trajectory" else DELTA_STREAM_NAMES
        method_results[method] = {
            **classification_metrics(truths, predictions),
            "event_windows": event_windows,
            "event_summary": summarize_event_counts(event_windows, streams),
            "snn_spike_count": spike_total,
            "state_sha256": record["state_sha256"],
            "gain": FROZEN_TRAJECTORY_GAIN if method == "trajectory" else FROZEN_DELTA_GAIN,
            "threshold_g": None if method == "trajectory" else FROZEN_DELTA_THRESHOLD_G,
            "method": method,
        }
    return _plain_log(
        {
            "status": "complete",
            "subject_id": VALIDATION_SUBJECT_ID,
            "row_indices": [window.row_index for window in windows],
            "activity_ids": [window.activity_id for window in windows],
            "subject_ids": [window.subject_id for window in windows],
            "optimizer_steps": 0,
            "hyperparameters_updated": False,
            "overlap_limitation": OVERLAP_LIMITATION,
            "wall_clock_s": limit,
            "window_seconds": WINDOW_SECONDS,
            "trajectory": method_results["trajectory"],
            "delta": method_results["delta"],
        }
    )


def classification_metrics(
    true_activity_ids: Sequence[int],
    predicted_activity_ids: Sequence[int],
) -> dict[str, object]:
    """Accuracy, per-class F1, and a 6×6 count matrix in activity-id order."""
    if len(true_activity_ids) != len(predicted_activity_ids):
        raise ValueError("predictions and labels must align")
    counts = [[0 for _column in range(6)] for _row in range(6)]
    for true_id, predicted_id in zip(true_activity_ids, predicted_activity_ids):
        counts[int(true_id) - 1][int(predicted_id) - 1] += 1
    per_class: dict[str, float | None] = {}
    supports: dict[str, int] = {}
    missing: list[str] = []
    f1_scores: list[float] = []
    for activity in range(1, 7):
        name = ACTIVITY_NAMES[activity]
        row = activity - 1
        support = sum(counts[row])
        supports[name] = support
        if support == 0:
            per_class[name] = None
            missing.append(name)
            continue
        true_positive = counts[row][row]
        predicted_count = sum(counts[other][row] for other in range(6))
        false_positive = predicted_count - true_positive
        false_negative = support - true_positive
        denominator = 2 * true_positive + false_positive + false_negative
        score = 0.0 if denominator == 0 else (2.0 * true_positive) / denominator
        per_class[name] = score
        f1_scores.append(score)
    correct = sum(
        int(true_id) == int(predicted_id)
        for true_id, predicted_id in zip(true_activity_ids, predicted_activity_ids)
    )
    return {
        "accuracy": None if not true_activity_ids else correct / len(true_activity_ids),
        "macro_f1": None if missing else float(sum(f1_scores) / len(f1_scores)),
        "missing_classes": missing,
        "per_class_f1": per_class,
        "per_activity_counts": supports,
        "confusion_matrix": {
            "labels": [ACTIVITY_NAMES[activity] for activity in range(1, 7)],
            "counts": counts,
            "axis": "rows are true activity ids 1..6; columns are predicted activity ids 1..6",
        },
    }


def summarize_event_counts(
    records: Sequence[Mapping[str, object]],
    stream_names: Sequence[str],
) -> dict[str, object]:
    """Mean and linear quartiles of raw encoder events. Rates use 128/50 s."""
    grouped: dict[int, list[Mapping[str, object]]] = {activity: [] for activity in range(1, 7)}
    for record in records:
        grouped[int(record["activity_id"])].append(record)
    summary: dict[str, object] = {"quartile_method": "linear"}
    for activity in range(1, 7):
        rows = grouped[activity]
        totals = [float(row["total"]) for row in rows]
        stream_stats = {
            stream: _distribution([float(row["streams"][stream]) for row in rows])  # type: ignore[index]
            for stream in stream_names
        }
        summary[ACTIVITY_NAMES[activity]] = {
            "n_windows": len(rows),
            "total": _distribution(totals),
            "streams": stream_stats,
            "events_per_second": _distribution([value / WINDOW_SECONDS for value in totals]),
        }
    return summary


def _windows_for_run(plan: Mapping[str, object]) -> tuple[CalibrationWindow, ...]:
    if plan.get("protocol") != PROTOCOL_NAME:
        raise ValueError("representative fit requires the shared fit plan")
    windows = plan["windows"]
    if not isinstance(windows, tuple):
        raise ValueError("representative fit plan is missing its windows")
    if len(windows) > MAX_FIT_STEPS:
        raise ValueError(f"representative fit is capped at {MAX_FIT_STEPS} optimizer steps")
    counts: dict[tuple[int, int], int] = {}
    rows: list[int] = []
    checked: list[CalibrationWindow] = []
    for window in windows:
        if not isinstance(window, CalibrationWindow):
            raise ValueError("fit window is missing its loader row")
        subject_id = int(window.subject_id)
        if subject_id in {VALIDATION_SUBJECT_ID, TEST_SUBJECT_ID}:
            raise ValueError("subject 1 and subject 30 stay out of the representative fit")
        if subject_id not in FIT_SUBJECTS:
            raise ValueError(f"subject {subject_id} is outside the fit role")
        pair = (subject_id, int(window.activity_id))
        counts[pair] = counts.get(pair, 0) + 1
        if counts[pair] > FIT_WINDOWS_PER_ACTIVITY:
            raise ValueError("fit keeps at most two windows per activity")
        rows.append(int(window.row_index))
        checked.append(window)
    if len(rows) != len(set(rows)):
        raise ValueError("duplicate loader row in the representative fit")
    if rows != sorted(rows):
        raise ValueError("fit windows must be sorted by loader row")
    return tuple(checked)


def _copy_fit_window(dataset: UciHarWindows, row_index: int) -> CalibrationWindow:
    subject_id = int(dataset.subject_id[row_index])
    if subject_id in {VALIDATION_SUBJECT_ID, TEST_SUBJECT_ID}:
        raise ValueError("subject 1 and subject 30 stay out of the representative fit")
    if subject_id not in FIT_SUBJECTS:
        raise ValueError(f"subject {subject_id} is outside the fit role")
    return CalibrationWindow(
        row_index=int(row_index),
        subject_id=subject_id,
        activity_id=int(dataset.activity_id[row_index]),
        acceleration_g=np.array(dataset.acceleration_g[row_index], dtype=np.float64, copy=True),
    )


def _natural_class_counts(dataset: UciHarWindows) -> dict[str, int]:
    subjects = np.asarray(dataset.subject_id)
    activities = np.asarray(dataset.activity_id)
    fit_rows = np.isin(subjects, np.asarray(FIT_SUBJECTS))
    return {
        ACTIVITY_NAMES[activity]: int(np.count_nonzero(fit_rows & (activities == activity)))
        for activity in range(1, 7)
    }


def _capped_class_counts(windows: Sequence[object]) -> dict[str, int]:
    counts = {ACTIVITY_NAMES[activity]: 0 for activity in range(1, 7)}
    for window in windows:
        activity_name = getattr(window, "activity_name")
        counts[str(activity_name)] += 1
    return counts


def _frozen_candidate(method: str) -> TrajectoryCandidate | DeltaCandidate:
    if method == "trajectory":
        if FROZEN_TRAJECTORY_GAIN != 4.0:
            raise ValueError("trajectory occupancy gain is frozen at 4")
        return TrajectoryCandidate(FROZEN_TRAJECTORY_GAIN)
    if method == "delta":
        if FROZEN_DELTA_GAIN != 4.0 or FROZEN_DELTA_THRESHOLD_G != 0.05:
            raise ValueError("delta occupancy gain and threshold are frozen")
        return DeltaCandidate(FROZEN_DELTA_GAIN, FROZEN_DELTA_THRESHOLD_G)
    raise ValueError(f"unknown method {method}")


def _empty_fit_log(
    method: str,
    windows: Sequence[CalibrationWindow],
    *,
    git_head: str | None,
    wall_clock_s: float,
) -> dict[str, object]:
    candidate = _frozen_candidate(method)
    threshold = candidate.threshold_g if isinstance(candidate, DeltaCandidate) else None
    return {
        "protocol": PROTOCOL_NAME,
        "status": "running",
        "ready_for_validation": False,
        "method": method,
        "gain": float(candidate.gain),
        "threshold_g": None if threshold is None else float(threshold),
        "seed": 0,
        "batch_size": 1,
        "passes": 0,
        "optimizer": {
            "name": "Adam",
            "lr": ADAM_LR,
            "betas": [ADAM_BETAS[0], ADAM_BETAS[1]],
            "weight_decay": 0.0,
        },
        "row_indices": [int(window.row_index) for window in windows],
        "activity_ids": [int(window.activity_id) for window in windows],
        "subject_ids": [int(window.subject_id) for window in windows],
        "training_losses": [],
        "gradient_finite": [],
        "optimizer_steps": 0,
        "max_optimizer_steps": MAX_FIT_STEPS,
        "wall_clock_s": wall_clock_s,
        "elapsed_s": 0.0,
        "stop_reason": None,
        "state_sha256": None,
        "checkpoint_file": None,
        "git_head": git_head,
        "class_weights": None,
    }


def _fit_window(
    model: nn.Module,
    optimizer: torch.optim.Adam,
    frames: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    label_index: int,
) -> float:
    """One full-window step. Membrane cleanup runs only after the step."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    output = model.forward_train(frames[0], frames[1], frames[2])
    target = torch.tensor([label_index], dtype=torch.long)
    loss = nn.functional.cross_entropy(output.logits, target)
    if not torch.isfinite(loss):
        raise ValueError("non-finite loss")
    loss.backward()
    _require_finite_grads(model, optimizer)
    optimizer.step()
    _release_hidden_state(model)
    return float(loss.detach())


def _fill_progress(
    log: dict[str, object],
    losses: Sequence[float],
    finite: Sequence[bool],
    *,
    started: float,
    clock: Callable[[], float],
) -> None:
    log["training_losses"] = [float(loss) for loss in losses]
    log["gradient_finite"] = [bool(flag) for flag in finite]
    log["optimizer_steps"] = len(losses)
    log["elapsed_s"] = float(clock() - started)
    log["memory_after"] = _memory_mark()


def _raise_if_limited(
    log: dict[str, object],
    *,
    started: float,
    wall_clock_s: float,
    clock: Callable[[], float],
    rss_bytes: Callable[[], int],
    losses: Sequence[float] | None = None,
    finite: Sequence[bool] | None = None,
) -> None:
    reason = _limit_reason(started=started, wall_clock_s=wall_clock_s, clock=clock, rss_bytes=rss_bytes)
    if reason is None:
        return
    _fill_progress(log, losses or [], finite or [], started=started, clock=clock)
    log["status"] = "interrupted"
    log["ready_for_validation"] = False
    log["stop_reason"] = reason
    log["passes"] = 0
    raise RepresentativeStop(reason, _plain_log(log))


def _raise_if_validation_limited(
    *,
    started: float,
    wall_clock_s: float,
    clock: Callable[[], float],
    rss_bytes: Callable[[], int],
) -> None:
    reason = _limit_reason(started=started, wall_clock_s=wall_clock_s, clock=clock, rss_bytes=rss_bytes)
    if reason is not None:
        raise RepresentativeStop(reason, {"status": "interrupted", "ready_for_validation": False, "stop_reason": reason, "optimizer_steps": 0})


def _limit_reason(
    *,
    started: float,
    wall_clock_s: float,
    clock: Callable[[], float],
    rss_bytes: Callable[[], int],
) -> str | None:
    if clock() - started >= wall_clock_s:
        return "wall_clock"
    if rss_bytes() > MAX_RSS_BYTES:
        return "rss"
    return None


def _write_checkpoint(model: nn.Module, method: str, directory: Path) -> tuple[str, str]:
    """Save weights, reload them, and keep the file only when the hash matches."""
    directory.mkdir(parents=True, exist_ok=True)
    state = model.state_dict()
    digest = _state_sha256(state)
    path = directory / f"{method}_representative.pt"
    temporary = directory / f".{method}_representative.partial"
    replaced = False
    try:
        torch.save(state, temporary)
        if _loaded_sha256(temporary) != digest:
            raise ValueError("checkpoint write did not round-trip")
        temporary.replace(path)
        replaced = True
        if _loaded_sha256(path) != digest:
            raise ValueError("checkpoint write did not round-trip")
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        if replaced:
            path.unlink(missing_ok=True)
        raise ValueError("checkpoint write failed") from exc
    temporary.unlink(missing_ok=True)
    return digest, str(path)


def _loaded_sha256(path: Path) -> str | None:
    try:
        state = torch.load(path, map_location="cpu")
    except Exception:
        return None
    if not isinstance(state, dict):
        return None
    try:
        return _state_sha256(state)
    except (TypeError, ValueError, RuntimeError):
        return None


def _require_checkpoint(record: Mapping[str, object]) -> None:
    checkpoint = record.get("checkpoint_file")
    digest = record.get("state_sha256")
    if not isinstance(checkpoint, str) or not isinstance(digest, str):
        raise ValueError("a complete fit is missing its checkpoint provenance")
    path = Path(checkpoint)
    if not path.is_file() or _loaded_sha256(path) != digest:
        raise ValueError("checkpoint does not match the fit provenance")


def _state_sha256(state: Mapping[str, torch.Tensor]) -> str:
    hasher = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().to(dtype=torch.float64, device="cpu").contiguous()
        hasher.update(name.encode())
        hasher.update(np.ascontiguousarray(tensor.numpy()).tobytes())
    return hasher.hexdigest()


def _int_list(value: object) -> list[int]:
    if isinstance(value, (list, tuple)):
        return [int(item) for item in value]
    raise ValueError("fit record is missing its row list")


def _provenance(record: Mapping[str, object]) -> dict[str, object]:
    return {
        "method": record["method"],
        "status": "complete",
        "gain": record["gain"],
        "threshold_g": record["threshold_g"],
        "seed": record["seed"],
        "optimizer": record["optimizer"],
        "optimizer_steps": record["optimizer_steps"],
        "passes": record["passes"],
        "state_sha256": record["state_sha256"],
        "checkpoint_file": record["checkpoint_file"],
        "row_indices": _int_list(record["row_indices"]),
        "activity_ids": _int_list(record["activity_ids"]),
        "git_head": record.get("git_head"),
    }


def _require_frozen_pair(frozen: Mapping[str, object]) -> None:
    if frozen.get("status") != "frozen" or frozen.get("ready_for_validation") is not True:
        raise ValueError("subject 1 stays sealed until both representative models are frozen")
    for method in ("trajectory", "delta"):
        record = frozen.get(method)
        if not isinstance(record, Mapping) or record.get("status") != "complete":
            raise ValueError("subject 1 stays sealed until both representative models are frozen")
        _require_checkpoint(record)


def _validation_windows(dataset: UciHarWindows) -> tuple[CalibrationWindow, ...]:
    subjects = [int(value) for value in np.asarray(dataset.subject_id).tolist()]
    activities = [int(value) for value in np.asarray(dataset.activity_id).tolist()]
    windows: list[CalibrationWindow] = []
    for index, subject_id in enumerate(subjects):
        if subject_id == TEST_SUBJECT_ID:
            continue
        if subject_id != VALIDATION_SUBJECT_ID:
            continue
        windows.append(
            CalibrationWindow(
                row_index=index,
                subject_id=subject_id,
                activity_id=activities[index],
                acceleration_g=np.array(dataset.acceleration_g[index], dtype=np.float64, copy=True),
            )
        )
    if not windows:
        raise ValueError("subject 1 has no released windows")
    if any(window.subject_id == TEST_SUBJECT_ID for window in windows):
        raise ValueError("subject 30 cannot enter validation")
    return tuple(windows)


def _validation_frames(
    window: CalibrationWindow,
    method: str,
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], dict[str, object]]:
    if int(window.subject_id) != VALIDATION_SUBJECT_ID:
        raise ValueError("validation scores subject 1 only")
    signal = np.array(window.acceleration_g, dtype=np.float64, copy=True)
    if method == "trajectory":
        events = encode_window(signal)
        stream_names = TRAJECTORY_STREAMS
        gain = FROZEN_TRAJECTORY_GAIN
    elif method == "delta":
        events = encode_delta_window(signal, FROZEN_DELTA_THRESHOLD_G)
        stream_names = DELTA_STREAM_NAMES
        gain = FROZEN_DELTA_GAIN
    else:
        raise ValueError(f"unknown method {method}")
    if gain != 4.0:
        raise ValueError("representative occupancy gain is frozen at 4")
    frames = apply_occupancy_gain(_occupancy_tensors(events, signal.shape[0]), gain)
    return frames, _raw_event_counts(events, stream_names)


def _raw_event_counts(events: np.ndarray, stream_names: Sequence[str]) -> dict[str, object]:
    streams = {name: 0 for name in stream_names}
    for plane in events["plane"]:
        streams[stream_names[int(plane)]] += 1
    total = int(len(events))
    return {
        "total": total,
        "streams": streams,
        "events_per_second": total / WINDOW_SECONDS,
    }


def _distribution(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "q25": None, "q50": None, "q75": None}
    array = np.asarray(values, dtype=np.float64)
    quartiles = np.quantile(array, [0.25, 0.5, 0.75], method="linear")
    return {
        "mean": float(array.mean()),
        "q25": float(quartiles[0]),
        "q50": float(quartiles[1]),
        "q75": float(quartiles[2]),
    }


def _plain_log(value: object) -> dict[str, object]:
    plain = _plain(value)
    if not isinstance(plain, dict):
        raise ValueError("log must be a JSON object")
    return plain


def _plain(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if not np.isfinite(number):
            raise ValueError("non-finite value in the log")
        return number
    if isinstance(value, (np.integer, int)):
        return int(value)
    raise TypeError(f"log value is not JSON safe: {type(value).__name__}")
