"""Inner-fold training and scoring for UCI HAR calibration.

Trajectory frames come from the unchanged cross-axial encoder, then binary
occupancy, then the candidate gain. Delta frames come from the separate
delta encoder at the candidate threshold, then occupancy, then the gain.
The search does not accept prebuilt frames, so two candidates cannot share
one prepared input.

Subjects 1 and 30 are rejected before encoding. The full 15-fit and 45-fit
searches are available through :func:`run_uci_har_calibration` and are not
invoked by the tests.
"""

from __future__ import annotations

import resource
import time
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import Adam

from crossaxial_snn.delta_encoding import encode_delta_window
from crossaxial_snn.encoder import encode_window
from crossaxial_snn.events_to_frames import events_to_occupancy_frames
from crossaxial_snn.three_branch import CrossAxialThreeBranch, ThreeBranchConfig
from crossaxial_snn.uci_har import UciHarWindows, load_uci_har
from crossaxial_snn.uci_har_feasibility import _mach_resident_bytes, _ru_maxrss_bytes
from crossaxial_snn.uci_har_recognition import (
    CALIBRATION_SUBJECTS,
    CALIBRATION_WINDOWS_PER_ACTIVITY,
    DELTA_CALIBRATION_SECONDS,
    DELTA_CANDIDATES,
    MAX_RSS_BYTES,
    TEST_SUBJECT_ID,
    TRAJECTORY_CALIBRATION_SECONDS,
    TRAJECTORY_GAINS,
    VALIDATION_SUBJECT_ID,
    assert_held_out_subject_untrained,
    calibration_budget,
    calibration_folds,
    choose_candidate,
    mean_subject_losses,
    select_activity_windows,
    subject_level_loss,
)

ADAM_LR = 1e-3
ADAM_BETAS = (0.9, 0.999)
SEALED_SUBJECT_IDS = frozenset({TEST_SUBJECT_ID, VALIDATION_SUBJECT_ID})
SMOKE_SCORE_SUBJECT_ID = 25
SMOKE_GAIN = 4.0
SMOKE_WALL_CLOCK_S = 5 * 60


class CalibrationStop(RuntimeError):
    """A time or memory cap stopped the calibration before a selection."""

    def __init__(self, reason: str, *, completed_steps: int, scored_windows: int) -> None:
        super().__init__(reason)
        self.reason = reason
        self.completed_steps = completed_steps
        self.scored_windows = scored_windows
        self.partial: dict[str, object] | None = None
        self.log: dict[str, object] | None = None


@dataclass(frozen=True)
class CalibrationWindow:
    """One loader row of total acceleration in g. Frames are not stored here."""

    row_index: int
    subject_id: int
    activity_id: int
    acceleration_g: np.ndarray


@dataclass(frozen=True)
class TrajectoryCandidate:
    """Occupancy gain applied after the cross-axial encoder."""

    gain: float


@dataclass(frozen=True)
class DeltaCandidate:
    """Threshold in g, then occupancy gain, for the delta baseline."""

    gain: float
    threshold_g: float


def candidate_record(candidate: TrajectoryCandidate | DeltaCandidate) -> dict[str, float | str]:
    """Return a JSON object for one prespecified candidate."""
    if isinstance(candidate, TrajectoryCandidate):
        return {"method": "trajectory", "gain": float(candidate.gain)}
    if isinstance(candidate, DeltaCandidate):
        return {
            "method": "delta",
            "gain": float(candidate.gain),
            "threshold_g": float(candidate.threshold_g),
        }
    raise ValueError("unknown calibration candidate")


def fresh_calibration_model() -> CrossAxialThreeBranch:
    """Build the six-class network from seed 0."""
    torch.manual_seed(0)
    return CrossAxialThreeBranch(
        ThreeBranchConfig(n_classes=6, learn_beta=False, bias=False, share_conv=False)
    )


def fresh_optimizer(model: nn.Module) -> Adam:
    """Build a new Adam optimizer with no carried state."""
    return Adam(model.parameters(), lr=ADAM_LR, betas=ADAM_BETAS, weight_decay=0.0)


def apply_occupancy_gain(
    frames: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    gain: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Multiply binary occupancy after the encoder. The source tensors stay put."""
    first, second, third = frames
    return first * float(gain), second * float(gain), third * float(gain)


def calibration_plan() -> dict[str, object]:
    """Publish the two inner-search budgets. They are not matched."""
    trajectory = calibration_budget("trajectory")
    delta = calibration_budget("delta")
    return {
        "trajectory": trajectory,
        "delta": delta,
        "trajectory_wall_clock_s": TRAJECTORY_CALIBRATION_SECONDS,
        "delta_wall_clock_s": DELTA_CALIBRATION_SECONDS,
        "max_rss_bytes": MAX_RSS_BYTES,
        "matched_tuning": False,
    }


def aggregate_candidate_score(fold_activity_losses: Sequence[Sequence[float]]) -> float:
    """Average six activity losses inside each subject, then average those five."""
    return mean_subject_losses(
        [subject_level_loss(activity_losses) for activity_losses in fold_activity_losses]
    )


def _reject_sealed_subject(subject_id: int) -> None:
    if int(subject_id) in SEALED_SUBJECT_IDS:
        raise ValueError("sealed subject cannot enter calibration")


def prepare_trajectory_frames(
    acceleration_g: np.ndarray,
    gain: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode with the unchanged trajectory encoder, then apply one gain."""
    if float(gain) not in TRAJECTORY_GAINS:
        raise ValueError("trajectory gain must be 1, 2, or 4")
    signal = np.array(acceleration_g, dtype=np.float64, copy=True)
    events = encode_window(signal)
    return apply_occupancy_gain(_occupancy_tensors(events, signal.shape[0]), gain)


def prepare_delta_frames(
    acceleration_g: np.ndarray,
    threshold_g: float,
    gain: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Emit delta events at the candidate threshold, then apply one gain."""
    pair = (float(gain), float(threshold_g))
    if pair not in DELTA_CANDIDATES:
        raise ValueError("delta candidate must be a prespecified gain and threshold")
    signal = np.array(acceleration_g, dtype=np.float64, copy=True)
    events = encode_delta_window(signal, threshold_g)
    return apply_occupancy_gain(_occupancy_tensors(events, signal.shape[0]), gain)


def prepare_frames(
    window: CalibrationWindow,
    candidate: TrajectoryCandidate | DeltaCandidate,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build this candidate's tensors from the raw window."""
    _reject_sealed_subject(window.subject_id)
    if isinstance(candidate, TrajectoryCandidate):
        return prepare_trajectory_frames(window.acceleration_g, candidate.gain)
    if isinstance(candidate, DeltaCandidate):
        return prepare_delta_frames(
            window.acceleration_g,
            candidate.threshold_g,
            candidate.gain,
        )
    raise ValueError("unknown calibration candidate")


def plan_calibration(dataset: UciHarWindows, method: str) -> dict[str, object]:
    """Select subjects 25–29 and attach the official candidate list.

    Acceleration for subjects 1 and 30 is not copied into the plan.
    """
    spec = _method_spec(method)
    selected = select_activity_windows(
        dataset.subject_id,
        dataset.activity_id,
        subjects=CALIBRATION_SUBJECTS,
        activities=tuple(range(1, 7)),
        per_activity=CALIBRATION_WINDOWS_PER_ACTIVITY,
        role="calibration",
        activity_names=dataset.activity_names,
    )
    windows = tuple(_window_from_dataset(dataset, item.row_index) for item in selected)
    for window in windows:
        _reject_sealed_subject(window.subject_id)
    folds = []
    for fold in calibration_folds():
        fit = tuple(window for window in windows if window.subject_id in fold.fit_subject_ids)
        score = tuple(window for window in windows if window.subject_id == fold.score_subject_id)
        validate_calibration_fold(fit, score, fold.score_subject_id)
        folds.append((fit, score, fold.score_subject_id))
    _require_fold_roster(folds)
    return {
        "method": method,
        "folds": tuple(folds),
        "candidates": spec["candidates"],
        "budget": spec["budget"],
        "wall_clock_s": spec["wall_clock_s"],
        "max_rss_bytes": MAX_RSS_BYTES,
        "matched_tuning": False,
    }


def prepare_uci_calibration(root: Path | str, method: str) -> dict[str, object]:
    """Load one extracted dataset tree and build the calibration plan."""
    return plan_calibration(load_uci_har(root), method)


def run_trajectory_smoke_fold(root: Path | str) -> dict[str, object]:
    """Run the one approved trajectory fold. This does not select a gain."""
    dataset_root = Path(root)
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"extracted UCI HAR root is not available: {dataset_root}")
    plan = prepare_uci_calibration(dataset_root, "trajectory")
    folds = plan["folds"]
    if not isinstance(folds, tuple):
        raise ValueError("calibration plan folds are missing")
    chosen = [fold for fold in folds if int(fold[2]) == SMOKE_SCORE_SUBJECT_ID]
    if len(chosen) != 1:
        raise ValueError("smoke fold for subject 25 is missing")
    fit, score, score_subject = chosen[0]
    if {int(window.subject_id) for window in fit} != {26, 27, 28, 29}:
        raise ValueError("smoke fit subjects are not 26, 27, 28, and 29")
    if len(fit) != 24 or len(score) != 6:
        raise ValueError("smoke fold does not have 24 fit windows and 6 score windows")
    allowed = [window for window in (*fit, *score)]
    for window in allowed:
        _reject_sealed_subject(window.subject_id)
        if tuple(window.acceleration_g.shape) != (128, 3):
            raise ValueError("smoke window is not a 128-sample three-axis record")
    encoded_rows: list[int] = []
    original_encode = encode_window
    original_delta = encode_delta_window

    def guarded_encode(acceleration_g: np.ndarray) -> np.ndarray:
        matched = [
            window.row_index
            for window in allowed
            if np.array_equal(window.acceleration_g, acceleration_g)
        ]
        if not matched:
            raise ValueError("encoder received a window outside the smoke fold")
        encoded_rows.append(int(matched[0]))
        return original_encode(acceleration_g)

    def refuse_delta(_acceleration_g: np.ndarray, _threshold_g: float) -> np.ndarray:
        raise ValueError("delta encoder was called during the trajectory smoke fold")
    globals()["encode_window"] = guarded_encode
    globals()["encode_delta_window"] = refuse_delta
    try:
        result = run_candidate_fold(
            fit,
            score,
            score_subject_id=int(score_subject),
            candidate=TrajectoryCandidate(SMOKE_GAIN),
            wall_clock_s=SMOKE_WALL_CLOCK_S,
            model_factory=fresh_calibration_model,
        )
    finally:
        globals()["encode_window"] = original_encode
        globals()["encode_delta_window"] = original_delta
    if result["optimizer_steps"] != 24:
        raise ValueError("smoke fold did not take 24 optimizer steps")
    if len(encoded_rows) != 30:
        raise ValueError("smoke fold did not encode exactly 30 selected windows")
    result["encoded_row_indices"] = tuple(encoded_rows)
    result["fit_windows"] = tuple(
        (window.row_index, window.subject_id, window.activity_id) for window in _ordered(fit)
    )
    result["score_windows"] = tuple(
        (window.row_index, window.subject_id, window.activity_id) for window in _ordered(score)
    )
    result["peak_rss_bytes"] = _rss_bytes()
    result["smoke_wall_clock_s"] = SMOKE_WALL_CLOCK_S
    return result


def run_uci_har_calibration(
    root: Path | str,
    method: str,
    *,
    model_factory: Callable[[], nn.Module] | None = None,
    log: dict[str, object] | None = None,
) -> dict[str, object]:
    """Run one method's inner search. Tests do not call this."""
    plan = prepare_uci_calibration(root, method)
    return run_candidate_search(
        method,
        plan["folds"],
        model_factory=model_factory,
        log=log,
    )


def _window_from_dataset(dataset: UciHarWindows, row_index: int) -> CalibrationWindow:
    subject_id = int(dataset.subject_id[row_index])
    _reject_sealed_subject(subject_id)
    activity_id = int(dataset.activity_id[row_index])
    return CalibrationWindow(
        row_index=row_index,
        subject_id=subject_id,
        activity_id=activity_id,
        acceleration_g=np.array(dataset.acceleration_g[row_index], dtype=np.float64, copy=True),
    )


def _method_spec(method: str) -> dict[str, object]:
    budget = calibration_budget(method)
    if method == "trajectory":
        candidates: tuple[object, ...] = tuple(TrajectoryCandidate(gain) for gain in TRAJECTORY_GAINS)
        wall_clock_s = TRAJECTORY_CALIBRATION_SECONDS
    elif method == "delta":
        candidates = tuple(
            DeltaCandidate(gain, threshold) for gain, threshold in DELTA_CANDIDATES
        )
        wall_clock_s = DELTA_CALIBRATION_SECONDS
    else:
        raise ValueError(f"unknown method {method}")
    return {"candidates": candidates, "budget": budget, "wall_clock_s": wall_clock_s}


def _occupancy_tensors(
    events: np.ndarray,
    t_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    planes = events_to_occupancy_frames(events, t_len)
    tensors = []
    for plane in planes:
        owned = np.array(plane, dtype=np.float32, copy=True)
        tensors.append(torch.from_numpy(owned).unsqueeze(0))
    return tensors[0], tensors[1], tensors[2]


def _rss_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _memory_mark() -> dict[str, int | None]:
    resident = _mach_resident_bytes()
    return {
        "ru_maxrss_bytes": _ru_maxrss_bytes(),
        "mach_resident_bytes": None if resident is None else int(resident[0]),
        "mach_resident_size_max_bytes": None if resident is None else int(resident[1]),
    }


def _check_limits(
    *,
    started: float,
    wall_clock_s: float,
    clock: Callable[[], float],
    rss_bytes: Callable[[], int],
    completed_steps: int,
    scored_windows: int,
) -> None:
    if clock() - started >= wall_clock_s:
        raise CalibrationStop(
            "wall_clock",
            completed_steps=completed_steps,
            scored_windows=scored_windows,
        )
    if rss_bytes() > MAX_RSS_BYTES:
        raise CalibrationStop(
            "rss",
            completed_steps=completed_steps,
            scored_windows=scored_windows,
        )


def _ordered(windows: Sequence[CalibrationWindow]) -> tuple[CalibrationWindow, ...]:
    rows = [window.row_index for window in windows]
    if len(rows) != len(set(rows)):
        raise ValueError("duplicate loader row in the calibration fold")
    return tuple(sorted(windows, key=lambda window: window.row_index))


def _clone_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: parameter.detach().clone() for name, parameter in model.named_parameters()}


class ModelLedger:
    """Remember live models without keeping a finished model or its graph.

    A weak reference detects a caller that hands the same module back while
    that module is still alive. It does not keep the module, its membrane,
    or its autograd graph after the fold releases them. The seed-0 check
    stores detached parameter clones, not the module.
    """

    def __init__(self) -> None:
        self._live: weakref.WeakSet[nn.Module] = weakref.WeakSet()
        self._initial: dict[str, torch.Tensor] | None = None

    def live_count(self) -> int:
        return len(self._live)

    def admit(self, model: nn.Module) -> None:
        if model in self._live:
            raise ValueError("candidate model was reused")
        state = _clone_state(model)
        if self._initial is None:
            self._initial = state
        elif set(state) != set(self._initial) or any(
            not torch.equal(state[name], self._initial[name]) for name in self._initial
        ):
            raise ValueError("model weights are not the seed-0 initialization")
        self._live.add(model)


def _release_hidden_state(model: nn.Module) -> None:
    """Drop membrane tensors left on a module after a window has finished.

    This runs only after ``backward`` and ``optimizer.step``, or after a
    scored window. It does not run inside the timestep loop, so the active
    recurrence and its gradient are left intact until that window is done.
    snnTorch stores the latest membrane on ``Leaky.mem`` even when the
    caller passed a fresh tensor, including after ``no_grad`` scoring where
    the buffer has no gradient. That stored tensor is replaced with a new
    zero that does not keep the finished graph.
    """
    for module in model.modules():
        mem = getattr(module, "mem", None)
        if torch.is_tensor(mem):
            module.mem = torch.zeros(mem.shape, dtype=mem.dtype, device=mem.device)
        for name, buffer in list(module.named_buffers(recurse=False)):
            if name == "mem" or (buffer.grad_fn is None and not buffer.requires_grad):
                continue
            setattr(
                module,
                name,
                torch.zeros(buffer.shape, dtype=buffer.dtype, device=buffer.device),
            )
        reset = getattr(module, "reset", None)
        if torch.is_tensor(reset) and (reset.grad_fn is not None or reset.requires_grad):
            module.reset = torch.zeros(reset.shape, dtype=reset.dtype, device=reset.device)


def _require_finite_grads(model: nn.Module, optimizer: Adam) -> None:
    for parameter in model.parameters():
        gradient = parameter.grad
        if gradient is None:
            continue
        if not torch.isfinite(gradient).all():
            optimizer.zero_grad(set_to_none=True)
            raise ValueError("non-finite gradient")


def _train_window(
    model: nn.Module,
    optimizer: Adam,
    frames: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    label_index: int,
) -> None:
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


def _score_window(
    model: nn.Module,
    frames: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    label_index: int,
) -> tuple[float, int]:
    model.eval()
    with torch.no_grad():
        output = model.forward_train(frames[0], frames[1], frames[2])
        target = torch.tensor([label_index], dtype=torch.long)
        loss = nn.functional.cross_entropy(output.logits, target)
        spikes = int(output.spike_counts.detach().sum().item())
    if not torch.isfinite(loss):
        raise ValueError("non-finite loss")
    _release_hidden_state(model)
    return float(loss), spikes


def validate_calibration_fold(
    fit_windows: Sequence[CalibrationWindow],
    score_windows: Sequence[CalibrationWindow],
    score_subject_id: int,
) -> None:
    """Require the held-out subject and the other four, with disjoint rows."""
    _reject_sealed_subject(score_subject_id)
    for window in (*fit_windows, *score_windows):
        _reject_sealed_subject(window.subject_id)
    if int(score_subject_id) not in CALIBRATION_SUBJECTS:
        raise ValueError("subject outside the calibration group")
    outside = sorted(
        {int(window.subject_id) for window in (*fit_windows, *score_windows)}
        - set(CALIBRATION_SUBJECTS)
    )
    if outside:
        raise ValueError(f"subject outside the calibration group: {outside}")
    if any(int(window.subject_id) != int(score_subject_id) for window in score_windows):
        raise ValueError("score window is not the held-out subject")
    expected_fit = tuple(subject for subject in CALIBRATION_SUBJECTS if subject != int(score_subject_id))
    fit_pairs = sorted((int(window.subject_id), int(window.activity_id)) for window in fit_windows)
    required = sorted((subject, activity) for subject in expected_fit for activity in range(1, 7))
    if fit_pairs != required:
        raise ValueError("inner fit needs one window per activity per training subject")
    score_activities = sorted(int(window.activity_id) for window in score_windows)
    if score_activities != list(range(1, 7)):
        raise ValueError("score subject needs one window of each activity")
    fit_rows = {int(window.row_index) for window in fit_windows}
    score_rows = {int(window.row_index) for window in score_windows}
    if fit_rows & score_rows:
        raise ValueError("loader row appears in both fit and score")
    if any(int(window.subject_id) == int(score_subject_id) for window in fit_windows):
        raise ValueError("held-out calibration subject received a parameter update")


def _require_fold_roster(
    folds: Sequence[tuple[Sequence[CalibrationWindow], Sequence[CalibrationWindow], int]],
) -> None:
    score_ids = tuple(int(score_subject_id) for _fit, _score, score_subject_id in folds)
    if score_ids != CALIBRATION_SUBJECTS:
        raise ValueError("calibration folds must score subjects 25, 26, 27, 28, and 29 once")


def run_candidate_fold(
    fit_windows: Sequence[CalibrationWindow],
    score_windows: Sequence[CalibrationWindow],
    *,
    score_subject_id: int,
    candidate: TrajectoryCandidate | DeltaCandidate,
    wall_clock_s: float,
    model_factory: Callable[[], nn.Module] | None = None,
    ledger: ModelLedger | None = None,
    started: float | None = None,
    clock: Callable[[], float] | None = None,
    rss_bytes: Callable[[], int] | None = None,
) -> dict[str, object]:
    """Fit one inner fold. Each window is encoded for this candidate inside the loop."""
    now = clock or time.perf_counter
    measure_rss = rss_bytes or _rss_bytes
    start = now() if started is None else started
    try:
        return _run_candidate_fold_body(
            fit_windows,
            score_windows,
            score_subject_id=score_subject_id,
            candidate=candidate,
            wall_clock_s=wall_clock_s,
            model_factory=model_factory,
            ledger=ledger,
            started=start,
            clock=now,
            rss_bytes=measure_rss,
        )
    except CalibrationStop as exc:
        exc.partial = {
            "candidate": candidate_record(candidate),
            "score_subject_id": int(score_subject_id),
            "completed_steps": exc.completed_steps,
            "scored_windows": exc.scored_windows,
            "elapsed_s": now() - start,
            "stop_reason": exc.reason,
            "memory": _memory_mark(),
        }
        raise


def _run_candidate_fold_body(
    fit_windows: Sequence[CalibrationWindow],
    score_windows: Sequence[CalibrationWindow],
    *,
    score_subject_id: int,
    candidate: TrajectoryCandidate | DeltaCandidate,
    wall_clock_s: float,
    model_factory: Callable[[], nn.Module] | None,
    ledger: ModelLedger | None,
    started: float,
    clock: Callable[[], float],
    rss_bytes: Callable[[], int],
) -> dict[str, object]:
    now = clock
    start = started
    validate_calibration_fold(fit_windows, score_windows, score_subject_id)
    fit = _ordered(fit_windows)
    score = _ordered(score_windows)
    completed_steps = 0
    scored_windows = 0

    def guard() -> None:
        _check_limits(
            started=start,
            wall_clock_s=wall_clock_s,
            clock=now,
            rss_bytes=rss_bytes,
            completed_steps=completed_steps,
            scored_windows=scored_windows,
        )

    guard()
    factory = model_factory or fresh_calibration_model
    model = factory()
    book = ledger if ledger is not None else ModelLedger()
    book.admit(model)
    optimizer = fresh_optimizer(model)
    if optimizer.state:
        raise ValueError("optimizer state was reused")
    updated: list[int] = []
    training_rows: list[int] = []
    for window in fit:
        guard()
        frames = prepare_frames(window, candidate)
        _train_window(model, optimizer, frames, window.activity_id - 1)
        updated.append(window.subject_id)
        training_rows.append(window.row_index)
        completed_steps = len(training_rows)
        guard()
    assert_held_out_subject_untrained(score_subject_id, updated)
    activity_losses: list[float] = []
    spike_count = 0
    for window in score:
        guard()
        frames = prepare_frames(window, candidate)
        loss, spikes = _score_window(model, frames, window.activity_id - 1)
        activity_losses.append(loss)
        spike_count += spikes
        scored_windows = len(activity_losses)
        guard()
    return {
        "candidate": candidate_record(candidate),
        "memory": _memory_mark(),
        "score_subject_id": int(score_subject_id),
        "score_loss": subject_level_loss(activity_losses),
        "activity_losses": tuple(activity_losses),
        "spike_count": spike_count,
        "optimizer_steps": completed_steps,
        "training_row_indices": training_rows,
        "training_subjects": tuple(window.subject_id for window in fit),
        "training_activities": tuple(window.activity_id for window in fit),
        "score_row_indices": tuple(window.row_index for window in score),
        "score_activities": tuple(window.activity_id for window in score),
        "updated_subject_ids": updated,
        "elapsed_s": now() - start,
    }


def run_candidate_search(
    method: str,
    folds: Sequence[tuple[Sequence[CalibrationWindow], Sequence[CalibrationWindow], int]],
    *,
    model_factory: Callable[[], nn.Module] | None = None,
    clock: Callable[[], float] | None = None,
    rss_bytes: Callable[[], int] | None = None,
    log: dict[str, object] | None = None,
) -> dict[str, object]:
    """Score the official candidates. Each fold prepares frames for that candidate."""
    spec = _method_spec(method)
    _require_fold_roster(folds)
    record = log if log is not None else {}
    record["method"] = method
    record["candidates"] = [
        candidate_record(candidate)
        for candidate in spec["candidates"]
        if isinstance(candidate, (TrajectoryCandidate, DeltaCandidate))
    ]
    record["budget"] = spec["budget"]
    record["wall_clock_s"] = spec["wall_clock_s"]
    record["max_rss_bytes"] = MAX_RSS_BYTES
    record["matched_tuning"] = False
    record["status"] = "running"
    record["selected"] = None
    fold_records: list[dict[str, object]] = []
    candidate_scores: list[float] = []
    record["folds"] = fold_records
    record["candidate_scores"] = candidate_scores
    now = clock or time.perf_counter
    started = now()
    ledger = ModelLedger()
    fold_losses: list[tuple[float, ...]] = []
    fold_spikes: list[tuple[int, ...]] = []
    candidates = spec["candidates"]
    if not isinstance(candidates, tuple):
        raise ValueError("method candidates must be a tuple")
    try:
        for candidate in candidates:
            if not isinstance(candidate, (TrajectoryCandidate, DeltaCandidate)):
                raise ValueError("unknown calibration candidate")
            losses: list[float] = []
            spikes: list[int] = []
            per_subject: list[tuple[float, ...]] = []
            for fit_windows, score_windows, score_subject_id in folds:
                fold_record = run_candidate_fold(
                    fit_windows,
                    score_windows,
                    score_subject_id=score_subject_id,
                    candidate=candidate,
                    wall_clock_s=int(spec["wall_clock_s"]),
                    model_factory=model_factory,
                    ledger=ledger,
                    started=started,
                    clock=now,
                    rss_bytes=rss_bytes,
                )
                fold_records.append(fold_record)
                losses.append(float(fold_record["score_loss"]))
                spikes.append(int(fold_record["spike_count"]))
                activity_losses = fold_record["activity_losses"]
                if not isinstance(activity_losses, tuple):
                    raise ValueError("fold activity losses must be a tuple")
                per_subject.append(activity_losses)
            fold_losses.append(tuple(losses))
            fold_spikes.append(tuple(spikes))
            candidate_scores.append(aggregate_candidate_score(per_subject))
    except CalibrationStop as exc:
        record["status"] = "interrupted"
        record["selected"] = None
        record["stop_reason"] = exc.reason
        record["interrupted_fold"] = exc.partial
        record["memory"] = _memory_mark()
        exc.log = record
        raise
    try:
        selected = choose_candidate(candidates, fold_losses, fold_spikes)
    except ValueError as exc:
        if "no eligible candidate" not in str(exc):
            raise
        record["status"] = "no eligible candidate"
        record["selected"] = None
        record["memory"] = _memory_mark()
        return record
    if not isinstance(selected, (TrajectoryCandidate, DeltaCandidate)):
        raise ValueError("unknown calibration candidate")
    record["status"] = "complete"
    record["selected"] = candidate_record(selected)
    record["memory"] = _memory_mark()
    return record
