"""Subject roles and window selection for the activity-recognition protocol.

This module does not encode signals, choose a gain, or score a subject.
Subjects 1 and 30 stay out of the calibration folds and the fit list.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from crossaxial_snn.uci_har import ACTIVITY_NAMES

TEST_SUBJECT_ID: int = 30
VALIDATION_SUBJECT_ID: int = 1
CALIBRATION_SUBJECTS: tuple[int, ...] = (25, 26, 27, 28, 29)
FIT_SUBJECTS: tuple[int, ...] = tuple(range(2, 25))
FIT_WINDOWS_PER_ACTIVITY: int = 2
CALIBRATION_WINDOWS_PER_ACTIVITY: int = 1
CALIBRATION_FOLDS: int = 5
STEPS_PER_CALIBRATION_FIT: int = 4 * 6 * CALIBRATION_WINDOWS_PER_ACTIVITY
TRAJECTORY_GAINS: tuple[float, ...] = (1.0, 2.0, 4.0)
DELTA_THRESHOLDS_G: tuple[float, ...] = (0.05, 0.1, 0.2)
DELTA_CANDIDATES: tuple[tuple[float, float], ...] = tuple(
    (gain, threshold) for gain in TRAJECTORY_GAINS for threshold in DELTA_THRESHOLDS_G
)
TIE_ATOL: float = 1e-5
MAX_RSS_BYTES: int = 1_342_177_280
TRAJECTORY_CALIBRATION_SECONDS: int = 30 * 60
DELTA_CALIBRATION_SECONDS: int = 60 * 60
FIT_SECONDS: int = 45 * 60
VALIDATION_SECONDS: int = 20 * 60
DELTA_BUDGET_NOTE: str = (
    "The delta search is larger than the trajectory search because it "
    "calibrates occupancy gain and the delta threshold. The comparison "
    "does not claim matched tuning effort."
)


@dataclass(frozen=True)
class SelectedWindow:
    """One loader-order row. Selection does not read acceleration."""

    row_index: int
    subject_id: int
    activity_id: int
    activity_name: str
    role: str


@dataclass(frozen=True)
class CalibrationFold:
    """One held-out calibration subject and the four subjects used to fit."""

    score_subject_id: int
    fit_subject_ids: tuple[int, ...]


_ROLE_SUBJECTS: dict[str, frozenset[int]] = {
    "test": frozenset({TEST_SUBJECT_ID}),
    "validation": frozenset({VALIDATION_SUBJECT_ID}),
    "calibration": frozenset(CALIBRATION_SUBJECTS),
    "fit": frozenset(FIT_SUBJECTS),
}


def _permitted_subjects(role: str) -> frozenset[int]:
    try:
        return _ROLE_SUBJECTS[role]
    except KeyError as exc:
        raise ValueError(f"unknown role {role}") from exc


def assign_recognition_roles(subject_id: np.ndarray) -> np.ndarray:
    """Map each window to ``test``, ``validation``, ``calibration``, or ``fit``.

    Donor directory is not an argument. Every window of a subject shares a role.
    """
    subjects = np.asarray(subject_id)
    if subjects.ndim != 1:
        raise ValueError("subject ids must be one value per window")
    unknown = sorted({int(value) for value in subjects} - set(range(1, 31)))
    if unknown:
        raise ValueError(f"subject ids outside 1..30: {unknown}")
    roles = np.empty(subjects.shape[0], dtype="U12")
    for index, subject in enumerate(int(value) for value in subjects):
        roles[index] = _role_for_subject(subject)
    return roles


def select_activity_windows(
    subject_id: np.ndarray,
    activity_id: np.ndarray,
    *,
    subjects: Sequence[int],
    activities: Sequence[int],
    per_activity: int,
    role: str,
    activity_names: dict[int, str] | None = None,
) -> tuple[SelectedWindow, ...]:
    """Keep the earliest ``per_activity`` loader rows for each subject and activity.

    ``subject_id`` and ``activity_id`` are in loader order. Row index is the
    position in those arrays. A subject with no row of a requested activity
    raises ``ValueError`` naming the class and the subject.
    """
    if per_activity < 1:
        raise ValueError("per_activity must be at least 1")
    permitted = _permitted_subjects(role)
    names = ACTIVITY_NAMES if activity_names is None else activity_names
    subjects_array = np.asarray(subject_id)
    activities_array = np.asarray(activity_id)
    if subjects_array.shape != activities_array.shape or subjects_array.ndim != 1:
        raise ValueError("subject and activity rows must align")
    chosen: list[SelectedWindow] = []
    for subject in subjects:
        if int(subject) not in permitted:
            raise ValueError(f"subject {subject} is outside the {role} role")
        for activity in activities:
            rows = np.flatnonzero((subjects_array == subject) & (activities_array == activity))
            if rows.size == 0:
                raise ValueError(f"missing class {names[int(activity)]} for subject {subject}")
            for row in rows[:per_activity]:
                index = int(row)
                activity_value = int(activities_array[index])
                chosen.append(
                    SelectedWindow(
                        row_index=index,
                        subject_id=int(subjects_array[index]),
                        activity_id=activity_value,
                        activity_name=names[activity_value],
                        role=role,
                    )
                )
    return tuple(chosen)


def windows_in_loader_order(windows: Sequence[SelectedWindow]) -> tuple[SelectedWindow, ...]:
    """Sort selected rows by loader index before a training loop."""
    rows = [window.row_index for window in windows]
    if len(rows) != len(set(rows)):
        raise ValueError("duplicate loader row in the selected windows")
    return tuple(sorted(windows, key=lambda window: window.row_index))


def subject_level_loss(activity_losses: Sequence[float]) -> float:
    """Unweighted mean of the six activity losses for one held-out subject."""
    if len(activity_losses) != len(ACTIVITY_NAMES):
        raise ValueError("held-out subject needs six activity losses")
    values = [float(loss) for loss in activity_losses]
    if any(not math.isfinite(loss) for loss in values):
        raise ValueError("non-finite loss")
    return float(sum(values) / len(values))


def mean_subject_losses(subject_losses: Sequence[float]) -> float:
    """Unweighted mean of the five held-out subject scores."""
    if len(subject_losses) != CALIBRATION_FOLDS:
        raise ValueError("candidate score needs five subject-level losses")
    values = [float(loss) for loss in subject_losses]
    if any(not math.isfinite(loss) for loss in values):
        raise ValueError("non-finite loss")
    return float(sum(values) / len(values))


def assert_held_out_subject_untrained(
    score_subject_id: int,
    updated_subject_ids: Sequence[int],
) -> None:
    """Reject a fold whose parameter updates touched the score subject."""
    if int(score_subject_id) in {int(subject) for subject in updated_subject_ids}:
        raise ValueError("held-out calibration subject received a parameter update")


def calibration_folds(
    subjects: Sequence[int] = CALIBRATION_SUBJECTS,
) -> tuple[CalibrationFold, ...]:
    """Leave one calibration subject out of each inner fit."""
    group = tuple(int(subject) for subject in subjects)
    if len(group) != len(set(group)):
        raise ValueError("duplicate calibration subject")
    if set(group) & {TEST_SUBJECT_ID, VALIDATION_SUBJECT_ID}:
        raise ValueError("sealed subject entered calibration folds")
    outside = sorted(set(group) - set(CALIBRATION_SUBJECTS))
    if outside:
        raise ValueError(f"subject outside the calibration group: {outside}")
    folds = []
    for score_subject in group:
        fit_subjects = tuple(subject for subject in group if subject != score_subject)
        folds.append(CalibrationFold(score_subject_id=score_subject, fit_subject_ids=fit_subjects))
    return tuple(folds)


def choose_candidate(
    candidates: Sequence[object],
    fold_losses: Sequence[Sequence[float]],
    fold_spikes: Sequence[Sequence[float]],
    *,
    tie_atol: float = TIE_ATOL,
) -> object:
    """Pick the prespecified candidate with the lowest mean held-out loss.

    A fold with a non-finite loss or a zero spike count makes its candidate
    ineligible. No eligible candidate raises ``ValueError``. Scores within
    ``tie_atol`` keep the earlier candidate.
    """
    if len(candidates) != len(fold_losses) or len(candidates) != len(fold_spikes):
        raise ValueError("candidates and fold scores must align")
    eligible: list[tuple[float, int]] = []
    for index, candidate_losses in enumerate(fold_losses):
        spikes = fold_spikes[index]
        if len(candidate_losses) != CALIBRATION_FOLDS or len(spikes) != CALIBRATION_FOLDS:
            raise ValueError("each candidate needs one score for every calibration fold")
        if all(_fold_is_eligible(loss, spike) for loss, spike in zip(candidate_losses, spikes)):
            eligible.append((mean_subject_losses(candidate_losses), index))
    if not eligible:
        raise ValueError("no eligible candidate")
    best_loss = min(loss for loss, _index in eligible)
    within = [index for loss, index in eligible if abs(loss - best_loss) <= tie_atol]
    return candidates[min(within)]


def calibration_budget(method: str) -> dict[str, object]:
    """Count inner fits and optimizer steps for one method."""
    if method == "trajectory":
        n_candidates = len(TRAJECTORY_GAINS)
        note = "Three occupancy gains, five subject-disjoint folds."
    elif method == "delta":
        n_candidates = len(DELTA_CANDIDATES)
        note = DELTA_BUDGET_NOTE
    else:
        raise ValueError(f"unknown method {method}")
    n_fits = n_candidates * CALIBRATION_FOLDS
    return {
        "method": method,
        "n_candidates": n_candidates,
        "n_folds": CALIBRATION_FOLDS,
        "steps_per_fit": STEPS_PER_CALIBRATION_FIT,
        "n_fits": n_fits,
        "optimizer_steps": n_fits * STEPS_PER_CALIBRATION_FIT,
        "budget_note": note,
    }


def _role_for_subject(subject: int) -> str:
    if subject == TEST_SUBJECT_ID:
        return "test"
    if subject == VALIDATION_SUBJECT_ID:
        return "validation"
    if subject in CALIBRATION_SUBJECTS:
        return "calibration"
    if subject in FIT_SUBJECTS:
        return "fit"
    raise ValueError(f"subject {subject} has no recognition role")


def _fold_is_eligible(loss: float, spike_count: float) -> bool:
    return math.isfinite(loss) and math.isfinite(spike_count) and spike_count > 0
