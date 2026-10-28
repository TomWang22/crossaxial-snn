"""Pure rosters for the stage-A subject-held-out evaluation.

This module does not encode signals, load a dataset, train a model,
write a checkpoint, or score a subject. Subject 1 and subject 30 are
rejected before any of those operations could start.
"""

from __future__ import annotations

from typing import Mapping, Sequence

from crossaxial_snn.uci_har_recognition import (
    DELTA_CALIBRATION_SECONDS,
    DELTA_CANDIDATES,
    FIT_SECONDS,
    MAX_RSS_BYTES,
    STEPS_PER_CALIBRATION_FIT,
    TRAJECTORY_CALIBRATION_SECONDS,
    TRAJECTORY_GAINS,
    VALIDATION_SECONDS,
)

HELD_OUT_SUBJECTS: tuple[int, ...] = tuple(range(2, 30))
TRAINING_POOL_SUBJECTS: tuple[int, ...] = tuple(range(2, 30))
N_OUTER_FOLDS: int = 28
N_TRAINING_POOL: int = 27
N_CALIBRATION_SUBJECTS: int = 5
N_FIT_SUBJECTS: int = 22
INNER_FIT_STEPS: int = 4 * 6 * 1
REPRESENTATIVE_FIT_STEPS: int = N_FIT_SUBJECTS * 6 * 2
TRAJECTORY_CALIBRATION_STEPS: int = 3 * 5 * INNER_FIT_STEPS
DELTA_CALIBRATION_STEPS: int = 9 * 5 * INNER_FIT_STEPS
FOLD_OPTIMIZER_STEPS: int = (
    TRAJECTORY_CALIBRATION_STEPS
    + DELTA_CALIBRATION_STEPS
    + REPRESENTATIVE_FIT_STEPS
    + REPRESENTATIVE_FIT_STEPS
)
CAMPAIGN_OPTIMIZER_STEPS: int = N_OUTER_FOLDS * FOLD_OPTIMIZER_STEPS
OUTER_SCORE_STEPS: int = 0
FOLD_STATUSES: tuple[str, ...] = (
    "not-started",
    "incomplete",
    "partial-score",
    "complete",
)
INCOMPLETE_PHASES: frozenset[str] = frozenset(
    {
        "trajectory-calibration",
        "delta-calibration",
        "trajectory-fit",
        "delta-fit",
    }
)
MANIFEST_PATH: str = "outputs/results/stage_a/manifest.json"
PROTECTED_SUBJECT1_ARTIFACTS: tuple[str, ...] = (
    "outputs/results/uci_har_trajectory_calibration.json",
    "outputs/results/uci_har_delta_calibration.json",
    "outputs/results/uci_har_trajectory_smoke_fold.json",
    "outputs/results/uci_har_trajectory_representative_fit.json",
    "outputs/results/uci_har_delta_representative_fit.json",
    "outputs/results/uci_har_representative_frozen.json",
    "outputs/results/uci_har_subject1_validation.json",
    "outputs/checkpoints/trajectory_representative.pt",
    "outputs/checkpoints/delta_representative.pt",
)


def plan_stage_a_fold(held_out_subject: int) -> dict[str, object]:
    """Return one outer fold's roster, budgets, and not-started entry."""
    subject = _require_held_out_subject(held_out_subject)
    pool = _training_pool(subject)
    calibration = _calibration_group(pool)
    fit = _fit_group(pool, calibration)
    paths = _artifact_paths(subject)
    _reject_subject1_overwrite(paths.values())
    return {
        "protocol": "uci-har-stage-a-subject-held-out",
        "conventional_loscv": False,
        "held_out_subject": subject,
        "training_pool": pool,
        "calibration_subjects": calibration,
        "fit_subjects": fit,
        "budgets": fold_budgets(),
        "manifest_entry": _not_started_entry(subject, paths),
        "artifact_paths": paths,
        "reuses_subject1_winners": False,
    }


def plan_stage_a_campaign() -> dict[str, object]:
    """Return the 28-fold manifest. Every planned subject has one entry."""
    folds = tuple(plan_stage_a_fold(subject) for subject in HELD_OUT_SUBJECTS)
    entries = tuple(fold["manifest_entry"] for fold in folds)
    manifest = _require_manifest(entries)
    return {
        "protocol": "uci-har-stage-a-subject-held-out",
        "conventional_loscv": False,
        "planned_subjects": HELD_OUT_SUBJECTS,
        "folds": folds,
        "entries": manifest,
        "n_planned": N_OUTER_FOLDS,
        "campaign_optimizer_steps": CAMPAIGN_OPTIMIZER_STEPS,
        "manifest_path": MANIFEST_PATH,
        "protected_subject1_artifacts": PROTECTED_SUBJECT1_ARTIFACTS,
        "denominators": campaign_denominators(manifest),
    }


def fold_budgets() -> dict[str, object]:
    """Step counts and the existing per-stage clocks for one outer fold."""
    if STEPS_PER_CALIBRATION_FIT != INNER_FIT_STEPS:
        raise ValueError("inner calibration fit is no longer 24 steps")
    if len(TRAJECTORY_GAINS) != 3 or len(DELTA_CANDIDATES) != 9:
        raise ValueError("candidate lists changed")
    if TRAJECTORY_CALIBRATION_SECONDS != 30 * 60:
        raise ValueError("trajectory calibration cap changed")
    if DELTA_CALIBRATION_SECONDS != 60 * 60:
        raise ValueError("delta calibration cap changed")
    if FIT_SECONDS != 45 * 60:
        raise ValueError("representative fit cap changed")
    if VALIDATION_SECONDS != 20 * 60:
        raise ValueError("outer score cap changed")
    if MAX_RSS_BYTES != 1_342_177_280:
        raise ValueError("RSS cap changed")
    return {
        "inner_fit_steps": INNER_FIT_STEPS,
        "representative_fit_steps": REPRESENTATIVE_FIT_STEPS,
        "trajectory_calibration_steps": TRAJECTORY_CALIBRATION_STEPS,
        "delta_calibration_steps": DELTA_CALIBRATION_STEPS,
        "fold_optimizer_steps": FOLD_OPTIMIZER_STEPS,
        "outer_score_optimizer_steps": OUTER_SCORE_STEPS,
        "trajectory_candidates": TRAJECTORY_GAINS,
        "delta_candidates": DELTA_CANDIDATES,
        "trajectory_calibration_wall_clock_s": TRAJECTORY_CALIBRATION_SECONDS,
        "delta_calibration_wall_clock_s": DELTA_CALIBRATION_SECONDS,
        "trajectory_fit_wall_clock_s": FIT_SECONDS,
        "delta_fit_wall_clock_s": FIT_SECONDS,
        "trajectory_fit_cap_scope": "trajectory representative fit only",
        "delta_fit_cap_scope": "delta representative fit only",
        "outer_score_wall_clock_s": VALIDATION_SECONDS,
        "outer_score_cap_scope": "both methods together",
        "max_rss_bytes": MAX_RSS_BYTES,
        "matched_tuning": False,
        "reuses_subject1_winners": False,
    }


def publication_flags(status: str, missing_classes: Sequence[str]) -> dict[str, object]:
    """Separate accuracy from macro-F1 when a completed subject lacks a class."""
    _require_status(status)
    missing = tuple(str(name) for name in missing_classes)
    if status != "complete":
        if missing:
            raise ValueError("only a complete fold can name a missing scored class")
        return {
            "accuracy_published": False,
            "macro_f1_published": False,
            "missing_classes": (),
        }
    return {
        "accuracy_published": True,
        "macro_f1_published": len(missing) == 0,
        "missing_classes": missing,
    }


def campaign_denominators(entries: Sequence[Mapping[str, object]]) -> dict[str, int]:
    """Count published accuracy and macro-F1 without pooling windows."""
    manifest = _require_manifest(entries)
    n_accuracy = 0
    n_macro_f1 = 0
    for entry in manifest:
        status = str(entry["status"])
        accuracy_published = entry["accuracy_published"] is True
        macro_published = entry["macro_f1_published"] is True
        missing = _missing_classes(entry)
        if status == "complete":
            if not accuracy_published:
                raise ValueError("complete fold must publish accuracy")
            if macro_published and missing:
                raise ValueError("macro-F1 cannot be published when a class is missing")
            if not macro_published and not missing:
                raise ValueError("complete fold with every class present must publish macro-F1")
            n_accuracy += 1
            if macro_published:
                n_macro_f1 += 1
            continue
        if accuracy_published or macro_published:
            raise ValueError("only a complete fold publishes accuracy or macro-F1")
    return {
        "n_planned": N_OUTER_FOLDS,
        "n_accuracy": n_accuracy,
        "n_macro_f1": n_macro_f1,
    }


def record_interruption(
    entry: Mapping[str, object],
    *,
    phase: str,
    reason: str,
    record_sha256: str,
) -> dict[str, object]:
    """Freeze an in-progress fold. The input entry is left unchanged."""
    current = dict(entry)
    current["artifact_paths"] = dict(_paths_of(entry))
    if current["status"] != "not-started":
        raise ValueError(f"attempted fold {current['held_out_subject']} cannot be restarted")
    if not str(reason).strip():
        raise ValueError("interruption needs an exact reason")
    if not str(record_sha256).strip():
        raise ValueError("interruption needs the surviving record hash")
    if phase in INCOMPLETE_PHASES:
        status = "incomplete"
    elif phase == "outer-score":
        status = "partial-score"
    else:
        raise ValueError(f"unknown interruption phase {phase}")
    current["status"] = status
    current["stop_reason"] = str(reason)
    current["record_sha256"] = str(record_sha256)
    current["accuracy_published"] = False
    current["macro_f1_published"] = False
    current["missing_classes"] = ()
    return current


def plan_continuation(
    entries: Sequence[Mapping[str, object]],
    existing_paths: Sequence[str] = (),
) -> dict[str, object]:
    """Name the not-started folds a continuation may open.

    Attempted folds are returned unchanged. A not-started fold that already
    has an artifact is neither restarted nor skipped.
    """
    manifest = _require_manifest(entries)
    existing = {str(path) for path in existing_paths}
    startable: list[int] = []
    preserved: list[Mapping[str, object]] = []
    blocked: list[int] = []
    for entry in manifest:
        subject = int(entry["held_out_subject"])
        status = str(entry["status"])
        if status == "not-started":
            if entry["record_sha256"] is not None or int(entry["optimizer_steps_taken"]) != 0:
                raise ValueError("not-started fold has an attempted record")
            overlap = set(_paths_of(entry).values()) & existing
            if overlap:
                blocked.append(subject)
                continue
            startable.append(subject)
            continue
        if status in {"incomplete", "partial-score", "complete"}:
            if not str(entry["record_sha256"] or "").strip():
                raise ValueError(f"attempted fold {subject} is missing its record hash")
            preserved.append(entry)
            continue
        raise ValueError(f"unknown fold status {status}")
    if blocked:
        names = ", ".join(str(subject) for subject in blocked)
        raise ValueError(
            "not-started fold has artifacts and cannot be restarted or skipped: " + names
        )
    return {
        "startable_subjects": tuple(startable),
        "preserved_subjects": tuple(int(entry["held_out_subject"]) for entry in preserved),
        "preserved_records": tuple(dict(entry) for entry in preserved),
    }


def assert_continuation_preserves(
    before: Sequence[Mapping[str, object]],
    after: Sequence[Mapping[str, object]],
) -> None:
    """Reject a continuation that edits an attempted fold or its hash."""
    prior = {int(entry["held_out_subject"]): dict(entry) for entry in _require_manifest(before)}
    later = {int(entry["held_out_subject"]): dict(entry) for entry in _require_manifest(after)}
    for subject, record in prior.items():
        if record["status"] == "not-started":
            continue
        if later[subject] != record:
            raise ValueError(f"attempted fold {subject} was changed")


def _require_held_out_subject(held_out_subject: object) -> int:
    if isinstance(held_out_subject, bool) or not isinstance(held_out_subject, int):
        raise ValueError(f"stage A held-out subject must be an integer in 2..29; got {held_out_subject!r}")
    if held_out_subject < 2 or held_out_subject > 29:
        raise ValueError(f"stage A held-out subject must be in 2..29; got {held_out_subject}")
    return held_out_subject


def _training_pool(held_out_subject: int) -> tuple[int, ...]:
    return tuple(subject for subject in TRAINING_POOL_SUBJECTS if subject != held_out_subject)


def _calibration_group(pool: Sequence[int]) -> tuple[int, ...]:
    return tuple(sorted(pool)[-N_CALIBRATION_SUBJECTS:])


def _fit_group(pool: Sequence[int], calibration: Sequence[int]) -> tuple[int, ...]:
    chosen = set(calibration)
    return tuple(subject for subject in pool if subject not in chosen)


def _artifact_paths(held_out_subject: int) -> dict[str, str]:
    fold = f"{held_out_subject:02d}"
    results = f"outputs/results/stage_a/fold_{fold}"
    checkpoints = f"outputs/checkpoints/stage_a/fold_{fold}"
    return {
        "trajectory_calibration": f"{results}/trajectory_calibration.json",
        "delta_calibration": f"{results}/delta_calibration.json",
        "trajectory_fit": f"{results}/trajectory_representative_fit.json",
        "delta_fit": f"{results}/delta_representative_fit.json",
        "trajectory_checkpoint": f"{checkpoints}/trajectory.pt",
        "delta_checkpoint": f"{checkpoints}/delta.pt",
        "trajectory_score": f"{results}/trajectory_score.json",
        "delta_score": f"{results}/delta_score.json",
    }


def _not_started_entry(held_out_subject: int, paths: Mapping[str, str]) -> dict[str, object]:
    return {
        "held_out_subject": held_out_subject,
        "status": "not-started",
        "stop_reason": None,
        "record_sha256": None,
        "optimizer_steps_taken": 0,
        "accuracy_published": False,
        "macro_f1_published": False,
        "missing_classes": (),
        "artifact_paths": dict(paths),
    }


def _missing_classes(entry: Mapping[str, object]) -> tuple[str, ...]:
    missing = entry["missing_classes"]
    if isinstance(missing, str) or not isinstance(missing, Sequence):
        raise ValueError("missing_classes must be a sequence of class names")
    return tuple(str(name) for name in missing)


def _paths_of(entry: Mapping[str, object]) -> dict[str, str]:
    paths = entry["artifact_paths"]
    if not isinstance(paths, dict):
        raise ValueError("fold entry is missing its artifact paths")
    return {str(key): str(value) for key, value in paths.items()}


def _require_status(status: str) -> None:
    if status not in FOLD_STATUSES:
        raise ValueError(f"unknown fold status {status}")


def _require_manifest(entries: Sequence[Mapping[str, object]]) -> tuple[Mapping[str, object], ...]:
    if len(entries) != N_OUTER_FOLDS:
        raise ValueError("campaign manifest needs one entry for every held-out subject")
    subjects = tuple(int(entry["held_out_subject"]) for entry in entries)
    if subjects != HELD_OUT_SUBJECTS:
        raise ValueError("campaign manifest subjects must be 2..29 in ascending order")
    for entry in entries:
        _require_status(str(entry["status"]))
    return tuple(entries)


def _reject_subject1_overwrite(paths: Sequence[str]) -> None:
    protected = set(PROTECTED_SUBJECT1_ARTIFACTS)
    overlap = sorted(set(paths) & protected)
    if overlap:
        raise ValueError(f"stage A path overwrites a subject-1 artifact: {overlap}")
