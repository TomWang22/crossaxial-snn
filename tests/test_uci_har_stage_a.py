"""Synthetic roster checks for stage A. No archive reads and no training."""

from __future__ import annotations

import ast
import builtins
from pathlib import Path

import pytest

from crossaxial_snn.uci_har_recognition import (
    CALIBRATION_SUBJECTS,
    FIT_SUBJECTS,
    TEST_SUBJECT_ID,
    VALIDATION_SUBJECT_ID,
)
from crossaxial_snn.uci_har_representative import (
    FROZEN_DELTA_GAIN,
    FROZEN_DELTA_THRESHOLD_G,
    FROZEN_TRAJECTORY_GAIN,
    MAX_FIT_STEPS,
)
from crossaxial_snn.uci_har_stage_a import (
    CAMPAIGN_OPTIMIZER_STEPS,
    HELD_OUT_SUBJECTS,
    PROTECTED_SUBJECT1_ARTIFACTS,
    assert_continuation_preserves,
    campaign_denominators,
    plan_continuation,
    plan_stage_a_campaign,
    plan_stage_a_fold,
    publication_flags,
    record_interruption,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_FOLDS = {
    2: {
        "pool": tuple(range(3, 30)),
        "calibration": (25, 26, 27, 28, 29),
        "fit": tuple(range(3, 25)),
    },
    24: {
        "pool": tuple(subject for subject in range(2, 30) if subject != 24),
        "calibration": (25, 26, 27, 28, 29),
        "fit": tuple(range(2, 24)),
    },
    25: {
        "pool": tuple(subject for subject in range(2, 30) if subject != 25),
        "calibration": (24, 26, 27, 28, 29),
        "fit": tuple(range(2, 24)),
    },
    29: {
        "pool": tuple(range(2, 29)),
        "calibration": (24, 25, 26, 27, 28),
        "fit": tuple(range(2, 24)),
    },
}


def _replace(entries: tuple[dict[str, object], ...], subject: int, updated: dict[str, object]) -> tuple[dict[str, object], ...]:
    return tuple(updated if int(entry["held_out_subject"]) == subject else dict(entry) for entry in entries)


def test_completed_subject1_role_defaults_stay_in_place() -> None:
    assert VALIDATION_SUBJECT_ID == 1
    assert TEST_SUBJECT_ID == 30
    assert CALIBRATION_SUBJECTS == (25, 26, 27, 28, 29)
    assert FIT_SUBJECTS == tuple(range(2, 25))
    assert MAX_FIT_STEPS == 276
    assert FROZEN_TRAJECTORY_GAIN == 4.0
    assert FROZEN_DELTA_GAIN == 4.0
    assert FROZEN_DELTA_THRESHOLD_G == 0.05


def test_every_outer_fold_has_the_prescribed_roster() -> None:
    assert HELD_OUT_SUBJECTS == tuple(range(2, 30))
    seen: list[int] = []
    for subject in HELD_OUT_SUBJECTS:
        plan = plan_stage_a_fold(subject)
        pool = plan["training_pool"]
        calibration = plan["calibration_subjects"]
        fit = plan["fit_subjects"]
        assert isinstance(pool, tuple)
        assert isinstance(calibration, tuple)
        assert isinstance(fit, tuple)
        assert pool == tuple(item for item in range(2, 30) if item != subject)
        assert len(pool) == 27
        assert calibration == tuple(sorted(pool)[-5:])
        assert fit == tuple(item for item in pool if item not in set(calibration))
        assert len(calibration) == 5
        assert len(fit) == 22
        assert set(calibration).isdisjoint(fit)
        assert set(calibration) | set(fit) == set(pool)
        assert subject not in pool
        assert subject not in calibration
        assert subject not in fit
        assert 1 not in pool and 30 not in pool
        assert plan["reuses_subject1_winners"] is False
        seen.append(subject)
    assert seen == list(range(2, 30))


@pytest.mark.parametrize("subject", (2, 24, 25, 29))
def test_sample_folds_match_the_approved_subject_sets(subject: int) -> None:
    plan = plan_stage_a_fold(subject)
    expected = SAMPLE_FOLDS[subject]
    assert plan["held_out_subject"] == subject
    assert plan["training_pool"] == expected["pool"]
    assert plan["calibration_subjects"] == expected["calibration"]
    assert plan["fit_subjects"] == expected["fit"]
    if subject >= 25:
        assert 24 in plan["calibration_subjects"]
        assert 24 not in plan["fit_subjects"]
    else:
        assert 24 not in plan["calibration_subjects"]


def test_budgets_keep_the_existing_search_and_the_264_step_fit() -> None:
    budgets = plan_stage_a_fold(2)["budgets"]
    assert isinstance(budgets, dict)
    assert budgets["inner_fit_steps"] == 24
    assert budgets["representative_fit_steps"] == 264
    assert budgets["trajectory_calibration_steps"] == 360
    assert budgets["delta_calibration_steps"] == 1080
    assert budgets["fold_optimizer_steps"] == 1968
    assert budgets["outer_score_optimizer_steps"] == 0
    assert budgets["trajectory_candidates"] == (1.0, 2.0, 4.0)
    assert budgets["delta_candidates"] == (
        (1.0, 0.05),
        (1.0, 0.1),
        (1.0, 0.2),
        (2.0, 0.05),
        (2.0, 0.1),
        (2.0, 0.2),
        (4.0, 0.05),
        (4.0, 0.1),
        (4.0, 0.2),
    )
    assert budgets["trajectory_calibration_wall_clock_s"] == 30 * 60
    assert budgets["delta_calibration_wall_clock_s"] == 60 * 60
    assert budgets["trajectory_fit_wall_clock_s"] == 45 * 60
    assert budgets["delta_fit_wall_clock_s"] == 45 * 60
    assert budgets["trajectory_fit_cap_scope"] == "trajectory representative fit only"
    assert budgets["delta_fit_cap_scope"] == "delta representative fit only"
    assert budgets["outer_score_wall_clock_s"] == 20 * 60
    assert budgets["outer_score_cap_scope"] == "both methods together"
    assert budgets["max_rss_bytes"] == 1_342_177_280
    assert budgets["matched_tuning"] is False
    assert budgets["reuses_subject1_winners"] is False
    assert CAMPAIGN_OPTIMIZER_STEPS == 28 * 1968 == 55104


def test_invalid_held_out_subjects_are_rejected_before_any_file_or_data_read(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse_open(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("planner opened a file")

    monkeypatch.setattr(builtins, "open", refuse_open)
    for subject in (1, 30, 0, 31, -4):
        with pytest.raises(ValueError, match="2\\.\\.29"):
            plan_stage_a_fold(subject)
    with pytest.raises(ValueError, match="integer"):
        plan_stage_a_fold(True)  # type: ignore[arg-type]
    plan_stage_a_campaign()


def test_manifest_lists_every_subject_as_not_started() -> None:
    campaign = plan_stage_a_campaign()
    entries = campaign["entries"]
    assert isinstance(entries, tuple)
    assert [int(entry["held_out_subject"]) for entry in entries] == list(range(2, 30))
    assert {str(entry["status"]) for entry in entries} == {"not-started"}
    assert all(entry["record_sha256"] is None for entry in entries)
    assert all(entry["optimizer_steps_taken"] == 0 for entry in entries)
    assert campaign["denominators"] == {"n_planned": 28, "n_accuracy": 0, "n_macro_f1": 0}
    assert campaign["campaign_optimizer_steps"] == 55104
    assert campaign["conventional_loscv"] is False


def test_accuracy_and_macro_f1_denominators_stay_separate() -> None:
    campaign = plan_stage_a_campaign()
    entries = campaign["entries"]
    assert isinstance(entries, tuple)
    missing = publication_flags("complete", ("LAYING",))
    present = publication_flags("complete", ())
    withheld = publication_flags("incomplete", ())
    assert missing == {
        "accuracy_published": True,
        "macro_f1_published": False,
        "missing_classes": ("LAYING",),
    }
    assert present["macro_f1_published"] is True
    assert withheld["accuracy_published"] is False
    first = dict(entries[0])
    second = dict(entries[1])
    third = dict(entries[2])
    first.update(missing)
    first["status"] = "complete"
    first["record_sha256"] = "a" * 64
    second.update(present)
    second["status"] = "complete"
    second["record_sha256"] = "b" * 64
    third.update(withheld)
    third["status"] = "incomplete"
    third["record_sha256"] = "c" * 64
    third["stop_reason"] = "missing class LAYING for subject 4"
    updated = _replace(tuple(dict(entry) for entry in entries), 2, first)
    updated = _replace(updated, 3, second)
    updated = _replace(updated, 4, third)
    assert campaign_denominators(updated) == {"n_planned": 28, "n_accuracy": 2, "n_macro_f1": 1}


def test_continuation_starts_only_not_started_folds_and_preserves_hashes() -> None:
    campaign = plan_stage_a_campaign()
    entries = tuple(dict(entry) for entry in campaign["entries"])  # type: ignore[union-attr]
    original = dict(entries[0])
    interrupted = record_interruption(
        original,
        phase="trajectory-calibration",
        reason="wall clock",
        record_sha256="d" * 64,
    )
    assert original["status"] == "not-started"
    assert original["record_sha256"] is None
    assert interrupted["status"] == "incomplete"
    assert interrupted["record_sha256"] == "d" * 64
    assert interrupted["artifact_paths"] == original["artifact_paths"]
    with pytest.raises(ValueError, match="cannot be restarted"):
        record_interruption(interrupted, phase="delta-calibration", reason="again", record_sha256="e" * 64)
    scored = record_interruption(
        entries[1],
        phase="outer-score",
        reason="rss cap",
        record_sha256="f" * 64,
    )
    assert scored["status"] == "partial-score"
    attempted = _replace(entries, 2, interrupted)
    attempted = _replace(attempted, 3, scored)
    continuation = plan_continuation(attempted)
    assert continuation["startable_subjects"] == tuple(range(4, 30))
    assert continuation["preserved_subjects"] == (2, 3)
    assert continuation["preserved_records"][0]["record_sha256"] == "d" * 64
    changed = _replace(attempted, 2, {**interrupted, "record_sha256": "0" * 64})
    with pytest.raises(ValueError, match="attempted fold 2 was changed"):
        assert_continuation_preserves(attempted, changed)
    assert_continuation_preserves(attempted, attempted)
    leftover = interrupted["artifact_paths"]["trajectory_calibration"]
    with pytest.raises(ValueError, match="cannot be restarted or skipped: 4"):
        plan_continuation(attempted, existing_paths=(str(leftover).replace("fold_02", "fold_04"),))


def test_artifact_paths_are_unique_and_leave_subject1_files_alone() -> None:
    campaign = plan_stage_a_campaign()
    protected = set(PROTECTED_SUBJECT1_ARTIFACTS)
    found: list[str] = []
    folds = campaign["folds"]
    assert isinstance(folds, tuple)
    for fold in folds:
        paths = fold["artifact_paths"]
        assert isinstance(paths, dict)
        assert set(paths) == {
            "trajectory_calibration",
            "delta_calibration",
            "trajectory_fit",
            "delta_fit",
            "trajectory_checkpoint",
            "delta_checkpoint",
            "trajectory_score",
            "delta_score",
        }
        for path in paths.values():
            assert path.startswith("outputs/results/stage_a/") or path.startswith("outputs/checkpoints/stage_a/")
            assert path not in protected
            found.append(path)
    assert len(found) == len(set(found)) == 28 * 8
    assert campaign["manifest_path"] not in protected
    entries = campaign["entries"]
    assert isinstance(entries, tuple)
    untouched = plan_continuation(entries, existing_paths=PROTECTED_SUBJECT1_ARTIFACTS)
    assert untouched["startable_subjects"] == tuple(range(2, 30))
    assert untouched["preserved_subjects"] == ()


def test_planner_module_does_not_import_an_encoder_loader_or_trainer() -> None:
    source = (ROOT / "src/crossaxial_snn/uci_har_stage_a.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.append(node.module)
    assert imported == [
        "__future__",
        "typing",
        "crossaxial_snn.uci_har_recognition",
    ]
    for forbidden in (
        "encode_window",
        "encode_delta_window",
        "load_uci_har",
        "score_validation",
        "plan_calibration",
        "plan_representative_fit",
        "torch",
    ):
        assert forbidden not in source
