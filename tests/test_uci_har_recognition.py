"""Synthetic checks for the activity-recognition split. No archive reads."""

from __future__ import annotations

import math

import numpy as np
import pytest

from crossaxial_snn.uci_har import ACTIVITY_NAMES
from crossaxial_snn.uci_har_recognition import (
    CALIBRATION_SUBJECTS,
    DELTA_CANDIDATES,
    FIT_SUBJECTS,
    FIT_WINDOWS_PER_ACTIVITY,
    MAX_RSS_BYTES,
    TEST_SUBJECT_ID,
    TRAJECTORY_GAINS,
    VALIDATION_SUBJECT_ID,
    assign_recognition_roles,
    assert_held_out_subject_untrained,
    calibration_budget,
    calibration_folds,
    choose_candidate,
    mean_subject_losses,
    select_activity_windows,
    subject_level_loss,
    windows_in_loader_order,
)


def _ids(*pairs: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    subjects = [subject for subject, _activity in pairs]
    activities = [activity for _subject, activity in pairs]
    return np.asarray(subjects, dtype=np.int64), np.asarray(activities, dtype=np.int64)


def test_roles_follow_subject_id_and_keep_sealed_subjects_out_of_fitting() -> None:
    subject_id = np.array([30, 1, 25, 29, 2, 24, 20], dtype=np.int64)
    roles = assign_recognition_roles(subject_id)
    assert roles.tolist() == [
        "test",
        "validation",
        "calibration",
        "calibration",
        "fit",
        "fit",
        "fit",
    ]
    assert TEST_SUBJECT_ID == 30
    assert VALIDATION_SUBJECT_ID == 1
    assert CALIBRATION_SUBJECTS == (25, 26, 27, 28, 29)
    assert 1 not in FIT_SUBJECTS and 30 not in FIT_SUBJECTS
    assert set(CALIBRATION_SUBJECTS).isdisjoint(FIT_SUBJECTS)
    with pytest.raises(ValueError, match="subject"):
        assign_recognition_roles(np.array([31], dtype=np.int64))


def test_window_selection_keeps_earliest_loader_rows_and_names_a_missing_class() -> None:
    subject_id, activity_id = _ids((25, 1), (25, 1), (25, 1), (26, 4))
    selected = select_activity_windows(
        subject_id,
        activity_id,
        subjects=(25,),
        activities=(1,),
        per_activity=2,
        role="calibration",
        activity_names=ACTIVITY_NAMES,
    )
    assert [item.row_index for item in selected] == [0, 1]
    assert all(item.subject_id == 25 for item in selected)
    subject_id, activity_id = _ids((25, 2), (25, 3), (25, 4), (25, 5), (25, 6))
    with pytest.raises(ValueError, match="missing class WALKING for subject 25"):
        select_activity_windows(
            subject_id,
            activity_id,
            subjects=(25,),
            activities=tuple(range(1, 7)),
            per_activity=1,
            role="calibration",
            activity_names=ACTIVITY_NAMES,
        )


def test_selection_rejects_subjects_outside_the_declared_role() -> None:
    subject_id, activity_id = _ids((25, 1), (2, 1), (1, 1))
    with pytest.raises(ValueError, match="outside the fit role"):
        select_activity_windows(
            subject_id,
            activity_id,
            subjects=(25,),
            activities=(1,),
            per_activity=1,
            role="fit",
            activity_names=ACTIVITY_NAMES,
        )
    with pytest.raises(ValueError, match="outside the calibration role"):
        select_activity_windows(
            subject_id,
            activity_id,
            subjects=(2, 1),
            activities=(1,),
            per_activity=1,
            role="calibration",
            activity_names=ACTIVITY_NAMES,
        )


def test_loader_order_sorts_selected_windows_by_row_index() -> None:
    subject_id, activity_id = _ids((26, 1), (25, 1), (26, 2), (25, 2))
    selected = select_activity_windows(
        subject_id,
        activity_id,
        subjects=(25, 26),
        activities=(1, 2),
        per_activity=1,
        role="calibration",
        activity_names=ACTIVITY_NAMES,
    )
    ordered = windows_in_loader_order(selected)
    assert [item.row_index for item in ordered] == [0, 1, 2, 3]
    assert [item.subject_id for item in ordered] == [26, 25, 26, 25]


def test_calibration_folds_reject_duplicates_sealed_and_outside_subjects() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        calibration_folds((25, 25, 26, 27, 28))
    with pytest.raises(ValueError, match="sealed"):
        calibration_folds((25, 26, 27, 28, 1))
    with pytest.raises(ValueError, match="calibration group"):
        calibration_folds((25, 26, 27, 28, 24))


def test_held_out_scores_average_activities_then_subjects_equally() -> None:
    assert subject_level_loss((0.0, 0.0, 0.0, 0.0, 0.0, 6.0)) == 1.0
    assert mean_subject_losses((0.0, 0.0, 0.0, 0.0, 5.0)) == 1.0
    with pytest.raises(ValueError, match="six activity"):
        subject_level_loss((1.0, 1.0, 1.0))
    assert_held_out_subject_untrained(25, (26, 27, 28, 29))
    with pytest.raises(ValueError, match="held-out"):
        assert_held_out_subject_untrained(25, (25, 26))


def test_calibration_folds_are_subject_disjoint_and_exclude_sealed_subjects() -> None:
    folds = calibration_folds()
    assert len(folds) == 5
    score_subjects = [fold.score_subject_id for fold in folds]
    assert score_subjects == [25, 26, 27, 28, 29]
    for fold in folds:
        assert fold.score_subject_id not in fold.fit_subject_ids
        assert fold.score_subject_id not in (1, 30)
        assert set(fold.fit_subject_ids).isdisjoint({1, 30})
        assert set(fold.fit_subject_ids) | {fold.score_subject_id} == set(CALIBRATION_SUBJECTS)


def test_candidate_choice_uses_held_out_scores_and_stops_when_none_qualify() -> None:
    chosen = choose_candidate(
        TRAJECTORY_GAINS,
        fold_losses=((1.2, 1.2, 1.2, 1.2, 1.2), (1.0, 1.0, 1.0, 1.0, 1.0), (0.5, 0.5, 0.5, 0.5, 0.5)),
        fold_spikes=((1, 1, 1, 1, 1), (1, 1, 1, 1, 1), (0, 1, 1, 1, 1)),
    )
    assert chosen == 2.0
    tied = choose_candidate(
        TRAJECTORY_GAINS,
        fold_losses=((1.0, 1.0, 1.0, 1.0, 1.0), (1.0 + 1e-6, 1.0, 1.0, 1.0, 1.0), (3.0, 3.0, 3.0, 3.0, 3.0)),
        fold_spikes=((2, 2, 2, 2, 2), (2, 2, 2, 2, 2), (2, 2, 2, 2, 2)),
    )
    assert tied == 1.0
    with pytest.raises(ValueError, match="no eligible candidate"):
        choose_candidate(
            TRAJECTORY_GAINS,
            fold_losses=((math.nan, 1, 1, 1, 1), (1, 1, 1, 1, 1), (1, 1, 1, 1, 1)),
            fold_spikes=((1, 1, 1, 1, 1), (0, 1, 1, 1, 1), (0, 1, 1, 1, 1)),
        )


def test_delta_search_is_larger_and_the_caps_stay_fixed() -> None:
    trajectory = calibration_budget("trajectory")
    delta = calibration_budget("delta")
    assert len(TRAJECTORY_GAINS) == 3
    assert len(DELTA_CANDIDATES) == 9
    assert DELTA_CANDIDATES[0] == (1.0, 0.05)
    assert DELTA_CANDIDATES[-1] == (4.0, 0.2)
    assert trajectory["n_fits"] == 15
    assert trajectory["optimizer_steps"] == 360
    assert delta["n_fits"] == 45
    assert delta["optimizer_steps"] == 1080
    assert delta["n_fits"] == 3 * trajectory["n_fits"]
    assert "larger" in delta["budget_note"]
    assert MAX_RSS_BYTES == 1_342_177_280
    with pytest.raises(ValueError, match="method"):
        calibration_budget("other")
