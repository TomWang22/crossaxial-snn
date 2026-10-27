"""Synthetic checks for the bounded UCI HAR learning pilot."""

from __future__ import annotations

import numpy as np
import pytest

from crossaxial_snn.uci_har import ACTIVITY_NAMES
from crossaxial_snn.uci_har_learning_pilot import (
    DIAGNOSTIC_SUBJECTS,
    MAX_ACTIVE_FRACTION,
    MAX_OPTIMIZER_STEPS,
    MAX_RSS_BYTES,
    MAX_SPIKES,
    MIN_SPIKES,
    OPTIMIZATION_SUBJECTS,
    PILOT_GAINS,
    WALL_CLOCK_SECONDS,
    branch_firing_reason,
    class_index,
    gains_in_band,
    next_action_block,
    planned_optimizer_steps,
    select_learning_windows,
)


def _grid() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    subjects: list[int] = []
    activities: list[int] = []
    partitions: list[str] = []
    for subject in range(1, 31):
        for activity in range(1, 7):
            subjects.append(subject)
            activities.append(activity)
            partitions.append("train" if subject % 2 == 0 else "test")
    return (
        np.asarray(subjects, dtype=np.int64),
        np.asarray(activities, dtype=np.int64),
        np.asarray(partitions),
    )


def test_selection_pairs_each_group_and_keeps_subjects_disjoint() -> None:
    subject_id, activity_id, partition = _grid()
    optimization, diagnostic = select_learning_windows(
        subject_id,
        activity_id,
        partition,
        ACTIVITY_NAMES,
    )
    assert [item.subject_id for item in optimization] == list(OPTIMIZATION_SUBJECTS)
    assert [item.subject_id for item in diagnostic] == list(DIAGNOSTIC_SUBJECTS)
    assert [item.activity_id for item in optimization] == [1, 2, 3, 4, 5, 6]
    assert [item.activity_id for item in diagnostic] == [1, 2, 3, 4, 5, 6]
    assert all(item.selection == "paired_subject" for item in optimization + diagnostic)
    opt_subjects = {item.subject_id for item in optimization}
    diag_subjects = {item.subject_id for item in diagnostic}
    assert opt_subjects.isdisjoint(diag_subjects)
    assert opt_subjects.isdisjoint({1, 30})
    assert diag_subjects.isdisjoint({1, 30})
    assert len({item.row_index for item in optimization + diagnostic}) == 12


def test_fallback_stays_inside_the_subject_group() -> None:
    subject_id, activity_id, partition = _grid()
    keep = ~((subject_id == 8) & (activity_id == 1))
    optimization, diagnostic = select_learning_windows(
        subject_id[keep],
        activity_id[keep],
        partition[keep],
        ACTIVITY_NAMES,
    )
    walking = optimization[0]
    assert walking.activity_name == "WALKING"
    assert walking.subject_id == 9
    assert walking.selection == "group_fallback"
    assert walking.subject_id in OPTIMIZATION_SUBJECTS
    assert all(item.subject_id in OPTIMIZATION_SUBJECTS for item in optimization)
    assert all(item.subject_id in DIAGNOSTIC_SUBJECTS for item in diagnostic)
    assert {item.subject_id for item in optimization}.isdisjoint(
        {item.subject_id for item in diagnostic}
    )
    assert 2 not in {item.subject_id for item in optimization}
    assert 14 not in {item.subject_id for item in optimization}


def test_missing_class_inside_a_group_stops() -> None:
    subject_id, activity_id, partition = _grid()
    keep = ~(np.isin(subject_id, OPTIMIZATION_SUBJECTS) & (activity_id == 4))
    with pytest.raises(ValueError, match="SITTING"):
        select_learning_windows(
            subject_id[keep],
            activity_id[keep],
            partition[keep],
            ACTIVITY_NAMES,
        )


def test_firing_gate_boundaries_and_gain_list() -> None:
    assert MIN_SPIKES == 8
    assert MAX_SPIKES == 2048
    assert MAX_ACTIVE_FRACTION == 0.05
    assert PILOT_GAINS == (1.0, 2.0, 4.0)
    assert branch_firing_reason(8, 0.05) == "in_band"
    assert branch_firing_reason(2048, 0.05) == "in_band"
    assert branch_firing_reason(7, 0.0) == "silent"
    assert branch_firing_reason(2049, 0.0) == "saturated"
    assert branch_firing_reason(100, 0.05 + 1e-9) == "saturated"
    assert branch_firing_reason(0, 0.9) == "silent_and_saturated"
    reasons = {
        1.0: ["silent"] + ["in_band"] * 17,
        2.0: ["in_band"] * 18,
        4.0: ["saturated"] + ["in_band"] * 17,
    }
    assert gains_in_band(reasons) == [2.0]
    assert planned_optimizer_steps([]) == 0
    assert planned_optimizer_steps([1.0, 2.0, 4.0]) == 18


def test_class_index_matches_activity_order() -> None:
    assert [class_index(activity) for activity in range(1, 7)] == [0, 1, 2, 3, 4, 5]
    with pytest.raises(ValueError, match="label"):
        class_index(0)


def test_limits_block_the_next_action_without_raising_the_caps() -> None:
    assert WALL_CLOCK_SECONDS == 15 * 60
    assert MAX_RSS_BYTES == 1_342_177_280
    assert MAX_OPTIMIZER_STEPS == 18
    assert next_action_block(elapsed_s=0, rss_bytes=1, optimizer_steps=0) is None
    assert next_action_block(elapsed_s=0, rss_bytes=MAX_RSS_BYTES, optimizer_steps=17) is None
    assert next_action_block(elapsed_s=WALL_CLOCK_SECONDS, rss_bytes=1, optimizer_steps=0) == "wall_clock"
    assert next_action_block(elapsed_s=0, rss_bytes=MAX_RSS_BYTES + 1, optimizer_steps=0) == "rss"
    assert next_action_block(elapsed_s=0, rss_bytes=1, optimizer_steps=18) == "optimizer_steps"
    assert (
        next_action_block(
            elapsed_s=0,
            rss_bytes=1,
            optimizer_steps=18,
            starting_optimizer_step=False,
        )
        is None
    )
