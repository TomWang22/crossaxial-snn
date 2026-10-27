"""Fixture checks for the exploratory micro-learning protocol."""

from __future__ import annotations

import math

import numpy as np
import pytest

from crossaxial_snn.uci_har import ACTIVITY_NAMES
from crossaxial_snn.uci_har_micro_learning import (
    DIAGNOSTIC_SUBJECTS,
    EXPLORATORY_GAIN,
    MAX_OPTIMIZER_STEPS,
    MAX_RSS_BYTES,
    OPTIMIZATION_SUBJECTS,
    WALL_CLOCK_SECONDS,
    classify_outcome,
    clone_state_dict,
    next_action_block,
    require_finite,
    select_micro_windows,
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
            subjects.append(subject)
            activities.append(activity)
            partitions.append("later")
    return (
        np.asarray(subjects, dtype=np.int64),
        np.asarray(activities, dtype=np.int64),
        np.asarray(partitions),
    )


def test_selection_takes_two_subjects_per_activity_and_stays_disjoint() -> None:
    subject_id, activity_id, partition = _grid()
    optimization, diagnostic = select_micro_windows(
        subject_id,
        activity_id,
        partition,
        ACTIVITY_NAMES,
    )
    assert OPTIMIZATION_SUBJECTS == (20, 21)
    assert DIAGNOSTIC_SUBJECTS == (22, 23)
    assert len(optimization) == 12
    assert len(diagnostic) == 12
    assert [item.subject_id for item in optimization] == [20] * 6 + [21] * 6
    assert [item.activity_id for item in optimization] == [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6]
    assert [item.subject_id for item in diagnostic] == [22] * 6 + [23] * 6
    opt_subjects = {item.subject_id for item in optimization}
    diag_subjects = {item.subject_id for item in diagnostic}
    assert opt_subjects.isdisjoint(diag_subjects)
    assert opt_subjects.isdisjoint({1, 30})
    assert diag_subjects.isdisjoint({1, 30})
    assert all(item.row_index % 2 == 0 for item in optimization + diagnostic)
    assert EXPLORATORY_GAIN == 4.0


def test_missing_class_names_the_subject_and_does_not_substitute() -> None:
    subject_id, activity_id, partition = _grid()
    keep = ~((subject_id == 20) & (activity_id == 4))
    with pytest.raises(ValueError, match="missing class SITTING for subject 20"):
        select_micro_windows(
            subject_id[keep],
            activity_id[keep],
            partition[keep],
            ACTIVITY_NAMES,
        )


def test_outcome_rules_and_step_cap_stay_fixed() -> None:
    assert MAX_OPTIMIZER_STEPS == 12
    assert WALL_CLOCK_SECONDS == 15 * 60
    assert MAX_RSS_BYTES == 1_342_177_280
    assert classify_outcome(spikes=3, classifier_grad=0, classifier_update=0, mean_initial=1.5, mean_final=1.0) == "A"
    assert classify_outcome(spikes=0, classifier_grad=0, classifier_update=0, mean_initial=1.5, mean_final=1.0) == "no spikes"
    assert classify_outcome(spikes=3, classifier_grad=0.2, classifier_update=0.0, mean_initial=1.5, mean_final=1.0) == (
        "nonzero gradient without a parameter update"
    )
    assert classify_outcome(spikes=3, classifier_grad=0.2, classifier_update=0.01, mean_initial=1.5, mean_final=1.5) == "B"
    assert classify_outcome(spikes=3, classifier_grad=0.2, classifier_update=0.01, mean_initial=1.5, mean_final=1.6) == "B"
    assert classify_outcome(spikes=3, classifier_grad=0.2, classifier_update=0.01, mean_initial=1.5, mean_final=1.4) == "C"
    assert next_action_block(elapsed_s=0, rss_bytes=1, optimizer_steps=12) == "optimizer_steps"
    assert next_action_block(elapsed_s=0, rss_bytes=MAX_RSS_BYTES + 1, optimizer_steps=0, starting_optimizer_step=False) == "rss"
    assert next_action_block(elapsed_s=WALL_CLOCK_SECONDS, rss_bytes=1, optimizer_steps=0, starting_optimizer_step=False) == "wall_clock"
    with pytest.raises(ValueError, match="non-finite"):
        require_finite("loss", math.nan)
    with pytest.raises(ValueError, match="non-finite"):
        require_finite("gradient", math.inf)


def test_state_snapshot_does_not_alias_the_source() -> None:
    torch = pytest.importorskip("torch")
    source = {"weight": torch.ones(2, 2)}
    cloned = clone_state_dict(source)
    source["weight"].fill_(0)
    assert torch.equal(cloned["weight"], torch.ones(2, 2))
    assert cloned["weight"].data_ptr() != source["weight"].data_ptr()
