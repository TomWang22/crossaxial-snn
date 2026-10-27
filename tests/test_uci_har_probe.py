"""The feasibility probe may use only the 28 training subjects."""

from __future__ import annotations

import numpy as np
import pytest

from crossaxial_snn.uci_har import ACTIVITY_NAMES
from crossaxial_snn.uci_har_probe import (
    SEALED_PILOT_SUBJECT_IDS,
    select_training_probe,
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


def test_probe_pairs_six_activities_with_six_training_subjects() -> None:
    subject_id, activity_id, partition = _grid()
    selected = select_training_probe(
        subject_id,
        activity_id,
        partition,
        ACTIVITY_NAMES,
    )
    assert [item.activity_id for item in selected] == [1, 2, 3, 4, 5, 6]
    assert [item.subject_id for item in selected] == [2, 3, 4, 5, 6, 7]
    assert [item.row_index for item in selected] == [6, 13, 20, 27, 34, 41]
    assert all(item.subject_id not in SEALED_PILOT_SUBJECT_IDS for item in selected)
    assert SEALED_PILOT_SUBJECT_IDS == (1, 30)
    again = select_training_probe(subject_id, activity_id, partition, ACTIVITY_NAMES)
    assert [item.row_index for item in again] == [item.row_index for item in selected]


def test_probe_falls_back_without_using_a_sealed_subject() -> None:
    subject_id, activity_id, partition = _grid()
    # Subject 2 has no WALKING window. Subject 1 does, and must stay sealed.
    keep = ~((subject_id == 2) & (activity_id == 1))
    selected = select_training_probe(
        subject_id[keep],
        activity_id[keep],
        partition[keep],
        ACTIVITY_NAMES,
    )
    walking = selected[0]
    assert walking.activity_id == 1
    assert walking.subject_id == 3
    assert walking.selection == "first_eligible_of_activity"
    assert all(item.subject_id not in SEALED_PILOT_SUBJECT_IDS for item in selected)


def test_probe_rejects_a_pool_that_includes_only_sealed_subjects() -> None:
    subject_id = np.array([1, 30], dtype=np.int64)
    activity_id = np.array([1, 1], dtype=np.int64)
    partition = np.array(["train", "test"])
    with pytest.raises(ValueError, match="training subjects"):
        select_training_probe(subject_id, activity_id, partition, ACTIVITY_NAMES)
