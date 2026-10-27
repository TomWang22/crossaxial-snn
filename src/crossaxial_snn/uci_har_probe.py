"""Deterministic training-subject windows for the UCI HAR feasibility probe.

Subjects 1 and 30 are the sealed pilot validation and test subjects. This
selector never returns their rows. It does not read acceleration values.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SEALED_PILOT_SUBJECT_IDS: tuple[int, int] = (1, 30)
N_PROBE_WINDOWS: int = 6

SELECTION_RULE: str = (
    "Drop subject ids 1 and 30. Sort the remaining ids. For activity k from "
    "1 through 6, take the earliest loader-order window of that activity "
    "from the k-th remaining subject. If that subject has no such window, "
    "take the earliest window of that activity from any remaining subject. "
    "The choice uses subject id and activity id only."
)


@dataclass(frozen=True)
class ProbeWindowRef:
    """One selected row. ``row_index`` indexes the arrays passed to the selector."""

    row_index: int
    subject_id: int
    activity_id: int
    activity_name: str
    source_partition: str
    selection: str


def select_training_probe(
    subject_id: np.ndarray,
    activity_id: np.ndarray,
    source_partition: np.ndarray,
    activity_names: dict[int, str],
) -> tuple[ProbeWindowRef, ...]:
    """Return six training-subject windows, one for each activity."""
    subjects = np.asarray(subject_id)
    activities = np.asarray(activity_id)
    partitions = np.asarray(source_partition)
    if subjects.shape != activities.shape or subjects.shape != partitions.shape:
        raise ValueError("subject, activity, and partition rows must align")
    if subjects.ndim != 1:
        raise ValueError("subject ids must be one value per window")

    eligible = ~np.isin(subjects, SEALED_PILOT_SUBJECT_IDS)
    eligible_ids = sorted(int(value) for value in np.unique(subjects[eligible]))
    if len(eligible_ids) < N_PROBE_WINDOWS:
        raise ValueError(
            "training subjects are fewer than six after sealing the pilot subjects"
        )

    chosen: list[ProbeWindowRef] = []
    for offset, activity in enumerate(range(1, N_PROBE_WINDOWS + 1)):
        target = eligible_ids[offset]
        paired = np.flatnonzero(eligible & (subjects == target) & (activities == activity))
        if paired.size:
            index = int(paired[0])
            how = "paired_subject"
        else:
            fallback = np.flatnonzero(eligible & (activities == activity))
            if fallback.size == 0:
                raise ValueError(f"no training-subject window for activity {activity}")
            index = int(fallback[0])
            how = "first_eligible_of_activity"
        subject = int(subjects[index])
        if subject in SEALED_PILOT_SUBJECT_IDS:
            raise ValueError("sealed pilot subject entered the training probe")
        chosen.append(
            ProbeWindowRef(
                row_index=index,
                subject_id=subject,
                activity_id=int(activities[index]),
                activity_name=activity_names[int(activities[index])],
                source_partition=str(partitions[index]),
                selection=how,
            )
        )
    return tuple(chosen)
