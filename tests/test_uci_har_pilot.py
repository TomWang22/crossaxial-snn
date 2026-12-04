"""The one-split UCI HAR pilot is specified here and is not executed."""

from __future__ import annotations

import numpy as np
import pytest

from crossaxial_snn.encoder import encode_window
from crossaxial_snn.encoder_pipeline import partial_forward_tensor_bytes
from crossaxial_snn.spike_activity import DIAGNOSTIC_INPUT_SCALE
from crossaxial_snn.uci_har_pilot import (
    BACKWARD_PROBE,
    DEFAULT_INIT_SILENCE_NOTE,
    DIAGNOSTIC_SCALE_STATUS,
    PILOT_DIAGNOSTIC_INPUT_SCALE,
    PILOT_RUN_STATUS,
    PILOT_TEST_SUBJECT_ID,
    PILOT_VALIDATION_SUBJECT_ID,
    assign_pilot_split,
    counted_forward_tensor_bytes,
    encoder_event_counts,
)


def test_one_split_ignores_donor_directory() -> None:
    subjects = np.array([30, 2, 30, 1], dtype=np.int64)
    split = assign_pilot_split(subjects)
    assert split.test_subject_id == PILOT_TEST_SUBJECT_ID == 30
    assert split.validation_subject_id == PILOT_VALIDATION_SUBJECT_ID == 1
    assert split.role.tolist() == ["test", "train", "test", "validation"]
    assert PILOT_RUN_STATUS == "not_run"


def test_split_rejects_missing_or_repeated_held_out_subject() -> None:
    subjects = np.array([2, 3], dtype=np.int64)
    with pytest.raises(ValueError, match="subject"):
        assign_pilot_split(subjects)
    subjects = np.array([30, 1], dtype=np.int64)
    with pytest.raises(ValueError, match="subject"):
        assign_pilot_split(subjects, test_subject_id=30, validation_subject_id=30)


def test_event_counts_follow_the_frozen_encoder() -> None:
    acceleration = np.zeros((2, 128, 3), dtype=np.float64)
    acceleration[1, :, 0] = np.linspace(-0.4, 0.4, 128)
    counts = encoder_event_counts(acceleration)
    assert counts.total.shape == (2,)
    assert counts.per_plane.shape == (2, 3)
    for index in range(2):
        events = encode_window(acceleration[index])
        assert counts.total[index] == len(events)
        for plane in range(3):
            assert counts.per_plane[index, plane] == np.count_nonzero(events["plane"] == plane)
    assert counts.total[0] == 3
    assert counts.per_plane[0].tolist() == [1, 1, 1]
    assert counts.per_second[0] == 3 / (128 / 50)


def test_t128_batch_one_count_matches_forward_tensor_formula() -> None:
    assert counted_forward_tensor_bytes(batch_size=1, time_steps=128) == 154_140_672
    assert counted_forward_tensor_bytes(batch_size=2, time_steps=128) == 308_281_344
    assert counted_forward_tensor_bytes(batch_size=1, time_steps=128) == partial_forward_tensor_bytes(
        batch_size=1,
        time_steps=128,
    )


def test_backward_probe_is_one_training_window_and_does_not_select_scale() -> None:
    assert BACKWARD_PROBE.batch_size == 1
    assert BACKWARD_PROBE.time_steps == 128
    assert BACKWARD_PROBE.n_windows == 1
    assert BACKWARD_PROBE.optimizer_steps == 0
    assert BACKWARD_PROBE.subject_role == "train"
    assert BACKWARD_PROBE.executed is False
    assert PILOT_DIAGNOSTIC_INPUT_SCALE == DIAGNOSTIC_INPUT_SCALE == 4.0
    assert "not an approved" in DIAGNOSTIC_SCALE_STATUS
    assert "zero" in DEFAULT_INIT_SILENCE_NOTE
    assert "training subjects" in DIAGNOSTIC_SCALE_STATUS
