"""One subject-disjoint UCI HAR pilot. Specified, not executed.

The split holds out subject 30 as the test subject and subject 1 as the
validation subject. Every window of a subject gets the same role, including
windows that the donors placed in different directories. Nothing here fits
a model, chooses a gain, or scores activities.

The first measurement, when the archive has been extracted locally, is
encoder event counts and a frozen forward pass. Default initialization is
the silent condition already measured on synthetic strokes. Input scale 4
stays the labeled diagnostic from that study. It is not an approved gain.
Any later calibration may look at training subjects only.

:data:`BACKWARD_PROBE` is the memory check to run before any epoch. It is
one training-subject window, batch size 1, ``T=128``, one backward, and no
optimizer step. :data:`PILOT_RUN_STATUS` stays ``not_run`` until that work
is done and reported separately.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from crossaxial_snn.encoder import IMAGE_SIZE, encode_window
from crossaxial_snn.uci_har import N_AXES, SAMPLE_RATE_HZ, WINDOW_SAMPLES

PILOT_TEST_SUBJECT_ID: int = 30
PILOT_VALIDATION_SUBJECT_ID: int = 1
PILOT_RUN_STATUS: str = "not_run"
PILOT_DIAGNOSTIC_INPUT_SCALE: float = 4.0

DEFAULT_INIT_SILENCE_NOTE: str = (
    "On the synthetic encoder-pipeline windows, seeded Kaiming weights, "
    "bias off, and threshold 1 produced zero forward spikes. The largest "
    "positive convolution current was 0.390. A finite surrogate gradient "
    "in that condition only shows that the backward graph is connected. "
    "The spike-count features stayed zero."
)

DIAGNOSTIC_SCALE_STATUS: str = (
    "Input scale 4 multiplies occupancy frames before the existing "
    "convolution. It is the diagnostic probe from the synthetic silence "
    "study, not an approved final hyperparameter. Any spike calibration "
    "must use training subjects only and must not be fit on the test subject."
)


@dataclass(frozen=True)
class PilotSplit:
    """Role per window: ``train``, ``validation``, or ``test``."""

    role: np.ndarray
    test_subject_id: int
    validation_subject_id: int


@dataclass(frozen=True)
class EncoderEventCounts:
    """Sparse ``encode_window`` counts. These are not occupancy-pixel counts."""

    total: np.ndarray
    per_plane: np.ndarray
    per_second: np.ndarray


@dataclass(frozen=True)
class BackwardProbe:
    """Unexecuted batch-size-one backward check at the released window length."""

    batch_size: int
    time_steps: int
    n_windows: int
    optimizer_steps: int
    subject_role: str
    executed: bool
    counted_tensor_bytes: int
    note: str


def assign_pilot_split(
    subject_id: np.ndarray,
    *,
    test_subject_id: int = PILOT_TEST_SUBJECT_ID,
    validation_subject_id: int = PILOT_VALIDATION_SUBJECT_ID,
) -> PilotSplit:
    """Assign one pilot split from subject ids alone.

    Donor directory membership is intentionally not an argument.
    """
    subjects = np.asarray(subject_id)
    if subjects.ndim != 1:
        raise ValueError("subject ids must be one value per window")
    if test_subject_id == validation_subject_id:
        raise ValueError("test and validation subject ids must be different subjects")
    if not np.any(subjects == test_subject_id) or not np.any(subjects == validation_subject_id):
        raise ValueError("pilot split subject is missing from the loaded windows")
    role = np.full(subjects.shape[0], "train", dtype="U10")
    role[subjects == validation_subject_id] = "validation"
    role[subjects == test_subject_id] = "test"
    return PilotSplit(
        role=role,
        test_subject_id=int(test_subject_id),
        validation_subject_id=int(validation_subject_id),
    )


def encoder_event_counts(acceleration_g: np.ndarray) -> EncoderEventCounts:
    """Count frozen-encoder events for each released window.

    ``acceleration_g`` is ``(N, 128, 3)`` in g. The 224 mapping is unchanged.
    This function does not build dense frames and does not run the SNN.
    """
    acceleration = np.asarray(acceleration_g, dtype=np.float64)
    if acceleration.ndim != 3 or acceleration.shape[1:] != (WINDOW_SAMPLES, N_AXES):
        raise ValueError(
            f"expected acceleration shaped (N, {WINDOW_SAMPLES}, {N_AXES})"
        )
    n_windows = acceleration.shape[0]
    total = np.empty(n_windows, dtype=np.int64)
    per_plane = np.empty((n_windows, 3), dtype=np.int64)
    for index in range(n_windows):
        events = encode_window(acceleration[index])
        total[index] = int(events.shape[0])
        for plane in range(3):
            if events.shape[0] == 0:
                per_plane[index, plane] = 0
            else:
                per_plane[index, plane] = int(np.count_nonzero(events["plane"] == plane))
    seconds = WINDOW_SAMPLES / SAMPLE_RATE_HZ
    return EncoderEventCounts(
        total=total,
        per_plane=per_plane,
        per_second=total / seconds,
    )


def counted_forward_tensor_bytes(
    *,
    batch_size: int = 1,
    time_steps: int = WINDOW_SAMPLES,
    channels: int = 8,
    kernel: int = 5,
    stride: int = 4,
    padding: int = 2,
) -> int:
    """Float32 occupancy plus spike and membrane traces.

    Same quantities as ``encoder_pipeline.partial_forward_tensor_bytes``.
    Autograd saved tensors are not included. Peak training memory at
    ``T=128`` has not been measured.
    """
    height_out = (IMAGE_SIZE + 2 * padding - kernel) // stride + 1
    width_out = height_out
    occupancy = 3 * batch_size * time_steps * IMAGE_SIZE * IMAGE_SIZE * 4
    traces = 2 * 3 * batch_size * time_steps * channels * height_out * width_out * 4
    return int(occupancy + traces)


_COUNTED_BYTES_BATCH_ONE = counted_forward_tensor_bytes(batch_size=1, time_steps=128)

BACKWARD_PROBE = BackwardProbe(
    batch_size=1,
    time_steps=128,
    n_windows=1,
    optimizer_steps=0,
    subject_role="train",
    executed=False,
    counted_tensor_bytes=_COUNTED_BYTES_BATCH_ONE,
    note=(
        "Run one train-mode forward and one backward on a single window whose "
        "pilot role is train. Batch size is 1 and T is 128. Take no optimizer "
        "step and do not include the test subject. Counted forward tensors "
        f"are {_COUNTED_BYTES_BATCH_ONE} bytes (147 MiB). One convolution "
        "output volume the size of the spike maps would add 38535168 bytes. "
        "That addend is an illustration, not a measured peak. Record resident "
        "memory for this single backward before any epoch."
    ),
)
