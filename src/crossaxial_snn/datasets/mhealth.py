"""Raw right-forearm MHEALTH windows following the advisor's label policy.

Original .log columns 14/15/16 are acceleration XYZ in m/s², and column 23
is the activity ID (zero-based, without an inserted timestamp). At 50 Hz,
windows contain 500 samples and advance by 250 samples. Trim 100 samples
from each recording end to match the advisor's extraction grid. Keep a
window when an activity in 1..11 occupies at least 350 of its 500 samples.

Return raw acceleration converted to g, with gravity retained. With
filter_signals=True also return band-pass and low-pass windows. No
radial-log transform, gain, or clipping is applied here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from crossaxial_snn.datasets.mhealth_signal_processing import filter_mhealth_recording
from crossaxial_snn.paths import (
    DatasetTrack,
    ensure_track_subdir,
    track_config_root,
    track_docs_root,
    track_output_root,
    track_raw_data_root,
)

SAMPLE_RATE_HZ = 50
WINDOW_SAMPLES = 500
HOP_SAMPLES = 250
EDGE_TRIM_SAMPLES = 100
MAJORITY_THRESHOLD = 0.7
MIN_ACTIVITY_SAMPLES = 350
STANDARD_GRAVITY_MS2 = 9.80665
ACTIVITY_NAMES = {
    1: "Standing",
    2: "Sitting",
    3: "Lying",
    4: "Walking",
    5: "Climbing stairs",
    6: "Waist bends forward",
    7: "Frontal elevation of arms",
    8: "Crouching",
    9: "Cycling",
    10: "Jogging",
    11: "Running",
}


class MHealthDataError(FileNotFoundError):
    """Raised when MHEALTH raw data are missing or incomplete."""


@dataclass(frozen=True)
class MHealthSensorSpec:
    """Raw-file sensor schema verified against MHEALTHDATASET/README.txt."""

    location: str = "right_lower_arm"
    stream: str = "acc"
    units: str = "m/s^2"
    xyz_columns: tuple[int, int, int] = (14, 15, 16)
    label_column: int = 23


@dataclass(frozen=True)
class MHealthWindow:
    """One half-open slice into the original subject recording.

    acceleration_g is float32 (500, 3). Activity IDs remain 1..11 while
    class_index is fixed at activity_id - 1. Bounds include the trim offset.
    """

    subject_id: int
    activity_id: int
    class_index: int
    start_index: int
    end_index: int
    label_fraction: float
    acceleration_g: np.ndarray
    bandpass_g: np.ndarray | None = None
    lowpass_g: np.ndarray | None = None


@dataclass(frozen=True)
class MHealthSubjectReport:
    source_path: str
    n_rows: int
    candidate_windows: int
    rejected_nonfinite: int
    rejected_label_policy: int
    retained_mixed: int


@dataclass(frozen=True)
class MHealthDataset:
    root: Path
    windows: tuple[MHealthWindow, ...]
    label_to_index: dict[int, int]
    index_to_label: dict[int, int]
    reports: dict[int, MHealthSubjectReport]
    filtered: bool = False


@dataclass(frozen=True)
class MHealthTrackLayout:
    """Filesystem locations reserved for the MHEALTH track."""

    raw_root: Path
    config_root: Path
    docs_root: Path
    output_root: Path
    verification_root: Path
    experiments_root: Path


def mhealth_track_layout() -> MHealthTrackLayout:
    track = DatasetTrack.MHEALTH
    return MHealthTrackLayout(
        raw_root=track_raw_data_root(track),
        config_root=track_config_root(track),
        docs_root=track_docs_root(track),
        output_root=track_output_root(track),
        verification_root=ensure_track_subdir(track, "verification"),
        experiments_root=ensure_track_subdir(track, "experiments"),
    )


def resolve_mhealth_root(root: Path | str | None = None) -> Path:
    """Return the MHEALTH raw-data root or raise a setup error."""
    if root is None:
        path = track_raw_data_root(DatasetTrack.MHEALTH)
    else:
        path = Path(root).expanduser().resolve()
    if not path.is_dir():
        raise MHealthDataError(
            f"MHEALTH root not found: {path}. "
            "Place the dataset under data/raw/mhealth/ (see README there). "
        )
    if not any(path.rglob("mHealth_subject*.log")):
        raise MHealthDataError(
            f"MHEALTH root {path} has no mHealth_subject*.log recordings. "
            "A README.txt alone is not a recording."
        )
    return path


def load_mhealth(
    root: Path | str | None = None,
    *,
    subject_ids: tuple[int, ...] | None = None,
    filter_signals: bool = False,
) -> MHealthDataset:
    """Load available subjects, or require the explicitly requested subjects.

    Windows never cross files or stitch disconnected activity segments.
    Reject windows with any NaN/Inf in selected XYZ. Invalid labels or file
    schemas raise ValueError; labels are never interpolated. Each activity
    fraction uses all 500 rows, including labels 0 and 12 in the denominator.
    Filtering processes each entire participant separately, then uses the
    same trim and window indices as raw loading. It requires finite XYZ
    throughout that participant's recording.
    """
    dataset_root = resolve_mhealth_root(root)
    files: dict[int, Path] = {}
    for path in sorted(dataset_root.rglob("mHealth_subject*.log")):
        subject_text = path.stem.removeprefix("mHealth_subject")
        if not subject_text.isdecimal() or int(subject_text) not in range(1, 11):
            raise ValueError(f"Invalid MHEALTH subject filename: {path}")
        subject_id = int(subject_text)
        if subject_id in files:
            raise ValueError(f"Duplicate recording for subject {subject_id}: {path}")
        files[subject_id] = path

    selected_subjects = sorted(files if subject_ids is None else set(subject_ids))
    if not selected_subjects or not set(selected_subjects).issubset(files):
        raise MHealthDataError(
            f"Requested subjects {selected_subjects}; available subjects {sorted(files)}"
        )

    sensor = MHealthSensorSpec()
    label_to_index = {label: index for index, label in enumerate(ACTIVITY_NAMES)}
    windows: list[MHealthWindow] = []
    reports: dict[int, MHealthSubjectReport] = {}
    for subject_id in selected_subjects:
        path = files[subject_id]
        rows = np.loadtxt(path, ndmin=2)
        if rows.shape[1] != 24:
            raise ValueError(f"Expected 24 columns in {path}; got {rows.shape}")
        labels = rows[:, sensor.label_column]
        if not np.isfinite(labels).all():
            raise ValueError(f"Non-finite activity label in {path}")
        if not np.all((labels == np.floor(labels)) & (labels >= 0) & (labels <= 12)):
            raise ValueError(f"Expected integer activity IDs 0..12 in {path}")
        labels = labels.astype(np.int64)
        accel_g = (rows[:, sensor.xyz_columns] / STANDARD_GRAVITY_MS2).astype(np.float32)
        bandpass = lowpass = None
        if filter_signals:
            bandpass, lowpass = filter_mhealth_recording(accel_g)
        candidates = rejected_nonfinite = rejected_label = retained_mixed = 0
        stop_limit = len(rows) - EDGE_TRIM_SAMPLES - WINDOW_SAMPLES + 1
        for start in range(EDGE_TRIM_SAMPLES, stop_limit, HOP_SAMPLES):
            end = start + WINDOW_SAMPLES
            candidates += 1
            accel = accel_g[start:end]
            if not np.isfinite(accel).all():
                rejected_nonfinite += 1
                continue
            counts = np.bincount(labels[start:end], minlength=13)
            activity = int(counts.argmax())
            if activity not in label_to_index or counts[activity] < MIN_ACTIVITY_SAMPLES:
                rejected_label += 1
                continue
            fraction = float(counts[activity] / WINDOW_SAMPLES)
            retained_mixed += counts[activity] < WINDOW_SAMPLES
            windows.append(
                MHealthWindow(
                    subject_id=subject_id,
                    activity_id=activity,
                    class_index=label_to_index[activity],
                    start_index=start,
                    end_index=end,
                    label_fraction=fraction,
                    acceleration_g=accel.copy(),
                    bandpass_g=None if bandpass is None else bandpass[start:end].copy(),
                    lowpass_g=None if lowpass is None else lowpass[start:end].copy(),
                )
            )
        reports[subject_id] = MHealthSubjectReport(
            source_path=str(path.resolve()),
            n_rows=len(rows),
            candidate_windows=candidates,
            rejected_nonfinite=rejected_nonfinite,
            rejected_label_policy=rejected_label,
            retained_mixed=int(retained_mixed),
        )
    return MHealthDataset(
        root=dataset_root,
        windows=tuple(windows),
        label_to_index=label_to_index,
        index_to_label={index: label for label, index in label_to_index.items()},
        reports=reports,
        filtered=filter_signals,
    )
