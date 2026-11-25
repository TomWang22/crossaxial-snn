"""Versioned 30 Hz MHEALTH preparation, leaving the legacy 50 Hz loader intact.

Resample each complete subject recording before the activity filters. Window
labels are counted on the original 50 Hz grid, retaining the original 70%
policy and exact physical window boundaries. No recognition split is implicit:
every caller must explicitly name the subjects it intends to load.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from crossaxial_snn.datasets.mhealth import (
    ACTIVITY_NAMES, EDGE_TRIM_SAMPLES, HOP_SAMPLES, MAJORITY_THRESHOLD,
    MIN_ACTIVITY_SAMPLES, SAMPLE_RATE_HZ, STANDARD_GRAVITY_MS2, WINDOW_SAMPLES,
    MHealthDataError, MHealthSensorSpec, resolve_mhealth_root,
)
from crossaxial_snn.datasets.mhealth_signal_processing import (
    FILTER_ORDER, HIGH_HZ, LOW_HZ, filter_full_signal,
)


@dataclass(frozen=True)
class MHealthPreprocessingSpec:
    """Only 30 Hz and an exact finite-data 50 Hz reference are supported."""

    target_rate_hz: int = 30

    def __post_init__(self) -> None:
        if type(self.target_rate_hz) is not int or self.target_rate_hz not in (30, 50):
            raise ValueError("MHEALTH protocol supports integer target rates 30 or 50 Hz")

    @property
    def window_samples(self) -> int:
        return WINDOW_SAMPLES * self.target_rate_hz // SAMPLE_RATE_HZ

    @property
    def hop_samples(self) -> int:
        return HOP_SAMPLES * self.target_rate_hz // SAMPLE_RATE_HZ

    @property
    def edge_trim_samples(self) -> int:
        return EDGE_TRIM_SAMPLES * self.target_rate_hz // SAMPLE_RATE_HZ

    def to_dict(self) -> dict:
        return {
            "protocol": "mhealth_preprocessing_v1",
            "source_sample_rate_hz": SAMPLE_RATE_HZ,
            "sample_rate_hz": self.target_rate_hz,
            "window_samples": self.window_samples, "window_duration_s": 10.0,
            "hop_samples": self.hop_samples, "hop_duration_s": 5.0,
            "edge_trim_samples_each_end": self.edge_trim_samples,
            "edge_trim_duration_s_each_end": 2.0,
            "source_window_samples": WINDOW_SAMPLES,
            "source_hop_samples": HOP_SAMPLES,
            "source_edge_trim_samples_each_end": EDGE_TRIM_SAMPLES,
            "resampling": ({"method": "resample_poly", "up": 3, "down": 5,
                            "axis": 0, "window": ["kaiser", 5.0], "padtype": "line"}
                           if self.target_rate_hz == 30 else {"method": "identity"}),
            "operation_order": ["validate_schema_labels_finite_xyz", "resample_full_recording_ms2",
                                "convert_to_float32_g", "optional_full_recording_activity_filters",
                                "slice_windows_on_original_physical_grid"],
            "filters": {"lowpass_hz": LOW_HZ, "bandpass_hz": [LOW_HZ, HIGH_HZ],
                        "butter_order_argument": FILTER_ORDER, "coefficients": "b/a",
                        "method": "filtfilt_axis0_default_padding"},
            "label_policy": {"grid": "original_50_hz", "interpolation": "none",
                             "source_min_activity_samples": MIN_ACTIVITY_SAMPLES,
                             "source_window_denominator": WINDOW_SAMPLES,
                             "majority_threshold": MAJORITY_THRESHOLD,
                             "included_in_denominator": list(range(13)),
                             "retained_activity_ids": list(ACTIVITY_NAMES)},
            "nonfinite_xyz_policy": "reject_entire_recording_before_resampling",
            "units": {"source": "m/s^2", "unfiltered_and_filtered": "g",
                      "standard_gravity_ms2": STANDARD_GRAVITY_MS2},
            "sensor": {"xyz_columns_0based": [14, 15, 16], "label_column_0based": 23},
        }


@dataclass(frozen=True)
class MHealthProtocolWindow:
    subject_id: int
    activity_id: int
    class_index: int
    source_start_index: int
    source_end_index: int
    processed_start_index: int
    processed_end_index: int
    sample_rate_hz: int
    label_fraction: float
    acceleration_g: np.ndarray
    bandpass_g: np.ndarray | None
    lowpass_g: np.ndarray | None

    @property
    def duration_s(self) -> float:
        return (self.processed_end_index - self.processed_start_index) / self.sample_rate_hz

    @property
    def start_time_s(self) -> float:
        return self.source_start_index / SAMPLE_RATE_HZ

    @property
    def end_time_s(self) -> float:
        return self.source_end_index / SAMPLE_RATE_HZ

    @property
    def source_window_key(self) -> list[int]:
        return [self.subject_id, self.source_start_index, self.source_end_index, self.activity_id]


@dataclass(frozen=True)
class MHealthProtocolSubjectReport:
    source_path: str
    source_sha256: str
    n_source_rows: int
    n_processed_rows: int
    candidate_windows: int
    rejected_label_policy: int
    retained_mixed: int


@dataclass(frozen=True)
class MHealthProtocolDataset:
    root: Path
    spec: MHealthPreprocessingSpec
    windows: tuple[MHealthProtocolWindow, ...]
    reports: dict[int, MHealthProtocolSubjectReport]
    filtered: bool
    label_to_index: dict[int, int]
    index_to_label: dict[int, int]


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def preprocess_recording(
    acceleration_ms2: np.ndarray, spec: MHealthPreprocessingSpec,
    *, filter_signals: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """No labels, fitting, windowwise filtering or spatial encoding occur here."""
    xyz = np.asarray(acceleration_ms2, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 2:
        raise ValueError("MHEALTH preprocessing requires at least two XYZ rows, shape (T, 3)")
    if not np.isfinite(xyz).all():
        raise ValueError("MHEALTH requires finite XYZ throughout the recording before resampling")
    if spec.target_rate_hz == 30:
        processed = resample_poly(xyz, up=3, down=5, axis=0,
                                  window=("kaiser", 5.0), padtype="line")
    else:
        processed = xyz
    acceleration_g = (processed / STANDARD_GRAVITY_MS2).astype(np.float32)
    if not np.isfinite(acceleration_g).all():
        raise ValueError("Resampling or conversion to g produced non-finite XYZ")
    bandpass = lowpass = None
    if filter_signals:
        if len(acceleration_g) <= 27:
            raise ValueError("MHEALTH filters require more than 27 processed samples")
        bandpass, lowpass = filter_full_signal(
            acceleration_g, LOW_HZ, HIGH_HZ, spec.target_rate_hz, FILTER_ORDER,
        )
        if not np.isfinite(bandpass).all() or not np.isfinite(lowpass).all():
            raise ValueError("MHEALTH filters produced non-finite XYZ")
    return acceleration_g, bandpass, lowpass


def load_mhealth_protocol(
    root: Path | str | None = None, *, subject_ids: tuple[int, ...],
    spec: MHealthPreprocessingSpec | None = None, filter_signals: bool = True,
) -> MHealthProtocolDataset:
    """Load explicit subjects using source-grid labels and resampled XYZ.

    End bounds must fit inside the original right trim, not just the rounded
    resampled array length. Source and processed indices are both explicit.
    """
    spec = MHealthPreprocessingSpec() if spec is None else spec
    if (not subject_ids or any(type(s) is not int or s not in range(1, 11) for s in subject_ids)
            or len(set(subject_ids)) != len(subject_ids)):
        raise ValueError("Explicit unique MHEALTH subject IDs 1..10 are required")
    dataset_root = resolve_mhealth_root(root)
    files = {}
    # Discovery is shared in policy with the legacy loader. Unselected files
    # are never opened; filtering/resampling cannot cross subject boundaries.
    for path in sorted(dataset_root.rglob("mHealth_subject*.log")):
        number = path.stem.removeprefix("mHealth_subject")
        if not number.isdecimal() or int(number) not in range(1, 11):
            raise ValueError(f"Invalid MHEALTH subject filename: {path}")
        subject = int(number)
        if subject in files:
            raise ValueError(f"Duplicate MHEALTH recording for subject {subject}")
        files[subject] = path
    if not set(subject_ids).issubset(files):
        raise MHealthDataError(f"Requested subjects {subject_ids}; available subjects {sorted(files)}")
    sensor = MHealthSensorSpec()
    label_to_index = {activity: activity - 1 for activity in ACTIVITY_NAMES}
    windows, reports = [], {}
    for subject in sorted(subject_ids):
        path = files[subject]
        source_digest = _sha256(path)
        rows = np.loadtxt(path, ndmin=2)
        if _sha256(path) != source_digest:
            raise ValueError(f"MHEALTH recording changed while being read: {path}")
        if rows.shape[1] != 24:
            raise ValueError(f"Expected 24 columns in {path}; got {rows.shape}")
        labels = rows[:, sensor.label_column]
        if (not np.isfinite(labels).all()
                or not np.all((labels == np.floor(labels)) & (labels >= 0) & (labels <= 12))):
            raise ValueError(f"Expected finite integer activity labels 0..12 in {path}")
        labels = labels.astype(np.int64)
        acceleration_g, bandpass, lowpass = preprocess_recording(
            rows[:, sensor.xyz_columns], spec, filter_signals=filter_signals,
        )
        candidates = rejected_label = retained_mixed = 0
        stop = len(rows) - EDGE_TRIM_SAMPLES - WINDOW_SAMPLES + 1
        for source_start in range(EDGE_TRIM_SAMPLES, stop, HOP_SAMPLES):
            source_end = source_start + WINDOW_SAMPLES
            candidates += 1
            counts = np.bincount(labels[source_start:source_end], minlength=13)
            activity = int(counts.argmax())
            if activity not in label_to_index or counts[activity] < MIN_ACTIVITY_SAMPLES:
                rejected_label += 1
                continue
            start_numerator = source_start * spec.target_rate_hz
            end_numerator = source_end * spec.target_rate_hz
            if start_numerator % SAMPLE_RATE_HZ or end_numerator % SAMPLE_RATE_HZ:
                raise ValueError("Original physical window bounds do not align with the target grid")
            start, end = start_numerator // SAMPLE_RATE_HZ, end_numerator // SAMPLE_RATE_HZ
            if end > len(acceleration_g) or end - start != spec.window_samples:
                raise ValueError("Invalid processed window bounds")
            fraction = float(counts[activity] / WINDOW_SAMPLES)
            retained_mixed += fraction < 1.0
            windows.append(MHealthProtocolWindow(
                subject_id=subject, activity_id=activity, class_index=activity - 1,
                source_start_index=source_start, source_end_index=source_end,
                processed_start_index=start, processed_end_index=end,
                sample_rate_hz=spec.target_rate_hz, label_fraction=fraction,
                acceleration_g=acceleration_g[start:end].copy(),
                bandpass_g=None if bandpass is None else bandpass[start:end].copy(),
                lowpass_g=None if lowpass is None else lowpass[start:end].copy(),
            ))
        reports[subject] = MHealthProtocolSubjectReport(
            source_path=str(path.resolve()), source_sha256=source_digest,
            n_source_rows=len(rows), n_processed_rows=len(acceleration_g),
            candidate_windows=candidates, rejected_label_policy=rejected_label,
            retained_mixed=int(retained_mixed),
        )
    return MHealthProtocolDataset(
        root=dataset_root, spec=spec, windows=tuple(windows), reports=reports,
        filtered=filter_signals, label_to_index=label_to_index,
        index_to_label={value: key for key, value in label_to_index.items()},
    )
