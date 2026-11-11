"""Load PAMAP2 Protocol IMU recordings for the cross-axial pipeline.

Locked defaults (2026-11-11 Abhishek realign; overridable via ``Pamap2SensorSpec``):

- **Hand / wrist** IMU, ±16 g accelerometer columns (indices **4, 5, 6**).
- Protocol sessions only (``subject101``–``subject109``).
- Mainline activities: Abhishek ``activity_keep`` (8 classes); see
  ``ABHISHEK_ACTIVITY_IDS``. Legacy fixed-12 remains as ``PROTOCOL_ACTIVITY_IDS``.

Units (from PAMAP2 ``readme.pdf`` / UCI description)
----------------------------------------------------
Raw 3D acceleration columns are labeled **ms^-2** (m/s²), with hardware
scale ±16 g (preferred) or ±6 g. This loader converts to **g** with

    a_g = a_ms2 / STANDARD_GRAVITY_MS2   # 9.80665

**before** any call to the trajectory encoder (``G_MAX=2.5`` stays fixed).

Column map (0-based), matching the included documentation:

- timestamp ``0``, activityID ``1``, heart rate ``2``
- IMU hand ``3–19``, chest ``20–36``, ankle ``37–53``
- Within each IMU: temp, acc16 xyz, acc6 xyz, gyro xyz, mag xyz, orientation(4)
- Hand ±16 g XYZ → columns ``4, 5, 6`` (Abhishek extractor / mainline)
- Chest ±16 g XYZ → columns ``21, 22, 23`` (legacy arms; pass ``location="chest"``)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from crossaxial_snn.encoder import G_MAX
from crossaxial_snn.windowing import (
    WindowBuildReport,
    WindowSlice,
    build_activity_windows,
    clip_fraction,
)

# PAMAP2 .dat: 54 space-separated columns (0-based).
COL_TIMESTAMP = 0
COL_ACTIVITY = 1
# IMU blocks: hand 3–19, chest 20–36, ankle 37–53.
# Within each IMU: temp, acc16 xyz, acc6 xyz, gyro xyz, mag xyz, orientation(4).
IMU_BLOCKS: Mapping[str, int] = {
    "hand": 3,
    "chest": 20,
    "ankle": 37,
}
ACC_STREAM_OFFSETS: Mapping[str, int] = {
    "acc16": 1,  # after temperature
    "acc6": 4,
}

# Legacy fixed-12 protocol (archive / stress tests). Prefer ABHISHEK_ACTIVITY_IDS.
PROTOCOL_ACTIVITY_IDS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24)
PROTOCOL_ACTIVITY_NAMES: dict[int, str] = {
    1: "lying",
    2: "sitting",
    3: "standing",
    4: "walking",
    5: "running",
    6: "cycling",
    7: "Nordic_walking",
    12: "ascending_stairs",
    13: "descending_stairs",
    16: "vacuum_cleaning",
    17: "ironing",
    24: "rope_jumping",
}
# Abhishek pamap_extraction.py activity_keep — mainline K=8.
ABHISHEK_ACTIVITY_IDS: tuple[int, ...] = (1, 2, 3, 4, 12, 13, 16, 17)
ABHISHEK_ACTIVITY_NAMES: dict[int, str] = {
    aid: PROTOCOL_ACTIVITY_NAMES[aid] for aid in ABHISHEK_ACTIVITY_IDS
}
LEGACY_PROTOCOL_12_IDS: tuple[int, ...] = PROTOCOL_ACTIVITY_IDS

NOMINAL_SAMPLE_RATE_HZ: float = 100.0
N_COLUMNS: int = 54
# Standard gravity (exact CODATA / SI value used for PAMAP2 ms^-2 → g).
STANDARD_GRAVITY_MS2: float = 9.80665
RAW_ACCEL_UNITS: str = "m/s^2"
ENCODER_ACCEL_UNITS: str = "g"


class Pamap2LoadError(ValueError):
    """PAMAP2 root or subject file is missing or malformed."""


@dataclass(frozen=True)
class Pamap2SensorSpec:
    """Which IMU location and accelerometer stream to read.

    ``units`` is the post-conversion unit fed to the encoder (always ``g``
    after ``ms2_to_g``). Raw file columns remain ``RAW_ACCEL_UNITS``.
    """

    location: str = "hand"  # Abhishek realign default (wrist); use "chest" for legacy
    stream: str = "acc16"  # "acc16" or "acc6"
    units: str = ENCODER_ACCEL_UNITS

    def xyz_columns(self) -> tuple[int, int, int]:
        if self.location not in IMU_BLOCKS:
            raise Pamap2LoadError(
                f"unknown IMU location {self.location!r}; "
                f"expected one of {sorted(IMU_BLOCKS)}"
            )
        if self.stream not in ACC_STREAM_OFFSETS:
            raise Pamap2LoadError(
                f"unknown accel stream {self.stream!r}; "
                f"expected one of {sorted(ACC_STREAM_OFFSETS)}"
            )
        base = IMU_BLOCKS[self.location] + ACC_STREAM_OFFSETS[self.stream]
        return base, base + 1, base + 2


@dataclass(frozen=True)
class Pamap2SubjectRecording:
    subject_id: int
    path: str
    timestamps_s: np.ndarray
    activity_ids: np.ndarray
    acceleration_g: np.ndarray
    sensor: Pamap2SensorSpec
    raw_accel_units: str = RAW_ACCEL_UNITS
    standard_gravity_ms2: float = STANDARD_GRAVITY_MS2


@dataclass(frozen=True)
class Pamap2Window:
    subject_id: int
    activity_id: int
    class_index: int
    activity_name: str
    slice: WindowSlice
    timestamps_s: np.ndarray
    acceleration_g: np.ndarray
    sensor: Pamap2SensorSpec
    raw_clip_fraction: float
    raw_accel_units: str = RAW_ACCEL_UNITS
    standard_gravity_ms2: float = STANDARD_GRAVITY_MS2


@dataclass(frozen=True)
class Pamap2ProtocolDataset:
    root: str
    sensor: Pamap2SensorSpec
    recordings: tuple[Pamap2SubjectRecording, ...]
    windows: tuple[Pamap2Window, ...]
    label_to_index: dict[int, int]
    index_to_label: dict[int, int]
    window_report_by_subject: dict[int, WindowBuildReport]
    window_s: float
    hop_s: float
    g_max_encoder: float
    aggregate_raw_clip_fraction: float
    raw_accel_units: str = RAW_ACCEL_UNITS
    standard_gravity_ms2: float = STANDARD_GRAVITY_MS2


def ms2_to_g(
    acceleration_ms2: np.ndarray,
    *,
    g0: float = STANDARD_GRAVITY_MS2,
) -> np.ndarray:
    """Convert PAMAP2 raw acceleration (m/s²) to units of g for the encoder."""
    if g0 <= 0:
        raise ValueError(f"g0 must be positive; got {g0}")
    arr = np.asarray(acceleration_ms2, dtype=np.float64)
    return arr / float(g0)


def default_label_map(
    activity_ids: tuple[int, ...] = PROTOCOL_ACTIVITY_IDS,
) -> tuple[dict[int, int], dict[int, int]]:
    label_to_index = {int(a): i for i, a in enumerate(activity_ids)}
    index_to_label = {i: int(a) for i, a in enumerate(activity_ids)}
    return label_to_index, index_to_label


def resolve_pamap2_root(root: Path | str) -> Path:
    """Accept either ``.../PAMAP2_Dataset`` or its parent containing that folder."""
    path = Path(root).expanduser().resolve()
    if (path / "Protocol").is_dir():
        return path
    nested = path / "PAMAP2_Dataset"
    if (nested / "Protocol").is_dir():
        return nested
    raise Pamap2LoadError(
        f"PAMAP2 Protocol directory not found under {path}. "
        "Expected data/raw/pamap2/PAMAP2_Dataset/Protocol/*.dat. "
        "Run: python scripts/setup_pamap2.py"
    )


def list_protocol_subject_files(root: Path | str) -> list[Path]:
    protocol = resolve_pamap2_root(root) / "Protocol"
    files = sorted(protocol.glob("subject*.dat"))
    if not files:
        raise Pamap2LoadError(f"No subject*.dat files in {protocol}")
    return files


def _parse_subject_id(path: Path) -> int:
    # subject101.dat -> 101
    stem = path.stem
    digits = "".join(ch for ch in stem if ch.isdigit())
    if not digits:
        raise Pamap2LoadError(f"cannot parse subject id from {path.name}")
    return int(digits)


def load_subject_dat(
    path: Path | str,
    sensor: Pamap2SensorSpec | None = None,
) -> Pamap2SubjectRecording:
    """Load one Protocol ``.dat`` file; convert chest/hand/ankle accel to g."""
    sensor = sensor or Pamap2SensorSpec()
    path = Path(path)
    if not path.is_file():
        raise Pamap2LoadError(f"Missing PAMAP2 subject file: {path}")
    cols = sensor.xyz_columns()
    usecols = (COL_TIMESTAMP, COL_ACTIVITY, cols[0], cols[1], cols[2])
    # PAMAP2 uses NaN tokens; load only the columns we need.
    data = np.genfromtxt(path, dtype=np.float64, usecols=usecols)
    if data.ndim != 2 or data.shape[1] != 5:
        raise Pamap2LoadError(
            f"{path} has shape {getattr(data, 'shape', None)}; expected (*, 5) after usecols"
        )
    timestamps = data[:, 0]
    activity = data[:, 1].astype(np.int64)
    accel_ms2 = data[:, 2:5].astype(np.float64, copy=True)
    accel_g = ms2_to_g(accel_ms2)
    return Pamap2SubjectRecording(
        subject_id=_parse_subject_id(path),
        path=str(path.resolve()),
        timestamps_s=timestamps,
        activity_ids=activity,
        acceleration_g=accel_g,
        sensor=sensor,
        raw_accel_units=RAW_ACCEL_UNITS,
        standard_gravity_ms2=STANDARD_GRAVITY_MS2,
    )


def load_pamap2_protocol(
    root: Path | str,
    *,
    sensor: Pamap2SensorSpec | None = None,
    window_s: float = 10.0,
    hop_s: float = 5.0,
    activity_ids: tuple[int, ...] = PROTOCOL_ACTIVITY_IDS,
    subject_ids: tuple[int, ...] | None = None,
    require_n_samples: int | None = None,
    max_adjacent_gap_s: float | None = None,
    nominal_span_tol_s: float | None = None,
    duration_tolerance_s: float = 0.05,
) -> Pamap2ProtocolDataset:
    """Load Protocol subjects and build 10 s / 5 s activity windows (accel in g).

    Window grid starts use float-safe ``t_min + k * hop`` (see ``windowing``).
    Pass ``require_n_samples=1001`` (with matching span/gap checks) for the
    PAMAP2 v2 float-safe eligibility protocol; omit for exploratory cuts that
    still accept other lengths after the float-safe grid fix.
    """
    sensor = sensor or Pamap2SensorSpec()
    dataset_root = resolve_pamap2_root(root)
    label_to_index, index_to_label = default_label_map(activity_ids)
    recordings: list[Pamap2SubjectRecording] = []
    windows: list[Pamap2Window] = []
    reports: dict[int, WindowBuildReport] = {}
    clip_values: list[float] = []

    for path in list_protocol_subject_files(dataset_root):
        sid = _parse_subject_id(path)
        if subject_ids is not None and sid not in subject_ids:
            continue
        recording = load_subject_dat(path, sensor=sensor)
        recordings.append(recording)
        report = build_activity_windows(
            recording.timestamps_s,
            recording.activity_ids,
            recording.acceleration_g,
            window_s=window_s,
            hop_s=hop_s,
            allowed_activity_ids=activity_ids,
            exclude_activity_ids=(0,),
            duration_tolerance_s=duration_tolerance_s,
            require_n_samples=require_n_samples,
            max_adjacent_gap_s=max_adjacent_gap_s,
            nominal_span_tol_s=nominal_span_tol_s,
        )
        reports[recording.subject_id] = report
        for sl in report.kept:
            accel = recording.acceleration_g[sl.start_index : sl.end_index]
            stamps = recording.timestamps_s[sl.start_index : sl.end_index]
            frac = clip_fraction(accel, G_MAX)
            clip_values.append(frac)
            windows.append(
                Pamap2Window(
                    subject_id=recording.subject_id,
                    activity_id=sl.activity_id,
                    class_index=label_to_index[sl.activity_id],
                    activity_name=PROTOCOL_ACTIVITY_NAMES.get(
                        sl.activity_id, f"activity_{sl.activity_id}"
                    ),
                    slice=sl,
                    timestamps_s=np.array(stamps, dtype=np.float64, copy=True),
                    acceleration_g=np.array(accel, dtype=np.float64, copy=True),
                    sensor=sensor,
                    raw_clip_fraction=frac,
                    raw_accel_units=RAW_ACCEL_UNITS,
                    standard_gravity_ms2=STANDARD_GRAVITY_MS2,
                )
            )

    aggregate = float(np.mean(clip_values)) if clip_values else 0.0
    return Pamap2ProtocolDataset(
        root=str(dataset_root),
        sensor=sensor,
        recordings=tuple(recordings),
        windows=tuple(windows),
        label_to_index=label_to_index,
        index_to_label=index_to_label,
        window_report_by_subject=reports,
        window_s=window_s,
        hop_s=hop_s,
        g_max_encoder=G_MAX,
        aggregate_raw_clip_fraction=aggregate,
        raw_accel_units=RAW_ACCEL_UNITS,
        standard_gravity_ms2=STANDARD_GRAVITY_MS2,
    )
