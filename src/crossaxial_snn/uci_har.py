"""Load released UCI HAR dataset-240 total-acceleration windows.

The official names file states that ``total_acc_x/y/z`` are the smartphone
accelerometer in standard gravity units g. This module reads those windows,
the integer activity labels, and the subject ids from the donor ``train``
and ``test`` directories. It does not read ``body_acc``, gyroscope files,
or the 561-column ``X_train.txt`` / ``X_test.txt`` feature matrices.

The donor directories are stored as ``source_partition``. They are the
archive's 70/30 volunteer split. They are not this project's evaluation
folds.

Archive, checked without saving the zip into this repository:

- Dataset page: https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
- Names file: https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.names
- Zip listed on that page: ``UCI HAR Dataset.zip`` (58.2 MB)
- Historical zip URL, first bytes ``PK\\x03\\x04``:
  https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip
- Current download URL, same zip header:
  https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip

The names file asks publications to cite Anguita et al., ESANN 2013, and
says any commercial use is prohibited. The UCI dataset page also displays
CC BY 4.0. Those notices are both recorded in :data:`LICENSE_NOTICE`.
Which one controls redistribution is unresolved.

The names file repeats ``total_acc_x_train.txt`` when it describes the Y
axis. The files read here are ``total_acc_y_*.txt`` and ``total_acc_z_*.txt``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

WINDOW_SAMPLES: int = 128
N_AXES: int = 3
SAMPLE_RATE_HZ: int = 50
SUBJECT_ID_MIN: int = 1
SUBJECT_ID_MAX: int = 30
SIGNAL_NAME: str = "total_acc"
UNITS: str = "g"

DATASET_PAGE_URL: str = (
    "https://archive.ics.uci.edu/dataset/240/"
    "human+activity+recognition+using+smartphones"
)
NAMES_FILE_URL: str = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/"
    "UCI%20HAR%20Dataset.names"
)
ARCHIVE_ZIP_URL: str = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/"
    "UCI%20HAR%20Dataset.zip"
)
DOI: str = "https://doi.org/10.24432/C54S4K"

LICENSE_NOTICE: str = (
    "UCI HAR Dataset.names says the total acceleration signals are in g, "
    "that publications must cite Anguita, Ghio, Oneto, Parra, and "
    "Reyes-Ortiz, ESANN 2013. The names file says: Any commercial use is "
    "prohibited. The UCI dataset page also "
    "displays a Creative Commons Attribution 4.0 International (CC BY 4.0) "
    "license. Both notices are on the record. This loader does not decide "
    "which notice controls."
)

ACTIVITY_NAMES: dict[int, str] = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING",
}

_PARTITIONS: tuple[tuple[str, str], ...] = (("train", "train"), ("test", "test"))


class UciHarReadError(ValueError):
    """The directory is not a readable UCI HAR total-acceleration release."""


@dataclass(frozen=True)
class UciHarWindows:
    """Released 128-sample total-acceleration windows, in file order.

    ``acceleration_g`` is ``(N, 128, 3)`` with columns X, Y, Z in g.
    ``source_partition`` is ``train`` or ``test`` for the donor directory
    that held the row. Train rows come first, then test rows.
    """

    acceleration_g: np.ndarray
    activity_id: np.ndarray
    subject_id: np.ndarray
    source_partition: np.ndarray
    activity_names: dict[int, str]


def load_uci_har(root: Path | str) -> UciHarWindows:
    """Read total-acceleration windows from an extracted dataset-240 tree."""
    root_path = Path(root)
    activity_names = _read_activity_names(root_path / "activity_labels.txt")
    accelerations: list[np.ndarray] = []
    activities: list[np.ndarray] = []
    subjects: list[np.ndarray] = []
    partitions: list[np.ndarray] = []
    for directory, suffix in _PARTITIONS:
        acceleration, activity, subject = _read_partition(root_path / directory, suffix)
        accelerations.append(acceleration)
        activities.append(activity)
        subjects.append(subject)
        partitions.append(np.full(activity.shape[0], directory, dtype="U5"))
    return UciHarWindows(
        acceleration_g=np.concatenate(accelerations, axis=0),
        activity_id=np.concatenate(activities, axis=0),
        subject_id=np.concatenate(subjects, axis=0),
        source_partition=np.concatenate(partitions, axis=0),
        activity_names=activity_names,
    )


def _read_partition(directory: Path, suffix: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    signals = directory / "Inertial Signals"
    axes = [
        _read_matrix(signals / f"total_acc_{axis}_{suffix}.txt", WINDOW_SAMPLES)
        for axis in ("x", "y", "z")
    ]
    activity = _read_ids(directory / f"y_{suffix}.txt", "label")
    subject = _read_ids(directory / f"subject_{suffix}.txt", "subject")
    _require_alignment(
        {
            f"total_acc_x_{suffix}": axes[0].shape[0],
            f"total_acc_y_{suffix}": axes[1].shape[0],
            f"total_acc_z_{suffix}": axes[2].shape[0],
            f"y_{suffix}": activity.shape[0],
            f"subject_{suffix}": subject.shape[0],
        }
    )
    for name, values in ((f"y_{suffix}.txt", activity),):
        unknown = sorted(set(values.tolist()) - set(ACTIVITY_NAMES))
        if unknown:
            raise UciHarReadError(f"{name} label is outside activity_labels.txt: {unknown}")
    _require_subject_range(subject, directory / f"subject_{suffix}.txt")
    acceleration = np.stack(axes, axis=-1)
    return acceleration, activity, subject


def _read_activity_names(path: Path) -> dict[int, str]:
    found: dict[int, str] = {}
    for line in _nonempty_lines(path):
        parts = line.split()
        if len(parts) != 2:
            raise UciHarReadError(f"{path.name} row is not an id and a name: {line!r}")
        try:
            label = int(parts[0])
        except ValueError as exc:
            raise UciHarReadError(f"{path.name} label is not an integer") from exc
        found[label] = parts[1]
    if found != ACTIVITY_NAMES:
        raise UciHarReadError(
            f"{path.name} does not match the six documented activity names"
        )
    return found


def _read_matrix(path: Path, n_columns: int) -> np.ndarray:
    rows: list[list[float]] = []
    for line in _nonempty_lines(path):
        parts = line.split()
        if len(parts) != n_columns:
            raise UciHarReadError(
                f"{path.name} has width {len(parts)}; expected {n_columns}"
            )
        try:
            rows.append([float(part) for part in parts])
        except ValueError as exc:
            raise UciHarReadError(f"{path.name} contains a non-numeric value") from exc
    values = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(values).all():
        raise UciHarReadError(f"{path.name} contains a non-finite acceleration value")
    return values


def _read_ids(path: Path, kind: str) -> np.ndarray:
    rows: list[int] = []
    for line in _nonempty_lines(path):
        parts = line.split()
        if len(parts) != 1:
            raise UciHarReadError(f"{path.name} {kind} row is not a single id")
        try:
            number = float(parts[0])
        except ValueError as exc:
            raise UciHarReadError(f"{path.name} {kind} is not numeric") from exc
        if not np.isfinite(number) or abs(number - round(number)) > 1e-8:
            raise UciHarReadError(f"{path.name} {kind} id is not an integer")
        rows.append(int(round(number)))
    return np.asarray(rows, dtype=np.int64)


def _require_alignment(row_counts: dict[str, int]) -> None:
    if len(set(row_counts.values())) != 1:
        detail = ", ".join(f"{name}={count}" for name, count in row_counts.items())
        raise UciHarReadError(f"Per-window files do not align: {detail}")


def _require_subject_range(subjects: np.ndarray, path: Path) -> None:
    if np.any(subjects < SUBJECT_ID_MIN) or np.any(subjects > SUBJECT_ID_MAX):
        raise UciHarReadError(
            f"{path.name} subject id is outside {SUBJECT_ID_MIN}..{SUBJECT_ID_MAX}"
        )


def _nonempty_lines(path: Path) -> list[str]:
    if not path.is_file():
        raise UciHarReadError(f"Missing required file: {path}")
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise UciHarReadError(f"Empty required file: {path}")
    return lines
