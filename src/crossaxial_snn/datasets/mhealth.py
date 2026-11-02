"""MHEALTH dataset scaffold (Sergey track).

No MHEALTH files are present in this repository by default. This module
documents the intended integration surface and raises clear errors until
data are installed under ``data/raw/mhealth/``.

Outputs for this track must stay under ``outputs/mhealth/`` (see
``crossaxial_snn.paths``). Do not write into PAMAP2 or UCI HAR trees.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from crossaxial_snn.paths import (
    DatasetTrack,
    ensure_track_subdir,
    track_config_root,
    track_docs_root,
    track_output_root,
    track_raw_data_root,
)


class MHealthDataError(FileNotFoundError):
    """Raised when MHEALTH raw data are missing or incomplete."""


@dataclass(frozen=True)
class MHealthSensorSpec:
    """Placeholder sensor selection for future MHEALTH experiments."""

    location: str = "chest"
    stream: str = "acc"
    units: str = "m/s^2"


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
    if not path.exists():
        raise MHealthDataError(
            f"MHEALTH root not found: {path}. "
            "Place the dataset under data/raw/mhealth/ (see README there). "
            "No MHEALTH experiments have been run in this repository."
        )
    # Expect at least one subject file once Sergey drops data in.
    if not any(path.rglob("*.log")) and not any(path.rglob("*.txt")):
        raise MHealthDataError(
            f"MHEALTH root {path} has no .log/.txt recordings yet. "
            "Scaffold only — loader not executed on real data."
        )
    return path


def load_mhealth(*_args: object, **_kwargs: object) -> None:
    """Not implemented until MHEALTH files are available."""
    resolve_mhealth_root()
    raise MHealthDataError(
        "MHEALTH loader is scaffolded only. No windows, scores, or claims "
        "have been produced for this track."
    )
