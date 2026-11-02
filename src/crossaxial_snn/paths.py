"""Canonical dataset-track paths for the single-repo multi-track layout.

Tracks
------
- ``pamap2`` — Tom; configs/outputs/docs/data under ``*/pamap2/``
- ``mhealth`` — Sergey; configs/outputs/docs/data under ``*/mhealth/``
- ``uci_har_pilot`` — frozen Week 1 / Stage A (archived docs; legacy output trees)

Shared encoder / SNN / spike / viz code lives in ``crossaxial_snn`` and is
imported by every track. Dataset tracks must not write into each other's
output roots.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path


class DatasetTrack(str, Enum):
    PAMAP2 = "pamap2"
    MHEALTH = "mhealth"
    UCI_HAR_PILOT = "uci_har_pilot"


class TrackPathError(ValueError):
    """Raised when a path escapes its dataset track root."""


def repo_root() -> Path:
    """Repository root (parent of ``src/``)."""
    return Path(__file__).resolve().parents[2]


def _outputs_root() -> Path:
    return repo_root() / "outputs"


def track_output_root(track: DatasetTrack) -> Path:
    """Return the exclusive output root for a track."""
    root = _outputs_root()
    if track is DatasetTrack.PAMAP2:
        return root / "pamap2"
    if track is DatasetTrack.MHEALTH:
        return root / "mhealth"
    if track is DatasetTrack.UCI_HAR_PILOT:
        # Frozen pilot: prefer the pointer tree; legacy Stage-A paths remain
        # under outputs/checkpoints/stage_a and outputs/results/stage_a.
        return root / "uci_har_pilot"
    raise TrackPathError(f"unknown track {track!r}")


def track_raw_data_root(track: DatasetTrack) -> Path:
    if track is DatasetTrack.PAMAP2:
        return repo_root() / "data" / "raw" / "pamap2"
    if track is DatasetTrack.MHEALTH:
        return repo_root() / "data" / "raw" / "mhealth"
    if track is DatasetTrack.UCI_HAR_PILOT:
        return repo_root() / "data" / "raw" / "uci_har"
    raise TrackPathError(f"unknown track {track!r}")


def track_config_root(track: DatasetTrack) -> Path:
    if track is DatasetTrack.PAMAP2:
        return repo_root() / "configs" / "pamap2"
    if track is DatasetTrack.MHEALTH:
        return repo_root() / "configs" / "mhealth"
    if track is DatasetTrack.UCI_HAR_PILOT:
        return repo_root() / "configs" / "uci_har_pilot"
    raise TrackPathError(f"unknown track {track!r}")


def track_docs_root(track: DatasetTrack) -> Path:
    if track is DatasetTrack.PAMAP2:
        return repo_root() / "docs" / "pamap2"
    if track is DatasetTrack.MHEALTH:
        return repo_root() / "docs" / "mhealth"
    if track is DatasetTrack.UCI_HAR_PILOT:
        return repo_root() / "docs" / "archive" / "uci_har_week1"
    raise TrackPathError(f"unknown track {track!r}")


def uci_har_legacy_checkpoint_root() -> Path:
    """Historical Stage-A checkpoints (do not relocate; frozen)."""
    return _outputs_root() / "checkpoints" / "stage_a"


def uci_har_legacy_results_root() -> Path:
    """Historical Stage-A result JSON trees (do not relocate; frozen)."""
    return _outputs_root() / "results" / "stage_a"


def assert_under_track(path: Path | str, track: DatasetTrack) -> Path:
    """Resolve ``path`` and require it to stay under the track output root."""
    root = track_output_root(track).resolve()
    resolved = Path(path).expanduser().resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise TrackPathError(
            f"path {resolved} is outside {track.value} output root {root}"
        ) from exc
    return resolved


def assert_tracks_isolated(path: Path | str, track: DatasetTrack) -> Path:
    """Like ``assert_under_track``, and also forbid sibling track roots."""
    resolved = assert_under_track(path, track)
    for other in DatasetTrack:
        if other is track:
            continue
        other_root = track_output_root(other).resolve()
        try:
            resolved.relative_to(other_root)
        except ValueError:
            continue
        raise TrackPathError(
            f"path {resolved} collides with {other.value} root {other_root}"
        )
    # Also forbid writing PAMAP2/MHEALTH into legacy UCI Stage-A trees.
    if track is not DatasetTrack.UCI_HAR_PILOT:
        for legacy in (uci_har_legacy_checkpoint_root(), uci_har_legacy_results_root()):
            legacy_r = legacy.resolve()
            try:
                resolved.relative_to(legacy_r)
            except ValueError:
                continue
            raise TrackPathError(
                f"path {resolved} collides with frozen UCI path {legacy_r}"
            )
    return resolved


def ensure_track_subdir(track: DatasetTrack, *parts: str) -> Path:
    """Create and return ``outputs/<track>/<parts...>`` after isolation checks."""
    if any(p in (".", "..") or p.startswith("/") or "\\" in p for p in parts):
        raise TrackPathError(f"invalid track subpath parts: {parts!r}")
    target = track_output_root(track).joinpath(*parts)
    assert_tracks_isolated(target, track)
    target.mkdir(parents=True, exist_ok=True)
    return target
