"""Timestamp-based window construction with purity and NaN policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class WindowSlice:
    """One accepted window into a contiguous recording."""

    start_index: int
    end_index: int  # exclusive
    start_time_s: float
    end_time_s: float
    duration_s: float
    activity_id: int
    n_samples: int


@dataclass(frozen=True)
class WindowBuildReport:
    """Counts of kept and rejected windows for one recording."""

    kept: tuple[WindowSlice, ...]
    rejected_nan: int
    rejected_mixed_label: int
    rejected_transient: int
    rejected_incomplete: int
    rejected_other_label: int


def build_activity_windows(
    timestamps_s: np.ndarray,
    activity_ids: np.ndarray,
    acceleration_g: np.ndarray,
    *,
    window_s: float = 10.0,
    hop_s: float = 5.0,
    allowed_activity_ids: Sequence[int],
    exclude_activity_ids: Sequence[int] = (0,),
    duration_tolerance_s: float = 0.05,
) -> WindowBuildReport:
    """Cut fixed-duration windows from a time-stamped recording.

    Policy
    ------
    - Windows are indexed by start time advancing by ``hop_s``.
    - A window must span at least ``window_s - duration_tolerance_s`` and at
      most the samples whose timestamps lie in ``[t0, t0 + window_s]``.
    - Reject if any selected XYZ sample is non-finite (NaN/Inf).
    - Reject if activity IDs in the window are not a single label.
    - Reject if that label is in ``exclude_activity_ids`` (transient/unlabeled).
    - Reject if that label is not in ``allowed_activity_ids``.
    """
    timestamps_s = np.asarray(timestamps_s, dtype=np.float64)
    activity_ids = np.asarray(activity_ids, dtype=np.int64)
    acceleration_g = np.asarray(acceleration_g, dtype=np.float64)
    if timestamps_s.ndim != 1 or activity_ids.shape != timestamps_s.shape:
        raise ValueError("timestamps and activity_ids must be 1-D and aligned")
    if acceleration_g.ndim != 2 or acceleration_g.shape[0] != timestamps_s.shape[0]:
        raise ValueError("acceleration_g must be (T, 3) aligned with timestamps")
    if window_s <= 0 or hop_s <= 0:
        raise ValueError("window_s and hop_s must be positive")

    allowed = set(int(a) for a in allowed_activity_ids)
    excluded = set(int(a) for a in exclude_activity_ids)
    kept: list[WindowSlice] = []
    rejected_nan = rejected_mixed = rejected_transient = 0
    rejected_incomplete = rejected_other = 0

    if timestamps_s.size == 0:
        return WindowBuildReport((), 0, 0, 0, 0, 0)

    t_min = float(timestamps_s[0])
    t_max = float(timestamps_s[-1])
    start = t_min
    while start + window_s - duration_tolerance_s <= t_max + 1e-12:
        t_end = start + window_s
        left = int(np.searchsorted(timestamps_s, start, side="left"))
        right = int(np.searchsorted(timestamps_s, t_end, side="right"))
        if right <= left:
            rejected_incomplete += 1
            start += hop_s
            continue
        seg_t = timestamps_s[left:right]
        duration = float(seg_t[-1] - seg_t[0])
        # Wall span from window start to last included sample.
        covered = float(seg_t[-1] - start)
        if covered + 1e-12 < window_s - duration_tolerance_s:
            rejected_incomplete += 1
            start += hop_s
            continue
        labels = activity_ids[left:right]
        unique = np.unique(labels)
        if unique.size != 1:
            rejected_mixed += 1
            start += hop_s
            continue
        label = int(unique[0])
        if label in excluded:
            rejected_transient += 1
            start += hop_s
            continue
        if label not in allowed:
            rejected_other += 1
            start += hop_s
            continue
        accel = acceleration_g[left:right]
        if not np.isfinite(accel).all():
            rejected_nan += 1
            start += hop_s
            continue
        kept.append(
            WindowSlice(
                start_index=left,
                end_index=right,
                start_time_s=float(seg_t[0]),
                end_time_s=float(seg_t[-1]),
                duration_s=duration,
                activity_id=label,
                n_samples=int(right - left),
            )
        )
        start += hop_s

    return WindowBuildReport(
        kept=tuple(kept),
        rejected_nan=rejected_nan,
        rejected_mixed_label=rejected_mixed,
        rejected_transient=rejected_transient,
        rejected_incomplete=rejected_incomplete,
        rejected_other_label=rejected_other,
    )


def clip_fraction(acceleration_g: np.ndarray, g_max: float) -> float:
    """Fraction of XYZ samples with absolute value strictly greater than ``g_max``."""
    accel = np.asarray(acceleration_g, dtype=np.float64)
    if accel.size == 0:
        return 0.0
    return float(np.mean(np.abs(accel) > g_max))
