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
    rejected_sample_count: int = 0
    rejected_gap: int = 0


def _window_grid_starts(
    t_min: float,
    t_max: float,
    *,
    window_s: float,
    hop_s: float,
    duration_tolerance_s: float,
) -> np.ndarray:
    """Return hop-grid starts without repeated ``+= hop`` float accumulation.

    Uses ``t_min + k * hop_s`` so endpoint ``start + window_s`` stays aligned with
    nominal decimal timestamp grids (avoids one-ULP short closed intervals).
    """
    if hop_s <= 0:
        raise ValueError("hop_s must be positive")
    # Largest k with start + window_s - tol <= t_max
    span = t_max - t_min - window_s + duration_tolerance_s
    if span < -1e-12:
        return np.asarray([], dtype=np.float64)
    k_max = int(np.floor((span + 1e-12) / hop_s))
    ks = np.arange(k_max + 1, dtype=np.float64)
    return t_min + ks * hop_s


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
    require_n_samples: int | None = None,
    max_adjacent_gap_s: float | None = None,
    nominal_span_tol_s: float | None = None,
) -> WindowBuildReport:
    """Cut fixed-duration windows from a time-stamped recording.

    Policy
    ------
    - Windows are indexed by start time advancing by ``hop_s``.
    - Grid starts are ``t_min + k * hop_s`` (multiply), not iterative ``+= hop_s``,
      so closed intervals ``[start, start + window_s]`` do not lose the nominal
      endpoint sample to one-ULP float drift.
    - A window includes samples whose timestamps lie in ``[t0, t0 + window_s]``
      via ``searchsorted`` left/right (indices half-open ``[left, right)``).
    - Covered wall span must be at least ``window_s - duration_tolerance_s``.
    - Optional ``require_n_samples`` rejects other lengths (no pad/interpolate).
    - Optional ``nominal_span_tol_s`` requires ``last - first`` within that
      absolute tolerance of ``window_s``.
    - Optional ``max_adjacent_gap_s`` rejects irregular internal gaps.
    - Reject if any selected XYZ sample is non-finite (NaN/Inf).
    - Reject if activity IDs in the window are not a single label.
    - Reject if that label is in ``exclude_activity_ids`` (transient/unlabeled).
    - Reject if that label is not in ``allowed_activity_ids``.
    - Never extend past the timestamp interval to steal samples from another
      activity; mixed labels are rejected as above.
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
    if require_n_samples is not None and require_n_samples <= 0:
        raise ValueError("require_n_samples must be positive when set")

    allowed = set(int(a) for a in allowed_activity_ids)
    excluded = set(int(a) for a in exclude_activity_ids)
    kept: list[WindowSlice] = []
    rejected_nan = rejected_mixed = rejected_transient = 0
    rejected_incomplete = rejected_other = 0
    rejected_sample_count = rejected_gap = 0

    if timestamps_s.size == 0:
        return WindowBuildReport((), 0, 0, 0, 0, 0, 0, 0)

    t_min = float(timestamps_s[0])
    t_max = float(timestamps_s[-1])
    starts = _window_grid_starts(
        t_min,
        t_max,
        window_s=window_s,
        hop_s=hop_s,
        duration_tolerance_s=duration_tolerance_s,
    )

    for start in starts:
        start_f = float(start)
        t_end = start_f + window_s
        left = int(np.searchsorted(timestamps_s, start_f, side="left"))
        right = int(np.searchsorted(timestamps_s, t_end, side="right"))
        if right <= left:
            rejected_incomplete += 1
            continue
        seg_t = timestamps_s[left:right]
        duration = float(seg_t[-1] - seg_t[0])
        # Wall span from window start to last included sample.
        covered = float(seg_t[-1] - start_f)
        if covered + 1e-12 < window_s - duration_tolerance_s:
            rejected_incomplete += 1
            continue
        n_samples = int(right - left)
        if require_n_samples is not None and n_samples != int(require_n_samples):
            rejected_sample_count += 1
            continue
        if nominal_span_tol_s is not None:
            if abs(duration - window_s) > float(nominal_span_tol_s) + 1e-15:
                rejected_incomplete += 1
                continue
        if not bool(np.all(np.diff(seg_t) > 0.0)):
            rejected_gap += 1
            continue
        if max_adjacent_gap_s is not None:
            gaps = np.diff(seg_t)
            if gaps.size and float(np.max(gaps)) > float(max_adjacent_gap_s) + 1e-15:
                rejected_gap += 1
                continue
        labels = activity_ids[left:right]
        unique = np.unique(labels)
        if unique.size != 1:
            rejected_mixed += 1
            continue
        label = int(unique[0])
        if label in excluded:
            rejected_transient += 1
            continue
        if label not in allowed:
            rejected_other += 1
            continue
        accel = acceleration_g[left:right]
        if not np.isfinite(accel).all():
            rejected_nan += 1
            continue
        kept.append(
            WindowSlice(
                start_index=left,
                end_index=right,
                start_time_s=float(seg_t[0]),
                end_time_s=float(seg_t[-1]),
                duration_s=duration,
                activity_id=label,
                n_samples=n_samples,
            )
        )

    return WindowBuildReport(
        kept=tuple(kept),
        rejected_nan=rejected_nan,
        rejected_mixed_label=rejected_mixed,
        rejected_transient=rejected_transient,
        rejected_incomplete=rejected_incomplete,
        rejected_other_label=rejected_other,
        rejected_sample_count=rejected_sample_count,
        rejected_gap=rejected_gap,
    )


def clip_fraction(acceleration_g: np.ndarray, g_max: float) -> float:
    """Fraction of XYZ samples with absolute value strictly greater than ``g_max``."""
    accel = np.asarray(acceleration_g, dtype=np.float64)
    if accel.size == 0:
        return 0.0
    return float(np.mean(np.abs(accel) > g_max))


def fill_short_nans(
    acceleration_g: np.ndarray,
    *,
    max_gap_samples: int,
) -> tuple[np.ndarray, dict[str, int]]:
    """Linear-interp NaN gaps of length ≤ ``max_gap_samples`` per axis.

    Longer gaps and edge NaNs (no finite neighbor on one side) are left alone.
    Returns a copy plus stats: ``n_nan_before``, ``n_nan_after``, ``n_filled``,
    ``n_gaps_touched``.
    """
    if max_gap_samples < 0:
        raise ValueError("max_gap_samples must be >= 0")
    accel = np.asarray(acceleration_g, dtype=np.float64)
    if accel.ndim != 2 or accel.shape[1] != 3:
        raise ValueError("acceleration_g must be (T, 3)")
    out = accel.copy()
    n_before = int(np.isnan(out).sum())
    gaps_touched = 0
    if max_gap_samples == 0 or out.shape[0] == 0:
        return out, {
            "n_nan_before": n_before,
            "n_nan_after": n_before,
            "n_filled": 0,
            "n_gaps_touched": 0,
        }

    for axis in range(3):
        col = out[:, axis]
        isnan = np.isnan(col)
        if not isnan.any():
            continue
        # Pad finite so edge runs are ignored (no one-sided interp).
        padded = np.concatenate([[False], isnan, [False]])
        d = np.diff(padded.astype(np.int8))
        starts = np.where(d == 1)[0]
        ends = np.where(d == -1)[0]
        for s, e in zip(starts, ends, strict=True):
            length = int(e - s)
            if length > int(max_gap_samples):
                continue
            left = s - 1
            right = e
            if left < 0 or right >= col.shape[0]:
                continue
            if np.isnan(col[left]) or np.isnan(col[right]):
                continue
            col[s:e] = np.linspace(col[left], col[right], length + 2)[1:-1]
            gaps_touched += 1
        out[:, axis] = col

    n_after = int(np.isnan(out).sum())
    return out, {
        "n_nan_before": n_before,
        "n_nan_after": n_after,
        "n_filled": n_before - n_after,
        "n_gaps_touched": gaps_touched,
    }


def fill_short_nans_within_activity(
    acceleration_g: np.ndarray,
    activity_ids: np.ndarray,
    *,
    max_gap_samples: int,
) -> tuple[np.ndarray, dict[str, int]]:
    """Apply ``fill_short_nans`` inside contiguous same-activity runs only.

    Never interpolates across activity boundaries (still pure-label safe).
    """
    accel = np.asarray(acceleration_g, dtype=np.float64)
    aids = np.asarray(activity_ids, dtype=np.int64)
    if accel.shape[0] != aids.shape[0]:
        raise ValueError("acceleration and activity_ids must align")
    out = accel.copy()
    tot = {
        "n_nan_before": int(np.isnan(accel).sum()),
        "n_nan_after": 0,
        "n_filled": 0,
        "n_gaps_touched": 0,
        "n_activity_runs": 0,
    }
    if aids.size == 0:
        tot["n_nan_after"] = tot["n_nan_before"]
        return out, tot

    # Contiguous runs of constant activity id.
    change = np.flatnonzero(np.diff(aids) != 0) + 1
    bounds = np.concatenate([[0], change, [aids.size]])
    for i in range(len(bounds) - 1):
        lo, hi = int(bounds[i]), int(bounds[i + 1])
        filled, st = fill_short_nans(out[lo:hi], max_gap_samples=max_gap_samples)
        out[lo:hi] = filled
        tot["n_filled"] += st["n_filled"]
        tot["n_gaps_touched"] += st["n_gaps_touched"]
        tot["n_activity_runs"] += 1
    tot["n_nan_after"] = int(np.isnan(out).sum())
    return out, tot
