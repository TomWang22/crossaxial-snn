"""Reference-inspired PAMAP2 acceleration preprocessing (local SciPy filters).

Modes
-----
- ``raw_xyz``: pass-through of verified chest accel in g (no filtering).
- ``radiallog_with_gravity``: low-pass + band-pass + radial-log recombination
  before the existing ±2.5 g Bresenham encoder.

This module does **not** replace ``datasets.pamap2.PAMAP2`` loading, subject
splits, activity keep-lists, or NaN/mixed-label window policy. It only
transforms acceleration after the frozen loader has produced recordings in g.

Filter implementation note
--------------------------
The research extractor imported ``butter_lowpass`` / ``butter_bandpass`` from
``signal_processing_utils.py``, which is unavailable. This file uses a
**local** SciPy design:

- ``scipy.signal.butter(..., output='sos')``
- ``scipy.signal.sosfiltfilt(..., axis=0)`` (zero-phase, forward-backward)

It is **not** claimed to bit-match the missing original utilities.

Units
-----
- Input ``acceleration_g`` is physical acceleration in units of g.
- Low-pass output remains in g (gravity / slow baseline).
- Band-pass output is in g (dynamic band).
- Radial-log scales the **Euclidean magnitude** of the band-pass vector into
  a dimensionless ``[0, 1]`` range (``a_max``, ``alpha``), then multiplies the
  unit direction. That dynamic component is **not** automatically physical g.
- Recombined signal = radial-log(dynamic) + low-pass(g). Feeding it into the
  existing encoder still uses ``G_MAX=2.5`` as a rasterization range; treat
  comparisons against raw_xyz as preprocessing A/B, not identical units.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Sequence

import numpy as np
from scipy.signal import butter, sosfiltfilt

from crossaxial_snn.datasets.pamap2 import NOMINAL_SAMPLE_RATE_HZ

# Match supplied windowaccel_to_images_radiallog_with_gravity defaults.
DEFAULT_A_MAX: float = 5.0
DEFAULT_ALPHA: float = 10.0
DEFAULT_LP_CUTOFF_HZ: float = 0.5
DEFAULT_BP_LOW_HZ: float = 0.5
DEFAULT_BP_HIGH_HZ: float = 12.0
DEFAULT_FILTER_ORDER: int = 6
DEFAULT_ZERO_EPS: float = 1e-8
# Split continuous runs when inter-sample gap exceeds this many nominal periods.
DEFAULT_MAX_GAP_PERIODS: float = 2.5
# Reference extractor adaptive edge trim (seconds), capped.
DEFAULT_WINDOW_S_FOR_EDGE: float = 10.0


class PreprocessMode(str, Enum):
    RAW_XYZ = "raw_xyz"
    RADIALLOG_WITH_GRAVITY = "radiallog_with_gravity"


@dataclass(frozen=True)
class FilterDesignRecord:
    """Documented local filter design (not the missing original utils)."""

    implementation: str
    lowpass_cutoff_hz: float
    bandpass_low_hz: float
    bandpass_high_hz: float
    order: int
    output: str
    phase: str
    padding: str
    axis: int
    nominal_fs_hz: float
    estimated_fs_hz: float
    max_gap_periods: float
    edge_trim_s: float
    edge_trim_samples: int


@dataclass(frozen=True)
class ContinuousSegment:
    start_index: int  # inclusive
    end_index: int  # exclusive
    n_samples: int
    duration_s: float
    estimated_fs_hz: float


@dataclass(frozen=True)
class FilteredRecording:
    """Aligned (T, 3) components for one subject recording.

    Validity masks
    --------------
    - ``finite_filtered``: sample lies in a segment that was actually filtered
      (finite LP/BP/recombined). sosfiltfilt used the whole segment as context.
    - ``outside_edge_trim``: additionally outside the reference-style edge trim
      (0.5–2.0 s) at each segment boundary — preferred for training windows.
    - ``valid_for_radiallog``: alias of ``finite_filtered`` so the same raw
      demo window can be compared when it sits near a NaN/gap-induced break;
      callers should also inspect ``outside_edge_trim`` / edge reports.
    """

    timestamps_s: np.ndarray
    unfiltered_g: np.ndarray
    lowpass_g: np.ndarray
    bandpass_g: np.ndarray
    radial_log_dynamic: np.ndarray
    recombined: np.ndarray
    finite_filtered: np.ndarray
    outside_edge_trim: np.ndarray
    valid_for_radiallog: np.ndarray
    segments: tuple[ContinuousSegment, ...]
    design: FilterDesignRecord
    a_max: float
    alpha: float
    radial_log_clip_fraction: float


def estimate_sample_rate_hz(timestamps_s: np.ndarray) -> float:
    """Median reciprocal of positive inter-sample deltas; fallback nominal 100 Hz."""
    t = np.asarray(timestamps_s, dtype=np.float64).reshape(-1)
    if t.size < 2:
        return float(NOMINAL_SAMPLE_RATE_HZ)
    dt = np.diff(t)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    if dt.size == 0:
        return float(NOMINAL_SAMPLE_RATE_HZ)
    return float(1.0 / np.median(dt))


def edge_trim_seconds(window_s: float = DEFAULT_WINDOW_S_FOR_EDGE) -> float:
    """Same adaptive rule as the supplied extractor (0.5–2.0 s)."""
    return float(min(2.0, max(0.5, float(window_s) * 0.5)))


def split_continuous_segments(
    timestamps_s: np.ndarray,
    acceleration_g: np.ndarray,
    *,
    max_gap_periods: float = DEFAULT_MAX_GAP_PERIODS,
    nominal_fs_hz: float = NOMINAL_SAMPLE_RATE_HZ,
) -> list[ContinuousSegment]:
    """Split on non-finite samples or irregular timestamp gaps.

    Does **not** drop NaN rows and concatenate survivors. Each returned
    segment is a contiguous index range of finite samples with regular spacing.
    """
    t = np.asarray(timestamps_s, dtype=np.float64).reshape(-1)
    a = np.asarray(acceleration_g, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 3 or a.shape[0] != t.shape[0]:
        raise ValueError("acceleration_g must be (T, 3) aligned with timestamps")
    if t.size == 0:
        return []

    max_gap_s = float(max_gap_periods) / float(nominal_fs_hz)
    finite = np.isfinite(t) & np.isfinite(a).all(axis=1)
    segments: list[ContinuousSegment] = []
    i = 0
    n = t.size
    while i < n:
        while i < n and not finite[i]:
            i += 1
        if i >= n:
            break
        j = i + 1
        while j < n and finite[j]:
            gap = float(t[j] - t[j - 1])
            if gap <= 0.0 or gap > max_gap_s:
                break
            j += 1
        length = j - i
        if length >= 2:
            dur = float(t[j - 1] - t[i])
            fs_est = estimate_sample_rate_hz(t[i:j])
            segments.append(
                ContinuousSegment(
                    start_index=i,
                    end_index=j,
                    n_samples=length,
                    duration_s=dur,
                    estimated_fs_hz=fs_est,
                )
            )
        i = j if j > i else i + 1
    return segments


def _butter_sos(
    *,
    fs_hz: float,
    order: int,
    btype: str,
    cutoff: float | Sequence[float],
) -> np.ndarray:
    if fs_hz <= 0:
        raise ValueError(f"fs_hz must be positive; got {fs_hz}")
    nyq = 0.5 * float(fs_hz)
    if btype == "low":
        wn = float(cutoff) / nyq
        if not (0.0 < wn < 1.0):
            raise ValueError(f"lowpass Wn={wn} out of (0,1) at fs={fs_hz}")
        return butter(order, wn, btype="low", output="sos")
    if btype == "band":
        low, high = float(cutoff[0]), float(cutoff[1])  # type: ignore[index]
        wn = [low / nyq, high / nyq]
        if not (0.0 < wn[0] < wn[1] < 1.0):
            raise ValueError(f"bandpass Wn={wn} invalid at fs={fs_hz}")
        return butter(order, wn, btype="band", output="sos")
    raise ValueError(f"unsupported btype {btype!r}")


def butter_lowpass_local(
    signal_tx3: np.ndarray,
    cutoff_hz: float,
    fs_hz: float,
    order: int = DEFAULT_FILTER_ORDER,
) -> np.ndarray:
    """Local zero-phase Butterworth low-pass (sosfiltfilt). Not the missing utils."""
    sos = _butter_sos(fs_hz=fs_hz, order=order, btype="low", cutoff=cutoff_hz)
    x = np.asarray(signal_tx3, dtype=np.float64)
    return sosfiltfilt(sos, x, axis=0)


def butter_bandpass_local(
    signal_tx3: np.ndarray,
    low_hz: float,
    high_hz: float,
    fs_hz: float,
    order: int = DEFAULT_FILTER_ORDER,
) -> np.ndarray:
    """Local zero-phase Butterworth band-pass (sosfiltfilt). Not the missing utils."""
    sos = _butter_sos(fs_hz=fs_hz, order=order, btype="band", cutoff=(low_hz, high_hz))
    x = np.asarray(signal_tx3, dtype=np.float64)
    return sosfiltfilt(sos, x, axis=0)


def radial_log_scale_bandpass(
    window_bandpass: np.ndarray,
    *,
    a_max: float = DEFAULT_A_MAX,
    alpha: float = DEFAULT_ALPHA,
    zero_eps: float = DEFAULT_ZERO_EPS,
) -> tuple[np.ndarray, dict[str, float]]:
    """Faithful radial-log of band-pass XYZ (supplied formula).

    Returns
    -------
    radial_window : (T, 3)
        Direction × scaled magnitude in ``[0, 1]`` (dimensionless magnitude).
    stats : dict
        Clip fraction and magnitude summaries.
    """
    pre = np.asarray(window_bandpass, dtype=np.float64)
    if pre.ndim != 2 or pre.shape[1] != 3:
        raise ValueError("window_bandpass must be (T, 3)")
    if a_max <= 0 or alpha <= 0:
        raise ValueError("a_max and alpha must be positive")

    mags = np.linalg.norm(pre, axis=1)
    denom = np.log1p(alpha * a_max)
    scaled_r = np.log1p(alpha * mags) / denom
    clip_hi = scaled_r > 1.0
    clip_lo = scaled_r < 0.0
    scaled_r = np.clip(scaled_r, 0.0, 1.0)

    directions = np.divide(
        pre,
        mags[:, None],
        out=np.zeros_like(pre),
        where=mags[:, None] > zero_eps,
    )
    radial = directions * scaled_r[:, None]
    stats = {
        "clip_fraction": float(np.mean(clip_hi | clip_lo)) if mags.size else 0.0,
        "clip_high_fraction": float(np.mean(clip_hi)) if mags.size else 0.0,
        "mean_bandpass_mag_g": float(np.mean(mags)) if mags.size else 0.0,
        "mean_scaled_r": float(np.mean(scaled_r)) if scaled_r.size else 0.0,
        "zero_vector_fraction": float(np.mean(mags <= zero_eps)) if mags.size else 0.0,
    }
    return radial, stats


def recombine_radiallog_with_gravity(
    window_bandpass: np.ndarray,
    window_lowpass: np.ndarray,
    *,
    a_max: float = DEFAULT_A_MAX,
    alpha: float = DEFAULT_ALPHA,
    zero_eps: float = DEFAULT_ZERO_EPS,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Radial-log(bandpass) + lowpass, matching the supplied function body."""
    radial, stats = radial_log_scale_bandpass(
        window_bandpass, a_max=a_max, alpha=alpha, zero_eps=zero_eps
    )
    low = np.asarray(window_lowpass, dtype=np.float64)
    if low.shape != radial.shape:
        raise ValueError("lowpass and bandpass shapes must match")
    full = radial + low
    return full, radial, stats


def filter_recording(
    timestamps_s: np.ndarray,
    acceleration_g: np.ndarray,
    *,
    lp_cutoff_hz: float = DEFAULT_LP_CUTOFF_HZ,
    bp_low_hz: float = DEFAULT_BP_LOW_HZ,
    bp_high_hz: float = DEFAULT_BP_HIGH_HZ,
    order: int = DEFAULT_FILTER_ORDER,
    a_max: float = DEFAULT_A_MAX,
    alpha: float = DEFAULT_ALPHA,
    max_gap_periods: float = DEFAULT_MAX_GAP_PERIODS,
    window_s_for_edge: float = DEFAULT_WINDOW_S_FOR_EDGE,
    min_segment_samples: int | None = None,
) -> FilteredRecording:
    """Filter continuous finite segments; mark edge-trim samples invalid."""
    t = np.asarray(timestamps_s, dtype=np.float64).reshape(-1)
    raw = np.asarray(acceleration_g, dtype=np.float64)
    fs_global = estimate_sample_rate_hz(t)
    edge_s = edge_trim_seconds(window_s_for_edge)
    edge_n_nominal = int(round(fs_global * edge_s))
    if min_segment_samples is None:
        # sosfiltfilt padlen grows with order; require comfortable margin.
        min_segment_samples = max(2 * edge_n_nominal + 16, order * 20 + 16)

    low = np.full_like(raw, np.nan)
    band = np.full_like(raw, np.nan)
    finite_filtered = np.zeros(t.shape[0], dtype=bool)
    outside_edge = np.zeros(t.shape[0], dtype=bool)
    kept_segments: list[ContinuousSegment] = []

    for seg in split_continuous_segments(
        t, raw, max_gap_periods=max_gap_periods, nominal_fs_hz=NOMINAL_SAMPLE_RATE_HZ
    ):
        if seg.n_samples < min_segment_samples:
            continue
        sl = slice(seg.start_index, seg.end_index)
        chunk = raw[sl]
        fs = seg.estimated_fs_hz
        # High cutoff must stay below Nyquist for this segment's rate.
        high = min(bp_high_hz, 0.45 * fs)
        if high <= bp_low_hz:
            continue
        lp = butter_lowpass_local(chunk, lp_cutoff_hz, fs, order=order)
        bp = butter_bandpass_local(chunk, bp_low_hz, high, fs, order=order)
        low[sl] = lp
        band[sl] = bp
        finite_filtered[sl] = True
        kept_segments.append(seg)

        edge_n = int(round(fs * edge_s))
        if seg.n_samples > 2 * edge_n:
            outside_edge[seg.start_index + edge_n : seg.end_index - edge_n] = True

    radial = np.full_like(raw, np.nan)
    recombined = np.full_like(raw, np.nan)
    clip_frac = 0.0
    if kept_segments:
        clip_parts: list[float] = []
        weights: list[int] = []
        for seg in kept_segments:
            a, b = seg.start_index, seg.end_index
            full, rad, stats = recombine_radiallog_with_gravity(
                band[a:b], low[a:b], a_max=a_max, alpha=alpha
            )
            radial[a:b] = rad
            recombined[a:b] = full
            clip_parts.append(stats["clip_fraction"])
            weights.append(b - a)
        if weights:
            clip_frac = float(
                np.average(np.asarray(clip_parts), weights=np.asarray(weights))
            )

    design = FilterDesignRecord(
        implementation=(
            "local_scipy_butter_sosfiltfilt "
            "(stand-in; original signal_processing_utils unavailable)"
        ),
        lowpass_cutoff_hz=lp_cutoff_hz,
        bandpass_low_hz=bp_low_hz,
        bandpass_high_hz=bp_high_hz,
        order=order,
        output="sos",
        phase="zero-phase forward-backward (sosfiltfilt)",
        padding="sosfiltfilt default odd symmetric extension (padtype='odd')",
        axis=0,
        nominal_fs_hz=float(NOMINAL_SAMPLE_RATE_HZ),
        estimated_fs_hz=fs_global,
        max_gap_periods=max_gap_periods,
        edge_trim_s=edge_s,
        edge_trim_samples=edge_n_nominal,
    )
    return FilteredRecording(
        timestamps_s=t,
        unfiltered_g=raw,
        lowpass_g=low,
        bandpass_g=band,
        radial_log_dynamic=radial,
        recombined=recombined,
        finite_filtered=finite_filtered,
        outside_edge_trim=outside_edge,
        valid_for_radiallog=finite_filtered,
        segments=tuple(kept_segments),
        design=design,
        a_max=a_max,
        alpha=alpha,
        radial_log_clip_fraction=clip_frac,
    )


def accel_for_mode(
    mode: PreprocessMode | str,
    *,
    raw_g: np.ndarray,
    filtered: FilteredRecording | None = None,
    start_index: int | None = None,
    end_index: int | None = None,
) -> np.ndarray:
    """Select encoder input for a window index range under a preprocessing mode."""
    mode = PreprocessMode(mode)
    raw = np.asarray(raw_g, dtype=np.float64)
    if start_index is None:
        start_index = 0
    if end_index is None:
        end_index = raw.shape[0]
    if mode is PreprocessMode.RAW_XYZ:
        out = raw[start_index:end_index]
        if not np.isfinite(out).all():
            raise ValueError("raw_xyz window contains non-finite samples")
        return np.array(out, dtype=np.float64, copy=True)
    if mode is PreprocessMode.RADIALLOG_WITH_GRAVITY:
        if filtered is None:
            raise ValueError("radiallog_with_gravity requires FilteredRecording")
        sl = slice(start_index, end_index)
        if not bool(np.all(filtered.valid_for_radiallog[sl])):
            raise ValueError(
                "window overlaps filter edge-trim / gap / NaN region; "
                "not valid for radiallog_with_gravity"
            )
        out = filtered.recombined[sl]
        if not np.isfinite(out).all():
            raise ValueError("recombined window contains non-finite samples")
        return np.array(out, dtype=np.float64, copy=True)
    raise ValueError(f"unknown mode {mode!r}")


def window_finite_filtered(
    filtered: FilteredRecording, start_index: int, end_index: int
) -> bool:
    """True iff every sample in ``[start, end)`` has finite filtered outputs."""
    if start_index < 0 or end_index > filtered.finite_filtered.shape[0]:
        return False
    if end_index <= start_index:
        return False
    return bool(np.all(filtered.finite_filtered[start_index:end_index]))


def window_outside_edge_trim(
    filtered: FilteredRecording, start_index: int, end_index: int
) -> bool:
    """True iff the window lies entirely outside the edge-risk trim region."""
    if start_index < 0 or end_index > filtered.outside_edge_trim.shape[0]:
        return False
    if end_index <= start_index:
        return False
    return bool(np.all(filtered.outside_edge_trim[start_index:end_index]))


def eligible_for_training(
    filtered: FilteredRecording, start_index: int, end_index: int
) -> bool:
    """Scientific eligibility for ``radiallog_with_gravity`` training use.

    Rule (explicit — **not** an alias of ``finite_filtered`` alone)
    --------------------------------------------------------------
    A frozen raw protocol window is eligible for radial-log training only if:

    1. ``finite_filtered`` — every sample has finite LP/BP/recombined values
       (window lies inside a continuous filtered segment), **and**
    2. ``outside_edge_trim`` — every sample is outside the documented
       reference-style edge-risk margins (0.5–2.0 s from segment bounds).

    Raw ``raw_xyz`` eligibility remains the frozen window builder only.
    """
    return window_finite_filtered(filtered, start_index, end_index) and window_outside_edge_trim(
        filtered, start_index, end_index
    )


def window_valid_for_radiallog(
    filtered: FilteredRecording,
    start_index: int,
    end_index: int,
    *,
    require_outside_edge_trim: bool = False,
) -> bool:
    """Compatibility wrapper around the named validity predicates.

    Parameters
    ----------
    require_outside_edge_trim
        If True, equivalent to ``eligible_for_training``.
        If False, equivalent to ``window_finite_filtered`` only (exploratory).
    """
    if require_outside_edge_trim:
        return eligible_for_training(filtered, start_index, end_index)
    return window_finite_filtered(filtered, start_index, end_index)


def window_edge_report(
    filtered: FilteredRecording, start_index: int, end_index: int
) -> dict[str, object]:
    """Document how a window sits relative to filter edge-trim zones."""
    sl = slice(start_index, end_index)
    n = end_index - start_index
    finite = filtered.finite_filtered[sl]
    outside = filtered.outside_edge_trim[sl]
    return {
        "n_samples": n,
        "n_finite_filtered": int(np.sum(finite)),
        "n_outside_edge_trim": int(np.sum(outside)),
        "n_inside_edge_trim": int(np.sum(finite & ~outside)),
        "fully_finite_filtered": bool(np.all(finite)),
        "fully_outside_edge_trim": bool(np.all(outside)),
        "edge_trim_s": filtered.design.edge_trim_s,
        "note": (
            "sosfiltfilt filters each continuous segment in full; edge-trim marks "
            "samples near segment boundaries as higher risk of padding artifacts. "
            "NaN/gap splits create many boundaries; some mid-activity windows can "
            "fail strict edge-trim while still having finite filtered values."
        ),
    }


def design_record_dict(design: FilterDesignRecord) -> dict[str, object]:
    return dict(asdict(design))
