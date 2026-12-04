"""Tests for timestamp windowing and clip diagnostics."""

from __future__ import annotations

import numpy as np

from crossaxial_snn.windowing import (
    _window_grid_starts,
    build_activity_windows,
    clip_fraction,
    fill_short_nans,
    fill_short_nans_within_activity,
)


def _recording(n: int = 2000, hz: float = 100.0, activity: int = 4, t0: float = 0.0):
    t = t0 + np.arange(n, dtype=np.float64) / hz
    y = np.full(n, activity, dtype=np.int64)
    a = np.zeros((n, 3), dtype=np.float64)
    a[:, 0] = 1.0
    return t, y, a


def test_keeps_pure_finite_windows():
    t, y, a = _recording()
    report = build_activity_windows(
        t, y, a, window_s=10.0, hop_s=5.0, allowed_activity_ids=(4,)
    )
    assert len(report.kept) >= 1
    assert report.rejected_nan == 0
    assert report.rejected_mixed_label == 0
    for w in report.kept:
        assert w.activity_id == 4
        assert w.n_samples > 900


def test_rejects_nan_in_accel():
    t, y, a = _recording()
    a[50, 1] = np.nan
    # Force a window that includes index 50: start near 0.
    report = build_activity_windows(
        t, y, a, window_s=10.0, hop_s=10.0, allowed_activity_ids=(4,)
    )
    assert report.rejected_nan >= 1


def test_rejects_mixed_and_transient():
    t, y, a = _recording()
    y[100:1100] = 0
    y[1100:] = 4
    report = build_activity_windows(
        t, y, a, window_s=10.0, hop_s=5.0, allowed_activity_ids=(4,)
    )
    assert report.rejected_transient >= 1 or report.rejected_mixed_label >= 1


def test_clip_fraction():
    a = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=np.float64)
    assert abs(clip_fraction(a, 2.5) - (1.0 / 6.0)) < 1e-12


def test_float_safe_grid_avoids_iterative_ulp_drift():
    t_min = 5.89
    hop = 5.0
    k = 331
    iterative = t_min
    for _ in range(k):
        iterative += hop
    multiply = float(t_min + k * hop)
    assert iterative < multiply
    assert abs(multiply - 1660.89) < 1e-12
    starts = _window_grid_starts(
        t_min, t_min + k * hop + 10.0, window_s=10.0, hop_s=hop, duration_tolerance_s=0.05
    )
    assert float(starts[k]) == multiply


def test_ulp_endpoint_exclusion_regression_subject106_style():
    """Reproduce the subject-106 one-ULP closed-interval miss; float-safe keeps T=1001."""
    t_min = 5.89
    hz = 100.0
    n = 200_000
    t = t_min + np.arange(n, dtype=np.float64) / hz
    y = np.full(n, 12, dtype=np.int64)
    a = np.ones((n, 3), dtype=np.float64)

    # Legacy iterative hop (the bug): endpoint sample excluded near 1660.89.
    start = t_min
    target_k = 331
    for _ in range(target_k):
        start += 5.0
    assert start == 1660.8899999999999
    left = int(np.searchsorted(t, start, side="left"))
    right_bug = int(np.searchsorted(t, start + 10.0, side="right"))
    assert right_bug - left == 1000
    assert abs(float(t[right_bug]) - (float(t[left]) + 10.0)) < 1e-9

    report = build_activity_windows(
        t,
        y,
        a,
        window_s=10.0,
        hop_s=5.0,
        allowed_activity_ids=(12,),
        require_n_samples=1001,
        nominal_span_tol_s=1e-9,
        max_adjacent_gap_s=0.0100001,
    )
    # Window whose first sample is 1660.89 must be present at T=1001.
    hit = [w for w in report.kept if abs(w.start_time_s - 1660.89) < 1e-9]
    assert len(hit) == 1
    assert hit[0].n_samples == 1001
    assert abs(hit[0].duration_s - 10.0) < 1e-9
    assert hit[0].end_index - hit[0].start_index == 1001


def test_require_n_samples_rejects_genuine_missing_endpoint():
    t, y, a = _recording(n=2000, hz=100.0, t0=0.0)
    # Drop the sample that would complete [0, 10] inclusive → 1000 samples.
    mask = np.ones(t.shape[0], dtype=bool)
    # Remove timestamp 10.00
    drop = int(np.searchsorted(t, 10.0, side="left"))
    assert abs(t[drop] - 10.0) < 1e-12
    mask[drop] = False
    t2, y2, a2 = t[mask], y[mask], a[mask]
    report = build_activity_windows(
        t2,
        y2,
        a2,
        window_s=10.0,
        hop_s=10.0,
        allowed_activity_ids=(4,),
        require_n_samples=1001,
        duration_tolerance_s=0.05,
    )
    # First grid window should be rejected for sample count (not fabricated).
    assert report.rejected_sample_count >= 1
    assert all(w.n_samples == 1001 for w in report.kept)


def test_rejects_large_internal_gap():
    # Uniform 100 Hz grid with one internal 50 ms hole, still 1001 samples in
    # [0, 10.04] closed interval after the shift — gap gate must reject.
    t = np.arange(0.0, 20.0, 0.01, dtype=np.float64)
    t = t.copy()
    t[500:] += 0.04
    y = np.full(t.shape[0], 4, dtype=np.int64)
    a = np.ones((t.shape[0], 3), dtype=np.float64)
    report = build_activity_windows(
        t,
        y,
        a,
        window_s=10.04,
        hop_s=20.0,
        allowed_activity_ids=(4,),
        require_n_samples=1001,
        max_adjacent_gap_s=0.015,
        duration_tolerance_s=0.05,
        nominal_span_tol_s=0.05,
    )
    assert report.rejected_gap >= 1
    assert report.kept == ()


def test_rejects_activity_boundary_extension():
    t, y, a = _recording(n=2500, hz=100.0)
    # Activity changes at sample 1000 (t=10.0); window [0,10] would be pure if
    # endpoint at 10.0 is activity 4, but make samples from 999 onward activity 12
    # so any attempt to include the endpoint mixes labels.
    y = y.copy()
    y[999:] = 12
    report = build_activity_windows(
        t,
        y,
        a,
        window_s=10.0,
        hop_s=10.0,
        allowed_activity_ids=(4, 12),
        require_n_samples=1001,
    )
    # The [0,10] candidate spanning the boundary must be mixed/rejected.
    assert report.rejected_mixed_label >= 1
    for w in report.kept:
        assert w.start_index >= 999 or w.end_index <= 999


def test_fill_short_nans_reconnects_small_gap():
    a = np.ones((20, 3), dtype=np.float64)
    a[5:8, :] = np.nan  # 3-sample gap
    filled, st = fill_short_nans(a, max_gap_samples=3)
    assert st["n_filled"] == 9  # 3 samples × 3 axes
    assert np.isfinite(filled[5:8]).all()
    # Gap longer than cap stays
    a2 = np.ones((20, 3), dtype=np.float64)
    a2[5:10, :] = np.nan
    filled2, st2 = fill_short_nans(a2, max_gap_samples=3)
    assert st2["n_filled"] == 0
    assert np.isnan(filled2[5:10]).all()


def test_fill_short_nans_does_not_cross_activity():
    a = np.ones((30, 3), dtype=np.float64)
    y = np.concatenate([np.full(15, 4), np.full(15, 12)]).astype(np.int64)
    # Gap straddling the activity boundary (indices 13..16)
    a[13:17, :] = np.nan
    filled, _ = fill_short_nans_within_activity(a, y, max_gap_samples=10)
    # Within each run the edge gaps have only one finite side → stay NaN
    assert np.isnan(filled[13:15]).all()
    assert np.isnan(filled[15:17]).all()
    # Interior short gap inside one activity does fill
    a3 = np.ones((30, 3), dtype=np.float64)
    a3[5:7, :] = np.nan
    filled3, st3 = fill_short_nans_within_activity(a3, y, max_gap_samples=5)
    assert st3["n_filled"] == 6
    assert np.isfinite(filled3[5:7]).all()
