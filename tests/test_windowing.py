"""Tests for timestamp windowing and clip diagnostics."""

from __future__ import annotations

import numpy as np

from crossaxial_snn.windowing import build_activity_windows, clip_fraction


def _recording(n: int = 2000, hz: float = 100.0, activity: int = 4):
    t = np.arange(n, dtype=np.float64) / hz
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
