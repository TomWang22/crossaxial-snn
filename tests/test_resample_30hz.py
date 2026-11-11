"""100 Hz → 30 Hz anti-aliased resample."""

from __future__ import annotations

import numpy as np

from crossaxial_snn.resample_rate import expected_n_samples, rational_factors, resample_accel


def test_rational_factors_100_to_30() -> None:
    assert rational_factors(100.0, 30.0) == (3, 10)


def test_resample_length_and_finite() -> None:
    t = np.arange(1001) / 100.0
    accel = np.stack([np.sin(2 * np.pi * 1.5 * t), np.zeros_like(t), np.ones_like(t)], axis=1)
    out = resample_accel(accel, source_hz=100.0, target_hz=30.0)
    assert out.shape[1] == 3
    assert out.shape[0] == 301  # 1001 * 3/10
    assert np.isfinite(out).all()


def test_expected_n_samples_30hz_10s() -> None:
    assert expected_n_samples(10.0, 30.0) == 301
