"""Anti-aliased resample helpers for PAMAP2 windows (e.g. 100 Hz → 30 Hz)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import resample_poly


@dataclass(frozen=True)
class ResampleSpec:
    source_hz: float
    target_hz: float
    method: str = "resample_poly"

    @property
    def ratio(self) -> float:
        return float(self.target_hz) / float(self.source_hz)


def rational_factors(source_hz: float, target_hz: float) -> tuple[int, int]:
    """Return (up, down) integers for resample_poly approximating target/source."""
    src = int(round(source_hz))
    tgt = int(round(target_hz))
    if src <= 0 or tgt <= 0:
        raise ValueError(f"rates must be positive; got {source_hz}, {target_hz}")
    g = int(np.gcd(src, tgt))
    return tgt // g, src // g


def resample_accel(
    accel: np.ndarray,
    *,
    source_hz: float = 100.0,
    target_hz: float = 30.0,
) -> np.ndarray:
    """Resample ``(T, 3)`` accel with polyphase anti-aliasing.

    Length becomes ``round(T * target_hz / source_hz)`` via ``resample_poly``.
    """
    accel = np.asarray(accel, dtype=np.float64)
    if accel.ndim != 2 or accel.shape[1] != 3:
        raise ValueError(f"accel must have shape (T, 3); got {accel.shape}")
    if np.isnan(accel).any() or np.isinf(accel).any():
        raise ValueError("accel must be finite")
    if abs(source_hz - target_hz) < 1e-12:
        return accel.copy()
    up, down = rational_factors(source_hz, target_hz)
    cols = [resample_poly(accel[:, i], up, down) for i in range(3)]
    out = np.stack(cols, axis=1)
    if np.isnan(out).any() or np.isinf(out).any():
        raise ValueError("resample produced non-finite values")
    return out


def expected_n_samples(window_s: float, target_hz: float) -> int:
    """Inclusive-style count used for PAMAP2 10 s @ 100 Hz → 1001.

    For non-100 Hz targets use ``round(window_s * target_hz) + 1`` to mirror
    the native endpoint-inclusive convention when window_s * hz is integer.
    """
    return int(round(window_s * float(target_hz))) + 1


__all__ = [
    "ResampleSpec",
    "expected_n_samples",
    "rational_factors",
    "resample_accel",
]
