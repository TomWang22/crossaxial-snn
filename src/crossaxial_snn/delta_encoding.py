"""Per-axis delta events for the UCI HAR baseline.

This is not the cross-axial trajectory encoder. It does not change that
encoder or the ±2.5 g pixel map. Each axis is its own stream.
"""

from __future__ import annotations

import numpy as np

from crossaxial_snn.encoder import EVENT_DTYPE, PolarityON, g_to_pixel

DELTA_EVENT_ROW = 112
DELTA_STREAM_NAMES = ("X", "Y", "Z")


def encode_delta_window(accel_g: np.ndarray, threshold_g: float) -> np.ndarray:
    """Emit one ON event per axis when the absolute step reaches the threshold.

    Sample 0 emits nothing. At sample ``t >= 1``, axis ``a`` emits when
    ``abs(g[t, a] - g[t - 1, a]) >= threshold_g``. The column is the current
    sample mapped with the existing ±2.5 g rule. The row is fixed at 112.
    Plane ids 0, 1, and 2 are the X, Y, and Z streams.
    """
    signal = np.asarray(accel_g)
    if signal.ndim != 2 or signal.shape[1] != len(DELTA_STREAM_NAMES):
        raise ValueError("delta input must have shape (T, 3) in g")
    if not np.isfinite(signal).all():
        raise ValueError("delta input contains a non-finite value")
    if threshold_g <= 0:
        raise ValueError("delta threshold must be positive")
    events = []
    for time_index in range(1, signal.shape[0]):
        for axis in range(3):
            step = float(signal[time_index, axis] - signal[time_index - 1, axis])
            if abs(step) < float(threshold_g):
                continue
            events.append(
                (
                    time_index,
                    int(g_to_pixel(float(signal[time_index, axis]))),
                    DELTA_EVENT_ROW,
                    axis,
                    PolarityON,
                )
            )
    return np.array(events, dtype=EVENT_DTYPE)
