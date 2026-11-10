"""MHEALTH filters from Abhishek's 4 November 2026 email attachment.

The three filter functions below preserve the supplied Butterworth b/a
design, filtfilt defaults and axis=0. Source attachment SHA-256 is
f756485ab223e11d148ddcdd97d3edeee4240d300a4c92836ed6ba334c8aa27d.
Radial-log follows the separate partial function emailed on 2 November,
before its image-rendering call. The shared event encoder performs rendering.
"""

import numpy as np
from scipy.signal import butter, filtfilt

LOW_HZ = 0.5
HIGH_HZ = 12.0
FILTER_ORDER = 4
RADIAL_ALPHA = 10.0
RADIAL_A_MAX = 5.0
RADIAL_EPSILON = 1e-8


def butter_bandpass(data, low, high, fs, order):
    nyq = fs / 2.0
    b, a = butter(order, [low / nyq, high / nyq], btype='band')
    return filtfilt(b, a, data, axis=0)


def butter_lowpass(data, cutoff, fs, order):
    nyq = fs / 2.0
    b, a = butter(order, cutoff / nyq, btype='low')
    return filtfilt(b, a, data, axis=0)


def filter_full_signal(acc_g, low, high, fs, order):
    """Return band-pass and low-pass components of a full recording in g."""
    acc_filt = butter_bandpass(acc_g, low, high, fs, order)
    gravity = butter_lowpass(acc_g, low, fs, order)
    return acc_filt, gravity


def filter_mhealth_recording(acceleration_g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Filter one participant at 50 Hz before trimming and windowing.

    Non-finite input is rejected because filtfilt would propagate it across
    the recording. No interpolation, resampling or radial-log is performed.
    The low-pass stream estimates slow orientation/gravity components and
    may also include slow body motion.
    """
    if acceleration_g.ndim != 2 or acceleration_g.shape[1] != 3:
        raise ValueError("MHEALTH filtering requires a (T, 3) acceleration array")
    if not np.isfinite(acceleration_g).all():
        raise ValueError("MHEALTH filtering requires finite XYZ throughout the recording")
    # The order-4 band-pass has 9 b/a coefficients; filtfilt defaults to padlen=27.
    if len(acceleration_g) <= 27:
        raise ValueError("MHEALTH filtering requires more than 27 samples")
    bandpass, lowpass = filter_full_signal(acceleration_g, LOW_HZ, HIGH_HZ, 50, FILTER_ORDER)
    if not np.isfinite(bandpass).all() or not np.isfinite(lowpass).all():
        raise ValueError("MHEALTH filters produced non-finite output")
    return bandpass, lowpass


def radial_log_with_gravity(
    bandpass_g: np.ndarray, lowpass_g: np.ndarray,
) -> np.ndarray:
    """Return the advisor's transformed coordinates before rasterization.

    For each XYZ sample, compress its band-pass magnitude with
    log1p(10*r)/log1p(10*5), clipped to [0, 1]. Preserve direction when
    r > 1e-8, then add the low-pass vector. Inputs are in g, but the radial
    part is normalized, so the output is the advisor's encoder coordinate
    convention, not a calibrated acceleration measurement. No extra
    normalization, coordinate clipping, input gain or history is applied.
    """
    bandpass = np.asarray(bandpass_g, dtype=np.float64)
    lowpass = np.asarray(lowpass_g, dtype=np.float64)
    if bandpass.ndim != 2 or bandpass.shape[1] != 3 or lowpass.shape != bandpass.shape:
        raise ValueError("Radial-log requires matching (T, 3) band-pass and low-pass arrays")
    if not np.isfinite(bandpass).all() or not np.isfinite(lowpass).all():
        raise ValueError("Radial-log requires finite band-pass and low-pass samples")
    magnitudes = np.linalg.norm(bandpass, axis=1)
    if not np.isfinite(magnitudes).all():
        raise ValueError("Radial-log magnitudes exceed the supported numerical range")
    scaled_radius = np.log1p(RADIAL_ALPHA * magnitudes) / np.log1p(RADIAL_ALPHA * RADIAL_A_MAX)
    scaled_radius = np.clip(scaled_radius, 0.0, 1.0)
    directions = np.divide(
        bandpass, magnitudes[:, None],
        out=np.zeros_like(bandpass), where=magnitudes[:, None] > RADIAL_EPSILON,
    )
    return directions * scaled_radius[:, None] + lowpass
