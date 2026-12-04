"""Signal helpers vendored from Abhishek (trimmed imports for our extract path)."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import butter, filtfilt


def resize_linear(X, length, axis=1):
    """Resize temporal axis using linear interpolation (channels-last by default).
    X shape: (N, T, C) if axis==1; returns same rank with new T=length.
    """
    t_orig = np.linspace(0.0, 1.0, X.shape[axis], endpoint=True)
    t_new = np.linspace(0.0, 1.0, length, endpoint=True)
    f = interp1d(t_orig, X, kind="linear", axis=axis, assume_sorted=True)
    return f(t_new)


def get_data_content(file_path):
    """Read PAMAP2 .dat file and extract timestamp, label, and hand 16g ACC (x,y,z)."""
    with open(file_path, 'r') as f:
        datContent = [i.strip().split() for i in f.readlines()]
    datContent = np.array(datContent)

    label_idx = 1
    timestamp_idx = 0
    x_idx = 4
    y_idx = 5
    z_idx = 6
    index_to_keep = [timestamp_idx, label_idx, x_idx, y_idx, z_idx]
    datContent = datContent[:, index_to_keep].astype(float)
    datContent = datContent[~np.isnan(datContent).any(axis=1)]
    return datContent  # columns: ts, label, x, y, z (m/s^2)


def butter_bandpass(data, low, high, fs, order):
    nyq = fs / 2.0
    b, a = butter(order, [low / nyq, high / nyq], btype='band')
    return filtfilt(b, a, data, axis=0)


def butter_lowpass(data, cutoff, fs, order):
    """Low-pass Butterworth filter to remove high frequencies (e.g., sensor noise) and preserve only gravity"""
    nyq = fs / 2.0
    b, a = butter(order, cutoff / nyq, btype='low')
    return filtfilt(b, a, data, axis=0)


def butter_highpass(data, cutoff, fs, order):
    """High-pass Butterworth filter to remove low frequencies (e.g., gravity)"""
    nyq = fs / 2.0
    b, a = butter(order, cutoff / nyq, btype='high')
    return filtfilt(b, a, data, axis=0)


def filter_full_signal(acc_g, low, high, fs, order):
    """Zero-phase filter full-length signal to obtain acceleration_filtered and gravity.
    acc_g: in g-units.
    """
    acc_filt = butter_bandpass(acc_g, low, high, fs, order)
    gravity = butter_lowpass(acc_g, low, fs, order)
    return acc_filt, gravity

def log_process_mid_band(data, low, high, fs, order=5, 
                           compression_strength=10.0, 
                           max_reference=5.0,
                           overall_scale=1.0,
                           small_value_boost=1.0):
    """
    Split signal into frequency bands with configurable logarithmic scaling.
    
    Args:
        data: Input signal (T, 3)
        low, high: Frequency band limits
        fs: Sampling frequency
        order: Filter order
        compression_strength: How aggressively to compress large values (higher = more compression)
        max_reference: Reference maximum value for normalization
        overall_scale: Global scaling factor applied after log scaling
        small_value_boost: Multiplier applied before log to boost small values

    Parameter Control Guide:
        compression_strength (default: 10.0)
        Higher values (20.0, 50.0): More aggressive compression of large values
        Lower values (1.0, 5.0): Gentler compression, closer to linear scaling
        Effect: Controls the curvature of the logarithmic compression

        small_value_boost (default: 1.0)
        Higher values (2.0, 5.0): Amplifies small signals before compression
        Lower values (0.5, 0.8): Reduces small signals
        Effect: Makes small movements more visible in the final result

        overall_scale (default: 1.0)
        Higher values (2.0, 3.0): Scales everything up after processing
        Lower values (0.5, 0.8): Scales everything down
        Effect: Global zoom in/out of the final result

        max_reference (default: 5.0)
        Should match the typical maximum values in your data
        Higher values: Allows for larger dynamic range
        Lower values: Compresses the scale more
    """
    low_band = butter_lowpass(data, low, fs, order)
    mid_band = butter_bandpass(data, low, high, fs, order)
    high_band = butter_highpass(data, high, fs, order)

    # --- Configurable radial log scaling ---
    # Fix the bug: use mid_band instead of undefined 'window'
    mags = np.linalg.norm(mid_band, axis=1)                # (T,)
    
    # Apply small value boost before log scaling
    boosted_mags = small_value_boost * mags
    
    # Logarithmic compression with configurable strength
    scaled_r = np.log1p(compression_strength * boosted_mags) / np.log1p(compression_strength * max_reference)
    scaled_r = np.clip(scaled_r, 0.0, 1.0)
    
    # Calculate unit directions (fixed bug)
    directions = np.divide(mid_band, mags[:, None],
                           out=np.zeros_like(mid_band), where=mags[:, None] > 1e-8)

    # Reconstruct with scaled magnitudes
    radial_mid_band = directions * scaled_r[:, None]
    
    # Apply overall scaling
    radial_mid_band = overall_scale * radial_mid_band
    
    # Normalize to [0,1] range
    norm_mid_band = np.clip((radial_mid_band + 1.0) * 0.5, 0, 1)

    
    return low_band + norm_mid_band + high_band


def magnitude_log_scaling(data, compression_strength=10.0, max_reference=5.0, 
                         overall_scale=1.0, small_value_boost=1.0):
    """
    Apply magnitude-preserving logarithmic scaling with configurable parameters.
    
    Args:
        data: Input data (T, 3)
        compression_strength: Higher values compress large magnitudes more aggressively
        max_reference: Reference maximum for normalization (typical max expected value)
        overall_scale: Global scaling factor applied to final result
        small_value_boost: Boost factor for small values before log compression
        
    Returns:
        Scaled data with preserved directions
        
    Examples:
        # More aggressive compression of large values:
        result = magnitude_log_scaling(data, compression_strength=20.0)
        
        # Boost small values while compressing large ones:
        result = magnitude_log_scaling(data, compression_strength=15.0, small_value_boost=2.0)
        
        # Scale everything up after processing:
        result = magnitude_log_scaling(data, overall_scale=2.0)
    """
    # Calculate magnitudes
    mags = np.linalg.norm(data, axis=1, keepdims=True)
    
    # Apply small value boost
    boosted_mags = small_value_boost * mags
    
    # Logarithmic scaling with configurable compression
    scaled_mags = np.log1p(compression_strength * boosted_mags) / np.log1p(compression_strength * max_reference)
    
    # Calculate unit directions
    directions = np.divide(data, mags, out=np.zeros_like(data), where=mags > 1e-8)
    
    # Reconstruct and apply overall scaling
    return overall_scale * directions * scaled_mags