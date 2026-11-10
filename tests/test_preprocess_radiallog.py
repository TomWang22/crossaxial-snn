"""Tests for local radial-log / Butterworth preprocessing (no subject 102)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from crossaxial_snn.datasets.pamap2 import (
    STANDARD_GRAVITY_MS2,
    load_pamap2_protocol,
    load_subject_dat,
    ms2_to_g,
)
from crossaxial_snn.encoder import G_MAX, IMAGE_SIZE, encode_window
from crossaxial_snn.events_to_frames import events_to_occupancy_frames
from crossaxial_snn.preprocess_radiallog import (
    DEFAULT_A_MAX,
    DEFAULT_ALPHA,
    PreprocessMode,
    accel_for_mode,
    butter_bandpass_local,
    butter_lowpass_local,
    eligible_for_training,
    estimate_sample_rate_hz,
    filter_recording,
    radial_log_scale_bandpass,
    recombine_radiallog_with_gravity,
    split_continuous_segments,
    window_edge_report,
    window_finite_filtered,
    window_outside_edge_trim,
    window_valid_for_radiallog,
)
from crossaxial_snn.spike_metrics import (
    occupied_cell_count,
    plane_occupancy_report,
    unique_spatial_pixels,
)
from crossaxial_snn.windowing import clip_fraction

REPO = Path(__file__).resolve().parents[1]
REAL_ROOT = REPO / "data" / "raw" / "pamap2" / "PAMAP2_Dataset"
SEALED = 102


def test_radial_log_matches_supplied_formula_exactly():
    rng = np.random.default_rng(0)
    bp = rng.normal(scale=0.3, size=(64, 3))
    bp[0] = 0.0  # zero vector
    a_max, alpha = DEFAULT_A_MAX, DEFAULT_ALPHA
    mags = np.linalg.norm(bp, axis=1)
    scaled_r = np.clip(np.log1p(alpha * mags) / np.log1p(alpha * a_max), 0.0, 1.0)
    directions = np.divide(
        bp, mags[:, None], out=np.zeros_like(bp), where=mags[:, None] > 1e-8
    )
    expected = directions * scaled_r[:, None]
    got, _ = radial_log_scale_bandpass(bp, a_max=a_max, alpha=alpha)
    assert np.allclose(got, expected)
    assert np.allclose(got[0], 0.0)


def test_radial_log_preserves_direction_before_recombination():
    bp = np.array([[3.0, 0.0, 0.0], [0.0, -2.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float64)
    radial, _ = radial_log_scale_bandpass(bp)
    for i in range(len(bp)):
        if np.linalg.norm(bp[i]) < 1e-8:
            continue
        # Unit direction of radial equals unit direction of bandpass
        d_bp = bp[i] / np.linalg.norm(bp[i])
        d_r = radial[i] / np.linalg.norm(radial[i])
        assert np.allclose(d_bp, d_r, atol=1e-10)


def test_zero_vector_radial_log_safe():
    bp = np.zeros((5, 3))
    radial, stats = radial_log_scale_bandpass(bp)
    assert np.allclose(radial, 0.0)
    assert stats["zero_vector_fraction"] == 1.0
    low = np.array([[0.0, 0.0, 1.0]] * 5, dtype=np.float64)
    full, _, _ = recombine_radiallog_with_gravity(bp, low)
    assert np.allclose(full, low)


def test_lowpass_attenuates_high_frequency_tone():
    fs = 100.0
    t = np.arange(0, 10.0, 1.0 / fs)
    # 5 Hz tone (above 0.5 Hz LP cutoff) on X; DC on Z
    x = np.stack(
        [np.sin(2 * np.pi * 5.0 * t), np.zeros_like(t), np.ones_like(t)],
        axis=1,
    )
    lp = butter_lowpass_local(x, 0.5, fs, order=6)
    # Interior (avoid filtfilt edges): 5 Hz should be strongly attenuated
    interior = slice(200, -200)
    assert float(np.std(lp[interior, 0])) < 0.05 * float(np.std(x[interior, 0]))
    assert np.allclose(lp[interior, 2], 1.0, atol=0.05)


def test_bandpass_passes_mid_band_rejects_dc_and_high():
    fs = 100.0
    t = np.arange(0, 20.0, 1.0 / fs)
    sig = (
        2.0  # DC
        + 1.0 * np.sin(2 * np.pi * 2.0 * t)  # in-band
        + 1.0 * np.sin(2 * np.pi * 40.0 * t)  # above 12 Hz
    )
    x = np.stack([sig, np.zeros_like(t), np.zeros_like(t)], axis=1)
    bp = butter_bandpass_local(x, 0.5, 12.0, fs, order=6)
    interior = slice(400, -400)
    # Mean near 0 (DC removed)
    assert abs(float(np.mean(bp[interior, 0]))) < 0.1
    # In-band energy remains
    assert float(np.std(bp[interior, 0])) > 0.3


def test_split_does_not_bridge_nan_or_gap():
    fs = 100.0
    t = np.arange(0, 3.0, 1.0 / fs)
    a = np.zeros((t.size, 3))
    a[50] = np.nan
    # Large gap by corrupting timestamps mid-run
    t2 = t.copy()
    t2[200:] = t[200:] + 1.0  # +1 s jump
    segs = split_continuous_segments(t2, a)
    # NaN at 50 and gap at 200 should create multiple segments; none include NaN
    for s in segs:
        assert np.isfinite(a[s.start_index : s.end_index]).all()
        assert s.end_index <= 50 or s.start_index >= 51
    assert any(s.end_index <= 50 for s in segs)
    assert any(s.start_index >= 200 for s in segs) or any(
        s.start_index >= 51 and s.end_index <= 200 for s in segs
    )


def test_modes_raw_unchanged_radiallog_differs():
    fs = 100.0
    t = np.arange(0, 30.0, 1.0 / fs)
    raw = np.stack(
        [
            0.1 * np.sin(2 * np.pi * 1.5 * t),
            0.2 * np.cos(2 * np.pi * 1.5 * t),
            1.0 + 0.05 * np.sin(2 * np.pi * 0.2 * t),
        ],
        axis=1,
    )
    filtered = filter_recording(t, raw)
    # Mid window away from edges
    start, end = 500, 1500
    assert window_valid_for_radiallog(filtered, start, end)
    raw_w = accel_for_mode(PreprocessMode.RAW_XYZ, raw_g=raw, start_index=start, end_index=end)
    rl_w = accel_for_mode(
        PreprocessMode.RADIALLOG_WITH_GRAVITY,
        raw_g=raw,
        filtered=filtered,
        start_index=start,
        end_index=end,
    )
    assert np.allclose(raw_w, raw[start:end])
    assert not np.allclose(rl_w, raw_w)
    assert np.isfinite(rl_w).all()


def test_encoder_g_max_unchanged_both_modes():
    fs = 100.0
    t = np.arange(0, 12.0, 1.0 / fs)
    raw = np.zeros((t.size, 3))
    raw[:, 2] = 1.0
    raw[:, 0] = 0.5 * np.sin(2 * np.pi * 2.0 * t)
    filtered = filter_recording(t, raw)
    start, end = 300, 300 + 1000
    for mode in (PreprocessMode.RAW_XYZ, PreprocessMode.RADIALLOG_WITH_GRAVITY):
        accel = accel_for_mode(
            mode, raw_g=raw, filtered=filtered, start_index=start, end_index=end
        )
        events = encode_window(accel)
        xy, yz, xz = events_to_occupancy_frames(events, accel.shape[0])
        assert xy.shape[-2:] == (IMAGE_SIZE, IMAGE_SIZE)
        assert clip_fraction(accel, G_MAX) >= 0.0


def test_ms2_units_still_via_loader_helper():
    assert abs(float(ms2_to_g(STANDARD_GRAVITY_MS2)) - 1.0) < 1e-12


def test_estimate_sample_rate_near_nominal():
    t = np.arange(0, 5.0, 0.01)
    assert abs(estimate_sample_rate_hz(t) - 100.0) < 1e-6


def test_occupancy_time_cells_vs_unique_spatial_definitions():
    # Two timesteps, same pixel lit twice → time_cells=2, unique_spatial=1
    frames = np.zeros((2, 1, 4, 4), dtype=np.uint8)
    frames[0, 0, 1, 1] = 1
    frames[1, 0, 1, 1] = 1
    assert occupied_cell_count(frames) == 2
    assert unique_spatial_pixels(frames) == 1
    # Distinct pixels same timestep
    frames2 = np.zeros((1, 1, 4, 4), dtype=np.uint8)
    frames2[0, 0, 0, 0] = 1
    frames2[0, 0, 0, 1] = 1
    assert occupied_cell_count(frames2) == 2
    assert unique_spatial_pixels(frames2) == 2
    rep = plane_occupancy_report(frames, frames, frames2)
    assert rep["occupied_time_cells"]["xy"] == 2
    assert rep["unique_spatial_pixels"]["xy"] == 1
    assert rep["occupied_time_cells"]["total"] == 2 + 2 + 2
    assert rep["unique_spatial_pixels"]["total"] == 1 + 1 + 2


def test_eligible_for_training_is_not_alias_of_finite_filtered():
    fs = 100.0
    t = np.arange(0, 40.0, 1.0 / fs)
    raw = np.zeros((t.size, 3))
    raw[:, 2] = 1.0
    raw[:, 0] = 0.4 * np.sin(2 * np.pi * 2.0 * t)
    filtered = filter_recording(t, raw)
    # Near start: finite after filter, but inside edge trim
    near = (50, 1050)
    assert window_finite_filtered(filtered, *near)
    assert not window_outside_edge_trim(filtered, *near)
    assert not eligible_for_training(filtered, *near)
    # Deep interior: eligible
    mid = (1000, 2000)
    assert window_finite_filtered(filtered, *mid)
    assert window_outside_edge_trim(filtered, *mid)
    assert eligible_for_training(filtered, *mid)
    # Compatibility flags
    assert window_valid_for_radiallog(filtered, *near) is True
    assert window_valid_for_radiallog(filtered, *near, require_outside_edge_trim=True) is False


@pytest.mark.skipif(not REAL_ROOT.is_dir(), reason="PAMAP2 Protocol data not extracted")
def test_real_subject101_window_no_102_leakage_and_raw_regression():
    ds = load_pamap2_protocol(REAL_ROOT, subject_ids=(101,), window_s=10.0, hop_s=5.0)
    assert all(r.subject_id == 101 for r in ds.recordings)
    assert all(w.subject_id == 101 for w in ds.windows)
    assert SEALED not in {r.subject_id for r in ds.recordings}

    rec = load_subject_dat(REAL_ROOT / "Protocol" / "subject101.dat")
    assert rec.sensor.xyz_columns() == (21, 22, 23)
    filtered = filter_recording(rec.timestamps_s, rec.acceleration_g)

    exploratory_t0 = 2373.38
    primary_t0 = 2388.38
    by_t = {
        w.slice.start_time_s: w
        for w in ds.windows
        if w.activity_id == 4
        and (
            abs(w.slice.start_time_s - exploratory_t0) < 0.02
            or abs(w.slice.start_time_s - primary_t0) < 0.02
        )
    }
    assert any(abs(t - exploratory_t0) < 0.02 for t in by_t)
    assert any(abs(t - primary_t0) < 0.02 for t in by_t)
    w_ex = next(w for t, w in by_t.items() if abs(t - exploratory_t0) < 0.02)
    w_pr = next(w for t, w in by_t.items() if abs(t - primary_t0) < 0.02)

    assert np.allclose(
        w_pr.acceleration_g,
        rec.acceleration_g[w_pr.slice.start_index : w_pr.slice.end_index],
    )
    edge_ex = window_edge_report(
        filtered, w_ex.slice.start_index, w_ex.slice.end_index
    )
    assert edge_ex["fully_finite_filtered"] is True
    assert edge_ex["n_inside_edge_trim"] > 0
    assert not eligible_for_training(
        filtered, w_ex.slice.start_index, w_ex.slice.end_index
    )
    assert eligible_for_training(
        filtered, w_pr.slice.start_index, w_pr.slice.end_index
    )

    raw_w = accel_for_mode(
        PreprocessMode.RAW_XYZ,
        raw_g=rec.acceleration_g,
        start_index=w_pr.slice.start_index,
        end_index=w_pr.slice.end_index,
    )
    rl_w = accel_for_mode(
        PreprocessMode.RADIALLOG_WITH_GRAVITY,
        raw_g=rec.acceleration_g,
        filtered=filtered,
        start_index=w_pr.slice.start_index,
        end_index=w_pr.slice.end_index,
    )
    assert not np.allclose(rl_w, raw_w)
    events = encode_window(rl_w)
    xy, yz, xz = events_to_occupancy_frames(events, rl_w.shape[0])
    rep = plane_occupancy_report(xy, yz, xz)
    assert rep["occupied_time_cells"]["total"] == (
        occupied_cell_count(xy) + occupied_cell_count(yz) + occupied_cell_count(xz)
    )
    assert rep["unique_spatial_pixels"]["xy"] == unique_spatial_pixels(xy)
    assert rep["occupied_time_cells"]["total"] >= rep["unique_spatial_pixels"]["total"]

    n_raw = len(ds.windows)
    n_finite = sum(
        1
        for win in ds.windows
        if window_finite_filtered(filtered, win.slice.start_index, win.slice.end_index)
    )
    n_elig = sum(
        1
        for win in ds.windows
        if eligible_for_training(filtered, win.slice.start_index, win.slice.end_index)
    )
    assert n_elig < n_finite <= n_raw
