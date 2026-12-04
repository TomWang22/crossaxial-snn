"""Hand-checked spike metric formulas."""

from __future__ import annotations

import numpy as np

from crossaxial_snn.spike_metrics import (
    compute_spike_metrics,
    moving_spike_rate,
    occupied_cell_count,
    unique_spatial_pixels,
)


def test_hand_checked_spike_counts():
    # 3 planes, T=2, C=1, H=W=2 → 4 neurons per plane, 12 total
    spikes = np.zeros((3, 2, 1, 2, 2), dtype=np.float64)
    spikes[0, 0, 0, 0, 0] = 1
    spikes[0, 1, 0, 0, 0] = 1
    spikes[1, 1, 0, 1, 1] = 1
    metrics = compute_spike_metrics(spikes, sample_rate_hz=100.0)
    assert metrics.total_spikes == 3.0
    assert metrics.spikes_per_timestep == (1.0, 2.0)
    assert metrics.spikes_per_second_per_timestep == (100.0, 200.0)
    assert metrics.n_timesteps == 2
    assert abs(metrics.duration_s - 0.02) < 1e-12
    assert abs(metrics.mean_spikes_per_second - 150.0) < 1e-9
    # 2 of 12 neurons fired
    assert abs(metrics.fraction_neurons_fired - (2.0 / 12.0)) < 1e-12
    assert abs(metrics.mean_spikes_per_neuron_hz - (3.0 / (12.0 * 0.02))) < 1e-9


def test_plane_isolation_and_occupied_cells():
    spikes = np.zeros((3, 1, 1, 2, 2), dtype=np.float64)
    spikes[2, 0, 0, 0, 1] = 1
    xy = compute_spike_metrics(spikes, sample_rate_hz=50.0, plane=0)
    xz = compute_spike_metrics(spikes, sample_rate_hz=50.0, plane=2)
    assert xy.total_spikes == 0.0
    assert xz.total_spikes == 1.0
    frames = np.zeros((3, 1, 4, 4), dtype=np.float64)
    frames[0, 0, 1, 1] = 1
    frames[2, 0, 1, 1] = 1
    frames[2, 0, 2, 2] = 1
    assert occupied_cell_count(frames) == 3
    # Unique spatial collapses time: light same pixel on two timesteps → 1 spatial
    timed = np.zeros((2, 1, 4, 4), dtype=np.float64)
    timed[0, 0, 1, 1] = 1
    timed[1, 0, 1, 1] = 1
    assert occupied_cell_count(timed) == 2
    assert unique_spatial_pixels(timed) == 1


def test_moving_spike_rate_hand_checked():
    counts = np.array([1, 1, 1, 1, 0, 0], dtype=np.float64)
    # window 4 samples @ 100 Hz = 0.04 s; hop 2 samples
    rates = moving_spike_rate(counts, sample_rate_hz=100.0, window_s=0.04, hop_s=0.02)
    assert len(rates) == 2
    assert rates[0].total_spikes == 4.0
    assert abs(rates[0].mean_spikes_per_second - 100.0) < 1e-9
    assert rates[1].total_spikes == 2.0
