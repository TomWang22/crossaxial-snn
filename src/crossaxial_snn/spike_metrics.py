"""Internal LIF spike-rate metrics (not encoder events, not logits).

Counting conventions
--------------------
- A *spike* is a spatial unit value ``> 0`` in the LIF spike tensor
  ``(planes, T, C, H, W)`` or batched ``(B, planes, T, C, H, W)``.
- Logits and readout activations are never counted as spikes.
- Spike count per timestep: sum over neurons (one stream or all streams).
- Total network spikes per second over an interval:
  ``total_spikes / duration_s`` where ``duration_s = n_timesteps / sample_rate_hz``.
- Mean firing rate per neuron (Hz):
  ``total_spikes / (n_neurons * duration_s)``.
- ``spikes_per_second_per_timestep[t]`` is ``count_t * sample_rate_hz``
  (instantaneous rate if that single bin were sustained for one second).
- ``fraction_neurons_fired`` is the fraction of units that spiked at least
  once in the window (OR over time).
- Encoder raw-event count and occupied-cell count are separate *input*
  metrics, not spike metrics.

Membrane / window semantics
---------------------------
``CrossAxialThreeBranch`` resets LIF membrane state at the start of each
forward (``U[-1] = 0``). Metrics on independently forwarded windows are
**per-window, reset-state** results. Do not present rates across such
windows as continuous-state results. ``moving_spike_rate`` operates on a
1-D spike-count series; continuous-state interpretation requires that
series to come from a continuous membrane run.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

import numpy as np


PLANE_NAMES: tuple[str, ...] = ("XY", "YZ", "XZ")


@dataclass(frozen=True)
class SpikeWindowMetrics:
    """Spike statistics for one window (optionally one plane or all planes)."""

    total_spikes: float
    spikes_per_timestep: tuple[float, ...]
    spikes_per_second_per_timestep: tuple[float, ...]
    mean_spikes_per_second: float
    mean_spikes_per_neuron_hz: float
    fraction_neurons_fired: float
    n_neurons: int
    n_timesteps: int
    duration_s: float
    sample_rate_hz: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class InputEventMetrics:
    """Encoder-side input metrics (not LIF spikes)."""

    raw_event_count: int
    occupied_cell_count: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class MovingSpikeRate:
    """One hop of a moving analysis window over a spike-count time series."""

    start_index: int
    end_index: int
    start_time_s: float
    end_time_s: float
    total_spikes: float
    mean_spikes_per_second: float


def _as_planes_t_c_h_w(spikes: np.ndarray) -> np.ndarray:
    arr = np.asarray(spikes)
    if arr.ndim == 5:
        return arr
    if arr.ndim == 6 and arr.shape[0] == 1:
        return arr[0]
    raise ValueError(
        f"spikes must be (3,T,C,H,W) or (1,3,T,C,H,W); got shape {arr.shape}"
    )


def compute_spike_metrics(
    spikes: np.ndarray,
    *,
    sample_rate_hz: float,
    plane: int | None = None,
) -> SpikeWindowMetrics:
    """Compute LIF spike metrics for all planes or one plane index."""
    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive")
    arr = _as_planes_t_c_h_w(spikes)
    if arr.shape[0] != 3:
        raise ValueError(f"expected 3 planes; got {arr.shape[0]}")
    if plane is None:
        selected = arr
    else:
        selected = arr[plane : plane + 1]
    n_planes, n_t, channels, height, width = selected.shape
    n_neurons = int(n_planes * channels * height * width)
    per_t = selected.reshape(n_planes, n_t, -1).sum(axis=(0, 2)).astype(np.float64)
    total = float(per_t.sum())
    duration_s = float(n_t) / float(sample_rate_hz)
    rate_t = per_t * float(sample_rate_hz)
    # (P, T, C, H, W) -> (neurons, T) so OR-over-time is per unit.
    per_neuron_t = np.moveaxis(selected, 1, -1).reshape(n_neurons, n_t)
    fired = per_neuron_t.sum(axis=1) > 0
    fraction = float(fired.mean()) if n_neurons else 0.0
    mean_hz = (total / (n_neurons * duration_s)) if n_neurons and duration_s > 0 else 0.0
    return SpikeWindowMetrics(
        total_spikes=total,
        spikes_per_timestep=tuple(float(v) for v in per_t),
        spikes_per_second_per_timestep=tuple(float(v) for v in rate_t),
        mean_spikes_per_second=float(total / duration_s) if duration_s > 0 else 0.0,
        mean_spikes_per_neuron_hz=float(mean_hz),
        fraction_neurons_fired=fraction,
        n_neurons=n_neurons,
        n_timesteps=int(n_t),
        duration_s=duration_s,
        sample_rate_hz=float(sample_rate_hz),
    )


def compute_plane_spike_metrics(
    spikes: np.ndarray,
    *,
    sample_rate_hz: float,
) -> dict[str, SpikeWindowMetrics]:
    arr = _as_planes_t_c_h_w(spikes)
    out: dict[str, SpikeWindowMetrics] = {
        name: compute_spike_metrics(arr, sample_rate_hz=sample_rate_hz, plane=i)
        for i, name in enumerate(PLANE_NAMES)
    }
    out["all"] = compute_spike_metrics(arr, sample_rate_hz=sample_rate_hz, plane=None)
    return out


def occupied_cell_count(frames: np.ndarray) -> int:
    """Count active ``(t, row, col)`` cells in ``(T,1,H,W)`` or ``(T,H,W)``.

    This is the **time-indexed** occupancy mass: after binarizing each
    timestep, sum over ``(t, row, col)``. Alias name in reports:
    ``occupied_time_cells``.
    """
    arr = np.asarray(frames)
    if arr.ndim == 4 and arr.shape[1] == 1:
        binary = arr[:, 0] > 0
    elif arr.ndim == 3:
        binary = arr > 0
    else:
        raise ValueError(f"unexpected frame shape {arr.shape}")
    return int(binary.sum())


def unique_spatial_pixels(frames: np.ndarray) -> int:
    """Count distinct ``(row, col)`` visited in any timestep.

    Collapses time with OR, then sums spatial pixels. Not interchangeable
    with ``occupied_cell_count`` / ``occupied_time_cells``.
    """
    arr = np.asarray(frames)
    if arr.ndim == 4 and arr.shape[1] == 1:
        binary = arr[:, 0] > 0
    elif arr.ndim == 3:
        binary = arr > 0
    else:
        raise ValueError(f"unexpected frame shape {arr.shape}")
    return int(np.any(binary, axis=0).sum())


def plane_occupancy_report(
    xy: np.ndarray, yz: np.ndarray, xz: np.ndarray
) -> dict[str, object]:
    """Both occupancy definitions for three SNN input planes."""
    planes = {"xy": xy, "yz": yz, "xz": xz}
    time_cells = {name: occupied_cell_count(f) for name, f in planes.items()}
    spatial = {name: unique_spatial_pixels(f) for name, f in planes.items()}
    return {
        "occupied_time_cells": {
            **time_cells,
            "total": int(sum(time_cells.values())),
            "definition": (
                "sum over planes of active (timestep, row, column) after "
                "binary OR within each timestep; matches occupied_cell_count"
            ),
        },
        "unique_spatial_pixels": {
            **spatial,
            "total": int(sum(spatial.values())),
            "definition": (
                "sum over planes of distinct (row, column) visited across "
                "any timestep (OR over time)"
            ),
        },
    }


def moving_spike_rate(
    spikes_per_timestep: np.ndarray,
    *,
    sample_rate_hz: float,
    window_s: float = 10.0,
    hop_s: float = 1.0,
) -> tuple[MovingSpikeRate, ...]:
    """Moving sum of per-timestep spike counts over a wall-clock window."""
    counts = np.asarray(spikes_per_timestep, dtype=np.float64)
    if counts.ndim != 1:
        raise ValueError("spikes_per_timestep must be 1-D")
    if sample_rate_hz <= 0 or window_s <= 0 or hop_s <= 0:
        raise ValueError("rates and window lengths must be positive")
    win = max(1, int(round(window_s * sample_rate_hz)))
    hop = max(1, int(round(hop_s * sample_rate_hz)))
    out: list[MovingSpikeRate] = []
    start = 0
    while start + win <= counts.size:
        end = start + win
        total = float(counts[start:end].sum())
        duration = win / sample_rate_hz
        out.append(
            MovingSpikeRate(
                start_index=start,
                end_index=end,
                start_time_s=start / sample_rate_hz,
                end_time_s=end / sample_rate_hz,
                total_spikes=total,
                mean_spikes_per_second=total / duration,
            )
        )
        start += hop
    return tuple(out)


def metrics_to_jsonable(
    plane_metrics: Mapping[str, SpikeWindowMetrics],
    input_metrics: InputEventMetrics | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        name: metrics.to_dict() for name, metrics in plane_metrics.items()
    }
    if input_metrics is not None:
        payload["input"] = input_metrics.to_dict()
    return payload
