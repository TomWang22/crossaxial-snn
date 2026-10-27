"""Sparse events → dense binary occupancy frames (no SNN).

Adapter only: keeps ``encode_window`` sparse output unchanged and builds
per-plane occupancy tensors on the **original shared sample-time grid**
``T`` (``t`` = sample index).

Design (see ``docs/design_decisions.md``)
----------------------------------------
- **Three separate tensors** (XY, YZ, XZ) for three future SNN branches.
- Recommended shape per plane: ``(B, T, 1, H, W)`` with a singleton channel
  (no polarity).
- Indexing: event ``x`` → column, event ``y`` → row → ``frame[..., y, x]``.
- Timesteps with no events stay all-zero.
- Binary occupancy (OR): multiple hits at the same ``(t, y, x)`` → ``1``.
- Default dtype ``uint8`` (also accepts ``bool``) to limit memory;
  peak ≈ ``B * 3 * T * H * W`` bytes for ``uint8``.

Rejected here (documented, not implemented): polarity channels, time
surfaces, temporal interpolation, arbitrary spatial/temporal downsampling.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from crossaxial_snn.encoder import (
    EVENT_DTYPE,
    IMAGE_SIZE,
    PLANE_XY,
    PLANE_XZ,
    PLANE_YZ,
)

PlaneFrames = Tuple[np.ndarray, np.ndarray, np.ndarray]


def _validate_events(events: np.ndarray) -> None:
    if events.dtype != EVENT_DTYPE:
        raise TypeError(
            f"events must have dtype EVENT_DTYPE; got {events.dtype}"
        )
    if events.ndim != 1:
        raise ValueError(f"events must be 1-D structured array; got ndim={events.ndim}")


def _empty_plane_batch(
    batch_size: int,
    t_len: int,
    height: int,
    width: int,
    dtype: np.dtype,
) -> np.ndarray:
    return np.zeros((batch_size, t_len, 1, height, width), dtype=dtype)


def _scatter_events_into_plane(
    frame: np.ndarray,
    events: np.ndarray,
    plane: int,
    t_len: int,
    height: int,
    width: int,
) -> None:
    """OR-scatter events for one plane into ``frame`` of shape ``(T, 1, H, W)``."""
    if events.size == 0:
        return
    plane_ev = events[events["plane"] == plane]
    if plane_ev.size == 0:
        return
    t = plane_ev["t"].astype(np.int64, copy=False)
    x = plane_ev["x"].astype(np.int64, copy=False)
    y = plane_ev["y"].astype(np.int64, copy=False)
    if np.any(t < 0) or np.any(t >= t_len):
        raise ValueError(
            f"event t out of range for T={t_len}: "
            f"min={int(t.min()) if t.size else 'n/a'}, "
            f"max={int(t.max()) if t.size else 'n/a'}"
        )
    if np.any(x < 0) or np.any(x >= width) or np.any(y < 0) or np.any(y >= height):
        raise ValueError(
            f"event (x,y) out of range for H={height}, W={width}"
        )
    # Binary occupancy: any hit → 1 (works for bool and uint8).
    frame[t, 0, y, x] = True if frame.dtype == np.bool_ else 1


def events_to_occupancy_frames(
    events: np.ndarray,
    t_len: int,
    *,
    height: int = IMAGE_SIZE,
    width: int = IMAGE_SIZE,
    dtype: np.dtype | type = np.uint8,
) -> PlaneFrames:
    """Convert one window's events to three occupancy tensors.

    Parameters
    ----------
    events :
        Sparse structured array from ``encode_window`` (dtype ``EVENT_DTYPE``).
    t_len :
        Window length ``T`` on the shared sample-time grid. Must match the
        ``accel`` length used to produce ``events`` (frames with no events
        remain zeros).
    height, width :
        Spatial size (default ``IMAGE_SIZE``).
    dtype :
        ``np.uint8`` (default) or ``np.bool_``.

    Returns
    -------
    xy, yz, xz :
        Three arrays, each shape ``(T, 1, H, W)``, binary occupancy.
        Use ``np.expand_dims(..., 0)`` or :func:`events_batch_to_occupancy_frames`
        for an explicit batch dimension.
    """
    _validate_events(events)
    if t_len < 0:
        raise ValueError(f"t_len must be >= 0; got {t_len}")
    dt = np.dtype(dtype)
    if dt != np.dtype(np.uint8) and dt != np.dtype(np.bool_):
        raise ValueError("dtype must be uint8 or bool")

    xy = np.zeros((t_len, 1, height, width), dtype=dt)
    yz = np.zeros((t_len, 1, height, width), dtype=dt)
    xz = np.zeros((t_len, 1, height, width), dtype=dt)
    _scatter_events_into_plane(xy, events, PLANE_XY, t_len, height, width)
    _scatter_events_into_plane(yz, events, PLANE_YZ, t_len, height, width)
    _scatter_events_into_plane(xz, events, PLANE_XZ, t_len, height, width)
    return xy, yz, xz


def events_batch_to_occupancy_frames(
    events_list: Sequence[np.ndarray],
    t_len: int,
    *,
    height: int = IMAGE_SIZE,
    width: int = IMAGE_SIZE,
    dtype: np.dtype | type = np.uint8,
) -> PlaneFrames:
    """Batch adapter: list of window event arrays → three ``(B, T, 1, H, W)``.

    Each entry in ``events_list`` is one window's ``encode_window`` output.
    All windows share the same time grid length ``t_len`` (pad / truncate
    accel before encoding if needed — this adapter does not resample).
    """
    if t_len < 0:
        raise ValueError(f"t_len must be >= 0; got {t_len}")
    dt = np.dtype(dtype)
    if dt != np.dtype(np.uint8) and dt != np.dtype(np.bool_):
        raise ValueError("dtype must be uint8 or bool")

    batch_size = len(events_list)
    xy = _empty_plane_batch(batch_size, t_len, height, width, dt)
    yz = _empty_plane_batch(batch_size, t_len, height, width, dt)
    xz = _empty_plane_batch(batch_size, t_len, height, width, dt)

    for b, events in enumerate(events_list):
        _validate_events(events)
        _scatter_events_into_plane(xy[b], events, PLANE_XY, t_len, height, width)
        _scatter_events_into_plane(yz[b], events, PLANE_YZ, t_len, height, width)
        _scatter_events_into_plane(xz[b], events, PLANE_XZ, t_len, height, width)

    return xy, yz, xz


def peak_memory_bytes(
    batch_size: int,
    t_len: int,
    *,
    height: int = IMAGE_SIZE,
    width: int = IMAGE_SIZE,
    dtype: np.dtype | type = np.uint8,
    n_planes: int = 3,
) -> int:
    """Estimate peak bytes for dense occupancy tensors (all planes)."""
    itemsize = np.dtype(dtype).itemsize
    return int(batch_size) * int(n_planes) * int(t_len) * int(height) * int(width) * itemsize


__all__ = [
    "PlaneFrames",
    "events_to_occupancy_frames",
    "events_batch_to_occupancy_frames",
    "peak_memory_bytes",
]
