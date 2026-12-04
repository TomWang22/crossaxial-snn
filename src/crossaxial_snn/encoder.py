"""Cross-axial trajectory encoder (NumPy only).

Maps a window of 3-axis accelerometer samples (units of g) to three
independent event streams on planes XY, YZ, and XZ.

Coordinate mapping
------------------
- Image size: ``IMAGE_SIZE`` × ``IMAGE_SIZE`` (224×224).
- Range: −``G_MAX`` … +``G_MAX`` g (±2.5 g) at the image edges.
- Pixel index: ``round((g + G_MAX) / (2 * G_MAX) * (IMAGE_SIZE - 1))``,
  then clipped to ``[0, IMAGE_SIZE - 1]``. No other scaling.
- For plane AB, axis A → image column ``u`` (``x``), axis B → image row
  ``v`` (``y``).

Planes
------
- ``PLANE_XY = 0``: axes (X, Y)
- ``PLANE_YZ = 1``: axes (Y, Z)
- ``PLANE_XZ = 2``: axes (X, Z)

Event-generation rules
----------------------
- First sample of a window: place the pen; emit one event at that pixel
  (per plane).
- Later samples: Bresenham straight line from previous pixel to the new
  one; every pixel on the line **except the start** emits one event.
- Still / zero-length steps: default ``persistent_tip=False`` emits
  nothing on that step (UCI HAR and MHEALTH shared encoding). Callers that
  need the proposal tip pass ``persistent_tip=True`` (reported PAMAP2
  trainer). MHEALTH Vision applies a separate tip after the silent encoder.
- Revisiting a pixel at a later sample emits a new event each time.
- Windows are independent (pen / first-sample rule resets each call).

Event array shape / dtype
-------------------------
``encode_window`` returns a 1-D NumPy structured array with dtype
``EVENT_DTYPE`` and fields:

| Field   | Type   | Meaning                                      |
|---------|--------|----------------------------------------------|
| ``t``   | int32  | Sample index within the window (0 … T−1)     |
| ``x``   | int16  | Image column (u), in ``[0, IMAGE_SIZE-1]``   |
| ``y``   | int16  | Image row (v), in ``[0, IMAGE_SIZE-1]``      |
| ``plane`` | int8 | ``0``=XY, ``1``=YZ, ``2``=XZ                 |
| ``p``   | int8  | Polarity; constant ON ``1`` (unused by SNN)  |

Length is the number of emitted events ``N`` (variable). Ordering is
chronological by ``t``, then by plane id, then along the Bresenham path.

Input shape
-----------
``accel``: ``(T, 3)`` float array — columns are X, Y, Z in g.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

IMAGE_SIZE: int = 224
G_MAX: float = 2.5

PLANE_XY: int = 0
PLANE_YZ: int = 1
PLANE_XZ: int = 2

# (plane_id, axis_u, axis_v)
_PLANES: Tuple[Tuple[int, int, int], ...] = (
    (PLANE_XY, 0, 1),
    (PLANE_YZ, 1, 2),
    (PLANE_XZ, 0, 2),
)

EVENT_DTYPE = np.dtype(
    [
        ("t", np.int32),
        ("x", np.int16),
        ("y", np.int16),
        ("plane", np.int8),
        ("p", np.int8),
    ]
)

PolarityON: int = 1


def g_to_pixel(
    g: float | np.ndarray, *, image_size: int = IMAGE_SIZE
) -> np.ndarray:
    """Map acceleration in g to a pixel index on ``[0, image_size - 1]``.

    Values outside ±``G_MAX`` are clipped to the edge before rounding.
    Default ``image_size`` is research ``IMAGE_SIZE`` (224); vision3w256 uses 256.
    """
    if int(image_size) < 2:
        raise ValueError(f"image_size must be >= 2; got {image_size}")
    size = int(image_size)
    g_arr = np.asarray(g, dtype=np.float64)
    g_clipped = np.clip(g_arr, -G_MAX, G_MAX)
    pix = np.rint((g_clipped + G_MAX) / (2.0 * G_MAX) * (size - 1))
    return pix.astype(np.int32).clip(0, size - 1)


def bresenham_line(x0: int, y0: int, x1: int, y1: int) -> List[Tuple[int, int]]:
    """Integer Bresenham line including both endpoints.

    Returns an ordered list of ``(x, y)`` pixels. A zero-length segment
    yields a single-point list ``[(x0, y0)]``.
    """
    points: List[Tuple[int, int]] = []
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    x, y = int(x0), int(y0)
    while True:
        points.append((x, y))
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x += sx
        if e2 <= dx:
            err += dx
            y += sy
    return points


def _append_event(
    rows: List[Tuple[int, int, int, int, int]],
    t: int,
    x: int,
    y: int,
    plane: int,
) -> None:
    rows.append((t, x, y, plane, PolarityON))


def encode_window(
    accel: np.ndarray,
    *,
    image_size: int = IMAGE_SIZE,
    persistent_tip: bool = False,
) -> np.ndarray:
    """Encode one independent accelerometer window into timestamped events.

    Parameters
    ----------
    accel :
        Array of shape ``(T, 3)`` with columns ``[X, Y, Z]`` in units of g.
        Must be finite (no NaN or Inf).
    image_size :
        Raster side length. Default ``IMAGE_SIZE`` (224). Use 256 for vision3w256.
    persistent_tip :
        When False, a step that stays on the same pixel emits nothing.
        That is the shared behavior used by the UCI HAR and MHEALTH callers.
        When True, a still step emits the current pixel. The reported PAMAP2
        proposal-tip trainer sets this.

    Returns
    -------
    events :
        1-D structured array of dtype ``EVENT_DTYPE`` and length ``N``
        (number of emitted events). Empty when ``T == 0``.

    Timing / ordering notes
    -----------------------
    - ``t`` is the **sample index** in ``[0, T-1]`` (not wall-clock time).
    - At ``t == 0``: one event per plane (pen placement).
    - At ``t >= 1``: Bresenham path excluding the start pixel. A zero-length
      step emits the current pixel only when ``persistent_tip`` is True.
    - Output order: increasing ``t``, then plane id ``0→1→2``, then
      Bresenham path order within that segment.
    """
    accel = np.asarray(accel, dtype=np.float64)
    if accel.ndim != 2 or accel.shape[1] != 3:
        raise ValueError(
            f"accel must have shape (T, 3); got {getattr(accel, 'shape', None)}"
        )
    if np.isnan(accel).any():
        raise ValueError("accel contains NaN; all samples must be finite")
    if np.isinf(accel).any():
        raise ValueError("accel contains Inf; all samples must be finite")
    t_len = accel.shape[0]
    if t_len == 0:
        return np.zeros(0, dtype=EVENT_DTYPE)

    rows: List[Tuple[int, int, int, int, int]] = []

    # Pixel trajectories per plane: list of (u, v) for each sample.
    trajectories: List[np.ndarray] = []
    for _plane_id, axis_u, axis_v in _PLANES:
        u = g_to_pixel(accel[:, axis_u], image_size=image_size)
        v = g_to_pixel(accel[:, axis_v], image_size=image_size)
        trajectories.append(np.stack([u, v], axis=1))

    # First sample (t=0): place pen; one event per plane at that pixel.
    for plane_id, traj in enumerate(trajectories):
        x0, y0 = int(traj[0, 0]), int(traj[0, 1])
        _append_event(rows, 0, x0, y0, plane_id)

    # Subsequent samples: Bresenham previous → new; emit all but start.
    # Event.t is the destination sample index (shared discrete time grid).
    for t in range(1, t_len):
        for plane_id, traj in enumerate(trajectories):
            x0, y0 = int(traj[t - 1, 0]), int(traj[t - 1, 1])
            x1, y1 = int(traj[t, 0]), int(traj[t, 1])
            line = bresenham_line(x0, y0, x1, y1)
            for x, y in line[1:]:
                _append_event(rows, t, x, y, plane_id)
            # Zero-length step: emit the tip only when the caller opts in.
            if len(line) == 1 and persistent_tip:
                _append_event(rows, t, x1, y1, plane_id)

    return np.array(rows, dtype=EVENT_DTYPE)


def events_for_plane(events: np.ndarray, plane: int) -> np.ndarray:
    """Return the subset of ``events`` belonging to ``plane`` (view copy)."""
    if events.dtype != EVENT_DTYPE:
        raise TypeError("events must have dtype EVENT_DTYPE")
    return events[events["plane"] == plane].copy()


def summarize_events(events: np.ndarray) -> dict:
    """Small helper for demos/tests: counts and shape metadata."""
    return {
        "n_events": int(events.shape[0]),
        "dtype": str(EVENT_DTYPE),
        "fields": list(EVENT_DTYPE.names or ()),
        "by_plane": {
            "XY": int(np.count_nonzero(events["plane"] == PLANE_XY)),
            "YZ": int(np.count_nonzero(events["plane"] == PLANE_YZ)),
            "XZ": int(np.count_nonzero(events["plane"] == PLANE_XZ)),
        },
    }


__all__ = [
    "IMAGE_SIZE",
    "G_MAX",
    "PLANE_XY",
    "PLANE_YZ",
    "PLANE_XZ",
    "EVENT_DTYPE",
    "PolarityON",
    "g_to_pixel",
    "bresenham_line",
    "encode_window",
    "events_for_plane",
    "summarize_events",
]
