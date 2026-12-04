"""Configurable spatial markers for MHEALTH model inputs."""

from __future__ import annotations

from itertools import product

import numpy as np

from crossaxial_snn import IMAGE_SIZE, encode_window, events_to_occupancy_frames
from crossaxial_snn.events_to_frames import PlaneFrames


def encode_mhealth_inputs(
    coordinates: np.ndarray, *, marker_size: int = 1,
) -> PlaneFrames:
    """Return XY, YZ, XZ uint8 model inputs of shape (T, 1, 224, 224).

    A 3×3 square stamps each existing event in its own plane and timestep.
    Neighbors outside the canvas are discarded and overlapping stamps are
    ORed. A timestep with no events stays empty. Gain 2 is applied once.
    """
    if type(marker_size) is not int or marker_size not in (1, 3):
        raise ValueError("MHEALTH marker size must be 1 or 3 pixels")
    events = encode_window(coordinates)
    if marker_size == 3 and events.size:
        stamps = []
        for dx, dy in product((-1, 0, 1), repeat=2):
            x = events["x"] + dx
            y = events["y"] + dy
            inside = (0 <= x) & (x < IMAGE_SIZE) & (0 <= y) & (y < IMAGE_SIZE)
            shifted = events[inside]
            shifted["x"] = x[inside]
            shifted["y"] = y[inside]
            stamps.append(shifted)
        events = np.concatenate(stamps)
    xy, yz, xz = events_to_occupancy_frames(events, t_len=len(coordinates))
    for plane in (xy, yz, xz):
        plane *= np.uint8(2)
    return xy, yz, xz
