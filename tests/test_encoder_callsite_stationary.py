"""Stationary-step behavior at the reported call sites."""

from __future__ import annotations

import numpy as np
import pytest

from crossaxial_snn.encoder import encode_window


def _still(n: int = 5) -> np.ndarray:
    return np.tile(np.array([[0.1, -0.2, 0.9]], dtype=np.float64), (n, 1))


def test_default_encode_window_is_silent_on_still_steps() -> None:
    events = encode_window(_still())
    # t=0 places the tip once per plane; later still steps stay empty.
    assert set(events["t"].tolist()) == {0}
    assert len(events) == 3


def test_pamap2_proposal_tip_keeps_still_pixels() -> None:
    events = encode_window(_still(), image_size=256, persistent_tip=True)
    assert set(events["t"].tolist()) == {0, 1, 2, 3, 4}
    assert len(events) == 3 * 5


def test_mhealth_shared_encoder_path_is_silent() -> None:
    mhealth_encoding = pytest.importorskip(
        "crossaxial_snn.mhealth_encoding",
        reason="Sergey MHEALTH encoding lands in a later merge",
    )
    frames = mhealth_encoding.encode_mhealth_inputs(_still())
    # After t=0, occupancy on a still window must stay empty under Baseline.
    for frame in frames:
        assert frame.shape[0] == 5
        assert int(frame[1:].sum()) == 0
        assert int(frame[0].sum()) > 0


def test_mhealth_vision_tip_fills_stationary_steps() -> None:
    pytest.importorskip("torch")
    mhealth_vision = pytest.importorskip(
        "crossaxial_snn.mhealth_vision",
        reason="Sergey MHEALTH Vision lands in a later merge",
    )
    frames = mhealth_vision.persistent_tip_frames(_still())
    for frame in frames:
        assert int(frame[1:, 0].sum()) > 0
