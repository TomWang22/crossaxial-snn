"""Spiking-activity diagnostic on encoded synthetic accelerometer windows.

Condition A is the seeded default initialization. Condition B multiplies the
occupancy frames by a labeled diagnostic scale before the existing conv.
Neither condition is an activity-recognition result.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("snntorch")

from crossaxial_snn.encoder import IMAGE_SIZE, encode_window  # noqa: E402
from crossaxial_snn.encoder_pipeline import (  # noqa: E402
    build_encoder_pipeline_model,
    windows_to_branch_inputs,
)
from crossaxial_snn.events_to_frames import events_to_occupancy_frames  # noqa: E402
from crossaxial_snn.spike_activity import (  # noqa: E402
    DIAGNOSTIC_INPUT_SCALE,
    DIAGNOSTIC_SCALE_NOTE,
    run_spiking_comparison,
    three_axis_accel,
)


@pytest.fixture(scope="module")
def comparison():
    return run_spiking_comparison()


def test_default_init_is_silent_while_surrogate_grad_is_nonzero(comparison) -> None:
    default = comparison.default
    assert default.input_scale == 1.0
    assert IMAGE_SIZE == 224
    early, late = default.windows
    assert [branch.nonzero_inputs for branch in early.branches] == [46, 1, 46]
    assert [branch.nonzero_inputs for branch in late.branches] == [46, 1, 46]
    for window in (early, late):
        assert window.feature_norm == 0.0
        for branch in window.branches:
            assert branch.spike_count == 0.0
            assert branch.current_max < 1.0
            assert branch.membrane_max < 1.0
    assert early.temporal_bins == late.temporal_bins
    assert default.gradients_finite
    assert default.conv_weight_grad_abs > 0.0
    assert default.readout_weight_grad_abs == 0.0
    assert default.readout_weight_updated is False


def test_diagnostic_scale_spikes_and_updates_classifier_weights(comparison) -> None:
    scaled = comparison.diagnostic
    assert scaled.input_scale == DIAGNOSTIC_INPUT_SCALE
    assert DIAGNOSTIC_INPUT_SCALE > 1.0
    assert "diagnostic" in DIAGNOSTIC_SCALE_NOTE.lower()
    assert "threshold" in DIAGNOSTIC_SCALE_NOTE.lower()
    early, late = scaled.windows
    assert sum(branch.spike_count for branch in early.branches) > 0.0
    assert sum(branch.spike_count for branch in late.branches) > 0.0
    assert early.temporal_bins != late.temporal_bins
    assert early.feature_norm > 0.0
    assert late.feature_norm > 0.0
    # Y and Z do not move, so YZ is a single pixel and stays silent at this scale.
    assert early.branches[1].spike_count == 0.0
    assert late.branches[1].spike_count == 0.0
    assert scaled.gradients_finite
    assert math.isfinite(scaled.readout_weight_grad_abs)
    assert scaled.readout_weight_grad_abs > 0.0
    assert scaled.readout_weight_updated
    assert scaled.membrane_resets


def test_three_axis_motion_routes_every_plane_without_requiring_spikes(comparison) -> None:
    accel = three_axis_accel()
    assert accel.shape == (8, 3)
    assert np.ptp(accel[:, 0]) > 0.0
    assert np.ptp(accel[:, 1]) > 0.0
    assert np.ptp(accel[:, 2]) > 0.0
    events = encode_window(accel)
    for plane in (0, 1, 2):
        times = set(events[events["plane"] == plane]["t"].tolist())
        assert len(times) >= 2

    encoded, xy, yz, xz = windows_to_branch_inputs([accel])
    assert np.array_equal(encoded[0], events)
    planes = events_to_occupancy_frames(events, accel.shape[0])
    for got, expected in zip((xy[0], yz[0], xz[0]), planes):
        assert torch.equal(got, torch.from_numpy(expected.astype(np.float32)))

    model = build_encoder_pipeline_model(0)
    seen: dict[str, torch.Tensor] = {}

    def _capture(name: str):
        def hook(_module, inputs):
            seen[name] = inputs[0]

        return hook

    model.xy.register_forward_pre_hook(_capture("xy"))
    model.yz.register_forward_pre_hook(_capture("yz"))
    model.xz.register_forward_pre_hook(_capture("xz"))
    model(xy, yz, xz)
    assert seen["xy"] is xy
    assert seen["yz"] is yz
    assert seen["xz"] is xz

    counts = comparison.diagnostic.three_axis_spike_counts
    assert len(counts) == 3
    assert all(math.isfinite(count) for count in counts)
