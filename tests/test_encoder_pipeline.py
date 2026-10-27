"""End-to-end check: synthetic g readings through the existing encoder and SNN.

The evaluation windows are unseen variations of the same hand-designed
patterns. A finite loss here is not activity recognition and is not evidence
that the encoder improves a real task.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("snntorch")

from crossaxial_snn.encoder import (  # noqa: E402
    IMAGE_SIZE,
    PLANE_XY,
    PLANE_XZ,
    PLANE_YZ,
    encode_window,
)
from crossaxial_snn.encoder_pipeline import (  # noqa: E402
    DIAGNOSTIC_EVAL_NOTE,
    OPTIMIZER_STEPS,
    TIME_STEPS,
    build_encoder_pipeline_model,
    early_accel,
    evaluation_windows,
    late_accel,
    partial_forward_tensor_bytes,
    run_encoder_pipeline,
    training_windows,
    windows_to_branch_inputs,
)
from crossaxial_snn.events_to_frames import events_to_occupancy_frames  # noqa: E402


def _counts_by_time(events: np.ndarray, t_len: int) -> list[int]:
    counts = np.zeros(t_len, dtype=np.int64)
    if events.size:
        np.add.at(counts, events["t"], 1)
    return counts.tolist()


def test_training_windows_use_full_resolution_encoder_counts() -> None:
    assert IMAGE_SIZE == 224
    early, late = training_windows()
    assert early.shape == (TIME_STEPS, 3)
    assert late.shape == (TIME_STEPS, 3)
    assert np.all(early[:, 1:] == 0.0)
    assert np.all(late[:, 1:] == 0.0)

    early_events = encode_window(early)
    late_events = encode_window(late)
    assert _counts_by_time(early_events, TIME_STEPS) == [3, 30, 30, 30, 0, 0, 0, 0]
    assert _counts_by_time(late_events, TIME_STEPS) == [3, 0, 0, 0, 0, 30, 30, 30]
    for events in (early_events, late_events):
        assert int(np.count_nonzero(events["plane"] == PLANE_XY)) == 46
        assert int(np.count_nonzero(events["plane"] == PLANE_YZ)) == 1
        assert int(np.count_nonzero(events["plane"] == PLANE_XZ)) == 46

    small = early_accel(amplitude=0.35)
    assert len(encode_window(small)) == 65
    shifted = early_accel(y=0.25)
    assert _counts_by_time(encode_window(shifted), TIME_STEPS) == _counts_by_time(
        early_events, TIME_STEPS
    )
    assert not np.array_equal(shifted, early)


def test_encoder_planes_reach_the_matching_branches() -> None:
    """YZ has no motion in this stimulus and must still be the YZ branch input."""
    windows = training_windows()
    events, xy, yz, xz = windows_to_branch_inputs(windows)
    assert xy.shape == (2, TIME_STEPS, 1, IMAGE_SIZE, IMAGE_SIZE)
    assert xy.dtype == torch.float32

    for index, window in enumerate(windows):
        encoded = encode_window(window)
        assert np.array_equal(events[index], encoded)
        planes = events_to_occupancy_frames(encoded, TIME_STEPS)
        for got, expected in zip((xy[index], yz[index], xz[index]), planes):
            assert torch.equal(got, torch.from_numpy(expected.astype(np.float32)))

    # Constant Y and Z: one pen event at t=0, then no YZ events.
    yz_events = events[0][events[0]["plane"] == PLANE_YZ]
    assert yz_events["t"].tolist() == [0]
    assert int(yz[0].sum()) == 1
    assert int(yz[0, 1:].sum()) == 0
    assert not torch.equal(xy[0], yz[0])

    model = build_encoder_pipeline_model()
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


def test_two_adam_steps_and_diagnostic_variations() -> None:
    report = run_encoder_pipeline()

    assert len(report.losses) == OPTIMIZER_STEPS
    assert all(np.isfinite(value) for value in report.losses)
    assert report.losses[0] == report.initial_loss
    assert report.losses[-1] == report.final_loss
    assert torch.isfinite(report.logits).all()
    assert report.gradients_finite
    assert report.n_parameters_updated >= 1

    assert report.logits.shape == (2, 2)
    assert report.shapes["spikes"] == (2, 3, TIME_STEPS, 8, 56, 56)
    assert report.shapes["mem"] == (2, 3, TIME_STEPS, 8, 56, 56)
    assert report.shapes["branch_bins"] == (2, 3, 4, 8, 4, 4)
    assert report.shapes["features"] == (2, 1536)
    assert report.spike_counts.shape == (2, 3, TIME_STEPS)
    assert report.membrane_mean_abs.shape == (2, 3, TIME_STEPS)
    assert torch.isfinite(report.spike_counts).all()
    assert torch.isfinite(report.membrane_mean_abs).all()
    assert float(report.membrane_mean_abs.sum()) > 0.0

    assert report.events_by_time.shape == (2, TIME_STEPS)
    assert report.events_by_plane.tolist() == [[46, 1, 46], [46, 1, 46]]
    assert report.partial_forward_bytes == 19_267_584
    assert "autograd" in partial_forward_tensor_bytes.__doc__.lower()
    assert "partial" in partial_forward_tensor_bytes.__doc__.lower()

    assert report.eval_note == DIAGNOSTIC_EVAL_NOTE
    assert "not evidence of generalization" in report.eval_note
    assert report.eval_predictions.shape == (4,)
    assert report.eval_labels.tolist() == [0, 1, 0, 1]
    assert report.eval_parameters_unchanged
    assert report.eval_identical_to_training is False
    names = [name for name, _label, _accel in evaluation_windows()]
    assert names == ["early_small", "late_small", "early_shift", "late_shift"]
    assert not np.array_equal(late_accel(), early_accel())
