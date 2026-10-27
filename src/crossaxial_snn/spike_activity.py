"""Why the seeded three-branch network stays silent, and a labeled contrast.

Condition ``default_init`` feeds encoder occupancy frames to the existing
network at scale 1. Condition ``diagnostic_input_scale`` multiplies those
same frames by :data:`DIAGNOSTIC_INPUT_SCALE` before the convolution. The
encoder mapping stays 224×224. Convolution bias stays off. The scale is a
diagnostic probe of the LIF threshold. It is not a selected research
threshold and it does not change ``encode_window``.

A nonzero surrogate gradient with zero forward spikes only shows that the
backward graph is connected. The spike-count features stay zero, so the
classifier weight has nothing to fit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from crossaxial_snn.encoder_pipeline import (
    TIME_STEPS,
    build_encoder_pipeline_model,
    training_windows,
    windows_to_branch_inputs,
)
from crossaxial_snn.three_branch import CrossAxialThreeBranch, PlaneConvLIF

DIAGNOSTIC_INPUT_SCALE: float = 4.0
DIAGNOSTIC_SCALE_NOTE: str = (
    "Diagnostic input-current scale on occupancy frames before the existing "
    "convolution. The encoder output stays binary. This is not a selected "
    "research threshold."
)

_BRANCHES = ("XY", "YZ", "XZ")


def three_axis_accel() -> np.ndarray:
    """One window where X, Y, and Z all change, so every plane has a stroke.

    X moves from −0.4 g to 0.4 g, Y from 0.35 g to −0.25 g, and Z from
    −0.3 g to 0.45 g, each in eight samples. This is a routing stimulus.
    It is not a requirement that every branch spike.
    """
    accel = np.zeros((TIME_STEPS, 3), dtype=np.float64)
    accel[:, 0] = np.linspace(-0.4, 0.4, TIME_STEPS)
    accel[:, 1] = np.linspace(0.35, -0.25, TIME_STEPS)
    accel[:, 2] = np.linspace(-0.3, 0.45, TIME_STEPS)
    return accel


@dataclass(frozen=True)
class BranchTrace:
    """One plane of one window. Currents are the conv output, bias off."""

    name: str
    nonzero_inputs: int
    current_min: float
    current_max: float
    membrane_max: float
    spike_count: float
    current_min_by_time: tuple[float, ...]
    current_max_by_time: tuple[float, ...]
    membrane_max_by_time: tuple[float, ...]
    spike_count_by_time: tuple[float, ...]


@dataclass(frozen=True)
class WindowActivity:
    """Early or late window after one forward."""

    label: str
    branches: tuple[BranchTrace, BranchTrace, BranchTrace]
    feature_norm: float
    temporal_bins: tuple[float, ...]


@dataclass(frozen=True)
class ConditionActivity:
    """Default init, or the same weights with scaled occupancy frames."""

    name: str
    input_scale: float
    windows: tuple[WindowActivity, WindowActivity]
    gradients_finite: bool
    conv_weight_grad_abs: float
    readout_weight_grad_abs: float
    readout_weight_updated: bool
    membrane_resets: bool
    three_axis_spike_counts: tuple[float, float, float]


@dataclass(frozen=True)
class SpikingComparison:
    """Condition A beside condition B. Not an accuracy result."""

    default: ConditionActivity
    diagnostic: ConditionActivity


def _conv_extrema_by_time(
    branch: PlaneConvLIF,
    frames: torch.Tensor,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Min and max of ``conv(frame[t])`` for one window of shape ``(T, 1, H, W)``."""
    mins: list[float] = []
    maxs: list[float] = []
    with torch.no_grad():
        for t in range(frames.shape[0]):
            current = branch.conv(frames[t].unsqueeze(0))
            mins.append(float(current.min()))
            maxs.append(float(current.max()))
    return tuple(mins), tuple(maxs)


def _window_activity(
    model: CrossAxialThreeBranch,
    label: str,
    index: int,
    unscaled: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    scaled: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    output_mem: torch.Tensor,
    output_spikes: torch.Tensor,
    output_features: torch.Tensor,
    output_bins: torch.Tensor,
) -> WindowActivity:
    branches = (model.xy, model.yz, model.xz)
    traces = []
    for plane, (name, branch) in enumerate(zip(_BRANCHES, branches)):
        current_min_by_time, current_max_by_time = _conv_extrema_by_time(
            branch, scaled[plane][index]
        )
        membrane = output_mem[index, plane]
        spikes = output_spikes[index, plane]
        traces.append(
            BranchTrace(
                name=name,
                nonzero_inputs=int((unscaled[plane][index] != 0).sum()),
                current_min=min(current_min_by_time),
                current_max=max(current_max_by_time),
                membrane_max=float(membrane.max()),
                spike_count=float(spikes.sum()),
                current_min_by_time=current_min_by_time,
                current_max_by_time=current_max_by_time,
                membrane_max_by_time=tuple(
                    float(membrane[t].max()) for t in range(membrane.shape[0])
                ),
                spike_count_by_time=tuple(
                    float(spikes[t].sum()) for t in range(spikes.shape[0])
                ),
            )
        )
    bins = output_bins[index].sum(dim=(0, 2, 3, 4))
    return WindowActivity(
        label=label,
        branches=(traces[0], traces[1], traces[2]),
        feature_norm=float(output_features[index].norm()),
        temporal_bins=tuple(float(value) for value in bins),
    )


def _grad_abs(param: torch.nn.Parameter) -> float:
    if param.grad is None:
        return 0.0
    return float(param.grad.detach().abs().sum())


def _membrane_resets(
    model: CrossAxialThreeBranch,
    xy: torch.Tensor,
    yz: torch.Tensor,
    xz: torch.Tensor,
) -> bool:
    """A driven window must not leave membrane for the next all-zero window."""
    was_training = model.training
    model.eval()
    blank = torch.zeros_like(xy)
    with torch.no_grad():
        driven = model(xy, yz, xz)
        first = model(blank, blank, blank)
        second = model(blank, blank, blank)
    if was_training:
        model.train()
    driven_moved = float(driven.mem.detach().abs().max()) > 0.0
    blanks_match = torch.equal(first.mem, second.mem) and torch.equal(first.spikes, second.spikes)
    blanks_are_zero = float(first.mem.abs().max()) == 0.0 and float(first.spikes.abs().max()) == 0.0
    return driven_moved and blanks_match and blanks_are_zero


def _three_axis_spike_counts(scale: float) -> tuple[float, float, float]:
    model = build_encoder_pipeline_model(0)
    _events, xy, yz, xz = windows_to_branch_inputs([three_axis_accel()])
    model.eval()
    with torch.no_grad():
        spikes = model(xy * scale, yz * scale, xz * scale).spikes
    totals = spikes.sum(dim=(0, 2, 3, 4, 5))
    return tuple(float(value) for value in totals)


def _run_condition(name: str, scale: float) -> ConditionActivity:
    model = build_encoder_pipeline_model(0)
    _events, xy, yz, xz = windows_to_branch_inputs(training_windows())
    unscaled = (xy, yz, xz)
    scaled = (xy * scale, yz * scale, xz * scale)
    labels = torch.tensor([0, 1], dtype=torch.long)
    model.train()
    output = model(*scaled)
    loss = F.cross_entropy(output.logits, labels)
    loss.backward()

    gradients_finite = bool(torch.isfinite(loss).item()) and bool(
        torch.isfinite(output.logits).all().item()
    )
    for param in model.parameters():
        if param.grad is not None and not torch.isfinite(param.grad).all():
            gradients_finite = False

    conv_grad = (
        _grad_abs(model.xy.conv.weight)
        + _grad_abs(model.yz.conv.weight)
        + _grad_abs(model.xz.conv.weight)
    )
    readout_grad = _grad_abs(model.readout.weight)
    windows = (
        _window_activity(
            model, "early", 0, unscaled, scaled,
            output.mem.detach(), output.spikes.detach(),
            output.features.detach(), output.branch_bins.detach(),
        ),
        _window_activity(
            model, "late", 1, unscaled, scaled,
            output.mem.detach(), output.spikes.detach(),
            output.features.detach(), output.branch_bins.detach(),
        ),
    )
    resets = _membrane_resets(model, *scaled)
    before = model.readout.weight.detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    optimizer.step()
    updated = not torch.equal(before, model.readout.weight.detach())
    return ConditionActivity(
        name=name,
        input_scale=scale,
        windows=windows,
        gradients_finite=gradients_finite,
        conv_weight_grad_abs=conv_grad,
        readout_weight_grad_abs=readout_grad,
        readout_weight_updated=updated,
        membrane_resets=resets,
        three_axis_spike_counts=_three_axis_spike_counts(scale),
    )


def run_spiking_comparison() -> SpikingComparison:
    """Seed-0 default init beside the diagnostic input scale.

    Both conditions use ``ThreeBranchConfig`` defaults: bias off, threshold
    1, β = 0.9, stride 4. One Adam step is applied only to see whether the
    classifier weight tensor moves.
    """
    return SpikingComparison(
        default=_run_condition("default_init", 1.0),
        diagnostic=_run_condition("diagnostic_input_scale", DIAGNOSTIC_INPUT_SCALE),
    )
