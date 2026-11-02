"""Synthetic accelerometer windows through the existing encoder and SNN.

The path is ``g`` readings → ``encode_window`` → occupancy frames → the
existing three-branch Conv2d+LIF → cross-entropy → two Adam steps. The
encoder mapping stays 224×224. This module does not load a dataset and does
not report activity-recognition accuracy.

The 18.4 MiB figure from :func:`partial_forward_tensor_bytes` counts stored
forward tensors only. Autograd saved tensors and temporary allocations add
overhead that the figure does not measure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from crossaxial_snn.encoder import IMAGE_SIZE, encode_window
from crossaxial_snn.events_to_frames import events_batch_to_occupancy_frames
from crossaxial_snn.three_branch import (
    CrossAxialThreeBranch,
    ThreeBranchConfig,
    conv_out_size,
)

TIME_STEPS: int = 8
BATCH_SIZE: int = 2
OPTIMIZER_STEPS: int = 2

DIAGNOSTIC_EVAL_NOTE: str = (
    "Unseen synthetic variations of the same hand-designed patterns, "
    "not evidence of generalization to real activities or subjects."
)


def early_accel(
    amplitude: float = 0.5,
    y: float = 0.0,
    z: float = 0.0,
) -> np.ndarray:
    """X ramps across the first four samples, then holds. Y and Z are constant.

    ``amplitude`` is the half-range of the ramp in g. The default ramp is
    −0.5 g to 0.5 g in four samples.
    """
    accel = np.zeros((TIME_STEPS, 3), dtype=np.float64)
    ramp = np.linspace(-amplitude, amplitude, 4)
    accel[:4, 0] = ramp
    accel[4:, 0] = ramp[-1]
    accel[:, 1] = y
    accel[:, 2] = z
    return accel


def late_accel(
    amplitude: float = 0.5,
    y: float = 0.0,
    z: float = 0.0,
) -> np.ndarray:
    """Same four-point X ramp, placed on the last three steps after a hold.

    Samples 0–4 hold the ramp's first value. Samples 5–7 take the remaining
    three values, so the stroke ends at the same amplitude as :func:`early_accel`.
    """
    accel = np.zeros((TIME_STEPS, 3), dtype=np.float64)
    ramp = np.linspace(-amplitude, amplitude, 4)
    accel[:5, 0] = ramp[0]
    accel[5:, 0] = ramp[1:]
    accel[:, 1] = y
    accel[:, 2] = z
    return accel


def training_windows() -> tuple[np.ndarray, np.ndarray]:
    """One early window and one late window, both with Y = Z = 0."""
    return early_accel(), late_accel()


def evaluation_windows() -> list[tuple[str, int, np.ndarray]]:
    """Four variations that are not the training windows.

    ``early_small`` / ``late_small`` use a ±0.35 g ramp. ``early_shift`` /
    ``late_shift`` keep the ±0.5 g ramp and set Y to 0.25 g. Labels follow
    the early/late schedule. These are diagnostic inputs only.
    """
    return [
        ("early_small", 0, early_accel(amplitude=0.35)),
        ("late_small", 1, late_accel(amplitude=0.35)),
        ("early_shift", 0, early_accel(y=0.25)),
        ("late_shift", 1, late_accel(y=0.25)),
    ]


def partial_forward_tensor_bytes(
    batch_size: int = BATCH_SIZE,
    time_steps: int = TIME_STEPS,
    *,
    height: int = IMAGE_SIZE,
    width: int = IMAGE_SIZE,
    channels: int = 8,
    kernel: int = 5,
    stride: int = 4,
    padding: int = 2,
) -> int:
    """Partial forward-tensor byte count, not peak training memory.

    Counts float32 occupancy for three planes plus the spike and membrane
    traces on the stride-4 map. Autograd saved tensors and temporary
    allocations add overhead that this number does not include.
    """
    height_out = conv_out_size(height, kernel, stride, padding)
    width_out = conv_out_size(width, kernel, stride, padding)
    occupancy = 3 * batch_size * time_steps * height * width * 4
    traces = 2 * 3 * batch_size * time_steps * channels * height_out * width_out * 4
    return int(occupancy + traces)


def _counts_by_time(events: np.ndarray, t_len: int) -> np.ndarray:
    counts = np.zeros(t_len, dtype=np.int64)
    if events.size:
        np.add.at(counts, events["t"], 1)
    return counts


def _counts_by_plane(events: np.ndarray) -> np.ndarray:
    if events.size == 0:
        return np.zeros(3, dtype=np.int64)
    return np.array(
        [
            int(np.count_nonzero(events["plane"] == plane))
            for plane in (0, 1, 2)
        ],
        dtype=np.int64,
    )


def windows_to_branch_inputs(
    windows: Sequence[np.ndarray],
) -> tuple[list[np.ndarray], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode each window and return float32 XY, YZ, and XZ batches.

    Each plane tensor has shape ``(B, T, 1, 224, 224)``. The three tensors
    do not share storage. YZ is included even when Y and Z do not move.
    """
    events = [encode_window(np.asarray(window, dtype=np.float64)) for window in windows]
    xy_np, yz_np, xz_np = events_batch_to_occupancy_frames(events, TIME_STEPS)

    def _as_float(frame: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(frame, dtype=np.float32))

    return events, _as_float(xy_np), _as_float(yz_np), _as_float(xz_np)


def build_encoder_pipeline_model(seed: int = 0) -> CrossAxialThreeBranch:
    """Existing three-branch defaults, K=2, fixed β, bias off.

    ``seed`` only sets the library initializer. Kernels are not filled with
    a hand-chosen current.
    """
    torch.manual_seed(seed)
    return CrossAxialThreeBranch(
        ThreeBranchConfig(n_classes=2, learn_beta=False, bias=False, share_conv=False)
    )


def _clone_parameters(model: CrossAxialThreeBranch) -> list[torch.Tensor]:
    return [param.detach().clone() for param in model.parameters()]


@dataclass
class EncoderPipelineReport:
    """One bounded run. Eval predictions are diagnostic only."""

    losses: list[float]
    initial_loss: float
    final_loss: float
    gradients_finite: bool
    n_parameters_updated: int
    logits: torch.Tensor
    shapes: dict[str, tuple[int, ...]]
    spike_counts: torch.Tensor
    membrane_mean_abs: torch.Tensor
    train_accel: np.ndarray
    events_by_time: np.ndarray
    events_by_plane: np.ndarray
    xy: torch.Tensor
    yz: torch.Tensor
    xz: torch.Tensor
    partial_forward_bytes: int
    eval_note: str
    eval_names: list[str]
    eval_predictions: torch.Tensor
    eval_labels: torch.Tensor
    eval_parameters_unchanged: bool
    eval_identical_to_training: bool


def _any_eval_matches_training(
    train: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    evaluation: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> bool:
    train_xy, train_yz, train_xz = train
    eval_xy, eval_yz, eval_xz = evaluation
    for i in range(eval_xy.shape[0]):
        for j in range(train_xy.shape[0]):
            same = (
                torch.equal(eval_xy[i], train_xy[j])
                and torch.equal(eval_yz[i], train_yz[j])
                and torch.equal(eval_xz[i], train_xz[j])
            )
            if same:
                return True
    return False


def run_encoder_pipeline(seed: int = 0, lr: float = 0.01) -> EncoderPipelineReport:
    """Two Adam steps on one early window and one late window.

    Each step is one ``forward``, so the membrane resets between steps.
    Inside a step, ``U`` is not detached, so the backward pass crosses the
    eight samples. The following eval pass is ``eval`` mode and ``no_grad``.
    """
    model = build_encoder_pipeline_model(seed)
    windows = training_windows()
    events, xy, yz, xz = windows_to_branch_inputs(windows)
    labels = torch.tensor([0, 1], dtype=torch.long)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    before = _clone_parameters(model)

    losses: list[float] = []
    gradients_finite = True
    logits = torch.empty(0)
    shapes: dict[str, tuple[int, ...]] = {}
    spike_counts = torch.empty(0)
    membrane_mean_abs = torch.empty(0)
    model.train()
    for _ in range(OPTIMIZER_STEPS):
        optimizer.zero_grad(set_to_none=True)
        out = model(xy, yz, xz)
        loss = F.cross_entropy(out.logits, labels)
        if not torch.isfinite(loss) or not torch.isfinite(out.logits).all():
            raise RuntimeError("non-finite logits or loss in the encoder pipeline")
        loss.backward()
        for param in model.parameters():
            if param.grad is not None and not torch.isfinite(param.grad).all():
                gradients_finite = False
        optimizer.step()
        losses.append(float(loss.detach()))
        logits = out.logits.detach()
        shapes = {
            "spikes": tuple(out.spikes.shape),
            "mem": tuple(out.mem.shape),
            "branch_bins": tuple(out.branch_bins.shape),
            "features": tuple(out.features.shape),
            "logits": tuple(out.logits.shape),
        }
        spike_counts = out.spikes.detach().sum(dim=(3, 4, 5))
        membrane_mean_abs = out.mem.detach().abs().mean(dim=(3, 4, 5))

    with torch.no_grad():
        n_updated = 0
        for start, param in zip(before, model.parameters()):
            if not torch.equal(start, param.detach()):
                n_updated += 1

    eval_items = evaluation_windows()
    eval_events, eval_xy, eval_yz, eval_xz = windows_to_branch_inputs(
        [item[2] for item in eval_items]
    )
    del eval_events
    snapshot = _clone_parameters(model)
    model.eval()
    with torch.no_grad():
        eval_logits = model(eval_xy, eval_yz, eval_xz).logits
        eval_predictions = eval_logits.argmax(dim=1)
    unchanged = all(
        torch.equal(start, param.detach())
        for start, param in zip(snapshot, model.parameters())
    )
    identical = _any_eval_matches_training((xy, yz, xz), (eval_xy, eval_yz, eval_xz))

    return EncoderPipelineReport(
        losses=losses,
        initial_loss=losses[0],
        final_loss=losses[-1],
        gradients_finite=gradients_finite,
        n_parameters_updated=n_updated,
        logits=logits,
        shapes=shapes,
        spike_counts=spike_counts,
        membrane_mean_abs=membrane_mean_abs,
        train_accel=np.stack(windows),
        events_by_time=np.stack([_counts_by_time(ev, TIME_STEPS) for ev in events]),
        events_by_plane=np.stack([_counts_by_plane(ev) for ev in events]),
        xy=xy,
        yz=yz,
        xz=xz,
        partial_forward_bytes=partial_forward_tensor_bytes(),
        eval_note=DIAGNOSTIC_EVAL_NOTE,
        eval_names=[item[0] for item in eval_items],
        eval_predictions=eval_predictions,
        eval_labels=torch.tensor([item[1] for item in eval_items], dtype=torch.long),
        eval_parameters_unchanged=unchanged,
        eval_identical_to_training=identical,
    )
