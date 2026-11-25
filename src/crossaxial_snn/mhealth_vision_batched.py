"""Batch independent MHEALTH windows without changing the frozen vision model.

Public input layout is ``(B, T, 3, 1, H, W)``; mean acceleration is ``(B, 3)``.
Parameters, four temporal bins, sum pooling and plane/channel feature ordering
match :class:`MHealthSpikingVision`. Every window and projection receives its
own membrane state, reset at the start of every forward call. No temporal
downsampling or spatial resizing is performed here.

Batching changes the number of examples per optimizer update. The caller must
record that training-protocol change rather than describe it as an exact
continuation of the original batch-size-one optimizer trajectory.
"""

from collections.abc import Sequence

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from crossaxial_snn.mhealth_vision import (
    CHUNK_STEPS,
    N_BINS,
    POOL_SIZE,
    STAGES,
    MHealthSpikingVision,
    vision_inputs,
)
from crossaxial_snn.three_branch import spike_sum_pool


def batched_vision_inputs(windows: Sequence, device: torch.device):
    """Encode equal-length windows exactly as ``vision_inputs`` and stack them.

    For repeated epochs, prefer caching the encoded uint8 CPU inputs once and
    stacking selected windows in a data loader. This helper intentionally does
    not retain a hidden cache or move the dataset to GPU memory.
    """
    if not windows:
        raise ValueError("Expected at least one independent training window")
    encoded = [vision_inputs(window, torch.device("cpu")) for window in windows]
    shapes = {tuple(frames.shape) for frames, _ in encoded}
    if len(shapes) != 1:
        raise ValueError("All windows in a batch must have the same input shape")
    frames = torch.stack([frames for frames, _ in encoded])
    means = torch.cat([means for _, means in encoded], dim=0)
    return frames.to(device), means.to(device)


class MHealthSpikingVisionBatched(MHealthSpikingVision):
    """Original three-stage network applied to independent window batches.

    ``checkpoint_steps=25`` uses the original activation-checkpoint chunk size.
    ``None`` disables activation checkpointing, while retaining 25-step chunks
    for convolutions and temporal pooling. A positive integer sets the chunk
    size and enables activation checkpointing during gradient-enabled training.
    Evaluation never uses activation checkpointing.

    Output is ``(logits, counts)`` with shapes ``(B, 11)`` and ``(B, 3, 3)``.
    Counts index window, convolution/LIF stage, then XY/YZ/XZ projection. When
    ``collect_spike_counts=False`` the second return value is ``None``; skipping
    those detached diagnostic reductions does not change logits or gradients.
    """

    def __init__(
        self,
        lif_thresholds=(1.0, 0.25, 0.25),
        *,
        checkpoint_steps: int | None = CHUNK_STEPS,
        collect_spike_counts: bool = False,
    ) -> None:
        if checkpoint_steps is not None and (
            isinstance(checkpoint_steps, bool)
            or not isinstance(checkpoint_steps, int)
            or checkpoint_steps < 1
        ):
            raise ValueError("checkpoint_steps must be a positive integer or None")
        if len(lif_thresholds) != len(STAGES) or any(
            not np.isfinite(value) or value <= 0 for value in lif_thresholds
        ):
            raise ValueError("Expected three finite positive LIF thresholds")
        super().__init__(lif_thresholds)
        self.checkpoint_steps = checkpoint_steps
        self.collect_spike_counts = collect_spike_counts

    def _batched_chunk(self, frames, *states):
        # Internal layout: time, independent windows, projections, channels, y,x.
        steps, batch, planes = frames.shape[:3]
        activations = frames.float().flatten(1, 2)
        end_states = []
        counts = []
        for conv, lif, state in zip(self.convolutions, self.neurons, states):
            currents = conv(activations.flatten(0, 1)).unflatten(
                0, (steps, batch * planes)
            )
            spikes = []
            for current in currents.unbind(dim=0):
                spike, state = lif(current, state)
                spikes.append(spike)
            activations = torch.stack(spikes)
            end_states.append(state)
            if self.collect_spike_counts:
                counts.append(
                    activations.detach().sum(dim=(0, 2, 3, 4)).reshape(batch, planes)
                )
        pooled = spike_sum_pool(activations.sum(dim=0), POOL_SIZE, POOL_SIZE)
        pooled = pooled.unflatten(0, (batch, planes))
        stage_counts = torch.stack(counts, dim=1) if counts else None
        return pooled, stage_counts, *end_states

    def forward(self, frames, mean_xyz):
        if frames.ndim != 6:
            raise ValueError("Expected frames with shape (B,T,3,1,H,W)")
        batch, steps, planes, channels, height, width = frames.shape
        if batch < 1 or steps < N_BINS or planes != 3 or channels != 1:
            raise ValueError("Expected a nonempty batch, at least four steps, and three 1-channel projections")
        if mean_xyz.shape != (batch, 3):
            raise ValueError("Expected mean acceleration with shape (B,3)")
        if mean_xyz.device != frames.device:
            raise ValueError("Frames and mean acceleration must be on the same device")
        states = []
        for _, channels, _ in STAGES:
            height, width = (height + 1) // 2, (width + 1) // 2
            states.append(mean_xyz.new_zeros(batch * planes, channels, height, width))
        if min(height, width) < POOL_SIZE:
            raise ValueError("Spatial input is too small for the frozen 4x4 sum pool")
        frames = frames.transpose(0, 1)
        bins = []
        spike_counts = []
        for index in range(N_BINS):
            start, stop = index * steps // N_BINS, (index + 1) * steps // N_BINS
            chunks = []
            for chunk in frames[start:stop].split(self.checkpoint_steps or CHUNK_STEPS, dim=0):
                if self.checkpoint_steps is not None and self.training and torch.is_grad_enabled():
                    pooled, counts, *states = checkpoint(
                        self._batched_chunk, chunk, *states, use_reentrant=False
                    )
                else:
                    pooled, counts, *states = self._batched_chunk(chunk, *states)
                chunks.append(pooled)
                if counts is not None:
                    spike_counts.append(counts)
            bins.append(torch.stack(chunks).sum(dim=0))
        # Original order is projection, temporal bin, channel, pooled y,x.
        features = torch.stack(bins, dim=2).reshape(batch, -1)
        logits = self.readout(features) + self.xyz_readout(mean_xyz)
        counts = torch.stack(spike_counts).sum(dim=0) if spike_counts else None
        return logits, counts
