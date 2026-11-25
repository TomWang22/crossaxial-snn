"""Three-stage spiking vision backbone and persistent-tip MHEALTH inputs."""

import numpy as np
import snntorch as snn
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from crossaxial_snn.datasets.mhealth_signal_processing import radial_log_with_gravity
from crossaxial_snn.encoder import g_to_pixel
from crossaxial_snn.mhealth_encoding import encode_mhealth_inputs
from crossaxial_snn.three_branch import spike_sum_pool


STAGES = ((1, 16, 5), (16, 24, 3), (24, 32, 3))
N_BINS = 4
N_CLASSES = 11
POOL_SIZE = 4
CHUNK_STEPS = 25


def persistent_tip_frames(coordinates: np.ndarray) -> tuple[np.ndarray, ...]:
    """Keep the quantized tip visible on steps where a plane would be empty."""
    frames = encode_mhealth_inputs(coordinates)
    pixels = g_to_pixel(coordinates)
    for frame, (axis_x, axis_y) in zip(frames, ((0, 1), (1, 2), (0, 2))):
        x, y = pixels[:, axis_x], pixels[:, axis_y]
        stationary = np.flatnonzero((x[1:] == x[:-1]) & (y[1:] == y[:-1])) + 1
        frame[stationary, 0, y[stationary], x[stationary]] = 2
    return frames


def vision_inputs(window, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    coordinates = radial_log_with_gravity(window.bandpass_g, window.lowpass_g)
    frames = torch.from_numpy(np.stack(persistent_tip_frames(coordinates), axis=1)).to(device)
    means = torch.from_numpy(window.acceleration_g.mean(axis=0)).to(device)
    return frames, means.unsqueeze(0)


class MHealthSpikingVision(nn.Module):
    """One window at a time. XY/YZ/XZ share weights and have separate states."""

    def __init__(self, lif_thresholds=(1.0, 1.0, 1.0)) -> None:
        super().__init__()
        self.convolutions = nn.ModuleList(
            nn.Conv2d(source, target, kernel, stride=2, padding=kernel // 2, bias=False)
            for source, target, kernel in STAGES
        )
        self.neurons = nn.ModuleList(
            snn.Leaky(beta=0.9, threshold=threshold, reset_mechanism="subtract")
            for threshold in lif_thresholds
        )
        feature_count = 3 * N_BINS * STAGES[-1][1] * POOL_SIZE**2
        self.readout = nn.Linear(feature_count, N_CLASSES)
        self.xyz_readout = nn.Linear(3, N_CLASSES, bias=False)
        nn.init.zeros_(self.xyz_readout.weight)

    def _chunk(self, frames, *states):
        activations = frames.float()
        end_states = []
        counts = []
        for conv, lif, state in zip(self.convolutions, self.neurons, states):
            currents = conv(activations.flatten(0, 1)).unflatten(0, activations.shape[:2])
            spikes = []
            for current in currents.unbind(dim=0):
                spike, state = lif(current, state)
                spikes.append(spike)
            activations = torch.stack(spikes)
            end_states.append(state)
            counts.append(activations.detach().sum(dim=(0, 2, 3, 4)))
        pooled = spike_sum_pool(activations.sum(dim=0), POOL_SIZE, POOL_SIZE)
        return pooled, torch.stack(counts), *end_states

    def forward(self, frames, mean_xyz):
        steps, planes, _, height, width = frames.shape
        if steps < N_BINS or planes != 3:
            raise ValueError("Expected at least four time steps and exactly three projections")
        states = []
        for _, channels, _ in STAGES:
            height, width = (height + 1) // 2, (width + 1) // 2
            states.append(mean_xyz.new_zeros(planes, channels, height, width))
        bins = []
        spike_counts = []
        for index in range(N_BINS):
            start, stop = index * steps // N_BINS, (index + 1) * steps // N_BINS
            chunks = []
            for chunk in frames[start:stop].split(CHUNK_STEPS, dim=0):
                if self.training and torch.is_grad_enabled():
                    pooled, counts, *states = checkpoint(self._chunk, chunk, *states, use_reentrant=False)
                else:
                    pooled, counts, *states = self._chunk(chunk, *states)
                chunks.append(pooled)
                spike_counts.append(counts)
            bins.append(torch.stack(chunks).sum(dim=0))
        features = torch.stack(bins, dim=1).reshape(1, -1)
        return self.readout(features) + self.xyz_readout(mean_xyz), torch.stack(spike_counts).sum(dim=0)
