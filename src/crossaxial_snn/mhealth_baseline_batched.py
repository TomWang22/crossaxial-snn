"""Batched execution of the unchanged shared-Conv MHEALTH baseline.

Inputs are ``frames[B,T,3,1,H,W]`` in XY/YZ/XZ order and ``means[B,3]``.
The default configuration remains 1->8, kernel5/stride4/pad2, subtract-reset
LIF with beta0.9 and threshold1, four temporal bins, and 4x4 sum pooling.
No image resizing or timestep subsampling is performed here.

The inherited parameter/buffer names exactly match MHealthMeanXYZReadout.
Three planes share convolutional weights and equal fixed neuron settings;
their membranes are independent entries in the combined batch dimension.
"""

import torch
from torch.utils.checkpoint import checkpoint

from crossaxial_snn.mhealth_training import MHealthMeanXYZReadout
from crossaxial_snn.three_branch import ThreeBranchConfig, conv_out_size, spike_sum_pool


class MHealthBaselineBatched(MHealthMeanXYZReadout):
    """Return ``(logits[B,11], counts[B,3] | None)`` for independent windows.

    ``checkpoint_steps=None`` disables activation recomputation; otherwise
    chunks are at most that many timesteps and never cross a temporal bin.
    Spike counts are diagnostic-only and can be omitted without changing
    the model's logits or gradients.
    """

    def __init__(self, checkpoint_steps=25, collect_spike_counts=False):
        if checkpoint_steps is not None and (
            isinstance(checkpoint_steps, bool)
            or not isinstance(checkpoint_steps, int)
            or checkpoint_steps < 1
        ):
            raise ValueError('checkpoint_steps must be a positive integer or None')
        super().__init__(ThreeBranchConfig(n_classes=11, share_conv=True))
        self.checkpoint_steps = checkpoint_steps
        self.collect_spike_counts = collect_spike_counts

    def load_state_dict(self, state_dict, strict=True, assign=False):
        # Combining planes is equivalent only with their original equal,
        # fixed LIF settings. Do not silently discard a modified plane's
        # different threshold/beta from a foreign checkpoint.
        for suffix in ('threshold', 'graded_spikes_factor', 'reset_mechanism_val', 'beta'):
            values = [state_dict.get(f'{plane}.lif.{suffix}') for plane in ('xy', 'yz', 'xz')]
            if all(value is not None for value in values):
                if not all(torch.equal(values[0], value) for value in values[1:]):
                    raise ValueError(f'Combined baseline requires equal plane LIF {suffix}')
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _batched_chunk(self, chunk, state):
        # Conv2d handles all B*T*planes together. LIF retains its required
        # chronological recurrence while advancing all B*planes together.
        batch, steps, planes, channels, height, width = chunk.shape
        currents = self.conv(chunk.reshape(-1, channels, height, width).float())
        currents = currents.reshape(batch, steps, planes, *currents.shape[1:])
        spike_sum = torch.zeros_like(state)
        for t in range(steps):
            current = currents[:, t].reshape_as(state)
            spike, state = self.xy.lif(current, state)
            spike_sum = spike_sum + spike
        pooled = spike_sum_pool(spike_sum, *self.config.spatial_pool)
        if self.collect_spike_counts:
            counts = spike_sum.detach().sum(dim=(1, 2, 3)).reshape(batch, planes)
        else:
            counts = state.new_empty(0)
        return pooled, counts, state

    def forward(self, frames, means):
        if frames.ndim != 6 or frames.shape[2:4] != (3, 1):
            raise ValueError('frames must have shape [B,T,3,1,H,W]')
        batch, steps, planes, _, height, width = frames.shape
        if batch < 1 or steps < self.config.n_temporal_bins:
            raise ValueError('Expected a nonempty batch with at least four timesteps')
        if means.shape != (batch, 3):
            raise ValueError('means must have shape [B,3]')
        if frames.device != means.device:
            raise ValueError('frames and means must be on the same device')
        output_height = conv_out_size(height, self.config.kernel_size,
                                      self.config.stride, self.config.padding)
        output_width = conv_out_size(width, self.config.kernel_size,
                                     self.config.stride, self.config.padding)
        state = means.new_zeros(batch * planes, self.config.out_channels,
                                output_height, output_width)
        plane_bins = []
        all_counts = []
        for index in range(self.config.n_temporal_bins):
            start = index * steps // self.config.n_temporal_bins
            stop = (index + 1) * steps // self.config.n_temporal_bins
            # Without activation checkpointing, still use temporal bins to
            # bound the convolution's live activation tensor.
            length = self.checkpoint_steps or stop - start
            bin_parts = []
            for chunk in frames[:, start:stop].split(length, dim=1):
                if self.checkpoint_steps and self.training and torch.is_grad_enabled():
                    pooled, counts, state = checkpoint(
                        self._batched_chunk, chunk, state, use_reentrant=False,
                    )
                else:
                    pooled, counts, state = self._batched_chunk(chunk, state)
                bin_parts.append(pooled)
                if self.collect_spike_counts:
                    all_counts.append(counts)
            pooled = torch.stack(bin_parts).sum(dim=0)
            plane_bins.append(pooled.reshape(batch, planes, self.config.out_channels,
                                              *self.config.spatial_pool))
        # Preserve original [B,plane,temporal_bin,channel,pool_y,pool_x]
        # readout layout, rather than concatenating planes inside each bin.
        features = torch.stack(plane_bins, dim=2).flatten(start_dim=1)
        logits = self.readout(features) + self.xyz_readout(means)
        counts = torch.stack(all_counts).sum(dim=0) if self.collect_spike_counts else None
        return logits, counts
