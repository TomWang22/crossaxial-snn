"""Three-branch Conv2d + LIF prototype for synthetic forward passes.

October 5 proposal requirements implemented here
-----------------------------------------------
- One convolutional LIF path each for the XY, YZ, and XZ event frames.
- Default ``share_conv=True``: ONE shared ``Conv2d`` weight tensor applied to
  all three planes (weight sharing across planes, not a 3-channel convolution).
  Independent LIF membrane state is kept per plane.
- Legacy ``share_conv=False``: three unshared ``Conv2d`` modules (UCI HAR
  Stage-A checkpoints).
- Branch representations are concatenated.
- A final linear layer maps the joined vector to K activity logits.

Provisional choices (not in the proposal)
-----------------------------------------
- Dense occupancy frames already produced by ``events_to_frames``.
- ``snntorch.Leaky``, subtract reset, ``reset_delay=True`` (library default).
- Stride-4 conv, kernel 5, padding 2, as the first cost-reduced spatial design.
  On a 224×224 frame this yields a 56×56 map. The encoder mapping is unchanged.
- Spike-count sum pooling. Default grid is 4×4. ``7×7`` and ``28×28`` are
  accepted configurations; they are not removed by this default.
- Four ordered temporal bins of those pooled spike counts.
- Fixed β = 0.9 unless ``learn_beta=True`` is set explicitly.
- Conv bias off, so an all-zero plane stays at zero membrane and zero spikes.
- K is an argument. It is not inferred from a dataset.

Nothing in this module trains on recordings or reports activity-recognition
accuracy. A fixed-β forward pass is a wiring check, not evidence that the
network has learned a temporal pattern.

Shapes, default config, input ``(B, T, 1, 224, 224)`` per plane
----------------------------------------------------------------
- Conv current / spikes / membrane per branch: ``(B, T, 8, 56, 56)``
- Stacked across planes: ``(B, 3, T, 8, 56, 56)``
- After 4×4 spike sum-pool and 4 temporal bins:
  ``branch_bins`` is ``(B, 3, 4, 8, 4, 4)``
- Joined features: ``(B, 1536)``
- Logits: ``(B, K)``

Feature width ``F = 3 × n_bins × C × Ph × Pw``:

- 4×4 pool: ``F = 1536``; linear parameters ``1536 K + K``
- 7×7 pool: ``F = 4704``; linear parameters ``4704 K + K``
- 28×28 pool: ``F = 75264``; linear parameters ``75264 K + K``

The 28×28 grid is a 2×2 sum on the 56×56 stride-4 map (8×8 encoder pixels,
about 0.179 g). It is larger than the default head and still far smaller
than a linear layer on the full 56×56 map.

LIF update used here (snnTorch 1.0.0, ``reset_delay=True``)
------------------------------------------------------------
Let ``U[-1] = 0`` and ``S[-1] = 0``. For each branch step ``t``:

    R[t] = 1{U[t-1] > θ}
    U[t] = β U[t-1] + I[t] - R[t] θ
    S[t] = 1{U[t] > θ}

``I[t] = W * X[t]`` when bias is off. ``W * X[t]`` reads only the current
frame. ``U`` and ``R`` carry the previous steps. Each ``forward`` starts from
``U[-1] = 0``, so windows do not share membrane state.

Temporal bin ``i`` sums spikes whose sample index lies in
``[floor(i T / n_bins), floor((i+1) T / n_bins))``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import snntorch as snn
import torch
import torch.nn as nn


def conv_out_size(size: int, kernel: int, stride: int, padding: int) -> int:
    """Spatial size after ``Conv2d`` for one image axis."""
    return (size + 2 * padding - kernel) // stride + 1


def readout_feature_count(
    n_branches: int,
    n_bins: int,
    channels: int,
    pool_h: int,
    pool_w: int,
) -> int:
    """Width of the concatenated vector that enters the linear layer."""
    return n_branches * n_bins * channels * pool_h * pool_w


def linear_parameter_count(features: int, n_classes: int) -> int:
    """Weight matrix plus bias for ``Linear(features, n_classes)``."""
    return features * n_classes + n_classes


def spike_sum_pool(x: torch.Tensor, out_h: int, out_w: int) -> torch.Tensor:
    """Sum NCHW activations into ``(N, C, out_h, out_w)``.

    Pixel ``(y, x)`` is added to bin ``(y * out_h // H, x * out_w // W)``.
    Every input pixel is counted once. Equal bins when ``H`` is divisible
    by ``out_h`` and ``W`` by ``out_w``.
    """
    if x.ndim != 4:
        raise ValueError(f"spike_sum_pool expects NCHW; got ndim={x.ndim}")
    n, c, height, width = x.shape
    if out_h < 1 or out_w < 1 or out_h > height or out_w > width:
        raise ValueError(
            f"pool {(out_h, out_w)} is outside the map {(height, width)}"
        )
    if height % out_h == 0 and width % out_w == 0:
        bin_h = height // out_h
        bin_w = width // out_w
        return x.reshape(n, c, out_h, bin_h, out_w, bin_w).sum(dim=(3, 5))

    y_bin = (torch.arange(height, device=x.device) * out_h) // height
    x_bin = (torch.arange(width, device=x.device) * out_w) // width
    flat_bin = (y_bin.view(height, 1) * out_w + x_bin.view(1, width)).reshape(-1)
    src = x.reshape(n * c, height * width)
    acc = x.new_zeros(n * c, out_h * out_w)
    acc.scatter_add_(1, flat_bin.unsqueeze(0).expand(n * c, -1), src)
    return acc.view(n, c, out_h, out_w)


def temporal_spike_bins(pooled: torch.Tensor, n_bins: int) -> torch.Tensor:
    """Sum a ``(B, T, C, Ph, Pw)`` spike pool into ``(B, n_bins, C, Ph, Pw)``.

    Bin ``i`` covers sample indices
    ``[floor(i T / n_bins), floor((i+1) T / n_bins))``.
    """
    if pooled.ndim != 5:
        raise ValueError(
            f"temporal_spike_bins expects (B, T, C, Ph, Pw); got {tuple(pooled.shape)}"
        )
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1; got {n_bins}")
    batch, time_steps, channels, pool_h, pool_w = pooled.shape
    bins = []
    for i in range(n_bins):
        start = (i * time_steps) // n_bins
        end = ((i + 1) * time_steps) // n_bins
        if end <= start:
            bins.append(pooled.new_zeros(batch, channels, pool_h, pool_w))
        else:
            bins.append(pooled[:, start:end].sum(dim=1))
    return torch.stack(bins, dim=1)


@dataclass(frozen=True)
class ThreeBranchConfig:
    """Hyperparameters for the three-plane Conv+LIF classifier.

    ``n_classes`` is K, supplied by the caller. ``learn_beta`` defaults to
    False so a wiring test is not mistaken for learned leak. ``spatial_pool``
    is the sum-pool grid ``(Ph, Pw)``.

    ``share_conv=True`` (default): one shared ``Conv2d`` applied to XY, YZ, and
    XZ with independent LIF membranes. ``share_conv=False``: legacy three
    unshared convolutions (UCI HAR Stage-A checkpoint layout).
    """

    in_channels: int = 1
    out_channels: int = 8
    kernel_size: int = 5
    stride: int = 4
    padding: int = 2
    beta: float = 0.9
    threshold: float = 1.0
    learn_beta: bool = False
    reset_mechanism: str = "subtract"
    bias: bool = False
    spatial_pool: Tuple[int, int] = (4, 4)
    n_temporal_bins: int = 4
    n_classes: int = 4
    share_conv: bool = True
    # LODO V_B only. Default False preserves E0–E3 / historical checkpoints.
    readout_layernorm: bool = False

    def __post_init__(self) -> None:
        pool_h, pool_w = self.spatial_pool
        if self.out_channels < 1 or self.n_classes < 1 or self.n_temporal_bins < 1:
            raise ValueError("channels, classes, and temporal bins must be >= 1")
        if pool_h < 1 or pool_w < 1:
            raise ValueError(f"spatial_pool must be positive; got {self.spatial_pool}")
        if self.stride < 1 or self.kernel_size < 1 or self.padding < 0:
            raise ValueError("kernel, stride, and padding are out of range")


def temporal_bin_index(time_steps: int, n_bins: int) -> list[int]:
    """Bin id of each timestep, using the same edges as ``temporal_spike_bins``."""
    if time_steps < 1 or n_bins < 1:
        raise ValueError(f"time_steps and n_bins must be >= 1; got {time_steps}, {n_bins}")
    index = [-1] * time_steps
    for bin_id in range(n_bins):
        start = (bin_id * time_steps) // n_bins
        end = ((bin_id + 1) * time_steps) // n_bins
        for t in range(start, end):
            index[t] = bin_id
    if any(bin_id < 0 for bin_id in index):
        raise ValueError("temporal bins do not cover every timestep")
    return index


@dataclass
class ThreeBranchTrainOutput:
    """Training forward. No full-resolution spike or membrane stacks.

        ``branch_bins`` matches :class:`ThreeBranchOutput`. ``spike_counts``
        and ``active_counts`` are ``(B, 3)`` in plane order XY, YZ, XZ.
        Both counts are detached from the autograd graph. ``active_counts``
        is the number of units that spiked at least once.
    """

    logits: torch.Tensor
    features: torch.Tensor
    branch_bins: torch.Tensor
    spike_counts: torch.Tensor
    active_counts: torch.Tensor


@dataclass
class ThreeBranchOutput:
    """Tensors from one window forward.

    ``spikes`` and ``mem`` are ``(B, 3, T, C, H', W')`` with plane order
    XY, YZ, XZ. ``branch_bins`` is ``(B, 3, n_bins, C, Ph, Pw)``.
    ``features`` is the concatenation ``(B, F)``. ``logits`` is ``(B, K)``.
    """

    logits: torch.Tensor
    features: torch.Tensor
    branch_bins: torch.Tensor
    spikes: torch.Tensor
    mem: torch.Tensor


def _make_conv(config: ThreeBranchConfig) -> nn.Conv2d:
    return nn.Conv2d(
        in_channels=config.in_channels,
        out_channels=config.out_channels,
        kernel_size=config.kernel_size,
        stride=config.stride,
        padding=config.padding,
        bias=config.bias,
    )


def _make_lif(config: ThreeBranchConfig) -> snn.Leaky:
    return snn.Leaky(
        beta=config.beta,
        threshold=config.threshold,
        learn_beta=config.learn_beta,
        reset_mechanism=config.reset_mechanism,
    )


class PlaneLIF(nn.Module):
    """LIF membrane for one plane. Convolution is supplied externally when shared.

    Membrane init uses ``zeros_like`` so state follows the current/input device
    (CPU, CUDA, or MPS) without hard-coded host allocations.
    """

    def __init__(self, config: ThreeBranchConfig) -> None:
        super().__init__()
        self.config = config
        self.lif = _make_lif(config)

    def forward_currents(
        self, currents: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run LIF on ``(B, T, C, H, W)`` pre-convolution currents."""
        if currents.ndim != 5:
            raise ValueError(
                f"currents must be (B, T, C, H, W); got {tuple(currents.shape)}"
            )
        spike_steps = []
        mem_steps = []
        mem: Optional[torch.Tensor] = None
        for t in range(currents.size(1)):
            if mem is None:
                # Device-portable: inherits CUDA/MPS/CPU from currents.
                mem = torch.zeros_like(currents[:, t])
            spk, mem = self.lif(currents[:, t], mem)
            spike_steps.append(spk)
            mem_steps.append(mem)
        return torch.stack(spike_steps, dim=1), torch.stack(mem_steps, dim=1)

    def forward_bins_from_currents(
        self, currents: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = self.config
        pool_h, pool_w = cfg.spatial_pool
        time_steps = currents.size(1)
        bin_of = temporal_bin_index(time_steps, cfg.n_temporal_bins)
        grouped: list[list[torch.Tensor]] = [[] for _ in range(cfg.n_temporal_bins)]
        spike_count = torch.zeros(currents.shape[0], device=currents.device, dtype=torch.float32)
        active: Optional[torch.Tensor] = None
        mem: Optional[torch.Tensor] = None
        for t in range(time_steps):
            if mem is None:
                mem = torch.zeros_like(currents[:, t])
            spk, mem = self.lif(currents[:, t], mem)
            height, width = spk.shape[-2:]
            if pool_h > height or pool_w > width:
                raise ValueError(
                    f"spatial_pool {(pool_h, pool_w)} exceeds conv map {(height, width)}"
                )
            grouped[bin_of[t]].append(spike_sum_pool(spk, pool_h, pool_w))
            spike_count = spike_count + spk.detach().sum(dim=(1, 2, 3))
            fired = spk.detach() > 0
            if active is None:
                active = fired.clone()
            else:
                active.logical_or_(fired)
        bins: list[torch.Tensor] = []
        template = next(group[0] for group in grouped if group)
        for group in grouped:
            if group:
                bins.append(torch.stack(group, dim=0).sum(dim=0))
            else:
                bins.append(template.new_zeros(template.shape))
        if active is None:
            active_count = torch.zeros(currents.shape[0], device=currents.device, dtype=torch.float32)
        else:
            active_count = active.sum(dim=(1, 2, 3)).to(dtype=torch.float32)
        return torch.stack(bins, dim=1), spike_count, active_count


class PlaneConvLIF(nn.Module):
    """Legacy one-plane Conv2d + LIF with unshared convolutional weights."""

    def __init__(self, config: ThreeBranchConfig) -> None:
        super().__init__()
        self.config = config
        self.conv = _make_conv(config)
        self.lif = _make_lif(config)

    def forward(self, frames: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if frames.ndim != 5:
            raise ValueError(
                f"frames must be (B, T, C, H, W); got {tuple(frames.shape)}"
            )
        if frames.size(2) != self.config.in_channels:
            raise ValueError(
                f"expected in_channels={self.config.in_channels}, got {frames.size(2)}"
            )
        spike_steps = []
        mem_steps = []
        mem: Optional[torch.Tensor] = None
        for t in range(frames.size(1)):
            current = self.conv(frames[:, t])
            if mem is None:
                mem = torch.zeros_like(current)
            spk, mem = self.lif(current, mem)
            spike_steps.append(spk)
            mem_steps.append(mem)
        return torch.stack(spike_steps, dim=1), torch.stack(mem_steps, dim=1)

    def forward_bins(
        self, frames: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if frames.ndim != 5:
            raise ValueError(
                f"frames must be (B, T, C, H, W); got {tuple(frames.shape)}"
            )
        if frames.size(2) != self.config.in_channels:
            raise ValueError(
                f"expected in_channels={self.config.in_channels}, got {frames.size(2)}"
            )
        cfg = self.config
        pool_h, pool_w = cfg.spatial_pool
        time_steps = frames.size(1)
        bin_of = temporal_bin_index(time_steps, cfg.n_temporal_bins)
        grouped: list[list[torch.Tensor]] = [[] for _ in range(cfg.n_temporal_bins)]
        spike_count = torch.zeros(frames.shape[0], device=frames.device, dtype=torch.float32)
        active: Optional[torch.Tensor] = None
        mem: Optional[torch.Tensor] = None
        for t in range(time_steps):
            current = self.conv(frames[:, t])
            if mem is None:
                mem = torch.zeros_like(current)
            spk, mem = self.lif(current, mem)
            height, width = spk.shape[-2:]
            if pool_h > height or pool_w > width:
                raise ValueError(
                    f"spatial_pool {(pool_h, pool_w)} exceeds conv map {(height, width)}"
                )
            grouped[bin_of[t]].append(spike_sum_pool(spk, pool_h, pool_w))
            spike_count = spike_count + spk.detach().sum(dim=(1, 2, 3))
            fired = spk.detach() > 0
            if active is None:
                active = fired.clone()
            else:
                active.logical_or_(fired)
        bins: list[torch.Tensor] = []
        template = next(group[0] for group in grouped if group)
        for group in grouped:
            if group:
                bins.append(torch.stack(group, dim=0).sum(dim=0))
            else:
                bins.append(template.new_zeros(template.shape))
        if active is None:
            active_count = torch.zeros(frames.shape[0], device=frames.device, dtype=torch.float32)
        else:
            active_count = active.sum(dim=(1, 2, 3)).to(dtype=torch.float32)
        return torch.stack(bins, dim=1), spike_count, active_count

    def spatial_out_size(self, height: int, width: int) -> Tuple[int, int]:
        cfg = self.config
        return (
            conv_out_size(height, cfg.kernel_size, cfg.stride, cfg.padding),
            conv_out_size(width, cfg.kernel_size, cfg.stride, cfg.padding),
        )


class CrossAxialThreeBranch(nn.Module):
    """XY, YZ, and XZ planes with shared or unshared Conv2d, then LIF and readout.

    Shared mode applies one ``Conv2d`` weight set to each plane's frames. That is
    weight sharing across planes, not a single convolution with three input
    channels. Each plane still has its own LIF membrane state.
    """

    def __init__(self, config: Optional[ThreeBranchConfig] = None) -> None:
        super().__init__()
        self.config = config or ThreeBranchConfig()
        if self.config.share_conv:
            self.conv = _make_conv(self.config)
            self.xy = PlaneLIF(self.config)
            self.yz = PlaneLIF(self.config)
            self.xz = PlaneLIF(self.config)
        else:
            self.xy = PlaneConvLIF(self.config)
            self.yz = PlaneConvLIF(self.config)
            self.xz = PlaneConvLIF(self.config)
        self.readout = nn.Linear(self.feature_count(), self.config.n_classes)
        if self.config.readout_layernorm:
            self.readout_layernorm = nn.LayerNorm(
                self.feature_count(), eps=1e-5, elementwise_affine=True
            )
        else:
            self.readout_layernorm = None

    def feature_count(self) -> int:
        cfg = self.config
        pool_h, pool_w = cfg.spatial_pool
        return readout_feature_count(
            3, cfg.n_temporal_bins, cfg.out_channels, pool_h, pool_w
        )

    def _apply_readout(self, features: torch.Tensor) -> torch.Tensor:
        """Map pooled features to logits; optional LayerNorm is V_B-only."""
        if self.readout_layernorm is not None:
            features = self.readout_layernorm(features)
        return self.readout(features)

    def _plane_currents(self, frames: torch.Tensor) -> torch.Tensor:
        steps = [self.conv(frames[:, t]) for t in range(frames.size(1))]
        return torch.stack(steps, dim=1)

    def forward(
        self,
        xy: torch.Tensor,
        yz: torch.Tensor,
        xz: torch.Tensor,
    ) -> ThreeBranchOutput:
        if xy.shape != yz.shape or xy.shape != xz.shape:
            raise ValueError(
                "XY, YZ, and XZ frames must share a shape; "
                f"got {tuple(xy.shape)}, {tuple(yz.shape)}, {tuple(xz.shape)}"
            )
        plane_spikes = []
        plane_mem = []
        plane_bins = []
        pool_h, pool_w = self.config.spatial_pool
        if self.config.share_conv:
            plane_iter = (
                (self.xy, self._plane_currents(xy)),
                (self.yz, self._plane_currents(yz)),
                (self.xz, self._plane_currents(xz)),
            )
            for plane, currents in plane_iter:
                spikes, mem = plane.forward_currents(currents)
                height, width = spikes.shape[-2:]
                if pool_h > height or pool_w > width:
                    raise ValueError(
                        f"spatial_pool {(pool_h, pool_w)} exceeds conv map {(height, width)}"
                    )
                pooled_steps = [
                    spike_sum_pool(spikes[:, t], pool_h, pool_w)
                    for t in range(spikes.size(1))
                ]
                pooled = torch.stack(pooled_steps, dim=1)
                bins = temporal_spike_bins(pooled, self.config.n_temporal_bins)
                plane_spikes.append(spikes)
                plane_mem.append(mem)
                plane_bins.append(bins)
        else:
            for branch, frames in ((self.xy, xy), (self.yz, yz), (self.xz, xz)):
                spikes, mem = branch(frames)
                height, width = spikes.shape[-2:]
                if pool_h > height or pool_w > width:
                    raise ValueError(
                        f"spatial_pool {(pool_h, pool_w)} exceeds conv map {(height, width)}"
                    )
                pooled_steps = [
                    spike_sum_pool(spikes[:, t], pool_h, pool_w)
                    for t in range(spikes.size(1))
                ]
                pooled = torch.stack(pooled_steps, dim=1)
                bins = temporal_spike_bins(pooled, self.config.n_temporal_bins)
                plane_spikes.append(spikes)
                plane_mem.append(mem)
                plane_bins.append(bins)

        spikes_out = torch.stack(plane_spikes, dim=1)
        mem_out = torch.stack(plane_mem, dim=1)
        branch_bins = torch.stack(plane_bins, dim=1)
        features = branch_bins.flatten(start_dim=1)
        logits = self._apply_readout(features)
        return ThreeBranchOutput(
            logits=logits,
            features=features,
            branch_bins=branch_bins,
            spikes=spikes_out,
            mem=mem_out,
        )

    def forward_spike_timeseries(
        self,
        xy: torch.Tensor,
        yz: torch.Tensor,
        xz: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return per-timestep spike counts and a fired-neuron OR mask.

        Avoids materializing full ``(B,3,T,C,H,W)`` spike stacks (needed for
        long PAMAP2 windows). Counts are ``(B, 3, T)``. The fired mask is
        ``(B, 3, C, H, W)`` boolean (OR over time). Logits are not returned.
        """
        if xy.shape != yz.shape or xy.shape != xz.shape:
            raise ValueError(
                "XY, YZ, and XZ frames must share a shape; "
                f"got {tuple(xy.shape)}, {tuple(yz.shape)}, {tuple(xz.shape)}"
            )
        batch, time_steps = xy.shape[0], xy.shape[1]
        counts = xy.new_zeros((batch, 3, time_steps))
        fired: list[Optional[torch.Tensor]] = [None, None, None]
        planes = ((0, self.xy, xy), (1, self.yz, yz), (2, self.xz, xz))
        for plane_i, plane_mod, frames in planes:
            mem: Optional[torch.Tensor] = None
            active: Optional[torch.Tensor] = None
            for t in range(time_steps):
                if self.config.share_conv:
                    current = self.conv(frames[:, t])
                    if mem is None:
                        mem = torch.zeros_like(current)
                    spk, mem = plane_mod.lif(current, mem)
                else:
                    current = plane_mod.conv(frames[:, t])
                    if mem is None:
                        mem = torch.zeros_like(current)
                    spk, mem = plane_mod.lif(current, mem)
                counts[:, plane_i, t] = spk.detach().sum(dim=(1, 2, 3))
                hit = spk.detach() > 0
                if active is None:
                    active = hit.clone()
                else:
                    active.logical_or_(hit)
            fired[plane_i] = active
        assert fired[0] is not None and fired[1] is not None and fired[2] is not None
        return counts, torch.stack(fired, dim=1)

    def forward_train(
        self,
        xy: torch.Tensor,
        yz: torch.Tensor,
        xz: torch.Tensor,
    ) -> ThreeBranchTrainOutput:
        """Same bins and logits as ``forward``, without returned trace stacks."""
        if xy.shape != yz.shape or xy.shape != xz.shape:
            raise ValueError(
                "XY, YZ, and XZ frames must share a shape; "
                f"got {tuple(xy.shape)}, {tuple(yz.shape)}, {tuple(xz.shape)}"
            )
        plane_bins = []
        plane_counts = []
        plane_active = []
        if self.config.share_conv:
            for plane, frames in ((self.xy, xy), (self.yz, yz), (self.xz, xz)):
                currents = self._plane_currents(frames)
                bins, count, active = plane.forward_bins_from_currents(currents)
                plane_bins.append(bins)
                plane_counts.append(count)
                plane_active.append(active)
        else:
            for branch, frames in ((self.xy, xy), (self.yz, yz), (self.xz, xz)):
                bins, count, active = branch.forward_bins(frames)
                plane_bins.append(bins)
                plane_counts.append(count)
                plane_active.append(active)
        branch_bins = torch.stack(plane_bins, dim=1)
        features = branch_bins.flatten(start_dim=1)
        logits = self._apply_readout(features)
        return ThreeBranchTrainOutput(
            logits=logits,
            features=features,
            branch_bins=branch_bins,
            spike_counts=torch.stack(plane_counts, dim=1),
            active_counts=torch.stack(plane_active, dim=1),
        )
