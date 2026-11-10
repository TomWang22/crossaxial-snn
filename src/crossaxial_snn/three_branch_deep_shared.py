"""Experimental deeper shared-Conv backbone (NEW arm — not the sealed 1-layer V_A).

Planes XY/YZ/XZ share the same Conv stack weights; each plane keeps an independent LIF.
Default stack: 2× Conv2d (1→8→8), kernel 5, stride 2 then 2, padding 2 → 56×56 map
to match the sealed spatial size after the historical stride-4 layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn

from crossaxial_snn.three_branch import (
    PlaneLIF,
    ThreeBranchConfig,
    ThreeBranchTrainOutput,
    conv_out_size,
    readout_feature_count,
    spike_sum_pool,
    temporal_spike_bins,
)


@dataclass
class DeepSharedConfig:
    """Two shared Conv2d layers; LIF still one stage after the stack."""

    in_channels: int = 1
    hidden_channels: int = 8
    out_channels: int = 8
    kernel_size: int = 5
    stride1: int = 2
    stride2: int = 2
    padding: int = 2
    beta: float = 0.9
    threshold: float = 1.0
    learn_beta: bool = False
    reset_mechanism: str = "subtract"
    bias: bool = False
    spatial_pool: Tuple[int, int] = (4, 4)
    n_temporal_bins: int = 4
    n_classes: int = 12
    n_conv_layers: int = 2  # explicit: more than the sealed single layer

    def spatial_map(self) -> int:
        h = conv_out_size(224, self.kernel_size, self.stride1, self.padding)
        return conv_out_size(h, self.kernel_size, self.stride2, self.padding)


class CrossAxialThreeBranchDeepShared(nn.Module):
    """Shared multi-layer Conv across planes + independent LIF + readout."""

    def __init__(self, config: Optional[DeepSharedConfig] = None) -> None:
        super().__init__()
        self.config = config or DeepSharedConfig()
        cfg = self.config
        if cfg.n_conv_layers != 2:
            raise ValueError("this scaffold currently implements exactly 2 shared Conv layers")
        if cfg.spatial_map() != 56:
            raise ValueError(
                f"expected 56×56 map after 2× stride-2; got {cfg.spatial_map()}"
            )
        self.shared_conv = nn.Sequential(
            nn.Conv2d(
                cfg.in_channels,
                cfg.hidden_channels,
                kernel_size=cfg.kernel_size,
                stride=cfg.stride1,
                padding=cfg.padding,
                bias=cfg.bias,
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                cfg.hidden_channels,
                cfg.out_channels,
                kernel_size=cfg.kernel_size,
                stride=cfg.stride2,
                padding=cfg.padding,
                bias=cfg.bias,
            ),
        )
        lif_cfg = ThreeBranchConfig(
            out_channels=cfg.out_channels,
            beta=cfg.beta,
            threshold=cfg.threshold,
            learn_beta=cfg.learn_beta,
            reset_mechanism=cfg.reset_mechanism,
            bias=cfg.bias,
            spatial_pool=cfg.spatial_pool,
            n_temporal_bins=cfg.n_temporal_bins,
            n_classes=cfg.n_classes,
            share_conv=True,
        )
        self.xy = PlaneLIF(lif_cfg)
        self.yz = PlaneLIF(lif_cfg)
        self.xz = PlaneLIF(lif_cfg)
        self.readout = nn.Linear(self.feature_count(), cfg.n_classes)

    def feature_count(self) -> int:
        cfg = self.config
        ph, pw = cfg.spatial_pool
        return readout_feature_count(3, cfg.n_temporal_bins, cfg.out_channels, ph, pw)

    def _plane_currents(self, frames: torch.Tensor) -> torch.Tensor:
        # frames: (B, T, 1, H, W) → currents (B, T, C, 56, 56)
        batch, time_steps = frames.shape[0], frames.shape[1]
        steps = []
        for t in range(time_steps):
            steps.append(self.shared_conv(frames[:, t]))
        return torch.stack(steps, dim=1)

    def forward_train(
        self, xy: torch.Tensor, yz: torch.Tensor, xz: torch.Tensor
    ) -> ThreeBranchTrainOutput:
        cfg = self.config
        ph, pw = cfg.spatial_pool
        if xy.shape != yz.shape or xy.shape != xz.shape:
            raise ValueError(
                "XY, YZ, and XZ frames must share a shape; "
                f"got {tuple(xy.shape)}, {tuple(yz.shape)}, {tuple(xz.shape)}"
            )
        bins = []
        spike_counts = []
        active_counts = []
        for plane, frames in ((self.xy, xy), (self.yz, yz), (self.xz, xz)):
            currents = self._plane_currents(frames)
            spikes, _mem = plane.forward_currents(currents)
            height, width = spikes.shape[-2:]
            if ph > height or pw > width:
                raise ValueError(
                    f"spatial_pool {(ph, pw)} exceeds conv map {(height, width)}"
                )
            pooled = torch.stack(
                [spike_sum_pool(spikes[:, t], ph, pw) for t in range(spikes.size(1))],
                dim=1,
            )
            bins.append(temporal_spike_bins(pooled, cfg.n_temporal_bins))
            spike_counts.append(spikes.detach().sum(dim=(1, 2, 3, 4)))
            active_counts.append(
                (spikes.detach().sum(dim=1) > 0).float().sum(dim=(1, 2, 3))
            )
        branch_bins = torch.stack(bins, dim=1)
        features = branch_bins.flatten(start_dim=1)
        logits = self.readout(features)
        return ThreeBranchTrainOutput(
            logits=logits,
            features=features,
            branch_bins=branch_bins,
            spike_counts=torch.stack(spike_counts, dim=1),
            active_counts=torch.stack(active_counts, dim=1),
        )


def describe_deep_shared() -> dict:
    cfg = DeepSharedConfig()
    return {
        "name": "CrossAxialThreeBranchDeepShared",
        "n_conv_layers": cfg.n_conv_layers,
        "shared_across_planes": True,
        "layers": [
            {
                "index": 1,
                "Conv2d": f"({cfg.hidden_channels}, {cfg.in_channels}, {cfg.kernel_size}, {cfg.kernel_size})",
                "stride": cfg.stride1,
                "padding": cfg.padding,
            },
            {
                "index": 2,
                "Conv2d": f"({cfg.out_channels}, {cfg.hidden_channels}, {cfg.kernel_size}, {cfg.kernel_size})",
                "stride": cfg.stride2,
                "padding": cfg.padding,
            },
        ],
        "spatial_map": cfg.spatial_map(),
        "feature_count": CrossAxialThreeBranchDeepShared(cfg).feature_count(),
        "note": "NEW arm scaffold — not the sealed 1-layer Colab checkpoint",
    }
