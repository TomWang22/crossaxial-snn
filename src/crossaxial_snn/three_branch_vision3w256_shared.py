"""Vision3w256 — wider shared-Conv stem on 256² binary occupancy.

Meeting path (2026-11-16 deferred arm + 2026-11-18 binary lock):
  MORE filters/channels (≫ 8): 1→64→128→256
  H/W shrinks: 256→128→64→32
  Features lengthen: F=49152
  ONE shared Conv stack; independent LIF×3; named spike_sum_pool_4x4
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from crossaxial_snn.three_branch import (
    PlaneLIF,
    ThreeBranchConfig,
    ThreeBranchTrainOutput,
    conv_out_size,
    readout_feature_count,
    spike_sum_pool,
    temporal_bin_index,
)

VISION3W256_POOL_NAME = "spike_sum_pool_4x4"
VISION3W256_SPATIAL_POOL: Tuple[int, int] = (4, 4)
VISION3W256_CHANNELS: Tuple[int, int, int] = (64, 128, 256)
VISION3W256_IMAGE_SIZE = 256


@dataclass
class Vision3w256Config:
    """3-layer wider vision stem @ 256²; LIF after stack; shared Conv."""

    image_size: int = VISION3W256_IMAGE_SIZE
    in_channels: int = 1
    channels: Tuple[int, int, int] = VISION3W256_CHANNELS
    kernel_size: int = 5
    stride: int = 2
    padding: int = 2
    beta: float = 0.9
    threshold: float = 1.0
    learn_beta: bool = False
    reset_mechanism: str = "subtract"
    bias: bool = False
    spatial_pool: Tuple[int, int] = VISION3W256_SPATIAL_POOL
    pool_name: str = VISION3W256_POOL_NAME
    # Recompute shared_conv per timestep in backward — required for A100@T=300.
    grad_checkpoint: bool = True
    n_temporal_bins: int = 4
    n_classes: int = 8
    n_conv_layers: int = 3

    def map_sizes(self) -> Tuple[int, int, int]:
        h1 = conv_out_size(self.image_size, self.kernel_size, self.stride, self.padding)
        h2 = conv_out_size(h1, self.kernel_size, self.stride, self.padding)
        h3 = conv_out_size(h2, self.kernel_size, self.stride, self.padding)
        return h1, h2, h3

    def spatial_map(self) -> int:
        return self.map_sizes()[-1]

    def out_channels(self) -> int:
        return int(self.channels[-1])


class CrossAxialThreeBranchVision3w256(nn.Module):
    """Shared wider vision Conv stack + independent LIF×3 + named pool + Linear-K."""

    def __init__(self, config: Optional[Vision3w256Config] = None) -> None:
        super().__init__()
        self.config = config or Vision3w256Config()
        cfg = self.config
        if cfg.n_conv_layers != 3:
            raise ValueError("vision3w256 stem implements exactly 3 shared Conv layers")
        if len(cfg.channels) != 3:
            raise ValueError(f"expected 3 channel widths; got {cfg.channels}")
        if cfg.channels != VISION3W256_CHANNELS:
            raise ValueError(
                f"channels locked to {VISION3W256_CHANNELS}; got {cfg.channels}"
            )
        if cfg.pool_name != VISION3W256_POOL_NAME or cfg.spatial_pool != VISION3W256_SPATIAL_POOL:
            raise ValueError(
                f"pool must be named {VISION3W256_POOL_NAME}={VISION3W256_SPATIAL_POOL}; "
                f"got {cfg.pool_name}={cfg.spatial_pool}"
            )
        expected = (128, 64, 32) if cfg.image_size == 256 else None
        maps = cfg.map_sizes()
        if expected is not None and maps != expected:
            raise ValueError(f"expected map sizes {expected} for 256 input; got {maps}")
        c1, c2, c3 = cfg.channels
        self.shared_conv = nn.Sequential(
            nn.Conv2d(
                cfg.in_channels,
                c1,
                kernel_size=cfg.kernel_size,
                stride=cfg.stride,
                padding=cfg.padding,
                bias=cfg.bias,
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                c1,
                c2,
                kernel_size=cfg.kernel_size,
                stride=cfg.stride,
                padding=cfg.padding,
                bias=cfg.bias,
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                c2,
                c3,
                kernel_size=cfg.kernel_size,
                stride=cfg.stride,
                padding=cfg.padding,
                bias=cfg.bias,
            ),
        )
        lif_cfg = ThreeBranchConfig(
            out_channels=c3,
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
        return readout_feature_count(
            3, cfg.n_temporal_bins, cfg.out_channels(), ph, pw
        )

    def _conv_step(self, frame_t: torch.Tensor) -> torch.Tensor:
        """One shared-Conv step; checkpointed in train to avoid T×activation VRAM."""
        if self.training and self.config.grad_checkpoint:
            return checkpoint(self.shared_conv, frame_t, use_reentrant=False)
        return self.shared_conv(frame_t)

    def _plane_currents(self, frames: torch.Tensor) -> torch.Tensor:
        """Stack currents over T (eval / debug). Prefer fused forward_train for VRAM."""
        steps = [self._conv_step(frames[:, t]) for t in range(frames.size(1))]
        return torch.stack(steps, dim=1)

    def _plane_bins_online(
        self, plane: PlaneLIF, frames: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Conv→LIF→pool→temporal bins without stacking (B,T,C,H,W) activations."""
        cfg = self.config
        ph, pw = cfg.spatial_pool
        time_steps = frames.size(1)
        bin_of = temporal_bin_index(time_steps, cfg.n_temporal_bins)
        grouped: list[list[torch.Tensor]] = [[] for _ in range(cfg.n_temporal_bins)]
        spike_count = torch.zeros(
            frames.shape[0], device=frames.device, dtype=torch.float32
        )
        active: Optional[torch.Tensor] = None
        mem: Optional[torch.Tensor] = None
        for t in range(time_steps):
            cur = self._conv_step(frames[:, t])
            if mem is None:
                mem = torch.zeros_like(cur)
            spk, mem = plane.lif(cur, mem)
            height, width = spk.shape[-2:]
            if ph > height or pw > width:
                raise ValueError(
                    f"spatial_pool {(ph, pw)} exceeds conv map {(height, width)}"
                )
            grouped[bin_of[t]].append(spike_sum_pool(spk, ph, pw))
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
            active_count = torch.zeros(
                frames.shape[0], device=frames.device, dtype=torch.float32
            )
        else:
            active_count = active.sum(dim=(1, 2, 3)).to(dtype=torch.float32)
        return torch.stack(bins, dim=1), spike_count, active_count

    def forward(
        self, xy: torch.Tensor, yz: torch.Tensor, xz: torch.Tensor
    ) -> ThreeBranchTrainOutput:
        return self.forward_train(xy, yz, xz)

    def forward_train(
        self, xy: torch.Tensor, yz: torch.Tensor, xz: torch.Tensor
    ) -> ThreeBranchTrainOutput:
        if xy.shape != yz.shape or xy.shape != xz.shape:
            raise ValueError(
                "XY, YZ, and XZ frames must share a shape; "
                f"got {tuple(xy.shape)}, {tuple(yz.shape)}, {tuple(xz.shape)}"
            )
        bins = []
        spike_counts = []
        active_counts = []
        for plane, frames in ((self.xy, xy), (self.yz, yz), (self.xz, xz)):
            plane_bins, spike_count, active_count = self._plane_bins_online(
                plane, frames
            )
            bins.append(plane_bins)
            spike_counts.append(spike_count)
            active_counts.append(active_count)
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


def describe_vision3w256() -> dict:
    cfg = Vision3w256Config()
    model = CrossAxialThreeBranchVision3w256(cfg)
    c1, c2, c3 = cfg.channels
    h1, h2, h3 = cfg.map_sizes()
    return {
        "name": "CrossAxialThreeBranchVision3w256",
        "exp_id_hint": "snn_hand8_abhishek_extract_vision3w256",
        "n_conv_layers": cfg.n_conv_layers,
        "image_size": cfg.image_size,
        "shared_across_planes": True,
        "shared_means": "ONE Conv stack weight object applied to XY then YZ then XZ",
        "filters_per_layer": [
            {"layer": 1, "n_filters": c1, "in_channels": 1, "kernel": "5x5"},
            {"layer": 2, "n_filters": c2, "in_channels": c1, "kernel": "5x5"},
            {"layer": 3, "n_filters": c3, "in_channels": c2, "kernel": "5x5"},
        ],
        "layers": [
            {"index": 1, "in": 1, "out": c1, "stride": cfg.stride, "map": h1},
            {"index": 2, "in": c1, "out": c2, "stride": cfg.stride, "map": h2},
            {"index": 3, "in": c2, "out": c3, "stride": cfg.stride, "map": h3},
        ],
        "pool_name": cfg.pool_name,
        "spatial_pool": list(cfg.spatial_pool),
        "n_temporal_bins": cfg.n_temporal_bins,
        "feature_count": model.feature_count(),
        "n_classes": cfg.n_classes,
        "vs_thin_stem": "filters 64/128/256 >> retired 8-ch stem",
        "grad_checkpoint": cfg.grad_checkpoint,
        "note": (
            "Binary tip @ 256²; wider than vision3; not vision4 depth; no float gravbg; "
            "train uses per-timestep grad checkpoint + online LIF bins (A100 T=300)"
        ),
    }
