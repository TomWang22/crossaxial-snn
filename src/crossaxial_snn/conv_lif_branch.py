"""XY-only Conv2d + LIF smoke-test branch (diagnostic prototype).

Source of truth for *intent*: Oct 5 proposal (conv + leaky spiking neurons;
temporal memory via membrane leak). This module is **not** the full 3-branch
network, training loop, or dataset pipeline.

Provisional smoke-test hyperparameters (NOT from the proposal):
``C=8``, ``kernel=5``, ``stride=1``, ``padding=2``, ``beta=0.9``,
``threshold=1.0``. Prefer ``H=W=32`` for CPU demos; full-encoder E2E keeps
``H=W=224`` with **short T** only (no silent spatial resize).

snnTorch LIF convention used here
---------------------------------
Neuron: ``snntorch.Leaky`` (docs:
https://snntorch.readthedocs.io/en/stable/snn.neurons_leaky.html ).

With default ``reset_mechanism=\"subtract\"``:

    U[t+1] = β U[t] + I_in[t+1] − R U_thr

where ``R=1`` when a reset is active and ``0`` otherwise. Spike when the
membrane exceeds threshold (surrogate gradient in train mode). Smoke test
keeps ``learn_beta=False`` (fixed β); learnable leak is a research option,
not chosen here. Default ``reset_delay=True`` (snnTorch 1.x): reset signal
is derived from the pre-update membrane and applied in the state update;
spike is read from the post-update membrane.

Conv2d bias on blank frames
---------------------------
Default ``bias=True`` (PyTorch Conv2d default). On all-zero occupancy frames,
nonzero bias still produces a constant ``I_in`` every step, so membrane does
**not** follow pure ``U ← βU`` leak. For isolated decay / controlled-current
diagnostics, set ``ConvLIFSmokeConfig(bias=False)`` (or zero bias tensors in
a test/notebook) — do **not** silently change the research-module default.

State policy
------------
- Membrane **persists across timesteps** inside one ``forward`` (one window).
- Membrane is **zero-initialized at the start of each ``forward``** — no
  carry across independent windows/batches.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import snntorch as snn

# Provisional smoke-test choices (NOT from Oct 5 proposal).
SMOKE_OUT_CHANNELS = 8
SMOKE_KERNEL_SIZE = 5
SMOKE_STRIDE = 1
SMOKE_PADDING = 2
SMOKE_BETA = 0.9
SMOKE_THRESHOLD = 1.0
SMOKE_SPATIAL = 32  # recommended H=W for first CPU demo


@dataclass(frozen=True)
class ConvLIFSmokeConfig:
    """Hyperparameters for the XY Conv+LIF smoke branch.

    ``bias`` defaults to ``True`` (unchanged research/module default). Set
    ``bias=False`` explicitly for isolated leak / known-current diagnostics
    so blank frames truly yield ``I_in=0``.
    """

    in_channels: int = 1
    out_channels: int = SMOKE_OUT_CHANNELS
    kernel_size: int = SMOKE_KERNEL_SIZE
    stride: int = SMOKE_STRIDE
    padding: int = SMOKE_PADDING
    beta: float = SMOKE_BETA
    threshold: float = SMOKE_THRESHOLD
    learn_beta: bool = False  # fixed for smoke; do not lock learnable form
    reset_mechanism: str = "subtract"
    bias: bool = True  # default on; False only for explicit diagnostic configs


def estimate_branch_memory_bytes(
    batch: int,
    time_steps: int,
    height: int,
    width: int,
    channels: int = SMOKE_OUT_CHANNELS,
    dtype_bytes: int = 4,
    store_full_traces: bool = True,
) -> dict:
    """Rough float activation memory for one XY Conv+LIF forward.

    Does **not** include optimizer state, CUDA workspace, or Conv workspace.
    Use before attempting ``H=W=224`` on CPU; prefer short ``T`` rather than
    silently resizing away from encoder ``IMAGE_SIZE``.

    Returns a dict of component byte estimates and a ``total_approx`` sum.
    """
    inp = batch * time_steps * 1 * height * width * dtype_bytes
    # Per-step conv current / mem / spikes; if traces kept for all T:
    per_t = batch * channels * height * width * dtype_bytes
    if store_full_traces:
        spikes = per_t * time_steps
        mem_trace = per_t * time_steps
        conv_live = per_t  # one step of current in the loop
    else:
        spikes = per_t
        mem_trace = per_t
        conv_live = per_t
    total = inp + spikes + mem_trace + conv_live
    return {
        "input_frames": inp,
        "spike_trace": spikes,
        "mem_trace": mem_trace,
        "conv_current_live": conv_live,
        "total_approx": total,
        "notes": (
            "float32 activations only; padding keeps H,W; "
            "excludes weights (~small), autograd graphs, and framework overhead"
        ),
    }


class XYConvLIFBranch(nn.Module):
    """Single-plane (XY) Conv2d → snn.Leaky over a time window.

    Shapes
    ------
    - Input ``frames``: ``(B, T, 1, H, W)`` (occupancy or synthetic).
    - Conv current per step: ``(B, C, H', W')`` with
      ``H' = floor((H + 2*padding - kernel) / stride) + 1``
      (same for ``W'``). Smoke defaults keep ``H'=H``, ``W'=W``.
    - Output ``spikes``, ``mem_trace``: each ``(B, T, C, H', W')``.

    Membrane persists across the ``T`` loop inside one call; each call
    starts from a fresh zero membrane (no cross-window state).
    """

    def __init__(self, config: Optional[ConvLIFSmokeConfig] = None) -> None:
        super().__init__()
        self.config = config or ConvLIFSmokeConfig()
        cfg = self.config
        self.conv = nn.Conv2d(
            in_channels=cfg.in_channels,
            out_channels=cfg.out_channels,
            kernel_size=cfg.kernel_size,
            stride=cfg.stride,
            padding=cfg.padding,
            bias=cfg.bias,
        )
        self.lif = snn.Leaky(
            beta=cfg.beta,
            threshold=cfg.threshold,
            learn_beta=cfg.learn_beta,
            reset_mechanism=cfg.reset_mechanism,
        )

    def forward(self, frames: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if frames.ndim != 5:
            raise ValueError(
                f"frames must be (B, T, 1, H, W); got shape {tuple(frames.shape)}"
            )
        if frames.size(2) != self.config.in_channels:
            raise ValueError(
                f"expected in_channels={self.config.in_channels}, "
                f"got {frames.size(2)}"
            )

        batch, time_steps, _, _, _ = frames.shape
        device = frames.device
        dtype = frames.dtype

        # Fresh membrane every forward → no leak between independent windows.
        mem: Optional[torch.Tensor] = None
        spike_steps = []
        mem_steps = []

        for t in range(time_steps):
            current = self.conv(frames[:, t])  # (B, C, H', W')
            if mem is None:
                mem = torch.zeros_like(current, device=device, dtype=dtype)
            spk, mem = self.lif(current, mem)
            spike_steps.append(spk)
            mem_steps.append(mem)

        spikes = torch.stack(spike_steps, dim=1)  # (B, T, C, H', W')
        mem_trace = torch.stack(mem_steps, dim=1)
        return spikes, mem_trace

    def spatial_out_size(self, height: int, width: int) -> Tuple[int, int]:
        """Return ``(H', W')`` after Conv2d for given spatial input size."""
        cfg = self.config
        h_out = (height + 2 * cfg.padding - cfg.kernel_size) // cfg.stride + 1
        w_out = (width + 2 * cfg.padding - cfg.kernel_size) // cfg.stride + 1
        return h_out, w_out
