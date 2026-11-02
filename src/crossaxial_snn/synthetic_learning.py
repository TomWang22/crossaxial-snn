"""Controlled two-class learning loop on the existing three-branch model.

The samples are hand-built occupancy tensors on a 16×16 grid. That grid is a
computational test configuration. It is not the encoder's 224×224 research
resolution, and ``encode_window`` is not called.

Classes differ only in when a small block of events appears:

- class 0: the block is on at sample indices 0 and 1 (temporal bin 0)
- class 1: the same block is on at the last two indices (temporal bin 3 when
  ``T=8`` and there are four bins)

XY, YZ, and XZ receive the same pattern so every branch is in the graph.
Nothing here is an activity label from a public dataset.

Loss is ``torch.nn.CrossEntropyLoss`` on the linear logits. The optimizer is
Adam. Membrane state is the one already implemented in ``PlaneConvLIF``:
each ``forward`` starts from zeros and does not detach ``U`` between steps,
so backprop through time runs across that window and stops at the window
boundary. ``learn_beta`` stays off unless the config turns it on. A fixed-β
loss drop is not a learned timescale.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from crossaxial_snn.encoder import IMAGE_SIZE
from crossaxial_snn.three_branch import CrossAxialThreeBranch, ThreeBranchConfig

# Computational test grid. The encoder specification remains IMAGE_SIZE.
COMPUTATIONAL_GRID: int = 16


@dataclass(frozen=True)
class SyntheticLearnConfig:
    """Small CPU loop. ``height`` and ``width`` are not the research resolution."""

    seed: int = 0
    n_per_class: int = 8
    time_steps: int = 8
    height: int = COMPUTATIONAL_GRID
    width: int = COMPUTATIONAL_GRID
    steps: int = 25
    lr: float = 0.01
    learn_beta: bool = False
    spike_current: float = 0.6
    out_channels: int = 8

    @property
    def batch_size(self) -> int:
        return self.n_per_class * 2


@dataclass
class TemporalBatch:
    """One batch of independent windows. Planes are separate tensors."""

    xy: torch.Tensor
    yz: torch.Tensor
    xz: torch.Tensor
    labels: torch.Tensor


@dataclass
class SyntheticTrainReport:
    """Outputs of one synthetic run. Not a research result."""

    losses: list[float]
    logits: torch.Tensor
    predictions: torch.Tensor
    labels: torch.Tensor
    bin_means: torch.Tensor
    gradients_finite: bool
    n_parameters_updated: int
    model: CrossAxialThreeBranch
    batch: TemporalBatch


def generate_temporal_batch(config: SyntheticLearnConfig) -> TemporalBatch:
    """Deterministic early-versus-late occupancy batch.

    Within a class every window is the same block at the same times. A
    generator seeded by ``config.seed`` only shuffles order.
    """
    if config.height != COMPUTATIONAL_GRID or config.width != COMPUTATIONAL_GRID:
        if config.height == IMAGE_SIZE or config.width == IMAGE_SIZE:
            raise ValueError(
                "synthetic learning refuses the 224 research grid; "
                f"use COMPUTATIONAL_GRID={COMPUTATIONAL_GRID}"
            )
    n = config.n_per_class
    batch = n * 2
    frames = torch.zeros(batch, config.time_steps, 1, config.height, config.width)
    labels = torch.zeros(batch, dtype=torch.long)
    labels[n:] = 1
    y0 = config.height // 2
    x0 = config.width // 2
    early = (0, 1)
    late = (config.time_steps - 2, config.time_steps - 1)
    for i in range(batch):
        times = early if int(labels[i]) == 0 else late
        for t in times:
            frames[i, t, 0, y0 : y0 + 2, x0 : x0 + 2] = 1.0
    generator = torch.Generator()
    generator.manual_seed(config.seed)
    order = torch.randperm(batch, generator=generator)
    frames = frames[order]
    labels = labels[order]
    return TemporalBatch(frames, frames.clone(), frames.clone(), labels)


def build_synthetic_model(config: SyntheticLearnConfig) -> CrossAxialThreeBranch:
    """Default three-branch geometry, K=2, conv weights set to a known current.

    The constant ``spike_current`` is a synthetic-task initialization so an ON
    pixel drives the LIF above threshold. It is not a trained kernel.
    """
    torch.manual_seed(config.seed)
    model = CrossAxialThreeBranch(
        ThreeBranchConfig(
            out_channels=config.out_channels,
            n_classes=2,
            learn_beta=config.learn_beta,
            bias=False,
            share_conv=False,
        )
    )
    with torch.no_grad():
        for branch in (model.xy, model.yz, model.xz):
            branch.conv.weight.fill_(config.spike_current)
    return model


def _clone_parameters(model: CrossAxialThreeBranch) -> list[torch.Tensor]:
    return [param.detach().clone() for param in model.parameters()]


def train_synthetic(config: SyntheticLearnConfig) -> SyntheticTrainReport:
    """Full-batch Adam on cross-entropy for ``config.steps`` window passes.

    Each step calls ``forward`` once. That call zeros the membrane, so sample
    ``i`` does not leave state for another window. Gradients flow through the
    unrolled ``T`` steps because the membrane tensor is not detached.
    """
    if config.height == IMAGE_SIZE or config.width == IMAGE_SIZE:
        raise ValueError(
            f"refusing research resolution {IMAGE_SIZE}; "
            "this loop is a computational test"
        )
    model = build_synthetic_model(config)
    batch = generate_temporal_batch(config)
    opt = torch.optim.Adam(model.parameters(), lr=config.lr)
    before = _clone_parameters(model)
    losses: list[float] = []
    gradients_finite = True
    logits = torch.empty(0)
    model.train()
    for _ in range(config.steps):
        opt.zero_grad(set_to_none=True)
        out = model(batch.xy, batch.yz, batch.xz)
        loss = F.cross_entropy(out.logits, batch.labels)
        if not torch.isfinite(loss) or not torch.isfinite(out.logits).all():
            raise RuntimeError("non-finite logits or loss during synthetic training")
        loss.backward()
        for param in model.parameters():
            if param.grad is None:
                continue
            if not torch.isfinite(param.grad).all():
                gradients_finite = False
        opt.step()
        losses.append(float(loss.detach()))
        logits = out.logits.detach()

    with torch.no_grad():
        n_updated = 0
        for start, param in zip(before, model.parameters()):
            if not torch.equal(start, param.detach()):
                n_updated += 1
        model.eval()
        final = model(batch.xy, batch.yz, batch.xz)
        predictions = final.logits.argmax(dim=1)
        mass = final.branch_bins.sum(dim=(1, 3, 4, 5))
        bin_means = torch.stack(
            [
                mass[batch.labels == 0].mean(dim=0),
                mass[batch.labels == 1].mean(dim=0),
            ]
        )
    return SyntheticTrainReport(
        losses=losses,
        logits=logits,
        predictions=predictions,
        labels=batch.labels,
        bin_means=bin_means,
        gradients_finite=gradients_finite,
        n_parameters_updated=n_updated,
        model=model,
        batch=batch,
    )


def evaluate_predictions(
    model: CrossAxialThreeBranch,
    batch: TemporalBatch,
) -> tuple[torch.Tensor, bool]:
    """Argmax predictions under ``eval`` and ``no_grad``.

    Returns the predictions and whether every trainable parameter tensor is
    unchanged by the pass.
    """
    before = _clone_parameters(model)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        logits = model(batch.xy, batch.yz, batch.xz).logits
        predictions = logits.argmax(dim=1)
    unchanged = all(
        torch.equal(start, param.detach())
        for start, param in zip(before, model.parameters())
    )
    if was_training:
        model.train()
    return predictions, unchanged
