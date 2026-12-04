"""Inference-only LIF firing diagnostic across input gains (no training).

Streams per-plane spike counts and membrane statistics without storing full
``(T,C,H,W)`` spike/membrane stacks. Does not change shared-module APIs.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from crossaxial_snn.spike_metrics import PLANE_NAMES
from crossaxial_snn.three_branch import (
    CrossAxialThreeBranch,
    spike_sum_pool,
    temporal_bin_index,
)


@dataclass(frozen=True)
class PlaneMembraneStats:
    total_spikes: float
    spikes_per_second: float
    n_timesteps: int
    duration_s: float
    mem_max: float
    mem_min: float
    mem_mean: float
    mem_std: float
    fraction_near_threshold: float
    near_threshold_margin: float
    n_membrane_samples: int
    hist_edges: tuple[float, ...]
    hist_counts: tuple[int, ...]
    conv_current_max: float
    conv_current_mean_abs: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class GainFiringResult:
    gain: float
    planes: dict[str, PlaneMembraneStats]
    total_spikes: float
    total_spikes_per_second: float
    feature_l2_norm: float
    logits: tuple[float, ...]
    logits_are_not_predictions: bool
    input_frame_max: float
    input_frame_sum: float
    weight_fingerprint: str
    membrane_reset_between_gains: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "gain": self.gain,
            "planes": {k: v.to_dict() for k, v in self.planes.items()},
            "total_spikes": self.total_spikes,
            "total_spikes_per_second": self.total_spikes_per_second,
            "feature_l2_norm": self.feature_l2_norm,
            "logits": list(self.logits),
            "logits_are_not_predictions": self.logits_are_not_predictions,
            "input_frame_max": self.input_frame_max,
            "input_frame_sum": self.input_frame_sum,
            "weight_fingerprint": self.weight_fingerprint,
            "membrane_reset_between_gains": self.membrane_reset_between_gains,
        }


def weight_fingerprint(model: CrossAxialThreeBranch) -> str:
    """Content hash of parameters (identity across gain runs)."""
    h = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        h.update(key.encode("utf-8"))
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def shared_backbone_readout_fingerprint(model: CrossAxialThreeBranch) -> str:
    """Fingerprint of conv + linear readout only (excludes optional LayerNorm).

    Used for LODO V_B to verify canonical shared tensors match
    ``76552a9ab82374c9`` after loading with ``strict=False``.
    """
    h = hashlib.sha256()
    state = model.state_dict()
    for key in sorted(k for k in state if not k.startswith("readout_layernorm.")):
        tensor = state[key]
        h.update(key.encode("utf-8"))
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def _stream_plane(
    model: CrossAxialThreeBranch,
    plane_mod: torch.nn.Module,
    frames_btchw: torch.Tensor,
    *,
    sample_rate_hz: float,
    threshold: float,
    near_margin: float,
    hist_edges: np.ndarray,
) -> tuple[PlaneMembraneStats, torch.Tensor]:
    """One plane: shared conv + independent LIF; streaming stats + temporal bins."""
    if not model.config.share_conv:
        raise ValueError("firing diagnostic expects share_conv=True")
    cfg = model.config
    pool_h, pool_w = cfg.spatial_pool
    time_steps = int(frames_btchw.shape[1])
    bin_of = temporal_bin_index(time_steps, cfg.n_temporal_bins)
    grouped: list[list[torch.Tensor]] = [[] for _ in range(cfg.n_temporal_bins)]
    spike_total = 0.0
    mem_max = -float("inf")
    mem_min = float("inf")
    n_samp = 0
    sum_u = 0.0
    sumsq_u = 0.0
    near_count = 0
    hist = np.zeros(len(hist_edges) - 1, dtype=np.int64)
    cur_max = 0.0
    cur_abs_sum = 0.0
    cur_n = 0
    mem: torch.Tensor | None = None
    thr = float(threshold)
    lo = thr - float(near_margin)
    hi = thr + float(near_margin)
    template: torch.Tensor | None = None

    with torch.no_grad():
        for t in range(time_steps):
            current = model.conv(frames_btchw[:, t])
            c_abs = current.detach()
            cur_max = max(cur_max, float(c_abs.max().item()))
            cur_abs_sum += float(c_abs.abs().sum().item())
            cur_n += int(c_abs.numel())
            if mem is None:
                mem = torch.zeros_like(current)
            spk, mem = plane_mod.lif(current, mem)
            spike_total += float(spk.detach().sum().item())
            pooled = spike_sum_pool(spk.detach(), pool_h, pool_w)
            grouped[bin_of[t]].append(pooled)
            if template is None:
                template = pooled
            u = mem.detach()
            mem_max = max(mem_max, float(u.max().item()))
            mem_min = min(mem_min, float(u.min().item()))
            flat = u.reshape(-1).cpu().numpy().astype(np.float64, copy=False)
            n_samp += int(flat.size)
            sum_u += float(flat.sum())
            sumsq_u += float(np.dot(flat, flat))
            near_count += int(np.count_nonzero((flat >= lo) & (flat <= hi)))
            hist += np.histogram(flat, bins=hist_edges)[0]

    assert template is not None
    bins: list[torch.Tensor] = []
    for group in grouped:
        if group:
            bins.append(torch.stack(group, dim=0).sum(dim=0))
        else:
            bins.append(template.new_zeros(template.shape))
    plane_bins = torch.stack(bins, dim=1)  # (B, n_bins, C, Ph, Pw)

    duration_s = float(time_steps) / float(sample_rate_hz)
    mean = sum_u / n_samp if n_samp else 0.0
    var = max(0.0, sumsq_u / n_samp - mean * mean) if n_samp else 0.0
    stats = PlaneMembraneStats(
        total_spikes=spike_total,
        spikes_per_second=spike_total / duration_s if duration_s else 0.0,
        n_timesteps=time_steps,
        duration_s=duration_s,
        mem_max=mem_max if n_samp else 0.0,
        mem_min=mem_min if n_samp else 0.0,
        mem_mean=float(mean),
        mem_std=float(np.sqrt(var)) if n_samp else 0.0,
        fraction_near_threshold=float(near_count) / float(n_samp) if n_samp else 0.0,
        near_threshold_margin=float(near_margin),
        n_membrane_samples=int(n_samp),
        hist_edges=tuple(float(x) for x in hist_edges.tolist()),
        hist_counts=tuple(int(x) for x in hist.tolist()),
        conv_current_max=float(cur_max),
        conv_current_mean_abs=float(cur_abs_sum / cur_n) if cur_n else 0.0,
    )
    return stats, plane_bins


def run_gain_firing_diagnostic(
    model: CrossAxialThreeBranch,
    xy_u8: np.ndarray,
    yz_u8: np.ndarray,
    xz_u8: np.ndarray,
    *,
    gains: Sequence[float] = (1.0, 2.0, 4.0),
    sample_rate_hz: float = 100.0,
    near_threshold_margin: float = 0.1,
    hist_lo: float = -0.5,
    hist_hi: float = 1.5,
    hist_bins: int = 40,
) -> list[GainFiringResult]:
    """Reuse exact weights; reset membranes each gain (fresh forward)."""
    if not model.config.share_conv:
        raise ValueError("diagnostic requires share_conv=True")
    model.eval()
    fp = weight_fingerprint(model)
    thr = float(model.config.threshold)
    edges = np.linspace(hist_lo, hist_hi, hist_bins + 1)
    results: list[GainFiringResult] = []
    planes_mod = (model.xy, model.yz, model.xz)
    occ = (
        (np.asarray(xy_u8) > 0).astype(np.uint8),
        (np.asarray(yz_u8) > 0).astype(np.uint8),
        (np.asarray(xz_u8) > 0).astype(np.uint8),
    )

    for gain in gains:
        g = float(gain)
        tensors = []
        for plane in occ:
            tensors.append(
                torch.from_numpy(plane.astype(np.float32) * g).unsqueeze(0)
            )
        xy_t, yz_t, xz_t = tensors
        input_max = float(max(t.max().item() for t in tensors))
        input_sum = float(sum(float(t.sum().item()) for t in tensors))
        plane_stats: dict[str, PlaneMembraneStats] = {}
        plane_bins = []
        for name, mod, frames in zip(PLANE_NAMES, planes_mod, tensors):
            # Membrane starts at zero inside _stream_plane — reset per plane/gain.
            stats, bins = _stream_plane(
                model,
                mod,
                frames,
                sample_rate_hz=sample_rate_hz,
                threshold=thr,
                near_margin=near_threshold_margin,
                hist_edges=edges,
            )
            plane_stats[name] = stats
            plane_bins.append(bins)
        branch_bins = torch.stack(plane_bins, dim=1)
        features = branch_bins.flatten(start_dim=1)
        with torch.no_grad():
            logits_t = model.readout(features)
        feat_norm = float(features.norm(p=2).item())
        logits = tuple(float(v) for v in logits_t.reshape(-1).tolist())
        total = sum(plane_stats[n].total_spikes for n in PLANE_NAMES)
        dur = plane_stats["XY"].duration_s
        results.append(
            GainFiringResult(
                gain=g,
                planes=plane_stats,
                total_spikes=total,
                total_spikes_per_second=total / dur if dur else 0.0,
                feature_l2_norm=feat_norm,
                logits=logits,
                logits_are_not_predictions=True,
                input_frame_max=input_max,
                input_frame_sum=input_sum,
                weight_fingerprint=fp,
                membrane_reset_between_gains=True,
            )
        )
        # Identity check: weights unchanged after each gain
        if weight_fingerprint(model) != fp:
            raise RuntimeError("model weights changed during inference-only diagnostic")
    return results


def confirm_gain_scales_conv_input(
    results: Sequence[GainFiringResult],
) -> dict[str, object]:
    """Check occupancy×gain reaches shared conv (input max/sum ratios)."""
    by_gain = {r.gain: r for r in results}
    if 1.0 not in by_gain:
        return {"ok": False, "reason": "missing_gain_1"}
    base = by_gain[1.0]
    ratios = {}
    ok = True
    for g, r in sorted(by_gain.items()):
        if g == 1.0:
            continue
        exp_max = base.input_frame_max * g
        exp_sum = base.input_frame_sum * g
        max_ok = abs(r.input_frame_max - exp_max) < 1e-5
        sum_ok = abs(r.input_frame_sum - exp_sum) < 1e-3 * max(1.0, abs(exp_sum))
        # Conv current should scale ~linearly with gain for fixed weights/occupancy
        cur_ratios = {}
        for plane in PLANE_NAMES:
            b = base.planes[plane].conv_current_max
            c = r.planes[plane].conv_current_max
            cur_ratios[plane] = None if b == 0 else c / b
        ratios[str(g)] = {
            "input_max_ratio_vs_gain1": r.input_frame_max / base.input_frame_max
            if base.input_frame_max
            else None,
            "expected_gain": g,
            "input_max_matches_gain": max_ok,
            "input_sum_matches_gain": sum_ok,
            "conv_current_max_ratio_vs_gain1": cur_ratios,
        }
        ok = ok and max_ok and sum_ok
    fps = {r.weight_fingerprint for r in results}
    return {
        "ok": ok and len(fps) == 1,
        "same_weights_all_gains": len(fps) == 1,
        "weight_fingerprint": next(iter(fps)) if fps else None,
        "per_gain": ratios,
    }


def inspect_zero_spike_gradient_path(
    model: CrossAxialThreeBranch,
    *,
    time_steps: int = 8,
    height: int = 32,
    width: int = 32,
) -> dict[str, object]:
    """Synthetic checks: zero-input silence vs weak nonzero silence vs active.

    Important: **zero forward spikes do not necessarily block Conv learning**.
    snnTorch's surrogate (fast_sigmoid) is nonzero near threshold even when the
    Heaviside forward spike is 0. The earlier PAMAP2 gain-1 observation of
    ``conv.grad≈0`` was specific to that tested far-below-threshold / ineffective
    drive case (and pure zero input makes ``dI/dW=0`` for bias-free Conv).
    """
    if not model.config.share_conv:
        raise ValueError("expected share_conv=True")
    device = next(model.parameters()).device
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def _run(frames_scale: float) -> dict[str, float]:
        model.load_state_dict(state)
        model.train()
        model.zero_grad(set_to_none=True)
        frames = torch.full(
            (1, time_steps, 1, height, width),
            float(frames_scale),
            device=device,
            requires_grad=False,
        )
        out = model.forward_train(frames, frames, frames)
        target = torch.zeros(1, dtype=torch.long, device=device)
        loss = F.cross_entropy(out.logits, target)
        loss.backward()
        grad = model.conv.weight.grad
        g_abs = float(grad.detach().abs().sum().item()) if grad is not None else 0.0
        spikes = float(out.spike_counts.detach().sum().item())
        feat = float(out.features.detach().norm().item())
        model.zero_grad(set_to_none=True)
        model.eval()
        return {
            "frames_scale": float(frames_scale),
            "loss": float(loss.detach().item()),
            "total_spikes": spikes,
            "feature_l2_norm": feat,
            "conv_grad_abs_sum": g_abs,
        }

    zero_input = _run(0.0)
    weak_nonzero = _run(0.2)  # often silent spikes but nonzero surrogate→conv grad
    active = _run(4.0)
    model.load_state_dict(state)
    model.eval()

    structural = (
        "Zero forward spikes ≠ automatic Conv grad block. Surrogate ∂spike/∂U is "
        "nonzero near threshold even when spike=0. Pure zero input yields "
        "conv.grad=0 for bias-free Conv because ∂I/∂W ∝ input. The PAMAP2 gain-1 "
        "walking silence was a specific far-below-threshold case, not a universal "
        "zero-spike theorem."
    )
    return {
        "structural_note": structural,
        "silent_zero_input": zero_input,
        "weak_nonzero_often_silent": weak_nonzero,
        "active_gain_like_input": active,
        "conv_grad_zero_on_zero_input": zero_input["conv_grad_abs_sum"] < 1e-12,
        "zero_spikes_with_nonzero_conv_grad_possible": (
            weak_nonzero["total_spikes"] == 0.0
            and weak_nonzero["conv_grad_abs_sum"] > 1e-12
        ),
        "conv_grad_nonzero_when_active": active["conv_grad_abs_sum"] > 1e-12,
        "readout_has_bias": bool(model.readout.bias is not None),
        # Back-compat keys from earlier report (qualified)
        "conv_grad_blocked_when_silent": zero_input["conv_grad_abs_sum"] < 1e-12,
        "active_gain_like_input_legacy": active,
    }


def diagnostic_table_rows(results: Sequence[GainFiringResult]) -> list[dict[str, object]]:
    rows = []
    for r in results:
        row: dict[str, object] = {
            "gain": r.gain,
            "total_spikes": r.total_spikes,
            "total_spikes_per_s": r.total_spikes_per_second,
            "feature_l2_norm": r.feature_l2_norm,
            "weight_fp": r.weight_fingerprint,
        }
        for name in PLANE_NAMES:
            p = r.planes[name]
            row[f"{name}_spikes"] = p.total_spikes
            row[f"{name}_spikes_per_s"] = p.spikes_per_second
            row[f"{name}_mem_max"] = p.mem_max
            row[f"{name}_frac_near_thr"] = p.fraction_near_threshold
            row[f"{name}_I_max"] = p.conv_current_max
        rows.append(row)
    return rows
