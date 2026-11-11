#!/usr/bin/env python3
"""Rebuild radial-log gallery GIFs as B&W current-segment (no tracing) + rate root-cause.

GIF contract:
  - black background, white lit cells only
  - current Bresenham occupancy at timestep t only (no accumulated OR trail)
  - 3px presentation dilation for visibility (same lit cells as SNN input, thickened)
  - causal LIF rate (XY/YZ/XZ + Total)

Investigation:
  For every subject × movement with an eligible window, measure input vs LIF
  and explain lying/static activity (gravity recombination + noise).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from crossaxial_snn.datasets.pamap2 import (
    PROTOCOL_ACTIVITY_IDS,
    PROTOCOL_ACTIVITY_NAMES,
    load_subject_dat,
)
from crossaxial_snn.encoder import encode_window
from crossaxial_snn.events_to_frames import events_to_occupancy_frames
from crossaxial_snn.firing_diagnostic import weight_fingerprint
from crossaxial_snn.pamap2_multisubject_101_106 import GAIN
from crossaxial_snn.preprocess_radiallog import (
    PreprocessMode,
    accel_for_mode,
    eligible_for_training,
    filter_recording,
)
from crossaxial_snn.three_branch import CrossAxialThreeBranch, conv_out_size
from crossaxial_snn.viz_encoder_planes import LINE_THICKNESS, dilate_binary
from scripts.build_pamap2_radiallog_open_gallery import (
    E1_DEV105,
    eval_subject,
    pick_activity_window,
)
from scripts.run_pamap2_snn_full_eligible_raw import _cfg

CKPT = (
    _REPO
    / "outputs/pamap2/experiments/snn_tuning_standing_loco_radiallog_from_e1"
    / "checkpoint_last.pt"
)
PROTOCOL = _REPO / "data/raw/pamap2/PAMAP2_Dataset/Protocol"
GALLERY = _REPO / "outputs/pamap2/meetings/radiallog_standing_loco"
GIFS = GALLERY / "gifs_bw_3px"
SUBJECTS = (101, 103, 104, 105, 106, 107, 108)
PREPROCESS = PreprocessMode.RADIALLOG_WITH_GRAVITY
FS = 100.0
GIF_STRIDE = 10
STATIC = frozenset({1, 2, 3})  # lying, sitting, standing


def font(size: int):
    for p in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def encode_occ(accel: np.ndarray):
    return events_to_occupancy_frames(encode_window(accel), accel.shape[0])


def lif_counts(model, xy, yz, xz, device) -> np.ndarray:
    planes = [
        torch.from_numpy(a.astype(np.float32) * GAIN).unsqueeze(0).to(device)
        for a in (xy, yz, xz)
    ]
    T = planes[0].shape[1]
    counts = np.zeros((3, T), dtype=np.float64)
    mems = [None, None, None]
    mods = (model.xy, model.yz, model.xz)
    with torch.no_grad():
        for t in range(T):
            for pi, (pmod, frames) in enumerate(zip(mods, planes)):
                cur = model.conv(frames[:, t])
                if mems[pi] is None:
                    mems[pi] = torch.zeros_like(cur)
                spk, mems[pi] = pmod.lif(cur, mems[pi])
                counts[pi, t] = float(spk.sum().item())
    return counts


def rate_series(counts_3t: np.ndarray, bin_s: float = 0.1) -> np.ndarray:
    n_per = int(round(bin_s * FS))
    n_bins = counts_3t.shape[1] // n_per
    tot = np.zeros(n_bins, dtype=np.float64)
    for i in range(n_bins):
        a, b = i * n_per, (i + 1) * n_per
        tot[i] = float(counts_3t[:, a:b].sum()) / bin_s
    return tot


def analyze_window(raw_g, rl_g, xy, yz, xz, counts) -> dict:
    raw_mag = np.linalg.norm(raw_g, axis=1)
    rl_mag = np.linalg.norm(rl_g, axis=1)
    # gravity proxy: low-frequency mean of raw
    gravity_proxy = np.mean(raw_g, axis=0)
    lit = sum(int((fr[:, 0] > 0).sum()) for fr in (xy, yz, xz))
    win_s = raw_g.shape[0] / FS
    rates = rate_series(counts)
    mean_r = float(rates.mean()) if rates.size else 0.0
    std_r = float(rates.std()) if rates.size else 0.0
    cv = float(std_r / mean_r) if mean_r > 1e-9 else float("inf")
    # fraction of timesteps with ≥1 lit cell across planes
    present = (
        (xy[:, 0] > 0).any(axis=(1, 2))
        | (yz[:, 0] > 0).any(axis=(1, 2))
        | (xz[:, 0] > 0).any(axis=(1, 2))
    )
    return {
        "raw_mag_mean": float(raw_mag.mean()),
        "raw_mag_std": float(raw_mag.std()),
        "rl_mag_mean": float(rl_mag.mean()),
        "rl_mag_std": float(rl_mag.std()),
        "gravity_proxy_g": gravity_proxy.tolist(),
        "gravity_proxy_norm": float(np.linalg.norm(gravity_proxy)),
        "input_pixels_per_s": lit / win_s,
        "mean_lit_cells_per_timestep": float(
            sum(float((fr[:, 0] > 0).sum(axis=(1, 2)).mean()) for fr in (xy, yz, xz))
        ),
        "frac_timesteps_with_any_lit": float(present.mean()),
        "lif_spikes_per_s": float(counts.sum() / win_s),
        "lif_rate_mean_0p1s": mean_r,
        "lif_rate_std_0p1s": std_r,
        "lif_rate_cv": cv,
        "lif_rate_max_0p1s": float(rates.max()) if rates.size else 0.0,
        "lif_rate_zero_bin_frac": float(np.mean(rates == 0)) if rates.size else 1.0,
    }


def render_bw_segment_gif(model, device, sid, activity_id, out_gif: Path) -> dict | None:
    rec = load_subject_dat(PROTOCOL / f"subject{sid}.dat")
    filt = filter_recording(rec.timestamps_s, rec.acceleration_g)
    picked = pick_activity_window(rec, filt, activity_id)
    if picked is None:
        return None
    s0, s1 = picked
    raw = accel_for_mode(
        PreprocessMode.RAW_XYZ, raw_g=rec.acceleration_g, start_index=s0, end_index=s1
    )
    rl = accel_for_mode(
        PREPROCESS, raw_g=rec.acceleration_g, filtered=filt, start_index=s0, end_index=s1
    )
    xy, yz, xz = encode_occ(rl)
    counts = lif_counts(model, xy, yz, xz, device)
    stats = analyze_window(raw, rl, xy, yz, xz, counts)
    name = PROTOCOL_ACTIVITY_NAMES[activity_id]
    T = rl.shape[0]
    idxs = list(range(0, T, GIF_STRIDE))
    if T - 1 not in idxs:
        idxs.append(T - 1)
    frames = []
    bin_s = 0.1
    n_per = int(round(bin_s * FS))
    for t in idxs:
        panels = []
        for pname, occ in (("XY", xy), ("YZ", yz), ("XZ", xz)):
            # SNN input cells at t, 3px presentation dilation (visibility only)
            frame = (occ[t, 0] > 0).astype(np.uint8)
            disp = dilate_binary(frame, thickness=LINE_THICKNESS)
            big = np.kron(disp * 255, np.ones((2, 2), dtype=np.uint8))
            rgb = np.stack([big, big, big], axis=-1)
            panels.append((pname, int(frame.sum()), Image.fromarray(rgb)))

        fig, ax = plt.subplots(figsize=(10, 2.6), dpi=90, facecolor="black")
        ax.set_facecolor("black")
        xs_t, ys_p, ys_tot = [], [[], [], []], []
        max_bin = max(1, (t + 1) // n_per)
        for b in range(max_bin):
            a, c = b * n_per, min((b + 1) * n_per, t + 1)
            xs_t.append((a + c - 1) * 0.5 / FS)
            for pi in range(3):
                ys_p[pi].append(float(counts[pi, a:c].sum()) / bin_s)
            ys_tot.append(sum(ys_p[pi][-1] for pi in range(3)))
        for pi, col in enumerate(("#4ea8de", "#f4a261", "#2a9d8f")):
            ax.plot(xs_t, ys_p[pi], color=col, lw=1.6, label=("XY", "YZ", "XZ")[pi])
        ax.plot(xs_t, ys_tot, color="white", lw=2.2, label="Total")
        ax.axvline(t / FS, color="#e63946", lw=1.3)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, max(80.0, max(ys_tot) * 1.2 if ys_tot else 80))
        ax.set_xlabel("Time (s)", color="white")
        ax.set_ylabel("LIF spikes / s", color="white")
        ax.set_title(
            "Internal LIF spike rate (0.1 s bins; revealed causally) — neural spikes, not encoder events",
            color="white",
            fontsize=9,
        )
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_color("#666")
        ax.legend(facecolor="black", edgecolor="#444", labelcolor="white", fontsize=8)
        ax.grid(True, alpha=0.25, color="#444")
        fig.tight_layout(pad=0.25)
        fig.canvas.draw()
        rate_rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        plt.close(fig)

        canvas = Image.new("RGB", (960, 560), (0, 0, 0))
        d = ImageDraw.Draw(canvas)
        d.text(
            (12, 4),
            f"SNN INPUT cells @ t · 3px presentation dilation (visibility) · no trail · model uses undilated occupancy × gain={GAIN}",
            fill=(220, 220, 220),
            font=font(12),
        )
        panel_w = 280
        for i, (pname, nlit, im) in enumerate(panels):
            im = im.resize((panel_w - 10, panel_w - 40))
            x0 = 20 + i * (panel_w + 20)
            d.text(
                (x0, 26),
                f"{pname} present: {nlit}",
                fill=(200, 200, 200),
                font=font(13),
            )
            canvas.paste(im, (x0, 46))
        canvas.paste(Image.fromarray(rate_rgb).resize((920, 200)), (20, 320))
        d.text(
            (12, 528),
            f"RADIAL-LOG · s{sid} · MOVEMENT={name.upper()} · t={t/FS:.2f}/10s · "
            f"preprocess={PREPROCESS.value} · ΣLIF={int(counts.sum())} · "
            f"fp={weight_fingerprint(model)}",
            fill=(180, 180, 180),
            font=font(11),
        )
        frames.append(canvas)

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=100, loop=0)
    mid = out_gif.with_name(out_gif.stem + "_mid.png")
    frames[len(frames) // 2].save(mid)
    return {
        "subject_id": sid,
        "activity_id": activity_id,
        "activity": name,
        "kind": "static" if activity_id in STATIC else "dynamic",
        "start_index": s0,
        "gif": str(out_gif.relative_to(GALLERY)),
        "mid": str(mid.relative_to(GALLERY)),
        **stats,
    }


def architecture_block() -> dict:
    cfg = _cfg()
    return {
        "n_conv_layers": 1,
        "shared_across_planes": True,
        "Conv2d": {
            "weight_shape": f"({cfg.out_channels}, {cfg.in_channels}, {cfg.kernel_size}, {cfg.kernel_size})",
            "stride": cfg.stride,
            "padding": cfg.padding,
            "map": f"224→{conv_out_size(224, cfg.kernel_size, cfg.stride, cfg.padding)}",
        },
        "LIF": "independent per plane after shared Conv",
        "readout": "Linear on 3×4×8×4×4=1536 features",
        "note": "Sealed 1-layer V_A. Deeper 2× shared Conv scaffold exists but is a separate named arm.",
        "not_the_diagram": (
            "Reference diagram = positional RGB inertial images + frozen visual backbone + LR. "
            "Ours = binary Bresenham occupancy + trainable shared Conv+LIF+linear."
        ),
    }


def write_investigation(rows: list[dict], arch: dict) -> Path:
    static = [r for r in rows if r["kind"] == "static"]
    dynamic = [r for r in rows if r["kind"] == "dynamic"]

    def mean_key(items, k):
        vals = [float(i[k]) for i in items if i.get(k) is not None and np.isfinite(i[k])]
        return float(np.mean(vals)) if vals else None

    lying = [r for r in rows if r["activity"] == "lying"]
    walking = [r for r in rows if r["activity"] == "walking"]

    root = {
        "gif_contract": {
            "color": "black_and_white",
            "mode": "current_segment_only",
            "no_accumulated_tracing": True,
            "exact_snn_input_cells": True,
            "dilation_px": LINE_THICKNESS,
            "dilation_note": "3px presentation only; model still sees undilated occupancy",
            "display_scale": "2x nearest for screen only",
            "display_stride": GIF_STRIDE,
            "gain": "model multiplies undilated occupancy by GAIN=2.0",
        },
        "architecture": arch,
        "aggregates": {
            "static_mean_input_px_s": mean_key(static, "input_pixels_per_s"),
            "dynamic_mean_input_px_s": mean_key(dynamic, "input_pixels_per_s"),
            "static_mean_lif_s": mean_key(static, "lif_spikes_per_s"),
            "dynamic_mean_lif_s": mean_key(dynamic, "lif_spikes_per_s"),
            "static_mean_lif_cv": mean_key(static, "lif_rate_cv"),
            "dynamic_mean_lif_cv": mean_key(dynamic, "lif_rate_cv"),
            "lying_mean_input_px_s": mean_key(lying, "input_pixels_per_s"),
            "walking_mean_input_px_s": mean_key(walking, "input_pixels_per_s"),
            "lying_mean_lif_s": mean_key(lying, "lif_spikes_per_s"),
            "walking_mean_lif_s": mean_key(walking, "lif_spikes_per_s"),
            "lying_mean_gravity_norm": mean_key(lying, "gravity_proxy_norm"),
            "lying_mean_frac_lit_timesteps": mean_key(lying, "frac_timesteps_with_any_lit"),
        },
        "root_cause": [
            "GIFs mark the same Bresenham cells the SNN sees at timestep t, with 3px "
            "presentation dilation for visibility (model still uses undilated frames).",
            "INPUT is radiallog_with_gravity = radial-log(bandpass) + lowpass(gravity). "
            "Lying still has ~1g gravity vector; LP keeps that offset. Tiny BP noise + gravity "
            "offset still paints Bresenham cells, so input_pixels/s is NOT zero for static classes.",
            "Encoder is deterministic per window_key. Rates MUST vary across subjects/movements "
            "(different gait, posture, noise). Constant rates would be a bug.",
            "ERRATIC 0.1s LIF curves: bins with few spikes → high CV (0↔peak). "
            "For walking, peaks should be gait-locked (~1–2 Hz). For lying, high CV + "
            "nonzero mean usually means gravity+noise input still driving LIF, not a broken meter.",
            "Diagram RGB positional inertial images ≠ our binary occupancy pipeline; "
            "do not expect green-slug visuals from Bresenham frames.",
        ],
        "per_window": rows,
    }
    path = GALLERY / "SPIKE_RATE_ROOT_CAUSE.json"
    path.write_text(json.dumps(root, indent=2) + "\n")
    md = GALLERY / "SPIKE_RATE_ROOT_CAUSE.md"
    ag = root["aggregates"]
    md.write_text(
        "\n".join(
            [
                "# Spike-rate / GIF root cause (radial-log arm)",
                "",
                "## GIF contract",
                "- B&W current-segment Bresenham cells the SNN sees at timestep t.",
                "- **3px presentation dilation** for visibility (model undilated).",
                "- No accumulated tracing.",
                "",
                "## Architecture (what the model actually is)",
                f"- Shared Conv2d ×1: `{arch['Conv2d']['weight_shape']}`, "
                f"stride={arch['Conv2d']['stride']}, pad={arch['Conv2d']['padding']}, "
                f"map {arch['Conv2d']['map']}",
                f"- {arch['LIF']}; {arch['readout']}",
                f"- {arch['not_the_diagram']}",
                "",
                "## Input vs LIF (means over subject×movement windows)",
                f"- Static (lie/sit/stand) input **{ag['static_mean_input_px_s']:.1f}** px/s · "
                f"LIF **{ag['static_mean_lif_s']:.1f}**/s · CV **{ag['static_mean_lif_cv']:.2f}**",
                f"- Dynamic input **{ag['dynamic_mean_input_px_s']:.1f}** px/s · "
                f"LIF **{ag['dynamic_mean_lif_s']:.1f}**/s · CV **{ag['dynamic_mean_lif_cv']:.2f}**",
                f"- Lying alone: input **{ag['lying_mean_input_px_s']:.1f}** · "
                f"LIF **{ag['lying_mean_lif_s']:.1f}** · gravity≈**{ag['lying_mean_gravity_norm']:.2f} g** · "
                f"frac lit timesteps **{ag['lying_mean_frac_lit_timesteps']:.2f}**",
                f"- Walking alone: input **{ag['walking_mean_input_px_s']:.1f}** · "
                f"LIF **{ag['walking_mean_lif_s']:.1f}**",
                "",
                "## Root cause bullets",
                *[f"- {b}" for b in root["root_cause"]],
                "",
            ]
        )
        + "\n"
    )
    return path


def write_open_html(evals: list[dict], gifs: list[dict], arch: dict, ckpt_meta: dict) -> Path:
    s105 = next(e for e in evals if e["subject_id"] == 105)
    rows = "".join(
        f"<tr><td>{e['subject_id']}</td><td>{e['role']}</td><td>{e['n']}</td>"
        f"<td><strong>{e['macro_f1_fixed_12']:.4f}</strong></td></tr>"
        for e in evals
    )
    by_act: dict[str, list] = {}
    for g in gifs:
        by_act.setdefault(g["activity"], []).append(g)
    sections = []
    for aid in PROTOCOL_ACTIVITY_IDS:
        aname = PROTOCOL_ACTIVITY_NAMES[aid]
        items = by_act.get(aname, [])
        if not items:
            sections.append(f"<h3>{aname}</h3><p><em>no eligible window</em></p>")
            continue
        lis = "".join(
            f'<li><a href="{g["gif"]}">s{g["subject_id"]} · {aname}</a> '
            f'(in {g["input_pixels_per_s"]:.0f} px/s · LIF {g["lif_spikes_per_s"]:.1f}/s · '
            f'CV {g["lif_rate_cv"]:.2f}) · <a href="{g["mid"]}">mid</a></li>'
            for g in sorted(items, key=lambda x: x["subject_id"])
        )
        sections.append(f"<h3>MOVEMENT = {aname.upper()}</h3><ol>{lis}</ol>")
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>PAMAP2 radial-log B&W GIFs</title>
<style>
body{{font-family:-apple-system,Helvetica,Arial,sans-serif;margin:2rem;max-width:980px;line-height:1.45}}
.box{{border:1px solid #333;padding:1rem;background:#f7f9fc;margin:1rem 0}}
table{{border-collapse:collapse;width:100%}} td,th{{border:1px solid #ccc;padding:0.35rem 0.5rem}}
h3{{color:#0b3d2e}} .warn{{background:#fff3cd;border:1px solid #856404;padding:0.75rem}}
</style></head><body>
<h1>PAMAP2 radial-log — B&W segment GIFs (click to open)</h1>
<div class="warn"><strong>GIF:</strong> B&amp;W SNN-input cells at timestep t ·
<strong>3px presentation dilation</strong> (visibility only; model undilated) · no trail.
<a href="ERRATIC_LIF_ROOT_CAUSE.md">Why LIF looks erratic</a></div>
<div class="box">
<strong>Preprocess:</strong> {PREPROCESS.value}<br>
<strong>Conv2d:</strong> {arch['Conv2d']['weight_shape']} stride={arch['Conv2d']['stride']}
pad={arch['Conv2d']['padding']} map {arch['Conv2d']['map']}<br>
<strong>Checkpoint:</strong> {ckpt_meta.get('path')} · fp <code>{ckpt_meta.get('weight_fingerprint')}</code>
· steps {ckpt_meta.get('cumulative_optimizer_step')}<br>
<a href="SPIKE_RATE_ROOT_CAUSE.md">Spike-rate root cause</a>
</div>
<h2>Macro-F1 (radial-log inputs · batch until OOM)</h2>
<table><thead><tr><th>Subject</th><th>Role</th><th>n</th><th>Macro-F1</th></tr></thead>
<tbody>{rows}</tbody></table>
<p>Held-out 105: <strong>{s105['macro_f1_fixed_12']:.4f}</strong> (E1 {E1_DEV105:.4f}) —
{'YES' if s105['macro_f1_fixed_12']>0.70 else 'NOT YET'} past 0.70.</p>
<div class="warn">
<strong>Why macro-F1 is dragged down (class collapse — not the jagged LIF plot):</strong>
Walking/rope F1 hit <strong>0</strong> on held-out 105 because gait mass dumps into
<strong>Nordic_walking</strong> (22/22 true walking → Nordic). Standing errors go to
sit/iron/lying. See <a href="COLLAPSE_ROOT_CAUSE.md">COLLAPSE_ROOT_CAUSE.md</a>
and <a href="../all9_macrof1_program/OPEN.html">all-9 RCA gallery</a>.
</div>
<h2>Subject tally</h2>
<p>Protocol on disk: <strong>9</strong> (101–109). Open this arm: <strong>7</strong> (101,103–108).
Fit: <strong>6</strong> · Held-out: <strong>105</strong> · Sealed <strong>102</strong> · Unused <strong>109</strong>.
Train schedule finished (5082 steps). <a href="SUBJECTS.md">SUBJECTS.md</a></p>
<h2>Why LIF rates look erratic (10 s window → 0.1 s bins)</h2>
<p>The SNN classifies a full <strong>10 s</strong> window; the rate strip bins spikes into
<strong>0.1 s</strong> slices (~1.5–2 spikes/bin) so Poisson CV≈0.76 makes 0↔peak jumps expected.
<a href="ERRATIC_LIF_ROOT_CAUSE.md">full writeup</a></p>
<p><img src="fig_10s_window_vs_0p1s_bins.png" alt="10s vs 0.1s bins" style="max-width:100%;border:1px solid #ccc"></p>
<h2>Pipeline diagrams</h2>
<p><strong>Reference</strong> (radial-log idea + RGB inertial images + frozen backbone + LR) — not our stack:</p>
<p><img src="fig_reference_radiallog_backbone_pipeline.png" alt="reference pipeline" style="max-width:100%;border:1px solid #ccc"></p>
<p><strong>Ours</strong> (radial-log → binary Bresenham → shared Conv+LIF+linear):</p>
<p><img src="fig_ours_snn_pipeline.png" alt="our SNN pipeline" style="max-width:100%;border:1px solid #ccc"></p>
<h2>Every movement × subject</h2>
{''.join(sections)}
<p><a href="../week2/OPEN.html">← Week 2 reference OPEN</a></p>
</body></html>
"""
    path = GALLERY / "OPEN.html"
    path.write_text(html)
    return path


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--skip-eval",
        action="store_true",
        help="Reuse RESULTS_BW.json evals; only rebuild exact-input GIFs",
    )
    args = ap.parse_args()

    if not CKPT.is_file():
        raise SystemExit(f"missing {CKPT}")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("device", device, flush=True)
    loaded = torch.load(CKPT, map_location="cpu", weights_only=False)
    meta = loaded.get("metadata") or {}
    model = CrossAxialThreeBranch(_cfg()).to(device).eval()
    model.load_state_dict(loaded["state_dict"])
    for p in model.parameters():
        p.requires_grad_(False)
    fp = weight_fingerprint(model)
    arch = architecture_block()
    print("fp", fp, "arch", arch["Conv2d"], flush=True)

    prev = GALLERY / "RESULTS_BW.json"
    if args.skip_eval and prev.is_file():
        evals = json.loads(prev.read_text())["evals"]
        print(f"reused {len(evals)} evals from {prev.name}", flush=True)
    else:
        # All open subjects: 6 fit + held-out 105. Never 102/109.
        eval_subjects = [105, 101, 103, 104, 106, 107, 108]
        evals = []
        for sid in eval_subjects:
            print(f"eval s{sid}", flush=True)
            ev = eval_subject(model, sid, device, batch_size=8)
            evals.append(ev)
            print(json.dumps(ev), flush=True)

    GIFS.mkdir(parents=True, exist_ok=True)
    gifs = []
    for sid in SUBJECTS:
        for aid in PROTOCOL_ACTIVITY_IDS:
            aname = PROTOCOL_ACTIVITY_NAMES[aid]
            out = GIFS / f"s{sid}_{aname}.gif"
            print(f"gif s{sid} {aname}", flush=True)
            row = render_bw_segment_gif(model, device, sid, aid, out)
            if row is None:
                print("  skip", flush=True)
                continue
            gifs.append(row)
            print(
                f"  in={row['input_pixels_per_s']:.1f} lif={row['lif_spikes_per_s']:.1f} "
                f"cv={row['lif_rate_cv']:.2f} lit_frac={row['frac_timesteps_with_any_lit']:.2f}",
                flush=True,
            )

    write_investigation(gifs, arch)
    ckpt_meta = {
        "path": str(CKPT.relative_to(_REPO)),
        "weight_fingerprint": fp,
        "cumulative_optimizer_step": meta.get("cumulative_optimizer_step"),
        "additional_pass_step": meta.get("additional_pass_step"),
    }
    open_path = write_open_html(evals, gifs, arch, ckpt_meta)
    (GALLERY / "RESULTS_BW.json").write_text(
        json.dumps(
            {"checkpoint": ckpt_meta, "architecture": arch, "evals": evals, "gifs": gifs},
            indent=2,
        )
        + "\n"
    )
    print("OPEN", open_path.resolve())
    print("file://" + str(open_path.resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
