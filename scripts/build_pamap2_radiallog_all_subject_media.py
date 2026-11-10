#!/usr/bin/env python3
"""End-to-end PAMAP2 radial-log pack: all subjects rates + per-subject GIFs.

Overhauls the RAW presentation story. Uses ``radiallog_with_gravity`` for
encoder input. LIF rates go through the standing-loco Colab checkpoint
(RAW-trained weights) and are labeled DIAGNOSTIC for neural spikes until a
radial-log-trained ckpt exists.

Never opens sealed 102 / unused 109.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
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
    PROTOCOL_ACTIVITY_NAMES,
    load_subject_dat,
)
from crossaxial_snn.encoder import encode_window
from crossaxial_snn.events_to_frames import events_to_occupancy_frames
from crossaxial_snn.pamap2_multisubject_101_106 import GAIN
from crossaxial_snn.preprocess_radiallog import (
    PreprocessMode,
    accel_for_mode,
    eligible_for_training,
    filter_recording,
)
from crossaxial_snn.three_branch import CrossAxialThreeBranch
from scripts.run_pamap2_snn_full_eligible_raw import MANIFEST, _cfg

OUT = (
    _REPO
    / "outputs/pamap2/experiments"
    / "snn_tuning_standing_loco_radiallog_from_e1"
    / "ALL_SUBJECT_RADIALLOG_MEDIA"
)
CKPT = (
    _REPO
    / "outputs/pamap2/experiments"
    / "snn_tuning_standing_loco_from_e1_colab"
    / "checkpoint_last.pt"
)
PROTOCOL = _REPO / "data/raw/pamap2/PAMAP2_Dataset/Protocol"
SUBJECTS = (101, 103, 104, 105, 106, 107, 108)
WALKING = 4
FS = 100.0
PREPROCESS = PreprocessMode.RADIALLOG_WITH_GRAVITY
MAX_WINDOWS_RATES = 20
GIF_STRIDE = 25  # ~0.25 s display steps for all-subject pack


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


def _encode_occ(accel: np.ndarray):
    events = encode_window(accel)
    return events_to_occupancy_frames(events, accel.shape[0])


def lif_counts(model, xy, yz, xz, device) -> np.ndarray:
    planes = [
        torch.from_numpy(xy.astype(np.float32) * GAIN).unsqueeze(0).to(device),
        torch.from_numpy(yz.astype(np.float32) * GAIN).unsqueeze(0).to(device),
        torch.from_numpy(xz.astype(np.float32) * GAIN).unsqueeze(0).to(device),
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


def pick_walking_window(rec, filt) -> tuple[int, int] | None:
    acts = np.asarray(rec.activity_ids)
    idx = np.where(acts == WALKING)[0]
    for s0 in idx[::400]:
        s1 = int(s0) + 1001
        if s1 > len(acts):
            continue
        if not np.all(acts[s0:s1] == WALKING):
            continue
        if eligible_for_training(filt, int(s0), s1):
            return int(s0), s1
    # fallback: finite radiallog only (label exploratory)
    for s0 in idx[::400]:
        s1 = int(s0) + 1001
        if s1 > len(acts) or not np.all(acts[s0:s1] == WALKING):
            continue
        try:
            accel_for_mode(
                PREPROCESS,
                raw_g=rec.acceleration_g,
                filtered=filt,
                start_index=int(s0),
                end_index=s1,
            )
            return int(s0), s1
        except ValueError:
            continue
    return None


def measure_rates(model, device) -> dict:
    man = json.loads(MANIFEST.read_text())
    by: dict[int, list] = defaultdict(list)
    for e in man["entries"]:
        sid = int(e["subject_id"])
        if sid in SUBJECTS:
            by[sid].append(e)

    per_subj = {}
    g_in, g_lif, g_dur = [], [], 0.0
    for sid in SUBJECTS:
        rows = by[sid][:MAX_WINDOWS_RATES]
        rec = load_subject_dat(PROTOCOL / f"subject{sid}.dat")
        filt = filter_recording(rec.timestamps_s, rec.acceleration_g)
        in_rates, lif_rates = [], []
        dur = 0.0
        for row in rows:
            s0, s1 = int(row["start_index"]), int(row["end_index"])
            if not eligible_for_training(filt, s0, s1):
                continue
            accel = accel_for_mode(
                PREPROCESS,
                raw_g=rec.acceleration_g,
                filtered=filt,
                start_index=s0,
                end_index=s1,
            )
            T = accel.shape[0]
            xy, yz, xz = _encode_occ(accel)
            lit = sum(int((fr[:, 0] > 0).sum()) for fr in (xy, yz, xz))
            win_s = T / FS
            t_xy = torch.from_numpy(xy.astype(np.float32) * GAIN).unsqueeze(0).to(device)
            t_yz = torch.from_numpy(yz.astype(np.float32) * GAIN).unsqueeze(0).to(device)
            t_xz = torch.from_numpy(xz.astype(np.float32) * GAIN).unsqueeze(0).to(device)
            with torch.no_grad():
                spikes = float(model.forward_train(t_xy, t_yz, t_xz).spike_counts.sum().item())
            in_rates.append(lit / win_s)
            lif_rates.append(spikes / win_s)
            dur += win_s
            g_in.append(lit)
            g_lif.append(spikes)
            g_dur += win_s
        per_subj[str(sid)] = {
            "n_windows": len(in_rates),
            "input_active_pixels_per_s_mean": float(np.mean(in_rates)) if in_rates else None,
            "internal_lif_spikes_per_s_mean": float(np.mean(lif_rates)) if lif_rates else None,
            "duration_s": dur,
        }
        print(
            f"rates s{sid}: in={per_subj[str(sid)]['input_active_pixels_per_s_mean']} "
            f"lif={per_subj[str(sid)]['internal_lif_spikes_per_s_mean']} n={len(in_rates)}",
            flush=True,
        )
    return {
        "preprocess": PREPROCESS.value,
        "imu": "chest",
        "window_policy": "pure_single_label_eligible_for_training",
        "lif_through_checkpoint": str(CKPT.relative_to(_REPO)),
        "lif_note": (
            "DIAGNOSTIC: Colab standing-loco ckpt was trained on RAW; "
            "inputs here are radial-log. Input rates are authoritative; "
            "LIF rates are through mismatched weights until RL arm trains."
        ),
        "per_subject": per_subj,
        "aggregate": {
            "input_active_pixels_per_s": float(sum(g_in) / g_dur) if g_dur else None,
            "internal_lif_spikes_per_s": float(sum(g_lif) / g_dur) if g_dur else None,
            "total_duration_s": g_dur,
            "n_windows": len(g_in),
        },
    }


def render_subject_gif(model, device, sid: int) -> dict | None:
    rec = load_subject_dat(PROTOCOL / f"subject{sid}.dat")
    filt = filter_recording(rec.timestamps_s, rec.acceleration_g)
    picked = pick_walking_window(rec, filt)
    if picked is None:
        print(f"no walking window for {sid}", flush=True)
        return None
    s0, s1 = picked
    accel = accel_for_mode(
        PREPROCESS,
        raw_g=rec.acceleration_g,
        filtered=filt,
        start_index=s0,
        end_index=s1,
    )
    xy, yz, xz = _encode_occ(accel)
    counts = lif_counts(model, xy, yz, xz, device)
    T = accel.shape[0]
    idxs = list(range(0, T, GIF_STRIDE))
    if T - 1 not in idxs:
        idxs.append(T - 1)
    frames = []
    bin_s = 0.1
    n_per = int(round(bin_s * FS))
    for t in idxs:
        panels = []
        for name, occ in (("XY", xy), ("YZ", yz), ("XZ", xz)):
            frame = (occ[t, 0] > 0).astype(np.uint8)
            r = 1
            thick = np.zeros_like(frame)
            ys, xs = np.where(frame > 0)
            for y, x in zip(ys, xs):
                thick[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1] = 1
            # accumulate OR up to t for denser "slug-like" presentation
            cum = (occ[: t + 1, 0] > 0).any(axis=0).astype(np.uint8)
            cum_t = np.zeros_like(cum)
            ys2, xs2 = np.where(cum > 0)
            for y, x in zip(ys2, xs2):
                cum_t[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1] = 1
            big = np.kron(cum_t * 255, np.ones((2, 2), dtype=np.uint8))
            rgb = np.zeros((big.shape[0], big.shape[1], 3), dtype=np.uint8)
            rgb[big > 0] = (80, 255, 140)
            panels.append((name, int(frame.sum()), Image.fromarray(rgb)))

        fig, ax = plt.subplots(figsize=(10, 2.6), dpi=90, facecolor="black")
        ax.set_facecolor("black")
        xs_t, ys_tot = [], []
        ys_p = [[], [], []]
        max_bin = max(1, (t + 1) // n_per)
        for b in range(max_bin):
            a, c = b * n_per, min((b + 1) * n_per, t + 1)
            xs_t.append((a + c - 1) * 0.5 / FS)
            for pi in range(3):
                ys_p[pi].append(float(counts[pi, a:c].sum()) / bin_s)
            ys_tot.append(sum(ys_p[pi][-1] for pi in range(3)))
        for pi, col in enumerate(("#4ea8de", "#f4a261", "#2a9d8f")):
            ax.plot(xs_t, ys_p[pi], color=col, lw=1.8, label=("XY", "YZ", "XZ")[pi])
        ax.plot(xs_t, ys_tot, color="white", lw=2.2, label="Total")
        ax.axvline(t / FS, color="#e63946", lw=1.3)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, max(80.0, max(ys_tot) * 1.2 if ys_tot else 80))
        ax.set_xlabel("Time (s)", color="white")
        ax.set_ylabel("LIF spikes / s", color="white")
        ax.set_title(
            "LIF rate (DIAGNOSTIC through RAW-trained ckpt; inputs = radial-log)",
            color="white",
            fontsize=10,
        )
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_color("#666")
        ax.legend(facecolor="black", edgecolor="#444", labelcolor="white", fontsize=8)
        ax.grid(True, alpha=0.25, color="#444")
        fig.tight_layout(pad=0.3)
        fig.canvas.draw()
        rate_rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        plt.close(fig)

        canvas = Image.new("RGB", (960, 560), (0, 0, 0))
        d = ImageDraw.Draw(canvas)
        d.text(
            (12, 6),
            f"RADIAL-LOG + gravity · chest IMU · accumulated OR · s{sid} walking",
            fill=(180, 255, 200),
            font=font(14),
        )
        panel_w = 280
        for i, (name, nlit, im) in enumerate(panels):
            im = im.resize((panel_w - 10, panel_w - 40))
            x0 = 20 + i * (panel_w + 20)
            d.text((x0, 28), f"{name} present: {nlit}", fill=(200, 200, 200), font=font(13))
            canvas.paste(im, (x0, 48))
        canvas.paste(Image.fromarray(rate_rgb).resize((920, 200)), (20, 330))
        act = PROTOCOL_ACTIVITY_NAMES.get(WALKING, "walking")
        d.text(
            (12, 535),
            f"PAMAP2 s{sid} {act} · t={t/FS:.2f}/10s · preprocess={PREPROCESS.value} · "
            f"NOT the frozen-backbone diagram · ΣLIF={int(counts.sum())}",
            fill=(180, 180, 180),
            font=font(11),
        )
        frames.append(canvas)

    sub = OUT / f"subject{sid}"
    sub.mkdir(parents=True, exist_ok=True)
    gif = sub / "radiallog_three_plane_plus_lif_rate.gif"
    mid = sub / "radiallog_three_plane_plus_lif_rate_mid.png"
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=120, loop=0)
    frames[len(frames) // 2].save(mid)
    # trajectory still (full OR)
    still = Image.new("RGB", (224 * 3 + 40, 240), (12, 12, 16))
    for i, (name, occ) in enumerate((("XY", xy), ("YZ", yz), ("XZ", xz))):
        cum = (occ[:, 0] > 0).any(axis=0).astype(np.uint8) * 255
        rgb = np.zeros((224, 224, 3), dtype=np.uint8)
        rgb[cum > 0] = (80, 255, 140)
        still.paste(Image.fromarray(rgb), (10 + i * (224 + 10), 10))
    still.save(sub / "radiallog_trajectory_OR_still.png")
    meta = {
        "subject_id": sid,
        "activity": "walking",
        "start_index": s0,
        "end_index": s1,
        "t0_s": float(rec.timestamps_s[s0]),
        "preprocess": PREPROCESS.value,
        "gif": str(gif.relative_to(_REPO)),
        "mid": str(mid.relative_to(_REPO)),
        "input_pixels_per_s": float(
            sum(int((fr[:, 0] > 0).sum()) for fr in (xy, yz, xz)) / (T / FS)
        ),
        "lif_spikes_per_s": float(counts.sum() / (T / FS)),
    }
    (sub / "window_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta), flush=True)
    return meta


def write_report(rates: dict, gifs: list[dict]) -> Path:
    lines = [
        "# PAMAP2 radial-log all-subject media pack",
        "",
        "## Pipeline (ours — not the reference diagram)",
        "",
        "1. Chest accel (g) → LP gravity + BP dynamic → **radial-log(BP)** + gravity",
        "2. Bresenham occupancy XY|YZ|XZ @ 224² (binary; no positional RGB encoding)",
        "3. Shared Conv2d `(8,1,5,5)` + independent LIF + linear (trainable SNN — not frozen backbone+LR)",
        "",
        f"- Preprocess: `{PREPROCESS.value}`",
        "- Subjects: 101,103–108 (sealed 102 / unused 109 excluded)",
        "- Reference diagram = inspiration only",
        "",
        "## Input vs LIF rates (radial-log inputs)",
        "",
        rates.get("lif_note", ""),
        "",
        "| Subject | n | Input px/s | LIF spikes/s |",
        "|--------:|--:|-----------:|-------------:|",
    ]
    for sid in SUBJECTS:
        row = rates["per_subject"].get(str(sid), {})
        lines.append(
            f"| {sid} | {row.get('n_windows')} | "
            f"{row.get('input_active_pixels_per_s_mean')} | "
            f"{row.get('internal_lif_spikes_per_s_mean')} |"
        )
    agg = rates["aggregate"]
    lines += [
        "",
        f"**Aggregate:** input **{agg['input_active_pixels_per_s']:.2f}** px/s · "
        f"LIF **{agg['internal_lif_spikes_per_s']:.2f}** /s over {agg['n_windows']} windows "
        f"({agg['total_duration_s']:.1f} s).",
        "",
        "## GIFs (one walking window per subject)",
        "",
    ]
    for g in gifs:
        lines.append(
            f"- s{g['subject_id']}: `{g['gif']}` · input {g['input_pixels_per_s']:.1f} px/s · "
            f"LIF {g['lif_spikes_per_s']:.1f}/s"
        )
    lines += [
        "",
        "## Gap vs teammate utils",
        "",
        "See `../GAP_VS_SIGNAL_PROCESSING_UTILS.md`.",
        "",
    ]
    path = OUT / "README.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def main() -> int:
    if not CKPT.is_file():
        raise SystemExit(f"missing checkpoint {CKPT}")
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("device", device, flush=True)
    loaded = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = CrossAxialThreeBranch(_cfg()).to(device).eval()
    model.load_state_dict(loaded["state_dict"])
    for p in model.parameters():
        p.requires_grad_(False)

    rates = measure_rates(model, device)
    (OUT / "RATES.json").write_text(json.dumps(rates, indent=2) + "\n")

    gifs = []
    for sid in SUBJECTS:
        meta = render_subject_gif(model, device, sid)
        if meta:
            gifs.append(meta)
    (OUT / "GIFS.json").write_text(json.dumps(gifs, indent=2) + "\n")
    readme = write_report(rates, gifs)
    print("WROTE", OUT, "README", readme, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
