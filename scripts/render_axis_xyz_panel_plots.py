#!/usr/bin/env python3
"""Render 3 *separate* axis accel plots (MHEALTH-style), not one multi-line graph.

Matches the teammate reference: one figure per axis (X / Y / Z), same 10 s window
as the plane GIFs. Also writes an optional stacked composite for side-by-side
comparison with the reference PNG.

CPU / matplotlib only — does not use MPS/CUDA (safe while SNN training runs).

Examples:
  # MHEALTH right-forearm walking (reference window rows [28350, 28850))
  .venv/bin/python scripts/render_axis_xyz_panel_plots.py --source mhealth \\
    --out-dir outputs/mhealth/verification/axis_xyz_panels

  # PAMAP2 chest walking (same 10 s recognition window style)
  .venv/bin/python scripts/render_axis_xyz_panel_plots.py --source pamap2 \\
    --subject 101 --activity walking \\
    --out-dir outputs/pamap2/meetings/all9_macrof1_program/axis_xyz_panels
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

G0 = 9.80665  # m/s^2 per g
MHEALTH_FS = 50.0
PAMAP2_FS = 100.0
# UCI mHealth: cols 15–17 (1-based) = right lower arm accel; last col = label
MHEALTH_FOREARM_XYZ = (14, 15, 16)
MHEALTH_LABEL_COL = 23
COLORS = {"X": "#1f77b4", "Y": "#ff7f0e", "Z": "#2ca02c"}


def _style_single_axis(ax, *, color: str, ylabel: str = "acceleration (g)") -> None:
    ax.grid(True, color="#d0d0d0", linewidth=0.6)
    ax.set_facecolor("white")
    ax.set_ylabel(ylabel)
    ax.tick_params(labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#444444")
    for line in ax.get_lines():
        line.set_color(color)
        line.set_linewidth(1.1)


def render_separate_axis_pngs(
    *,
    t_s: np.ndarray,
    xyz_g: np.ndarray,
    out_dir: Path,
    title_prefix: str,
    subtitle: str,
    footer: str,
    stem: str,
    include_stacked: bool = False,
) -> dict[str, str]:
    """Write three independent PNGs (one axis each). Optional stacked composite."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    axes_names = ("X", "Y", "Z")

    for i, name in enumerate(axes_names):
        fig, ax = plt.subplots(figsize=(10.0, 2.6), dpi=140)
        ax.plot(t_s, xyz_g[:, i], color=COLORS[name])
        _style_single_axis(ax, color=COLORS[name])
        ax.set_xlim(float(t_s[0]), float(t_s[-1]) if t_s[-1] > t_s[0] else 10.0)
        ax.set_xlabel("Time within window (s)")
        ax.set_title(f"{title_prefix} — {name} axis\n{subtitle}", fontsize=11, pad=8)
        fig.text(0.01, 0.02, footer, fontsize=8, color="#444444")
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        path = out_dir / f"{stem}_{name}.png"
        fig.savefig(path, facecolor="white")
        plt.close(fig)
        paths[name] = str(path.relative_to(_REPO)) if path.is_relative_to(_REPO) else str(path)

    if include_stacked:
        fig, axes = plt.subplots(3, 1, figsize=(10.0, 7.2), dpi=140, sharex=True)
        fig.suptitle(f"{title_prefix}\n{subtitle}", fontsize=12, y=0.98)
        for i, (ax, name) in enumerate(zip(axes, axes_names)):
            ax.plot(t_s, xyz_g[:, i], color=COLORS[name])
            _style_single_axis(ax, color=COLORS[name])
            ax.set_xlim(float(t_s[0]), float(t_s[-1]) if t_s[-1] > t_s[0] else 10.0)
            ax.text(
                0.01,
                0.92,
                f"{name}",
                transform=ax.transAxes,
                fontsize=11,
                fontweight="bold",
                color=COLORS[name],
                va="top",
            )
        axes[-1].set_xlabel("Time within window (s)")
        fig.text(0.01, 0.01, footer, fontsize=8, color="#444444")
        fig.tight_layout(rect=(0, 0.03, 1, 0.95))
        stacked = out_dir / f"{stem}_stacked_XYZ.png"
        fig.savefig(stacked, facecolor="white")
        plt.close(fig)
        paths["stacked"] = (
            str(stacked.relative_to(_REPO)) if stacked.is_relative_to(_REPO) else str(stacked)
        )
    return paths


def load_mhealth_window(
    log_path: Path,
    *,
    start_row: int,
    n_samples: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    data = np.loadtxt(log_path)
    if data.ndim != 2 or data.shape[1] < 24:
        raise SystemExit(f"unexpected mhealth shape {data.shape}")
    end = start_row + n_samples
    if end > len(data):
        raise SystemExit(f"window [{start_row},{end}) exceeds {len(data)} rows")
    chunk = data[start_row:end]
    labels = chunk[:, MHEALTH_LABEL_COL]
    xyz_ms2 = chunk[:, list(MHEALTH_FOREARM_XYZ)]
    xyz_g = xyz_ms2 / G0
    t_s = np.arange(n_samples, dtype=np.float64) / MHEALTH_FS
    meta = {
        "source": "mhealth",
        "file": str(log_path.relative_to(_REPO)) if log_path.is_relative_to(_REPO) else str(log_path),
        "sensor": "right_lower_arm_acceleration",
        "rows": [start_row, end],
        "n_samples": n_samples,
        "fs_hz": MHEALTH_FS,
        "units": "g (converted from m/s^2 via /9.80665)",
        "gravity_retained": True,
        "label_unique": sorted({int(x) for x in labels.tolist()}),
        "last_sample_s": float(t_s[-1]),
    }
    return t_s, xyz_g.astype(np.float64), meta


def load_pamap2_window(
    *,
    subject_id: int,
    activity_name: str,
) -> tuple[np.ndarray, np.ndarray, dict]:
    from crossaxial_snn.datasets.pamap2 import (
        PROTOCOL_ACTIVITY_IDS,
        PROTOCOL_ACTIVITY_NAMES,
        load_subject_dat,
    )
    from crossaxial_snn.preprocess_radiallog import eligible_for_training, filter_recording

    protocol = _REPO / "data/raw/pamap2/PAMAP2_Dataset/Protocol"
    rec = load_subject_dat(protocol / f"subject{subject_id}.dat")
    name_to_id = {v: k for k, v in PROTOCOL_ACTIVITY_NAMES.items()}
    if activity_name not in name_to_id:
        raise SystemExit(f"unknown activity {activity_name}")
    aid = name_to_id[activity_name]
    filt = filter_recording(rec.timestamps_s, rec.acceleration_g)
    # Prefer an eligible pure 10 s window like the GIF pack
    from crossaxial_snn.windowing import build_activity_windows

    wins = build_activity_windows(
        rec.timestamps_s,
        rec.activity_ids,
        rec.acceleration_g,
        window_s=10.0,
        hop_s=5.0,
        allowed_activity_ids=PROTOCOL_ACTIVITY_IDS,
        exclude_activity_ids=(0,),
        require_n_samples=1001,
    )
    picked = None
    for sl in wins.kept:
        if int(sl.activity_id) != aid:
            continue
        if eligible_for_training(filt, sl.start_index, sl.end_index):
            picked = sl
            break
    if picked is None:
        raise SystemExit(f"no eligible window for s{subject_id} {activity_name}")
    s0, s1 = int(picked.start_index), int(picked.end_index)
    # Chest IMU accel already in g in this repo's loader
    xyz_g = np.asarray(rec.acceleration_g[s0:s1], dtype=np.float64)
    if xyz_g.shape[1] != 3:
        raise SystemExit(f"expected 3-axis accel, got {xyz_g.shape}")
    n = xyz_g.shape[0]
    t_s = np.arange(n, dtype=np.float64) / PAMAP2_FS
    meta = {
        "source": "pamap2",
        "subject_id": subject_id,
        "activity": activity_name,
        "activity_id": aid,
        "sensor": "chest_acceleration",
        "start_index": s0,
        "end_index": s1,
        "start_time_s": float(picked.start_time_s),
        "n_samples": n,
        "fs_hz": PAMAP2_FS,
        "units": "g",
        "gravity_retained": True,
        "last_sample_s": float(t_s[-1]),
        "note": "RAW chest accel (gravity retained) — 3 separate axis plots, parallel to XY/YZ/XZ GIFs",
    }
    return t_s, xyz_g, meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=("mhealth", "pamap2"), required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--mhealth-log",
        type=Path,
        default=_REPO / "data/raw/mhealth/MHEALTHDATASET/mHealth_subject1.log",
    )
    ap.add_argument("--mhealth-start-row", type=int, default=28350)
    ap.add_argument("--mhealth-n-samples", type=int, default=500)
    ap.add_argument("--subject", type=int, default=101)
    ap.add_argument("--activity", default="walking")
    ap.add_argument(
        "--also-stacked",
        action="store_true",
        default=False,
        help="Also write a stacked XYZ composite (default: separate X/Y/Z only)",
    )
    args = ap.parse_args()

    if args.source == "mhealth":
        t_s, xyz, meta = load_mhealth_window(
            args.mhealth_log.expanduser(),
            start_row=args.mhealth_start_row,
            n_samples=args.mhealth_n_samples,
        )
        title = "MHEALTH: right-forearm acceleration | Walking | Participant 1"
        subtitle = (
            f"Same window as the XY/YZ/XZ GIF: {meta['n_samples']} samples at "
            f"{int(meta['fs_hz'])} Hz, [0, 10) s"
        )
        footer = (
            f"Raw acceleration in g, gravity retained | Original recording rows "
            f"[{meta['rows'][0]}, {meta['rows'][1]}) | Last sample at {meta['last_sample_s']:.2f} s"
        )
        stem = "mhealth_s1_walking_forearm"
    else:
        t_s, xyz, meta = load_pamap2_window(subject_id=args.subject, activity_name=args.activity)
        title = (
            f"PAMAP2: chest acceleration | {args.activity} | subject {args.subject}"
        )
        subtitle = (
            f"Same 10 s recognition window as plane GIFs: {meta['n_samples']} samples at "
            f"{int(meta['fs_hz'])} Hz"
        )
        footer = (
            f"Raw acceleration in g, gravity retained | indices [{meta['start_index']}, "
            f"{meta['end_index']}) | t0={meta['start_time_s']:.2f} s | "
            f"Last sample at {meta['last_sample_s']:.2f} s"
        )
        stem = f"pamap2_s{args.subject}_{args.activity}_chest"

    paths = render_separate_axis_pngs(
        t_s=t_s,
        xyz_g=xyz,
        out_dir=args.out_dir.expanduser(),
        title_prefix=title,
        subtitle=subtitle,
        footer=footer,
        stem=stem,
        include_stacked=bool(args.also_stacked),
    )
    payload = {
        "meta": meta,
        "outputs": paths,
        "layout": "three_separate_axis_pngs"
        + ("_plus_stacked" if args.also_stacked else ""),
    }
    out_json = args.out_dir / f"{stem}_manifest.json"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
