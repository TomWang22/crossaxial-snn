#!/usr/bin/env python3
"""CPU-only realign gallery: hand IMU × 8-class × pure × persistent pen.

Writes outputs/pamap2/meetings/hand8_pure_realign/
  gifs_bw_3px/, axis_xyz/, OPEN.html, REALIGN_GALLERY.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from crossaxial_snn.datasets.pamap2 import (
    ABHISHEK_ACTIVITY_IDS,
    ABHISHEK_ACTIVITY_NAMES,
    Pamap2SensorSpec,
    load_subject_dat,
)
from crossaxial_snn.encoder import encode_window
from crossaxial_snn.events_to_frames import events_to_occupancy_frames
from crossaxial_snn.viz_encoder_planes import LINE_THICKNESS, dilate_binary
from crossaxial_snn.windowing import build_activity_windows
from scripts.render_axis_xyz_panel_plots import PAMAP2_FS, render_separate_axis_pngs

GALLERY = _REPO / "outputs/pamap2/meetings/hand8_pure_realign"
PROTOCOL = _REPO / "data/raw/pamap2/PAMAP2_Dataset/Protocol"
SUBJECTS = tuple(range(101, 110))
GIF_STRIDE = 10
SENSOR = Pamap2SensorSpec(location="hand", stream="acc16")


def _font(size: int = 12):
    for p in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ):
        try:
            return ImageFont.truetype(p, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def pick_window(rec, activity_id: int):
    wins = build_activity_windows(
        rec.timestamps_s,
        rec.activity_ids,
        rec.acceleration_g,
        window_s=10.0,
        hop_s=5.0,
        allowed_activity_ids=ABHISHEK_ACTIVITY_IDS,
        exclude_activity_ids=(0,),
        require_n_samples=1001,
    )
    for sl in wins.kept:
        if int(sl.activity_id) == activity_id:
            return sl
    return None


def frac_lit(xy, yz, xz) -> float:
    present = (
        (xy[:, 0] > 0).any(axis=(1, 2))
        | (yz[:, 0] > 0).any(axis=(1, 2))
        | (xz[:, 0] > 0).any(axis=(1, 2))
    )
    return float(present.mean())


def render_gif(xy, yz, xz, *, sid: int, aname: str, out_gif: Path) -> Path:
    T = xy.shape[0]
    idxs = list(range(0, T, GIF_STRIDE))
    if T - 1 not in idxs:
        idxs.append(T - 1)
    frames = []
    font = _font(12)
    for t in idxs:
        canvas = Image.new("RGB", (920, 340), (0, 0, 0))
        d = ImageDraw.Draw(canvas)
        d.text(
            (10, 4),
            "HAND IMU · RAW · persistent tip · 3px presentation dilation · no trail",
            fill=(220, 220, 220),
            font=font,
        )
        panel_w = 280
        for i, (pname, occ) in enumerate((("XY", xy), ("YZ", yz), ("XZ", xz))):
            frame = (occ[t, 0] > 0).astype(np.uint8)
            disp = dilate_binary(frame, thickness=LINE_THICKNESS)
            big = np.kron(disp * 255, np.ones((2, 2), dtype=np.uint8))
            rgb = np.stack([big, big, big], axis=-1)
            im = Image.fromarray(rgb).resize((panel_w - 10, panel_w - 40))
            x0 = 20 + i * (panel_w + 20)
            d.text((x0, 24), f"{pname} lit={int(frame.sum())}", fill=(200, 200, 200), font=font)
            canvas.paste(im, (x0, 44))
        d.text(
            (10, 318),
            f"s{sid} · {aname} · t={t / PAMAP2_FS:.2f}/10s · tip must stay lit when still",
            fill=(180, 180, 180),
            font=font,
        )
        frames.append(canvas)
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=100, loop=0)
    frames[len(frames) // 2].save(out_gif.with_name(out_gif.stem + "_mid.png"))
    return out_gif


def write_open(rows: list[dict]) -> Path:
    parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>PAMAP2 hand8 realign</title>",
        "<style>body{font-family:-apple-system,Helvetica,Arial,sans-serif;margin:2rem;max-width:980px}",
        ".warn{background:#fff3cd;border:1px solid #856404;padding:0.75rem;margin:1rem 0}",
        "img{max-width:100%;border:1px solid #ccc;margin:0.3rem 0} table{border-collapse:collapse}",
        "td,th{border:1px solid #ccc;padding:0.35rem 0.5rem}</style></head><body>",
        "<h1>PAMAP2 hand IMU × 8-class × pure — realign gallery</h1>",
        "<div class='warn'><strong>Abhishek realign:</strong> wrist cols 4–6 · "
        "classes lying/sitting/standing/walking/asc/desc/vacuum/ironing · pure windows · "
        "persistent gravity pen tip (no blank still frames). "
        "5-fold deferred.</div>",
        "<p>See <code>docs/superpowers/specs/2026-11-11-pamap2-abhishek-realign-design.md</code> "
        "and <code>../verification/eligibility_hand8_pure/SUPPORT_TABLE.md</code>.</p>",
        "<h2>Per movement (GIF + X/Y/Z)</h2>",
    ]
    by_act: dict[str, list[dict]] = {}
    for r in rows:
        by_act.setdefault(r["activity"], []).append(r)
    for aname in [ABHISHEK_ACTIVITY_NAMES[a] for a in ABHISHEK_ACTIVITY_IDS]:
        parts.append(f"<h3>{aname}</h3><ol>")
        for r in by_act.get(aname, []):
            lit = r["frac_timesteps_with_any_lit"]
            parts.append(
                f"<li>s{r['subject_id']} · lit_frac=<strong>{lit:.3f}</strong> · "
                f"<a href='{r['gif']}'>GIF</a> · <a href='{r['mid']}'>mid</a> · "
                f"axes <a href='{r['axis']['X']}'>X</a> · "
                f"<a href='{r['axis']['Y']}'>Y</a> · "
                f"<a href='{r['axis']['Z']}'>Z</a></li>"
            )
            parts.append(f"<p><img src='{r['gif']}' alt='gif' style='max-width:640px'></p>")
            for ax in ("X", "Y", "Z"):
                parts.append(f"<p><img src='{r['axis'][ax]}' alt='{ax}'></p>")
        parts.append("</ol>")
    parts.append("</body></html>")
    path = GALLERY / "OPEN.html"
    path.write_text("\n".join(parts))
    return path


def main() -> int:
    GALLERY.mkdir(parents=True, exist_ok=True)
    gif_dir = GALLERY / "gifs_bw_3px"
    axis_dir = GALLERY / "axis_xyz"
    gif_dir.mkdir(exist_ok=True)
    axis_dir.mkdir(exist_ok=True)

    recs = {
        sid: load_subject_dat(PROTOCOL / f"subject{sid}.dat", sensor=SENSOR)
        for sid in SUBJECTS
        if (PROTOCOL / f"subject{sid}.dat").is_file()
    }

    rows: list[dict] = []
    for aid in ABHISHEK_ACTIVITY_IDS:
        aname = ABHISHEK_ACTIVITY_NAMES[aid]
        # Prefer subject with a window; try 105 then others.
        order = (105, 101, 106, 104, 103, 107, 108, 102, 109)
        picked_sid = None
        sl = None
        for sid in order:
            if sid not in recs:
                continue
            sl = pick_window(recs[sid], aid)
            if sl is not None:
                picked_sid = sid
                break
        if sl is None or picked_sid is None:
            print(f"skip {aname}: no pure window", flush=True)
            continue
        rec = recs[picked_sid]
        s0, s1 = int(sl.start_index), int(sl.end_index)
        xyz = rec.acceleration_g[s0:s1].astype(np.float64)
        xy, yz, xz = events_to_occupancy_frames(encode_window(xyz), xyz.shape[0])
        lit = frac_lit(xy, yz, xz)
        stem = f"s{picked_sid}_{aname}"
        print(f"render {stem} lit_frac={lit:.4f}", flush=True)
        gif = gif_dir / f"{stem}.gif"
        render_gif(xy, yz, xz, sid=picked_sid, aname=aname, out_gif=gif)
        t_s = np.arange(xyz.shape[0], dtype=float) / PAMAP2_FS
        render_separate_axis_pngs(
            t_s=t_s,
            xyz_g=xyz,
            out_dir=axis_dir,
            title_prefix=f"PAMAP2: hand acceleration | {aname} | subject {picked_sid}",
            subtitle=f"Same 10 s window as plane GIF: {xyz.shape[0]} samples at {int(PAMAP2_FS)} Hz",
            footer=(
                f"Raw hand accel in g, gravity retained | indices [{s0}, {s1}) | "
                f"t0={float(sl.start_time_s):.2f} s | Last sample at {t_s[-1]:.2f} s"
            ),
            stem=stem,
            include_stacked=False,
        )
        rows.append(
            {
                "subject_id": picked_sid,
                "activity_id": aid,
                "activity": aname,
                "start_index": s0,
                "end_index": s1,
                "frac_timesteps_with_any_lit": lit,
                "gif": f"gifs_bw_3px/{stem}.gif",
                "mid": f"gifs_bw_3px/{stem}_mid.png",
                "axis": {
                    "X": f"axis_xyz/{stem}_X.png",
                    "Y": f"axis_xyz/{stem}_Y.png",
                    "Z": f"axis_xyz/{stem}_Z.png",
                },
            }
        )

    (GALLERY / "REALIGN_GALLERY.json").write_text(json.dumps({"rows": rows}, indent=2) + "\n")
    open_path = write_open(rows)
    static_ok = all(
        r["frac_timesteps_with_any_lit"] >= 0.999
        for r in rows
        if r["activity"] in ("lying", "sitting", "standing")
    )
    print(f"OPEN {open_path} n={len(rows)} static_tip_ok={static_ok}")
    if not static_ok:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
