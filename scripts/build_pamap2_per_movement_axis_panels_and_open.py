#!/usr/bin/env python3
"""CPU-only: separate X/Y/Z accel PNGs for every PAMAP2 movement×subject + refresh OPEN.

Does not use MPS/CUDA. Safe beside the reweight training job.

Writes under:
  outputs/pamap2/meetings/radiallog_standing_loco/axis_xyz/
  outputs/pamap2/meetings/radiallog_standing_loco/OPEN.html
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from crossaxial_snn.datasets.pamap2 import (
    PROTOCOL_ACTIVITY_IDS,
    PROTOCOL_ACTIVITY_NAMES,
    load_subject_dat,
)
from crossaxial_snn.preprocess_radiallog import eligible_for_training, filter_recording
from crossaxial_snn.windowing import build_activity_windows
from scripts.render_axis_xyz_panel_plots import PAMAP2_FS, render_separate_axis_pngs

GALLERY = _REPO / "outputs/pamap2/meetings/radiallog_standing_loco"
AXIS_DIR = GALLERY / "axis_xyz"
RESULTS = GALLERY / "RESULTS_BW.json"
PROTOCOL = _REPO / "data/raw/pamap2/PAMAP2_Dataset/Protocol"
SUBJECTS = (101, 103, 104, 105, 106, 107, 108)
E1_DEV105 = 0.5840890568381537


def pick_window(rec, filt, activity_id: int):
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
    for sl in wins.kept:
        if int(sl.activity_id) != activity_id:
            continue
        if eligible_for_training(filt, sl.start_index, sl.end_index):
            return sl
    return None


def render_all() -> list[dict]:
    AXIS_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for sid in SUBJECTS:
        rec = load_subject_dat(PROTOCOL / f"subject{sid}.dat")
        filt = filter_recording(rec.timestamps_s, rec.acceleration_g)
        for aid in PROTOCOL_ACTIVITY_IDS:
            aname = PROTOCOL_ACTIVITY_NAMES[aid]
            picked = pick_window(rec, filt, aid)
            if picked is None:
                print(f"skip s{sid} {aname}", flush=True)
                continue
            s0, s1 = int(picked.start_index), int(picked.end_index)
            xyz = rec.acceleration_g[s0:s1].astype(float)
            n = xyz.shape[0]
            t_s = __import__("numpy").arange(n, dtype=float) / PAMAP2_FS
            stem = f"s{sid}_{aname}"
            title = f"PAMAP2: chest acceleration | {aname} | subject {sid}"
            subtitle = (
                f"Same 10 s window as plane GIF: {n} samples at {int(PAMAP2_FS)} Hz"
            )
            footer = (
                f"Raw acceleration in g, gravity retained | indices [{s0}, {s1}) | "
                f"t0={float(picked.start_time_s):.2f} s | Last sample at {t_s[-1]:.2f} s"
            )
            print(f"axes s{sid} {aname}", flush=True)
            paths = render_separate_axis_pngs(
                t_s=t_s,
                xyz_g=xyz,
                out_dir=AXIS_DIR,
                title_prefix=title,
                subtitle=subtitle,
                footer=footer,
                stem=stem,
                include_stacked=False,
            )
            # gallery-relative paths
            rel = {
                k: f"axis_xyz/{stem}_{k}.png" for k in ("X", "Y", "Z")
            }
            rows.append(
                {
                    "subject_id": sid,
                    "activity_id": aid,
                    "activity": aname,
                    "axis_X": rel["X"],
                    "axis_Y": rel["Y"],
                    "axis_Z": rel["Z"],
                    "start_index": s0,
                    "end_index": s1,
                    "start_time_s": float(picked.start_time_s),
                }
            )
    (AXIS_DIR / "AXIS_PANELS.json").write_text(json.dumps({"panels": rows}, indent=2) + "\n")
    return rows


def write_open(evals: list[dict], gifs: list[dict], axis_rows: list[dict], ckpt: dict, arch: dict) -> Path:
    s105 = next(e for e in evals if e["subject_id"] == 105)
    pc = s105.get("per_class_f1") or {}
    rows = "".join(
        f"<tr><td>{e['subject_id']}</td><td>{e['role']}</td><td>{e['n']}</td>"
        f"<td><strong>{e['macro_f1_fixed_12']:.4f}</strong></td></tr>"
        for e in evals
    )
    axis_by = {(r["subject_id"], r["activity"]): r for r in axis_rows}
    by_act: dict[str, list] = {}
    for g in gifs:
        by_act.setdefault(g["activity"], []).append(g)

    sections = []
    for aid in PROTOCOL_ACTIVITY_IDS:
        aname = PROTOCOL_ACTIVITY_NAMES[aid]
        items = by_act.get(aname, [])
        if not items:
            sections.append(f"<h3>MOVEMENT = {aname.upper()}</h3><p><em>no eligible window</em></p>")
            continue
        lis = []
        for g in sorted(items, key=lambda x: x["subject_id"]):
            ax = axis_by.get((g["subject_id"], aname))
            axis_links = ""
            if ax:
                axis_links = (
                    f' · axes: <a href="{ax["axis_X"]}">X</a> · '
                    f'<a href="{ax["axis_Y"]}">Y</a> · '
                    f'<a href="{ax["axis_Z"]}">Z</a>'
                )
            lis.append(
                f'<li><a href="{g["gif"]}">s{g["subject_id"]} · {aname} GIF</a> '
                f'(in {g["input_pixels_per_s"]:.0f} px/s · LIF {g["lif_spikes_per_s"]:.1f}/s · '
                f'CV {g.get("lif_rate_cv", float("nan")):.2f}) · <a href="{g["mid"]}">mid</a>'
                f"{axis_links}</li>"
            )
        sections.append(f"<h3>MOVEMENT = {aname.upper()}</h3><ol>{''.join(lis)}</ol>")

    pc_rows = "".join(
        f"<tr><td>{k}</td><td><strong>{float(v):.3f}</strong></td></tr>"
        for k, v in pc.items()
    )

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>PAMAP2 radial-log OPEN</title>
<style>
body{{font-family:-apple-system,Helvetica,Arial,sans-serif;margin:2rem;max-width:980px;line-height:1.45}}
.box{{border:1px solid #333;padding:1rem;background:#f7f9fc;margin:1rem 0}}
.warn{{background:#fff3cd;border:1px solid #856404;padding:0.75rem;margin:1rem 0}}
table{{border-collapse:collapse;width:100%}} td,th{{border:1px solid #ccc;padding:0.35rem 0.5rem}}
h3{{color:#0b3d2e}} img{{max-width:100%;border:1px solid #ccc;margin:0.4rem 0}}
</style></head><body>
<h1>PAMAP2 radial-log — GIFs + per-axis accel + collapse RCA</h1>
<div class="warn"><strong>GIF:</strong> B&amp;W SNN-input cells · 3px presentation dilation · no trail.
<strong>Axes:</strong> separate X / Y / Z PNGs (not three-in-one) · same 10 s window as GIF.
<a href="ERRATIC_LIF_ROOT_CAUSE.md">Why LIF looks erratic</a> ·
<a href="COLLAPSE_ROOT_CAUSE.md">Why walking/rope F1 = 0</a></div>
<div class="box">
<strong>Preprocess:</strong> radiallog_with_gravity<br>
<strong>Conv2d:</strong> {(arch.get('Conv2d') or {}).get('weight_shape')} shared across planes<br>
<strong>Checkpoint:</strong> {ckpt.get('path')} · fp <code>{ckpt.get('weight_fingerprint')}</code>
· steps {ckpt.get('cumulative_optimizer_step')}
</div>
<h2>Macro-F1</h2>
<table><thead><tr><th>Subject</th><th>Role</th><th>n</th><th>Macro-F1</th></tr></thead>
<tbody>{rows}</tbody></table>
<p>Held-out 105: <strong>{s105['macro_f1_fixed_12']:.4f}</strong> (E1 {E1_DEV105:.4f}) — NOT YET past 0.70.</p>
<div class="warn">
<strong>Collapse root cause:</strong> on s105, <strong>walking 0.00</strong> (22/22 → Nordic_walking),
<strong>rope 0.00</strong>, running mostly → Nordic; standing → sit/iron/lying.
Not a running attractor. <a href="COLLAPSE_ROOT_CAUSE.md">full writeup</a>
· <a href="../all9_macrof1_program/OPEN.html">all-9 RCA</a>
</div>
<h2>Held-out 105 per-class F1</h2>
<table><thead><tr><th>Class</th><th>F1</th></tr></thead><tbody>{pc_rows}</tbody></table>
<h2>Confusion + where walking went (s105)</h2>
<p><img src="rca/walk_dest_s105_radiallog_with_gravity.png" alt="walk destinations"></p>
<p><img src="rca/confusion_s105_radiallog_with_gravity.png" alt="confusion"></p>
<h2>Every movement × subject (GIF + separate X/Y/Z)</h2>
<p>Each row: trajectory GIF · mid frame · <strong>X</strong> · <strong>Y</strong> · <strong>Z</strong> accel charts (gravity retained).</p>
{''.join(sections)}
<p><a href="../week2/OPEN.html">← Week 2</a> ·
<a href="EMAIL_DRAFT_ABHISHEK_PAMAP2.md">email draft</a></p>
</body></html>
"""
    path = GALLERY / "OPEN.html"
    path.write_text(html)
    return path


def main() -> int:
    if not RESULTS.is_file():
        raise SystemExit(f"missing {RESULTS}")
    payload = json.loads(RESULTS.read_text())
    evals = payload["evals"]
    gifs = payload["gifs"]
    ckpt = payload.get("checkpoint") or {}
    arch = payload.get("architecture") or {}
    print("rendering separate X/Y/Z for all movements (CPU)…", flush=True)
    axis_rows = render_all()
    open_path = write_open(evals, gifs, axis_rows, ckpt, arch)
    print("OPEN", open_path.resolve())
    print(f"panels={len(axis_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
