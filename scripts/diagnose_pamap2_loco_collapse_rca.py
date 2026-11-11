#!/usr/bin/env python3
"""Loco collapse RCA: confusion, walk destinations, high-rate→running attractor.

Pins hypotheses C1/C6 (and feeds C2/C5 via optional compare mode) for standing /
walking / running / rope under the sealed 1-layer shared-Conv arm.

Usage:
  .venv/bin/python -u scripts/diagnose_pamap2_loco_collapse_rca.py \\
    --checkpoint outputs/pamap2/experiments/snn_tuning_standing_loco_radiallog_from_e1/checkpoint_last.pt \\
    --preprocess radiallog_with_gravity --subjects 101,105 --device mps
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
import torch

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
from crossaxial_snn.three_branch import CrossAxialThreeBranch
from scripts.eval_pamap2_snn_tuning_multisubject import load_windows_for_subject
from scripts.pamap2_lodo_common import metrics_fixed12_and_supported
from scripts.run_pamap2_snn_full_eligible_raw import _cfg

OUT_DEFAULT = _REPO / "outputs/pamap2/meetings/all9_macrof1_program/rca"
PROTOCOL = _REPO / "data/raw/pamap2/PAMAP2_Dataset/Protocol"
CLASS_NAMES = [PROTOCOL_ACTIVITY_NAMES[a] for a in PROTOCOL_ACTIVITY_IDS]
STANDING_I = 2
WALKING_I = 3
RUNNING_I = 4
NORDIC_I = 6
ROPE_I = 11
FOCUS = (STANDING_I, WALKING_I, RUNNING_I, NORDIC_I, ROPE_I)


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 12) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        if 0 <= t < n_classes and 0 <= p < n_classes:
            cm[t, p] += 1
    return cm


def true_class_destinations(
    y_true: np.ndarray, y_pred: np.ndarray, true_class: int, n_classes: int = 12
) -> np.ndarray:
    dest = np.zeros(n_classes, dtype=np.int64)
    mask = y_true == true_class
    for p in y_pred[mask].tolist():
        if 0 <= p < n_classes:
            dest[p] += 1
    return dest


def attractor_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    spike_sums: np.ndarray,
    running_index: int = RUNNING_I,
) -> dict:
    counts = np.bincount(y_pred.astype(np.int64), minlength=12)
    mode = int(np.argmax(counts))
    spikes = np.asarray(spike_sums, dtype=np.float64).reshape(-1)
    return {
        "predicted_mode_class": mode,
        "predicted_mode_name": CLASS_NAMES[mode],
        "predicted_counts": counts.tolist(),
        "frac_predicted_running": float(counts[running_index] / max(1, len(y_pred))),
        "mean_spike_sum": float(spikes.mean()) if spikes.size else None,
        "corr_spike_sum_vs_pred_is_running": (
            float(np.corrcoef(spikes, (y_pred == running_index).astype(np.float64))[0, 1])
            if spikes.size > 2 and np.std(spikes) > 0
            else None
        ),
        "n": int(len(y_pred)),
        "n_true": int(len(y_true)),
    }


def _encode_occ(accel: np.ndarray):
    return events_to_occupancy_frames(encode_window(accel), accel.shape[0])


def encode_batch(
    windows: list[dict],
    rec,
    filt,
    device: torch.device,
    preprocess: PreprocessMode,
):
    xy_l, yz_l, xz_l, y_l = [], [], [], []
    for row in windows:
        s0, s1 = int(row["start_index"]), int(row["end_index"])
        if not eligible_for_training(filt, s0, s1):
            raise SystemExit(f"ineligible {row['window_key']}")
        accel = accel_for_mode(
            preprocess,
            raw_g=rec.acceleration_g,
            filtered=filt,
            start_index=s0,
            end_index=s1,
        )
        xy, yz, xz = _encode_occ(accel)
        xy_l.append(torch.from_numpy(xy.astype(np.float32) * GAIN))
        yz_l.append(torch.from_numpy(yz.astype(np.float32) * GAIN))
        xz_l.append(torch.from_numpy(xz.astype(np.float32) * GAIN))
        y_l.append(int(row["class_index"]))
    return (
        torch.stack(xy_l).to(device),
        torch.stack(yz_l).to(device),
        torch.stack(xz_l).to(device),
        torch.tensor(y_l, dtype=torch.long, device=device),
    )


def eval_subject_detailed(
    model: CrossAxialThreeBranch,
    sid: int,
    device: torch.device,
    preprocess: PreprocessMode,
    batch_size: int,
) -> dict:
    windows = load_windows_for_subject(sid)
    rec = load_subject_dat(PROTOCOL / f"subject{sid}.dat")
    filt = filter_recording(rec.timestamps_s, rec.acceleration_g)
    preds, trues, spike_sums, feat_norms, run_logits = [], [], [], [], []
    bs = batch_size
    i = 0
    while i < len(windows):
        chunk = windows[i : i + bs]
        try:
            t_xy, t_yz, t_xz, y = encode_batch(chunk, rec, filt, device, preprocess)
            with torch.no_grad():
                out = model.forward_train(t_xy, t_yz, t_xz)
            logits = out.logits.detach().cpu().numpy()
            pred = logits.argmax(axis=-1)
            preds.extend(pred.tolist())
            trues.extend(y.detach().cpu().numpy().tolist())
            sc = out.spike_counts.detach().cpu().numpy().sum(axis=1)
            spike_sums.extend(sc.tolist())
            feats = out.features.detach().cpu().numpy()
            feat_norms.extend(np.linalg.norm(feats, axis=1).tolist())
            run_logits.extend(logits[:, RUNNING_I].tolist())
            i += len(chunk)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() and "MPS" not in str(exc):
                raise
            if bs <= 1:
                raise
            bs = max(1, bs // 2)
            if device.type == "mps":
                torch.mps.empty_cache()
            continue
        if i % 40 == 0 or i >= len(windows):
            print(f"  s{sid}: {i}/{len(windows)} (bs={bs})", flush=True)

    yt = np.asarray(trues, dtype=np.int64)
    yp = np.asarray(preds, dtype=np.int64)
    spikes = np.asarray(spike_sums, dtype=np.float64)
    norms = np.asarray(feat_norms, dtype=np.float64)
    rlog = np.asarray(run_logits, dtype=np.float64)
    cm = confusion_counts(yt, yp, 12)
    metrics = metrics_fixed12_and_supported(yt, yp)
    destinations = {
        CLASS_NAMES[c]: {
            CLASS_NAMES[j]: int(true_class_destinations(yt, yp, c)[j]) for j in range(12)
        }
        for c in FOCUS
    }
    # C1: corr spike vs running logit
    corr_spk_runlogit = (
        float(np.corrcoef(spikes, rlog)[0, 1])
        if spikes.size > 2 and np.std(spikes) > 0 and np.std(rlog) > 0
        else None
    )
    corr_norm_runlogit = (
        float(np.corrcoef(norms, rlog)[0, 1])
        if norms.size > 2 and np.std(norms) > 0 and np.std(rlog) > 0
        else None
    )
    attr = attractor_summary(yt, yp, spikes, RUNNING_I)
    attr["corr_spike_sum_vs_running_logit"] = corr_spk_runlogit
    attr["corr_feat_norm_vs_running_logit"] = corr_norm_runlogit

    # C6: standing error mass
    stand_dest = true_class_destinations(yt, yp, STANDING_I)
    stand_err = stand_dest.copy()
    stand_err[STANDING_I] = 0
    static_ish = {1, 10}  # sitting, ironing
    loco_ish = {WALKING_I, RUNNING_I, NORDIC_I}
    c6 = {
        "standing_support": int(stand_dest.sum()),
        "standing_correct": int(stand_dest[STANDING_I]),
        "frac_errors_to_sit_or_iron": float(
            sum(stand_err[i] for i in static_ish) / max(1, int(stand_err.sum()))
        ),
        "frac_errors_to_walk_run_nordic": float(
            sum(stand_err[i] for i in loco_ish) / max(1, int(stand_err.sum()))
        ),
        "destinations": {CLASS_NAMES[j]: int(stand_dest[j]) for j in range(12)},
    }

    walk_dest = true_class_destinations(yt, yp, WALKING_I)
    walk_err = walk_dest.copy()
    walk_err[WALKING_I] = 0
    c1_walk = {
        "walking_support": int(walk_dest.sum()),
        "walking_correct": int(walk_dest[WALKING_I]),
        "frac_errors_to_running": float(walk_err[RUNNING_I] / max(1, int(walk_err.sum()))),
        "dominant_wrong_class": (
            int(np.argmax(walk_err)) if walk_err.sum() else None
        ),
        "dominant_wrong_name": (
            CLASS_NAMES[int(np.argmax(walk_err))] if walk_err.sum() else None
        ),
    }

    return {
        "subject_id": sid,
        "n": int(len(yt)),
        "macro_f1_fixed_12": float(metrics["macro_f1_fixed_12"]),
        "confusion": cm.tolist(),
        "destinations_focus": destinations,
        "attractor": attr,
        "C1_walking": c1_walk,
        "C6_standing": c6,
        "y_true": yt,
        "y_pred": yp,
        "spike_sums": spikes,
        "feat_norms": norms,
        "running_logits": rlog,
    }


def plot_confusion(cm: np.ndarray, sid: int, out: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(12))
    ax.set_yticks(range(12))
    ax.set_xticklabels(CLASS_NAMES, rotation=75, ha="right", fontsize=8)
    ax.set_yticklabels(CLASS_NAMES, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    for i in range(12):
        for j in range(12):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_walk_dest(dest: dict, sid: int, out: Path) -> None:
    names = list(dest.keys())
    vals = [dest[n] for n in names]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    colors = ["#e45756" if n == "running" else ("#4c78a8" if n == "walking" else "#9ecae1") for n in names]
    ax.bar(names, vals, color=colors)
    ax.set_title(f"s{sid}: where TRUE walking went")
    ax.set_ylabel("count")
    ax.tick_params(axis="x", rotation=70)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument(
        "--preprocess",
        choices=["raw_xyz", "radiallog_with_gravity"],
        default="radiallog_with_gravity",
    )
    ap.add_argument("--subjects", default="101,105")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    args = ap.parse_args()

    ckpt = args.checkpoint.expanduser()
    if not ckpt.is_file():
        raise SystemExit(f"missing checkpoint {ckpt}")
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    preprocess = PreprocessMode(args.preprocess)
    device = torch.device(args.device)
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS unavailable")

    loaded = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = CrossAxialThreeBranch(_cfg()).to(device).eval()
    model.load_state_dict(loaded["state_dict"])
    for p in model.parameters():
        p.requires_grad_(False)
    fp = weight_fingerprint(model)
    print("fp", fp, "preprocess", preprocess.value, flush=True)

    subjects = [int(x) for x in args.subjects.split(",") if x.strip()]
    reports = []
    for sid in subjects:
        print(f"eval s{sid}", flush=True)
        rep = eval_subject_detailed(model, sid, device, preprocess, args.batch_size)
        cm = np.asarray(rep["confusion"], dtype=np.int64)
        plot_confusion(
            cm,
            sid,
            out_dir / f"confusion_s{sid}_{preprocess.value}.png",
            f"s{sid} confusion · {preprocess.value} · fp {fp[:8]}",
        )
        plot_walk_dest(
            rep["destinations_focus"]["walking"],
            sid,
            out_dir / f"walk_dest_s{sid}_{preprocess.value}.png",
        )
        np.savez_compressed(
            out_dir / f"preds_s{sid}_{preprocess.value}.npz",
            y_true=rep["y_true"],
            y_pred=rep["y_pred"],
            spike_sums=rep["spike_sums"],
            feat_norms=rep["feat_norms"],
            running_logits=rep["running_logits"],
        )
        slim = {k: v for k, v in rep.items() if k not in {"y_true", "y_pred", "spike_sums", "feat_norms", "running_logits"}}
        reports.append(slim)
        print(json.dumps({"subject_id": sid, "C1": slim["C1_walking"], "C6": slim["C6_standing"], "attractor_mode": slim["attractor"]["predicted_mode_name"]}, indent=2), flush=True)

    # Hypothesis notes from 101+105 if both present
    by = {r["subject_id"]: r for r in reports}
    hyp = {}
    if 101 in by and 105 in by:
        c1_ok = (
            by[105]["C1_walking"]["frac_errors_to_running"] >= 0.4
            or by[101]["C1_walking"]["frac_errors_to_running"] >= 0.4
            or by[105]["C1_walking"]["dominant_wrong_name"] == "running"
            or by[101]["C1_walking"]["dominant_wrong_name"] == "running"
        )
        hyp["C1_high_rate_running_attractor"] = {
            "supported": bool(c1_ok),
            "s101": by[101]["C1_walking"],
            "s105": by[105]["C1_walking"],
            "attractor_s105": by[105]["attractor"],
        }
        hyp["C6_standing_to_static"] = {
            "supported": bool(by[105]["C6_standing"]["frac_errors_to_sit_or_iron"] >= 0.4),
            "s101": by[101]["C6_standing"],
            "s105": by[105]["C6_standing"],
        }

    payload = {
        "checkpoint": str(ckpt.relative_to(_REPO)) if ckpt.is_relative_to(_REPO) else str(ckpt),
        "weight_fingerprint": fp,
        "preprocess": preprocess.value,
        "subjects": reports,
        "hypothesis_notes": hyp,
    }
    (out_dir / f"rca_summary_{preprocess.value}.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("wrote", out_dir, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
