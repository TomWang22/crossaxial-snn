#!/usr/bin/env python3
"""Hand8 / Abhishek extract / 30 Hz — Crossaxial PROPOSAL tip @ 256^2.

Matches research proposal encoding (Oct 2026), grid size choice A=256:
  - 3 planes XY/YZ/XZ
  - 1 binary tip occupancy map per plane (encode_window Bresenham events)
  - NO appear/disappear/up/down/trail packing (leak holds memory)
  - Shared Conv 1->64->128->256 @ 256x256 · spike_sum_pool_4x4 · F=49152

Data path LOCKED: Abhishek extract dropna + unfiltered g.
Fold-1 only; Cell3 OFF. Locked: bs=48 (G4), epochs=4, workers=16, walkx2/ascx3/descx3.
(bs=12 was A100-40 habit; tip-only on G4 ~96GB had ~14GB @ bs=12.)

Usage:
  python scripts/run_pamap2_snn_hand8_abhishek_extract_vision3w256_proposal_tip.py \\
    --device cuda --fold 1 --batch-size 48 --preflight
  python scripts/run_pamap2_snn_hand8_abhishek_extract_vision3w256_proposal_tip.py \\
    --device cuda --fold 1 --batch-size 48 --epochs 4 --i-approve-launch
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score

from crossaxial_snn.datasets.pamap2 import (
    ABHISHEK_ACTIVITY_IDS,
    ABHISHEK_ACTIVITY_NAMES,
    default_label_map,
)
from crossaxial_snn.encoder import encode_window
from crossaxial_snn.events_to_frames import events_to_occupancy_frames
from crossaxial_snn.firing_diagnostic import weight_fingerprint
from crossaxial_snn.pamap2_multisubject_101_106 import GAIN, LR
from crossaxial_snn.resample_rate import resample_accel
from crossaxial_snn.three_branch_vision3w256_shared import (
    CrossAxialThreeBranchVision3w256,
    Vision3w256Config,
    VISION3W256_IMAGE_SIZE,
    VISION3W256_SPATIAL_POOL,
)

REPO = _REPO
MANIFEST = (
    REPO
    / "outputs/pamap2/verification/eligibility_hand8_abhishek_extract"
    / "eligible_for_training_manifest.json"
)
WINDOWS_STORE = (
    REPO
    / "outputs/pamap2/verification/eligibility_hand8_abhishek_extract"
    / "windows_store.npz"
)
EXP_ID = "snn_hand8_abhishek_extract_vision3w256_proposal_tip"
EXP_ROOT = REPO / "outputs/pamap2/experiments" / EXP_ID
OCC_CACHE = EXP_ROOT / "occ_cache_abh_unfiltered_256"
PACKING_ID = "proposal_tip"
IN_CHANNELS = 1
LOCKED_BATCH_SIZE = 48  # G4 ~96GB; tip-only was ~14GB @ bs=12
LOCKED_EPOCHS = 4
LOCKED_WORKERS = 16
N_CLASSES = 8
WALK_ID = 4
WALK_OVERSAMPLE = 2
CHECKPOINT_EVERY = 50
SOURCE_HZ = 100.0
TARGET_HZ = 30.0
ACCEL_STREAM = "unfiltered"  # official extract tip stream (g)
CACHE_TAG = "abh_unfiltered_256"
SPATIAL_POOL = VISION3W256_SPATIAL_POOL
IMAGE_SIZE = VISION3W256_IMAGE_SIZE
GRAD_CLIP = 1.0
ASC_ID = 12
DESC_ID = 13
ASC_OVERSAMPLE = 3
DESC_OVERSAMPLE = 3

FOLDS: dict[int, dict[str, tuple[int, ...]]] = {
    0: {"hold": (101, 105, 107), "train": (102, 103, 104, 106, 108)},
    1: {"hold": (102, 104, 106), "train": (101, 103, 105, 107, 108)},
    2: {"hold": (103, 108), "train": (101, 102, 104, 105, 106, 107)},
}


def _encode(accel: np.ndarray):
    ev = encode_window(accel, image_size=IMAGE_SIZE, persistent_tip=True)
    return events_to_occupancy_frames(
        ev, accel.shape[0], height=IMAGE_SIZE, width=IMAGE_SIZE
    )


def _cfg() -> Vision3w256Config:
    cfg = Vision3w256Config(
        n_classes=N_CLASSES,
        spatial_pool=SPATIAL_POOL,
        image_size=IMAGE_SIZE,
        in_channels=IN_CHANNELS,
    )
    if int(cfg.in_channels) != 1:
        raise RuntimeError(f"proposal tip requires in_channels=1; got {cfg.in_channels}")
    if int(cfg.image_size) != 256:
        raise RuntimeError(f"choice A requires image_size=256; got {cfg.image_size}")
    return cfg


def _assert_proposal_encode_shape(accel: np.ndarray) -> None:
    """Smoke: tip planes are (T,1,H,W) — not 6ch packing."""
    xy, yz, xz = _encode(accel)
    for name, arr in (("xy", xy), ("yz", yz), ("xz", xz)):
        if arr.ndim != 4 or arr.shape[1] != 1:
            raise RuntimeError(
                f"proposal tip {name} must be (T,1,H,W); got {arr.shape}"
            )


def _window_cache_key(w: dict, *, target_hz: float) -> str:
    hz_tag = f"{int(round(target_hz))}hz"
    return (
        f"abh_i{int(w['window_idx'])}_s{int(w['subject_id'])}_"
        f"a{int(w['activity_id'])}_{hz_tag}_{CACHE_TAG}"
    )


def load_extract_store(stream: str = ACCEL_STREAM) -> dict[str, np.ndarray]:
    if not WINDOWS_STORE.is_file():
        raise SystemExit(
            f"missing windows store {WINDOWS_STORE}; run "
            "scripts/build_pamap2_abhishek_official_extract.py first"
        )
    z = np.load(WINDOWS_STORE, allow_pickle=True)
    if stream not in z.files:
        raise SystemExit(f"stream {stream!r} not in store; have {z.files}")
    accel = z[stream].astype(np.float32)  # (N, T, 3)
    if np.isnan(accel).any():
        raise SystemExit(f"official extract store has NaNs in {stream}")
    return {
        "accel": accel,
        "activity_id": z["activity_id"].astype(np.int32),
        "subject_id": z["subject_id"].astype(np.int32),
    }


def _encode_one(args: tuple) -> tuple[str, str, int]:
    key, path_str, accel, activity_id, source_hz, target_hz = args
    path = Path(path_str)
    if path.is_file():
        z = np.load(path)
        return key, path_str, int(z["xy"].shape[0])
    accel_use = accel
    if abs(float(source_hz) - float(target_hz)) > 1e-12:
        accel_use = resample_accel(
            accel, source_hz=float(source_hz), target_hz=float(target_hz)
        )
    xy, yz, xz = _encode(accel_use)
    np.savez_compressed(
        path,
        xy=xy.astype(np.uint8),
        yz=yz.astype(np.uint8),
        xz=xz.astype(np.uint8),
        activity_id=int(activity_id),
        source_hz=float(source_hz),
        target_hz=float(target_hz),
        n_samples=int(accel_use.shape[0]),
        extract="abhishek_official",
        accel_stream=ACCEL_STREAM,
        image_size=IMAGE_SIZE,
    )
    return key, path_str, int(xy.shape[0])


def ensure_occ_cache(
    windows: list[dict],
    store: dict[str, np.ndarray],
    cache_dir: Path,
    *,
    workers: int = 4,
    source_hz: float = SOURCE_HZ,
    target_hz: float = TARGET_HZ,
) -> dict[str, Path]:
    from concurrent.futures import ProcessPoolExecutor, as_completed

    cache_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    paths: dict[str, Path] = {}
    accel_all = store["accel"]
    for w in windows:
        key = _window_cache_key(w, target_hz=target_hz)
        path = cache_dir / f"{key}.npz"
        paths[key] = path
        if path.is_file():
            continue
        idx = int(w["window_idx"])
        jobs.append(
            (
                key,
                str(path),
                accel_all[idx].copy(),
                int(w["activity_id"]),
                source_hz,
                target_hz,
            )
        )
    if not jobs:
        return paths
    print(f"encoding {len(jobs)} missing occ windows (abhishek extract)…", flush=True)
    if workers <= 1:
        for job in jobs:
            _encode_one(job)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_encode_one, j) for j in jobs]
            for i, fut in enumerate(as_completed(futs), 1):
                fut.result()
                if i % 50 == 0 or i == len(futs):
                    print(f"  cache {i}/{len(futs)}", flush=True)
    return paths


def load_planes(path: Path, device: torch.device) -> tuple[torch.Tensor, ...]:
    z = np.load(path)
    planes = []
    for name in ("xy", "yz", "xz"):
        arr = z[name].astype(np.float32) * GAIN
        planes.append(torch.from_numpy(arr).unsqueeze(0).to(device))
    return tuple(planes)


def load_batch_planes(
    wins: list[dict],
    paths: dict[str, Path],
    device: torch.device,
    *,
    target_hz: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stack windows on batch dim. Model already expects (B, T, 1, H, W)."""
    xys, yzs, xzs = [], [], []
    for w in wins:
        xy, yz, xz = load_planes(paths[_window_cache_key(w, target_hz=target_hz)], device)
        xys.append(xy)
        yzs.append(yz)
        xzs.append(xz)
    return torch.cat(xys, dim=0), torch.cat(yzs, dim=0), torch.cat(xzs, dim=0)


def build_schedule(fit_wins: list[dict], *, seed: int = 0) -> list[dict]:
    expanded: list[dict] = []
    for w in fit_wins:
        aid = int(w["activity_id"])
        if aid == WALK_ID:
            n = WALK_OVERSAMPLE
        elif aid == ASC_ID:
            n = ASC_OVERSAMPLE
        elif aid == DESC_ID:
            n = DESC_OVERSAMPLE
        else:
            n = 1
        expanded.extend([w] * n)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(expanded))
    return [expanded[int(i)] for i in order]


def class_weights(fit_wins: list[dict], label_to_index: dict[int, int]) -> torch.Tensor:
    counts = np.zeros(N_CLASSES, dtype=np.float64)
    for w in fit_wins:
        counts[label_to_index[int(w["activity_id"])]] += 1.0
    counts = np.maximum(counts, 1.0)
    w = counts.sum() / (N_CLASSES * counts)
    w[label_to_index[WALK_ID]] *= 1.5
    if ASC_ID in label_to_index:
        w[label_to_index[ASC_ID]] *= 2.0
    if DESC_ID in label_to_index:
        w[label_to_index[DESC_ID]] *= 1.5
    return torch.tensor(w, dtype=torch.float32)


def _per_class_dict(per: np.ndarray) -> dict[str, float]:
    return {
        ABHISHEK_ACTIVITY_NAMES[ABHISHEK_ACTIVITY_IDS[i]]: float(per[i])
        for i in range(N_CLASSES)
    }


def _subject_metrics(
    yt_a: np.ndarray,
    yp_a: np.ndarray,
    subjects: np.ndarray,
    walk_idx: int,
) -> dict:
    """Macro / walk F1 broken out per hold subject + unweighted subject mean."""
    per_subject: dict[str, dict] = {}
    for sid in sorted(int(s) for s in set(subjects.tolist())):
        mask = subjects == sid
        yt_s, yp_s = yt_a[mask], yp_a[mask]
        if yt_s.size == 0:
            continue
        macro_s = float(
            f1_score(
                yt_s, yp_s, average="macro", labels=list(range(N_CLASSES)), zero_division=0
            )
        )
        per_s = f1_score(
            yt_s, yp_s, average=None, labels=list(range(N_CLASSES)), zero_division=0
        )
        n_walk = int((yt_s == walk_idx).sum())
        n_walk_ok = int(((yt_s == walk_idx) & (yp_s == walk_idx)).sum())
        per_subject[str(sid)] = {
            "macro_f1": macro_s,
            "walking_f1": float(per_s[walk_idx]),
            "n_eval": int(mask.sum()),
            "n_walk_true": n_walk,
            "n_walk_correct": n_walk_ok,
            "per_class_f1": _per_class_dict(per_s),
        }
    macros = [v["macro_f1"] for v in per_subject.values()]
    walks = [v["walking_f1"] for v in per_subject.values()]
    return {
        "per_subject": per_subject,
        "macro_f1_per_subject": {k: v["macro_f1"] for k, v in per_subject.items()},
        "walking_f1_per_subject": {k: v["walking_f1"] for k, v in per_subject.items()},
        "macro_f1_mean_over_hold_subjects": float(np.mean(macros)) if macros else 0.0,
        "walking_f1_mean_over_hold_subjects": float(np.mean(walks)) if walks else 0.0,
    }


def eval_hold(
    model: CrossAxialThreeBranchVision3w256,
    hold_wins: list[dict],
    paths: dict[str, Path],
    label_to_index: dict[int, int],
    device: torch.device,
    *,
    target_hz: float,
) -> dict:
    model.eval()
    yt, yp, subjects = [], [], []
    with torch.no_grad():
        for i, w in enumerate(hold_wins):
            planes = load_planes(paths[_window_cache_key(w, target_hz=target_hz)], device)
            out = model(planes[0], planes[1], planes[2])
            pred = int(out.logits.argmax(dim=-1).item())
            yt.append(label_to_index[int(w["activity_id"])])
            yp.append(pred)
            subjects.append(int(w["subject_id"]))
            if (i + 1) % 40 == 0 or i + 1 == len(hold_wins):
                print(f"  eval {i+1}/{len(hold_wins)}", flush=True)
    yt_a, yp_a = np.asarray(yt), np.asarray(yp)
    sub_a = np.asarray(subjects)
    macro = float(
        f1_score(
            yt_a, yp_a, average="macro", labels=list(range(N_CLASSES)), zero_division=0
        )
    )
    per = f1_score(
        yt_a, yp_a, average=None, labels=list(range(N_CLASSES)), zero_division=0
    )
    pred_mode = Counter(yp_a.tolist()).most_common(1)[0]
    walk_idx = label_to_index[WALK_ID]
    cm = confusion_matrix(yt_a, yp_a, labels=list(range(N_CLASSES))).tolist()
    sub_metrics = _subject_metrics(yt_a, yp_a, sub_a, walk_idx)
    return {
        "macro_f1_fixed_8": macro,
        "walking_f1": float(per[walk_idx]),
        "per_class_f1": _per_class_dict(per),
        "pred_mode_class_index": int(pred_mode[0]),
        "pred_mode_count": int(pred_mode[1]),
        "n_eval": len(hold_wins),
        "support_true": dict(Counter(yt_a.tolist())),
        "support_pred": dict(Counter(yp_a.tolist())),
        "confusion_matrix": cm,
        "n_walk_true": int((yt_a == walk_idx).sum()),
        "n_walk_correct": int(((yt_a == walk_idx) & (yp_a == walk_idx)).sum()),
        **sub_metrics,
    }


def format_human_report(summary: dict, gate: dict | None = None) -> str:
    """Human-readable fold report (per-subject macro + pooled + gates)."""
    lines: list[str] = []
    fold = summary.get("fold", "?")
    exp = summary.get("exp_id", "vision3")
    hold = summary.get("hold_subjects", [])
    train = summary.get("train_subjects", [])
    lines.append("=" * 64)
    lines.append(f"FOLD {fold} SUMMARY — {exp}")
    lines.append("=" * 64)
    lines.append(f"Train subjects: {', '.join(str(s) for s in train)}")
    lines.append(f"Hold subjects:  {', '.join(str(s) for s in hold)}")
    ch = summary.get("channels") or [64, 128, 256]
    lines.append(
        f"Stack: vision shared Conv {ch[0]}/{ch[1]}/{ch[2]} · "
        f"{summary.get('pool_name', 'spike_sum_pool_4x4')} "
        f"{summary.get('spatial_pool')} · "
        f"{summary.get('target_hz')} Hz · extract={summary.get('extract', 'abhishek_official')}"
    )
    lines.append("")
    lines.append("OVERALL (pooled hold windows)")
    lines.append(f"  macro-F1:     {summary.get('macro_f1_fixed_8', 0):.3f}")
    lines.append(f"  walking-F1:   {summary.get('walking_f1', 0):.3f}")
    lines.append(
        f"  n_eval:       {summary.get('n_eval', 0)}   "
        f"walk correct: {summary.get('n_walk_correct', 0)}/"
        f"{summary.get('n_walk_true', 0)}"
    )
    lines.append("")
    per_sub = summary.get("per_subject") or {}
    if per_sub:
        lines.append("PER-SUBJECT macro-F1 (hold subjects)")
        for sid, row in sorted(per_sub.items(), key=lambda kv: int(kv[0])):
            lines.append(
                f"  s{sid}:  macro {row['macro_f1']:.3f}   "
                f"walk {row['walking_f1']:.3f}   "
                f"n={row['n_eval']}   "
                f"walk_ok={row['n_walk_correct']}/{row['n_walk_true']}"
            )
        lines.append(
            f"  MEAN over hold subjects:  "
            f"macro {summary.get('macro_f1_mean_over_hold_subjects', 0):.3f}   "
            f"walk {summary.get('walking_f1_mean_over_hold_subjects', 0):.3f}"
        )
        lines.append(
            "  (MEAN = unweighted subject average; OVERALL above is pooled by window count)"
        )
    else:
        lines.append(
            "PER-SUBJECT macro-F1: not in this RESULTS.json "
            "(re-run eval with updated script to fill)"
        )
    lines.append("")
    lines.append("PER-CLASS F1 (pooled hold)")
    pc = summary.get("per_class_f1") or {}
    for name, val in pc.items():
        mark = "  << weak" if float(val) < 0.45 else ""
        lines.append(f"  {name:<22} {float(val):.3f}{mark}")
    lines.append("")
    if gate:
        walk_ok = gate.get("go_walk_ge_0_50")
        macro_ok = gate.get("go_macro_ge_0_55")
        stairs_ok = gate.get("go_stairs_lift")
        go = gate.get("go_fold1_smoke")
        lines.append("GATES (vision3w256 — macro>=0.70 every fold)")
        lines.append(
            f"  walk >= 0.50:   {'YES' if walk_ok else 'NO'}  "
            f"({gate.get('walking_f1', 0):.3f})"
        )
        lines.append(
            f"  macro >= 0.55:  {'YES' if macro_ok else 'NO'}  "
            f"({gate.get('macro_f1', 0):.3f})"
        )
        lines.append(
            f"  stairs lift:    {'YES' if stairs_ok else 'NO'}  "
            f"(asc {gate.get('ascending_stairs_f1', 0):.3f} / "
            f"desc {gate.get('descending_stairs_f1', 0):.3f})"
        )
        lines.append(
            f"  target 0.70:    {'YES' if gate.get('target_macro_0_70') else 'NO'}  "
            f"(required for GO)"
        )
        lines.append(
            f"  all subjects>=0.70: {'YES' if gate.get('all_hold_subjects_macro_ge_0_70') else 'NO'}  "
            f"(stretch)"
        )
        lines.append(f"  VERDICT: {'GO' if go else 'NO-GO'} — {gate.get('promote_next', '')}")
        base = gate.get("baseline_1l_fold1") or {}
        if base:
            lines.append("")
            lines.append("vs 1L-4x4 fold-1 baseline")
            lines.append(
                f"  macro {base.get('macro', 0):.3f} -> {summary.get('macro_f1_fixed_8', 0):.3f}   "
                f"walk {base.get('walk', 0):.3f} -> {summary.get('walking_f1', 0):.3f}   "
                f"asc {base.get('asc', 0):.3f} -> {gate.get('ascending_stairs_f1', 0):.3f}   "
                f"desc {base.get('desc', 0):.3f} -> {gate.get('descending_stairs_f1', 0):.3f}"
            )
    lines.append("=" * 64)
    return "\n".join(lines) + "\n"


def run_fold(fold: int, args: argparse.Namespace) -> dict:
    if fold not in FOLDS:
        raise SystemExit(f"fold must be in {sorted(FOLDS)}")
    if not MANIFEST.is_file():
        raise SystemExit(f"missing Abhishek extract manifest: {MANIFEST}")
    train_ids = FOLDS[fold]["train"]
    hold_ids = FOLDS[fold]["hold"]
    out = EXP_ROOT / f"fold_{fold}"
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.occ_cache)
    man = json.loads(MANIFEST.read_text())
    label_to_index, _ = default_label_map(ABHISHEK_ACTIVITY_IDS)

    fit_wins = [w for w in man["windows"] if int(w["subject_id"]) in train_ids]
    hold_wins = [w for w in man["windows"] if int(w["subject_id"]) in hold_ids]
    fit_wins = sorted(
        fit_wins, key=lambda w: (w["activity_id"], w["subject_id"], w["window_idx"])
    )
    hold_wins = sorted(
        hold_wins, key=lambda w: (w["subject_id"], w["activity_id"], w["window_idx"])
    )
    n_walk_fit = sum(1 for w in fit_wins if int(w["activity_id"]) == WALK_ID)
    n_walk_hold = sum(1 for w in hold_wins if int(w["activity_id"]) == WALK_ID)
    print(
        f"fold={fold} ABHISHEK_EXTRACT stream={ACCEL_STREAM} "
        f"train={train_ids} hold={hold_ids} "
        f"n_fit={len(fit_wins)} n_hold={len(hold_wins)} "
        f"walk_fit={n_walk_fit} walk_hold={n_walk_hold}",
        flush=True,
    )

    print("loading Abhishek windows store…", flush=True)
    store = load_extract_store(ACCEL_STREAM)
    to_cache = fit_wins + hold_wins
    if args.preflight:
        to_cache = fit_wins[:8] + hold_wins[:8]
        fit_wins = fit_wins[:8]
        hold_wins = hold_wins[:8]

    print(f"ensuring occ cache → {cache_dir}", flush=True)
    paths = ensure_occ_cache(
        to_cache,
        store,
        cache_dir,
        workers=max(1, args.workers),
        source_hz=SOURCE_HZ,
        target_hz=TARGET_HZ,
    )

    device = torch.device(args.device)
    torch.manual_seed(1000 + fold)
    model = CrossAxialThreeBranchVision3w256(_cfg()).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    weights = class_weights(fit_wins, label_to_index).to(device)
    fp0 = weight_fingerprint(model)
    fp_cached = fp0

    schedule: list[dict] = []
    for ep in range(1 if args.preflight else max(1, args.epochs)):
        schedule.extend(build_schedule(fit_wins, seed=ep + 10 * fold))
    if args.preflight:
        schedule = schedule[:2]
    elif args.max_steps > 0:
        schedule = schedule[: args.max_steps]

    start_step = 0
    if args.resume_step > 0:
        ckpt_path = out / "checkpoint_last.pt"
        if not ckpt_path.is_file():
            raise SystemExit(f"--resume-step requires {ckpt_path}")
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(blob["model"])
        model.to(device)
        start_step = int(args.resume_step)
        fp_cached = weight_fingerprint(model)
        print(
            f"RESUMING fold {fold} from step {start_step} "
            f"fp={fp_cached} (ckpt_fp={blob.get('fp')})",
            flush=True,
        )


    meta = {
        "exp_id": EXP_ID,
        "fold": fold,
        "train_subjects": list(train_ids),
        "hold_subjects": list(hold_ids),
        "sensor": "hand/acc16",
        "classes": list(ABHISHEK_ACTIVITY_IDS),
        "preprocess": "raw_xyz",
        "extract": "abhishek_official",
        "accel_stream": ACCEL_STREAM,
        "nan_policy": "dropna",
        "source_hz": SOURCE_HZ,
        "target_hz": TARGET_HZ,
        "n_conv_layers": 3,
        "spatial_pool": list(SPATIAL_POOL),
        "n_fit_unique": len(fit_wins),
        "n_hold": len(hold_wins),
        "n_walk_fit": n_walk_fit,
        "n_walk_hold": n_walk_hold,
        "n_schedule_steps": len(schedule),
        "batch_size": int(args.batch_size),
        "walk_oversample": WALK_OVERSAMPLE,
        "fp0": fp0,
        "feature_count": int(model.feature_count()),
        "note": (
            "Vision3w256: shared Conv 1->64->128->256 @ 256x256, "
            "proposal tip: 3 planes x 1ch @256; Conv 1-64-128-256; no trail packing; walk x2 asc x3 desc x3."
        ),
        "channels": [64, 128, 256],
        "image_size": IMAGE_SIZE,
        "in_channels": IN_CHANNELS,
        "packing": PACKING_ID,
        "binary_motion": "tip_only",
        "grad_clip": GRAD_CLIP,
        "asc_oversample": ASC_OVERSAMPLE,
        "desc_oversample": DESC_OVERSAMPLE,
        "pool_name": "spike_sum_pool_4x4",
        "cell3": "OFF",
        "proposal_aligned": True,
    }
    (out / "TRAIN_META.json").write_text(json.dumps(meta, indent=2) + "\n")

    t0 = time.time()
    log_path = out / "train.log"
    fp_every = max(1, int(args.fp_every))
    batch_size = max(1, int(args.batch_size))
    with log_path.open("a") as log:
        log.write(
            f"# fold={fold} abhishek_extract resume={start_step} "
            f"batch_size={batch_size} t0={time.time()}\n"
        )
        # resume_step = windows already completed (same as pre-batch runs).
        step = start_step
        while step < len(schedule):
            chunk = schedule[step : step + batch_size]
            xy, yz, xz = load_batch_planes(
                chunk, paths, device, target_hz=TARGET_HZ
            )
            y = torch.tensor(
                [label_to_index[int(w["activity_id"])] for w in chunk],
                device=device,
            )
            model.train()
            opt.zero_grad(set_to_none=True)
            out_m = model(xy, yz, xz)
            loss = F.cross_entropy(out_m.logits, y, weight=weights)
            loss.backward()
            if GRAD_CLIP > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            prev = step
            step = step + len(chunk)
            crossed_fp = (prev // fp_every) < (step // fp_every)
            crossed_ckpt = (prev // CHECKPOINT_EVERY) < (step // CHECKPOINT_EVERY)
            if crossed_fp or step == len(schedule):
                fp_cached = weight_fingerprint(model)
            classes = ",".join(
                ABHISHEK_ACTIVITY_NAMES[int(w["activity_id"])] for w in chunk
            )
            line = (
                f"fold={fold} step={step}/{len(schedule)} "
                f"bs={len(chunk)} loss={loss.item():.4f} "
                f"classes={classes} fp={fp_cached}"
            )
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()
            if crossed_ckpt or step == len(schedule):
                if not (crossed_fp or step == len(schedule)):
                    fp_cached = weight_fingerprint(model)
                payload = {
                    "model": model.state_dict(),
                    "cfg": _cfg().__dict__,
                    "step": step,
                    "fold": fold,
                    "fp": fp_cached,
                    "batch_size": batch_size,
                    "target_hz": TARGET_HZ,
                    "extract": "abhishek_official",
        "accel_stream": ACCEL_STREAM,
        "nan_policy": "dropna",
                }
                torch.save(payload, out / f"checkpoint_step_{step}.pt")
                torch.save(payload, out / "checkpoint_last.pt")
                # Optional Drive mirror so Colab disconnect does not lose the hour.
                mirror_root = os.environ.get("CROSSAXIAL_DRIVE_MIRROR", "").strip()
                if mirror_root:
                    mdir = Path(mirror_root) / f"fold_{fold}"
                    mdir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(out / "checkpoint_last.pt", mdir / "checkpoint_last.pt")
                    if (out / "train.log").is_file():
                        shutil.copy2(out / "train.log", mdir / "train.log")

    print(f"fold {fold} eval hold {hold_ids}…", flush=True)
    metrics = eval_hold(
        model, hold_wins, paths, label_to_index, device, target_hz=TARGET_HZ
    )
    summary = {
        **meta,
        **metrics,
        "wall_s": time.time() - t0,
        "fp_final": weight_fingerprint(model),
        "preflight": bool(args.preflight),
    }
    (out / "RESULTS.json").write_text(json.dumps(summary, indent=2) + "\n")
    pc = metrics["per_class_f1"]
    walk_ok = metrics["walking_f1"] >= 0.50
    macro_ok = metrics["macro_f1_fixed_8"] >= 0.55
    # Mode B: beat 1L fold-1 stairs (asc 0.286 / desc 0.175) without killing walk
    stairs_ok = (
        float(pc.get("ascending_stairs", 0.0)) >= 0.35
        or float(pc.get("descending_stairs", 0.0)) >= 0.28
    )
    target_070 = metrics["macro_f1_fixed_8"] >= 0.70
    per_sub = metrics.get("macro_f1_per_subject") or {}
    subjects_ge_070 = {
        sid: float(v) >= 0.70 for sid, v in per_sub.items()
    }
    all_subjects_ge_070 = bool(subjects_ge_070) and all(subjects_ge_070.values())
    # Abhishek bar: every-fold macro >= 0.70 (stretch: every hold subject >= 0.70)
    go = walk_ok and target_070
    gate = {
        "fold": fold,
        "walking_f1_gt_0": metrics["walking_f1"] > 0.0,
        "go_fold1_smoke": go,
        "go_walk_ge_0_50": walk_ok,
        "go_macro_ge_0_55": macro_ok,
        "go_stairs_lift": stairs_ok,
        "target_macro_0_70": target_070,
        "all_hold_subjects_macro_ge_0_70": all_subjects_ge_070,
        "hold_subjects_macro_ge_0_70": subjects_ge_070,
        "walking_f1": metrics["walking_f1"],
        "macro_f1": metrics["macro_f1_fixed_8"],
        "ascending_stairs_f1": float(pc.get("ascending_stairs", 0.0)),
        "descending_stairs_f1": float(pc.get("descending_stairs", 0.0)),
        "sitting_f1": float(pc.get("sitting", 0.0)),
        "pred_mode_frac": metrics["pred_mode_count"] / max(1, metrics["n_eval"]),
        "single_class_dump": (metrics["pred_mode_count"] / max(1, metrics["n_eval"]))
        > 0.6,
        "n_walk_hold": metrics["n_walk_true"],
        "n_walk_correct": metrics["n_walk_correct"],
        "macro_f1_mean_over_hold_subjects": metrics.get(
            "macro_f1_mean_over_hold_subjects"
        ),
        "macro_f1_per_subject": metrics.get("macro_f1_per_subject"),
        "baseline_1l_fold1": {
            "macro": 0.512,
            "walk": 0.707,
            "asc": 0.286,
            "desc": 0.175,
        },
        "promote_next": (
            "3-fold abhishek_extract_vision3w256 if macro>=0.70 every fold"
            if go
            else "no-go — keep binary tip; retune epochs/LR/clip or rare-class OS; no float gravbg"
        ),
    }
    (out / "GATES.json").write_text(json.dumps(gate, indent=2) + "\n")
    report = format_human_report(summary, gate)
    (out / "REPORT.txt").write_text(report)
    print(report, flush=True)
    return summary


def _parse_folds(args: argparse.Namespace) -> list[int]:
    if args.all_folds:
        return [0, 1, 2]
    if args.folds:
        out = [int(x.strip()) for x in str(args.folds).split(",") if x.strip() != ""]
        bad = [f for f in out if f not in FOLDS]
        if bad:
            raise SystemExit(f"unknown folds {bad}; expected in {sorted(FOLDS)}")
        return out
    return [int(args.fold)]


def _load_existing_summary(fold: int) -> dict | None:
    path = EXP_ROOT / f"fold_{fold}" / "RESULTS.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def _write_aggregate(summaries: list[dict]) -> dict:
    macros = [s["macro_f1_fixed_8"] for s in summaries]
    walks = [s["walking_f1"] for s in summaries]
    # Flatten any per-subject macros that exist across folds (each subject appears once).
    subject_macros: dict[str, float] = {}
    for s in summaries:
        for sid, m in (s.get("macro_f1_per_subject") or {}).items():
            subject_macros[str(sid)] = float(m)
    agg = {
        "exp_id": EXP_ID,
        "n_folds": len(summaries),
        "macro_f1_mean": float(np.mean(macros)),
        "macro_f1_std": float(np.std(macros)) if len(macros) > 1 else 0.0,
        "macro_f1_min": float(np.min(macros)),
        "walking_f1_mean": float(np.mean(walks)),
        "walking_f1_per_fold": walks,
        "macro_f1_per_fold": macros,
        "macro_f1_per_subject": subject_macros,
        "macro_f1_mean_over_subjects": (
            float(np.mean(list(subject_macros.values()))) if subject_macros else None
        ),
        "folds": [
            {
                "fold": s["fold"],
                "hold_subjects": s.get("hold_subjects"),
                "macro_f1": s["macro_f1_fixed_8"],
                "walking_f1": s["walking_f1"],
                "macro_f1_per_subject": s.get("macro_f1_per_subject"),
                "macro_f1_mean_over_hold_subjects": s.get(
                    "macro_f1_mean_over_hold_subjects"
                ),
                "n_walk_true": s.get("n_walk_true"),
                "n_walk_correct": s.get("n_walk_correct"),
            }
            for s in summaries
        ],
        "note": "Vision3 32/64/128 + pool4x4; promote only after fold-1 GO then 3-fold",
    }
    EXP_ROOT.mkdir(parents=True, exist_ok=True)
    (EXP_ROOT / "AGGREGATE.json").write_text(json.dumps(agg, indent=2) + "\n")
    # Human aggregate card
    lines = [
        "=" * 64,
        "3-FOLD AGGREGATE — snn_hand8_abhishek_extract_vision3w256",
        "=" * 64,
        f"macro mean/min/std:  {agg['macro_f1_mean']:.3f} / {agg['macro_f1_min']:.3f} / {agg['macro_f1_std']:.3f}",
        f"walk mean:           {agg['walking_f1_mean']:.3f}",
        "per-fold macro:      "
        + " · ".join(f"f{s['fold']}={s['macro_f1_fixed_8']:.3f}" for s in summaries),
        "per-fold walk:       "
        + " · ".join(f"f{s['fold']}={s['walking_f1']:.3f}" for s in summaries),
    ]
    if subject_macros:
        lines.append("per-subject macro (hold appearances):")
        for sid in sorted(subject_macros, key=int):
            lines.append(f"  s{sid}: {subject_macros[sid]:.3f}")
        lines.append(
            f"MEAN over subjects: {agg['macro_f1_mean_over_subjects']:.3f}"
        )
    lines.append("=" * 64)
    report = "\n".join(lines) + "\n"
    (EXP_ROOT / "AGGREGATE_REPORT.txt").write_text(report)
    print(report, flush=True)
    return agg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fold", type=int, default=1, help="default fold 1 (vision3 smoke)")
    ap.add_argument(
        "--folds",
        default="",
        help="comma list e.g. 0,2 — run only these folds (after Drive restore of fold 1)",
    )
    ap.add_argument("--all-folds", action="store_true")
    ap.add_argument(
        "--skip-existing",
        action="store_true",
        help="skip a fold if fold_K/RESULTS.json already exists",
    )
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--i-approve-launch", action="store_true")
    ap.add_argument("--epochs", type=int, default=LOCKED_EPOCHS)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--workers", type=int, default=LOCKED_WORKERS)
    ap.add_argument(
        "--batch-size",
        type=int,
        default=LOCKED_BATCH_SIZE,
        help="LOCKED default 12 for matched Fold-1 protocol",
    )
    ap.add_argument("--resume-step", type=int, default=0)
    ap.add_argument("--fp-every", type=int, default=50)
    ap.add_argument("--occ-cache", type=Path, default=OCC_CACHE)
    args = ap.parse_args()
    if not args.preflight and not args.i_approve_launch:
        raise SystemExit("pass --preflight or --i-approve-launch")
    if int(args.batch_size) != LOCKED_BATCH_SIZE:
        raise SystemExit(
            f"proposal tip Fold-1 locks batch_size={LOCKED_BATCH_SIZE}; got {args.batch_size}"
        )
    if (not args.preflight) and int(args.epochs) != LOCKED_EPOCHS:
        raise SystemExit(
            f"proposal tip Fold-1 locks epochs={LOCKED_EPOCHS}; got {args.epochs}"
        )
    # Architecture pin
    _cfg()
    folds = _parse_folds(args)

    EXP_ROOT.mkdir(parents=True, exist_ok=True)
    (EXP_ROOT / "FOLDS.json").write_text(json.dumps(FOLDS, indent=2) + "\n")
    (EXP_ROOT / "WALKING_ROOT_POINTER.txt").write_text(
        "Vision3 on Abhishek official extract (dropna + unfiltered g). See "
        "docs/pamap2/ABHISHEK_NAN_EXTRACTION_RECHECK.md and "
        "outputs/.../eligibility_hand8_abhishek_extract/EXTRACT_REPORT.md. "
        "Nanfill path archived; not the claim data path.\n"
    )

    summaries = []
    for f in folds:
        existing = _load_existing_summary(f) if args.skip_existing else None
        if existing is not None and not args.preflight:
            print(f"SKIP fold {f} — found {EXP_ROOT / f'fold_{f}' / 'RESULTS.json'}", flush=True)
            summaries.append(existing)
            continue
        summaries.append(run_fold(f, args))
    if len(summaries) > 1 or (args.skip_existing and len(folds) >= 1):
        # Also pull any sibling fold RESULTS so AGGREGATE is complete after resume.
        by_fold = {int(s["fold"]): s for s in summaries}
        for f in (0, 1, 2):
            if f not in by_fold:
                extra = _load_existing_summary(f)
                if extra is not None:
                    by_fold[f] = extra
        ordered = [by_fold[f] for f in sorted(by_fold)]
        if len(ordered) >= 2:
            _write_aggregate(ordered)
            # Human card already printed inside _write_aggregate; keep JSON on disk.
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except BaseException:
        import traceback

        traceback.print_exc()
        raise SystemExit(1) from None
