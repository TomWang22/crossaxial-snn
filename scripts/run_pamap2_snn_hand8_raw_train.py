#!/usr/bin/env python3
"""Hand IMU x 8-class x pure x RAW full train (Abhishek realign).

Pre-encodes occupancy once, then trains with walk oversampling.
Hold out subject 105 for fixed-8 macro-F1 (not LOSO / not 5-fold).

Usage:
  python scripts/run_pamap2_snn_hand8_raw_train.py --device mps --preflight
  python scripts/run_pamap2_snn_hand8_raw_train.py --device mps --i-approve-launch
"""

from __future__ import annotations

import argparse
import hashlib
import json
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
from sklearn.metrics import f1_score

from crossaxial_snn.datasets.pamap2 import (
    ABHISHEK_ACTIVITY_IDS,
    ABHISHEK_ACTIVITY_NAMES,
    Pamap2SensorSpec,
    default_label_map,
    load_subject_dat,
)
from crossaxial_snn.encoder import encode_window
from crossaxial_snn.events_to_frames import events_to_occupancy_frames
from crossaxial_snn.firing_diagnostic import weight_fingerprint
from crossaxial_snn.pamap2_multisubject_101_106 import GAIN, LR
from crossaxial_snn.three_branch import CrossAxialThreeBranch, ThreeBranchConfig

REPO = _REPO
MANIFEST = REPO / "outputs/pamap2/verification/eligibility_hand8_pure/eligible_for_training_manifest.json"
PROTOCOL = REPO / "data/raw/pamap2/PAMAP2_Dataset/Protocol"
EXP_ID = "snn_hand8_raw_train"
OUT = REPO / "outputs/pamap2/experiments" / EXP_ID
FIT = (101, 102, 103, 104, 106, 107, 108)
HOLD = 105
SENSOR = Pamap2SensorSpec(location="hand", stream="acc16")
N_CLASSES = 8
WALK_ID = 4
WALK_OVERSAMPLE = 24  # scarce pure-hand walks
CHECKPOINT_EVERY = 50


def _encode(accel: np.ndarray):
    return events_to_occupancy_frames(encode_window(accel), accel.shape[0])


def _cfg() -> ThreeBranchConfig:
    return ThreeBranchConfig(n_classes=N_CLASSES, share_conv=True)


def _window_cache_key(w: dict) -> str:
    return (
        f"s{int(w['subject_id'])}_a{int(w['activity_id'])}_"
        f"{int(w['start_index'])}_{int(w['end_index'])}"
    )


def load_accel_cache(subject_ids: tuple[int, ...]) -> dict[int, np.ndarray]:
    out = {}
    for sid in subject_ids:
        rec = load_subject_dat(PROTOCOL / f"subject{sid}.dat", sensor=SENSOR)
        out[sid] = rec.acceleration_g
    return out


def _encode_one(args: tuple) -> tuple[str, str]:
    """Worker: encode one window to npz; returns (key, path_str)."""
    key, path_str, accel, activity_id = args
    path = Path(path_str)
    if path.is_file():
        return key, path_str
    xy, yz, xz = _encode(accel)
    np.savez_compressed(
        path,
        xy=xy.astype(np.uint8),
        yz=yz.astype(np.uint8),
        xz=xz.astype(np.uint8),
        activity_id=int(activity_id),
    )
    return key, path_str


def ensure_occ_cache(
    windows: list[dict],
    accel_by_subj: dict[int, np.ndarray],
    cache_dir: Path,
    *,
    workers: int = 4,
) -> dict[str, Path]:
    from concurrent.futures import ProcessPoolExecutor, as_completed

    cache_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    paths: dict[str, Path] = {}
    for w in windows:
        key = _window_cache_key(w)
        path = cache_dir / f"{key}.npz"
        paths[key] = path
        if path.is_file():
            continue
        sid = int(w["subject_id"])
        s0, s1 = int(w["start_index"]), int(w["end_index"])
        accel = np.asarray(accel_by_subj[sid][s0:s1], dtype=np.float64).copy()
        jobs.append((key, str(path), accel, int(w["activity_id"])))

    if not jobs:
        print(f"  occ_cache already warm n={len(windows)}", flush=True)
        return paths

    print(f"  occ_cache encoding {len(jobs)} / {len(windows)} with workers={workers}", flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_encode_one, job) for job in jobs]
        for fut in as_completed(futs):
            key, path_str = fut.result()
            paths[key] = Path(path_str)
            done += 1
            if done % 25 == 0 or done == len(jobs):
                print(f"  occ_cache {done}/{len(jobs)}", flush=True)
    return paths


def load_planes(path: Path, device: torch.device) -> tuple[torch.Tensor, ...]:
    z = np.load(path)
    planes = []
    for name in ("xy", "yz", "xz"):
        arr = z[name].astype(np.float32) * GAIN
        planes.append(torch.from_numpy(arr).unsqueeze(0).to(device))
    return tuple(planes)


def build_schedule(fit_wins: list[dict], *, seed: int = 0) -> list[dict]:
    """One epoch with walking oversampled; then shuffle."""
    expanded: list[dict] = []
    for w in fit_wins:
        n = WALK_OVERSAMPLE if int(w["activity_id"]) == WALK_ID else 1
        expanded.extend([w] * n)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(expanded))
    return [expanded[int(i)] for i in order]


def class_weights(fit_wins: list[dict], label_to_index: dict[int, int]) -> torch.Tensor:
    counts = np.zeros(N_CLASSES, dtype=np.float64)
    for w in fit_wins:
        counts[label_to_index[int(w["activity_id"])]] += 1.0
    # Inverse-frequency; floor for empty (should not happen for 8-class keep-list on fit)
    counts = np.maximum(counts, 1.0)
    w = counts.sum() / (N_CLASSES * counts)
    # Extra walk boost under pure-hand scarcity
    w[label_to_index[WALK_ID]] *= 2.0
    return torch.tensor(w, dtype=torch.float32)


def eval_hold(
    model: CrossAxialThreeBranch,
    hold_wins: list[dict],
    paths: dict[str, Path],
    label_to_index: dict[int, int],
    device: torch.device,
) -> dict:
    model.eval()
    yt, yp = [], []
    with torch.no_grad():
        for i, w in enumerate(hold_wins):
            planes = load_planes(paths[_window_cache_key(w)], device)
            out = model(planes[0], planes[1], planes[2])
            pred = int(out.logits.argmax(dim=-1).item())
            yt.append(label_to_index[int(w["activity_id"])])
            yp.append(pred)
            if (i + 1) % 40 == 0 or i + 1 == len(hold_wins):
                print(f"  eval {i+1}/{len(hold_wins)}", flush=True)
    yt_a, yp_a = np.asarray(yt), np.asarray(yp)
    macro = float(
        f1_score(yt_a, yp_a, average="macro", labels=list(range(N_CLASSES)), zero_division=0)
    )
    per = f1_score(yt_a, yp_a, average=None, labels=list(range(N_CLASSES)), zero_division=0)
    pred_mode = Counter(yp_a.tolist()).most_common(1)[0]
    return {
        "macro_f1_fixed_8_s105": macro,
        "walking_f1_s105": float(per[label_to_index[WALK_ID]]),
        "per_class_f1": {
            ABHISHEK_ACTIVITY_NAMES[ABHISHEK_ACTIVITY_IDS[i]]: float(per[i])
            for i in range(N_CLASSES)
        },
        "pred_mode_class_index": int(pred_mode[0]),
        "pred_mode_count": int(pred_mode[1]),
        "n_eval": len(hold_wins),
        "support_true": dict(Counter(yt_a.tolist())),
        "support_pred": dict(Counter(yp_a.tolist())),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--preflight", action="store_true", help="cache a few windows + 2 steps only")
    ap.add_argument("--i-approve-launch", action="store_true")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0, help="optional cap after schedule build")
    ap.add_argument("--workers", type=int, default=4, help="process workers for occupancy cache")
    args = ap.parse_args()

    if not args.preflight and not args.i_approve_launch:
        raise SystemExit("pass --preflight or --i-approve-launch")
    if not MANIFEST.is_file():
        raise SystemExit(f"missing manifest {MANIFEST}")

    OUT.mkdir(parents=True, exist_ok=True)
    cache_dir = OUT / "occ_cache"
    man = json.loads(MANIFEST.read_text())
    label_to_index, _ = default_label_map(ABHISHEK_ACTIVITY_IDS)

    fit_wins = [w for w in man["windows"] if int(w["subject_id"]) in FIT]
    hold_wins = [w for w in man["windows"] if int(w["subject_id"]) == HOLD]
    fit_wins = sorted(fit_wins, key=lambda w: (w["activity_id"], w["subject_id"], w["start_index"]))
    hold_wins = sorted(hold_wins, key=lambda w: (w["activity_id"], w["start_index"]))
    print(
        f"fit={len(fit_wins)} hold={len(hold_wins)} walk_fit="
        f"{sum(1 for w in fit_wins if int(w['activity_id'])==WALK_ID)}",
        flush=True,
    )

    subjects_needed = tuple(sorted({int(w["subject_id"]) for w in fit_wins + hold_wins}))
    print("loading accel…", flush=True)
    accel = load_accel_cache(subjects_needed)

    to_cache = fit_wins + hold_wins
    if args.preflight:
        # tiny slice for wiring
        to_cache = fit_wins[:8] + hold_wins[:8]
        fit_wins = fit_wins[:8]
        hold_wins = hold_wins[:8]

    print(f"encoding occupancy cache n={len(to_cache)} → {cache_dir}", flush=True)
    t_cache0 = time.time()
    paths = ensure_occ_cache(to_cache, accel, cache_dir, workers=max(1, args.workers))
    print(f"cache done in {time.time()-t_cache0:.1f}s", flush=True)

    device = torch.device(args.device)
    torch.manual_seed(0)
    model = CrossAxialThreeBranch(_cfg()).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    weights = class_weights(fit_wins, label_to_index).to(device)
    fp0 = weight_fingerprint(model)

    schedule: list[dict] = []
    for ep in range(1 if args.preflight else max(1, args.epochs)):
        schedule.extend(build_schedule(fit_wins, seed=ep))
    if args.preflight:
        schedule = schedule[:2]
    elif args.max_steps > 0:
        schedule = schedule[: args.max_steps]

    meta = {
        "exp_id": EXP_ID,
        "sensor": "hand/acc16",
        "classes": list(ABHISHEK_ACTIVITY_IDS),
        "preprocess": "raw_xyz",
        "n_fit_unique": len(fit_wins),
        "n_hold": len(hold_wins),
        "n_schedule_steps": len(schedule),
        "walk_oversample": WALK_OVERSAMPLE,
        "class_weights": {
            ABHISHEK_ACTIVITY_NAMES[ABHISHEK_ACTIVITY_IDS[i]]: float(weights[i].item())
            for i in range(N_CLASSES)
        },
        "fp0": fp0,
        "manifest_sha256": man.get("manifest_sha256"),
        "note": "hand8 realign train — held-out 105 report only; not LOSO / not 5-fold",
    }
    (OUT / "TRAIN_META.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ("n_schedule_steps", "n_fit_unique", "walk_oversample")}, indent=2), flush=True)

    t0 = time.time()
    log_path = OUT / "train.log"
    with log_path.open("a") as log:
        for step, w in enumerate(schedule):
            planes = load_planes(paths[_window_cache_key(w)], device)
            y = torch.tensor([label_to_index[int(w["activity_id"])]], device=device)
            model.train()
            opt.zero_grad(set_to_none=True)
            out = model(planes[0], planes[1], planes[2])
            loss = F.cross_entropy(out.logits, y, weight=weights)
            loss.backward()
            opt.step()
            line = (
                f"step={step+1}/{len(schedule)} loss={loss.item():.4f} "
                f"class={ABHISHEK_ACTIVITY_NAMES[int(w['activity_id'])]} "
                f"fp={weight_fingerprint(model)}"
            )
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()
            if (step + 1) % CHECKPOINT_EVERY == 0 or step + 1 == len(schedule):
                ckpt = OUT / f"checkpoint_step_{step+1}.pt"
                torch.save(
                    {
                        "model": model.state_dict(),
                        "cfg": _cfg().__dict__,
                        "step": step + 1,
                        "fp": weight_fingerprint(model),
                    },
                    ckpt,
                )
                torch.save(
                    {
                        "model": model.state_dict(),
                        "cfg": _cfg().__dict__,
                        "step": step + 1,
                        "fp": weight_fingerprint(model),
                    },
                    OUT / "checkpoint_last.pt",
                )

    print("full held-out 105 eval…", flush=True)
    metrics = eval_hold(model, hold_wins, paths, label_to_index, device)
    summary = {
        **meta,
        **metrics,
        "wall_s": time.time() - t0,
        "fp_final": weight_fingerprint(model),
        "preflight": bool(args.preflight),
        "approved_launch": bool(args.i_approve_launch),
    }
    (OUT / "RESULTS.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)

    # Gate note
    gate = {
        "walking_f1_gt_0": metrics["walking_f1_s105"] > 0.0,
        "macro_f1": metrics["macro_f1_fixed_8_s105"],
        "pred_mode_frac": metrics["pred_mode_count"] / max(1, metrics["n_eval"]),
        "single_class_dump": (metrics["pred_mode_count"] / max(1, metrics["n_eval"])) > 0.6,
    }
    (OUT / "GATES.json").write_text(json.dumps(gate, indent=2) + "\n")
    print("GATES", json.dumps(gate), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
