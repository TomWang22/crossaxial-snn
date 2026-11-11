#!/usr/bin/env python3
"""Hand IMU × 8-class × pure × RAW smoke train (Abhishek realign).

Thin shared-Conv kink-check — NOT LOSO / NOT 5-fold.

Usage:
  python scripts/run_pamap2_snn_hand8_raw_smoke.py --device mps --smoke-updates 5
  python scripts/run_pamap2_snn_hand8_raw_smoke.py --device mps --i-approve-launch --updates 200
"""

from __future__ import annotations

import argparse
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
EXP_ID = "snn_hand8_raw_smoke_kinkcheck"
OUT = REPO / "outputs/pamap2/experiments" / EXP_ID
FIT = (101, 102, 103, 104, 106, 107, 108)
HOLD = 105
SENSOR = Pamap2SensorSpec(location="hand", stream="acc16")
N_CLASSES = 8


def _encode(accel: np.ndarray):
    return events_to_occupancy_frames(encode_window(accel), accel.shape[0])


def _cfg() -> ThreeBranchConfig:
    return ThreeBranchConfig(n_classes=N_CLASSES, share_conv=True)


def load_accel_cache(subject_ids: tuple[int, ...]) -> dict[int, np.ndarray]:
    out = {}
    for sid in subject_ids:
        rec = load_subject_dat(PROTOCOL / f"subject{sid}.dat", sensor=SENSOR)
        out[sid] = rec.acceleration_g
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--smoke-updates", type=int, default=5)
    ap.add_argument("--updates", type=int, default=200)
    ap.add_argument("--eval-max", type=int, default=48, help="cap held-out windows for smoke eval")
    ap.add_argument("--i-approve-launch", action="store_true")
    args = ap.parse_args()

    if not MANIFEST.is_file():
        raise SystemExit(f"missing manifest {MANIFEST}; run build_pamap2_eligibility_manifest_hand8_pure.py")

    n_updates = args.updates if args.i_approve_launch else min(args.smoke_updates, 10)
    OUT.mkdir(parents=True, exist_ok=True)
    man = json.loads(MANIFEST.read_text())
    label_to_index, _ = default_label_map(ABHISHEK_ACTIVITY_IDS)

    fit_wins = [w for w in man["windows"] if int(w["subject_id"]) in FIT]
    hold_wins = [w for w in man["windows"] if int(w["subject_id"]) == HOLD]
    if not fit_wins or not hold_wins:
        raise SystemExit(f"empty fit/hold: fit={len(fit_wins)} hold={len(hold_wins)}")

    # Deterministic cycle through fit windows
    fit_wins = sorted(fit_wins, key=lambda w: (w["activity_id"], w["subject_id"], w["start_index"]))
    subjects_needed = tuple(sorted({int(w["subject_id"]) for w in fit_wins + hold_wins}))
    cache = load_accel_cache(subjects_needed)

    device = torch.device(args.device)
    torch.manual_seed(0)
    model = CrossAxialThreeBranch(_cfg()).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    fp0 = weight_fingerprint(model)

    t0 = time.time()
    losses = []
    for step in range(n_updates):
        w = fit_wins[step % len(fit_wins)]
        sid = int(w["subject_id"])
        s0, s1 = int(w["start_index"]), int(w["end_index"])
        accel = cache[sid][s0:s1]
        xy, yz, xz = _encode(accel)
        planes = [
            torch.from_numpy(a.astype(np.float32) * GAIN).unsqueeze(0).to(device)
            for a in (xy, yz, xz)
        ]
        y = torch.tensor([label_to_index[int(w["activity_id"])]], device=device)
        model.train()
        opt.zero_grad(set_to_none=True)
        out = model(planes[0], planes[1], planes[2])
        loss = F.cross_entropy(out.logits, y)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        if step % 20 == 0 or step + 1 == n_updates:
            print(
                f"step={step+1}/{n_updates} loss={loss.item():.4f} "
                f"class={ABHISHEK_ACTIVITY_NAMES[int(w['activity_id'])]} "
                f"fp={weight_fingerprint(model)}",
                flush=True,
            )

    # Held-out 105 eval (capped for smoke wall-time; full eval is a later job)
    hold_eval = sorted(hold_wins, key=lambda w: (w["activity_id"], w["start_index"]))
    if not args.i_approve_launch and len(hold_eval) > args.eval_max:
        # Round-robin by class so all 8 appear when possible.
        by_c: dict[int, list] = {}
        for w in hold_eval:
            by_c.setdefault(int(w["activity_id"]), []).append(w)
        hold_eval = []
        while len(hold_eval) < args.eval_max and any(by_c.values()):
            for aid in ABHISHEK_ACTIVITY_IDS:
                bucket = by_c.get(aid) or []
                if bucket:
                    hold_eval.append(bucket.pop(0))
                if len(hold_eval) >= args.eval_max:
                    break
    print(f"eval s105 n={len(hold_eval)}/{len(hold_wins)}", flush=True)
    model.eval()
    yt, yp = [], []
    with torch.no_grad():
        for i, w in enumerate(hold_eval):
            sid = int(w["subject_id"])
            s0, s1 = int(w["start_index"]), int(w["end_index"])
            accel = cache[sid][s0:s1]
            xy, yz, xz = _encode(accel)
            planes = [
                torch.from_numpy(a.astype(np.float32) * GAIN).unsqueeze(0).to(device)
                for a in (xy, yz, xz)
            ]
            out = model(planes[0], planes[1], planes[2])
            pred = int(out.logits.argmax(dim=-1).item())
            yt.append(label_to_index[int(w["activity_id"])])
            yp.append(pred)
            if (i + 1) % 8 == 0:
                print(f"  eval {i+1}/{len(hold_eval)}", flush=True)

    yt_a, yp_a = np.asarray(yt), np.asarray(yp)
    macro = float(f1_score(yt_a, yp_a, average="macro", labels=list(range(N_CLASSES)), zero_division=0))
    per = f1_score(yt_a, yp_a, average=None, labels=list(range(N_CLASSES)), zero_division=0)
    walk_idx = label_to_index[4]
    walk_f1 = float(per[walk_idx])
    pred_mode = Counter(yp_a).most_common(1)[0]

    ckpt = OUT / "checkpoint_last.pt"
    torch.save({"model": model.state_dict(), "cfg": _cfg().__dict__, "fp0": fp0}, ckpt)
    summary = {
        "exp_id": EXP_ID,
        "sensor": "hand/acc16",
        "classes": list(ABHISHEK_ACTIVITY_IDS),
        "preprocess": "raw_xyz",
        "n_updates": n_updates,
        "approved_launch": bool(args.i_approve_launch),
        "macro_f1_fixed_8_s105": macro,
        "walking_f1_s105": walk_f1,
        "pred_mode_class_index": int(pred_mode[0]),
        "pred_mode_count": int(pred_mode[1]),
        "n_hold": len(hold_wins),
        "per_class_f1": {
            ABHISHEK_ACTIVITY_NAMES[ABHISHEK_ACTIVITY_IDS[i]]: float(per[i]) for i in range(N_CLASSES)
        },
        "wall_s": time.time() - t0,
        "fp_final": weight_fingerprint(model),
        "note": "kink-check smoke only — not LOSO / not 5-fold",
    }
    (OUT / "SMOKE_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
