#!/usr/bin/env python3
"""Evaluate a COMPLETE LODO fold final checkpoint on held-out subject windows.

Refuses non-final steps and any use of subject 105 for selection.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch

from crossaxial_snn.colab_drive_mirror import sha256_file
from crossaxial_snn.datasets.pamap2 import load_subject_dat
from crossaxial_snn.firing_diagnostic import weight_fingerprint
from crossaxial_snn.pamap2_multisubject_101_106 import GAIN
from crossaxial_snn.paths import DatasetTrack, ensure_track_subdir
from crossaxial_snn.preprocess_radiallog import (
    PreprocessMode,
    accel_for_mode,
    eligible_for_training,
    filter_recording,
)
from scripts.pamap2_lodo_common import (
    FOLD_TRAIN_UPDATES,
    HOLDOUTS,
    LOSS_NAME,
    VARIANT_A,
    VARIANT_B,
    build_fold,
    experiment_id,
    metrics_fixed12_and_supported,
    _encode,
)
from scripts.run_pamap2_snn_lodo_fold import load_lodo_checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=[VARIANT_A, VARIANT_B])
    parser.add_argument("--holdout", type=int, required=True, choices=list(HOLDOUTS))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--protocol-root", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--i-approve-eval", action="store_true")
    args = parser.parse_args()
    if not args.i_approve_eval:
        raise SystemExit("refusing LODO eval without --i-approve-eval")
    ckpt = args.checkpoint.expanduser().resolve()
    target = FOLD_TRAIN_UPDATES[args.holdout]
    if ckpt.name not in {f"checkpoint_step_{target}.pt", "checkpoint_last.pt"}:
        raise SystemExit(
            f"selection eval accepts only final durable checkpoint_step_{target}.pt "
            "(or checkpoint_last after COMPLETE)"
        )
    model, _opt, meta, _cfg = load_lodo_checkpoint(
        ckpt,
        torch.device(args.device),
        variant=args.variant,
        holdout=args.holdout,
        smoke=False,
    )
    if int(meta.get("n_train_steps_completed", -1)) != target:
        raise SystemExit("checkpoint is not the final fold step")
    if meta.get("checkpoint_selection") != "final_durable_fold_step_only":
        raise SystemExit("checkpoint selection policy mismatch")
    if meta.get("subject_105_used_for_selection") is not False:
        raise SystemExit("subject 105 must not select")
    if meta.get("loss") != LOSS_NAME:
        raise SystemExit("loss mismatch")
    fold = build_fold(args.holdout)
    if meta.get("filtered_train_keys_sha256") != fold["train_keys_sha256"]:
        raise SystemExit("train key hash mismatch at eval")
    device = torch.device(args.device)
    model.eval()
    cache: dict[int, tuple] = {}
    y_true = []
    y_pred = []
    with torch.inference_mode():
        for step in fold["val_steps"]:
            sid = int(step["subject_id"])
            if sid != args.holdout:
                raise SystemExit("val step is not the held-out subject")
            if sid not in cache:
                rec = load_subject_dat(args.protocol_root / f"subject{sid}.dat")
                filt = filter_recording(rec.timestamps_s, rec.acceleration_g)
                cache[sid] = (rec, filt)
            rec, filt = cache[sid]
            s0, s1 = int(step["start_index"]), int(step["end_index"])
            if not eligible_for_training(filt, s0, s1):
                raise SystemExit(f"ineligible val {step['window_key']}")
            accel = accel_for_mode(
                PreprocessMode.RAW_XYZ,
                raw_g=rec.acceleration_g,
                start_index=s0,
                end_index=s1,
            )
            xy, yz, xz = _encode(accel)
            t_xy = torch.from_numpy(xy.astype(np.float32) * GAIN).unsqueeze(0).to(device)
            t_yz = torch.from_numpy(yz.astype(np.float32) * GAIN).unsqueeze(0).to(device)
            t_xz = torch.from_numpy(xz.astype(np.float32) * GAIN).unsqueeze(0).to(device)
            logits = model.forward_train(t_xy, t_yz, t_xz).logits
            y_true.append(int(step["class_index"]))
            y_pred.append(int(logits.argmax(dim=-1).item()))
    metrics = metrics_fixed12_and_supported(np.asarray(y_true), np.asarray(y_pred))
    out = ensure_track_subdir(
        DatasetTrack.PAMAP2,
        "experiments",
        f"{experiment_id(args.variant, args.holdout, smoke=False)}_eval_only",
    )
    payload = {
        "variant": args.variant,
        "holdout_subject": args.holdout,
        "experiment_id": experiment_id(args.variant, args.holdout, smoke=False),
        "checkpoint": str(ckpt),
        "checkpoint_file_sha256": sha256_file(ckpt),
        "weight_fingerprint": weight_fingerprint(model),
        "n_train_steps_completed": target,
        "filtered_val_keys_sha256": fold["val_keys_sha256"],
        "zero_support_val": fold["zero_support_val"],
        "subject_105_used_for_selection": False,
        "metrics": metrics,
    }
    (out / "EVAL_FOLD.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"macro_f1_fixed_12": metrics["macro_f1_fixed_12"], "out": str(out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
