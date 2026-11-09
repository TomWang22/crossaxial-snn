#!/usr/bin/env python3
"""Honest LODO single-fold trainer (V_A or V_B). Does not launch without approval.

Trains from canonical initialization on FIT\\{H} only. Never warm-starts from
E0–E3. Full six-fold campaigns require --i-approve-launch; smoke ≤10 updates.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch
import torch.nn.functional as F

from crossaxial_snn.checkpoint_rng import capture_rng_state, restore_rng_state
from crossaxial_snn.colab_drive_mirror import (
    DriveMirrorError,
    mirror_checkpoint_to_drive,
    restore_checkpoint_from_drive,
    sha256_file,
)
from crossaxial_snn.datasets.pamap2 import load_subject_dat
from crossaxial_snn.firing_diagnostic import (
    shared_backbone_readout_fingerprint,
    weight_fingerprint,
)
from crossaxial_snn.init_reproducibility import MAC_CONTROL_INIT_FINGERPRINT, devices_equivalent
from crossaxial_snn.pamap2_multisubject_101_106 import GAIN, LR
from crossaxial_snn.paths import DatasetTrack, assert_tracks_isolated, track_output_root
from crossaxial_snn.preprocess_radiallog import (
    PreprocessMode,
    accel_for_mode,
    eligible_for_training,
    filter_recording,
)
from crossaxial_snn.three_branch import CrossAxialThreeBranch
from scripts.pamap2_lodo_common import (
    CHECKPOINT_INTERVAL,
    FORBIDDEN,
    FORBIDDEN_DRIVE_ROOTS,
    HARD_BUDGET_S,
    HOLDOUTS,
    LOSS_NAME,
    MAN_SHA,
    N_PARAMS_A,
    N_PARAMS_B,
    SCHED_SHA,
    SMOKE_MAX_UPDATES,
    VARIANT_A,
    VARIANT_B,
    build_fold,
    build_model_from_canonical,
    cfg_for_variant,
    drive_root_name,
    experiment_id,
    out_dir_for,
    status_record,
    weight_role,
    _encode,
)
from scripts.run_pamap2_snn_full_eligible_raw_pass3_unweighted import (
    discover_drive_recovery_step,
)


def _acquire_launch_lock(out_dir: Path) -> object:
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / "LAUNCH.lock"
    fh = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        fh.close()
        raise SystemExit(
            f"another LODO process holds {lock_path}; refusing duplicate launch"
        ) from exc
    fh.seek(0)
    fh.truncate()
    fh.write(f"pid={os.getpid()}\n")
    fh.flush()
    return fh


def _resolve_drive(variant: str, drive_mirror_root: Path | None) -> Path | None:
    if drive_mirror_root is None:
        return None
    root = Path(drive_mirror_root).expanduser().resolve()
    expected = drive_root_name(variant)
    if root.name != expected:
        raise SystemExit(f"Drive mirror root must be named {expected}")
    if root.name in FORBIDDEN_DRIVE_ROOTS:
        raise SystemExit("refusing E0–E3 Drive mirror root")
    return root


def _save(path: Path, *, model, opt, meta, cfg, role: str) -> None:
    assert_tracks_isolated(path, DatasetTrack.PAMAP2)
    payload = {
        "state_dict": model.state_dict(),
        "optimizer_state_dict": opt.state_dict(),
        "metadata": meta,
        "config": asdict(cfg),
        "rng_state": capture_rng_state(),
        "weight_role": role,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_lodo_checkpoint(
    path: Path,
    device: torch.device,
    *,
    variant: str,
    holdout: int,
    smoke: bool,
):
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    meta = dict(loaded.get("metadata") or {})
    expected_exp = experiment_id(variant, holdout, smoke=smoke)
    expected_role = weight_role(variant, holdout, smoke=smoke)
    if loaded.get("weight_role") != expected_role:
        raise SystemExit(f"weight_role mismatch: {loaded.get('weight_role')}")
    if meta.get("experiment_id") != expected_exp or bool(meta.get("smoke")) != smoke:
        raise SystemExit("checkpoint experiment identity mismatch")
    if meta.get("variant") != variant or int(meta.get("holdout_subject", -1)) != holdout:
        raise SystemExit("checkpoint variant/holdout mismatch")
    if meta.get("loss") != LOSS_NAME or meta.get("class_weights"):
        raise SystemExit("LODO checkpoints must use unweighted CE without class weights")
    if meta.get("subject_105_used_for_selection") is not False:
        raise SystemExit("subject 105 selection flag is not false")
    if meta.get("schedule_sha256") != SCHED_SHA or meta.get("manifest_sha256") != MAN_SHA:
        raise SystemExit("schedule/manifest SHA mismatch on resume")
    cfg_data = dict(loaded.get("config") or {})
    cfg_data.setdefault("readout_layernorm", variant == VARIANT_B)
    cfg = cfg_for_variant(variant)
    # Prefer locked variant config over stale fields.
    if bool(cfg_data.get("readout_layernorm")) != (variant == VARIANT_B):
        raise SystemExit("checkpoint config readout_layernorm does not match variant")
    with torch.device("cpu"):
        model = CrossAxialThreeBranch(cfg)
    model.load_state_dict(loaded["state_dict"])
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    opt.load_state_dict(loaded["optimizer_state_dict"])
    for state in opt.state.values():
        for key, val in list(state.items()):
            if isinstance(val, torch.Tensor):
                state[key] = val.to(device)
    restore_rng_state(loaded.get("rng_state"))
    if weight_fingerprint(model) != meta.get("weight_fingerprint"):
        raise SystemExit("resumed weights do not match stored fingerprint")
    return model, opt, meta, cfg


def run(
    *,
    variant: str,
    holdout: int,
    device: torch.device,
    protocol_root: Path,
    out_dir: Path,
    smoke_updates: int,
    drive_mirror_root: Path | None,
    approve_launch: bool,
    canonical_init: Path | None,
) -> dict:
    if variant not in {VARIANT_A, VARIANT_B}:
        raise SystemExit("variant must be V_A or V_B")
    if holdout not in HOLDOUTS:
        raise SystemExit(f"holdout must be one of {HOLDOUTS}")
    smoke = smoke_updates > 0
    if smoke and smoke_updates > SMOKE_MAX_UPDATES:
        raise SystemExit("smoke updates must be ≤ 10")
    if not smoke and not approve_launch:
        raise SystemExit("refusing LODO fold launch without --i-approve-launch")

    expected_out = out_dir_for(variant, holdout, smoke=smoke)
    out_dir = Path(out_dir).expanduser().resolve()
    if out_dir != expected_out.resolve():
        raise SystemExit(f"out-root must be {expected_out}")
    if smoke and "smoke_throwaway" not in out_dir.name:
        raise SystemExit("smoke out-root must contain smoke_throwaway")
    if (not smoke) and "smoke_throwaway" in out_dir.name:
        raise SystemExit("real fold out-root cannot be a smoke directory")
    pamap2 = track_output_root(DatasetTrack.PAMAP2).resolve()
    try:
        out_dir.relative_to(pamap2)
    except ValueError as exc:
        raise SystemExit(f"out dir must stay under {pamap2}") from exc
    assert_tracks_isolated(out_dir, DatasetTrack.PAMAP2)
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_fh = _acquire_launch_lock(out_dir)

    drive = _resolve_drive(variant, drive_mirror_root)
    fold = build_fold(holdout)
    train_steps = fold["train_steps"]
    target = smoke_updates if smoke else fold["n_train"]
    exp_id = experiment_id(variant, holdout, smoke=smoke)
    role = weight_role(variant, holdout, smoke=smoke)

    # Persist fold audit before any update.
    audit_path = out_dir / "FOLD_KEY_AUDIT.json"
    audit_path.write_text(
        json.dumps(
            {
                "holdout": holdout,
                "variant": variant,
                "n_train": fold["n_train"],
                "n_val": fold["n_val"],
                "train_keys_sha256": fold["train_keys_sha256"],
                "val_keys_sha256": fold["val_keys_sha256"],
                "schedule_sha256": SCHED_SHA,
                "manifest_sha256": MAN_SHA,
                "zero_support_train": fold["zero_support_train"],
                "zero_support_val": fold["zero_support_val"],
            },
            indent=2,
        )
        + "\n"
    )

    ckpt = out_dir / "checkpoint_last.pt"
    recovery_step = None if drive is None else discover_drive_recovery_step(drive, exp_id)
    if drive is not None:
        try:
            restore_checkpoint_from_drive(
                local_checkpoint=ckpt,
                drive_mirror_root=drive,
                experiment_id=exp_id,
                expected_arm="raw",
                expected_weight_role=role,
            )
        except DriveMirrorError as exc:
            if recovery_step is not None and recovery_step > 0:
                raise SystemExit(
                    f"LODO recovery at step {recovery_step} exists but cannot be restored "
                    f"({exc}); refusing silent restart from step 0"
                ) from exc
            raise SystemExit(f"Drive restore failed: {exc}") from exc
        if not ckpt.is_file() and recovery_step is not None and recovery_step > 0:
            raise SystemExit(
                f"LODO recovery at step {recovery_step} exists on Drive but was not "
                "restored locally; refusing silent restart from step 0"
            )

    if ckpt.is_file():
        model, opt, meta, cfg = load_lodo_checkpoint(
            ckpt, device, variant=variant, holdout=holdout, smoke=smoke
        )
        start = int(meta["n_train_steps_completed"])
    else:
        model, prov = build_model_from_canonical(
            variant, device, canonical_path=canonical_init
        )
        cfg = cfg_for_variant(variant)
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        start = 0
        meta = {
            "experiment_id": exp_id,
            "smoke": smoke,
            "variant": variant,
            "holdout_subject": holdout,
            "n_train_steps_completed": 0,
            "schedule_index_next": 0,
            "schedule_sha256": SCHED_SHA,
            "manifest_sha256": MAN_SHA,
            "filtered_train_keys_sha256": fold["train_keys_sha256"],
            "filtered_val_keys_sha256": fold["val_keys_sha256"],
            "n_total_scheduled_train": fold["n_train"],
            "init_fingerprint_shared": prov["init_fingerprint_shared"],
            "weight_fingerprint": prov["weight_fingerprint"],
            "n_trainable_parameters": prov["n_trainable_parameters"],
            "loss": LOSS_NAME,
            "arm": "raw",
            "preprocess": "raw_xyz",
            "gain": GAIN,
            "lr": LR,
            "batch_size": 1,
            "pass_count": 1,
            "checkpoint_selection": "final_durable_fold_step_only",
            "subject_105_used_for_selection": False,
            "subject_105_excluded_from_training_and_selection": True,
        }

    if int(meta.get("schedule_index_next", -1)) != start:
        raise SystemExit("refusing to skip or replay schedule keys")
    if meta.get("filtered_train_keys_sha256") != fold["train_keys_sha256"]:
        raise SystemExit("filtered train key hash drifted")
    if start > target:
        raise SystemExit("checkpoint is already past the requested cap")

    expected_params = N_PARAMS_B if variant == VARIANT_B else N_PARAMS_A
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if n_params != expected_params:
        raise SystemExit(f"n_params {n_params} != {expected_params}")
    if start == 0 and shared_backbone_readout_fingerprint(model) != MAC_CONTROL_INIT_FINGERPRINT:
        raise SystemExit("fresh LODO model must retain canonical shared fingerprint")

    allowed_train_subjects = frozenset(HOLDOUTS) - {holdout}
    t0 = time.perf_counter()
    cache: dict[int, tuple] = {}
    model.train()
    stop = "completed_smoke" if smoke else "completed_schedule"
    i = start
    while i < target:
        if time.perf_counter() - t0 >= HARD_BUDGET_S:
            stop = "hard_budget_4h"
            break
        step = train_steps[i]
        sid = int(step["subject_id"])
        if sid == holdout or sid in FORBIDDEN or sid == 105:
            raise SystemExit(f"held-out or forbidden subject {sid} entered training")
        if sid not in allowed_train_subjects:
            raise SystemExit(f"illegal train subject {sid}")
        if sid not in cache:
            rec = load_subject_dat(protocol_root / f"subject{sid}.dat")
            filt = filter_recording(rec.timestamps_s, rec.acceleration_g)
            cache[sid] = (rec, filt)
        rec, filt = cache[sid]
        s0, s1 = int(step["start_index"]), int(step["end_index"])
        if not eligible_for_training(filt, s0, s1):
            raise SystemExit(f"ineligible {step['window_key']}")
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
        target_t = torch.tensor([int(step["class_index"])], dtype=torch.long, device=device)
        opt.zero_grad(set_to_none=True)
        out = model.forward_train(t_xy, t_yz, t_xz)
        loss = F.cross_entropy(out.logits, target_t)
        if not torch.isfinite(loss):
            raise SystemExit("non-finite loss")
        loss.backward()
        opt.step()
        i += 1
        meta["n_train_steps_completed"] = i
        meta["schedule_index_next"] = i
        meta["last_window_key"] = step["window_key"]
        meta["last_subject_id"] = sid
        meta["weight_fingerprint"] = weight_fingerprint(model)
        meta["experiment_id"] = exp_id
        meta["smoke"] = smoke
        if i == target or (i % CHECKPOINT_INTERVAL == 0):
            _save(ckpt, model=model, opt=opt, meta=meta, cfg=cfg, role=role)
            if not smoke:
                numbered = out_dir / f"checkpoint_step_{i}.pt"
                _save(numbered, model=model, opt=opt, meta=meta, cfg=cfg, role=role)
            # Durable mid-run progress (fail-closed recovery relies on checkpoint + this).
            mid_status = {
                "status": "RUNNING",
                "variant": variant,
                "holdout_subject": holdout,
                "experiment_id": exp_id,
                "smoke": smoke,
                "n_train_steps_completed": i,
                "target_updates": target,
                "schedule_sha256": SCHED_SHA,
                "manifest_sha256": MAN_SHA,
                "weight_fingerprint": meta.get("weight_fingerprint"),
                "wall_s": time.perf_counter() - t0,
            }
            (out_dir / "TRAIN_STATUS.json").write_text(
                json.dumps(mid_status, indent=2) + "\n"
            )
            print(
                f"PROGRESS step={i}/{target} durable_ckpt=1 wall_s={mid_status['wall_s']:.1f}",
                flush=True,
            )
            if drive is not None:
                mirror_checkpoint_to_drive(
                    local_checkpoint=ckpt,
                    drive_mirror_root=drive,
                    experiment_id=exp_id,
                    metadata=meta,
                    extra_files=[audit_path, out_dir / "TRAIN_STATUS.json"],
                )

    durable = int(meta["n_train_steps_completed"])
    if durable > start and not ckpt.is_file():
        _save(ckpt, model=model, opt=opt, meta=meta, cfg=cfg, role=role)
    status = status_record(
        smoke=smoke, applied=i, durable=durable, stop=stop, target_updates=target
    )
    status.update(
        {
            "variant": variant,
            "holdout_subject": holdout,
            "experiment_id": exp_id,
            "filtered_train_keys_sha256": fold["train_keys_sha256"],
            "schedule_sha256": SCHED_SHA,
            "manifest_sha256": MAN_SHA,
            "weight_fingerprint": weight_fingerprint(model),
            "n_trainable_parameters": n_params,
            "wall_s": time.perf_counter() - t0,
            "cuda_available": bool(torch.cuda.is_available()),
        }
    )
    status_path = out_dir / "TRAIN_STATUS.json"
    status_path.write_text(json.dumps(status, indent=2) + "\n")
    if drive is not None and ckpt.is_file():
        mirror_checkpoint_to_drive(
            local_checkpoint=ckpt,
            drive_mirror_root=drive,
            experiment_id=exp_id,
            metadata=meta,
            extra_files=[status_path, audit_path],
        )
    lock_fh.close()
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=[VARIANT_A, VARIANT_B])
    parser.add_argument("--holdout", type=int, required=True, choices=list(HOLDOUTS))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--protocol-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, default=None)
    parser.add_argument("--drive-mirror-root", type=Path, default=None)
    parser.add_argument("--smoke-updates", type=int, default=0)
    parser.add_argument("--canonical-init", type=Path, default=None)
    parser.add_argument("--i-approve-launch", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if args.audit_only:
        fold = build_fold(args.holdout)
        print(json.dumps({k: fold[k] for k in fold if k not in {"train_steps", "val_steps"}}, indent=2))
        return 0
    out = args.out_root
    if out is None:
        out = out_dir_for(args.variant, args.holdout, smoke=args.smoke_updates > 0)
    status = run(
        variant=args.variant,
        holdout=args.holdout,
        device=torch.device(args.device),
        protocol_root=args.protocol_root,
        out_dir=out,
        smoke_updates=args.smoke_updates,
        drive_mirror_root=args.drive_mirror_root,
        approve_launch=args.i_approve_launch,
        canonical_init=args.canonical_init,
    )
    print(json.dumps(status, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
