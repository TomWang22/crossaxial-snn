#!/usr/bin/env python3
"""Collapse-RCA controlled fix: reweight walk vs Nordic (radial-log V_A from E1).

ONE lever (C3): standing 8→2, walking 4→8, Nordic×0.5, running×4, vacuum×2.
Does NOT overwrite RAW or prior radial-log standing-loco trees.

Usage:
  python scripts/run_pamap2_snn_diag_va_reweight_walk_vs_nordic.py \\
    --protocol-root data/raw/pamap2/PAMAP2_Dataset/Protocol --device mps --smoke-updates 5

  python scripts/run_pamap2_snn_diag_va_reweight_walk_vs_nordic.py \\
    --protocol-root data/raw/pamap2/PAMAP2_Dataset/Protocol --device mps --i-approve-launch
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch
import torch.nn.functional as F

from crossaxial_snn.colab_drive_mirror import (
    mirror_checkpoint_to_drive,
    restore_checkpoint_from_drive,
    sha256_file,
)
from crossaxial_snn.datasets.pamap2 import PROTOCOL_ACTIVITY_IDS, PROTOCOL_ACTIVITY_NAMES
from crossaxial_snn.firing_diagnostic import weight_fingerprint
from crossaxial_snn.pamap2_multisubject_101_106 import GAIN, LR
from crossaxial_snn.paths import DatasetTrack, assert_tracks_isolated
from crossaxial_snn.preprocess_radiallog import (
    PreprocessMode,
    accel_for_mode,
    eligible_for_training,
    filter_recording,
)
from crossaxial_snn.datasets.pamap2 import load_subject_dat
from scripts.run_pamap2_snn_full_eligible_raw import (
    FIT,
    FORBIDDEN,
    MAN_SHA,
    N_STEPS,
    SCHED_SHA,
    _encode,
    load_schedule,
)
from dataclasses import asdict

from crossaxial_snn.checkpoint_rng import capture_rng_state, restore_rng_state
from crossaxial_snn.init_reproducibility import devices_equivalent
from crossaxial_snn.three_branch import CrossAxialThreeBranch
from scripts.run_pamap2_snn_full_eligible_raw import _cfg
from scripts.run_pamap2_snn_full_eligible_raw_pass2 import PASS2_EXP_ID, PASS2_ROLE
from scripts.run_pamap2_snn_full_eligible_raw_pass3_invfreq import (
    ADDITIONAL_STEPS,
    CUMULATIVE_START,
    SOURCE_FILE_SHA,
    SOURCE_FP,
    SOURCE_INIT_FP,
    _weighted_ce,
)

REPO = _REPO
EXP_ID = "snn_diag_va_radiallog_reweight_walk_vs_nordic"
SMOKE_ID = "snn_diag_va_radiallog_reweight_walk_vs_nordic_smoke_throwaway"
ROLE = "diag_va_radiallog_reweight_walk_vs_nordic"
SMOKE_ROLE = "diag_va_radiallog_reweight_walk_vs_nordic_smoke_throwaway"
OUT = REPO / "outputs/pamap2/experiments" / EXP_ID
SMOKE_OUT = REPO / "outputs/pamap2/experiments" / SMOKE_ID
SOURCE_DEFAULT = REPO / "outputs/pamap2/diagnostics_inputs/e1_step3388_frozen/checkpoint_step_3388.pt"
HARD_BUDGET_S = 20.0 * 3600.0  # full 1694 additional steps on MPS (~15 h @ ~33 s/step)
CHECKPOINT_INTERVAL = 50
SMOKE_MAX = 10
E1_DEV105 = 0.5840890568381537
PREPROCESS = PreprocessMode.RADIALLOG_WITH_GRAVITY
ARM_NAME = "radiallog_reweight_walk_vs_nordic"

# Fit-only counts (same frozen schedule as pass3)
CLASS_COUNTS = (264, 246, 182, 60, 15, 164, 89, 135, 116, 186, 221, 16)
BASE_INVFREQ = tuple(ADDITIONAL_STEPS / (12 * n) for n in CLASS_COUNTS)
# Collapse RCA fix (exactly one lever): walk↑ Nordic↓ standing↓
# class_index: standing=2, walking=3, running=4, Nordic=6, vacuum=9
BOOSTS = [1.0] * 12
BOOSTS[2] = 2.0  # standing (was 8)
BOOSTS[3] = 8.0  # walking (was 4)
BOOSTS[4] = 4.0  # running
BOOSTS[6] = 0.5  # Nordic_walking (was 1) — stop gait dump
BOOSTS[9] = 2.0  # vacuum_cleaning
CLASS_WEIGHTS = tuple(b * w for b, w in zip(BOOSTS, BASE_INVFREQ))
if any(abs(w - 1.0) < 1e-15 for w in CLASS_WEIGHTS) and all(
    abs(w - 1.0) < 1e-15 for w in CLASS_WEIGHTS
):
    raise SystemExit("refusing unweighted CLASS_WEIGHTS — this arm is never unweighted")
if min(CLASS_WEIGHTS) <= 0:
    raise SystemExit("class weights must be positive")


def _move_optimizer_to_device(opt: torch.optim.Optimizer, device: torch.device) -> None:
    for state in opt.state.values():
        for key, value in list(state.items()):
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


def _config_ok(saved: dict) -> bool:
    expected = asdict(_cfg())
    for key, value in expected.items():
        got = saved.get(key)
        if key == "readout_layernorm" and got is None and value is False:
            continue  # E1 predates explicit False field
        if isinstance(value, tuple):
            got = tuple(got) if got is not None else None
        if got != value:
            return False
    return True


def load_e1_source(path: Path, device: torch.device):
    source = path.expanduser().resolve()
    if source.name != "checkpoint_step_3388.pt":
        raise SystemExit("tuning accepts only checkpoint_step_3388.pt")
    digest = sha256_file(source)
    if digest != SOURCE_FILE_SHA:
        raise SystemExit(f"source SHA256 mismatch: {digest}")
    loaded = torch.load(source, map_location="cpu", weights_only=False)
    meta = loaded.get("metadata") or {}
    if loaded.get("weight_role") != PASS2_ROLE:
        raise SystemExit("source weight_role is not frozen pass-2")
    if meta.get("experiment_id") != PASS2_EXP_ID or bool(meta.get("smoke")):
        raise SystemExit("source is not completed pass 2")
    if int(meta.get("cumulative_optimizer_step", -1)) != CUMULATIVE_START:
        raise SystemExit("source is not step 3388")
    if meta.get("schedule_sha256") != SCHED_SHA or meta.get("manifest_sha256") != MAN_SHA:
        raise SystemExit("schedule/manifest SHA mismatch")
    if not _config_ok(loaded.get("config") or {}):
        raise SystemExit("checkpoint config does not match frozen RAW model")
    cfg = _cfg()
    with torch.device("cpu"):
        model = CrossAxialThreeBranch(cfg)
    model.load_state_dict(loaded["state_dict"])
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    opt.load_state_dict(loaded["optimizer_state_dict"])
    _move_optimizer_to_device(opt, device)
    restore_rng_state(loaded["rng_state"])
    fp = weight_fingerprint(model)
    if fp != SOURCE_FP:
        raise SystemExit(f"source fingerprint {fp} != {SOURCE_FP}")
    fresh = {
        "n_train_steps_completed": CUMULATIVE_START,
        "cumulative_optimizer_step": CUMULATIVE_START,
        "additional_pass_step": 0,
        "schedule_index_next": 0,
        "init_fingerprint": SOURCE_INIT_FP,
        "source_checkpoint_sha256": SOURCE_FILE_SHA,
        "source_weight_fingerprint": SOURCE_FP,
        "schedule_sha256": SCHED_SHA,
        "manifest_sha256": MAN_SHA,
        "arm": ARM_NAME,
        "preprocess": PREPROCESS.value,
        "subject_105_excluded_from_training_and_selection": True,
        "note_preprocess": (
            "radiallog_with_gravity via local SciPy sosfiltfilt stand-in; "
            "not bitwise Downloads/signal_processing_utils; pure-label schedule retained"
        ),
    }
    return model, opt, fresh, cfg, source


def _save(path: Path, *, model, opt, meta, cfg, weight_role: str, source: Path) -> None:
    _refuse(path, source=source)
    assert_tracks_isolated(path, DatasetTrack.PAMAP2)
    payload = {
        "state_dict": model.state_dict(),
        "optimizer_state_dict": opt.state_dict(),
        "metadata": meta,
        "config": asdict(cfg),
        "rng_state": capture_rng_state(),
        "weight_role": weight_role,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    if sha256_file(source) != SOURCE_FILE_SHA:
        raise SystemExit("source checkpoint bytes changed during save")


def _refuse(path: Path, *, source: Path) -> None:
    r = path.resolve()
    banned = (
        "snn_multisubject_full_eligible_raw_e0_e3_closeout",
        "snn_lodo_",
        "full_eligible_raw_pass",
    )
    if "snn_tuning_standing_loco_from_e1" in str(r) and "radiallog" not in str(r):
        raise SystemExit(f"refusing to write RAW standing-loco tree {r}")
    if "snn_tuning_standing_loco_radiallog_from_e1" in str(r):
        raise SystemExit(f"refusing to overwrite prior radial-log tree {r}")
    if any(b in str(r) for b in banned) and EXP_ID not in str(r) and SMOKE_ID not in str(r):
        raise SystemExit(f"refusing to write protected tree {r}")
    if r == source.resolve() or r == source.resolve().parent:
        raise SystemExit("refusing to overwrite E1 source")


def run(
    *,
    device: torch.device,
    protocol_root: Path,
    source: Path,
    smoke_updates: int,
    approve: bool,
    drive_mirror_root: Path | None = None,
) -> dict:
    smoke = smoke_updates > 0
    if smoke and smoke_updates > SMOKE_MAX:
        raise SystemExit("smoke updates must be ≤ 10")
    if not smoke and not approve:
        raise SystemExit("refusing full launch without --i-approve-launch")
    out_dir = SMOKE_OUT if smoke else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    _refuse(out_dir, source=source)
    assert_tracks_isolated(out_dir, DatasetTrack.PAMAP2)

    if sha256_file(source) != SOURCE_FILE_SHA:
        raise SystemExit("E1 source SHA mismatch")
    model, opt, meta, cfg, source = load_e1_source(source, device)
    # retarget meta for tuning arm (pass_index kept informative)
    meta["experiment_id"] = SMOKE_ID if smoke else EXP_ID
    meta["smoke"] = smoke
    meta["pass_index"] = "tuning_from_e1"
    meta["loss"] = "collapse_rca_reweight_walk_vs_nordic_invfreq_ce"
    meta["class_weights"] = list(CLASS_WEIGHTS)
    meta["boosts"] = {
        PROTOCOL_ACTIVITY_NAMES[PROTOCOL_ACTIVITY_IDS[i]]: BOOSTS[i]
        for i in range(12)
        if BOOSTS[i] != 1.0
    }
    meta["baseline_e1_dev105_macro_f1"] = E1_DEV105
    meta["objective"] = "macro_f1_fixed_12_dev105 > 0.70"
    meta["schedule_index_next"] = 0
    meta["additional_pass_step"] = 0
    meta["cumulative_optimizer_step"] = CUMULATIVE_START

    pack = load_schedule()
    steps = pack["steps"]
    if len(steps) != N_STEPS or pack["schedule_sha256"] != SCHED_SHA:
        raise SystemExit("schedule SHA/length mismatch")
    for step in steps:
        sid = int(step["subject_id"])
        if sid not in FIT or sid in FORBIDDEN or sid == 105:
            raise SystemExit(f"illegal subject {sid}")

    weight = torch.tensor(CLASS_WEIGHTS, dtype=torch.float32, device=device)
    additional_cap = smoke_updates if smoke else ADDITIONAL_STEPS
    limit = CUMULATIVE_START + additional_cap
    ckpt = out_dir / "checkpoint_last.pt"
    weight_role = SMOKE_ROLE if smoke else ROLE
    exp_id = SMOKE_ID if smoke else EXP_ID
    meta["arm"] = ARM_NAME
    meta["preprocess"] = PREPROCESS.value
    meta["schedule_sha256"] = SCHED_SHA
    meta["manifest_sha256"] = MAN_SHA

    if drive_mirror_root is not None:
        restore_checkpoint_from_drive(
            local_checkpoint=ckpt,
            drive_mirror_root=Path(drive_mirror_root),
            experiment_id=exp_id,
            expected_arm=ARM_NAME,
            expected_weight_role=weight_role,
        )

    # resume if present
    i = CUMULATIVE_START
    if ckpt.is_file():
        loaded = torch.load(ckpt, map_location="cpu", weights_only=False)
        m2 = loaded.get("metadata") or {}
        if m2.get("experiment_id") not in (EXP_ID, SMOKE_ID):
            raise SystemExit("checkpoint experiment_id mismatch")
        model.load_state_dict(loaded["state_dict"])
        model.to(device)
        opt.load_state_dict(loaded["optimizer_state_dict"])
        for state in opt.state.values():
            for k, v in list(state.items()):
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)
        i = int(m2["cumulative_optimizer_step"])
        meta = m2
        restore_rng_state(loaded["rng_state"])

    cache: dict[int, tuple] = {}
    model.train()
    t0 = time.perf_counter()
    stop = "completed_smoke" if smoke else "completed_schedule"
    durable = i
    while i < limit:
        if time.perf_counter() - t0 > HARD_BUDGET_S:
            stop = "hard_budget"
            break
        index = i - CUMULATIVE_START
        step = steps[index]
        sid = int(step["subject_id"])
        if sid not in cache:
            rec = load_subject_dat(protocol_root / f"subject{sid}.dat")
            filt = filter_recording(rec.timestamps_s, rec.acceleration_g)
            cache[sid] = (rec, filt)
        rec, filt = cache[sid]
        s0, s1 = int(step["start_index"]), int(step["end_index"])
        if not eligible_for_training(filt, s0, s1):
            raise SystemExit(f"ineligible {step['window_key']}")
        accel = accel_for_mode(
            PREPROCESS,
            raw_g=rec.acceleration_g,
            filtered=filt,
            start_index=s0,
            end_index=s1,
        )
        xy, yz, xz = _encode(accel)
        tensors = (
            torch.from_numpy(xy.astype(np.float32) * GAIN).unsqueeze(0).to(device),
            torch.from_numpy(yz.astype(np.float32) * GAIN).unsqueeze(0).to(device),
            torch.from_numpy(xz.astype(np.float32) * GAIN).unsqueeze(0).to(device),
        )
        target = torch.tensor([int(step["class_index"])], dtype=torch.long, device=device)
        opt.zero_grad(set_to_none=True)
        logits = model.forward_train(*tensors).logits
        loss = _weighted_ce(logits, target, weight)
        if not torch.isfinite(loss):
            raise SystemExit("non-finite loss")
        loss.backward()
        opt.step()
        i += 1
        meta["cumulative_optimizer_step"] = i
        meta["additional_pass_step"] = i - CUMULATIVE_START
        meta["n_train_steps_completed"] = i
        meta["schedule_index_next"] = i - CUMULATIVE_START
        meta["last_window_key"] = step["window_key"]
        meta["weight_fingerprint"] = weight_fingerprint(model)
        meta["last_loss"] = float(loss.detach().cpu())
        meta["class_index"] = int(step["class_index"])
        additional_done = i - CUMULATIVE_START
        if additional_done % CHECKPOINT_INTERVAL == 0 or i == limit or additional_done <= 5:
            _save(
                ckpt,
                model=model,
                opt=opt,
                meta=meta,
                cfg=cfg,
                weight_role=weight_role,
                source=source,
            )
            durable = i
            extras: list[Path] = []
            if not smoke and additional_done % CHECKPOINT_INTERVAL == 0:
                numbered = out_dir / f"checkpoint_step_{i:04d}.pt"
                _save(
                    numbered,
                    model=model,
                    opt=opt,
                    meta=meta,
                    cfg=cfg,
                    weight_role=weight_role,
                    source=source,
                )
                extras.append(numbered)
            if drive_mirror_root is not None:
                mirror_checkpoint_to_drive(
                    local_checkpoint=ckpt,
                    drive_mirror_root=Path(drive_mirror_root),
                    experiment_id=exp_id,
                    metadata=meta,
                    extra_files=extras,
                )
            print(
                f"step={additional_done}/{additional_cap} loss={meta['last_loss']:.4f} "
                f"class={PROTOCOL_ACTIVITY_NAMES[PROTOCOL_ACTIVITY_IDS[int(step['class_index'])]]} "
                f"fp={meta['weight_fingerprint']}",
                flush=True,
            )

    status = {
        "experiment_id": SMOKE_ID if smoke else EXP_ID,
        "smoke": smoke,
        "applied_cumulative": i,
        "durable_cumulative": durable,
        "additional_done": i - CUMULATIVE_START,
        "stop": stop,
        "wall_s": time.perf_counter() - t0,
        "weight_fingerprint": weight_fingerprint(model),
        "source_fp": SOURCE_FP,
        "source_sha": SOURCE_FILE_SHA,
        "class_weights": list(CLASS_WEIGHTS),
        "boosts": meta.get("boosts"),
        "baseline_e1_dev105_macro_f1": E1_DEV105,
        "objective": "macro_f1_fixed_12_dev105 > 0.70",
        "schedule_sha256": SCHED_SHA,
        "manifest_sha256": MAN_SHA,
        "preprocess": PREPROCESS.value,
        "arm": ARM_NAME,
        "note": (
            "Radial-log standing/loco tuning from E1 — not LODO; "
            "eval 105 separately before any >0.70 claim; "
            "does not overwrite RAW standing-loco ckpt"
        ),
    }
    (out_dir / "TRAIN_STATUS.json").write_text(json.dumps(status, indent=2) + "\n")
    (out_dir / "WEIGHT_MANIFEST.json").write_text(
        json.dumps(
            {
                "base_invfreq": list(BASE_INVFREQ),
                "boosts": BOOSTS,
                "class_weights": list(CLASS_WEIGHTS),
                "class_index_to_activity": {
                    i: PROTOCOL_ACTIVITY_NAMES[PROTOCOL_ACTIVITY_IDS[i]] for i in range(12)
                },
                "weights_sha256": hashlib.sha256(
                    json.dumps(list(CLASS_WEIGHTS), separators=(",", ":")).encode()
                ).hexdigest(),
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(status, indent=2))
    return status


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol-root", type=Path, required=True)
    p.add_argument("--device", default="mps")
    p.add_argument("--source-checkpoint", type=Path, default=SOURCE_DEFAULT)
    p.add_argument("--smoke-updates", type=int, default=0)
    p.add_argument("--i-approve-launch", action="store_true")
    p.add_argument(
        "--drive-mirror-root",
        type=Path,
        default=None,
        help="Drive folder pamap2_snn_tuning_standing_loco_from_e1 (disconnect-safe)",
    )
    args = p.parse_args()
    device = torch.device(args.device)
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS not available")
    run(
        device=device,
        protocol_root=args.protocol_root,
        source=args.source_checkpoint,
        smoke_updates=args.smoke_updates,
        approve=bool(args.i_approve_launch),
        drive_mirror_root=args.drive_mirror_root,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
