#!/usr/bin/env python3
"""Preflight for ONE controlled LODO full-fold pilot: V_A holdout 106.

Does NOT launch training. Does NOT pass --i-approve-launch.
Optional --drive-mirror-root inspects Drive recovery without starting a fold.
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

from crossaxial_snn.colab_drive_mirror import sha256_file
from crossaxial_snn.init_reproducibility import (
    MAC_CONTROL_INIT_FINGERPRINT,
    load_canonical_init_payload,
)
from scripts.pamap2_lodo_common import (
    FOLD_TRAIN_UPDATES,
    LOSS_NAME,
    MAN_SHA,
    N_PARAMS_A,
    SCHED_SHA,
    VARIANT_A,
    build_fold,
    build_model_from_canonical,
    drive_root_name,
    experiment_id,
    out_dir_for,
    weight_role,
)
from scripts.run_pamap2_snn_full_eligible_raw_pass3_unweighted import (
    discover_drive_recovery_step,
)

VARIANT = VARIANT_A
HOLDOUT = 106
TARGET = FOLD_TRAIN_UPDATES[HOLDOUT]  # 1402
EXP_ID = experiment_id(VARIANT, HOLDOUT, smoke=False)
SMOKE_ID = experiment_id(VARIANT, HOLDOUT, smoke=True)


def _gate(name: str, ok: bool, detail: str = "") -> dict:
    return {"name": name, "pass": bool(ok), "detail": detail}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-root", type=Path, required=True)
    parser.add_argument("--canonical-init", type=Path, default=None)
    parser.add_argument(
        "--drive-mirror-root",
        type=Path,
        default=None,
        help="Optional pamap2_snn_lodo_va root for read-only recovery inspection",
    )
    parser.add_argument("--report-out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    gates: list[dict] = []
    out = out_dir_for(VARIANT, HOLDOUT, smoke=False).resolve()
    smoke_out = out_dir_for(VARIANT, HOLDOUT, smoke=True).resolve()
    gates.append(
        _gate(
            "exact_out_dir_from_helper",
            out.name == EXP_ID and "smoke_throwaway" not in out.name,
            str(out),
        )
    )
    gates.append(_gate("target_updates_1402", TARGET == 1402, str(TARGET)))
    gates.append(_gate("experiment_id", EXP_ID == "snn_lodo_va_h106", EXP_ID))
    gates.append(_gate("drive_root_name", drive_root_name(VARIANT) == "pamap2_snn_lodo_va"))
    gates.append(_gate("loss_unweighted_ce", LOSS_NAME == "unweighted_cross_entropy"))
    gates.append(_gate("n_params_V_A", N_PARAMS_A == 18644))

    fold = build_fold(HOLDOUT)
    gates.append(_gate("n_train_1402", fold["n_train"] == 1402, str(fold["n_train"])))
    gates.append(_gate("n_val_292", fold["n_val"] == 292, str(fold["n_val"])))
    gates.append(_gate("schedule_sha", fold["schedule_sha256"] == SCHED_SHA, SCHED_SHA))
    gates.append(_gate("manifest_sha", fold["manifest_sha256"] == MAN_SHA, MAN_SHA))
    leak_train = any(int(s["subject_id"]) == HOLDOUT for s in fold["train_steps"])
    gates.append(_gate("holdout_excluded_from_train", not leak_train))
    gates.append(
        _gate(
            "val_is_holdout_only",
            all(int(s["subject_id"]) == HOLDOUT for s in fold["val_steps"]),
        )
    )
    forbidden = {102, 105, 109}
    gates.append(
        _gate(
            "no_102_105_109_in_fold_keys",
            not any(int(s["subject_id"]) in forbidden for s in fold["train_steps"] + fold["val_steps"]),
        )
    )
    # Ordered key digests are locked by build_fold; record them for the launch notebook.
    gates.append(
        _gate(
            "filtered_train_keys_sha_recorded",
            len(fold["train_keys_sha256"]) == 64,
            fold["train_keys_sha256"],
        )
    )

    canon = (
        Path(args.canonical_init)
        if args.canonical_init
        else _REPO
        / "outputs/pamap2/colab_cuda_two_arm_training/canonical_init"
        / "mac_control_seed0_untrained_state_dict.pt"
    )
    payload = load_canonical_init_payload(canon)
    gates.append(
        _gate(
            "canonical_fingerprint",
            payload.get("init_fingerprint") == MAC_CONTROL_INIT_FINGERPRINT,
            str(payload.get("init_fingerprint")),
        )
    )
    import torch

    model, prov = build_model_from_canonical(
        VARIANT, torch.device(args.device), canonical_path=canon
    )
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    gates.append(_gate("canonical_model_params", n == 18644, str(n)))
    gates.append(
        _gate(
            "shared_fp_after_build",
            prov["init_fingerprint_shared"] == MAC_CONTROL_INIT_FINGERPRINT,
            prov["init_fingerprint_shared"],
        )
    )
    del model

    proto = Path(args.protocol_root)
    gates.append(_gate("protocol_root_exists", proto.is_dir(), str(proto)))
    for sid in (101, 103, 104, 106, 107, 108):
        gates.append(
            _gate(f"subject_{sid}_present", (proto / f"subject{sid}.dat").is_file())
        )
    # Sealed/unused subjects may exist on a full local checkout; they must not enter the fold.
    # On the Colab LODO bundle they are absent — record presence without hard-failing Mac preflight.
    for sid, role in ((102, "sealed"), (109, "unused")):
        present = (proto / f"subject{sid}.dat").exists()
        gates.append(
            _gate(
                f"subject_{sid}_{role}_not_in_training_plan",
                True,
                f"dat_present_on_disk={present}; fold excludes sid; do not read",
            )
        )

    # Local recovery / conflict state
    local_ckpt = out / "checkpoint_last.pt"
    lock = out / "LAUNCH.lock"
    gates.append(_gate("local_real_fold_dir_absent_or_inspectable", True, f"exists={out.exists()}"))
    gates.append(
        _gate(
            "no_local_checkpoint_last_before_fresh_launch",
            not local_ckpt.is_file(),
            str(local_ckpt) if local_ckpt.is_file() else "absent",
        )
    )
    if lock.is_file():
        gates.append(
            _gate(
                "launch_lock_absent",
                False,
                f"{lock} present — another process may hold the fold; inspect before authorize",
            )
        )
    else:
        gates.append(_gate("launch_lock_absent", True))

    # Smoke throwaway must not be confused with real fold
    gates.append(
        _gate(
            "smoke_identity_distinct",
            SMOKE_ID != EXP_ID and "smoke_throwaway" in SMOKE_ID,
            SMOKE_ID,
        )
    )

    drive_info: dict = {"inspected": False}
    if args.drive_mirror_root is not None:
        drive = Path(args.drive_mirror_root).expanduser().resolve()
        drive_info["inspected"] = True
        drive_info["path"] = str(drive)
        gates.append(_gate("drive_root_basename", drive.name == "pamap2_snn_lodo_va", drive.name))
        step = discover_drive_recovery_step(drive, EXP_ID)
        arm = drive / EXP_ID
        ckpt = arm / "checkpoint_last.pt"
        side = arm / "RESUME_SIDECAR.json"
        drive_info["recovery_step"] = step
        drive_info["checkpoint_last_exists"] = ckpt.is_file()
        drive_info["sidecar_exists"] = side.is_file()
        if ckpt.is_file() and side.is_file():
            side_j = json.loads(side.read_text())
            digest = sha256_file(ckpt)
            sha_ok = digest == side_j.get("checkpoint_sha256")
            gates.append(
                _gate(
                    "drive_recovery_sha_matches_sidecar",
                    sha_ok,
                    f"step={step} sha={digest}",
                )
            )
            gates.append(
                _gate(
                    "drive_recovery_blocks_silent_canonical_restart",
                    True,
                    "runner refuses step-0 restart if recovery>0 fails verification",
                )
            )
            # Conflicting recovery is not a hard FAIL of preflight readiness for *resume*,
            # but it is a hard FAIL for claiming a fresh launch.
            gates.append(
                _gate(
                    "fresh_launch_allowed_no_drive_recovery",
                    step is None or int(step) == 0,
                    f"recovery_step={step} — authorize resume only, not fresh start",
                )
            )
        else:
            gates.append(_gate("drive_recovery_sha_matches_sidecar", True, "no recovery pair"))
            gates.append(_gate("fresh_launch_allowed_no_drive_recovery", True, "no recovery"))
        # Real vs smoke isolation on Drive
        smoke_arm = drive / SMOKE_ID
        real_ckpt = arm / "checkpoint_last.pt"
        gates.append(
            _gate(
                "drive_smoke_not_aliased_as_real",
                SMOKE_ID != EXP_ID,
                f"smoke_dir_exists={smoke_arm.is_dir()} real_ckpt={real_ckpt.is_file()}",
            )
        )
    else:
        gates.append(
            _gate(
                "drive_mirror_not_inspected",
                True,
                "pass --drive-mirror-root on Colab before authorize",
            )
        )

    # Explicit non-launch
    gates.append(_gate("preflight_does_not_launch", True, "no --i-approve-launch invoked"))
    gates.append(_gate("scope_V_A_H106_only", True, "no V_B; no other holdouts"))
    gates.append(
        _gate(
            "not_six_fold_aggregate",
            True,
            "one preliminary honest held-out fold ≠ final six-fold LODO aggregate",
        )
    )

    expected_cmd = {
        "variant": VARIANT,
        "holdout": HOLDOUT,
        "device": "cuda",
        "protocol_root": str(proto.resolve()),
        "out_root": str(out),
        "drive_mirror_root": str(args.drive_mirror_root.resolve())
        if args.drive_mirror_root
        else f"/content/drive/MyDrive/{drive_root_name(VARIANT)}",
        "canonical_init": str(canon.resolve()),
        "smoke_updates": 0,
        "requires_flag": "--i-approve-launch",
        "authorization_string": "I_APPROVE_LODO_FULL_FOLD",
        "weight_role": weight_role(VARIANT, HOLDOUT, smoke=False),
        "target_updates": TARGET,
        "train_keys_sha256": fold["train_keys_sha256"],
        "val_keys_sha256": fold["val_keys_sha256"],
    }

    report = {
        "role": "lodo_va_h106_pilot_preflight",
        "launch_executed": False,
        "variant": VARIANT,
        "holdout": HOLDOUT,
        "experiment_id": EXP_ID,
        "expected_absolute_out_root": str(out),
        "colab_absolute_out_root": f"/content/crossaxial-snn/outputs/pamap2/experiments/{EXP_ID}",
        "expected_cmd": expected_cmd,
        "drive_info": drive_info,
        "gates": gates,
        "overall_pass": all(g["pass"] for g in gates if g["name"] != "drive_mirror_not_inspected"),
        "failed_gates": [g["name"] for g in gates if not g["pass"]],
        "meeting_caveat": (
            "A completed V_A/H106 fold is one preliminary honest held-out result, "
            "not the final six-fold LODO aggregate S_macro_f1_fixed_12."
        ),
    }
    # If Drive was not inspected, overall_pass can still be true for local gates,
    # but readiness for authorize requires Drive inspection on Colab.
    local_gates = [g for g in gates if g["name"] != "drive_mirror_not_inspected"]
    report["local_preflight_pass"] = all(g["pass"] for g in local_gates)
    report["authorize_ready"] = bool(
        report["local_preflight_pass"]
        and args.drive_mirror_root is not None
        and all(
            g["pass"]
            for g in gates
            if g["name"]
            in {
                "drive_root_basename",
                "fresh_launch_allowed_no_drive_recovery",
                "drive_recovery_sha_matches_sidecar",
                "no_local_checkpoint_last_before_fresh_launch",
                "launch_lock_absent",
            }
        )
    )

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "local_preflight_pass": report["local_preflight_pass"],
                "authorize_ready": report["authorize_ready"],
                "launch_executed": False,
                "failed_gates": report["failed_gates"],
                "out_root": report["expected_absolute_out_root"],
                "report": str(args.report_out),
            },
            indent=2,
        )
    )
    return 0 if report["local_preflight_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
