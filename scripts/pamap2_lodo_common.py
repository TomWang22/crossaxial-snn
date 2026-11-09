"""Shared constants and helpers for honest six-fold PAMAP2 LODO (V_A / V_B).

No full-fold training is triggered by importing this module.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from crossaxial_snn.firing_diagnostic import (
    shared_backbone_readout_fingerprint,
    weight_fingerprint,
)
from crossaxial_snn.init_reproducibility import (
    MAC_CONTROL_INIT_FINGERPRINT,
    N_PARAMS_EXPECTED,
    apply_canonical_state_dict,
    build_three_branch_on_cpu,
    default_canonical_init_path,
    load_canonical_init_payload,
    seed_all,
)
from crossaxial_snn.pamap2_multisubject_101_106 import GAIN, LR, SEED
from crossaxial_snn.three_branch import CrossAxialThreeBranch, ThreeBranchConfig
from scripts.run_pamap2_classical_baseline_101_105 import (
    ACTIVITY_ORDER,
    PROTOCOL_ACTIVITY_NAMES,
)
from scripts.run_pamap2_snn_full_eligible_raw import (
    FIT,
    FORBIDDEN,
    MAN_SHA,
    SCHED_SHA,
    load_schedule,
    _cfg as _base_cfg,
    _encode,
)

REPO = Path(__file__).resolve().parents[1]

VARIANT_A = "V_A"
VARIANT_B = "V_B"
VARIANTS = (VARIANT_A, VARIANT_B)

HOLDOUTS = (101, 103, 104, 106, 107, 108)
# Locked COMPLETE targets from REVISED_LODO_PREREGISTRATION.md
FOLD_TRAIN_UPDATES: dict[int, int] = {
    101: 1399,
    103: 1458,
    104: 1370,
    106: 1402,
    107: 1385,
    108: 1456,
}
FOLD_VAL_COUNTS: dict[int, int] = {
    101: 295,
    103: 236,
    104: 324,
    106: 292,
    107: 309,
    108: 238,
}

N_PARAMS_A = N_PARAMS_EXPECTED  # 18644
N_PARAMS_B = 21716
N_PARAMS_LN = N_PARAMS_B - N_PARAMS_A  # 3072

LOSS_NAME = "unweighted_cross_entropy"
HARD_BUDGET_S = 4 * 3600.0
CHECKPOINT_INTERVAL = 100
SMOKE_MAX_UPDATES = 10
MEASURED_SEC_PER_UPDATE = 7.236013

DRIVE_ROOT_A = "pamap2_snn_lodo_va"
DRIVE_ROOT_B = "pamap2_snn_lodo_vb"
FORBIDDEN_DRIVE_ROOTS = frozenset(
    {
        "pamap2_snn_full_eligible_raw",
        "pamap2_snn_full_eligible_raw_pass2_unweighted",
        "pamap2_snn_full_eligible_raw_pass3_invfreq",
        "pamap2_snn_full_eligible_raw_pass3_unweighted",
    }
)


def experiment_id(variant: str, holdout: int, *, smoke: bool) -> str:
    tag = "va" if variant == VARIANT_A else "vb"
    if smoke:
        return f"snn_lodo_{tag}_smoke_throwaway_h{holdout}"
    return f"snn_lodo_{tag}_h{holdout}"


def weight_role(variant: str, holdout: int, *, smoke: bool) -> str:
    return f"{experiment_id(variant, holdout, smoke=smoke)}_role"


def drive_root_name(variant: str) -> str:
    return DRIVE_ROOT_A if variant == VARIANT_A else DRIVE_ROOT_B


def out_dir_for(variant: str, holdout: int, *, smoke: bool) -> Path:
    return REPO / "outputs/pamap2/experiments" / experiment_id(variant, holdout, smoke=smoke)


def all_lodo_experiment_ids() -> frozenset[str]:
    ids: set[str] = set()
    for variant in VARIANTS:
        for h in HOLDOUTS:
            ids.add(experiment_id(variant, h, smoke=False))
            ids.add(experiment_id(variant, h, smoke=True))
    return frozenset(ids)


def parse_lodo_holdout(experiment_id_str: str) -> int | None:
    if not experiment_id_str.startswith("snn_lodo_"):
        return None
    if "_h" not in experiment_id_str:
        return None
    try:
        return int(experiment_id_str.rsplit("_h", 1)[-1])
    except ValueError:
        return None


def is_lodo_smoke(experiment_id_str: str) -> bool:
    return "smoke_throwaway" in experiment_id_str


def ordered_keys_sha256(steps: list[dict]) -> str:
    payload = json.dumps([s["window_key"] for s in steps], separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def build_fold(holdout: int) -> dict[str, Any]:
    """Filter frozen schedule for honest LODO fold H without reordering."""
    if holdout not in HOLDOUTS:
        raise SystemExit(f"holdout {holdout} is not a fitting LODO subject")
    pack = load_schedule()
    steps = pack["steps"]
    train = [s for s in steps if int(s["subject_id"]) != holdout]
    val = [s for s in steps if int(s["subject_id"]) == holdout]
    train_keys = [s["window_key"] for s in train]
    val_keys = [s["window_key"] for s in val]
    all_keys = [s["window_key"] for s in steps]
    if len(train) != FOLD_TRAIN_UPDATES[holdout]:
        raise SystemExit(
            f"fold {holdout} train count {len(train)} != {FOLD_TRAIN_UPDATES[holdout]}"
        )
    if len(val) != FOLD_VAL_COUNTS[holdout]:
        raise SystemExit(f"fold {holdout} val count {len(val)} != {FOLD_VAL_COUNTS[holdout]}")
    if len(train) + len(val) != 1694:
        raise SystemExit("train+val length must be 1694")
    if set(train_keys) & set(val_keys):
        raise SystemExit("train/val key sets are not disjoint")
    if set(train_keys) | set(val_keys) != set(all_keys):
        raise SystemExit("train/val keys do not cover the frozen schedule")
    if len(set(all_keys)) != 1694:
        raise SystemExit("frozen schedule keys are not unique")
    for s in train + val:
        sid = int(s["subject_id"])
        if sid in FORBIDDEN or sid == 105:
            raise SystemExit(f"forbidden subject {sid} in fold {holdout}")
        if sid not in FIT:
            raise SystemExit(f"non-fitting subject {sid} in fold {holdout}")
    for s in train:
        if int(s["subject_id"]) == holdout:
            raise SystemExit("held-out subject leaked into train steps")
    for s in val:
        if int(s["subject_id"]) != holdout:
            raise SystemExit("non-held-out subject in val steps")
    class_counts_train = {name: 0 for name in PROTOCOL_ACTIVITY_NAMES.values()}
    class_counts_val = {name: 0 for name in PROTOCOL_ACTIVITY_NAMES.values()}
    # PROTOCOL_ACTIVITY_NAMES is id->name; rebuild name list from ACTIVITY_ORDER
    names = [PROTOCOL_ACTIVITY_NAMES[aid] for aid in ACTIVITY_ORDER]
    class_counts_train = {n: 0 for n in names}
    class_counts_val = {n: 0 for n in names}
    for s in train:
        class_counts_train[s["activity_name"]] += 1
    for s in val:
        class_counts_val[s["activity_name"]] += 1
    zero_train = [n for n in names if class_counts_train[n] == 0]
    zero_val = [n for n in names if class_counts_val[n] == 0]
    if holdout == 101 and class_counts_train.get("rope_jumping", 0) != 0:
        raise SystemExit("H=101 must have zero rope in train")
    if holdout == 101 and class_counts_val.get("rope_jumping", 0) != 16:
        raise SystemExit("H=101 must have 16 rope in val")
    if holdout != 101 and class_counts_val.get("rope_jumping", 0) != 0:
        raise SystemExit(f"H={holdout} must have zero rope in val")
    return {
        "holdout": holdout,
        "schedule_sha256": SCHED_SHA,
        "manifest_sha256": MAN_SHA,
        "train_steps": train,
        "val_steps": val,
        "n_train": len(train),
        "n_val": len(val),
        "train_keys_sha256": ordered_keys_sha256(train),
        "val_keys_sha256": ordered_keys_sha256(val),
        "zero_support_train": zero_train,
        "zero_support_val": zero_val,
        "class_counts_train": class_counts_train,
        "class_counts_val": class_counts_val,
    }


def audit_all_folds() -> dict[str, Any]:
    folds = [build_fold(h) for h in HOLDOUTS]
    return {
        "role": "lodo_fold_key_audit",
        "schedule_sha256": SCHED_SHA,
        "manifest_sha256": MAN_SHA,
        "n_folds": 6,
        "folds": [
            {
                "holdout": f["holdout"],
                "n_train": f["n_train"],
                "n_val": f["n_val"],
                "train_keys_sha256": f["train_keys_sha256"],
                "val_keys_sha256": f["val_keys_sha256"],
                "zero_support_train": f["zero_support_train"],
                "zero_support_val": f["zero_support_val"],
                "class_counts_train": f["class_counts_train"],
                "class_counts_val": f["class_counts_val"],
            }
            for f in folds
        ],
    }


def metrics_fixed12_and_supported(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Fixed-12 macro-F1 with zero-support F1=0; supported-only as secondary."""
    n_classes = 12
    conf = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        conf[int(t), int(p)] += 1
    support = conf.sum(axis=1)
    pred_count = conf.sum(axis=0)
    tp = np.diag(conf).astype(np.float64)
    per_class = []
    f1_fixed = []
    f1_supported = []
    zero_support = []
    for k in range(n_classes):
        aid = ACTIVITY_ORDER[k]
        name = PROTOCOL_ACTIVITY_NAMES[aid]
        if pred_count[k] == 0:
            precision = 0.0
        else:
            precision = float(tp[k] / pred_count[k])
        if support[k] == 0:
            recall = 0.0
            f1 = 0.0
            zero_support.append(name)
        else:
            recall = float(tp[k] / support[k])
            if tp[k] == 0:
                f1 = 0.0
            else:
                f1 = float(2 * precision * recall / (precision + recall + 1e-12))
            f1_supported.append(f1)
        f1_fixed.append(f1)
        per_class.append(
            {
                "class_index": k,
                "activity_id": aid,
                "activity_name": name,
                "support": int(support[k]),
                "tp": int(tp[k]),
                "predicted_count": int(pred_count[k]),
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    return {
        "n": int(len(y_true)),
        "accuracy": float((y_true == y_pred).mean()) if len(y_true) else float("nan"),
        "macro_f1_fixed_12": float(np.mean(f1_fixed)),
        "macro_f1_supported_only": float(np.mean(f1_supported)) if f1_supported else float("nan"),
        "zero_support": zero_support,
        "per_class": per_class,
        "confusion_matrix": conf.tolist(),
        "prediction_histogram": pred_count.astype(int).tolist(),
        "true_histogram": support.astype(int).tolist(),
    }


def cfg_for_variant(variant: str) -> ThreeBranchConfig:
    if variant == VARIANT_A:
        return ThreeBranchConfig(
            n_classes=12, learn_beta=False, bias=False, share_conv=True, readout_layernorm=False
        )
    if variant == VARIANT_B:
        return ThreeBranchConfig(
            n_classes=12, learn_beta=False, bias=False, share_conv=True, readout_layernorm=True
        )
    raise SystemExit(f"unknown variant {variant}")


def build_model_from_canonical(
    variant: str,
    device: torch.device,
    *,
    canonical_path: Path | None = None,
) -> tuple[CrossAxialThreeBranch, dict]:
    """Build V_A or V_B from canonical init; never from E1/E2/E3 weights."""
    path = Path(canonical_path) if canonical_path else default_canonical_init_path(REPO)
    payload = load_canonical_init_payload(path)
    seed_all(SEED)
    cfg = cfg_for_variant(variant)
    with torch.device("cpu"):
        model = CrossAxialThreeBranch(cfg)
    if variant == VARIANT_A:
        shared_fp = apply_canonical_state_dict(model, payload["state_dict"])
        full_fp = weight_fingerprint(model)
        n_params = N_PARAMS_A
    else:
        missing, unexpected = model.load_state_dict(payload["state_dict"], strict=False)
        if unexpected:
            raise SystemExit(f"unexpected keys in canonical load: {unexpected}")
        miss = set(missing)
        if miss != {"readout_layernorm.weight", "readout_layernorm.bias"}:
            raise SystemExit(f"V_B canonical missing keys unexpected: {sorted(miss)}")
        # Default LN init is already ones/zeros from Module construction.
        ln = model.readout_layernorm
        assert ln is not None
        if not torch.allclose(ln.weight, torch.ones_like(ln.weight)):
            raise SystemExit("V_B LayerNorm weight is not default ones")
        if not torch.allclose(ln.bias, torch.zeros_like(ln.bias)):
            raise SystemExit("V_B LayerNorm bias is not default zeros")
        if hasattr(ln, "running_mean"):
            raise SystemExit("LayerNorm must not carry running stats")
        shared_fp = shared_backbone_readout_fingerprint(model)
        if shared_fp != MAC_CONTROL_INIT_FINGERPRINT:
            raise SystemExit(
                f"V_B shared fingerprint {shared_fp} != {MAC_CONTROL_INIT_FINGERPRINT}"
            )
        full_fp = weight_fingerprint(model)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if n_params != N_PARAMS_B:
            raise SystemExit(f"V_B n_params {n_params} != {N_PARAMS_B}")
    model = model.to(device)
    if weight_fingerprint(model) != full_fp:
        raise SystemExit("fingerprint changed after device transfer")
    for mod in model.modules():
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            raise SystemExit("BatchNorm is forbidden in LODO models")
    prov = {
        "variant": variant,
        "canonical_init_path": str(path),
        "init_fingerprint_shared": shared_fp,
        "weight_fingerprint": full_fp,
        "n_trainable_parameters": n_params,
        "readout_layernorm": variant == VARIANT_B,
        "gain": GAIN,
        "lr": LR,
        "loss": LOSS_NAME,
        "seed": SEED,
    }
    return model, prov


def status_record(
    *,
    smoke: bool,
    applied: int,
    durable: int,
    stop: str,
    target_updates: int,
) -> dict:
    discarded = int(applied) - int(durable)
    if discarded < 0:
        raise SystemExit("durable ahead of applied")
    complete = (
        (not smoke)
        and durable == target_updates
        and discarded == 0
        and stop == "completed_schedule"
    )
    if smoke:
        status = "SMOKE_ONLY"
    elif complete:
        status = "COMPLETE"
    else:
        status = "PARTIAL_RESUMABLE"
    if stop == "hard_budget_4h" and status == "COMPLETE":
        raise SystemExit("a four-hour stop cannot be COMPLETE")
    return {
        "status": status,
        "stop_reason": stop,
        "scheduled_experiment_complete": complete,
        "n_train_steps_completed": int(durable),
        "n_updates_discarded_after_last_durable_checkpoint": discarded,
        "n_total_scheduled_train": int(target_updates),
        "subject_105_used_for_selection": False,
        "loss": LOSS_NAME,
    }


def aggregate_primary_score(fold_macro_f1: list[float]) -> dict:
    if len(fold_macro_f1) != 6:
        raise SystemExit("primary score requires exactly six COMPLETE folds")
    return {
        "S_macro_f1_fixed_12": float(np.mean(fold_macro_f1)),
        "fold_scores": list(fold_macro_f1),
        "tie_break": "prefer_V_A",
    }


# Re-export encode helpers used by the runner.
__all__ = [
    "FIT",
    "FORBIDDEN",
    "GAIN",
    "LR",
    "build_fold",
    "build_model_from_canonical",
    "cfg_for_variant",
    "experiment_id",
    "metrics_fixed12_and_supported",
    "_encode",
    "_base_cfg",
]
