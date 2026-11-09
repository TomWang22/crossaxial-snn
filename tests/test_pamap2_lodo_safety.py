"""Honest LODO safety tests: keys, leakage, metrics, recovery, variant identity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from crossaxial_snn.colab_drive_mirror import (
    LODO_EXPERIMENT_IDS,
    expected_schedule_and_max_steps,
    sha256_file,
)
from crossaxial_snn.firing_diagnostic import shared_backbone_readout_fingerprint
from crossaxial_snn.init_reproducibility import MAC_CONTROL_INIT_FINGERPRINT
from crossaxial_snn.paths import DatasetTrack, ensure_track_subdir
from scripts.pamap2_lodo_common import (
    FOLD_TRAIN_UPDATES,
    HOLDOUTS,
    N_PARAMS_A,
    N_PARAMS_B,
    SCHED_SHA,
    VARIANT_A,
    VARIANT_B,
    audit_all_folds,
    build_fold,
    build_model_from_canonical,
    experiment_id,
    metrics_fixed12_and_supported,
    status_record,
)
from scripts.run_pamap2_snn_lodo_fold import run

REPO = Path(__file__).resolve().parents[1]
PROTOCOL = REPO / "data/raw/pamap2/PAMAP2_Dataset/Protocol"


def test_fold_key_audit_disjoint_unique_coverage_and_rope_hole():
    audit = audit_all_folds()
    assert audit["schedule_sha256"] == SCHED_SHA
    assert len(audit["folds"]) == 6
    for row in audit["folds"]:
        h = row["holdout"]
        fold = build_fold(h)
        assert fold["n_train"] == FOLD_TRAIN_UPDATES[h]
        assert len(set(s["window_key"] for s in fold["train_steps"])) == fold["n_train"]
        train_keys = {s["window_key"] for s in fold["train_steps"]}
        val_keys = {s["window_key"] for s in fold["val_steps"]}
        assert train_keys.isdisjoint(val_keys)
        assert all(int(s["subject_id"]) != h for s in fold["train_steps"])
        assert all(int(s["subject_id"]) == h for s in fold["val_steps"])
        assert all(int(s["subject_id"]) not in {102, 105, 109} for s in fold["train_steps"] + fold["val_steps"])
    assert build_fold(101)["class_counts_train"]["rope_jumping"] == 0
    assert build_fold(101)["class_counts_val"]["rope_jumping"] == 16
    assert build_fold(103)["class_counts_val"]["rope_jumping"] == 0


def test_variant_param_counts_and_canonical_shared_tensors():
    ma, pa = build_model_from_canonical(VARIANT_A, torch.device("cpu"))
    mb, pb = build_model_from_canonical(VARIANT_B, torch.device("cpu"))
    assert pa["n_trainable_parameters"] == N_PARAMS_A == 18644
    assert pb["n_trainable_parameters"] == N_PARAMS_B == 21716
    assert pa["init_fingerprint_shared"] == MAC_CONTROL_INIT_FINGERPRINT
    assert pb["init_fingerprint_shared"] == MAC_CONTROL_INIT_FINGERPRINT
    assert shared_backbone_readout_fingerprint(ma) == MAC_CONTROL_INIT_FINGERPRINT
    assert mb.readout_layernorm is not None
    assert not hasattr(mb.readout_layernorm, "running_mean")
    for mod in list(ma.modules()) + list(mb.modules()):
        assert not isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
    # LayerNorm gradients flow
    x = torch.randn(1, 1536, requires_grad=True)
    y = mb.readout_layernorm(x).sum()
    y.backward()
    assert mb.readout_layernorm.weight.grad is not None
    # Forward uses LN before readout for V_B
    feats = torch.randn(1, 1536)
    with torch.no_grad():
        direct = mb.readout(mb.readout_layernorm(feats))
        via = mb._apply_readout(feats)
    assert torch.allclose(direct, via)


def test_metrics_zero_support_fixed12_vs_supported_only():
    y_true = np.array([0, 0, 1, 1], dtype=np.int64)
    y_pred = np.array([0, 0, 1, 0], dtype=np.int64)
    m = metrics_fixed12_and_supported(y_true, y_pred)
    assert len(m["zero_support"]) == 10
    assert m["macro_f1_fixed_12"] < m["macro_f1_supported_only"]
    assert all(row["f1"] == 0.0 for row in m["per_class"] if row["support"] == 0)


def test_status_hard_budget_is_partial_not_complete():
    partial = status_record(
        smoke=False, applied=100, durable=100, stop="hard_budget_4h", target_updates=1399
    )
    assert partial["status"] == "PARTIAL_RESUMABLE"
    done = status_record(
        smoke=False, applied=1399, durable=1399, stop="completed_schedule", target_updates=1399
    )
    assert done["status"] == "COMPLETE"
    # Hitting the wall at the nominal step count is still PARTIAL, never COMPLETE.
    wall_at_target = status_record(
        smoke=False, applied=1399, durable=1399, stop="hard_budget_4h", target_updates=1399
    )
    assert wall_at_target["status"] == "PARTIAL_RESUMABLE"
    assert wall_at_target["scheduled_experiment_complete"] is False


def test_drive_caps_for_lodo_ids():
    assert len(LODO_EXPERIMENT_IDS) == 24
    sched, mx = expected_schedule_and_max_steps("snn_lodo_va_h103")
    assert sched == SCHED_SHA
    assert mx == 1458
    _, smoke_mx = expected_schedule_and_max_steps("snn_lodo_vb_smoke_throwaway_h101")
    assert smoke_mx == 10


def _smoke_pair(variant: str, tmp_path: Path, updates: int = 2):
    if not (PROTOCOL / "subject101.dat").is_file():
        pytest.skip("protocol recordings missing")
    holdout = 103
    out = ensure_track_subdir(
        DatasetTrack.PAMAP2,
        "experiments",
        experiment_id(variant, holdout, smoke=True),
    )
    for path in out.glob("*"):
        if path.is_file():
            path.unlink()
    drive = tmp_path / ("pamap2_snn_lodo_va" if variant == VARIANT_A else "pamap2_snn_lodo_vb")
    first = run(
        variant=variant,
        holdout=holdout,
        device=torch.device("cpu"),
        protocol_root=PROTOCOL,
        out_dir=out,
        smoke_updates=updates,
        drive_mirror_root=drive,
        approve_launch=False,
        canonical_init=None,
    )
    assert first["status"] == "SMOKE_ONLY"
    assert first["n_train_steps_completed"] == updates
    assert first["holdout_subject"] == holdout
    audit = (out / "FOLD_KEY_AUDIT.json").read_text()
    assert str(holdout) in audit
    # mirror/delete/restore resume without replay
    local_ckpt = out / "checkpoint_last.pt"
    assert local_ckpt.is_file()
    before = sha256_file(local_ckpt)
    local_ckpt.unlink()
    second = run(
        variant=variant,
        holdout=holdout,
        device=torch.device("cpu"),
        protocol_root=PROTOCOL,
        out_dir=out,
        smoke_updates=updates + 1,
        drive_mirror_root=drive,
        approve_launch=False,
        canonical_init=None,
    )
    assert second["n_train_steps_completed"] == updates + 1
    assert sha256_file(out / "checkpoint_last.pt") != before
    return out, drive


def test_cpu_two_update_mirror_restore_va(tmp_path: Path):
    out, drive = _smoke_pair(VARIANT_A, tmp_path, updates=2)
    assert "smoke_throwaway" in out.name
    assert drive.name == "pamap2_snn_lodo_va"


def test_cpu_two_update_mirror_restore_vb(tmp_path: Path):
    out, drive = _smoke_pair(VARIANT_B, tmp_path, updates=2)
    assert drive.name == "pamap2_snn_lodo_vb"


def test_refuse_silent_restart_corrupt_recovery(tmp_path: Path):
    from crossaxial_snn.colab_drive_mirror import arm_mirror_dir

    holdout = 104
    variant = VARIANT_A
    drive = tmp_path / "pamap2_snn_lodo_va"
    exp = experiment_id(variant, holdout, smoke=True)
    arm = arm_mirror_dir(drive, exp)
    (arm / "checkpoint_last.pt").write_bytes(b"corrupt")
    (arm / "RESUME_SIDECAR.json").write_text(
        '{"checkpoint_sha256":"deadbeef","n_train_steps_completed":3,'
        f'"experiment_id":"{exp}","schedule_sha256":"{SCHED_SHA}",'
        '"manifest_sha256":"e76ed3b1f45688ba1d5fa329d7cded7c181a154e201653256184554660f1b14e",'
        '"arm":"raw"}'
    )
    out = ensure_track_subdir(DatasetTrack.PAMAP2, "experiments", exp)
    for path in out.glob("*"):
        if path.is_file():
            path.unlink()
    with pytest.raises(SystemExit, match="refusing silent restart from step 0"):
        run(
            variant=variant,
            holdout=holdout,
            device=torch.device("cpu"),
            protocol_root=PROTOCOL,
            out_dir=out,
            smoke_updates=2,
            drive_mirror_root=drive,
            approve_launch=False,
            canonical_init=None,
        )


def test_refuse_bad_drive_root_and_real_out_for_smoke(tmp_path: Path):
    holdout = 106
    out = ensure_track_subdir(
        DatasetTrack.PAMAP2,
        "experiments",
        experiment_id(VARIANT_A, holdout, smoke=True),
    )
    with pytest.raises(SystemExit):
        run(
            variant=VARIANT_A,
            holdout=holdout,
            device=torch.device("cpu"),
            protocol_root=PROTOCOL,
            out_dir=out,
            smoke_updates=1,
            drive_mirror_root=tmp_path / "pamap2_snn_full_eligible_raw_pass3_unweighted",
            approve_launch=False,
            canonical_init=None,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_smoke_va_vb_separate_identity():
    for variant in (VARIANT_A, VARIANT_B):
        holdout = 107
        out = ensure_track_subdir(
            DatasetTrack.PAMAP2,
            "experiments",
            experiment_id(variant, holdout, smoke=True),
        )
        for path in out.glob("*"):
            if path.is_file():
                path.unlink()
        status = run(
            variant=variant,
            holdout=holdout,
            device=torch.device("cuda"),
            protocol_root=PROTOCOL,
            out_dir=out,
            smoke_updates=2,
            drive_mirror_root=None,
            approve_launch=False,
            canonical_init=None,
        )
        assert status["n_train_steps_completed"] == 2
        assert "smoke_throwaway" in status["experiment_id"]
        # No real-fold contamination
        real = REPO / "outputs/pamap2/experiments" / experiment_id(variant, holdout, smoke=False)
        assert not (real / "checkpoint_last.pt").exists()
