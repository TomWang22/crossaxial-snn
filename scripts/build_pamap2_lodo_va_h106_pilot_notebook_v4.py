#!/usr/bin/env python3
"""Write the version-locked V_A/H106 Colab pilot notebook (bootstrap v4).

Does not train, push, or touch E0–E3 / sealed subjects.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NB = REPO / "notebooks/pamap2_colab_lodo_va_h106_pilot.ipynb"
DEPLOYMENT_VERSION = "lodo_va_h106_pilot_bootstrap_v4"

CELL1 = r'''# Cell 1 — FULL BOOTSTRAP (self-contained). Clean runtime OK.
# Locates bundle+manifest, verifies SHAs/source identity, safe-extracts,
# installs pinned deps, checks CUDA, mounts Drive (Colab), inspects H106
# recovery via repository logic, runs audited preflight, keeps training OFF.
# Fold paths come only from out_dir_for() — never guessed.
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import traceback
from pathlib import Path

DEPLOYMENT_VERSION = "lodo_va_h106_pilot_bootstrap_v4"
SCHED_SHA = "3999fda7a110630f5f2e97a9d2f0a33d2c89c62fb31b81afaac3315d59431b45"
MAN_SHA = "e76ed3b1f45688ba1d5fa329d7cded7c181a154e201653256184554660f1b14e"
CONTENT = Path(os.environ.get("CROSSAXIAL_CONTENT_ROOT", "/content")).resolve()
BUNDLE_CANDIDATES = [
    CONTENT / "pamap2_lodo_bundle.tar.gz",
    CONTENT / "colab_upload" / "pamap2_lodo_bundle.tar.gz",
]
MANIFEST_CANDIDATES = [
    CONTENT / "BUNDLE_MANIFEST.json",
    CONTENT / "colab_upload" / "BUNDLE_MANIFEST.json",
]
REPO = CONTENT / "crossaxial-snn"
VARIANT = "V_A"
HOLDOUT = 106
AUTHORIZATION = ""  # full-fold launch stays disabled in this cell
BOOTSTRAP_REPORT: dict = {"deployment_version": DEPLOYMENT_VERSION, "checks": {}}

REQUIRED_RELPATHS = [
    "scripts/preflight_pamap2_lodo_va_h106_pilot.py",
    "scripts/run_pamap2_snn_lodo_fold.py",
    "scripts/eval_pamap2_snn_lodo_fold.py",
    "scripts/pamap2_lodo_common.py",
    "scripts/run_pamap2_snn_full_eligible_raw.py",
    "scripts/run_pamap2_snn_full_eligible_raw_pass2.py",
    "scripts/run_pamap2_snn_full_eligible_raw_pass3_invfreq.py",
    "scripts/run_pamap2_snn_full_eligible_raw_pass3_unweighted.py",
    "scripts/run_pamap2_classical_baseline_101_105.py",
    "notebooks/pamap2_colab_lodo_va_h106_pilot.ipynb",
    "outputs/pamap2/colab_lodo/requirements-colab.txt",
    "outputs/pamap2/colab_cuda_two_arm_training/canonical_init/mac_control_seed0_untrained_state_dict.pt",
    "outputs/pamap2/experiments/snn_multisubject_full_eligible_raw_fit_101_103_104_106_107_108_eval105_prep/schedule_full_eligible_one_pass_v2.json",
    "outputs/pamap2/verification/radiallog_eligibility_dev_v2_floatsafe/eligible_for_training_manifest.json",
    "BUNDLE_SOURCE_IDENTITY.json",
    "data/raw/pamap2/PAMAP2_Dataset/Protocol/subject101.dat",
    "data/raw/pamap2/PAMAP2_Dataset/Protocol/subject103.dat",
    "data/raw/pamap2/PAMAP2_Dataset/Protocol/subject104.dat",
    "data/raw/pamap2/PAMAP2_Dataset/Protocol/subject106.dat",
    "data/raw/pamap2/PAMAP2_Dataset/Protocol/subject107.dat",
    "data/raw/pamap2/PAMAP2_Dataset/Protocol/subject108.dat",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _manifest_content_sha256(man: dict) -> str:
    body = {k: v for k, v in man.items() if k != "manifest_content_sha256"}
    payload = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _locate(cands: list[Path], label: str) -> Path:
    for path in cands:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(
        f"Locate {label}: none of {[str(p) for p in cands]} exists under {CONTENT}"
    )


def _missing_required(repo: Path) -> list[str]:
    return [rel for rel in REQUIRED_RELPATHS if not (repo / rel).is_file()]


def _source_identity_ok(repo: Path, man: dict) -> tuple[bool, str]:
    ident_path = repo / "BUNDLE_SOURCE_IDENTITY.json"
    if not ident_path.is_file():
        return False, "missing BUNDLE_SOURCE_IDENTITY.json"
    ident = json.loads(ident_path.read_text())
    expected = {
        "deployment_version": DEPLOYMENT_VERSION,
        "schedule_sha256": SCHED_SHA,
        "manifest_sha256_entries": MAN_SHA,
        "bundle_role": "lodo_va_h106_pilot_release",
        "e0_e3_trained_checkpoints_included": False,
        "subjects_excluded": [102, 109],
    }
    for key, val in expected.items():
        if ident.get(key) != val:
            return False, f"identity mismatch {key}: {ident.get(key)!r} != {val!r}"
    if man.get("deployment_version") != ident.get("deployment_version"):
        return False, "manifest vs extracted identity deployment_version mismatch"
    return True, "ok"


def _hashes_match(man: dict, repo: Path) -> tuple[bool, list[str]]:
    bad: list[str] = []
    for entry in man["files"]:
        path = repo / entry["path"]
        if not path.is_file():
            bad.append(f"missing:{entry['path']}")
            continue
        if _sha256_file(path) != entry["sha256"]:
            bad.append(entry["path"])
    return (not bad), bad


def _safe_extract(bundle: Path, content: Path) -> None:
    """Extract regular files/dirs only. Reject traversal, links, and specials."""
    with tarfile.open(bundle, "r:gz") as tar:
        members = tar.getmembers()
        names = [m.name for m in members]
        for m in members:
            n = m.name
            if n.startswith("/") or ".." in Path(n).parts:
                raise SystemExit(f"path traversal rejected: {n}")
            if n.endswith("subject102.dat") or n.endswith("subject109.dat"):
                raise SystemExit(f"sealed subject member rejected: {n}")
            if m.issym() or m.islnk() or bool(getattr(m, "linkname", "") or ""):
                raise SystemExit(f"symlink/hardlink rejected: {n}")
            if m.isdev() or m.isfifo() or m.ischr() or m.isblk():
                raise SystemExit(f"special file rejected: {n}")
            if getattr(m, "issparse", lambda: False)():
                raise SystemExit(f"sparse tar member rejected: {n}")
            if not (m.isfile() or m.isdir()):
                raise SystemExit(f"non-regular tar member rejected: {n} type={m.type!r}")
        for rel in REQUIRED_RELPATHS:
            arc = f"crossaxial-snn/{rel}"
            if not any(n == arc or n.endswith("/" + rel) for n in names):
                raise SystemExit(f"bundle missing required member for {rel}")
        # Extract member-by-member (no extractall) so links/specials cannot slip through.
        for m in members:
            tar.extract(m, path=content)


try:
    print("CONTENT", CONTENT, flush=True)
    BUNDLE = _locate(BUNDLE_CANDIDATES, "bundle")
    MANIFEST_PATH = _locate(MANIFEST_CANDIDATES, "manifest")
    BOOTSTRAP_REPORT["bundle_path"] = str(BUNDLE)
    BOOTSTRAP_REPORT["manifest_path"] = str(MANIFEST_PATH)
    print("LOCATED_BUNDLE", BUNDLE, flush=True)
    print("LOCATED_MANIFEST", MANIFEST_PATH, flush=True)

    man = json.loads(MANIFEST_PATH.read_text())
    assert man.get("deployment_version") == DEPLOYMENT_VERSION, (
        f"deployment_version mismatch notebook={DEPLOYMENT_VERSION} "
        f"manifest={man.get('deployment_version')}"
    )
    assert man["bundle"] == "pamap2_lodo_bundle.tar.gz"
    assert man["schedule_sha256"] == SCHED_SHA
    assert man["manifest_sha256_entries"] == MAN_SHA
    assert man["full_training_auto_launch"] is False
    assert man["variants"] == ["V_A", "V_B"]
    assert man["n_params_V_A"] == 18644 and man["n_params_V_B"] == 21716
    assert man["subjects_excluded"] == [102, 109]
    assert man["e0_e3_trained_checkpoints_included"] is False
    assert man.get("pilot_notebook") == "notebooks/pamap2_colab_lodo_va_h106_pilot.ipynb"
    assert man.get("source_identity", {}).get("deployment_version") == DEPLOYMENT_VERSION

    expected_manifest_sha = man.get("manifest_content_sha256")
    assert expected_manifest_sha, "manifest_content_sha256 missing"
    got_manifest_sha = _manifest_content_sha256(man)
    assert got_manifest_sha == expected_manifest_sha, (
        f"manifest content SHA mismatch: {got_manifest_sha}"
    )
    BOOTSTRAP_REPORT["checks"]["manifest_content_sha256"] = "PASS"
    print("MANIFEST CONTENT SHA OK", got_manifest_sha, flush=True)

    digest = _sha256_file(BUNDLE)
    assert digest == man["bundle_sha256"], f"bundle SHA mismatch: {digest}"
    BOOTSTRAP_REPORT["checks"]["bundle_sha256"] = "PASS"
    BOOTSTRAP_REPORT["bundle_sha256"] = digest
    print("BUNDLE SHA OK", digest, flush=True)
    print("SOURCE IDENTITY (manifest) OK", DEPLOYMENT_VERSION, flush=True)
    BOOTSTRAP_REPORT["checks"]["source_identity_pre_extract"] = "PASS"

    # Reject stale / mismatched extracted trees before trusting them.
    need_extract = True
    if REPO.is_dir():
        ok_id, id_detail = _source_identity_ok(REPO, man)
        ok_hash, bad = _hashes_match(man, REPO)
        missing = _missing_required(REPO)
        if ok_id and ok_hash and not missing:
            need_extract = False
            print("REPO present and matches release — no re-extract", flush=True)
            BOOTSTRAP_REPORT["checks"]["stale_extraction"] = "PASS_EXISTING_MATCH"
        else:
            print(
                "STALE/MISMATCHED repo rejected — removing before extract:",
                {"identity": id_detail, "hash_bad": bad[:5], "missing": missing[:5]},
                flush=True,
            )
            shutil.rmtree(REPO)
            BOOTSTRAP_REPORT["checks"]["stale_extraction"] = "PASS_REMOVED_STALE"
    else:
        BOOTSTRAP_REPORT["checks"]["stale_extraction"] = "PASS_ABSENT"

    if need_extract:
        print("EXTRACTING bundle to", CONTENT, flush=True)
        _safe_extract(BUNDLE, CONTENT)
    BOOTSTRAP_REPORT["checks"]["path_traversal_guard"] = "PASS"
    BOOTSTRAP_REPORT["checks"]["archive_link_special_guard"] = "PASS"

    assert REPO.is_dir(), REPO
    missing = _missing_required(REPO)
    assert not missing, "REQUIRED FILES MISSING:\n- " + "\n- ".join(missing)
    ok_hash, bad = _hashes_match(man, REPO)
    assert ok_hash, f"extracted hash mismatches (fail closed): {bad[:12]}"
    ok_id, id_detail = _source_identity_ok(REPO, man)
    assert ok_id, id_detail
    assert not (REPO / "data/raw/pamap2/PAMAP2_Dataset/Protocol/subject102.dat").exists()
    assert not (REPO / "data/raw/pamap2/PAMAP2_Dataset/Protocol/subject109.dat").exists()
    BOOTSTRAP_REPORT["checks"]["required_scripts_data_locks"] = "PASS"
    BOOTSTRAP_REPORT["checks"]["extracted_source_identity"] = "PASS"
    print("REQUIRED SCRIPTS/DATA/LOCKS OK", flush=True)

    os.chdir(REPO)
    sys.path[:0] = [str(REPO / "src"), str(REPO)]
    os.environ["PYTHONPATH"] = os.pathsep.join([str(REPO / "src"), str(REPO)])

    # Pinned dependencies
    REQ = REPO / "outputs/pamap2/colab_lodo/requirements-colab.txt"
    assert REQ.is_file(), REQ
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", str(REQ)])
    import snntorch
    import torch

    assert snntorch.__version__ == "1.0.0", snntorch.__version__
    BOOTSTRAP_REPORT["checks"]["pinned_deps"] = "PASS"
    print("SNNTORCH", snntorch.__version__, "TORCH", torch.__version__, flush=True)

    IN_COLAB = False
    try:
        import google.colab  # noqa: F401

        IN_COLAB = True
    except ImportError:
        IN_COLAB = False
    BOOTSTRAP_REPORT["in_colab"] = IN_COLAB
    cuda_ok = bool(torch.cuda.is_available())
    BOOTSTRAP_REPORT["cuda_available"] = cuda_ok
    if IN_COLAB:
        assert cuda_ok, "Select a GPU runtime before the V_A/H106 pilot"
        print("GPU", torch.cuda.get_device_name(0), flush=True)
        BOOTSTRAP_REPORT["checks"]["cuda"] = "PASS"
    else:
        BOOTSTRAP_REPORT["checks"]["cuda"] = "PASS" if cuda_ok else "NOT_TESTED_LOCAL_NO_CUDA"
        print("CUDA check (local):", BOOTSTRAP_REPORT["checks"]["cuda"], flush=True)

    # Drive mount (Colab) or local stand-in mirror root
    from scripts.pamap2_lodo_common import (
        FOLD_TRAIN_UPDATES,
        drive_root_name,
        experiment_id,
        out_dir_for,
    )

    TARGET = FOLD_TRAIN_UPDATES[HOLDOUT]
    assert TARGET == 1402
    OUT = out_dir_for(VARIANT, HOLDOUT, smoke=False).resolve()
    EXP = experiment_id(VARIANT, HOLDOUT, smoke=False)
    SMOKE_EXP = experiment_id(VARIANT, HOLDOUT, smoke=True)
    assert EXP == "snn_lodo_va_h106"
    assert SMOKE_EXP == "snn_lodo_va_smoke_throwaway_h106"
    assert OUT.name == EXP and "smoke_throwaway" not in OUT.name
    assert OUT == (REPO / "outputs/pamap2/experiments" / EXP).resolve()
    BOOTSTRAP_REPORT["checks"]["out_dir_for"] = "PASS"
    BOOTSTRAP_REPORT["OUT"] = str(OUT)
    BOOTSTRAP_REPORT["EXP"] = EXP
    print("OUT(from out_dir_for)", OUT, flush=True)

    if IN_COLAB:
        from google.colab import drive

        drive_root = Path("/content/drive/MyDrive")
        if not drive_root.is_dir():
            drive.mount("/content/drive")
        assert drive_root.is_dir(), "Google Drive mount failed"
        DRIVE = (drive_root / drive_root_name(VARIANT)).resolve()
        DRIVE.mkdir(parents=True, exist_ok=True)
        BOOTSTRAP_REPORT["checks"]["drive_mount"] = "PASS"
    else:
        DRIVE = (CONTENT / "fake_drive" / drive_root_name(VARIANT)).resolve()
        DRIVE.mkdir(parents=True, exist_ok=True)
        BOOTSTRAP_REPORT["checks"]["drive_mount"] = "NOT_TESTED_LOCAL_STANDIN"
    assert DRIVE.name == "pamap2_snn_lodo_va"
    print("DRIVE", DRIVE, flush=True)

    CANONICAL_INIT_SOURCE = (
        REPO
        / "outputs/pamap2/colab_cuda_two_arm_training/canonical_init"
        / "mac_control_seed0_untrained_state_dict.pt"
    ).resolve()
    PROTO = (REPO / "data/raw/pamap2/PAMAP2_Dataset/Protocol").resolve()
    assert CANONICAL_INIT_SOURCE.is_file()
    assert PROTO.is_dir()
    FOLD_RECOVERY = None  # SEPARATE from CANONICAL_INIT_SOURCE

    # Real recovery inspection (repository logic; never trains)
    from crossaxial_snn.colab_drive_mirror import sha256_file
    from crossaxial_snn.init_reproducibility import (
        MAC_CONTROL_INIT_FINGERPRINT,
        load_canonical_init_payload,
    )
    from scripts.pamap2_lodo_common import MAN_SHA as _MAN_SHA
    from scripts.pamap2_lodo_common import SCHED_SHA as _SCHED_SHA
    from scripts.pamap2_lodo_common import build_fold
    from scripts.run_pamap2_snn_full_eligible_raw_pass3_unweighted import (
        discover_drive_recovery_step,
    )

    payload = load_canonical_init_payload(CANONICAL_INIT_SOURCE)
    assert payload["init_fingerprint"] == MAC_CONTROL_INIT_FINGERPRINT
    fold = build_fold(HOLDOUT)
    assert fold["n_train"] == 1402 and fold["n_val"] == 292
    assert fold["schedule_sha256"] == _SCHED_SHA and fold["manifest_sha256"] == _MAN_SHA
    assert not any(int(s["subject_id"]) == 106 for s in fold["train_steps"])
    assert all(int(s["subject_id"]) == 106 for s in fold["val_steps"])

    # Refuse accidental E0–E3 / smoke mix-ins (paths and experiment ids).
    e0_e3_markers = (
        "snn_multisubject_full_eligible",
        "/E0",
        "/E1",
        "/E2",
        "/E3",
        "pass2",
        "pass3_invfreq",
        "pass3_unweighted",
        "eval105_prep",
    )
    smoke_out = out_dir_for(VARIANT, HOLDOUT, smoke=True).resolve()
    assert smoke_out != OUT
    assert "smoke_throwaway" in smoke_out.name and "smoke_throwaway" not in OUT.name
    for marker in e0_e3_markers:
        if marker in str(OUT) or marker in str(CANONICAL_INIT_SOURCE):
            raise SystemExit(f"refusing E0–E3 / sealed path marker {marker!r}")
    assert "mac_control_seed0_untrained_state_dict.pt" in CANONICAL_INIT_SOURCE.name
    BOOTSTRAP_REPORT["checks"]["refuse_e0_e3_and_smoke_mix"] = "PASS"

    arm = DRIVE / EXP
    drive_ckpt = arm / "checkpoint_last.pt"
    side = arm / "RESUME_SIDECAR.json"
    recovery_step = discover_drive_recovery_step(DRIVE, EXP)
    recovery_status = {
        "experiment_id": EXP,
        "out_root": str(OUT),
        "drive_arm": str(arm),
        "drive_recovery_step": recovery_step,
        "drive_checkpoint_last": drive_ckpt.is_file(),
        "drive_sidecar": side.is_file(),
        "local_checkpoint_last": (OUT / "checkpoint_last.pt").is_file(),
        "smoke_out_separate": str(smoke_out),
        "canonical_init_is_untrained_mac_control": True,
    }
    if drive_ckpt.is_file() or side.is_file():
        if not (drive_ckpt.is_file() and side.is_file()):
            raise SystemExit("incomplete Drive recovery pair; preserve files; do not authorize")
        side_j = json.loads(side.read_text())
        if side_j.get("experiment_id") not in (None, EXP):
            raise SystemExit(
                f"Drive sidecar experiment_id {side_j.get('experiment_id')!r} "
                f"!= {EXP}; refusing E0–E3/smoke mix"
            )
        if bool(side_j.get("smoke")):
            raise SystemExit("Drive sidecar marks smoke=True; refusing mix into full fold")
        digest_ckpt = sha256_file(drive_ckpt)
        recovery_status["drive_sha_ok"] = digest_ckpt == side_j.get("checkpoint_sha256")
        if not recovery_status["drive_sha_ok"]:
            raise SystemExit("Drive recovery SHA mismatch — fail closed; preserve files")
        for marker in e0_e3_markers:
            if marker in str(drive_ckpt.resolve()):
                raise SystemExit(f"refusing Drive recovery under E0–E3 marker {marker!r}")
        FOLD_RECOVERY = drive_ckpt
        assert CANONICAL_INIT_SOURCE != FOLD_RECOVERY
    if recovery_step is not None and int(recovery_step) > 0:
        recovery_status["launch_mode_if_authorized"] = "RESUME_FROM_H106_FOLD_RECOVERY"
    else:
        recovery_status["launch_mode_if_authorized"] = "FRESH_FROM_CANONICAL"
    BOOTSTRAP_REPORT["recovery"] = recovery_status
    BOOTSTRAP_REPORT["checks"]["h106_recovery_inspect"] = "PASS"
    print(json.dumps(recovery_status, indent=2), flush=True)

    # Audited preflight (still no training)
    preflight = REPO / "scripts/preflight_pamap2_lodo_va_h106_pilot.py"
    report = REPO / "outputs/pamap2/colab_lodo/VA_H106_PILOT_PREFLIGHT.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(preflight.relative_to(REPO)),
        "--protocol-root",
        str(PROTO),
        "--canonical-init",
        str(CANONICAL_INIT_SOURCE),
        "--drive-mirror-root",
        str(DRIVE),
        "--device",
        "cpu",
        "--report-out",
        str(report),
    ]
    print("PREFLIGHT_CMD", " ".join(cmd), flush=True)
    res = subprocess.run(
        cmd, cwd=str(REPO), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    print(res.stdout, flush=True)
    assert res.returncode == 0, "preflight failed — do not authorize"
    pre = json.loads(report.read_text())
    assert pre.get("launch_executed") is False
    BOOTSTRAP_REPORT["checks"]["preflight"] = "PASS"
    BOOTSTRAP_REPORT["preflight_authorize_ready"] = pre.get("authorize_ready")
    BOOTSTRAP_REPORT["checks"]["full_fold_training_disabled"] = (
        "PASS" if AUTHORIZATION == "" else "FAIL"
    )
    assert AUTHORIZATION == "", "Cell 1 must keep AUTHORIZATION blank"

    report_out = REPO / "outputs/pamap2/colab_lodo/VA_H106_BOOTSTRAP_CELL1_REPORT.json"
    report_out.write_text(json.dumps(BOOTSTRAP_REPORT, indent=2) + "\n")
    print("BOOTSTRAP CELL1 COMPLETE", flush=True)
    print(json.dumps(BOOTSTRAP_REPORT["checks"], indent=2), flush=True)
    print("full LODO fold not launched — AUTHORIZATION blank", flush=True)
except Exception:
    traceback.print_exc()
    raise
'''

MD0 = f"""# PAMAP2 LODO pilot — V_A / H106 (`{DEPLOYMENT_VERSION}`)

**Self-contained from a clean Colab runtime.** Upload BOTH to `/content/` (or set `CROSSAXIAL_CONTENT_ROOT`):

- `pamap2_lodo_bundle.tar.gz`
- `BUNDLE_MANIFEST.json`

Shared deployment version: **`{DEPLOYMENT_VERSION}`** (notebook + manifest + bundle + `BUNDLE_SOURCE_IDENTITY.json` must match).

**Cell 1 alone** locates the bundle, verifies SHAs and source identity, safe-extracts (rejects traversal / symlinks / hardlinks / specials / stale / mismatch), verifies scripts/data/locks, installs pinned deps, checks CUDA, mounts Drive (Colab), inspects H106 recovery via repository `discover_drive_recovery_step` / `out_dir_for`, refuses E0–E3 and smoke mix-ins, runs audited preflight, and keeps full-fold training disabled.

One controlled full fold only after a **separate** explicit authorization cell. Not V_B. Not six-fold aggregate. **Not** a resume from any E0–E3 checkpoint.
"""

LAUNCH = r'''# Cell 2 — AUTHORIZED LAUNCH ONLY (separate explicit action). Default disabled.
# Live-streams runner stdout; writes durable TRAIN_PROGRESS_STATUS.json + LIVE_TRAINING_LOG.txt.
# Resumes only SHA-verified H106 fold recovery — never E0–E3 / smoke checkpoints.
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

AUTHORIZATION = ""  # set to I_APPROVE_LODO_FULL_FOLD only after Cell 1 PASS

try:
    preview = [
        sys.executable,
        "-u",
        "scripts/run_pamap2_snn_lodo_fold.py",
        "--variant",
        "V_A",
        "--holdout",
        "106",
        "--device",
        "cuda",
        "--protocol-root",
        str(PROTO),
        "--out-root",
        str(OUT),
        "--drive-mirror-root",
        str(DRIVE),
        "--canonical-init",
        str(CANONICAL_INIT_SOURCE),
        "--i-approve-launch",
    ]
    if AUTHORIZATION != "I_APPROVE_LODO_FULL_FOLD":
        print("full LODO fold not launched — AUTHORIZATION blank", flush=True)
        print(" ".join(preview), flush=True)
    else:
        assert EXP == "snn_lodo_va_h106", EXP
        assert OUT.name == EXP and "smoke_throwaway" not in OUT.name
        assert "mac_control_seed0_untrained_state_dict.pt" in Path(CANONICAL_INIT_SOURCE).name
        for marker in (
            "snn_multisubject_full_eligible",
            "pass2",
            "pass3_invfreq",
            "pass3_unweighted",
            "eval105_prep",
        ):
            if marker in str(OUT) or marker in str(CANONICAL_INIT_SOURCE):
                raise SystemExit(f"refusing E0–E3 path marker {marker!r}")
        smoke_out = out_dir_for(VARIANT, HOLDOUT, smoke=True).resolve()
        if (smoke_out / "checkpoint_last.pt").is_file() and OUT.resolve() == smoke_out:
            raise SystemExit("refusing to launch full fold into smoke_throwaway out-root")
        arm = DRIVE / EXP
        drive_ckpt = arm / "checkpoint_last.pt"
        side = arm / "RESUME_SIDECAR.json"
        if drive_ckpt.is_file() or side.is_file():
            from crossaxial_snn.colab_drive_mirror import sha256_file

            if not (drive_ckpt.is_file() and side.is_file()):
                raise SystemExit("incomplete recovery pair — abort")
            side_j = json.loads(side.read_text())
            if side_j.get("experiment_id") not in (None, EXP):
                raise SystemExit("Drive sidecar experiment_id mismatch — abort")
            if bool(side_j.get("smoke")):
                raise SystemExit("refusing smoke Drive sidecar for full fold")
            if sha256_file(drive_ckpt) != side_j.get("checkpoint_sha256"):
                raise SystemExit("Drive SHA mismatch — abort; preserve files")
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            [str(REPO / "src"), str(REPO), env.get("PYTHONPATH", "")]
        )
        env["PYTHONUNBUFFERED"] = "1"
        OUT.mkdir(parents=True, exist_ok=True)
        log_path = OUT / "LIVE_TRAINING_LOG.txt"
        progress_path = OUT / "TRAIN_PROGRESS_STATUS.json"
        print("START V_A/H106 FULL FOLD PILOT (live stream)", flush=True)
        print("LIVE_LOG", log_path, flush=True)
        print("PROGRESS", progress_path, flush=True)
        proc = subprocess.Popen(
            preview,
            cwd=str(REPO),
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
        )
        assert proc.stdout is not None
        t_start = time.time()
        with log_path.open("w", encoding="utf-8") as log_fh:
            progress_path.write_text(
                json.dumps(
                    {
                        "status": "RUNNING",
                        "experiment_id": EXP,
                        "pid": proc.pid,
                        "started_unix": t_start,
                        "authorization": "I_APPROVE_LODO_FULL_FOLD",
                        "canonical_init": str(CANONICAL_INIT_SOURCE),
                        "out_root": str(OUT),
                    },
                    indent=2,
                )
                + "\n"
            )
            for line in proc.stdout:
                print(line, end="", flush=True)
                log_fh.write(line)
                log_fh.flush()
                progress_path.write_text(
                    json.dumps(
                        {
                            "status": "RUNNING",
                            "experiment_id": EXP,
                            "pid": proc.pid,
                            "started_unix": t_start,
                            "elapsed_s": time.time() - t_start,
                            "last_log_line": line.rstrip()[:500],
                            "out_root": str(OUT),
                        },
                        indent=2,
                    )
                    + "\n"
                )
        rc = proc.wait()
        final_status = "COMPLETE" if rc == 0 else "FAILED"
        progress_path.write_text(
            json.dumps(
                {
                    "status": final_status,
                    "experiment_id": EXP,
                    "pid": proc.pid,
                    "started_unix": t_start,
                    "elapsed_s": time.time() - t_start,
                    "returncode": rc,
                    "out_root": str(OUT),
                    "train_status_path": str(OUT / "TRAIN_STATUS.json"),
                },
                indent=2,
            )
            + "\n"
        )
        if rc != 0:
            raise RuntimeError(f"pilot failed exit={rc}")
        print("V_A/H106 FULL FOLD PILOT EXIT 0", flush=True)
except Exception:
    traceback.print_exc()
    raise
'''

EVAL = r'''# Cell 3 — Eval template (disabled until COMPLETE + separate approval).
# Requires --checkpoint (final durable) + --i-approve-eval.
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

APPROVE_EVAL = ""  # set to I_APPROVE_LODO_EVAL only after fold COMPLETE

try:
    status_path = OUT / "TRAIN_STATUS.json"
    if APPROVE_EVAL != "I_APPROVE_LODO_EVAL":
        print("eval not launched — APPROVE_EVAL blank", flush=True)
    elif not status_path.is_file():
        raise SystemExit("TRAIN_STATUS.json missing — fold not COMPLETE")
    else:
        status = json.loads(status_path.read_text())
        if status.get("status") != "COMPLETE":
            raise SystemExit(f"refusing eval; status={status.get('status')}")
        target = int(status.get("n_total_scheduled_train") or TARGET)
        assert target == 1402
        ckpt_step = OUT / f"checkpoint_step_{target}.pt"
        ckpt_last = OUT / "checkpoint_last.pt"
        if ckpt_step.is_file():
            ckpt = ckpt_step
        elif ckpt_last.is_file():
            ckpt = ckpt_last
        else:
            raise SystemExit(
                f"missing final checkpoint under {OUT} "
                f"(expected checkpoint_step_{target}.pt or checkpoint_last.pt)"
            )
        print("EVAL_CHECKPOINT", ckpt, flush=True)
        cmd = [
            sys.executable,
            "-u",
            "scripts/eval_pamap2_snn_lodo_fold.py",
            "--variant",
            "V_A",
            "--holdout",
            "106",
            "--checkpoint",
            str(ckpt),
            "--protocol-root",
            str(PROTO),
            "--device",
            "cuda",
            "--i-approve-eval",
        ]
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            [str(REPO / "src"), str(REPO), env.get("PYTHONPATH", "")]
        )
        result = subprocess.run(
            cmd, cwd=str(REPO), env=env, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        print(result.stdout, flush=True)
        if result.returncode != 0:
            raise RuntimeError(f"eval failed exit={result.returncode}")
        print("EVAL COMPLETE", flush=True)
except Exception:
    traceback.print_exc()
    raise
'''


def _src(text: str) -> list[str]:
    if not text.endswith("\n"):
        text += "\n"
    return text.splitlines(keepends=True)


def main() -> int:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
            "crossaxial_snn": {
                "notebook_id": "pamap2_colab_lodo_va_h106_pilot",
                "notebook_version": DEPLOYMENT_VERSION,
                "deployment_version": DEPLOYMENT_VERSION,
                "scope": "V_A holdout 106 full fold only",
                "full_fold_authorized_default": False,
                "not_six_fold_aggregate": True,
                "self_contained_bootstrap": True,
                "first_cell_full_bootstrap": True,
            },
        },
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": _src(MD0)},
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": _src(CELL1),
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": _src(
                    "## Separately authorized launch (V_A / H106 only)\n\n"
                    "Default **disabled**. Set `AUTHORIZATION = \"I_APPROVE_LODO_FULL_FOLD\"` "
                    "only after Cell 1 PASS.\n"
                ),
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": _src(LAUNCH),
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": _src("## Post-complete evaluation (after COMPLETE only)\n"),
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": _src(EVAL),
            },
        ],
    }
    NB.write_text(json.dumps(nb, indent=2) + "\n")
    print("wrote", NB)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
