#!/usr/bin/env python3
"""Empty-staging local bootstrap test for V_A/H106 pilot Cell 1.

Simulates a clean Colab /content tree. Does NOT claim ACTUAL COLAB PASS.
Does NOT launch full-fold training.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
UPLOAD = _REPO / "outputs/pamap2/colab_lodo/colab_upload"
BUNDLE = UPLOAD / "pamap2_lodo_bundle.tar.gz"
MANIFEST = UPLOAD / "BUNDLE_MANIFEST.json"
PILOT_NB = _REPO / "notebooks/pamap2_colab_lodo_va_h106_pilot.ipynb"
REPORT = _REPO / "outputs/pamap2/colab_lodo/VA_H106_LOCAL_BOOTSTRAP_TEST.json"
DEPLOYMENT_VERSION = "lodo_va_h106_pilot_bootstrap_v4"


def main() -> int:
    gates: list[dict] = []
    nb = json.loads(PILOT_NB.read_text())
    meta = nb["metadata"]["crossaxial_snn"]
    text = "\n".join("".join(c.get("source") or []) for c in nb["cells"])
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    cell1 = "".join(code_cells[0].get("source") or [])

    def gate(name: str, ok: bool, detail: str = "") -> None:
        gates.append({"name": name, "pass": bool(ok), "detail": detail})

    gate("notebook_deployment_version", meta.get("deployment_version") == DEPLOYMENT_VERSION, str(meta.get("deployment_version")))
    gate("notebook_version", meta.get("notebook_version") == DEPLOYMENT_VERSION, str(meta.get("notebook_version")))
    gate("self_contained_bootstrap", meta.get("self_contained_bootstrap") is True)
    gate("first_cell_full_bootstrap", meta.get("first_cell_full_bootstrap") is True)
    gate("cell1_locates_bundle", "BUNDLE_CANDIDATES" in cell1 and "LOCATED_BUNDLE" in cell1)
    gate("cell1_manifest_content_sha", "manifest_content_sha256" in cell1)
    gate("cell1_bundle_sha", "bundle_sha256" in cell1 and "BUNDLE SHA OK" in cell1)
    gate("cell1_source_identity", "BUNDLE_SOURCE_IDENTITY.json" in cell1)
    gate("cell1_stale_reject", "STALE/MISMATCHED" in cell1 and "shutil.rmtree" in cell1)
    gate("cell1_path_traversal", "path traversal" in cell1)
    gate("cell1_reject_symlink_hardlink", "symlink/hardlink rejected" in cell1)
    gate("cell1_reject_special_files", "special file rejected" in cell1)
    gate("cell1_extract_member_by_member", "tar.extract(m, path=content)" in cell1)
    gate("cell1_install_deps", "pip" in cell1 and "requirements-colab.txt" in cell1)
    gate("cell1_cuda_check", "torch.cuda.is_available" in cell1)
    gate("cell1_drive_mount", "drive.mount" in cell1)
    gate("cell1_recovery", "discover_drive_recovery_step" in cell1)
    gate("cell1_refuse_e0_e3", "refuse_e0_e3_and_smoke_mix" in cell1 or "refusing E0" in cell1)
    gate("cell1_preflight", "preflight_pamap2_lodo_va_h106_pilot.py" in cell1)
    gate("cell1_out_dir_for", "out_dir_for" in cell1)
    gate("auth_blank_in_cell1", 'AUTHORIZATION = ""' in cell1)
    gate("auth_blank_in_launch_cell", 'AUTHORIZATION = ""' in text)
    gate("no_auto_launch_in_cell1", "--i-approve-launch" not in cell1)
    gate("cell2_live_stream", "LIVE_TRAINING_LOG.txt" in text and "TRAIN_PROGRESS_STATUS.json" in text)
    gate("cell2_popen_stream", "subprocess.Popen" in text and "for line in proc.stdout" in text)

    man = json.loads(MANIFEST.read_text())
    gate("manifest_deployment_version", man.get("deployment_version") == DEPLOYMENT_VERSION, str(man.get("deployment_version")))
    gate("manifest_has_content_sha", bool(man.get("manifest_content_sha256")))
    gate("manifest_has_source_identity", man.get("source_identity", {}).get("deployment_version") == DEPLOYMENT_VERSION)
    import hashlib

    h = hashlib.sha256()
    with BUNDLE.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    gate("bundle_sha_matches_manifest", digest == man["bundle_sha256"], digest)

    body = {k: v for k, v in man.items() if k != "manifest_content_sha256"}
    recomputed = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    gate("manifest_content_sha_recomputes", recomputed == man["manifest_content_sha256"], recomputed)

    with tempfile.TemporaryDirectory(prefix="lodo_bootstrap_staging_") as tmp:
        content = Path(tmp) / "content"
        content.mkdir()
        shutil.copy2(BUNDLE, content / "pamap2_lodo_bundle.tar.gz")
        shutil.copy2(MANIFEST, content / "BUNDLE_MANIFEST.json")
        assert not (content / "crossaxial-snn").exists()
        gate("staging_starts_empty_no_repo", not (content / "crossaxial-snn").exists())

        env = os.environ.copy()
        env["CROSSAXIAL_CONTENT_ROOT"] = str(content)
        env["OMP_NUM_THREADS"] = "1"
        # Execute Cell 1 source under empty staging (same semantics as Colab Cell 1).
        cell1_path = content / "_cell1_bootstrap.py"
        cell1_path.write_text(cell1)
        proc = subprocess.run(
            [sys.executable, str(cell1_path)],
            cwd=str(content),
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        gate(
            "clean_staging_cell1_end_to_end",
            proc.returncode == 0,
            proc.stdout[-6000:],
        )
        if proc.returncode == 0:
            report_path = (
                content
                / "crossaxial-snn"
                / "outputs/pamap2/colab_lodo/VA_H106_BOOTSTRAP_CELL1_REPORT.json"
            )
            gate("bootstrap_report_written", report_path.is_file(), str(report_path))
            if report_path.is_file():
                rep = json.loads(report_path.read_text())
                checks = rep.get("checks", {})
                for key in (
                    "bundle_sha256",
                    "manifest_content_sha256",
                    "source_identity_pre_extract",
                    "required_scripts_data_locks",
                    "pinned_deps",
                    "out_dir_for",
                    "h106_recovery_inspect",
                    "preflight",
                    "full_fold_training_disabled",
                ):
                    gate(f"report_check_{key}", checks.get(key) in {"PASS", "PASS_EXISTING_MATCH", "PASS_REMOVED_STALE", "PASS_ABSENT", "NOT_TESTED_LOCAL_NO_CUDA", "NOT_TESTED_LOCAL_STANDIN"}, str(checks.get(key)))
                gate("out_is_snn_lodo_va_h106", Path(rep.get("OUT", "")).name == "snn_lodo_va_h106", str(rep.get("OUT")))
                gate("launch_not_executed", "full LODO fold not launched" in proc.stdout)
            # Stale-tree rejection: corrupt identity and re-run should remove+reextract
            ident = content / "crossaxial-snn" / "BUNDLE_SOURCE_IDENTITY.json"
            bad = json.loads(ident.read_text())
            bad["deployment_version"] = "STALE_CORRUPT"
            ident.write_text(json.dumps(bad) + "\n")
            proc2 = subprocess.run(
                [sys.executable, str(cell1_path)],
                cwd=str(content),
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            gate(
                "stale_tree_rejected_and_recovered",
                proc2.returncode == 0 and "STALE/MISMATCHED" in proc2.stdout,
                proc2.stdout[-2500:],
            )
        else:
            print(proc.stdout)

    overall = all(g["pass"] for g in gates)
    payload = {
        "role": "va_h106_local_bootstrap_test",
        "deployment_version": DEPLOYMENT_VERSION,
        "local_bootstrap_status": "PASS" if overall else "FAIL",
        "actual_colab_status": "NOT_TESTED",
        "launch_executed": False,
        "bundle_sha256": digest,
        "gates": gates,
        "failed_gates": [g["name"] for g in gates if not g["pass"]],
        "commands": [
            f"python {Path(__file__).relative_to(_REPO)}",
            "CROSSAXIAL_CONTENT_ROOT=<empty_staging> python _cell1_bootstrap.py",
        ],
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({k: payload[k] for k in payload if k != "gates"}, indent=2))
    if not overall:
        print("FAILED", payload["failed_gates"])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
