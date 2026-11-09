"""Notebook guards for honest LODO Colab package."""

from __future__ import annotations

import json
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / "notebooks/pamap2_colab_lodo.ipynb"


def _nb_text() -> str:
    nb = json.loads(NB.read_text())
    return "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])


def test_lodo_notebook_keeps_launch_disabled_and_separates_source_recovery():
    text = _nb_text()
    assert 'AUTHORIZATION = ""' in text
    assert "I_APPROVE_LODO_FULL_FOLD" in text
    assert "CANONICAL_INIT_SOURCE" in text
    assert "FOLD_RECOVERY" in text
    assert "Never overwrite" in text or "SEPARATE variables" in text
    assert "pamap2_snn_lodo_va" in text and "pamap2_snn_lodo_vb" in text
    assert "subject102" not in text.lower() or "sealed" in text.lower()


def test_lodo_notebook_uses_exact_runner_smoke_paths():
    text = _nb_text()
    nb = json.loads(NB.read_text())
    assert nb["metadata"]["crossaxial_snn"]["notebook_version"] == "deploy_20261108_v1"
    assert "out_dir_for" in text
    assert "snn_lodo_va_smoke_throwaway_h106" in text
    assert "snn_lodo_vb_smoke_throwaway_h106" in text
    assert "snn_lodo_v_a_smoke_throwaway" not in text
    assert "snn_lodo_v_b_smoke_throwaway" not in text
    assert "--smoke-updates" in text
    assert 'str(SMOKE_UPDATES)' in text or '"10"' in text or "'10'" in text
    assert "--i-approve-launch\" not in cmd" in text or "'--i-approve-launch' not in cmd" in text
    assert "traceback.print_exc()" in text
    assert "full LODO fold not launched" in text
    # Absolute out-root must be passed (runner resolve equality).
    assert 'str(out)' in text
    assert "relative_to" not in text


def test_lodo_va_h106_pilot_is_self_contained_bootstrap():
    path = Path(__file__).resolve().parents[1] / "notebooks/pamap2_colab_lodo_va_h106_pilot.ipynb"
    nb = json.loads(path.read_text())
    meta = nb["metadata"]["crossaxial_snn"]
    text = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    cell1 = "".join(code_cells[0].get("source", []))
    assert meta["deployment_version"] == "lodo_va_h106_pilot_bootstrap_v4"
    assert meta["notebook_version"] == "lodo_va_h106_pilot_bootstrap_v4"
    assert meta.get("self_contained_bootstrap") is True
    assert meta.get("first_cell_full_bootstrap") is True
    assert 'AUTHORIZATION = ""' in text
    assert "pamap2_lodo_bundle.tar.gz" in text
    assert "deployment_version" in text
    assert "preflight_pamap2_lodo_va_h106_pilot.py" in text
    assert "manifest_content_sha256" in cell1
    assert "BUNDLE_SOURCE_IDENTITY.json" in cell1
    assert "discover_drive_recovery_step" in cell1
    assert "out_dir_for" in cell1
    assert "STALE/MISMATCHED" in cell1
    assert "symlink/hardlink rejected" in cell1
    assert "special file rejected" in cell1
    assert "--i-approve-launch" not in cell1
    assert "snn_lodo_va_h106" in text
    assert "snn_lodo_v_a" not in text
    assert "I_APPROVE_LODO_FULL_FOLD" in text
    assert "LIVE_TRAINING_LOG.txt" in text
    assert "TRAIN_PROGRESS_STATUS.json" in text
    assert "subprocess.Popen" in text
    assert "refusing E0" in text or "refuse_e0_e3" in text
