"""PAMAP2 loader tests (synthetic fixtures + optional real Protocol root)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from crossaxial_snn.datasets.pamap2 import (
    ABHISHEK_ACTIVITY_IDS,
    ENCODER_ACCEL_UNITS,
    N_COLUMNS,
    PROTOCOL_ACTIVITY_IDS,
    RAW_ACCEL_UNITS,
    STANDARD_GRAVITY_MS2,
    Pamap2LoadError,
    Pamap2SensorSpec,
    list_protocol_subject_files,
    load_pamap2_protocol,
    load_subject_dat,
    ms2_to_g,
    resolve_pamap2_root,
)

REPO = Path(__file__).resolve().parents[1]
REAL_ROOT = REPO / "data" / "raw" / "pamap2" / "PAMAP2_Dataset"


def _write_subject(path: Path, n: int = 2500) -> None:
    """Synthetic .dat with accel in m/s² (PAMAP2 raw convention)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    hz = 100.0
    rows = []
    # ~0.1, -0.2, 0.9 g expressed as m/s²
    ax, ay, az = 0.1 * STANDARD_GRAVITY_MS2, -0.2 * STANDARD_GRAVITY_MS2, 0.9 * STANDARD_GRAVITY_MS2
    for i in range(n):
        t = i / hz
        activity = 0 if i < 200 else 4
        cols = [0.0] * N_COLUMNS
        cols[0] = t
        cols[1] = float(activity)
        # Hand ±16 g (mainline default cols 4–6); also fill chest for legacy reads.
        cols[4], cols[5], cols[6] = ax, ay, az
        cols[21], cols[22], cols[23] = ax, ay, az
        if 1200 <= i < 1220:
            cols[4] = np.nan
            cols[21] = np.nan
        rows.append(cols)
    np.savetxt(path, np.asarray(rows, dtype=np.float64), fmt="%.6f")


def test_sensor_columns_hand_default_acc16():
    assert Pamap2SensorSpec().xyz_columns() == (4, 5, 6)
    assert Pamap2SensorSpec().location == "hand"
    assert Pamap2SensorSpec(location="chest", stream="acc16").xyz_columns() == (21, 22, 23)
    assert Pamap2SensorSpec(location="chest", stream="acc6").xyz_columns() == (24, 25, 26)


def test_abhishek_activity_keep_is_eight_classes():
    assert ABHISHEK_ACTIVITY_IDS == (1, 2, 3, 4, 12, 13, 16, 17)
    assert len(ABHISHEK_ACTIVITY_IDS) == 8
    assert set(ABHISHEK_ACTIVITY_IDS).issubset(set(PROTOCOL_ACTIVITY_IDS))


def test_ms2_to_g_hand_checked():
    # 9.80665 m/s² → 1 g; vector scales linearly.
    assert abs(float(ms2_to_g(STANDARD_GRAVITY_MS2)) - 1.0) < 1e-12
    got = ms2_to_g(np.array([[0.0, STANDARD_GRAVITY_MS2, 2 * STANDARD_GRAVITY_MS2]]))
    assert np.allclose(got, [[0.0, 1.0, 2.0]])


def test_resolve_missing_root(tmp_path: Path):
    with pytest.raises(Pamap2LoadError):
        resolve_pamap2_root(tmp_path)


def test_synthetic_protocol_windows_converts_to_g(tmp_path: Path):
    root = tmp_path / "PAMAP2_Dataset"
    _write_subject(root / "Protocol" / "subject101.dat")
    dataset = load_pamap2_protocol(
        root,
        window_s=10.0,
        hop_s=5.0,
        activity_ids=ABHISHEK_ACTIVITY_IDS,
    )
    assert dataset.sensor.location == "hand"
    assert dataset.sensor.stream == "acc16"
    assert dataset.sensor.units == ENCODER_ACCEL_UNITS
    assert dataset.raw_accel_units == RAW_ACCEL_UNITS
    assert dataset.standard_gravity_ms2 == STANDARD_GRAVITY_MS2
    assert set(dataset.label_to_index) == set(ABHISHEK_ACTIVITY_IDS)
    assert len(dataset.recordings) == 1
    assert dataset.recordings[0].subject_id == 101
    assert len(dataset.windows) >= 1
    for w in dataset.windows:
        assert w.activity_id == 4
        assert w.class_index == dataset.label_to_index[4]
        assert np.isfinite(w.acceleration_g).all()
        assert w.acceleration_g.shape[1] == 3
        # Converted from fixture m/s² values → ~0.1, -0.2, 0.9 g
        assert np.allclose(w.acceleration_g[0], [0.1, -0.2, 0.9], atol=1e-5)
        assert w.raw_accel_units == RAW_ACCEL_UNITS
    report = dataset.window_report_by_subject[101]
    assert (
        report.rejected_nan >= 1
        or report.rejected_transient >= 1
        or report.rejected_mixed_label >= 1
    )


@pytest.mark.skipif(not REAL_ROOT.is_dir(), reason="PAMAP2 Protocol data not extracted")
def test_real_protocol_lists_nine_subjects_and_resting_near_one_g():
    files = list_protocol_subject_files(REAL_ROOT)
    assert len(files) == 9
    rec = load_subject_dat(files[0], sensor=Pamap2SensorSpec())
    assert rec.acceleration_g.shape[1] == 3
    assert rec.timestamps_s.ndim == 1
    assert rec.raw_accel_units == RAW_ACCEL_UNITS
    # Lying (activity 1): after conversion, |a| should be near 1 g.
    lying = rec.acceleration_g[rec.activity_ids == 1]
    lying = lying[np.isfinite(lying).all(axis=1)]
    assert lying.shape[0] > 100
    mag = np.linalg.norm(lying[:400], axis=1)
    median_g = float(np.median(mag))
    assert 0.85 < median_g < 1.15, f"expected ~1 g after conversion; got {median_g}"
