"""Loader tests for official UCI HAR total-acceleration windows.

Fixtures mimic the released text files. They are not the UCI archive.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from crossaxial_snn.uci_har import (
    ACTIVITY_NAMES,
    SAMPLE_RATE_HZ,
    SIGNAL_NAME,
    UNITS,
    WINDOW_SAMPLES,
    UciHarReadError,
    load_uci_har,
)


def _write_rows(path: Path, rows: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _signal_row(value: float, width: int = WINDOW_SAMPLES) -> str:
    return " ".join(f"{value:.6f}" for _ in range(width))


def _activity_labels(root: Path) -> None:
    lines = [f"{label} {name}" for label, name in ACTIVITY_NAMES.items()]
    _write_rows(root / "activity_labels.txt", lines)


def _write_release(root: Path) -> None:
    """Two donor-train windows and two donor-test windows.

    Subject 30 appears in both donor directories so a later split can
    regroup that person without treating the directory as the fold.
    """
    _activity_labels(root)
    train_x = [_signal_row(0.10), _signal_row(-0.50)]
    train_y = [_signal_row(0.20), _signal_row(0.00)]
    train_z = [_signal_row(0.30), _signal_row(1.00)]
    test_x = [_signal_row(0.40), _signal_row(0.00)]
    test_y = [_signal_row(-0.10), _signal_row(1.00)]
    test_z = [_signal_row(0.70), _signal_row(-1.00)]
    signals = root / "train" / "Inertial Signals"
    _write_rows(signals / "total_acc_x_train.txt", train_x)
    _write_rows(signals / "total_acc_y_train.txt", train_y)
    _write_rows(signals / "total_acc_z_train.txt", train_z)
    _write_rows(root / "train" / "y_train.txt", ["1", "6"])
    _write_rows(root / "train" / "subject_train.txt", ["30", "2"])
    signals = root / "test" / "Inertial Signals"
    _write_rows(signals / "total_acc_x_test.txt", test_x)
    _write_rows(signals / "total_acc_y_test.txt", test_y)
    _write_rows(signals / "total_acc_z_test.txt", test_z)
    _write_rows(root / "test" / "y_test.txt", ["3", "4"])
    _write_rows(root / "test" / "subject_test.txt", ["30", "1"])
    # Decoys. The loader must not read these.
    _write_rows(
        root / "train" / "Inertial Signals" / "body_acc_x_train.txt",
        [_signal_row(9.0), _signal_row(9.0)],
    )
    _write_rows(
        root / "train" / "X_train.txt",
        [" ".join(["9"] * 561), " ".join(["9"] * 561)],
    )


def test_load_preserves_total_acc_windows_labels_and_subjects(tmp_path: Path) -> None:
    _write_release(tmp_path)
    loaded = load_uci_har(tmp_path)

    assert SIGNAL_NAME == "total_acc"
    assert UNITS == "g"
    assert SAMPLE_RATE_HZ == 50
    assert loaded.acceleration_g.shape == (4, WINDOW_SAMPLES, 3)
    assert loaded.acceleration_g.dtype == np.float64
    assert np.all(loaded.acceleration_g[0, :, 0] == pytest.approx(0.10))
    assert np.all(loaded.acceleration_g[0, :, 1] == pytest.approx(0.20))
    assert np.all(loaded.acceleration_g[0, :, 2] == pytest.approx(0.30))
    assert np.all(loaded.acceleration_g[1, :, 0] == pytest.approx(-0.50))
    assert np.all(loaded.acceleration_g[1, :, 2] == pytest.approx(1.00))
    assert np.all(loaded.acceleration_g[2, :, 0] == pytest.approx(0.40))
    assert np.all(loaded.acceleration_g[3, :, 1] == pytest.approx(1.00))
    assert loaded.activity_id.tolist() == [1, 6, 3, 4]
    assert loaded.subject_id.tolist() == [30, 2, 30, 1]
    assert loaded.source_partition.tolist() == ["train", "train", "test", "test"]
    assert loaded.activity_names == ACTIVITY_NAMES
    assert set(loaded.activity_names) == {1, 2, 3, 4, 5, 6}


def test_donor_directories_are_stored_as_partitions(tmp_path: Path) -> None:
    _write_release(tmp_path)
    loaded = load_uci_har(tmp_path)
    donor_test = loaded.source_partition == "test"
    assert loaded.subject_id[donor_test].tolist() == [30, 1]
    assert "evaluation_fold" not in loaded.__dataclass_fields__


def test_rejects_nonfinite_total_acc(tmp_path: Path) -> None:
    _write_release(tmp_path)
    path = tmp_path / "train" / "Inertial Signals" / "total_acc_x_train.txt"
    path.write_text(path.read_text(encoding="utf-8").replace("0.100000", "nan", 1), encoding="utf-8")
    with pytest.raises(UciHarReadError, match="finite"):
        load_uci_har(tmp_path)


def test_rejects_window_width_other_than_128(tmp_path: Path) -> None:
    _write_release(tmp_path)
    path = tmp_path / "test" / "Inertial Signals" / "total_acc_z_test.txt"
    path.write_text(_signal_row(0.1, width=127) + "\n" + _signal_row(0.1, width=127) + "\n", encoding="utf-8")
    with pytest.raises(UciHarReadError, match="128"):
        load_uci_har(tmp_path)


def test_rejects_axis_row_mismatch(tmp_path: Path) -> None:
    _write_release(tmp_path)
    path = tmp_path / "train" / "Inertial Signals" / "total_acc_y_train.txt"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text(lines[0] + "\n", encoding="utf-8")
    with pytest.raises(UciHarReadError, match="align"):
        load_uci_har(tmp_path)


def test_rejects_subject_and_label_length_mismatch(tmp_path: Path) -> None:
    _write_release(tmp_path)
    _write_rows(tmp_path / "train" / "subject_train.txt", ["30"])
    with pytest.raises(UciHarReadError, match="align"):
        load_uci_har(tmp_path)


def test_rejects_label_outside_activity_file(tmp_path: Path) -> None:
    _write_release(tmp_path)
    _write_rows(tmp_path / "test" / "y_test.txt", ["3", "7"])
    with pytest.raises(UciHarReadError, match="label"):
        load_uci_har(tmp_path)


def test_rejects_subject_outside_documented_range(tmp_path: Path) -> None:
    _write_release(tmp_path)
    _write_rows(tmp_path / "train" / "subject_train.txt", ["0", "2"])
    with pytest.raises(UciHarReadError, match="subject"):
        load_uci_har(tmp_path)


def test_rejects_nonintegral_subject_id(tmp_path: Path) -> None:
    _write_release(tmp_path)
    _write_rows(tmp_path / "train" / "subject_train.txt", ["30", "1.5"])
    with pytest.raises(UciHarReadError, match="subject"):
        load_uci_har(tmp_path)


def test_provenance_names_total_acceleration_in_g() -> None:
    from crossaxial_snn.uci_har import LICENSE_NOTICE, NAMES_FILE_URL

    assert SIGNAL_NAME == "total_acc"
    assert UNITS == "g"
    assert "total acceleration" in LICENSE_NOTICE
    assert "UCI%20HAR%20Dataset.names" in NAMES_FILE_URL
    assert "Any commercial use is prohibited" in LICENSE_NOTICE
    assert "CC BY 4.0" in LICENSE_NOTICE
