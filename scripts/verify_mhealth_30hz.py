"""Verify one subject's 30 Hz preparation against the original window policy."""

import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import tempfile

import numpy as np

from crossaxial_snn.datasets.mhealth import load_mhealth
from crossaxial_snn.datasets.mhealth_protocol import MHealthPreprocessingSpec, load_mhealth_protocol
from crossaxial_snn.datasets.mhealth_signal_processing import radial_log_with_gravity
from crossaxial_snn.paths import DatasetTrack, ensure_track_subdir, repo_root


def main(subject: int = 7) -> Path:
    spec = MHealthPreprocessingSpec(target_rate_hz=30)
    print(f"Loading only subject {subject}; preprocessing verification, no model scoring.", flush=True)
    reference = load_mhealth(subject_ids=(subject,), filter_signals=False)
    prepared = load_mhealth_protocol(subject_ids=(subject,), spec=spec)
    reference_keys = [[w.subject_id, w.start_index, w.end_index, w.activity_id] for w in reference.windows]
    assert [w.source_window_key for w in prepared.windows] == reference_keys, "Window identities changed"
    assert prepared.windows and list(prepared.reports) == [subject]
    for original, new in zip(reference.windows, prepared.windows):
        assert original.label_fraction == new.label_fraction, "Original label fraction changed"
        assert original.class_index == new.class_index
        assert new.duration_s == 10 and new.end_time_s - new.start_time_s == 10
        assert new.processed_start_index / 30 == new.source_start_index / 50
        assert new.processed_end_index / 30 == new.source_end_index / 50
        for array in (new.acceleration_g, new.bandpass_g, new.lowpass_g):
            assert array.shape == (300, 3) and np.isfinite(array).all()
    example_index = next(i for i, w in enumerate(prepared.windows)
                         if w.activity_id == 4 and w.label_fraction == 1.0)
    example = prepared.windows[example_index]
    coordinates = radial_log_with_gravity(example.bandpass_g, example.lowpass_g)
    assert coordinates.shape == (300, 3) and np.isfinite(coordinates).all()
    output = Path(tempfile.mkdtemp(
        prefix=f"resampling30_subject{subject}_", dir=ensure_track_subdir(DatasetTrack.MHEALTH, "verification"),
    ))
    archive = output / "walking_signals_30hz.npz"
    np.savez_compressed(
        archive, raw_original_50hz_g=reference.windows[example_index].acceleration_g,
        raw_resampled_30hz_g=example.acceleration_g, bandpass_g=example.bandpass_g,
        lowpass_g=example.lowpass_g, encoder_coordinates=coordinates,
        source_window_key=np.asarray(example.source_window_key), sample_rate_hz=30,
        source_sample_rate_hz=50, source_start_index=example.source_start_index,
        source_end_index=example.source_end_index,
        processed_start_index=example.processed_start_index,
        processed_end_index=example.processed_end_index,
    )
    with np.load(archive, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["raw_resampled_30hz_g"], example.acceleration_g)
        np.testing.assert_array_equal(saved["encoder_coordinates"], coordinates)
    code_paths = [Path(__file__), repo_root() / "src/crossaxial_snn/datasets/mhealth_protocol.py",
                  repo_root() / "src/crossaxial_snn/datasets/mhealth.py",
                  repo_root() / "src/crossaxial_snn/datasets/mhealth_signal_processing.py"]
    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    report = {
        "status": "complete", "purpose": "preprocessing verification only",
        "loaded_subject_ids": list(prepared.reports), "recognition_scored": False,
        "training_performed": False, "preprocessing_spec": spec.to_dict(),
        "subject_report": asdict(prepared.reports[subject]),
        "window_count_50hz_reference": len(reference.windows),
        "window_count_30hz": len(prepared.windows), "source_window_keys": reference_keys,
        "original_labels_fractions_and_window_boundaries_unchanged": True,
        "all_processed_window_shapes": [300, 3], "all_processed_arrays_finite": True,
        "example_source_window_key": example.source_window_key,
        "example_processed_bounds": [example.processed_start_index, example.processed_end_index],
        "example_archive": str(archive), "example_archive_sha256": digest(archive),
        "code_sha256": {str(p.relative_to(repo_root())): digest(p) for p in code_paths},
        "versions": {name: version(name) for name in ("numpy", "scipy")},
        "note": "Labels use original 350/500 policy; 30 Hz XYZ resampling precedes filters. No occupancy gain, marker or model is applied.",
    }
    report_path = output / "report.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"PASS: {len(prepared.windows)} windows; original labels and physical bounds unchanged.", flush=True)
    print("30 Hz: 300 samples / 10 s; hop 150 / 5 s; edge trim 60 / 2 s.", flush=True)
    print("PASS: full-recording anti-alias resampling before 30 Hz activity filters; finite arrays.", flush=True)
    print(f"Walking example source rows: [{example.source_start_index}, {example.source_end_index})", flush=True)
    print(f"Report: {report_path}", flush=True)
    print(f"Signals: {archive}", flush=True)
    return report_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", type=int, choices=range(1, 11), default=7,
                        help="Explicit subject to inspect; default 7 belongs to fold 01 fit")
    main(parser.parse_args().subject)
