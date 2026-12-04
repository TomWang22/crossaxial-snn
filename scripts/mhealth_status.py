#!/usr/bin/env python3
"""Inspect MHEALTH paths or inventory all ten subjects' raw windows."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json

from crossaxial_snn.datasets.mhealth import (
    ACTIVITY_NAMES,
    EDGE_TRIM_SAMPLES,
    HOP_SAMPLES,
    MAJORITY_THRESHOLD,
    SAMPLE_RATE_HZ,
    STANDARD_GRAVITY_MS2,
    WINDOW_SAMPLES,
    MHealthDataError,
    MHealthSensorSpec,
    load_mhealth,
    mhealth_track_layout,
    resolve_mhealth_root,
)
from crossaxial_snn.paths import DatasetTrack, track_output_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", action="store_true", help="Require all ten subjects and save window counts/manifest")
    args = parser.parse_args()
    layout = mhealth_track_layout()
    if args.inventory:
        dataset = load_mhealth(subject_ids=tuple(range(1, 11)))
        columns = ["subject_id", *[f"activity_{label}" for label in ACTIVITY_NAMES], "total", "mixed"]
        table = []
        for subject, report in dataset.reports.items():
            counts = {label: 0 for label in ACTIVITY_NAMES}
            for window in dataset.windows:
                if window.subject_id == subject:
                    counts[window.activity_id] += 1
            table.append({
                "subject_id": subject,
                **{f"activity_{label}": count for label, count in counts.items()},
                "total": sum(counts.values()),
                "mixed": report.retained_mixed,
            })

        counts_path = layout.verification_root / "raw_window_counts.csv"
        with counts_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(table)

        manifest_path = layout.verification_root / "raw_window_manifest.json"
        manifest = {
            "preprocessing": "raw acceleration converted to g; gravity retained",
            "sensor": asdict(MHealthSensorSpec()),
            "output_acceleration_units": "g",
            "standard_gravity_ms2": STANDARD_GRAVITY_MS2,
            "sample_rate_hz": SAMPLE_RATE_HZ,
            "window_samples": WINDOW_SAMPLES,
            "hop_samples": HOP_SAMPLES,
            "edge_trim_samples_each_end": EDGE_TRIM_SAMPLES,
            "majority_threshold": MAJORITY_THRESHOLD,
            "window_bounds": "original recording indices [start_index, end_index)",
            "invalid_data_policy": "reject non-finite XYZ windows; raise on invalid labels; no interpolation",
            "label_to_index": dataset.label_to_index,
            "activity_names": ACTIVITY_NAMES,
            "reports": {subject: asdict(report) for subject, report in dataset.reports.items()},
            "windows": [
                {
                    "subject_id": window.subject_id,
                    "activity_id": window.activity_id,
                    "class_index": window.class_index,
                    "start_index": window.start_index,
                    "end_index": window.end_index,
                    "label_fraction": window.label_fraction,
                }
                for window in dataset.windows
            ],
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print("Subject  " + "  ".join(f"A{label:02}" for label in ACTIVITY_NAMES) + "  Total  Mixed")
        for row in table:
            values = "  ".join(f"{row[f'activity_{label}']:3}" for label in ACTIVITY_NAMES)
            print(f"{row['subject_id']:7}  {values}  {row['total']:5}  {row['mixed']:5}")
        print(f"Total windows: {len(dataset.windows)}")
        print(f"Counts: {counts_path}")
        print(f"Manifest: {manifest_path}")
        return

    status = {
        "track": DatasetTrack.MHEALTH.value,
        "raw_root": str(layout.raw_root),
        "config_root": str(layout.config_root),
        "docs_root": str(layout.docs_root),
        "output_root": str(layout.output_root),
        "verification_root": str(layout.verification_root),
        "experiments_root": str(layout.experiments_root),
        "isolated_from_pamap2": str(track_output_root(DatasetTrack.PAMAP2)),
        "data_status": "missing_or_empty",
        "note": "Raw right-forearm loader implemented. Use --inventory to verify all ten subjects.",
    }
    try:
        resolve_mhealth_root()
        status["data_status"] = "present"
    except MHealthDataError as exc:
        status["data_error"] = str(exc)
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
