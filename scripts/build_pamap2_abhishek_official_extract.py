#!/usr/bin/env python3
"""Build official Abhishek PAMAP extract → windows store + SNN training manifest.

Uses vendored ``PAMAPExtractor`` (dropna + 0.5–12 Hz bandpass / lowpass /
unfiltered triples, 10 s / 5 s, 8-class majority vote). Replaces nanfill
eligibility as the locked data path.

Writes:
  outputs/pamap2/verification/eligibility_hand8_abhishek_extract/
    windows_store.npz
    eligible_for_training_manifest.json
    EXTRACT_REPORT.md
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "src")]

from crossaxial_snn.abhishek_extract import PAMAPExtractor
from crossaxial_snn.datasets.pamap2 import ABHISHEK_ACTIVITY_IDS, ABHISHEK_ACTIVITY_NAMES

PROTOCOL = REPO / "data/raw/pamap2/PAMAP2_Dataset/Protocol"
OUT = REPO / "outputs/pamap2/verification/eligibility_hand8_abhishek_extract"
STREAM_INDEX = {"bandpass": 0, "lowpass": 1, "unfiltered": 2}
# Tip encoder needs physical g; unfiltered is dropna'd raw/g (official NaN policy).
DEFAULT_STREAM = "unfiltered"


def main() -> int:
    if not PROTOCOL.is_dir():
        raise SystemExit(f"missing Protocol dir: {PROTOCOL}")

    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "intermediate"
    cache.mkdir(parents=True, exist_ok=True)

    extractor = PAMAPExtractor(
        data_path=str(PROTOCOL),
        window_seconds=10.0,
        window_stride_seconds=5.0,
        sampling_rate=100,
        filter_low=0.5,
        filter_high=12.0,
        filter_order=6,
        reload=True,
        intermidiate_save_path=str(cache),
    )
    print("Running Abhishek PAMAPExtractor (official)…", flush=True)
    data = extractor.extract_data()
    sensor = np.asarray(data["sensor_data"])  # (N, 3, T, 3)
    labels = np.asarray(data["labels"])  # activity name strings
    subjects = np.asarray(data["subject_id"]).astype(int)
    if sensor.ndim != 4 or sensor.shape[1] != 3 or sensor.shape[3] != 3:
        raise SystemExit(f"unexpected sensor_data shape {sensor.shape}")

    name_to_id = {ABHISHEK_ACTIVITY_NAMES[i]: i for i in ABHISHEK_ACTIVITY_IDS}
    # Also accept his map names with spaces
    name_to_id.update(
        {
            "lying": 1,
            "sitting": 2,
            "standing": 3,
            "walking": 4,
            "ascending stairs": 12,
            "ascending_stairs": 12,
            "descending stairs": 13,
            "descending_stairs": 13,
            "vacuum cleaning": 16,
            "vacuum_cleaning": 16,
            "ironing": 17,
        }
    )

    activity_ids = []
    for lab in labels:
        key = str(lab)
        if key not in name_to_id:
            raise SystemExit(f"unknown label from extractor: {key!r}")
        activity_ids.append(int(name_to_id[key]))
    activity_ids = np.asarray(activity_ids, dtype=np.int32)

    # Persist full triples + convenience unfiltered/bandpass views
    n_t = int(sensor.shape[2])
    store_path = OUT / "windows_store.npz"
    np.savez_compressed(
        store_path,
        sensor_data=sensor.astype(np.float32),
        bandpass=sensor[:, 0].astype(np.float32),
        lowpass=sensor[:, 1].astype(np.float32),
        unfiltered=sensor[:, 2].astype(np.float32),
        activity_id=activity_ids,
        labels=labels.astype(str),
        subject_id=subjects,
        sampling_rate=np.int32(100),
        window_s=np.float32(10.0),
        hop_s=np.float32(5.0),
        nan_policy=np.asarray("dropna_then_filter"),
        source_script=np.asarray("abhishek_extract/pamap_extraction.py"),
    )

    id_to_name = {i: ABHISHEK_ACTIVITY_NAMES[i] for i in ABHISHEK_ACTIVITY_IDS}
    class_index = {aid: i for i, aid in enumerate(ABHISHEK_ACTIVITY_IDS)}
    windows = []
    for i in range(len(activity_ids)):
        aid = int(activity_ids[i])
        sid = int(subjects[i])
        windows.append(
            {
                "window_idx": i,
                "subject_id": sid,
                "activity_id": aid,
                "activity_name": id_to_name[aid],
                "class_index": class_index[aid],
                "n_samples": n_t,
                "window_key": f"abh_s{sid}_a{aid}_i{i}",
                "sensor_location": "hand",
                "sensor_stream": "acc16",
                "extract": "abhishek_official",
                "default_accel_stream": DEFAULT_STREAM,
                "xyz_columns": [4, 5, 6],
            }
        )

    by_act = Counter(w["activity_name"] for w in windows)
    by_subj = Counter(w["subject_id"] for w in windows)
    walk_n = by_act.get("walking", 0)

    # NaN check on stored streams
    nan_check = {
        name: int(np.isnan(sensor[:, STREAM_INDEX[name]]).sum())
        for name in STREAM_INDEX
    }

    manifest = {
        "protocol_version": "pamap2_hand8_abhishek_official_extract",
        "extract": {
            "script": "src/crossaxial_snn/abhishek_extract/pamap_extraction.py",
            "nan_policy": "df.dropna() before filter/window (NOT linear interp)",
            "filters": {"bandpass_hz": [0.5, 12.0], "lowpass_hz": 0.5, "order": 6},
            "window_s": 10.0,
            "hop_s": 5.0,
            "sampling_rate": 100,
            "default_accel_stream": DEFAULT_STREAM,
            "streams": list(STREAM_INDEX.keys()),
            "units": "g (raw m/s^2 / scipy.constants.g)",
        },
        "sensor": {"location": "hand", "stream": "acc16", "xyz_columns": [4, 5, 6]},
        "activity_ids": list(ABHISHEK_ACTIVITY_IDS),
        "activity_names": [ABHISHEK_ACTIVITY_NAMES[i] for i in ABHISHEK_ACTIVITY_IDS],
        "window_policy": "abhishek_majority_vote_activity_keep_edge_trim",
        "window_s": 10.0,
        "hop_s": 5.0,
        "require_n_samples": n_t,
        "n_windows": len(windows),
        "by_activity": dict(sorted(by_act.items())),
        "by_subject": {str(k): int(v) for k, v in sorted(by_subj.items())},
        "windows_store": str(store_path.relative_to(REPO)),
        "nan_cells_in_store": nan_check,
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "replaces": "eligibility_hand8_pure_nanfill (nanfill no longer claim data path)",
        "windows": windows,
    }
    man_path = OUT / "eligible_for_training_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n")

    report = OUT / "EXTRACT_REPORT.md"
    report.write_text(
        f"""# Abhishek official extract report

Built: {manifest['built_utc']}

## Policy (locked)
- Source: vendored `PAMAPExtractor` (his script)
- NaNs: **`df.dropna()`** (not nanfill interp)
- Filters: bandpass 0.5–12 Hz + lowpass 0.5 Hz (order 6), edge trim
- Windows: 10 s / 5 s @ 100 Hz; 8-class majority vote (`activity_keep`)
- Default SNN accel stream: **`{DEFAULT_STREAM}`** (tip encoder needs g; bandpass also stored)

## Counts
- n_windows: **{len(windows)}**
- walking: **{walk_n}**
- by_activity: {dict(sorted(by_act.items()))}
- by_subject: {manifest['by_subject']}
- NaN cells in store: {nan_check} (must be all 0)

## vs prior nanfill claim
Prior `eligibility_hand8_pure_nanfill` had 2709 windows / 463 walk via short-gap interp.
This extract is the **official Abhishek window set**; nanfill remains archived research, not the claim path.
""",
        encoding="utf-8",
    )
    print("wrote", store_path)
    print("wrote", man_path)
    print("wrote", report)
    print("n_windows", len(windows), "walking", walk_n, "nan_cells", nan_check)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
