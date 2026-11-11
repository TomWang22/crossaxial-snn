#!/usr/bin/env python3
"""Build hand-IMU × Abhishek 8-class × pure-window eligibility manifest.

Abhishek realign (2026-11-11): wrist cols 4–6, activity_keep 8 classes, pure windows.
Does NOT overwrite chest/12-class manifests.

Writes:
  outputs/pamap2/verification/eligibility_hand8_pure/
    eligible_for_training_manifest.json
    support_by_subject_activity.json
    SUPPORT_TABLE.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from crossaxial_snn.datasets.pamap2 import (
    ABHISHEK_ACTIVITY_IDS,
    ABHISHEK_ACTIVITY_NAMES,
    Pamap2SensorSpec,
    load_pamap2_protocol,
)
from crossaxial_snn.paths import DatasetTrack, track_raw_data_root

REPO = Path(__file__).resolve().parents[1]
ALL9: tuple[int, ...] = tuple(range(101, 110))
DEFAULT_OUT = REPO / "outputs/pamap2/verification/eligibility_hand8_pure"
REQUIRE_N = 1001
WINDOW_S = 10.0
HOP_S = 5.0
NOMINAL_SPAN_TOL_S = 1e-6
MAX_GAP_S = 0.0100001
DURATION_TOL_S = 0.05
PROTOCOL_VERSION = "pamap2_hand8_pure_t1001_abhishek_realign"


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO), text=True, timeout=10
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _window_key(subject_id: int, activity_id: int, start_time_s: float) -> str:
    return f"s{subject_id}_a{activity_id}_t{start_time_s:.2f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    root = track_raw_data_root(DatasetTrack.PAMAP2) / "PAMAP2_Dataset"
    sensor = Pamap2SensorSpec(location="hand", stream="acc16")
    ds = load_pamap2_protocol(
        root,
        sensor=sensor,
        subject_ids=ALL9,
        activity_ids=ABHISHEK_ACTIVITY_IDS,
        window_s=WINDOW_S,
        hop_s=HOP_S,
        require_n_samples=REQUIRE_N,
        max_adjacent_gap_s=MAX_GAP_S,
        nominal_span_tol_s=NOMINAL_SPAN_TOL_S,
        duration_tolerance_s=DURATION_TOL_S,
    )
    loaded = {r.subject_id for r in ds.recordings}
    if loaded != set(ALL9):
        raise SystemExit(f"expected subjects {list(ALL9)}, got {sorted(loaded)}")
    if ds.sensor.xyz_columns() != (4, 5, 6):
        raise SystemExit(f"expected hand cols (4,5,6); got {ds.sensor.xyz_columns()}")

    # Pure windows already enforced by loader; keep all that match 8-class.
    entries: list[dict] = []
    for w in ds.windows:
        if int(w.activity_id) not in ABHISHEK_ACTIVITY_IDS:
            continue
        if int(w.slice.n_samples) != REQUIRE_N:
            raise SystemExit(f"non-1001 window: {w.slice}")
        entries.append(
            {
                "subject_id": int(w.subject_id),
                "activity_id": int(w.activity_id),
                "activity_name": ABHISHEK_ACTIVITY_NAMES[int(w.activity_id)],
                "class_index": int(w.class_index),
                "start_time_s": float(w.slice.start_time_s),
                "end_time_s": float(w.slice.end_time_s),
                "start_index": int(w.slice.start_index),
                "end_index": int(w.slice.end_index),
                "n_samples": int(w.slice.n_samples),
                "window_key": _window_key(
                    int(w.subject_id), int(w.activity_id), float(w.slice.start_time_s)
                ),
                "sensor_location": "hand",
                "sensor_stream": "acc16",
                "xyz_columns": [4, 5, 6],
            }
        )

    support: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_subj = Counter(e["subject_id"] for e in entries)
    by_act = Counter(e["activity_name"] for e in entries)
    for e in entries:
        support[str(e["subject_id"])][e["activity_name"]] += 1

    missing_global = [
        ABHISHEK_ACTIVITY_NAMES[a]
        for a in ABHISHEK_ACTIVITY_IDS
        if by_act[ABHISHEK_ACTIVITY_NAMES[a]] == 0
    ]
    if missing_global:
        raise SystemExit(f"8-class keep-list missing globally: {missing_global}")

    payload = {
        "protocol_version": PROTOCOL_VERSION,
        "sensor": {"location": "hand", "stream": "acc16", "xyz_columns": [4, 5, 6]},
        "activity_ids": list(ABHISHEK_ACTIVITY_IDS),
        "activity_names": [ABHISHEK_ACTIVITY_NAMES[a] for a in ABHISHEK_ACTIVITY_IDS],
        "window_policy": "pure_label_only",
        "window_s": WINDOW_S,
        "hop_s": HOP_S,
        "require_n_samples": REQUIRE_N,
        "n_windows": len(entries),
        "by_subject": dict(sorted((str(k), v) for k, v in by_subj.items())),
        "by_activity": dict(sorted(by_act.items())),
        "git_head": _git_head(),
        "windows": entries,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["manifest_sha256"] = hashlib.sha256(raw).hexdigest()

    man_path = out_dir / "eligible_for_training_manifest.json"
    man_path.write_text(json.dumps(payload, indent=2) + "\n")
    support_path = out_dir / "support_by_subject_activity.json"
    support_path.write_text(json.dumps({k: dict(v) for k, v in support.items()}, indent=2) + "\n")

    lines = [
        "# Hand × 8-class × pure window support",
        "",
        f"n_windows={len(entries)} · sensor=hand/acc16 · ids={list(ABHISHEK_ACTIVITY_IDS)}",
        "",
        "| subject | " + " | ".join(ABHISHEK_ACTIVITY_NAMES[a] for a in ABHISHEK_ACTIVITY_IDS) + " | total |",
        "|---:|" + "|".join(["---:" ] * 8) + "|---:|",
    ]
    for sid in ALL9:
        row = [str(sid)]
        tot = 0
        for a in ABHISHEK_ACTIVITY_IDS:
            n = support[str(sid)].get(ABHISHEK_ACTIVITY_NAMES[a], 0)
            row.append(str(n))
            tot += n
        row.append(str(tot))
        lines.append("| " + " | ".join(row) + " |")
    (out_dir / "SUPPORT_TABLE.md").write_text("\n".join(lines) + "\n")

    print(f"wrote {man_path} n={len(entries)} sha={payload['manifest_sha256'][:16]}")
    print(f"wrote {support_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
