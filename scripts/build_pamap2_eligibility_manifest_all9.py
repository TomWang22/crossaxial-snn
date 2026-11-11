#!/usr/bin/env python3
"""Build float-safe PAMAP2 eligibility manifest for ALL Protocol subjects 101–109.

Reopens previously sealed 102 and unused 109 for the all-subject macro-F1 program.
Does NOT overwrite v1 or v2 development-only manifests.

Writes:
  outputs/pamap2/verification/eligibility_all9_floatsafe/eligible_for_training_manifest.json
  outputs/pamap2/verification/eligibility_all9_floatsafe/support_by_subject_activity.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from crossaxial_snn.datasets.pamap2 import (
    PROTOCOL_ACTIVITY_IDS,
    PROTOCOL_ACTIVITY_NAMES,
    load_pamap2_protocol,
)
from crossaxial_snn.paths import DatasetTrack, track_raw_data_root
from crossaxial_snn.preprocess_radiallog import eligible_for_training, filter_recording

REPO = Path(__file__).resolve().parents[1]
ALL9: tuple[int, ...] = tuple(range(101, 110))
DEFAULT_OUT = REPO / "outputs/pamap2/verification/eligibility_all9_floatsafe"
REQUIRE_N = 1001
WINDOW_S = 10.0
HOP_S = 5.0
NOMINAL_SPAN_TOL_S = 1e-6
MAX_GAP_S = 0.0100001
DURATION_TOL_S = 0.05
PROTOCOL_VERSION = "pamap2_windowing_all9_floatsafe_t1001"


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
    ds = load_pamap2_protocol(
        root,
        subject_ids=ALL9,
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

    filters = {
        r.subject_id: filter_recording(r.timestamps_s, r.acceleration_g)
        for r in ds.recordings
    }

    entries: list[dict] = []
    for w in ds.windows:
        if int(w.slice.n_samples) != REQUIRE_N:
            raise SystemExit(f"non-1001 window: {w.slice}")
        f = filters[w.subject_id]
        if not eligible_for_training(f, w.slice.start_index, w.slice.end_index):
            continue
        entries.append(
            {
                "subject_id": int(w.subject_id),
                "activity_id": int(w.activity_id),
                "activity_name": w.activity_name,
                "class_index": int(w.class_index),
                "start_time_s": float(w.slice.start_time_s),
                "end_time_s": float(w.slice.end_time_s),
                "start_index": int(w.slice.start_index),
                "end_index": int(w.slice.end_index),
                "n_samples": int(w.slice.n_samples),
                "window_key": _window_key(
                    int(w.subject_id), int(w.activity_id), float(w.slice.start_time_s)
                ),
            }
        )

    entries.sort(key=lambda e: (e["subject_id"], e["start_time_s"], e["activity_id"]))
    digest = hashlib.sha256(
        json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()

    support: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for e in entries:
        support[str(e["subject_id"])][e["activity_name"]] += 1

    focus = {"walking": Counter(), "running": Counter(), "standing": Counter(), "rope_jumping": Counter()}
    for e in entries:
        name = e["activity_name"]
        if name in focus:
            focus[name][int(e["subject_id"])] += 1

    if not any(e["subject_id"] == 102 for e in entries):
        raise SystemExit("subject 102 missing from eligible entries — reopen failed")
    if not any(e["subject_id"] == 109 for e in entries):
        raise SystemExit("subject 109 missing from eligible entries — reopen failed")

    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "subjects": list(ALL9),
        "reopened": [102, 109],
        "n_eligible_windows": len(entries),
        "sha256_entries": digest,
        "window_s": WINDOW_S,
        "hop_s": HOP_S,
        "require_n_samples": REQUIRE_N,
        "git_head": _git_head(),
        "note": "All Protocol subjects 101-109; Optional/ excluded. For collapse RCA + LOSO program.",
        "entries": entries,
    }
    (out_dir / "eligible_for_training_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    support_payload = {
        "by_subject_activity": {s: dict(acts) for s, acts in sorted(support.items())},
        "focus_counts": {k: {str(s): c for s, c in sorted(v.items())} for k, v in focus.items()},
        "n_subjects_with_walking": len(focus["walking"]),
        "n_subjects_with_rope": len(focus["rope_jumping"]),
        "n_subjects_with_running": len(focus["running"]),
    }
    (out_dir / "support_by_subject_activity.json").write_text(
        json.dumps(support_payload, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                "n_eligible": len(entries),
                "sha256": digest,
                "subjects": sorted({e["subject_id"] for e in entries}),
                "focus": support_payload["focus_counts"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
