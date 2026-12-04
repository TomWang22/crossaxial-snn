"""Schedule integrity and gated helpers for PAMAP2 101 vs 101+106 RAW SNN runs.

No training is performed by this module. The CLI script imports these checks.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from crossaxial_snn.datasets.pamap2 import (
    PROTOCOL_ACTIVITY_IDS,
    PROTOCOL_ACTIVITY_NAMES,
    default_label_map,
)
from crossaxial_snn.encoder import G_MAX

FORBIDDEN_SUBJECTS = frozenset({102, 109})
ACTIVITY_ORDER = list(PROTOCOL_ACTIVITY_IDS)
# Frozen v1 eligibility (2000 windows; includes float-ULP T=1000 artifacts).
LEGACY_V1_MANIFEST_SHA = (
    "5aae6431f3a428ce735bb449523ddf98a6c7c4c458fc243f4a703cd3922dfa9b"
)
# Active multi-subject protocol: float-safe T=1001 eligibility.
EXPECTED_MANIFEST_SHA = (
    "e76ed3b1f45688ba1d5fa329d7cded7c181a154e201653256184554660f1b14e"
)
EXPECTED_FREEZE_SHA = (
    "8b4719a1f987512b581cf7ce056b5c909afc499dbfeeed49e3d63a0277c50057"
)
EXPECTED_N_STEPS = 24
SEED = 0
LR = 1e-3
GAIN = 2.0
THREADS = 4
BUDGET_S_DEFAULT = 2700.0
PROTOCOL_VERSION = "pamap2_windowing_v2_floatsafe_t1001"


class ScheduleIntegrityError(ValueError):
    """Hard failure for schedule / subject / class-map violations."""


def schedule_steps_sha256(steps: list[dict]) -> str:
    blob = json.dumps(steps, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def intervals_overlap(a: dict, b: dict) -> bool:
    return not (
        int(a["end_index"]) <= int(b["start_index"])
        or int(b["end_index"]) <= int(a["start_index"])
    )


def load_schedule(path: Path) -> dict:
    data = json.loads(path.read_text())
    if "steps" not in data or "schedule_sha256" not in data:
        raise ScheduleIntegrityError(f"schedule missing steps/hash: {path}")
    return data


def manifest_by_key(manifest: dict) -> dict[str, dict]:
    return {e["window_key"]: e for e in manifest["entries"]}


def verify_against_manifest(step: dict, by_key: dict[str, dict]) -> None:
    key = step["window_key"]
    if key not in by_key:
        raise ScheduleIntegrityError(f"window not in eligibility manifest: {key}")
    m = by_key[key]
    for field in (
        "subject_id",
        "activity_id",
        "class_index",
        "start_index",
        "end_index",
        "n_samples",
    ):
        if field not in step:
            raise ScheduleIntegrityError(f"step missing {field}: {key}")
        if int(step[field]) != int(m[field]):
            raise ScheduleIntegrityError(
                f"{key} {field} mismatch {step[field]} vs {m[field]}"
            )
    for field in ("start_time_s", "end_time_s"):
        if abs(float(step[field]) - float(m[field])) > 1e-9:
            raise ScheduleIntegrityError(
                f"{key} {field} mismatch {step[field]} vs {m[field]}"
            )
    if int(m["subject_id"]) in FORBIDDEN_SUBJECTS:
        raise ScheduleIntegrityError(f"forbidden subject in manifest entry {key}")
    if int(step["subject_id"]) in FORBIDDEN_SUBJECTS:
        raise ScheduleIntegrityError(f"forbidden subject in schedule step {key}")


def verify_schedule(
    pack: dict,
    *,
    manifest: dict,
    allowed_subjects: set[int],
    expected_sha: str | None = None,
) -> dict[str, Any]:
    if manifest.get("sha256_entries") != EXPECTED_MANIFEST_SHA:
        raise ScheduleIntegrityError("eligibility manifest sha mismatch")
    if pack.get("eligibility_manifest_sha256_entries") != EXPECTED_MANIFEST_SHA:
        raise ScheduleIntegrityError("schedule manifest sha field mismatch")
    if pack.get("freeze_sha256_probe_windows") != EXPECTED_FREEZE_SHA:
        raise ScheduleIntegrityError("probe freeze sha mismatch")
    if int(pack.get("n_optimizer_steps", -1)) != EXPECTED_N_STEPS:
        raise ScheduleIntegrityError("n_optimizer_steps != 24")
    if pack.get("checkpoint_selection") != "final_scheduled_step_not_val_based":
        raise ScheduleIntegrityError("checkpoint selection policy mismatch")
    if float(pack.get("gain", -1)) != GAIN or float(pack.get("g_max", -1)) != G_MAX:
        raise ScheduleIntegrityError("gain/G_MAX mismatch")
    if float(pack.get("lr", -1)) != LR or int(pack.get("seed", -1)) != SEED:
        raise ScheduleIntegrityError("lr/seed mismatch")
    if int(pack.get("threads", -1)) != THREADS:
        raise ScheduleIntegrityError("threads mismatch")
    if pack.get("mode") != "raw_xyz" or pack.get("share_conv") is not True:
        raise ScheduleIntegrityError("mode/share_conv mismatch")
    if int(pack.get("n_classes", -1)) != 12:
        raise ScheduleIntegrityError("n_classes != 12")

    steps = list(pack["steps"])
    if len(steps) != EXPECTED_N_STEPS:
        raise ScheduleIntegrityError(f"expected 24 steps, got {len(steps)}")
    got_sha = schedule_steps_sha256(steps)
    if got_sha != pack["schedule_sha256"]:
        raise ScheduleIntegrityError(
            f"schedule sha mismatch: computed {got_sha} vs file {pack['schedule_sha256']}"
        )
    if expected_sha is not None and got_sha != expected_sha:
        raise ScheduleIntegrityError(
            f"schedule sha mismatch vs expected: {got_sha} vs {expected_sha}"
        )

    label_to_index, _ = default_label_map(PROTOCOL_ACTIVITY_IDS)
    by_key = manifest_by_key(manifest)
    class_counts: Counter[int] = Counter()
    subject_counts: Counter[int] = Counter()
    keys: list[str] = []

    for i, step in enumerate(steps):
        if int(step.get("step_index", -1)) != i:
            raise ScheduleIntegrityError(f"step_index order break at {i}")
        verify_against_manifest(step, by_key)
        sid = int(step["subject_id"])
        if sid not in allowed_subjects:
            raise ScheduleIntegrityError(f"subject {sid} not allowed in this run")
        if sid in FORBIDDEN_SUBJECTS:
            raise ScheduleIntegrityError(f"forbidden subject {sid}")
        aid = int(step["activity_id"])
        expect_cls = label_to_index[aid]
        if int(step["class_index"]) != expect_cls:
            raise ScheduleIntegrityError(f"class map mismatch {step['window_key']}")
        if step.get("activity_name") != PROTOCOL_ACTIVITY_NAMES[aid]:
            raise ScheduleIntegrityError(f"activity_name mismatch {step['window_key']}")
        class_counts[int(step["class_index"])] += 1
        subject_counts[sid] += 1
        keys.append(step["window_key"])

    if len(set(keys)) != 24:
        raise ScheduleIntegrityError("duplicate window keys in schedule")
    if dict(class_counts) != {k: 2 for k in range(12)}:
        raise ScheduleIntegrityError(f"class counts not 2 each: {dict(class_counts)}")

    # Activity order within each round
    for r in range(2):
        round_steps = steps[r * 12 : (r + 1) * 12]
        aids = [int(s["activity_id"]) for s in round_steps]
        if aids != ACTIVITY_ORDER:
            raise ScheduleIntegrityError(
                f"round {r} activity order {aids} != {ACTIVITY_ORDER}"
            )
        classes = [int(s["class_index"]) for s in round_steps]
        if classes != list(range(12)):
            raise ScheduleIntegrityError(f"round {r} class order broken: {classes}")

    # No temporal overlap within each subject
    by_subj: dict[int, list[dict]] = {}
    for s in steps:
        by_subj.setdefault(int(s["subject_id"]), []).append(s)
    overlaps = []
    for sid, rows in by_subj.items():
        for i, a in enumerate(rows):
            for b in rows[i + 1 :]:
                if intervals_overlap(a, b):
                    overlaps.append((a["window_key"], b["window_key"], sid))
    if overlaps:
        raise ScheduleIntegrityError(f"temporal overlaps within subject: {overlaps}")

    # Rope on 106
    rope_steps = [s for s in steps if int(s["activity_id"]) == 24]
    rope_subjects = {int(s["subject_id"]) for s in rope_steps}
    if 106 in allowed_subjects:
        # B: both rope from 101
        if rope_subjects != {101} or len(rope_steps) != 2:
            raise ScheduleIntegrityError(
                f"B rope must be two subject-101 windows; got {rope_subjects} n={len(rope_steps)}"
            )
        # Confirm 106 has no rope in manifest
        n106_rope = sum(
            1
            for e in manifest["entries"]
            if int(e["subject_id"]) == 106 and int(e["activity_id"]) == 24
        )
        if n106_rope != 0:
            raise ScheduleIntegrityError("expected zero eligible rope on 106")

    n_samples = [int(s["n_samples"]) for s in steps]
    return {
        "schedule_sha256": got_sha,
        "n_steps": len(steps),
        "class_counts": dict(class_counts),
        "subject_counts": dict(subject_counts),
        "first_round_keys": keys[:12],
        "all_keys": keys,
        "temporal_overlaps": overlaps,
        "rope_subjects": sorted(rope_subjects),
        "allowed_subjects": sorted(allowed_subjects),
        "n_samples_set": sorted(set(n_samples)),
        "all_n_samples_1001": all(n == 1001 for n in n_samples),
    }


def assert_all_windows_t1001(pack: dict) -> list[str]:
    """Hard requirement for this SNN protocol: every scheduled window has 1001 samples."""
    bad = [
        f"{s['window_key']}(n={s['n_samples']})"
        for s in pack["steps"]
        if int(s["n_samples"]) != 1001
    ]
    if bad:
        raise ScheduleIntegrityError(
            "T=1001 protocol violation; windows with n_samples!=1001: " + ", ".join(bad)
        )
    return []


def verify_shared_first_round(pack_a: dict, pack_b: dict) -> list[str]:
    a = pack_a["steps"][:12]
    b = pack_b["steps"][:12]
    keys_a = [s["window_key"] for s in a]
    keys_b = [s["window_key"] for s in b]
    if keys_a != keys_b:
        raise ScheduleIntegrityError(
            f"first-round key mismatch:\n A={keys_a}\n B={keys_b}"
        )
    for i, (sa, sb) in enumerate(zip(a, b)):
        for field in (
            "window_key",
            "subject_id",
            "activity_id",
            "class_index",
            "start_index",
            "end_index",
            "start_time_s",
            "end_time_s",
        ):
            if sa[field] != sb[field]:
                raise ScheduleIntegrityError(
                    f"first-round field {field} differs at step {i}"
                )
        if int(sa["subject_id"]) != 101:
            raise ScheduleIntegrityError("first round must be subject 101")
    return keys_a


def next_step_index(completed_keys: list[str], schedule_keys: list[str]) -> int:
    """Resume: number of completed prefix steps; refuse non-prefix histories."""
    if len(completed_keys) > len(schedule_keys):
        raise ScheduleIntegrityError("completed more steps than schedule")
    if completed_keys != schedule_keys[: len(completed_keys)]:
        raise ScheduleIntegrityError(
            "completed key sequence is not a prefix of frozen schedule"
        )
    return len(completed_keys)


def assert_val_not_used_for_fitting(val_keys: list[str], train_keys: list[str]) -> None:
    overlap = set(val_keys) & set(train_keys)
    if overlap:
        raise ScheduleIntegrityError(f"val keys leaked into train schedule: {overlap}")
    for k in val_keys:
        if not k.startswith("s105_"):
            raise ScheduleIntegrityError(f"val key not subject 105: {k}")
    for k in train_keys:
        if k.startswith("s105_"):
            raise ScheduleIntegrityError(f"train schedule contains subject 105: {k}")
