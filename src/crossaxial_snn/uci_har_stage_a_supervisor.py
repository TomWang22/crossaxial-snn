"""Sequential stage-A batch supervisor.

The supervisor inspects the 28-entry manifest, reconciles completed folds,
and runs an explicitly bounded list of not-started folds through the
existing runner. It does not change encoders, the optimizer, candidate
lists, or the runner. It does not unlink ``campaign.lock`` itself. A
dead worker's lock is released only by
``reviewed_campaign_continuation``.

Holding this process's flock is not a batch session. A later fold in the
same batch starts only after the previous fold's saved-record audit
passes and the in-memory session token matches the durable session
record. ``proposed_subjects_7_to_9`` is a description, not an
authorization. The live repository campaign is not approved by a caller
flag or a caller-supplied commit string.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import secrets
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NoReturn

import torch

from crossaxial_snn.delta_encoding import DELTA_STREAM_NAMES
from crossaxial_snn.uci_har import ACTIVITY_NAMES, UciHarWindows
from crossaxial_snn.uci_har_calibration import DeltaCandidate, TrajectoryCandidate
from crossaxial_snn.uci_har_recognition import (
    DELTA_CALIBRATION_SECONDS,
    DELTA_CANDIDATES,
    FIT_SECONDS,
    MAX_RSS_BYTES,
    TRAJECTORY_CALIBRATION_SECONDS,
    TRAJECTORY_GAINS,
    VALIDATION_SECONDS,
    mean_subject_losses,
)
from crossaxial_snn.uci_har_representative import (
    TRAJECTORY_STREAMS,
    WINDOW_SECONDS,
    _state_sha256,
    classification_metrics,
    summarize_event_counts,
)
from crossaxial_snn.uci_har_stage_a import (
    FOLD_OPTIMIZER_STEPS,
    HELD_OUT_SUBJECTS,
    REPRESENTATIVE_FIT_STEPS,
    plan_stage_a_fold,
)
from crossaxial_snn.uci_har_stage_a_run import (
    StageAStop,
    _campaign_lock_path,
    _load_manifest,
    _this_process_holds_campaign_lock,
    aggregate_campaign,
    audit_campaign,
    reviewed_campaign_continuation,
    run_outer_fold,
    select_stage_a_candidate,
)

PROTOCOL_VERSION = "uci-har-stage-a-subject-held-out"
FoldStatus = Literal["not-started", "incomplete", "partial-score", "complete", "attempted"]
_STAGE_CAPS: dict[str, float] = {
    "trajectory-calibration": float(TRAJECTORY_CALIBRATION_SECONDS),
    "delta-calibration": float(DELTA_CALIBRATION_SECONDS),
    "trajectory-fit": float(FIT_SECONDS),
    "delta-fit": float(FIT_SECONDS),
}
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_PROTECTED_FOLD_AUDITS = tuple(
    (_REPOSITORY_ROOT / "docs" / f"uci_har_stage_a_fold{subject:02d}_audit.md").resolve()
    for subject in range(2, 7)
)


class SupervisorStop(RuntimeError):
    """The batch stopped. No later fold in the batch was started."""

    def __init__(self, reason: str, report: Mapping[str, object] | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.report = dict(report or {})


@dataclass(frozen=True)
class BatchAuthorization:
    """One reviewed sequential batch. It is not permission to run every remaining fold."""

    first_subject: int
    last_subject: int
    git_commit: str
    protocol_version: str
    max_new_folds: int
    expected_statuses: tuple[tuple[int, str], ...]
    stop_after_incomplete_or_partial: bool
    audit_required: bool
    permits_full_remainder: bool = False
    permit_resource_cap_continuation: bool = False


def proposed_subjects_7_to_9() -> dict[str, object]:
    """Describe the next three subjects. This dict cannot start a fold."""
    return {
        "authorized": False,
        "permits_full_remainder": False,
        "first_subject": 7,
        "last_subject": 9,
        "max_new_folds": 3,
        "expected_complete_subjects": (2, 3, 4, 5, 6),
        "expected_not_started_subjects": tuple(range(7, 30)),
        "stop_on_incomplete": True,
        "stop_after_incomplete_or_partial": True,
        "permit_resource_cap_continuation": False,
        "audit_required": True,
        "protocol_version": PROTOCOL_VERSION,
        "git_commit": None,
        "full_campaign_authorized": False,
        "executed": False,
    }


def inspect_repository_state(repository_root: Path) -> dict[str, str | bool]:
    """Read Git HEAD and the working tree. The caller does not supply these values."""
    head = _git(repository_root, "rev-parse", "HEAD")
    porcelain = _git(repository_root, "status", "--porcelain")
    return {
        "git_commit": head,
        "worktree_porcelain": porcelain,
        "worktree_clean": porcelain == "",
    }


def write_approved_batch_authorization(
    path: Path,
    authorization: BatchAuthorization,
    repository_root: Path,
) -> dict[str, object]:
    """Write one durable authorization bound to the inspected repository state.

    A live-repository record can be written later, without changing this
    function, when the inspected HEAD matches and the working tree is
    clean. The subjects 7–9 proposal is not itself that record.
    """
    if not isinstance(authorization, BatchAuthorization):
        raise SupervisorStop("a proposed batch is not an authorization")
    state = inspect_repository_state(repository_root)
    if _is_live_repository(repository_root) and state["worktree_clean"] is not True:
        raise SupervisorStop("live campaign requires a clean working tree")
    _validate_authorization(authorization)
    if authorization.git_commit != state["git_commit"]:
        raise SupervisorStop("authorization git commit does not match the repository HEAD")
    payload = _authorization_body(authorization, str(state["worktree_porcelain"]))
    payload["record_sha256"] = _sha256_json(payload)
    _atomic_bytes(path, json.dumps(payload, sort_keys=True).encode("utf-8"))
    return payload


def load_batch_authorization(path: Path) -> dict[str, object]:
    """Load a durable authorization and reject a missing or altered file."""
    if path.is_symlink() or not path.is_file():
        raise SupervisorStop("authorization record is missing")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SupervisorStop("authorization record is missing")
    recorded = payload.get("record_sha256")
    body = {key: value for key, value in payload.items() if key != "record_sha256"}
    if payload.get("approved") is not True or recorded != _sha256_json(body):
        raise SupervisorStop("authorization record was altered or is not approved")
    return payload


def inspect_campaign(root: Path) -> dict[str, object]:
    """Classify the 28 manifest rows. This read does not take or release the lock."""
    path = _manifest_file(root)
    if path.is_symlink():
        raise SupervisorStop("manifest path is a symlink")
    if not path.is_file():
        return {
            "manifest_present": False,
            "not-started": list(HELD_OUT_SUBJECTS),
            "incomplete": [],
            "partial-score": [],
            "complete": [],
            "attempted": [],
        }
    manifest = _load_manifest(root)
    grouped: dict[str, list[int]] = {
        "not-started": [],
        "incomplete": [],
        "partial-score": [],
        "complete": [],
        "attempted": [],
    }
    entries = _entries(manifest)
    for subject in HELD_OUT_SUBJECTS:
        status = _fold_status(entries[subject]["status"])
        grouped[status].append(subject)
    return {"manifest_present": True, "campaign_status": manifest.get("campaign_status"), **grouped}


def reconcile_completed_folds(root: Path) -> dict[str, object]:
    """Audit every fold that is no longer not-started. This does not start a fold."""
    inspection = inspect_campaign(root)
    if inspection["manifest_present"] is not True:
        return {"consistent": True, "folds": [], "mismatches": []}
    folds: list[dict[str, object]] = []
    for status in ("complete", "incomplete", "partial-score", "attempted"):
        subjects = inspection[status]
        if not isinstance(subjects, list):
            raise SupervisorStop("campaign inspection is missing a status list")
        for subject in subjects:
            folds.append(audit_saved_fold(root, int(subject)))
    mismatches = [fold for fold in folds if fold["consistent"] is not True]
    return {"consistent": not mismatches, "folds": folds, "mismatches": mismatches}


def audit_saved_fold(root: Path, held_out_subject: int) -> dict[str, object]:
    """Recompute one fold from its saved manifest, journal, scores, and checkpoints."""
    plan = plan_stage_a_fold(held_out_subject)
    failures: list[str] = []
    manifest = _load_manifest(root)
    entry = _entries(manifest)[held_out_subject]
    status = _fold_status(entry["status"])
    journal_path = _fold_directory(root, entry) / "journal.jsonl"
    journal = _read_journal_strict(journal_path, failures)
    campaign = audit_campaign(root)
    campaign_folds = campaign["folds"]
    if not isinstance(campaign_folds, list):
        failures.append("campaign audit returned no fold list")
        campaign_row: dict[str, object] = {}
    else:
        campaign_row = next(
            (row for row in campaign_folds if isinstance(row, dict) and int(row["held_out_subject"]) == held_out_subject),
            {},
        )
    if campaign_row.get("mismatch") is True:
        failures.append("journal optimizer steps differ from the manifest")
    _audit_roster(entry, plan, failures)
    _audit_subjects(entry, held_out_subject, journal, failures)
    _audit_claim(root, entry, failures)
    _audit_candidates(entry, status, failures)
    _audit_steps(entry, status, journal, failures)
    _audit_resources(entry, status, journal, failures)
    scores = _audit_scores(root, entry, status, journal, failures)
    checkpoints = _audit_checkpoints(root, entry, status, journal, failures)
    if status == "attempted":
        failures.append("fold is attempted and has no terminal scientific status")
    report: dict[str, object] = {
        "held_out_subject": held_out_subject,
        "status": status,
        "stop_reason": entry.get("stop_reason"),
        "consistent": not failures,
        "failures": failures,
        "calibration_subjects": list(plan["calibration_subjects"]),  # type: ignore[arg-type]
        "fit_subjects": list(plan["fit_subjects"]),  # type: ignore[arg-type]
        "selected": entry.get("selected"),
        "scores": scores,
        "checkpoints": checkpoints,
        "optimizer_steps": _optimizer_step_count(journal),
        "inner_score_rows": sum(1 for row in journal if row.get("kind") == "inner_score"),
        "outer_score_rows": sum(1 for row in journal if row.get("kind") == "outer_score"),
        "journal_manifest_mismatch": campaign_row.get("mismatch") is True,
        "representative_fit_losses": "not recorded",
        "peak_rss_bytes": _peak_rss(journal),
        "stage_elapsed_s": _stage_elapsed(journal),
        "conventional_loscv": False,
        "window_overlap": "50%",
    }
    return report


def render_fold_audit(report: Mapping[str, object]) -> str:
    """Render one fold audit from the recomputed report."""
    subject = int(report["held_out_subject"])
    status = str(report["status"])
    lines = [
        f"# Stage-A held-out subject {subject}",
        "",
        "Status: audited from the saved manifest, journal, score files, and",
        "checkpoints. The models were not rerun. This is one outer fold of",
        "the 28-fold post-validation subject-held-out protocol. This is not",
        "conventional leave-one-subject-out cross-validation. Conventional",
        "LOSOCV would train on the other 29 people, including subjects 1 and 30.",
        "",
        f"Held-out subject: {subject}.",
        f"Terminal status: {status}.",
        f"Stop reason: {report.get('stop_reason')}.",
        f"Calibration subjects: {_joined(report.get('calibration_subjects'))}.",
        f"Representative-fit subjects: {_joined(report.get('fit_subjects'))}.",
        "Subjects 1 and 30 stay outside Stage A.",
        "",
        "Official UCI HAR windows overlap by 50%, so scored windows are not",
        "independent trials.",
        "",
        f"Optimizer steps recorded in the journal: {report.get('optimizer_steps')}.",
        f"Inner-score rows: {report.get('inner_score_rows')}.",
        f"Outer-score rows: {report.get('outer_score_rows')}.",
        f"Journal/manifest optimizer mismatch: {report.get('journal_manifest_mismatch')}.",
        "Representative-fit losses: not recorded.",
        f"Peak recorded RSS bytes: {report.get('peak_rss_bytes')}.",
        f"Stage elapsed seconds: {report.get('stage_elapsed_s')}.",
        "",
        f"Selected settings: {report.get('selected')}.",
        "",
    ]
    scores = report.get("scores")
    if isinstance(scores, dict):
        lines.extend(_render_scores(scores))
    checkpoints = report.get("checkpoints")
    if isinstance(checkpoints, dict):
        lines.append("Checkpoint provenance:")
        lines.append("")
        for method in ("trajectory", "delta"):
            record = checkpoints.get(method)
            if isinstance(record, dict):
                lines.append(
                    f"- {method} state-dict SHA-256 `{record.get('state_sha256')}`, "
                    f"file SHA-256 `{record.get('file_sha256')}`."
                )
        lines.append("")
    failures = report.get("failures")
    if isinstance(failures, list) and failures:
        lines.append("Audit failures:")
        lines.append("")
        for failure in failures:
            lines.append(f"- {failure}")
        lines.append("")
    else:
        lines.append("Audit failures: none.")
        lines.append("")
    return "\n".join(lines)


def render_campaign_summary(
    manifest: Mapping[str, object],
    fold_reports: Sequence[Mapping[str, object]],
) -> str:
    """Equal-subject summary of saved complete folds, plus every manifest status."""
    aggregate = aggregate_campaign(manifest)
    inspection_lines = []
    entries = manifest["entries"]
    if not isinstance(entries, list):
        raise SupervisorStop("campaign manifest needs one entry for every held-out subject")
    for entry in entries:
        if not isinstance(entry, dict):
            raise SupervisorStop("manifest entry is missing")
        inspection_lines.append(
            f"- subject {int(entry['held_out_subject'])}: {entry['status']}"
        )
    n_accuracy = int(aggregate["n_accuracy"])
    n_planned = int(aggregate["n_planned"])
    label = (
        "Completed campaign result."
        if n_accuracy == n_planned and int(aggregate["n_macro_f1"]) == n_planned
        else f"Preliminary equal-subject summary, n={n_accuracy} of {n_planned}, not a completed campaign result."
    )
    lines = [
        "# Stage-A campaign summary",
        "",
        label,
        "",
        "This is not conventional leave-one-subject-out cross-validation.",
        "Official UCI HAR windows overlap by 50%, so scored windows are not",
        "independent trials. Means give every completed subject equal weight",
        "and do not pool windows. Subjects 1 and 30 are outside the mean.",
        "Incomplete and partial-score folds stay in the manifest and stay out",
        "of the published means.",
        "",
        f"n_accuracy: {n_accuracy} of {n_planned}",
        f"n_macro_f1: {aggregate['n_macro_f1']} of {n_planned}",
        f"trajectory_accuracy: {aggregate['trajectory_accuracy']}",
        f"delta_accuracy: {aggregate['delta_accuracy']}",
        f"trajectory_macro_f1: {aggregate['trajectory_macro_f1']}",
        f"delta_macro_f1: {aggregate['delta_macro_f1']}",
        f"trajectory_mean_raw_events_per_window: {aggregate['trajectory_mean_raw_events_per_window']}",
        f"delta_mean_raw_events_per_window: {aggregate['delta_mean_raw_events_per_window']}",
        f"trajectory_events_per_second: {aggregate['trajectory_events_per_second']}",
        f"delta_events_per_second: {aggregate['delta_events_per_second']}",
        "",
        "Manifest:",
        "",
        *inspection_lines,
        "",
    ]
    if fold_reports:
        lines.append("Folds audited in this batch:")
        lines.append("")
        for report in fold_reports:
            lines.append(
                f"- subject {report['held_out_subject']}: {report['status']}, "
                f"consistent={report['consistent']}"
            )
        lines.append("")
    return "\n".join(lines)


def plan_batch_execution(
    statuses: Mapping[int, str],
    authorization: BatchAuthorization,
) -> list[int]:
    """Not-started subjects inside the authorization, in ascending order."""
    _validate_authorization(authorization)
    for subject in HELD_OUT_SUBJECTS:
        if subject not in statuses:
            raise SupervisorStop(f"manifest is missing held-out subject {subject}")
        _fold_status(statuses[subject])
    for subject in range(2, authorization.first_subject):
        status = _fold_status(statuses[subject])
        if status == "not-started":
            raise SupervisorStop(f"subject {subject} is not-started and would be skipped")
    chosen: list[int] = []
    for subject in range(authorization.first_subject, authorization.last_subject + 1):
        if len(chosen) >= authorization.max_new_folds:
            break
        status = _fold_status(statuses[subject])
        match status:
            case "complete":
                continue
            case "not-started":
                chosen.append(subject)
            case "incomplete" | "partial-score" | "attempted":
                raise SupervisorStop(f"subject {subject} is {status} and is not restartable")
            case _ as unreachable:
                _never(unreachable)
    return chosen


def run_authorized_batch(
    dataset: UciHarWindows,
    root: Path,
    authorization: BatchAuthorization,
    *,
    authorization_path: Path,
    repository_root: Path | None = None,
    audit_dir: Path,
    summary_path: Path,
    model_factory: Callable[[TrajectoryCandidate | DeltaCandidate], torch.nn.Module] | None = None,
    clock: Callable[[], float] | None = None,
    rss_bytes: Callable[[], int] | None = None,
    should_stop: Callable[[], bool] | None = None,
    on_phase: Callable[[str], None] | None = None,
    after_progress: Callable[[Mapping[str, object]], None] | None = None,
    before_audit: Callable[[Path, int], None] | None = None,
) -> dict[str, object]:
    """Run the authorized not-started folds one at a time, auditing each saved result."""
    if not isinstance(authorization, BatchAuthorization):
        raise SupervisorStop("a proposed batch is not an authorization")
    if authorization.permits_full_remainder:
        raise SupervisorStop("a batch authorization cannot permit the full remaining campaign")
    repository = _git_repository(root, repository_root)
    state = inspect_repository_state(repository)
    approved = load_batch_authorization(authorization_path)
    _require_authorization_record(authorization, approved, state)
    if _is_live_campaign(root) and state["worktree_clean"] is not True:
        raise SupervisorStop("live campaign requires a clean working tree")
    _validate_authorization(authorization)
    if not authorization.audit_required:
        raise SupervisorStop("a batch without an independent audit is not authorized")
    _confine_audit_outputs(audit_dir, summary_path, ())
    manifest = _preflight_manifest(root, authorization)
    if manifest is not None and manifest.get("campaign_status") == "stopped":
        raise SupervisorStop("stopped campaign cannot start another fold")
    statuses = _statuses_from_manifest(manifest)
    planned = plan_batch_execution(statuses, authorization)
    _reject_claims(root, planned)
    continuation = _open_batch_execution(root)
    if _blocked_by_interruption(continuation, planned):
        raise SupervisorStop("an interrupted claim blocks this batch", {"continuation": continuation})
    reconciliation = reconcile_completed_folds(root) if _manifest_file(root).is_file() else {
        "consistent": True,
        "folds": [],
        "mismatches": [],
    }
    if reconciliation["consistent"] is not True:
        raise SupervisorStop("completed folds do not reconcile", {"reconciliation": reconciliation})
    token = secrets.token_hex(32)
    _write_session(
        root,
        {
            "state": "active",
            "token_sha256": hashlib.sha256(token.encode("utf-8")).hexdigest(),
            "last_audit_consistent": None,
            "next_subject": planned[0] if planned else None,
            "automatic_restart": False,
        },
    )
    reports: list[dict[str, object]] = []
    executed: list[int] = []
    for index, subject in enumerate(planned):
        if subject in executed:
            raise SupervisorStop(f"subject {subject} would be retried")
        if index > 0:
            _prove_batch_session(root, token, subject)
        _reject_claims(root, (subject,))
        current = _statuses_from_manifest(_load_manifest(root)) if _manifest_file(root).is_file() else statuses
        if current[subject] != "not-started":
            raise SupervisorStop(f"subject {subject} is {current[subject]} and is not restartable")
        preserved = [item for item in HELD_OUT_SUBJECTS if item != subject]
        digest = _snapshot(root, preserved)
        try:
            run_outer_fold(
                dataset,
                subject,
                root,
                model_factory=model_factory,
                clock=clock,
                rss_bytes=rss_bytes,
                should_stop=should_stop,
                on_phase=on_phase,
                after_progress=after_progress,
            )
        except StageAStop as exc:
            executed.append(subject)
            _require_unchanged(root, preserved, digest)
            _finish_terminal_fold(
                root,
                subject,
                audit_dir,
                summary_path,
                reports,
                executed,
                continuation,
                before_audit,
            )
            latest = reports[-1]
            _write_session(
                root,
                {
                    "state": "active" if _may_continue(authorization, latest, str(exc)) else "halted",
                    "token_sha256": hashlib.sha256(token.encode("utf-8")).hexdigest(),
                    "last_audit_consistent": latest["consistent"] is True,
                    "next_subject": planned[index + 1] if index + 1 < len(planned) else None,
                    "automatic_restart": False,
                },
            )
            if not _may_continue(authorization, latest, str(exc)):
                _record_halt(root, str(exc))
                raise SupervisorStop(
                    str(exc),
                    _batch_report(executed, reports, continuation, summary_path),
                ) from exc
            continue
        except SupervisorStop:
            raise
        except Exception as exc:
            _record_halt(root, str(exc), held_out_subject=subject)
            raise SupervisorStop(str(exc)) from exc
        executed.append(subject)
        _require_unchanged(root, preserved, digest)
        if before_audit is not None:
            before_audit(root, subject)
        report = audit_saved_fold(root, subject)
        reports.append(report)
        _publish_or_halt(
            root,
            subject,
            audit_dir,
            summary_path,
            reports,
            token,
            report["consistent"] is True,
        )
        _append_supervisor_journal(
            root,
            {
                "kind": "fold",
                "held_out_subject": subject,
                "status": report["status"],
                "consistent": report["consistent"],
                "automatic_restart": False,
            },
        )
        if report["consistent"] is not True or report["status"] != "complete":
            _write_session(
                root,
                {
                    "state": "halted",
                    "token_sha256": hashlib.sha256(token.encode("utf-8")).hexdigest(),
                    "last_audit_consistent": False,
                    "next_subject": None,
                    "automatic_restart": False,
                },
            )
            reason = (
                f"subject {subject} failed its saved-record audit"
                if report["consistent"] is not True
                else f"subject {subject} is {report['status']} and is not restartable"
            )
            _record_halt(root, reason, held_out_subject=subject)
            raise SupervisorStop(reason, _batch_report(executed, reports, continuation, summary_path))
        _write_session(
            root,
            {
                "state": "active",
                "token_sha256": hashlib.sha256(token.encode("utf-8")).hexdigest(),
                "last_audit_consistent": True,
                "next_subject": planned[index + 1] if index + 1 < len(planned) else None,
                "automatic_restart": False,
            },
        )
    if manifest is None and not executed:
        return _batch_report(executed, reports, continuation, summary_path)
    if reports:
        _publish_or_halt(
            root,
            int(reports[-1]["held_out_subject"]),
            audit_dir,
            summary_path,
            reports,
            token,
            True,
        )
    return _batch_report(executed, reports, continuation, summary_path)


def _finish_terminal_fold(
    root: Path,
    subject: int,
    audit_dir: Path,
    summary_path: Path,
    reports: list[dict[str, object]],
    executed: list[int],
    continuation: Mapping[str, object],
    before_audit: Callable[[Path, int], None] | None,
) -> None:
    if before_audit is not None:
        before_audit(root, subject)
    report = audit_saved_fold(root, subject)
    reports.append(report)
    try:
        _write_documents(root, audit_dir, summary_path, reports)
    except Exception as exc:
        reason = f"audit report generation failed: {exc}"
        _record_halt(root, reason, held_out_subject=subject)
        raise SupervisorStop(reason) from exc
    _append_supervisor_journal(
        root,
        {
            "kind": "fold",
            "held_out_subject": subject,
            "status": report["status"],
            "consistent": report["consistent"],
            "automatic_restart": False,
            "restarted": False,
        },
    )
    if report["consistent"] is not True:
        _record_halt(root, f"subject {subject} failed its saved-record audit", held_out_subject=subject)
        raise SupervisorStop(
            f"subject {subject} failed its saved-record audit",
            _batch_report(executed, reports, continuation, summary_path),
        )


def _batch_report(
    executed: Sequence[int],
    reports: Sequence[Mapping[str, object]],
    continuation: Mapping[str, object],
    summary_path: Path,
) -> dict[str, object]:
    return {
        "executed_subjects": list(executed),
        "fold_audits": [dict(report) for report in reports],
        "continuation": dict(continuation),
        "summary_path": str(summary_path),
        "automatic_restart": False,
        "restarted_folds": [],
    }


def _preflight_manifest(root: Path, authorization: BatchAuthorization) -> dict[str, object] | None:
    path = _manifest_file(root)
    if path.is_symlink():
        raise SupervisorStop("manifest path is a symlink")
    if not path.exists():
        expected = dict(authorization.expected_statuses)
        if any(status != "not-started" for status in expected.values()):
            raise SupervisorStop("manifest is missing")
        return None
    manifest = _load_manifest(root)
    actual = {subject: str(entry["status"]) for subject, entry in _entries(manifest).items()}
    expected = dict(authorization.expected_statuses)
    if actual != expected:
        raise SupervisorStop("manifest statuses do not match the authorized state")
    return manifest


def _statuses_from_manifest(manifest: Mapping[str, object] | None) -> dict[int, str]:
    if manifest is None:
        return {subject: "not-started" for subject in HELD_OUT_SUBJECTS}
    return {subject: str(entry["status"]) for subject, entry in _entries(manifest).items()}


def _validate_authorization(authorization: BatchAuthorization) -> None:
    if authorization.protocol_version != PROTOCOL_VERSION:
        raise SupervisorStop("protocol version does not match the frozen stage-A protocol")
    if authorization.audit_required is not True:
        raise SupervisorStop("a batch without an independent audit is not authorized")
    if authorization.permits_full_remainder:
        raise SupervisorStop("a batch authorization cannot permit the full remaining campaign")
    if len(authorization.git_commit) != 40 or any(character not in "0123456789abcdef" for character in authorization.git_commit):
        raise SupervisorStop("batch authorization git commit must be 40 hexadecimal characters")
    try:
        plan_stage_a_fold(authorization.first_subject)
        plan_stage_a_fold(authorization.last_subject)
    except ValueError as exc:
        raise SupervisorStop(str(exc)) from exc
    if authorization.first_subject > authorization.last_subject:
        raise SupervisorStop("batch subject range is empty")
    width = authorization.last_subject - authorization.first_subject + 1
    if authorization.max_new_folds < 1 or authorization.max_new_folds > width:
        raise SupervisorStop("max_new_folds is outside the authorized subject range")
    seen: list[int] = []
    for subject, status in authorization.expected_statuses:
        _fold_status(status)
        seen.append(int(subject))
    if tuple(seen) != HELD_OUT_SUBJECTS:
        raise SupervisorStop("expected manifest statuses must name subjects 2..29 in order")
    if authorization.permit_resource_cap_continuation and authorization.stop_after_incomplete_or_partial:
        raise SupervisorStop("resource-cap continuation requires the incomplete-fold stop to be disabled")


def _open_batch_execution(root: Path) -> dict[str, object]:
    """Start a batch only through reviewed continuation or a lock that is absent.

    A flock already held by this process is not a supervisor session and
    does not skip ``reviewed_campaign_continuation``.
    """
    lock_path = _campaign_lock_path(root)
    if _this_process_holds_campaign_lock(root):
        raise SupervisorStop("campaign execution is still active")
    if lock_path.is_symlink():
        raise SupervisorStop("campaign lock path is a symlink")
    if lock_path.exists():
        try:
            continued = reviewed_campaign_continuation(root)
        except ValueError as exc:
            raise SupervisorStop(str(exc)) from exc
        record = dict(continued)
        record["lock_unlinked"] = True
        if record.get("automatic_restart") is not False or record.get("restarted_folds") not in ([], None):
            raise SupervisorStop("reviewed continuation restarted a fold")
        if record.get("procedure") != "reviewed-continuation":
            raise SupervisorStop("stopped worker lock was not reviewed")
    else:
        record = {
            "procedure": "no-campaign-lock",
            "automatic_restart": False,
            "restarted_folds": [],
            "lock_unlinked": False,
        }
    _append_supervisor_journal(root, {"kind": "continuation", **record})
    return record


def _prove_batch_session(root: Path, token: str, subject: int) -> None:
    """Require the session token, a passed audit, and the flock acquired by this batch."""
    if not _this_process_holds_campaign_lock(root):
        raise SupervisorStop("campaign session lost the flock")
    record = _read_session(root)
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    if record.get("token_sha256") != digest or record.get("state") != "active":
        raise SupervisorStop("campaign session is not owned by this batch")
    if record.get("last_audit_consistent") is not True:
        raise SupervisorStop("previous fold audit did not pass")
    if record.get("next_subject") != subject:
        raise SupervisorStop(f"subject {subject} is outside the active batch session")


def _may_continue(authorization: BatchAuthorization, report: Mapping[str, object], reason: str) -> bool:
    if report.get("consistent") is not True:
        return False
    if report.get("status") not in {"incomplete", "partial-score"}:
        return False
    if authorization.stop_after_incomplete_or_partial or not authorization.permit_resource_cap_continuation:
        return False
    text = reason.removeprefix("partial-score:")
    return text in {"wall_clock", "rss"}


def _blocked_by_interruption(continuation: Mapping[str, object], planned: Sequence[int]) -> bool:
    interrupted = continuation.get("interrupted_folds")
    if not isinstance(interrupted, list):
        return False
    return any(int(subject) in planned for subject in interrupted)


def _reject_claims(root: Path, subjects: Sequence[int]) -> None:
    for subject in subjects:
        plan = plan_stage_a_fold(subject)
        paths = plan["artifact_paths"]
        if not isinstance(paths, dict):
            raise SupervisorStop("fold entry is missing its artifact paths")
        claim = (root / str(paths["trajectory_calibration"])).parent / "claim.lock"
        if claim.is_symlink():
            raise SupervisorStop(f"subject {subject} claim path is a symlink")
        if claim.exists():
            raise SupervisorStop(f"subject {subject} is already claimed and cannot be restarted")


def _is_live_repository(repository_root: Path) -> bool:
    return repository_root.resolve() == _REPOSITORY_ROOT.resolve() or _is_live_campaign(repository_root)


def _publish_or_halt(
    root: Path,
    subject: int,
    audit_dir: Path,
    summary_path: Path,
    reports: Sequence[Mapping[str, object]],
    token: str,
    audit_consistent: bool,
) -> None:
    """Write Markdown after the scientific record exists. A write failure does not reopen the fold."""
    try:
        _write_documents(root, audit_dir, summary_path, reports)
    except Exception as exc:
        _write_session(
            root,
            {
                "state": "halted",
                "token_sha256": hashlib.sha256(token.encode("utf-8")).hexdigest(),
                "last_audit_consistent": audit_consistent,
                "next_subject": None,
                "automatic_restart": False,
            },
        )
        reason = f"audit report generation failed: {exc}"
        _record_halt(root, reason, held_out_subject=subject)
        raise SupervisorStop(reason) from exc


def _is_live_campaign(root: Path) -> bool:
    if root.resolve() == _REPOSITORY_ROOT.resolve():
        return True
    live = (_REPOSITORY_ROOT / "outputs/results/stage_a/manifest.json").resolve()
    candidate = _manifest_file(root).resolve()
    return live.exists() and candidate == live


def _git_repository(campaign_root: Path, requested: Path | None) -> Path:
    if _is_live_campaign(campaign_root):
        if requested is not None and requested.resolve() != _REPOSITORY_ROOT.resolve():
            raise SupervisorStop("live campaign git state cannot be substituted")
        return _REPOSITORY_ROOT
    if requested is None:
        raise SupervisorStop("batch repository root is missing")
    return requested


def _git(repository_root: Path, *args: str) -> str:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SupervisorStop("repository git state could not be inspected") from exc
    return completed.stdout.strip()


def _authorization_body(authorization: BatchAuthorization, worktree_porcelain: str) -> dict[str, object]:
    return {
        "approved": True,
        "audit_required": authorization.audit_required,
        "expected_statuses": [[subject, status] for subject, status in authorization.expected_statuses],
        "first_subject": authorization.first_subject,
        "git_commit": authorization.git_commit,
        "last_subject": authorization.last_subject,
        "max_new_folds": authorization.max_new_folds,
        "permit_resource_cap_continuation": authorization.permit_resource_cap_continuation,
        "permits_full_remainder": authorization.permits_full_remainder,
        "procedure": "stage-a-batch-authorization",
        "protocol_version": authorization.protocol_version,
        "stop_after_incomplete_or_partial": authorization.stop_after_incomplete_or_partial,
        "worktree_porcelain": worktree_porcelain,
    }


def _require_authorization_record(
    authorization: BatchAuthorization,
    record: Mapping[str, object],
    state: Mapping[str, str | bool],
) -> None:
    if record.get("git_commit") != state.get("git_commit"):
        raise SupervisorStop("authorization record does not match the repository HEAD")
    if record.get("worktree_porcelain") != state.get("worktree_porcelain"):
        raise SupervisorStop("authorization record does not match the working tree")
    body = _authorization_body(authorization, str(state.get("worktree_porcelain", "")))
    comparable = {key: value for key, value in record.items() if key != "record_sha256"}
    if comparable != body:
        raise SupervisorStop("authorization record does not match the batch request")


def _sha256_json(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _audit_roster(entry: Mapping[str, object], plan: Mapping[str, object], failures: list[str]) -> None:
    configuration = entry.get("configuration")
    if not isinstance(configuration, dict):
        if entry.get("status") == "not-started":
            return
        if entry.get("status") == "attempted" and configuration is None:
            failures.append("attempted fold is missing its configuration")
        if entry.get("status") not in {"not-started", "attempted"}:
            failures.append("fold is missing its configuration")
        return
    if [int(subject) for subject in configuration["calibration_subjects"]] != list(plan["calibration_subjects"]):  # type: ignore[index]
        failures.append("calibration roster does not match the fold plan")
    if [int(subject) for subject in configuration["fit_subjects"]] != list(plan["fit_subjects"]):  # type: ignore[index]
        failures.append("fit roster does not match the fold plan")
    if configuration.get("reuses_subject1_winners") is not False:
        failures.append("fold reuses subject-1 winners")
    budgets = configuration.get("budgets")
    current = plan["budgets"]
    if not isinstance(budgets, dict) or not isinstance(current, dict):
        failures.append("fold budgets are missing")
        return
    for key in (
        "trajectory_calibration_steps",
        "delta_calibration_steps",
        "representative_fit_steps",
        "outer_score_optimizer_steps",
        "max_rss_bytes",
    ):
        if budgets.get(key) != current.get(key):
            failures.append(f"frozen budget {key} changed")
    if [float(gain) for gain in budgets["trajectory_candidates"]] != [float(gain) for gain in TRAJECTORY_GAINS]:
        failures.append("trajectory candidate list changed")
    saved_delta = [(float(pair[0]), float(pair[1])) for pair in budgets["delta_candidates"]]
    if saved_delta != [(float(gain), float(threshold)) for gain, threshold in DELTA_CANDIDATES]:
        failures.append("delta candidate list changed")


def _audit_subjects(
    entry: Mapping[str, object],
    held_out_subject: int,
    journal: Sequence[Mapping[str, object]],
    failures: list[str],
) -> None:
    encoded = entry.get("encoded_subjects")
    subjects = [int(subject) for subject in encoded] if isinstance(encoded, list) else []
    if 1 in subjects or 30 in subjects:
        failures.append("subject 1 or subject 30 was encoded")
    for row in journal:
        for key in ("subject_id", "score_subject_id", "active_inner_score_subject"):
            value = row.get(key)
            if value in (1, 30):
                failures.append("subject 1 or subject 30 appears in the journal")
    status = _fold_status(entry["status"])
    if status == "incomplete" and held_out_subject in subjects:
        failures.append("outer subject was encoded before both models were frozen")
    if status == "complete" and held_out_subject not in subjects:
        failures.append("complete fold did not encode the held-out subject")


def _audit_claim(root: Path, entry: Mapping[str, object], failures: list[str]) -> None:
    if entry.get("status") == "not-started":
        return
    directory = _fold_directory(root, entry)
    claim = directory / "claim.lock"
    record_path = directory / "claim.json"
    if not claim.is_file():
        failures.append("fold claim file is missing")
        return
    if not record_path.is_file():
        failures.append("claim.json is missing")
        return
    payload = json.loads(record_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("restartable") is not False:
        failures.append("claim is restartable")
    if int(payload.get("held_out_subject", -1)) != int(entry["held_out_subject"]):
        failures.append("claim subject does not match the manifest")


def _audit_candidates(entry: Mapping[str, object], status: FoldStatus, failures: list[str]) -> None:
    if status not in {"complete", "partial-score"}:
        return
    records = entry.get("candidate_records")
    selected = entry.get("selected")
    if not isinstance(records, dict) or not isinstance(selected, dict):
        failures.append("candidate records are missing")
        return
    expected_counts = {"trajectory": 3, "delta": 9}
    for method in ("trajectory", "delta"):
        method_records = records.get(method)
        if not isinstance(method_records, list) or len(method_records) != expected_counts[method]:
            failures.append(f"{method} candidate count is not {expected_counts[method]}")
            continue
        losses: list[list[float]] = []
        spikes: list[list[float]] = []
        for record in method_records:
            if not isinstance(record, dict):
                failures.append(f"{method} candidate record is missing")
                continue
            subject_losses = [float(value) for value in record["subject_losses"]]
            subject_spikes = [float(value) for value in record["subject_spike_counts"]]
            if len(subject_losses) != 5 or len(subject_spikes) != 5:
                failures.append(f"{method} candidate did not score five subjects")
            eligible = all(math.isfinite(loss) and math.isfinite(spike) and spike > 0 for loss, spike in zip(subject_losses, subject_spikes, strict=True))
            if record.get("eligible") is not eligible:
                failures.append(f"{method} eligibility does not match the saved losses and spikes")
            if eligible:
                aggregate = float(mean_subject_losses(subject_losses))
                stored = record.get("aggregate_score")
                if stored is None or abs(float(stored) - aggregate) > 0.0:
                    failures.append(f"{method} aggregate is not the unweighted mean cross-entropy")
            elif record.get("aggregate_score") is not None:
                failures.append(f"{method} ineligible candidate stored an aggregate")
            losses.append(subject_losses)
            spikes.append(subject_spikes)
        if len(losses) != expected_counts[method]:
            continue
        chosen = select_stage_a_candidate(method, losses, spikes)
        expected = _selected_mapping(chosen)
        actual = selected.get(method)
        if not isinstance(actual, dict) or _selected_mapping_from_record(method, actual) != expected:
            failures.append(
                f"{method} winner was not selected from this fold's records with the 1e-5 earlier-candidate tie rule"
            )


def _audit_steps(
    entry: Mapping[str, object],
    status: FoldStatus,
    journal: Sequence[Mapping[str, object]],
    failures: list[str],
) -> None:
    step_rows = [row for row in journal if row.get("kind") == "optimizer_step"]
    completed = [int(row["optimizer_steps_completed"]) for row in step_rows]
    if completed != list(range(1, len(completed) + 1)):
        failures.append("optimizer steps are not contiguous")
    if status == "complete":
        if len(completed) != FOLD_OPTIMIZER_STEPS:
            failures.append(f"complete fold does not have {FOLD_OPTIMIZER_STEPS} optimizer steps")
        if int(entry.get("optimizer_steps_taken") or -1) != FOLD_OPTIMIZER_STEPS:
            failures.append("manifest optimizer step total is not 1968")
        if entry.get("score_optimizer_steps") != 0:
            failures.append("scoring took optimizer steps")
        inner = [row for row in journal if row.get("kind") == "inner_score"]
        if len(inner) != 360:
            failures.append("complete fold does not have 360 inner-score rows")
        for stage, expected in (
            ("trajectory-calibration", 360),
            ("delta-calibration", 1080),
            ("trajectory-fit", REPRESENTATIVE_FIT_STEPS),
            ("delta-fit", REPRESENTATIVE_FIT_STEPS),
        ):
            count = sum(1 for row in step_rows if row.get("active_stage") == stage)
            if count != expected:
                failures.append(f"{stage} optimizer steps are {count}")
        if any(row.get("kind") == "optimizer_step" and str(row.get("active_stage", "")).startswith("outer-score") for row in journal):
            failures.append("outer scoring recorded an optimizer step")


def _audit_resources(
    entry: Mapping[str, object],
    status: FoldStatus,
    journal: Sequence[Mapping[str, object]],
    failures: list[str],
) -> None:
    peak = _peak_rss(journal)
    if peak is None:
        if status == "complete":
            failures.append("peak RSS was not recorded")
        return
    if peak > MAX_RSS_BYTES:
        failures.append("peak RSS exceeded the frozen cap")
    if status != "complete":
        return
    elapsed = _stage_elapsed(journal)
    for stage, cap in _STAGE_CAPS.items():
        observed = elapsed.get(stage)
        if observed is None:
            failures.append(f"{stage} elapsed time was not recorded")
        elif observed >= cap:
            failures.append(f"{stage} reached its frozen time cap")
    if entry.get("stop_reason") not in (None,):
        failures.append("complete fold has a stop reason")


def _audit_scores(
    root: Path,
    entry: Mapping[str, object],
    status: FoldStatus,
    journal: Sequence[Mapping[str, object]],
    failures: list[str],
) -> dict[str, object]:
    outer = [row for row in journal if row.get("kind") == "outer_score"]
    training = [row for row in journal if row.get("kind") in {"optimizer_step", "inner_score"}]
    if outer and training and journal.index(outer[0]) < journal.index(training[-1]):
        failures.append("outer scoring started before training records ended")
    if status == "incomplete" and outer:
        failures.append("incomplete fold has outer-score rows")
    if status != "complete":
        return {"outer_journal_rows": len(outer)}
    if any(int(row.get("optimizer_steps_completed") or 0) != 0 for row in outer if "optimizer_steps_completed" in row):
        failures.append("outer-score journal recorded optimizer steps")
    loaded: dict[str, dict[str, object]] = {}
    directories = _fold_directory(root, entry)
    for method in ("trajectory", "delta"):
        path = directories / f"{method}_score.json"
        if not path.is_file():
            failures.append(f"{method} score file is missing")
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            failures.append(f"{method} score file is not an object")
            continue
        loaded[method] = payload
        rows = payload.get("event_windows")
        if not isinstance(rows, list) or not rows:
            failures.append(f"{method} score file has no rows")
            continue
        truths = [int(row["activity_id"]) for row in rows if isinstance(row, dict)]
        predictions = [int(row["predicted_activity_id"]) for row in rows if isinstance(row, dict)]
        metrics = classification_metrics(truths, predictions)
        if metrics["confusion_matrix"] != payload.get("confusion_matrix"):
            failures.append(f"{method} confusion matrix does not match its rows")
        if metrics["accuracy"] != payload.get("accuracy") or metrics["macro_f1"] != payload.get("macro_f1"):
            failures.append(f"{method} accuracy or macro-F1 does not match its rows")
        if payload.get("optimizer_steps") != 0 or payload.get("metrics_are_complete") is not True:
            failures.append(f"{method} score file is not a finished zero-step score")
        raw_total = sum(int(row["total"]) for row in rows if isinstance(row, dict))
        spike_total = sum(int(row["snn_spike_count"]) for row in rows if isinstance(row, dict))
        if raw_total != int(payload.get("raw_encoder_event_total", -1)):
            failures.append(f"{method} raw encoder total does not match its rows")
        if spike_total != int(payload.get("neural_snn_spike_count", -1)):
            failures.append(f"{method} neural spike total does not match its rows")
        stream_names = TRAJECTORY_STREAMS if method == "trajectory" else DELTA_STREAM_NAMES
        for row in rows:
            if not isinstance(row, dict):
                continue
            streams = row.get("streams")
            if not isinstance(streams, dict) or sum(int(streams[name]) for name in stream_names) != int(row["total"]):
                failures.append(f"{method} stream counts do not sum to the row total")
                break
        summary = summarize_event_counts([row for row in rows if isinstance(row, dict)], stream_names)
        if payload.get("event_summary") != summary:
            failures.append(f"{method} event summary does not match its rows")
        method_journal = [row for row in outer if row.get("method") == method]
        if len(method_journal) != len(rows):
            failures.append(f"{method} journal rows do not match the score file")
        else:
            for saved, journal_row in zip(rows, method_journal, strict=True):
                if not isinstance(saved, dict):
                    continue
                for key in ("row_index", "activity_id", "predicted_activity_id", "total", "snn_spike_count"):
                    if saved.get(key) != journal_row.get(key):
                        failures.append(f"{method} journal row differs from the score file")
                        break
    if "trajectory" in loaded and "delta" in loaded:
        trajectory_rows = loaded["trajectory"].get("event_windows")
        delta_rows = loaded["delta"].get("event_windows")
        if isinstance(trajectory_rows, list) and isinstance(delta_rows, list):
            if [row.get("row_index") for row in trajectory_rows if isinstance(row, dict)] != [
                row.get("row_index") for row in delta_rows if isinstance(row, dict)
            ]:
                failures.append("trajectory and delta score rows are not the same windows")
            if [row.get("activity_id") for row in trajectory_rows if isinstance(row, dict)] != [
                row.get("activity_id") for row in delta_rows if isinstance(row, dict)
            ]:
                failures.append("trajectory and delta true labels differ")
            if len(outer) != len(trajectory_rows) + len(delta_rows):
                failures.append("outer-score journal count does not match the two score files")
        per_method = {
            method: _public_metrics(payload)
            for method, payload in loaded.items()
        }
        return per_method
    return {}


def _public_metrics(payload: Mapping[str, object]) -> dict[str, object]:
    rows = payload.get("event_windows")
    truths: list[int] = []
    predictions: list[int] = []
    if isinstance(rows, list):
        for row in rows:
            if isinstance(row, dict):
                truths.append(int(row["activity_id"]))
                predictions.append(int(row["predicted_activity_id"]))
    metrics = classification_metrics(truths, predictions)
    counts = metrics["confusion_matrix"]
    matrix = counts["counts"] if isinstance(counts, dict) else []
    return {
        "accuracy": payload.get("accuracy"),
        "macro_f1": payload.get("macro_f1"),
        "confusion_matrix": matrix,
        "per_class": _per_class(matrix) if isinstance(matrix, list) else {},
        "raw_encoder_event_total": payload.get("raw_encoder_event_total"),
        "neural_snn_spike_count": payload.get("neural_snn_spike_count"),
        "mean_raw_events_per_window": (
            None
            if not isinstance(rows, list) or not rows or "raw_encoder_event_total" not in payload
            else float(payload["raw_encoder_event_total"]) / len(rows)  # type: ignore[arg-type]
        ),
        "events_per_second": (
            None
            if not isinstance(rows, list) or not rows or "raw_encoder_event_total" not in payload
            else float(payload["raw_encoder_event_total"]) / len(rows) / WINDOW_SECONDS  # type: ignore[arg-type]
        ),
        "optimizer_steps": payload.get("optimizer_steps"),
        "n_windows": len(rows) if isinstance(rows, list) else 0,
    }


def _per_class(counts: object) -> dict[str, dict[str, float | None]]:
    if not isinstance(counts, list) or len(counts) != 6:
        return {}
    report: dict[str, dict[str, float | None]] = {}
    for activity in range(1, 7):
        row = counts[activity - 1]
        if not isinstance(row, list):
            continue
        support = sum(int(value) for value in row)
        true_positive = int(row[activity - 1])
        predicted_count = sum(int(counts[other][activity - 1]) for other in range(6) if isinstance(counts[other], list))
        precision = None if predicted_count == 0 else true_positive / predicted_count
        recall = None if support == 0 else true_positive / support
        denominator = (0 if precision is None else 2 * true_positive + (predicted_count - true_positive) + (support - true_positive))
        f1 = 0.0 if support == 0 or denominator == 0 else (2.0 * true_positive) / denominator
        report[ACTIVITY_NAMES[activity]] = {
            "precision": precision,
            "recall": recall,
            "f1": None if support == 0 else f1,
            "support": support,
        }
    return report


def _audit_checkpoints(
    root: Path,
    entry: Mapping[str, object],
    status: FoldStatus,
    journal: Sequence[Mapping[str, object]],
    failures: list[str],
) -> dict[str, object]:
    checkpoints = entry.get("checkpoints")
    outer = any(row.get("kind") == "outer_score" for row in journal)
    if status in {"complete", "partial-score"} or outer:
        if not isinstance(checkpoints, dict):
            failures.append("outer subject was scored before both checkpoints were recorded")
            return {}
    if not isinstance(checkpoints, dict):
        return {}
    report: dict[str, object] = {}
    paths = entry.get("artifact_paths")
    if not isinstance(paths, dict):
        failures.append("checkpoint paths are missing")
        return {}
    fit_complete = {"trajectory-fit": False, "delta-fit": False}
    for row in journal:
        if row.get("kind") == "optimizer_step" and row.get("active_stage") in fit_complete:
            if int(row.get("stage_optimizer_steps") or 0) == REPRESENTATIVE_FIT_STEPS:
                fit_complete[str(row["active_stage"])] = True
        if row.get("kind") == "outer_score" and not all(fit_complete.values()):
            failures.append("outer scoring started before both 264-step fits")
            break
    for method, stage in (("trajectory", "trajectory-fit"), ("delta", "delta-fit")):
        record = checkpoints.get(method)
        relative = paths.get(f"{method}_checkpoint")
        if not isinstance(record, dict) or not isinstance(relative, str):
            if status in {"complete", "partial-score"} or outer:
                failures.append(f"{method} checkpoint record is missing")
            continue
        path = root / relative
        if "stage_a" not in path.as_posix() or f"fold_{int(entry['held_out_subject']):02d}" not in path.as_posix():
            failures.append(f"{method} checkpoint is outside this fold")
            continue
        if not path.is_file():
            failures.append(f"{method} checkpoint file is missing")
            continue
        try:
            state = torch.load(path, map_location="cpu")
            digest = _state_sha256(state)
        except (OSError, RuntimeError, ValueError):
            failures.append(f"{method} checkpoint could not be hashed")
            continue
        if digest != record.get("sha256"):
            failures.append(f"{method} checkpoint hash does not match the manifest")
        if status in {"complete", "partial-score"} and fit_complete[stage] is not True:
            failures.append(f"{method} fit did not record {REPRESENTATIVE_FIT_STEPS} steps before scoring")
        report[method] = {
            "state_sha256": digest,
            "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "manifest_sha256": record.get("sha256"),
        }
    return report


def _write_documents(
    root: Path,
    audit_dir: Path,
    summary_path: Path,
    reports: Sequence[Mapping[str, object]],
) -> None:
    subjects = tuple(int(report["held_out_subject"]) for report in reports)
    _confine_audit_outputs(audit_dir, summary_path, subjects)
    for report in reports:
        subject = int(report["held_out_subject"])
        target = _confine(audit_dir, audit_dir / f"uci_har_stage_a_fold{subject:02d}_audit.md")
        text = render_fold_audit(report)
        if target.exists():
            if target.read_text(encoding="utf-8") != text:
                raise SupervisorStop("finalized fold audit report cannot be overwritten")
            continue
        _atomic_bytes(target, text.encode("utf-8"))
    if _manifest_file(root).is_file():
        _atomic_bytes(
            _confine(audit_dir, summary_path),
            render_campaign_summary(_load_manifest(root), reports).encode("utf-8"),
        )


def _render_scores(scores: Mapping[str, object]) -> list[str]:
    lines = ["Saved outer scores:", ""]
    raw_totals: dict[str, int] = {}
    for method in ("trajectory", "delta"):
        payload = scores.get(method)
        if not isinstance(payload, dict):
            continue
        lines.append(
            f"- {method}: accuracy {payload.get('accuracy')}, macro-F1 {payload.get('macro_f1')}, "
            f"windows {payload.get('n_windows')}, raw encoder events {payload.get('raw_encoder_event_total')}, "
            f"neural spikes {payload.get('neural_snn_spike_count')}, "
            f"mean raw events/window {payload.get('mean_raw_events_per_window')}, "
            f"events/second {payload.get('events_per_second')}, "
            f"scoring optimizer steps {payload.get('optimizer_steps')}."
        )
        total = payload.get("raw_encoder_event_total")
        if isinstance(total, int):
            raw_totals[method] = total
        confusion = payload.get("confusion_matrix")
        if isinstance(confusion, list):
            lines.append(f"  {method} confusion, rows true and columns predicted: {confusion}")
        per_class = payload.get("per_class")
        if isinstance(per_class, dict):
            lines.append(f"  {method} per-class precision, recall, and F1: {per_class}")
    if "trajectory" in raw_totals and "delta" in raw_totals and raw_totals["delta"] != 0:
        lines.append(
            f"Trajectory/delta raw-event ratio: {raw_totals['trajectory'] / raw_totals['delta']}."
        )
    lines.append("")
    return lines


def _snapshot(root: Path, subjects: Sequence[int]) -> dict[str, str]:
    if not _manifest_file(root).is_file():
        return {}
    manifest = _load_manifest(root)
    entries = _entries(manifest)
    digests: dict[str, str] = {}
    for subject in subjects:
        entry = entries[subject]
        if entry.get("status") == "not-started" and not _fold_directory(root, entry).exists():
            continue
        directory = _fold_directory(root, entry)
        for path in sorted(directory.rglob("*")) if directory.exists() else []:
            if path.is_file() and not path.is_symlink():
                digests[str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
        paths = entry.get("artifact_paths")
        if isinstance(paths, dict):
            for relative in paths.values():
                candidate = root / str(relative)
                if candidate.is_file() and not candidate.is_symlink():
                    digests[str(candidate.resolve())] = hashlib.sha256(candidate.read_bytes()).hexdigest()
    return digests


def _require_unchanged(root: Path, subjects: Sequence[int], previous: Mapping[str, str]) -> None:
    if _snapshot(root, subjects) != dict(previous):
        raise SupervisorStop("an earlier fold file changed")


def _read_journal_strict(path: Path, failures: list[str]) -> list[dict[str, object]]:
    if not path.exists():
        return []
    if path.is_symlink():
        failures.append("journal path is a symlink")
        return []
    rows: list[dict[str, object]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            failures.append(f"journal line {line_number} is empty")
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            failures.append(f"journal line {line_number} is not JSON")
            continue
        if not isinstance(record, dict):
            failures.append(f"journal line {line_number} is not an object")
            continue
        rows.append(record)
    return rows


def _append_supervisor_journal(root: Path, record: Mapping[str, object]) -> None:
    path = root / "outputs/results/stage_a/supervisor_journal.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or path.parent.is_symlink():
        raise SupervisorStop("supervisor journal path is a symlink")
    line = json.dumps(dict(record), sort_keys=True) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def _confine_audit_outputs(audit_dir: Path, summary_path: Path, subjects: Sequence[int]) -> None:
    if audit_dir.is_symlink():
        raise SupervisorStop("audit directory is a symlink")
    _confine(audit_dir, summary_path)
    for subject in subjects:
        _confine(audit_dir, audit_dir / f"uci_har_stage_a_fold{subject:02d}_audit.md")


def _confine(directory: Path, path: Path) -> Path:
    if directory.is_symlink() or path.is_symlink() or path.parent.is_symlink():
        raise SupervisorStop("audit output path is a symlink")
    root = directory.resolve()
    candidate = path.parent.resolve() / path.name
    if candidate != root and root not in candidate.parents:
        raise SupervisorStop("audit output escaped its approved directory")
    if candidate in _PROTECTED_FOLD_AUDITS:
        raise SupervisorStop("completed fold audit reports cannot be overwritten")
    return candidate


def _atomic_bytes(path: Path, payload: bytes) -> None:
    if path.is_symlink() or path.parent.is_symlink():
        raise SupervisorStop("audit output path is a symlink")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor: int | None = None
    temporary: Path | None = None
    try:
        for _attempt in range(100):
            temporary = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp"
            try:
                descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                break
            except FileExistsError:
                temporary = None
        if descriptor is None or temporary is None:
            raise SupervisorStop("could not create an exclusive temporary file")
        view = payload
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("temporary file write failed")
            view = view[written:]
        os.fsync(descriptor)
        os.close(descriptor)
        descriptor = None
        os.replace(temporary, path)
        temporary = None
        _fsync_directory(path.parent)
    except Exception:
        if descriptor is not None:
            os.close(descriptor)
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise


def _fsync_directory(directory: Path) -> None:
    try:
        descriptor = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        return
    finally:
        os.close(descriptor)


def _write_session(root: Path, record: Mapping[str, object]) -> None:
    _atomic_bytes(
        root / "outputs/results/stage_a/supervisor_session.json",
        json.dumps(dict(record), sort_keys=True).encode("utf-8"),
    )


def _read_session(root: Path) -> dict[str, object]:
    path = root / "outputs/results/stage_a/supervisor_session.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SupervisorStop("campaign session record is missing")
    return payload


def _record_halt(root: Path, reason: str, *, held_out_subject: int | None = None) -> None:
    try:
        _append_supervisor_journal(
            root,
            {
                "kind": "halt",
                "reason": reason,
                "held_out_subject": held_out_subject,
                "automatic_restart": False,
                "restarted_folds": [],
            },
        )
    except OSError:
        return


def _entries(manifest: Mapping[str, object]) -> dict[int, dict[str, object]]:
    entries = manifest["entries"]
    if not isinstance(entries, list) or len(entries) != len(HELD_OUT_SUBJECTS):
        raise SupervisorStop("campaign manifest needs one entry for every held-out subject")
    found: dict[int, dict[str, object]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise SupervisorStop("manifest entry is missing")
        found[int(entry["held_out_subject"])] = entry
    if tuple(sorted(found)) != HELD_OUT_SUBJECTS:
        raise SupervisorStop("campaign manifest subjects must be 2..29")
    return found


def _fold_directory(root: Path, entry: Mapping[str, object]) -> Path:
    paths = entry.get("artifact_paths")
    if not isinstance(paths, dict):
        plan = plan_stage_a_fold(int(entry["held_out_subject"]))
        planned = plan["artifact_paths"]
        if not isinstance(planned, dict):
            raise SupervisorStop("fold entry is missing its artifact paths")
        relative = str(planned["trajectory_calibration"])
    else:
        relative = str(paths["trajectory_calibration"])
    return (root / relative).parent


def _manifest_file(root: Path) -> Path:
    return root / "outputs/results/stage_a/manifest.json"


def _optimizer_step_count(journal: Sequence[Mapping[str, object]]) -> int:
    return sum(1 for row in journal if row.get("kind") == "optimizer_step")


def _peak_rss(journal: Sequence[Mapping[str, object]]) -> int | None:
    values = [int(row["rss_bytes"]) for row in journal if "rss_bytes" in row]
    if not values:
        return None
    return max(values)


def _stage_elapsed(journal: Sequence[Mapping[str, object]]) -> dict[str, float]:
    elapsed: dict[str, float] = {}
    for row in journal:
        stage = row.get("active_stage")
        if isinstance(stage, str) and "elapsed_s" in row:
            elapsed[stage] = max(elapsed.get(stage, 0.0), float(row["elapsed_s"]))
    return elapsed


def _selected_mapping(candidate: TrajectoryCandidate | DeltaCandidate) -> dict[str, float]:
    if isinstance(candidate, TrajectoryCandidate):
        return {"gain": float(candidate.gain)}
    if isinstance(candidate, DeltaCandidate):
        return {"gain": float(candidate.gain), "threshold_g": float(candidate.threshold_g)}
    _never_candidate(candidate)


def _selected_mapping_from_record(method: str, record: Mapping[str, object]) -> dict[str, float]:
    match method:
        case "trajectory":
            return {"gain": float(record["gain"])}
        case "delta":
            return {"gain": float(record["gain"]), "threshold_g": float(record["threshold_g"])}
        case _ as unreachable:
            _never(unreachable)


def _joined(value: object) -> str:
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return str(value)


def _fold_status(value: object) -> FoldStatus:
    match value:
        case "not-started":
            return "not-started"
        case "incomplete":
            return "incomplete"
        case "partial-score":
            return "partial-score"
        case "complete":
            return "complete"
        case "attempted":
            return "attempted"
        case _:
            raise SupervisorStop(f"unknown fold status {value!r}")


def _never(value: NoReturn) -> NoReturn:
    raise AssertionError(value)


def _never_candidate(value: NoReturn) -> NoReturn:
    raise AssertionError(value)
