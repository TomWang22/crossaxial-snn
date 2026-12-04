"""Synthetic stage-A supervisor tests. No UCI archive reads and no real campaign."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn

from crossaxial_snn.delta_encoding import encode_delta_window
from crossaxial_snn.encoder import encode_window
from crossaxial_snn.uci_har import ACTIVITY_NAMES, UciHarWindows
from crossaxial_snn.uci_har_calibration import DeltaCandidate, TrajectoryCandidate
from crossaxial_snn.uci_har_stage_a import HELD_OUT_SUBJECTS
from crossaxial_snn.uci_har_stage_a_run import StageAStop, ensure_manifest
from crossaxial_snn.uci_har_stage_a_supervisor import (
    PROTOCOL_VERSION,
    BatchAuthorization,
    SupervisorStop,
    _write_documents,
    audit_saved_fold,
    inspect_campaign,
    inspect_repository_state,
    plan_batch_execution,
    proposed_subjects_7_to_9,
    run_authorized_batch,
    write_approved_batch_authorization,
)

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "a" * 40


class Scripted(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))

    def forward_train(
        self,
        first: torch.Tensor,
        second: torch.Tensor,
        third: torch.Tensor,
    ) -> SimpleNamespace:
        logits = torch.zeros(1, 6) + self.weight
        return SimpleNamespace(logits=logits, spike_counts=torch.ones(1))


class Boom:
    def __getattr__(self, name: str) -> object:
        raise AssertionError(f"dataset accessed via {name}")


def _dataset() -> UciHarWindows:
    rows: list[np.ndarray] = []
    subjects: list[int] = []
    activities: list[int] = []
    for subject, marker in ((1, 101.0), (30, 130.0)):
        for activity in range(1, 7):
            rows.append(np.full((4, 3), marker, dtype=np.float64))
            subjects.append(subject)
            activities.append(activity)
    for subject in range(2, 30):
        for activity in range(1, 7):
            for copy in range(2):
                signal = np.zeros((4, 3), dtype=np.float64)
                signal[0, 0] = float(subject)
                signal[0, 1] = float(activity)
                signal[0, 2] = float(copy)
                rows.append(signal)
                subjects.append(subject)
                activities.append(activity)
    return UciHarWindows(
        acceleration_g=np.stack(rows),
        activity_id=np.asarray(activities, dtype=np.int64),
        subject_id=np.asarray(subjects, dtype=np.int64),
        source_partition=np.asarray(["train"] * len(subjects)),
        activity_names=ACTIVITY_NAMES,
    )


def _factory(_candidate: TrajectoryCandidate | DeltaCandidate) -> Scripted:
    return Scripted()


def _expected(overrides: dict[int, str] | None = None) -> tuple[tuple[int, str], ...]:
    updates = overrides or {}
    return tuple((subject, updates.get(subject, "not-started")) for subject in HELD_OUT_SUBJECTS)


def _auth(**overrides: object) -> BatchAuthorization:
    payload: dict[str, object] = {
        "first_subject": 2,
        "last_subject": 4,
        "git_commit": COMMIT,
        "protocol_version": PROTOCOL_VERSION,
        "max_new_folds": 3,
        "expected_statuses": _expected(),
        "stop_after_incomplete_or_partial": True,
        "audit_required": True,
        "permits_full_remainder": False,
    }
    payload.update(overrides)
    return BatchAuthorization(**payload)  # type: ignore[arg-type]


def _git_commit(repo: Path) -> str:
    if not (repo / ".git").exists():
        repo.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
        (repo / "README").write_text("synthetic\n", encoding="utf-8")
        subprocess.run(["git", "add", "README"], cwd=repo, check=True, capture_output=True)
        subprocess.run(
            ["git", "-c", "user.email=test@example.com", "-c", "user.name=test", "commit", "-m", "synthetic"],
            cwd=repo,
            check=True,
            capture_output=True,
        )
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _bind(campaign: Path, authorization: BatchAuthorization) -> tuple[BatchAuthorization, Path, Path]:
    repo = campaign / "repo"
    bound = replace(authorization, git_commit=_git_commit(repo))
    path = campaign / "batch_authorization.json"
    write_approved_batch_authorization(path, bound, repo)
    return bound, path, repo


def _run(root: Path, dataset: object, authorization: BatchAuthorization, **overrides: object) -> dict[str, object]:
    if root.resolve() == ROOT.resolve():
        raise AssertionError("the live campaign is not a synthetic batch root")
    bound, authorization_path, repository = _bind(root, authorization)
    options: dict[str, object] = {
        "model_factory": _factory,
        "clock": lambda: 0.0,
        "rss_bytes": lambda: 0,
    }
    options.update(overrides)
    return run_authorized_batch(
        dataset,  # type: ignore[arg-type]
        root,
        bound,
        authorization_path=authorization_path,
        repository_root=repository,
        audit_dir=root / "audits",
        summary_path=root / "audits" / "summary.md",
        **options,  # type: ignore[arg-type]
    )


def _statuses(root: Path) -> dict[int, str]:
    manifest = json.loads((root / "outputs/results/stage_a/manifest.json").read_text(encoding="utf-8"))
    return {int(entry["held_out_subject"]): str(entry["status"]) for entry in manifest["entries"]}


def _hold_campaign_lock(root: Path) -> subprocess.Popen[str]:
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; "
            "from crossaxial_snn.uci_har_stage_a_run import hold_campaign_lock_for_parent; "
            "hold_campaign_lock_for_parent(Path(sys.argv[1]))",
            str(root),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )
    assert proc.stdout is not None
    ready = proc.stdout.readline()
    if ready.strip() != "ready":
        stderr = proc.stderr.read() if proc.stderr is not None else ""
        raise AssertionError(f"worker did not become ready: {ready!r} {stderr}")
    return proc


def _stop_on_first_step(progress: dict[str, object]) -> None:
    if progress["kind"] == "optimizer_step":
        raise StageAStop("wall_clock", {})


def test_proposed_batch_is_not_an_authorization(tmp_path: Path) -> None:
    proposal = proposed_subjects_7_to_9()
    assert proposal["authorized"] is False
    assert proposal["first_subject"] == 7
    assert proposal["last_subject"] == 9
    assert proposal["max_new_folds"] == 3
    assert proposal["full_campaign_authorized"] is False
    assert proposal["executed"] is False
    assert proposal["stop_on_incomplete"] is True
    assert proposal["permit_resource_cap_continuation"] is False
    assert proposal["max_new_folds"] == 3
    assert proposal["audit_required"] is True
    with pytest.raises(SupervisorStop, match="not an authorization"):
        run_authorized_batch(
            Boom(),  # type: ignore[arg-type]
            tmp_path,
            proposal,  # type: ignore[arg-type]
            authorization_path=tmp_path / "missing.json",
            repository_root=tmp_path,
            audit_dir=tmp_path / "audits",
            summary_path=tmp_path / "audits" / "summary.md",
        )


def test_authorization_bounds_and_ascending_plan() -> None:
    statuses = {subject: "not-started" for subject in HELD_OUT_SUBJECTS}
    assert plan_batch_execution(statuses, _auth(first_subject=2, last_subject=9, max_new_folds=3)) == [2, 3, 4]
    with pytest.raises(SupervisorStop, match="would be skipped"):
        plan_batch_execution(statuses, _auth(first_subject=3, last_subject=4, max_new_folds=1))
    statuses[2] = "incomplete"
    with pytest.raises(SupervisorStop, match="not restartable"):
        plan_batch_execution(
            statuses,
            _auth(expected_statuses=_expected({2: "incomplete"}), max_new_folds=2),
        )
    assert plan_batch_execution(
        statuses,
        _auth(
            first_subject=3,
            last_subject=4,
            max_new_folds=1,
            expected_statuses=_expected({2: "incomplete"}),
        ),
    ) == [3]


def test_subjects_1_and_30_are_rejected_before_the_dataset_is_used(tmp_path: Path) -> None:
    for subject in (1, 30):
        with pytest.raises(SupervisorStop, match="2\\.\\.29"):
            _run(
                tmp_path,
                Boom(),
                _auth(first_subject=subject, last_subject=subject, max_new_folds=1),
            )
    assert not (tmp_path / "outputs/results/stage_a").exists()


def test_repository_campaign_and_full_remainder_are_refused(tmp_path: Path) -> None:
    lock = ROOT / "outputs/results/stage_a/campaign.lock"
    stage = ROOT / "outputs/results/stage_a"
    if not lock.is_file() or not stage.is_dir():
        pytest.skip("local Stage A campaign.lock is not in this checkout")
    before = lock.read_bytes()
    names_before = {path.name for path in stage.iterdir()}
    with pytest.raises(SupervisorStop, match="clean working tree"):
        write_approved_batch_authorization(tmp_path / "live.json", _auth(git_commit="a" * 40), ROOT)
    assert not (tmp_path / "live.json").exists()
    forged = tmp_path / "forged.json"
    forged.write_text(json.dumps({"approved": False, "git_commit": "a" * 40}), encoding="utf-8")
    with pytest.raises(SupervisorStop, match="cannot be substituted"):
        run_authorized_batch(
            Boom(),  # type: ignore[arg-type]
            ROOT,
            _auth(),
            authorization_path=forged,
            repository_root=tmp_path,
            audit_dir=tmp_path / "audits",
            summary_path=tmp_path / "audits" / "summary.md",
        )
    state = inspect_repository_state(ROOT)
    mismatched = _auth(git_commit="b" * 40)
    synthetic_repo = tmp_path / "synthetic-repo"
    write_approved_batch_authorization(
        tmp_path / "synthetic.json",
        replace(mismatched, git_commit=_git_commit(synthetic_repo)),
        synthetic_repo,
    )
    with pytest.raises(SupervisorStop, match="repository HEAD|working tree|not authorized"):
        run_authorized_batch(
            Boom(),  # type: ignore[arg-type]
            ROOT,
            replace(mismatched, git_commit=str(state["git_commit"])),
            authorization_path=tmp_path / "synthetic.json",
            repository_root=ROOT,
            audit_dir=tmp_path / "audits",
            summary_path=tmp_path / "audits" / "summary.md",
        )
    assert lock.read_bytes() == before
    assert {path.name for path in stage.iterdir()} == names_before
    with pytest.raises(SupervisorStop, match="full remaining"):
        _run(tmp_path, Boom(), _auth(permits_full_remainder=True))
    bound, path, repo = _bind(tmp_path, _auth())
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace(bound.git_commit, "c" * 40), encoding="utf-8")
    with pytest.raises(SupervisorStop, match="altered|not approved"):
        run_authorized_batch(
            Boom(),  # type: ignore[arg-type]
            tmp_path,
            bound,
            authorization_path=path,
            repository_root=repo,
            audit_dir=tmp_path / "audits",
            summary_path=tmp_path / "audits" / "summary.md",
        )
    assert not (tmp_path / "outputs/results/stage_a/manifest.json").exists()


def test_three_folds_run_in_order_and_stop_at_the_batch_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[float] = []
    real_encode = encode_window
    real_delta = encode_delta_window

    def spy_encode(signal: np.ndarray) -> np.ndarray:
        if float(np.max(signal)) in {101.0, 130.0}:
            raise AssertionError("sealed acceleration was encoded")
        seen.append(float(signal[0, 0]))
        return real_encode(signal)

    def spy_delta(signal: np.ndarray, threshold_g: float) -> np.ndarray:
        if float(np.max(signal)) in {101.0, 130.0}:
            raise AssertionError("sealed acceleration was encoded")
        seen.append(float(signal[0, 0]))
        return real_delta(signal, threshold_g)

    monkeypatch.setattr("crossaxial_snn.uci_har_stage_a_run.encode_window", spy_encode)
    monkeypatch.setattr("crossaxial_snn.uci_har_stage_a_run.encode_delta_window", spy_delta)

    def fail_campaign(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("run_campaign was called")

    monkeypatch.setattr("crossaxial_snn.uci_har_stage_a_run.run_campaign", fail_campaign)
    report = _run(tmp_path, _dataset(), _auth(last_subject=6, max_new_folds=3))
    assert report["executed_subjects"] == [2, 3, 4]
    assert report["automatic_restart"] is False
    assert report["restarted_folds"] == []
    statuses = _statuses(tmp_path)
    assert statuses[2] == "complete"
    assert statuses[3] == "complete"
    assert statuses[4] == "complete"
    assert statuses[5] == "not-started"
    assert statuses[6] == "not-started"
    assert 1 not in seen and 30 not in seen
    for subject in (2, 3, 4):
        audited = audit_saved_fold(tmp_path, subject)
        assert audited["consistent"] is True
        assert audited["failures"] == []
        text = " ".join(
            (tmp_path / "audits" / f"uci_har_stage_a_fold{subject:02d}_audit.md")
            .read_text(encoding="utf-8")
            .split()
        )
        assert "This is not conventional leave-one-subject-out cross-validation." in text
        assert "overlap by 50%" in text
        assert "Representative-fit losses: not recorded." in text
        assert "scoring optimizer steps 0" in text
    summary = (tmp_path / "audits" / "summary.md").read_text(encoding="utf-8")
    assert "n_accuracy: 3 of 28" in summary
    assert "Preliminary equal-subject summary" in summary
    assert "subject 5: not-started" in summary
    assert (tmp_path / "outputs/results/stage_a/campaign.lock").is_file()
    with pytest.raises(SupervisorStop, match="manifest statuses"):
        _run(tmp_path, Boom(), _auth(last_subject=6, max_new_folds=3))


def _fold_digest(root: Path, subject: int) -> dict[str, str]:
    directory = root / "outputs/results/stage_a" / f"fold_{subject:02d}"
    digests: dict[str, str] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            digests[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


def test_failed_second_audit_blocks_the_third_fold(tmp_path: Path) -> None:
    earlier: dict[str, str] = {}

    def corrupt(root: Path, subject: int) -> None:
        if subject != 3:
            return
        earlier.update(_fold_digest(root, 2))
        path = root / "outputs/results/stage_a/fold_03" / "trajectory_score.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["confusion_matrix"]["counts"][0][0] += 1
        path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(SupervisorStop, match="failed its saved-record audit"):
        _run(
            tmp_path,
            _dataset(),
            _auth(last_subject=4, max_new_folds=3),
            before_audit=corrupt,
        )
    statuses = _statuses(tmp_path)
    assert statuses[2] == "complete"
    assert statuses[3] == "complete"
    assert statuses[4] == "not-started"
    assert _fold_digest(tmp_path, 2) == earlier
    audited = audit_saved_fold(tmp_path, 3)
    assert audited["consistent"] is False
    manifest = json.loads((tmp_path / "outputs/results/stage_a/manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["entries"]:
        encoded = entry.get("encoded_subjects") or []
        assert 1 not in encoded and 30 not in encoded
    journal = (tmp_path / "outputs/results/stage_a/supervisor_journal.jsonl").read_text(encoding="utf-8")
    assert '"kind": "halt"' in journal
    assert not (tmp_path / "outputs/results/stage_a/fold_01").exists()
    assert not (tmp_path / "outputs/results/stage_a/fold_30").exists()


def test_partial_score_status_is_not_restarted(tmp_path: Path) -> None:
    ensure_manifest(tmp_path)
    manifest_path = tmp_path / "outputs/results/stage_a/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest["entries"]:
        if int(entry["held_out_subject"]) == 2:
            entry["status"] = "partial-score"
            entry["stop_reason"] = "wall_clock"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(SupervisorStop, match="do not reconcile|not restartable"):
        _run(
            tmp_path,
            Boom(),
            _auth(
                expected_statuses=_expected({2: "partial-score"}),
                max_new_folds=1,
            ),
        )
    assert _statuses(tmp_path)[2] == "partial-score"
    assert _statuses(tmp_path)[3] == "not-started"


def test_interrupted_training_is_not_retried(tmp_path: Path) -> None:
    with pytest.raises(SupervisorStop, match="wall_clock"):
        _run(tmp_path, _dataset(), _auth(last_subject=4, max_new_folds=3), after_progress=_stop_on_first_step)
    assert _statuses(tmp_path)[2] == "incomplete"
    assert _statuses(tmp_path)[3] == "not-started"
    journal = (tmp_path / "outputs/results/stage_a/fold_02/journal.jsonl").read_text(encoding="utf-8")
    assert journal.count('"kind": "optimizer_step"') == 1
    with pytest.raises(SupervisorStop, match="manifest statuses"):
        _run(tmp_path, Boom(), _auth())
    with pytest.raises(SupervisorStop, match="not restartable"):
        _run(
            tmp_path,
            Boom(),
            _auth(expected_statuses=_expected({2: "incomplete"})),
        )
    assert journal.count('"kind": "optimizer_step"') == 1


def test_stop_after_incomplete_can_be_disabled_without_retrying(tmp_path: Path) -> None:
    report = _run(
        tmp_path,
        _dataset(),
        _auth(
            last_subject=4,
            max_new_folds=2,
            stop_after_incomplete_or_partial=False,
            permit_resource_cap_continuation=True,
        ),
        after_progress=_stop_on_first_step,
    )
    assert report["executed_subjects"] == [2, 3]
    assert report["restarted_folds"] == []
    assert _statuses(tmp_path) == {
        **{subject: "not-started" for subject in HELD_OUT_SUBJECTS},
        2: "incomplete",
        3: "incomplete",
    }
    first = tmp_path / "outputs/results/stage_a/fold_02/journal.jsonl"
    second = tmp_path / "outputs/results/stage_a/fold_03/journal.jsonl"
    assert first.read_text(encoding="utf-8").count('"kind": "optimizer_step"') == 1
    assert second.read_text(encoding="utf-8").count('"kind": "optimizer_step"') == 1


def test_journal_manifest_mismatch_blocks_the_next_fold(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; "
            "from crossaxial_snn.uci_har_stage_a_run import ensure_manifest; "
            "ensure_manifest(Path(sys.argv[1]))",
            str(tmp_path),
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    manifest_path = tmp_path / "outputs/results/stage_a/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest["entries"]:
        if int(entry["held_out_subject"]) == 2:
            entry["status"] = "incomplete"
            entry["stop_reason"] = "wall_clock"
            entry["progress"] = {"optimizer_steps_completed": 0}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    journal = tmp_path / "outputs/results/stage_a/fold_02/journal.jsonl"
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text(
        json.dumps(
            {
                "kind": "optimizer_step",
                "optimizer_steps_completed": 1,
                "active_stage": "trajectory-calibration",
                "elapsed_s": 0.0,
                "rss_bytes": 0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    audited = audit_saved_fold(tmp_path, 2)
    assert audited["consistent"] is False
    assert any("journal optimizer steps differ" in failure for failure in audited["failures"])
    with pytest.raises(SupervisorStop, match="do not reconcile"):
        _run(
            tmp_path,
            Boom(),
            _auth(
                first_subject=3,
                last_subject=4,
                max_new_folds=1,
                expected_statuses=_expected({2: "incomplete"}),
            ),
        )
    assert _statuses(tmp_path)[3] == "not-started"


def test_live_lock_is_left_in_place_and_a_dead_worker_is_recorded(tmp_path: Path) -> None:
    proc = _hold_campaign_lock(tmp_path)
    lock = tmp_path / "outputs/results/stage_a/campaign.lock"
    before = lock.read_bytes()
    try:
        with pytest.raises(SupervisorStop, match="still active"):
            _run(tmp_path, Boom(), _auth(max_new_folds=1))
        assert lock.read_bytes() == before
        assert not (tmp_path / "outputs/results/stage_a/fold_02/claim.lock").exists()
    finally:
        proc.kill()
        proc.wait(timeout=10)
    with pytest.raises(SupervisorStop, match="wall_clock"):
        _run(tmp_path, _dataset(), _auth(max_new_folds=1), after_progress=_stop_on_first_step)
    journal = (tmp_path / "outputs/results/stage_a/supervisor_journal.jsonl").read_text(encoding="utf-8")
    assert '"procedure": "reviewed-continuation"' in journal
    assert '"automatic_restart": false' in journal
    assert '"restarted_folds": []' in journal
    assert _statuses(tmp_path)[2] == "incomplete"
    assert _statuses(tmp_path)[3] == "not-started"


def test_duplicate_claim_and_stopped_campaign_do_not_start_a_fold(tmp_path: Path) -> None:
    ensure_manifest(tmp_path)
    claim = tmp_path / "outputs/results/stage_a/fold_02/claim.lock"
    claim.parent.mkdir(parents=True, exist_ok=True)
    claim.write_text("held_out=2\n", encoding="utf-8")
    with pytest.raises(SupervisorStop, match="already claimed"):
        _run(tmp_path, Boom(), _auth(max_new_folds=1))
    assert _statuses(tmp_path)[2] == "not-started"
    claim.unlink()
    manifest_path = tmp_path / "outputs/results/stage_a/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["campaign_status"] = "stopped"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(SupervisorStop, match="stopped campaign"):
        _run(tmp_path, Boom(), _auth(max_new_folds=1))
    assert _statuses(tmp_path)[2] == "not-started"


def test_supervisor_source_does_not_unlink_the_lock_or_call_run_campaign() -> None:
    source = (ROOT / "src/crossaxial_snn/uci_har_stage_a_supervisor.py").read_text(encoding="utf-8")
    assert "same-process-reentry" not in source
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {"unlink", "remove"}:
            owner = node.func.value
            if not (isinstance(owner, ast.Name) and owner.id == "temporary"):
                raise AssertionError(node.func.attr)
        if isinstance(node, ast.Name) and node.id == "run_campaign":
            raise AssertionError("run_campaign")
        if isinstance(node, ast.Attribute) and node.attr == "run_campaign":
            raise AssertionError("run_campaign")


def test_report_generation_failure_preserves_the_completed_fold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved: dict[str, bytes] = {}

    def fail(root: Path, audit_dir: Path, summary_path: Path, reports: object) -> None:
        folder = root / "outputs/results/stage_a/fold_02"
        saved["trajectory"] = (folder / "trajectory_score.json").read_bytes()
        saved["delta"] = (folder / "delta_score.json").read_bytes()
        raise OSError("report generation failed")

    monkeypatch.setattr("crossaxial_snn.uci_har_stage_a_supervisor._write_documents", fail)
    with pytest.raises(SupervisorStop, match="audit report generation failed"):
        _run(tmp_path, _dataset(), _auth(last_subject=4, max_new_folds=2))
    folder = tmp_path / "outputs/results/stage_a/fold_02"
    assert (folder / "trajectory_score.json").read_bytes() == saved["trajectory"]
    assert (folder / "delta_score.json").read_bytes() == saved["delta"]
    assert _statuses(tmp_path)[2] == "complete"
    assert _statuses(tmp_path)[3] == "not-started"
    journal = (tmp_path / "outputs/results/stage_a/supervisor_journal.jsonl").read_text(encoding="utf-8")
    assert "audit report generation failed" in journal
    monkeypatch.undo()

    def forbid(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("completed fold was rerun")

    monkeypatch.setattr("crossaxial_snn.uci_har_stage_a_supervisor.run_outer_fold", forbid)
    with pytest.raises(SupervisorStop):
        _run(
            tmp_path,
            Boom(),
            _auth(
                first_subject=2,
                last_subject=3,
                max_new_folds=1,
                expected_statuses=_expected({2: "complete"}),
            ),
        )
    assert _statuses(tmp_path)[2] == "complete"
    assert _statuses(tmp_path)[3] == "not-started"
    statuses = {subject: "not-started" for subject in HELD_OUT_SUBJECTS}
    statuses[2] = "complete"
    assert plan_batch_execution(
        statuses,
        _auth(
            first_subject=3,
            last_subject=4,
            max_new_folds=1,
            expected_statuses=_expected({2: "complete"}),
        ),
    ) == [3]


def test_partial_score_fold_stops_the_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(dataset: object, held_out: int, root: Path, **_kwargs: object) -> None:
        from crossaxial_snn.uci_har_stage_a_run import _finalize_stop, claim_fold

        claim_fold(root, held_out)
        _finalize_stop(root, held_out, "partial-score:wall_clock", [(held_out, "outer-score")])
        raise StageAStop("wall_clock", {})

    monkeypatch.setattr("crossaxial_snn.uci_har_stage_a_supervisor.run_outer_fold", fake_run)
    with pytest.raises(SupervisorStop):
        _run(tmp_path, _dataset(), _auth(last_subject=4, max_new_folds=2))
    assert _statuses(tmp_path)[2] == "partial-score"
    assert _statuses(tmp_path)[3] == "not-started"
    assert not (tmp_path / "outputs/results/stage_a/fold_03/claim.lock").exists()


def test_inspect_classifies_an_absent_manifest(tmp_path: Path) -> None:
    inspection = inspect_campaign(tmp_path)
    assert inspection["manifest_present"] is False
    assert inspection["not-started"] == list(HELD_OUT_SUBJECTS)
    assert inspection["complete"] == []


def test_flock_without_a_session_cannot_start_a_batch(tmp_path: Path) -> None:
    ensure_manifest(tmp_path)
    with pytest.raises(SupervisorStop, match="still active"):
        _run(tmp_path, Boom(), _auth(max_new_folds=1))
    journal = tmp_path / "outputs/results/stage_a/supervisor_journal.jsonl"
    if journal.exists():
        assert "same-process-reentry" not in journal.read_text(encoding="utf-8")
    assert _statuses(tmp_path)[2] == "not-started"


def test_two_supervisors_cannot_run_one_campaign(tmp_path: Path) -> None:
    started = threading.Event()
    release = threading.Event()
    errors: list[BaseException] = []

    def after_progress(progress: dict[str, object]) -> None:
        if progress["kind"] == "optimizer_step":
            started.set()
            assert release.wait(timeout=30)
            raise StageAStop("wall_clock", {})

    def other() -> None:
        try:
            assert started.wait(timeout=30)
            manifest = json.loads(
                (tmp_path / "outputs/results/stage_a/manifest.json").read_text(encoding="utf-8")
            )
            observed = {
                int(entry["held_out_subject"]): str(entry["status"]) for entry in manifest["entries"]
            }
            _run(
                tmp_path,
                Boom(),
                _auth(
                    first_subject=3,
                    last_subject=3,
                    max_new_folds=1,
                    expected_statuses=_expected(observed),
                ),
            )
        except BaseException as exc:  # noqa: BLE001 - the test records the supervisor refusal
            errors.append(exc)
            release.set()

    worker = threading.Thread(target=other)
    worker.start()
    try:
        with pytest.raises(SupervisorStop, match="wall_clock"):
            _run(tmp_path, _dataset(), _auth(max_new_folds=1), after_progress=after_progress)
    finally:
        release.set()
        worker.join(timeout=30)
    assert errors
    assert isinstance(errors[0], SupervisorStop)
    assert "still active" in str(errors[0])
    assert _statuses(tmp_path)[3] == "not-started"


def test_unexpected_exception_writes_a_halt_record(tmp_path: Path) -> None:
    def after_progress(progress: dict[str, object]) -> None:
        if progress["kind"] == "optimizer_step":
            raise RuntimeError("persistence failed")

    with pytest.raises(SupervisorStop, match="persistence failed"):
        _run(tmp_path, _dataset(), _auth(max_new_folds=2), after_progress=after_progress)
    journal = (tmp_path / "outputs/results/stage_a/supervisor_journal.jsonl").read_text(encoding="utf-8")
    assert '"kind": "halt"' in journal
    assert _statuses(tmp_path)[3] == "not-started"


def test_audit_outputs_stay_in_directory_and_spare_completed_reports(tmp_path: Path) -> None:
    protected = {
        path: path.read_bytes()
        for path in (ROOT / "docs").glob("uci_har_stage_a_fold0*_audit.md")
        if path.name in {f"uci_har_stage_a_fold{subject:02d}_audit.md" for subject in range(2, 7)}
    }
    if len(protected) != 5:
        pytest.skip("five local Stage A audit markdown files are not in this checkout")
    with pytest.raises(SupervisorStop, match="cannot be overwritten"):
        _write_documents(
            tmp_path,
            ROOT / "docs",
            ROOT / "docs" / "summary.md",
            ({"held_out_subject": 2, "status": "complete", "failures": []},),
        )
    assert {path: path.read_bytes() for path in protected} == protected
    assert not (ROOT / "docs" / "summary.md").exists()
    audit_dir = tmp_path / "audits"
    target = audit_dir / "uci_har_stage_a_fold02_audit.md"
    audit_dir.mkdir()
    target.write_text("finalized\n", encoding="utf-8")
    with pytest.raises(SupervisorStop, match="cannot be overwritten"):
        _write_documents(
            tmp_path,
            audit_dir,
            audit_dir / "summary.md",
            ({"held_out_subject": 2, "status": "complete", "failures": []},),
        )
    assert target.read_text(encoding="utf-8") == "finalized\n"
    with pytest.raises(SupervisorStop, match="escaped"):
        _write_documents(
            tmp_path,
            audit_dir,
            tmp_path / "outside.md",
            (),
        )
    assert not (tmp_path / "outside.md").exists()
