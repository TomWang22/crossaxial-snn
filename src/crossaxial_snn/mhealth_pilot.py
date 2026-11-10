"""Four full-window CPU training updates for the MHEALTH development protocol.

The pilot measures feasibility, not recognition quality. Only the configured
fit participant is loaded. Model architecture, all 500 timesteps and the
full within-window gradient are preserved. Every run has its own directory.
"""

from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import torch

from crossaxial_snn import encode_window, events_to_occupancy_frames
from crossaxial_snn.datasets.mhealth import (
    ACTIVITY_NAMES, EDGE_TRIM_SAMPLES, HOP_SAMPLES, MAJORITY_THRESHOLD,
    SAMPLE_RATE_HZ, WINDOW_SAMPLES, MHealthWindow, load_mhealth,
)
from crossaxial_snn.datasets.mhealth_signal_processing import radial_log_with_gravity
from crossaxial_snn.paths import DatasetTrack, ensure_track_subdir, repo_root, track_config_root
from crossaxial_snn.three_branch import CrossAxialThreeBranch, ThreeBranchConfig
from crossaxial_snn.uci_har_feasibility import _ru_maxrss_bytes
from crossaxial_snn.uci_har_representative import _fit_window


def validate_settings(settings: dict) -> None:
    subjects = settings["subjects"]
    groups = [subjects[role] for role in ("fit", "development", "final_test")]
    flattened = [subject for group in groups for subject in group]
    if any(not group for group in groups) or sorted(flattened) != list(range(1, 11)):
        raise ValueError("Each MHEALTH participant must have exactly one nonempty split role")
    if settings["pilot_subject"] not in subjects["fit"]:
        raise ValueError("Pilot participant must belong to the fit split")
    if settings["input_gain"] != 2.0 or settings["cpu_threads"] < 1:
        raise ValueError("Expected gain 2 and at least one CPU thread")
    activities = settings["pilot_activity_ids"]
    if len(activities) != 4 or len(set(activities)) != 4 or not set(activities).issubset(ACTIVITY_NAMES):
        raise ValueError("Pilot requires four distinct retained activity IDs")
    for name in ("learning_rate", "max_pilot_peak_rss_gib", "max_pilot_elapsed_s"):
        if not np.isfinite(settings[name]) or settings[name] <= 0:
            raise ValueError(f"{name} must be positive and finite")


def select_pilot_windows(windows, activities) -> tuple[MHealthWindow, ...]:
    selected = []
    for activity in activities:
        match = next((w for w in windows if w.activity_id == activity and w.label_fraction == 1.0), None)
        if match is None:
            raise ValueError(f"No pure-label pilot window for activity {activity}")
        selected.append(match)
    return tuple(selected)


def prepare_window(window: MHealthWindow, gain: float, *, raw_xyz: bool = False) -> tuple[torch.Tensor, ...]:
    if raw_xyz:
        coordinates = window.acceleration_g
    else:
        if window.bandpass_g is None or window.lowpass_g is None:
            raise ValueError("Filtered components are required for radial-log input")
        coordinates = radial_log_with_gravity(window.bandpass_g, window.lowpass_g)
    planes = events_to_occupancy_frames(encode_window(coordinates), t_len=len(coordinates))
    frames = []
    for plane in planes:
        values = plane.astype(np.float32)
        values *= gain
        frames.append(torch.from_numpy(values).unsqueeze(0))
    return tuple(frames)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _save_report(path: Path, report: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _check_budget(settings: dict, started: float) -> None:
    if _ru_maxrss_bytes() > settings["max_pilot_peak_rss_gib"] * 1024 ** 3:
        raise RuntimeError("Pilot exceeded its peak-memory budget between steps")
    if perf_counter() - started > settings["max_pilot_elapsed_s"]:
        raise RuntimeError("Pilot exceeded its time budget between steps")


def save_checkpoint(path: Path, model, optimizer, report: dict) -> None:
    """Publish a complete pilot snapshot only after successful serialization."""
    state = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "report": report,
        "completed_steps": len(report["steps"]),
    }
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    # Readback is deliberately weights-only; checkpoint contains basic values
    # and tensors, so it does not require arbitrary Python object loading.
    restored = torch.load(temporary, map_location="cpu", weights_only=True)
    if restored["completed_steps"] != state["completed_steps"]:
        raise ValueError("Checkpoint step count failed readback")
    for name, value in state["model_state_dict"].items():
        torch.testing.assert_close(restored["model_state_dict"][name], value, rtol=0, atol=0)
    temporary.replace(path)


def run_pilot() -> Path:
    config_path = track_config_root(DatasetTrack.MHEALTH) / "development_v1.json"
    settings = json.loads(config_path.read_text())
    validate_settings(settings)
    torch.set_num_threads(settings["cpu_threads"])
    torch.manual_seed(settings["seed"])
    print(f"Fit participants: {settings['subjects']['fit']}; development: {settings['subjects']['development']}; final: {settings['subjects']['final_test']}", flush=True)
    subject = settings["pilot_subject"]
    print(f"Loading only fit participant {subject} for the four-step pilot...", flush=True)
    dataset = load_mhealth(subject_ids=(subject,), filter_signals=True)
    windows = select_pilot_windows(dataset.windows, settings["pilot_activity_ids"])
    if any(w.subject_id != subject or w.acceleration_g.shape != (WINDOW_SAMPLES, 3) for w in windows):
        raise ValueError("Pilot windows do not match the configured participant/timing")

    config = ThreeBranchConfig(n_classes=len(ACTIVITY_NAMES), share_conv=True)
    model = CrossAxialThreeBranch(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    run_dir = Path(tempfile.mkdtemp(prefix="cpu_pilot_", dir=ensure_track_subdir(DatasetTrack.MHEALTH, "experiments")))
    report_path = run_dir / "report.json"
    checkpoint_path = run_dir / "checkpoint.pt"
    code_paths = [
        Path(__file__),
        repo_root() / "src/crossaxial_snn/datasets/mhealth.py",
        repo_root() / "src/crossaxial_snn/datasets/mhealth_signal_processing.py",
        repo_root() / "src/crossaxial_snn/encoder.py",
        repo_root() / "src/crossaxial_snn/events_to_frames.py",
        repo_root() / "src/crossaxial_snn/three_branch.py",
        repo_root() / "src/crossaxial_snn/uci_har_representative.py",
        repo_root() / "src/crossaxial_snn/uci_har_calibration.py",
    ]
    report = {
        "status": "running", "purpose": "four-step CPU training feasibility pilot",
        "settings": settings, "model_config": asdict(config),
        "config_sha256": _sha256(config_path),
        "code_sha256": {str(path.relative_to(repo_root())): _sha256(path) for path in code_paths},
        "source_path": dataset.reports[subject].source_path,
        "source_sha256": _sha256(Path(dataset.reports[subject].source_path)),
        "torch_version": str(torch.__version__), "snntorch_version": version("snntorch"),
        "sample_rate_hz": SAMPLE_RATE_HZ, "window_samples": WINDOW_SAMPLES,
        "hop_samples": HOP_SAMPLES, "edge_trim_samples": EDGE_TRIM_SAMPLES,
        "majority_threshold": MAJORITY_THRESHOLD, "class_ids": list(ACTIVITY_NAMES),
        "loaded_subject_ids": list(dataset.reports),
        "preprocessing": "full-recording filters, radial-log band-pass + low-pass, then occupancy gain 2",
        "steps": [], "development_scored": False, "final_test_scored": False,
        "peak_process_rss_bytes": _ru_maxrss_bytes(),
    }
    _save_report(report_path, report)
    initial_conv = model.conv.weight.detach().clone()
    initial_readout = model.readout.weight.detach().clone()
    started = perf_counter()
    print(f"Run directory: {run_dir}", flush=True)
    try:
        for step, window in enumerate(windows, start=1):
            _check_budget(settings, started)
            print(f"Step {step}/4: participant {subject}, activity {window.activity_id}...", flush=True)
            step_start = perf_counter()
            frames = prepare_window(window, settings["input_gain"])
            encoded_at = perf_counter()
            loss = _fit_window(model, optimizer, frames, window.class_index)
            trained_at = perf_counter()
            del frames
            optimizer.zero_grad(set_to_none=True)
            report["steps"].append({
                "step": step, "subject_id": window.subject_id, "activity_id": window.activity_id,
                "class_index": window.class_index, "start_index": window.start_index,
                "end_index": window.end_index, "label_fraction": window.label_fraction,
                "loss": loss, "finite_gradients": True,
                "encode_s": encoded_at - step_start, "train_s": trained_at - encoded_at,
                "encode_and_train_s": trained_at - step_start,
                "peak_process_rss_bytes": _ru_maxrss_bytes(),
            })
            report["peak_process_rss_bytes"] = _ru_maxrss_bytes()
            report["elapsed_s"] = perf_counter() - started
            save_checkpoint(checkpoint_path, model, optimizer, report)
            _save_report(report_path, report)
            print(f"  loss={loss:.4f}, train={trained_at - encoded_at:.2f} s, peak RSS={_ru_maxrss_bytes() / 1024**3:.2f} GiB", flush=True)
            _check_budget(settings, started)

        report["conv_weight_change_l1"] = float((model.conv.weight.detach() - initial_conv).abs().sum())
        report["readout_weight_change_l1"] = float((model.readout.weight.detach() - initial_readout).abs().sum())
        if report["conv_weight_change_l1"] == 0 or report["readout_weight_change_l1"] == 0:
            raise ValueError("Pilot did not update both convolution and readout weights")
        report["mean_step_s_after_first"] = float(np.mean([s["encode_and_train_s"] for s in report["steps"][1:]]))
        report["status"] = "complete"
        report["elapsed_s"] = perf_counter() - started
        report["peak_process_rss_bytes"] = _ru_maxrss_bytes()
        save_checkpoint(checkpoint_path, model, optimizer, report)
        _save_report(report_path, report)
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
        report["peak_process_rss_bytes"] = _ru_maxrss_bytes()
        report["elapsed_s"] = perf_counter() - started
        _save_report(report_path, report)
        raise

    print("Pilot complete: convolution and readout weights changed.", flush=True)
    print(f"Mean encode+train time after first step: {report['mean_step_s_after_first']:.2f} s/window", flush=True)
    print(f"Peak process RSS: {report['peak_process_rss_bytes'] / 1024**3:.2f} GiB", flush=True)
    print(f"Checkpoint: {checkpoint_path}", flush=True)
    print(f"Report: {report_path}", flush=True)
    return report_path
