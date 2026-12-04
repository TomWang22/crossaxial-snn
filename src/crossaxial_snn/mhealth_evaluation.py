"""Frozen-checkpoint final evaluation, isolated from development and training."""

from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import torch

from crossaxial_snn.datasets.mhealth import ACTIVITY_NAMES, SAMPLE_RATE_HZ, WINDOW_SAMPLES, load_mhealth
from crossaxial_snn.mhealth_pilot import _save_report, _sha256, prepare_window, validate_settings
from crossaxial_snn.mhealth_training import (
    CONTINUATION_COMPATIBLE_HASHES, MHealthMeanXYZReadout, _model_inputs,
    _source_hashes, _window_key, fixed_class_metrics,
)
from crossaxial_snn.paths import DatasetTrack, assert_under_track, ensure_track_subdir, repo_root, track_config_root
from crossaxial_snn.three_branch import CrossAxialThreeBranch, ThreeBranchConfig, conv_out_size
from crossaxial_snn.uci_har_calibration import _release_hidden_state


def validate_checkpoint(checkpoint: dict) -> tuple[dict, str, ThreeBranchConfig]:
    """Validate a completed development checkpoint without loading final data."""
    report = checkpoint["report"]
    if report["status"] != "complete" or not report["development_scored"] or report["final_test_scored"]:
        raise ValueError("Select a completed development checkpoint that has not scored final data")
    if checkpoint["completed_steps"] != len(report["fit_window_keys"]) or len(report["steps"]) != checkpoint["completed_steps"]:
        raise ValueError("Selected checkpoint has incomplete fit progress")
    fingerprint = report["fingerprint"]
    settings = fingerprint["settings"]
    validate_settings(settings)
    current_settings = json.loads((track_config_root(DatasetTrack.MHEALTH) / "development_v1.json").read_text())
    if current_settings != settings:
        raise ValueError("Current development settings differ from the selected checkpoint")
    fit_ids = set(settings["subjects"]["fit"])
    dev_ids = set(settings["subjects"]["development"])
    if (not report["fit_window_keys"] or not report["development_window_keys"]
            or any(key[0] not in fit_ids for key in report["fit_window_keys"])
            or any(key[0] not in dev_ids for key in report["development_window_keys"])):
        raise ValueError("Selected checkpoint has invalid participant roles")
    if fingerprint["torch_version"] != str(torch.__version__) or fingerprint["snntorch_version"] != version("snntorch"):
        raise ValueError("Use the same torch and snntorch versions as the selected checkpoint")
    for path, digest in fingerprint["code_sha256"].items():
        if _sha256(repo_root() / path) != digest and digest not in CONTINUATION_COMPATIBLE_HASHES.get(path, set()):
            raise ValueError(f"Unreviewed code change since the selected checkpoint: {path}")
    mode = fingerprint.get("input_mode", "radial_log")
    if mode not in ("radial_log", "radial_log_mean_xyz", "raw_xyz"):
        raise ValueError("Unknown checkpoint input mode")
    values = dict(fingerprint["model_config"])
    values["spatial_pool"] = tuple(values["spatial_pool"])
    config = ThreeBranchConfig(**values)
    if not config.share_conv or config.n_classes != len(ACTIVITY_NAMES):
        raise ValueError("Expected the shared-convolution 11-class MHEALTH model")
    return settings, mode, config


def activity_summary(predictions: list[dict], config: ThreeBranchConfig) -> dict:
    """Counts refer to processed windows; overlaps count again when processed."""
    duration = len(predictions) * WINDOW_SAMPLES / SAMPLE_RATE_HZ
    timesteps = len(predictions) * WINDOW_SAMPLES
    inputs = np.asarray([p["input_active_pixels"] for p in predictions], dtype=np.int64).sum(axis=0)
    spikes = np.asarray([p["internal_lif_spikes"] for p in predictions], dtype=np.int64).sum(axis=0)
    neurons = config.out_channels * conv_out_size(224, config.kernel_size, config.stride, config.padding) ** 2
    return {
        "plane_order": ["XY", "YZ", "XZ"],
        "processed_window_duration_s": duration, "processed_timesteps": timesteps,
        "input_active_pixels_total_per_plane": inputs.tolist(),
        "input_active_pixels_total": int(inputs.sum()),
        "internal_lif_spikes_total_per_plane": spikes.tolist(),
        "internal_lif_spikes_total": int(spikes.sum()),
        "input_active_pixels_per_second_per_plane": (inputs / duration).tolist(),
        "input_active_pixels_per_second_total": float(inputs.sum() / duration),
        "internal_lif_spikes_per_second_per_plane": (spikes / duration).tolist(),
        "internal_lif_spikes_per_second_total": float(spikes.sum() / duration),
        "mean_input_active_pixels_per_timestep_per_plane": (inputs / timesteps).tolist(),
        "mean_internal_lif_spikes_per_timestep_per_plane": (spikes / timesteps).tolist(),
        "input_occupancy_fraction_per_plane": (inputs / (timesteps * 224 * 224)).tolist(),
        "lif_neurons_per_plane": neurons,
        "internal_lif_spikes_per_neuron_hz_per_plane": (spikes / (duration * neurons)).tolist(),
        "internal_lif_spikes_per_neuron_hz_all": float(spikes.sum() / (duration * neurons * 3)),
        "convention": "reset-state windows; overlapping samples count again; timestep entries are means, not time series",
        "scope": "Encoder counts are nonzero trajectory pixels before convolution, not amplitude sums. LIF counts are emitted spikes after convolution, not energy measurements. The optional mean XYZ readout is continuous and excluded from both counts.",
    }


def _plot_confusion(path: Path, metrics: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = np.asarray(metrics["confusion_matrix"])
    fig, axis = plt.subplots(figsize=(10, 9))
    picture = axis.imshow(matrix, cmap="Blues", vmin=0)
    labels = list(ACTIVITY_NAMES.values())
    axis.set(xticks=range(11), yticks=range(11), xticklabels=labels, yticklabels=labels,
             xlabel="Predicted activity", ylabel="True activity", title="MHEALTH final held-out evaluation")
    plt.setp(axis.get_xticklabels(), rotation=55, ha="right")
    for row in range(11):
        for column in range(11):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center",
                      color="white" if matrix[row, column] > matrix.max() / 2 else "black", fontsize=8)
    fig.colorbar(picture, ax=axis, label="Windows")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_final_evaluation(checkpoint_path: Path) -> Path:
    """Freeze one selection before loading final rows; reruns resume that selection."""
    checkpoint_path = assert_under_track(checkpoint_path, DatasetTrack.MHEALTH)
    digest = _sha256(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if _sha256(checkpoint_path) != digest:
        raise ValueError("Selected checkpoint changed while being read")
    settings, mode, config = validate_checkpoint(checkpoint)
    selected = checkpoint["report"]
    selection = {
        "checkpoint_path": str(checkpoint_path), "checkpoint_sha256": digest,
        "input_mode": mode, "epoch_number": selected.get("epoch_number", 1),
        "development_metrics": selected["development_metrics"],
        "selection_basis": "Checkpoint chosen using fixed 11-class development macro-F1 before final evaluation; no final-subject tuning",
        "settings": settings, "model_config": asdict(config),
        "training_fingerprint": selected["fingerprint"],
        "evaluation_code_sha256": _sha256(Path(__file__)),
    }
    # JSON round-trip normalizes tuple fields for comparison with saved JSON.
    selection = json.loads(json.dumps(selection))
    run_dir = ensure_track_subdir(DatasetTrack.MHEALTH, "experiments", "final_test_v1")
    report_path = run_dir / "report.json"
    with (run_dir / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("The final evaluation is already active") from exc
        if report_path.exists():
            report = json.loads(report_path.read_text())
            if report["selection"] != selection:
                raise ValueError("Final selection is already frozen; cannot replace its checkpoint, code or configuration")
            if report["status"] == "complete":
                _plot_confusion(run_dir / "final_confusion_matrix.png", report["final_metrics"])
                _print_result(report_path, report)
                return report_path
        else:
            report = {
                "status": "prepared", "selection": selection, "final_test_scored": False,
                "selection_frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                "final_data_access_started": False,
                "predictions": [], "scope": "One fixed subject-disjoint final evaluation; not LOSO",
            }
            _save_report(report_path, report)
        torch.set_num_threads(settings["cpu_threads"])
        model = MHealthMeanXYZReadout(config) if mode == "radial_log_mean_xyz" else CrossAxialThreeBranch(config)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()
        model.requires_grad_(False)
        initial_state = {name: value.clone() for name, value in model.state_dict().items()}
        final_ids = tuple(settings["subjects"]["final_test"])
        print(f"Frozen checkpoint: {checkpoint_path}", flush=True)
        print(f"Input mode: {mode}; final participants {final_ids}; no training.", flush=True)
        print(f"Run directory: {run_dir}", flush=True)
        try:
            report["final_data_access_started"] = True
            _save_report(report_path, report)
            dataset = load_mhealth(subject_ids=final_ids, filter_signals=mode != "raw_xyz")
            if (not dataset.windows or set(dataset.reports) != set(final_ids)
                    or any(w.subject_id not in final_ids or w.acceleration_g.shape != (WINDOW_SAMPLES, 3) for w in dataset.windows)):
                raise ValueError("Incomplete or unexpected final participant windows")
            data_identity = {"source_sha256": _source_hashes(dataset), "window_keys": [_window_key(w) for w in dataset.windows]}
            if "data_identity" in report and report["data_identity"] != data_identity:
                raise ValueError("Final data changed since the evaluation started")
            report["data_identity"] = data_identity
            if len(report["predictions"]) > len(dataset.windows):
                raise ValueError("Invalid saved final evaluation progress")
            report["status"] = "running"
            report.pop("error", None)
            _save_report(report_path, report)
            for index in range(len(report["predictions"]), len(dataset.windows)):
                window = dataset.windows[index]
                frames = prepare_window(window, settings["input_gain"], raw_xyz=mode == "raw_xyz")
                input_counts = [int(torch.count_nonzero(plane)) for plane in frames]
                with torch.inference_mode():
                    result = model.forward_train(*_model_inputs(frames, window, mode == "radial_log_mean_xyz"))
                if result.logits.shape != (1, 11) or not torch.isfinite(result.logits).all():
                    raise ValueError("Invalid final logits")
                spikes = result.spike_counts[0]
                if spikes.shape != (3,) or not torch.isfinite(spikes).all() or (spikes < 0).any() or (spikes != spikes.round()).any():
                    raise ValueError("Invalid emitted LIF spike counts")
                report["predictions"].append({
                    "window_index": index, "window_key": _window_key(window),
                    "true_activity_id": window.activity_id,
                    "predicted_activity_id": list(ACTIVITY_NAMES)[int(result.logits.argmax(dim=1).item())],
                    "input_active_pixels": input_counts, "internal_lif_spikes": spikes.to(torch.int64).tolist(),
                })
                _release_hidden_state(model)
                del frames, result, spikes
                # Cheap atomic JSON progress after each window; no optimizer exists.
                _save_report(report_path, report)
                if (index + 1) % 10 == 0 or index + 1 == len(dataset.windows):
                    print(f"Final evaluation {index + 1}/{len(dataset.windows)}", flush=True)
            for name, value in model.state_dict().items():
                torch.testing.assert_close(value, initial_state[name], rtol=0, atol=0)
            if _sha256(checkpoint_path) != digest:
                raise ValueError("Selected checkpoint changed during evaluation")
            predictions = report["predictions"]
            report["final_metrics"] = fixed_class_metrics(
                [p["true_activity_id"] for p in predictions], [p["predicted_activity_id"] for p in predictions],
            )
            report["final_activity"] = activity_summary(predictions, config)
            report["weights_unchanged"] = True
            report["final_test_scored"] = True
            report["status"] = "complete"
            _save_report(report_path, report)
        except (Exception, KeyboardInterrupt) as exc:
            report["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            report["error"] = str(exc)
            _save_report(report_path, report)
            print("Stopped. Rerun the same command to resume this frozen selection.", flush=True)
            raise
        _plot_confusion(run_dir / "final_confusion_matrix.png", report["final_metrics"])
        _print_result(report_path, report)
        return report_path


def _print_result(path: Path, report: dict) -> None:
    metrics, activity = report["final_metrics"], report["final_activity"]
    print(f"Final evaluation complete. Macro-F1={metrics['macro_f1']:.4f}, accuracy={metrics['accuracy']:.4f}", flush=True)
    print(f"Input activity: {activity['input_active_pixels_per_second_total']:.2f} active pixels/s; internal LIF: {activity['internal_lif_spikes_per_second_total']:.2f} spikes/s (three planes combined)", flush=True)
    print(f"Report: {path}\nConfusion matrix: {path.parent / 'final_confusion_matrix.png'}", flush=True)
