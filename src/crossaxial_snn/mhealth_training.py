"""One resumable MHEALTH development epoch. Final-test recordings stay excluded."""

from dataclasses import asdict, replace
import fcntl
from importlib.metadata import version
import json
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import torch

from crossaxial_snn.datasets.mhealth import ACTIVITY_NAMES, SAMPLE_RATE_HZ, WINDOW_SAMPLES, load_mhealth
from crossaxial_snn.mhealth_pilot import (
    _fit_window, _save_report, _sha256, prepare_window, save_checkpoint, validate_settings,
)
from crossaxial_snn.paths import DatasetTrack, assert_under_track, ensure_track_subdir, repo_root, track_config_root
from crossaxial_snn.three_branch import CrossAxialThreeBranch, ThreeBranchConfig, conv_out_size
from crossaxial_snn.uci_har_calibration import _release_hidden_state
from crossaxial_snn.uci_har_feasibility import _ru_maxrss_bytes


# Reviewed prior revisions preserve the original radial-log path while adding
# raw XYZ, the optional mean XYZ readout, and the next-epoch runner.
CONTINUATION_COMPATIBLE_HASHES = {
    "src/crossaxial_snn/mhealth_training.py": {
        "0c113d77ec603daec118a8e1d41d07fa9db1530cc72917c06f7372362c6a3a89",
        "132a62512b93f8d84a3fc658504b68f5ecced950fd9cab780300dd78827b2732",
        "5415185698ea8f671ec9d595d52b552c29b7af48e7b08ebc1587dc80e4e258b5",
    },
    "src/crossaxial_snn/mhealth_pilot.py": {
        "f5f4d7444bca1eed385ff66716e00431ee0e716ef0f71789521febcba1a50d1c",
    },
    "src/crossaxial_snn/uci_har_representative.py": {
        "6dda60ac5b9f6de6384c130db91f7afbfce8f652544e3ea1214b908f453518f2",
    },
}


def _validate_parent(parent: dict, fingerprint: dict, keys: list) -> None:
    report = parent["report"]
    if report["status"] != "complete" or not report["development_scored"] or report["final_test_scored"]:
        raise ValueError("Continue from a completed development epoch")
    if parent["completed_steps"] != len(keys) or len(report["steps"]) != len(keys):
        raise ValueError("Parent checkpoint does not contain one complete epoch")
    saved = dict(report["fingerprint"])
    saved.setdefault("input_mode", "radial_log")
    for path, digest in fingerprint["code_sha256"].items():
        previous = saved["code_sha256"].get(path)
        if previous != digest and previous not in CONTINUATION_COMPATIBLE_HASHES.get(path, set()):
            raise ValueError(f"Unreviewed code change since the parent checkpoint: {path}")
    saved["code_sha256"] = fingerprint["code_sha256"]
    if saved != fingerprint or report["fit_window_keys"] != keys:
        raise ValueError("Parent configuration, input mode or fit data do not match")


class MHealthMeanXYZReadout(CrossAxialThreeBranch):
    """Add three raw acceleration means to the linear SNN readout."""

    def __init__(self, config: ThreeBranchConfig) -> None:
        super().__init__(config)
        self.xyz_readout = torch.nn.Linear(3, config.n_classes, bias=False)
        torch.nn.init.zeros_(self.xyz_readout.weight)

    def _add_mean_xyz(self, output, mean_xyz):
        if mean_xyz.shape != (output.logits.shape[0], 3):
            raise ValueError("Mean XYZ must have shape (batch size, 3)")
        return replace(output, logits=output.logits + self.xyz_readout(mean_xyz))

    def forward(self, xy, yz, xz, mean_xyz):
        return self._add_mean_xyz(super().forward(xy, yz, xz), mean_xyz)

    def forward_train(self, xy, yz, xz, mean_xyz):
        return self._add_mean_xyz(super().forward_train(xy, yz, xz), mean_xyz)


def _model_inputs(frames, window, mean_xyz):
    if mean_xyz:
        xyz = torch.from_numpy(window.acceleration_g.mean(axis=0)).unsqueeze(0)
        return (*frames, xyz)
    return frames


def fixed_class_metrics(truths: list[int], predictions: list[int]) -> dict:
    """Fixed 11-class F1. Matrix rows are true IDs, columns predicted IDs."""
    if not truths or len(truths) != len(predictions):
        raise ValueError("Nonempty aligned truth/prediction lists are required")
    labels = list(ACTIVITY_NAMES)
    matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for truth, prediction in zip(truths, predictions):
        if truth not in ACTIVITY_NAMES or prediction not in ACTIVITY_NAMES:
            raise ValueError("Recognition labels must be activity IDs 1..11")
        matrix[truth - 1, prediction - 1] += 1
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    denominator = support + predicted
    scores = np.divide(2 * matrix.diagonal(), denominator, out=np.zeros(11), where=denominator > 0)
    return {
        "accuracy": float(matrix.trace() / matrix.sum()),
        "macro_f1": float(scores.mean()),
        "activity_ids": labels,
        "activity_names": ACTIVITY_NAMES,
        "per_class_f1": scores.tolist(),
        "per_class_support": support.tolist(),
        "confusion_matrix": matrix.tolist(),
        "matrix_axes": "rows=true activity ID, columns=predicted activity ID, order 1..11",
        "zero_division": 0,
    }


def _window_key(window):
    return [window.subject_id, window.start_index, window.end_index, window.activity_id]


def _source_hashes(dataset) -> dict:
    return {str(subject): _sha256(Path(report.source_path)) for subject, report in dataset.reports.items()}


def _guard(resources: dict, started: float) -> None:
    if _ru_maxrss_bytes() > resources["max_process_rss_gib"] * 1024 ** 3:
        raise RuntimeError("Memory budget exceeded; resume from the last checkpoint")
    if perf_counter() - started > resources["max_invocation_seconds"]:
        raise RuntimeError("Time budget exceeded; resume from the last checkpoint")


def run_epoch(
    resume: Path | None = None, *, raw_xyz: bool = False, mean_xyz: bool = False,
    continue_from: Path | None = None,
) -> Path:
    """Use a fresh directory or resume its authoritative checkpoint exclusively."""
    if raw_xyz and mean_xyz:
        raise ValueError("Choose either raw XYZ encoding or radial-log with a mean XYZ readout")
    if resume is not None and continue_from is not None:
        raise ValueError("Choose either --resume or --continue-from")
    parent = None
    epoch_number = 1
    if continue_from is not None:
        parent_path = assert_under_track(continue_from, DatasetTrack.MHEALTH) / "checkpoint.pt"
        parent_hash = _sha256(parent_path)
        parent = torch.load(parent_path, map_location="cpu", weights_only=True)
        if parent_hash != _sha256(parent_path):
            raise ValueError("Parent checkpoint changed while being read")
        parent["source_checkpoint"] = {"path": str(parent_path), "sha256": parent_hash}
        epoch_number = parent["report"].get("epoch_number", 1) + 1
    if resume is None:
        prefix = f"epoch{epoch_number}_raw_xyz_" if raw_xyz else f"epoch{epoch_number}_"
        if mean_xyz:
            prefix = f"epoch{epoch_number}_mean_xyz_"
        run_dir = Path(tempfile.mkdtemp(prefix=prefix, dir=ensure_track_subdir(DatasetTrack.MHEALTH, "experiments")))
    else:
        run_dir = assert_under_track(resume, DatasetTrack.MHEALTH)
        if not (run_dir / "checkpoint.pt").is_file():
            raise ValueError(f"No checkpoint.pt in {run_dir}")
    with (run_dir / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("This training run is already active") from exc
        return _execute_epoch(run_dir, resume is not None, raw_xyz=raw_xyz, mean_xyz=mean_xyz, parent=parent)


def _execute_epoch(run_dir: Path, resuming: bool, *, raw_xyz: bool, mean_xyz: bool, parent: dict | None) -> Path:
    config_dir = track_config_root(DatasetTrack.MHEALTH)
    settings = json.loads((config_dir / "development_v1.json").read_text())
    resources = json.loads((config_dir / "one_epoch_v1.json").read_text())
    validate_settings(settings)
    if resources["epochs"] != 1 or resources["checkpoint_every_windows"] < 1:
        raise ValueError("Expected one epoch with a positive checkpoint interval")
    for key in ("max_process_rss_gib", "max_invocation_seconds"):
        if not np.isfinite(resources[key]) or resources[key] <= 0:
            raise ValueError(f"Invalid {key}")
    torch.set_num_threads(settings["cpu_threads"])
    torch.manual_seed(settings["seed"])
    fit_ids = tuple(settings["subjects"]["fit"])
    dev_ids = tuple(settings["subjects"]["development"])
    input_mode = "raw_xyz" if raw_xyz else "radial_log"
    if mean_xyz:
        input_mode = "radial_log_mean_xyz"
    print(f"Run directory: {run_dir}", flush=True)
    print(f"Input mode: {input_mode}", flush=True)
    print(f"Loading fit participants {fit_ids}; final test excluded.", flush=True)
    fit = load_mhealth(subject_ids=fit_ids, filter_signals=not raw_xyz)
    if not fit.windows or set(fit.reports) != set(fit_ids):
        raise ValueError("Fit recordings are incomplete or have no accepted windows")
    keys = [_window_key(window) for window in fit.windows]
    if any(window.subject_id not in fit_ids for window in fit.windows):
        raise ValueError("A non-fit participant appeared in the training windows")
    config = ThreeBranchConfig(n_classes=len(ACTIVITY_NAMES), share_conv=True)
    model = MHealthMeanXYZReadout(config) if mean_xyz else CrossAxialThreeBranch(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    code_paths = [
        Path(__file__), repo_root() / "src/crossaxial_snn/mhealth_pilot.py",
        repo_root() / "src/crossaxial_snn/datasets/mhealth.py",
        repo_root() / "src/crossaxial_snn/datasets/mhealth_signal_processing.py",
        repo_root() / "src/crossaxial_snn/encoder.py",
        repo_root() / "src/crossaxial_snn/events_to_frames.py",
        repo_root() / "src/crossaxial_snn/three_branch.py",
        repo_root() / "src/crossaxial_snn/uci_har_calibration.py",
        repo_root() / "src/crossaxial_snn/uci_har_representative.py",
    ]
    fingerprint = {
        "settings": settings, "resources": resources,
        "input_mode": input_mode,
        "model_config": asdict(config), "fit_sources": _source_hashes(fit),
        "code_sha256": {str(path.relative_to(repo_root())): _sha256(path) for path in code_paths},
        "torch_version": str(torch.__version__), "snntorch_version": version("snntorch"),
    }
    checkpoint_path = run_dir / "checkpoint.pt"
    report_path = run_dir / "report.json"
    if resuming:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        report = checkpoint["report"]
        saved_fingerprint = dict(report["fingerprint"])
        saved_fingerprint.setdefault("input_mode", "radial_log")
        if saved_fingerprint["input_mode"] != input_mode:
            raise ValueError("Input mode does not match the checkpoint; check --raw-xyz or --mean-xyz")
        if report["status"] == "complete":
            # Completed runs only return their saved report. No weights are loaded for training.
            saved_fingerprint["code_sha256"] = fingerprint["code_sha256"]
        if report.get("fit_window_keys") != keys or saved_fingerprint != fingerprint:
            raise ValueError("Configuration, source data or code changed since the checkpoint")
        if checkpoint["completed_steps"] != len(report["steps"]) or len(report["steps"]) > len(keys):
            raise ValueError("Checkpoint progress does not match the training data")
        if sorted(report["fit_order"]) != list(range(len(keys))):
            raise ValueError("Checkpoint has an invalid training-window permutation")
        if report["status"] == "complete":
            _save_report(report_path, report)
            print(f"This run is already complete. Results: {report_path}", flush=True)
            return report_path
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
    else:
        epoch_number = 1
        if parent is not None:
            _validate_parent(parent, fingerprint, keys)
            model.load_state_dict(parent["model_state_dict"])
            optimizer.load_state_dict(parent["optimizer_state_dict"])
            torch.set_rng_state(parent["torch_rng_state"])
            epoch_number = parent["report"].get("epoch_number", 1) + 1
            print(f"Continuing from {parent['source_checkpoint']['path']}", flush=True)
        generator = torch.Generator().manual_seed(settings["seed"] + epoch_number)
        report = {
            "status": "running", "phase": "fit", "fingerprint": fingerprint,
            "epoch_number": epoch_number,
            "fit_window_keys": keys,
            "fit_order": torch.randperm(len(fit.windows), generator=generator).tolist(),
            "steps": [], "development_predictions": [],
            "last_checkpoint_fit_steps": 0,
            "final_test_scored": False, "development_scored": False,
            "scope": "one development epoch; not full LOSO or final-test evaluation",
        }
        if parent is not None:
            report["parent_checkpoint"] = parent["source_checkpoint"]
            report["previous_fit_steps"] = parent["report"].get("previous_fit_steps", 0) + parent["completed_steps"]
            report["development_window_keys"] = parent["report"]["development_window_keys"]
            report["development_sources"] = parent["report"]["development_sources"]
        save_checkpoint(checkpoint_path, model, optimizer, report)
    print(f"Training epoch {report.get('epoch_number', 1)}", flush=True)
    _save_report(report_path, report)
    started = perf_counter()
    last_saved = len(report["steps"])
    try:
        report["status"] = "running"
        for position in range(len(report["steps"]), len(fit.windows)):
            _guard(resources, started)
            window = fit.windows[report["fit_order"][position]]
            step_start = perf_counter()
            frames = prepare_window(window, settings["input_gain"], raw_xyz=raw_xyz)
            loss = _fit_window(model, optimizer, _model_inputs(frames, window, mean_xyz), window.class_index)
            del frames
            optimizer.zero_grad(set_to_none=True)
            report["steps"].append({
                "position": position, "window_index": report["fit_order"][position],
                "loss": loss, "encode_train_s": perf_counter() - step_start,
            })
            completed = position + 1
            if completed == 1 or completed % 10 == 0 or completed == len(fit.windows):
                print(f"Fit {completed}/{len(fit.windows)}: loss={loss:.4f}, peak RSS={_ru_maxrss_bytes()/1024**3:.2f} GiB", flush=True)
            if completed % resources["checkpoint_every_windows"] == 0 or completed == len(fit.windows):
                report["last_checkpoint_fit_steps"] = completed
                save_checkpoint(checkpoint_path, model, optimizer, report)
                last_saved = completed
                _save_report(report_path, report)
            _guard(resources, started)

        report["phase"] = "development"
        report["mean_fit_loss"] = float(np.mean([step["loss"] for step in report["steps"]]))
        print(f"Loading development participants {dev_ids} for frozen-weight evaluation...", flush=True)
        development = load_mhealth(subject_ids=dev_ids, filter_signals=not raw_xyz)
        if not development.windows or set(development.reports) != set(dev_ids):
            raise ValueError("Development recordings are incomplete or have no windows")
        if any(window.subject_id not in dev_ids for window in development.windows):
            raise ValueError("Development windows contain an unexpected participant")
        development_keys = [_window_key(window) for window in development.windows]
        development_sources = _source_hashes(development)
        if "development_window_keys" in report:
            if report["development_window_keys"] != development_keys or report["development_sources"] != development_sources:
                raise ValueError("Development data changed since the checkpoint")
        report["development_window_keys"] = development_keys
        report["development_sources"] = development_sources
        save_checkpoint(checkpoint_path, model, optimizer, report)
        model.eval()
        for position in range(len(report["development_predictions"]), len(development.windows)):
            _guard(resources, started)
            window = development.windows[position]
            frames = prepare_window(window, settings["input_gain"], raw_xyz=raw_xyz)
            input_counts = [int(torch.count_nonzero(plane)) for plane in frames]
            with torch.inference_mode():
                result = model.forward_train(*_model_inputs(frames, window, mean_xyz))
            if not torch.isfinite(result.logits).all():
                raise ValueError("Non-finite development logits")
            report["development_predictions"].append({
                "window_index": position, "true_activity_id": window.activity_id,
                "predicted_activity_id": list(ACTIVITY_NAMES)[int(result.logits.argmax(dim=1).item())],
                "input_active_pixels": input_counts,
                "internal_lif_spikes": result.spike_counts[0].tolist(),
            })
            _release_hidden_state(model)
            del frames, result
            completed = position + 1
            if completed % resources["checkpoint_every_windows"] == 0 or completed == len(development.windows):
                save_checkpoint(checkpoint_path, model, optimizer, report)
                _save_report(report_path, report)
                print(f"Development {completed}/{len(development.windows)}", flush=True)
            _guard(resources, started)

        predictions = report["development_predictions"]
        report["development_metrics"] = fixed_class_metrics(
            [p["true_activity_id"] for p in predictions], [p["predicted_activity_id"] for p in predictions],
        )
        duration_s = len(predictions) * WINDOW_SAMPLES / SAMPLE_RATE_HZ
        units_per_plane = config.out_channels * conv_out_size(224, config.kernel_size, config.stride, config.padding) ** 2
        input_totals = np.sum([p["input_active_pixels"] for p in predictions], axis=0)
        spike_totals = np.sum([p["internal_lif_spikes"] for p in predictions], axis=0)
        report["development_activity"] = {
            "plane_order": ["XY", "YZ", "XZ"], "processed_window_duration_s": duration_s,
            "input_active_pixels_per_second_per_plane": (input_totals / duration_s).tolist(),
            "input_active_pixels_per_second_total": float(input_totals.sum() / duration_s),
            "internal_lif_spikes_per_second_per_plane": (spike_totals / duration_s).tolist(),
            "internal_lif_spikes_per_second_total": float(spike_totals.sum() / duration_s),
            "internal_lif_spikes_per_neuron_hz_per_plane": (spike_totals / (duration_s * units_per_plane)).tolist(),
            "internal_lif_spikes_per_neuron_hz_all": float(spike_totals.sum() / (duration_s * 3 * units_per_plane)),
            "convention": "reset-state windows; overlapping samples count again when processed in another window",
        }
        report["development_scored"] = True
        report["status"] = "complete"
        report["phase"] = "complete"
        report["peak_process_rss_bytes"] = _ru_maxrss_bytes()
        save_checkpoint(checkpoint_path, model, optimizer, report)
        _save_report(report_path, report)
    except (Exception, KeyboardInterrupt) as exc:
        report["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        report["error"] = str(exc)
        report["last_checkpoint_fit_steps"] = last_saved
        _save_report(report_path, report)
        resume_mode = " --raw-xyz" if raw_xyz else ""
        if mean_xyz:
            resume_mode = " --mean-xyz"
        print(f"Stopped. Continue with --resume {run_dir}{resume_mode}", flush=True)
        raise

    metric = report["development_metrics"]
    print(f"Epoch complete. Development macro-F1={metric['macro_f1']:.4f}, accuracy={metric['accuracy']:.4f}", flush=True)
    print(f"Checkpoint: {checkpoint_path}\nReport: {report_path}", flush=True)
    return report_path
