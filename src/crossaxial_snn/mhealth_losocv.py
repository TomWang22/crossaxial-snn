"""Resumable five-fold MHEALTH experiment with validation-only selection."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import fcntl
from importlib.metadata import version
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import tempfile
from time import perf_counter

import numpy as np
import torch

from crossaxial_snn.datasets.mhealth import ACTIVITY_NAMES
from crossaxial_snn.datasets.mhealth_protocol import MHealthPreprocessingSpec, load_mhealth_protocol
from crossaxial_snn.datasets.mhealth_signal_processing import radial_log_with_gravity
from crossaxial_snn.encoder import IMAGE_SIZE
from crossaxial_snn.mhealth_encoding import encode_mhealth_inputs
from crossaxial_snn.mhealth_pilot import _fit_window, _save_report, _sha256
from crossaxial_snn.mhealth_training import MHealthMeanXYZReadout, _guard, _model_inputs, fixed_class_metrics
from crossaxial_snn.paths import DatasetTrack, ensure_track_subdir, repo_root
from crossaxial_snn.three_branch import ThreeBranchConfig, conv_out_size
from crossaxial_snn.uci_har_calibration import _release_hidden_state
from crossaxial_snn.uci_har_feasibility import _ru_maxrss_bytes

TRACK = DatasetTrack.MHEALTH
PROTOCOL = "mhealth_losocv_5fold_v1"
SUBJECTS = frozenset(range(1, 11))
CONFIG = ThreeBranchConfig(n_classes=len(ACTIVITY_NAMES), share_conv=True)


@dataclass(frozen=True)
class Fold:
    number: int
    validation: int
    test: int

    @property
    def fit(self) -> tuple[int, ...]:
        return tuple(sorted(SUBJECTS - {self.validation, self.test}))

    @property
    def directory(self) -> str:
        return f"fold_{self.number:02d}"


def folds_from_settings(settings: dict) -> tuple[Fold, ...]:
    folds = tuple(Fold(**row) for row in settings["folds"])
    if (
        [fold.number for fold in folds] != list(range(1, 6))
        or any(type(value) is not int for fold in folds for value in asdict(fold).values())
        or any(fold.validation not in SUBJECTS or fold.test not in SUBJECTS
               or fold.validation == fold.test for fold in folds)
        or len({fold.validation for fold in folds}) != 5
        or len({fold.test for fold in folds}) != 5
    ):
        raise ValueError("Expected five numbered folds with distinct validation and test participants")
    return folds


def read_settings() -> tuple[dict, tuple[Fold, ...], dict]:
    root = repo_root()
    config_path = root / "configs/mhealth/losocv_5fold_v1.json"
    config_bytes = config_path.read_bytes()
    settings = json.loads(config_bytes)
    if (settings["protocol"] != PROTOCOL or settings["sample_rate_hz"] != 30
            or settings["marker_size"] != 1):
        raise ValueError("Expected the 30 Hz, 1×1 baseline protocol")
    for key in ("epochs", "cpu_threads", "checkpoint_every_windows"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("learning_rate", "max_process_rss_gib", "max_invocation_seconds"):
        if not math.isfinite(settings[key]) or settings[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    if type(settings["seed"]) is not int or settings["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    folds = folds_from_settings(settings)
    module_files = (
        "__init__.py", "datasets/mhealth.py", "datasets/mhealth_protocol.py",
        "datasets/mhealth_signal_processing.py", "encoder.py", "events_to_frames.py",
        "mhealth_encoding.py", "mhealth_losocv.py", "mhealth_pilot.py", "mhealth_training.py",
        "paths.py", "three_branch.py", "uci_har_calibration.py", "uci_har_feasibility.py",
        "uci_har_representative.py",
    )
    paths = [root / "src/crossaxial_snn" / name for name in module_files]
    paths.append(root / "scripts/run_mhealth_losocv.py")
    fingerprint = {
        "settings": settings,
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "roles": [{**asdict(fold), "fit": list(fold.fit)} for fold in folds],
        "preprocessing": MHealthPreprocessingSpec(settings["sample_rate_hz"]).to_dict(),
        "model": asdict(CONFIG),
        "versions": {name: version(name) for name in ("numpy", "scipy", "torch", "snntorch")},
        "python": platform.python_version(),
        "code_sha256": {str(path.relative_to(root)): _sha256(path) for path in paths},
    }
    # Store the same basic types in JSON and Torch checkpoints.
    return settings, folds, json.loads(json.dumps(fingerprint))


def _load_role(subjects: tuple[int, ...], settings: dict):
    dataset = load_mhealth_protocol(
        subject_ids=subjects, spec=MHealthPreprocessingSpec(settings["sample_rate_hz"]),
    )
    if (set(dataset.reports) != set(subjects)
            or {window.subject_id for window in dataset.windows} != set(subjects)):
        raise ValueError(f"Missing usable windows for requested participants {subjects}")
    return dataset


def _identity(dataset) -> dict:
    return {
        "sources": {str(subject): report.source_sha256 for subject, report in dataset.reports.items()},
        "windows": [w.source_window_key for w in dataset.windows],
    }


def _inputs(window, marker_size: int) -> tuple[torch.Tensor, ...]:
    coordinates = radial_log_with_gravity(window.bandpass_g, window.lowpass_g)
    frames = encode_mhealth_inputs(coordinates, marker_size=marker_size)
    tensors = tuple(torch.from_numpy(frame).to(torch.float32).unsqueeze(0) for frame in frames)
    return _model_inputs(tensors, window, mean_xyz=True)


def _predict(model, window, settings: dict) -> dict:
    inputs = _inputs(window, settings["marker_size"])
    with torch.inference_mode():
        result = model.forward_train(*inputs)
    spikes = result.spike_counts[0]
    if (result.logits.shape != (1, 11) or not torch.isfinite(result.logits).all()
            or spikes.shape != (3,) or not torch.isfinite(spikes).all()
            or (spikes < 0).any() or (spikes != spikes.round()).any()):
        raise ValueError("Invalid logits or LIF counts")
    _release_hidden_state(model)
    return {
        "window_key": window.source_window_key,
        "truth": window.activity_id,
        "prediction": int(result.logits.argmax(dim=1).item()) + 1,
        "duration_s": window.duration_s,
        "timesteps": len(window.acceleration_g),
        "input_active_pixels": [int(torch.count_nonzero(tensor)) for tensor in inputs[:3]],
        "internal_lif_spikes": spikes.to(torch.int64).tolist(),
    }


def _metrics(rows: list[dict]) -> dict:
    return fixed_class_metrics([row["truth"] for row in rows], [row["prediction"] for row in rows])


def _activity(rows: list[dict]) -> dict:
    duration = sum(row["duration_s"] for row in rows)
    inputs = np.asarray([row["input_active_pixels"] for row in rows], dtype=np.int64).sum(axis=0)
    spikes = np.asarray([row["internal_lif_spikes"] for row in rows], dtype=np.int64).sum(axis=0)
    neurons = CONFIG.out_channels * conv_out_size(
        IMAGE_SIZE, CONFIG.kernel_size, CONFIG.stride, CONFIG.padding,
    ) ** 2
    return {
        "plane_order": ["XY", "YZ", "XZ"],
        "processed_window_duration_s": duration,
        "processed_timesteps": sum(row["timesteps"] for row in rows),
        "input_active_pixels_per_plane": inputs.tolist(),
        "input_active_pixels_per_second_per_plane": (inputs / duration).tolist(),
        "input_active_pixels_per_second_total": float(inputs.sum() / duration),
        "internal_lif_spikes_per_plane": spikes.tolist(),
        "internal_lif_spikes_per_second_per_plane": (spikes / duration).tolist(),
        "internal_lif_spikes_per_second_total": float(spikes.sum() / duration),
        "lif_neurons_per_plane": neurons,
        "internal_lif_spikes_per_neuron_hz_per_plane": (spikes / (neurons * duration)).tolist(),
        "internal_lif_spikes_per_neuron_hz_all": float(spikes.sum() / (3 * neurons * duration)),
    }


def _save_torch(path: Path, state: dict) -> None:
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def _read_torch(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def _save_training(path: Path, state: dict, model, optimizer) -> None:
    state["model_state"] = model.state_dict()
    state["optimizer_state"] = optimizer.state_dict()
    state["torch_rng"] = torch.get_rng_state()
    _save_torch(path, state)


def _fit_fold(directory: Path, fold: Fold, settings: dict, fingerprint: dict) -> None:
    started = perf_counter()
    directory.mkdir(exist_ok=True)
    last_path = directory / "last.pt"
    best_path = directory / "best.pt"
    state = _read_torch(last_path) if last_path.exists() else None
    if state is not None and (state["fingerprint"] != fingerprint or state["fold"] != fold.number):
        raise ValueError("Checkpoint belongs to a different protocol or fold")
    if state is not None and state["epoch"] > settings["epochs"]:
        # A crash between committing last.pt and publishing best.pt can be recovered here.
        if not best_path.exists():
            _publish_best(directory, state)
        print(f"Fold {fold.number}: fit and validation complete.", flush=True)
        return

    print(f"Fold {fold.number}: fit={fold.fit}, validation={fold.validation}, test={fold.test}", flush=True)
    fit = _load_role(fold.fit, settings)
    validation = _load_role((fold.validation,), settings)
    identity = {"fit": _identity(fit), "validation": _identity(validation)}
    torch.manual_seed(settings["seed"])
    model = MHealthMeanXYZReadout(CONFIG)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    if state is None:
        state = {
            "fingerprint": fingerprint, "fold": fold.number, "data": identity,
            "epoch": 1, "fit_steps": 0, "loss_sum": 0.0, "validation_rows": [],
            "history": [], "best": None, "fit_order": None,
        }
        _save_training(last_path, state, model, optimizer)
    else:
        if state["data"] != identity:
            raise ValueError("Fit or validation recordings changed since the checkpoint")
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        torch.set_rng_state(state["torch_rng"])

    interval = settings["checkpoint_every_windows"]
    while state["epoch"] <= settings["epochs"]:
        epoch = state["epoch"]
        generator = torch.Generator().manual_seed(settings["seed"] + 1000 * fold.number + epoch)
        order = torch.randperm(len(fit.windows), generator=generator).tolist()
        if state["fit_order"] is None:
            state["fit_order"] = order
            _save_training(last_path, state, model, optimizer)
        elif state["fit_order"] != order:
            raise ValueError("Fit window order changed since the checkpoint")
        if not 0 <= state["fit_steps"] <= len(order):
            raise ValueError("Invalid fit checkpoint progress")
        for index in range(state["fit_steps"], len(order)):
            _guard(settings, started)
            window = fit.windows[order[index]]
            loss = _fit_window(model, optimizer, _inputs(window, settings["marker_size"]), window.class_index)
            optimizer.zero_grad(set_to_none=True)
            state["fit_steps"] = index + 1
            state["loss_sum"] += loss
            if (index + 1) % interval == 0 or index + 1 == len(order):
                _save_training(last_path, state, model, optimizer)
            if (index + 1) % 50 == 0 or index + 1 == len(order):
                print(f"Fold {fold.number} epoch {epoch}: fit {index + 1}/{len(order)}", flush=True)

        model.eval()
        rows = state["validation_rows"]
        _validate_prediction_prefix(rows, identity["validation"]["windows"])
        for index in range(len(rows), len(validation.windows)):
            _guard(settings, started)
            rows.append(_predict(model, validation.windows[index], settings))
            if (index + 1) % interval == 0 or index + 1 == len(validation.windows):
                _save_training(last_path, state, model, optimizer)
        metric = _metrics(rows)
        state["history"].append({
            "epoch": epoch, "fit_windows": len(order), "mean_fit_loss": state["loss_sum"] / len(order),
            "validation": metric, "validation_activity": _activity(rows),
            "fit_order": order, "validation_predictions": rows,
        })
        if state["best"] is None or metric["macro_f1"] > state["best"]["macro_f1"]:
            state["best"] = {
                "epoch": epoch, "macro_f1": metric["macro_f1"], "model_state": deepcopy(model.state_dict()),
            }
        print(f"Fold {fold.number} epoch {epoch}: validation macro-F1={metric['macro_f1']:.4f}", flush=True)
        state.update(epoch=epoch + 1, fit_steps=0, loss_sum=0.0, validation_rows=[], fit_order=None)
        _save_training(last_path, state, model, optimizer)

    _publish_best(directory, state)


def _publish_best(directory: Path, state: dict) -> None:
    best = state["best"]
    _save_report(directory / "validation.json", {
        "fold": state["fold"], "history": state["history"], "data": state["data"],
        "best_epoch": best["epoch"], "best_validation_macro_f1": best["macro_f1"],
    })
    _save_torch(directory / "best.pt", {
        "fold": state["fold"], "fingerprint": state["fingerprint"],
        "epoch": best["epoch"], "validation_macro_f1": best["macro_f1"],
        "model_state": best["model_state"],
    })


def _freeze_selection(directory: Path, folds: tuple[Fold, ...], fingerprint: dict) -> dict:
    paths = [directory / fold.directory / "best.pt" for fold in folds]
    missing = [fold.number for fold, path in zip(folds, paths) if not path.is_file()]
    if missing:
        raise ValueError(f"Complete fit and validation for folds {missing} before test")
    selections = []
    for fold, path in zip(folds, paths):
        digest = _sha256(path)
        best = _read_torch(path)
        if (best["fold"] != fold.number or best["fingerprint"] != fingerprint
                or digest != _sha256(path)):
            raise ValueError(f"Invalid selected checkpoint for fold {fold.number}")
        selections.append({
            "fold": fold.number, "test_subject": fold.test, "epoch": best["epoch"],
            "validation_macro_f1": best["validation_macro_f1"], "checkpoint_sha256": digest,
        })
    manifest = {"fingerprint": fingerprint, "selections": selections}
    path = directory / "frozen_selection.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError("The frozen test selection has changed")
    else:
        _save_report(path, manifest)
    return manifest


def _validate_prediction_prefix(rows: list[dict], keys: list[list[int]]) -> None:
    if [row["window_key"] for row in rows] != keys[:len(rows)]:
        raise ValueError("Saved predictions do not match the input window order")


def _test_fold(directory: Path, fold: Fold, selected: dict, settings: dict, started: float) -> dict:
    path = directory / "test.json"
    best_path = directory / "best.pt"
    if _sha256(best_path) != selected["checkpoint_sha256"]:
        raise ValueError(f"Frozen checkpoint for fold {fold.number} changed")
    dataset = _load_role((fold.test,), settings)
    identity = _identity(dataset)
    if path.exists():
        report = json.loads(path.read_text())
        if report["selection"] != selected or report["data"] != identity:
            raise ValueError(f"Test identities changed for fold {fold.number}")
        _validate_prediction_prefix(report["predictions"], identity["windows"])
        if report["status"] == "complete":
            if len(report["predictions"]) != len(dataset.windows):
                raise ValueError(f"Completed test report is missing windows for fold {fold.number}")
            return report
    else:
        report = {"status": "running", "selection": selected, "data": identity, "predictions": []}
        _save_report(path, report)
    model = MHealthMeanXYZReadout(CONFIG)
    best = _read_torch(best_path)
    if _sha256(best_path) != selected["checkpoint_sha256"]:
        raise ValueError(f"Frozen checkpoint for fold {fold.number} changed while loading")
    model.load_state_dict(best["model_state"])
    model.eval()
    model.requires_grad_(False)
    for index in range(len(report["predictions"]), len(dataset.windows)):
        _guard(settings, started)
        report["predictions"].append(_predict(model, dataset.windows[index], settings))
        _save_report(path, report)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, best["model_state"][name], rtol=0, atol=0)
    if _sha256(best_path) != selected["checkpoint_sha256"]:
        raise ValueError(f"Frozen checkpoint for fold {fold.number} changed during test")
    rows = report["predictions"]
    report.update(status="complete", metrics=_metrics(rows), activity=_activity(rows))
    _save_report(path, report)
    print(f"Fold {fold.number}, subject {fold.test}: test macro-F1={report['metrics']['macro_f1']:.4f}", flush=True)
    return report


def _aggregation(reports: list[dict]) -> dict:
    scores = [report["metrics"]["macro_f1"] for report in reports]
    rows = [row for report in reports for row in report["predictions"]]
    return {
        "protocol": PROTOCOL, "test_subjects": [r["selection"]["test_subject"] for r in reports],
        "mean_macro_f1": statistics.mean(scores), "sample_sd_macro_f1": statistics.stdev(scores),
        "folds": [{"selection": r["selection"], "metrics": r["metrics"], "activity": r["activity"]}
                  for r in reports],
        "mean_per_class_f1": np.mean([r["metrics"]["per_class_f1"] for r in reports], axis=0).tolist(),
        "pooled_metrics": _metrics(rows), "pooled_activity": _activity(rows),
    }


def run_experiment(run_id: str, *, fold_number: int | None = None) -> Path:
    """Fit a single fold, or freeze all selections and score all tests."""
    if not run_id.isascii() or not run_id.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Run ID may contain ASCII letters, numbers, hyphens and underscores")
    settings, folds, fingerprint = read_settings()
    if fold_number is not None and fold_number not in range(1, 6):
        raise ValueError("Fold number must be 1 through 5")
    torch.set_num_threads(settings["cpu_threads"])
    directory = ensure_track_subdir(TRACK, "experiments", PROTOCOL, run_id)
    with (directory / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("This LOSOCV run already has an active process") from exc
        protocol_path = directory / "protocol.json"
        if protocol_path.exists():
            if json.loads(protocol_path.read_text()) != fingerprint:
                raise ValueError("Run protocol, code or dependency versions have changed")
        else:
            _save_report(protocol_path, fingerprint)
        if fold_number is not None:
            fold = folds[fold_number - 1]
            fold_dir = directory / fold.directory
            if (directory / "frozen_selection.json").exists():
                raise ValueError("Test selection is frozen for this run")
            _fit_fold(fold_dir, fold, settings, fingerprint)
            return fold_dir / "validation.json"
        manifest = _freeze_selection(directory, folds, fingerprint)
        started = perf_counter()
        reports = [_test_fold(directory / fold.directory, fold, selection, settings, started)
                   for fold, selection in zip(folds, manifest["selections"])]
        result = _aggregation(reports)
        path = directory / "summary.json"
        _save_report(path, result)
        print(f"Five test subjects: mean macro-F1={result['mean_macro_f1']:.4f}, "
              f"sample SD={result['sample_sd_macro_f1']:.4f}", flush=True)
        return path


def run_pilot() -> Path:
    """Measure four real fit-window updates and inference on CPU."""
    settings, folds, fingerprint = read_settings()
    subject = 7
    if subject not in folds[0].fit:
        raise ValueError("Pilot participant must belong to fold 1 fit")
    settings = {**settings, "max_invocation_seconds": 180}
    started = perf_counter()
    torch.set_num_threads(settings["cpu_threads"])
    torch.manual_seed(settings["seed"])
    dataset = _load_role((subject,), settings)
    windows = [next(w for w in dataset.windows if w.activity_id == activity and w.label_fraction == 1)
               for activity in (1, 4, 8, 9)]
    model = MHealthMeanXYZReadout(CONFIG)
    initial = {name: value.detach().clone() for name, value in model.named_parameters()}
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    directory = Path(tempfile.mkdtemp(
        prefix="losocv30_pilot_", dir=ensure_track_subdir(TRACK, "experiments"),
    ))
    steps = []
    for window in windows:
        _guard(settings, started)
        before = perf_counter()
        inputs = _inputs(window, settings["marker_size"])
        encoded = perf_counter()
        loss = _fit_window(model, optimizer, inputs, window.class_index)
        trained = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        del inputs
        model.eval()
        prediction = _predict(model, window, settings)
        steps.append({
            "activity_id": window.activity_id, "loss": loss, "encoding_s": encoded - before,
            "training_s": trained - encoded, "inference_with_encoding_s": perf_counter() - trained,
            "duration_s": prediction["duration_s"], "timesteps": prediction["timesteps"],
        })
        print(f"Pilot {len(steps)}/4: activity {window.activity_id}, "
              f"encode + train {trained - before:.2f} s, loss {loss:.4f}", flush=True)
        _guard(settings, started)
    changes = {name: float((value.detach() - initial[name]).abs().sum())
               for name, value in model.named_parameters()}
    if not all(changes.get(name, 0) > 0 for name in ("conv.weight", "readout.weight", "xyz_readout.weight")):
        raise ValueError("The four pilot updates did not change convolution and both readout weights")
    checkpoint = directory / "checkpoint.pt"
    _save_torch(checkpoint, {"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                              "torch_rng": torch.get_rng_state()})
    restored = _read_torch(checkpoint)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, restored["model_state"][name], rtol=0, atol=0)
    fit_s = statistics.mean(s["encoding_s"] + s["training_s"] for s in steps[1:])
    inference_s = statistics.mean(s["inference_with_encoding_s"] for s in steps[1:])
    peak_gib = _ru_maxrss_bytes() / 1024**3
    _guard(settings, started)
    path = directory / "report.json"
    _save_report(path, {
        "status": "complete", "fingerprint": fingerprint, "pilot_max_seconds": 180,
        "fit_subject": subject, "data": _identity(dataset), "steps": steps,
        "mean_warm_fit_s": fit_s, "mean_warm_inference_s": inference_s, "peak_rss_gib": peak_gib,
        "weight_changes_l1": changes, "checkpoint_sha256": _sha256(checkpoint),
        "elapsed_s": perf_counter() - started,
    })
    print(f"Pilot complete: {fit_s:.2f} s/fit window, {inference_s:.2f} s/inference window, "
          f"{peak_gib:.2f} GiB peak RSS.", flush=True)
    return path
