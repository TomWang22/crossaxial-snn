"""Run the 30 Hz persistent-tip vision SNN pilot or five subject-held-out folds."""

import argparse
import fcntl
from importlib.metadata import version
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch.nn.functional import cross_entropy

from crossaxial_snn.datasets.mhealth_protocol import MHealthPreprocessingSpec, load_mhealth_protocol
from crossaxial_snn.mhealth_losocv import _identity, _metrics, _save_torch, folds_from_settings
from crossaxial_snn.mhealth_pilot import _save_report, _sha256
from crossaxial_snn.mhealth_vision import MHealthSpikingVision, vision_inputs


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/mhealth/losocv_5fold_v1.json"


def _load(root, subjects):
    return load_mhealth_protocol(root, subject_ids=subjects, spec=MHealthPreprocessingSpec(30))


def _train_step(model, optimizer, window, device):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits, counts = model(*vision_inputs(window, device))
    label = torch.tensor([window.class_index], device=device)
    loss = cross_entropy(logits, label)
    if not torch.isfinite(loss):
        raise RuntimeError("Training produced a nonfinite loss")
    loss.backward()
    optimizer.step()
    return loss.item(), counts.sum(dim=1).tolist()


def run_pilot(root, output, device, settings):
    torch.manual_seed(settings["seed"])
    model = MHealthSpikingVision(settings["lif_thresholds"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    data = _load(root, (7,))
    rows = []
    for activity in (1, 4, 9, 11, 2, 6, 8, 10):
        window = max((w for w in data.windows if w.activity_id == activity), key=lambda w: w.label_fraction)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        loss, counts = _train_step(model, optimizer, window, device)
        peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None
        row = {"activity_id": activity, "steps": len(window.acceleration_g), "loss": loss,
               "stage_spikes": counts, "seconds": perf_counter() - started, "gpu_peak_gib": peak}
        print(json.dumps(row), flush=True)
        rows.append(row)
    _save_report(output / "pilot.json", {"device": str(device), "windows": rows})
    if not any(row["stage_spikes"][-1] > 0 for row in rows):
        print("Pilot observation: the final LIF stage did not spike on these eight training windows.", flush=True)


@torch.inference_mode()
def _score(model, windows, device):
    model.eval()
    rows = []
    for window in windows:
        logits, _ = model(*vision_inputs(window, device))
        if not torch.isfinite(logits).all():
            raise RuntimeError("Evaluation produced nonfinite logits")
        rows.append({"window_key": window.source_window_key, "truth": window.activity_id,
                     "prediction": int(logits.argmax()) + 1})
    return {"metrics": _metrics(rows), "predictions": rows}


def fit(root, output, fold, device, settings, fingerprint):
    directory = output / fold.directory
    directory.mkdir(exist_ok=True)
    path = directory / "last.pt"
    fit_data = _load(root, fold.fit)
    validation = _load(root, (fold.validation,))
    identity = {"fit": _identity(fit_data), "validation": _identity(validation)}
    torch.manual_seed(settings["seed"])
    model = MHealthSpikingVision(settings["lif_thresholds"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["identity"] != identity or state["fingerprint"] != fingerprint:
            raise ValueError("The checkpoint belongs to a different protocol or data")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
    else:
        state = {"epoch": 1, "next_step": 0, "identity": identity, "fingerprint": fingerprint,
                 "validation": [], "best": None}

    def save():
        state.update(model=model.state_dict(), optimizer=optimizer.state_dict())
        _save_torch(path, state)

    while state["epoch"] <= settings["epochs"]:
        epoch = state["epoch"]
        generator = torch.Generator().manual_seed(settings["seed"] + 1000 * fold.number + epoch)
        order = torch.randperm(len(fit_data.windows), generator=generator).tolist()
        print(f"Fold {fold.number}, epoch {epoch}, saved windows {state['next_step']}/{len(order)}", flush=True)
        for index in range(state["next_step"], len(order)):
            loss, counts = _train_step(model, optimizer, fit_data.windows[order[index]], device)
            state["next_step"] = index + 1
            if (index + 1) % settings["checkpoint_every_windows"] == 0 or index + 1 == len(order):
                save()
                print(f"  {index + 1}/{len(order)} | loss {loss:.4f} | stage spikes {counts}", flush=True)
        result = _score(model, validation.windows, device)
        score = result["metrics"]["macro_f1"]
        state["validation"].append({"epoch": epoch, "macro_f1": score})
        if state["best"] is None or score > state["best"]["macro_f1"]:
            state["best"] = {"epoch": epoch, "macro_f1": score,
                             "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        state.update(epoch=epoch + 1, next_step=0)
        save()
        print(f"Validation macro-F1: {score:.4f}", flush=True)
    _save_report(directory / "validation.json", {"fold": fold.number, "epochs": state["validation"],
                                                   "best_epoch": state["best"]["epoch"]})


def test(root, output, folds, device, settings, fingerprint):
    selected = []
    for fold in folds:
        path = output / fold.directory / "last.pt"
        if not path.is_file():
            raise ValueError(f"Finish fitting fold {fold.number} before held-out evaluation")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["epoch"] != settings["epochs"] + 1 or state["fingerprint"] != fingerprint:
            raise ValueError(f"Fold {fold.number} is incomplete or uses a different protocol")
        selected.append({"fold": fold.number, "test_subject": fold.test, "epoch": state["best"]["epoch"],
                         "checkpoint_sha256": _sha256(path)})
    frozen_path = output / "frozen_selection.json"
    if frozen_path.exists() and json.loads(frozen_path.read_text()) != {"selections": selected}:
        raise ValueError("Frozen checkpoint selection changed")
    _save_report(frozen_path, {"selections": selected})
    results = []
    model = MHealthSpikingVision(settings["lif_thresholds"]).to(device)
    for fold, selection in zip(folds, selected):
        path = output / fold.directory / "last.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["best"]["model"])
        data = _load(root, (fold.test,))
        result = _score(model, data.windows, device)
        results.append({**selection, **result})
    scores = [row["metrics"]["macro_f1"] for row in results]
    _save_report(output / "summary.json", {"folds": results, "mean_macro_f1": sum(scores) / len(scores)})
    print(f"Mean held-out macro-F1: {sum(scores) / len(scores):.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "fit", "test"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--lif-thresholds", nargs=3, type=float, default=[1.0, 1.0, 1.0],
                        metavar=("L1", "L2", "L3"))
    args = parser.parse_args()
    if any(not math.isfinite(value) or value <= 0 for value in args.lif_thresholds):
        parser.error("LIF thresholds must be finite and positive.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Select a GPU runtime in Colab.")
    device = torch.device(args.device)
    settings = json.loads(CONFIG.read_text())
    settings["lif_thresholds"] = args.lif_thresholds
    folds = folds_from_settings(settings)
    torch.set_num_threads(settings["cpu_threads"])
    fingerprint = {"experiment": "vision30_persistent_tip", "settings": settings,
                   "device": args.device, "code": [_sha256(Path(__file__)),
                   _sha256(ROOT / "src/crossaxial_snn/mhealth_vision.py")],
                   "versions": {name: version(name) for name in ("torch", "snntorch", "numpy", "scipy")}}
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "run.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode == "pilot":
            run_pilot(args.data, args.output, device, settings)
        elif args.mode == "fit":
            if (args.output / "frozen_selection.json").exists():
                raise ValueError("Test checkpoint selection is already frozen")
            fit(args.data, args.output, folds[args.fold - 1], device, settings, fingerprint)
        else:
            test(args.data, args.output, folds, device, settings, fingerprint)


if __name__ == "__main__":
    main()
