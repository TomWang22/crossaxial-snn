"""Exploratory micro-learning on 24 UCI HAR windows.

This is not the firing-gate pilot. Gain 4 is an occupancy multiplier applied
after the encoder. It is not an approved operating point. Subjects 1 and 30
are never selected.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import platform
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from crossaxial_snn.encoder import IMAGE_SIZE, encode_window
from crossaxial_snn.events_to_frames import events_to_occupancy_frames
from crossaxial_snn.three_branch import CrossAxialThreeBranch, ThreeBranchConfig, ThreeBranchTrainOutput
from crossaxial_snn.uci_har import ACTIVITY_NAMES, SIGNAL_NAME, UNITS, WINDOW_SAMPLES, load_uci_har

OPTIMIZATION_SUBJECTS: tuple[int, ...] = (20, 21)
DIAGNOSTIC_SUBJECTS: tuple[int, ...] = (22, 23)
SEALED_SUBJECTS: tuple[int, int] = (1, 30)
EXPLORATORY_GAIN: float = 4.0
MAX_OPTIMIZER_STEPS: int = 12
WALL_CLOCK_SECONDS: float = 15 * 60
MAX_RSS_BYTES: int = 1_342_177_280
MICRO_SEED: int = 0
ADAM_LR: float = 1e-3
CONV_PARAMETERS: tuple[tuple[str, str], ...] = (
    ("xy", "xy.conv.weight"),
    ("yz", "yz.conv.weight"),
    ("xz", "xz.conv.weight"),
)
DEFAULT_ROOT = Path("/tmp/uci-har-check/UCI HAR Dataset")
MEASUREMENT: str = "exploratory_micro_learning"


class MicroLimit(RuntimeError):
    """A resource, finiteness, or reset check stopped the run."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class MicroWindow:
    """One selected row. Selection does not read acceleration values."""

    row_index: int
    subject_id: int
    activity_id: int
    activity_name: str
    source_partition: str
    role: str


def require_finite(name: str, value: float) -> float:
    """Reject NaN and infinity. The caller does not replace the value."""
    if not math.isfinite(value):
        raise ValueError(f"non-finite {name}")
    return value


def classify_outcome(
    *,
    spikes: float,
    classifier_grad: float,
    classifier_update: float,
    mean_initial: float,
    mean_final: float,
) -> str:
    """Apply the prespecified A/B/C rule. Diagnostic loss is not an input."""
    if spikes == 0:
        return "no spikes"
    if classifier_grad == 0:
        return "A"
    if classifier_update == 0:
        return "nonzero gradient without a parameter update"
    if mean_final < mean_initial:
        return "C"
    return "B"


def next_action_block(
    *,
    elapsed_s: float,
    rss_bytes: int,
    optimizer_steps: int,
    starting_optimizer_step: bool = True,
) -> str | None:
    """Reason the next action must not start, or None when it may."""
    if elapsed_s >= WALL_CLOCK_SECONDS:
        return "wall_clock"
    if rss_bytes > MAX_RSS_BYTES:
        return "rss"
    if starting_optimizer_step and optimizer_steps >= MAX_OPTIMIZER_STEPS:
        return "optimizer_steps"
    return None


def clone_state_dict(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Independent CPU copies. Later in-place updates do not touch the snapshot."""
    return {key: value.detach().cpu().clone() for key, value in state.items()}


def select_micro_windows(
    subject_id: np.ndarray,
    activity_id: np.ndarray,
    source_partition: np.ndarray,
    activity_names: dict[int, str],
) -> tuple[tuple[MicroWindow, ...], tuple[MicroWindow, ...]]:
    """Earliest window of each activity for subjects 20–21 and 22–23.

    A missing activity raises ``ValueError`` naming the class and subject.
    There is no substitute subject.
    """
    subjects = np.asarray(subject_id)
    activities = np.asarray(activity_id)
    partitions = np.asarray(source_partition)
    if subjects.shape != activities.shape or subjects.shape != partitions.shape:
        raise ValueError("subject, activity, and partition rows must align")
    if subjects.ndim != 1:
        raise ValueError("subject ids must be one value per window")
    optimization = _select_subjects(
        subjects, activities, partitions, activity_names, OPTIMIZATION_SUBJECTS, "optimization"
    )
    diagnostic = _select_subjects(
        subjects, activities, partitions, activity_names, DIAGNOSTIC_SUBJECTS, "diagnostic"
    )
    opt_ids = {item.subject_id for item in optimization}
    diag_ids = {item.subject_id for item in diagnostic}
    if not opt_ids.isdisjoint(diag_ids):
        raise ValueError("optimization and diagnostic subject ids overlap")
    if opt_ids & set(SEALED_SUBJECTS) or diag_ids & set(SEALED_SUBJECTS):
        raise ValueError("sealed subject entered the micro-learning selection")
    if len(optimization) != 12 or len(diagnostic) != 12:
        raise ValueError("micro-learning requires 12 optimization and 12 diagnostic windows")
    return optimization, diagnostic


def _select_subjects(
    subjects: np.ndarray,
    activities: np.ndarray,
    partitions: np.ndarray,
    activity_names: dict[int, str],
    group: tuple[int, ...],
    role: str,
) -> tuple[MicroWindow, ...]:
    chosen: list[MicroWindow] = []
    for subject in group:
        if subject in SEALED_SUBJECTS:
            raise ValueError(f"sealed subject {subject} is in the {role} list")
        for activity in range(1, 7):
            rows = np.flatnonzero((subjects == subject) & (activities == activity))
            if rows.size == 0:
                raise ValueError(f"missing class {activity_names[activity]} for subject {subject}")
            index = int(rows[0])
            chosen.append(
                MicroWindow(
                    row_index=index,
                    subject_id=int(subjects[index]),
                    activity_id=int(activities[index]),
                    activity_name=activity_names[int(activities[index])],
                    source_partition=str(partitions[index]),
                    role=role,
                )
            )
    return tuple(chosen)


def _ru_maxrss_bytes() -> int:
    """Peak RSS from ``getrusage``. macOS reports bytes; Linux reports kilobytes."""
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return value
    return value * 1024


class _MachTaskBasic(ctypes.Structure):
    _fields_ = [
        ("virtual_size", ctypes.c_uint64),
        ("resident_size", ctypes.c_uint64),
        ("resident_size_max", ctypes.c_uint64),
        ("user_seconds", ctypes.c_int32),
        ("user_microseconds", ctypes.c_int32),
        ("system_seconds", ctypes.c_int32),
        ("system_microseconds", ctypes.c_int32),
        ("policy", ctypes.c_int32),
        ("suspend_count", ctypes.c_int32),
    ]


def _mach_resident_size_max() -> int | None:
    """Kernel peak RSS, without forking a process during convolution."""
    if sys.platform != "darwin":
        return None
    libc = ctypes.CDLL("/usr/lib/libSystem.dylib")
    count = ctypes.c_uint(ctypes.sizeof(_MachTaskBasic) // ctypes.sizeof(ctypes.c_int))
    info = _MachTaskBasic()
    result = libc.task_info(
        libc.mach_task_self(),
        ctypes.c_int(20),
        ctypes.cast(ctypes.pointer(info), ctypes.POINTER(ctypes.c_int)),
        ctypes.byref(count),
    )
    if result != 0:
        return None
    return int(info.resident_size_max)


def _guard(started: float, optimizer_steps: int, *, starting_optimizer_step: bool) -> None:
    reason = next_action_block(
        elapsed_s=time.perf_counter() - started,
        rss_bytes=_ru_maxrss_bytes(),
        optimizer_steps=optimizer_steps,
        starting_optimizer_step=starting_optimizer_step,
    )
    if reason is not None:
        raise MicroLimit(reason)


def _class_index(activity_id: int) -> int:
    if int(activity_id) not in ACTIVITY_NAMES:
        raise ValueError(f"label {activity_id} is outside activities 1-6")
    return int(activity_id) - 1


def _window_dict(item: MicroWindow) -> dict[str, object]:
    return {
        "row_index": item.row_index,
        "subject_id": item.subject_id,
        "activity_id": item.activity_id,
        "activity_name": item.activity_name,
        "source_partition": item.source_partition,
        "role": item.role,
        "label_index": _class_index(item.activity_id),
    }


def _copy_window(acceleration_g: np.ndarray, item: MicroWindow) -> np.ndarray:
    if item.subject_id in SEALED_SUBJECTS:
        raise RuntimeError(f"sealed subject {item.subject_id} reached encoding")
    return np.array(acceleration_g[item.row_index], dtype=np.float64, copy=True)


def _occupancy(window: np.ndarray, gain: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    events = encode_window(window)
    planes = events_to_occupancy_frames(
        events,
        WINDOW_SAMPLES,
        height=IMAGE_SIZE,
        width=IMAGE_SIZE,
    )
    tensors = []
    for plane in planes:
        array = np.ascontiguousarray(plane, dtype=np.float32)[None, ...]
        tensors.append(torch.from_numpy(array) * gain)
    return tensors[0], tensors[1], tensors[2]


def _fresh_model(snapshot: dict[str, torch.Tensor]) -> CrossAxialThreeBranch:
    model = CrossAxialThreeBranch(
        ThreeBranchConfig(n_classes=6, learn_beta=False, bias=False, share_conv=False)
    )
    model.load_state_dict(snapshot)
    return model


def _initial_snapshot() -> dict[str, torch.Tensor]:
    torch.manual_seed(MICRO_SEED)
    model = CrossAxialThreeBranch(
        ThreeBranchConfig(n_classes=6, learn_beta=False, bias=False, share_conv=False)
    )
    return clone_state_dict(model.state_dict())


def _parameters_match(model: CrossAxialThreeBranch, snapshot: dict[str, torch.Tensor]) -> bool:
    for name, parameter in model.named_parameters():
        if not torch.equal(parameter.detach().cpu(), snapshot[name]):
            return False
    return True


def _tensor_l2(value: torch.Tensor) -> float:
    return require_finite("norm", float(value.detach().float().norm().item()))


def _eval_record(
    item: MicroWindow,
    output: ThreeBranchTrainOutput,
    loss: torch.Tensor,
    phase: str,
) -> dict[str, object]:
    loss_value = require_finite("loss", float(loss.detach().item()))
    spikes = [
        require_finite("spike_count", float(value))
        for value in output.spike_counts.detach().reshape(-1)
    ]
    return {
        "measurement": MEASUREMENT,
        "phase": phase,
        "role": item.role,
        "gain": EXPLORATORY_GAIN,
        "row_index": item.row_index,
        "subject_id": item.subject_id,
        "activity_id": item.activity_id,
        "activity_name": item.activity_name,
        "label_index": _class_index(item.activity_id),
        "loss": loss_value,
        "prediction_index": int(output.logits.detach().argmax(dim=1).item()),
        "spike_counts": spikes,
        "feature_l2": _tensor_l2(output.features),
    }


def _gradient_report(model: CrossAxialThreeBranch) -> dict[str, float]:
    squares = 0.0
    report: dict[str, float] = {}
    named = dict(model.named_parameters())
    for name, parameter in named.items():
        if parameter.grad is None:
            raise ValueError(f"non-finite gradient missing for {name}")
        grad_norm = _tensor_l2(parameter.grad)
        squares += grad_norm * grad_norm
    report["total"] = require_finite("gradient", float(math.sqrt(squares)))
    report["readout_weight"] = _tensor_l2(named["readout.weight"].grad)
    report["readout_bias"] = _tensor_l2(named["readout.bias"].grad)
    for plane, parameter_name in CONV_PARAMETERS:
        report[f"{plane}_conv"] = _tensor_l2(named[parameter_name].grad)
    return report


def _update_report(
    before: dict[str, torch.Tensor],
    model: CrossAxialThreeBranch,
) -> dict[str, float]:
    named = dict(model.named_parameters())
    report = {
        "readout_weight": _tensor_l2(named["readout.weight"].detach() - before["readout.weight"]),
        "readout_bias": _tensor_l2(named["readout.bias"].detach() - before["readout.bias"]),
    }
    for plane, parameter_name in CONV_PARAMETERS:
        report[f"{plane}_conv"] = _tensor_l2(named[parameter_name].detach() - before[parameter_name])
    return report


def _evaluate(
    model: CrossAxialThreeBranch,
    windows: tuple[MicroWindow, ...],
    copied: dict[int, np.ndarray],
    phase: str,
    started: float,
    steps: int,
) -> list[dict[str, object]]:
    model.eval()
    records = []
    for item in windows:
        _guard(started, steps, starting_optimizer_step=False)
        frames = _occupancy(copied[item.row_index], EXPLORATORY_GAIN)
        with torch.no_grad():
            output = model.forward_train(*frames)
            loss = F.cross_entropy(
                output.logits,
                torch.tensor([_class_index(item.activity_id)]),
            )
        records.append(_eval_record(item, output, loss, phase))
        del frames, output, loss
        _guard(started, steps, starting_optimizer_step=False)
    return records


def _membrane_reset_holds(
    snapshot: dict[str, torch.Tensor],
    first: MicroWindow,
    second: MicroWindow,
    copied: dict[int, np.ndarray],
) -> bool:
    sequential = _fresh_model(snapshot)
    alone = _fresh_model(snapshot)
    sequential.eval()
    alone.eval()
    first_frames = _occupancy(copied[first.row_index], EXPLORATORY_GAIN)
    second_frames = _occupancy(copied[second.row_index], EXPLORATORY_GAIN)
    with torch.no_grad():
        sequential.forward_train(*first_frames)
        after = sequential.forward_train(*second_frames)
        fresh = alone.forward_train(*second_frames)
    return bool(torch.equal(after.spike_counts, fresh.spike_counts))


def _mean_loss(records: list[dict[str, object]]) -> float:
    if len(records) != 12:
        raise ValueError(f"expected 12 loss records, got {len(records)}")
    return require_finite("loss", float(sum(float(record["loss"]) for record in records) / 12.0))


def run_micro_learning(root: Path) -> dict[str, object]:
    """One pass over subjects 20–23 at occupancy gain 4. No second pass."""
    started = time.perf_counter()
    payload: dict[str, object] = {
        "measurement": MEASUREMENT,
        "firing_gate": "not_applied",
        "prior_firing_gate_pilot": "no in-band gain and zero optimizer steps",
        "generalization": "not_measured",
        "gain": EXPLORATORY_GAIN,
        "gain_status": "exploratory occupancy multiplier after the encoder, not a selected gain",
        "signal": SIGNAL_NAME,
        "units": UNITS,
        "seed": MICRO_SEED,
        "adam_lr": ADAM_LR,
        "status": "stopped",
        "stop_reason": None,
        "outcome": None,
        "optimizer_steps": 0,
        "optimization_windows": [],
        "diagnostic_windows": [],
        "initial_optimization": [],
        "initial_diagnostic": [],
        "training": [],
        "final_optimization": [],
        "final_diagnostic": [],
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torch_num_threads": int(torch.get_num_threads()),
        },
    }
    try:
        _guard(started, 0, starting_optimizer_step=False)
        loaded = load_uci_har(root)
        optimization, diagnostic = select_micro_windows(
            loaded.subject_id,
            loaded.activity_id,
            loaded.source_partition,
            loaded.activity_names,
        )
        optimization = tuple(sorted(optimization, key=lambda item: item.row_index))
        diagnostic = tuple(sorted(diagnostic, key=lambda item: item.row_index))
        payload["optimization_windows"] = [_window_dict(item) for item in optimization]
        payload["diagnostic_windows"] = [_window_dict(item) for item in diagnostic]
        copied = {
            item.row_index: _copy_window(loaded.acceleration_g, item)
            for item in optimization + diagnostic
        }
        del loaded
        gc.collect()
        _guard(started, 0, starting_optimizer_step=False)
        snapshot = _initial_snapshot()
        if not _membrane_reset_holds(snapshot, optimization[0], optimization[1], copied):
            raise MicroLimit("membrane_reset")
        payload["membrane_reset_verified"] = True
        model = _fresh_model(snapshot)
        payload["initial_optimization"] = _evaluate(
            model, optimization, copied, "initial_optimization", started, 0
        )
        payload["initial_diagnostic"] = _evaluate(
            model, diagnostic, copied, "initial_diagnostic", started, 0
        )
        if not _parameters_match(model, snapshot):
            raise MicroLimit("parameters_changed")
        payload["parameters_unchanged_during_evaluation"] = True
        model.train()
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=ADAM_LR,
            betas=(0.9, 0.999),
            weight_decay=0.0,
        )
        steps = 0
        training_records: list[dict[str, object]] = []
        for item in optimization:
            _guard(started, steps, starting_optimizer_step=True)
            frames = _occupancy(copied[item.row_index], EXPLORATORY_GAIN)
            before = {
                name: parameter.detach().clone()
                for name, parameter in model.named_parameters()
            }
            optimizer.zero_grad(set_to_none=True)
            output = model.forward_train(*frames)
            loss = F.cross_entropy(
                output.logits,
                torch.tensor([_class_index(item.activity_id)]),
            )
            record = _eval_record(item, output, loss, "training_step")
            loss.backward()
            gradients = _gradient_report(model)
            optimizer.step()
            updates = _update_report(before, model)
            steps += 1
            record["step_index"] = steps
            record["gradient_l2"] = gradients
            record["update_l2"] = updates
            training_records.append(record)
            payload["optimizer_steps"] = steps
            del frames, output, loss, before
            _guard(started, steps, starting_optimizer_step=False)
        payload["training"] = training_records
        trained = clone_state_dict(model.state_dict())
        payload["final_optimization"] = _evaluate(
            model, optimization, copied, "final_optimization", started, steps
        )
        payload["final_diagnostic"] = _evaluate(
            model, diagnostic, copied, "final_diagnostic", started, steps
        )
        if not _parameters_match(model, trained):
            raise MicroLimit("parameters_changed")
        _assign_outcome(payload)
        payload["status"] = "completed"
        return _finish(payload, started)
    except MicroLimit as exc:
        payload["status"] = "stopped"
        payload["stop_reason"] = exc.reason
        payload["outcome"] = None
        return _finish(payload, started)
    except ValueError as exc:
        text = str(exc)
        if text.startswith("missing class") or "sealed subject" in text or "overlap" in text:
            payload["status"] = "stopped"
            payload["stop_reason"] = "selection"
            payload["message"] = text
            return _finish(payload, started)
        if "non-finite" in text:
            payload["status"] = "stopped"
            payload["stop_reason"] = "non_finite"
            payload["message"] = text
            payload["outcome"] = None
            return _finish(payload, started)
        raise


def _assign_outcome(payload: dict[str, object]) -> None:
    initial = payload["initial_optimization"]
    final = payload["final_optimization"]
    training = payload["training"]
    initial_diagnostic = payload["initial_diagnostic"]
    final_diagnostic = payload["final_diagnostic"]
    if (
        not isinstance(initial, list)
        or not isinstance(final, list)
        or not isinstance(training, list)
        or not isinstance(initial_diagnostic, list)
        or not isinstance(final_diagnostic, list)
    ):
        raise ValueError("micro-learning logs must be lists")
    if len(initial) != 12 or len(final) != 12 or len(training) != 12:
        raise ValueError("micro-learning logs must each contain 12 records")
    differences = []
    for before, after in zip(initial, final):
        if before["row_index"] != after["row_index"]:
            raise ValueError("initial and final optimization rows differ")
        differences.append(
            {
                "row_index": before["row_index"],
                "subject_id": before["subject_id"],
                "activity_name": before["activity_name"],
                "initial_loss": before["loss"],
                "final_loss": after["loss"],
                "difference": float(after["loss"]) - float(before["loss"]),
            }
        )
    mean_initial = _mean_loss(initial)
    mean_final = _mean_loss(final)
    spikes = 0.0
    classifier_grad = 0.0
    classifier_update = 0.0
    for record in training:
        spikes += sum(float(value) for value in record["spike_counts"])
        classifier_grad += float(record["gradient_l2"]["readout_weight"])
        classifier_update += float(record["update_l2"]["readout_weight"])
    outcome = classify_outcome(
        spikes=spikes,
        classifier_grad=classifier_grad,
        classifier_update=classifier_update,
        mean_initial=mean_initial,
        mean_final=mean_final,
    )
    payload["optimization_loss"] = {
        "mean_initial": mean_initial,
        "mean_final": mean_final,
        "mean_difference": mean_final - mean_initial,
        "per_window": differences,
    }
    payload["diagnostic_loss"] = {
        "label": "diagnostic subjects, not used for outcome A/B/C",
        "mean_initial": _mean_loss(initial_diagnostic),
        "mean_final": _mean_loss(final_diagnostic),
    }
    payload["classifier_grad_l2_sum"] = classifier_grad
    payload["classifier_update_l2_sum"] = classifier_update
    payload["training_spike_count_sum"] = spikes
    payload["outcome"] = outcome


def _finish(payload: dict[str, object], started: float) -> dict[str, object]:
    payload["elapsed_seconds"] = time.perf_counter() - started
    payload["ru_maxrss_bytes"] = _ru_maxrss_bytes()
    payload["mach_resident_size_max_bytes"] = _mach_resident_size_max()
    payload["note"] = (
        "Outcome A, B, or C describes this 12-window sample at occupancy gain 4. "
        "It does not measure generalization, does not compare encodings, and does "
        "not select a gain. The firing-gate pilot remains no in-band gain with "
        "zero optimizer steps."
    )
    return payload


def _write(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Exploratory UCI HAR micro-learning")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/results/uci_har_micro_learning.json"),
    )
    args = parser.parse_args()
    payload = run_micro_learning(args.root)
    _write(args.output, payload)
    summary = {
        "status": payload["status"],
        "stop_reason": payload["stop_reason"],
        "outcome": payload["outcome"],
        "optimizer_steps": payload["optimizer_steps"],
        "elapsed_seconds": payload["elapsed_seconds"],
        "ru_maxrss_bytes": payload["ru_maxrss_bytes"],
        "optimization_loss": payload.get("optimization_loss"),
        "diagnostic_loss": payload.get("diagnostic_loss"),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
