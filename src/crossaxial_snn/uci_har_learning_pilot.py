"""Bounded six-class UCI HAR learning pilot.

The run compares three occupancy gains on six optimization windows, then
takes at most one Adam step per window for each gain that passes the firing
gate. Diagnostic windows receive no gradient. Subjects 1 and 30 are rejected
by the selector. Gains that pass the gate are pilot candidates, not a
selected research hyperparameter.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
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
from crossaxial_snn.three_branch import (
    CrossAxialThreeBranch,
    ThreeBranchConfig,
    ThreeBranchTrainOutput,
)
from crossaxial_snn.uci_har import (
    ACTIVITY_NAMES,
    SIGNAL_NAME,
    UNITS,
    WINDOW_SAMPLES,
    load_uci_har,
)

OPTIMIZATION_SUBJECTS: tuple[int, ...] = (8, 9, 10, 11, 12, 13)
DIAGNOSTIC_SUBJECTS: tuple[int, ...] = (14, 15, 16, 17, 18, 19)
SEALED_SUBJECTS: tuple[int, int] = (1, 30)
PILOT_GAINS: tuple[float, ...] = (1.0, 2.0, 4.0)
MIN_SPIKES: int = 8
MAX_SPIKES: int = 2048
MAX_ACTIVE_FRACTION: float = 0.05
MAX_OPTIMIZER_STEPS: int = 18
WALL_CLOCK_SECONDS: float = 15 * 60
MAX_RSS_BYTES: int = 1_342_177_280
PILOT_SEED: int = 0
ADAM_LR: float = 1e-3
BRANCH_UNITS: int = 25088
PLANE_NAMES: tuple[str, str, str] = ("XY", "YZ", "XZ")
DEFAULT_ROOT = Path("/tmp/uci-har-check/UCI HAR Dataset")
EXPLORATORY_LABEL = "exploratory_pilot"


class PilotLimit(RuntimeError):
    """A wall-clock, memory, or step limit was reached."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class LearningWindow:
    """One selected row. Selection does not read acceleration values."""

    row_index: int
    subject_id: int
    activity_id: int
    activity_name: str
    source_partition: str
    selection: str
    role: str


def class_index(activity_id: int) -> int:
    """Map activity ids 1–6 onto class indices 0–5."""
    if int(activity_id) not in ACTIVITY_NAMES:
        raise ValueError(f"label {activity_id} is outside activities 1-6")
    return int(activity_id) - 1


def branch_firing_reason(spike_count: float, active_fraction: float) -> str:
    """Return why one branch on one window passes or fails the firing gate."""
    silent = spike_count < MIN_SPIKES
    saturated = spike_count > MAX_SPIKES or active_fraction > MAX_ACTIVE_FRACTION
    if silent and saturated:
        return "silent_and_saturated"
    if silent:
        return "silent"
    if saturated:
        return "saturated"
    return "in_band"


def gains_in_band(reasons_by_gain: dict[float, list[str]]) -> list[float]:
    """Gains whose 18 branch-window records are all inside the gate."""
    passed: list[float] = []
    for gain in PILOT_GAINS:
        reasons = reasons_by_gain[gain]
        if len(reasons) != 18:
            raise ValueError(f"gain {gain} needs 18 branch records, got {len(reasons)}")
        if all(reason == "in_band" for reason in reasons):
            passed.append(gain)
    return passed


def planned_optimizer_steps(in_band_gains: list[float]) -> int:
    """Six windows per in-band gain, never above the step cap."""
    steps = 6 * len(in_band_gains)
    if steps > MAX_OPTIMIZER_STEPS:
        raise ValueError(f"optimizer step plan {steps} exceeds {MAX_OPTIMIZER_STEPS}")
    return steps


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


def select_learning_windows(
    subject_id: np.ndarray,
    activity_id: np.ndarray,
    source_partition: np.ndarray,
    activity_names: dict[int, str],
) -> tuple[tuple[LearningWindow, ...], tuple[LearningWindow, ...]]:
    """Pair activities with subjects 8–13 and 14–19.

    A missing activity falls back to the earliest loader-order window inside
    the same subject group. A group that cannot cover an activity raises
    ``ValueError`` naming that class. The two sets never share a subject id.
    """
    subjects = np.asarray(subject_id)
    activities = np.asarray(activity_id)
    partitions = np.asarray(source_partition)
    if subjects.shape != activities.shape or subjects.shape != partitions.shape:
        raise ValueError("subject, activity, and partition rows must align")
    if subjects.ndim != 1:
        raise ValueError("subject ids must be one value per window")
    optimization = _select_group(
        subjects, activities, partitions, activity_names, OPTIMIZATION_SUBJECTS, "optimization"
    )
    diagnostic = _select_group(
        subjects, activities, partitions, activity_names, DIAGNOSTIC_SUBJECTS, "diagnostic"
    )
    opt_subjects = {item.subject_id for item in optimization}
    diag_subjects = {item.subject_id for item in diagnostic}
    if not opt_subjects.isdisjoint(diag_subjects):
        raise ValueError("optimization and diagnostic subject ids overlap")
    if opt_subjects & set(SEALED_SUBJECTS) or diag_subjects & set(SEALED_SUBJECTS):
        raise ValueError("sealed subject entered the learning pilot")
    return optimization, diagnostic


def _select_group(
    subjects: np.ndarray,
    activities: np.ndarray,
    partitions: np.ndarray,
    activity_names: dict[int, str],
    group: tuple[int, ...],
    role: str,
) -> tuple[LearningWindow, ...]:
    chosen_rows: list[int] = []
    chosen: list[LearningWindow] = []
    for activity, paired in zip(range(1, 7), group):
        paired_rows = np.flatnonzero((subjects == paired) & (activities == activity))
        if paired_rows.size:
            index = int(paired_rows[0])
            how = "paired_subject"
        else:
            in_group = np.isin(subjects, group) & (activities == activity)
            candidates = [
                int(row) for row in np.flatnonzero(in_group) if int(row) not in chosen_rows
            ]
            if not candidates:
                raise ValueError(f"missing class {activity_names[activity]} in the {role} subject group")
            index = candidates[0]
            how = "group_fallback"
        subject = int(subjects[index])
        if subject in SEALED_SUBJECTS or subject not in group:
            raise ValueError(f"subject {subject} is outside the {role} subject group")
        chosen_rows.append(index)
        chosen.append(
            LearningWindow(
                row_index=index,
                subject_id=subject,
                activity_id=int(activities[index]),
                activity_name=activity_names[int(activities[index])],
                source_partition=str(partitions[index]),
                selection=how,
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
    """Kernel peak RSS. No ``ps`` fork, because that aborts an OpenMP convolution."""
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


def _window_dict(item: LearningWindow) -> dict[str, object]:
    return {
        "row_index": item.row_index,
        "subject_id": item.subject_id,
        "activity_id": item.activity_id,
        "activity_name": item.activity_name,
        "source_partition": item.source_partition,
        "selection": item.selection,
        "role": item.role,
    }


def _guard(started: float, optimizer_steps: int, *, starting_optimizer_step: bool) -> None:
    reason = next_action_block(
        elapsed_s=time.perf_counter() - started,
        rss_bytes=_ru_maxrss_bytes(),
        optimizer_steps=optimizer_steps,
        starting_optimizer_step=starting_optimizer_step,
    )
    if reason is not None:
        raise PilotLimit(reason)


def _copy_window(acceleration_g: np.ndarray, item: LearningWindow) -> np.ndarray:
    if item.subject_id in SEALED_SUBJECTS:
        raise RuntimeError(f"sealed subject {item.subject_id} reached encoding")
    return np.array(acceleration_g[item.row_index], dtype=np.float64, copy=True)


def _occupancy(window: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        tensors.append(torch.from_numpy(array))
    return tensors[0], tensors[1], tensors[2]


def _scale(
    frames: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    gain: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return frames[0] * gain, frames[1] * gain, frames[2] * gain


def _branch_units(model: CrossAxialThreeBranch) -> int:
    height, width = model.xy.spatial_out_size(IMAGE_SIZE, IMAGE_SIZE)
    units = model.config.out_channels * height * width
    if units != BRANCH_UNITS:
        raise RuntimeError(f"branch units are {units}, expected {BRANCH_UNITS}")
    if model.config.beta != 0.9 or model.config.threshold != 1.0:
        raise RuntimeError("beta or threshold differs from the current prototype")
    if model.config.n_temporal_bins != 4 or model.config.n_classes != 6:
        raise RuntimeError("temporal bins or class count differ from this pilot")
    return units


def _fresh_model(initial: dict[str, torch.Tensor]) -> CrossAxialThreeBranch:
    model = CrossAxialThreeBranch(
        ThreeBranchConfig(n_classes=6, learn_beta=False, bias=False, share_conv=False)
    )
    model.load_state_dict(initial)
    return model


def _initial_state() -> dict[str, torch.Tensor]:
    torch.manual_seed(PILOT_SEED)
    model = CrossAxialThreeBranch(
        ThreeBranchConfig(n_classes=6, learn_beta=False, bias=False, share_conv=False)
    )
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def _measurement(
    item: LearningWindow,
    gain: float,
    output: ThreeBranchTrainOutput,
    loss: torch.Tensor,
    units: int,
) -> dict[str, object]:
    counts = output.spike_counts.detach().reshape(-1)
    active = output.active_counts.detach().reshape(-1)
    branches = []
    for plane, spike_count, active_count in zip(PLANE_NAMES, counts, active):
        fraction = float(active_count.item()) / units
        branches.append(
            {
                "plane": plane,
                "spike_count": float(spike_count.item()),
                "active_count": float(active_count.item()),
                "active_fraction": fraction,
                "reason": branch_firing_reason(float(spike_count.item()), fraction),
            }
        )
    logits = [float(value) for value in output.logits.detach().reshape(-1)]
    return {
        "measurement": EXPLORATORY_LABEL,
        "gain": gain,
        "row_index": item.row_index,
        "subject_id": item.subject_id,
        "activity_id": item.activity_id,
        "activity_name": item.activity_name,
        "label_index": class_index(item.activity_id),
        "loss": float(loss.detach().item()),
        "loss_finite": bool(torch.isfinite(loss.detach()).item()),
        "prediction_index": int(output.logits.detach().argmax(dim=1).item()),
        "logits": logits,
        "branches": branches,
    }


def _gradient_norms(model: CrossAxialThreeBranch) -> dict[str, float]:
    norms: dict[str, float] = {}
    total_sq = 0.0
    for name, parameter in model.named_parameters():
        if parameter.grad is None or not bool(torch.isfinite(parameter.grad).all().item()):
            raise PilotLimit("non_finite")
        norm = float(parameter.grad.detach().norm().item())
        norms[name] = norm
        total_sq += norm * norm
    norms["total"] = float(total_sq**0.5)
    return norms


def run_learning_pilot(root: Path) -> dict[str, object]:
    """Run the prespecified pilot. One window is resident at a time."""
    started = time.perf_counter()
    payload: dict[str, object] = {
        "status": "stopped",
        "stop_reason": None,
        "firing_outcome": None,
        "in_band_gains": [],
        "gains": list(PILOT_GAINS),
        "gate": {
            "min_spikes": MIN_SPIKES,
            "max_spikes": MAX_SPIKES,
            "max_active_fraction": MAX_ACTIVE_FRACTION,
        },
        "signal": SIGNAL_NAME,
        "units": UNITS,
        "input": "total acceleration in g; occupancy gain applied after the encoder",
        "measurement": EXPLORATORY_LABEL,
        "generalization": "not_measured",
        "optimization_windows": [],
        "diagnostic_windows": [],
        "calibration": [],
        "training": [],
        "diagnostic_eval": [],
        "optimizer_steps": 0,
        "adam_lr": ADAM_LR,
        "seed": PILOT_SEED,
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torch_num_threads": int(torch.get_num_threads()),
        },
    }
    try:
        loaded = load_uci_har(root)
        optimization, diagnostic = select_learning_windows(
            loaded.subject_id,
            loaded.activity_id,
            loaded.source_partition,
            loaded.activity_names,
        )
        payload["optimization_windows"] = [_window_dict(item) for item in optimization]
        payload["diagnostic_windows"] = [_window_dict(item) for item in diagnostic]
        copied = {
            item.row_index: _copy_window(loaded.acceleration_g, item)
            for item in optimization + diagnostic
        }
        del loaded
        gc.collect()
        _guard(started, 0, starting_optimizer_step=False)
        initial = _initial_state()
        units = _branch_units(_fresh_model(initial))
        reasons_by_gain: dict[float, list[str]] = {}
        for gain in PILOT_GAINS:
            gain_windows = []
            gain_reasons: list[str] = []
            model = _fresh_model(initial)
            model.eval()
            for item in optimization:
                _guard(started, 0, starting_optimizer_step=False)
                frames = _scale(_occupancy(copied[item.row_index]), gain)
                with torch.no_grad():
                    output = model.forward_train(*frames)
                    loss = F.cross_entropy(
                        output.logits,
                        torch.tensor([class_index(item.activity_id)]),
                    )
                if not bool(torch.isfinite(loss.detach()).item()):
                    raise PilotLimit("non_finite")
                record = _measurement(item, gain, output, loss, units)
                gain_windows.append(record)
                gain_reasons.extend(str(branch["reason"]) for branch in record["branches"])  # type: ignore[index]
                del frames, output, loss
                _guard(started, 0, starting_optimizer_step=False)
            reasons_by_gain[gain] = gain_reasons
            payload["calibration"].append({"gain": gain, "windows": gain_windows})  # type: ignore[union-attr]
        in_band = gains_in_band(reasons_by_gain)
        payload["in_band_gains"] = in_band
        payload["planned_optimizer_steps"] = planned_optimizer_steps(in_band)
        if not in_band:
            payload["firing_outcome"] = "no in-band gain"
            payload["optimizer_steps"] = 0
            payload["status"] = "completed"
            return _finish(payload, started)
        payload["firing_outcome"] = "in_band"
        steps = 0
        for gain in in_band:
            model = _fresh_model(initial)
            model.train()
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=ADAM_LR,
                betas=(0.9, 0.999),
                weight_decay=0.0,
            )
            ordered = tuple(sorted(optimization, key=lambda item: item.row_index))
            for item in ordered:
                _guard(started, steps, starting_optimizer_step=True)
                frames = _scale(_occupancy(copied[item.row_index]), gain)
                optimizer.zero_grad(set_to_none=True)
                output = model.forward_train(*frames)
                loss = F.cross_entropy(
                    output.logits,
                    torch.tensor([class_index(item.activity_id)]),
                )
                if not bool(torch.isfinite(loss.detach()).item()):
                    raise PilotLimit("non_finite")
                loss.backward()
                norms = _gradient_norms(model)
                record = _measurement(item, gain, output, loss, units)
                record["step_index"] = steps
                record["gradient_l2"] = norms
                optimizer.step()
                steps += 1
                payload["training"].append(record)  # type: ignore[union-attr]
                payload["optimizer_steps"] = steps
                del frames, output, loss
                _guard(started, steps, starting_optimizer_step=False)
            model.eval()
            for item in tuple(sorted(diagnostic, key=lambda item: item.row_index)):
                _guard(started, steps, starting_optimizer_step=False)
                frames = _scale(_occupancy(copied[item.row_index]), gain)
                with torch.no_grad():
                    output = model.forward_train(*frames)
                    loss = F.cross_entropy(
                        output.logits,
                        torch.tensor([class_index(item.activity_id)]),
                    )
                if not bool(torch.isfinite(loss.detach()).item()):
                    raise PilotLimit("non_finite")
                record = _measurement(item, gain, output, loss, units)
                payload["diagnostic_eval"].append(record)  # type: ignore[union-attr]
                del frames, output, loss
                _guard(started, steps, starting_optimizer_step=False)
        payload["status"] = "completed"
        return _finish(payload, started)
    except PilotLimit as exc:
        payload["status"] = "stopped"
        payload["stop_reason"] = exc.reason
        return _finish(payload, started)
    except ValueError as exc:
        if "missing class" not in str(exc):
            raise
        payload["status"] = "stopped"
        payload["stop_reason"] = "missing_class"
        payload["message"] = str(exc)
        return _finish(payload, started)


def _finish(payload: dict[str, object], started: float) -> dict[str, object]:
    payload["elapsed_seconds"] = time.perf_counter() - started
    payload["ru_maxrss_bytes"] = _ru_maxrss_bytes()
    payload["mach_resident_size_max_bytes"] = _mach_resident_size_max()
    payload["note"] = (
        "Losses, spike counts, and predictions on these twelve training-pool "
        "windows are exploratory pilot measurements. They do not measure "
        "generalization and do not establish activity-recognition performance."
    )
    return payload


def _write(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bounded UCI HAR learning pilot")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/results/uci_har_learning_pilot.json"),
    )
    args = parser.parse_args()
    payload = run_learning_pilot(args.root)
    _write(args.output, payload)
    summary = {
        "status": payload["status"],
        "stop_reason": payload["stop_reason"],
        "firing_outcome": payload["firing_outcome"],
        "in_band_gains": payload["in_band_gains"],
        "optimizer_steps": payload["optimizer_steps"],
        "elapsed_seconds": payload["elapsed_seconds"],
        "ru_maxrss_bytes": payload["ru_maxrss_bytes"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
