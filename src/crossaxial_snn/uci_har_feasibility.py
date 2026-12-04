"""Bounded UCI HAR feasibility probe. Not a training run.

Phase A encodes six training-subject windows and evaluates the seeded
three-branch network under ``no_grad``. Phase B runs one forward and one
backward on the first of those windows, with no optimizer step.

Subjects 1 and 30 are never encoded. Dataset files are read from an
extracted tree outside the repository.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import platform
import resource
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from crossaxial_snn.encoder import IMAGE_SIZE, encode_window
from crossaxial_snn.events_to_frames import events_to_occupancy_frames
from crossaxial_snn.spike_activity import DIAGNOSTIC_INPUT_SCALE, DIAGNOSTIC_SCALE_NOTE
from crossaxial_snn.three_branch import (
    CrossAxialThreeBranch,
    ThreeBranchConfig,
    ThreeBranchOutput,
)
from crossaxial_snn.uci_har import (
    SIGNAL_NAME,
    UNITS,
    WINDOW_SAMPLES,
    load_uci_har,
)
from crossaxial_snn.uci_har_pilot import counted_forward_tensor_bytes
from crossaxial_snn.uci_har_probe import SEALED_PILOT_SUBJECT_IDS, SELECTION_RULE, select_training_probe

DEFAULT_ROOT = Path("/tmp/uci-har-check/UCI HAR Dataset")
PLANE_NAMES = ("XY", "YZ", "XZ")
PROBE_SEED = 0


def _ru_maxrss_bytes() -> int:
    """Peak RSS from ``getrusage``.

    On macOS ``ru_maxrss`` is bytes. On Linux it is kilobytes. The value is
    the high-water mark since process start, including imports.
    """
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return value
    return value * 1024


class _MachTaskBasic(ctypes.Structure):
    """``mach_task_basic_info`` from ``<mach/task_info.h>``."""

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


def _mach_resident_bytes() -> tuple[int, int] | None:
    """Current and peak RSS from ``task_info``, without forking.

    Forking ``ps`` during an OpenMP convolution aborts this interpreter.
    Returns ``None`` when the call is unavailable.
    """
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
    return int(info.resident_size), int(info.resident_size_max)


class _RssSampler:
    """Sample current RSS from ``task_info`` while a region runs."""

    def __init__(self, interval_s: float = 0.1) -> None:
        self.interval_s = interval_s
        self.samples: list[int] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="rss-sampler", daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            reading = _mach_resident_bytes()
            if reading is not None:
                self.samples.append(reading[0])
            self._stop.wait(self.interval_s)

    def __enter__(self) -> _RssSampler:
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._stop.set()
        self._thread.join()

    def peak_bytes(self) -> int | None:
        if not self.samples:
            return None
        return max(self.samples)


def _build_model() -> CrossAxialThreeBranch:
    torch.manual_seed(PROBE_SEED)
    return CrossAxialThreeBranch(
        ThreeBranchConfig(n_classes=6, learn_beta=False, bias=False, share_conv=False)
    )


def _copy_training_windows(root: Path, n_windows: int) -> tuple[list[dict[str, object]], np.ndarray]:
    loaded = load_uci_har(root)
    selected = select_training_probe(
        loaded.subject_id,
        loaded.activity_id,
        loaded.source_partition,
        loaded.activity_names,
    )
    chosen = selected[:n_windows]
    if any(item.subject_id in SEALED_PILOT_SUBJECT_IDS for item in chosen):
        raise RuntimeError("sealed subject selected")
    indices = [item.row_index for item in chosen]
    windows = np.array(loaded.acceleration_g[indices], dtype=np.float64, copy=True)
    meta = [
        {
            "row_index": item.row_index,
            "subject_id": item.subject_id,
            "activity_id": item.activity_id,
            "activity_name": item.activity_name,
            "source_partition": item.source_partition,
            "selection": item.selection,
        }
        for item in chosen
    ]
    del loaded
    gc.collect()
    return meta, windows


def _event_record(events: np.ndarray) -> dict[str, object]:
    by_time = np.zeros(WINDOW_SAMPLES, dtype=np.int64)
    by_plane = np.zeros(3, dtype=np.int64)
    by_plane_time = np.zeros((3, WINDOW_SAMPLES), dtype=np.int64)
    if events.shape[0]:
        np.add.at(by_time, events["t"], 1)
        for plane in range(3):
            mask = events["plane"] == plane
            by_plane[plane] = int(np.count_nonzero(mask))
            if np.any(mask):
                np.add.at(by_plane_time[plane], events["t"][mask], 1)
    return {
        "total": int(events.shape[0]),
        "by_plane": {name: int(by_plane[index]) for index, name in enumerate(PLANE_NAMES)},
        "by_time": by_time.tolist(),
        "by_plane_time": {
            name: by_plane_time[index].tolist() for index, name in enumerate(PLANE_NAMES)
        },
    }


def _frames(events: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xy, yz, xz = events_to_occupancy_frames(events, WINDOW_SAMPLES, height=IMAGE_SIZE, width=IMAGE_SIZE)
    tensors = []
    for plane in (xy, yz, xz):
        array = np.ascontiguousarray(plane, dtype=np.float32)[None, ...]
        tensors.append(torch.from_numpy(array))
    return tensors[0], tensors[1], tensors[2]


def _plane_forward_stats(output: ThreeBranchOutput, plane: int) -> dict[str, object]:
    spikes = output.spikes[0, plane].detach()
    membrane = output.mem[0, plane].detach()
    bins = output.branch_bins[0, plane].detach()
    fired = spikes.sum(dim=0) > 0
    n_units = int(fired.numel())
    bin_norms = [float(torch.linalg.vector_norm(bins[index]).item()) for index in range(bins.shape[0])]
    return {
        "spike_count": float(spikes.sum().item()),
        "active_neuron_fraction": float(fired.sum().item()) / n_units,
        "n_units": n_units,
        "membrane_min": float(membrane.min().item()),
        "membrane_p50": float(torch.quantile(membrane.float(), 0.5).item()),
        "membrane_p95": float(torch.quantile(membrane.float(), 0.95).item()),
        "membrane_max": float(membrane.max().item()),
        "temporal_bin_l2": bin_norms,
        "feature_l2": float(torch.linalg.vector_norm(bins).item()),
    }


def _eval_window(model: CrossAxialThreeBranch, window: np.ndarray, scale: float) -> dict[str, object]:
    if window.shape != (WINDOW_SAMPLES, 3):
        raise ValueError(f"expected {(WINDOW_SAMPLES, 3)}, got {window.shape}")
    started = time.perf_counter()
    events = encode_window(window)
    encode_s = time.perf_counter() - started
    xy, yz, xz = _frames(events)
    model.eval()
    forward_started = time.perf_counter()
    with torch.no_grad():
        output = model(xy * scale, yz * scale, xz * scale)
    forward_s = time.perf_counter() - forward_started
    planes = {
        name: _plane_forward_stats(output, index) for index, name in enumerate(PLANE_NAMES)
    }
    del xy, yz, xz, output
    gc.collect()
    return {
        "input_scale": scale,
        "encode_seconds": encode_s,
        "forward_seconds": forward_s,
        "events": _event_record(events),
        "planes": planes,
    }


def run_phase_a(root: Path) -> dict[str, object]:
    meta, windows = _copy_training_windows(root, n_windows=6)
    model = _build_model()
    before = [parameter.detach().clone() for parameter in model.parameters()]
    rss_before = _ru_maxrss_bytes()
    records = []
    with _RssSampler() as sampler:
        for index, description in enumerate(meta):
            window = windows[index]
            print(
                f"phase A window {index + 1}/6 subject {description['subject_id']} "
                f"{description['activity_name']}",
                file=sys.stderr,
                flush=True,
            )
            records.append(
                {
                    **description,
                    "acceleration_min_g": float(window.min()),
                    "acceleration_max_g": float(window.max()),
                    "scale_1": _eval_window(model, window, 1.0),
                    "scale_4_diagnostic": _eval_window(model, window, DIAGNOSTIC_INPUT_SCALE),
                }
            )
    unchanged = all(
        torch.equal(left, right) for left, right in zip(before, model.parameters())
    )
    return {
        "phase": "A",
        "dataset_root": str(root),
        "signal": SIGNAL_NAME,
        "units": UNITS,
        "selection_rule": SELECTION_RULE,
        "sealed_subject_ids": list(SEALED_PILOT_SUBJECT_IDS),
        "image_size": IMAGE_SIZE,
        "seed": PROBE_SEED,
        "mode": "eval",
        "grad_enabled": False,
        "diagnostic_scale": DIAGNOSTIC_INPUT_SCALE,
        "diagnostic_scale_note": DIAGNOSTIC_SCALE_NOTE,
        "parameters_unchanged": unchanged,
        "counted_forward_tensor_bytes": counted_forward_tensor_bytes(batch_size=1, time_steps=WINDOW_SAMPLES),
        "ru_maxrss_bytes_before_windows": rss_before,
        "ru_maxrss_bytes_after": _ru_maxrss_bytes(),
        "task_info_rss_peak_bytes_during_windows": sampler.peak_bytes(),
        "mach_resident_size_max_bytes": None if _mach_resident_bytes() is None else _mach_resident_bytes()[1],
        "memory_method": (
            "ru_maxrss is getrusage high-water since process start, in bytes on macOS. "
            "task_info_rss_peak is the maximum current resident_size from mach task_info "
            "(MACH_TASK_BASIC_INFO), sampled every 0.1 s in-process during the six "
            "windows. No ps fork is used, because forking during the OpenMP "
            "convolution aborts the interpreter. Counted tensor bytes are a "
            "separate estimate."
        ),
        "windows": records,
    }


def run_phase_b(root: Path) -> dict[str, object]:
    meta, windows = _copy_training_windows(root, n_windows=1)
    description = meta[0]
    window = windows[0]
    model = _build_model()
    model.train()
    before = [parameter.detach().clone() for parameter in model.parameters()]
    events = encode_window(window)
    xy, yz, xz = _frames(events)
    label = torch.tensor([int(description["activity_id"]) - 1], dtype=torch.long)
    rss_before = _ru_maxrss_bytes()
    mach_before = _mach_resident_bytes()
    with _RssSampler() as sampler:
        print(
            f"phase B subject {description['subject_id']} {description['activity_name']}",
            file=sys.stderr,
            flush=True,
        )
        forward_started = time.perf_counter()
        output = model(xy, yz, xz)
        loss = F.cross_entropy(output.logits, label)
        forward_s = time.perf_counter() - forward_started
        backward_started = time.perf_counter()
        loss.backward()
        backward_s = time.perf_counter() - backward_started
    loss_finite = bool(torch.isfinite(loss.detach()).item())
    logits_finite = bool(torch.isfinite(output.logits.detach()).all().item())
    gradients_finite = True
    grad_abs = {}
    missing_grad = []
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            missing_grad.append(name)
            gradients_finite = False
            continue
        if not torch.isfinite(parameter.grad).all():
            gradients_finite = False
        grad_abs[name] = float(parameter.grad.detach().abs().sum().item())
    parameters_unchanged = all(
        torch.equal(left, right) for left, right in zip(before, model.parameters())
    )
    return {
        "phase": "B",
        "dataset_root": str(root),
        "signal": SIGNAL_NAME,
        "units": UNITS,
        "window": description,
        "window_shape": list(window.shape),
        "class_index": int(label.item()),
        "batch_size": 1,
        "time_steps": WINDOW_SAMPLES,
        "optimizer_steps": 0,
        "mode": "train",
        "input_scale": 1.0,
        "loss": float(loss.detach().item()),
        "loss_finite": loss_finite,
        "logits_finite": logits_finite,
        "gradients_finite": gradients_finite,
        "missing_grad": missing_grad,
        "grad_abs_sum": grad_abs,
        "parameters_unchanged": parameters_unchanged,
        "forward_seconds": forward_s,
        "backward_seconds": backward_s,
        "counted_forward_tensor_bytes": counted_forward_tensor_bytes(
            batch_size=1,
            time_steps=WINDOW_SAMPLES,
        ),
        "ru_maxrss_bytes_before_forward": rss_before,
        "ru_maxrss_bytes_after": _ru_maxrss_bytes(),
        "mach_resident_bytes_before_forward": None if mach_before is None else mach_before[0],
        "mach_resident_size_max_bytes": None if _mach_resident_bytes() is None else _mach_resident_bytes()[1],
        "task_info_rss_peak_bytes_during_forward_backward": sampler.peak_bytes(),
        "torch_num_threads": int(torch.get_num_threads()),
        "memory_method": (
            "Fresh process. ru_maxrss is the getrusage high-water mark in bytes "
            "on macOS, including model construction. task_info_rss_peak is the "
            "maximum current resident_size from mach task_info sampled every "
            "0.1 s during the forward and backward, without forking. "
            "mach_resident_size_max is the kernel peak resident size for this "
            "process. Counted tensor bytes are the occupancy-plus-trace estimate."
        ),
    }


def _walking_window(root: Path) -> tuple[dict[str, object], np.ndarray]:
    """Subject 2's earliest WALKING window. Subjects 1 and 30 are not copied."""
    meta, windows = _copy_training_windows(root, n_windows=1)
    description = meta[0]
    subject = int(description["subject_id"])
    if subject in SEALED_PILOT_SUBJECT_IDS or subject != 2:
        raise RuntimeError(f"benchmark window subject is {subject}")
    if description["activity_name"] != "WALKING" or int(description["row_index"]) != 7431:
        raise RuntimeError(f"benchmark window is not subject 2 walking row 7431: {description}")
    return description, windows[0]


def _occupancy_tensors(window: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    events = encode_window(window)
    xy, yz, xz = events_to_occupancy_frames(
        events,
        WINDOW_SAMPLES,
        height=IMAGE_SIZE,
        width=IMAGE_SIZE,
    )
    tensors = []
    for plane in (xy, yz, xz):
        array = np.ascontiguousarray(plane, dtype=np.float32)[None, ...]
        tensors.append(torch.from_numpy(array))
    return tensors[0], tensors[1], tensors[2]


def _seeded_model() -> CrossAxialThreeBranch:
    torch.manual_seed(PROBE_SEED)
    return CrossAxialThreeBranch(
        ThreeBranchConfig(n_classes=6, learn_beta=False, bias=False, share_conv=False)
    )


def _environment() -> dict[str, str]:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_num_threads": str(torch.get_num_threads()),
    }


def _max_abs(left: torch.Tensor, right: torch.Tensor) -> float:
    return float((left.detach() - right.detach()).abs().max().item())


def run_t128_equivalence(root: Path) -> dict[str, object]:
    """One process. Numerical check only. RSS is measured in fresh bench processes."""
    description, window = _walking_window(root)
    reference = _seeded_model()
    optimized = CrossAxialThreeBranch(
        ThreeBranchConfig(n_classes=6, learn_beta=False, bias=False, share_conv=False)
    )
    optimized.load_state_dict(reference.state_dict())
    reference.train()
    optimized.train()
    xy, yz, xz = _occupancy_tensors(window)
    label = torch.tensor([int(description["activity_id"]) - 1], dtype=torch.long)
    reference_out = reference(xy, yz, xz)
    reference_loss = F.cross_entropy(reference_out.logits, label)
    reference_loss.backward()
    optimized_out = optimized.forward_train(xy, yz, xz)
    optimized_loss = F.cross_entropy(optimized_out.logits, label)
    optimized_loss.backward()
    reference_counts = reference_out.spikes.sum(dim=(2, 3, 4, 5))
    grad_diff = {
        "xy.conv.weight": _max_abs(optimized.xy.conv.weight.grad, reference.xy.conv.weight.grad),
        "yz.conv.weight": _max_abs(optimized.yz.conv.weight.grad, reference.yz.conv.weight.grad),
        "xz.conv.weight": _max_abs(optimized.xz.conv.weight.grad, reference.xz.conv.weight.grad),
        "readout.weight": _max_abs(optimized.readout.weight.grad, reference.readout.weight.grad),
        "readout.bias": _max_abs(optimized.readout.bias.grad, reference.readout.bias.grad),
    }
    finite = all(
        torch.isfinite(parameter.grad).all().item()
        for model in (reference, optimized)
        for parameter in model.parameters()
        if parameter.grad is not None
    )
    return {
        "phase": "equiv",
        "window": description,
        "signal": SIGNAL_NAME,
        "units": UNITS,
        "input_scale": 1.0,
        "optimizer_steps": 0,
        "bins_equal": bool(torch.equal(optimized_out.branch_bins, reference_out.branch_bins)),
        "spike_counts_equal": bool(torch.equal(optimized_out.spike_counts, reference_counts)),
        "logit_max_abs": _max_abs(optimized_out.logits, reference_out.logits),
        "feature_max_abs": _max_abs(optimized_out.features, reference_out.features),
        "loss_reference": float(reference_loss.detach().item()),
        "loss_optimized": float(optimized_loss.detach().item()),
        "grad_max_abs": grad_diff,
        "gradients_finite": finite,
        "reference_spike_counts": [float(value) for value in reference_counts.detach().reshape(-1)],
        "atol": 1e-5,
        "environment": _environment(),
    }


def run_forward_benchmark(root: Path, impl: str) -> dict[str, object]:
    """Fresh-process timing and RSS for one implementation."""
    if impl not in {"reference", "optimized"}:
        raise ValueError(impl)
    description, window = _walking_window(root)
    model = _seeded_model()
    model.train()
    before = [parameter.detach().clone() for parameter in model.parameters()]
    xy, yz, xz = _occupancy_tensors(window)
    label = torch.tensor([int(description["activity_id"]) - 1], dtype=torch.long)
    rss_before = _ru_maxrss_bytes()
    with _RssSampler() as sampler:
        forward_started = time.perf_counter()
        if impl == "reference":
            output = model(xy, yz, xz)
        else:
            output = model.forward_train(xy, yz, xz)
        loss = F.cross_entropy(output.logits, label)
        forward_s = time.perf_counter() - forward_started
        backward_started = time.perf_counter()
        loss.backward()
        backward_s = time.perf_counter() - backward_started
    parameters_unchanged = all(
        torch.equal(left, right) for left, right in zip(before, model.parameters())
    )
    gradients_finite = all(
        parameter.grad is not None and bool(torch.isfinite(parameter.grad).all().item())
        for parameter in model.parameters()
    )
    mach = _mach_resident_bytes()
    return {
        "phase": f"bench-{impl}",
        "impl": impl,
        "window": description,
        "signal": SIGNAL_NAME,
        "units": UNITS,
        "batch_size": 1,
        "time_steps": WINDOW_SAMPLES,
        "input_scale": 1.0,
        "optimizer_steps": 0,
        "loss": float(loss.detach().item()),
        "loss_finite": bool(torch.isfinite(loss.detach()).item()),
        "gradients_finite": gradients_finite,
        "parameters_unchanged": parameters_unchanged,
        "forward_seconds": forward_s,
        "backward_seconds": backward_s,
        "counted_forward_tensor_bytes": counted_forward_tensor_bytes(
            batch_size=1,
            time_steps=WINDOW_SAMPLES,
        ),
        "ru_maxrss_bytes_before_forward": rss_before,
        "ru_maxrss_bytes_after": _ru_maxrss_bytes(),
        "task_info_rss_peak_bytes": sampler.peak_bytes(),
        "mach_resident_size_max_bytes": None if mach is None else mach[1],
        "torch_num_threads": int(torch.get_num_threads()),
        "environment": _environment(),
        "memory_method": (
            "Fresh process. ru_maxrss is getrusage high-water in bytes on macOS, "
            "including model construction and frame build. task_info_rss_peak is "
            "the maximum current resident_size from mach task_info sampled every "
            "0.1 s during forward and backward, without forking. "
            "mach_resident_size_max is the kernel peak for this process. "
            "counted_forward_tensor_bytes is the occupancy-plus-trace estimate "
            "for the reference stacks, not a measured RSS."
        ),
    }


def _write(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bounded UCI HAR feasibility probe")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--phase",
        choices=("A", "B", "equiv", "bench-reference", "bench-optimized"),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.root.is_dir():
        raise SystemExit(f"dataset root is not a directory: {args.root}")
    if args.phase == "A":
        payload = run_phase_a(args.root)
    elif args.phase == "B":
        payload = run_phase_b(args.root)
    elif args.phase == "equiv":
        payload = run_t128_equivalence(args.root)
    elif args.phase == "bench-reference":
        payload = run_forward_benchmark(args.root, "reference")
    elif args.phase == "bench-optimized":
        payload = run_forward_benchmark(args.root, "optimized")
    else:
        raise SystemExit(f"unknown phase {args.phase}")
    _write(args.output, payload)
    summary = {
        key: payload[key]
        for key in payload
        if key not in {"windows"}
    }
    if args.phase == "A":
        summary["n_windows"] = len(payload["windows"])
        summary["subjects"] = [item["subject_id"] for item in payload["windows"]]
        summary["activities"] = [item["activity_name"] for item in payload["windows"]]
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
