"""Draw the Stage-A review figures from one development window and saved scores.

Regenerate from the repository root:

    PYTHONPATH=src python docs/figures/make_stage_a_figures.py

The official loader returns the full UCI HAR matrix. This script copies
only the earliest WALKING window of subject 2 and does not plot or score
subject 1 or subject 30. It does not load a checkpoint or take an
optimizer step. Figures 7-9 read the saved score JSON only.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from crossaxial_snn.delta_encoding import encode_delta_window
from crossaxial_snn.encoder import (
    G_MAX,
    IMAGE_SIZE,
    PLANE_XY,
    PLANE_XZ,
    PLANE_YZ,
    encode_window,
    g_to_pixel,
)
from crossaxial_snn.events_to_frames import events_to_occupancy_frames
from crossaxial_snn.three_branch import ThreeBranchConfig
from crossaxial_snn.uci_har import SAMPLE_RATE_HZ, WINDOW_SAMPLES, load_uci_har

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
DATASET = Path("/tmp/uci-har-check/UCI HAR Dataset")
SCORES = ROOT / "outputs" / "results" / "stage_a"
SUBJECTS = tuple(range(2, 30))
ACTIVITY_NAMES = (
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
)
TRAJECTORY_COLOR = "#0072B2"
DELTA_COLOR = "#D55E00"
DELTA_THRESHOLD_G = 0.05
EXPECTED = {
    "trajectory_accuracy": 0.48878559404047695,
    "delta_accuracy": 0.3622990057189105,
    "trajectory_macro_f1": 0.4484064075301526,
    "delta_macro_f1": 0.24606455658851178,
    "trajectory_events_per_window": 807.5335419403864,
    "delta_events_per_window": 78.95289159964196,
}


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values))


def _score(subject: int, method: str) -> dict[str, object]:
    path = SCORES / f"fold_{subject:02d}" / f"{method}_score.json"
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"{path} is not an object")
    return payload


def _development_window() -> tuple[np.ndarray, dict[str, object]]:
    dataset = load_uci_har(DATASET)
    matches = np.flatnonzero((dataset.subject_id == 2) & (dataset.activity_id == 1))
    if matches.size == 0:
        raise ValueError("subject 2 has no WALKING windows")
    row = int(matches[0])
    subject = int(dataset.subject_id[row])
    if subject in (1, 30):
        raise ValueError("refusing a protected acceleration window")
    activity = int(dataset.activity_id[row])
    window = np.array(dataset.acceleration_g[row], dtype=np.float64, copy=True)
    if window.shape != (WINDOW_SAMPLES, 3):
        raise ValueError(f"unexpected window shape {window.shape}")
    provenance = {
        "source": "UCI HAR total acceleration, official loader order",
        "dataset_root": str(DATASET),
        "subject_id": subject,
        "row_index": row,
        "activity_id": activity,
        "activity_name": dataset.activity_names[activity],
        "source_partition": str(dataset.source_partition[row]),
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "samples": WINDOW_SAMPLES,
        "selection": "earliest loader-order WALKING window of subject 2",
        "role": "encoder illustration; not a score",
    }
    return window, provenance


def cumulative_raw_and_spatial_pixels(
    events: np.ndarray,
    plane: int,
    t_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative raw events and distinct spatial pixels through time.

    The second curve counts distinct ``(column, row)`` pairs on one plane,
    ignoring the sample index. It is not the number of distinct
    ``(t, plane, row, column)`` occupancy voxels.
    """
    selected = events[events["plane"] == plane]
    raw_counts = np.bincount(selected["t"].astype(np.int64), minlength=t_len).astype(np.float64)
    grouped: list[list[tuple[int, int]]] = [[] for _ in range(t_len)]
    for event in selected:
        grouped[int(event["t"])].append((int(event["x"]), int(event["y"])))
    seen: set[tuple[int, int]] = set()
    spatial = np.empty(t_len, dtype=np.float64)
    for t in range(t_len):
        seen.update(grouped[t])
        spatial[t] = float(len(seen))
    return np.cumsum(raw_counts), spatial


def _footer(fig: plt.Figure, text: str) -> None:
    fig.text(0.01, 0.01, text, fontsize=7, ha="left", va="bottom", wrap=True)


def _save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


def figure_acceleration(window: np.ndarray, provenance: dict[str, object]) -> None:
    time_s = np.arange(WINDOW_SAMPLES, dtype=np.float64) / SAMPLE_RATE_HZ
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    for column, name in enumerate(("X", "Y", "Z")):
        ax.plot(time_s, window[:, column], label=f"{name} total acceleration", linewidth=1.2)
    ax.set_title("Figure 1. One official three-axis acceleration window")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Total acceleration (g)")
    ax.set_xlim(0.0, (WINDOW_SAMPLES - 1) / SAMPLE_RATE_HZ)
    ax.legend(frameon=False, ncol=3)
    ax.axhline(0.0, color="0.5", linewidth=0.6)
    _footer(
        fig,
        "Source: subject {subject_id}, row {row_index}, {activity_name}, "
        "partition {source_partition}. {selection}. 128 samples at 50 Hz. Not a model output.".format(
            **provenance
        ),
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, "figure_01_window_acceleration.png")


def figure_phase_space(window: np.ndarray, provenance: dict[str, object]) -> None:
    pairs = ((0, 1, "X (g)", "Y (g)", "XY"), (1, 2, "Y (g)", "Z (g)", "YZ"), (0, 2, "X (g)", "Z (g)", "XZ"))
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 7.4))
    for column, (first, second, xlabel, ylabel, name) in enumerate(pairs):
        horizontal = window[:, first]
        vertical = window[:, second]
        low = float(min(horizontal.min(), vertical.min()))
        high = float(max(horizontal.max(), vertical.max()))
        pad = max(0.05, 0.08 * (high - low))
        for row, (limit_low, limit_high, subtitle) in enumerate(
            (
                (-G_MAX, G_MAX, "encoder domain"),
                (low - pad, high + pad, "display zoom only"),
            )
        ):
            ax = axes[row, column]
            ax.plot(horizontal, vertical, color="0.2", linewidth=1.0)
            ax.scatter(horizontal[0], vertical[0], s=18, label="t = 0", zorder=3)
            ax.scatter(horizontal[-1], vertical[-1], s=18, marker="s", label="t = 127", zorder=3)
            ax.set_xlim(limit_low, limit_high)
            ax.set_ylim(limit_low, limit_high)
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(f"{name}, {subtitle}")
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            if row == 0 and column == 0:
                ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Figure 2. Continuous phase-space samples from the same window")
    _footer(
        fig,
        "Source: subject {subject_id}, row {row_index}. Connected samples in g. "
        "The top row keeps the full -2.5 g to +2.5 g encoder domain. "
        "The bottom row is a display zoom of the same samples and is not the encoder domain. "
        "Neither row is rasterized or a spike train.".format(**provenance),
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    _save(fig, "figure_02_continuous_phase_space.png")


def figure_raster(window: np.ndarray, events: np.ndarray, provenance: dict[str, object]) -> None:
    frames = events_to_occupancy_frames(events, WINDOW_SAMPLES)
    planes = (
        (PLANE_XY, frames[0], window[:, 0], window[:, 1], "XY", "column from X", "row from Y"),
        (PLANE_YZ, frames[1], window[:, 1], window[:, 2], "YZ", "column from Y", "row from Z"),
        (PLANE_XZ, frames[2], window[:, 0], window[:, 2], "XZ", "column from X", "row from Z"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(10.6, 9.0))
    for column, (plane, frame, horizontal, vertical, name, xlabel, ylabel) in enumerate(planes):
        occupied = np.any(frame[:, 0] > 0, axis=0)
        columns = g_to_pixel(horizontal)
        rows = g_to_pixel(vertical)
        plane_events = events[events["plane"] == plane]
        full = axes[0, column]
        full.imshow(occupied, cmap="gray_r", origin="upper", interpolation="nearest", vmin=0, vmax=1)
        full.scatter(columns, rows, s=8, facecolors="none", edgecolors="#D55E00", linewidths=0.6)
        full.set_title(f"{name} full grid\n{int(plane_events.shape[0])} raw events")
        full.set_xlim(-0.5, IMAGE_SIZE - 0.5)
        full.set_ylim(IMAGE_SIZE - 0.5, -0.5)
        zoom = axes[1, column]
        zoom.imshow(occupied, cmap="gray_r", origin="upper", interpolation="nearest", vmin=0, vmax=1)
        zoom.scatter(columns, rows, s=16, facecolors="none", edgecolors="#D55E00", linewidths=0.6)
        active = np.argwhere(occupied)
        if active.size:
            row_min = max(0, int(min(active[:, 0].min(), rows.min())) - 6)
            row_max = min(IMAGE_SIZE - 1, int(max(active[:, 0].max(), rows.max())) + 6)
            col_min = max(0, int(min(active[:, 1].min(), columns.min())) - 6)
            col_max = min(IMAGE_SIZE - 1, int(max(active[:, 1].max(), columns.max())) + 6)
            zoom.set_xlim(col_min - 0.5, col_max + 0.5)
            zoom.set_ylim(row_max + 0.5, row_min - 0.5)
        zoom.set_title(f"{name} display crop")
        full.set_xlabel("column (pixel, rightward)")
        zoom.set_xlabel(f"{xlabel}\n(pixel, rightward)")
        full.set_ylabel(f"{ylabel}\n(pixel, 0 at top)" if column == 0 else "")
        zoom.set_ylabel(f"{ylabel}\n(pixel, 0 at top)" if column == 0 else "")
        for ax in (full, zoom):
            ax.tick_params(labelsize=8)
    fig.suptitle("Figure 3. Rasterized trajectories on the 224 by 224 grid")
    _footer(
        fig,
        "Source: subject {subject_id}, row {row_index}. Gray cells are time-collapsed "
        "binary occupancy. Orange rings are the 128 mapped samples. Row 0 is the top "
        "in both rows, matching frame[t, 0, row, column]. The lower row only changes "
        "the displayed limits.".format(**provenance),
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.95), h_pad=2.4)
    _save(fig, "figure_03_rasterized_planes.png")


def figure_trajectory_time(events: np.ndarray, provenance: dict[str, object]) -> None:
    time_s = np.arange(WINDOW_SAMPLES, dtype=np.float64) / SAMPLE_RATE_HZ
    fig, axes = plt.subplots(3, 3, figsize=(9.8, 7.6), sharex=True)
    plane_rows = (
        (PLANE_XY, "XY", "column u from X", "row v from Y"),
        (PLANE_YZ, "YZ", "column u from Y", "row v from Z"),
        (PLANE_XZ, "XZ", "column u from X", "row v from Z"),
    )
    for row, (plane, name, column_label, row_label) in enumerate(plane_rows):
        selected = events[events["plane"] == plane]
        times = selected["t"].astype(np.float64) / SAMPLE_RATE_HZ
        axes[row, 0].scatter(times, selected["x"], s=6, color=TRAJECTORY_COLOR)
        axes[row, 1].scatter(times, selected["y"], s=6, color=TRAJECTORY_COLOR)
        cumulative_raw, spatial_pixels = cumulative_raw_and_spatial_pixels(
            events, plane, WINDOW_SAMPLES
        )
        axes[row, 2].plot(time_s, cumulative_raw, color=TRAJECTORY_COLOR, label="cumulative raw events")
        axes[row, 2].plot(
            time_s,
            spatial_pixels,
            color="0.15",
            linestyle="--",
            label="unique spatial pixels",
        )
        axes[row, 0].set_ylabel(f"{name}\npixel index, 0 at top")
        axes[row, 0].set_ylim(IMAGE_SIZE, -1)
        axes[row, 1].set_ylim(IMAGE_SIZE, -1)
        if row == 0:
            axes[row, 0].set_title(column_label)
            axes[row, 1].set_title(row_label)
            axes[row, 2].set_title("Cumulative raw events\nand spatial pixels")
            axes[row, 2].legend(frameon=False, fontsize=6, loc="upper left")
        else:
            axes[row, 0].set_title(column_label)
            axes[row, 1].set_title(row_label)
        if row == 2:
            for column in range(3):
                axes[row, column].set_xlabel("Time (s)")
    fig.suptitle(
        f"Figure 4. Time-resolved trajectory events, {int(events.shape[0])} raw events "
        f"before occupancy"
    )
    _footer(
        fig,
        "Source: subject {subject_id}, row {row_index}. Points are raw emitted events; "
        "pixel index 0 is at the top, matching the raster. The solid curve sums raw events. "
        "The dashed curve counts distinct (column, row) pixels visited on that plane. "
        "It is not a count of unique (t, plane, row, column) occupancy voxels. "
        "Gain is not applied.".format(**provenance),
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    _save(fig, "figure_04_trajectory_time.png")


def figure_delta(window: np.ndarray, trajectory_events: np.ndarray, provenance: dict[str, object]) -> None:
    events = encode_delta_window(window, DELTA_THRESHOLD_G)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
    for plane, name in enumerate(("X", "Y", "Z")):
        selected = events[events["plane"] == plane]
        axes[0].scatter(
            selected["t"].astype(np.float64) / SAMPLE_RATE_HZ,
            np.full(selected.shape[0], plane),
            s=16,
        )
    counts = [int(np.sum(events["plane"] == plane)) for plane in range(3)]
    axes[0].set_yticks(
        (0, 1, 2),
        (f"X, {counts[0]} raw events", f"Y, {counts[1]} raw events", f"Z, {counts[2]} raw events"),
    )
    axes[0].set_ylim(-0.5, 2.5)
    axes[0].set_xlim(0.0, (WINDOW_SAMPLES - 1) / SAMPLE_RATE_HZ)
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("ON stream")
    axes[0].set_title(f"Delta ON events at fixed row {int(events['y'][0]) if events.size else 112}")
    axes[1].bar(
        (0, 1),
        (int(trajectory_events.shape[0]), int(events.shape[0])),
        color=(TRAJECTORY_COLOR, DELTA_COLOR),
    )
    axes[1].set_xticks((0, 1), ("Trajectory", "Delta"))
    axes[1].set_ylabel("Raw emitted events in this window")
    axes[1].set_title("Same window, different encoder rules")
    fig.suptitle("Figure 5. Delta encoder for the same acceleration window")
    _footer(
        fig,
        "Source: subject {subject_id}, row {row_index}. Threshold 0.05 g, the value stored "
        "on every completed Stage-A delta fold. t=0 is silent. Each marker is one raw ON event "
        "at the current sample's mapped column and fixed row 112. Counts are before occupancy.".format(
            **provenance
        ),
    )
    fig.tight_layout(rect=(0, 0.12, 1, 0.9))
    _save(fig, "figure_05_delta_time.png")


def figure_architecture() -> None:
    config = ThreeBranchConfig(n_classes=6, learn_beta=False, bias=False)
    feature_count = 3 * config.n_temporal_bins * config.out_channels * config.spatial_pool[0] * config.spatial_pool[1]
    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")
    boxes = (
        (0.2, 2.3, 1.8, 1.6, "Encoder events\nXY, YZ, XZ\nor X, Y, Z"),
        (2.3, 2.3, 1.7, 1.6, "Binary occupancy\nT x 224 x 224\nthen gain"),
        (4.3, 4.2, 2.3, 1.3, "XY Conv2d\nunshared weights\nLeaky"),
        (4.3, 2.35, 2.3, 1.3, "YZ Conv2d\nunshared weights\nLeaky"),
        (4.3, 0.5, 2.3, 1.3, "XZ Conv2d\nunshared weights\nLeaky"),
        (6.9, 2.15, 2.05, 1.9, "4x4 spatial\nspike-sum pool\n4 temporal bins"),
        (9.1, 2.2, 2.4, 1.8, f"Concat {feature_count}\nlinear to 6 logits"),
    )
    for x, y, width, height, label in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                width,
                height,
                boxstyle="round,pad=0.04,rounding_size=0.08",
                linewidth=0.8,
                facecolor="white",
                edgecolor="0.2",
            )
        )
        ax.text(x + width / 2, y + height / 2, label, ha="center", va="center", fontsize=8)
    for start, end in (
        ((2.0, 3.1), (2.3, 3.1)),
        ((4.0, 3.4), (4.3, 4.8)),
        ((4.0, 3.1), (4.3, 3.0)),
        ((4.0, 2.8), (4.3, 1.2)),
        ((6.6, 4.85), (6.9, 3.5)),
        ((6.6, 3.0), (6.9, 3.1)),
        ((6.6, 1.15), (6.9, 2.7)),
        ((8.95, 3.1), (9.1, 3.1)),
    ):
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "lw": 0.8})
    ax.set_title("Figure 6. Executed three-branch path from events to six activity logits")
    _footer(
        fig,
        "Source: ThreeBranchConfig(n_classes=6, learn_beta=False, bias=False). "
        f"beta={config.beta}, threshold={config.threshold}, reset={config.reset_mechanism}, "
        f"kernel={config.kernel_size}, stride={config.stride}, padding={config.padding}, "
        f"channels={config.out_channels}, pool={config.spatial_pool}, bins={config.n_temporal_bins}. "
        "The three Conv2d branches do not share weights. "
        "Diagram of the code, not a scored forward pass. Beta is fixed and is not learned.",
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save(fig, "figure_06_snn_diagram.png")


def _series() -> dict[str, object]:
    rows = []
    recalls = {name: {"trajectory": [], "delta": []} for name in ACTIVITY_NAMES}
    supports = {name: {"trajectory": [], "delta": []} for name in ACTIVITY_NAMES}
    for subject in SUBJECTS:
        item: dict[str, object] = {"subject_id": subject}
        for method in ("trajectory", "delta"):
            payload = _score(subject, method)
            counts = payload["confusion_matrix"]["counts"]
            if not isinstance(counts, list) or len(counts) != 6:
                raise ValueError(f"subject {subject} {method} confusion is unusable")
            windows = payload["event_windows"]
            if not isinstance(windows, list) or not windows:
                raise ValueError(f"subject {subject} {method} has no event windows")
            events_per_window = int(payload["raw_encoder_event_total"]) / len(windows)
            item[f"{method}_accuracy"] = float(payload["accuracy"])
            item[f"{method}_macro_f1"] = float(payload["macro_f1"])
            item[f"{method}_events_per_window"] = events_per_window
            item[f"{method}_windows"] = len(windows)
            for index, name in enumerate(ACTIVITY_NAMES):
                row = counts[index]
                support = int(sum(int(value) for value in row))
                supports[name][method].append(support)
                if support == 0:
                    continue
                recalls[name][method].append(int(row[index]) / support)
        rows.append(item)
    summary = {
        "trajectory_accuracy": _mean([float(row["trajectory_accuracy"]) for row in rows]),
        "delta_accuracy": _mean([float(row["delta_accuracy"]) for row in rows]),
        "trajectory_macro_f1": _mean([float(row["trajectory_macro_f1"]) for row in rows]),
        "delta_macro_f1": _mean([float(row["delta_macro_f1"]) for row in rows]),
        "trajectory_events_per_window": _mean(
            [float(row["trajectory_events_per_window"]) for row in rows]
        ),
        "delta_events_per_window": _mean([float(row["delta_events_per_window"]) for row in rows]),
    }
    for key, expected in EXPECTED.items():
        if summary[key] != expected:
            raise ValueError(f"{key} recomputed as {summary[key]} and does not match {expected}")
    mean_recall = {
        name: {
            method: _mean(values) if values else None
            for method, values in methods.items()
        }
        for name, methods in recalls.items()
    }
    return {"subjects": rows, "summary": summary, "mean_recall": mean_recall, "supports": supports}


def figure_accuracy(series: dict[str, object]) -> None:
    rows = series["subjects"]
    if not isinstance(rows, list):
        raise ValueError("subject series missing")
    subjects = [int(row["subject_id"]) for row in rows]
    trajectory = [float(row["trajectory_accuracy"]) for row in rows]
    delta = [float(row["delta_accuracy"]) for row in rows]
    fig, ax = plt.subplots(figsize=(10.4, 4.4))
    ax.plot(subjects, trajectory, marker="o", color=TRAJECTORY_COLOR, label="Trajectory")
    ax.plot(subjects, delta, marker="s", color=DELTA_COLOR, label="Delta")
    callouts = {
        14: (10.4, 0.16),
        28: (24.6, 0.16),
    }
    for subject, text_xy in callouts.items():
        index = subjects.index(subject)
        ax.annotate(
            f"subject {subject}, delta ahead",
            xy=(subject, min(trajectory[index], delta[index])),
            xytext=text_xy,
            ha="left",
            fontsize=8,
            arrowprops={"arrowstyle": "->", "lw": 0.6},
        )
    ax.set_xticks(subjects)
    ax.set_xlim(1.5, 29.5)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Held-out subject")
    ax.set_ylabel("Accuracy")
    ax.set_title("Figure 7. Stage-A accuracy, one point per held-out subject")
    ax.legend(frameon=False)
    _footer(
        fig,
        "Source: outputs/results/stage_a/fold_XX/{trajectory,delta}_score.json for subjects 2-29. "
        "Equal subject weight. Subjects 14 and 28 are the adverse trajectory results. "
        "This is development Stage A, not subject 30.",
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save(fig, "figure_07_paired_accuracy.png")


def figure_events(series: dict[str, object]) -> None:
    rows = series["subjects"]
    if not isinstance(rows, list):
        raise ValueError("subject series missing")
    subjects = [int(row["subject_id"]) for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4))
    axes[0].plot(
        subjects,
        [float(row["trajectory_events_per_window"]) for row in rows],
        marker="o",
        color=TRAJECTORY_COLOR,
        label="Trajectory",
    )
    axes[0].plot(
        subjects,
        [float(row["delta_events_per_window"]) for row in rows],
        marker="s",
        color=DELTA_COLOR,
        label="Delta",
    )
    axes[0].set_xticks((2, 8, 14, 21, 28))
    axes[0].set_xlabel("Held-out subject")
    axes[0].set_ylabel("Raw encoder events per window")
    axes[0].set_title("Equal-subject event rate")
    axes[0].legend(frameon=False)
    axes[1].scatter(
        [float(row["trajectory_events_per_window"]) for row in rows],
        [float(row["trajectory_accuracy"]) for row in rows],
        color=TRAJECTORY_COLOR,
        label="Trajectory",
    )
    axes[1].scatter(
        [float(row["delta_events_per_window"]) for row in rows],
        [float(row["delta_accuracy"]) for row in rows],
        color=DELTA_COLOR,
        marker="s",
        label="Delta",
    )
    axes[1].set_xlabel("Raw encoder events per window")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_title("Descriptive comparison")
    axes[1].legend(frameon=False)
    fig.suptitle("Figure 8. Raw emitted events, not occupied voxels or SNN spikes")
    _footer(
        fig,
        "Source: raw_encoder_event_total divided by that subject's window count, then plotted "
        "per subject. Windows are not pooled. The right panel is descriptive: it does not "
        "establish a causal link or an energy relationship. Each encoder has 28 points.",
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.92))
    _save(fig, "figure_08_events_and_accuracy.png")


def figure_recall(series: dict[str, object]) -> None:
    recall = series["mean_recall"]
    if not isinstance(recall, dict):
        raise ValueError("recall series missing")
    positions = np.arange(len(ACTIVITY_NAMES), dtype=np.float64)
    trajectory = [float(recall[name]["trajectory"]) for name in ACTIVITY_NAMES]
    delta = [float(recall[name]["delta"]) for name in ACTIVITY_NAMES]
    fig, (ax, table_ax) = plt.subplots(
        2,
        1,
        figsize=(10.4, 7.6),
        gridspec_kw={"height_ratios": (2.2, 1.6)},
    )
    ax.bar(positions - 0.18, trajectory, width=0.36, color=TRAJECTORY_COLOR, label="Trajectory")
    ax.bar(positions + 0.18, delta, width=0.36, color=DELTA_COLOR, label="Delta")
    ax.set_xticks(positions, [name.replace("_", "\n") for name in ACTIVITY_NAMES])
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Equal-subject mean recall")
    ax.set_title("Figure 9. Class recall from the saved confusion matrices")
    ax.legend(frameon=False, loc="upper left")
    cell_text = [
        [
            name,
            repr(float(recall[name]["trajectory"])),
            repr(float(recall[name]["delta"])),
        ]
        for name in ACTIVITY_NAMES
    ]
    table_ax.axis("off")
    table_ax.set_title("Equal-subject means, unrounded", loc="left", fontsize=10)
    table = table_ax.table(
        cellText=cell_text,
        colLabels=("Activity", "Trajectory recall", "Delta recall"),
        colWidths=(0.34, 0.33, 0.33),
        loc="upper center",
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.35)
    for (_row_index, column_index), cell in table.get_celld().items():
        if column_index > 0:
            cell.get_text().set_horizontalalignment("right")
    _footer(
        fig,
        "Source: for each subject, recall is the confusion diagonal divided by that row's support, "
        "then the 28 subject recalls are averaged with equal weight. The table repeats those means. "
        "SITTING, STANDING, and WALKING_UPSTAIRS are the weak classes.",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, "figure_09_class_recall.png")


def main() -> None:
    window, provenance = _development_window()
    events = encode_window(window)
    figure_acceleration(window, provenance)
    figure_phase_space(window, provenance)
    figure_raster(window, events, provenance)
    figure_trajectory_time(events, provenance)
    figure_delta(window, events, provenance)
    figure_architecture()
    series = _series()
    figure_accuracy(series)
    figure_events(series)
    figure_recall(series)
    record = {
        "window": provenance,
        "trajectory_raw_events": int(events.shape[0]),
        "stage_a": series["summary"],
        "mean_recall": series["mean_recall"],
    }
    (OUT / "figure_provenance.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
