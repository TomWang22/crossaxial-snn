#!/usr/bin/env python3
"""First PAMAP2 verification: exact tensors, three-panel GIFs, LIF spike metrics.

Local CPU only. Does not launch training. Chest IMU ±16 g Protocol windows,
raw m/s² → g via 9.80665, G_MAX=2.5, shared Conv2d, gain=1.
"""

from __future__ import annotations

import json

import numpy as np
import torch

from crossaxial_snn.datasets.pamap2 import (
    ENCODER_ACCEL_UNITS,
    NOMINAL_SAMPLE_RATE_HZ,
    RAW_ACCEL_UNITS,
    STANDARD_GRAVITY_MS2,
    load_pamap2_protocol,
)
from crossaxial_snn.encoder import G_MAX, encode_window
from crossaxial_snn.events_to_frames import events_to_occupancy_frames
from crossaxial_snn.paths import (
    DatasetTrack,
    assert_tracks_isolated,
    ensure_track_subdir,
    track_raw_data_root,
)
from crossaxial_snn.spike_metrics import (
    InputEventMetrics,
    moving_spike_rate,
    occupied_cell_count,
)
from crossaxial_snn.three_branch import CrossAxialThreeBranch, ThreeBranchConfig
from crossaxial_snn.viz_planes import build_three_plane_gif
from crossaxial_snn.windowing import clip_fraction

DATA = track_raw_data_root(DatasetTrack.PAMAP2) / "PAMAP2_Dataset"
OUT = ensure_track_subdir(DatasetTrack.PAMAP2, "verification")
GAIN = 1.0
PLAYBACK_FPS = 12.0
GIF_PANEL_SCALE = 0.5


def _bytes_mib(n: int) -> float:
    return n / (1024.0 * 1024.0)


def main() -> None:
    print("loading Protocol subject 101 (local)…", flush=True)
    dataset = load_pamap2_protocol(
        DATA, window_s=10.0, hop_s=5.0, subject_ids=(101,)
    )
    if not dataset.windows:
        raise SystemExit("No PAMAP2 windows accepted; check data extraction.")
    window = next((w for w in dataset.windows if w.activity_id == 4), dataset.windows[0])
    print(
        f"windows={len(dataset.windows)} "
        f"activity={window.activity_name} n={window.acceleration_g.shape[0]} "
        f"units={window.sensor.units} (from {window.raw_accel_units})",
        flush=True,
    )
    tag = (
        f"subject{window.subject_id}_act{window.activity_id}_"
        f"t{window.slice.start_time_s:.2f}"
    )
    out_dir = assert_tracks_isolated(OUT / tag, DatasetTrack.PAMAP2)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("encoding + occupancy…", flush=True)
    events = encode_window(window.acceleration_g)
    xy_u8, yz_u8, xz_u8 = events_to_occupancy_frames(
        events, window.acceleration_g.shape[0]
    )
    # Compact on-disk occupancy (0/1 uint8). Scientific semantics unchanged.
    xy_u8 = (np.asarray(xy_u8) > 0).astype(np.uint8)
    yz_u8 = (np.asarray(yz_u8) > 0).astype(np.uint8)
    xz_u8 = (np.asarray(xz_u8) > 0).astype(np.uint8)
    t_len = int(xy_u8.shape[0])
    occ_bytes = xy_u8.nbytes + yz_u8.nbytes + xz_u8.nbytes
    float_equiv = 3 * t_len * 1 * 224 * 224 * 4
    print(
        f"occupancy uint8={_bytes_mib(occ_bytes):.1f} MiB "
        f"(float32 triple would be ~{_bytes_mib(float_equiv):.1f} MiB)",
        flush=True,
    )

    np.savez_compressed(
        out_dir / "exact_inputs.npz",
        xy=xy_u8,
        yz=yz_u8,
        xz=xz_u8,
        timestamps_s=window.timestamps_s.astype(np.float64),
        acceleration_g=window.acceleration_g.astype(np.float32),
        dtype_note=np.array("occupancy_uint8_0_or_1; multiply by gain for model"),
    )

    raw_clip = clip_fraction(window.acceleration_g, G_MAX)
    meta = {
        "subject_id": window.subject_id,
        "activity_id": window.activity_id,
        "activity_name": window.activity_name,
        "class_index": window.class_index,
        "sensor": {
            "location": window.sensor.location,
            "stream": window.sensor.stream,
            "encoder_units": ENCODER_ACCEL_UNITS,
            "raw_file_units": RAW_ACCEL_UNITS,
            "standard_gravity_ms2": STANDARD_GRAVITY_MS2,
            "conversion": "a_g = a_ms2 / 9.80665 before encode_window",
            "hardware_range_g": 16,
        },
        "plane_order": ["XY", "YZ", "XZ"],
        "gain": GAIN,
        "g_max": G_MAX,
        "image_size": 224,
        "n_samples": int(window.acceleration_g.shape[0]),
        "n_model_timesteps": t_len,
        "duration_s": float(window.slice.duration_s),
        "start_time_s": float(window.slice.start_time_s),
        "end_time_s": float(window.slice.end_time_s),
        "nominal_sample_rate_hz": NOMINAL_SAMPLE_RATE_HZ,
        "raw_clip_fraction_abs_gt_gmax_after_g_conversion": raw_clip,
        "window_s": dataset.window_s,
        "hop_s": dataset.hop_s,
        "label_to_index": {str(k): v for k, v in dataset.label_to_index.items()},
        "playback_fps_gif": PLAYBACK_FPS,
        "gif_panel_scale": GIF_PANEL_SCALE,
        "gif_crop_to_content": True,
        "occupancy_on_disk": "uint8 0/1 compressed npz",
        "membrane_state": "LIF membranes reset at the start of each window forward",
        "execution": "local_cpu_only",
        "note": "Encoder G_MAX=2.5 is fixed; PAMAP2 raw accel is m/s^2 per readme.pdf. "
        "Exact-input GIF is frame-by-frame SNN input; accumulated GIF is separate.",
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")

    # GIF from compact occupancy. With gain=1, pass uint8 directly (no float32 triple).
    print("building GIFs (exact vs accumulated separate)…", flush=True)
    if GAIN == 1.0:
        gif_xy, gif_yz, gif_xz = xy_u8, yz_u8, xz_u8
        vmax = 1.0
    else:
        gif_xy = xy_u8.astype(np.float32) * GAIN
        gif_yz = yz_u8.astype(np.float32) * GAIN
        gif_xz = xz_u8.astype(np.float32) * GAIN
        vmax = float(GAIN)
    exact_gif = build_three_plane_gif(
        gif_xy,
        gif_yz,
        gif_xz,
        out_dir / "planes_exact.gif",
        mode="exact",
        playback_fps=PLAYBACK_FPS,
        vmax=vmax,
        panel_scale=GIF_PANEL_SCALE,
        crop_to_content=True,
    )
    accum_gif = build_three_plane_gif(
        gif_xy,
        gif_yz,
        gif_xz,
        out_dir / "planes_accumulated.gif",
        mode="accumulated",
        playback_fps=PLAYBACK_FPS,
        vmax=vmax,
        panel_scale=GIF_PANEL_SCALE,
        crop_to_content=True,
    )
    del gif_xy, gif_yz, gif_xz
    print(
        f"GIF exact frames={exact_gif['n_frames']} panel={exact_gif['panel_size']} "
        f"playback_fps={PLAYBACK_FPS} (≠ sensor {NOMINAL_SAMPLE_RATE_HZ} Hz)",
        flush=True,
    )

    model = CrossAxialThreeBranch(
        ThreeBranchConfig(n_classes=12, learn_beta=False, bias=False, share_conv=True)
    )
    model.eval()
    print(
        f"streaming LIF spike counts over T={t_len} (shared conv; membrane reset)…",
        flush=True,
    )
    # Materialize float32 inputs only for the forward (gain applied).
    with torch.no_grad():
        counts, fired = model.forward_spike_timeseries(
            torch.from_numpy(xy_u8.astype(np.float32) * GAIN).unsqueeze(0),
            torch.from_numpy(yz_u8.astype(np.float32) * GAIN).unsqueeze(0),
            torch.from_numpy(xz_u8.astype(np.float32) * GAIN).unsqueeze(0),
        )
    counts_np = counts[0].cpu().numpy()
    fired_np = fired[0].cpu().numpy()
    duration_s = float(counts_np.shape[1]) / float(NOMINAL_SAMPLE_RATE_HZ)
    plane_payload: dict[str, object] = {}
    for i, name in enumerate(("XY", "YZ", "XZ")):
        per_t = counts_np[i]
        total = float(per_t.sum())
        n_neurons = int(np.prod(fired_np[i].shape))
        frac = float(fired_np[i].mean()) if n_neurons else 0.0
        plane_payload[name] = {
            "total_spikes": total,
            "spikes_per_timestep": per_t.astype(float).tolist(),
            "spikes_per_second_per_timestep": (per_t * NOMINAL_SAMPLE_RATE_HZ)
            .astype(float)
            .tolist(),
            "mean_spikes_per_second": total / duration_s if duration_s else 0.0,
            "mean_spikes_per_neuron_hz": (
                total / (n_neurons * duration_s) if n_neurons and duration_s else 0.0
            ),
            "fraction_neurons_fired": frac,
            "n_neurons": n_neurons,
            "n_timesteps": int(per_t.size),
            "duration_s": duration_s,
            "sample_rate_hz": NOMINAL_SAMPLE_RATE_HZ,
            "membrane": "reset_at_window_start",
        }
    per_t_all = counts_np.sum(axis=0)
    total_all = float(per_t_all.sum())
    n_neurons_all = int(np.prod(fired_np.shape))
    plane_payload["all"] = {
        "total_spikes": total_all,
        "spikes_per_timestep": per_t_all.astype(float).tolist(),
        "spikes_per_second_per_timestep": (per_t_all * NOMINAL_SAMPLE_RATE_HZ)
        .astype(float)
        .tolist(),
        "mean_spikes_per_second": total_all / duration_s if duration_s else 0.0,
        "mean_spikes_per_neuron_hz": (
            total_all / (n_neurons_all * duration_s) if n_neurons_all and duration_s else 0.0
        ),
        "fraction_neurons_fired": float(fired_np.mean()) if n_neurons_all else 0.0,
        "n_neurons": n_neurons_all,
        "n_timesteps": int(per_t_all.size),
        "duration_s": duration_s,
        "sample_rate_hz": NOMINAL_SAMPLE_RATE_HZ,
        "membrane": "reset_at_window_start",
        "ten_second_window_firing_rate_hz_per_neuron": (
            total_all / (n_neurons_all * duration_s) if n_neurons_all and duration_s else 0.0
        ),
    }
    moving = moving_spike_rate(
        per_t_all,
        sample_rate_hz=NOMINAL_SAMPLE_RATE_HZ,
        window_s=10.0,
        hop_s=1.0,
    )
    input_metrics = InputEventMetrics(
        raw_event_count=int(events.shape[0]),
        occupied_cell_count=(
            occupied_cell_count(xy_u8)
            + occupied_cell_count(yz_u8)
            + occupied_cell_count(xz_u8)
        ),
    )
    metrics_payload = {
        **plane_payload,
        "input": input_metrics.to_dict(),
        "moving_spike_rate_10s_hop_1s": [m.__dict__ for m in moving],
        "moving_rate_note": (
            "Derived from this single reset-state window's spike-count series; "
            "not a continuous-membrane multi-window recording."
        ),
        "logits_are_not_spikes": True,
        "gif": {"exact": exact_gif, "accumulated": accum_gif},
        "streaming_forward": True,
        "memory_estimate": {
            "occupancy_uint8_mib": _bytes_mib(occ_bytes),
            "occupancy_float32_triple_mib_if_materialized": _bytes_mib(float_equiv),
            "full_spike_stack_float32_mib_avoided": _bytes_mib(
                3 * t_len * 8 * 56 * 56 * 4
            ),
        },
    }
    (out_dir / "spike_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, sort_keys=True) + "\n"
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rate = per_t_all * NOMINAL_SAMPLE_RATE_HZ
    time_s = np.arange(rate.size, dtype=np.float64) / NOMINAL_SAMPLE_RATE_HZ
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(time_s, rate, color="0.1", lw=1.0)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("LIF spikes / s")
    ax.set_title(
        f"Internal spike rate (reset-state) · {window.activity_name} · "
        f"subject {window.subject_id}"
    )
    fig.tight_layout()
    fig.savefig(out_dir / "spike_rate.png", dpi=120)
    plt.close(fig)

    summary = {
        "out_dir": str(out_dir),
        "activity": window.activity_name,
        "n_timesteps": t_len,
        "total_lif_spikes": total_all,
        "mean_hz_per_neuron": plane_payload["all"]["mean_spikes_per_neuron_hz"],
        "raw_events": input_metrics.raw_event_count,
        "occupied_cells": input_metrics.occupied_cell_count,
        "raw_clip_fraction_after_g_conversion": raw_clip,
        "n_protocol_windows": len(dataset.windows),
        "aggregate_dataset_clip_fraction": dataset.aggregate_raw_clip_fraction,
        "raw_units": RAW_ACCEL_UNITS,
        "encoder_units": ENCODER_ACCEL_UNITS,
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
