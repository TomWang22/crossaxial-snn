#!/usr/bin/env python3
"""Render exact/accumulated three-plane encoder visuals for one window.

Does not train. Uses PAMAP2 Protocol chest ±16 g after m/s²→g by default.
Outputs land under outputs/pamap2/verification/<window_id>/ via path helpers.
"""

from __future__ import annotations

import argparse
import json

from crossaxial_snn.datasets.pamap2 import (
    NOMINAL_SAMPLE_RATE_HZ,
    load_pamap2_protocol,
)
from crossaxial_snn.encoder import G_MAX
from crossaxial_snn.paths import (
    DatasetTrack,
    assert_tracks_isolated,
    ensure_track_subdir,
    track_raw_data_root,
)
from crossaxial_snn.viz_encoder_planes import LINE_THICKNESS, render_window_visualizations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", type=int, default=101)
    parser.add_argument("--activity", type=int, default=4, help="Prefer this activityID")
    parser.add_argument("--playback-fps", type=float, default=12.0)
    parser.add_argument(
        "--skip-gifs",
        action="store_true",
        help="Write static figures + metadata only (faster smoke).",
    )
    parser.add_argument(
        "--max-gif-timesteps",
        type=int,
        default=0,
        help="If >0, write GIFs for only the first N timesteps "
        "(full-window static PNGs/timeseries still use all samples).",
    )
    args = parser.parse_args()

    dataset = load_pamap2_protocol(
        track_raw_data_root(DatasetTrack.PAMAP2) / "PAMAP2_Dataset",
        window_s=10.0,
        hop_s=5.0,
        subject_ids=(args.subject,),
    )
    if not dataset.windows:
        raise SystemExit("No windows; check PAMAP2 extract.")
    window = next(
        (w for w in dataset.windows if w.activity_id == args.activity),
        dataset.windows[0],
    )
    tag = (
        f"subject{window.subject_id}_act{window.activity_id}_"
        f"t{window.slice.start_time_s:.2f}_planes"
    )
    out_dir = assert_tracks_isolated(
        ensure_track_subdir(DatasetTrack.PAMAP2, "verification") / tag,
        DatasetTrack.PAMAP2,
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    accel = window.acceleration_g
    meta = {
        "subject_id": window.subject_id,
        "activity_id": window.activity_id,
        "activity_name": window.activity_name,
        "class_index": window.class_index,
        "sensor_source": {
            "location": window.sensor.location,
            "stream": window.sensor.stream,
            "raw_file_units": window.raw_accel_units,
            "standard_gravity_ms2": window.standard_gravity_ms2,
        },
        "units": "g",
        "sample_rate_hz": NOMINAL_SAMPLE_RATE_HZ,
        "start_time_s": window.slice.start_time_s,
        "end_time_s": window.slice.end_time_s,
        "window_s": dataset.window_s,
        "hop_s": dataset.hop_s,
        "g_max": G_MAX,
        "line_thickness": LINE_THICKNESS,
    }

    payload = render_window_visualizations(
        accel,
        out_dir,
        metadata=meta,
        playback_fps=args.playback_fps,
        write_gifs=not args.skip_gifs,
        gif_max_timesteps=args.max_gif_timesteps or None,
    )
    print(
        json.dumps(
            {
                "out_dir": str(out_dir),
                "activity": window.activity_name,
                "n_timesteps": int(accel.shape[0]),
                "wrote_gifs": not args.skip_gifs,
                "artifacts": sorted(p.name for p in out_dir.iterdir()),
            },
            indent=2,
        )
    )
    _ = payload


if __name__ == "__main__":
    main()
