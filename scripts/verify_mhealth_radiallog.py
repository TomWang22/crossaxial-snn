"""Create radial-log encoder inputs and a GIF from the saved walking example."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from crossaxial_snn import G_MAX, IMAGE_SIZE, encode_window, events_to_occupancy_frames
from crossaxial_snn.datasets.mhealth import SAMPLE_RATE_HZ, WINDOW_SAMPLES, mhealth_track_layout
from crossaxial_snn.datasets.mhealth_signal_processing import (
    RADIAL_A_MAX, RADIAL_ALPHA, RADIAL_EPSILON, radial_log_with_gravity,
)
from crossaxial_snn.viz_planes import build_three_plane_gif

INPUT_GAIN = 2


def main():
    output = mhealth_track_layout().verification_root
    source_path = output / "subject1_walking_filtered.npz"
    with np.load(source_path) as source:
        if int(source["sample_rate_hz"]) != SAMPLE_RATE_HZ:
            raise ValueError("Expected the 50 Hz MHEALTH example")
        raw = source["raw_g"]
        bandpass = source["bandpass_g"]
        lowpass = source["lowpass_g"]
        if raw.shape != (WINDOW_SAMPLES, 3) or bandpass.shape != raw.shape or lowpass.shape != raw.shape:
            raise ValueError("Expected three (500, 3) component arrays")
        subject = int(source["subject_id"])
        activity = int(source["activity_id"])
        start = int(source["start_index"])
        end = int(source["end_index"])
        if end - start != WINDOW_SAMPLES:
            raise ValueError("Example row bounds must span exactly 500 samples")

    coordinates = radial_log_with_gravity(bandpass, lowpass)
    events = encode_window(coordinates)
    occupancy = events_to_occupancy_frames(events, t_len=WINDOW_SAMPLES)
    # Store gain-scaled values compactly. Cast to float32 at the model boundary;
    # values are already 0/2, so gain must not be applied again after loading.
    xy, yz, xz = [plane * np.uint8(INPUT_GAIN) for plane in occupancy]
    input_path = output / "subject1_walking_radiallog_inputs.npz"
    gif_path = output / "subject1_walking_radiallog.gif"
    plot_path = output / "subject1_walking_radiallog.png"
    np.savez_compressed(
        input_path, xy=xy, yz=yz, xz=xz, encoder_coordinates=coordinates,
        raw_g=raw, bandpass_g=bandpass, lowpass_g=lowpass,
        sample_rate_hz=SAMPLE_RATE_HZ, gain=INPUT_GAIN,
        subject_id=subject, activity_id=activity, start_index=start, end_index=end,
    )

    # Render only the serialized model inputs. The GIF maps 0/2 to black/white.
    with np.load(input_path) as saved:
        gif_info = build_three_plane_gif(
            saved["xy"], saved["yz"], saved["xz"], gif_path,
            mode="exact", playback_fps=25, vmax=INPUT_GAIN,
        )
        figure, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True, layout="constrained")
        time_s = np.arange(WINDOW_SAMPLES) / SAMPLE_RATE_HZ
        for axis, key, title, ylabel in zip(
            axes, ("raw_g", "encoder_coordinates"),
            ("Raw acceleration", "Radial-log band-pass + low-pass (advisor convention)"),
            ("Acceleration (g)", "Encoder coordinate"),
        ):
            axis.plot(time_s, saved[key], linewidth=1)
            axis.set_title(title, loc="left", fontsize=11)
            axis.set_ylabel(ylabel)
            axis.grid(alpha=0.25)
        axes[0].legend(("X", "Y", "Z"), loc="upper right", ncol=3)
        axes[-1].set_xlabel("Time within window (s)")
        figure.suptitle(f"MHEALTH participant {subject} - activity {activity} - rows [{start}, {end})")
        figure.savefig(plot_path, dpi=150)
        plt.close(figure)

    counts = [int(np.count_nonzero(plane)) for plane in occupancy]
    duration_s = WINDOW_SAMPLES / SAMPLE_RATE_HZ
    report = {
        "source_components": str(source_path),
        "radial_log_source": "Abhishek email, 2 November 2026, partial radiallog_with_gravity function",
        "alpha": RADIAL_ALPHA, "a_max": RADIAL_A_MAX, "direction_epsilon": RADIAL_EPSILON,
        "sample_rate_hz": SAMPLE_RATE_HZ, "duration_s": duration_s,
        "subject_id": subject, "activity_id": activity, "start_index": start, "end_index": end,
        "image_size": IMAGE_SIZE, "fixed_coordinate_bounds": [-G_MAX, G_MAX],
        "coordinate_clip_fraction": float(np.mean(np.abs(coordinates) > G_MAX)),
        "gain": INPUT_GAIN, "stored_input_dtype": "uint8", "stored_values": [0, INPUT_GAIN],
        "model_conversion": "cast to float32, add batch dimension, do not multiply gain again",
        "plane_order": ["XY", "YZ", "XZ"], "plane_shape": list(xy.shape),
        "active_pixels_per_plane": counts,
        "active_pixels_per_second_per_plane": [count / duration_s for count in counts],
        "active_pixels_total": sum(counts), "active_pixels_per_second_total": sum(counts) / duration_s,
        "internal_lif_spikes": None,
        "gif": gif_info, "input_archive": str(input_path), "comparison_plot": str(plot_path),
    }
    report_path = output / "radiallog_verification.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Participant {subject}, activity {activity}, rows [{start}, {end})")
    print(f"Each plane: {xy.shape}; saved input values: 0 or {INPUT_GAIN}")
    print(f"Input activity: {sum(counts) / duration_s:.1f} active pixels/s across all three planes")
    print(f"Saved inputs: {input_path}")
    print(f"GIF: {gif_path}")
    print(f"Signal comparison: {plot_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
