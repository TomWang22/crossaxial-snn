"""Plot raw X/Y/Z acceleration from the same 10-second window as the walking GIF."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from crossaxial_snn.datasets.mhealth import (
    ACTIVITY_NAMES, SAMPLE_RATE_HZ, WINDOW_SAMPLES, mhealth_track_layout,
)


def main():
    output = mhealth_track_layout().verification_root
    source_path = output / "subject1_walking_radiallog_inputs.npz"
    with np.load(source_path) as source:
        raw_g = source["raw_g"]
        rate = int(source["sample_rate_hz"])
        subject = int(source["subject_id"])
        activity = int(source["activity_id"])
        start, end = int(source["start_index"]), int(source["end_index"])
    if rate != SAMPLE_RATE_HZ or raw_g.shape != (WINDOW_SAMPLES, 3) or end - start != WINDOW_SAMPLES:
        raise ValueError("Expected the saved 500-sample, 50 Hz walking window")
    if subject != 1 or activity != 4 or not np.isfinite(raw_g).all():
        raise ValueError("Expected finite XYZ for participant 1, walking")

    time_s = np.arange(WINDOW_SAMPLES) / rate
    duration_s = WINDOW_SAMPLES / rate
    figure, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for index, (axis, name, color) in enumerate(zip(axes, "XYZ", ("#2563eb", "#d97706", "#15803d"))):
        axis.plot(time_s, raw_g[:, index], color=color, linewidth=1.1)
        axis.set_ylabel(f"{name} acceleration (g)")
        axis.set_title(f"{name} axis", loc="left", fontsize=11, color=color)
        axis.grid(alpha=0.25)
        axis.set_xlim(0, duration_s)
        axis.set_xticks(np.arange(0, duration_s + 1))
    axes[-1].set_xlabel("Time within window (s)")
    figure.suptitle(
        f"MHEALTH: right-forearm acceleration | {ACTIVITY_NAMES[activity]} | Participant {subject}\n"
        f"Same window as the XY/YZ/XZ GIF: 500 samples at 50 Hz, [0, 10) s",
        fontsize=13, y=0.98,
    )
    figure.text(
        0.5, 0.015,
        f"Raw acceleration in g, gravity retained | Original recording rows [{start}, {end}) | Last sample at {time_s[-1]:.2f} s",
        ha="center", fontsize=9, color="#475569",
    )
    figure.tight_layout(rect=(0, 0.045, 1, 0.91))
    plot_path = output / "subject1_walking_xyz_10s.png"
    figure.savefig(plot_path, dpi=180)
    plt.close(figure)
    print(f"Participant {subject}, walking, rows [{start}, {end})")
    print(f"XYZ: {raw_g.shape}; {rate} Hz; {duration_s:g}-second half-open window")
    print("Raw acceleration in g, gravity retained. Same samples as the synchronized GIF.")
    print(f"Chart: {plot_path}")


if __name__ == "__main__":
    main()
