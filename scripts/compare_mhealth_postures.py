"""Plot the raw standing and sitting windows for MHEALTH development subject 9."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from crossaxial_snn.datasets.mhealth import (
    ACTIVITY_NAMES,
    SAMPLE_RATE_HZ,
    WINDOW_SAMPLES,
    load_mhealth,
    mhealth_track_layout,
)


def main():
    dataset = load_mhealth(subject_ids=(9,))
    time_s = np.arange(WINDOW_SAMPLES) / SAMPLE_RATE_HZ
    figure, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 7), layout="constrained")
    for activity_id, color in ((1, "#0072B2"), (2, "#D55E00")):
        windows = [window for window in dataset.windows if window.activity_id == activity_id]
        name = ACTIVITY_NAMES[activity_id]
        if not windows:
            raise ValueError(f"Participant 9 has no eligible {name.lower()} windows")
        signals = np.stack([window.acceleration_g for window in windows])
        median = np.median(signals, axis=0)
        for index, axis in enumerate(axes):
            axis.plot(time_s, signals[:, :, index].T, color=color, linewidth=0.7, alpha=0.22)
            axis.plot(time_s, median[:, index], color=color, linewidth=1.8,
                      label=f"{name} ({len(windows)} windows)")
        print(f"{name}: {len(windows)} windows")

    for axis, label in zip(axes, "XYZ"):
        axis.set_ylabel(f"{label} acceleration (g)")
        axis.grid(alpha=0.23)
    axes[0].legend(loc="center right")
    axes[-1].set(xlabel="Time within each window (s)", xlim=(0, WINDOW_SAMPLES / SAMPLE_RATE_HZ))
    figure.suptitle("MHEALTH participant 9 — raw right forearm acceleration\n"
                    "Thin lines show individual windows. Bold lines show medians.")
    path = mhealth_track_layout().verification_root / "subject9_sitting_vs_standing.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    print(f"Plot: {path}")


if __name__ == "__main__":
    main()
