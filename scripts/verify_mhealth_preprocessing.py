"""Verify the advisor filters on all MHEALTH subjects and plot one walking window."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from crossaxial_snn.datasets.mhealth import (
    SAMPLE_RATE_HZ,
    load_mhealth,
    mhealth_track_layout,
)
from crossaxial_snn.datasets.mhealth_signal_processing import FILTER_ORDER, HIGH_HZ, LOW_HZ


def main():
    subjects = tuple(range(1, 11))
    raw = load_mhealth(subject_ids=subjects)
    filtered = load_mhealth(subject_ids=subjects, filter_signals=True)
    raw_keys = [(w.subject_id, w.start_index, w.end_index, w.activity_id) for w in raw.windows]
    filtered_keys = [(w.subject_id, w.start_index, w.end_index, w.activity_id) for w in filtered.windows]
    assert raw_keys == filtered_keys, "Filtering changed the accepted windows or labels"
    for original, processed in zip(raw.windows, filtered.windows):
        np.testing.assert_array_equal(original.acceleration_g, processed.acceleration_g)
        for component in (processed.bandpass_g, processed.lowpass_g):
            assert component is not None and component.shape == (500, 3)
            assert np.isfinite(component).all()

    window = next(
        w for w in filtered.windows
        if w.subject_id == 1 and w.activity_id == 4 and w.label_fraction == 1.0
    )
    output = mhealth_track_layout().verification_root
    samples_path = output / "subject1_walking_filtered.npz"
    plot_path = output / "subject1_walking_filtered.png"
    report_path = output / "filter_verification.json"
    np.savez_compressed(
        samples_path,
        raw_g=window.acceleration_g,
        bandpass_g=window.bandpass_g,
        lowpass_g=window.lowpass_g,
        subject_id=window.subject_id,
        activity_id=window.activity_id,
        start_index=window.start_index,
        end_index=window.end_index,
        sample_rate_hz=SAMPLE_RATE_HZ,
    )

    # Plot the serialized arrays used for verification.
    with np.load(samples_path) as samples:
        time_s = np.arange(500) / SAMPLE_RATE_HZ
        figure, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, layout="constrained")
        for axis, key, title in zip(
            axes,
            ("raw_g", "lowpass_g", "bandpass_g"),
            ("Raw acceleration", "Low-pass 0.5 Hz (slow component)", "Band-pass 0.5-12 Hz (dynamic component)"),
        ):
            axis.plot(time_s, samples[key], linewidth=1)
            axis.set_title(title, loc="left", fontsize=11)
            axis.set_ylabel("Acceleration (g)")
            axis.grid(alpha=0.25)
        axes[0].legend(("X", "Y", "Z"), loc="upper right", ncol=3)
        axes[-1].set_xlabel("Time within window (s)")
        figure.suptitle(f"MHEALTH participant 1 - walking - rows [{window.start_index}, {window.end_index})")
        figure.savefig(plot_path, dpi=150)
        plt.close(figure)

    report = {
        "participants": list(subjects),
        "windows_verified": len(filtered.windows),
        "raw_and_filtered_window_keys_equal": True,
        "raw_acceleration_preserved": True,
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "lowpass_cutoff_hz": LOW_HZ,
        "bandpass_cutoffs_hz": [LOW_HZ, HIGH_HZ],
        "butter_order_argument": FILTER_ORDER,
        "implementation": "scipy.signal.butter b/a coefficients, then filtfilt(axis=0) with default padding",
        "filter_scope": "entire participant recording before edge trimming and windowing",
        "radial_log_applied": False,
        "example_label_fraction": window.label_fraction,
        "example_arrays": str(samples_path),
        "example_plot": str(plot_path),
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified {len(filtered.windows)} windows across {len(filtered.reports)} participants.")
    print("Raw and filtered window indices and labels match. All filtered samples are finite.")
    print(f"Example arrays: {samples_path}")
    print(f"Plot: {plot_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
