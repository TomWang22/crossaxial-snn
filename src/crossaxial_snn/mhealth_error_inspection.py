"""Reconstruct saved final10 errors at their original 50 Hz, without scoring.

Predictions come exclusively from the completed frozen report. New artifacts
are written to a unique verification directory; legacy files are read-only.
"""

from __future__ import annotations

import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from crossaxial_snn import G_MAX, IMAGE_SIZE, encode_window, events_to_occupancy_frames
from crossaxial_snn.datasets.mhealth import (
    ACTIVITY_NAMES, SAMPLE_RATE_HZ, WINDOW_SAMPLES, load_mhealth, resolve_mhealth_root,
)
from crossaxial_snn.datasets.mhealth_signal_processing import radial_log_with_gravity
from crossaxial_snn.paths import (
    DatasetTrack, assert_under_track, ensure_track_subdir, repo_root, track_output_root,
)
from crossaxial_snn.viz_planes import build_three_plane_gif

GAIN = 2
PLANE_NAMES = ("XY", "YZ", "XZ")
COMPONENTS = ("raw_g", "bandpass_g", "lowpass_g", "encoder_coordinates")


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_report(report: dict) -> None:
    """Require aligned saved identities, rather than generating new labels."""
    if (report["status"] != "complete" or not report["final_test_scored"]
            or not report["weights_unchanged"]):
        raise ValueError("A completed unchanged-weight final report is required")
    selection = report["selection"]
    if (selection["input_mode"] != "radial_log_mean_xyz"
            or selection["settings"]["input_gain"] != GAIN
            or selection["settings"]["subjects"]["final_test"] != [10]):
        raise ValueError("Expected the original gain-2 radial-log + mean XYZ final10 run")
    predictions = report["predictions"]
    keys = report["data_identity"]["window_keys"]
    if (not predictions or len(predictions) != len(keys)
            or len({tuple(key) for key in keys}) != len(keys)):
        raise ValueError("Incomplete or duplicated saved window identities")
    for index, (prediction, key) in enumerate(zip(predictions, keys)):
        if (prediction["window_index"] != index or prediction["window_key"] != key
                or key[0] != 10 or key[2] - key[1] != WINDOW_SAMPLES
                or key[3] != prediction["true_activity_id"]
                or key[3] not in ACTIVITY_NAMES
                or prediction["predicted_activity_id"] not in ACTIVITY_NAMES):
            raise ValueError("Saved prediction does not match its original window key")


def select_cases(report: dict, windows) -> list[tuple[str, object, dict]]:
    """All cycling errors, plus deterministic correct cycling/crouching controls.

    First three cases are a pure error (when available), a correct cycling
    window, and the first pure correct crouching. Remaining errors follow in
    source order. Controls never replace or hide other errors.
    """
    validate_report(report)
    keys = [[w.subject_id, w.start_index, w.end_index, w.activity_id] for w in windows]
    if keys != report["data_identity"]["window_keys"]:
        raise ValueError("Reconstructed loader windows differ from the frozen report")
    paired = list(zip(windows, report["predictions"]))
    errors = [(w, p) for w, p in paired
              if p["true_activity_id"] == 9 and p["predicted_activity_id"] == 8]
    cycling = [(w, p) for w, p in paired
               if p["true_activity_id"] == p["predicted_activity_id"] == 9]
    crouching = [(w, p) for w, p in paired
                 if p["true_activity_id"] == p["predicted_activity_id"] == 8
                 and w.label_fraction == 1.0]
    if not errors or not cycling or not crouching:
        raise ValueError("Missing cycling errors or required correct control windows")
    representative = next((item for item in errors if item[0].label_fraction == 1.0), errors[0])
    correct_cycle = next((item for item in cycling if item[0].label_fraction == 1.0), cycling[0])
    cases = [("cycling_error", *representative),
             ("cycling_correct", *correct_cycle), ("crouching_correct", *crouching[0])]
    cases.extend(("cycling_error", w, p) for w, p in errors if w is not representative[0])
    return cases


def signal_arrays(window) -> dict[str, np.ndarray]:
    if window.bandpass_g is None or window.lowpass_g is None:
        raise ValueError("Full-recording filtered components are required")
    arrays = dict(zip(COMPONENTS, (
        window.acceleration_g, window.bandpass_g, window.lowpass_g,
        radial_log_with_gravity(window.bandpass_g, window.lowpass_g),
    )))
    if any(array.shape != (WINDOW_SAMPLES, 3) or not np.isfinite(array).all()
           for array in arrays.values()):
        raise ValueError("Expected finite original (500, 3) signal arrays")
    return arrays


def reconstruct_inputs(arrays: dict, prediction: dict) -> tuple[np.ndarray, ...]:
    """Verify the actual saved input counts before attributing an error to a GIF."""
    coordinates = arrays["encoder_coordinates"]
    planes = events_to_occupancy_frames(encode_window(coordinates), t_len=len(coordinates))
    counts = [int(np.count_nonzero(plane)) for plane in planes]
    if counts != prediction["input_active_pixels"]:
        raise ValueError(f"Reconstructed input counts {counts} differ from saved prediction")
    return tuple(plane * np.uint8(GAIN) for plane in planes)


def verify_gif(path: Path, planes: tuple[np.ndarray, ...]) -> dict:
    """Check serialized GIF timing and actual pixels, including orientation."""
    n_frames = len(planes[0])
    sampled = sorted({0, min(1, n_frames - 1), n_frames // 2, n_frames - 1})
    duration_ms = 0
    with Image.open(path) as gif:
        if gif.n_frames != n_frames:
            raise ValueError("GIF frame count differs from the original sample count")
        for frame in range(n_frames):
            gif.seek(frame)
            frame_ms = gif.info.get("duration", 0)
            if frame_ms != 40:
                raise ValueError("Expected 40 ms GIF frames (50 Hz data at half speed)")
            duration_ms += frame_ms
            if frame in sampled:
                canvas = np.asarray(gif.convert("L"))
                for plane_index, plane in enumerate(planes):
                    left = plane_index * (IMAGE_SIZE + 4)
                    tile = canvas[18:18 + IMAGE_SIZE, left:left + IMAGE_SIZE]
                    np.testing.assert_array_equal(tile, (plane[frame, 0] > 0).astype(np.uint8) * 255)
    return {"verified_frame_indices": sampled, "actual_frame_count": n_frames,
            "actual_playback_duration_s": duration_ms / 1000,
            "sampled_pixels_match_serialized_inputs": True}


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _plot_signals(path: Path, signals: list[dict], titles: list[str], limits: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(4, len(signals), figsize=(6 * len(signals), 10),
                                squeeze=False, sharex=True)
    time = np.arange(WINDOW_SAMPLES) / SAMPLE_RATE_HZ
    labels = ("Unfiltered acceleration (g)", "Band-pass 0.5-12 Hz (g)",
              "Low-pass 0.5 Hz (g)", "Radial-log + low-pass coordinates")
    for column, (arrays, title) in enumerate(zip(signals, titles)):
        for row, (name, label) in enumerate(zip(COMPONENTS, labels)):
            axis = axes[row, column]
            for coordinate, color, xyz in zip(range(3), ("#2563eb", "#d97706", "#15803d"), "XYZ"):
                axis.plot(time, arrays[name][:, coordinate], color=color, lw=0.9, label=xyz)
            axis.set(xlim=(0, 10), ylim=limits[name], ylabel=label)
            axis.grid(alpha=0.2)
            if row == 0:
                axis.set_title(title, fontsize=10)
                axis.legend(ncol=3, fontsize=8)
            if row == 3:
                axis.set_xlabel("Time within the same window (s)")
    figure.suptitle("Original final10 model inputs | 50 Hz, 10 s | common scales across all selected cases", fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    figure.savefig(path, dpi=140)
    plt.close(figure)


def inspect_final_errors() -> Path:
    report_path = track_output_root(DatasetTrack.MHEALTH) / "experiments/final_test_v1/report.json"
    report_digest = file_sha256(report_path)
    report = json.loads(report_path.read_text())
    validate_report(report)
    selection = report["selection"]
    checkpoint_path = assert_under_track(selection["checkpoint_path"], DatasetTrack.MHEALTH)
    if file_sha256(checkpoint_path) != selection["checkpoint_sha256"]:
        raise ValueError("The selected legacy checkpoint no longer matches the report")
    protected = {report_path: report_digest, checkpoint_path: selection["checkpoint_sha256"]}
    # These exact helpers define the original inputs. No historical hash bypass.
    for name in ("datasets/mhealth.py", "datasets/mhealth_signal_processing.py",
                 "encoder.py", "events_to_frames.py", "mhealth_pilot.py"):
        relative = f"src/crossaxial_snn/{name}"
        expected = selection["training_fingerprint"]["code_sha256"][relative]
        path = repo_root() / relative
        if file_sha256(path) != expected:
            raise ValueError(f"Original preprocessing code changed: {relative}")
        protected[path] = expected
    files = list(resolve_mhealth_root().rglob("mHealth_subject10.log"))
    if len(files) != 1:
        raise ValueError("Expected exactly one subject 10 recording")
    source = files[0]
    source_digest = report["data_identity"]["source_sha256"]["10"]
    if file_sha256(source) != source_digest:
        raise ValueError("Subject 10 recording differs from the frozen evaluation")
    protected[source] = source_digest
    print("Reconstructing original 50 Hz subject 10 windows; saved predictions only...", flush=True)
    dataset = load_mhealth(subject_ids=(10,), filter_signals=True)
    cases = select_cases(report, dataset.windows)
    signals = [signal_arrays(window) for _, window, _ in cases]
    limits = {}
    for name in COMPONENTS:
        low = min(float(arrays[name].min()) for arrays in signals)
        high = max(float(arrays[name].max()) for arrays in signals)
        pad = max(0.05, (high - low) * 0.05)
        limits[name] = [low - pad, high + pad]
    parent = ensure_track_subdir(DatasetTrack.MHEALTH, "verification")
    output = Path(tempfile.mkdtemp(prefix="final10_errors_v1_", dir=parent))
    print(f"Output directory: {output}", flush=True)
    manifest = {
        "status": "running", "purpose": "Post-hoc inspection of saved final10 errors; no new model scoring",
        "source_report": str(report_path), "source_report_sha256": report_digest,
        "checkpoint_sha256": selection["checkpoint_sha256"], "source_sha256": source_digest,
        "sample_rate_hz": SAMPLE_RATE_HZ, "window_samples": WINDOW_SAMPLES, "duration_s": 10,
        "gain": GAIN, "input_marker_pixels": 1, "plane_order": list(PLANE_NAMES),
        "coordinate_bounds": [-G_MAX, G_MAX], "playback_fps": 25,
        "playback_speed_relative_to_data": 0.5, "gif_mode": "exact, no temporal accumulation",
        "common_signal_plot_limits": limits,
        "selection_rule": "All cycling->crouching errors; first pure error for initial comparison, first pure correct cycling and first pure correct crouching as controls",
        "versions": {name: version(name) for name in ("numpy", "scipy", "matplotlib", "Pillow")},
        "diagnostic_code_sha256": file_sha256(Path(__file__)), "cases": [],
    }
    manifest_path = output / "manifest.json"
    _write_json(manifest_path, manifest)
    titles = []
    try:
        for index, ((role, window, prediction), arrays) in enumerate(zip(cases, signals), start=1):
            key = prediction["window_key"]
            title = (f"True: {ACTIVITY_NAMES[window.activity_id]} -> Pred: {ACTIVITY_NAMES[prediction['predicted_activity_id']]}\n"
                     f"S10 rows [{window.start_index}, {window.end_index}), label fraction {window.label_fraction:.3f}")
            titles.append(title)
            print(f"[{index}/{len(cases)}] {role}: rows [{window.start_index}, {window.end_index})", flush=True)
            folder = output / f"{index:02d}_{role}_{window.start_index}_{window.end_index}"
            folder.mkdir()
            planes = reconstruct_inputs(arrays, prediction)
            archive = folder / "signals_and_inputs.npz"
            np.savez_compressed(archive, **arrays, **dict(zip(("xy", "yz", "xz"), planes)),
                                window_key=np.asarray(key), label_fraction=window.label_fraction,
                                sample_rate_hz=SAMPLE_RATE_HZ, gain=GAIN,
                                predicted_activity_id=prediction["predicted_activity_id"],
                                mean_raw_xyz_g=window.acceleration_g.mean(axis=0))
            # Render from the read-back archive, not a separate illustration.
            with np.load(archive, allow_pickle=False) as saved:
                restored = tuple(saved[name] for name in ("xy", "yz", "xz"))
                for original, readback in zip(planes, restored):
                    np.testing.assert_array_equal(original, readback)
                for name in COMPONENTS:
                    np.testing.assert_array_equal(arrays[name], saved[name])
                gif_path = folder / "occupancy.gif"
                gif_info = build_three_plane_gif(*restored, gif_path, mode="exact", playback_fps=25, vmax=GAIN)
                gif_verification = verify_gif(gif_path, restored)
            plot_path = folder / "signals.png"
            _plot_signals(plot_path, [arrays], [title], limits)
            manifest["cases"].append({
                "role": role, "window_key": key, "true_activity_id": window.activity_id,
                "predicted_activity_id": prediction["predicted_activity_id"],
                "label_fraction": window.label_fraction,
                "input_active_pixels": prediction["input_active_pixels"],
                "input_counts_match_saved_prediction": True,
                "saved_internal_lif_spikes": prediction["internal_lif_spikes"],
                "coordinate_clip_fraction": float(np.mean(np.abs(arrays["encoder_coordinates"]) > G_MAX)),
                "archive": str(archive), "signal_plot": str(plot_path),
                "gif": gif_info, "gif_verification": gif_verification,
                "artifact_sha256": {p.name: file_sha256(p) for p in (archive, gif_path, plot_path)},
            })
            _write_json(manifest_path, manifest)
            del planes, restored
        comparison = output / "comparison_three_cases.png"
        _plot_signals(comparison, signals[:3], titles[:3], limits)
        for path, expected in protected.items():
            if file_sha256(path) != expected:
                raise ValueError(f"Legacy input changed during inspection: {path}")
        manifest.update(status="complete", legacy_files_unchanged=True, comparison_plot=str(comparison))
        _write_json(manifest_path, manifest)
        (output / "README.txt").write_text(
            "Original final10 errors, 50 Hz. No model training or new prediction.\n"
            "Start with comparison_three_cases.png and occupancy.gif in folders 01, 02, 03.\n"
            "01: pure cycling error; 02: correct cycling; 03: pure correct crouching.\n"
            "Remaining folders contain the other cycling errors (including the mixed-label window).\n"
            "Each GIF: exact 500 frames, 40 ms/frame, 20 s playback for 10 s physical data.\n"
            "Plot scales are common to all cases. Inputs remain 1-pixel occupancy with gain 2.\n"
            "signals_and_inputs.npz includes raw/filtered/transformed signals and exact 0/2 model inputs.\n"
            "See manifest.json for source hashes, saved labels/predictions and pixel checks.\n"
        )
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status="failed", error=str(exc))
        _write_json(manifest_path, manifest)
        raise
    print(f"Complete: {len(cases)} cases, GIF pixels verified; legacy files unchanged.", flush=True)
    print(f"Comparison: {comparison}", flush=True)
    print(f"Manifest: {manifest_path}", flush=True)
    return manifest_path
