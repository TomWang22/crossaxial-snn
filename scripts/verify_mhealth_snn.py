"""Check saved MHEALTH inputs, classifier outputs and LIF counts with untrained weights."""

from dataclasses import asdict
from importlib.metadata import version
import json
from time import perf_counter

import numpy as np
import torch

from crossaxial_snn.datasets.mhealth import (
    ACTIVITY_NAMES, SAMPLE_RATE_HZ, WINDOW_SAMPLES, mhealth_track_layout,
)
from crossaxial_snn.spike_metrics import SpikeWindowMetrics
from crossaxial_snn.three_branch import CrossAxialThreeBranch, ThreeBranchConfig


def main():
    output_dir = mhealth_track_layout().verification_root
    input_path = output_dir / "subject1_walking_radiallog_inputs.npz"
    plane_names = ("XY", "YZ", "XZ")
    inputs = []
    input_per_timestep = []
    with np.load(input_path) as archive:
        if int(archive["sample_rate_hz"]) != SAMPLE_RATE_HZ or int(archive["gain"]) != 2:
            raise ValueError("Expected 50 Hz saved inputs with gain 2 already applied")
        for name in plane_names:
            plane = archive[name.lower()]
            if plane.shape != (WINDOW_SAMPLES, 1, 224, 224) or not np.isin(plane, [0, 2]).all():
                raise ValueError(f"Invalid shape or input values for {name}")
            input_per_timestep.append(np.count_nonzero(plane, axis=(1, 2, 3)))
            # The archive already contains gain-scaled 0/2 values.
            inputs.append(torch.from_numpy(plane).to(torch.float32).unsqueeze(0))
        subject_id = int(archive["subject_id"])
        activity_id = int(archive["activity_id"])
        start_index = int(archive["start_index"])
        end_index = int(archive["end_index"])

    torch.set_num_threads(2)
    torch.manual_seed(0)
    config = ThreeBranchConfig(n_classes=len(ACTIVITY_NAMES), share_conv=True)
    model = CrossAxialThreeBranch(config)
    model.eval()
    assert tuple(model.conv.weight.shape) == (8, 1, 5, 5)
    conv_parameters = [name for name, _ in model.named_parameters() if name.startswith("conv.") or ".conv." in name]
    assert conv_parameters == ["conv.weight"]

    start_time = perf_counter()
    with torch.inference_mode():
        result = model.forward_train(*inputs)
        # This second forward starts fresh membrane states. It streams spike
        # counts rather than storing every full-resolution membrane/spike map.
        counts, fired = model.forward_spike_timeseries(*inputs)
    elapsed = perf_counter() - start_time
    assert tuple(result.logits.shape) == (1, len(ACTIVITY_NAMES))
    assert tuple(result.features.shape) == (1, 1536)
    assert torch.isfinite(result.logits).all()
    torch.testing.assert_close(result.spike_counts, counts.sum(dim=2), rtol=0, atol=0)
    torch.testing.assert_close(
        result.active_counts, fired.sum(dim=(2, 3, 4)).float(), rtol=0, atol=0,
    )

    duration_s = WINDOW_SAMPLES / SAMPLE_RATE_HZ
    neurons_per_plane = int(np.prod(fired.shape[2:]))
    internal_per_timestep = counts[0].cpu().numpy()
    fired_counts = fired[0].sum(dim=(1, 2, 3)).cpu().numpy()
    input_counts = np.asarray(input_per_timestep)
    input_metrics = {}
    internal_metrics = {}
    for index, name in enumerate((*plane_names, "all")):
        if name == "all":
            input_steps = input_counts.sum(axis=0)
            spike_steps = internal_per_timestep.sum(axis=0)
            neurons = 3 * neurons_per_plane
            active_neurons = int(fired_counts.sum())
        else:
            input_steps = input_counts[index]
            spike_steps = internal_per_timestep[index]
            neurons = neurons_per_plane
            active_neurons = int(fired_counts[index])
        total_spikes = int(spike_steps.sum())
        input_metrics[name] = {
            "active_pixels_total": int(input_steps.sum()),
            "active_pixels_per_timestep": input_steps.tolist(),
            "active_pixels_per_second": float(input_steps.sum() / duration_s),
            "active_pixels_each_one_second_bin": input_steps.reshape(-1, SAMPLE_RATE_HZ).sum(axis=1).tolist(),
        }
        internal_metrics[name] = SpikeWindowMetrics(
            total_spikes=total_spikes,
            spikes_per_timestep=tuple(float(value) for value in spike_steps),
            spikes_per_second_per_timestep=tuple(float(value * SAMPLE_RATE_HZ) for value in spike_steps),
            mean_spikes_per_second=total_spikes / duration_s,
            mean_spikes_per_neuron_hz=total_spikes / (duration_s * neurons),
            fraction_neurons_fired=active_neurons / neurons,
            n_neurons=neurons, n_timesteps=WINDOW_SAMPLES,
            duration_s=duration_s, sample_rate_hz=SAMPLE_RATE_HZ,
        ).to_dict()
        internal_metrics[name]["spikes_each_one_second_bin"] = spike_steps.reshape(-1, SAMPLE_RATE_HZ).sum(axis=1).tolist()

    report = {
        "status": "untrained model verification; no recognition metric",
        "input_archive": str(input_path),
        "subject_id": subject_id, "activity_id": activity_id,
        "start_index": start_index, "end_index": end_index,
        "seed": 0, "device": "cpu", "cpu_threads": 2,
        "torch_version": torch.__version__, "snntorch_version": version("snntorch"),
        "model_config": asdict(config), "input_gain_already_applied": 2,
        "class_index_to_activity_id": {index: activity for index, activity in enumerate(ACTIVITY_NAMES)},
        "logits_shape": list(result.logits.shape), "logits": result.logits[0].tolist(),
        "features_shape": list(result.features.shape),
        "lif_neurons_per_plane": neurons_per_plane,
        "membrane_state": "reset independently per plane and per forward/window",
        "streamed_counts_match_classifier_forward": True,
        "two_forward_wall_time_s": elapsed,
        "input_activity": input_metrics,
        "internal_lif_activity": internal_metrics,
        "rate_convention": "window means use 10 s; timestep rate uses count * 50; one-second bins use 50 steps",
    }
    report_path = output_dir / "snn_verification.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print("Untrained SNN verification completed (seed 0, CPU).")
    print(f"Input per plane: {tuple(inputs[0].shape)}; shared Conv2d: {tuple(model.conv.weight.shape)}")
    print(f"Features: {tuple(result.features.shape)}; logits: {tuple(result.logits.shape)}")
    print("Plane  Input active pixels/s  Internal LIF spikes/s")
    for name in (*plane_names, "all"):
        print(f"{name:5}  {input_metrics[name]['active_pixels_per_second']:21.2f}  {internal_metrics[name]['mean_spikes_per_second']:21.2f}")
    print("Streamed spike counts match the classifier forward.")
    print(f"Two-forward time: {elapsed:.2f} s")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
