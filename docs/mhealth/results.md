# MHEALTH results

## Raw-loader inventory, 6 November 2026

Executed `python scripts/mhealth_status.py --inventory` on all ten local
recordings with the documented 500/250 window grid and 70% label policy.

| Participant | Accepted windows | Mixed-label accepted windows |
|---|---|---|
| 1 | 128 | 13 |
| 2 | 130 | 14 |
| 3 | 129 | 13 |
| 4 | 127 | 9 |
| 5 | 124 | 15 |
| 6 | 116 | 13 |
| 7 | 119 | 18 |
| 8 | 123 | 20 |
| 9 | 124 | 14 |
| 10 | 122 | 14 |
| Total | 1,242 | 143 |

All 11 retained activities are represented for every participant. Of the
accepted windows, 1,099 have one label throughout and 143 have a dominant
label covering at least 70%. No selected-XYZ non-finite window rejection
occurred. CSV and JSON outputs are local artifacts under
`outputs/mhealth/verification/raw_window_{counts.csv,manifest.json}`.

Earlier demo artifacts `subject1_window.npz` and `subject1_window.gif`
were produced by `scripts/inspect_mhealth_window.py`, which searches for
the first entirely single-activity window. Its selection rule differs
from the full loader. The old exploratory count of 1,209 windows used
all 12 activities, pure labels and a grid restarted at each activity
segment. It is not the inventory for this 11-class/70% protocol.

## Filter verification, 6 November 2026

Executed `python scripts/verify_mhealth_preprocessing.py`. All 1,242 raw
windows have matching participant IDs, row bounds, labels and unchanged
raw XYZ in filtered mode. The added low-pass and band-pass arrays each
have shape `(500, 3)` and contain only finite samples. This is offline
per-recording filtering before trimming/windowing.

The adapted filter outputs were also compared directly with the three
original filter functions from Abhishek's attachment on all 161,280 XYZ
samples of participant 1. Both low-pass and band-pass outputs matched
element-for-element. Synthetic tests check constant-gravity preservation,
3 Hz passband timing, 20 Hz attenuation, independent channel handling and
per-subject filtering before slicing.

Artifacts under `outputs/mhealth/verification/` are
`filter_verification.json`, `subject1_walking_filtered.npz` and
`subject1_walking_filtered.png`. The plotted example is one entirely
walking-labeled window from participant 1, with raw, low-pass and band-pass
components shown separately. No radial-log or input gain is applied here.

## Radial-log preparation, 6 November 2026

The coordinate transform matched the partial function from Abhishek's
email element-for-element on the saved `(500, 3)` walking example.
All 40 MHEALTH/filter/radial-log and track-isolation tests passed. The
radial-log tests include zero magnitude, the 1e-8 direction cutoff,
radius saturation, known directional vectors, exact forward/reverse
Bresenham rasters, no temporal accumulation and serialized gain 2.

Sergey executed `python scripts/verify_mhealth_radiallog.py`. The new
`subject1_walking_radiallog_inputs.npz`, GIF, comparison plot and JSON
report were generated for participant 1, activity 4, rows [28350, 28850).
Each plane is `(500, 1, 224, 224)`, with uint8 values 0/2 after gain.
Nonzero input counts are XY 2,494, YZ 2,223 and XZ 1,547, totaling 6,264
pixel activations in 10 s (626.4 active pixels/s). Coordinate clipping
fraction for this processed example is 0.0. The GIF has 500 frames at
40 ms/frame. Five sampled frames (0, 1, 100, 250, 499) matched serialized
input pixels exactly in all three panels. These are input activity counts;
internal LIF spikes were not measured by this command.

## SNN verification, 6 November 2026

Sergey executed `python scripts/verify_mhealth_snn.py` on the saved radial-log
input. The untrained model uses 11 classes, shared Conv2d weights,
independent reset LIF membranes and seed 0. It returned features `(1, 1536)`
and logits `(1, 11)`. Input activity was 626.4 active pixels/s. Internal
LIF totals were XY 74, YZ 131 and XZ 74 (279 spikes in 10 s, 27.9 spikes/s
combined). Streamed counts matched the classifier forward exactly.
The executed report is `outputs/mhealth/verification/snn_verification.json`.
All 21 existing shared-model, training-forward and spike-metric tests passed.

## CPU training pilot, 6 November 2026

Sergey executed `python scripts/pilot_mhealth_training.py` successfully.
The working split is fit participants 1..8, development 9, final test 10,
recorded in `configs/mhealth/development_v1.json` before fitting. Four
updates on distinct activities of fit participant 1 were completed in run
`outputs/mhealth/experiments/cpu_pilot_v6hxdvel/`. Only participant 1 was
loaded; development/final participants were not scored. The checkpoint
readback confirmed four completed steps, model/optimizer/RNG states and
complete status. Convolution weight change L1 was 0.480559, and readout
weight change L1 was 2.970363. These are optimizer-update diagnostics.

Mean encoding-plus-training time for steps 2..4 was 3.2847 s/window.
Process peak RSS was 1.1310 GiB. Applying this four-window estimate to
996 fit windows gives approximately 54.5 minutes per fit epoch, excluding
development scoring, setup and checkpoint overhead. The estimate is not
a measured full-epoch runtime. Participant 9 has 124 development windows,
and participant 10 has 122 final-test windows. No recognition metric was
measured by the pilot.
The integrated MHEALTH, shared-model and spike-metric test run passed all
74 tests. Pilot tests use tiny synthetic inputs and verify split isolation,
exact raster gain, model/Adam/RNG checkpoint restoration, unique run paths,
failure handling and time/memory checks after the final step.

## First development epoch

Run `epoch1_4e_q_on4` completed 996 optimizer updates on participants 1–8
and scored 124 windows from development participant 9. The final checkpoint
and report agree. Participant 10 is reserved for the final evaluation.

| Development metric | Value |
|---|---:|
| Macro-F1, fixed 11 classes | 0.5926 |
| Accuracy | 66.13% (82/124 windows) |
| Active input pixels per second, three planes combined | 449.82 |
| Internal LIF spikes per second, three planes combined | 23.79 |
| Recorded encoding and training step time, summed | 51.95 min |
| Peak process RSS | 1.126 GiB |

Arm elevation and cycling each achieved F1 of 1.00 on this participant.
Sitting had F1 of 0.00, with 9 of 12 sitting windows predicted as standing
and 3 as lying. Nine jogging windows were predicted as running, nine
stair-climbing windows as walking, and nine crouching windows as waist
bends. These counts describe the first epoch on participant 9.

The run's `report.json` contains per-class F1, supports, confusion counts,
window-level predictions, and activity rates. The rates divide totals by
the sum of processed window durations, including overlapping windows and
per-window LIF resets. The confusion matrix graphic is stored alongside
the report as `development_confusion_matrix.png`.

## One-epoch comparison and posture diagnostics

The three completed SNN runs use the same 996 fit windows from participants
1–8, the same saved training-window order, and the same 124 development
windows from participant 9. Seed, optimizer, model configuration and source
hashes match. Each run has one epoch. Participant 10 is reserved for final
evaluation. Metrics and checkpoints were read back and checked for agreement.

| Input and readout variant | Fixed 11-class macro-F1 | Correct windows | Accuracy | Input active pixels/s | Internal LIF spikes/s |
|---|---:|---:|---:|---:|---:|
| Raw XYZ | 0.5749 | 78/124 | 62.90% | 799.19 | 40.29 |
| Filtering + radial-log | 0.5926 | 82/124 | 66.13% | 449.82 | 23.79 |
| Filtering + radial-log + mean raw XYZ readout | 0.6349 | 86/124 | 69.35% | 449.82 | 23.64 |

Run identifiers are `epoch1_raw_xyz_p4q8h_i1`, `epoch1_4e_q_on4` and
`epoch1_mean_xyz_80jwq19c`, respectively. Each local run directory contains
`report.json` and `checkpoint.pt`. Input and internal counts are summed
over XY/YZ/XZ and divided by 1,240 seconds of processed window duration.
The mean XYZ readout is a linear term applied to three continuous raw
acceleration means. LIF counts cover the three spiking branches.

The mean XYZ variant recognizes 9/11 standing windows, compared with 8/11
for the radial-log baseline. Both recognize 0/12 sitting windows, predicting
standing for nine and lying for three. This motivated a separate diagnostic
using the mean raw XYZ of each window and Euclidean distance to fit-class
centers. Each fit window contributes equally to its class center.

| Mean XYZ nearest-centroid task | Correct windows | Accuracy | Fixed 11-class macro-F1 |
|---|---:|---:|---:|
| Standing versus sitting | 23/23 | 100.00% | — |
| All 11 activities | 80/124 | 64.52% | 0.5552 |

Both diagnostics use fit participants 1–8 and development participant 9.
In the 11-class task all 12 sitting windows are correct, while all 11
standing windows and all 12 walking windows are assigned to stair climbing.
The raw signal plot `subject9_sitting_vs_standing.png` includes all 11
standing and 12 sitting development windows, with per-axis median traces.

These are single-seed results on one development participant. The next
planned experiment is a second epoch for the radial-log baseline and the
mean XYZ variant, continued from their respective model and Adam states.
The continuation path is implemented and tested. Second-epoch scores,
final-test scores and full LOSO scores await their respective experiments.
