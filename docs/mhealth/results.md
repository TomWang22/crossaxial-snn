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

These are single-seed results on one development participant.

## Second-epoch comparison and final selection

Both continued runs completed another 996 updates on participants 1–8 and
evaluated the same 124 development windows of participant 9. Saved reports
confirm complete status and no final-test scoring.

| Variant | Epoch | Fixed 11-class macro-F1 | Correct windows | Accuracy | Internal LIF spikes/s |
|---|---:|---:|---:|---:|---:|
| Filtering + radial-log | 1 | 0.5926 | 82/124 | 66.13% | 23.79 |
| Filtering + radial-log | 2 | 0.6072 | 80/124 | 64.52% | 28.15 |
| Filtering + radial-log + mean raw XYZ | 1 | 0.6349 | 86/124 | 69.35% | 23.64 |
| Filtering + radial-log + mean raw XYZ | 2 | 0.6340 | 84/124 | 67.74% | 26.94 |

Second-epoch runs are `epoch2_mtdpc13d` and `epoch2_mean_xyz_hv8ncc94`.
All four use identical encoded development inputs (449.82 active pixels/s
across three planes). Additional training raised baseline macro-F1 but did
not improve the best observed macro-F1. The first/second mean XYZ epoch
difference is small and is not evidence of statistical superiority.
Sitting remains 0/12 correct in all four SNN reports.

Select `epoch1_mean_xyz_80jwq19c/checkpoint.pt` using the highest development
macro-F1 before final scoring. At selection time no measured macro-F1 >0.70
was available.
`evaluate_mhealth_final.py` is prepared for a frozen-checkpoint evaluation
on reserved participant 10, with resumable progress, unchanged-weight checks,
fixed-class metrics, confusion matrix and separate input/internal rates.
Preparation and synthetic tests do not load or score participant 10.
The completed final evaluation is reported below. Full LOSO remains unmeasured.

## Final held-out evaluation, 10 November 2026

Sergey ran `evaluate_mhealth_final.py` with the selected
`epoch1_mean_xyz_80jwq19c/checkpoint.pt`. The checkpoint choice, SHA-256 and
settings were recorded before the evaluator requested participant 10 rows.
The final run loaded only participant 10, performed no training and completed
all 122 windows. Readback recomputed metrics and activity rates from every
saved prediction and verified participant/window identities, unchanged
model state and the selected checkpoint's SHA-256.

| Final metric | Value |
|---|---:|
| Fixed 11-class macro-F1 | 0.7753347882 |
| Accuracy | 79.5082% (97/122) |
| Final participants | 10 only |
| Processed window duration | 1,220 s |
| Input active trajectory pixels | 554,840 |
| Emitted internal LIF spikes | 29,326 |

Fit participants remain 1–8 (996 windows), with participant 9 (124 windows)
used for model/epoch selection. The chosen checkpoint has one training epoch,
filtering + radial-log, gain 2, and the continuous mean raw XYZ readout term.
The final participant was not used for parameter or epoch selection.

| Plane | Input active pixels/s | Internal LIF spikes/s |
|---|---:|---:|
| XY | 168.4598 | 8.8057 |
| YZ | 137.6016 | 6.7459 |
| XZ | 148.7254 | 8.4861 |
| Combined | 454.7869 | 24.0377 |

These rates divide counts by 1,220 seconds of processed window time. Windows
overlap, and each resets the LIF state; this is not elapsed recording or CPU
time. Nonzero encoder pixels are counted once regardless of gain. The
continuous mean XYZ term is excluded from both activity measurements.
Mean internal firing rate over all 3×25,088 LIF units is 0.00031938
spikes/neuron/s. No energy consumption claim follows from these counts.

| Activity | Final support | Correct windows | F1 |
|---|---:|---:|---:|
| Standing | 12 | 12 | 0.9231 |
| Sitting | 11 | 11 | 1.0000 |
| Lying | 12 | 12 | 1.0000 |
| Walking | 11 | 11 | 0.9565 |
| Climbing stairs | 11 | 7 | 0.7778 |
| Waist bends forward | 9 | 6 | 0.5217 |
| Frontal elevation of arms | 11 | 11 | 1.0000 |
| Crouching | 11 | 5 | 0.3571 |
| Cycling | 11 | 1 | 0.1667 |
| Jogging | 11 | 11 | 0.9167 |
| Running | 12 | 10 | 0.9091 |

The largest final confusion is cycling → crouching (10/11 cycling windows).
Five crouching windows are predicted as waist bends. Sitting is 11/11 correct
on participant 10 but 0/12 on development participant 9 for this same frozen
model. Conversely, development cycling F1 was 1.0 versus 0.1667 on participant
10. These differences show participant dependence; a higher final score is
not evidence of further learning during evaluation.

The research target macro-F1 >0.70 is met on this one fixed final participant.
This is a single-seed, single-held-out-participant result, not a full LOSO or
population-wide estimate. The 122 overlapping windows are not 122 independent
participants. Do not tune settings against this final result; future model
changes require a separately stated validation protocol.

Artifacts: local `outputs/mhealth/experiments/final_test_v1/report.json`
and `final_confusion_matrix.png`. The report contains the frozen selection,
data/code hashes, per-window predictions, full confusion counts and activity
normalizations. Selected checkpoint SHA-256:
`387f0770ee0b8f44236abd15aa4a5c8e5fae597786973b01d3ce8c8c704ca0ab`.
Result files and weights remain local under the ignored outputs directory;
this documentation provides the tracked summary.
