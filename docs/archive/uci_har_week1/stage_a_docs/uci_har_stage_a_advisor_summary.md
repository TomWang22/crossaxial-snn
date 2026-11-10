# Advisor summary: completed Stage-A study

Date: 30 October 2026. This note is for review. It does not authorize an
experiment. Subject 30 remains sealed. The full manuscript is
`docs/uci_har_stage_a_paper_draft.md`. The protocol history is
`docs/uci_har_subject30_decision_memo.md`.

## Research question

The 5 October 2026 proposal asks whether pairs of accelerometer axes can
be drawn as event images for a convolutional spiking network, and whether
that representation changes activity recognition relative to a simpler
spike encoding, at a stated event count. The proposal is a project
document. It is not peer-reviewed evidence for the measurements below.
It does not name UCI HAR or a subject-level split.

The executed study uses official UCI HAR total-acceleration windows,
128 samples at 50 Hz, and compares the trajectory encoder with a
per-axis delta encoder.

## Method that was run

Acceleration in g is mapped onto a 224 by 224 image. The edges are
−2.5 g and +2.5 g. Values outside that interval are clipped. The
executed map is round-half-to-even of
`(clip(g, −2.5, 2.5) + 2.5) / 5 × 223`, then clipped to pixels 0–223.

Three planes are emitted in order: XY, YZ, then XZ. The first axis of
each pair is the column and the second is the row. The first sample
places the pen and emits one event on each plane. Later samples emit
the Bresenham segment from the previous pixel to the current pixel,
without the start pixel, at the destination sample index. A stationary
step emits nothing. A later revisit emits a new raw event.

Those raw events are reduced by a binary OR to time-indexed occupied
cells. A selected gain then multiplies the occupied cells. The network
is three convolutional branches with unshared weights, one branch per
plane, each followed by an snnTorch Leaky neuron. Beta is fixed at 0.9
and was not learned. Threshold is 1, reset is subtract, and the
executed geometry is kernel 5, stride 4, padding 2, and 8 channels.
Spikes are pooled by a 4 by 4 spatial sum and four temporal bins, then
a linear layer produces six activity logits.

The delta baseline is not a joint path. Sample 0 is silent. At each
later sample, an axis emits one event when its absolute change is at
least the threshold. The column is the current acceleration of that
axis. The row is fixed at pixel 112. The three streams are X, Y, and Z.
Every completed fold selected delta gain 4 at 0.05 g. Trajectory gain 4
was selected on 24 folds, and trajectory gain 2 on subjects 25, 26, 27,
and 29.

## Evaluation

Stage A holds out subjects 2–29, one subject at a time. Subject 1 is
the completed validation subject and is outside this mean. Subject 30
is outside every fold. Each fold trains on the other 27 people in
2–29. Calibration is the five highest remaining ids. The representative
fit is the other 22. For held-out subjects 2–24, calibration is 25–29.
For held-out subjects 25–29, subject 24 enters calibration.

The 1,968 optimizer updates recorded for one fold are the sum of
separate runs: 15 trajectory calibration runs and 45 delta calibration
runs of 24 updates each, plus two fresh representative fits of 264
updates each. The scored model for each method receives 264 updates.
Outer scoring takes zero optimizer steps. The delta search has three
times as many candidates as the trajectory search.

All 28 folds are complete. Each subject has equal weight. Windows
overlap by 50% and are not treated as independent trials. Rosters
overlap across folds, so the 28 outcomes are dependent. No confidence
interval or p-value is reported.

## Main findings

Under that protocol, trajectory encoding had the higher equal-subject
mean accuracy and macro-F1, and the higher raw-event count.

| Quantity | Trajectory | Delta |
| --- | ---: | ---: |
| Accuracy | 0.48878559404047695 | 0.3622990057189105 |
| Macro-F1 | 0.4484064075301526 | 0.24606455658851178 |
| Raw encoder events per window | 807.5335419403864 | 78.95289159964196 |
| SNN output spikes per window | 271.5836717877393 | 49.19150579098262 |

The equal-subject mean of the paired accuracy difference, trajectory
minus delta, is 0.1264865883215664. Trajectory accuracy is higher for
26 subjects. Delta accuracy is higher for subjects 14 and 28. There is
no accuracy tie. Trajectory macro-F1 is higher for all 28 subjects,
including 14 and 28. Subjects 9, 12, and 21 are near accuracy ties and
remain in the mean.

The comparison is an observed recognition-versus-event-count tradeoff.
It does not establish that geometry alone caused the gap. The encoders
also differ in event placement, selected gain, and search size. Hardware
energy was not measured. Raw events, occupied cells, gain-scaled
amplitudes, and SNN spikes are different counts.

SITTING is weak for both encoders. Delta recall of SITTING and of
STANDING is near zero. WALKING_UPSTAIRS is the weak locomotion class,
and it is weaker for the delta encoder.
WALKING_DOWNSTAIRS is the strongest trajectory class. LAYING is the
strongest delta class.

## Figures

Nine figures are in `docs/figures/`, with captions in
`docs/figures/captions.md`. From the repository root:

```text
PYTHONPATH=src python docs/figures/make_stage_a_figures.py
```

Figures 1–5 illustrate subject 2, loader row 7431, the earliest WALKING
window of that subject. That window is not a score. Figures 7–9 read
the saved score files for subjects 2–29 and do not retrain.

| Figure | File | Content |
| --- | --- | --- |
| 1 | `figure_01_window_acceleration.png` | Continuous acceleration, g versus seconds |
| 2 | `figure_02_continuous_phase_space.png` | Continuous XY, YZ, and XZ curves |
| 3 | `figure_03_rasterized_planes.png` | Time-collapsed 224 by 224 rasters |
| 4 | `figure_04_trajectory_time.png` | Raw events and distinct spatial pixels |
| 5 | `figure_05_delta_time.png` | Delta events at row 112 |
| 6 | `figure_06_snn_diagram.png` | Three-branch network, fixed beta |
| 7 | `figure_07_paired_accuracy.png` | Accuracy for all 28 subjects |
| 8 | `figure_08_events_and_accuracy.png` | Raw events and accuracy |
| 9 | `figure_09_class_recall.png` | Equal-subject class recall |

## Limitations

- Overlapping windows and overlapping rosters make the 28 subject
  outcomes dependent.
- The delta candidate list is larger than the trajectory list.
- The accuracy mean mixes trajectory gain 4 with trajectory gain 2 on
  four subjects.
- Representative-fit losses were not stored.
- Beta was fixed. The proposal’s learnable leak was not used.
- Occupied-cell totals and gain-scaled amplitude totals were not stored
  as campaign summaries.
- No physical energy was measured.
- The result does not estimate subject 1 and does not estimate subject 30.
- Bibliographic completion is still open. The UCI HAR page, DOI, and
  Anguita et al. citation string are recorded in `docs/uci_har_pilot.md`
  and have not been re-checked against the names file for this summary.
  Seven links stored in the proposal PDF, including the works named
  there as Li et al. (2023), a Loihi study, HATS, Fang et al. (2021),
  and Wang and Oates (2015), do not yet have verified full citations.
  The snnTorch Leaky documentation URL is recorded in
  `docs/design_decisions.md` without a pinned software citation.

## Why subject 30 remains sealed

Subject 30 was named as a future test subject in the 27 October pilot
plan and in the recognition design. Those documents did not finish a
recognition evaluation of subject 30, and they did not freeze a
runnable final-test algorithm. The Stage-A protocol was committed on
27 October, before the campaign, and states that it does not define a
scoring procedure for subject 30. The campaign then scored subjects
2–29 only.

Reading the official data files for alignment does count the 383 windows
whose subject id is 30. That read is not an encoding, a calibration, a
training run, or a score. No Stage-A encoded-subject set contains
subject 1 or subject 30. There is no subject-30 result to add to the
manuscript.

The choices that would have to be written before any subject-30 window
is encoded are still open: whether to score it at all, whether the
score is one final test or a different cross-validation fold, which
people are used for training and calibration, which candidate list and
step budget apply, and which completed winner, if any, may be reused.
Stage A does not supply one operating point for that test.

## Decision requested

Two options are in front of the advisor.

1. Accept the completed Stage-A study, subjects 2–29, as the current
   research deliverable. Subject 1 remains protected validation.
   Subject 30 stays sealed. The manuscript can be presented on that
   basis.
2. Request a separately written final-test protocol before subject 30
   is opened. That protocol has to be reviewed before any subject-30
   window is encoded. This summary does not choose the roster, the
   gain, the threshold, or the step budget, and it does not authorize
   the test.
