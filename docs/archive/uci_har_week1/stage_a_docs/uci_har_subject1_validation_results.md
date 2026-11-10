# Subject-1 validation results

Status: audited from `outputs/results/uci_har_subject1_validation.json`.
The models were not rerun for this note. This is one validation subject.
It is not a test score and it is not leave-one-subject-out.

The research question is whether cross-axial trajectory events change
activity accuracy relative to a simpler spike encoding, and at what raw
encoder event count. The October 5, 2026 proposal states that comparison.
It does not name UCI HAR, a gain, a delta threshold, or a hardware energy
measurement. No energy was measured here.

## Frozen protocol

UCI HAR total acceleration, in g, is the only input. The trajectory
encoder is the current 224×224 Bresenham encoder. Acceleration maps by
`clip(rint((g + 2.5) / 5 * 223), 0, 223)`. Streams are XY, YZ, and XZ.
The first sample places the pen. Later samples omit the start pixel of
each Bresenham segment. Occupancy is a binary OR, and the frozen gain of
4 is applied after that OR.

The delta baseline keeps three independent X, Y, and Z streams. At sample
`t >= 1`, an event is emitted when `abs(g[t, a] - g[t - 1, a]) >= 0.05` g.
Sample 0 emits no delta event. The column uses the same ±2.5 g map. The
row is 112. Occupancy is binary, then the frozen gain of 4 is applied.

Both methods use the same six-class Conv2D + Leaky network, seed 0, batch
size 1, cross-entropy, and Adam with learning rate 0.001, betas
`(0.9, 0.999)`, and weight decay 0. Calibration subjects were 25–29.
The trajectory search was three gains and 360 optimizer steps, with a
30-minute cap. The delta search was nine gain-and-threshold pairs and
1,080 optimizer steps, with a 60-minute cap. The searches were not matched.
The larger delta search can favor the baseline. Calibration selected
trajectory gain 4, with five-subject mean cross-entropy 1.630138668, and
delta gain 4 at 0.05 g, with five-subject mean cross-entropy 1.721064083.
Those are calibration losses, not validation accuracy.

Each method then trained once on the same 276 fit windows from subjects
2–24. Subject 1 was scored only after both checkpoints existed. Scoring
used evaluation mode, `no_grad`, and zero optimizer steps. Subject 30
stayed sealed.

## Audit

The saved file contains 347 windows. The row indices are `0` through `346`,
each once, and both methods use that same sequence and the same true
labels. Rebuilding the 6×6 counts from those row-level predictions
reproduces the stored confusion matrices. Integer event totals and neural
spike totals match exactly. Accuracy and macro-F1 agree with the stored
values and with the previously reported six-decimal figures within
`5e-7`. Mean event counts agree with the reported three-decimal figures
within `5e-4`. Activity quartiles match NumPy's linear quantile of the
saved per-window totals.

True window counts are WALKING 95, WALKING_UPSTAIRS 53,
WALKING_DOWNSTAIRS 49, SITTING 47, STANDING 53, and LAYING 50.

## Subject-1 summary

| | Trajectory | Delta |
| --- | ---: | ---: |
| Accuracy | 0.521614 | 0.432277 |
| Macro-F1 | 0.516860 | 0.312684 |
| Mean raw encoder events per window | 1026.023 | 106.184 |
| Raw encoder events per second | 400.790 | 41.478 |
| Total raw encoder events | 356,030 | 36,846 |
| Total neural SNN output spikes | 127,835 | 24,043 |

The trajectory total is `356030 / 36846 = 9.663` times the delta total.
The per-window means have the same ratio. That is the raw encoder
event-count cost on these windows. Neural spike totals are a separate
quantity: 127,835 trajectory spikes and 24,043 delta spikes. They are not
encoder events and they were not the event-count side of the comparison.

Per-stream raw event totals are XY 134,087, YZ 100,960, and XZ 120,983
for trajectory, and X 15,269, Y 12,331, and Z 9,246 for delta.

Predicted counts are, in activity-id order, 70, 121, 37, 17, 29, and 73
for trajectory, and 131, 17, 56, 0, 0, and 143 for delta.

## Confusion matrices

Rows are the true activity. Columns are the prediction. Order is
WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, LAYING.

Trajectory:

| True \ predicted | WALKING | UP | DOWN | SITTING | STANDING | LAYING |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WALKING | 38 | 52 | 5 | 0 | 0 | 0 |
| UP | 7 | 46 | 0 | 0 | 0 | 0 |
| DOWN | 6 | 11 | 32 | 0 | 0 | 0 |
| SITTING | 0 | 0 | 0 | 5 | 0 | 42 |
| STANDING | 12 | 12 | 0 | 0 | 29 | 0 |
| LAYING | 7 | 0 | 0 | 12 | 0 | 31 |

Delta:

| True \ predicted | WALKING | UP | DOWN | SITTING | STANDING | LAYING |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WALKING | 69 | 4 | 22 | 0 | 0 | 0 |
| UP | 39 | 11 | 3 | 0 | 0 | 0 |
| DOWN | 21 | 2 | 26 | 0 | 0 | 0 |
| SITTING | 0 | 0 | 1 | 0 | 0 | 46 |
| STANDING | 0 | 0 | 0 | 0 | 0 | 53 |
| LAYING | 2 | 0 | 4 | 0 | 0 | 44 |

Per-class F1, from the confusion counts, is the quantity inside the
macro-F1. A class that is never predicted has recall 0 and F1 0. Its
precision is undefined. Both stationary classes were predicted at least
once by the trajectory model. The delta model predicted SITTING zero times
and STANDING zero times.

| Class | Trajectory F1 | Delta F1 |
| --- | ---: | ---: |
| WALKING | 0.461 | 0.611 |
| WALKING_UPSTAIRS | 0.529 | 0.314 |
| WALKING_DOWNSTAIRS | 0.744 | 0.495 |
| SITTING | 0.156 | 0.000 |
| STANDING | 0.707 | 0.000 |
| LAYING | 0.504 | 0.456 |

The delta stationary failure is visible in the counts. All 53 STANDING
windows are predicted LAYING. Forty-six of 47 SITTING windows are predicted
LAYING. STANDING also has a mean of 0 raw delta events per window, and
SITTING has a mean of 0.404. The trajectory model still assigns those
windows tens of raw events per window, because the trajectory encoder emits
the first-sample pen event. Its SITTING F1 is weak at 0.156, with 42 of 47
windows predicted LAYING, while its STANDING F1 is 0.707.

One hypothesis is that the delta rule's silent sample 0, together with a
0.05 g threshold, leaves many stationary windows with no events, so the
fitted delta model has little stationary pattern to use and then assigns
those windows to LAYING. This audit does not separate that rule from the
threshold, the gain, the fit sample, or the network. The hypothesis is not
a demonstrated cause.

Linear activity quartiles of the raw event totals are stored in the JSON.
Walking and walking downstairs remain the high-count activities for both
encoders. Delta sitting and standing quartiles are 0 at the 25th, 50th,
and 75th percentiles.

## Limits and provenance

The released windows were built with 50% overlap. Loader order does not
identify which rows were adjacent. The scores are window scores on
overlapping windows from one person.

Checkpoint state SHA-256 values were unchanged by scoring:

- Trajectory: `dfb48361afaa189c0ab983abb1df1878e36b179687d92eea9c7118eb4d91c2e4`
- Delta: `b6af6fb6cd9d773ee84280868a9797226a554c56f787a64935c8490775327c1d`

The evaluation ran with Git HEAD
`7b4a33bd650a936dc64f5022fcfe5327fdbbd843`. The JSON is gitignored. No
hardware energy was measured.
