# UCI HAR learning pilot

Status: implemented and run on 27 Oct 2026. No gain passed the firing gate,
so the run took zero optimizer steps. No gain was selected. The run does
not measure activity recognition.

This pilot uses the training forward that matched the diagnostic path on
27 Oct 2026. It fits a six-class head for a few steps on a prespecified
training-pool subset, after a firing check over three network-side gains.

## Frozen experiment

The encoder stays the current one.

- Image: `IMAGE_SIZE` 224.
- Coordinate map: `clip(rint((g + 2.5) / 5 * 223), 0, 223)` with `G_MAX` 2.5.
  Acceleration stays in g. The occupancy multiplier below is applied to
  binary frames after `encode_window` and `events_to_occupancy_frames`.
- First sample places the pen. Later samples use the current Bresenham
  line and omit the segment start pixel.
- Streams stay XY, YZ, and XZ. Timestamps stay sample indices. A pixel
  visited again at a later sample emits another event. Windows stay
  independent.
- Occupancy stays the current binary OR into `(T, 1, 224, 224)` with `T=128`.

The network stays the current `ThreeBranchConfig` equations. The caller
passes `n_classes=6`, `learn_beta=False`, and `bias=False`. The dataclass
defaults stay as they are, including `n_classes=4` on the class itself.
Unchanged values: 8 channels, kernel 5, stride 4, padding 2, beta 0.9,
threshold 1.0, subtract reset, spatial pool `(4, 4)`, 4 temporal bins.
The readout is the existing linear layer on the existing 1536-wide feature
order. Training calls `forward_train`. The diagnostic `forward` stays the
reference and is not the training step.

Subject 30 stays the sealed test subject. Subject 1 stays the validation
subject. This pilot encodes neither of them. Donor train and donor test
directories stay source partitions, not roles.

## Windows

Training-pool subject ids, sorted:

`2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29`

Subjects 2–7 already appear in the feasibility probe. This pilot leaves
those rows unused.

Selection uses subject id, activity id, and loader order. It does not read
acceleration values. For activity `k` from 1 through 6, the paired subject
is the training-pool id at the offset in the table. The row is the earliest
loader-order window of that activity from that subject.

| Role | Offset | Activity | Subject |
| --- | ---: | --- | ---: |
| Optimization | 6 | WALKING | 8 |
| Optimization | 7 | WALKING_UPSTAIRS | 9 |
| Optimization | 8 | WALKING_DOWNSTAIRS | 10 |
| Optimization | 9 | SITTING | 11 |
| Optimization | 10 | STANDING | 12 |
| Optimization | 11 | LAYING | 13 |
| Diagnostic | 12 | WALKING | 14 |
| Diagnostic | 13 | WALKING_UPSTAIRS | 15 |
| Diagnostic | 14 | WALKING_DOWNSTAIRS | 16 |
| Diagnostic | 15 | SITTING | 17 |
| Diagnostic | 16 | STANDING | 18 |
| Diagnostic | 17 | LAYING | 19 |

If the paired subject has no window of that activity, take the earliest
loader-order window of that activity from another subject in the same
group. Optimization stays inside subjects 8–13 and diagnostic stays inside
subjects 14–19. The two sets must use disjoint subject ids. If a group
cannot cover an activity, stop and name the missing class. A sealed
subject cannot fill a slot.

The optimization six are the only rows that receive an optimizer step.
The diagnostic six are a training-pool check. They receive no gradient.
Their loss is a log, not a held-out score.

## Gain check

Compare three prespecified occupancy gains: `1.0`, `2.0`, and `4.0`.
Multiply the float occupancy frames by the gain. Leave threshold at 1.0.
This pilot compares gains and leaves the threshold sweep for a later
decision. Gain 4 is the existing diagnostic probe. A gain that lands inside
the firing band is still a pilot candidate, not a selected research
hyperparameter.

Before any optimizer step, run `forward_train` in eval mode under `no_grad`
on the six optimization windows at each gain. Seed is 0, so the weights
match across the three gains. Record per-branch spike counts and
active-neuron fractions.

Map size is `H' = W' = (224 + 2*2 - 5) // 4 + 1 = 56`. Each branch has
`8 * 56 * 56 = 25088` units. Active fraction is the number of units with
at least one spike in the 128 steps, divided by 25088. `forward_train`
accumulates that count with a detached running OR inside the timestep loop.
The count stays off the autograd graph.

On one window and one branch:

- Silent when the spike count is below 8.
- Saturated when the spike count is above 2048 or the active fraction is
  above 0.05.

A gain is inside the band when all three branches on all six optimization
windows are neither silent nor saturated. The band sits above the scale-1
counts already measured on other training subjects (0–5 spikes on one
branch) and above a spatial flood of the 56×56 map. It is a gate for this
pilot.

The result of the gate is a list of in-band gains. The list may be empty
or may contain more than one gain. The pilot reports the list and does not
promote a winner.

## Short training

Constants, fixed before the run:

- Batch size 1.
- Loss: cross-entropy. Class index is `activity_id - 1` (0 through 5).
- Initialization: `torch.manual_seed(0)` and the current module constructor.
- Optimizer: Adam, learning rate `1e-3`, betas `(0.9, 0.999)`, weight decay 0.
- One step per optimization window, in loader order of the six rows.
- One pass. Each in-band gain gets its own run, reloaded from the seed-0
  state dict.
- Step cap: 18, which is 6 windows times at most 3 gains.

Each training record stores the loss, the three spike counts, the three
active fractions, the L2 norm of each parameter gradient, and the
root-sum-square of those norms. The norm is taken after `backward` and
before `step`.

After the six steps at one gain, evaluate the diagnostic windows at that
same gain under `no_grad`. Log the same firing fields and the loss. Do not
call `backward` on them.

## Stopping limits

Checked before every calibration window and every optimizer step. The
process stops when the next action would cross a limit.

| Limit | Value |
| --- | --- |
| Wall clock | 15 minutes from process start |
| Optimizer steps | 18 |
| Process RSS | `ru_maxrss` above 1,342,177,280 bytes (1.25 GiB) |

Memory uses the same macOS `ru_maxrss` reading as the training-forward
benchmark, in bytes, for the process as a whole. Counted tensor bytes stay
a separate number. The last measured optimized peak on one subject-2 window
was 511,995,904 bytes, so 1.25 GiB is headroom for this one-window batch
and a stop if a larger batch or a trace stack appears.

Logs go to `outputs/results/`, which Git already ignores. No checkpoint
file is written.

## What counts as finished

The protocol is complete when all of these hold:

- Every encoded `subject_id` is in the training-pool list above.
- Optimization rows and diagnostic rows are disjoint and cover activities 1–6.
- Each of the three gains has six finite firing records.
- Every computed loss and gradient is finite.
- Optimizer steps are at most 18, elapsed time is within 15 minutes, and
  `ru_maxrss` stays within the cap.
- The encoder file is unchanged from commit `503f986`.
- Beta, temporal bins, spatial pool, convolution geometry, and the linear
  head are the current ones.

A completed protocol may contain zero optimizer steps. That happens when
no gain is inside the band. The firing outcome is then recorded as
`no in-band gain`. The pilot stops there. An empty band does not authorize
another gain or a threshold search inside this run.

When one or more gains are inside the band, each of those gains is trained
for six steps and then scored on the diagnostic windows. The logs may show
a lower training loss. A lower loss is a description of these twelve
windows. It is not evidence of generalization, and it does not choose the
gain for a later experiment.

The protocol fails, and the run stops, if a loss or gradient is non-finite,
a limit trips, a sealed subject is selected, or a set cannot be filled.
Those failures are engineering stops. They are not activity-recognition
results.

## Out of scope

Full-pool training, LOSOCV, a delta-event baseline, another dataset, a
threshold sweep, an edit to the encoder, and a final operating point.
Subject 1 and subject 30 stay unencoded.

## Measured run, 27 Oct 2026

`pytest -q` reported 83 passed tests before the run. `encoder.py` and
`events_to_frames.py` still match commit `503f986`. The reference
`forward` was not edited. `forward_train` now also returns a detached
active-unit count, and the equivalence tests still pass.

The run completed in 10.307 s. Process peak RSS was 603,041,792 bytes
(`ru_maxrss` and `mach` `resident_size_max`). The caps are 15 minutes and
1,342,177,280 bytes. Optimizer steps: 0. Firing outcome: `no in-band gain`.

Every selected row used the paired subject. Optimization subjects 8–13,
loader rows 1692, 8075, 8364, 1925, 8553, and 8924, activities WALKING
through LAYING. Diagnostic subjects 14–19, rows 2301, 2680, 2999, 3280,
9200, and 3683, were identified and not encoded, because training did not
start. Subjects 1 and 30 were not selected.

Gain 1.0 was silent on all 18 branches (0–4 spikes). Gain 2.0 was inside
the band on the three walking-related windows and silent on sitting,
standing, and laying (9 silent branches). Gain 4.0 was inside the band on
16 branches. Sitting XY had 6 spikes and sitting YZ had 5, so those two
branches were silent and gain 4.0 failed the gate. No branch reached 2048
spikes or an active fraction of 0.05. The largest active fraction was
0.0147, on subject 10 XZ at gain 4.0. The gate was not changed.

Calibration losses are seed-0 forwards, not trained losses. They ranged
from 1.353 to 2.717. The JSON log is
`outputs/results/uci_har_learning_pilot.json`, which Git ignores. Diagnostic
losses and gradient norms were not produced, because there was no training
step. Generalization was not measured.
