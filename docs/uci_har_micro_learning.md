# Exploratory micro-learning protocol

Status: run on 27 Oct 2026. This is not the firing-gate pilot. The firing-gate
result remains no in-band gain and zero optimizer steps. Gain 4 was the
exploratory occupancy multiplier for this sample. It was not selected.

The firing-gate pilot compared occupancy gains 1, 2, and 4 and required
every branch on every optimization window to emit 8–2048 spikes with an
active-unit fraction of at most 0.05. Gain 4 passed 16 of 18 branch-window
checks and failed subject 11 SITTING on XY (6 spikes) and YZ (5 spikes).
The pilot correctly took zero optimizer steps. That result stays in
`docs/uci_har_learning_pilot.md` and
`outputs/results/uci_har_learning_pilot.json`. This protocol does not edit
the gate, the gain list, or those measurements.

## Purpose

Determine whether the current three-branch SNN can perform a nontrivial
supervised weight update on real total-acceleration windows. The occupancy
gain is 4, used as a labeled exploratory condition because its spikes have
already been observed. It is not an approved operating point, not a fair
comparison with gains 1 or 2, and not evidence about held-out subjects.

## Frozen method

The encoder stays the current one: 224×224, `G_MAX` 2.5, clip then round,
no other coordinate scaling, first-sample pen event, current Bresenham
rule, sample-index timestamps, separate XY, YZ, and XZ streams. Input is
UCI HAR total acceleration in g, `T=128`. Gain 4 multiplies binary
occupancy after `events_to_occupancy_frames`.

The network stays the current Conv2d + snnTorch Leaky equations.
`forward_train` is the training call. Caller settings:
`n_classes=6`, `learn_beta=False`, `bias=False`, beta 0.9, threshold 1.0,
8 channels, kernel 5, stride 4, padding 2, spatial pool `(4, 4)`, 4
temporal bins. The linear head stays the current one.

Subjects 1 and 30 are not encoded, evaluated, or used to choose windows.

## Windows

The rule uses subject id, activity id, and loader order. It does not read
acceleration values or predictions.

Leave subjects 2–7 unused; those rows were the feasibility probe. Leave
subjects 8–19 unused; those rows were the firing-gate pilot. The next four
training-pool ids are the micro-learning subjects:

| Role | Subjects | Windows |
| --- | --- | --- |
| Optimization | 20 and 21 | earliest window of each activity 1–6 from each subject (12) |
| Diagnostic | 22 and 23 | earliest window of each activity 1–6 from each subject (12) |

The sets are subject-disjoint. Each activity has two optimization subjects.
There is no fallback subject. If any of these four subjects lacks an
activity, stop and report `missing class <name> for subject <id>`.

A count of activity ids on 27 Oct 2026, without reading acceleration,
found all six activities for subjects 20, 21, 22, and 23. That count does
not authorize a substitute subject if a later extract differs. The run
checks again and stops on a missing class.

Class index is `activity_id - 1`.

## Training capability test

Constants, fixed before any forward:

- Exploratory occupancy gain: 4.0.
- Seed: 0, then the current `CrossAxialThreeBranch` constructor.
- Batch size 1.
- Loss: cross-entropy.
- Optimizer: Adam, learning rate 0.001, betas `(0.9, 0.999)`, weight decay 0.
- One step per optimization window, in loader order.
- Step cap: 12. Do not add a second pass.
- Wall clock: 15 minutes from process start.
- Process RSS: stop when `ru_maxrss` is above 1,342,177,280 bytes.
- One encoded window resident at a time.

Check the clock and RSS before and after every encode, forward, and
optimizer step. A single operation may overshoot. Do not start the next
operation after an overshoot. Do not raise the batch size or the step cap.

Order of operations:

1. Select the 24 rows. Reject the run if a subject is 1 or 30, if the
   subject sets intersect, or if a class is missing.
2. Save the seed-0 state dict.
3. Membrane check, before any step. Encode the first two optimization
   windows in loader order. Run window B after window A on one module, and
   run window B alone on a second module loaded from the same state dict.
   The per-plane spike counts must be equal. A mismatch stops the run.
4. Initial optimization log. Eval mode, `no_grad`, no step, gain 4, the 12
   optimization windows in loader order. Record loss, per-branch spike
   counts, feature L2, and prediction index.
5. Initial diagnostic log. The same measurement on the 12 diagnostic
   windows. No gradient and no step.
6. Assert the state dict still equals the seed-0 snapshot.
7. Training. Train mode. For each optimization window: `forward_train`,
   cross-entropy, `backward`, log, then one Adam step. Logs for every step:
   loss, total gradient L2, `readout.weight` gradient L2, `readout.bias`
   gradient L2, per-branch spike counts, feature L2, and the L2 of the
   change in `readout.weight` and `readout.bias` across that step.
8. Final optimization log. Eval mode, `no_grad`, no further step, the same
   12 windows in the same order.
9. Final diagnostic log. Eval mode, `no_grad`, no step.

Every logged loss, gradient, spike count, and weight update must be finite.
A non-finite value stops the run. That stop is an engineering failure, not
outcome A, B, or C.

## Outcomes

Let `mean_initial` and `mean_final` be the mean cross-entropy from the
initial and final optimization logs, on those same 12 windows. Diagnostic
losses are not in either mean.

Let `classifier_grad` be the sum, over the 12 steps, of the
`readout.weight` gradient L2. Let `classifier_update` be the sum of the
`readout.weight` change L2. Let `spikes` be the sum of the per-branch spike
counts recorded on the training steps.

- **A.** `spikes > 0` and `classifier_grad == 0`. The network spiked and the
  classifier weight received no gradient.
- **B.** `classifier_grad > 0`, `classifier_update > 0`, and
  `mean_final >= mean_initial`. Weights moved and the training loss did not
  fall.
- **C.** `classifier_grad > 0`, `classifier_update > 0`, and
  `mean_final < mean_initial`. The training loss on these 12 windows fell.

If `spikes == 0`, report `no spikes` and do not assign A, B, or C. If the
classifier gradient is nonzero and the classifier update is zero, report
`nonzero gradient without a parameter update` and do not assign B or C.

The log also stores each window's initial loss, final loss, and difference.
The mean decides C. The per-window differences stay visible.

A, B, and C are statements about this bounded sample under gain 4. None of
them establishes activity-recognition generalization, a comparison with
delta encoding, or a final gain. A lower diagnostic loss is a separate log
entry. It is not part of the outcome rule.

## Postural spike floors, as proposals only

The recorded gate asks every branch, on every window, for at least 8
spikes. Sitting, standing, and laying move less than walking, so the
encoder emits fewer events and the same gain produces fewer spikes. Subject
11 SITTING at gain 4 had 6 and 5 spikes on XY and YZ. Those two branches
failed a floor written for "not silent," while the active fraction stayed
far below 0.05. A uniform floor answers whether every branch is awake. It
does not answer whether a low-motion posture was encoded faithfully.

The following are proposals for a later calibration discussion. They do not
replace the recorded gate, and this micro-learning run does not use them.

- Keep the saturation ceiling, and treat only an all-zero branch as silent.
- Use a lower floor for activities 4–6 than for activities 1–3.
- Score the median branch, or require two of three branches, instead of the
  minimum branch.
- Gate on a finite nonzero classifier gradient rather than a spike count.
- Report spikes per encoder event so a sparse posture is not compared with
  walking on a raw count.

## Later implementation

New files only: `src/crossaxial_snn/uci_har_micro_learning.py` and
`tests/test_uci_har_micro_learning.py`. Tests use synthetic subject and
activity ids for selection, sealed-subject rejection, missing-class abort,
the 12-step cap, and the A/B/C classifier on fabricated logs. They do not
read the UCI archive.

Do not edit `PILOT_GAINS`, `MIN_SPIKES`, `MAX_SPIKES`, or
`MAX_ACTIVE_FRACTION`. Do not edit the encoder. Write the JSON log under
`outputs/results/`, which Git ignores. No checkpoint file.

## Measured run, 27 Oct 2026

`pytest -q` reported 87 passed tests. The encoder files still match
`a3a8726`. The run completed 12 optimizer steps in 31.901 s. Peak RSS was
455,049,216 bytes. Membrane reset matched on the first two optimization
windows. Parameters were unchanged by the evaluation passes.

Optimization mean cross-entropy moved from 2.492644 to 1.496615. Every one
of the 12 optimization windows was lower at the end. Classifier-weight
gradient L2 summed to 753.029 and the weight-update L2 summed to 0.212.
Training spike counts summed to 6049. The prespecified rule assigns
outcome C. Diagnostic mean loss moved from 2.237010 to 1.726578 and was
not used for that assignment.

The log is `outputs/results/uci_har_micro_learning.json`. Outcome C is a
statement about these 12 windows. It is not generalization and not a
selected gain.
