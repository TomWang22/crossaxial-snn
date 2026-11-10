# First activity-recognition experiment

Current status, 30 October 2026. The status line and the implementation sequence below are the earlier recognition design. Subject-1 validation was later completed and remains outside the Stage-A mean. The leave-one-subject-out stage described here, including a fold that would score subject 30, was not executed. Stage A is a separate subject-held-out protocol for subjects 2–29. Subject 30 remains sealed. See `uci_har_stage_a_subject_held_out_protocol.md`, `uci_har_stage_a_completion.md`, `uci_har_stage_a_paper_draft.md`, and `uci_har_subject30_holdout_plan.md`.

Status: calibration completed. The frozen trajectory setting is occupancy
gain 4. The frozen delta setting is occupancy gain 4 and threshold 0.05 g.
Split and window selection stay as specified below. The representative fit,
subject-1 validation, and LOSOCV have not been executed. Subject 30 stays
sealed. Subject 1 is not encoded until both representative models are frozen.

The scientific authority is the 5 Oct 2026 proposal: a convolutional SNN on
cross-axial trajectory events, compared with a simpler spike encoding on
accuracy and event count. The proposal does not name UCI HAR, a gain, a
delta threshold, or leave-one-subject-out. The choices below are the
protocol for the approved UCI HAR windows.

## Frozen method

The encoder stays the current one. Each plane is 224×224. Acceleration in g
maps by `clip(rint((g + 2.5) / 5 * 223), 0, 223)`. The first sample places
the pen. Later samples use the current Bresenham segment and omit the start
pixel. Streams stay XY, YZ, and XZ. Timestamps stay sample indices. A later
visit to the same pixel is another event. Occupancy stays binary OR over
the released `T=128` window. Input is UCI HAR total acceleration in g.

The network stays the current three-branch Conv2d + Leaky model, with the
six-class head, beta 0.9, threshold 1.0, the current convolution geometry,
spatial pool, and four temporal bins. Training calls `forward_train`. The
diagnostic `forward` stays the reference.

Gain 4 remains the occupancy multiplier from the micro-learning run, where
the mean optimization loss moved from 2.492644 to 1.496615. That run is
outcome C on twelve windows. It did not pass the firing gate. The
firing-gate pilot remains no in-band gain and zero optimizer steps. Gain 4
is one member of `{1, 2, 4}` in the calibration list below. Outcome C does
not select it.

## Subject roles

Every window of a subject receives one role. The donor directory is not an
argument. Subjects 1 and 30 stay out of calibration and out of the fit.

| Role | Subjects | When they are used |
| --- | --- | --- |
| Sealed test | 30 | A later final test or a specified LOSOCV fold |
| Validation | 1 | After both methods are frozen |
| Calibration | 25, 26, 27, 28, 29 | Internal gain and delta selection |
| Fit | 2 through 24 | The representative fit for each frozen method |

## Released windows

The dataset README says the donor built fixed-width windows of 2.56 s with
50% overlap, 128 readings each. The extracted archive provides, per window,
the subject id, the activity label, and the 128-sample total-acceleration
rows. It does not provide an experiment id, a raw-recording id, or a start
sample. Loader order therefore does not establish which rows were adjacent
inside a recording. This protocol keeps every released window intact.
Within-subject overlap remains a limitation of the window scores. The
training subset is a prespecified prefix of loader order, not an
independently sampled set.

For a role, a subject list, and a positive cap `K`, the selected windows
are the `K` earliest loader-order rows of each activity from each listed
subject. The rule reads subject id, activity id, and row position. It does
not read acceleration or predictions. Calibration uses `K = 1`. The fit
uses `K = 2`. If a listed subject has no row of an activity, stop and
report `missing class <name> for subject <id>`. If the subject has fewer
than `K` rows, keep the rows that exist. Do not borrow a row from another
subject.

With 23 fit subjects and six activities, the fit uses at most 276 windows.
Unweighted cross-entropy stays the loss. The natural class counts on the
fit subjects are logged beside the capped counts. They do not add class
weights in this experiment.

## Internal calibration

Subjects 25–29 are the only people in calibration. For each candidate, five
folds use the same seed rule. Fold `h` fits on the other four calibration
subjects and scores subject `h`. The score subject's windows receive no
parameter update. Each inner fit starts with `torch.manual_seed(0)` and a
new module, then takes one Adam step per selected fit window in loader
order. Adam uses learning rate 0.001, betas `(0.9, 0.999)`, and weight
decay 0. Batch size is 1.

The held-out subject's score is the unweighted mean of its six activity
losses. The candidate score is the unweighted mean of those five subject
scores. A requested subject that is outside the declared role is rejected.
Training loops sort the selected rows by loader index before the first step.

A fold is eligible when its score loss is finite and the score subject's
spike count, summed over that subject's selected windows, is greater than
zero. A candidate is eligible when all five folds are eligible. The eligible
candidate with the lowest score is selected. Two scores within `1e-5` keep
the earlier candidate in the prespecified list. If no candidate is
eligible, the method stops with `no eligible candidate`. The fit does not
start, subject 1 is not encoded, and the candidate list is not extended.

## Search budgets

Trajectory candidates are the occupancy gains `(1, 2, 4)`, applied after
the binary frames. That is 3 candidates, 5 folds, 15 fits. Each fit has
`4 subjects × 6 activities × 1 window = 24` steps, so the trajectory
calibration spends 360 optimizer steps.

Delta candidates are the pairs of occupancy gain and threshold

`(1, 0.05), (1, 0.1), (1, 0.2), (2, 0.05), (2, 0.1), (2, 0.2), (4, 0.05), (4, 0.1), (4, 0.2)`

with the threshold in g. That is 9 candidates, 5 folds, 45 fits, and 1,080
optimizer steps. The delta search is three times the trajectory search
because the baseline calibrates both the network-side gain and the event
threshold. The comparison does not claim matched tuning effort. The larger
delta search can favor the baseline. Both methods still use the same
six-class model, the same optimizer, the same fit subjects 2–24, the same
fit-window rule, and, once both are frozen, the same subject-1 windows.

The delta event rule is unchanged in form. For axis `a` in `{x, y, z}` and
sample `t = 1..127`, `delta = g[t, a] - g[t - 1, a]`. An event is emitted
when `abs(delta) >= δ`. The timestamp is `t`. The column is the ±2.5 g map
of `g[t, a]`. The row is 112. Polarity is the current ON value. Sample 0
emits no delta event. Each axis is one binary occupancy stream, X, Y, and
Z, fed to the same three-branch module.

## Representative fits and the seal on subject 1

After both candidate selections have finished, each method trains once on
the fit windows at its frozen setting. One pass, one step per window, the
same optimizer and seed rule. Subject 1 and subject 30 stay unencoded
through both calibrations and both fits.

Subject 1 is encoded only after both settings and both fitted models exist.
That pass scores the released windows of subject 1 for both methods.
Subject 30 remains sealed for a later final test or a specified LOSOCV
fold. Neither subject is a reason to change a gain, a threshold, a
schedule, the architecture, or these selection rules.

## Metrics

On the subject-1 windows, for each frozen method, log:

- Accuracy.
- Macro-F1, the unweighted mean of the six per-class F1 scores. If a class
  has no windows, report the missing class and do not publish a macro-F1.
- A 6×6 confusion matrix of counts, in activity-id order.
- Event counts per window, total and per stream, with the mean and
  quartiles by activity. The per-second count is `total / (128/50)`.
- Subject 1's accuracy and macro-F1, labeled as one validation subject.

The table compares the two encodings. A validation score is not a test
score. The within-subject overlap limitation is printed with the table.

## Limits

Batch size stays 1. One window is resident at a time. Process RSS stops
above 1,342,177,280 bytes. The clock and RSS are checked before and after
each window. A single window may overshoot. The next window does not start.
Caps are not raised.

| Stage | Optimizer steps | Wall-clock cap |
| --- | ---: | --- |
| Trajectory calibration | 360 | 30 minutes |
| Delta calibration | 1,080 | 60 minutes |
| Trajectory fit | at most 276 | 45 minutes |
| Delta fit | the same count as the trajectory fit | 45 minutes |
| Subject 1, both methods | 0 | 20 minutes |

A stopped stage is a partial run. It does not freeze a setting and it does
not open subject 1. A pass over all fit-role windows is outside this
experiment.

## Implementation sequence

1. **Split and selection.** Roles, earliest-window selection, the five
   calibration folds, the candidate lists, and the eligibility rule.
   Synthetic tests only. This stage is the one implemented with the
   corrected protocol.
2. **Both calibrations.** Trajectory, then delta. Freeze both winners, or
   stop on `no eligible candidate`.
3. **Both fits.** Trajectory, then delta, on subjects 2–24.
4. **Validation.** Encode subject 1 once per frozen method and write the
   metric table.
5. **LOSOCV, separate.** Only after stage 4 is reported. Each fold repeats
   this calibration rule on that fold's training subjects. The held-out
   subject, including subject 30 in its fold, is scored after that fold's
   settings are frozen.

Logs go to `outputs/results/`, which Git ignores. The encoder stays
unchanged.
