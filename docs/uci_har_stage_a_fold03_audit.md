# Stage-A held-out subject 3

Status: audited from the saved fold-3 score files, manifest, journal, and
checkpoints. The models were not rerun. This is one completed outer fold of
the 28-fold post-validation subject-held-out protocol. It is not
conventional leave-one-subject-out cross-validation. Conventional LOSOCV
would train on the other 29 people, including subjects 1 and 30. This fold
held out subject 3, calibrated on subjects 25–29, and fit on subjects 2
and 4–24. Subjects 1 and 30 stayed unencoded. Folds 4–29 have not started.

The 341 scored windows are the released subject-3 windows, loader rows 347
through 687. Official UCI HAR windows overlap by 50%, so these rows are
not independent trials.

## Score audit

`outputs/results/stage_a/fold_03/trajectory_score.json` and
`delta_score.json` each contain 341 per-window rows. Both files use the
same ordered row indices and the same true labels. Every stored label
matches the official activity file at that loader index, and every row
belongs to subject 3 in the subject file. The two files together are the
682 outer-score rows. Both official score objects record zero optimizer
steps and `metrics_are_complete: true`.

Rebuilding the 6×6 counts reproduces both stored confusion matrices.
Accuracy, the six per-class F1 scores, and macro-F1 match the stored
values exactly. Integer raw-event totals, per-stream totals, and neural
spike totals match exactly. Per-activity linear quartiles match NumPy's
linear quantile of the saved per-window totals.

Support is WALKING 58, WALKING_UPSTAIRS 59, WALKING_DOWNSTAIRS 49,
SITTING 52, STANDING 61, and LAYING 62.

| | Trajectory | Delta |
| --- | ---: | ---: |
| Correct windows | 215/341 | 142/341 |
| Accuracy | 0.6304985337243402 | 0.41642228739002934 |
| Macro-F1 | 0.5703064875176024 | 0.2996779692866753 |
| Total raw encoder events | 274,334 | 27,497 |
| Mean raw events per window | 804.4985337243402 | 80.63636363636364 |
| Raw events per second | 314.2572397360704 | 31.498579545454547 |
| Total neural SNN output spikes | 96,096 | 18,666 |
| Optimizer steps while scoring | 0 | 0 |

The trajectory raw-event total is `274334 / 27497 = 9.97687` times the
delta total. The per-window means have the same ratio. Trajectory accuracy
is 73 windows higher. Neural spike totals are separate: 96,096 trajectory
spikes and 18,666 delta spikes. They are not encoder events.

Per-stream raw event totals are XY 104,359, YZ 80,673, and XZ 89,302 for
trajectory, and X 11,472, Y 10,181, and Z 5,844 for delta. Each method's
stream totals sum to its raw total.

## Confusion matrices

Rows are the true activity. Columns are the prediction. Order is WALKING,
WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, LAYING.

Trajectory:

| True \ predicted | WALKING | UP | DOWN | SITTING | STANDING | LAYING |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WALKING | 7 | 48 | 3 | 0 | 0 | 0 |
| UP | 5 | 54 | 0 | 0 | 0 | 0 |
| DOWN | 2 | 2 | 45 | 0 | 0 | 0 |
| SITTING | 11 | 0 | 0 | 3 | 2 | 36 |
| STANDING | 6 | 9 | 0 | 0 | 46 | 0 |
| LAYING | 0 | 0 | 0 | 2 | 0 | 60 |

Delta:

| True \ predicted | WALKING | UP | DOWN | SITTING | STANDING | LAYING |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WALKING | 56 | 2 | 0 | 0 | 0 | 0 |
| UP | 53 | 6 | 0 | 0 | 0 | 0 |
| DOWN | 30 | 2 | 17 | 0 | 0 | 0 |
| SITTING | 2 | 0 | 0 | 0 | 0 | 50 |
| STANDING | 1 | 4 | 3 | 0 | 1 | 52 |
| LAYING | 0 | 0 | 0 | 0 | 0 | 62 |

Precision is true positives divided by predicted count. Recall is true
positives divided by support. F1 is `2 tp / (2 tp + fp + fn)`. A class
with no predictions has undefined precision and F1 0. Macro-F1 is the
unweighted mean of the six F1 scores.

| Class | Trajectory precision | Trajectory recall | Trajectory F1 | Delta precision | Delta recall | Delta F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WALKING | 0.22580645161290322 | 0.1206896551724138 | 0.15730337078651685 | 0.39436619718309857 | 0.9655172413793104 | 0.56 |
| WALKING_UPSTAIRS | 0.4778761061946903 | 0.9152542372881356 | 0.627906976744186 | 0.42857142857142855 | 0.1016949152542373 | 0.1643835616438356 |
| WALKING_DOWNSTAIRS | 0.9375 | 0.9183673469387755 | 0.9278350515463918 | 0.85 | 0.3469387755102041 | 0.4927536231884058 |
| SITTING | 0.6 | 0.057692307692307696 | 0.10526315789473684 | undefined | 0.0 | 0.0 |
| STANDING | 0.9583333333333334 | 0.7540983606557377 | 0.8440366972477065 | 1.0 | 0.01639344262295082 | 0.03225806451612903 |
| LAYING | 0.625 | 0.967741935483871 | 0.759493670886076 | 0.3780487804878049 | 1.0 | 0.5486725663716814 |

Delta predicted SITTING zero times and STANDING once. Fifty of 52 SITTING
windows and 52 of 61 STANDING windows were predicted LAYING. All 62 LAYING
windows were predicted LAYING. The same stationary collapse appeared in
the audited subject-2 delta matrix, where SITTING and STANDING were also
predicted as LAYING and SITTING was never predicted. Subject 3 does not
establish a cause. SITTING and STANDING remain low-event under delta:
mean raw events per window are 1.3269230769230769 and 1.4098360655737705,
and both activities have linear quartiles 0, 0, and 0.

Activity means of raw events per window, in the activity order above, are
1594.103448275862, 1260.4406779661017, 1764.8163265306123,
107.86538461538461, 146.55737704918033, and 104.59677419354838 for
trajectory. The delta means are 171.75862068965517, 143.98305084745763,
181.12244897959184, 1.3269230769230769, 1.4098360655737705, and
0.16129032258064516. The stored linear quartiles match the recomputation
for every activity.

## Calibration

The fold-3 manifest holds its own 3 trajectory candidates and 9 delta
candidates, in the prespecified order. These records are not the fold-2
objects. Each candidate has five subject losses and five SNN spike totals.
Eligibility is finite loss and a spike count above zero on every inner
subject. The stored aggregate is the unweighted mean of the five losses
when eligible, and null otherwise. That recomputation matches every stored
flag and mean.

Trajectory means are 1.7871049324671424, 1.6525033593177796, and
1.6301386684179306 for gains 1, 2, and 4. All three were eligible. Their
held-out spike totals are 2, 4, 9, 13, and 14; 258, 324, 383, 394, and
396; and 1679, 2123, 2349, 2251, and 2457. Gain 4 wins by
0.022364690899848938, outside the 1e-5 earlier-candidate band.

The only eligible delta candidates are gain 4 at 0.05 g, mean
1.7210640827814738, spikes 87, 101, 131, 132, and 148, and gain 4 at
0.1 g, mean 1.7874134540557862, spikes 9, 8, 18, 15, and 21. The selected
pair wins by 0.0663493712743124, outside the tie band. The other seven
delta candidates are ineligible because at least one inner subject
produced no SNN spikes. The inner subjects are 25–29. Each is the inner
score subject once per candidate, and the recorded parameter updates are
the other four.

The eligible means match fold 2 because both folds calibrate the same five
subjects. The winners were still taken from fold 3's candidate records.
The fold-3 checkpoint state hashes differ from the fold-2 hashes. That
establishes that the saved weights are different tensors. It does not by
itself establish that the fits were trained separately. The evidence for
independent fitting is this fold's own journal, which records 264
optimizer steps for each method after its own calibration, and the fit
roster stored with those steps: subjects 2 and 4–24. The searches were not matched:
trajectory used 360 optimizer steps and a 30-minute cap, and delta used
1,080 optimizer steps and a 60-minute cap. The larger delta search can
favor the baseline.

## Representative fits and roles

Each method records 264 optimizer steps. The encoded-subject trace contains
682 subject-3 encodings, the two scoring passes over 341 windows, and 24
encodings for each of subjects 2 and 4–24, the two-method K=2 fit budget.
Subjects 25–29 each have 360 encodings, the calibration budget. Subject 3
is absent from the inner parameter-update lists. Subjects 1 and 30 occur
zero times in the encoded-subject trace and in those update lists.

The journal and manifest do not contain representative-fit training
losses. The planned representative-fit JSON files were not written. Those
losses are not recorded. They were not reconstructed.

## Integrity

The append-only journal has no torn line. The kinds are 1,968
`optimizer_step` rows, 360 `inner_score` rows, and 682 `outer_score` rows.
Completed optimizer steps are 1 through 1968 once, in order. The four
stages are contiguous: trajectory calibration 360, delta calibration
1,080, trajectory fit 264, and delta fit 264. The manifest agrees at
1,968 steps. Journal outer-score rows match the completed score files on
row index, label, prediction, raw counts, and neural spikes. The journal
lines remain `metrics_are_complete: false` because the journal is
append-only.

Both checkpoints reload. Their state-dict hashes match the manifest:

| Method | State-dict SHA-256 | File SHA-256 |
| --- | --- | --- |
| Trajectory | `3b5a89aeb4676e7e4b84963b93949d9bdd0358941db910ffd5a6f055ecc3e078` | `69f7f0375d2c430c48a9384e8707f806609cb2c4db1fded19c447b7bcf9f29ca` |
| Delta | `8c460efc0255ca25c5ac02a3654738555a3f7a64b0da8420f39cc7cf6b8b4dc2` | `0a9ad697ed18198933aaba6fe548c2978d45d51556dc976a79ad8041082edfde` |

Paths are `outputs/checkpoints/stage_a/fold_03/trajectory.pt` and
`outputs/checkpoints/stage_a/fold_03/delta.pt`. Fold 3 is `complete` in
the manifest. `fold_03/claim.lock` remains, and `claim.json` still says
`attempted` and `restartable: false` because that file was written at
claim time. The terminal status is the manifest.

Fold 2 remains `complete`. Its claim, journal, score files, and both
checkpoint file hashes match the hashes recorded before fold 3. Its
state-dict hashes are unchanged. Folds 4–29 are `not-started` and have no
directories, claims, journals, or planned artifacts.

## Time and memory

Durable stage clocks are 444.59260862506926 s for trajectory calibration,
2861.1726817497984 s for delta calibration, 337.0862067909911 s for the
trajectory fit, and 374.46810279088095 s for the delta fit. Peak RSS in
those records is 557,375,488 bytes on every stage, below 1,342,177,280.
The RSS value does not rise between the recorded blocks.

Delta calibration used the same 1,080 steps as fold 2, whose journal
clock for that stage is 1536.0619274592027 s. Fold 3 finished
738.8273182502016 s before its 3600 s cap. In the fold-3 journal, the
first 120 delta-calibration steps took 159.50443929200992 s and the last
120 took 370.47682741703466 s. Intermediate 120-step blocks vary, from
188.81134675024077 s to 400.46840854221955 s, so the slowdown is not a
single smooth curve. RSS stays at the same high-water mark while those
blocks get slower. The runner rewrites and fsyncs the whole manifest
after every optimizer step, and that manifest already contained fold 2's
completed per-window scores. The current manifest is 389,307 bytes. The
journal does not contain a finer profiler breakdown. The cap was not
changed.

## Preliminary two-subject summary

This section is a preliminary description of the two completed folds. It
is not the published Stage-A campaign mean, and it is not a result over
28 subjects. Subjects 2 and 3 have equal weight. The denominator is 2
completed folds out of 28 planned folds. It does not pool windows across
subjects, and it does not include subject 1. Subject 1 remains the
completed validation subject and is outside Stage A. Incomplete folds
contribute nothing. Folds 4–29 have not entered this average.

| | Trajectory | Delta |
| --- | ---: | ---: |
| Mean accuracy, n=2 of 28 | 0.6016731079217728 | 0.39860849468839216 |
| Mean macro-F1, n=2 of 28 | 0.5610272260848438 | 0.2839751817981418 |
| Mean raw events per window | 870.7856907032296 | 85.77844671884407 |
| Mean events per second | 340.1506604309491 | 33.50720574954846 |

The paired subject-level difference, trajectory mean raw events minus
delta mean raw events, averages 785.0072439843857 across the two
subjects. Both subjects publish accuracy and macro-F1 because every
activity is present.

## Continuation readiness

The worker PID recorded in `campaign.lock` is 11001. That process is
gone. A non-blocking exclusive flock succeeded, and the probe closed its
descriptor without unlinking the file. The lock file remains.
`continuation.json` is the earlier review that permitted fold 3. It does
not release the lock fold 3 created. A later fold still requires a new
call to `reviewed_campaign_continuation`. This audit did not make that
call and did not start fold 4.
