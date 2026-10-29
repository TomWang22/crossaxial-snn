# Stage-A held-out subject 6

Status: audited from the saved fold-6 score files, manifest, journal, and
checkpoints. The models were not rerun. This is one completed outer fold of
the 28-fold post-validation subject-held-out protocol. It is not
conventional leave-one-subject-out cross-validation. Conventional LOSOCV
would train on the other 29 people, including subjects 1 and 30. This fold
held out subject 6, calibrated on subjects 25–29, and fit on subjects 2–5
and 7–24. Subjects 1 and 30 stayed unencoded. Folds 7–29 have not started.

The 325 scored windows are the released subject-6 windows, loader rows 990
through 1314. Official UCI HAR windows overlap by 50%, so these rows are
not independent trials.

## Score audit

`outputs/results/stage_a/fold_06/trajectory_score.json` and
`delta_score.json` each contain 325 per-window rows. Both files use the
same ordered row indices and the same true labels. Every stored label
matches the official activity file at that loader index, and every row
belongs to subject 6 in the subject file. The two files together are the
650 outer-score rows. Both official score objects record zero optimizer
steps and `metrics_are_complete: true`.

Rebuilding the 6×6 counts reproduces both stored confusion matrices.
Accuracy, the six per-class F1 scores, and macro-F1 match the stored
values exactly. Integer raw-event totals, per-stream totals, and neural
spike totals match exactly. Per-activity linear quartiles match NumPy's
linear quantile of the saved per-window totals.

Support is WALKING 57, WALKING_UPSTAIRS 51, WALKING_DOWNSTAIRS 48,
SITTING 55, STANDING 57, and LAYING 57.

| | Trajectory | Delta |
| --- | ---: | ---: |
| Correct windows | 185/325 | 114/325 |
| Accuracy | 0.5692307692307692 | 0.3507692307692308 |
| Macro-F1 | 0.5263233509549065 | 0.2316348415169449 |
| Total raw encoder events | 331,148 | 30,541 |
| Mean raw events per window | 1018.9169230769231 | 93.9723076923077 |
| Raw events per second | 398.0144230769231 | 36.70793269230769 |
| Total neural SNN output spikes | 117,377 | 19,368 |
| Optimizer steps while scoring | 0 | 0 |

The trajectory raw-event total is `331148 / 30541 = 10.842735994237255`
times the delta total. The per-window means have the same ratio.
Trajectory accuracy is 71 windows higher. Neural spike totals are
separate: 117,377 trajectory spikes and 19,368 delta spikes. They are not
encoder events.

Per-stream raw event totals are XY 124,762, YZ 95,804, and XZ 110,582 for
trajectory, and X 12,761, Y 11,111, and Z 6,669 for delta. Each method's
stream totals sum to its raw total.

## Confusion matrices

Rows are the true activity. Columns are the prediction. Order is WALKING,
WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, LAYING.

Trajectory:

| True \ predicted | WALKING | UP | DOWN | SITTING | STANDING | LAYING |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WALKING | 30 | 0 | 27 | 0 | 0 | 0 |
| UP | 14 | 12 | 25 | 0 | 0 | 0 |
| DOWN | 2 | 0 | 46 | 0 | 0 | 0 |
| SITTING | 1 | 12 | 5 | 5 | 4 | 28 |
| STANDING | 1 | 11 | 0 | 0 | 45 | 0 |
| LAYING | 0 | 0 | 0 | 9 | 1 | 47 |

Delta:

| True \ predicted | WALKING | UP | DOWN | SITTING | STANDING | LAYING |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WALKING | 14 | 0 | 43 | 0 | 0 | 0 |
| UP | 32 | 1 | 18 | 0 | 0 | 0 |
| DOWN | 4 | 0 | 44 | 0 | 0 | 0 |
| SITTING | 2 | 0 | 1 | 1 | 0 | 51 |
| STANDING | 4 | 2 | 1 | 0 | 0 | 50 |
| LAYING | 0 | 1 | 2 | 0 | 0 | 54 |

Precision is true positives divided by predicted count. Recall is true
positives divided by support. F1 is `2 tp / (2 tp + fp + fn)`. A class
with no predictions has undefined precision and F1 0. Macro-F1 is the
unweighted mean of the six F1 scores.

| Class | Trajectory precision | Trajectory recall | Trajectory F1 | Delta precision | Delta recall | Delta F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WALKING | 0.625 | 0.5263157894736842 | 0.5714285714285714 | 0.25 | 0.24561403508771928 | 0.24778761061946902 |
| WALKING_UPSTAIRS | 0.34285714285714286 | 0.23529411764705882 | 0.27906976744186046 | 0.25 | 0.0196078431372549 | 0.03636363636363636 |
| WALKING_DOWNSTAIRS | 0.44660194174757284 | 0.9583333333333334 | 0.609271523178808 | 0.4036697247706422 | 0.9166666666666666 | 0.5605095541401274 |
| SITTING | 0.35714285714285715 | 0.09090909090909091 | 0.14492753623188406 | 1.0 | 0.01818181818181818 | 0.03571428571428571 |
| STANDING | 0.9 | 0.7894736842105263 | 0.8411214953271028 | undefined | 0.0 | 0.0 |
| LAYING | 0.6266666666666667 | 0.8245614035087719 | 0.7121212121212122 | 0.34838709677419355 | 0.9473684210526315 | 0.5094339622641509 |

Delta predicted STANDING zero times. All 57 STANDING windows were predicted
as some other activity, 50 of them as LAYING. Delta predicted SITTING once,
and that one prediction was correct. Those are separate facts. Fifty-one of
55 SITTING windows were predicted LAYING. Subject 6 does not establish a
cause. SITTING and STANDING remain low-event under delta: mean raw events
per window are 1.1636363636363636 and 1.2280701754385965, and both
activities have linear quartiles 0, 0, and 0.

Activity means of raw events per window, in the activity order above, are
1786.5263157894738, 1757.5882352941176, 2429.5625, 139.14545454545456,
122.45614035087719, and 147.8421052631579 for trajectory. The delta means
are 179.33333333333334, 185.84313725490196, 220.0625, 1.1636363636363636,
1.2280701754385965, and 2.526315789473684. The stored linear quartiles
match the recomputation for every activity. In the same activity order, the
trajectory quartiles are (1643, 1801, 1925), (1627.5, 1742, 1852),
(2189.5, 2438.5, 2606.5), (97.5, 134, 156), (74, 106, 143), and
(92, 119, 147). The delta quartiles are (156, 177, 201), (168.5, 186, 203),
(201.5, 217, 237.25), (0, 0, 0), (0, 0, 0), and (0, 0, 0).

## Calibration

The fold-6 manifest holds its own 3 trajectory candidates and 9 delta
candidates, in the prespecified order. These records are not the earlier
folds' objects. Each candidate has five subject losses and five SNN spike
totals, for inner subjects 25–29 in that order. Eligibility is finite loss
and a spike count above zero on every inner subject. The stored aggregate
is the unweighted mean of the five losses when eligible, and null
otherwise. That recomputation matches every stored flag and mean.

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
produced no SNN spikes. Each calibration subject is the inner score subject
once per candidate, and the recorded parameter updates are six windows on
each of the other four.

The eligible means match folds 2–5 because those folds calibrate the same
five subjects. The winners were still taken from fold 6's candidate
records. The fold-6 checkpoint state hashes differ from the fold-2, fold-3,
fold-4, and fold-5 hashes. That establishes that the saved weights are
different tensors. It does not by itself establish that the fits were
trained separately. The evidence for independent fitting is this fold's own
journal, which records 264 optimizer steps for each method after its own
calibration, and the fit roster stored with those steps: subjects 2–5 and
7–24. The searches were not matched: trajectory used 360 optimizer steps
and a 30-minute cap, and delta used 1,080 optimizer steps and a 60-minute
cap. The larger delta search can favor the baseline.

## Representative fits and roles

Each method records 264 optimizer steps. The encoded-subject trace contains
650 subject-6 encodings, the two scoring passes over 325 windows, and 24
encodings for each of subjects 2–5 and 7–24, the two-method K=2 fit
budget. Those subject-6 encodings are the final 650 entries. Subjects
25–29 each have 360 encodings, the calibration budget. Subject 6 is absent
from the inner parameter-update lists. The 60 inner holds score subjects
25–29 and update the other four, six windows each.

The journal and manifest do not contain representative-fit training
losses. The planned representative-fit JSON files were not written. Those
losses are not recorded. They were not reconstructed.

The official loader used for fold 6 reads the full total-acceleration
files, including subjects 1 and 30, so the released loader row indices stay
aligned. A guard around that array rejected an integer read of a subject-1
or subject-30 acceleration row. The guard is not itself a saved artifact.
The saved encoded-subject trace, inner-update lists, and score rows contain
subjects 1 and 30 zero times. This audit checked row membership from the
official subject and activity id files and did not read acceleration.

## Integrity

The append-only journal has no torn line. The kinds are 1,968
`optimizer_step` rows, 360 `inner_score` rows, and 650 `outer_score` rows.
Completed optimizer steps are 1 through 1968 once, in order. The four
stages are contiguous: trajectory calibration 360, delta calibration
1,080, trajectory fit 264, and delta fit 264. The manifest agrees at
1,968 steps. Journal outer-score rows match the completed score files on
row index, label, prediction, raw counts, and neural spikes. The journal
lines remain `metrics_are_complete: false` because the journal is
append-only. Each outer-score key appears once.

Both checkpoints reload. Their state-dict hashes match the manifest:

| Method | State-dict SHA-256 | File SHA-256 |
| --- | --- | --- |
| Trajectory | `d1238b9b72b040493ba43649dda02c3a8bea39ba673b5e2e034b3dd203d154e7` | `bce42e310f9fe134ee12bc0a1abed1ee154f2c31fa2562a833eb225900ca86c2` |
| Delta | `8795219c728c6def150c50d58bb77803953e32415f59176378d2bbd85f40ff37` | `43a71357070fb1e6750a4a3bf2cbac7baa9bcce29163624619ffa6bbab4fea4a` |

Paths are `outputs/checkpoints/stage_a/fold_06/trajectory.pt` and
`outputs/checkpoints/stage_a/fold_06/delta.pt`. Fold 6 is `complete` in
the manifest. `fold_06/claim.lock` remains, and `claim.json` still says
`attempted` and `restartable: false` because that file was written at
claim time. The terminal status is the manifest.

Folds 2–5 remain `complete`. Their previously recorded checkpoint
file-byte hashes still match. Every file in those fold result and
checkpoint directories is older than the fold-6 claim. Their claim locks
still read `held_out=2` through `held_out=5`. Folds 7–29 are `not-started`
and have no directories, claims, journals, or planned artifacts.

## Time and memory

Durable stage clocks for fold 6 are 517.5172262080014 s for trajectory
calibration, 3518.617223583162 s for delta calibration, 314.3820805000141 s
for the trajectory fit, and 281.211150707677 s for the delta fit. Peak RSS
in those records is 601,948,160 bytes. The later stages stay at that
high-water mark, below 1,342,177,280. Delta calibration finished
81.38277641683817 s before its 3600 s cap. No stage clock reached its cap.

The same 1,080 delta-calibration steps took 1536.0619274592027 s on fold
2, 2861.1726817497984 s on fold 3, 931.581373333931 s on fold 4, and
2317.1603595409542 s on fold 5. The journals record these durations. They
do not identify a cause for the differences. The time and memory caps were
not changed.

## Preliminary five-subject summary

This section is a preliminary description of the five completed folds. It
is not the published Stage-A campaign mean, and it is not a result over
28 subjects. Subjects 2, 3, 4, 5, and 6 have equal weight. The denominator
is 5 completed folds out of 28 planned folds, for both accuracy and
macro-F1. It does not pool windows across subjects, and it does not include
subject 1. Subject 1 remains the completed validation subject and is
outside Stage A. Incomplete folds contribute nothing. Folds 7–29 have not
entered this average.

Fold 6's saved accuracy, macro-F1, and raw-event total were recomputed from
its per-window rows before these means were taken. Each mean is the
unweighted average of the five stored subject values.

| | Trajectory | Delta |
| --- | ---: | ---: |
| Mean accuracy, n=5 of 28 | 0.5454966575910427 | 0.36273071803008045 |
| Mean macro-F1, n=5 of 28 | 0.48728756064134665 | 0.2392833006106528 |
| Mean raw events per window | 897.5318640011117 | 86.77348599448268 |
| Mean events per second | 350.59838437543425 | 33.89589296659479 |

The paired subject-level difference, trajectory mean raw events minus
delta mean raw events, averages 810.7583780066291 across the five
subjects. All five subjects publish accuracy and macro-F1 because every
activity is present.

## Fold-7 readiness

The worker PID recorded in `campaign.lock` is 15529. That process is gone.
A non-blocking exclusive flock succeeded, and the probe closed its
descriptor without unlinking the file. The lock file remains. A later fold
still requires a new call to `reviewed_campaign_continuation`. This audit
did not make that call and did not start fold 7.

The frozen fold-7 roster holds out subject 7, calibrates subjects 25–29,
and fits subjects 2–6 and 8–24, 22 subjects. The budgets are 360
trajectory steps in 30 minutes, 1,080 delta steps in 60 minutes, 264
representative steps and 45 minutes for each method, 20 minutes and zero
optimizer steps for both scoring methods together, and an RSS limit of
1,342,177,280 bytes. The candidate lists remain gains 1, 2, and 4, and the
nine original gain–threshold pairs. No fold-7 artifact is present. The
claim locks for folds 2–6 remain intact. The planner still rejects
subjects 1 and 30.
