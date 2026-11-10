# Stage-A held-out subject 5

Status: audited from the saved fold-5 score files, manifest, journal, and
checkpoints. The models were not rerun. This is one completed outer fold of
the 28-fold post-validation subject-held-out protocol. It is not
conventional leave-one-subject-out cross-validation. Conventional LOSOCV
would train on the other 29 people, including subjects 1 and 30. This fold
held out subject 5, calibrated on subjects 25–29, and fit on subjects 2, 3,
4, and 6–24. Subjects 1 and 30 stayed unencoded. Folds 6–29 have not
started.

The 302 scored windows are the released subject-5 windows, loader rows 688
through 989. Official UCI HAR windows overlap by 50%, so these rows are
not independent trials.

## Score audit

`outputs/results/stage_a/fold_05/trajectory_score.json` and
`delta_score.json` each contain 302 per-window rows. Both files use the
same ordered row indices and the same true labels. Every stored label
matches the official activity file at that loader index, and every row
belongs to subject 5 in the subject file. The two files together are the
604 outer-score rows. Both official score objects record zero optimizer
steps and `metrics_are_complete: true`.

Rebuilding the 6×6 counts reproduces both stored confusion matrices.
Accuracy, the six per-class F1 scores, and macro-F1 match the stored
values exactly. Integer raw-event totals, per-stream totals, and neural
spike totals match exactly. Per-activity linear quartiles match NumPy's
linear quantile of the saved per-window totals.

Support is WALKING 56, WALKING_UPSTAIRS 47, WALKING_DOWNSTAIRS 47,
SITTING 44, STANDING 56, and LAYING 52.

| | Trajectory | Delta |
| --- | ---: | ---: |
| Correct windows | 135/302 | 101/302 |
| Accuracy | 0.4470198675496689 | 0.3344370860927152 |
| Macro-F1 | 0.3589598229331819 | 0.18875386603043864 |
| Total raw encoder events | 282,636 | 27,728 |
| Mean raw events per window | 935.8807947019867 | 91.81456953642385 |
| Raw events per second | 365.57843543046357 | 35.86506622516556 |
| Total neural SNN output spikes | 96,043 | 17,603 |
| Optimizer steps while scoring | 0 | 0 |

The trajectory raw-event total is `282636 / 27728 = 10.193162146566648`
times the delta total. The per-window means have the same ratio.
Trajectory accuracy is 34 windows higher. Neural spike totals are
separate: 96,043 trajectory spikes and 17,603 delta spikes. They are not
encoder events.

Per-stream raw event totals are XY 109,716, YZ 78,230, and XZ 94,690 for
trajectory, and X 12,136, Y 9,955, and Z 5,637 for delta. Each method's
stream totals sum to its raw total.

## Confusion matrices

Rows are the true activity. Columns are the prediction. Order is WALKING,
WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, LAYING.

Trajectory:

| True \ predicted | WALKING | UP | DOWN | SITTING | STANDING | LAYING |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WALKING | 31 | 0 | 25 | 0 | 0 | 0 |
| UP | 31 | 0 | 16 | 0 | 0 | 0 |
| DOWN | 4 | 0 | 43 | 0 | 0 | 0 |
| SITTING | 3 | 0 | 0 | 3 | 7 | 31 |
| STANDING | 1 | 0 | 0 | 6 | 14 | 35 |
| LAYING | 0 | 0 | 0 | 8 | 0 | 44 |

Delta:

| True \ predicted | WALKING | UP | DOWN | SITTING | STANDING | LAYING |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WALKING | 1 | 0 | 55 | 0 | 0 | 0 |
| UP | 27 | 0 | 20 | 0 | 0 | 0 |
| DOWN | 0 | 0 | 47 | 0 | 0 | 0 |
| SITTING | 0 | 0 | 0 | 0 | 0 | 44 |
| STANDING | 0 | 2 | 0 | 0 | 1 | 53 |
| LAYING | 0 | 0 | 0 | 0 | 0 | 52 |

Precision is true positives divided by predicted count. Recall is true
positives divided by support. F1 is `2 tp / (2 tp + fp + fn)`. A class
with no predictions has undefined precision and F1 0. Macro-F1 is the
unweighted mean of the six F1 scores.

| Class | Trajectory precision | Trajectory recall | Trajectory F1 | Delta precision | Delta recall | Delta F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WALKING | 0.44285714285714284 | 0.5535714285714286 | 0.49206349206349204 | 0.03571428571428571 | 0.017857142857142856 | 0.023809523809523808 |
| WALKING_UPSTAIRS | undefined | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| WALKING_DOWNSTAIRS | 0.5119047619047619 | 0.9148936170212766 | 0.6564885496183206 | 0.38524590163934425 | 1.0 | 0.5562130177514792 |
| SITTING | 0.17647058823529413 | 0.06818181818181818 | 0.09836065573770492 | undefined | 0.0 | 0.0 |
| STANDING | 0.6666666666666666 | 0.25 | 0.36363636363636365 | 1.0 | 0.017857142857142856 | 0.03508771929824561 |
| LAYING | 0.4 | 0.8461538461538461 | 0.5432098765432098 | 0.348993288590604 | 1.0 | 0.5174129353233831 |

Trajectory predicted WALKING_UPSTAIRS zero times. All 47 of those windows
were predicted as WALKING (31) or WALKING_DOWNSTAIRS (16). Delta predicted
SITTING zero times. All 44 SITTING windows were predicted LAYING. Delta
predicted STANDING once, and 53 of 56 STANDING windows were predicted
LAYING. Delta also predicted WALKING_UPSTAIRS twice, both times for
STANDING windows, so that class has precision 0, recall 0, and F1 0.
Subject 5 does not establish a cause. SITTING and STANDING remain
low-event under delta: mean raw events per window are 0.20454545454545456
and 0.9285714285714286, and both activities have linear quartiles 0, 0,
and 0.

Activity means of raw events per window, in the activity order above, are
1585.0714285714287, 1670.063829787234, 2068.6170212765956,
128.9318181818182, 145.83928571428572, and 82.96153846153847 for
trajectory. The delta means are 169.76785714285714, 187.4468085106383,
198.74468085106383, 0.20454545454545456, 0.9285714285714286, and
0.17307692307692307. The stored linear quartiles match the recomputation
for every activity. In the same activity order, the trajectory quartiles
are (1419.5, 1577, 1762), (1558.5, 1687, 1794.5), (1834, 2023, 2328.5),
(97.75, 113.5, 153.5), (103.75, 127.5, 165.75), and (49.5, 79, 98.25).
The delta quartiles are (152.75, 170, 191.75), (179.5, 191, 199),
(184, 198, 215), (0, 0, 0), (0, 0, 0), and (0, 0, 0).

## Calibration

The fold-5 manifest holds its own 3 trajectory candidates and 9 delta
candidates, in the prespecified order. These records are not the fold-2,
fold-3, or fold-4 objects. Each candidate has five subject losses and five
SNN spike totals, for inner subjects 25–29 in that order. Eligibility is
finite loss and a spike count above zero on every inner subject. The
stored aggregate is the unweighted mean of the five losses when eligible,
and null otherwise. That recomputation matches every stored flag and mean.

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

The eligible means match folds 2–4 because those folds calibrate the same
five subjects. The winners were still taken from fold 5's candidate
records. The fold-5 checkpoint state hashes differ from the fold-2, fold-3,
and fold-4 hashes. That establishes that the saved weights are different
tensors. It does not by itself establish that the fits were trained
separately. The evidence for independent fitting is this fold's own
journal, which records 264 optimizer steps for each method after its own
calibration, and the fit roster stored with those steps: subjects 2, 3, 4,
and 6–24. The searches were not matched: trajectory used 360 optimizer
steps and a 30-minute cap, and delta used 1,080 optimizer steps and a
60-minute cap. The larger delta search can favor the baseline.

## Representative fits and roles

Each method records 264 optimizer steps. The encoded-subject trace contains
604 subject-5 encodings, the two scoring passes over 302 windows, and 24
encodings for each of subjects 2, 3, 4, and 6–24, the two-method K=2 fit
budget. Those subject-5 encodings are the final 604 entries. Subjects
25–29 each have 360 encodings, the calibration budget. Subject 5 is absent
from the inner parameter-update lists. The 60 inner holds score subjects
25–29 and update the other four, six windows each.

The journal and manifest do not contain representative-fit training
losses. The planned representative-fit JSON files were not written. Those
losses are not recorded. They were not reconstructed.

The official loader used for fold 5 reads the full total-acceleration
files, including subjects 1 and 30, so the released loader row indices stay
aligned. A guard around that array rejected an integer read of a subject-1
or subject-30 acceleration row. The guard is not itself a saved artifact.
The saved encoded-subject trace, inner-update lists, and score rows contain
subjects 1 and 30 zero times. This audit checked row membership from the
official subject and activity id files and did not read acceleration.

## Integrity

The append-only journal has no torn line. The kinds are 1,968
`optimizer_step` rows, 360 `inner_score` rows, and 604 `outer_score` rows.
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
| Trajectory | `d93c72463defcd0863d12d83b5fff488736af7dae11afeb47d448e1f6930d2f8` | `682ba0690804882eea46c90c16cf95a03381e506a6debd0bfba0c0f235a22a57` |
| Delta | `d1199cfddb3f05122b11ed505ba610f33c2b4e3a3d06545f6aefa52b467a08f1` | `20e736657be0d3f4eb0d1753f16f763fb9ea4bd8d08d59958b096d4cbc50064c` |

Paths are `outputs/checkpoints/stage_a/fold_05/trajectory.pt` and
`outputs/checkpoints/stage_a/fold_05/delta.pt`. Fold 5 is `complete` in
the manifest. `fold_05/claim.lock` remains, and `claim.json` still says
`attempted` and `restartable: false` because that file was written at
claim time. The terminal status is the manifest.

Folds 2, 3, and 4 remain `complete`. Their previously recorded checkpoint
file-byte hashes still match, as does fold 2's journal hash. Every file in
the fold-2, fold-3, and fold-4 result and checkpoint directories is older
than the fold-5 claim. Their claim locks still read `held_out=2`,
`held_out=3`, and `held_out=4`. Folds 6–29 are `not-started` and have no
directories, claims, journals, or planned artifacts.

## Time and memory

Durable stage clocks for fold 5 are 590.0846352078952 s for trajectory
calibration, 2317.1603595409542 s for delta calibration, 614.6433527502231 s
for the trajectory fit, and 353.80962283397093 s for the delta fit. Peak
RSS in those records is 570,093,568 bytes. Trajectory calibration is the
stage that reached that high-water mark. The later stages stay at the same
recorded value, below 1,342,177,280. Delta calibration finished
1282.8396404590458 s before its 3600 s cap. No stage clock reached its
cap.

The same 1,080 delta-calibration steps took 1536.0619274592027 s on fold
2, 2861.1726817497984 s on fold 3, and 931.581373333931 s on fold 4. The
journals record these durations. They do not identify a cause for the
differences. The time and memory caps were not changed.

## Preliminary four-subject summary

This section is a preliminary description of the four completed folds. It
is not the published Stage-A campaign mean, and it is not a result over
28 subjects. Subjects 2, 3, 4, and 5 have equal weight. The denominator is
4 completed folds out of 28 planned folds, for both accuracy and macro-F1.
It does not pool windows across subjects, and it does not include subject
1. Subject 1 remains the completed validation subject and is outside Stage
A. Incomplete folds contribute nothing. Folds 6–29 have not entered this
average.

The trajectory macro-F1 below is the unweighted mean of the four stored
subject macro-F1 values, `0.47752861306295674`.

| | Trajectory | Delta |
| --- | ---: | ---: |
| Mean accuracy, n=4 of 28 | 0.5395631296811112 | 0.3657210898452929 |
| Mean macro-F1, n=4 of 28 | 0.47752861306295674 | 0.2411954153840798 |
| Mean raw events per window | 867.1855992321589 | 84.97378057002642 |
| Mean events per second | 338.74437470006205 | 33.19288303516657 |

The paired subject-level difference, trajectory mean raw events minus
delta mean raw events, averages 782.2118186621324 across the four
subjects. All four subjects publish accuracy and macro-F1 because every
activity is present.

## Fold-6 readiness

The worker PID recorded in `campaign.lock` is 97536. That process is gone.
A non-blocking exclusive flock succeeded, and the probe closed its
descriptor without unlinking the file. The lock file remains. A later fold
still requires a new call to `reviewed_campaign_continuation`. This audit
did not make that call and did not start fold 6.

The frozen fold-6 roster holds out subject 6, calibrates subjects 25–29,
and fits subjects 2–5 and 7–24, 22 subjects. The budgets are 360
trajectory steps in 30 minutes, 1,080 delta steps in 60 minutes, 264
representative steps and 45 minutes for each method, 20 minutes and zero
optimizer steps for both scoring methods together, and an RSS limit of
1,342,177,280 bytes. The candidate lists remain gains 1, 2, and 4, and the
nine original gain–threshold pairs. No fold-6 artifact is present. The
claim locks for folds 2, 3, 4, and 5 remain intact. The planner still
rejects subjects 1 and 30.
