# Stage-A held-out subject 4

Status: audited from the saved fold-4 score files, manifest, journal, and
checkpoints. The models were not rerun. This is one completed outer fold of
the 28-fold post-validation subject-held-out protocol. It is not
conventional leave-one-subject-out cross-validation. Conventional LOSOCV
would train on the other 29 people, including subjects 1 and 30. This fold
held out subject 4, calibrated on subjects 25–29, and fit on subjects 2, 3,
and 5–24. Subjects 1 and 30 stayed unencoded. Folds 5–29 have not started.

The 317 scored windows are the released subject-4 windows, loader rows 7654
through 7970. Official UCI HAR windows overlap by 50%, so these rows are
not independent trials.

## Score audit

`outputs/results/stage_a/fold_04/trajectory_score.json` and
`delta_score.json` each contain 317 per-window rows. Both files use the
same ordered row indices and the same true labels. Every stored label
matches the official activity file at that loader index, and every row
belongs to subject 4 in the subject file. The two files together are the
634 outer-score rows. Both official score objects record zero optimizer
steps and `metrics_are_complete: true`.

Rebuilding the 6×6 counts reproduces both stored confusion matrices.
Accuracy, the six per-class F1 scores, and macro-F1 match the stored
values exactly. Integer raw-event totals, per-stream totals, and neural
spike totals match exactly. Per-activity linear quartiles match NumPy's
linear quantile of the saved per-window totals.

Support is WALKING 60, WALKING_UPSTAIRS 52, WALKING_DOWNSTAIRS 45,
SITTING 50, STANDING 56, and LAYING 54.

| | Trajectory | Delta |
| --- | ---: | ---: |
| Correct windows | 161/317 | 105/317 |
| Accuracy | 0.5078864353312302 | 0.3312302839116719 |
| Macro-F1 | 0.4291001771489576 | 0.2080774319095969 |
| Total raw encoder events | 250,839 | 24,258 |
| Mean raw events per window | 791.2902208201892 | 76.52365930599369 |
| Raw events per second | 309.09774250788644 | 29.892054416403784 |
| Total neural SNN output spikes | 86,352 | 15,900 |
| Optimizer steps while scoring | 0 | 0 |

The trajectory raw-event total is `250839 / 24258 = 10.340465001236705`
times the delta total. The per-window means have the same ratio.
Trajectory accuracy is 56 windows higher. Neural spike totals are
separate: 86,352 trajectory spikes and 15,900 delta spikes. They are not
encoder events.

Per-stream raw event totals are XY 98,055, YZ 68,727, and XZ 84,057 for
trajectory, and X 11,214, Y 9,171, and Z 3,873 for delta. Each method's
stream totals sum to its raw total.

## Confusion matrices

Rows are the true activity. Columns are the prediction. Order is WALKING,
WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, LAYING.

Trajectory:

| True \ predicted | WALKING | UP | DOWN | SITTING | STANDING | LAYING |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WALKING | 29 | 0 | 26 | 0 | 0 | 5 |
| UP | 35 | 0 | 17 | 0 | 0 | 0 |
| DOWN | 3 | 0 | 38 | 0 | 0 | 4 |
| SITTING | 0 | 0 | 0 | 2 | 0 | 48 |
| STANDING | 5 | 0 | 0 | 2 | 44 | 5 |
| LAYING | 0 | 0 | 0 | 6 | 0 | 48 |

Delta:

| True \ predicted | WALKING | UP | DOWN | SITTING | STANDING | LAYING |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WALKING | 10 | 0 | 50 | 0 | 0 | 0 |
| UP | 31 | 1 | 20 | 0 | 0 | 0 |
| DOWN | 0 | 0 | 45 | 0 | 0 | 0 |
| SITTING | 0 | 0 | 0 | 0 | 0 | 50 |
| STANDING | 1 | 0 | 2 | 0 | 0 | 53 |
| LAYING | 0 | 0 | 5 | 0 | 0 | 49 |

Precision is true positives divided by predicted count. Recall is true
positives divided by support. F1 is `2 tp / (2 tp + fp + fn)`. A class
with no predictions has undefined precision and F1 0. Macro-F1 is the
unweighted mean of the six F1 scores.

| Class | Trajectory precision | Trajectory recall | Trajectory F1 | Delta precision | Delta recall | Delta F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WALKING | 0.4027777777777778 | 0.48333333333333334 | 0.4393939393939394 | 0.23809523809523808 | 0.16666666666666666 | 0.19607843137254902 |
| WALKING_UPSTAIRS | undefined | 0.0 | 0.0 | 1.0 | 0.019230769230769232 | 0.03773584905660377 |
| WALKING_DOWNSTAIRS | 0.4691358024691358 | 0.8444444444444444 | 0.6031746031746031 | 0.36885245901639346 | 1.0 | 0.5389221556886228 |
| SITTING | 0.2 | 0.04 | 0.06666666666666667 | undefined | 0.0 | 0.0 |
| STANDING | 1.0 | 0.7857142857142857 | 0.88 | undefined | 0.0 | 0.0 |
| LAYING | 0.43636363636363634 | 0.8888888888888888 | 0.5853658536585366 | 0.3223684210526316 | 0.9074074074074074 | 0.47572815533980584 |

Trajectory predicted WALKING_UPSTAIRS zero times. All 52 of those windows
were predicted as WALKING (35) or WALKING_DOWNSTAIRS (17). Delta predicted
SITTING zero times and STANDING zero times. All 50 SITTING windows and 53
of 56 STANDING windows were predicted LAYING. Subject 4 does not establish
a cause. SITTING and STANDING remain low-event under delta: mean raw
events per window are 0.6 and 0.8571428571428571, and both activities have
linear quartiles 0, 0, and 0.

Activity means of raw events per window, in the activity order above, are
1412.9166666666667, 1339.3653846153845, 1713.2222222222222, 115.9,
129.57142857142858, and 116.12962962962963 for trajectory. The delta means
are 139.76666666666668, 149.32692307692307, 175.82222222222222, 0.6,
0.8571428571428571, and 2.1666666666666665. The stored linear quartiles
match the recomputation for every activity. In the same activity order, the
trajectory quartiles are (1334, 1387, 1488.5), (1242, 1360.5, 1486.75),
(1489, 1728, 1951), (75.75, 102, 135), (81.25, 110.5, 173.75), and
(69.5, 89, 108.75). The delta quartiles are (132, 139, 147.5),
(135.25, 156.5, 168), (160, 175, 193), (0, 0, 0), (0, 0, 0), and
(0, 0, 0).

## Calibration

The fold-4 manifest holds its own 3 trajectory candidates and 9 delta
candidates, in the prespecified order. These records are not the fold-2 or
fold-3 objects. Each candidate has five subject losses and five SNN spike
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

The eligible means match folds 2 and 3 because those folds calibrate the
same five subjects. The winners were still taken from fold 4's candidate
records. The fold-4 checkpoint state hashes differ from the fold-2 and
fold-3 hashes. That establishes that the saved weights are different
tensors. It does not by itself establish that the fits were trained
separately. The evidence for independent fitting is this fold's own
journal, which records 264 optimizer steps for each method after its own
calibration, and the fit roster stored with those steps: subjects 2, 3,
and 5–24. The searches were not matched: trajectory used 360 optimizer
steps and a 30-minute cap, and delta used 1,080 optimizer steps and a
60-minute cap. The larger delta search can favor the baseline.

## Representative fits and roles

Each method records 264 optimizer steps. The encoded-subject trace contains
634 subject-4 encodings, the two scoring passes over 317 windows, and 24
encodings for each of subjects 2, 3, and 5–24, the two-method K=2 fit
budget. Those subject-4 encodings are the final 634 entries. Subjects
25–29 each have 360 encodings, the calibration budget. Subject 4 is absent
from the inner parameter-update lists. The 60 inner holds score subjects
25–29 and update the other four, six windows each.

The journal and manifest do not contain representative-fit training
losses. The planned representative-fit JSON files were not written. Those
losses are not recorded. They were not reconstructed.

The official loader used for fold 4 reads the full total-acceleration
files, including subjects 1 and 30, so the released loader row indices stay
aligned. A guard around that array rejected an integer read of a subject-1
or subject-30 acceleration row. The guard is not itself a saved artifact.
The saved encoded-subject trace, inner-update lists, and score rows contain
subjects 1 and 30 zero times. This audit checked row membership from the
official subject and activity id files and did not read acceleration.

## Integrity

The append-only journal has no torn line. The kinds are 1,968
`optimizer_step` rows, 360 `inner_score` rows, and 634 `outer_score` rows.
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
| Trajectory | `1286bb377a2880e9310a1c962fef11105da4af32f4c8789a55b56ae4b8d09f14` | `8ea685671b61671213a3e9240761f328b1c391ef26180cbfb98f2b5d68260825` |
| Delta | `6cd014dede7a5f8c668a369e9e50d17ae91a6a0d3c0f911cfd028076ebd39bea` | `7597d9b518a17607768ed5a6be4faaa2c997925c03a7e1aaf6b1cad21168643d` |

Paths are `outputs/checkpoints/stage_a/fold_04/trajectory.pt` and
`outputs/checkpoints/stage_a/fold_04/delta.pt`. Fold 4 is `complete` in
the manifest. `fold_04/claim.lock` remains, and `claim.json` still says
`attempted` and `restartable: false` because that file was written at
claim time. The terminal status is the manifest.

Folds 2 and 3 remain `complete`. Their previously recorded checkpoint
state-dict hashes and file-byte hashes still match, as do fold 2's journal,
score files, and claim files. Every file in the fold-2 and fold-3 result
and checkpoint directories is older than the fold-4 claim. Their claim
locks still read `held_out=2` and `held_out=3`. Folds 5–29 are
`not-started` and have no directories, claims, journals, or planned
artifacts.

## Time and memory

Durable stage clocks for fold 4 are 287.53439862513915 s for trajectory
calibration, 931.581373333931 s for delta calibration, 199.4473503329791 s
for the trajectory fit, and 196.17724479082972 s for the delta fit. These
are the reported 287.534, 931.581, 199.447, and 196.177 seconds at three
decimal places. Peak RSS in those records is 619,401,216 bytes. Trajectory
calibration is the stage that reached that high-water mark. The later
stages stay at the same recorded value, below 1,342,177,280. Delta
calibration finished 2668.418626666069 s before its 3600 s cap.

The same 1,080 delta-calibration steps took 1536.0619274592027 s on fold 2
and 2861.1726817497984 s on fold 3. The other stage clocks, in fold order
2, 3, and 4, are 383.0546873747371 s, 444.59260862506926 s, and
287.53439862513915 s for trajectory calibration; 330.19950191676617 s,
337.0862067909911 s, and 199.4473503329791 s for the trajectory fit; and
322.376265166793 s, 374.46810279088095 s, and 196.17724479082972 s for the
delta fit. Peak RSS was 590,270,464 bytes on fold 2 and 557,375,488 bytes
on fold 3. The journals record these durations. They do not identify a
cause for the differences. The time and memory caps were not changed.

## Preliminary three-subject summary

This section is a preliminary description of the three completed folds. It
is not the published Stage-A campaign mean, and it is not a result over
28 subjects. Subjects 2, 3, and 4 have equal weight. The denominator is 3
completed folds out of 28 planned folds, for both accuracy and macro-F1.
It does not pool windows across subjects, and it does not include subject
1. Subject 1 remains the completed validation subject and is outside Stage
A. Incomplete folds contribute nothing. Folds 5–29 have not entered this
average.

| | Trajectory | Delta |
| --- | ---: | ---: |
| Mean accuracy, n=3 of 28 | 0.5704108837249252 | 0.3761490910961521 |
| Mean macro-F1, n=3 of 28 | 0.517051543106215 | 0.2586759318352935 |
| Mean raw events per window | 844.2872007422162 | 82.69351758122728 |
| Mean events per second | 329.7996877899282 | 32.3021553051669 |

The paired subject-level difference, trajectory mean raw events minus
delta mean raw events, averages 761.5936831609889 across the three
subjects. All three subjects publish accuracy and macro-F1 because every
activity is present.

## Fold-5 readiness

The worker PID recorded in `campaign.lock` is 31173. That process is gone.
A non-blocking exclusive flock succeeded, and the probe closed its
descriptor without unlinking the file. The lock file remains. A later fold
still requires a new call to `reviewed_campaign_continuation`. This audit
did not make that call and did not start fold 5.

The frozen fold-5 roster holds out subject 5, calibrates subjects 25–29,
and fits subjects 2, 3, 4, and 6–24, 22 subjects. The budgets are 360
trajectory steps in 30 minutes, 1,080 delta steps in 60 minutes, 264
representative steps and 45 minutes for each method, 20 minutes and zero
optimizer steps for both scoring methods together, and an RSS limit of
1,342,177,280 bytes. The candidate lists remain gains 1, 2, and 4, and the
nine original gain–threshold pairs. No fold-5 artifact is present. The
claim locks for folds 2, 3, and 4 remain intact. The planner still rejects
subjects 1 and 30.
