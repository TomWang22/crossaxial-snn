# Stage-A held-out subject 2

Status: audited from the saved fold-2 score files, manifest, journal, and
checkpoints. The models were not rerun. This is one completed outer fold of
the 28-fold post-validation subject-held-out protocol. It is not
conventional leave-one-subject-out cross-validation. Conventional LOSOCV
would train on the other 29 people, including subjects 1 and 30. This fold
held out subject 2, calibrated on subjects 25–29, and fit on subjects 3–24.
Subjects 1 and 30 stayed unencoded. Folds 3–29 have not started.

The 302 scored windows are the released subject-2 windows. Official UCI HAR
windows overlap by 50%, so these rows are not independent trials.

## Score audit

`outputs/results/stage_a/fold_02/trajectory_score.json` and
`delta_score.json` each contain 302 per-window rows. The row indices are
the loader rows 7352 through 7653, each once, in that order. Both files use
that same sequence. Every stored label matches `y_train.txt` and
`y_test.txt` at the same loader index, and every one of those rows belongs
to subject 2 in the subject files. The two files together are the 604
outer-score rows. Both official score objects record zero optimizer steps
and `metrics_are_complete: true`.

Rebuilding the 6×6 counts from the saved predictions reproduces both stored
confusion matrices. Accuracy, the six per-class F1 scores, and macro-F1
match the stored values exactly. Integer raw-event totals, per-stream
totals, and neural spike totals match exactly. Per-activity linear
quartiles, recomputed with NumPy's linear quantile, match the stored
quartile objects exactly.

Support is WALKING 59, WALKING_UPSTAIRS 48, WALKING_DOWNSTAIRS 47,
SITTING 46, STANDING 54, and LAYING 48.

| | Trajectory | Delta |
| --- | ---: | ---: |
| Correct windows | 173/302 | 115/302 |
| Accuracy | 0.5728476821192053 | 0.38079470198675497 |
| Macro-F1 | 0.5517479646520852 | 0.2682723943096083 |
| Total raw encoder events | 282,996 | 27,458 |
| Mean raw events per window | 937.0728476821192 | 90.9205298013245 |
| Raw events per second | 366.0440811258278 | 35.51583195364238 |
| Total neural SNN output spikes | 106,584 | 18,204 |
| Optimizer steps while scoring | 0 | 0 |

The trajectory raw-event total is `282996 / 27458 = 10.306` times the delta
total. The per-window means have the same ratio. That is the raw encoder
event-count cost on these overlapping windows. Trajectory accuracy is 58
windows higher, which is 0.19205298013245033. Neural spike totals are a
separate quantity: 106,584 trajectory spikes and 18,204 delta spikes. They
are not encoder events.

Per-stream raw event totals are XY 105,005, YZ 82,091, and XZ 95,900 for
trajectory, and X 11,193, Y 9,562, and Z 6,703 for delta. Each method's
stream totals sum to its raw total.

Predicted counts, in activity-id order, are 75, 82, 27, 12, 59, and 47 for
trajectory, and 105, 8, 43, 0, 0, and 146 for delta.

## Confusion matrices

Rows are the true activity. Columns are the prediction. Order is WALKING,
WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, LAYING.

Trajectory:

| True \ predicted | WALKING | UP | DOWN | SITTING | STANDING | LAYING |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WALKING | 42 | 16 | 0 | 0 | 1 | 0 |
| UP | 16 | 30 | 2 | 0 | 0 | 0 |
| DOWN | 8 | 14 | 25 | 0 | 0 | 0 |
| SITTING | 6 | 3 | 0 | 4 | 26 | 7 |
| STANDING | 3 | 19 | 0 | 0 | 32 | 0 |
| LAYING | 0 | 0 | 0 | 8 | 0 | 40 |

Delta:

| True \ predicted | WALKING | UP | DOWN | SITTING | STANDING | LAYING |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WALKING | 40 | 3 | 16 | 0 | 0 | 0 |
| UP | 44 | 2 | 2 | 0 | 0 | 0 |
| DOWN | 21 | 1 | 25 | 0 | 0 | 0 |
| SITTING | 0 | 0 | 0 | 0 | 0 | 46 |
| STANDING | 0 | 2 | 0 | 0 | 0 | 52 |
| LAYING | 0 | 0 | 0 | 0 | 0 | 48 |

| Class | Trajectory F1 | Delta F1 |
| --- | ---: | ---: |
| WALKING | 0.6268656716417911 | 0.4878048780487805 |
| WALKING_UPSTAIRS | 0.46153846153846156 | 0.07142857142857142 |
| WALKING_DOWNSTAIRS | 0.6756756756756757 | 0.5555555555555556 |
| SITTING | 0.13793103448275862 | 0.0 |
| STANDING | 0.5663716814159292 | 0.0 |
| LAYING | 0.8421052631578947 | 0.4948453608247423 |

Delta predicted SITTING zero times and STANDING zero times. All 46 SITTING
windows were predicted LAYING, as were 52 of 54 STANDING windows. SITTING
had zero raw delta events. STANDING mean raw delta events were
0.2037037037037037, and LAYING mean raw delta events were
0.10416666666666667. The linear quartiles of those two activity totals are
0, 0, and 0.

Activity means of raw events per window, in the activity order above, are
1599.864406779661, 1506.7916666666667, 2214.6382978723404,
70.76086956521739, 104.27777777777777, and 68.83333333333333 for
trajectory. The delta means are 164.98305084745763, 167.25,
205.95744680851064, 0, 0.2037037037037037, and 0.10416666666666667.
Walking quartiles are wide of the stationary quartiles under both methods.
The stored linear quartiles match the recomputation for every activity and
every stream.

## Calibration

The manifest holds all 3 trajectory candidates and all 9 delta candidates,
in the prespecified order. Each candidate has five subject losses and five
SNN spike totals. Eligibility is finite loss and spike count above zero on
every one of those five folds. The stored aggregate is the unweighted mean
of the five losses when eligible, and null otherwise. That recomputation
matches every stored flag and mean.

Trajectory means are 1.7871049324671424, 1.6525033593177796, and
1.6301386684179306 for gains 1, 2, and 4. All three were eligible. Gain 4
wins by 0.022364690899848938, outside the 1e-5 earlier-candidate band.

The only eligible delta candidates are gain 4 at 0.05 g, mean
1.7210640827814738, and gain 4 at 0.1 g, mean 1.7874134540557862. The
selected pair wins by 0.0663493712743124, outside the tie band. The other
seven delta candidates are ineligible because at least one inner subject
produced no SNN spikes. The five inner subjects are 25, 26, 27, 28, and
29. The 60 inner-hold records use each of those subjects once per
candidate and record parameter updates only for the other four.

These eligible means match the completed subjects-25–29 calibration
because this fold's calibration roster is that same five people. The
winner was still taken from this fold's candidate records. The searches
were not matched: trajectory used 360 optimizer steps and a 30-minute cap,
and delta used 1,080 optimizer steps and a 60-minute cap. The larger delta
search can favor the baseline.

## Representative fits

Each method records 264 optimizer steps. The encoded-subject trace contains
24 encodings for each of subjects 3–24, which is the two-method K=2 budget
of 12 windows per subject, and 604 encodings for subject 2, which is the
two scoring passes over 302 windows. Subjects 25–29 each have 360
encodings, the calibration budget. Subject 2 has no extra encodings beyond
those 604 score rows. Subjects 1 and 30 occur zero times. The trace does
not label each encoding with its phase. The counts, the fit roster 3–24,
and the inner-hold updates together are the durable evidence that subject
2 was scored and was not a calibration or fit subject.

The journal and manifest do not contain representative-fit training
losses. The planned `trajectory_representative_fit.json` and
`delta_representative_fit.json` files were not written. Those losses are
not recorded. They were not reconstructed.

## Integrity

The append-only journal has 2,932 lines and no torn line. The kinds are
1,968 `optimizer_step` rows, 360 `inner_score` rows, and 604 `outer_score`
rows. Completed optimizer steps are 1 through 1968 once, in order. The
four stages are contiguous: trajectory calibration 360, delta calibration
1,080, trajectory fit 264, and delta fit 264. Inner-score counters are 1
through 360. The manifest agrees at 1,968 steps. Nothing in the journal
replays a step number.

Journal outer-score rows match the completed score files on row index,
label, prediction, raw total, stream counts, and neural spikes. Those
journal lines still say `metrics_are_complete: false` because the journal
is append-only. The score files and the manifest results are the completed
copies. The manifest `record_sha256` matches a fresh hash of the stored
configuration hash, selected candidates, and results.

Both checkpoints reload. Their state-dict hashes match the manifest, and
their file-byte hashes are separate:

| Method | State-dict SHA-256 | File SHA-256 |
| --- | --- | --- |
| Trajectory | `f2742deb7f9ec3540f2ad5f84ae36c9eba1277c3ae234eb2afc959b3fbfb47ae` | `77d4ce1daad444c22886d67df173f981920813f4e21ed56390cbe90691a870c2` |
| Delta | `44915b5ddc544c974f8d8fd91bff2c5832c3406d3ddf03e4830ac366b57f6333` | `93fcddbf475b7bfd834c32ba35bb8708e5e9c2a86def77284aded18188804d1c` |

Fold 2 is `complete` in the manifest, with both publication flags true.
`claim.json` still says `attempted` and `restartable: false`. That file
was written when the fold was claimed and was not rewritten at completion.
The terminal status is the manifest. The claim file still blocks a second
claim. The planned calibration JSON files were not written; the candidate
records in the manifest are the calibration record.

The manifest has 28 entries, subjects 2 through 29. Folds 3 through 29 are
`not-started`. They have no directories, claim files, journals, or planned
artifacts. `fold_02/claim.lock` remains. Subjects 1 and 30 are not
manifest entries and are not in the encoded-subject trace.

Durable stage clocks are 383.0546873747371 s for trajectory calibration,
1536.0619274592027 s for delta calibration, 330.19950191676617 s for the
trajectory fit, and 322.376265166793 s for the delta fit. Each is inside its own cap. The process high-water RSS in
those records is 590,270,464 bytes, below 1,342,177,280. The journal does
not store a separate elapsed time for the combined outer score.

## Continuation readiness

The worker PID recorded in `campaign.lock` is 93308. That process is gone.
A non-blocking exclusive flock on the lock file succeeded, so no live
process holds it. The probe closed its descriptor. The lock file is still
present, and `continuation.json` was not created. This review did not
release the lock.

The later action that would release it is one call to
`reviewed_campaign_continuation` on this repository root, from a process
that does not already hold the campaign flock. On success that call writes
`outputs/results/stage_a/continuation.json`, then unlinks only
`campaign.lock`. It leaves `fold_02/claim.lock`, `claim.json`, the journal,
the score files, and both checkpoints in place. It does not change a fold
status and it does not start a fold. Fold 2 stays preserved because it is
complete and its claim file exists. Folds 3–29 would be the not-started
folds without claim files. A fold-3 run would still be a separate explicit
execution after that review. Deleting the lock by hand is not that
procedure.
