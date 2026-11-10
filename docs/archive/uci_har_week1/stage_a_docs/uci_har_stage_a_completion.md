# Stage-A completion and integrity

Current status, 30 October 2026. This note remains the numerical completion record for the 28 finished folds. The reviewed manuscript is `uci_har_stage_a_paper_draft.md`. The review note is `uci_har_stage_a_paper_review.md`. The body below is unchanged as the audit record. Subject 30 remains sealed.

Status: draft for review. This note records the finished 28-fold
post-validation subject-held-out evaluation. It does not rewrite fold
artifacts, the campaign manifest, or `campaign.lock`. It does not open
subject 30.

The fold audits and the subjects 28–29 summary are committed in
`38283b0b99b759fa2e9f11ab92080c75c2fd13b1`, message
`Document audited final Stage-A subjects 28-29 results`. The numbers
below were recomputed from the saved score JSON, journals, manifests,
and checkpoint files. No model was rerun for this note.

## What Stage A is

Stage A scores held-out subjects 2 through 29, one subject at a time.
Subject 1 stays the completed validation subject. Subject 30 stays the
sealed final holdout. Each fold trains on the other 27 people in
2–29, not on the other 29 people in the archive.

This is not conventional leave-one-subject-out cross-validation.
Conventional LOSOCV would be 30 folds and would train on subjects 1
and 30. It is also not an independent external-test result. Official
UCI HAR windows overlap by 50%, so the windows inside a subject are
not independent trials. The published means give each completed
subject equal weight and do not pool windows.

## Roster rule and the change after subject 24

For outer subject `h`, the pool is subjects 2–29 without `h`.
Calibration is the five highest ids in that pool. The representative
fit is the other 22 people. For `h` in 2–24 the calibration group is
25–29. When `h` is 25, 26, 27, 28, or 29, subject 24 is one of the
five highest remaining ids, so subject 24 enters calibration and the
fit group becomes 2–23. Subject 24 is not chosen from a score.

The final two folds follow that rule:

- Subject 28: calibration 24, 25, 26, 27, 29; fit 2–23.
- Subject 29: calibration 24, 25, 26, 27, 28; fit 2–23.

Each fold selects its own winners from its own calibration records.
Trajectory searches gains 1, 2, and 4. Delta searches the nine pairs
of those gains with thresholds 0.05, 0.1, and 0.2 g. The searches are
unequal. Eligibility requires a finite loss and a nonzero SNN spike
count on every inner subject. The winner is the lowest unweighted
mean cross-entropy, with a 1e-5 earlier-candidate tie.

Across all 28 completed folds, delta gain 4 at 0.05 g was selected
every time. Trajectory gain 4 was selected on 24 folds. Trajectory
gain 2 was selected on subjects 25, 26, 27, and 29, which are folds
whose calibration group contains subject 24. Folds that share a fit
roster and a selected setting can save the same state-dict hash,
because the fit is deterministic. Their checkpoint file hashes differ,
and each fold journal records its own 264 fit steps. Identical
state-dict hashes are not, by themselves, copied checkpoints.

## Final folds

Subject 28 released 382 windows. Trajectory is correct on 139 and
delta on 151. Trajectory accuracy is 0.36387434554973824 and macro-F1
is 0.32222726561078374. Delta accuracy is 0.39528795811518325 and
macro-F1 is 0.2798820234078887. This is an adverse trajectory
accuracy result and stays in the mean. The journal has 1968 ordered
optimizer steps, 360 inner-score rows, and 764 outer-score rows.
Each method has 264 representative-fit steps. Scoring took 0
optimizer steps. Selected settings are trajectory gain 4 and delta
gain 4 at 0.05 g. Eligibility was 3/3 trajectory candidates and 2/9
delta candidates.

Subject 29 released 344 windows. Trajectory is correct on 138 and
delta on 123. Trajectory accuracy is 0.4011627906976744 and macro-F1
is 0.3071569467733634. Delta accuracy is 0.35755813953488375 and
macro-F1 is 0.21596204902159347. The journal has 1968 ordered
optimizer steps, 360 inner-score rows, and 688 outer-score rows.
Each method has 264 representative-fit steps. Selected settings are
trajectory gain 2 and delta gain 4 at 0.05 g. Eligibility was again
3/3 and 2/9.

Per-class precision, recall, F1, confusion counts, per-stream raw
encoder totals, events per window, events per second, and NumPy
linear activity quartiles match the saved rows. SNN output spike
totals are stored separately from those encoder events. Neither count
is a hardware energy measurement. Representative-fit losses are not
recorded. Both folds finished under the frozen time caps and the
1342177280-byte RSS cap. Neither fold is incomplete or partial-score.
The journals have no torn lines, no duplicate rows, and no replayed
optimizer steps.

## Equal-subject summary

All 28 outer folds are complete. Both denominators are full.

- n_accuracy: 28 of 28
- n_macro_f1: 28 of 28
- Trajectory accuracy: 0.48878559404047695
- Delta accuracy: 0.3622990057189105
- Trajectory macro-F1: 0.4484064075301526
- Delta macro-F1: 0.24606455658851178
- Trajectory mean raw events/window: 807.5335419403864
- Delta mean raw events/window: 78.95289159964196
- Trajectory events/second: 315.4427898204635
- Delta events/second: 30.840973281110134
- Trajectory mean SNN spikes/window: 271.5836717877393
- Delta mean SNN spikes/window: 49.19150579098262

The equal-subject mean of trajectory accuracy minus delta accuracy is
0.1264865883215664. The equal-subject mean of trajectory minus delta
raw events per window is 728.5806503407445.

Two adverse trajectory accuracy results stay in the mean. Subject 14
is correct on 110 of 323 trajectory windows and 119 delta windows.
Subject 28 is correct on 139 of 382 trajectory windows and 151 delta
windows. Near ties that also stay in the mean are subject 9
(0.00694444444444442), subject 12 (0.015625), and subject 21
(0.004901960784313764).

Recurring class failures are part of the saved confusion matrices.
Delta often never predicts SITTING or STANDING. On the gain-2 folds,
trajectory often never predicts WALKING_UPSTAIRS. Those patterns are
descriptions of the saved counts. They are not a reason to change the
frozen encoders, candidate lists, or selection rule.

## Method that was executed

The source-linked check is `docs/uci_har_stage_a_method_audit.md`.
The October 5 proposal supports the 224 by 224 domain, the ±2.5 g
edges, the XY, YZ, and XZ planes, the first-sample pen event, the
straight line that omits its start pixel, and one convolutional
spiking branch per plane. The executed pixel map is

```text
clip(rint((clip(g, -2.5, 2.5) + 2.5) / 5.0 * 223), 0, 223)
```

with `np.rint` round-half-to-even. −2.5 g maps to 0, 0 g maps to 112,
and +2.5 g maps to 223. Bresenham, binary occupancy, and the gain
applied after occupancy are implementation details. Raw encoder events
are counted before that occupancy. SNN Leaky spikes are a separate
field. Neither is hardware energy.

Stage A builds `ThreeBranchConfig(n_classes=6, learn_beta=False,
bias=False)`. Beta stays at the fixed value 0.9. The model did not
learn beta. A learnable leak is named in the October 5 proposal and
was not exercised. Threshold 1, subtract reset, four temporal bins,
and 4 by 4 spike-sum pooling are executable choices in that network.
The proposal does not name the delta threshold or the fixed delta row
112. Those rules are the separate delta encoder, and their event totals
are stored on separate score records.

The review figures are in `docs/figures/`. Figures 1–5 use the earliest
loader-order WALKING window of subject 2, row 7431 in the official
test partition. They do not use subject 1 or subject 30, and they are
not a new score. Figures 7–9 use the saved score files for subjects
2–29. The six headline means above were recomputed from those files
with an unweighted sum divided by 28 while the figures were drawn, and
they match.

## Provenance and reproducibility

The scientific runner, supervisor, encoders, candidate lists,
optimizer, and caps were not changed for this checkpoint. Each real
batch ran through `run_authorized_batch` on the committed supervisor,
which calls reviewed continuation when `campaign.lock` exists. The
final batch authorization is
`outputs/results/stage_a/batch_authorization_subjects_28_29.json`,
record SHA-256
`a36099d765974d3a534a45ae4bc7d3cbbf0f0880438a36172b8df0ff35dfbf86`,
file SHA-256
`b9f158bf2c3c10648c91c34c2617b5dacd7311c03cfb1ba71886510eedef7908`,
bound to `0399cbf460b27f5633de0c22ba55d726ccf4df8b`. Earlier
authorization files were left unchanged.

Folds 2–27 still match the file hashes recorded before subjects 28
and 29 started. All nine protected subject-1 artifact hashes are
unchanged. No Stage-A encoded-subject set contains subject 1 or
subject 30. `plan_stage_a_fold` still rejects both ids. There is no
`fold_30` result directory and no `fold_30` checkpoint directory.

All 28 `claim.json` records remain `attempted` with `restartable`
false, and all 28 `claim.lock` files are present. No completed fold
has a resource-cap stop reason.

Pytest before the subjects 28–29 documentation commit reported
177 passed in 687.50s. At the figure checkpoint, the focused geometry
and figure-count tests passed (22 tests), and the full suite reported
183 passed in 504.43s. Those tests use synthetic signals or saved
records and do not rescore a fold.

## Manifest status and the lock

Every manifest entry for subjects 2–29 has status `complete`.
The manifest field `campaign_status` is still `running`. A successful
bounded batch does not write a terminal campaign marker. This note
does not invent one and does not edit `manifest.json`. Closing that
field needs a separately reviewed procedure.

`outputs/results/stage_a/campaign.lock` still contains `pid=10086`.
The worker that wrote that pid has exited. The file is still present.
This note does not release it.

## Limitations that stay attached to the mean

- The 28 subject accuracies vary. Subjects 14 and 28 are adverse
  trajectory results, and subjects 9, 12, and 21 are near ties. The
  equal-subject mean keeps that subject-to-subject spread.
- The 50% window overlap is construction history of the official
  windows. Equal-subject averaging does not make those windows
  independent.
- The delta candidate list is three times the trajectory list. The
  imbalance can favor delta. The mean does not remove it.
- Each representative fit sees at most two earliest loader-order
  windows per activity. Fit losses from that pass are not recorded.
- Folds share people. A person can be a fit subject in one fold and a
  calibration subject in another. The 28 outer scores are still one
  per held-out subject.
- The accuracy mean mixes folds that selected trajectory gain 4 with
  folds that selected trajectory gain 2. The protocol does not pick
  one operating point after seeing these 28 scores.
- The mean does not estimate subject 1 and does not estimate
  subject 30.
