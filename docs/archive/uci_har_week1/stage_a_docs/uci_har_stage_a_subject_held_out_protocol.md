# Stage-A subject-held-out protocol

Status: operational rules for a 28-fold post-validation subject-held-out
evaluation. This is not conventional leave-one-subject-out
cross-validation. The pure fold planner is the checkpointed roster. No
stage-A calibration, fit, or score has been run. Subject 1 stays the
completed validation subject. Subject 30 stays the unopened final
holdout. This document does not approve a real-data campaign.

Conventional leave-one-subject-out cross-validation on this archive
would be 30 folds. Fold `h` would train on the other 29 people,
including subject 1 and subject 30, and then score `h`. Stage A does
none of that.

## Three separate roles

| Record | What it is | Who is scored |
| --- | --- | --- |
| Completed validation | The frozen subject-1 comparison already committed | Subject 1 only |
| Stage A | Post-validation subject-held-out evaluation | Subjects 2 through 29, one at a time |
| Final holdout | Still unopened. A later decision, after stage A is frozen | Subject 30, only if a separate protocol says so |

Subject-1 accuracy and the subject-1 confusion matrices do not change the
encoders, the candidate lists, the architecture, the training schedule, or
the selection rules. The completed validation used calibration subjects
25–29, fit subjects 2–24, trajectory gain 4, and delta gain 4 at 0.05 g.
Those winners belong to that experiment. Stage A selects again inside
each fold.

## Stage A folds

There are 28 folds. The held-out subjects are 2, 3, ..., 29, in ascending
id. Subject 1 is outside every fold. Subject 30 is outside every fold.
No stage-A function reads subject 1 or subject 30 acceleration.

For outer subject `h`, the training pool is subjects 2 through 29 without
`h`. That pool has 27 people. The calibration group is the five highest
ids in the pool, written in ascending order. The representative fit group
is everyone left in the pool. The outer score group is `{h}`.

The three groups are disjoint. Subject `h` is absent from calibration
fits, from the five inner score subjects, from both representative fits,
and from every parameter update. A window of subject `h` is encoded only
after both methods in that fold have a selected setting and both fits
have frozen.

This pool is the labeled departure from conventional LOSOCV. Each fold
trains on 27 other people drawn from 2–29, not on the other 29 people in
the archive.

### Sample folds

Every initial-stage fold has 22 fit subjects. The fit cap is
`22 × 6 activities × 2 windows = 264` optimizer steps per method.

| `h` | Calibration, five highest ids | Fit group | Outer score |
| --- | --- | --- | --- |
| 2 | 25, 26, 27, 28, 29 | 3–24 | 2 |
| 24 | 25, 26, 27, 28, 29 | 2–23 | 24 |
| 25 | 24, 26, 27, 28, 29 | 2–23 | 25 |
| 29 | 24, 25, 26, 27, 28 | 2–23 | 29 |

For `h` in 2–24 the calibration group stays 25–29, and the fit group is
`{2..24}` without `h`. For `h` in 25–29, subject 24 enters the five
because 24 is the next-highest id in the pool, and the fit group is
2–23. Subject 24 is not chosen from a score. Subjects 1 and 30 appear in
none of these cells.

The same rule fixes the folds that are not listed. Fold 26 uses
calibration `(24, 25, 27, 28, 29)`. Fold 27 uses `(24, 25, 26, 28, 29)`.
Fold 28 uses `(24, 25, 26, 27, 29)`. Each of those fit groups is 2–23.

## Preserved training rules

These stay the completed-experiment rules.

- Inner calibration has five folds. Each inner fit trains on the other
  four calibration subjects and scores the remaining one. The inner score
  subject receives no parameter update.
- Calibration keeps the one earliest loader-order window of each activity
  for each calibration subject. A complete inner fit has
  `4 × 6 × 1 = 24` steps.
- The representative fit keeps the two earliest loader-order windows of
  each activity for each fit subject. If only one exists, that one is
  kept. Selected rows are sorted by global loader index. The maximum is
  264 steps per method. A 265th step does not start.
- Trajectory candidates are the occupancy gains `(1, 2, 4)`.
- Delta candidates, in this order, are `(1, 0.05), (1, 0.1), (1, 0.2),
  (2, 0.05), (2, 0.1), (2, 0.2), (4, 0.05), (4, 0.1), (4, 0.2)`, with the
  threshold in g.
- A candidate score is the unweighted mean of five subject scores. Each
  subject score is the unweighted mean of six activity losses on that
  subject's `K = 1` windows. A fold is eligible when its loss is finite
  and its summed neural spike count on those six windows is greater than
  zero. A candidate is eligible only when all five folds are. The lowest
  eligible score wins. Scores within `1e-5` keep the earlier candidate.
  No eligible candidate stops the outer fold. The candidate list is not
  extended.
- Seed 0 starts each inner fit and each representative fit. The optimizer
  is Adam, learning rate 0.001, betas `(0.9, 0.999)`, weight decay 0.
  Batch size is 1. The loss is unweighted cross-entropy. The schedule is
  one pass and one step per selected window. The network is the current
  six-class three-branch Conv2d + Leaky model.
- The trajectory encoder and the delta event rule stay the current ones,
  including the silent delta sample 0, the ±2.5 g map, binary occupancy,
  and gain applied after occupancy.
- The outer subject is scored in evaluation mode, under `no_grad`, with
  zero optimizer steps, on every released window of subject `h`. There is
  no `K` cap on the outer score. Both methods score the same rows and the
  same true labels.
- Clock and RSS are checked before and after every window. RSS stops
  above 1,342,177,280 bytes. One window may overshoot. The next window
  does not start. Caps are not raised.

If a listed subject has no row of an activity, that fold stops with
`missing class <name> for subject <id>`. Rows are not borrowed. The
subject is not removed to make the step count match another fold.

The completed fit already recorded two windows of every activity for each
of subjects 2–24, and the completed calibration recorded one window of
every activity for subjects 25–29. Every stage-A fit subject is drawn
from 2–24, and every stage-A calibration subject is drawn from 24–29.
On the same archive and loader, the planned counts are therefore exact:
24 inner steps, 264 representative steps per method. The rule that stops
on a missing class still stands.

## Unequal search budgets

Each fold records both budgets. They are not matched.

| Stage inside one fold | Planned optimizer steps | Wall-clock cap |
| --- | ---: | --- |
| Trajectory calibration | 3 candidates × 5 folds × 24 steps = 360 | 30 minutes |
| Delta calibration | 9 candidates × 5 folds × 24 steps = 1,080 | 60 minutes |
| Trajectory representative fit | 264 | 45 minutes |
| Delta representative fit | 264 | 45 minutes |
| Outer subject, both methods together | 0 | 20 minutes |

The 20-minute scoring cap is one clock for the two encoding methods
together. It is not 20 minutes for trajectory plus another 20 minutes
for delta. Each calibration search and each representative fit keeps its
own existing cap: 30 minutes, 60 minutes, 45 minutes, and 45 minutes.
Those four caps are not merged with each other or with the scoring cap.

The delta search is three times the trajectory search because it
calibrates occupancy gain and the event threshold. The comparison does
not claim matched tuning effort. The larger delta search can favor the
baseline. A fold must not drop delta candidates, add trajectory
candidates, or copy the subject-1 winners to even the budgets. Every
outer fold recalibrates from its own five subjects.

A complete fold spends `360 + 1,080 + 264 + 264 = 1,968` optimizer steps.
Twenty-eight complete folds spend 55,104 optimizer steps. The caps restart
on every fold. They are not one 30-minute budget for the whole campaign,
and they are not added together into a larger cap.

## What one fold reports

A completed outer fold reports, for each method:

- one subject-level accuracy
- one subject-level macro-F1, the unweighted mean of the six class F1
  scores, with F1 0 when a supported class is never predicted
- the 6×6 confusion counts in activity-id order
- raw encoder events: total, per-stream total, mean per window, linear
  activity quartiles, and events per second `total / (128/50)`
- neural SNN output spikes, separate from raw encoder events

If the outer subject has no windows of a class, the fold names that class
and does not publish a macro-F1. Accuracy can still be published when the
score pass finishes. The 50% overlap limitation is stored with the
window scores. Loader order does not identify adjacent windows.

## Equal-subject aggregation

Stage A accuracy is the unweighted mean of the completed subjects'
accuracies. Stage A macro-F1 is the unweighted mean of the published
subject macro-F1 values. Each completed subject has weight 1. A subject
with more windows does not count as more people.

The event-count summary uses the same weight. Each completed subject
contributes its mean raw encoder events per window. The campaign summary
is the unweighted mean of those subject means. A grand total of windows
is a window aggregate. It is not the subject-level result.

Accuracy and macro-F1 use separate denominators. `n_accuracy` counts
completed folds whose score pass finished. `n_macro_f1` counts completed
folds that also had all six activities and therefore published a
macro-F1. A completed subject who lacks a class remains in `n_accuracy`,
is named in `missing_classes`, and is absent from `n_macro_f1`. Both
numbers are printed beside the planned denominator 28. Incomplete,
partial-score, and not-started folds enter neither denominator.
Overlapping windows stay inside their subject.

## Campaign manifest

The manifest has one entry for every planned held-out subject, 2 through
29, in ascending id. A missing row is a manifest error. The entry status
is one of four values:

| Status | Meaning |
| --- | --- |
| `not-started` | No optimizer step and no stage-A artifact for this fold |
| `incomplete` | Calibration or representative fitting was attempted and stopped. Subject `h` stays unencoded |
| `partial-score` | Both fits had frozen, and the outer score stopped before the subject was finished |
| `complete` | Both methods scored every released window of subject `h` |

A new campaign writes 28 `not-started` entries. Each has a null record
hash, zero optimizer steps, `accuracy_published` false, and
`macro_f1_published` false.

`incomplete` covers a missing activity, no eligible candidate, a
non-finite loss or gradient, a resource cap, or a failed checkpoint
write during calibration or fit. The entry stores the exact stop reason.
One method cannot open subject `h` alone. `partial-score` keeps the rows
already scored and keeps them out of both denominators.

## Interruption and continuation

An interruption writes the in-progress fold before the process exits.
A stop during calibration or fitting becomes `incomplete`. A stop during
the outer score becomes `partial-score`. The entry stores the exact
reason and the SHA-256 of the surviving fold record. The other 27 entries
stay as they were.

A continuation may start only folds that are still `not-started` and that
have no stage-A artifact path on disk. It runs those folds under the same
rules. It does not resume an optimizer, replace a checkpoint, overwrite a
JSON file, or retune a candidate list. An attempted fold, meaning
`incomplete`, `partial-score`, or `complete`, is preserved byte for byte,
including its record hash. A `not-started` fold that already has an
artifact is neither restarted nor skipped. Continuation stops and names
that fold so a person can record an `incomplete` entry with a hash of the
surviving files. Silent deletion of those files is not a continuation.

The runner keeps one campaign lock, `outputs/results/stage_a/campaign.lock`.
The process that creates it holds an exclusive flock on that file until the
process exits. `reviewed_campaign_continuation` does not remove the lock
while the flock is held. A PID written in the file is not ownership: a PID
can be stale or reused after the worker has exited, and a live worker can
still hold the flock after the recorded PID no longer matches. A crash
releases the flock and leaves the lock file. Each fold also keeps its
`claim.lock` and its append-only journal. A crash after the campaign lock
is created and before `claim.json` is written is an interrupted attempt.
That fold is not restarted automatically. Review can remove only the
campaign lock. It leaves per-fold claims, `claim.json`, and journal lines
in place, including a journaled optimizer step that is ahead of the
manifest. It does not change a fold status or replay steps. Remaining
not-started folds, and only those with no claim file, can be started by a
later process after that review. Subject 1 and subject 30 stay rejected
on that path.

## Artifact paths

Each outer fold and each method has its own ignored path under
`outputs/results/stage_a/fold_XX/` and
`outputs/checkpoints/stage_a/fold_XX/`. The campaign manifest is
`outputs/results/stage_a/manifest.json`. These paths are disjoint from
the completed subject-1 calibration JSON, fit JSON, frozen-pair JSON,
validation JSON, smoke-fold JSON, and the two representative checkpoints.
A stage-A writer must not open those completed paths.

## Subject 30

Stage A is frozen when all 28 folds have a terminal status and the
aggregate has been written from that table. Subject 30 is still an
unopened final holdout at that moment. This protocol does not define a
scoring procedure for subject 30 and does not leave an automatic path
that encodes subject 30. Opening subject 30 requires a separate decision
after that freeze.

## Expected runtime and limits

These durations are scaled from the completed runs. They are estimates,
not new measurements.

| Completed run | Observed time | Implied rate |
| --- | ---: | --- |
| Trajectory calibration, 360 steps | 364.8 s | 1.013 s/step |
| Delta calibration, 1,080 steps | 1001.4 s | 0.927 s/step |
| Trajectory fit, 276 steps | 164.8 s | 0.597 s/step |
| Delta fit, 276 steps | 178.8 s | 0.648 s/step |
| Subject 1, both methods, 347 windows | 264.9 s | 0.763 s/window |

A 264-step fit is about 158 s for trajectory and 171 s for delta. Subjects
2–24 released 7,666 windows, about 333 per subject. Scoring a subject of
that size at the subject-1 rate is about 254 s for both methods. One
complete fold is then about 32.5 minutes: 6.1 + 16.7 + 2.6 + 2.9 + 4.2.
Twenty-eight such folds are about 15.2 hours.

The cap on one fold is 30 + 60 + 45 + 45 + 20 = 200 minutes. Twenty-eight
folds that each hit every cap would take 93.3 hours. The completed stages
used a small fraction of each cap. The score cap binds only if one subject
takes about 1,570 windows at the observed rate. No released subject is
that large. The practical limit is the 15-hour campaign, the 1.25 GiB
lifetime RSS high-water, and a hard stop that leaves the remaining folds
unstarted rather than raising a cap.

Peak RSS on the completed runs stayed near 543 MB during the fits and
512 MB during subject-1 scoring. A stage-A process should drop each fold's
models before the next fold starts. Checkpoints from stage A, if a later
implementation writes them, go to a new ignored directory. They must not
replace `trajectory_representative.pt` or `delta_representative.pt`.

## Where the current code is fold-specific already, and where it is not

The recognition, calibration, and representative modules encode one global
role map:

- `assign_recognition_roles` and `_role_for_subject` map subject 30 to
  `test`, subject 1 to `validation`, 25–29 to `calibration`, and 2–24 to
  `fit`.
- `select_activity_windows` rejects any requested subject outside that
  role. A stage-A fold with `h` in 25–29 must calibrate subject 24.
  Role `calibration` rejects subject 24 today.
- `calibration_folds` rejects subjects 1 and 30, then rejects any id
  outside `(25, 26, 27, 28, 29)`.
- `validate_calibration_fold` and `_require_fold_roster` require that same
  five-id roster. `run_candidate_fold` calls the validator, so an inner
  fit that includes subject 24 cannot run through the current function.
- `plan_calibration` always selects `CALIBRATION_SUBJECTS` and does not
  receive an outer held-out id.
- `plan_representative_fit` always selects subjects 2–24, copies their
  acceleration, and stores gain 4 and threshold 0.05 g.
  `MAX_FIT_STEPS` is `23 × 12 = 276`.
- `_windows_for_run` and `_copy_fit_window` reject subjects 1 and 30 and
  reject anyone outside 2–24. Every stage-A fit subject happens to lie
  inside 2–24. The pure planner names which 22, and the completed fit
  function still selects all 23.
- `freeze_representative_pair` accepts only the frozen gain 4 and
  threshold 0.05 g.
- `score_validation`, `_validation_windows`, and `_validation_frames`
  copy and encode subject 1 only. Subject 30 is skipped. Subjects 2–29
  are not score subjects on this path.
- `_reject_sealed_subject` in the calibration module blocks subjects 1
  and 30. That guard should stay.

`select_activity_windows` itself only needs a permitted set. The role
lookup is what makes the set global. `calibration_folds` already takes a
subject sequence, and then refuses anything other than the global five.

## Pure planner

`src/crossaxial_snn/uci_har_stage_a.py` maps each `h` to the pool, the
calibration group, the fit group, the step budgets, the stage time caps,
the ignored artifact paths, and a `not-started` manifest entry. It
rejects subject 1, subject 30, and every other id outside 2–29 before
any dataset access. It does not call an encoder, a loader, a trainer, a
checkpoint writer, or a scorer. The completed role defaults stay in the
recognition and representative modules.

## Execution runner, implemented and not executed

`src/crossaxial_snn/uci_har_stage_a_run.py` is the stage-A execution
runner. Synthetic tests cover its claims, journals, and continuation.
No real UCI HAR fold has been run, and this document does not authorize
one. The 28-fold campaign has not been started.

The completed entry points keep their current defaults. The runner does
not call `plan_calibration`, `plan_representative_fit`,
`freeze_representative_pair`, or `score_validation`. Those functions are
how the finished validation stays reproducible. The runner selects
windows from the fold plan, validates that fold's own five calibration
subjects, and fits at most 264 steps per method from the candidate that
fold selects. It does not read `FROZEN_TRAJECTORY_GAIN` or
`FROZEN_DELTA_THRESHOLD_G`. Outer scoring copies subject `h` only after
both fold checkpoints are frozen and takes zero optimizer steps. The
20-minute score clock covers both methods. Writes stay on the ignored
per-fold paths. Subject 1 and subject 30 are rejected before encoding,
including after reviewed continuation.

Recovery is the campaign flock plus the per-fold `claim.lock` files and
the append-only journal, as specified under interruption and
continuation. A live worker blocks release of `campaign.lock`. A
terminated worker can be reviewed. An orphaned campaign lock without
`claim.json` is an interrupted attempt and is not an automatic restart.

## Remaining scientific risks

- A reader can still describe stage A as LOSOCV. It is a 28-fold
  subject-held-out evaluation with two people removed from the population.
  The mean does not estimate performance on subject 1 or subject 30.
- The delta search is three times as large as the trajectory search and
  can favor the baseline. Equal-subject averaging does not remove that
  imbalance.
- Each fold sees only one or two windows per activity before the outer
  score. That is a small, loader-order prefix. It is the same cap as the
  completed experiment, and it is a weak picture of a whole subject.
- Folds share people. Subject 24 is a fit subject in some folds and a
  calibration subject in others. A person's recordings influence several
  selected settings. The outer scores are still one per held-out subject.
- Within-subject windows overlap by 50%. The subject-level mean avoids
  treating those windows as independent people. It does not make the
  windows independent.
- The means are conditional on the folds that publish each metric.
  Quoting accuracy without `n_accuracy`, or macro-F1 without
  `n_macro_f1`, hides that condition. Incomplete folds remain in the
  manifest.
- Different folds may select different gains and thresholds. A later
  average of accuracies mixes those choices. The protocol does not pick
  one operating point after seeing the 28 scores.
- If stationary activities again produce near-zero delta events, that
  repeats the subject-1 pattern. It still does not isolate the silent
  first sample from the threshold, the gain, or the small fit.
- The runtime estimate assumes this machine and this archive. A slower
  host can hit a cap. The required behavior is to stop that fold and
  leave it incomplete.
- The lifetime RSS high-water does not fall. A leak across 28 folds can
  stop the campaign even though one fold fits under 1.25 GiB.
- Implementing stage A by relaxing the existing subject-1 guards, instead
  of adding a fold-local planner, could open subject 1 or subject 30 or
  reuse gain 4. That is an engineering risk to the seal, not a scientific
  option.

## Proposed batch supervisor amendment (not authorized)

This section is a proposal for review. It does not authorize subjects 7,
8, or 9, and it does not authorize the remaining campaign. The current
`campaign.lock` stays in place until a later review runs the existing
`reviewed_campaign_continuation` procedure.

`src/crossaxial_snn/uci_har_stage_a_supervisor.py` is a separate
orchestration layer. It does not change the model, encoders, optimizer,
candidate lists, training schedule, or the execution runner. It does not
delete `campaign.lock` itself. A lock file left by a stopped worker is
released only by `reviewed_campaign_continuation`. A live flock still
refuses that call. A PID in the lock file is still not ownership.
Holding the flock inside the current process is not a supervisor
session and does not skip the review. Each accepted continuation is
appended to `supervisor_journal.jsonl` with `automatic_restart: false`
and an empty `restarted_folds` list. Per-fold `claim.lock` files,
`claim.json`, and journals stay in place.

A batch starts only from a durable authorization file whose hash matches
its body and whose `approved` field is true. The supervisor reads Git
HEAD and `git status --porcelain` itself. The file must name the same
commit and the same working tree, the same first and last subjects, the
same maximum number of new folds, protocol version
`uci-har-stage-a-subject-held-out`, all 28 expected manifest statuses,
and a mandatory saved-record audit. `permits_full_remainder` must be
false. A caller-supplied commit string, a Boolean argument, and a file
whose hash or working tree does not match the inspection are rejected.
A live batch also requires a clean working tree at execution time.
`write_approved_batch_authorization` can create that record later,
without a change to the execution checks, by binding an explicit
`BatchAuthorization` to the inspected HEAD of a clean tree. This
proposal does not make that call.

The initial proposed subjects 7–9 configuration, which is not permission
to run, is `first_subject` 7, `last_subject` 9, `max_new_folds` 3,
`stop_on_incomplete` true, `permit_resource_cap_continuation` false,
`audit_required` true, and `permits_full_remainder` false.
`proposed_subjects_7_to_9` stays `authorized: false`. Under that stop
policy a terminal incomplete fold, a partial-score fold, or a failed
audit stops the batch immediately. A resource-cap continuation is a
different explicit record, not the proposed batch.

If Markdown generation fails after a fold has already been scored, that
fold stays at its saved terminal status. The supervisor records a halt
and does not start the next fold or rerun the attempted one. A later
reviewed continuation may start only a fold that is still not-started.

Within one batch, the next fold starts only when the in-memory session
token matches the durable session record, the previous saved-record
audit passed, and this batch still holds the flock. An unrelated
process does not have that token. Two supervisors cannot run the same
campaign at once. Audit documents use a unique same-directory temporary
file, an fsync, and an atomic replace. They must stay inside the
approved output directory. The committed fold-2 through fold-6 audit
reports are not overwritten.

Before a fold starts, the manifest statuses must match the authorization.
Any earlier not-started subject blocks the batch, so a later subject
cannot be reached by skipping. Incomplete, partial-score, and attempted
folds are not restarted. Folds run in ascending subject order, one at a
time, through `run_outer_fold`. `run_campaign` is not used. After each
terminal fold the supervisor recomputes the saved roster, candidate
eligibility, the 1e-5 earlier-candidate tie, step counts, score rows,
confusion, accuracy, macro-F1, raw events, neural spikes, checkpoint
hashes, caps, and journal/manifest agreement. A mismatch, missing file,
unexpected exception, symlink, or lock conflict stops the batch
immediately. Earlier fold files are hashed and must be unchanged.
Subjects 1 and 30 remain outside Stage A. Outer scoring still happens
only inside the runner, after both representative checkpoints exist and
match their hashes.

This proposal does not grant a live batch. A later review can grant one
only by writing a new authorization file against a clean tree at the
then-current HEAD. That file still cannot widen itself to the remaining
campaign, and this section does not create it.
