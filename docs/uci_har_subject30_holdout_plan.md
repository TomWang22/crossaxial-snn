# Subject-30 final-holdout plan

Status: draft for review. This note does not authorize an experiment.
Subject 30 stays sealed. It does not read subject-30 acceleration, encode
subject 30, train on subject 30, score subject 30, create a live
authorization, release `campaign.lock`, or change a model, encoder,
hyperparameter, completed result, or the campaign manifest.

Stage A is complete as a 28-fold post-validation subject-held-out
evaluation of subjects 2–29. That completion does not by itself open
subject 30.

## What is already determined

The frozen Stage-A protocol states three separate roles.

- Subject 1 is the completed validation comparison. Its accuracy and
  confusion matrices do not change the encoders, candidate lists,
  architecture, training schedule, or selection rules. Its winners were
  trajectory gain 4 and delta gain 4 at 0.05 g, from calibration
  subjects 25–29 and fit subjects 2–24. Those winners belong to that
  experiment.
- Stage A scores subjects 2–29 only. Each fold selects again from its
  own calibration records. The protocol does not pick one operating
  point after the 28 scores are known.
- Subject 30 is an unopened final holdout. The Stage-A protocol does
  not define a scoring procedure for subject 30 and does not leave an
  automatic path that encodes subject 30. Opening subject 30 requires a
  separate decision after Stage A is frozen.

The pilot and the recognition design also keep subject 30 out of
validation and out of calibration. A validation score is not a test
score. Seeing subject 1, or seeing Stage A, is not a predetermined
reason to change a gain, a threshold, a schedule, the architecture, or
the selection rules.

Stage A also fixes the leakage boundary that was actually executed:
no stage-A encoded-subject set contains subject 1 or subject 30, and
`plan_stage_a_fold` rejects both ids.

## Where the existing documents disagree

Older notes still describe a path this Stage-A protocol does not
define.

- `docs/uci_har_recognition_design.md` says subject 30 remains sealed
  for a later final test or a specified leave-one-subject-out fold, and
  its implementation sequence says the held-out subject, including
  subject 30, is scored after that fold's settings are frozen.
- `docs/uci_har_subject_level_evaluation_plan.md` says subject 30 is
  scored in the fold where it is held out, or in a later final test
  that is specified before it is opened. It also calls the next stage
  leave-one-subject-out.
- `docs/uci_har_stage_a_subject_held_out_protocol.md` is the later rule
  for the evaluation that was run. It says Stage A is not conventional
  leave-one-subject-out, excludes subject 30 from every fold, and does
  not define how subject 30 would be scored.

Those statements are not the same decision. This draft does not pick
one of them and does not edit the older documents.

## Decisions that are unresolved

The 5 October 2026 proposal, `docs/research_proposal.pdf`, describes the
three-plane encoder and the three-branch network. It does not name
subject 30, a UCI HAR subject role, a gain, or a final operating point.
It does not establish a required subject-30 procedure.
The following stay unresolved until a separate protocol is written and
reviewed before any subject-30 byte is read.

- Whether subject 30 is scored at all.
- If it is scored, whether that score is a single final test or one
  fold of a different cross-validation. Stage A already occupied the
  subject-held-out evaluation of subjects 2–29 and is not that
  30-fold design.
- The training population. The documents name 2–24 for the original
  representative fit and 2–29 minus `h` for Stage A. They do not name
  the training population for a subject-30 test.
- The calibration population and whether a new search is run. The
  original recognition roles use subjects 25–29. Stage A moves subject
  24 into calibration only when the held-out subject is 25–29. Neither
  rule states the calibration group for scoring subject 30.
- The hyperparameter-selection procedure. Reusing the subject-1 winners,
  rerunning the original candidate lists on a newly named calibration
  group, or reusing any Stage-A winner are different decisions. The
  written rule that scores do not change the selection rules, and that
  Stage A does not pick an operating point after the 28 scores, does
  not choose among them. Stage A therefore supplies no legitimate
  basis for selecting the final gain or threshold.
- The training budget and the scoring budget. Stage A uses 264
  representative-fit steps, a 45-minute cap per fit, and a combined
  20-minute scoring cap. The original representative fit uses at most
  276 steps on subjects 2–24. Which budget would apply to subject 30
  is not specified.
- Which metrics are published for one held-out person, and how the 50%
  window overlap is reported with them. The subject-1 metric list is a
  validation list. It is not labeled as the subject-30 test list.
- How `campaign_status` would be closed. It still reads `running`
  after all 28 fold entries are complete. This draft does not write a
  terminal marker.

## Safeguards that already apply

Until a reviewed protocol resolves the items above:

- Subject 30 acceleration stays unread.
- No encoder input is built from subject 30.
- No optimizer step and no score uses subject 30.
- No live batch authorization is created for subject 30.
- `campaign.lock` stays in place.
- Completed Stage-A checkpoints, journals, score files, and the
  subject-1 artifacts stay unchanged.
- Subject-1 performance and the Stage-A confusion matrices stay out of
  any silent retune.

## Records a future protocol would have to name first

A later subject-30 protocol, if one is approved, would need to name
these before execution. This list is the missing specification, not a
choice of values.

- The decision that subject 30 may be opened, and the decision's
  commit.
- The training subjects, calibration subjects, and confirmation that
  subject 30 is in none of those sets.
- The candidate lists, eligibility rule, tie rule, and the exact
  information that is forbidden as a selection input.
- The optimizer, seed, step counts, and time and RSS caps.
- The checkpoint, journal, manifest, and metric files, on paths that
  cannot overwrite subject-1 or Stage-A artifacts.
- The scoring rule, including zero optimizer steps at score time if
  that remains the rule, and the overlap statement printed with the
  table.
- A stop rule for an incomplete score, with no automatic retry.

No value is filled in here, because the current documents do not
require one.
