# Decision memo: subject 30 and the executed Stage-A study

Date: 30 October 2026. Read-only protocol review. This memo does not
authorize a final test, select a gain or roster, or change a score.
Subject 30 was not encoded or scored for this note.

## Chronology

The dates below are the commit dates of the documents, except the
proposal PDF, whose creation stamp is 5 October 2026 and whose first
commit is 26 October 2026 (`96e0ef2`).

| Date | Document or result | Status |
| --- | --- | --- |
| 5 Oct 2026 | `docs/research_proposal.pdf` | Proposed the encoder and a public-dataset comparison. It names no subject and no split. |
| 26 Oct 2026 | `docs/methodology.md`, in the same initial commit | Restates that proposal. Records that the dataset and the split are unspecified. |
| 27 Oct 2026 | `docs/uci_har_pilot.md` (`ce6bee1`) | Approved as preparation. Assigns subject 30 as the pilot test subject and subject 1 as validation. The recognition measurement in that plan was not executed. |
| 27 Oct 2026 | Feasibility probe, recorded in the pilot note | Six windows from subjects 2–7 were encoded. One backward on subject 2 took zero optimizer steps. Subjects 1 and 30 were not encoded. |
| 27 Oct 2026 | Firing-gate pilot, `docs/uci_har_learning_pilot.md` | Run. No gain passed the gate, so the run took zero optimizer steps and measured no recognition accuracy. Subjects 1 and 30 were not encoded. |
| 27 Oct 2026 | Micro-learning, `docs/uci_har_micro_learning.md` | Run on subjects 20–23 as an exploratory weight update. Gain 4 was not selected. Subjects 1 and 30 were not encoded. |
| 27 Oct 2026 | `docs/uci_har_recognition_design.md` (`870774b`, then `7b4a33b`) | Specifies the subject-1 experiment. Names subject 30 as a sealed test for a later final test or a leave-one-subject-out fold. That later stage is marked not executed. |
| 27 Oct 2026 | `docs/uci_har_subject1_validation_results.md` (`315495c`) | Subject-1 validation was run and audited. Subject 30 stayed sealed. This is a validation score. |
| 27 Oct 2026 | `docs/uci_har_subject_level_evaluation_plan.md`, same commit | Written after that audit. States that nothing in the note has been run. Says subject 30 would be scored in a held-out fold or in a final test specified before opening. |
| 27 Oct 2026 | `docs/uci_har_stage_a_subject_held_out_protocol.md` (`aeeaece`) | Written before any Stage-A fold. Defines the 28-fold study of subjects 2–29. Says it does not define a scoring procedure for subject 30. |
| 28–30 Oct 2026 | Stage-A folds | Subjects 2–29 were each held out once. All 28 folds completed. |
| 30 Oct 2026 | `docs/uci_har_subject30_holdout_plan.md` (`984ebc3`) | Written after Stage A. Records the disagreement among earlier notes. It is not an earlier decision. |
| 30 Oct 2026 | `docs/uci_har_stage_a_paper_draft.md` | Reports the 28-fold study. Subject 30 has no result in it. |

## What each design did

The historical pilot, approved as preparation on 27 October, assigns
every window of subject 30 to test and every window of subject 1 to
validation. The other loaded subjects are train. That assignment was
fixed before any score. The same note says the plan has not been
executed as an activity-recognition result, and that no encoder pass
and no SNN pass was run on the alignment extract.

Loading the official extract is a separate fact. `load_uci_har` reads
the donor inertial files, which contain every subject, and the pilot
records 10,299 windows, including 383 windows whose subject id is 30
and 347 whose subject id is 1. That read aligns the files and counts
rows. It is not a selection of subject 30 as a scored test, and it is
not an encoding, a training run, or a score.

The feasibility probe, the firing-gate pilot, and the micro-learning
run are the limited real-window checks. They encode named windows from
the training-side ids, and the firing-gate run stops with zero
optimizer steps. None of them trains the recognition comparison, and
none of them encodes subject 30.

Subject-1 validation is the completed recognition comparison under the
27 October recognition design: calibration on subjects 25–29, a
representative fit on subjects 2–24, then a score of subject 1 only.
Subject 30 stayed sealed. The audited result is in
`docs/uci_har_subject1_validation_results.md`. It is not a test score.

Stage A is the study that was then specified and run. Its protocol,
committed before the campaign, holds out subjects 2–29 and leaves
subject 1 and subject 30 outside every fold. All 28 outer folds
completed. The numerical record is `docs/uci_har_stage_a_completion.md`.
The manuscript is `docs/uci_har_stage_a_paper_draft.md`.

Subject 30 is sealed. No Stage-A encoded-subject set contains it. The
planner rejects it. It has no accuracy, macro-F1, event count, or
confusion matrix in the Stage-A records.

## Whether a final-test procedure already existed

No executable subject-30 final-test protocol exists in a document
approved before Stage A.

Three earlier texts reserve the subject. None of them freezes an
algorithm that could be run.

- The pilot names subject 30 as its test subject for a one-split plan.
  That plan was approved as preparation and was not the recognition
  study that was run. It also forbids fitting on subject 30 and forbids
  choosing a gain from subject 30, and it defines no delta baseline and
  no accuracy claim.
- The recognition design, at `870774b` on 27 October, says subject 30
  remains sealed for a later final test or a specified
  leave-one-subject-out fold. Its sequence step 5 says each such fold
  repeats the calibration rule and then scores the held-out subject,
  including subject 30. The same file says that stage has not been
  executed. The sentence leaves two procedures open, and it does not
  name the training population, the calibration population, the step
  budget, or the metrics for a subject-30-only test.
- The subject-level plan, written the same day after the subject-1
  audit, says subject 30 is scored in the fold where it is held out, or
  in a later final test that is specified before it is opened. The note
  says nothing in it has been run. The second branch of that sentence
  requires a specification that the note does not contain.

The Stage-A protocol, committed later the same day and before any
Stage-A fold, is explicit: subject 30 stays an unopened final holdout,
and the protocol does not define a scoring procedure. The 30 October
holdout plan repeats that conclusion after the campaign. It is a later
summary of the gap. The gap is already present in the 27 October texts.

The original proposal supports a final comparison only at this level.
The decoded page says the method will be tested on a public activity
recognition dataset and compared with simpler spike encodings in
accuracy and in the number of events. The same page does not name UCI
HAR, a subject id, a holdout person, a gain, a threshold, or a
final-test roster. The 26 October methodology note, written from that
page, records the same omission. A public-dataset comparison is not a
subject-30 procedure.

## What remains unresolved

These choices are still unspecified. This memo does not fill them in.

- Whether subject 30 is scored at all.
- If it is scored, whether the score is one final test or a fold of a
  different cross-validation.
- The training subjects, and confirmation that subject 30 is absent
  from them.
- The calibration subjects, and whether any search is run.
- Which candidate lists, eligibility rule, and tie rule apply.
- Whether any completed subject-1 winner or any Stage-A winner may be
  reused. Stage A selected again inside each fold and does not supply
  one operating point.
- The optimizer step budget, the time and memory caps, and the scoring
  rule.
- Which metrics are published for one person, and how the 50% window
  overlap is stated with them.
- How the campaign manifest, which still reads `running`, would be
  closed.

A scientifically valid test would need a separate written protocol,
reviewed and committed before any subject-30 window is encoded. That
protocol would have to name the items above. Approval to write it is
not approval to run it, and this memo gives neither.

## The manuscript without a subject-30 result

The Stage-A manuscript can be presented honestly without a subject-30
result. It reports the executed 28-fold subject-held-out study, keeps
subjects 14 and 28 inside the mean, and states that the study is not
conventional leave-one-subject-out and not a sealed final test. Subject
1 remains the completed validation subject and is outside that mean.
Adding a subject-30 number later would be a new experiment under a
protocol that does not yet exist. It is not required to make the
Stage-A report accurate.

No factual error in the historical notes or in the manuscript required
a change during this review. Those files were left as committed.
