# Plan for later subject-level evaluation

Current status, 30 October 2026. This note is an earlier plan. Its proposal that subject 30 be scored in the fold where it is held out was not adopted. Stage A, specified afterward, held out subjects 2–29 only and did not score subject 30. That choice remains unresolved. See `uci_har_stage_a_subject_held_out_protocol.md`, `uci_har_stage_a_completion.md`, `uci_har_stage_a_paper_draft.md`, and `uci_har_subject30_holdout_plan.md`.

Status: written after the subject-1 validation audit. Nothing in this note
has been run. Subject 30 stays sealed. Subject 1 is not scored again from
this note.

The subject-1 result is one validation comparison. It does not choose a new
gain, a new threshold, a new schedule, or a new architecture.

## Prespecified experiment

The recognition design already names the next subject-level experiment.
Leave-one-subject-out is a separate stage, started only after the subject-1
comparison has been reported. Each fold repeats the same calibration rule
on that fold's training subjects. The held-out subject is scored only after
that fold's own settings are frozen. Subject 30 is scored in the fold where
it is held out, or in a later final test that is specified before it is
opened. A validation score remains a validation score. A leave-one-subject-out
score is not produced by reusing the subject-1 checkpoints as if they were
the frozen setting for every future fold.

That stage keeps the current trajectory encoder, the current delta rule,
the six-class network, the subject-disjoint fit rule, and the rule that a
stopped fold does not open its held-out subject. The unequal calibration
budgets stay visible. The 50% overlap limitation stays attached to any
window table.

## Exploratory extensions

The items below are not part of the prespecified leave-one-subject-out
stage. Each one would be a new experiment and would need its own approval.
None of them is a correction of the completed subject-1 comparison.

- A controlled encoding trial that adds a first-sample delta event, or that
  changes the 0.05 g threshold, to test the stationary-silence hypothesis.
  The subject-1 numbers motivate the question. They do not answer it.
- Any retune of gain or threshold that uses subject 1, the confusion
  matrices, or the event counts as the selection criterion.
- Class weights, a second training pass, or a larger fit cap, chosen after
  seeing the stationary errors.
- A hardware energy measurement, or any claim that raw event count is
  energy. This comparison recorded encoder events and neural spikes only.
- Scoring subject 30, or scoring subject 1 again, outside the prespecified
  stage above.

If an exploratory encoding change is later approved, it gets a new frozen
comparison. It does not replace the numbers in
`docs/uci_har_subject1_validation_results.md`.
