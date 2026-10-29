# Stage-A campaign summary

Preliminary equal-subject summary, n=16 of 28, not a completed campaign result.

This is not conventional leave-one-subject-out cross-validation.
Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials. Means give every completed subject equal weight
and do not pool windows. Subjects 1 and 30 are outside the mean.
Incomplete and partial-score folds stay in the manifest and stay out
of the published means.

n_accuracy: 16 of 28
n_macro_f1: 16 of 28
trajectory_accuracy: 0.4982677985489947
delta_accuracy: 0.36496413971715214
trajectory_macro_f1: 0.4669010071093405
delta_macro_f1: 0.2493562848894198
trajectory_mean_raw_events_per_window: 853.5432877020743
delta_mean_raw_events_per_window: 83.6195478447553
trajectory_events_per_second: 333.4153467586228
delta_events_per_second: 32.663885876857535

The raw-event means and events/second above count encoder events.
They are separate from SNN output spikes. Representative-fit losses
are not recorded. These equal-subject means do not estimate hardware
energy and are not a significance test.

Subject 14 is an adverse trajectory accuracy result and remains in
the 16-subject mean. Trajectory is correct on 110 of 323 windows and
delta on 119, nine additional correct delta windows. Its trajectory
accuracy is 0.34055727554179566 and its delta accuracy is
0.3684210526315789.

Manifest:

- subject 2: complete
- subject 3: complete
- subject 4: complete
- subject 5: complete
- subject 6: complete
- subject 7: complete
- subject 8: complete
- subject 9: complete
- subject 10: complete
- subject 11: complete
- subject 12: complete
- subject 13: complete
- subject 14: complete
- subject 15: complete
- subject 16: complete
- subject 17: complete
- subject 18: not-started
- subject 19: not-started
- subject 20: not-started
- subject 21: not-started
- subject 22: not-started
- subject 23: not-started
- subject 24: not-started
- subject 25: not-started
- subject 26: not-started
- subject 27: not-started
- subject 28: not-started
- subject 29: not-started

Folds audited in this batch:

- subject 13: complete, consistent=True
- subject 14: complete, consistent=True
- subject 15: complete, consistent=True
- subject 16: complete, consistent=True
- subject 17: complete, consistent=True
