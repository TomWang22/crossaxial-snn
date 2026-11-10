# Stage-A campaign summary

Preliminary equal-subject summary, n=11 of 28, not a completed campaign result.

This is not conventional leave-one-subject-out cross-validation.
Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials. Means give every completed subject equal weight
and do not pool windows. Subjects 1 and 30 are outside the mean.
Incomplete and partial-score folds stay in the manifest and stay out
of the published means.

n_accuracy: 11 of 28
n_macro_f1: 11 of 28
trajectory_accuracy: 0.5162287126809201
delta_accuracy: 0.3605782231371776
trajectory_macro_f1: 0.47265968639352973
delta_macro_f1: 0.24044026073320968
trajectory_mean_raw_events_per_window: 890.5642312647586
delta_mean_raw_events_per_window: 85.91761092616133
trajectory_events_per_second: 347.87665283779637
delta_events_per_second: 33.56156676803176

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
- subject 13: not-started
- subject 14: not-started
- subject 15: not-started
- subject 16: not-started
- subject 17: not-started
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

- subject 10: complete, consistent=True
- subject 11: complete, consistent=True
- subject 12: complete, consistent=True
