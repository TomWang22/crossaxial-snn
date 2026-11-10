# Stage-A campaign summary

Preliminary equal-subject summary, n=21 of 28, not a completed campaign result.

This is not conventional leave-one-subject-out cross-validation.
Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials. Means give every completed subject equal weight
and do not pool windows. Subjects 1 and 30 are outside the mean.
Incomplete and partial-score folds stay in the manifest and stay out
of the published means.

n_accuracy: 21 of 28
n_macro_f1: 21 of 28
trajectory_accuracy: 0.5004122348401935
delta_accuracy: 0.3620432958675413
trajectory_macro_f1: 0.4684441690820191
delta_macro_f1: 0.2480621581555491
trajectory_mean_raw_events_per_window: 839.8246981451653
delta_mean_raw_events_per_window: 81.61098601218312
trajectory_events_per_second: 328.05652271295514
delta_events_per_second: 31.879291411009028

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
- subject 18: complete
- subject 19: complete
- subject 20: complete
- subject 21: complete
- subject 22: complete
- subject 23: not-started
- subject 24: not-started
- subject 25: not-started
- subject 26: not-started
- subject 27: not-started
- subject 28: not-started
- subject 29: not-started

Folds audited in this batch:

- subject 18: complete, consistent=True
- subject 19: complete, consistent=True
- subject 20: complete, consistent=True
- subject 21: complete, consistent=True
- subject 22: complete, consistent=True
