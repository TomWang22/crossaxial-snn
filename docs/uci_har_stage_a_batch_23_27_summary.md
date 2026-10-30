# Stage-A campaign summary

Preliminary equal-subject summary, n=26 of 28, not a completed campaign result.

This is not conventional leave-one-subject-out cross-validation.
Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials. Means give every completed subject equal weight
and do not pool windows. Subjects 1 and 30 are outside the mean.
Incomplete and partial-score folds stay in the manifest and stay out
of the published means.

n_accuracy: 26 of 28
n_macro_f1: 26 of 28
trajectory_accuracy: 0.4969599806494593
delta_accuracy: 0.3612125408645933
trajectory_macro_f1: 0.4586921230176972
delta_macro_f1: 0.2459216735403403
trajectory_mean_raw_events_per_window: 812.5585525235742
delta_mean_raw_events_per_window: 79.47645214818938
trajectory_events_per_second: 317.4056845795212
delta_events_per_second: 31.04548912038647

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
- subject 23: complete
- subject 24: complete
- subject 25: complete
- subject 26: complete
- subject 27: complete
- subject 28: not-started
- subject 29: not-started

Folds audited in this batch:

- subject 23: complete, consistent=True
- subject 24: complete, consistent=True
- subject 25: complete, consistent=True
- subject 26: complete, consistent=True
- subject 27: complete, consistent=True
