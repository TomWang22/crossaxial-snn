# Stage-A campaign summary

Completed campaign result.

This is not conventional leave-one-subject-out cross-validation.
Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials. Means give every completed subject equal weight
and do not pool windows. Subjects 1 and 30 are outside the mean.
Incomplete and partial-score folds stay in the manifest and stay out
of the published means.

n_accuracy: 28 of 28
n_macro_f1: 28 of 28
trajectory_accuracy: 0.48878559404047695
delta_accuracy: 0.3622990057189105
trajectory_macro_f1: 0.4484064075301526
delta_macro_f1: 0.24606455658851178
trajectory_mean_raw_events_per_window: 807.5335419403864
delta_mean_raw_events_per_window: 78.95289159964196
trajectory_events_per_second: 315.4427898204635
delta_events_per_second: 30.840973281110134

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
- subject 28: complete
- subject 29: complete

Folds audited in this batch:

- subject 28: complete, consistent=True
- subject 29: complete, consistent=True

Draft notes from the saved records:

The raw-event means and events/second above count encoder events.
They are separate from SNN output spikes. The equal-subject mean of
spikes per window is 271.5836717877393 for trajectory and
49.19150579098262 for delta. The sums of the 28 fold spike totals are
2549577 trajectory spikes and 465328 delta spikes. Representative-fit
losses are not recorded. These means do not estimate hardware energy
and are not a significance test.

This is the 28-fold post-validation subject-held-out Stage A result.
Subject 30 remains sealed and is outside this result. Official UCI HAR
windows overlap by 50%.

The equal-subject mean of trajectory accuracy minus delta accuracy is
0.1264865883215664. The equal-subject mean of trajectory minus delta
raw events per window is 728.5806503407445.

Trajectory calibration searches 3 gains and delta searches 9
gain-threshold pairs. Every completed fold selected delta gain 4 at
0.05 g. Trajectory gain 4 was selected for 24 folds. Trajectory gain 2
was selected for subjects 25, 26, 27, and 29, after subject 24 entered
the calibration group.

Subject 14 remains an adverse trajectory accuracy result: trajectory
is correct on 110 of 323 windows and delta on 119. Subject 28 is a
second adverse result and remains in the mean: trajectory is correct
on 139 of 382 windows and delta on 151. Subjects 9, 12, and 21 remain
small positive trajectory gaps of 0.00694444444444442, 0.015625, and
0.004901960784313764.
