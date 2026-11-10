# Stage-A campaign summary

Preliminary equal-subject summary, n=8 of 28, not a completed campaign result.

This is not conventional leave-one-subject-out cross-validation.
Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials. Means give every completed subject equal weight
and do not pool windows. Subjects 1 and 30 are outside the mean.
Incomplete and partial-score folds stay in the manifest and stay out
of the published means.

n_accuracy: 8 of 28
n_macro_f1: 8 of 28
trajectory_accuracy: 0.5359786520924693
delta_accuracy: 0.35822734578933607
trajectory_macro_f1: 0.48380745249520185
delta_macro_f1: 0.23626981450149678
trajectory_mean_raw_events_per_window: 906.2797043260146
delta_mean_raw_events_per_window: 88.1193624673386
trajectory_events_per_second: 354.01550950234946
delta_events_per_second: 34.42162596380414

The raw-event means and events/second above count encoder events.
They are separate from SNN output spikes. Saved spike totals are
97588 trajectory and 14218 delta for subject 7, 103114 and 19005
for subject 8, and 85934 and 14105 for subject 9. Representative-fit
losses are not recorded. These equal-subject means do not estimate
hardware energy and are not a significance test.

Paired trajectory-minus-delta accuracy on the eight completed subjects
is 0.19205298013245037, 0.21407624633431083, 0.17665615141955832,
0.11258278145695366, 0.21846153846153843, 0.30194805194805197,
0.19928825622775798, and 0.00694444444444442, in subject order 2
through 9. Subject 9 is the small end of that range: trajectory was
correct on 95 of 288 windows and delta on 93, two additional
trajectory predictions. Its trajectory macro-F1 is
0.27875490009691367 and its delta macro-F1 is
0.18121702259305303.

Manifest:

- subject 2: complete
- subject 3: complete
- subject 4: complete
- subject 5: complete
- subject 6: complete
- subject 7: complete
- subject 8: complete
- subject 9: complete
- subject 10: not-started
- subject 11: not-started
- subject 12: not-started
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

- subject 7: complete, consistent=True
- subject 8: complete, consistent=True
- subject 9: complete, consistent=True
