# Stage-A held-out subject 12

Status: audited from the saved manifest, journal, score files, and
checkpoints. The models were not rerun. This is one outer fold of
the 28-fold post-validation subject-held-out protocol. This is not
conventional leave-one-subject-out cross-validation. Conventional
LOSOCV would train on the other 29 people, including subjects 1 and 30.

Held-out subject: 12.
Terminal status: complete.
Stop reason: None.
Calibration subjects: 25, 26, 27, 28, 29.
Representative-fit subjects: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24.
Subjects 1 and 30 stay outside Stage A.

Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials.

Optimizer steps recorded in the journal: 1968.
Inner-score rows: 360.
Outer-score rows: 640.
Journal/manifest optimizer mismatch: False.
Representative-fit losses: not recorded.
Peak recorded RSS bytes: 584118272.
Stage elapsed seconds: {'trajectory-calibration': 644.3013943331316, 'delta-calibration': 1659.3737889579497, 'trajectory-fit': 257.957339333836, 'delta-fit': 267.6052892501466}.

Selected settings: {'delta': {'gain': 4.0, 'threshold_g': 0.05}, 'trajectory': {'gain': 4.0}}.

Saved outer scores:

- trajectory: accuracy 0.36875, macro-F1 0.35601226285814297, windows 320, raw encoder events 272374, neural spikes 94671, mean raw events/window 851.16875, events/second 332.48779296875, scoring optimizer steps 0.
  trajectory confusion, rows true and columns predicted: [[15, 0, 35, 0, 0, 0], [18, 14, 20, 0, 0, 0], [2, 0, 44, 0, 0, 0], [12, 0, 1, 10, 3, 25], [18, 13, 0, 0, 30, 0], [27, 3, 1, 24, 0, 5]]
  trajectory per-class precision, recall, and F1: {'WALKING': {'precision': 0.16304347826086957, 'recall': 0.3, 'f1': 0.2112676056338028, 'support': 50}, 'WALKING_UPSTAIRS': {'precision': 0.4666666666666667, 'recall': 0.2692307692307692, 'f1': 0.34146341463414637, 'support': 52}, 'WALKING_DOWNSTAIRS': {'precision': 0.43564356435643564, 'recall': 0.9565217391304348, 'f1': 0.5986394557823129, 'support': 46}, 'SITTING': {'precision': 0.29411764705882354, 'recall': 0.19607843137254902, 'f1': 0.23529411764705882, 'support': 51}, 'STANDING': {'precision': 0.9090909090909091, 'recall': 0.4918032786885246, 'f1': 0.6382978723404256, 'support': 61}, 'LAYING': {'precision': 0.16666666666666666, 'recall': 0.08333333333333333, 'f1': 0.1111111111111111, 'support': 60}}
- delta: accuracy 0.353125, macro-F1 0.2604641376322792, windows 320, raw encoder events 25043, neural spikes 15899, mean raw events/window 78.259375, events/second 30.570068359375, scoring optimizer steps 0.
  delta confusion, rows true and columns predicted: [[10, 0, 40, 0, 0, 0], [38, 10, 4, 0, 0, 0], [11, 0, 35, 0, 0, 0], [0, 0, 0, 0, 0, 51], [1, 1, 0, 2, 0, 57], [0, 2, 0, 0, 0, 58]]
  delta per-class precision, recall, and F1: {'WALKING': {'precision': 0.16666666666666666, 'recall': 0.2, 'f1': 0.18181818181818182, 'support': 50}, 'WALKING_UPSTAIRS': {'precision': 0.7692307692307693, 'recall': 0.19230769230769232, 'f1': 0.3076923076923077, 'support': 52}, 'WALKING_DOWNSTAIRS': {'precision': 0.4430379746835443, 'recall': 0.7608695652173914, 'f1': 0.56, 'support': 46}, 'SITTING': {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'support': 51}, 'STANDING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 61}, 'LAYING': {'precision': 0.3493975903614458, 'recall': 0.9666666666666667, 'f1': 0.5132743362831859, 'support': 60}}
Trajectory/delta raw-event ratio: 10.876252845106418.

Checkpoint provenance:

- trajectory state-dict SHA-256 `0218828d146aba8280137109ffcb4472923c9b7c9e215555367f19c568e2134c`, file SHA-256 `9468ceebc409c7d51667ea20aff8d0e4f046b21ef150f84c5db54edf7c330ab6`.
- delta state-dict SHA-256 `c2e5722f0021e60302126dd87002243755b5c4d28ab37e6e0dd50c2e58e52322`, file SHA-256 `97bd06eab1ba09a2804b09ccae292cae8e261c3c4036cf976b51cac4637d28f7`.

Audit failures: none.
