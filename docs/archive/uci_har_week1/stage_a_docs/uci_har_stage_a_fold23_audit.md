# Stage-A held-out subject 23

Status: audited from the saved manifest, journal, score files, and
checkpoints. The models were not rerun. This is one outer fold of
the 28-fold post-validation subject-held-out protocol. This is not
conventional leave-one-subject-out cross-validation. Conventional
LOSOCV would train on the other 29 people, including subjects 1 and 30.

Held-out subject: 23.
Terminal status: complete.
Stop reason: None.
Calibration subjects: 25, 26, 27, 28, 29.
Representative-fit subjects: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24.
Subjects 1 and 30 stay outside Stage A.

Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials.

Optimizer steps recorded in the journal: 1968.
Inner-score rows: 360.
Outer-score rows: 744.
Journal/manifest optimizer mismatch: False.
Representative-fit losses: not recorded.
Peak recorded RSS bytes: 612503552.
Stage elapsed seconds: {'trajectory-calibration': 723.7259267917834, 'delta-calibration': 2236.9896517079324, 'trajectory-fit': 382.4091262081638, 'delta-fit': 468.2049830839969}.

Selected settings: {'delta': {'gain': 4.0, 'threshold_g': 0.05}, 'trajectory': {'gain': 4.0}}.

Saved outer scores:

- trajectory: accuracy 0.5725806451612904, macro-F1 0.5215855185024741, windows 372, raw encoder events 347062, neural spikes 129781, mean raw events/window 932.9623655913979, events/second 364.4384240591398, scoring optimizer steps 0.
  trajectory confusion, rows true and columns predicted: [[49, 4, 6, 0, 0, 0], [31, 17, 3, 0, 0, 0], [4, 0, 50, 0, 0, 0], [22, 0, 4, 18, 0, 24], [7, 33, 1, 10, 8, 9], [0, 0, 0, 1, 0, 71]]
  trajectory per-class precision, recall, and F1: {'WALKING': {'precision': 0.4336283185840708, 'recall': 0.8305084745762712, 'f1': 0.5697674418604651, 'support': 59}, 'WALKING_UPSTAIRS': {'precision': 0.3148148148148148, 'recall': 0.3333333333333333, 'f1': 0.3238095238095238, 'support': 51}, 'WALKING_DOWNSTAIRS': {'precision': 0.78125, 'recall': 0.9259259259259259, 'f1': 0.847457627118644, 'support': 54}, 'SITTING': {'precision': 0.6206896551724138, 'recall': 0.2647058823529412, 'f1': 0.3711340206185567, 'support': 68}, 'STANDING': {'precision': 1.0, 'recall': 0.11764705882352941, 'f1': 0.21052631578947367, 'support': 68}, 'LAYING': {'precision': 0.6826923076923077, 'recall': 0.9861111111111112, 'f1': 0.8068181818181818, 'support': 72}}
- delta: accuracy 0.3575268817204301, macro-F1 0.21496430442979397, windows 372, raw encoder events 34231, neural spikes 21022, mean raw events/window 92.01881720430107, events/second 35.944850470430104, scoring optimizer steps 0.
  delta confusion, rows true and columns predicted: [[7, 0, 52, 0, 0, 0], [29, 1, 21, 0, 0, 0], [1, 0, 53, 0, 0, 0], [0, 0, 1, 0, 1, 66], [0, 0, 0, 1, 0, 67], [0, 0, 0, 0, 0, 72]]
  delta per-class precision, recall, and F1: {'WALKING': {'precision': 0.1891891891891892, 'recall': 0.11864406779661017, 'f1': 0.14583333333333334, 'support': 59}, 'WALKING_UPSTAIRS': {'precision': 1.0, 'recall': 0.0196078431372549, 'f1': 0.038461538461538464, 'support': 51}, 'WALKING_DOWNSTAIRS': {'precision': 0.41732283464566927, 'recall': 0.9814814814814815, 'f1': 0.585635359116022, 'support': 54}, 'SITTING': {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'support': 68}, 'STANDING': {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'support': 68}, 'LAYING': {'precision': 0.35121951219512193, 'recall': 1.0, 'f1': 0.51985559566787, 'support': 72}}
Trajectory/delta raw-event ratio: 10.13882153603459.

Checkpoint provenance:

- trajectory state-dict SHA-256 `d6b15d1fbd976294d7248e616026ab6227511d92a67f2006e06485b5b8410333`, file SHA-256 `fb1000604d783a610877a11aabbcb0fe9e3f99fb778fc2799b4d6fca947fae2a`.
- delta state-dict SHA-256 `0296c61877e1bf1cc7d9bfd59c4e92459e9e0d8ceff1a122e63c50dae2e80c8f`, file SHA-256 `71f1985e098e3d28729e4c7f9e577bd0e95c70c23a1f7f95bff6a093ed83437c`.

Audit failures: none.
