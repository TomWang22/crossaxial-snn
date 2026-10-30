# Stage-A held-out subject 18

Status: audited from the saved manifest, journal, score files, and
checkpoints. The models were not rerun. This is one outer fold of
the 28-fold post-validation subject-held-out protocol. This is not
conventional leave-one-subject-out cross-validation. Conventional
LOSOCV would train on the other 29 people, including subjects 1 and 30.

Held-out subject: 18.
Terminal status: complete.
Stop reason: None.
Calibration subjects: 25, 26, 27, 28, 29.
Representative-fit subjects: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23, 24.
Subjects 1 and 30 stay outside Stage A.

Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials.

Optimizer steps recorded in the journal: 1968.
Inner-score rows: 360.
Outer-score rows: 728.
Journal/manifest optimizer mismatch: False.
Representative-fit losses: not recorded.
Peak recorded RSS bytes: 593903616.
Stage elapsed seconds: {'trajectory-calibration': 601.6188926673494, 'delta-calibration': 1844.0148322908208, 'trajectory-fit': 357.34932562476024, 'delta-fit': 448.43844770779833}.

Selected settings: {'delta': {'gain': 4.0, 'threshold_g': 0.05}, 'trajectory': {'gain': 4.0}}.

Saved outer scores:

- trajectory: accuracy 0.4642857142857143, macro-F1 0.44600111173026297, windows 364, raw encoder events 209430, neural spikes 80704, mean raw events/window 575.3571428571429, events/second 224.74888392857144, scoring optimizer steps 0.
  trajectory confusion, rows true and columns predicted: [[29, 27, 0, 0, 0, 0], [28, 27, 2, 0, 1, 0], [28, 13, 13, 0, 1, 0], [0, 2, 0, 11, 12, 32], [16, 13, 2, 0, 42, 0], [0, 0, 0, 18, 0, 47]]
  trajectory per-class precision, recall, and F1: {'WALKING': {'precision': 0.2871287128712871, 'recall': 0.5178571428571429, 'f1': 0.36942675159235666, 'support': 56}, 'WALKING_UPSTAIRS': {'precision': 0.32926829268292684, 'recall': 0.46551724137931033, 'f1': 0.38571428571428573, 'support': 58}, 'WALKING_DOWNSTAIRS': {'precision': 0.7647058823529411, 'recall': 0.23636363636363636, 'f1': 0.3611111111111111, 'support': 55}, 'SITTING': {'precision': 0.3793103448275862, 'recall': 0.19298245614035087, 'f1': 0.2558139534883721, 'support': 57}, 'STANDING': {'precision': 0.75, 'recall': 0.5753424657534246, 'f1': 0.6511627906976745, 'support': 73}, 'LAYING': {'precision': 0.5949367088607594, 'recall': 0.7230769230769231, 'f1': 0.6527777777777778, 'support': 65}}
- delta: accuracy 0.34065934065934067, macro-F1 0.24984833164812945, windows 364, raw encoder events 21156, neural spikes 13042, mean raw events/window 58.120879120879124, events/second 22.70346840659341, scoring optimizer steps 0.
  delta confusion, rows true and columns predicted: [[32, 10, 14, 0, 0, 0], [46, 8, 4, 0, 0, 0], [26, 10, 19, 0, 0, 0], [0, 0, 0, 0, 0, 57], [0, 0, 0, 0, 0, 73], [0, 0, 0, 0, 0, 65]]
  delta per-class precision, recall, and F1: {'WALKING': {'precision': 0.3076923076923077, 'recall': 0.5714285714285714, 'f1': 0.4, 'support': 56}, 'WALKING_UPSTAIRS': {'precision': 0.2857142857142857, 'recall': 0.13793103448275862, 'f1': 0.18604651162790697, 'support': 58}, 'WALKING_DOWNSTAIRS': {'precision': 0.5135135135135135, 'recall': 0.34545454545454546, 'f1': 0.41304347826086957, 'support': 55}, 'SITTING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 57}, 'STANDING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 73}, 'LAYING': {'precision': 0.3333333333333333, 'recall': 1.0, 'f1': 0.5, 'support': 65}}
Trajectory/delta raw-event ratio: 9.89931934203063.

Checkpoint provenance:

- trajectory state-dict SHA-256 `045dff7f386df6b759563f7de2581d5d9481864e56263405a3f11d5a510de751`, file SHA-256 `2394a132d8e53ba25ed61648fd5dd4d650aa0eeb88124e7a83cb64c163fdfad1`.
- delta state-dict SHA-256 `2b91516e18876795ddc96b7ed00149d572cc77228c53c22d40b57181694aa492`, file SHA-256 `3e8befb83872ecbcd9827e85336479ca7266c16b1c02ac8246a048182f76c079`.

Audit failures: none.
