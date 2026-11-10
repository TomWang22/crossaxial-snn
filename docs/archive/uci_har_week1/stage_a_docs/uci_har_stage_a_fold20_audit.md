# Stage-A held-out subject 20

Status: audited from the saved manifest, journal, score files, and
checkpoints. The models were not rerun. This is one outer fold of
the 28-fold post-validation subject-held-out protocol. This is not
conventional leave-one-subject-out cross-validation. Conventional
LOSOCV would train on the other 29 people, including subjects 1 and 30.

Held-out subject: 20.
Terminal status: complete.
Stop reason: None.
Calibration subjects: 25, 26, 27, 28, 29.
Representative-fit subjects: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24.
Subjects 1 and 30 stay outside Stage A.

Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials.

Optimizer steps recorded in the journal: 1968.
Inner-score rows: 360.
Outer-score rows: 708.
Journal/manifest optimizer mismatch: False.
Representative-fit losses: not recorded.
Peak recorded RSS bytes: 593903616.
Stage elapsed seconds: {'trajectory-calibration': 507.1542567079887, 'delta-calibration': 3157.5593770002015, 'trajectory-fit': 914.9882428329438, 'delta-fit': 1248.2950991666876}.

Selected settings: {'delta': {'gain': 4.0, 'threshold_g': 0.05}, 'trajectory': {'gain': 4.0}}.

Saved outer scores:

- trajectory: accuracy 0.5819209039548022, macro-F1 0.4974537284442742, windows 354, raw encoder events 308061, neural spikes 106981, mean raw events/window 870.228813559322, events/second 339.93313029661016, scoring optimizer steps 0.
  trajectory confusion, rows true and columns predicted: [[24, 0, 27, 0, 0, 0], [15, 6, 29, 0, 1, 0], [0, 0, 45, 0, 0, 0], [4, 0, 3, 5, 15, 39], [7, 1, 0, 0, 65, 0], [0, 0, 0, 7, 0, 61]]
  trajectory per-class precision, recall, and F1: {'WALKING': {'precision': 0.48, 'recall': 0.47058823529411764, 'f1': 0.4752475247524752, 'support': 51}, 'WALKING_UPSTAIRS': {'precision': 0.8571428571428571, 'recall': 0.11764705882352941, 'f1': 0.20689655172413793, 'support': 51}, 'WALKING_DOWNSTAIRS': {'precision': 0.4326923076923077, 'recall': 1.0, 'f1': 0.6040268456375839, 'support': 45}, 'SITTING': {'precision': 0.4166666666666667, 'recall': 0.07575757575757576, 'f1': 0.1282051282051282, 'support': 66}, 'STANDING': {'precision': 0.8024691358024691, 'recall': 0.8904109589041096, 'f1': 0.8441558441558441, 'support': 73}, 'LAYING': {'precision': 0.61, 'recall': 0.8970588235294118, 'f1': 0.7261904761904762, 'support': 68}}
- delta: accuracy 0.3361581920903955, macro-F1 0.2331306191687871, windows 354, raw encoder events 29560, neural spikes 17713, mean raw events/window 83.50282485875707, events/second 32.61829096045198, scoring optimizer steps 0.
  delta confusion, rows true and columns predicted: [[19, 0, 32, 0, 0, 0], [36, 3, 12, 0, 0, 0], [15, 0, 30, 0, 0, 0], [0, 0, 2, 0, 0, 64], [3, 2, 5, 0, 0, 63], [1, 0, 0, 0, 0, 67]]
  delta per-class precision, recall, and F1: {'WALKING': {'precision': 0.25675675675675674, 'recall': 0.37254901960784315, 'f1': 0.304, 'support': 51}, 'WALKING_UPSTAIRS': {'precision': 0.6, 'recall': 0.058823529411764705, 'f1': 0.10714285714285714, 'support': 51}, 'WALKING_DOWNSTAIRS': {'precision': 0.37037037037037035, 'recall': 0.6666666666666666, 'f1': 0.47619047619047616, 'support': 45}, 'SITTING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 66}, 'STANDING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 73}, 'LAYING': {'precision': 0.34536082474226804, 'recall': 0.9852941176470589, 'f1': 0.5114503816793893, 'support': 68}}
Trajectory/delta raw-event ratio: 10.421549391069012.

Checkpoint provenance:

- trajectory state-dict SHA-256 `e06404547fc1e60481ec5a44096cf25914dbf80a2a97e82eea1373251ed904c1`, file SHA-256 `ccbe33b6aaa68a72ad65de0447876b671c2eaf3931e2f8058180b9db5e7ae6b3`.
- delta state-dict SHA-256 `6c3b93933a35344df99db332a88601f1f09ee23cb29495f5c83545191823e043`, file SHA-256 `b8ee68f139e5cbe6c64a61b3fb2a712990c78607e7910fd10fb8dc5d435245d2`.

Audit failures: none.
