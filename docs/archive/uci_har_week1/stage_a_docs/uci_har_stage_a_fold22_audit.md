# Stage-A held-out subject 22

Status: audited from the saved manifest, journal, score files, and
checkpoints. The models were not rerun. This is one outer fold of
the 28-fold post-validation subject-held-out protocol. This is not
conventional leave-one-subject-out cross-validation. Conventional
LOSOCV would train on the other 29 people, including subjects 1 and 30.

Held-out subject: 22.
Terminal status: complete.
Stop reason: None.
Calibration subjects: 25, 26, 27, 28, 29.
Representative-fit subjects: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 24.
Subjects 1 and 30 stay outside Stage A.

Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials.

Optimizer steps recorded in the journal: 1968.
Inner-score rows: 360.
Outer-score rows: 642.
Journal/manifest optimizer mismatch: False.
Representative-fit losses: not recorded.
Peak recorded RSS bytes: 593903616.
Stage elapsed seconds: {'trajectory-calibration': 719.0903002503328, 'delta-calibration': 2470.2190049579367, 'trajectory-fit': 736.3870610417798, 'delta-fit': 828.6644286671653}.

Selected settings: {'delta': {'gain': 4.0, 'threshold_g': 0.05}, 'trajectory': {'gain': 4.0}}.

Saved outer scores:

- trajectory: accuracy 0.4672897196261682, macro-F1 0.4396640506823278, windows 321, raw encoder events 286048, neural spikes 109049, mean raw events/window 891.1152647975077, events/second 348.09190031152644, scoring optimizer steps 0.
  trajectory confusion, rows true and columns predicted: [[2, 5, 39, 0, 0, 0], [3, 20, 19, 0, 0, 0], [0, 0, 36, 0, 0, 0], [0, 0, 0, 7, 0, 55], [14, 3, 0, 0, 46, 0], [0, 0, 0, 33, 0, 39]]
  trajectory per-class precision, recall, and F1: {'WALKING': {'precision': 0.10526315789473684, 'recall': 0.043478260869565216, 'f1': 0.06153846153846154, 'support': 46}, 'WALKING_UPSTAIRS': {'precision': 0.7142857142857143, 'recall': 0.47619047619047616, 'f1': 0.5714285714285714, 'support': 42}, 'WALKING_DOWNSTAIRS': {'precision': 0.3829787234042553, 'recall': 1.0, 'f1': 0.5538461538461539, 'support': 36}, 'SITTING': {'precision': 0.175, 'recall': 0.11290322580645161, 'f1': 0.13725490196078433, 'support': 62}, 'STANDING': {'precision': 1.0, 'recall': 0.7301587301587301, 'f1': 0.8440366972477065, 'support': 63}, 'LAYING': {'precision': 0.4148936170212766, 'recall': 0.5416666666666666, 'f1': 0.46987951807228917, 'support': 72}}
- delta: accuracy 0.35202492211838005, macro-F1 0.2405549041321955, windows 321, raw encoder events 25737, neural spikes 15499, mean raw events/window 80.17757009345794, events/second 31.31936331775701, scoring optimizer steps 0.
  delta confusion, rows true and columns predicted: [[13, 0, 33, 0, 0, 0], [34, 3, 5, 0, 0, 0], [6, 0, 30, 0, 0, 0], [0, 0, 0, 0, 0, 62], [3, 0, 3, 0, 0, 57], [0, 0, 5, 0, 0, 67]]
  delta per-class precision, recall, and F1: {'WALKING': {'precision': 0.23214285714285715, 'recall': 0.2826086956521739, 'f1': 0.2549019607843137, 'support': 46}, 'WALKING_UPSTAIRS': {'precision': 1.0, 'recall': 0.07142857142857142, 'f1': 0.13333333333333333, 'support': 42}, 'WALKING_DOWNSTAIRS': {'precision': 0.39473684210526316, 'recall': 0.8333333333333334, 'f1': 0.5357142857142857, 'support': 36}, 'SITTING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 62}, 'STANDING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 63}, 'LAYING': {'precision': 0.3602150537634409, 'recall': 0.9305555555555556, 'f1': 0.5193798449612403, 'support': 72}}
Trajectory/delta raw-event ratio: 11.114271282589268.

Checkpoint provenance:

- trajectory state-dict SHA-256 `cc2c5307bc8d4c3b136bcb135b3bbf74e6a4c10cc4b4f6dbd86877fe2d8114ea`, file SHA-256 `b4fcaec15a80ae32b95b4f2e62fd572ed0d478770e1e1b6343010eb105c5929e`.
- delta state-dict SHA-256 `84ceff9af0b9ef24759076c0ee6ff9c79a6228fdfaf56eb28725c1ac02e9c04c`, file SHA-256 `47ee24b8c5f0a6bafd05a30b822d48abc57c77c22a8e4dcdb642011c73d3fd59`.

Audit failures: none.
