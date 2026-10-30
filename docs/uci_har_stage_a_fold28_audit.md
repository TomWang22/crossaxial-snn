# Stage-A held-out subject 28

Status: audited from the saved manifest, journal, score files, and
checkpoints. The models were not rerun. This is one outer fold of
the 28-fold post-validation subject-held-out protocol. This is not
conventional leave-one-subject-out cross-validation. Conventional
LOSOCV would train on the other 29 people, including subjects 1 and 30.

Held-out subject: 28.
Terminal status: complete.
Stop reason: None.
Calibration subjects: 24, 25, 26, 27, 29.
Representative-fit subjects: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23.
Subjects 1 and 30 stay outside Stage A.

Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials.

Optimizer steps recorded in the journal: 1968.
Inner-score rows: 360.
Outer-score rows: 764.
Journal/manifest optimizer mismatch: False.
Representative-fit losses: not recorded.
Peak recorded RSS bytes: 625885184.
Stage elapsed seconds: {'trajectory-calibration': 590.9952988750301, 'delta-calibration': 1700.7013504174538, 'trajectory-fit': 329.4808953749016, 'delta-fit': 324.86229766672477}.

Selected settings: {'delta': {'gain': 4.0, 'threshold_g': 0.05}, 'trajectory': {'gain': 4.0}}.

Saved outer scores:

- trajectory: accuracy 0.36387434554973824, macro-F1 0.32222726561078374, windows 382, raw encoder events 275770, neural spikes 100524, mean raw events/window 721.9109947643979, events/second 281.99648232984293, scoring optimizer steps 0.
  trajectory confusion, rows true and columns predicted: [[13, 1, 40, 0, 0, 0], [5, 2, 44, 0, 0, 0], [0, 0, 46, 0, 0, 0], [12, 14, 2, 5, 14, 25], [30, 13, 0, 0, 36, 0], [24, 7, 2, 8, 2, 37]]
  trajectory per-class precision, recall, and F1: {'WALKING': {'precision': 0.15476190476190477, 'recall': 0.24074074074074073, 'f1': 0.18840579710144928, 'support': 54}, 'WALKING_UPSTAIRS': {'precision': 0.05405405405405406, 'recall': 0.0392156862745098, 'f1': 0.045454545454545456, 'support': 51}, 'WALKING_DOWNSTAIRS': {'precision': 0.34328358208955223, 'recall': 1.0, 'f1': 0.5111111111111111, 'support': 46}, 'SITTING': {'precision': 0.38461538461538464, 'recall': 0.06944444444444445, 'f1': 0.11764705882352941, 'support': 72}, 'STANDING': {'precision': 0.6923076923076923, 'recall': 0.45569620253164556, 'f1': 0.549618320610687, 'support': 79}, 'LAYING': {'precision': 0.5967741935483871, 'recall': 0.4625, 'f1': 0.5211267605633803, 'support': 80}}
- delta: accuracy 0.39528795811518325, macro-F1 0.2798820234078887, windows 382, raw encoder events 26862, neural spikes 17424, mean raw events/window 70.31937172774869, events/second 27.46850458115183, scoring optimizer steps 0.
  delta confusion, rows true and columns predicted: [[54, 0, 0, 0, 0, 0], [50, 1, 0, 0, 0, 0], [28, 0, 18, 0, 0, 0], [0, 1, 0, 0, 0, 71], [5, 0, 0, 1, 0, 73], [1, 0, 0, 1, 0, 78]]
  delta per-class precision, recall, and F1: {'WALKING': {'precision': 0.391304347826087, 'recall': 1.0, 'f1': 0.5625, 'support': 54}, 'WALKING_UPSTAIRS': {'precision': 0.5, 'recall': 0.0196078431372549, 'f1': 0.03773584905660377, 'support': 51}, 'WALKING_DOWNSTAIRS': {'precision': 1.0, 'recall': 0.391304347826087, 'f1': 0.5625, 'support': 46}, 'SITTING': {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'support': 72}, 'STANDING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 79}, 'LAYING': {'precision': 0.35135135135135137, 'recall': 0.975, 'f1': 0.5165562913907285, 'support': 80}}
Trajectory/delta raw-event ratio: 10.266175266175265.

Checkpoint provenance:

- trajectory state-dict SHA-256 `8552db0839df30a1525b5b9340d5e13686c068da0d171b7975c323c9196a2dca`, file SHA-256 `7ad191332eee2499a6156d660c3574079c591d08863e58d9ff3d29b222509398`.
- delta state-dict SHA-256 `7b316a69d5cd108bd257027d2f2e031bd0e779e622fd9742834d7f4e260d90a7`, file SHA-256 `2df73af7d5f48aa8cbdc15c8cc70bb8d2c4fa944ff77a1765e6f90cf80b0987c`.

Audit failures: none.
