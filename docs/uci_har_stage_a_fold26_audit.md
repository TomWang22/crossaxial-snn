# Stage-A held-out subject 26

Status: audited from the saved manifest, journal, score files, and
checkpoints. The models were not rerun. This is one outer fold of
the 28-fold post-validation subject-held-out protocol. This is not
conventional leave-one-subject-out cross-validation. Conventional
LOSOCV would train on the other 29 people, including subjects 1 and 30.

Held-out subject: 26.
Terminal status: complete.
Stop reason: None.
Calibration subjects: 24, 25, 27, 28, 29.
Representative-fit subjects: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23.
Subjects 1 and 30 stay outside Stage A.

Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials.

Optimizer steps recorded in the journal: 1968.
Inner-score rows: 360.
Outer-score rows: 784.
Journal/manifest optimizer mismatch: False.
Representative-fit losses: not recorded.
Peak recorded RSS bytes: 635006976.
Stage elapsed seconds: {'trajectory-calibration': 506.0620466670953, 'delta-calibration': 1490.4012599159032, 'trajectory-fit': 311.7435383750126, 'delta-fit': 322.96880237478763}.

Selected settings: {'delta': {'gain': 4.0, 'threshold_g': 0.05}, 'trajectory': {'gain': 2.0}}.

Saved outer scores:

- trajectory: accuracy 0.4362244897959184, macro-F1 0.3830378126573779, windows 392, raw encoder events 273361, neural spikes 39035, mean raw events/window 697.3494897959183, events/second 272.4021444515306, scoring optimizer steps 0.
  trajectory confusion, rows true and columns predicted: [[17, 0, 42, 0, 0, 0], [17, 0, 38, 0, 0, 0], [0, 0, 50, 0, 0, 0], [0, 0, 0, 13, 0, 65], [12, 2, 5, 13, 41, 1], [0, 0, 0, 26, 0, 50]]
  trajectory per-class precision, recall, and F1: {'WALKING': {'precision': 0.3695652173913043, 'recall': 0.288135593220339, 'f1': 0.3238095238095238, 'support': 59}, 'WALKING_UPSTAIRS': {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'support': 55}, 'WALKING_DOWNSTAIRS': {'precision': 0.37037037037037035, 'recall': 1.0, 'f1': 0.5405405405405406, 'support': 50}, 'SITTING': {'precision': 0.25, 'recall': 0.16666666666666666, 'f1': 0.2, 'support': 78}, 'STANDING': {'precision': 1.0, 'recall': 0.5540540540540541, 'f1': 0.7130434782608696, 'support': 74}, 'LAYING': {'precision': 0.43103448275862066, 'recall': 0.6578947368421053, 'f1': 0.5208333333333334, 'support': 76}}
- delta: accuracy 0.34183673469387754, macro-F1 0.2218257973957666, windows 392, raw encoder events 28066, neural spikes 16667, mean raw events/window 71.59693877551021, events/second 27.967554209183675, scoring optimizer steps 0.
  delta confusion, rows true and columns predicted: [[4, 0, 55, 0, 0, 0], [44, 4, 7, 0, 0, 0], [0, 0, 50, 0, 0, 0], [0, 0, 0, 0, 0, 78], [0, 0, 0, 2, 0, 72], [0, 0, 0, 0, 0, 76]]
  delta per-class precision, recall, and F1: {'WALKING': {'precision': 0.08333333333333333, 'recall': 0.06779661016949153, 'f1': 0.07476635514018691, 'support': 59}, 'WALKING_UPSTAIRS': {'precision': 1.0, 'recall': 0.07272727272727272, 'f1': 0.13559322033898305, 'support': 55}, 'WALKING_DOWNSTAIRS': {'precision': 0.44642857142857145, 'recall': 1.0, 'f1': 0.6172839506172839, 'support': 50}, 'SITTING': {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'support': 78}, 'STANDING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 74}, 'LAYING': {'precision': 0.336283185840708, 'recall': 1.0, 'f1': 0.5033112582781457, 'support': 76}}
Trajectory/delta raw-event ratio: 9.739934440247987.

Checkpoint provenance:

- trajectory state-dict SHA-256 `a18718cd06517623645bf132f67a6503172ddfe7a9e459007803aeb8fa489412`, file SHA-256 `e17774fd0778b5a7e812cb46434e7c901f0c0d5688d85c771e302127276c15b1`.
- delta state-dict SHA-256 `7b316a69d5cd108bd257027d2f2e031bd0e779e622fd9742834d7f4e260d90a7`, file SHA-256 `2feddaf4b4d3de7b3bf19212e5b28a16ebd973873015fe58f5961ceaaad56087`.

Audit failures: none.
