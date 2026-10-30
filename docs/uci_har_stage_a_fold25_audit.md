# Stage-A held-out subject 25

Status: audited from the saved manifest, journal, score files, and
checkpoints. The models were not rerun. This is one outer fold of
the 28-fold post-validation subject-held-out protocol. This is not
conventional leave-one-subject-out cross-validation. Conventional
LOSOCV would train on the other 29 people, including subjects 1 and 30.

Held-out subject: 25.
Terminal status: complete.
Stop reason: None.
Calibration subjects: 24, 26, 27, 28, 29.
Representative-fit subjects: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23.
Subjects 1 and 30 stay outside Stage A.

Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials.

Optimizer steps recorded in the journal: 1968.
Inner-score rows: 360.
Outer-score rows: 818.
Journal/manifest optimizer mismatch: False.
Representative-fit losses: not recorded.
Peak recorded RSS bytes: 635006976.
Stage elapsed seconds: {'trajectory-calibration': 413.5415653330274, 'delta-calibration': 1497.459540083073, 'trajectory-fit': 297.0132415420376, 'delta-fit': 297.67725125001743}.

Selected settings: {'delta': {'gain': 4.0, 'threshold_g': 0.05}, 'trajectory': {'gain': 2.0}}.

Saved outer scores:

- trajectory: accuracy 0.4474327628361858, macro-F1 0.3784485232932398, windows 409, raw encoder events 210171, neural spikes 31556, mean raw events/window 513.8655256723716, events/second 200.72872096577015, scoring optimizer steps 0.
  trajectory confusion, rows true and columns predicted: [[27, 0, 47, 0, 0, 0], [39, 0, 24, 0, 2, 0], [4, 0, 54, 0, 0, 0], [0, 0, 0, 6, 0, 59], [22, 0, 3, 10, 35, 4], [4, 0, 3, 3, 2, 61]]
  trajectory per-class precision, recall, and F1: {'WALKING': {'precision': 0.28125, 'recall': 0.36486486486486486, 'f1': 0.3176470588235294, 'support': 74}, 'WALKING_UPSTAIRS': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 65}, 'WALKING_DOWNSTAIRS': {'precision': 0.4122137404580153, 'recall': 0.9310344827586207, 'f1': 0.5714285714285714, 'support': 58}, 'SITTING': {'precision': 0.3157894736842105, 'recall': 0.09230769230769231, 'f1': 0.14285714285714285, 'support': 65}, 'STANDING': {'precision': 0.8974358974358975, 'recall': 0.47297297297297297, 'f1': 0.6194690265486725, 'support': 74}, 'LAYING': {'precision': 0.49193548387096775, 'recall': 0.8356164383561644, 'f1': 0.6192893401015228, 'support': 73}}
- delta: accuracy 0.34963325183374083, macro-F1 0.23236592495281383, windows 409, raw encoder events 20091, neural spikes 12819, mean raw events/window 49.122249388753055, events/second 19.18837866748166, scoring optimizer steps 0.
  delta confusion, rows true and columns predicted: [[21, 0, 53, 0, 0, 0], [50, 2, 13, 0, 0, 0], [9, 0, 49, 0, 0, 0], [0, 0, 0, 0, 0, 65], [0, 0, 0, 0, 0, 74], [0, 0, 2, 0, 0, 71]]
  delta per-class precision, recall, and F1: {'WALKING': {'precision': 0.2625, 'recall': 0.28378378378378377, 'f1': 0.2727272727272727, 'support': 74}, 'WALKING_UPSTAIRS': {'precision': 1.0, 'recall': 0.03076923076923077, 'f1': 0.05970149253731343, 'support': 65}, 'WALKING_DOWNSTAIRS': {'precision': 0.4188034188034188, 'recall': 0.8448275862068966, 'f1': 0.56, 'support': 58}, 'SITTING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 65}, 'STANDING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 74}, 'LAYING': {'precision': 0.3380952380952381, 'recall': 0.9726027397260274, 'f1': 0.5017667844522968, 'support': 73}}
Trajectory/delta raw-event ratio: 10.460952665372554.

Checkpoint provenance:

- trajectory state-dict SHA-256 `a18718cd06517623645bf132f67a6503172ddfe7a9e459007803aeb8fa489412`, file SHA-256 `41242fbeb3f7f1f276ebd6778a8675377a5d3fc8dd0ac9c83938efcb15d4870a`.
- delta state-dict SHA-256 `7b316a69d5cd108bd257027d2f2e031bd0e779e622fd9742834d7f4e260d90a7`, file SHA-256 `0f80a466730845e72d6f8a2e2237086ad8e2d02f8545633997460df6ca2f449d`.

Audit failures: none.
