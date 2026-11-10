# Stage-A held-out subject 27

Status: audited from the saved manifest, journal, score files, and
checkpoints. The models were not rerun. This is one outer fold of
the 28-fold post-validation subject-held-out protocol. This is not
conventional leave-one-subject-out cross-validation. Conventional
LOSOCV would train on the other 29 people, including subjects 1 and 30.

Held-out subject: 27.
Terminal status: complete.
Stop reason: None.
Calibration subjects: 24, 25, 26, 28, 29.
Representative-fit subjects: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23.
Subjects 1 and 30 stay outside Stage A.

Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials.

Optimizer steps recorded in the journal: 1968.
Inner-score rows: 360.
Outer-score rows: 752.
Journal/manifest optimizer mismatch: False.
Representative-fit losses: not recorded.
Peak recorded RSS bytes: 635006976.
Stage elapsed seconds: {'trajectory-calibration': 519.8896055412479, 'delta-calibration': 1535.8711784998886, 'trajectory-fit': 315.5759556670673, 'delta-fit': 316.5800919998437}.

Selected settings: {'delta': {'gain': 4.0, 'threshold_g': 0.05}, 'trajectory': {'gain': 2.0}}.

Saved outer scores:

- trajectory: accuracy 0.4521276595744681, macro-F1 0.3705825178838304, windows 376, raw encoder events 258239, neural spikes 39401, mean raw events/window 686.8058510638298, events/second 268.2835355718085, scoring optimizer steps 0.
  trajectory confusion, rows true and columns predicted: [[29, 0, 28, 0, 0, 0], [11, 0, 40, 0, 0, 0], [2, 0, 42, 0, 0, 0], [0, 0, 0, 6, 0, 64], [36, 0, 3, 16, 25, 0], [0, 0, 0, 6, 0, 68]]
  trajectory per-class precision, recall, and F1: {'WALKING': {'precision': 0.3717948717948718, 'recall': 0.5087719298245614, 'f1': 0.42962962962962964, 'support': 57}, 'WALKING_UPSTAIRS': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 51}, 'WALKING_DOWNSTAIRS': {'precision': 0.37168141592920356, 'recall': 0.9545454545454546, 'f1': 0.535031847133758, 'support': 44}, 'SITTING': {'precision': 0.21428571428571427, 'recall': 0.08571428571428572, 'f1': 0.12244897959183673, 'support': 70}, 'STANDING': {'precision': 1.0, 'recall': 0.3125, 'f1': 0.47619047619047616, 'support': 80}, 'LAYING': {'precision': 0.5151515151515151, 'recall': 0.918918918918919, 'f1': 0.6601941747572816, 'support': 74}}
- delta: accuracy 0.35904255319148937, macro-F1 0.2505898103273063, windows 376, raw encoder events 26249, neural spikes 16642, mean raw events/window 69.81117021276596, events/second 27.2699883643617, scoring optimizer steps 0.
  delta confusion, rows true and columns predicted: [[40, 0, 17, 0, 0, 0], [45, 2, 4, 0, 0, 0], [25, 0, 19, 0, 0, 0], [0, 0, 0, 0, 0, 70], [0, 0, 0, 0, 0, 80], [0, 0, 0, 0, 0, 74]]
  delta per-class precision, recall, and F1: {'WALKING': {'precision': 0.36363636363636365, 'recall': 0.7017543859649122, 'f1': 0.47904191616766467, 'support': 57}, 'WALKING_UPSTAIRS': {'precision': 1.0, 'recall': 0.0392156862745098, 'f1': 0.07547169811320754, 'support': 51}, 'WALKING_DOWNSTAIRS': {'precision': 0.475, 'recall': 0.4318181818181818, 'f1': 0.4523809523809524, 'support': 44}, 'SITTING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 70}, 'STANDING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 80}, 'LAYING': {'precision': 0.33035714285714285, 'recall': 1.0, 'f1': 0.4966442953020134, 'support': 74}}
Trajectory/delta raw-event ratio: 9.838050973370414.

Checkpoint provenance:

- trajectory state-dict SHA-256 `a18718cd06517623645bf132f67a6503172ddfe7a9e459007803aeb8fa489412`, file SHA-256 `b40c6c0e73f2173af2c91af745a996a59461c8736a9b186ae269ddfd5e32cff3`.
- delta state-dict SHA-256 `7b316a69d5cd108bd257027d2f2e031bd0e779e622fd9742834d7f4e260d90a7`, file SHA-256 `b51d0b311e9180822cd7421e69734069d214427bdc1cf2dd50b6c4908d4d8c82`.

Audit failures: none.
