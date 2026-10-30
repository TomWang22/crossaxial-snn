# Stage-A held-out subject 29

Status: audited from the saved manifest, journal, score files, and
checkpoints. The models were not rerun. This is one outer fold of
the 28-fold post-validation subject-held-out protocol. This is not
conventional leave-one-subject-out cross-validation. Conventional
LOSOCV would train on the other 29 people, including subjects 1 and 30.

Held-out subject: 29.
Terminal status: complete.
Stop reason: None.
Calibration subjects: 24, 25, 26, 27, 28.
Representative-fit subjects: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23.
Subjects 1 and 30 stay outside Stage A.

Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials.

Optimizer steps recorded in the journal: 1968.
Inner-score rows: 360.
Outer-score rows: 688.
Journal/manifest optimizer mismatch: False.
Representative-fit losses: not recorded.
Peak recorded RSS bytes: 625885184.
Stage elapsed seconds: {'trajectory-calibration': 542.3485240419395, 'delta-calibration': 1802.0396520001814, 'trajectory-fit': 347.8754228753969, 'delta-fit': 331.96536454185843}.

Selected settings: {'delta': {'gain': 4.0, 'threshold_g': 0.05}, 'trajectory': {'gain': 2.0}}.

Saved outer scores:

- trajectory: accuracy 0.4011627906976744, macro-F1 0.3071569467733634, windows 344, raw encoder events 262302, neural spikes 39475, mean raw events/window 762.5058139534884, events/second 297.8538335755814, scoring optimizer steps 0.
  trajectory confusion, rows true and columns predicted: [[1, 0, 52, 0, 0, 0], [6, 0, 43, 0, 0, 0], [1, 0, 47, 0, 0, 0], [0, 0, 0, 25, 0, 35], [6, 0, 2, 14, 13, 30], [0, 0, 0, 17, 0, 52]]
  trajectory per-class precision, recall, and F1: {'WALKING': {'precision': 0.07142857142857142, 'recall': 0.018867924528301886, 'f1': 0.029850746268656716, 'support': 53}, 'WALKING_UPSTAIRS': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 49}, 'WALKING_DOWNSTAIRS': {'precision': 0.3263888888888889, 'recall': 0.9791666666666666, 'f1': 0.4895833333333333, 'support': 48}, 'SITTING': {'precision': 0.44642857142857145, 'recall': 0.4166666666666667, 'f1': 0.43103448275862066, 'support': 60}, 'STANDING': {'precision': 1.0, 'recall': 0.2, 'f1': 0.3333333333333333, 'support': 65}, 'LAYING': {'precision': 0.4444444444444444, 'recall': 0.7536231884057971, 'f1': 0.5591397849462365, 'support': 69}}
- delta: accuracy 0.35755813953488375, macro-F1 0.21596204902159347, windows 344, raw encoder events 25447, neural spikes 16296, mean raw events/window 73.97383720930233, events/second 28.896030159883722, scoring optimizer steps 0.
  delta confusion, rows true and columns predicted: [[7, 0, 46, 0, 0, 0], [42, 0, 7, 0, 0, 0], [1, 0, 47, 0, 0, 0], [0, 0, 0, 0, 0, 60], [0, 0, 0, 0, 0, 65], [0, 0, 0, 0, 0, 69]]
  delta per-class precision, recall, and F1: {'WALKING': {'precision': 0.14, 'recall': 0.1320754716981132, 'f1': 0.13592233009708737, 'support': 53}, 'WALKING_UPSTAIRS': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 49}, 'WALKING_DOWNSTAIRS': {'precision': 0.47, 'recall': 0.9791666666666666, 'f1': 0.6351351351351351, 'support': 48}, 'SITTING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 60}, 'STANDING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 65}, 'LAYING': {'precision': 0.3556701030927835, 'recall': 1.0, 'f1': 0.5247148288973384, 'support': 69}}
Trajectory/delta raw-event ratio: 10.307776948166778.

Checkpoint provenance:

- trajectory state-dict SHA-256 `a18718cd06517623645bf132f67a6503172ddfe7a9e459007803aeb8fa489412`, file SHA-256 `9b01cf0c5af33aacc9a60c35e0016dc66020816922b3fc32d14bd3b35a52a496`.
- delta state-dict SHA-256 `7b316a69d5cd108bd257027d2f2e031bd0e779e622fd9742834d7f4e260d90a7`, file SHA-256 `0d9a7b6ad4ff8d396524adc4f7f2bbf46b32cd00d4115188c902b21388d874ac`.

Audit failures: none.
