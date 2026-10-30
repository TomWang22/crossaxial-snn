# Stage-A held-out subject 24

Status: audited from the saved manifest, journal, score files, and
checkpoints. The models were not rerun. This is one outer fold of
the 28-fold post-validation subject-held-out protocol. This is not
conventional leave-one-subject-out cross-validation. Conventional
LOSOCV would train on the other 29 people, including subjects 1 and 30.

Held-out subject: 24.
Terminal status: complete.
Stop reason: None.
Calibration subjects: 25, 26, 27, 28, 29.
Representative-fit subjects: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23.
Subjects 1 and 30 stay outside Stage A.

Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials.

Optimizer steps recorded in the journal: 1968.
Inner-score rows: 360.
Outer-score rows: 762.
Journal/manifest optimizer mismatch: False.
Representative-fit losses: not recorded.
Peak recorded RSS bytes: 635006976.
Stage elapsed seconds: {'trajectory-calibration': 823.1463281670585, 'delta-calibration': 2075.4748995830305, 'trajectory-fit': 346.45908762468025, 'delta-fit': 428.3946783747524}.

Selected settings: {'delta': {'gain': 4.0, 'threshold_g': 0.05}, 'trajectory': {'gain': 4.0}}.

Saved outer scores:

- trajectory: accuracy 0.5039370078740157, macro-F1 0.435013275400803, windows 381, raw encoder events 251163, neural spikes 91394, mean raw events/window 659.2204724409448, events/second 257.5079970472441, scoring optimizer steps 0.
  trajectory confusion, rows true and columns predicted: [[45, 0, 13, 0, 0, 0], [13, 0, 46, 0, 0, 0], [1, 0, 54, 0, 0, 0], [1, 0, 0, 2, 0, 65], [15, 18, 1, 1, 34, 0], [0, 0, 0, 15, 0, 57]]
  trajectory per-class precision, recall, and F1: {'WALKING': {'precision': 0.6, 'recall': 0.7758620689655172, 'f1': 0.6766917293233082, 'support': 58}, 'WALKING_UPSTAIRS': {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'support': 59}, 'WALKING_DOWNSTAIRS': {'precision': 0.47368421052631576, 'recall': 0.9818181818181818, 'f1': 0.6390532544378699, 'support': 55}, 'SITTING': {'precision': 0.1111111111111111, 'recall': 0.029411764705882353, 'f1': 0.046511627906976744, 'support': 68}, 'STANDING': {'precision': 1.0, 'recall': 0.4927536231884058, 'f1': 0.6601941747572816, 'support': 69}, 'LAYING': {'precision': 0.4672131147540984, 'recall': 0.7916666666666666, 'f1': 0.5876288659793815, 'support': 72}}
- delta: accuracy 0.3805774278215223, macro-F1 0.2649123536766364, windows 381, raw encoder events 26673, neural spikes 15891, mean raw events/window 70.00787401574803, events/second 27.346825787401574, scoring optimizer steps 0.
  delta confusion, rows true and columns predicted: [[38, 0, 20, 0, 0, 0], [52, 1, 6, 0, 0, 0], [20, 0, 35, 0, 0, 0], [0, 0, 0, 0, 0, 68], [2, 0, 0, 0, 0, 67], [0, 0, 1, 0, 0, 71]]
  delta per-class precision, recall, and F1: {'WALKING': {'precision': 0.3392857142857143, 'recall': 0.6551724137931034, 'f1': 0.4470588235294118, 'support': 58}, 'WALKING_UPSTAIRS': {'precision': 1.0, 'recall': 0.01694915254237288, 'f1': 0.03333333333333333, 'support': 59}, 'WALKING_DOWNSTAIRS': {'precision': 0.5645161290322581, 'recall': 0.6363636363636364, 'f1': 0.5982905982905983, 'support': 55}, 'SITTING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 68}, 'STANDING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 69}, 'LAYING': {'precision': 0.3446601941747573, 'recall': 0.9861111111111112, 'f1': 0.5107913669064749, 'support': 72}}
Trajectory/delta raw-event ratio: 9.416376110673715.

Checkpoint provenance:

- trajectory state-dict SHA-256 `8552db0839df30a1525b5b9340d5e13686c068da0d171b7975c323c9196a2dca`, file SHA-256 `9bd66c6040ea578eef966d174fe4a38282d27f10ff3ac030470578ef13d4429a`.
- delta state-dict SHA-256 `7b316a69d5cd108bd257027d2f2e031bd0e779e622fd9742834d7f4e260d90a7`, file SHA-256 `77f674214888f1500609ca1cda0ce8f492c0c6c4dde3b1013e5f01dd8c5d39b7`.

Audit failures: none.
