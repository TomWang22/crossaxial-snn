# Stage-A held-out subject 15

Status: audited from the saved manifest, journal, score files, and
checkpoints. The models were not rerun. This is one outer fold of
the 28-fold post-validation subject-held-out protocol. This is not
conventional leave-one-subject-out cross-validation. Conventional
LOSOCV would train on the other 29 people, including subjects 1 and 30.

Held-out subject: 15.
Terminal status: complete.
Stop reason: None.
Calibration subjects: 25, 26, 27, 28, 29.
Representative-fit subjects: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 24.
Subjects 1 and 30 stay outside Stage A.

Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials.

Optimizer steps recorded in the journal: 1968.
Inner-score rows: 360.
Outer-score rows: 656.
Journal/manifest optimizer mismatch: False.
Representative-fit losses: not recorded.
Peak recorded RSS bytes: 599814144.
Stage elapsed seconds: {'trajectory-calibration': 391.1625482500531, 'delta-calibration': 1197.0097753745504, 'trajectory-fit': 252.4125742088072, 'delta-fit': 245.99357537506148}.

Selected settings: {'delta': {'gain': 4.0, 'threshold_g': 0.05}, 'trajectory': {'gain': 4.0}}.

Saved outer scores:

- trajectory: accuracy 0.4695121951219512, macro-F1 0.4403653683767725, windows 328, raw encoder events 258744, neural spikes 92681, mean raw events/window 788.8536585365854, events/second 308.1459603658537, scoring optimizer steps 0.
  trajectory confusion, rows true and columns predicted: [[33, 0, 21, 0, 0, 0], [11, 5, 32, 0, 0, 0], [0, 0, 42, 0, 0, 0], [15, 0, 0, 9, 5, 30], [0, 7, 0, 1, 45, 0], [19, 0, 1, 30, 2, 20]]
  trajectory per-class precision, recall, and F1: {'WALKING': {'precision': 0.4230769230769231, 'recall': 0.6111111111111112, 'f1': 0.5, 'support': 54}, 'WALKING_UPSTAIRS': {'precision': 0.4166666666666667, 'recall': 0.10416666666666667, 'f1': 0.16666666666666666, 'support': 48}, 'WALKING_DOWNSTAIRS': {'precision': 0.4375, 'recall': 1.0, 'f1': 0.6086956521739131, 'support': 42}, 'SITTING': {'precision': 0.225, 'recall': 0.15254237288135594, 'f1': 0.18181818181818182, 'support': 59}, 'STANDING': {'precision': 0.8653846153846154, 'recall': 0.8490566037735849, 'f1': 0.8571428571428571, 'support': 53}, 'LAYING': {'precision': 0.4, 'recall': 0.2777777777777778, 'f1': 0.32786885245901637, 'support': 72}}
- delta: accuracy 0.4054878048780488, macro-F1 0.27532487815572987, windows 328, raw encoder events 24502, neural spikes 14907, mean raw events/window 74.70121951219512, events/second 29.18016387195122, scoring optimizer steps 0.
  delta confusion, rows true and columns predicted: [[21, 0, 33, 0, 0, 0], [42, 2, 4, 0, 0, 0], [1, 0, 41, 0, 0, 0], [0, 0, 0, 0, 0, 59], [0, 0, 0, 0, 0, 53], [0, 1, 2, 0, 0, 69]]
  delta per-class precision, recall, and F1: {'WALKING': {'precision': 0.328125, 'recall': 0.3888888888888889, 'f1': 0.3559322033898305, 'support': 54}, 'WALKING_UPSTAIRS': {'precision': 0.6666666666666666, 'recall': 0.041666666666666664, 'f1': 0.0784313725490196, 'support': 48}, 'WALKING_DOWNSTAIRS': {'precision': 0.5125, 'recall': 0.9761904761904762, 'f1': 0.6721311475409836, 'support': 42}, 'SITTING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 59}, 'STANDING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 53}, 'LAYING': {'precision': 0.3812154696132597, 'recall': 0.9583333333333334, 'f1': 0.5454545454545454, 'support': 72}}
Trajectory/delta raw-event ratio: 10.560117541425189.

Checkpoint provenance:

- trajectory state-dict SHA-256 `4f2c63cce19e8df8d054203b82527494e0cb7bda6d0a282bc5f92fef0ca11b62`, file SHA-256 `584ab8f697622a3eae95887c05d1c83d4a9cc100efbcd6c4ddc1958e7e34019a`.
- delta state-dict SHA-256 `c2bb316702cf7b197a06f18783d6cacf83a542fdf38629a2881b6a18a646d469`, file SHA-256 `3fb14f18b295bdbd53dea0fcaec79ab05b4f35fe2ce1b3b30afc0b6d257609ec`.

Audit failures: none.
