# Stage-A held-out subject 7

Status: audited from the saved manifest, journal, score files, and
checkpoints. The models were not rerun. This is one outer fold of
the 28-fold post-validation subject-held-out protocol. This is not
conventional leave-one-subject-out cross-validation. Conventional
LOSOCV would train on the other 29 people, including subjects 1 and 30.

Held-out subject: 7.
Terminal status: complete.
Stop reason: None.
Calibration subjects: 25, 26, 27, 28, 29.
Representative-fit subjects: 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24.
Subjects 1 and 30 stay outside Stage A.

Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials.

Optimizer steps recorded in the journal: 1968.
Inner-score rows: 360.
Outer-score rows: 616.
Journal/manifest optimizer mismatch: False.
Representative-fit losses: not recorded.
Peak recorded RSS bytes: 600821760.
Stage elapsed seconds: {'trajectory-calibration': 403.2977707912214, 'delta-calibration': 1570.9920033751987, 'trajectory-fit': 494.5258532911539, 'delta-fit': 363.8768705842085}.

Selected settings: {'delta': {'gain': 4.0, 'threshold_g': 0.05}, 'trajectory': {'gain': 4.0}}.

Saved outer scores:

- trajectory: accuracy 0.6753246753246753, macro-F1 0.6273776831505246, windows 308, raw encoder events 262984, neural spikes 97588, mean raw events/window 853.8441558441558, events/second 333.53287337662334, scoring optimizer steps 0.
  trajectory confusion, rows true and columns predicted: [[29, 2, 26, 0, 0, 0], [4, 47, 0, 0, 0, 0], [4, 0, 43, 0, 0, 0], [0, 0, 0, 2, 0, 46], [2, 12, 0, 0, 39, 0], [0, 0, 0, 4, 0, 48]]
  trajectory per-class precision, recall, and F1: {'WALKING': {'precision': 0.7435897435897436, 'recall': 0.5087719298245614, 'f1': 0.6041666666666666, 'support': 57}, 'WALKING_UPSTAIRS': {'precision': 0.7704918032786885, 'recall': 0.9215686274509803, 'f1': 0.8392857142857143, 'support': 51}, 'WALKING_DOWNSTAIRS': {'precision': 0.6231884057971014, 'recall': 0.9148936170212766, 'f1': 0.7413793103448276, 'support': 47}, 'SITTING': {'precision': 0.3333333333333333, 'recall': 0.041666666666666664, 'f1': 0.07407407407407407, 'support': 48}, 'STANDING': {'precision': 1.0, 'recall': 0.7358490566037735, 'f1': 0.8478260869565217, 'support': 53}, 'LAYING': {'precision': 0.5106382978723404, 'recall': 0.9230769230769231, 'f1': 0.6575342465753424, 'support': 52}}
- delta: accuracy 0.37337662337662336, macro-F1 0.28047668308874735, windows 308, raw encoder events 25565, neural spikes 14218, mean raw events/window 83.00324675324676, events/second 32.42314326298701, scoring optimizer steps 0.
  delta confusion, rows true and columns predicted: [[22, 0, 35, 0, 0, 0], [42, 8, 1, 0, 0, 0], [12, 0, 35, 0, 0, 0], [0, 0, 0, 0, 0, 48], [1, 0, 0, 1, 0, 51], [1, 0, 1, 0, 0, 50]]
  delta per-class precision, recall, and F1: {'WALKING': {'precision': 0.28205128205128205, 'recall': 0.38596491228070173, 'f1': 0.32592592592592595, 'support': 57}, 'WALKING_UPSTAIRS': {'precision': 1.0, 'recall': 0.1568627450980392, 'f1': 0.2711864406779661, 'support': 51}, 'WALKING_DOWNSTAIRS': {'precision': 0.4861111111111111, 'recall': 0.7446808510638298, 'f1': 0.5882352941176471, 'support': 47}, 'SITTING': {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'support': 48}, 'STANDING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 53}, 'LAYING': {'precision': 0.33557046979865773, 'recall': 0.9615384615384616, 'f1': 0.4975124378109453, 'support': 52}}
Trajectory/delta raw-event ratio: 10.286876589086642.

Checkpoint provenance:

- trajectory state-dict SHA-256 `052e2c85dc3fcb769f26719f6e3df75ed83d634503e1479c20b39c8f6fab20f7`, file SHA-256 `c94dc12f7a69385f67a2f01cea1bbb6308e832e6c0dadd73ad29b71889475a22`.
- delta state-dict SHA-256 `03d4da77b56083a3cf310d38d63f64423f2dc9fab059f09955c6da7708f2e772`, file SHA-256 `34ffddb307f36d7d0eda3bcde2986dc5f50c556389d47737bd6ec7ad41929186`.

Audit failures: none.
