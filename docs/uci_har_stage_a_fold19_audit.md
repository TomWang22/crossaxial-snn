# Stage-A held-out subject 19

Status: audited from the saved manifest, journal, score files, and
checkpoints. The models were not rerun. This is one outer fold of
the 28-fold post-validation subject-held-out protocol. This is not
conventional leave-one-subject-out cross-validation. Conventional
LOSOCV would train on the other 29 people, including subjects 1 and 30.

Held-out subject: 19.
Terminal status: complete.
Stop reason: None.
Calibration subjects: 25, 26, 27, 28, 29.
Representative-fit subjects: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22, 23, 24.
Subjects 1 and 30 stay outside Stage A.

Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials.

Optimizer steps recorded in the journal: 1968.
Inner-score rows: 360.
Outer-score rows: 720.
Journal/manifest optimizer mismatch: False.
Representative-fit losses: not recorded.
Peak recorded RSS bytes: 593903616.
Stage elapsed seconds: {'trajectory-calibration': 738.658559541218, 'delta-calibration': 2750.3970157499425, 'trajectory-fit': 347.3524825000204, 'delta-fit': 341.40832250006497}.

Selected settings: {'delta': {'gain': 4.0, 'threshold_g': 0.05}, 'trajectory': {'gain': 4.0}}.

Saved outer scores:

- trajectory: accuracy 0.6527777777777778, macro-F1 0.6522659521035119, windows 360, raw encoder events 346450, neural spikes 127523, mean raw events/window 962.3611111111111, events/second 375.92230902777777, scoring optimizer steps 0.
  trajectory confusion, rows true and columns predicted: [[24, 1, 27, 0, 0, 0], [4, 36, 0, 0, 0, 0], [1, 0, 38, 0, 0, 0], [0, 0, 0, 6, 0, 67], [1, 1, 0, 2, 69, 0], [0, 0, 0, 21, 0, 62]]
  trajectory per-class precision, recall, and F1: {'WALKING': {'precision': 0.8, 'recall': 0.46153846153846156, 'f1': 0.5853658536585366, 'support': 52}, 'WALKING_UPSTAIRS': {'precision': 0.9473684210526315, 'recall': 0.9, 'f1': 0.9230769230769231, 'support': 40}, 'WALKING_DOWNSTAIRS': {'precision': 0.5846153846153846, 'recall': 0.9743589743589743, 'f1': 0.7307692307692307, 'support': 39}, 'SITTING': {'precision': 0.20689655172413793, 'recall': 0.0821917808219178, 'f1': 0.11764705882352941, 'support': 73}, 'STANDING': {'precision': 1.0, 'recall': 0.9452054794520548, 'f1': 0.971830985915493, 'support': 73}, 'LAYING': {'precision': 0.4806201550387597, 'recall': 0.7469879518072289, 'f1': 0.5849056603773585, 'support': 83}}
- delta: accuracy 0.36944444444444446, macro-F1 0.25087203656414925, windows 360, raw encoder events 31227, neural spikes 20199, mean raw events/window 86.74166666666666, events/second 33.883463541666664, scoring optimizer steps 0.
  delta confusion, rows true and columns predicted: [[11, 0, 41, 0, 0, 0], [37, 3, 0, 0, 0, 0], [3, 0, 36, 0, 0, 0], [0, 0, 0, 0, 0, 73], [2, 0, 0, 0, 0, 71], [0, 0, 0, 0, 0, 83]]
  delta per-class precision, recall, and F1: {'WALKING': {'precision': 0.20754716981132076, 'recall': 0.21153846153846154, 'f1': 0.20952380952380953, 'support': 52}, 'WALKING_UPSTAIRS': {'precision': 1.0, 'recall': 0.075, 'f1': 0.13953488372093023, 'support': 40}, 'WALKING_DOWNSTAIRS': {'precision': 0.4675324675324675, 'recall': 0.9230769230769231, 'f1': 0.6206896551724138, 'support': 39}, 'SITTING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 73}, 'STANDING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 73}, 'LAYING': {'precision': 0.3656387665198238, 'recall': 1.0, 'f1': 0.535483870967742, 'support': 83}}
Trajectory/delta raw-event ratio: 11.094565600281808.

Checkpoint provenance:

- trajectory state-dict SHA-256 `07cb250d1babf885ff6b33882039006c1da67c43a7bea333924d94271072e1d8`, file SHA-256 `117246fe22e81583e7c7e88ec3b1338fe7b9b17665dd9d447c4b24d109429e42`.
- delta state-dict SHA-256 `0b9506bc1ac22932a4e468b1c966987c48bdb18b3fca79ffb034e6b6f79be418`, file SHA-256 `fe3f6557224110fc5bb2103315390798264e4e8085c3cc92abc93e494effb47a`.

Audit failures: none.
