# Stage-A held-out subject 14

Status: audited from the saved manifest, journal, score files, and
checkpoints. The models were not rerun. This is one outer fold of
the 28-fold post-validation subject-held-out protocol. This is not
conventional leave-one-subject-out cross-validation. Conventional
LOSOCV would train on the other 29 people, including subjects 1 and 30.

Held-out subject: 14.
Terminal status: complete.
Stop reason: None.
Calibration subjects: 25, 26, 27, 28, 29.
Representative-fit subjects: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24.
Subjects 1 and 30 stay outside Stage A.

Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials.

Optimizer steps recorded in the journal: 1968.
Inner-score rows: 360.
Outer-score rows: 646.
Journal/manifest optimizer mismatch: False.
Representative-fit losses: not recorded.
Peak recorded RSS bytes: 599814144.
Stage elapsed seconds: {'trajectory-calibration': 397.9479962079786, 'delta-calibration': 1179.3937664167024, 'trajectory-fit': 252.07682950003073, 'delta-fit': 246.64127762475982}.

Selected settings: {'delta': {'gain': 4.0, 'threshold_g': 0.05}, 'trajectory': {'gain': 4.0}}.

Saved outer scores:

- trajectory: accuracy 0.34055727554179566, macro-F1 0.3592568280620542, windows 323, raw encoder events 286432, neural spikes 100952, mean raw events/window 886.7863777089783, events/second 346.40092879256963, scoring optimizer steps 0.
  trajectory confusion, rows true and columns predicted: [[20, 39, 0, 0, 0, 0], [37, 17, 0, 0, 0, 0], [12, 14, 19, 0, 0, 0], [8, 7, 0, 3, 13, 23], [14, 30, 0, 0, 16, 0], [0, 0, 0, 16, 0, 35]]
  trajectory per-class precision, recall, and F1: {'WALKING': {'precision': 0.21978021978021978, 'recall': 0.3389830508474576, 'f1': 0.26666666666666666, 'support': 59}, 'WALKING_UPSTAIRS': {'precision': 0.1588785046728972, 'recall': 0.3148148148148148, 'f1': 0.2111801242236025, 'support': 54}, 'WALKING_DOWNSTAIRS': {'precision': 1.0, 'recall': 0.4222222222222222, 'f1': 0.59375, 'support': 45}, 'SITTING': {'precision': 0.15789473684210525, 'recall': 0.05555555555555555, 'f1': 0.0821917808219178, 'support': 54}, 'STANDING': {'precision': 0.5517241379310345, 'recall': 0.26666666666666666, 'f1': 0.3595505617977528, 'support': 60}, 'LAYING': {'precision': 0.603448275862069, 'recall': 0.6862745098039216, 'f1': 0.6422018348623854, 'support': 51}}
- delta: accuracy 0.3684210526315789, macro-F1 0.244832995121971, windows 323, raw encoder events 30373, neural spikes 17964, mean raw events/window 94.03405572755418, events/second 36.73205301857585, scoring optimizer steps 0.
  delta confusion, rows true and columns predicted: [[55, 4, 0, 0, 0, 0], [45, 3, 6, 0, 0, 0], [34, 1, 10, 0, 0, 0], [0, 2, 0, 0, 0, 52], [0, 1, 0, 0, 0, 59], [0, 0, 0, 0, 0, 51]]
  delta per-class precision, recall, and F1: {'WALKING': {'precision': 0.41044776119402987, 'recall': 0.9322033898305084, 'f1': 0.5699481865284974, 'support': 59}, 'WALKING_UPSTAIRS': {'precision': 0.2727272727272727, 'recall': 0.05555555555555555, 'f1': 0.09230769230769231, 'support': 54}, 'WALKING_DOWNSTAIRS': {'precision': 0.625, 'recall': 0.2222222222222222, 'f1': 0.32786885245901637, 'support': 45}, 'SITTING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 54}, 'STANDING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 60}, 'LAYING': {'precision': 0.3148148148148148, 'recall': 1.0, 'f1': 0.4788732394366197, 'support': 51}}
Trajectory/delta raw-event ratio: 9.430481019326376.

Trajectory is correct on 110 of 323 windows and delta on 119.
Delta has nine additional correct windows. This adverse trajectory
accuracy result stays in the completed fold.

Checkpoint provenance:

- trajectory state-dict SHA-256 `f7c1d5da70c769e5474b530493253829e2a42645ee9acec8fd194536191ad678`, file SHA-256 `a9f0b956b704a7c957f038533006ab5bae5bc59c6c937ad6b431f865a48f68d2`.
- delta state-dict SHA-256 `0692f5c0e22389a729ce5776c834293a527f9fa23f30f48a01a7430d3a4c7054`, file SHA-256 `33abc6ba8544628d9f30adf8e70f4655ce1a66a4290454d963e4183bbbed07da`.

Audit failures: none.
