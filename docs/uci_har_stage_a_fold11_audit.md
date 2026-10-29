# Stage-A held-out subject 11

Status: audited from the saved manifest, journal, score files, and
checkpoints. The models were not rerun. This is one outer fold of
the 28-fold post-validation subject-held-out protocol. This is not
conventional leave-one-subject-out cross-validation. Conventional
LOSOCV would train on the other 29 people, including subjects 1 and 30.

Held-out subject: 11.
Terminal status: complete.
Stop reason: None.
Calibration subjects: 25, 26, 27, 28, 29.
Representative-fit subjects: 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24.
Subjects 1 and 30 stay outside Stage A.

Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials.

Optimizer steps recorded in the journal: 1968.
Inner-score rows: 360.
Outer-score rows: 632.
Journal/manifest optimizer mismatch: False.
Representative-fit losses: not recorded.
Peak recorded RSS bytes: 584118272.
Stage elapsed seconds: {'trajectory-calibration': 656.5616454998963, 'delta-calibration': 1846.3590876669623, 'trajectory-fit': 311.50575095787644, 'delta-fit': 323.5054847500287}.

Selected settings: {'delta': {'gain': 4.0, 'threshold_g': 0.05}, 'trajectory': {'gain': 4.0}}.

Saved outer scores:

- trajectory: accuracy 0.6613924050632911, macro-F1 0.6321578284052181, windows 316, raw encoder events 233305, neural spikes 90080, mean raw events/window 738.3069620253165, events/second 288.40115704113924, scoring optimizer steps 0.
  trajectory confusion, rows true and columns predicted: [[54, 0, 2, 0, 3, 0], [26, 20, 8, 0, 0, 0], [5, 0, 41, 0, 0, 0], [0, 0, 0, 5, 2, 46], [2, 0, 0, 0, 45, 0], [0, 0, 0, 13, 0, 44]]
  trajectory per-class precision, recall, and F1: {'WALKING': {'precision': 0.6206896551724138, 'recall': 0.9152542372881356, 'f1': 0.7397260273972602, 'support': 59}, 'WALKING_UPSTAIRS': {'precision': 1.0, 'recall': 0.37037037037037035, 'f1': 0.5405405405405406, 'support': 54}, 'WALKING_DOWNSTAIRS': {'precision': 0.803921568627451, 'recall': 0.8913043478260869, 'f1': 0.845360824742268, 'support': 46}, 'SITTING': {'precision': 0.2777777777777778, 'recall': 0.09433962264150944, 'f1': 0.14084507042253522, 'support': 53}, 'STANDING': {'precision': 0.9, 'recall': 0.9574468085106383, 'f1': 0.9278350515463918, 'support': 47}, 'LAYING': {'precision': 0.4888888888888889, 'recall': 0.7719298245614035, 'f1': 0.5986394557823129, 'support': 57}}
- delta: accuracy 0.4208860759493671, macro-F1 0.3149012521358538, windows 316, raw encoder events 23060, neural spikes 14836, mean raw events/window 72.9746835443038, events/second 28.50573575949367, scoring optimizer steps 0.
  delta confusion, rows true and columns predicted: [[23, 0, 36, 0, 0, 0], [35, 11, 8, 0, 0, 0], [3, 0, 43, 0, 0, 0], [0, 0, 0, 0, 0, 53], [0, 0, 0, 0, 0, 47], [0, 0, 1, 0, 0, 56]]
  delta per-class precision, recall, and F1: {'WALKING': {'precision': 0.3770491803278688, 'recall': 0.3898305084745763, 'f1': 0.38333333333333336, 'support': 59}, 'WALKING_UPSTAIRS': {'precision': 1.0, 'recall': 0.2037037037037037, 'f1': 0.3384615384615385, 'support': 54}, 'WALKING_DOWNSTAIRS': {'precision': 0.48863636363636365, 'recall': 0.9347826086956522, 'f1': 0.6417910447761194, 'support': 46}, 'SITTING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 53}, 'STANDING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 47}, 'LAYING': {'precision': 0.358974358974359, 'recall': 0.9824561403508771, 'f1': 0.5258215962441315, 'support': 57}}
Trajectory/delta raw-event ratio: 10.117302688638334.

Checkpoint provenance:

- trajectory state-dict SHA-256 `673642c5e4317aaf44297c59dfbab1207214e4ceec020d4b9d815286eaa737b7`, file SHA-256 `24197ca5fb2a321301fc796f627d1a83b1ba2d980e4045a535ef423fbef67437`.
- delta state-dict SHA-256 `90b4ff249eac0ff1f848c3958a54089d447cbc55c4576d55fb83daeee4ecc587`, file SHA-256 `87b31ed5b6f5a37d26ba290d69b582323ec675a3577585bbfca8f813f3bcf129`.

Audit failures: none.
