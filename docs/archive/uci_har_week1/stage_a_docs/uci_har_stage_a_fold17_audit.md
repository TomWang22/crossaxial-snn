# Stage-A held-out subject 17

Status: audited from the saved manifest, journal, score files, and
checkpoints. The models were not rerun. This is one outer fold of
the 28-fold post-validation subject-held-out protocol. This is not
conventional leave-one-subject-out cross-validation. Conventional
LOSOCV would train on the other 29 people, including subjects 1 and 30.

Held-out subject: 17.
Terminal status: complete.
Stop reason: None.
Calibration subjects: 25, 26, 27, 28, 29.
Representative-fit subjects: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22, 23, 24.
Subjects 1 and 30 stay outside Stage A.

Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials.

Optimizer steps recorded in the journal: 1968.
Inner-score rows: 360.
Outer-score rows: 736.
Journal/manifest optimizer mismatch: False.
Representative-fit losses: not recorded.
Peak recorded RSS bytes: 599814144.
Stage elapsed seconds: {'trajectory-calibration': 715.0894303750247, 'delta-calibration': 1911.9599687922746, 'trajectory-fit': 397.4242529999465, 'delta-fit': 398.56812825007364}.

Selected settings: {'delta': {'gain': 4.0, 'threshold_g': 0.05}, 'trajectory': {'gain': 4.0}}.

Saved outer scores:

- trajectory: accuracy 0.5380434782608695, macro-F1 0.5319783595306772, windows 368, raw encoder events 257527, neural spikes 99055, mean raw events/window 699.8016304347826, events/second 273.36001188858694, scoring optimizer steps 0.
  trajectory confusion, rows true and columns predicted: [[37, 24, 0, 0, 0, 0], [6, 40, 2, 0, 0, 0], [2, 1, 43, 0, 0, 0], [14, 3, 11, 9, 15, 12], [30, 23, 0, 4, 21, 0], [0, 0, 0, 22, 1, 48]]
  trajectory per-class precision, recall, and F1: {'WALKING': {'precision': 0.4157303370786517, 'recall': 0.6065573770491803, 'f1': 0.49333333333333335, 'support': 61}, 'WALKING_UPSTAIRS': {'precision': 0.43956043956043955, 'recall': 0.8333333333333334, 'f1': 0.5755395683453237, 'support': 48}, 'WALKING_DOWNSTAIRS': {'precision': 0.7678571428571429, 'recall': 0.9347826086956522, 'f1': 0.8431372549019608, 'support': 46}, 'SITTING': {'precision': 0.2571428571428571, 'recall': 0.140625, 'f1': 0.18181818181818182, 'support': 64}, 'STANDING': {'precision': 0.5675675675675675, 'recall': 0.2692307692307692, 'f1': 0.3652173913043478, 'support': 78}, 'LAYING': {'precision': 0.8, 'recall': 0.676056338028169, 'f1': 0.732824427480916, 'support': 71}}
- delta: accuracy 0.3451086956521739, macro-F1 0.24328910194634576, windows 368, raw encoder events 26302, neural spikes 16155, mean raw events/window 71.47282608695652, events/second 27.919072690217387, scoring optimizer steps 0.
  delta confusion, rows true and columns predicted: [[25, 1, 35, 0, 0, 0], [39, 3, 6, 0, 0, 0], [17, 0, 29, 0, 0, 0], [0, 0, 0, 0, 0, 64], [0, 0, 0, 0, 0, 78], [1, 0, 0, 0, 0, 70]]
  delta per-class precision, recall, and F1: {'WALKING': {'precision': 0.3048780487804878, 'recall': 0.4098360655737705, 'f1': 0.34965034965034963, 'support': 61}, 'WALKING_UPSTAIRS': {'precision': 0.75, 'recall': 0.0625, 'f1': 0.11538461538461539, 'support': 48}, 'WALKING_DOWNSTAIRS': {'precision': 0.4142857142857143, 'recall': 0.6304347826086957, 'f1': 0.5, 'support': 46}, 'SITTING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 64}, 'STANDING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 78}, 'LAYING': {'precision': 0.330188679245283, 'recall': 0.9859154929577465, 'f1': 0.49469964664310956, 'support': 71}}
Trajectory/delta raw-event ratio: 9.791156566040605.

Checkpoint provenance:

- trajectory state-dict SHA-256 `5994421ec0ae017cb5c0b34134eeacdc93bfbbe16f7d88b9aeaed7de38a78aba`, file SHA-256 `1cb7eec54b9877f6f2572fac00c85665f8f701f591187dcb65aaf8ad96b80581`.
- delta state-dict SHA-256 `f90fdf26bad3d80185430411d517923fa990ba2b2c98677da83e2bcbb7f8b65c`, file SHA-256 `d9b7d208ccad3850010c88a6418fed6e739354044cc2ff8add754600af0ba593`.

Audit failures: none.
