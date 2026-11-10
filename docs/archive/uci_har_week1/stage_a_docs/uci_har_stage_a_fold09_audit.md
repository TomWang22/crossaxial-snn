# Stage-A held-out subject 9

Status: audited from the saved manifest, journal, score files, and
checkpoints. The models were not rerun. This is one outer fold of
the 28-fold post-validation subject-held-out protocol. This is not
conventional leave-one-subject-out cross-validation. Conventional
LOSOCV would train on the other 29 people, including subjects 1 and 30.

Held-out subject: 9.
Terminal status: complete.
Stop reason: None.
Calibration subjects: 25, 26, 27, 28, 29.
Representative-fit subjects: 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24.
Subjects 1 and 30 stay outside Stage A.

Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials.

Optimizer steps recorded in the journal: 1968.
Inner-score rows: 360.
Outer-score rows: 576.
Journal/manifest optimizer mismatch: False.
Representative-fit losses: not recorded.
Peak recorded RSS bytes: 600821760.
Stage elapsed seconds: {'trajectory-calibration': 426.2213568747975, 'delta-calibration': 2044.7823626250029, 'trajectory-fit': 300.3243734156713, 'delta-fit': 318.79533124994487}.

Selected settings: {'delta': {'gain': 4.0, 'threshold_g': 0.05}, 'trajectory': {'gain': 4.0}}.

Saved outer scores:

- trajectory: accuracy 0.3298611111111111, macro-F1 0.27875490009691367, windows 288, raw encoder events 248326, neural spikes 85934, mean raw events/window 862.2430555555555, events/second 336.81369357638886, scoring optimizer steps 0.
  trajectory confusion, rows true and columns predicted: [[13, 0, 39, 0, 0, 0], [28, 2, 19, 0, 0, 0], [0, 0, 42, 0, 0, 0], [9, 2, 3, 4, 11, 21], [14, 0, 4, 5, 11, 11], [0, 1, 0, 1, 25, 23]]
  trajectory per-class precision, recall, and F1: {'WALKING': {'precision': 0.203125, 'recall': 0.25, 'f1': 0.22413793103448276, 'support': 52}, 'WALKING_UPSTAIRS': {'precision': 0.4, 'recall': 0.04081632653061224, 'f1': 0.07407407407407407, 'support': 49}, 'WALKING_DOWNSTAIRS': {'precision': 0.3925233644859813, 'recall': 1.0, 'f1': 0.5637583892617449, 'support': 42}, 'SITTING': {'precision': 0.4, 'recall': 0.08, 'f1': 0.13333333333333333, 'support': 50}, 'STANDING': {'precision': 0.23404255319148937, 'recall': 0.24444444444444444, 'f1': 0.2391304347826087, 'support': 45}, 'LAYING': {'precision': 0.41818181818181815, 'recall': 0.46, 'f1': 0.4380952380952381, 'support': 50}}
- delta: accuracy 0.3229166666666667, macro-F1 0.18121702259305303, windows 288, raw encoder events 24576, neural spikes 14105, mean raw events/window 85.33333333333333, events/second 33.33333333333333, scoring optimizer steps 0.
  delta confusion, rows true and columns predicted: [[1, 0, 51, 0, 0, 0], [21, 0, 28, 0, 0, 0], [0, 0, 42, 0, 0, 0], [0, 0, 2, 1, 0, 47], [0, 0, 1, 0, 0, 44], [0, 0, 0, 1, 0, 49]]
  delta per-class precision, recall, and F1: {'WALKING': {'precision': 0.045454545454545456, 'recall': 0.019230769230769232, 'f1': 0.02702702702702703, 'support': 52}, 'WALKING_UPSTAIRS': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 49}, 'WALKING_DOWNSTAIRS': {'precision': 0.3387096774193548, 'recall': 1.0, 'f1': 0.5060240963855421, 'support': 42}, 'SITTING': {'precision': 0.5, 'recall': 0.02, 'f1': 0.038461538461538464, 'support': 50}, 'STANDING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 45}, 'LAYING': {'precision': 0.35, 'recall': 0.98, 'f1': 0.5157894736842106, 'support': 50}}
Trajectory/delta raw-event ratio: 10.104410807291666.

Checkpoint provenance:

- trajectory state-dict SHA-256 `4492375a6d9b72b0adc2bf2ca94a258b69e0f5dffbfff98476d3bd2f6d71c389`, file SHA-256 `a2f88d902c1b146b84ba2ca2d028bf2892ba05164d584c9d9ca44a650cb43dcc`.
- delta state-dict SHA-256 `ccffb1be7de3f3dd4ccf907792ed2a2c811d8068ddcdeb631259d102f4f25bf4`, file SHA-256 `19982cabfb3b0caa03aca7679ca6703220b2b68f5dc6f4579090cf46198d848f`.

Audit failures: none.
