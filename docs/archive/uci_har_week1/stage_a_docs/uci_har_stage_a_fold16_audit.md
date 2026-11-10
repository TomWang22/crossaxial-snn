# Stage-A held-out subject 16

Status: audited from the saved manifest, journal, score files, and
checkpoints. The models were not rerun. This is one outer fold of
the 28-fold post-validation subject-held-out protocol. This is not
conventional leave-one-subject-out cross-validation. Conventional
LOSOCV would train on the other 29 people, including subjects 1 and 30.

Held-out subject: 16.
Terminal status: complete.
Stop reason: None.
Calibration subjects: 25, 26, 27, 28, 29.
Representative-fit subjects: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24.
Subjects 1 and 30 stay outside Stage A.

Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials.

Optimizer steps recorded in the journal: 1968.
Inner-score rows: 360.
Outer-score rows: 732.
Journal/manifest optimizer mismatch: False.
Representative-fit losses: not recorded.
Peak recorded RSS bytes: 599814144.
Stage elapsed seconds: {'trajectory-calibration': 414.32528662495315, 'delta-calibration': 1243.4424388748594, 'trajectory-fit': 244.5640513752587, 'delta-fit': 251.9739540410228}.

Selected settings: {'delta': {'gain': 4.0, 'threshold_g': 0.05}, 'trajectory': {'gain': 4.0}}.

Saved outer scores:

- trajectory: accuracy 0.40437158469945356, macro-F1 0.41873888767634976, windows 366, raw encoder events 232255, neural spikes 81931, mean raw events/window 634.5765027322404, events/second 247.8814463797814, scoring optimizer steps 0.
  trajectory confusion, rows true and columns predicted: [[22, 23, 6, 0, 0, 0], [23, 26, 2, 0, 0, 0], [0, 4, 43, 0, 0, 0], [6, 1, 1, 7, 46, 8], [22, 10, 10, 18, 18, 0], [5, 2, 0, 3, 28, 32]]
  trajectory per-class precision, recall, and F1: {'WALKING': {'precision': 0.28205128205128205, 'recall': 0.43137254901960786, 'f1': 0.34108527131782945, 'support': 51}, 'WALKING_UPSTAIRS': {'precision': 0.3939393939393939, 'recall': 0.5098039215686274, 'f1': 0.4444444444444444, 'support': 51}, 'WALKING_DOWNSTAIRS': {'precision': 0.6935483870967742, 'recall': 0.9148936170212766, 'f1': 0.7889908256880734, 'support': 47}, 'SITTING': {'precision': 0.25, 'recall': 0.10144927536231885, 'f1': 0.14432989690721648, 'support': 69}, 'STANDING': {'precision': 0.1956521739130435, 'recall': 0.23076923076923078, 'f1': 0.21176470588235294, 'support': 78}, 'LAYING': {'precision': 0.8, 'recall': 0.45714285714285713, 'f1': 0.5818181818181818, 'support': 70}}
- delta: accuracy 0.3442622950819672, macro-F1 0.2635146166516395, windows 366, raw encoder events 23717, neural spikes 13773, mean raw events/window 64.80054644808743, events/second 25.31271345628415, scoring optimizer steps 0.
  delta confusion, rows true and columns predicted: [[21, 3, 27, 0, 0, 0], [16, 10, 25, 0, 0, 0], [20, 2, 25, 0, 0, 0], [1, 0, 0, 0, 0, 68], [0, 0, 0, 0, 0, 78], [0, 0, 0, 0, 0, 70]]
  delta per-class precision, recall, and F1: {'WALKING': {'precision': 0.3620689655172414, 'recall': 0.4117647058823529, 'f1': 0.3853211009174312, 'support': 51}, 'WALKING_UPSTAIRS': {'precision': 0.6666666666666666, 'recall': 0.19607843137254902, 'f1': 0.30303030303030304, 'support': 51}, 'WALKING_DOWNSTAIRS': {'precision': 0.3246753246753247, 'recall': 0.5319148936170213, 'f1': 0.4032258064516129, 'support': 47}, 'SITTING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 69}, 'STANDING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 78}, 'LAYING': {'precision': 0.32407407407407407, 'recall': 1.0, 'f1': 0.48951048951048953, 'support': 70}}
Trajectory/delta raw-event ratio: 9.792764683560316.

Checkpoint provenance:

- trajectory state-dict SHA-256 `69ada70ef9688a41aa52d0da9c25f18a486927d2088c013eb70a386131061ad3`, file SHA-256 `9d77df4f63771bb4a302f376ff59830fb51e67819dc1db9f9c87732c97684b41`.
- delta state-dict SHA-256 `ab49a61a688ae4931b1fe585c2971d647813854f69f08516b0b7bd1bf62513f9`, file SHA-256 `34c03cbb5a5106e6b82de4b4da511474d276a7740d36fad807ce4df84398cccc`.

Audit failures: none.
