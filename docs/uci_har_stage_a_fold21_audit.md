# Stage-A held-out subject 21

Status: audited from the saved manifest, journal, score files, and
checkpoints. The models were not rerun. This is one outer fold of
the 28-fold post-validation subject-held-out protocol. This is not
conventional leave-one-subject-out cross-validation. Conventional
LOSOCV would train on the other 29 people, including subjects 1 and 30.

Held-out subject: 21.
Terminal status: complete.
Stop reason: None.
Calibration subjects: 25, 26, 27, 28, 29.
Representative-fit subjects: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 24.
Subjects 1 and 30 stay outside Stage A.

Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials.

Optimizer steps recorded in the journal: 1968.
Inner-score rows: 360.
Outer-score rows: 816.
Journal/manifest optimizer mismatch: False.
Representative-fit losses: not recorded.
Peak recorded RSS bytes: 593903616.
Stage elapsed seconds: {'trajectory-calibration': 789.5083355838433, 'delta-calibration': 2943.906293124892, 'trajectory-fit': 412.72497516684234, 'delta-fit': 424.2804777910933}.

Selected settings: {'delta': {'gain': 4.0, 'threshold_g': 0.05}, 'trajectory': {'gain': 4.0}}.

Saved outer scores:

- trajectory: accuracy 0.3700980392156863, macro-F1 0.3315265940125769, windows 408, raw encoder events 277670, neural spikes 109079, mean raw events/window 680.5637254901961, events/second 265.84520526960785, scoring optimizer steps 0.
  trajectory confusion, rows true and columns predicted: [[0, 52, 0, 0, 0, 0], [0, 47, 0, 0, 0, 0], [0, 34, 11, 0, 0, 0], [45, 1, 7, 7, 13, 12], [24, 45, 0, 0, 19, 1], [0, 0, 0, 23, 0, 67]]
  trajectory per-class precision, recall, and F1: {'WALKING': {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'support': 52}, 'WALKING_UPSTAIRS': {'precision': 0.26256983240223464, 'recall': 1.0, 'f1': 0.415929203539823, 'support': 47}, 'WALKING_DOWNSTAIRS': {'precision': 0.6111111111111112, 'recall': 0.24444444444444444, 'f1': 0.3492063492063492, 'support': 45}, 'SITTING': {'precision': 0.23333333333333334, 'recall': 0.08235294117647059, 'f1': 0.12173913043478261, 'support': 85}, 'STANDING': {'precision': 0.59375, 'recall': 0.21348314606741572, 'f1': 0.3140495867768595, 'support': 89}, 'LAYING': {'precision': 0.8375, 'recall': 0.7444444444444445, 'f1': 0.788235294117647, 'support': 90}}
- delta: accuracy 0.36519607843137253, macro-F1 0.24519887152255346, windows 408, raw encoder events 27489, neural spikes 17088, mean raw events/window 67.375, events/second 26.318359375, scoring optimizer steps 0.
  delta confusion, rows true and columns predicted: [[48, 4, 0, 0, 0, 0], [35, 12, 0, 0, 0, 0], [38, 5, 2, 0, 0, 0], [0, 0, 0, 0, 0, 85], [1, 3, 0, 0, 0, 85], [0, 0, 3, 0, 0, 87]]
  delta per-class precision, recall, and F1: {'WALKING': {'precision': 0.39344262295081966, 'recall': 0.9230769230769231, 'f1': 0.5517241379310345, 'support': 52}, 'WALKING_UPSTAIRS': {'precision': 0.5, 'recall': 0.2553191489361702, 'f1': 0.3380281690140845, 'support': 47}, 'WALKING_DOWNSTAIRS': {'precision': 0.4, 'recall': 0.044444444444444446, 'f1': 0.08, 'support': 45}, 'SITTING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 85}, 'STANDING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 89}, 'LAYING': {'precision': 0.33852140077821014, 'recall': 0.9666666666666667, 'f1': 0.5014409221902018, 'support': 90}}
Trajectory/delta raw-event ratio: 10.101131361635563.

Checkpoint provenance:

- trajectory state-dict SHA-256 `4ab1368c8bbef28c6e44ebf413e83d5e0730be76c5f2de783df73a0da94b28e2`, file SHA-256 `e0dbc7ed452db546595f12508f1b536850cc98e8df79a79c32d173460c3b6c2a`.
- delta state-dict SHA-256 `199daa70cec02955a09dba39f737c03d732a24e1446734505ea9c725ca4457f6`, file SHA-256 `a1443109c79ff3c687e2afeb08576851b94369555aa5633cb6fce8830ce31b99`.

Audit failures: none.
