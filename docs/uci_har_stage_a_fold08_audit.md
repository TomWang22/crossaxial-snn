# Stage-A held-out subject 8

Status: audited from the saved manifest, journal, score files, and
checkpoints. The models were not rerun. This is one outer fold of
the 28-fold post-validation subject-held-out protocol. This is not
conventional leave-one-subject-out cross-validation. Conventional
LOSOCV would train on the other 29 people, including subjects 1 and 30.

Held-out subject: 8.
Terminal status: complete.
Stop reason: None.
Calibration subjects: 25, 26, 27, 28, 29.
Representative-fit subjects: 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24.
Subjects 1 and 30 stay outside Stage A.

Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials.

Optimizer steps recorded in the journal: 1968.
Inner-score rows: 360.
Outer-score rows: 562.
Journal/manifest optimizer mismatch: False.
Representative-fit losses: not recorded.
Peak recorded RSS bytes: 600821760.
Stage elapsed seconds: {'trajectory-calibration': 657.9059850419872, 'delta-calibration': 1637.569153583143, 'trajectory-fit': 430.54476287495345, 'delta-fit': 320.59577670833096}.

Selected settings: {'delta': {'gain': 4.0, 'threshold_g': 0.05}, 'trajectory': {'gain': 4.0}}.

Saved outer scores:

- trajectory: accuracy 0.5551601423487544, macro-F1 0.5278892335074432, windows 281, raw encoder events 294064, neural spikes 103114, mean raw events/window 1046.491103202847, events/second 408.78558718861206, scoring optimizer steps 0.
  trajectory confusion, rows true and columns predicted: [[38, 1, 9, 0, 0, 0], [29, 10, 2, 0, 0, 0], [3, 0, 35, 0, 0, 0], [0, 0, 0, 11, 0, 35], [8, 12, 3, 12, 19, 0], [0, 0, 0, 11, 0, 43]]
  trajectory per-class precision, recall, and F1: {'WALKING': {'precision': 0.48717948717948717, 'recall': 0.7916666666666666, 'f1': 0.6031746031746031, 'support': 48}, 'WALKING_UPSTAIRS': {'precision': 0.43478260869565216, 'recall': 0.24390243902439024, 'f1': 0.3125, 'support': 41}, 'WALKING_DOWNSTAIRS': {'precision': 0.7142857142857143, 'recall': 0.9210526315789473, 'f1': 0.8045977011494253, 'support': 38}, 'SITTING': {'precision': 0.3235294117647059, 'recall': 0.2391304347826087, 'f1': 0.275, 'support': 46}, 'STANDING': {'precision': 1.0, 'recall': 0.35185185185185186, 'f1': 0.5205479452054794, 'support': 54}, 'LAYING': {'precision': 0.5512820512820513, 'recall': 0.7962962962962963, 'f1': 0.6515151515151515, 'support': 54}}
- delta: accuracy 0.35587188612099646, macro-F1 0.23204830727690992, windows 281, raw encoder events 28873, neural spikes 19005, mean raw events/window 102.7508896797153, events/second 40.137066281138786, scoring optimizer steps 0.
  delta confusion, rows true and columns predicted: [[16, 0, 32, 0, 0, 0], [27, 0, 14, 0, 0, 0], [3, 0, 35, 0, 0, 0], [0, 0, 0, 0, 0, 46], [0, 0, 0, 0, 0, 54], [0, 0, 4, 1, 0, 49]]
  delta per-class precision, recall, and F1: {'WALKING': {'precision': 0.34782608695652173, 'recall': 0.3333333333333333, 'f1': 0.3404255319148936, 'support': 48}, 'WALKING_UPSTAIRS': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 41}, 'WALKING_DOWNSTAIRS': {'precision': 0.4117647058823529, 'recall': 0.9210526315789473, 'f1': 0.5691056910569106, 'support': 38}, 'SITTING': {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'support': 46}, 'STANDING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 54}, 'LAYING': {'precision': 0.3288590604026846, 'recall': 0.9074074074074074, 'f1': 0.4827586206896552, 'support': 54}}
Trajectory/delta raw-event ratio: 10.184740068576179.

Checkpoint provenance:

- trajectory state-dict SHA-256 `61b9e96f652bce92638eb29be3acc2bf9a78dc78fcbfd34c1897ec9dad38677e`, file SHA-256 `7def9154062f42dfb1b1cc40ed68e498ab90d4ed4a1c4b4d8e084108739ba7d2`.
- delta state-dict SHA-256 `0f20758aede2ea6bd23ddf0b31b80113b47c7c8e45b28d4a1e838fcddf67e619`, file SHA-256 `7f8a509a80ff60bbb3c4130903a560f1f3cadaa85af8f5c032eee4b7d8a5bd64`.

Audit failures: none.
