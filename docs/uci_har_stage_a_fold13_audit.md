# Stage-A held-out subject 13

Status: audited from the saved manifest, journal, score files, and
checkpoints. The models were not rerun. This is one outer fold of
the 28-fold post-validation subject-held-out protocol. This is not
conventional leave-one-subject-out cross-validation. Conventional
LOSOCV would train on the other 29 people, including subjects 1 and 30.

Held-out subject: 13.
Terminal status: complete.
Stop reason: None.
Calibration subjects: 25, 26, 27, 28, 29.
Representative-fit subjects: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24.
Subjects 1 and 30 stay outside Stage A.

Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials.

Optimizer steps recorded in the journal: 1968.
Inner-score rows: 360.
Outer-score rows: 654.
Journal/manifest optimizer mismatch: False.
Representative-fit losses: not recorded.
Peak recorded RSS bytes: 599814144.
Stage elapsed seconds: {'trajectory-calibration': 479.39900749968365, 'delta-calibration': 1429.8861525002867, 'trajectory-fit': 256.8168499581516, 'delta-fit': 240.50136558385566}.

Selected settings: {'delta': {'gain': 4.0, 'threshold_g': 0.05}, 'trajectory': {'gain': 4.0}}.

Saved outer scores:

- trajectory: accuracy 0.5412844036697247, macro-F1 0.520820119774768, windows 327, raw encoder events 278103, neural spikes 103034, mean raw events/window 850.4678899082569, events/second 332.21401949541286, scoring optimizer steps 0.
  trajectory confusion, rows true and columns predicted: [[30, 26, 1, 0, 0, 0], [23, 31, 1, 0, 0, 0], [7, 11, 29, 0, 0, 0], [0, 8, 0, 4, 3, 34], [8, 17, 1, 3, 28, 0], [0, 0, 0, 7, 0, 55]]
  trajectory per-class precision, recall, and F1: {'WALKING': {'precision': 0.4411764705882353, 'recall': 0.5263157894736842, 'f1': 0.48, 'support': 57}, 'WALKING_UPSTAIRS': {'precision': 0.3333333333333333, 'recall': 0.5636363636363636, 'f1': 0.4189189189189189, 'support': 55}, 'WALKING_DOWNSTAIRS': {'precision': 0.90625, 'recall': 0.6170212765957447, 'f1': 0.7341772151898734, 'support': 47}, 'SITTING': {'precision': 0.2857142857142857, 'recall': 0.08163265306122448, 'f1': 0.12698412698412698, 'support': 49}, 'STANDING': {'precision': 0.9032258064516129, 'recall': 0.49122807017543857, 'f1': 0.6363636363636364, 'support': 57}, 'LAYING': {'precision': 0.6179775280898876, 'recall': 0.8870967741935484, 'f1': 0.7284768211920529, 'support': 62}}
- delta: accuracy 0.40978593272171254, macro-F1 0.31789609828972387, windows 327, raw encoder events 28714, neural spikes 18194, mean raw events/window 87.81039755351682, events/second 34.300936544342505, scoring optimizer steps 0.
  delta confusion, rows true and columns predicted: [[30, 5, 22, 0, 0, 0], [33, 19, 3, 0, 0, 0], [19, 5, 23, 0, 0, 0], [0, 0, 0, 0, 0, 49], [0, 0, 0, 0, 0, 57], [0, 0, 0, 0, 0, 62]]
  delta per-class precision, recall, and F1: {'WALKING': {'precision': 0.36585365853658536, 'recall': 0.5263157894736842, 'f1': 0.4316546762589928, 'support': 57}, 'WALKING_UPSTAIRS': {'precision': 0.6551724137931034, 'recall': 0.34545454545454546, 'f1': 0.4523809523809524, 'support': 55}, 'WALKING_DOWNSTAIRS': {'precision': 0.4791666666666667, 'recall': 0.48936170212765956, 'f1': 0.4842105263157895, 'support': 47}, 'SITTING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 49}, 'STANDING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 57}, 'LAYING': {'precision': 0.36904761904761907, 'recall': 1.0, 'f1': 0.5391304347826087, 'support': 62}}
Trajectory/delta raw-event ratio: 9.685275475377864.

Checkpoint provenance:

- trajectory state-dict SHA-256 `ff5b374b236ec1e1628d4189bcc6bd6f802b9ffbc7f43aaa228a3a6abca7f1da`, file SHA-256 `8b91952678e044d5d272163a0d2b2339304a97ddec765f61c22aee98c00e4d74`.
- delta state-dict SHA-256 `d127c401ad577bb0f60fe9dc87c97223333dcc2121c77711f7bf47f38eb56323`, file SHA-256 `23e2b739096913e718b638e61ed9b724ab8697b3ab26848ecf042c993da63a29`.

Audit failures: none.
