# Stage-A held-out subject 10

Status: audited from the saved manifest, journal, score files, and
checkpoints. The models were not rerun. This is one outer fold of
the 28-fold post-validation subject-held-out protocol. This is not
conventional leave-one-subject-out cross-validation. Conventional
LOSOCV would train on the other 29 people, including subjects 1 and 30.

Held-out subject: 10.
Terminal status: complete.
Stop reason: None.
Calibration subjects: 25, 26, 27, 28, 29.
Representative-fit subjects: 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24.
Subjects 1 and 30 stay outside Stage A.

Official UCI HAR windows overlap by 50%, so scored windows are not
independent trials.

Optimizer steps recorded in the journal: 1968.
Inner-score rows: 360.
Outer-score rows: 588.
Journal/manifest optimizer mismatch: False.
Representative-fit losses: not recorded.
Peak recorded RSS bytes: 584118272.
Stage elapsed seconds: {'trajectory-calibration': 513.9347544582561, 'delta-calibration': 2434.578722250182, 'trajectory-fit': 371.7197284582071, 'delta-fit': 415.7470825421624}.

Selected settings: {'delta': {'gain': 4.0, 'threshold_g': 0.05}, 'trajectory': {'gain': 4.0}}.

Saved outer scores:

- trajectory: accuracy 0.36054421768707484, macro-F1 0.34062683910385066, windows 294, raw encoder events 281209, neural spikes 93583, mean raw events/window 956.4931972789116, events/second 373.6301551870748, scoring optimizer steps 0.
  trajectory confusion, rows true and columns predicted: [[27, 0, 15, 0, 0, 11], [15, 3, 8, 3, 0, 18], [0, 0, 38, 0, 0, 0], [5, 11, 1, 7, 13, 17], [5, 0, 0, 11, 14, 14], [11, 2, 0, 3, 25, 17]]
  trajectory per-class precision, recall, and F1: {'WALKING': {'precision': 0.42857142857142855, 'recall': 0.5094339622641509, 'f1': 0.46551724137931033, 'support': 53}, 'WALKING_UPSTAIRS': {'precision': 0.1875, 'recall': 0.06382978723404255, 'f1': 0.09523809523809523, 'support': 47}, 'WALKING_DOWNSTAIRS': {'precision': 0.6129032258064516, 'recall': 1.0, 'f1': 0.76, 'support': 38}, 'SITTING': {'precision': 0.2916666666666667, 'recall': 0.12962962962962962, 'f1': 0.1794871794871795, 'support': 54}, 'STANDING': {'precision': 0.2692307692307692, 'recall': 0.3181818181818182, 'f1': 0.2916666666666667, 'support': 44}, 'LAYING': {'precision': 0.22077922077922077, 'recall': 0.29310344827586204, 'f1': 0.2518518518518518, 'support': 58}}
- delta: accuracy 0.32653061224489793, macro-F1 0.17931896228519906, windows 294, raw encoder events 26138, neural spikes 16229, mean raw events/window 88.9047619047619, events/second 34.72842261904761, scoring optimizer steps 0.
  delta confusion, rows true and columns predicted: [[3, 0, 50, 0, 0, 0], [9, 0, 38, 0, 0, 0], [0, 0, 38, 0, 0, 0], [0, 0, 0, 0, 0, 54], [1, 2, 2, 0, 0, 39], [1, 0, 2, 0, 0, 55]]
  delta per-class precision, recall, and F1: {'WALKING': {'precision': 0.21428571428571427, 'recall': 0.05660377358490566, 'f1': 0.08955223880597014, 'support': 53}, 'WALKING_UPSTAIRS': {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'support': 47}, 'WALKING_DOWNSTAIRS': {'precision': 0.2923076923076923, 'recall': 1.0, 'f1': 0.4523809523809524, 'support': 38}, 'SITTING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 54}, 'STANDING': {'precision': None, 'recall': 0.0, 'f1': 0.0, 'support': 44}, 'LAYING': {'precision': 0.3716216216216216, 'recall': 0.9482758620689655, 'f1': 0.5339805825242718, 'support': 58}}
Trajectory/delta raw-event ratio: 10.758627285943836.

Checkpoint provenance:

- trajectory state-dict SHA-256 `8266bf2a16cc166af51a00c1a2d3ac720f6e7689c0fbd3afe269070864544e96`, file SHA-256 `7b414b689627fbe2c51127105650c95369d1279a2d7ecea18217e640b1fd39f9`.
- delta state-dict SHA-256 `eefe0791eb0c7e0f0236f8eecff7df80cc8594e7e22a12652cdb067eb8526d16`, file SHA-256 `704f49b892fa9a5ae27bebaf59194b37717ddd1bed46c54963a7bac7a13cd4dd`.

Audit failures: none.
