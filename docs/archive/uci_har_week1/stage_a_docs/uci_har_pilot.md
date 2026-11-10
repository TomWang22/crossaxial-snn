# UCI HAR first-pilot plan

Current status, 30 October 2026. The paragraphs below are the first-pilot plan and are retained. The sentence that the only training length executed in this repository is `T=8` describes this earlier plan. Stage A later used the released 128-sample windows. This one-split plan, which named subject 30 as its pilot test subject, was not the study that was run. Stage A held out subjects 2–29 and left subject 30 sealed. See `uci_har_stage_a_subject_held_out_protocol.md`, `uci_har_stage_a_completion.md`, `uci_har_stage_a_paper_draft.md`, and `uci_har_subject30_holdout_plan.md`.

This plan is approved as preparation. It has not been executed. It is one
subject-disjoint split, not leave-one-subject-out over all 30 people, and
it is not an activity-recognition result.

WISDM v1.1 stays the fallback. It has no loader in this change.

## Provenance

| Item | Record |
| --- | --- |
| Dataset | UCI HAR, dataset 240, version 1.0 |
| Page | https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones |
| Names file | https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.names |
| Zip on that page | `UCI HAR Dataset.zip` (58.2 MB) |
| Historical zip | https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip |
| Current zip URL | https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip |
| DOI | https://doi.org/10.24432/C54S4K |
| Citation the names file requires | Anguita, Ghio, Oneto, Parra, and Reyes-Ortiz, ESANN 2013 |

Both zip URLs returned a file whose first bytes are the zip local-file
header `PK\x03\x04`. The historical zip (58.17 MB) was extracted in a
temporary directory outside this repository and passed to `load_uci_har`.
It was not copied into `data/raw/` and it is not in Git. `*.zip` stays
gitignored.

That load returned 10,299 windows of shape `(10299, 128, 3)`, all finite.
The donor train partition has 7,352 windows and the donor test partition
has 2,947. Subject ids are 1 through 30. Activity ids are 1 through 6, and
`activity_labels.txt` matches the six names below. Observed total
acceleration runs from −1.640 g to 2.198 g, inside the encoder's ±2.5 g
edges. Subject 30 (383 windows) and subject 1 (347 windows) are both only
in the donor train directory. The donor test subjects are 2, 4, 9, 10, 12,
13, 18, 20, and 24. The pilot split still follows subject id, so those nine
people are in the pilot training pool and subject 30 is the pilot test
subject. No encoder pass and no SNN pass was run on this extract.

The names file is the unit source. `total_acc_x/y/z` are the smartphone
accelerometer in standard gravity units g (9.80665 m/s²). Body acceleration
is total minus gravity. The 561-feature rows in `X_train.txt` and
`X_test.txt` are normalized to [−1, 1]. The loader reads total acceleration
only. `ucimlrepo.fetch_ucirepo(id=240)` returns those feature columns, so
it is not the encoder input.

The names file says the dataset is distributed AS-IS and that any commercial
use is prohibited. The UCI page at
https://archive.ics.uci.edu/ml/datasets/human+activity+recognition+using+smartphones
displays CC BY 4.0. Both notices stand. This repository does not decide
which one controls redistribution.

The names file repeats `total_acc_x_train.txt` in the sentence about the Y
axis. The loader uses `total_acc_y_*.txt` and `total_acc_z_*.txt`.

## What the loader keeps

From an extracted directory that contains `activity_labels.txt`, `train/`,
and `test/`:

- `train/Inertial Signals/total_acc_{x,y,z}_train.txt`
- `test/Inertial Signals/total_acc_{x,y,z}_test.txt`
- `train/y_train.txt`, `test/y_test.txt`
- `train/subject_train.txt`, `test/subject_test.txt`
- `activity_labels.txt`

Each inertial row stays 128 samples. Columns are X, Y, Z in g. Subject ids
must be integers 1 through 30. Labels must be the six names in the names
file: WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING,
LAYING. The three axes, the label, and the subject id for a row are one
window. Donor `train` and donor `test` are saved as `source_partition`.

## One split

`assign_pilot_split` ignores `source_partition`.

- Test subject: 30. Every window with that id is test, whichever donor
  directory held it.
- Validation subject: 1. This is the next id after 30 in the cyclic order
  1…30. It is the subject used if a later calibration needs a check set.
- Every other loaded subject is train.

Subject 30 and subject 1 were fixed before any score on the recordings.
This choice is a pilot convenience. It does not claim those people are
representative. If either id is absent, the split raises and the pilot
stops.

No window is recut. The donors already used 2.56 s, 50 Hz, and 50% overlap.
Overlapping windows of one person stay in the same role. We do not claim
that this project windowed the recordings before the split.

## First measurement, before any training

Run this only after the zip is extracted outside Git. Do not fit anything
on subject 30.

1. Load total acceleration with `load_uci_har`.
2. Assign the split above.
3. Call `encoder_event_counts` on the windows. The count is the length of
   `encode_window`, also split by plane, plus the same count divided by
   2.56 s. It is not the number of ON pixels after the occupancy OR.
   The 224×224 mapping stays as it is.
4. On a frozen seeded network, run a forward pass at input scale 1. Record
   spike counts per branch. The synthetic study found zero spikes for that
   default initialization: Kaiming weights, bias off, threshold 1, and a
   largest positive current of 0.390. Silence on these recordings would be
   the same operating-point fact, not a recognition score.
5. Repeat the forward pass with input scale 4, labeled as the diagnostic
   probe from `spike_activity.py`. Scale 4 is not an approved gain. Do not
   choose a gain from subject 30. Any later calibration may use training
   subjects only, with subject 1 as the check, and then stays frozen.

No delta-event baseline in this pilot. No accuracy or macro-F1 claim from
these forwards.

## Memory check before any epoch

Counted forward tensors for the current three-branch network, float32
occupancy on three 224 planes plus spike and membrane traces on the 56×56
maps:

- Batch size 1, `T=128`: 154,140,672 bytes (147 MiB).
- Batch size 2, `T=128`: 308,281,344 bytes (294 MiB).

Those totals match `partial_forward_tensor_bytes`. They are not peak
training memory. Autograd can retain more. One convolution-output volume
the size of the spike maps is 38,535,168 bytes (36.75 MiB) at batch size 1.
That figure illustrates one extra tensor. It was not measured, and a
backward pass can retain more than one.

The only training length executed in this repository is `T=8`.

`BACKWARD_PROBE` is the check to run before a training epoch:

- One window whose pilot role is train. Not subject 30. Not subject 1.
- Batch size 1, `T=128`.
- One train-mode forward and one backward.
- Zero optimizer steps.
- Record the process peak resident set and compare it with 147 MiB.
- Stop, whether the backward finishes or runs out of memory.

Scale 1 is the probe's first condition. A second single-window backward at
scale 4 may follow, still on a training subject, still with no optimizer
step, and still labeled diagnostic. Neither run selects a hyperparameter.

Do not start an epoch, a full subject, or LOSOCV until that resident-memory
number is known.

## Limits

- The released windows are already filtered, already 2.56 s, and already
  half-overlapped. Dataset 341's continuous files are not this loader.
- Total acceleration includes gravity. Body acceleration is a different
  signal and is not mixed in.
- Tests in `tests/test_uci_har.py` use synthetic files with the documented
  layout. The official extract was read only from a temporary directory and
  is not part of the test suite or the Git tree.
- The pilot status constant is `not_run` for the full measurement plan.
  A six-window feasibility probe from subjects 2–7 is recorded below.
  Subjects 1 and 30 were not encoded.

## Feasibility probe, 27 Oct 2026

Subjects 1 and 30 were not encoded, evaluated, or used to choose a scale.
The six windows are the first loader-order window of activity k on the
k-th training subject, training subjects being the ids other than 1 and 30
in ascending order. All six matches existed, so no fallback was used.

| Activity | Subject | Loader row | Donor directory | Events XY, YZ, XZ |
| --- | --- | --- | --- | --- |
| WALKING | 2 | 7431 | test | 523, 397, 449 |
| WALKING_UPSTAIRS | 3 | 488 | train | 371, 281, 317 |
| WALKING_DOWNSTAIRS | 4 | 7767 | test | 533, 381, 471 |
| SITTING | 5 | 716 | train | 99, 98, 92 |
| STANDING | 6 | 990 | train | 78, 57, 65 |
| LAYING | 7 | 1369 | train | 111, 143, 146 |

Subject 2 is a training subject in this pilot. That person’s walking
window happens to sit in the donor test directory. The donor directory is
not the pilot test fold.

Selected-window total acceleration stayed inside the encoder’s ±2.5 g
range. Sitting was 0.055 g to 0.916 g. Downstairs reached 1.808 g.

Scale 1, eval, `no_grad`, seed 0, bias off, threshold 1. Spike counts are
XY, YZ, XZ. Each plane has 25,088 conv units (8×56×56).

| Activity | Spikes | Active-unit fraction, plane with spikes | Membrane max XY, YZ, XZ |
| --- | --- | --- | --- |
| WALKING | 0, 3, 0 | YZ 0.000120 | 0.729, 1.189, 0.841 |
| WALKING_UPSTAIRS | 0, 2, 0 | YZ 0.000080 | 0.624, 1.074, 0.685 |
| WALKING_DOWNSTAIRS | 0, 5, 0 | YZ 0.000159 | 0.855, 1.107, 0.891 |
| SITTING | 0, 2, 0 | YZ 0.000040 | 0.749, 1.051, 0.789 |
| STANDING | 0, 1, 0 | YZ 0.000040 | 0.673, 1.038, 0.908 |
| LAYING | 0, 0, 2 | XZ 0.000040 | 0.856, 0.967, 1.017 |

Median and 95th-percentile membrane were 0 on every plane. Feature L2 was
0 on the silent planes. The nonzero plane’s four temporal-bin L2 values
were on the order of 1.

Scale 4, same windows and weights, diagnostic only. Spike counts XY, YZ, XZ:
169/250/219, 146/184/179, 209/271/221, 42/71/54, 31/40/33, 49/98/106.
Every plane had a nonzero feature L2. This scale was not selected.

One backward, fresh process, subject 2 walking window, shape `(128, 3)`,
batch size 1, six-class cross-entropy on class index 0, train mode, scale 1,
zero optimizer steps. Loss 1.7748, finite. All parameter gradients finite,
including `readout.weight` (absolute sum 4.983). Parameters unchanged.
Forward 3.39 s, backward 5.49 s, 12 CPU threads.

Measured memory is process RSS, not the 154,140,672-byte counted-tensor
estimate. `getrusage` peak and `mach_task_basic_info.resident_size_max`
agreed. The backward process peaked at 423,301,120 bytes (403.7 MiB). The
twelve eval forwards peaked at 540,958,720 bytes (515.9 MiB). An earlier
sampler that forked `ps` during the convolution aborted the interpreter and
is not part of these figures.

One window fits. A pass over the 9,569 training-role windows, at about 9 s
each, is on the order of a day and was not run. Dense `T=128` training of
the full pool is not the next step.
