# MHEALTH track (Sergey)

## Completed subject-held-out experiments

The current research uses five test participants (1-5), five distinct validation
participants (6-10) and eight training participants per fold. All fifteen
model/fold fits and held-out tests are complete. Mean subject macro-F1 is
0.6010 for the baseline, 0.5850 for Vision and 0.5810 for the matched 3x3
baseline marker follow-up. The two comparisons answer separate questions.

- [Combined research report](../../report/mhealth_complete_research_results.pdf)
- [Baseline/Vision methods and results](../../report/mhealth_larger_budget_results.md)
- [Matched 1x1/3x3 marker results](../../report/mhealth_marker_size_results.md)
- [Saved predictions, learning curves and verification evidence](../../report/data/README.md)

The sections below describe the earlier loader and single-participant
development experiments. Their settings and scores are retained as historical
evidence and should not be substituted for the current five-fold results.

## Earlier development experiments

The raw right-forearm loader is verified on all ten MHEALTH recordings.
It returns 500-sample XYZ windows in g, activity IDs, fixed class indices,
and participant IDs. See methodology.md for the window and label policy.

| Item | Path |
|------|------|
| Raw loader | `src/crossaxial_snn/datasets/mhealth.py` |
| Config | `configs/mhealth/scaffold.yaml` |
| Raw data | `data/raw/mhealth/` |
| Outputs | `outputs/mhealth/{verification,experiments}/` |
| Methodology | [`methodology.md`](methodology.md) |
| Results | [`results.md`](results.md) |

Reuses shared `crossaxial_snn` encoder (`G_MAX=2.5`), occupancy, shared-Conv
SNN, spike metrics, and GIF tools — do not duplicate those modules.

## Local commands

```bash
python scripts/mhealth_status.py
python scripts/mhealth_status.py --inventory
python scripts/verify_mhealth_preprocessing.py
python scripts/verify_mhealth_radiallog.py
python scripts/verify_mhealth_snn.py
python scripts/pilot_mhealth_training.py
python scripts/train_mhealth_epoch.py
python scripts/train_mhealth_epoch.py --raw-xyz
python scripts/train_mhealth_epoch.py --mean-xyz
python scripts/check_mhealth_posture_baseline.py --all-activities
pytest tests/test_mhealth.py tests/test_mhealth_signal_processing.py tests/test_mhealth_scaffold.py tests/test_track_paths.py -q
```

The inventory command requires all ten recordings and writes
`outputs/mhealth/verification/raw_window_counts.csv` and
`outputs/mhealth/verification/raw_window_manifest.json`.
The manifest records original row bounds, participant IDs, labels, label
fractions, class mapping and rejection counts. Training/evaluation splits
are fixed in `configs/mhealth/development_v1.json`: fit 1..8, development 9,
final test 10. Development scores and diagnostics are in [results.md](results.md).

The radial-log command reads `subject1_walking_filtered.npz` from the filter
verification step. It writes separate `subject1_walking_radiallog_inputs.npz`,
`subject1_walking_radiallog.gif`, `subject1_walking_radiallog.png` and
`radiallog_verification.json` outputs. The input archive stores uint8 values
0/2 with gain already applied. Cast to float32 and add a batch dimension
before passing each plane to the SNN; do not multiply by gain again.

The SNN command reads this archive and checks a freshly initialized,
11-class shared-convolution model in evaluation mode on CPU with seed 0.
It compares classifier-forward spike totals against an independent streamed
counting forward, with reset membrane states for each. It saves
`snn_verification.json` with separate input pixel activity and internal LIF
activity per plane and combined, per timestep and per second. The report
also includes per-neuron firing rates, logits, shapes and model settings.
These untrained outputs are a pipeline verification, not recognition scores.

The training pilot reads only fit participant 1 and selects four pure-label
windows for activities 1, 4, 7 and 11. It performs four Adam updates (lr 0.001,
batch size 1, all 500 timesteps), measures time and process peak RSS, and
checks that convolution and readout weights change. It creates a unique
directory under `outputs/mhealth/experiments/cpu_pilot_*` containing
`checkpoint.pt` and `report.json`. The checkpoint includes weights, Adam
state, Torch RNG state, split/model/preprocessing settings, source/code
hashes and the completed window identifiers. This pilot has no resume
command; repeating the command starts a separate run. Its checkpoint can
be read back for a continuation using the saved optimizer and RNG state.

The first step includes warmup; the report gives the mean encode/train time
of the remaining three. Budgets of 4 GiB process peak RSS and 180 seconds
are checked between steps, including after the last checkpoint. They do
not interrupt an expensive individual forward/backward pass. Full training
or development/final scoring is not started by this pilot command.

## One development epoch

`train_mhealth_epoch.py` starts a fresh seed-0 model, fits one epoch on all
996 windows from participants 1..8 in a saved shuffled order, then evaluates
the 124 windows of development participant 9 with frozen weights. Final
participant 10 is never loaded. The pilot's four updates are not reused.
Optimizer/model settings are from `development_v1.json`; one-epoch runtime
settings are in `one_epoch_v1.json`. Expect roughly 55 minutes for fitting
based on the four-window pilot, plus setup and development evaluation.

Every fresh first-epoch run gets a new `outputs/mhealth/experiments/epoch1_*` directory.
Progress is printed and model/Adam/RNG state is atomically checkpointed
every ten training windows. The report includes the exact window order,
source/code hashes, fixed class mapping, loss history and development
predictions. An exclusive run lock prevents concurrent continuation.

To continue a stopped run, use the same command with `--resume` followed
by its run directory. Resume reads the last complete checkpoint, validates
config/code/source hashes, and repeats any work after that checkpoint.
Only unchanged runs can be resumed. A completed run is not trained again.
Ctrl-C preserves the last checkpoint and marks the report interrupted.

The default input mode uses filtering and radial-log. `--raw-xyz` uses raw
acceleration coordinates in g. `--mean-xyz` uses the radial-log streams and
adds the three raw window means in g to the linear readout. The added
readout weights start at zero, preserving the initial baseline logits.
All modes use the same class mapping, split, seed and training settings.
Pass the same input-mode flag when resuming its interrupted run.

To add one epoch to a completed run, use `--continue-from RUN_DIRECTORY`,
with `--mean-xyz` or `--raw-xyz` when appropriate. This restores model,
Adam and RNG states into a new `epoch2_*` directory. The report records
the parent checkpoint path/hash and epoch number. A deterministic
permutation seeded with `seed + epoch_number` gives matching window order
across variants in that epoch. Later epochs follow the same convention.
The original completed checkpoint supplies the starting state.

The next-epoch path validates data/configuration and code hashes.
Explicitly reviewed historical runner/helper revisions are accepted for
the existing first-epoch checkpoints. Resuming an interrupted epoch
requires its original code/configuration and data hashes.

`check_mhealth_posture_baseline.py` fits class centers using mean raw XYZ
from participants 1–8, then evaluates participant 9. Its default task is
standing versus sitting. `--all-activities` evaluates all 11 classes.
`compare_mhealth_postures.py` plots all development standing/sitting windows.

After training, the report gives development macro-F1 over the fixed 11
classes, accuracy, per-class F1/support, a confusion matrix, and separate
input/LIF rates. Missing-class F1 uses zero. Rate denominators use the sum
of processed 10-second windows, including overlap and per-window resets.
The per-neuron denominator is 8*56*56 units per plane.
These scores describe development participant 9 at the reported epoch.
Final evaluation is available separately as described below; full LOSO is
not implemented by this command.
The invocation has between-window limits of 4 GiB peak RSS and two hours;
an individual backward pass is not interrupted by these budget checks.

## Frozen final evaluation

After selecting the checkpoint using development participant 9, run:

```bash
.venv/bin/python scripts/evaluate_mhealth_final.py --checkpoint outputs/mhealth/experiments/epoch1_mean_xyz_80jwq19c/checkpoint.pt
```

The selected first-epoch mean XYZ model has the highest observed fixed-class
development macro-F1 (0.6349) among the completed experiments. This command
infers its input mode and architecture from the checkpoint. It freezes the
checkpoint hash, settings, development selection evidence and evaluation
code hash in `outputs/mhealth/experiments/final_test_v1/report.json` before
requesting any final participant rows. It loads only participant 10, performs
no optimizer updates and verifies that model state and the original checkpoint
remain unchanged. Do not tune the model using the final results.

Rerunning the identical command resumes interrupted evaluation with the same
frozen selection, final source hashes and window keys. Each completed window
is saved atomically. A completed report is returned without scoring again;
a different checkpoint/configuration/code is rejected in this final run.
An exclusive lock prevents concurrent execution. This is a local reproducibility
guard, not a repository-wide registry of all possible experiments.

Outputs include fixed 11-class macro-F1, accuracy, per-class F1/support,
window predictions, `final_confusion_matrix.png`, separate input active pixel
and emitted internal LIF spike totals/rates by plane and combined, and per-neuron
normalization. Time denominators sum processed window durations (122 windows
correspond to 1,220 seconds, with overlap counted again). Per-timestep entries
are means over processed timesteps. The continuous mean XYZ readout is not
included in trajectory pixel or LIF counts. This is a single held-out-participant
evaluation, not LOSO. Sergey completed this evaluation: macro-F1 0.7753 and
97/122 correct windows (79.51% accuracy). The full results and limitations
are recorded in [results.md](results.md).
