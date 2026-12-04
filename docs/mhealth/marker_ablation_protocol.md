# Spatial marker comparison

The question is whether expanding the input marker from 1x1 to 3x3 changes
recognition performance within the single-stage MHEALTH spiking baseline.
The completed baseline/Vision comparison remains a separate experiment.

## Fixed control and new arm

The 1x1 control is the completed larger-budget baseline, preserved in the final
archive with SHA256
`e6a8286602bf1ea57b515c35dd16c71dacd9c02bbd74b2d4cf8065880fc8fb09`.
It is reused, not retrained. Only the 3x3 arm is trained.

Both arms use the same baseline architecture, gain, nonpersistent event rule,
30 Hz preprocessing, 300 timesteps, three 224x224 projections, seed 0, Adam,
batch 16, activation-checkpoint chunk 25 and per-epoch sample ordering. The
3x3 encoder expands each existing event in its own plane and timestep; empty
timesteps stay empty. Mean-XYZ features and labels are unchanged.

| Fold | Test subject | Validation subject | Learning rate | Epochs in each arm |
|---|---|---|---|---|
| 1 | 1 | 6 | 0.0003 | 15 |
| 2 | 2 | 7 | 0.003 | 15 |
| 3 | 3 | 8 | 0.001 | 15 |
| 4 | 4 | 9 | 0.003 | 40 |
| 5 | 5 | 10 | 0.003 | 31 |

The remaining eight subjects train each fold. New models start from the same
initialization seed as the control, rather than fine-tuning its final weights.
The new arm uses the achieved control epoch count exactly: 116 epochs across
five independent fits. It does not use marker-specific learning-rate tuning or
a new early-stopping budget. This is a matched budget, not proof of convergence.

## Selection, evaluation and recovery

Each arm selects its best checkpoint by validation macro-F1, breaking ties by
lower validation loss. All five 3x3 selections freeze before any new tests.
The same fixed eleven classes and exact held-out windows/labels are used in
both arms. Report the per-subject scores, mean and sample SD, and paired mean
3x3-minus-1x1 difference. Recompute all metrics from individual predictions.

The runner records immutable source/control identities and saves model, Adam,
CPU/CUDA random state and mid-epoch position. It refuses incompatible resumes.
The Colab wrapper embeds recovery ZIPs at epoch boundaries and every ten
minutes. A new Google VM must restore the newest verified recovery archive;
rerunning an old bootstrap alone does not recover progress made after it.

## Reproduction

Prepare the self-contained Colab notebook from the verified reference archive:

```bash
python scripts/build_mhealth_marker_colab.py \
  --archive /path/to/MHEALTH_larger_budget_FINAL_2026-11-24.zip \
  --output /path/to/artifacts
```

The builder runs no training. Open its generated notebook in Google Colab
with an available T4 runtime. The
notebook restores the frozen control, verifies all public recording hashes,
trains five new arms, performs five tests and generates a verified report.
Scientific training is explicitly blocked on the Mac/CPU.

The underlying runner can also operate on an already restored Google workspace:

```bash
PYTHONPATH=src python scripts/run_mhealth_marker_ablation.py run \
  --data data/raw/mhealth \
  --control runs/mhealth_batched_larger_budget_v1 \
  --output runs/mhealth_marker_matched_v1
```

## Interpretation limits

This is an exploratory follow-up: the control and earlier test scores were
already viewed. Settings and budgets are inherited from the 1x1 control and
need not be optimal for 3x3. One initialization seed is used. The experiment
does not measure marker-by-depth interactions or an energy advantage.
The completed, verified results are in
[the marker comparison report](../../report/mhealth_marker_size_results.md).
