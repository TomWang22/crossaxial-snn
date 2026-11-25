# Spatial marker size: matched MHEALTH comparison

Five new 3x3 baseline fits and five held-out tests are complete. The completed
1x1 baseline is reused as the fixed control. Only marker size changes within
the single-stage baseline; this does not test a marker-by-depth interaction.

Both arms use 30 Hz, 300 timesteps, three 224x224 projections, nonpersistent
encoding, gain 2, mean-XYZ features, seed 0, Adam, batch 16, the same sample
ordering and the same per-fold learning rate and achieved epoch count.
Test subjects are 1-5, validation subjects 6-10 and the other eight train
each fold. Both arms test the same 638 windows and eleven fixed classes.

| Marker | Mean subject macro-F1 | Sample SD |
|---|---|---|
| 1x1 | 0.6010 | 0.0516 |
| 3x3 | 0.5810 | 0.0504 |

The paired mean difference, 3x3 minus 1x1, is -2.00 percentage points.
The expanded marker did not improve average recognition under these settings.

| Test subject | Validation subject | 1x1 F1 | 3x3 F1 | Epochs per arm | Learning rate | 1x1 selected epoch | 3x3 selected epoch |
|---|---|---|---|---|---|---|---|
| 1 | 6 | 0.6363 | 0.5345 | 15 | 0.0003 | 2 | 2 |
| 2 | 7 | 0.5396 | 0.6519 | 15 | 0.003 | 1 | 5 |
| 3 | 8 | 0.6048 | 0.6159 | 15 | 0.001 | 3 | 9 |
| 4 | 9 | 0.5604 | 0.5530 | 40 | 0.003 | 30 | 23 |
| 5 | 10 | 0.6640 | 0.5497 | 31 | 0.003 | 21 | 7 |

Each arm selects its checkpoint by highest validation macro-F1, with lower
validation loss breaking ties. All five new selections were frozen before
the new tests. The 3x3 arm uses exactly 116 matched training epochs, with no
marker-specific learning-rate tuning or new early-stopping search.

Checkpoint hashes, source/data identities, equal fit/validation/test windows,
matched epoch/update/LR/batch budgets, validation selections and metrics
recomputed from individual predictions were verified. The recomputed summary
exactly matches the saved summary.

This is an exploratory follow-up on previously viewed test subjects with one
initialization seed. The inherited learning rates and budgets need not be
optimal for 3x3. Matching a training budget does not establish convergence.
Subject variability is substantial: 3x3 improved subjects 2 and 3 and reduced
scores for subjects 1, 4 and 5. No energy advantage is measured.

[One-page marker report](mhealth_marker_size_results.pdf)

[Combined research report](mhealth_complete_research_results.pdf)

[Fixed marker protocol](../docs/mhealth/marker_ablation_protocol.md)

[Saved predictions and learning curves](data/README.md)
