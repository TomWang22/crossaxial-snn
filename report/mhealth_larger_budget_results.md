# MHEALTH: larger-budget baseline and spiking Vision comparison

Ten model/fold fits and ten held-out tests are complete. All selected weights, training histories, source/data identities and prediction-derived metrics were verified.

Five folds use test participants 1-5, validation participants 6-10 and the other eight for training. Both pipelines use 30 Hz, 300 timesteps per 10-second window and three 224x224 projections. Each pipeline tests the same 638 windows.

| Pipeline | Mean subject macro-F1 | Sample SD | Completed epochs by fold |
|---|---|---|---|
| Baseline | 0.6010 | 0.0516 | 15, 15, 15, 40, 31 |
| Vision | 0.5850 | 0.1088 | 15, 15, 18, 15, 25 |

Vision minus baseline: -1.61 percentage points.

All ten fits stopped under the declared validation early-stopping rule. No fit reached the maximum 100-epoch cap. Minimum 15 epochs, patience 10 and macro-F1 improvement threshold 0.001 were implementation choices.

Per-fold learning rates were selected from 0.0003, 0.001 and 0.003 using three-epoch training/validation pilots; the selected pilot continued. Batch size was chosen by measured end-to-end throughput within a GPU-memory safety margin, rather than by maximizing allocated memory. Selected batches were 16 for baseline and 4 for Vision.

## Subject-level results

| Test subject | Baseline F1 | Vision F1 |
|---|---|---|
| 1 | 0.6363 | 0.7398 |
| 2 | 0.5396 | 0.5354 |
| 3 | 0.6048 | 0.6048 |
| 4 | 0.5604 | 0.4428 |
| 5 | 0.6640 | 0.6021 |

## Interpretation

This compares complete pipelines: encoder persistence and deeper-layer LIF thresholds differ alongside depth. It does not isolate the causal effect of adding convolutional layers. The earlier two-epoch test scores had already been viewed, so this is an exploratory follow-up on the same participants. One seed and five held-out participants limit the conclusions.

The separate matched 1x1/3x3 marker experiment is complete. Its five new fits and five held-out tests gave mean subject macro-F1 0.5810 for 3x3 versus 0.6010 for the fixed 1x1 baseline control, a paired mean difference of -2.00 percentage points. It changes marker size within the baseline and does not measure an interaction with Vision. See [marker methods and results](mhealth_marker_size_results.md) and [the fixed protocol](../docs/mhealth/marker_ablation_protocol.md).

[Verified four-page research report](mhealth_larger_budget_results.pdf)

[Combined five-page research report](mhealth_complete_research_results.pdf)

[Saved predictions, learning curves and verification evidence](data/README.md)
