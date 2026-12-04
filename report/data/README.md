# MHEALTH result evidence

These files are unchanged exports from the verified completed experiments.

- `larger_budget/`: baseline and Vision experiment settings, batch benchmarks,
  frozen selections, per-fold learning-rate selection, learning curves,
  validation records, held-out predictions and verified aggregate results.
- `marker_matched/`: matched 3x3 baseline settings, frozen selections, learning
  curves, held-out predictions and verified aggregate results. Its fixed 1x1
  control is the baseline in `larger_budget/`.
- `manifest.json`: SHA256 hashes and source archive identities for these
  exported JSON files and the three research PDFs.

There are fifteen held-out test reports, each containing the exact window
keys, true labels, predictions, selected-checkpoint identity and metrics.
The two experiments reuse the same five test participants; they are not
independent replications. The primary aggregate averages the five subject
macro-F1 scores. Pooling all windows is a separate aggregation.

All fifteen final checkpoint hashes and their validation selections were
checked against the preserved original checkpoints before publication.
Full model/Adam checkpoints, raw recordings and Colab recovery archives remain
outside Git under the repository's existing data/weight exclusions. These
JSON files support recomputing the reported metrics and reviewing training
histories; inspecting weights or running the full checkpoint finalizer also
requires the preserved checkpoint archives.

The public dataset is MHEALTH, right-forearm acceleration. Input recording
hashes, window identities and frozen scientific source hashes are recorded
in the experiment and test metadata. Operational notes and email drafts are
not research evidence and are not included in this export.
