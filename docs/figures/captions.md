# Figure captions

Regenerate every figure from the repository root with:

```text
PYTHONPATH=src python docs/figures/make_stage_a_figures.py
```

The script reads the official extract at
`/tmp/uci-har-check/UCI HAR Dataset` and the saved Stage-A score JSON.
It copies one subject-2 window and does not plot subject 1 or subject
30. It does not train, rescore, or edit a result file.

Figures 1–5 are one illustration window: official UCI HAR total
acceleration, subject 2, loader row 7431, activity WALKING, donor
partition `test`. It is the earliest WALKING window of subject 2 in
loader order. Subject 1 and subject 30 are not plotted. The window is
not scored.

Figures 7–9 read `outputs/results/stage_a/fold_XX/{trajectory,delta}_score.json`
for subjects 2–29. Each subject contributes one number. Windows are
not pooled. The plotted equal-subject means match the completion note:
trajectory accuracy 0.48878559404047695, delta accuracy
0.3622990057189105, trajectory macro-F1 0.4484064075301526, delta
macro-F1 0.24606455658851178, trajectory raw events/window
807.5335419403864, and delta raw events/window 78.95289159964196.

## Figure 1

`figure_01_window_acceleration.png`

The 128 total-acceleration samples on X, Y, and Z. Time is seconds at
50 Hz, from 0 to 2.54 s. Acceleration is in g. This is the continuous
input, not a raster and not a spike train.

## Figure 2

`figure_02_continuous_phase_space.png`

The same samples drawn as continuous phase-space curves. XY plots X
against Y, YZ plots Y against Z, and XZ plots X against Z. Units are g.
The top row keeps the encoder domain, −2.5 g through +2.5 g. The bottom
row is a display zoom of the same samples. Its limits follow the data
and are not the encoder domain. The mark at the first sample is t = 0
and the square is t = 127. No pixel grid is applied. These panels are
not time-collapsed rasters.

## Figure 3

`figure_03_rasterized_planes.png`

The same window after `g_to_pixel` and Bresenham. The top row is the
full 224 by 224 grid. The bottom row is a display crop of that same
array; only the axis limits change. Gray cells are binary occupancy
collapsed across all 128 samples, so this figure is time-collapsed.
Orange rings are the 128 mapped sample coordinates. Row 0 is the top
in both rows, matching `frame[t, 0, row, column]`. Column increases to
the right. This window emits 523 XY events, 397 YZ events, and 449 XZ
events, 1369 raw trajectory events in total. The collapsed image is
not that count.

## Figure 4

`figure_04_trajectory_time.png`

Time-resolved trajectory events for the same window. Each point is one
raw emitted event. Time is in seconds. The vertical pixel index places
0 at the top, matching the raster. The right column draws two different
counts. The solid curve is the cumulative number of raw emitted events.
The dashed curve is the number of distinct spatial pixels, meaning
distinct `(column, row)` pairs on that plane, visited from the start
of the window through that time. The dashed curve is not the count of
unique `(t, plane, row, column)` occupancy voxels. The curves separate
when the path revisits a pixel at a later sample. Gain is not applied.
This panel is not time-collapsed.

## Figure 5

`figure_05_delta_time.png`

The delta encoder on the same window at threshold 0.05 g. That
threshold is the one stored on every completed Stage-A delta fold. It
is not a new selection. Sample 0 emits nothing. Each later marker is
one raw ON event on X, Y, or Z, placed at the current sample’s mapped
column and at fixed row 112. Time is in seconds. The vertical position
is the stream identity, not a pixel row. This window emits 66 X, 47 Y,
and 31 Z events, 144 raw delta events. The bar chart compares that
count with the 1369 trajectory events from the same samples. Counts
are taken before occupancy. The panel is not time-collapsed.

## Figure 6

`figure_06_snn_diagram.png`

The executed path: sparse events, binary occupancy, gain, then three
Conv2d branches that do not share weights. Each branch uses Leaky
neurons. Their spikes pass through 4 by 4 spatial spike-sum pooling
and four temporal bins, then concatenation to 1536 features and a
linear map to six activity logits. The drawn constants are fixed
`beta=0.9`, threshold 1, subtract reset, kernel 5, stride 4, padding
2, 8 channels, and `learn_beta=False`. Beta is not learned. This is a
diagram of `ThreeBranchConfig`, not a scored forward pass and not an
event count.

## Figure 7

`figure_07_paired_accuracy.png`

Stage-A accuracy for every held-out subject from 2 through 29.
Trajectory and delta each have 28 points. Subjects 14 and 28 are
marked because delta is ahead there. The near ties at subjects 9, 12,
and 21 remain in the same series.

## Figure 8

`figure_08_events_and_accuracy.png`

Left: raw encoder events per window for each held-out subject. Right:
that subject’s accuracy against its raw event rate, 28 points per
encoder. The event rate is `raw_encoder_event_total` divided by the
subject’s window count. It is not an occupied-voxel count, a
gain-scaled amplitude, or an SNN spike count. The scatter is
descriptive. It does not establish a causal relationship, and it does
not establish an energy relationship.

## Figure 9

`figure_09_class_recall.png`

Equal-subject mean recall. For each subject, recall is the saved
confusion diagonal divided by that row’s support. The 28 subject
recalls are then averaged with equal weight. SITTING and STANDING are
the weak stationary classes, and WALKING_UPSTAIRS is the weak
locomotion class. The equal-subject means are:

- WALKING: trajectory 0.45380196371981996, delta 0.4088579188839013
- WALKING_UPSTAIRS: trajectory 0.33367591324276163, delta 0.07977531597481573
- WALKING_DOWNSTAIRS: trajectory 0.8560108379402999, delta 0.7173202815162375
- SITTING: trajectory 0.11883909867989684, delta 0.0013636363636363635
- STANDING: trajectory 0.5120940076420081, delta 0.0012232351957176312
- LAYING: trajectory 0.7047261914172943, delta 0.9771999779817827
