# Architecture: shared Conv2d across XY / YZ / XZ

```text
XYZ window (dataset-specific duration)
        │
        ▼  PAMAP2: raw m/s² → g  (/ 9.80665) before encode
Trajectory encoder 224×224  (G_MAX=2.5 fixed)
        │
   ┌────┼────┐
   ▼    ▼    ▼
  XY   YZ   XZ   occupancy frames (T,1,224,224)
   │    │    │
   └──┬─┴─┬──┘
      ▼
 ONE shared Conv2d  (same weight tensor W)
      │
   ┌──┼──┐
   ▼  ▼  ▼
 LIF_XY LIF_YZ LIF_XZ   ← independent membranes
   │  │  │
   └──┼──┘
      ▼
 spike-sum pool + temporal bins
      ▼
 concat features → Linear(n_classes)
```

**Weight sharing across planes** means the same `Conv2d` parameters process
each plane’s frames in turn. It is **not** a single convolution with three
input channels.

Legacy UCI HAR Stage-A checkpoints use `share_conv=False` (three unshared
`Conv2d` modules) so frozen weights remain loadable.
