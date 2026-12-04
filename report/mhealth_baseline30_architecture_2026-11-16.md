# Current MHEALTH SNN architecture

The `baseline30` model classifies 11 activities from right-forearm acceleration. It applies one shared convolutional layer separately to three single-channel sequences (XY, YZ, and XZ) and combines their features after spike aggregation.

```text
Per plane    300 × 1 × 224 × 224 → shared Conv2d → 300 × 8 × 56 × 56
             → plane-specific LIF → spike sums → 4 × 8 × 4 × 4
Three planes → concatenate → 1,536 spike features → linear → 11 logits
Mean XYZ     → linear → 11 logits added to the spike-based logits
```

| Stage | Current implementation |
|---|---|
| Input encoding | Resample from 50 Hz to 30 Hz. Use 10-second windows (300 samples) with a 5-second hop. Apply the radial-log transform with the low-pass gravity component, then rasterize the three planes using a 1 × 1 marker and input values of 0 or 2. |
| Shared convolution | Apply the same Conv2d to every plane and time step. One input channel, eight 5 × 5 filters, stride 4, padding 2, and no bias. Each frame produces eight 56 × 56 feature maps. |
| Spiking layer | Apply leaky integrate-and-fire neurons after convolution. Each plane maintains its own membrane state across the window. The leak factor is fixed at 0.9, the threshold is 1.0, and the reset subtracts the threshold. |
| Spike aggregation | Sum spikes spatially into a 4 × 4 grid per feature map and temporally into four consecutive 75-step bins. Concatenating the three planes yields 1,536 features (3 × 4 × 8 × 4 × 4). |
| Classifier | Map the 1,536 spike-count features to 11 logits with a linear layer. Add a second linear contribution from the window means of the three resampled, unfiltered acceleration axes in g. |

The model has 17,140 trainable parameters.

## Encoder behavior discussed at the meeting

When two consecutive samples land on the same pixel, that plane's input frame is currently empty. The proposed persistent-tip change would mark the pixel on those steps. This can be verified by rendering the exact model input for the same window before and after the change.

## Feedback requested

For the next experiment in Colab, what convolutional stages and filter counts would you try first? In particular, would you reduce the first-layer stride from 4 to 2 and downsample in later stages?

The baseline's five-fold held-out test macro-F1 is pending.
