# MHEALTH spiking vision architecture

## 1. Current baseline (`baseline30`)

Input is a 10-second window of right-forearm acceleration, resampled to 30 Hz. Radial-log encoding with the low-pass component produces 300 occupancy frames per projection (XY, YZ, XZ). A frame is a single 224 × 224 map with values 0 or 2. The baseline uses a 1 × 1 marker. After the first sample, a plane receives an empty frame when two successive projected points quantize to the same pixel.

### Forward pass per projection

| Operation | Configuration | Output shape |
|---|---|---|
| Input frame at time t | One occupancy channel | 1 × 224 × 224 |
| Conv2D | 1 → 8 channels, 5 × 5 kernel, stride 4, padding 2, no bias | 8 × 56 × 56 |
| LIF | Fixed leak 0.9, threshold 1.0, subtractive reset, arctangent surrogate gradient | 8 × 56 × 56 spikes |
| Spatial sum | Sum each 14 × 14 region within a feature map | 8 × 4 × 4 per step |
| Temporal sum | Four consecutive 75-step bins | 4 × 8 × 4 × 4 per window |

The same convolution weights serve all three planes. Each plane starts a window with a zero membrane state and carries that state across its 300 steps. After the temporal sum, flatten and concatenate the planes in XY, YZ, XZ order to obtain 1,536 spike-count features. A linear layer maps those features to 11 activity logits. A separate bias-free 3 → 11 layer maps the window means of the resampled, unfiltered XYZ acceleration in g and adds its outputs to the logits. Total trainable parameters are 17,140.

## 2. Proposed spiking vision backbone

Try three Conv2D → LIF stages. Use stride 2 in the first layer to preserve a 112 × 112 map for the next stage. As the maps shrink, increase the number of feature channels. Each stage convolves the spikes from the preceding stage at the same time step.

| Stage | Conv2D channels | Kernel / stride / padding | Output after LIF |
|---|---|---|---|
| 1 | 1 → 16 | 5 × 5 / 2 / 2 | 16 × 112 × 112 |
| 2 | 16 → 24 | 3 × 3 / 2 / 1 | 24 × 56 × 56 |
| 3 | 24 → 32 | 3 × 3 / 2 / 1 | 32 × 28 × 28 |

Share the backbone weights across the planes and keep a separate membrane state for every stage in each plane. Start with the baseline LIF settings and bias-free convolutions. The last stage supplies spike counts to the same 4 × 4 spatial grid and four temporal bins. Concatenation then gives 6,144 features for the linear classifier. Retain the mean-XYZ contribution. The design has 78,396 trainable parameters, including the larger classifier.

### First comparison in Colab

Verify the persistent-tip encoder on an exact model-input rendering. Then use the same verified encoder, splits, and checkpoint-selection rule for the one-layer model and the proposed backbone. Before running all five folds, check GPU time and peak memory on a full 300-step training window and inspect firing rates at each stage. Report held-out macro-F1 with per-class results once checkpoint selection is complete. The proposed backbone has no training results yet.

### Feedback requested

Would you start with these three stages and a first-layer stride of 2? Is there a different channel progression or downsampling schedule you would try first?

Design reference: [snnTorch convolutional SNN tutorial](https://snntorch.readthedocs.io/en/latest/tutorials/tutorial_6.html).
