# Stage-A method audit

Status: review note. This audit describes the code that produced the
saved Stage-A scores. It does not change that code, rerun a fold, or
open subject 30.

The conceptual reference is `docs/research_proposal.pdf`, the one-page
note dated 5 October 2026 titled “Cross-axial Trajectory Encoding of
Accelerometer Signals for Spiking Neural Networks.” The executed method
is the committed encoder, occupancy adapter, three-branch network, and
Stage-A protocol. Each point below uses one of three labels.

- **Proposal requirement.** The October 5 proposal states it.
- **Executable choice.** The experiment needed a concrete rule, and
  that page does not state it. Stage A ran the rule in the committed
  code.
- **Proposed but not exercised.** The proposal names it as a
  possibility. Stage A did not use it. Learnable beta is the instance
  that matters: Stage A used fixed `beta=0.9` and `learn_beta=False`.
  The model did not learn beta.

## 1. Window

Proposal requirement at the level of a three-axis accelerometer window.
The 128-sample, 50 Hz grid is an executable choice. It is the
official UCI HAR total-acceleration window in
`src/crossaxial_snn/uci_har.py`: `WINDOW_SAMPLES = 128` and
`SAMPLE_RATE_HZ = 50`. The loader reads `total_acc` only. Body
acceleration and gyroscope channels are not encoder inputs. One window
is 128/50 = 2.56 s. Event field `t` is the sample index on that grid,
not a wall-clock timestamp.

## 2. Coordinate domain

Proposal requirement. The proposal says an empty 224×224 image, with
−2.5 g and +2.5 g on the edges and larger values clipped, and no other
scaling. The implementation sets `IMAGE_SIZE = 224` and `G_MAX = 2.5`
in `src/crossaxial_snn/encoder.py`.

## 3. Pixel formula

Executable choice. The proposal does not give a rounding rule.
The executed map is

```text
clip(rint((clip(g, -2.5, 2.5) + 2.5) / 5.0 * 223), 0, 223)
```

`np.rint` is round-half-to-even. Checked values:

- −2.5 g maps to 0.
- +2.5 g maps to 223.
- 0 g produces 111.5 before rounding and maps to 112, the even
  neighbor.
- The input −1.9955156950672646 g evaluates to 22.5 and maps to 22.
  Adding one half and taking the floor maps that same input to 23.
- Values outside ±2.5 g clip to the same edge pixels as ±2.5 g.

## 4. Planes and orientation

Proposal requirement for the three planes, in this order: XY, then YZ,
then XZ. Plane ids are 0, 1, and 2. Axis order inside a plane is an
executable choice and is fixed in `_PLANES`:

- XY: column from X, row from Y.
- YZ: column from Y, row from Z.
- XZ: column from X, row from Z.

Event `x` is the column. Event `y` is the row. Occupancy is written at
`frame[t, 0, y, x]`. A plot that puts row 0 at the bottom does not
match that array.

## 5. Trajectory events

Proposal requirement for the pen rule. The proposal says the first sample
only places the pen and emits one event, later samples draw a straight
line, every pixel on that line except the start emits one event, and a
still sensor emits nothing further. The implementation follows that
rule and names the line algorithm.

`bresenham_line` includes both endpoints. `encode_window` emits the
full point at `t = 0` on each plane, then emits `line[1:]` for samples
`t = 1 … 127`, with `t` set to the destination sample. A repeated
coordinate returns a one-point line, so `line[1:]` is empty and a
stationary step emits nothing. A later sample that returns to an
earlier pixel emits a new raw event.

Checked Bresenham paths, including both endpoints:

- Horizontal `(0,0)` to `(4,0)`: `(0,0), (1,0), (2,0), (3,0), (4,0)`.
- Vertical `(0,0)` to `(0,3)`: `(0,0), (0,1), (0,2), (0,3)`.
- Diagonal `(0,0)` to `(4,4)`: the four diagonal steps.
- Shallow `(0,0)` to `(5,2)`: `(0,0), (1,0), (2,1), (3,1), (4,2), (5,2)`.
- Steep `(0,0)` to `(2,5)`: `(0,0), (0,1), (1,2), (1,3), (2,4), (2,5)`.
- A zero-length segment is the single start pixel.

Bresenham itself is an executable choice. The proposal says
“straight line” and does not name the raster algorithm.

## 6. Occupancy and gain

Executable choice. The proposal does not describe a dense frame
or a gain. `events_to_occupancy_frames` builds three arrays of shape
`(T, 1, 224, 224)`, indexed by sample, plane, row, and column. Repeated
raw events at the same time and pixel become one occupied cell.
`apply_occupancy_gain` multiplies those binary frames afterward. The
source event array is not scaled. A gain of 4 therefore turns an
occupied cell into amplitude 4 and leaves an empty cell at 0. Empty
timesteps stay zero.

## 7. What a raw event count is

Proposal requirement for the comparison the proposal asked for:
accuracy and the number of events. The executed definition is an
executable choice.
`raw_encoder_event_total` is the sum of per-window `total` fields taken
from the sparse event array before occupancy. It is not the number of
occupied voxels, not the gain-scaled amplitude, not the Leaky spike
count, and not a hardware energy measurement. Stage-A means divide that
total by the number of windows in the held-out subject, then average
the 28 subject means with equal weight.

## 8. Delta baseline

Proposal requirement only as the simpler per-axis spike encoding named
in the motivation. The formula is an executable choice. It is a
separate encoder from the trajectory rule.

`encode_delta_window` emits nothing at `t = 0`. For `t >= 1` and each
axis, a raw event is emitted when the absolute adjacent difference in
g is greater than or equal to the threshold. A smaller step is silent.
The column is `g_to_pixel` of the current sample on that axis. The row
is the fixed pixel `DELTA_EVENT_ROW = 112`. Plane ids 0, 1, and 2 are
the X, Y, and Z streams, not the XY, YZ, and XZ planes. Downstream
occupancy, sample-index time, and gain use the same functions as the
trajectory path, after this different event list. The two encoders are
separate calls. Their event totals are stored on separate score
records.

## 9. Downstream SNN

Proposal requirement: one convolutional spiking branch per plane, no
shared convolution across planes, the branch outputs joined, and a
final layer that predicts the activity. The proposal also says the
encoder keeps no memory and that the leak does the remembering.

Proposed but not exercised: the same page says the leak can be learned.
Stage A did not exercise that possibility. The executed configuration
is `ThreeBranchConfig(n_classes=6, learn_beta=False, bias=False)` in
`src/crossaxial_snn/three_branch.py`. `learn_beta=False` keeps beta at
its default, `beta=0.9`. The model did not learn beta.

The remaining network settings are executable choices. Threshold is
1.0, reset is subtract, the kernel is 5, the stride is 4, the padding
is 2, and each branch has 8 output channels. Spatial pooling is a 4×4
spike sum. There are four temporal bins. The readout width is
`3 * 4 * 8 * 4 * 4 = 1536`, then a linear map to six logits. Class
index is `activity_id - 1`. The prediction is `argmax(logits) + 1`.
The module docstring already marks dense frames, snnTorch `Leaky`,
subtract reset, the stride-4 convolution, 4×4 pooling, four bins, and
fixed beta as provisional choices rather than proposal requirements.

Each forward starts the membrane at zero on the first timestep and
passes that membrane through the remaining timesteps of the same
window. `forward_train` does not detach the membrane between
timesteps, so the recurrence used for the bin sums stays available to
the window’s backward pass. The returned spike counts are detached.
`_release_hidden_state` runs after the optimizer step, or after a
scored window, and replaces the stored membrane. It does not run
inside the timestep loop.

Outer scoring calls `model.eval()` under `torch.no_grad()`, reads
`argmax` from `forward_train`, and adds `score_optimizer_steps` of 0.
The integer stored as `snn_spike_count` is the sum of the detached
Leaky spike counts across the three branches. It is a separate field
from the raw encoder total.

## 10. What this audit does not change

The proposal is one page and ends at the three event streams. It does
not name UCI HAR subjects, a gain list, a delta threshold, four
temporal bins, or a subject-30 procedure. Those choices live in the
frozen implementation and the Stage-A protocol. This note does not
rewrite either one to match the other.
