# Design decisions

Current status, 30 October 2026. This file is the historical design record. Later sentences that say real-data training is not implemented, that the one-split pilot has not been run, and that long windows stay at a short `T=8` example describe that earlier stage. They are not the current project status. Stage A later trained and scored official 128-sample windows for held-out subjects 2–29. Subject 1 remains protected validation. Subject 30 remains sealed. The executed protocol is `docs/uci_har_stage_a_subject_held_out_protocol.md`. The numerical record is `docs/uci_har_stage_a_completion.md`. The manuscript is `docs/uci_har_stage_a_paper_draft.md`.

Source: *Cross-axial Trajectory Encoding of Accelerometer Signals for Spiking Neural Networks* (Oct 5, 2026 draft, one page). That draft may be incomplete; decisions below record only what it states, plus open questions and retained scaffold choices.

## Encoder inputs

**Known (proposal):**

- Accelerometer samples in units of **g**.
- Processing uses **pairs of axes**: XY, YZ, XZ.
- Work proceeds over a **window** (first sample of a window is special-cased).

**Unknown:**

- Dataset, sampling rate, window length/stride, and whether gravity or other preprocessing is applied before mapping.

## Encoder outputs

- **Three event streams**, one per plane (XY, YZ, XZ).
- An **event** is emission from a pixel the pen touches under the rules below (DVS-like: one emission per touched pixel on a segment, excluding the start pixel after the first sample).
- Event fields beyond “pixel emits one event” (timestamp, polarity, stream id) are **not** specified.

## Coordinate mapping

- Image size: **224×224**.
- Fixed range: **−2.5 g** ↔ **+2.5 g** at image edges.
- Values outside \([-2.5, +2.5]\) **g** are **clipped** to the edge.
- **No other scaling.**

## Event-generation rules

| Case | Behavior (as stated) |
|------|----------------------|
| First sample of a window | Place pen; emit **one** event at that pixel. |
| Later samples | Straight-line move from previous pixel to new pixel; every pixel on the line **except the start** emits one event. |
| Fast movement | Long segments → many events. |
| Still sensor | No events (no new pixels on the segment). |

## Timing assumptions

- Encoding advances **per time step / sample**.
- Encoder has **no memory of past events**; only the previous pen position is needed for the next segment.
- Temporal history for the network is intended to come from **membrane leak** in the first layer (learnable), not from the encoder.

## Cross-axis projections

- Three independent streams: **XY**, **YZ**, **XZ**.
- Motivation stated in the draft: keep relationships between axes (movements defined by how axes change together); usual per-axis spike trains treat channels separately.
- Branches are separate because the three planes are **not aligned**.

## Entry into a convolutional SNN (intent)

As stated:

1. Each stream → its own **small convolutional SNN branch**.
2. Branch: **conv** + **leaky spiking neurons** (strong response to recent events).
3. Branch outputs **joined**.
4. **Final layer** predicts activity.

**Open (not specified):** frame/binning, sparse vs dense tensors, time-surface construction, sync across the three streams, and any hardware/event-camera format details.

## Implementation choices (encoder v0 — not in the proposal)

Recorded here so the code matches a single deterministic contract. Module:
`src/crossaxial_snn/encoder.py`.

### API

- **`encode_window(accel) -> events`**: `accel` is a NumPy float array of shape
  **`(T, 3)`** with columns **`[X, Y, Z]`** in units of **g**. Each call is an
  **independent window** (pen / first-sample rule resets; no cross-window state).
- Empty window (`T == 0`) returns an empty structured array (length 0).
- Invalid shapes raise `ValueError`.

### Coordinate mapping (pixel formula)

- Image size **224×224**; indices in `[0, 223]`.
- Fixed range **±2.5 g** at the edges; clip outside; **no other scaling**.
- Formula (implemented):

  ```text
  pixel = clip(round((g + 2.5) / 5.0 * (224 - 1)), 0, 223)
  ```

  Equivalent: `(g + G_MAX) / (2 * G_MAX) * (IMAGE_SIZE - 1)` with
  `G_MAX = 2.5`, then `round` + clip. Uses `np.rint` then integer cast.
  Consequently **0 g → pixel 112** (`round(111.5)`), not 111.

### Axis → image axes

For plane **AB**, axis **A → `u` (columns / `x`)**, axis **B → `v` (rows / `y`)**:

| Plane id | Name | `u` (x) | `v` (y) |
| -------- | ---- | ------- | ------- |
| 0 | XY | X | Y |
| 1 | YZ | Y | Z |
| 2 | XZ | X | Z |

Image origin is the usual array convention for indexing: `x` increases with
column index, `y` with row index. No vertical flip is applied.

### Line rasterization

- **Bresenham** (integer) including both endpoints.
- Emission rule: emit every pixel on the segment **except the start**.
- **Zero-length** move (same pixel): Bresenham yields one point; after skipping
  the start, **no events** (still sensor).
- **First sample** of a window: place pen; emit **one** event at that pixel
  **per plane** (three events total if `T >= 1`), regardless of later motion.

### Event representation

Single 1-D NumPy **structured array**, dtype `EVENT_DTYPE`:

| Field | NumPy type | Meaning |
| ----- | ---------- | ------- |
| `t` | `int32` | Sample index within the window (`0 … T-1`) |
| `x` | `int16` | Column `u` in `[0, 223]` |
| `y` | `int16` | Row `v` in `[0, 223]` |
| `plane` | `int8` | `0`=XY, `1`=YZ, `2`=XZ |
| `p` | `int8` | Polarity; **constant ON = 1** (reserved; not used for encoding logic) |

- Shape: **`(N,)`** with `N` = number of emitted events (variable).
- Ordering: increasing `t`, then plane id `0→1→2`, then along the Bresenham
  path order for that segment.
- **Revisiting** the same pixel at a later `t` produces a **new** event each time.
- Helper `events_for_plane(events, plane)` returns a copy filtered by plane.

### Dependencies / scope

- Encoder uses **NumPy only** (no PyTorch / snnTorch).
- Training, dataset pipeline, and the convolutional SNN are **out of scope**
  for this module.

## Encoder audit notes (v0 verification)

Verified by unit tests / docstring comments (no algorithm rewrite):

| Behavior | Status |
| -------- | ------ |
| Sample-index timing `t` ∈ `[0, T-1]` | Confirmed; not wall-clock. |
| First sample | One event per plane at `t=0`. |
| Event ordering | Increasing `t`, then plane `0→1→2`, then Bresenham path. |
| Clipping | Values outside ±`G_MAX` map to edge pixels. |
| Revisited coordinates | New event each visit (distinct `t`). |
| Still / zero-length | No events after first sample. |

**Input validation added:** `encode_window` rejects **NaN** and **Inf** in
`accel` with clear `ValueError` messages (`"accel contains NaN…"` /
`"accel contains Inf…"`). Finite check runs after shape validation.

**No encoder bugs found** that required changing Bresenham / emission rules.

## Event → tensor adapter (occupancy frames; no SNN)

Module: `src/crossaxial_snn/events_to_frames.py`.

**Goal:** dense binary occupancy on the **original shared sample-time grid**
`T`, while leaving sparse `encode_window` output unchanged.

### Chosen tensor layout

- **Three separate tensors** (XY, YZ, XZ) — preferred for three future conv
  branches that are not spatially aligned.
- Per-plane shape:
  - Single window: `(T, 1, H, W)`
  - Batch: `(B, T, 1, H, W)` via `events_batch_to_occupancy_frames`
- Singleton channel dim `1` (no polarity). Default `H = W = IMAGE_SIZE` (224).
- **Not chosen:** stacked `(B, 3, T, H, W)` — rejected as the default because
  branches should stay independent until an explicit join; callers can stack
  later if needed.

### Coordinate indexing

Matches the encoder: event `x` → **column**, event `y` → **row**:

```text
frame[b, t, 0, y, x] = 1
```

### Semantics

- Binary occupancy (logical OR): multiple events at the same `(t, y, x)` → `1`.
- Timesteps with **no events** → **all-zero** frames (still true for still
  windows after `t=0`).
- Batch dim: list of per-window event arrays → `B` along axis 0; all windows
  share the same `T` (no resampling / padding inside the adapter).

### Memory

- Default dtype **`uint8`** (also allows `bool`).
- Peak dense memory ≈ **`B * 3 * T * H * W`** bytes (`uint8`) / bits-as-bytes
  for `bool` on NumPy (1 byte per element). Helper: `peak_memory_bytes(...)`.
- Example: `B=8`, `T=128`, `H=W=224`, three `uint8` occupancy streams →
  `8*3*128*224*224` = **154 140 672 bytes** ≈ **154.1 MB** (decimal) /
  **147.0 MiB** (binary).
  (`uint8`). Prefer short windows / smaller spatial size for demos; keep
  sparse events for storage.

### Rejected alternatives (documented, not implemented)

| Alternative | Why rejected now |
| ----------- | ---------------- |
| Polarity channels | Encoder `p` is constant ON; adds unused channel dim. |
| Time surfaces | Extra temporal decay params; proposal leaves leak to SNN. |
| Temporal interpolation | Events already on sample grid `T`; no sub-sample time. |
| Arbitrary downsampling | Would change geometry vs encoder pixels; defer until needed. |
| Mutating sparse events | Sparse contract stays `EVENT_DTYPE` from `encode_window`. |

### Shape / memory demo

`notebooks/encoder_demo.ipynb` includes a short synthetic batch cell printing
`(B, T, 1, H, W)` shapes and `peak_memory_bytes` estimates.

## Open implementation questions (remaining for SNN / eval)

Resolved for the encoder + minimal adapter: repeated coordinates, line
algorithm / zero-length moves, axis→pixel assignment, timestamps, polarity,
and **binary occupancy frames on grid `T`** as the first tensorization choice.

The XY Conv+LIF **smoke test** below is still a single-plane diagnostic.
A separate **synthetic three-branch forward pass** (later in this file)
joins XY, YZ, and XZ and exposes a K-class linear head. That forward module
does not train by itself, does not choose a dataset, and does not treat
fixed β as learned temporal dynamics.

Two **synthetic training loops** exist after that prototype. They run
cross-entropy and Adam on hand-designed labels: a 16×16 frame task, and a
short 224 encoder path. Those loops are software checks.

A **UCI HAR dataset-240 loader** now reads the donors' released 128-sample
total-acceleration windows in g, with activity labels and subject ids.
Donor `train/` and `test/` are stored as source partitions. They are not
our evaluation folds. **Real-data training is not implemented.** The
one-split pilot in `docs/uci_har_pilot.md` is specified and has not been
run: no optimizer step, no spike calibration, no delta-event baseline, and
no LOSOCV. Still open: whether a measured `T=128` backward pass fits in
memory, whether cross-entropy remains the research loss, and which
spatial-pool / β parameterization to keep.

## XY Conv2d + LIF smoke branch (diagnostic)

Module: `src/crossaxial_snn/conv_lif_branch.py`. Demo:
`notebooks/conv_lif_smoke_demo.ipynb`. Encoder and `events_to_frames` are
**unchanged** (224 mapping preserved).

### (1) PDF / proposal explicit

From the Oct 5 draft (also summarized in `methodology.md`):

- Remembering recent events is left to the **leak** of neurons in the
  **first layer** (encoder has no memory of past events).
- Architecture intent: **convolutional** layer + **leaky spiking neurons**.
- Each of the three event streams feeds its **own** small convolutional SNN
  branch; branches are separate because planes are not aligned.
- Branch outputs are **joined**; a **final layer** predicts activity.
- Leak **can be learned** (stated as optional capability, not a fixed recipe).

The smoke module implements **only** the XY stream’s first-layer
conv + LIF idea for diagnostics.

### (2) Provisional smoke-test choices (NOT from the proposal)

| Choice | Value | Note |
| ------ | ----- | ---- |
| Out channels `C` | **8** | Provisional |
| Kernel / stride / padding | **5 / 1 / 2** | Same spatial size in/out |
| `beta` | **0.9** | **Fixed** (`learn_beta=False`) |
| `threshold` | **1.0** | snnTorch default scale |
| Reset | `"subtract"` | snnTorch `Leaky` default |
| Conv2d `bias` | **`True` (default)** | Explicit `bias=False` for isolated leak / known-`I` diagnostics only |
| Demo spatial size | **H=W=32** | CPU-friendly notebook default |
| E2E spatial size | **H=W=224** | From encoder `IMAGE_SIZE`; short **T** only — **no silent resize** |
| Input layout | `(B, T, 1, H, W)` | Matches occupancy adapter |
| Output | spikes & mem `(B, T, C, H', W')` | Time loop inside `forward` |
| Membrane policy | Persist across `T` in one call; **zero-init each `forward`** | No cross-window state |

**Fixed vs learnable leak:** smoke uses **fixed β**. The proposal allows
learned leak; this prototype does **not** choose a final learnable
parameterization (shared scalar vs per-channel vs per-neuron, etc.).

**snnTorch LIF convention** (documented, not a generic LIF rewrite):
`snntorch.Leaky` with subtract reset

\[
U[t+1] = \beta U[t] + I_{\mathrm{in}}[t+1] - R\,U_{\mathrm{thr}}
\]

Citation: [snn.Leaky docs (stable)](https://snntorch.readthedocs.io/en/stable/snn.neurons_leaky.html).
Default `reset_delay=True` (snnTorch 1.x): spike from post-update membrane;
reset applied on the **next** state update.

**Conv2d bias vs blank frames (deviation / diagnostic note):**
PyTorch `Conv2d` defaults to `bias=True`. On all-zero occupancy frames a
nonzero bias still injects constant `I_in`, so membrane is **not** pure
`U ← βU` leak. The research/module default stays `bias=True`
(`ConvLIFSmokeConfig.bias=True`). Isolated decay demos and controlled-current
tests set **`bias=False` explicitly** (config flag or notebook cell) — never
a silent default change.

**Controlled-firing / subthreshold diagnostics (not in the PDF):**

- Known positive conv current (deliberate 1×1 weights, `bias=False`) →
  membrane integrates, crosses threshold, spikes; subtract reset matches a
  standalone `snn.Leaky` reference.
- Subthreshold constant current (`I/(1-β) < thr`) → **no spikes**; `U`
  stays below threshold while still integrating.
- Notebook labels these as **deliberate test weights**, distinct from
  **random untrained** smoke forwards.

**224×224 path:** estimate activation memory with
`estimate_branch_memory_bytes` before long windows; e.g. `B=1`, `T=128`,
`H=W=224`, `C=8`, float32 full traces ≈ **418 MiB** activations alone
(input + spike + mem traces; excludes autograd / workspace). CPU E2E keeps
encoder **H=W=224** and stays feasible via **short T** (e.g. `T=8` ≈ tens of
MiB) — **do not silently downsample**. Notebook interactive demos still use
32×32 for plotting comfort; the pytest E2E allocates full 224 with short T.

### (3) Assumptions / deviations from the Oct 5 PDF (diagnostics pass)

| Topic | PDF / proposal | This diagnostic code |
| ----- | -------------- | -------------------- |
| Branches | Three (XY, YZ, XZ) then join + final layer | **XY only** |
| Leak | Can be learned | **Fixed β**; learnable form deferred |
| Frame / tensor path | Not specified | Binary occupancy on sample grid `T`, then dense Conv2d |
| Spatial size | 224×224 encoding | Encoder/adapter stay 224; smoke plots may use 32; E2E keeps 224 + short T |
| Neuron model | “leaky spiking neurons” | Specifically `snntorch.Leaky`, subtract reset |
| Conv bias | Not mentioned | Default on; `bias=False` only for explicit diagnostics |
| Training / dataset | Implied later | **Out of scope** here |

### (4) Research features still to implement

- Training loop, loss, optimizer, and a decision on whether β is learned
  in the model that is actually trained. The synthetic prototype can enable
  `learn_beta` and check gradients; that is not a trained timescale.
- Dataset loaders, windowing, and **LOSOCV** (or other eval protocol).
- Which spatial pool to keep (`4×4` default vs `7×7` vs `28×28`) after
  experiments. The prototype does not delete the finer grids.
- Baselines: simpler spike encodings vs cross-axial on accuracy and event count.

The YZ/XZ branches, concatenation, and a provisional linear head now exist
as the synthetic prototype in the next section. They are not a trained
activity-recognition model.

## Three-branch synthetic prototype

Module: `src/crossaxial_snn/three_branch.py`. Notebook:
`notebooks/three_branch_synthetic_demo.ipynb`. Encoder
(`encoder.py`) and the occupancy contract (`events_to_frames.py`) are
unchanged. This section separates what the Oct 5 draft requires from the
choices this prototype makes so a forward pass can be tested.

### Proposal requirements (Oct 5 draft)

- Three event streams, XY, YZ, and XZ, because the planes are not aligned.
- Each stream enters its own small convolutional branch followed by leaky
  spiking neurons.
- The encoder stores no event history. Memory is the first-layer leak.
- The leak can be learned. The draft does not fix the parameterization.
- Branch outputs are joined. A final layer predicts the activity.
- Image geometry stays 224×224 with the ±2.5 g mapping. That mapping is the
  encoder’s job and is not altered here.

### Provisional choices (this code, not the draft)

| Choice | Value in the default config | Role |
| ------ | ---------------------------- | ---- |
| Neuron | `snn.Leaky`, subtract reset, `reset_delay=True` | Library default already checked by the XY smoke tests |
| Conv | kernel 5, stride 4, padding 2, `C=8`, bias off | Cost-reduced map. 224 → 56. Bias off keeps a silent plane at zero |
| Spatial pool | sum spikes on a **4×4** grid | Compact head for the wiring tests. Not a permanent rejection of finer grids |
| Temporal readout | **4** ordered spike-count bins | Bin `i` is `[⌊iT/4⌋, ⌊(i+1)T/4⌋)` |
| Join | concatenate the three bin tensors | Plane identity stays in the vector |
| Head | `Linear(F, K)` | `K` is `n_classes` on the config, not a dataset |
| β | **0.9 fixed** (`learn_beta=False`) | Wiring default. Set `learn_beta=True` for the separate gradient test |

Default shapes for one window of 224×224 frames, batch `B`, length `T`:

| Tensor | Shape |
| ------ | ----- |
| Each plane’s occupancy | `(B, T, 1, 224, 224)` |
| Spikes and membrane, stacked | `(B, 3, T, 8, 56, 56)` |
| Binned branch features | `(B, 3, 4, 8, 4, 4)` |
| Concatenated features | `(B, 1536)` |
| Logits | `(B, K)` |

`F = 3 × 4 × C × Ph × Pw`. With `C=8`:

| Pool | Cell on the 56×56 map | Features `F` | Linear parameters at `K=10` |
| ---- | ---------------------- | ------------ | ---------------------------- |
| 4×4 | 14×14 | 1536 | 15370 |
| 7×7 | 8×8 | 4704 | 47050 |
| 28×28 | 2×2 | 75264 | 752650 |

28×28 remains a valid `spatial_pool`. It keeps location at about 0.18 g
(8 encoder pixels) and makes the linear layer about 49× wider than 4×4.
The conv cost does not change with this pool: stride-4 still costs
627,200 MACs per branch per step, against 10,035,200 for stride-1 at 224.
Stored spike and membrane traces for three branches at `T=128`, `C=8`,
float32, are 73.5 MiB at 56×56 and 1.148 GiB at 224×224.

### What the synthetic tests show, and what they do not

`tests/test_three_branch.py` checks branch separation, shapes, membrane
reset between windows, early-versus-late bin vectors, silent YZ/XZ planes
under bias-free zero state, conv gradients, and β gradients when
`learn_beta=True`. Fixed β is not a parameter in the default config.

A passing fixed-β test shows that order can change spike counts through the
LIF recurrence. It does not show that β, or the conv kernels, have been
learned from activity labels.

## Forward-pass contract used by later experiments

`CrossAxialThreeBranch.forward(xy, yz, xz)` takes three tensors of shape
`(B, T, 1, H, W)` and returns `ThreeBranchOutput`:

| Field | Shape | Meaning |
| ----- | ----- | ------- |
| `logits` | `(B, K)` | Linear head on the joined vector |
| `features` | `(B, F)` | Flattened `branch_bins`, `F = 3 × n_bins × C × Ph × Pw` |
| `branch_bins` | `(B, 3, n_bins, C, Ph, Pw)` | Spike-count sums, plane order XY, YZ, XZ |
| `spikes` | `(B, 3, T, C, H', W')` | LIF spikes |
| `mem` | `(B, 3, T, C, H', W')` | Membrane after each update |

`H'` is `(H + 2 padding − kernel) // stride + 1`. Defaults on a 224 frame:
`H' = 56`, `C = 8`, four bins, pool `4×4`, `F = 1536`.

Inside one call, each branch sets `U[-1] = 0` and then carries that tensor
through `t = 0 … T−1` without detaching it. A later call does not read the
previous call's membrane. The conv at time `t` reads only frame `t`.

## Synthetic learning loop (not a research finding)

Module: `src/crossaxial_snn/synthetic_learning.py`. Notebook:
`notebooks/synthetic_learning_demo.ipynb`. The three-branch module, the
encoder, and `events_to_frames` are unchanged.

Two synthetic classes on a **16×16 computational grid**. That size is not
the encoder's 224×224 specification, and these tensors are not
`encode_window` outputs.

- Class 0: a 2×2 block is on at sample indices 0 and 1.
- Class 1: the same block is on at the last two indices.
- The same frames are copied onto XY, YZ, and XZ.
- Samples inside a class are copies. A seeded shuffle only changes order.
- Conv weights start at 0.6 so an ON block drives the LIF. That fill is a
  test initialization, not a learned kernel.
- Loss: `cross_entropy` on logits. Optimizer: Adam, default step size 0.01.
- `learn_beta=False` in the loss-decrease run. A separate test turns it on
  and checks that the β parameter moves. Fixed-β training does not learn a
  timescale.
- Backprop crosses the T steps of one window because `U` stays in the graph.
  It stops at the next window because the next `forward` starts from zeros.

With seed 0, Adam step size 0.01, 16 windows, and 25 steps, cross-entropy
fell from 0.632 to about \(5\times 10^{-5}\). An eval argmax matched all 16
synthetic labels. Five parameter tensors moved (three conv weights, the
linear weight, and the linear bias). Gradients stayed finite. A second eval
pass did not change parameters.

On that same run the mean spike mass by temporal bin was
\([48, 40, 0, 0]\) for class 0 and \([0, 0, 0, 48]\) for class 1. Class 0 is
stimulated only in the first bin. The extra mass in the second bin is the
membrane staying above threshold on later silent frames until leak and
subtractive reset bring it down. Class 1 is stimulated at the end of the
window, so that tail has no later bin. The head fits this difference on
repeated copies. It is still a toy pattern, not an activity-recognition result.

## Encoder pipeline on synthetic accelerometer readings (not a research finding)

Module: `src/crossaxial_snn/encoder_pipeline.py`. Notebook:
`notebooks/encoder_pipeline_demo.ipynb`. The encoder, the occupancy adapter,
the three-branch module, and the 16×16 learning loop are unchanged.

### What the run is

Two hand-designed windows of 8 samples, in units of g, go through
`encode_window` at 224×224, then the existing occupancy frames, then the
existing three-branch network, then cross-entropy and two Adam steps
(step size 0.01, seed 0, fixed β, bias off, default stride-4 geometry).

- Early, label 0: X follows four samples from −0.5 g to 0.5 g, then holds
  0.5 g. Y and Z stay 0.
- Late, label 1: X holds −0.5 g through sample 4, then takes the remaining
  three ramp values on samples 5–7. Y and Z stay 0.

Both windows emit 93 events. Counts by sample index are
`[3, 30, 30, 30, 0, 0, 0, 0]` and `[3, 0, 0, 0, 0, 30, 30, 30]`. XY and XZ
each hold 46 events. YZ holds the single pen-drop event at t = 0, because Y
and Z never move after the pen is placed. With Y = Z = 0, XY and XZ draw the
same horizontal stroke on row 112. A histogram of event time separates the
two windows before any spike is computed. Equal totals mean a single event
count does not.

The evaluation set is four unseen synthetic variations of those same
patterns: the ramp scaled to ±0.35 g, and the original ramp with Y set to
0.25 g, each on both schedules. That pass is diagnostic. It is not evidence
of generalization to real activities or subjects.

### Memory figure

`partial_forward_tensor_bytes(2, 8)` returns 19,267,584 bytes (18.375 MiB).
That sum is float32 occupancy for three planes (9,633,792 bytes) plus spike
and membrane traces on the 56×56 stride-4 map (another 9,633,792 bytes). It
is a partial forward-tensor estimate. It is not measured peak training
memory. Autograd saved tensors and temporary allocations add overhead that
this number does not include. The same formula at T = 128 and B = 2 is about
294 MiB of those tensors alone, which is why this run stays at T = 8.

### What this seed-0 run actually did

Cross-entropy went from 0.693168 to 0.693154. Gradients were finite. Four
parameter tensors changed: the three convolution weights and the linear
bias. The linear weight did not change.

Spike counts on the forward that produced the second loss were 0 on every
plane and every sample, so the membrane did not cross the threshold of 1.
Mean absolute membrane was not zero. On the early window it rises while X is
moving and then leaks; on the late window the rise is in the second half.
YZ stays in the graph because of the pen event. On the first backward at
seed 0, the absolute-sum of the YZ convolution gradient was about
\(9\times 10^{-5}\), against about 0.11 on XY and 0.29 on XZ.

The joined feature vector was identically zero, so both windows produced the
same logits and the linear-weight gradient was zero. The small loss change
is the bias step on that shared logit, not a separation of the two strokes.
Eval argmax on the four variations was `[0, 0, 0, 0]` against labels
`[0, 1, 0, 1]`. That pass did not change parameters. None of the four
variation tensors matched a training window.

### Assumptions and limits

- Default conv initialization, not a hand-filled current. Two steps check
  that the backward pass reaches the existing modules. They are not an
  accuracy run.
- A raw event-time histogram already distinguishes early from late. This
  run does not show that the encoder or the LIF is required, and it does
  not show that the encoder improves recognition.
- No dataset, no LOSOCV, and no encoding baseline.
- The zero-spike behavior of this initialization is measured in the next section.

## Spiking-activity diagnostic (not a threshold choice)

Module: `src/crossaxial_snn/spike_activity.py`. Notebook:
`notebooks/spike_activity_demo.ipynb`. The encoder, the occupancy adapter,
and `CrossAxialThreeBranch` are unchanged. Convolution bias stays off.
Both conditions use seed 0, threshold 1, β = 0.9, and stride 4.

### Why the default network is silent

`Conv2d` uses PyTorch's default `kaiming_uniform` with `a = √5`. For a
5×5 kernel and one input channel, `fan_in = 25` and the bound is 0.2.
On these windows a receptive field contains at most five ON pixels. The X
stroke moves about 15 pixels between samples and the kernel is 5 pixels
wide, so a unit is driven hard for one sample and, at a segment boundary,
can pick up a leak from the sample before. Five weights at the bound can
sum to 1.0. The spike test is strict `U > 1`, so that bound does not fire
from rest. Random signs make the realized current smaller. Where a unit
does add the leaked membrane to a new current, the peak is still 0.300 on
XY, below threshold.

Measured on the early and late windows, scale 1. Feature norms are 0.
Spike counts are 0. Nonzero occupancy entries match the event counts.

| Window | Plane | Nonzero inputs | Current min | Current max | Membrane max | Spikes |
| ------ | ----- | -------------- | ----------- | ----------- | ------------ | ------ |
| Early | XY | 46 | −0.506 | 0.358 | 0.300 | 0 |
| Early | YZ | 1 | −0.161 | 0.200 | 0.200 | 0 |
| Early | XZ | 46 | −0.410 | 0.390 | 0.388 | 0 |
| Late | XY | 46 | −0.506 | 0.358 | 0.244 | 0 |
| Late | YZ | 1 | −0.161 | 0.200 | 0.200 | 0 |
| Late | XZ | 46 | −0.410 | 0.390 | 0.388 | 0 |

YZ is one pen pixel, so its current is a single weight. The positive currents on XY and XZ stay below 1, and the membrane peak
stays below 1. Silent samples after the stroke only leak whatever membrane
is left.

The absolute sum of the three convolution gradients on this silent forward
was 0.396. The classifier weight gradient was 0, and one Adam step did not
change that weight. The loss can still move the bias. That is the
encoder-pipeline result: a connected backward pass through an all-zero
feature vector.

### Surrogate gradient

snnTorch's atan surrogate has a nonzero derivative for every finite
`U − θ`, including the forward region `U ≤ θ` where the spike is 0. A
finite convolution gradient with zero spikes shows that the graph is
connected. It does not show a spike code. The linear layer reads spike
counts. Those counts were identical zeros for both classes, so the
classifier weight had no class difference to use.

### Diagnostic input scale

Condition B multiplies the occupancy frames by 4 before the existing
convolution. The encoder tensors stay binary. Scale 4 is a probe: the
largest positive default current is 0.390, and `4 × 0.390 = 1.56` can
cross the threshold. It is not a selected research threshold. Scale 3 is
the smallest integer that produced any spikes in a sweep (4 spikes, XZ
only). Scale 4 is used so the probe is not balanced on the threshold.

| Window | Plane | Current max | Membrane max | Spikes |
| ------ | ----- | ----------- | ------------ | ------ |
| Early | XY | 1.432 | 1.202 | 1 |
| Early | YZ | 0.800 | 0.800 | 0 |
| Early | XZ | 1.561 | 1.553 | 23 |
| Late | XY | 1.432 | 0.977 | 0 |
| Late | YZ | 0.800 | 0.800 | 0 |
| Late | XZ | 1.561 | 1.553 | 22 |

Feature norms were 10.488 (early) and 10.100 (late). Temporal-bin totals
were `(9, 15, 0, 0)` and `(0, 0, 7, 15)`. YZ stays silent: one pixel times
a weight below 0.2, times 4, is still below 1. Late XY has a map-wide
current max above 1 and still emits no spike, because that peak does not
land on a unit whose membrane crosses 1. One branch spiking is the
assertion. Every plane spiking is not.

Gradients were finite. The classifier weight gradient had absolute sum
23.821, and one Adam step changed that weight tensor. An all-zero window
after a driven window had membrane and spikes identically zero, and a
second blank window matched it.

### Three moving axes

A separate window moves X from −0.4 g to 0.4 g, Y from 0.35 g to −0.25 g,
and Z from −0.3 g to 0.45 g. Event counts are 36 (XY), 35 (YZ), and 36
(XZ), with events at every sample index on every plane. Those frames are
the tensors the matching branches receive. At scale 1 this window also
emits no spikes: `(0, 0, 0)` on XY, YZ, XZ. At scale 4 the counts are
`(11, 19, 26)`. That last triple is an observation about this stimulus
under the probe. The tests do not treat it as a requirement that every
plane spike.

### Limits

- The scale is a current multiplier in the harness. It does not retune θ,
  and it is not evidence that a larger gain would help on a dataset.
- Early versus late is still separable by the event-time histogram.
- No LOSOCV, and no accuracy claim. The UCI HAR loader below does not
  change this silence result, and it does not select scale 4.

## UCI HAR loader and first-pilot readiness

Module: `src/crossaxial_snn/uci_har.py`. Pilot rules:
`src/crossaxial_snn/uci_har_pilot.py` and `docs/uci_har_pilot.md`.

Approved candidate: UCI HAR dataset 240, the released 128-sample inertial
windows. The names file documents `total_acc_x/y/z` in g. The loader reads
those files, `y_*.txt`, `subject_*.txt`, and `activity_labels.txt`. It does
not read `body_acc` or the normalized 561-feature vectors. WISDM v1.1
remains the fallback and has no loader.

The pilot holds out subject 30 and uses subject 1 for validation. Windows
are grouped by subject id, so a person who appears in both donor directories
stays in one role. The first real-data measurement is event counts from the
frozen encoder, then spike counts from the frozen network. Default
initialization is the silent condition in the tables above. Scale 4 remains
a diagnostic condition. Calibration, if it happens later, uses training
subjects only.

The loader was run on the official zip extracted outside this repository:
10,299 finite windows, subjects 1–30, labels 1–6, total acceleration from
−1.640 g to 2.198 g. The archive is not in Git.

A feasibility probe then encoded six windows from subjects 2–7 only.
Subjects 1 and 30 stayed sealed. At input scale 1 the seeded network emitted
0–5 spikes per window, on a single plane. Scale 4 was a diagnostic on those
same windows and was not selected. One backward on subject 2’s walking
window, batch size 1 and `T=128`, took 3.39 s forward and 5.49 s backward.
Process peak RSS was 423,301,120 bytes. Counted forward tensors remain
154,140,672 bytes. Parameters were not updated. The numbers are in
`docs/uci_har_pilot.md`.

A separate training forward now pools inside the timestep loop and does
not return the full spike and membrane stacks. On the same subject-2
window it matched the diagnostic bins, logits, and gradients exactly.
Fresh-process timing and RSS are in `docs/training_forward_design.md`.
That path is available for a later pilot. It is not a trained model.

## Scaffold

Retained from the project scaffold (not from the research draft):

- **`src/` layout** with package `crossaxial_snn` under `src/crossaxial_snn/` for clear editable installs.
- Runtime deps: `numpy`, `scipy`, `matplotlib`; `pytest` as dev; optional `torch` / `snntorch` under the `snn` extra.
- Ignore `data/raw/`, `data/processed/`, `outputs/*/`, venvs, caches, weights; keep dirs via `.gitkeep`.
- **Colab:** install from an uploaded/Drive tree with `pip install -e ".[dev]"`
  at the repo root (documented in `README.md` and the demo notebook). GitHub
  clone is optional when a remote exists.
