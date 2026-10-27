# Design decisions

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

Partially addressed by the XY Conv+LIF **smoke test** below (diagnostic only).
Still open for the full system: 3-branch join, classifier, dataset / LOSOCV,
and whether leak is learnable (and how parameterized).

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

- YZ and XZ branches (3-branch network).
- Join / fusion of branch outputs + final activity prediction layer.
- Training loop, loss, optimizer; learnable-β decision and parameterization.
- Dataset loaders, windowing, and **LOSOCV** (or other eval protocol).
- Whether a learned / fixed downsample path is ever needed (not assumed).
- Baselines: simpler spike encodings vs cross-axial on accuracy and event count.

## Scaffold

Retained from the project scaffold (not from the research draft):

- **`src/` layout** with package `crossaxial_snn` under `src/crossaxial_snn/` for clear editable installs.
- Runtime deps: `numpy`, `scipy`, `matplotlib`; `pytest` as dev; optional `torch` / `snntorch` under the `snn` extra.
- Ignore `data/raw/`, `data/processed/`, `outputs/*/`, venvs, caches, weights; keep dirs via `.gitkeep`.
- **Colab:** install from an uploaded/Drive tree with `pip install -e ".[dev]"`
  at the repo root (documented in `README.md` and the demo notebook). GitHub
  clone is optional when a remote exists.
