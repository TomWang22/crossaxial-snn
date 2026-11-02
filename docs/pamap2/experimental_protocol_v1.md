# PAMAP2 experimental protocol v1

**Status:** local verification and smoke only. Full subject-held-out training is
**not authorized** until this protocol is explicitly approved.

**Execution environment:** Cursor **local build on this Mac** only. No Build in
Cloud, cloud agents, hosted compute, remote training, or external deployment.
Do not assume a GPU.

## Locked defaults

| Item | Value |
|------|--------|
| Sessions | Protocol only |
| Sensor | Chest IMU, ±16 g accelerometer (`acc16`), columns 21–23 |
| Raw units | **m/s²** per PAMAP2 `readme.pdf` |
| Conversion | `a_g = a_ms2 / 9.80665` before encoder |
| Labels | 12 protocol activities; exclude `activityID=0` |
| Windows | 10 s duration, 5 s hop; reject NaN / mixed-label / incomplete |
| Encoder | 224×224, **`G_MAX=2.5` fixed**; record clip fraction in **g** |
| Model | ONE shared `Conv2d` + independent LIF states; `n_classes=12` |
| Membrane | **Reset** at the start of each window forward |
| macro-F1 | Target **> 0.70** (aspiration, not a claimed result) |

Frozen split seed and roles (`configs/pamap2/v1.yaml`):

- Held-out (final eval): subject **109**
- Calibration (disjoint): **107**, **108**
- Development: **101–106**

No hyperparameter tuning on the held-out subject. Calibration subjects are
not scored as held-out in the same fold.

## Metrics

- Accuracy, macro-F1, per-class recall / F1
- Internal LIF spike metrics — see [`spike_metrics.md`](spike_metrics.md)
- Encoder raw events and occupied cells as **separate** input metrics
- Logits are never counted as spikes
- Per-window rates are **reset-state**; do not present them as continuous-state

## Local memory / compute (before any training)

Order-of-magnitude for one 10 s window at T≈1000, 224×224, C=8, stride-4:

| Item | Estimate |
|------|----------|
| Occupancy float32 × 3 planes | ~600 MiB if fully materialized |
| Occupancy uint8 × 3 (preferred on disk) | ~150 MiB before compression |
| Full LIF spike stack float32 | ~2.8 GiB — **avoid**; use streaming counts |
| Verification on Mac CPU | minutes for one window encode + GIF + streaming forward |

Full subject-held-out training must include a written local wall-clock and RAM
plan before launch. Prefer streaming / chunked paths; do not change scientific
input semantics (resolution, `G_MAX`, timestep = sample) only to save memory.

## Execution ladder

| Step | Action | Gate |
|------|--------|------|
| V0 | Extract Protocol data | **passed** (9 subjects) |
| V1 | Build windows after m/s²→g; log drops + clip rate | **passed** (101: 326 windows; clip ≪ prior mistaken raw-as-g) |
| V2 | Shared-conv + UCI legacy tests green | **passed** |
| V3 | One 10 s window → tensors, GIF, spike metrics (local) | **passed** (`subject101_act4_t2258.38`, post unit fix) |
| V4 | Optional tiny smoke train (minutes, local CPU) | after V3; not required |
| V5 | Full training | **requires explicit approval** |

## Full training (not started)

When approved, record before launch:

- seed, config hash, git HEAD
- optimizer (default Adam lr=0.001 unless changed)
- checkpoint directory under `outputs/pamap2/experiments/`
- estimated wall-clock, RAM, and hardware (**local**)
- that held-out subject 109 remains unused until final eval

Do not invent scores. Do not retune `G_MAX`.
