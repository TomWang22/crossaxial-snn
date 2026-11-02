# PAMAP2 experimental protocol v1

**Status:** migration published on `main`. This branch freezes the **revised**
participant split after the window audit. Full subject-held-out training is
**still not authorized** until you explicitly approve a V5 launch.

**Execution environment:** Cursor **local build on this Mac** only. No Build in
Cloud, cloud agents, hosted compute, remote training, or external deployment.
Do not assume a GPU.

**Coordination:** Sergey owns MHEALTH on a separate feature branch. Prefer not
to change shared `crossaxial_snn` modules without flagging first; PAMAP2-only
edits stay under `configs/pamap2/`, `docs/pamap2/`, `datasets/pamap2.py`, and
`outputs/pamap2/`.

## Locked scientific defaults

| Item | Value |
|------|--------|
| Sessions | Protocol only |
| Sensor | Chest IMU, ±16 g accelerometer (`acc16`), columns 21–23 |
| Raw units | **m/s²** per PAMAP2 `readme.pdf` |
| Conversion | `a_g = a_ms2 / 9.80665` before encoder |
| Labels | **All 12** protocol activities; exclude `activityID=0` |
| Windows | 10 s duration, 5 s hop; reject NaN / mixed-label / incomplete |
| Encoder | 224×224, **`G_MAX=2.5` fixed**; record clip fraction in **g** |
| Model | ONE shared `Conv2d` + independent LIF states; `n_classes=12` |
| Membrane | **Reset** at the start of each window forward |
| macro-F1 | Target **> 0.70** (aspiration, not a claimed result) |

## Frozen participant split (coverage-based; not score-based)

From the local window audit (`docs/pamap2/window_audit_and_split_proposal_v2.md`):

| Role | Subjects | Notes |
|------|----------|--------|
| **Final held-out (sealed)** | **102** | Untouched until final scoring; all 12 classes; 425 windows |
| **Development pool** | 101, 103, 104, 105, 106, 107, 108 | Subject-level leave-one-out CV |
| **Calibration** | Nested in each train fold | Disjoint from that fold’s val subject and from 102; prefer a train-fold member with class 24 when available (101 or 105) |
| **Incomplete Protocol** | 109 | ~85 s, rope-only (10 windows); optional secondary note — **not** the sole final eval subject |

No hyperparameter tuning on subject 102. Do not open 102 scores until the
protocol’s final-eval step.

Alternate (not active): held-out `{102, 105}` if more sealed rope mass is desired.

## Metrics

- Accuracy, **macro-F1** (primary), per-class recall / F1
- Internal LIF spike metrics — see [`spike_metrics.md`](spike_metrics.md)
- Encoder raw events and occupied cells as **separate** input metrics
- Logits are never counted as spikes
- Per-window rates are **reset-state**; do not present them as continuous-state

## Local training feasibility (CPU; measured)

One 10 s window (T≈1001), shared Conv, `forward_train` + backward on this Mac:

| Item | Value |
|------|------:|
| Encode + occupancy | ~0.4 s |
| Train step (fwd+bwd) | ~**50 s** |
| Occupancy float32 ×3 | ~**575 MiB** |
| Occupancy uint8 ×3 (preferred cache) | ~150 MiB |
| Full LIF spike stack (avoid) | ~2.8 GiB |
| Dev-pool windows (excl. 102) | **2208** (2633 − 425) |
| ≈1 epoch if occupancy cached | **~31 CPU-hours** (2208 × 50 s) |
| 5 epochs (cached) | **~155 CPU-hours** |
| Suggested batch | **1** |
| Device | **CPU only** |

**Before any substantial run:** written wall-clock plan (nights × hardware),
confirm occupancy cache path under `outputs/pamap2/experiments/` only, RAM
headroom ≥ 8 GB free, and that subject **102** remains sealed.

Optional **V4 smoke** (still not full training): ≤20 windows, ≤5 minutes,
overfit check only — requires a separate go-ahead.

## Execution ladder

| Step | Action | Gate |
|------|--------|------|
| V0–V3 | Extract, windows, shared-conv tests, one-window verify | **passed** on `main` |
| Split revision | Held-out **102**; 109 incomplete | **this branch** (await your OK to merge) |
| V4 | Optional tiny smoke train | not started; needs go-ahead |
| V5 | Full subject-separated training | **requires explicit approval** |

## Full training (not started)

When approved, record before launch:

- seed, config hash, git HEAD on `tom/pamap2-protocol` (or merged main)
- optimizer (default Adam lr=0.001 unless changed)
- checkpoint directory under `outputs/pamap2/experiments/`
- estimated wall-clock, RAM, and hardware (**local**)
- that held-out subject **102** remains unused until final eval

Do not invent scores. Do not retune `G_MAX`.
