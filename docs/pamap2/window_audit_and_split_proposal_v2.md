# PAMAP2 window audit + revised split proposal (v2 draft)

**Status:** audit only. Does **not** change `configs/pamap2/v1.yaml`.
Full training remains **unauthorized** until you approve a revised protocol.

Source: local Protocol extract, 10 s windows / 5 s hop, chest ±16 g,
m/s²→g, NaN / mixed-label / incomplete / activity-0 policies unchanged.
Artifact JSON: `outputs/pamap2/verification/audit/window_audit.json` (local).

## Accepted windows (subject × activity)

Activity IDs: 1 lying, 2 sitting, 3 standing, 4 walking, 5 running,
6 cycling, 7 Nordic walking, 12 ascending stairs, 13 descending stairs,
16 vacuum cleaning, 17 ironing, 24 rope jumping.

| Subj | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 12 | 13 | 16 | 17 | 24 | Total |
|------|--:|--:|--:|--:|--:|--:|--:|---:|---:|---:|---:|---:|------:|
| 101 | 51 | 43 | 37 | 8 | 12 | 42 | 7 | 25 | 26 | 26 | 31 | 18 | 326 |
| 102 | 32 | 42 | 35 | 48 | 17 | 48 | 47 | 31 | 26 | 32 | 48 | 19 | 425 |
| 103 | 40 | 46 | 19 | 17 | 0 | 0 | 0 | 17 | 24 | 39 | 50 | 0 | 252 |
| 104 | 41 | 49 | 41 | 21 | 0 | 34 | 24 | 28 | 24 | 36 | 48 | 0 | 346 |
| 105 | 40 | 35 | 28 | 29 | 33 | 35 | 23 | 22 | 22 | 38 | 38 | 2 | 345 |
| 106 | 44 | 44 | 27 | 18 | 9 | 37 | 34 | 23 | 18 | 28 | 47 | 0 | 329 |
| 107 | 49 | 23 | 43 | 14 | 1 | 43 | 27 | 31 | 19 | 39 | 38 | 0 | 327 |
| 108 | 45 | 44 | 35 | 1 | 3 | 16 | 28 | 18 | 10 | 33 | 40 | 0 | 273 |
| 109 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 10 | 10 |
| **Σ** | 342 | 326 | 265 | 156 | 75 | 255 | 190 | 195 | 169 | 271 | 340 | 49 | **2633** |

## Why subject 109 has only 10 windows

Recording length ≈ **84.8 s** (not a full Protocol session). Contiguous segments:

| Activity | Duration | Samples | NaN frac |
|----------|----------|---------|----------|
| 0 (transient) | 15.7 s | 1573 | 0.032 |
| **24 rope jumping** | **63.9 s** | 6391 | **0.000** |
| 0 (transient) | 5.1 s | 513 | 0.000 |

Rejection tally for 109: kept **10**, mixed-label **3**, transient-0 **2**,
NaN **0**, incomplete **0**.

Theoretical 10 s / 5 s hops inside the pure rope segment ≈ 11; **10** survive
after edge / mixed-boundary hops. **The NaN policy is not discarding most of
109** — the participant simply lacks the other 11 Protocol activities in this
file. Missing-data policy is appropriate; the split choice was the problem.

## Boundary / hop check

- Every accepted window has exactly one activity ID (0 boundary violations on
  all 2633 kept windows).
- Hop starts advance by 5 s in wall time; mixed-label rejects remove hops that
  would straddle activity changes (including into activity 0).
- Incomplete-duration rejects: **0** across all subjects at ±0.05 s tolerance.

## Coverage of current split roles (`v1.yaml`)

| Roster | Windows | Classes present | Classes with zero windows |
|--------|--------:|-----------------|---------------------------|
| Dev 101–106 | 2023 | all 12 | none |
| Cal 107–108 | 600 | 11 | **24 rope jumping** |
| Held-out 109 | 10 | **only 24** | 1–17, 12–13, 16–17 (11 classes) |

Held-out 109 **cannot** evaluate the 12-class task. Calibration also lacks rope.

## Proposed frozen design (coverage-based; not score-based)

**Do not change labels, NaN policy, encoder, or window length.**

1. **Primary 12-class pool** = subjects with usable multi-class Protocol data:
   `{101,102,103,104,105,106,107,108}`. Treat **109 as rope-only / incomplete
   Protocol** (optional secondary note; not the sole final eval subject).
2. **Final held-out (recommended):** subject **102** — richest all-12-class
   inventory (425 windows), chosen from the coverage table above, **not** from
   model scores. Alternate if you want more held-out rope mass: **{102, 105}**
   (105 adds 2 rope windows while still covering all 12 classes).
3. **Development:** subject-level leave-one-out (or leave-one-out among
   remaining subjects after removing the frozen held-out). Report mean ± std
   macro-F1 across folds.
4. **Calibration:** nested inside each train fold only (one disjoint subject
   or a fixed inner pair from the train fold). Never tune on the frozen
   held-out. Prefer a cal subject that includes class 24 when the train fold
   has rope available (e.g. when 101 or 105 is in train).
5. **Metrics (unchanged intent):** accuracy, **macro-F1** (primary), per-class
   recall/F1, reset-state spike metrics. Target macro-F1 > 0.70 remains an
   aspiration, not a claim.
6. **Rare classes:** keep all 12; expect high variance on running (75) and rope
   (49). Do not drop classes.

## Local CPU / RAM / step budget (before any substantial training)

Measured on this Mac for one 10 s walking window (T=1001), shared Conv,
`forward_train` + backward (CPU):

| Item | Value |
|------|------:|
| Encode + occupancy | ~0.4 s |
| Train step (fwd+bwd) | ~**50 s** |
| Occupancy float32 ×3 | ~**575 MiB** |
| Full spike stack (avoid) | ~2.8 GiB |
| Dev windows (101–106) | 2023 |
| **≈1 epoch if occupancy cached** | **~28 CPU-hours** |
| **5 epochs (cached)** | **~140 CPU-hours** |
| Suggested torch threads | set explicitly; no GPU assumed |
| Suggested batch | **1** window (or tiny) with streaming / `forward_train` |
| Disk cache | uint8 occupancy under `outputs/pamap2/experiments/` only |

**Budget gate before V5:** written plan stating epoch count, whether occupancy
is cached, expected wall-clock (e.g. overnight × N nights), RAM headroom ≥ 8 GB
free, and that held-out subject(s) stay sealed. Optional V4 smoke: ≤20 windows,
≤5 minutes, overfitting check only.

## What this document does *not* do

- Does not edit `configs/pamap2/v1.yaml`.
- Does not relax NaN / mixed-label rules.
- Does not launch training.
