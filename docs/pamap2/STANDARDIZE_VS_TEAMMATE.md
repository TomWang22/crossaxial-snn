# Why teammate images look different — and what we standardize

**Do not copy** `Downloads/signal_processing_utils.py` / `pamap_extraction.py`. Read the *idea*, implement on PAMAP2 with our seals.

## Teammate idea (MHEALTH / their PAMAP extractor)

```text
acc → bandpass (dynamic) + lowpass (gravity)
    → radial-log scale |bandpass| with α=10, a_max=5
    → directions × scaled_r + lowpass
    → rasterize to 224 inertial images
```

Window labels: **dominant / majority** activity (transition label fraction gated; not pure 100% single-ID windows).

Their PAMAP snippet also reads **hand** ±16 g (cols 4–6).

## Ours (sealed RAW standing-loco arm) — why sparse / not the green slug

| Axis | Teammate-style | Our sealed RAW arm |
|------|----------------|--------------------|
| Preprocess | filter + **radial-log + gravity** | **`raw_xyz`** (no filter/log) |
| Raster | same family (Bresenham / occupancy) | Bresenham occupancy 224² |
| Windows | **majority / dominant** keep | **pure single-label** only (`windowing.py`) |
| IMU | hand (their PAMAP helper) | **chest** ±16 g (protocol default) |
| Filters | `butter` + `filtfilt` (ba) | local **sosfiltfilt** stand-in (same formula, not bitwise) |

So the visual gap is mostly **preprocess + IMU + window purity**, not a broken clock.

## What we already have in-repo

`src/crossaxial_snn/preprocess_radiallog.py` already encodes the same radial-log body:

- `radial_log_scale_bandpass` / `recombine_radiallog_with_gravity` (`α=10`, `a_max=5`)
- `PreprocessMode.RADIALLOG_WITH_GRAVITY`

## Named arm (this directory’s runner)

`scripts/run_pamap2_snn_tuning_standing_loco_radiallog_from_e1.py`

- **Must** feed `radiallog_with_gravity` into the encoder (not RAW).
- Keeps frozen **pure-label** schedule / eligibility for now (seal-safe).
- Does **not** overwrite RAW `snn_tuning_standing_loco_from_e1*`.

## Standardization hint (next decision — not silent)

Teammate: dominant windows. Us: pure windows.  
To align datasets for apples-to-apples reporting you eventually choose one labeling policy (and one IMU location) and rebuild a **new** named schedule — do not mutate sealed manifests quietly.

Prior CUDA A/B (same pure schedule): RL alone was slightly worse than RAW on 105 (~−0.025 F1). Standing-aware **weighted** + RL is a separate experiment.
