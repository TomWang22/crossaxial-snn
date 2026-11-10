# Full read of `Downloads/signal_processing_utils.py` → what we must change

Reference only — **do not copy** into the repo. Our stand-in lives in
`src/crossaxial_snn/preprocess_radiallog.py`.

## What that file actually contains

| Function | Role | Ours today |
|----------|------|------------|
| `get_data_content` | PAMAP2 **hand** ±16g cols 4–6, drop NaN rows | **Chest** 21–23; keep NaNs and split segments |
| `butter_bandpass/lowpass/highpass` | `butter` **ba** + `filtfilt` | **sos** + `sosfiltfilt` (same idea, not bitwise) |
| `filter_full_signal` | BP dynamic + LP gravity | Same split in `filter_recording` |
| `magnitude_log_scaling` | direction × log1p(α·\|a\|)/log1p(α·a_max) | Same core as `radial_log_scale_bandpass` |
| `log_process_mid_band` | LP + **radial mid** + HP, mid mapped via `(x+1)/2` then sum | **Not** our training path — different recipe |
| *(caller, not in this file)* `windowaccel_to_images_radiallog_with_gravity` | `radial(BP)+LP` → unscaled images | **`recombine_radiallog_with_gravity`** — this is the KEY match |

Also from their extractor (companion, not this utils file): **majority/dominant** windows; edge trim then window.

## Why RAW GIFs / rates looked “wrong” vs the reference diagram

1. **Preprocess:** sealed standing-loco arm fed **`raw_xyz`** into Bresenham → sparse dots. Diagram assumes **radial-log** compressed trajectories (green slug / dense loops).
2. **Diagram ≠ our model:** reference shows positional-encoded RGB inertial images → **frozen visual backbone** → logistic regression. Ours is binary occupancy → **trainable shared Conv2d + LIF + linear**. Do not claim diagram architecture.
3. **Spike-rate meter:** up/down on walking is **gait-locked** (~1–2 Hz), not broken — but rates measured on **RAW** inputs through a RAW-trained net are the wrong story for the radial-log line.
4. **IMU / windows:** hand+majority vs chest+pure further shifts trajectory shape even after radial-log.

## Mandatory modifications for this publish line

1. Encoder input for media + new training arm = **`radiallog_with_gravity`** (not RAW).
2. Rebuild **all-subject** GIFs + input/LIF rate tables under radial-log.
3. Label every figure: preprocess mode, IMU=chest, pure windows, SciPy stand-in.
4. Keep diagram as **inspiration only**; write our actual pipeline strip in the update pack.
5. Optional later (named rebuild, not silent): majority windows and/or hand IMU to standardize datasets.

## Already implemented (keep / use)

- `radial_log_scale_bandpass` / `recombine_radiallog_with_gravity` (`α=10`, `a_max=5`)
- Eligibility = finite filtered ∧ outside edge trim
- Named runner `run_pamap2_snn_tuning_standing_loco_radiallog_from_e1.py`
