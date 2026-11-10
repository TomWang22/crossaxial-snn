# Radial-log preprocessing (local SciPy stand-in)

Status: **development comparison only**. No training. Subject **102** sealed.

## Modes

| Mode | Meaning |
|------|---------|
| `raw_xyz` | Verified chest accel in g → existing encoder |
| `radiallog_with_gravity` | LP + BP + radial-log(BP) + LP → same encoder |

`G_MAX=2.5`, 224×224 Bresenham, shared-Conv2d SNN unchanged.

## Local filter (Option B)

Original `signal_processing_utils.butter_*` unavailable. We use a
**reference-inspired** local SciPy design (not bitwise reproduction):

- `scipy.signal.butter(..., output='sos')`
- `scipy.signal.sosfiltfilt(..., axis=0)` — zero-phase
- Order 6; LP 0.5 Hz; BP 0.5–12 Hz
- Continuous finite segments only (split on NaN / timestamp gaps)
- Edge trim: `min(2, max(0.5, 0.5 * window_s))` seconds at segment bounds

## Validity / eligibility (do not conflate)

| Flag | Meaning |
|------|---------|
| `finite_filtered` | Filter outputs exist and are finite for every sample in the window |
| `outside_edge_trim` | Window lies fully outside the edge-risk margins |
| `eligible_for_training` | **`finite_filtered` AND `outside_edge_trim`** — scientific rule for radial-log training use; **not** an alias of `finite_filtered` |

## Occupancy metric names

| Name | Definition |
|------|------------|
| `raw_event_count` | Encoder Bresenham event count (separate) |
| `occupied_time_cells` | Σ active `(t,row,col)` after per-timestep binary OR — matches `spike_metrics.occupied_cell_count` |
| `unique_spatial_pixels` | Σ distinct `(row,col)` visited over time (OR over `t`) |

## Units

Radial-log scales band-pass **magnitude** to dimensionless `[0,1]` (`a_max=5`, `alpha=10`), keeps direction, then adds low-pass **in g**. Recombined input is **not** pure physical g; encoder still rasters with `G_MAX=2.5`.

## Comparison artifacts

| Folder | Role |
|--------|------|
| `.../radiallog_compare_subject101_act4_t2388.38_primary/` | **PRIMARY** strict-eligible walking window |
| `.../radiallog_compare_subject101_act4_t2373.38_exploratory_edge_affected/` | Exploratory edge-affected example |
| `.../radiallog_eligibility_dev/` | Dev-subject eligibility census (no 102) |

## Differences vs supplied `PAMAPExtractor`

- Chest 21–23 (not hand 4–6)
- 12 activities (not 8)
- Reject mixed labels (not majority vote)
- Reject NaN windows (do not drop NaN rows before filter)
- Timestamp 10 s / 5 s windows
- Does not replace the frozen loader
