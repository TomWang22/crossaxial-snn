# PAMAP2 results

## Verification (executed locally, after m/s²→g correction)

Run: `scripts/verify_pamap2_window.py` on Protocol subject **101**, walking
(`activityID=4`), chest ±16 g columns 21–23, raw **m/s² → g** (`/ 9.80665`),
`G_MAX=2.5`, gain `1`, shared Conv2d, membrane reset per window.

Directory: `outputs/pamap2/verification/subject101_act4_t2258.38/`

| Artifact | Role |
|----------|------|
| `exact_inputs.npz` | Compact uint8 XY/YZ/XZ occupancy + accel in g |
| `metadata.json` | Units, conversion, `G_MAX`, gain, duration, membrane note |
| `planes_exact.gif` | Frame `i` = timestep `i` SNN input (playback FPS 12 ≠ 100 Hz) |
| `planes_accumulated.gif` | Separate accumulated-trace view |
| `spike_metrics.json` | LIF spike counts/rates with neuron denominators |
| `spike_rate.png` | Reset-state LIF spike-rate series |

Recorded facts:

- `T = 1001`; units `m/s^2` → `g`
- Raw encoder events / occupied cells: **7610**
- Clip fraction `|a_g| > 2.5` on this window: **0.0** (subject-101 aggregate ≈ **0.0048**)
- Untrained shared-conv LIF total spikes (eval): **1** (random init; not a score)
- Occupancy on disk ~144 MiB uint8 vs ~575 MiB float32 triple

Earlier pre-correction verification numbers that treated raw m/s² as g are
**superseded** and must not be cited.

## Full training

**Not started.** Requires explicit approval of
`docs/pamap2/experimental_protocol_v1.md`.
