# Migration summary

Status: **two-dataset repository separation complete** (local). Full PAMAP2
subject-held-out training remains **blocked** until protocol approval.

## 1. Reused from the UCI HAR pilot

- Trajectory encoder (`IMAGE_SIZE=224`, **`G_MAX=2.5`**, Bresenham, occupancy).
- Three-plane XY / YZ / XZ framing and feature-width formula
  `F = 3 × n_bins × C × Ph × Pw` (1536 default head).
- Frozen Stage-A checkpoints / scores under `outputs/checkpoints/stage_a/` and
  `outputs/results/stage_a/` (pointer: `outputs/uci_har_pilot/README.md`).
- Week 1 report archived at `docs/archive/uci_har_week1/` (substance unchanged).
- UCI modules + `test_uci_har*.py` kept green; checkpoints load with
  `share_conv=False`.

## 2. Changed for PAMAP2 (Tom track)

- Dedicated trees: `configs/pamap2/`, `data/raw/pamap2/`, `docs/pamap2/`,
  `outputs/pamap2/{verification,experiments}/`, `datasets/pamap2.py`.
- Raw accel **m/s² → g** (`/ 9.80665`) before encode; columns 21–23 chest ±16g.
- Shared Conv2d default (`share_conv=True`) + independent LIF membranes.
- Spike metrics, plane GIFs, windowing helpers; path isolation via `paths.py`.
- Local V3 verification artifacts preserved under
  `outputs/pamap2/verification/subject101_act4_t2258.38/`.

## 3. Implemented for MHEALTH (Sergey track) — scaffold

| Piece | Status |
|-------|--------|
| `src/crossaxial_snn/datasets/mhealth.py` | Scaffold loader + track layout API |
| `configs/mhealth/scaffold.yaml` | Placeholders + exclusive paths |
| `data/raw/mhealth/README.md` | Drop-in instructions |
| `docs/mhealth/{README,methodology,results}.md` | Docs; results empty |
| `outputs/mhealth/{verification,experiments}/` | Empty exclusive roots |
| `scripts/mhealth_status.py` | Prints layout / missing-data status |
| Real data / windows / scores / GIFs / training | **Not present / not run** |

Shared SNN code is **imported**, not duplicated.

## 4. Tests and verification that passed (local)

- `tests/test_pamap2.py` — columns, m/s²→g, synthetic windows, resting ~1 g
- `tests/test_three_branch.py` — shared Conv + UCI legacy `share_conv=False`
- `tests/test_spike_metrics.py`, `tests/test_viz_planes.py`, `tests/test_windowing.py`
- `tests/test_mhealth_scaffold.py` — missing-data errors
- `tests/test_track_paths.py` — cross-track write isolation
- UCI smoke: `test_uci_har_pilot.py`, encoder tests
- PAMAP2 V3 script: `scripts/verify_pamap2_window.py` → tensors, exact/accumulated
  GIFs, spike metrics (reset-state), uint8 occupancy metadata

## 5. Pending

- Explicit approval of `docs/pamap2/experimental_protocol_v1.md` before any
  full subject-held-out PAMAP2 training.
- Optional local smoke train (V4) after approval of next steps.
- MHEALTH real loader once Sergey provides data.
- No cloud / remote training by policy.

## Path isolation

Canonical helpers: `crossaxial_snn.paths`. PAMAP2 verification writes only under
`outputs/pamap2/`. MHEALTH reserved under `outputs/mhealth/`. UCI Stage A stays
in legacy trees; new tracks cannot resolve into them.
