# Cross-Axial SNN

One Git repository, **shared** trajectory encoder / occupancy / shared-weight
Conv2d+LIF core, and **two active dataset tracks** plus an archived UCI HAR pilot.

| Track | Owner | Status |
|-------|--------|--------|
| **PAMAP2** | Tom | Loader + local verification complete; full training **not** started |
| **MHEALTH** | Sergey | Five-fold subject-held-out evaluation complete: mean macro-F1 0.6010 baseline, 0.5850 Vision; matched 3x3 baseline marker follow-up 0.5810. [Research results](report/mhealth_complete_research_results.pdf) |
| **UCI HAR Week 1 / Stage A** | Pilot (historical) | Frozen; archived report + checkpoints |

Encoder mapping stays **`G_MAX=2.5`**, 224×224. PAMAP2 raw accel is **m/s² → g**
(`/ 9.80665`) before encode. Shared Conv2d (`share_conv=True`) is the default;
UCI checkpoints load with `share_conv=False`.

## Two-track layout

The current MHEALTH results cover fifteen completed model/fold fits and fifteen
held-out tests. See the [baseline/Vision comparison](report/mhealth_larger_budget_results.md),
[matched marker comparison](report/mhealth_marker_size_results.md) and
[saved predictions and learning curves](report/data/README.md). Earlier
single-participant and UCI HAR results remain historical development studies.

```text
configs/{pamap2,mhealth}/
data/raw/{pamap2,mhealth}/
docs/{pamap2,mhealth}/     + docs/archive/uci_har_week1/
outputs/{pamap2,mhealth}/  + outputs/uci_har_pilot/ (pointer to frozen Stage A)
src/crossaxial_snn/         shared encoder, three_branch, spike_metrics, viz, paths
src/crossaxial_snn/datasets/{pamap2,mhealth}.py
scripts/verify_pamap2_window.py | scripts/mhealth_status.py
tests/test_pamap2.py | test_mhealth_scaffold.py | test_track_paths.py | test_uci_har*.py
```

Track output roots are exclusive. Helpers in `crossaxial_snn.paths` refuse
cross-track writes (PAMAP2 ↛ MHEALTH / UCI Stage A, and vice versa).

## How to run (local)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,snn]"   # pin numpy<2 if needed for your torch build
```

**Tom — PAMAP2**

```bash
python scripts/setup_pamap2.py
python scripts/verify_pamap2_window.py
pytest tests/test_pamap2.py tests/test_three_branch.py tests/test_track_paths.py -q
```

Docs: [`docs/pamap2/README.md`](docs/pamap2/README.md). Protocol approval is
required before full subject-held-out training.

**Sergey — MHEALTH**

```bash
# Place recordings under data/raw/mhealth/ when available
python scripts/mhealth_status.py
python scripts/mhealth_status.py --inventory
pytest tests/test_mhealth.py tests/test_mhealth_scaffold.py tests/test_track_paths.py -q
```

Docs: [`docs/mhealth/README.md`](docs/mhealth/README.md). No fabricated data or scores.

**UCI HAR pilot (read-only reproducibility)**

Archived report: `docs/archive/uci_har_week1/`. Stage-A checkpoints remain under
`outputs/checkpoints/stage_a/` (see `outputs/uci_har_pilot/README.md`).

## Shared quick start

```python
import numpy as np
from crossaxial_snn import encode_window, events_to_occupancy_frames
from crossaxial_snn.three_branch import CrossAxialThreeBranch, ThreeBranchConfig

accel = np.zeros((16, 3))  # (T, 3) in g
events = encode_window(accel)
xy, yz, xz = events_to_occupancy_frames(events, t_len=16)
model = CrossAxialThreeBranch(ThreeBranchConfig(n_classes=12, share_conv=True))
```

## Docs index

- [`docs/overview.md`](docs/overview.md) — project overview
- [`docs/architecture_shared_conv.md`](docs/architecture_shared_conv.md) — shared Conv
- [`docs/migration_summary.md`](docs/migration_summary.md) — what reused / changed / pending
- [`docs/pamap2/experimental_protocol_v1.md`](docs/pamap2/experimental_protocol_v1.md) — training gate

## Development

```bash
pytest -q
# or: PYTHONPATH=src pytest -q
```
