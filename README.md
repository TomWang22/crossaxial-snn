# Cross-Axial Trajectory Encoding of Accelerometer Signals for Spiking Neural Networks (CS691WM)

Current status, 30 October 2026. Stage A is complete for held-out subjects 2–29. Subject 1 remains protected validation. Subject 30 remains sealed and has no result. The paragraph below is the earlier repository description and is kept as history. The executed study is specified in `docs/uci_har_stage_a_subject_held_out_protocol.md`, recorded in `docs/uci_har_stage_a_completion.md`, and reported in `docs/uci_har_stage_a_paper_draft.md`. Whether subject 30 is ever scored is still unresolved in `docs/uci_har_subject30_holdout_plan.md`.

Cross-axial trajectory **encoder**, **event→frame adapter**, an **XY-only
Conv2d+LIF smoke branch**, a **synthetic three-branch forward pass**, a
**two-class synthetic learning loop**, a **short encoder-pipeline check
on synthetic accelerometer readings**, and a **spiking-activity diagnostic**
are implemented. A **UCI HAR dataset-240 loader** reads the released
128-sample total-acceleration windows. It does not train, and
activity-recognition results are **not** implemented. The one-split pilot
in `docs/uci_har_pilot.md` has not been run.

## Layout

| Component | Location |
| --- | --- |
| Encoder | `src/crossaxial_snn/encoder.py` |
| Event → occupancy frames | `src/crossaxial_snn/events_to_frames.py` |
| XY Conv2d + LIF smoke | `src/crossaxial_snn/conv_lif_branch.py` |
| Three-branch synthetic forward pass | `src/crossaxial_snn/three_branch.py` |
| Synthetic two-class learning loop | `src/crossaxial_snn/synthetic_learning.py` |
| Encoder-pipeline synthetic check | `src/crossaxial_snn/encoder_pipeline.py` |
| Spiking-activity diagnostic | `src/crossaxial_snn/spike_activity.py` |
| UCI HAR total-acceleration loader | `src/crossaxial_snn/uci_har.py` |
| UCI HAR one-split pilot rules | `src/crossaxial_snn/uci_har_pilot.py`, `docs/uci_har_pilot.md` |
| Datasets | `data/raw/`, `data/processed/` (archives stay out of Git) |
| Encoder demo notebook | `notebooks/encoder_demo.ipynb` |
| Conv+LIF smoke notebook | `notebooks/conv_lif_smoke_demo.ipynb` |
| Three-branch synthetic notebook | `notebooks/three_branch_synthetic_demo.ipynb` |
| Synthetic learning notebook | `notebooks/synthetic_learning_demo.ipynb` |
| Encoder-pipeline notebook | `notebooks/encoder_pipeline_demo.ipynb` |
| Spiking-activity notebook | `notebooks/spike_activity_demo.ipynb` |
| Experiment outputs | `outputs/figures/`, `outputs/events/`, `outputs/checkpoints/`, `outputs/results/` |
| Design docs / notes | `docs/` |
| Report draft | `report/` |

## Local install

Requires Python ≥ 3.10.

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Optional SNN stack (PyTorch + snnTorch) for the Conv+LIF smoke branch:

```bash
pip install -e ".[dev,snn]"
```

## Fresh Google Colab

This tree may not be on GitHub yet. From a **fresh Colab** runtime:

1. Upload the project folder (or mount Google Drive) so `pyproject.toml` is on disk.
2. Install editable from that path:

```python
import os
os.chdir("/content/crossaxial-snn")  # or your uploaded / Drive path to the repo root
!pip install -e ".[dev]"
```

For the Conv+LIF smoke notebook, use `.[snn]` (or `.[dev,snn]`):

```python
!pip install -e ".[snn]"
```

3. Open `notebooks/encoder_demo.ipynb` or `notebooks/conv_lif_smoke_demo.ipynb` and Runtime → Run all (the first code cell also auto-installs if the package is missing).

If / when the repo is on GitHub:

```python
!git clone <repo-url> crossaxial-snn
%cd crossaxial-snn
!pip install -e ".[dev]"
# or: pip install -e ".[snn]"
```

## Development

```bash
pytest -q
# or without editable install:
PYTHONPATH=src pytest -q
```

## Encoder + adapter quick start

```python
import numpy as np
from crossaxial_snn import encode_window, events_to_occupancy_frames

accel = np.zeros((16, 3))  # (T, 3) in g; columns X, Y, Z
events = encode_window(accel)  # structured array: t, x, y, plane, p
xy, yz, xz = events_to_occupancy_frames(events, t_len=16)  # each (T, 1, H, W)
```
