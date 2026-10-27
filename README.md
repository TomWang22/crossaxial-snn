# Cross-Axial Trajectory Encoding of Accelerometer Signals for Spiking Neural Networks (CS691WM)

Cross-axial trajectory **encoder**, **event→frame adapter**, and an **XY-only
Conv2d+LIF smoke branch** (diagnostic) are implemented. Full 3-branch SNN,
training, and dataset loaders are **not** implemented yet.

## Layout

| Component | Location |
| --- | --- |
| Encoder | `src/crossaxial_snn/encoder.py` |
| Event → occupancy frames | `src/crossaxial_snn/events_to_frames.py` |
| XY Conv2d + LIF smoke | `src/crossaxial_snn/conv_lif_branch.py` |
| Datasets | `data/raw/`, `data/processed/` (loaders later) |
| Encoder demo notebook | `notebooks/encoder_demo.ipynb` |
| Conv+LIF smoke notebook | `notebooks/conv_lif_smoke_demo.ipynb` |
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
