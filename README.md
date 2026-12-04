# Cross-axial trajectory encoding

Tom Wang and Sergey Semibratov. CS691, Manning College of Information and Computer Sciences, University of Massachusetts Amherst.

Python 3.10 or newer (`requires-python` in `pyproject.toml`).

## Install

From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
pip install -e ".[dev,snn,reported]"
```

- `dev`: pytest
- `snn`: torch and snntorch
- `reported`: scikit-learn and pandas (needed by the PAMAP2 extract and reported trainer)

`pyproject.toml` pins `numpy>=1.26,<2` and `pandas>=2.0,<2.3` so a current Torch wheel and pandas can install together. Other packages stay unpinned. Record the versions you actually installed with `pip freeze` if you need to match a machine later.

## Shared encoder

`crossaxial_snn.encoder.encode_window(accel, *, image_size=224, persistent_tip=False)`

| Caller | Stationary step |
| --- | --- |
| Default / UCI HAR | silent (`persistent_tip=False`) |
| PAMAP2 proposal-tip trainer | tip kept (`image_size=256`, `persistent_tip=True`) |
| MHEALTH Baseline 1×1 and 3×3 | silent (the 3×3 arm expands existing events) |
| MHEALTH Vision | tip kept |

The implementation includes the UCI HAR comparison, the PAMAP2 trainer, and the completed MHEALTH evaluations. Track-specific output paths keep PAMAP2, MHEALTH, and UCI HAR artifacts in separate directories.

## Data you obtain yourself

Raw recordings and checkpoints are not shipped with this source tree.

**PAMAP2.** `scripts/setup_pamap2.py` expects a local zip. Its default path is a local Downloads filename, not a download URL stored in this repository.

```bash
python scripts/setup_pamap2.py --zip /path/to/the-pamap2-zip
```

Extracted protocol files belong at `data/raw/pamap2/PAMAP2_Dataset/Protocol/`.

**MHEALTH.** Download used by the batch/marker scripts: `https://archive.ics.uci.edu/static/public/319/mhealth%2Bdataset.zip`. Place `mHealth_subject1.log` through `mHealth_subject10.log` under `data/raw/mhealth/` or `data/raw/mhealth/MHEALTHDATASET/`.

**UCI HAR.** Loader URLs are in `src/crossaxial_snn/uci_har.py`. Dataset page: `https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones`. Pass the extracted directory to the loader. The names file records a citation requirement and a non-commercial notice; the dataset page also displays CC BY 4.0. The loader records both and does not choose between them.

## Smoke checks (no full training)

These confirm imports and command wiring. They do not reproduce reported scores.

```bash
python -c "from crossaxial_snn.encoder import encode_window; import numpy as np; print(encode_window(np.zeros((4,3))).shape)"
PYTHONPATH=src python -m crossaxial_snn.uci_har_feasibility --help
python scripts/run_pamap2_snn_hand8_abhishek_extract_vision3w256_proposal_tip.py --help
python scripts/mhealth_status.py
```

Run the tests available in this source checkout with:

```bash
python -m pytest -q \
  --ignore=tests/test_pamap2_loco_collapse_rca_helpers.py \
  --ignore=tests/test_pamap2_lodo_safety.py \
  --deselect=tests/test_pamap2_lodo_notebook.py::test_lodo_notebook_keeps_launch_disabled_and_separates_source_recovery \
  --deselect=tests/test_pamap2_lodo_notebook.py::test_lodo_notebook_uses_exact_runner_smoke_paths
```

The exclusions cover historical PAMAP2 pilot checks that require unpublished helper modules or the original LODO notebook.

## Reported experiment entry points

**PAMAP2 fold-1 proposal-tip trainer** (unfiltered hand accelerometer, 256 grid, persistent tip). Refuses to train without `--i-approve-launch`. `--preflight` checks without launching.

```bash
python scripts/build_pamap2_abhishek_official_extract.py
python scripts/run_pamap2_snn_hand8_abhishek_extract_vision3w256_proposal_tip.py \
  --device cpu --fold 1 --batch-size 48 --preflight
```

Full training (historically CUDA): add `--epochs 4 --i-approve-launch`. Outputs under `outputs/pamap2/experiments/snn_hand8_abhishek_extract_vision3w256_proposal_tip/`.

**MHEALTH five-fold evaluation** (Baseline 1×1, Vision, and the matched 3×3 marker comparison). Mean subject macro-F1 across five held-out participants was 0.6010, 0.5850, and 0.5810, respectively.

```bash
python scripts/run_mhealth_batched.py --help
python scripts/run_mhealth_marker_ablation.py --help
```

After adding the raw recordings, run `python scripts/mhealth_status.py --inventory` to verify all ten participants. See the [MHEALTH documentation](docs/mhealth/README.md), the [baseline/Vision results](report/mhealth_larger_budget_results.md), the [marker protocol](docs/mhealth/marker_ablation_protocol.md), and the [saved predictions and learning curves](report/data/README.md).

**UCI HAR preliminary comparison** (trajectory vs per-axis delta). Code lives in `src/crossaxial_snn/uci_har*.py`. Equal-subject means on subjects 2–29 were the reported summary. Exact bit-for-bit reproduction of the published Stage A artifacts is not claimed from this clean source checkout alone; frozen result JSON and checkpoints are not included.

## Limits

Reproducing the reported scores from training requires the datasets and the experiment settings documented above. The source archive includes saved MHEALTH evaluation evidence. Obtain raw datasets from the sources above and generate checkpoints by running the training procedures.
