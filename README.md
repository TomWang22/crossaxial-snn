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
| MHEALTH (Sergey, separate merge) | silent shared encoder by default; Vision may apply its own tip path |

This branch publishes Tom’s UCI HAR and PAMAP2 evaluated paths. Sergey’s full MHEALTH evaluation remains on `mhealth-sergey` / `integration/cs691-final` for a later merge. The MHEALTH scaffold already on `main` is preserved.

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
python scripts/mhealth_status.py --inventory
pytest -q
```

## Reported experiment entry points

**PAMAP2 fold-1 proposal-tip trainer** (unfiltered hand accelerometer, 256 grid, persistent tip). Refuses to train without `--i-approve-launch`. `--preflight` checks without launching.

```bash
python scripts/build_pamap2_abhishek_official_extract.py
python scripts/run_pamap2_snn_hand8_abhishek_extract_vision3w256_proposal_tip.py \
  --device cpu --fold 1 --batch-size 48 --preflight
```

Full training (historically CUDA): add `--epochs 4 --i-approve-launch`. Outputs under `outputs/pamap2/experiments/snn_hand8_abhishek_extract_vision3w256_proposal_tip/`.

**UCI HAR preliminary comparison** (trajectory vs per-axis delta). Code lives in `src/crossaxial_snn/uci_har*.py`. Equal-subject means on subjects 2–29 were the reported summary. Exact bit-for-bit reproduction of the published Stage A artifacts is not claimed from this clean source checkout alone; frozen result JSON and checkpoints are not included.

## Limits

Installing the package and passing unit tests does not reproduce the reported PAMAP2, MHEALTH, or UCI scores. Datasets, GPU time, and stored experiment outputs are required for full reproduction and are outside this source archive.
