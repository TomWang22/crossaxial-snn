# MHEALTH track (Sergey)

**Scaffold only** until recordings are placed under `data/raw/mhealth/`.

| Item | Path |
|------|------|
| Loader scaffold | `src/crossaxial_snn/datasets/mhealth.py` |
| Config | `configs/mhealth/scaffold.yaml` |
| Raw data | `data/raw/mhealth/` |
| Outputs | `outputs/mhealth/{verification,experiments}/` |
| Methodology | [`methodology.md`](methodology.md) |
| Results | [`results.md`](results.md) |

Reuses shared `crossaxial_snn` encoder (`G_MAX=2.5`), occupancy, shared-Conv
SNN, spike metrics, and GIF tools — do not duplicate those modules.

## Local commands

```bash
python scripts/mhealth_status.py
pytest tests/test_mhealth_scaffold.py tests/test_track_paths.py -q
```

No MHEALTH windows, scores, or training runs have been executed.
