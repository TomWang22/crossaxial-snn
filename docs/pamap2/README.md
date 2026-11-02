# PAMAP2 track (Tom)

| Item | Path |
|------|------|
| Loader | `src/crossaxial_snn/datasets/pamap2.py` |
| Config | `configs/pamap2/v1.yaml` |
| Raw data | `data/raw/pamap2/` |
| Outputs | `outputs/pamap2/{verification,experiments}/` |
| Protocol | [`experimental_protocol_v1.md`](experimental_protocol_v1.md) |
| Results | [`results.md`](results.md) |

Shared encoder / shared-Conv SNN / spike metrics / plane GIFs live in
`src/crossaxial_snn/` and are **imported**, not forked.

## Local commands

```bash
python scripts/setup_pamap2.py          # extract Protocol data if needed
python scripts/verify_pamap2_window.py  # V3 verification (no training)
pytest tests/test_pamap2.py tests/test_track_paths.py -q
```

Full subject-held-out training requires explicit approval of the protocol doc.
