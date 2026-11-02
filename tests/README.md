# Tests by track

| Pattern | Track |
|---------|--------|
| `test_pamap2.py`, `test_windowing.py` | PAMAP2 |
| `test_mhealth_scaffold.py` | MHEALTH scaffold |
| `test_track_paths.py` | Cross-track path isolation |
| `test_three_branch.py`, `test_spike_metrics.py`, `test_viz_planes.py`, `test_encoder*.py` | Shared core |
| `test_uci_har*.py` | Frozen UCI HAR pilot |

Shared tests must not write into dataset-specific output roots except via
`crossaxial_snn.paths` helpers.
