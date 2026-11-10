# Cross-Axial SNN — project overview

One repository, multiple dataset tracks, **shared** encoder/SNN core:

| Track | Owner | Status |
|-------|--------|--------|
| UCI HAR Week 1 / Stage A | Pilot (historical) | Frozen archive only (`docs/archive/uci_har_week1/`); modules pruned from active branch |
| PAMAP2 | Tom | Active — radial-log-with-gravity line + sealed RAW history |
| MHEALTH | Sergey | Scaffold (data not present) |

Shared code: encoder, occupancy, shared-Conv SNN, spike metrics, plane GIFs,
`paths` (track isolation).

See:

- [`architecture_shared_conv.md`](architecture_shared_conv.md)
- [`pamap2/README.md`](pamap2/README.md)
- [`mhealth/README.md`](mhealth/README.md)
- [`archive/uci_har_week1/`](archive/uci_har_week1/)
- [`migration_summary.md`](migration_summary.md)
