# MHEALTH outputs (Sergey track)

Exclusive output root for the MHEALTH track.

| Subdir | Purpose |
|--------|---------|
| `verification/` | Future one-window tensors / GIFs / spike metrics |
| `experiments/` | Future training runs (empty until approved) |

Do **not** write PAMAP2 or UCI HAR artifacts here. Shared SNN code is imported
from `crossaxial_snn`, not copied into this tree.

Scaffold only until data exists under `data/raw/mhealth/`.
