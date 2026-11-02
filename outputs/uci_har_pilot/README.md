# UCI HAR pilot outputs (archived / frozen)

This directory is the **named track root** for the Week 1 / Stage A pilot.

Historical artifacts remain in their original locations (not relocated, to
preserve reproducibility):

- Checkpoints: `outputs/checkpoints/stage_a/fold_*/`
- Scores / journals: `outputs/results/stage_a/fold_*/`
- Representative checkpoints: `outputs/checkpoints/*_representative.pt`

Week 1 report: `docs/archive/uci_har_week1/`.

Load frozen trajectory checkpoints with `ThreeBranchConfig(share_conv=False)`.

PAMAP2 and MHEALTH tracks must not write into these trees.
