# Ready commit messages (local branch — **do not push** until asked)

Branch: `tom/pamap2-protocol` (or cut `tom/pamap2-radiallog-media` from here).

Suggested stack (smallest → largest):

## 1. Preprocess + radial-log arm
```
Add PAMAP2 radial-log-with-gravity stand-in and standing-loco RL tuning arm.

Align encoder inputs with the teammate radial-log+gravity idea (local SciPy
sosfiltfilt; not a bitwise copy of Downloads/signal_processing_utils). Keep the
RAW Colab tree untouched.
```

Files (examples): `src/crossaxial_snn/preprocess_radiallog.py`,
`scripts/run_pamap2_snn_tuning_standing_loco_radiallog_from_e1.py`,
`tests/test_preprocess_radiallog.py`, gap docs under
`outputs/.../snn_tuning_standing_loco_radiallog_from_e1/`.

## 2. All-subject radial-log media + rates
```
Rebuild all-subject PAMAP2 GIFs and spike-rate tables under radial-log inputs.

Replace the RAW Bresenham presentation story so trajectories and input rates
match the radial-log line; label LIF-through-RAW-ckpt as diagnostic.
```

Files: `scripts/build_pamap2_radiallog_all_subject_media.py`,
`outputs/.../ALL_SUBJECT_RADIALLOG_MEDIA/`.

## 3. Deep shared Conv scaffold (optional same PR)
```
Scaffold a 2-layer shared Conv PAMAP2 arm without touching sealed 1-layer V_A.
```

Files: `src/crossaxial_snn/three_branch_deep_shared.py`.

## 4. Prune UCI HAR from the active publish surface
```
Prune UCI HAR pilot modules from the active PAMAP2 publish branch.

Week-1 UCI remains under docs/archive only; PAMAP2/MHEALTH are the live tracks.
```

Remove: `src/crossaxial_snn/uci_har*.py`, `tests/test_uci_har*.py`,
top-level `docs/uci_har_*.md` (keep `docs/archive/uci_har_week1/`),
`outputs/results/uci_har_*` if tracked.

## Do not
- `git push` until explicitly asked
- Overwrite RAW `snn_tuning_standing_loco_from_e1*` checkpoints
- Open subjects 102 / 109
