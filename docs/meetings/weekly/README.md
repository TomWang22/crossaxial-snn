# Weekly progress reports (through ~4 Dec 2026)

Each week gets a dated folder with the same spine:

```
WEEKLY_PROGRESS/
  README.md
  TEMPLATE/
  2026-11-09_week2/   → symlink or pointer into WEEK2_FINAL + PRESENTATION_MEDIA
  2026-11-16_week3/   → next week
  ...
```

## Required every week
1. `WEEKLY_RESEARCH_PROGRESS.pdf` — punctual scores + root-cause + next tests
2. `PRESENTATION_MEDIA/` — clickable GIFs:
   - `01_INPUT_PIXELS_INTO_SNN.*` (encoder into network)
   - `02_SPIKE_RATE_NETWORK_OUT.*` (LIF out)
   - `03_ENCODER_IN_VS_LIF_OUT_RATE.*` (in vs out)
   - `04_FULL_COLOR_PIPELINE.*` (combined)
3. `WEEKLY_PRESENTATION.pptx`
4. `STATUS.md` — PASS/FAIL gates, Colab disconnect recovery notes
5. `TUNING_LOG.md` — Track A→B experiments and outcomes

## Tuning priority (fixed until >0.70 on target protocol)
1. **Track A — standing-aware / class-balanced loss** (biggest headache: standing F1=0 on 105)
2. **Track B — V_B (LayerNorm) LODO compare**
3. Then remaining LODO folds / capacity / preprocess

Colab tip: Drive mirror + `TRAIN_PROGRESS_STATUS.json` + SHA sidecars survive disconnects; re-run Cell 1 then resume — do not restart from E0–E3.
