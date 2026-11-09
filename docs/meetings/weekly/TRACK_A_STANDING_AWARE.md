# Track A — standing-aware / class-balanced loss

## Why first
Standing F1 = **0** on subject 105 for every E0–E3 checkpoint (support 22, never predicted).
Fixed-12 macro-F1 averages 12 classes → one permanent zero costs up to ~0.083 absolute.
Best 105 is E1 = **0.5841**; closing standing alone cannot reach 0.70, but it is the largest single class hole.
Honest H106 = **0.3635** shows transfer is also weak — Track A still comes first because it is the clearest measurable class failure on the development objective.

## Hypotheses
1. Unweighted CE under-emphasizes rare/posture classes relative to locomotion.
2. E2 inverse-frequency weighting helped fit more than 105; standing-specific pressure may need stronger or posture-grouped weights.
3. Representation may lack standing cues under RAW occupancy (to be tested after loss).

## Experiment (Colab-friendly, disconnect-safe)
- **Name:** `snn_va_standing_aware_dev105_smoke` then full if smoke PASS
- **Init:** canonical untrained (not E0–E3 resume) OR fork from frozen E1 only if explicitly labeled `from_e1` — default = canonical for fair LODO later
- **Loss:** CE with standing weight boost: `w_standing = α * 1694/(12 n_standing)` with α∈{2,4} smoke; other classes keep E2-style invfreq or uniform
- **Budget:** smoke ≤10 updates on CPU/GPU; full = one 1694 pass if smoke improves standing recall on fit
- **Success (smoke):** standing predicted_count > 0 on fit AND no collapse of walking F1
- **Success (dev):** standing F1 on 105 > 0 and fixed-12 macro-F1 > E1 0.5841
- **Drive:** mirror under `pamap2_snn_tuning_va/` separate from LODO and E0–E3 trees

## Do not
- Touch sealed 102 / unused 109
- Mix smoke checkpoints into LODO H106
- Claim >0.70 until measured

## Next after A
Track B: V_B LayerNorm LODO H106 compare from canonical init.
