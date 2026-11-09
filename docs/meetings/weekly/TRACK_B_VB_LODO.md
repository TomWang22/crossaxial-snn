# Track B — V_B (LayerNorm) LODO H106 compare

Run **after** Track A smoke decision.

- Same H106 fold protocol as V_A (1402/292)
- Canonical init + LayerNorm readout path (21,716 params)
- Compare held-out 106 fixed-12 macro-F1 vs V_A 0.3635
- Separate experiment id `snn_lodo_vb_h106` — never overwrite V_A Drive arm
