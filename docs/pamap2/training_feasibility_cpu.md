# PAMAP2 local CPU training feasibility

**Not an authorization to train.** Complements
`experimental_protocol_v1.md` on branch `tom/pamap2-protocol`.

## Sealed final subject

**Subject 102** is reserved for untouched final scoring (all 12 Protocol
classes; 425 accepted 10 s windows). Development uses
`{101,103,104,105,106,107,108}` only.

## Throughput (measured)

| Quantity | Estimate |
|----------|----------|
| Per-window train step (encode cached) | ~50 s CPU |
| Dev-pool windows | 2208 |
| Hours / epoch | ≈ 2208 × 50 / 3600 ≈ **31 h** |
| Hours / 5 epochs | ≈ **155 h** |
| Peak RAM if float32 occupancy kept | ~0.6 GB / window (+ model) |
| Safe pattern | uint8 occupancy cache + `forward_train` / streaming spikes; batch 1 |

## Recommended local plan (when V5 approved later)

1. Precompute uint8 occupancy for the development pool under
   `outputs/pamap2/experiments/occupancy_cache/` (PAMAP2 track only).
2. Run LOSO folds sequentially overnight; log fold id, subject left out,
   wall-clock, and spike/metric summaries (not logits-as-spikes).
3. Keep subject 102 offline until a dedicated final-eval script.
4. Do not modify shared encoder/`three_branch` APIs mid-MHEALTH integration
   without coordinating with Sergey.

## Out of scope here

- Launching training
- Changing `G_MAX`, window length, label set, or NaN policy
- Writing into `outputs/mhealth/` or UCI Stage-A trees
