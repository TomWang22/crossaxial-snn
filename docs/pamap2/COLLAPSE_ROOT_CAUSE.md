# Loco collapse root cause (pinned)

> **Archive note (2026-11-11):** Forensic writeup for **chest × 12-class × radial-log**.  
> Mainline moved to Abhishek realign (hand / 8-class / pure windows). Do not gate new work on the Nordic-reweight continuation of this stack.

**Checkpoint:** `snn_tuning_standing_loco_radiallog_from_e1` · fp `223c36a5dbed1d44` · preprocess `radiallog_with_gravity`  
**Artifacts:** `rca/rca_summary_radiallog_with_gravity.json` + confusion / walk-dest PNGs  
**All-9 eligibility:** 2408 windows · subjects **101–109** (102/109 reopened) · sha `cdec5aff…`

## Verdict

**PRIMARY (this arm):** Gait classes collapse into a **Nordic_walking attractor**, not running.

| True class (s105) | Correct | Dominant wrong | Count |
|---|---:|---|---:|
| walking (22) | **0** | **Nordic_walking** | **22/22** |
| running (28) | 2 | Nordic_walking | 21 |
| rope (2) | 0 | Nordic / descend | 1 / 1 |
| standing (22) | 3 | lying / ironing / sitting | 7 / 7 / 5 |

Predicted label mode on 105 = **Nordic_walking** (78/300). Running is almost never predicted (`frac_predicted_running ≈ 0.007`).

On fit **s101**, walking also fails (0/5) but goes mainly to **ascending_stairs** (3) / Nordic (1) — still not running. Running itself is perfect on 101 (8/8); rope loses 7/16 to Nordic.

**SECONDARY:** Standing errors go to **static** classes (sit/iron/lying), not loco — C6 supported on 105.

**NOT the cause here:** classic high-rate→**running** attractor from the old 12-step probe. That was a different under-trained regime. On this weighted standing-loco RL ckpt, corr(spike_sum, running_logit) is **strongly negative** (~−0.87).

## Hypotheses C1–C6

| ID | Result | Note |
|---|---|---|
| **C1** running attractor | **REJECT** | Walk/run errors → Nordic (105) / stairs (101); not running |
| **C2** RL kills gait contrast | **ACCEPT (amplifies)** | RAW Colab ckpt on 105: walk **10/22** correct, **12→Nordic**. RL ckpt: walk **0/22**, **22→Nordic**. Same failure mode; radial-log makes it worse |
| **C3** loss weights backfire | **LIKELY** | standing×8 + walk/run×4 with **no Nordic boost** → Nordic becomes the unboosted gait dump / over-predicted mode |
| **C4** schedule/support | **PARTIAL** | Fit walk support tiny on 101 (5); after reopen rope also on **102, 109**; walk still missing on **108, 109** |
| **C5** features inseparable | **OPEN** | Linear probe pending; behavior is consistent with walk/Nordic/run occupying one gait cluster |
| **C6** standing→static | **ACCEPT** | 105: 63%+ of standing errors → sit/iron (plus lying) |

## Why macro-F1 stays < 0.70

Fixed-12 macro averages in zeros for walking/rope (and weak standing/running). With **walking F1 = 0** even on fit 101 and held-out 105, the 0.70 objective is unreachable until gait separation is fixed.

## RAW vs RL (s105, matched windows)

| Arm | Macro-F1 | Walk correct | Walk→Nordic | Pred mode |
|---|---:|---:|---:|---|
| RAW Colab (`11bece83…`) | **0.668** | 10/22 | 12 | ironing |
| RL standing-loco (`223c36a5…`) | 0.489 | **0/22** | **22** | Nordic_walking |

## One controlled fix (Task 5)

**Lever (exactly one):** reweight CE on a **new** RL experiment ID so walking is prioritized over Nordic and standing×8 is dialed down — e.g. standing 8→2, walking 4→8, Nordic boost 0.5. Do not overwrite existing ckpts.

**Parallel note:** RAW already nearer 0.70 with walk partially alive; after reweight smoke, prefer promoting the preprocess that clears walk F1>0.30.

Then re-eval 105 walking F1 gate (>0.30) before any V_B depth train.

## Figures

- `rca/confusion_s101_radiallog_with_gravity.png`
- `rca/confusion_s105_radiallog_with_gravity.png`
- `rca/walk_dest_s101_radiallog_with_gravity.png`
- `rca/walk_dest_s105_radiallog_with_gravity.png`
