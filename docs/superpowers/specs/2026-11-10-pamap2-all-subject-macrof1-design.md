# PAMAP2 all-subject macro-F1 > 0.70 — locked design

> **SUPERSEDED FOR MAINLINE (2026-11-11).** Abhishek realign is now authoritative:  
> `docs/superpowers/specs/2026-11-11-pamap2-abhishek-realign-design.md`  
> (hand IMU, 8-class keep-list, pure windows, persistent pen, defer 5-fold).  
> Keep this file as archive for chest × 12-class collapse RCA only.

**Date:** 2026-11-10  
**Status:** **archived / non-mainline**  
**Branch context:** `tom/pamap2-protocol` (local; no push unless asked)  
**Objective (legacy):** fixed-12 macro-F1 **> 0.70 for every Protocol subject** (101–109), with honest LOSO evidence — not resubstitution theater.

---

## 1. Problem statement (why we keep missing 0.70)

Current radial-log standing/loco arm (`fp=223c36a5dbed1d44`, 5082 steps):

| Subject | Role today | Macro-F1 |
|--------:|---|---:|
| 105 | held-out | **0.489** |
| 101 | fit | 0.606 |
| 103 | fit | 0.438 |
| 104 | fit | 0.537 |
| 106 | fit | **0.711** |
| 107 | fit | 0.619 |
| 108 | fit | 0.570 |
| 102 | sealed | — |
| 109 | unused | — |

**Failure locus:** locomotion / posture-loco collapse, not “dead static”:

| Subject | standing | walking | running | Nordic | rope | macro |
|--------:|---------:|--------:|--------:|------:|-----:|------:|
| 105 held-out | 0.22 | **0.00** | 0.13 | 0.39 | **0.00** | 0.489 |
| 101 fit | 0.72 | **0.00** | 0.84 | 0.21 | 0.67 | 0.606 |
| 106 fit | 0.44 | 0.29 | 0.89 | 0.79 | **0.00** | 0.711 |

**Critical:** walking F1 = **0 even on fit subject 101**. This is **not** only cross-subject transfer failure — the decision surface already fails to reserve a walking region in-sample under the current RL arm.

Prior probe evidence (`POST_PROBE_DIAGNOSIS.md`): collapse often **absorbs mass into running** (high spike-rate attractor); pipeline/label audits **PASS** — not a CE/index bug. Erratic 0.1 s LIF plots are **ruled out** as the recognition cause.

RAW Colab 1-layer previously ~**0.67** on 105 vs RL **0.49**. Depth alone is not the first lever — **collapse RCA is.**

---

## 2. Architecture invariants (non-negotiable)

### 2.1 One shared Conv weight across planes

```
        ┌──────────── shared Conv stack (ONE weight set) ────────────┐
 XY ───►│                                                            ├──► LIF_xy ──┐
 YZ ───►│   Conv2d…  (share_conv=True / shared_conv Sequential)      ├──► LIF_yz ──┼─► pool/bins ─► Linear(12)
 XZ ───►│                                                            ├──► LIF_xz ──┘
        └────────────────────────────────────────────────────────────┘
```

- **Shared:** Conv parameters (planes reuse the same module).
- **Not shared:** LIF membranes (independent state per plane).
- **Not** a 3-channel Conv2d; three mono-plane forwards through one weight.

### 2.2 Layer ladder (only these named arms)

| Arm ID | Conv layers | Spec | Status |
|---|---:|---|---|
| **V_A sealed** | **1** | `Conv2d(8,1,5,5)` stride 4 pad 2 → 56×56 | Current checkpoints; do not overwrite |
| **V_B deep-shared** | **2** | `(1→8)` s2 → ReLU → `(8→8)` s2 → 56×56 | Scaffold in `three_branch_deep_shared.py`; untrained |
| **V_C (optional later)** | **3** | Only if V_B fails after preprocess/schedule fixed | Not scaffolded yet |

Readout stays: spatial sum-pool 4×4, temporal bins 4 → **1536-D → Linear 12** unless a named arm document changes it.

### 2.3 Architecture diagram (pipeline vs reference)

```
IMU chest @ 100 Hz
    │
    ├─[A/B] preprocess: RAW xyz  OR  radiallog_with_gravity (BP→radial-log + LP gravity)
    │
    ▼
Bresenham occupancy 224×224 × 3 planes × T=1001  (10 s window)
    │
    ▼
Shared Conv stack  ── V_A: 1 layer  |  V_B: 2 layers ──► 56×56 currents
    │
    ▼
Independent LIF ×3 → spike sum-pool → 4 temporal bins → Linear(12)
```

**Reference teammate diagram ≠ our stack:** their RGB positional inertial images + frozen visual backbone + LR are **out of scope** for these arms. We keep binary Bresenham + trainable shared Conv+LIF+linear. Gallery already shows both diagrams under `outputs/pamap2/meetings/radiallog_standing_loco/`.

---

## 3. Subject policy (reopen all Protocol)

| Set | Subjects | n |
|---|---|---:|
| Protocol on disk | 101–109 | **9** |
| **Reopened for this program** | **101–109** | **9** |
| Previous sealed/unused | 102, 109 | now **eligible** under this design |

**Rules after reopen:**

1. Rebuild eligibility manifests to include **102 and 109** (pure windows, same float-safe gates as v2).
2. Document per-subject activity support (not all subjects have all 12 classes — e.g. 103 historically had 8).
3. Primary claim language: **LOSO macro-F1 > 0.70 for each held-out subject** (fixed-12, `zero_division=0`). Missing-class subjects still score fixed-12 (unsupported classes contribute 0 recall terms as today).
4. Optional recordings under `Optional/` stay **out** unless a later named addendum pulls them in.

---

## 4. Collapse RCA (must pin before depth / LOSO)

**Target classes:** standing, walking, running, rope_jumping (also track Nordic_walking as walk-adjacent).

### 4.1 Hypotheses to accept/reject (in order)

| ID | Hypothesis | How we test | Reject if |
|---|---|---|---|
| **C1** | **High-rate attractor:** walk/Nordic/rope logits lose to **running** (feature ‖·‖ tracks spikes/s) | Confusion matrices; corr(spikes/s, running logit); predicted-count histogram | Running is not the dominant wrong label for walk windows |
| **C2** | **Preprocess destroys gait contrast:** radial-log makes walk≈run/Nordic in occupancy | Matched RAW vs RL encode of same walk/run keys; input px/s + plane OR overlap; linear probe on frozen features | RAW and RL show same confusion pattern |
| **C3** | **Loss weighting backfires:** standing×8 / run×4 starves walking or over-pushes run | Ablate boosts on frozen schedule (one factor at a time); compare walk/stand/run F1 | Ablation does not move walk F1 |
| **C4** | **Schedule / support:** too few walk exposures or rope only on 101; pure windows atypical | Exposure counts per class; rope geography after reopen 102/109 | Exposures adequate and balanced yet walk still 0 |
| **C5** | **Features inseparable:** Bresenham+1Conv+LIF features linearly mix walk/run | Cached features → multinomial LogReg / nearest-centroid on fit keys | Linear probe separates walk well (→ readout/train dynamics problem) |
| **C6** | **Standing confused with static-hand tasks** (iron/sit) not with loco | Confusion rows for standing | Standing errors go to run/walk instead |

**Pinned root cause deliverable:** one short `COLLAPSE_ROOT_CAUSE.md` that names the winning hypothesis (or ranked mix), with confusion figures for **101 (fit)** and **105 (held-out)** at minimum, then all-9 after reopen.

### 4.2 Required artifacts (blocker for Step 2/3)

- Confusion matrix + “where did true walking go?” bar for each evaluated subject  
- Spike-rate / feature-norm vs predicted class scatter  
- Same-window RAW vs RL input comparison for walk vs run  
- Schedule exposure table after all-9 reopen  

**Do not** start V_B full train or claim LOSO progress until C1–C5 have accept/reject notes.

---

## 5. Three-step execution plan

### Step 1 — Diagnose + reopen (1 shared Conv, V_A) + collapse RCA

**Goal:** pin **why** walk/rope/stand/run collapse; get walking F1 off zero before changing depth.

1. **Eligibility rebuild** for subjects **101–109** under both `raw_xyz` and `radiallog_with_gravity`.
2. **Collapse RCA pack** (§4): confusion + attractor + RAW/RL feature probe on current RL ckpt **and** best RAW ckpt.
3. **Input sanity for fail classes:** input px/s, lit-frac, gravity norm, corr(in,LIF) — reuse erratic-LIF tooling (encoder-alive check only).
4. **Matched A/B on identical schedules** (named experiment IDs, no overwrite):
   - Arm `diag_raw_va_all9_…`
   - Arm `diag_radiallog_va_all9_…`
   - Same seed, same shared 1-layer init family; apply **one** controlled fix from RCA (weighting **or** preprocess **or** norm) — not all at once.
5. **Gate to Step 2:** (a) `COLLAPSE_ROOT_CAUSE.md` pinned, and (b) walking F1 **> 0.30** on a held-out subject under the chosen fix **or** written proof the remaining gap is capacity/depth (C5 reject).

**Success metric for Step 1:** known cause of collapse + winning preprocess/fix — not the final all-subject claim.

### Step 2 — Architecture depth only if needed (V_B, still shared)

**Goal:** test whether **2 shared Conv layers** buy loco separability after Step 1 preprocess is fixed.

1. New experiment ID only (`…_deep_shared_vb_…`); **never** overwrite V_A checkpoints.
2. Train V_B on winning preprocess from Step 1; fit = all subjects except a rotating holdout used for early smoke (or full schedule then LOSO in Step 3).
3. Compare to V_A on the **same** keys: macro-F1, walking/standing/running/rope F1, spike health.
4. **Promote V_B** only if it beats V_A on loco classes without collapsing static classes.
5. V_C (3 layers) only if V_B wins partially but still < 0.70 mean LOSO — separate addendum, not in default path.

### Step 3 — LOSO for the all-subject claim

**Goal:** honest **macro-F1 > 0.70 for every subject 101–109**.

1. **9 folds:** hold out subject \(s\), train on the other eight (shared Conv V_A or promoted V_B; winning preprocess).
2. Eval all eligible windows of \(s\); record fixed-12 macro-F1 + per-class F1 + confusion.
3. **Pass rule:** \(\min_s \mathrm{macroF1}(s) > 0.70\). Also report mean ± std.
4. If some subjects lack classes, still use fixed-12; publish support table so zeros are interpretable.
5. Matched classical baseline (same keys) as floor/ceiling reference — not a substitute for the SNN claim.

**Budget posture:** Mac MPS; checkpoint every N steps; resume-safe; hard wall per fold documented in the implementation plan. No push/merge unless asked.

---

## 6. Struggling-classifier investigation (runs every step)

For each subject × step checkpoint:

| Artifact | Purpose |
|---|---|
| Per-class F1 table | See zeros (walking/rope today) |
| Confusion matrix | Who absorbs loco mass |
| Top confused pairs | e.g. walk→run, stand→iron |
| Input vs LIF rates on fail windows | Rule out dead encoder |
| Schedule exposure counts | Rope/running under-exposure |

Publish under  
`outputs/pamap2/meetings/all9_macrof1_program/`  
with an `OPEN.html` that links Step 1/2/3 results + architecture diagrams.

---

## 7. What we will not do

- Overwrite sealed Colab / RAW standing-loco trees while iterating.
- Claim “all subjects > 0.70” from fit resubstitution or a single 105 number.
- Treat 3px GIF dilation or 0.1 s rate jaggedness as the recognition failure.
- Copy teammate frozen-backbone+LR as if it were our SNN.
- Open Optional PAMAP2 subset in this design.
- Push remotes or unseal “final paper LOSO” language before Step 3 pass.

---

## 8. Deliverables checklist

- [ ] Design approved (this file)
- [ ] Implementation plan (`docs/superpowers/plans/…`)
- [ ] All-9 eligibility manifests (RAW + radial-log)
- [ ] **`COLLAPSE_ROOT_CAUSE.md`** (walk/stand/run/rope) with accept/reject on C1–C6
- [ ] Step 1 A/B train + struggling-class report
- [ ] Step 2 V_B train **iff** gate says so
- [ ] Step 3 9-fold LOSO table; pass/fail vs min macro-F1 > 0.70
- [ ] Architecture diagram in meeting gallery + this spec
- [ ] Updated OPEN gallery for the program

---

## 9. Immediate next action after approval

Invoke **writing-plans** to break Step 1 into:  
**collapse RCA (confusion + attractor + RAW/RL probe) → all-9 manifest → one controlled fix A/B → report**  
then execute that before any V_B full train.
