# PAMAP2 all-subject macro-F1 > 0.70 — locked design

**Date:** 2026-11-10  
**Status:** locked for review (implement only after approval of this file)  
**Branch context:** `tom/pamap2-protocol` (local; no push unless asked)  
**Objective:** fixed-12 macro-F1 **> 0.70 for every Protocol subject** (101–109), with honest LOSO evidence — not resubstitution theater.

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

**Failure locus on 105 (and similarly elsewhere):** locomotion collapse, not “dead static”:

- walking **0.00**, rope **0.00**, standing **0.22**, running **0.13**
- lying/sitting/cycling/stairs/ironing remain usable

So the bottleneck is **class-conditional decision surface / preprocess / weighting**, not “erratic LIF plots” (those are sparse 0.1 s bins on a 10 s window — already pinned).

RAW Colab 1-layer arm previously reached **~0.67** on 105 — closer than radial-log **0.49**. Depth alone is not the first lever.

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

## 4. Three-step execution plan

### Step 1 — Diagnose + reopen (1 shared Conv, V_A)

**Goal:** find why locomotion dies; get walking F1 off zero before changing depth.

1. **Eligibility rebuild** for subjects **101–109** under both `raw_xyz` and `radiallog_with_gravity`.
2. **Struggling-class audit** (all subjects): confusion matrices + per-class F1; spotlight walking / standing / running / Nordic / rope.
3. **Input sanity for fail classes:** input px/s, lit-frac, gravity norm, corr(in,LIF) — reuse erratic-LIF tooling.
4. **Matched A/B on identical schedules** (named experiment IDs, no overwrite):
   - Arm `diag_raw_va_all9_…`
   - Arm `diag_radiallog_va_all9_…`
   - Same seed, same shared 1-layer init family, same weighted CE starting point (standing/walk/run/vacuum boosts), then **one** controlled weight tweak if walking still 0.
5. **Gate to Step 2:** held-out walking F1 **> 0.30** on at least one preprocess **or** clear written proof that preprocess is not the lever (then proceed to depth with eyes open).

**Success metric for Step 1 (diagnostic, not final claim):** identify winning preprocess + which classes remain confused.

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

## 5. Struggling-classifier investigation (runs every step)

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

## 6. What we will not do

- Overwrite sealed Colab / RAW standing-loco trees while iterating.
- Claim “all subjects > 0.70” from fit resubstitution or a single 105 number.
- Treat 3px GIF dilation or 0.1 s rate jaggedness as the recognition failure.
- Copy teammate frozen-backbone+LR as if it were our SNN.
- Open Optional PAMAP2 subset in this design.
- Push remotes or unseal “final paper LOSO” language before Step 3 pass.

---

## 7. Deliverables checklist

- [ ] Design approved (this file)
- [ ] Implementation plan (`docs/superpowers/plans/…`)
- [ ] All-9 eligibility manifests (RAW + radial-log)
- [ ] Step 1 A/B train + struggling-class report
- [ ] Step 2 V_B train **iff** gate says so
- [ ] Step 3 9-fold LOSO table; pass/fail vs min macro-F1 > 0.70
- [ ] Architecture diagram in meeting gallery + this spec
- [ ] Updated OPEN gallery for the program

---

## 8. Immediate next action after approval

Invoke **writing-plans** to break Step 1 into executable tasks (manifest rebuild → audit → A/B runners → report), then execute Step 1 before any V_B full train.
