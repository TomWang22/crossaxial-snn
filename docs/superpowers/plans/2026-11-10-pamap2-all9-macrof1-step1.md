# PAMAP2 all-9 macro-F1 Step 1 — Collapse RCA + reopen Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

> **SUPERSEDED FOR MAINLINE (2026-11-11).** See  
> `docs/superpowers/plans/2026-11-11-pamap2-abhishek-realign.md`.  
> Nordic-reweight / early LOSO on chest × 12-class is non-mainline.

**Goal:** Pin why standing/walking/running/rope collapse, reopen Protocol subjects 101–109 into eligibility, and land one controlled fix toward walking F1 > 0.30 before any deeper Conv or LOSO.

**Architecture:** Keep sealed V_A = **one shared** `Conv2d(8,1,5,5)` across XY/YZ/XZ + independent LIFs. Do not train V_B in this plan. Diagnose on existing RL + RAW checkpoints first; rebuild all-9 manifests; only then run a named A/B with **one** RCA-driven change.

**Tech Stack:** Python 3.11, PyTorch MPS, NumPy, matplotlib, existing `CrossAxialThreeBranch`, `preprocess_radiallog`, PAMAP2 Protocol loaders.

## Global Constraints

- Spec: `docs/superpowers/specs/2026-11-10-pamap2-all-subject-macrof1-design.md`
- Shared Conv only (`share_conv=True`); never three unshared Convs
- Do not overwrite `snn_tuning_standing_loco_from_e1*` or `…_radiallog_from_e1` checkpoints
- Optional/ PAMAP2 subset stays out
- No push/remote
- Collapse RCA (C1–C6 accept/reject) is a **blocker** for Step 2/3
- Gallery root: `outputs/pamap2/meetings/all9_macrof1_program/`

## File map

| File | Role |
|---|---|
| `scripts/diagnose_pamap2_loco_collapse_rca.py` | Confusion, attractor, feature-norm, walk destination; RAW vs RL encode compare |
| `scripts/build_pamap2_eligibility_manifest_all9.py` | Eligibility for 101–109 (RAW + radial-log flags) |
| `outputs/pamap2/meetings/all9_macrof1_program/COLLAPSE_ROOT_CAUSE.md` | Pinned verdict |
| `outputs/pamap2/meetings/all9_macrof1_program/OPEN.html` | Links + figures |
| `tests/test_pamap2_loco_collapse_rca_helpers.py` | Pure helper unit tests (confusion destination, attractor stats) |

---

### Task 1: Collapse RCA harness (C1, C6 + plots)

**Files:**
- Create: `scripts/diagnose_pamap2_loco_collapse_rca.py`
- Create: `tests/test_pamap2_loco_collapse_rca_helpers.py`
- Create: `outputs/pamap2/meetings/all9_macrof1_program/` artifacts

**Interfaces:**
- Consumes: `CrossAxialThreeBranch`, `load_windows_for_subject`, `accel_for_mode`, RL ckpt `…/radiallog_from_e1/checkpoint_last.pt`, RAW ckpt `…/from_e1_colab/checkpoint_last.pt` (fallback `…/from_e1/checkpoint_last.pt`)
- Produces: `confusion_s{sid}.png`, `walk_destinations.json`, `attractor_stats.json`, `per_subject_predictions.npz`

- [ ] **Step 1: Write helper unit tests**

```python
# tests/test_pamap2_loco_collapse_rca_helpers.py
import numpy as np
from scripts.diagnose_pamap2_loco_collapse_rca import (
    confusion_counts,
    true_class_destinations,
    attractor_summary,
)

def test_walk_destinations_count_running():
    yt = np.array([3, 3, 3, 3])  # walking index
    yp = np.array([4, 4, 3, 6])  # run, run, walk, nordic
    dest = true_class_destinations(yt, yp, true_class=3, n_classes=12)
    assert dest[4] == 2
    assert dest[3] == 1

def test_attractor_flags_running_dominant():
    yt = np.arange(12)
    yp = np.array([4] * 12)
    s = attractor_summary(yt, yp, spike_sums=np.ones(12) * 100.0, running_index=4)
    assert s["predicted_mode_class"] == 4
    assert s["frac_predicted_running"] == 1.0
```

- [ ] **Step 2: Run tests — expect FAIL (module missing)**

Run: `.venv/bin/python -m pytest tests/test_pamap2_loco_collapse_rca_helpers.py -v`  
Expected: IMPORT ERROR / FAIL

- [ ] **Step 3: Implement helpers + CLI that eval subjects 101,105 under RL preprocess on RL ckpt**

Script must:
1. Load model + fingerprint
2. For each subject: batch `forward_train`, store `y_true`, `y_pred`, `logits`, `spike_sum`, `feat_norm`
3. Write 12×12 confusion heatmap
4. For true∈{standing=2, walking=3, running=4, rope=11}: destination histogram
5. Compute C1 stats: corr(spike_sum, running_logit), frac preds==running
6. Emit JSON + PNG under `outputs/pamap2/meetings/all9_macrof1_program/rca/`

- [ ] **Step 4: Re-run helper tests — expect PASS**

- [ ] **Step 5: Run RCA on RL ckpt (101+105)**

```bash
.venv/bin/python -u scripts/diagnose_pamap2_loco_collapse_rca.py \
  --checkpoint outputs/pamap2/experiments/snn_tuning_standing_loco_radiallog_from_e1/checkpoint_last.pt \
  --preprocess radiallog_with_gravity \
  --subjects 101,105 --device mps --batch-size 8
```

Expected: PNGs + JSON; walking destinations show dominant wrong class.

- [ ] **Step 6: Commit**

```bash
git add scripts/diagnose_pamap2_loco_collapse_rca.py tests/test_pamap2_loco_collapse_rca_helpers.py
git commit -m "Add PAMAP2 loco collapse RCA harness (confusion + attractor)."
```

---

### Task 2: RAW vs RL same-window contrast (C2) + linear probe (C5)

**Files:**
- Modify: `scripts/diagnose_pamap2_loco_collapse_rca.py` (add `--compare-preprocess` mode)
- Output: `rca/raw_vs_rl_walk_run.json`, `rca/linear_probe_walk.json`

**Interfaces:**
- Consumes: same windows for walk+run from manifest; both preprocess modes; frozen RL and RAW backbones
- Produces: input px/s deltas; LogReg walk-vs-run accuracy on cached 1536-D features

- [ ] **Step 1: Extend script to encode identical keys under RAW and RL; record occupancy rates + OR Jaccard on mid-frame**
- [ ] **Step 2: Cache features for 101 walk/run/stand/rope; fit sklearn LogReg (or numpy LSTSQ one-vs-rest) with subject-internal split**
- [ ] **Step 3: Accept/reject C2 and C5 in JSON**
- [ ] **Step 4: Commit**

---

### Task 3: Reopen all-9 eligibility manifests (C4 geography)

**Files:**
- Create: `scripts/build_pamap2_eligibility_manifest_all9.py` (fork of v2 float-safe; `SUBJECTS=(101..109)`)
- Output: `outputs/pamap2/verification/eligibility_all9_floatsafe/eligible_for_training_manifest.json`
- Output: `…/support_by_subject_activity.json`

- [ ] **Step 1: Copy v2 builder; replace DEVELOPMENT_SUBJECTS with tuple(range(101,110)); drop sealed/unused skips**
- [ ] **Step 2: Run builder; assert 102 and 109 appear in entries**
- [ ] **Step 3: Emit rope/running/walking support table (C4)**
- [ ] **Step 4: Commit**

---

### Task 4: Write `COLLAPSE_ROOT_CAUSE.md` + OPEN.html

**Files:**
- Create: `outputs/pamap2/meetings/all9_macrof1_program/COLLAPSE_ROOT_CAUSE.md`
- Create: `outputs/pamap2/meetings/all9_macrof1_program/OPEN.html`

- [ ] **Step 1: Fill C1–C6 accept/reject from Task 1–3 JSON**
- [ ] **Step 2: Name primary cause + one controlled fix for Task 5**
- [ ] **Step 3: Commit**

---

### Task 5: One controlled fix A/B (only after RCA pin)

**Files:**
- Create named runners under `scripts/run_pamap2_snn_diag_va_all9_*.py` **or** thin wrappers around existing tuning runners with new `EXP_ID`
- Never overwrite prior trees

- [ ] **Step 1: Implement exactly one fix chosen in COLLAPSE_ROOT_CAUSE.md** (weighting **xor** preprocess **xor** feature-norm)
- [ ] **Step 2: Smoke 5 updates on MPS**
- [ ] **Step 3: Full schedule train (budget documented in runner)**
- [ ] **Step 4: Eval walking F1 on 105 (and 102 if in eval set); gate ≥0.30 or document depth needed**
- [ ] **Step 5: Commit results JSON + note in OPEN.html**

---

## Spec coverage self-check

| Spec item | Task |
|---|---|
| Shared Conv invariant | Global + all runners use V_A |
| Collapse RCA C1–C6 | Tasks 1–4 |
| Reopen 102/109 | Task 3 |
| One controlled fix before depth | Task 5 |
| No V_B / LOSO in Step 1 | Omitted intentionally |
| Gallery + architecture links | Task 4 OPEN.html |

## Out of scope here

- V_B 2-layer full train (Step 2 plan)
- 9-fold LOSO (Step 3 plan)
