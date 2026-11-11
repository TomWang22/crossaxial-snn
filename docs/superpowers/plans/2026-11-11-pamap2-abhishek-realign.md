# PAMAP2 Abhishek realign — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Realign PAMAP2 mainline to Abhishek’s protocol (hand IMU, 8-class keep-list, pure windows, persistent gravity pen, optional 30 Hz) and defer 5-fold until kink gates pass.

**Architecture:** Shared-Conv cross-axial SNN unchanged in spirit; default sensor → hand `acc16`; readout K=8; encoder always emits current tip occupancy; new experiment IDs only.

**Tech Stack:** NumPy encoder, SciPy resample/filter, PyTorch/snnTorch, existing `Pamap2SensorSpec` / eligibility helpers.

**Spec:** `docs/superpowers/specs/2026-11-11-pamap2-abhishek-realign-design.md`

## Global Constraints

- Sensor default: hand / acc16 (cols 4–6); not chest.
- Classes: exactly IDs `(1,2,3,4,12,13,16,17)` — fixed-8 macro-F1.
- Windows: **pure** only (Abhishek 2026-11-11).
- Persistent pen tip in **model occupancy and GIFs**.
- Shared Conv across planes only; never three unshared Convs.
- New experiment IDs; never overwrite chest/12-class checkpoints.
- No full 5-fold / LOSO until kink gates in the spec pass.
- Do not interrupt assessment: mark chest reweight as non-mainline (stop only if Tom approves).

---

## File map

| File | Role |
|------|------|
| `src/crossaxial_snn/datasets/pamap2.py` | Default sensor → hand; export `ABHISHEK_ACTIVITY_IDS` / names (8-class) |
| `src/crossaxial_snn/encoder.py` (+ frames path) | Always emit current tip pixel each `t` |
| `src/crossaxial_snn/viz_encoder_planes.py` / GIF rebuild scripts | Persistent tip in presentation |
| `src/crossaxial_snn/resample_pamap2.py` (new) or preprocess helper | 100→30 Hz anti-aliased resample |
| `scripts/build_pamap2_eligibility_manifest_hand8_pure.py` (new) | Manifests for hand × 8-class × pure |
| `scripts/run_pamap2_snn_hand8_*` (new) | Smoke train RAW (then optional RL / 30 Hz / deep) |
| `outputs/pamap2/meetings/hand8_pure_kinkcheck/` | Gallery + OPEN for Abhishek review |
| Old all9 / Nordic-reweight docs | Banner: superseded for mainline |

---

### Task 1: Supersede old mainline + freeze disposition

**Files:**  
- Modify: `docs/superpowers/specs/2026-11-10-pamap2-all-subject-macrof1-design.md`  
- Modify: `docs/superpowers/plans/2026-11-10-pamap2-all9-macrof1-step1.md`  
- Modify: `docs/pamap2/COLLAPSE_ROOT_CAUSE.md` (short “archive / non-mainline” note)

- [ ] Add banner at top of each: **Superseded for mainline by 2026-11-11 Abhishek realign** (hand / 8-class / pure / pen / defer 5-fold). Keep body as archive.
- [ ] Record disposition of `snn_diag_va_radiallog_reweight_walk_vs_nordic`: non-mainline; ask Tom whether to SIGTERM or let finish for archive.
- [ ] Commit docs-only.

---

### Task 2: Hand IMU default + 8-class constants

**Files:**  
- Modify: `src/crossaxial_snn/datasets/pamap2.py`  
- Test: `tests/test_pamap2_hand8_constants.py` (new)

- [ ] Add `ABHISHEK_ACTIVITY_IDS = (1,2,3,4,12,13,16,17)` and name map subset.
- [ ] Change `Pamap2SensorSpec.location` default from `"chest"` → `"hand"`.
- [ ] Assert cols for hand/acc16 are `(4,5,6)`.
- [ ] Keep `PROTOCOL_ACTIVITY_IDS` (12) available as `LEGACY_PROTOCOL_12` alias or leave named clearly so old scripts don’t silently break — prefer **explicit** `activity_ids=` at call sites for new code.
- [ ] Run new unit tests; commit.

---

### Task 3: Persistent gravity pen tip in encoder

**Files:**  
- Modify: `src/crossaxial_snn/encoder.py`  
- Test: `tests/test_encoder_persistent_tip.py` (new)

- [ ] Write failing test: constant accel window (non-zero gravity-like vector) → every `t` has ≥1 event per plane at the tip pixel.
- [ ] Write failing test: moving then still → still segment keeps tip events (no blank stretch).
- [ ] Implement: after Bresenham emissions (or when zero-length), **always** emit tip at `(u_t, v_t)` for each plane (avoid double-count OK because occupancy is OR).
- [ ] Run encoder tests; commit.

---

### Task 4: Rebuild hand × 8-class pure eligibility manifest

**Files:**  
- Create: `scripts/build_pamap2_eligibility_manifest_hand8_pure.py`  
- Output: `outputs/pamap2/manifests/hand8_pure_*/`

- [ ] Load Protocol subjects 101–109 with **hand** sensor.
- [ ] Pure windows only; `allowed_activity_ids=ABHISHEK_ACTIVITY_IDS`.
- [ ] Emit per-subject counts table (n windows × class); refuse empty class globally if any of the 8 is totally missing across all subjects (warn if missing on a subject).
- [ ] Write `MANIFEST.json` + SHA; commit script + checked-in summary md under `docs/pamap2/` if outputs are gitignored.

---

### Task 5: Viz / OPEN kink-check gallery (hand, pen tip)

**Files:**  
- Reuse/adapt: `scripts/rebuild_pamap2_radiallog_bw_gifs_and_investigate.py` patterns  
- Create gallery under `outputs/pamap2/meetings/hand8_pure_kinkcheck/`

- [ ] For each of 8 activities × available subjects: B&W GIF (3px presentation dilation), mid frame, separate X/Y/Z PNGs.
- [ ] Standing/sitting/lying must show **visible tip** every frame (manual spot-check).
- [ ] `OPEN.html` + short note linking Abhishek realign spec.
- [ ] Do not block on full email zip until Tom asks.

---

### Task 6: 30 Hz resample helper

**Files:**  
- Create: `src/crossaxial_snn/resample_rate.py` (or extend preprocess)  
- Test: `tests/test_resample_30hz.py`

- [ ] Anti-aliased downsample 100→30 Hz; pure windows rebuilt at 30 Hz (T≈301 for 10 s).
- [ ] Round-trip smoke: length and no NaNs; document filter in metadata.
- [ ] Commit.

---

### Task 7: Smoke train (RAW, hand, 8-class, pure) — thin shared Conv

**Files:**  
- Create: `scripts/run_pamap2_snn_hand8_raw_smoke.py` (clone of existing runner with new constants)  
- Output: new experiment dir only

- [ ] Fit on a simple subject split (e.g. hold out 105); **do not** claim LOSO.
- [ ] Gate: walking F1 > 0 on fit and held-out; no single-class prediction mode dominating.
- [ ] If gate fails, stop and diagnose (sensor/pen/class) — **do not** start 5-fold.
- [ ] Optional follow-on smoke: radial-log A/B; 30 Hz; then deeper shared Conv — each new experiment ID.

---

### Task 8: Only after gates — draft 5-fold plan (separate doc)

- [ ] New plan file later: `docs/superpowers/plans/YYYY-MM-DD-pamap2-hand8-5fold.md`
- [ ] Not part of this implementation until Task 7 gates pass and Tom/Abhishek say go.

---

## Done when

- [ ] Spec approved by Tom  
- [ ] Tasks 1–7 complete or explicitly deferred with reason  
- [ ] Gallery shows wrist + persistent pen + 8 activities  
- [ ] Written note: **5-fold not started**
