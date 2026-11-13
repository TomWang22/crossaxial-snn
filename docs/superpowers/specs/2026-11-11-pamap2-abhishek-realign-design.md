# PAMAP2 Abhishek realign — locked design

**Date:** 2026-11-11  
**Status:** approved + implemented for realign gallery/smoke (2026-11-11); 5-fold still deferred  
**Supersedes (mainline):** `2026-11-10-pamap2-all-subject-macrof1-design.md` and Step-1 all9 / Nordic-reweight / early 5-fold path  
**Keeps as archive only:** prior chest × 12-class × radial-log collapse RCA (useful history; not the new training target)

**Abhishek lock (2026-11-11):** “Sounds good. You can use **pure windows** for now.” Plus prior Q&A: wrist IMU, persistent gravity pen, multi-layer Conv later, 30 Hz OK, stabilize this stack **before** 5-fold.

---

## 1. Why the plan changes

The previous mainline optimized the wrong problem relative to Abhishek’s extractor:

| Axis | What we were doing | What Abhishek wants |
|------|--------------------|---------------------|
| IMU | **Chest** cols 21–23 | **Hand / wrist** cols **4–6** (`acc16`) |
| Classes | Fixed **12** (incl. run / Nordic / cycle / rope) | **`activity_keep = [1,2,3,4,12,13,16,17]`** (8 classes) |
| Windows | Pure-label (our choice) | **Pure windows confirmed** (not his >70% majority) |
| Viz / occupancy | Still samples → blank frames (“dot disappears”) | **Persistent pen** at gravity-inclusive coordinate every `t` |
| Rate | 100 Hz, T=1001 / 10 s | Allow **30 Hz** resample to cut train time / allow deeper Conv |
| Depth | Freeze 1-layer V_A; defer V_B | Multi-layer shared Conv is expected — **after** input realign |
| Eval | Push toward 5-fold / LOSO soon | **No full 5-fold until realign stack is stable** |

Chest × 12-class Nordic collapse RCA remains valid as forensic notes, but **reweight-on-that-stack is not the path forward**.

---

## 2. Locked protocol (new mainline)

### 2.1 Sensor

- Default: `Pamap2SensorSpec(location="hand", stream="acc16")` → columns **4,5,6**.
- Units: convert m/s² → g before encoder (unchanged).
- Chest/ankle: ablation only; not default.

### 2.2 Classes (K=8)

IDs and names (Abhishek `activity_keep`):

| ID | Name |
|---:|------|
| 1 | lying |
| 2 | sitting |
| 3 | standing |
| 4 | walking |
| 12 | ascending_stairs |
| 13 | descending_stairs |
| 16 | vacuum_cleaning |
| 17 | ironing |

**Out of mainline for now:** running (5), cycling (6), Nordic_walking (7), rope_jumping (24), and other PAMAP2 IDs.

Readout: `Linear(…, 8)`. Macro-F1 = **fixed-8** with `zero_division=0`.

### 2.3 Windows

- **Pure windows only** (100% single activity ID inside the window) — Abhishek-approved for now.
- Duration: **10 s** at the working sample rate.
- Do **not** use >70% majority labeling until he asks to revisit.

### 2.4 Sample rate

- Native PAMAP2: 100 Hz.
- Mainline train rate: **30 Hz** (anti-aliased `resample_poly` from native 100 Hz) — Abhishek guidance; experiment id `snn_hand8_raw_train_30hz`.
- 100 Hz arm archived under `snn_hand8_raw_train/` (too slow: T=1001 ≈ 90 s/step on MPS).
- Document exact filter + rate in every experiment JSON; never silent.

### 2.5 Preprocess

- First smoke on corrected stack: **`raw_xyz`** (gravity retained) vs optional **`radiallog_with_gravity`** as a named A/B — do not assume radial-log wins.
- Prior evidence: radial-log amplified gait collapse on the old 12-class chest stack; re-check after wrist + 8-class + pen tip.

---

## 3. Encoder / viz fix (persistent pen)

### 3.1 Bug (current)

Bresenham emits **no events** on zero-length pixel moves; GIFs show **current-segment only** → still frames look empty.

### 3.2 Required behavior

At every sample `t`, for each plane, occupancy includes the **current tip pixel** mapped from gravity-inclusive accel (always), plus Bresenham stroke pixels when the tip moves.

- Viz and model occupancy must both obey this (not viz-only makeup).
- Trail accumulation (OR over history) stays **off** unless separately approved.

---

## 4. Architecture

### 4.1 Invariants (unchanged)

- **One shared Conv weight** across XY/YZ/XZ (never three unshared Convs).
- Independent LIF state per plane.
- New ideas → **new experiment ID**; never overwrite prior chest/12-class checkpoints.

### 4.2 Depth schedule

| Stage | Stack | When |
|-------|--------|------|
| **Smoke / realign** | Thin shared Conv (1 layer OK) | After hand + 8-class + pen + rate locked |
| **Main capacity** | **Multi-layer shared Conv (V_B+)** | After smoke looks sane on wrist/8-class |
| **5-fold / LOSO** | Winning preprocess + depth | **Only after** realign gates below are closed |

“Sealed V_A” language = archive label for the old 1-layer chest runs, not the new goal architecture.

---

## 5. Success gates (before 5-fold)

Ordered; do not skip ahead:

1. **Loader:** hand IMU pure windows for 8 classes; manifest counts published per subject.
2. **Pen tip:** no blank still frames on standing/sitting/lying GIFs; tip sits on gravity locus.
3. **Encode smoke:** RAW (and optional RL) occupancy stats on hand × 8-class look non-degenerate.
4. **Short train smoke** (not full LOSO): fixed-8 macro-F1 on a held-out subject **moves off collapse** (no single-class dump); walking F1 **> 0** on fit and held-out smoke.
5. **30 Hz + deeper shared Conv** smoke beats or matches 100 Hz thin stack on cost-adjusted quality.
6. **Only then** write the 5-fold / LOSO plan under the locked sensor/class/rate/depth.

Interim claim language: “hand IMU, 8-class, pure windows, realign” — **not** “LOSO > 0.70” until step 6.

Gallery / experiment naming: `hand8_pure_realign`, `snn_hand8_raw_smoke`.

---

## 6. Explicit non-goals (this revision)

- Do **not** continue optimizing chest × 12-class Nordic reweight as mainline.
- Do **not** launch full 5-fold / 9-fold LOSO in this revision.
- Do **not** reopen majority-label windows unless Abhishek asks.
- Do **not** drop pure-window rule to chase sample count.

---

## 7. Artifact disposition

| Artifact | Disposition |
|----------|-------------|
| Chest × 12-class radial-log gallery / email bundle | Keep as historical update already sent |
| `snn_diag_va_radiallog_reweight_walk_vs_nordic` | **Non-mainline**; stop or let finish for archive only — do not gate next work on it |
| New dirs | `…/hand_8class_pure_…` experiment + meeting gallery names |

---

## 8. Open questions (only if blocking)

None blocking for plan approval. Optional later: hop length at 30 Hz; whether smoke held-out stays 105.
