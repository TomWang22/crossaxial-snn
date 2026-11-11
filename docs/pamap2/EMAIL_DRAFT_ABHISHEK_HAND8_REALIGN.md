# Draft email — Abhishek hand/8-class realign update

**To:** Abhishek  
**Subject:** PAMAP2 realign — wrist IMU, persistent pen, 8-class, pure windows (pre–5-fold)

**Send:** attach `pamap2_abhishek_hand8_realign_bundle.zip` and paste body below.

---

Hi Abhishek,

Following up on your notes — we realigned the PAMAP2 mainline before any 5-fold.

Status vs your asks
1) Wrist IMU — done. Default is now hand ±16 g (cols 4–6), matching your extractor.
2) Disappearing “dot” — fixed. Encoder keeps a persistent pen tip at the gravity-inclusive coordinate every sample (including still). Standing/sitting/lying GIFs now stay lit (lit_frac = 1.0).
3) “Sealed V_A” — that was only our label for the old frozen 1-layer shared-Conv chest run. Not used as the goal architecture going forward.
4) Multiple conv layers — agreed; multi-layer shared Conv is next after this input stack is stable. Not claiming results from depth yet.
5) “Raw Colab arm” — earlier matched CUDA run with raw_xyz (no radial-log) vs radial-log; preprocess A/B only.
6) Classes — realigned to your activity_keep (8): lying, sitting, standing, walking, ascending stairs, descending stairs, vacuum cleaning, ironing. Dropped run / Nordic / cycle / rope from mainline.
7) Encoder pseudocode — in the previous reply; still accurate, with the persistent-tip fix added.
8) 30 Hz — resample helper is in place; full 30 Hz + deeper-Conv train is next on this realigned stack.
Windows — pure 10 s windows only, as you confirmed. Manifest: 1869 pure hand windows across subjects 101–108 (subject 109 has no keep-list activities in Protocol for this cut).

Honest caveat: under pure windows + hand IMU, walking support is scarce (hand NaNs wipe many 10 s pure walks; e.g. s105 walk = 3 vs ~29 on chest). Still using pure as you asked; flagging so we can revisit hop/rate or majority windows later if needed.

Attachments (zip)
- OPEN.html — hand × 8-class realign gallery
- attachments/gifs/ — one B&W plane GIF (+ mid) per activity on s105
- attachments/axes_standing/ and axes_walking/ — separate X/Y/Z accel charts
- HAND8_PURE_SUPPORT_TABLE.md — per-subject × class counts
- design note — locked realign spec

Not starting 5-fold yet. Next: longer RAW hand/8-class smoke → 30 Hz → multi-layer shared Conv → then 5-fold if this stack looks stable.

Best,  
Tom
