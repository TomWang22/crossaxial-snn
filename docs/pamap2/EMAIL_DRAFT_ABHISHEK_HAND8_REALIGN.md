# Draft email — Abhishek hand/8-class realign (PDF)

**To:** Abhishek  
**Subject:** PAMAP2 realign update (PDF) — scores + “Raw Colab arm” clarified

**Send:**
1. Attach **`PAMAP2_hand8_realign_report.pdf`** (main report)  
   Path: `docs/pamap2/PAMAP2_hand8_realign_report.pdf`  
   (also under `outputs/pamap2/meetings/hand8_pure_realign/`)
2. Optional: `pamap2_hand8_realign_pdf_attachments.zip` (PDF + support table + X/Y/Z PNGs)
3. Optional separate: `pamap2_hand8_realign_gifs_only.zip` (GIFs only)

---

Hi Abhishek,

Thanks — switching the main report to **PDF** (HTML dropped). GIFs are in a **separate zip** if you want them.

**Performance after the update**  
There are **not yet meaningful scores** on the realigned stack (hand IMU, your 8-class keep-list, pure windows). We stopped the old chest/12-class run and only did a **3-step wiring smoke** on the new setup — that is not a trained model (macro-F1 on that smoke is ~0.02 and should be ignored).  

Legacy chest/12-class numbers (different protocol, for context only): radial-log held-out 105 ≈ **0.49** macro-F1; earlier RAW Colab on that old setup ≈ **0.67**. Those are **not** “after this update.” Next email will have fixed-8 scores after a real hand/8-class train.

**“Raw Colab arm” in plain English**  
Sorry for the jargon.  
- **Colab** = Google Colab (cloud GPU notebook).  
- **Arm** = one side of a two-way A/B (same model/schedule; one variable changes).  
- **Raw** = use accel in g as-is (no radial-log transform).  

So it only meant: “the Colab-trained copy that used raw accel,” vs the sibling copy that used radial-log. Same architecture; preprocess differed. That comparison was on the **old chest / 12-class** setup, not the new wrist / 8-class realign.

Realign itself (wrist, 8 classes, pure windows, persistent pen) is in the PDF. Still holding 5-fold until we have real scores on this stack.

Best,  
Tom
