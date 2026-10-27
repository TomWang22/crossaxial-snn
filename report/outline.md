# Report outline

Preliminary section headings. Bullets list evidence or technical explanation each section will eventually need. Source framing: Oct 5, 2026 one-page proposal draft (may be incomplete). No results or conclusions claimed here.

1. Introduction
   - Problem: accelerometer 1D axes vs SNNs / tools that expect 2D event (camera-like) input.
   - Goal: cross-axial trajectory encoding that preserves pairwise axis relationships.
   - High-level claim to evaluate later: usable for activity recognition vs simpler spike encodings (accuracy and event count).

2. Background
   - SNNs for activity recognition and per-channel spike encodings (as cited in the draft, e.g. Li et al. 2023; Loihi / delta-modulation work).
   - DVS events and time surfaces; learned leak (Fang et al. 2021); time series as images (Wang and Oates 2015) vs sparse per-sample events.
   - Gap stated in the draft: pairwise accel axes → 2D event streams for a convolutional SNN.

3. Encoding Method
   - Formalize steps 1–5: axis pairs XY/YZ/XZ, 224×224, ±2.5 g mapping with clip, straight-line pen, event rule, three streams.
   - First-sample vs subsequent samples; still vs fast motion → event density.
   - Encoder has no event memory; document open rasterization / timestamp details as needed for reproducibility.

4. SNN Architecture
   - Leak in first layer as memory of recent path; optional learned leak.
   - Three separate small conv + leaky-spiking branches (planes not aligned); join; final activity prediction.
   - Mark unspecified sizes, tensorization, and fusion as implementation choices to document once fixed.

5. Experimental Setup
   - Public activity recognition dataset (identity TBD), windows, and train/eval protocol once chosen.
   - Baselines: simpler spike encodings; metrics: accuracy and number of events.
   - Any hardware/software stack used for training and counting events.

6. Results
   - Will need comparative accuracy vs the chosen simpler encodings (no numbers yet).
   - Will need event-count comparisons (volume / sparsity of the three streams vs baselines).
   - Optional supporting plots of trajectories or event density once experiments exist.

7. Discussion
   - Interpret accuracy–event tradeoffs in light of keeping cross-axis structure.
   - Relate first-layer leak behavior to time-surface-like emphasis on recent events (conceptual, per draft).
   - Discuss failure modes (clipping, still periods, plane misalignment) without inventing findings.

8. Limitations
   - One-page draft leaves dataset, windowing, and many SNN hyperparameters unspecified.
   - Fixed ±2.5 g / 224×224 and straight-line rasterization choices may not generalize.
   - Three unaligned planes and separate branches: fusion and sync remain design risks.

9. Conclusion
   - Restate method and evaluation goals (not claims of superiority until results exist).
   - Summarize what was measured (accuracy, event counts) and what remains open.
   - Point to next steps once experiments and unresolved implementation questions are closed.
