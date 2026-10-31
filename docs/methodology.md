# Methodology

Current status, 30 October 2026. This file restates the 5 October 2026 proposal. It is not the executed Stage-A protocol. In particular, the proposal says the leak can be learned; Stage A fixed beta at 0.9 and did not learn it. The executed study is `uci_har_stage_a_subject_held_out_protocol.md`, with results in `uci_har_stage_a_completion.md` and `uci_har_stage_a_paper_draft.md`.

Source: *Cross-axial Trajectory Encoding of Accelerometer Signals for Spiking Neural Networks* (Oct 5, 2026 draft, one page). That draft may be incomplete; content below stays within what it states.

## Specified by the proposal

### Cross-axial trajectory encoder

1. Choose two accelerometer axes (e.g. X and Y) and an empty **224×224** image.
2. Map each sample \((x, y)\) to a pixel with a fixed range: **−2.5 g** and **+2.5 g** at the image edges; values outside that range are clipped to the edge. No other scaling.
3. At each time step, move a pen in a straight line from the previous pixel to the new one.
4. Every pixel on that line, **except** where the pen started, emits **one** event.
5. Repeat for planes **YZ** and **XZ** → **three** event streams.

Additional rules stated in the draft:

- The **first sample** of a window only places the pen and emits **one** event at its pixel.
- Fast movement → long line segments / many events; a still sensor → **no** events.
- The encoder has **no memory** of past events.

### SNN architecture (as stated)

- Remembering recent events is left to the **leak** of neurons in the **first layer**; the leak can be **learned**.
- A **convolutional** layer followed by **leaky spiking neurons** responds strongly to recent events (and weakly to older ones).
- Each of the three event streams feeds its own **small convolutional SNN branch** (the three planes are not aligned).
- Branch outputs are **joined**; a **final layer** predicts the activity.

### Evaluation intent (high level)

- Test on a **public activity recognition dataset**.
- Compare with **simpler spike encodings** on **accuracy** and **number of events**.

## Unresolved / not specified

The Oct 5 draft does **not** specify:

- Which public dataset (name, sensors, labels, train/test split).
- Window length, stride, sampling rate assumptions, or how windows are formed beyond “first sample of a window.”
- Rasterization / line-drawing algorithm (e.g. which discrete line rule).
- Axis-to-image-axis assignment (which accel axis maps to which image dimension per plane).
- Event representation details: timestamps, polarity, whether repeated visits to the same pixel at different times are distinct events.
- How events become tensors for the conv SNN (frames, bins, sparse tensors, time surfaces, etc.).
- Layer sizes, channel counts, kernel sizes, neuron models beyond “leaky,” loss, optimizer, or training schedule.
- Exact baseline encodings and metrics beyond accuracy and event count.
