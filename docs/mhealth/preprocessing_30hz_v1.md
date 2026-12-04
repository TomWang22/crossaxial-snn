# MHEALTH preprocessing 30 Hz, implementation v1

Implemented on 12 November 2026 in `datasets/mhealth_protocol.py`. This is a
separate data-preparation path. The legacy loader, filter helpers and completed
50 Hz runs remain unchanged. This implementation does not yet provide a
LOSOCV training runner, a new architecture or recognition results at 30 Hz.

## Operation order and timing

1. Explicitly select subjects and validate each original 24-column recording.
   Accelerometer columns remain 14/15/16; labels remain column 23.
2. Resample the full finite XYZ recording in m/s², before activity filtering:
   `resample_poly(up=3, down=5, axis=0, window=('kaiser',5.0), padtype='line')`.
3. Convert to g using division by 9.80665 and store unfiltered float32 XYZ.
4. Run the existing Butterworth b/a + filtfilt helper with actual fs=30,
   order argument 4, low-pass 0.5 Hz and band-pass 0.5–12 Hz.
5. Slice on the original physical window grid, preserving both index systems.

| Quantity | Original grid | 30 Hz grid | Physical duration |
|---|---|---|---|
| Window | 500 samples | 300 samples | 10 s |
| Hop | 250 samples | 150 samples | 5 s |
| Minimum trim per end | 100 samples | 60 samples | 2 s |

Candidate source bounds are `[100+250*k,600+250*k)` with the end at most
`N-100`. Processed bounds are exactly source bounds multiplied by 3/5.
Rounding the full resampled length must never admit an extra source window.

Labels are not filtered, interpolated or resampled. Majority is counted over
the original 500 discrete labels; a retained activity 1..11 needs at least 350.
IDs 0 and 12 stay in the denominator. Class index is always activity ID minus 1.

Every call to `load_mhealth_protocol` must explicitly pass unique subject IDs.
No unselected recording is opened. Non-finite selected XYZ anywhere in the
recording causes failure before resampling, including in unfiltered mode.
Each source hash is checked before and after reading. Filtering and resampling
operate on one subject at a time. There is no fitted normalization.

The new window object explicitly distinguishes `source_start_index/end_index`
from `processed_start_index/end_index` and includes the target sample rate,
physical start/end/duration and original label fraction. The per-subject report
contains source path/hash and both original and processed lengths.

## Verification

`tests/test_mhealth_protocol.py` checks antialias rejection of a 20 Hz signal
(which would otherwise alias to 10 Hz), preservation of 3 Hz amplitude/timing,
the 11 Hz near-passband response, slow gravity, independent channels,
resampling-before-filtering order, subject isolation, boundary rounding,
source-label thresholds and adversarial labels, malformed inputs and changed
source files. A 50 Hz reference option is bitwise compared with the unchanged
legacy loader on finite synthetic recordings.

The integrated MHEALTH, shared-model, path and spike-metric run passed
**152 tests**, with the one pre-existing requires-grad scalar warning in
`tests/test_three_branch.py:93`. No long training was started.

A read-only local preflight found exactly 119 windows for fit subject 7, with
the same source keys and label fractions as the native inventory and `(300,3)`
processed arrays. All 64 files in the legacy integrity snapshot retained their
hashes. This is not a training or recognition-quality result.

Sergey's next terminal step, from the repository root:

```bash
.venv/bin/python scripts/verify_mhealth_30hz.py --subject 7
```

This loads only subject 7 (fit in proposed fold 01), verifies original/native
window identities and finite processed arrays, and writes a unique directory
under `outputs/mhealth/verification/resampling30_subject7_*`. Outputs are a JSON
report and a compressed pure walking signal example, with source/protocol/code
hashes. No marker or gain is applied, and no model is trained or scored.

After this step: implement marker configuration, define one architecture
candidate separately from the baseline, test their forward/backward/reset
behavior, profile full 300-step windows on CPU, and only then set a reviewed
training budget and proceed to independent folds. Architecture choice remains
a separate experiment; it must not be selected using held-out test scores.
