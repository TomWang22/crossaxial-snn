# MHEALTH methodology (Sergey track)

The raw baseline follows the sensor selection, window grid and label policy
in Abhishek's `mhealth_extraction.py`, sent on 2 November 2026. Tom confirmed
retaining this dataset-specific label policy in the coordination reply.

- Read the original 24-column `.log` files separately for each participant.
- Right-lower-arm XYZ uses original zero-based columns 14, 15, 16. Activity
  is column 23. No timestamp column is inserted by this loader.
- Convert m/s² to g with division by 9.80665. Preserve gravity and values
  outside the encoder bounds. The shared encoder handles ±2.5 g clipping.
- Native sample rate is 50 Hz. Trim 100 samples (2 s) at each file end,
  matching the advisor's extraction grid even for this raw baseline.
- Take half-open windows `[100 + 250*k, 100 + 250*k + 500)` while the end
  is at most `n_rows - 100`. Each window represents 500/50 = 10 s; the
  first-to-last sample span is 499/50 = 9.98 s. Never stitch across files
  or removed activity segments.
- Retain activity IDs 1..11 when the winning label occupies at least 350
  of the 500 rows. Map activity ID to class index with `activity_id - 1`.
  Labels 0 and 12 remain in the denominator and may occur in the minority
  of accepted windows. Windows dominated by either are excluded. The
  advisor's code does not explain the exclusion of Jumping (activity 12).
- Reject a window containing any non-finite selected XYZ. Reject invalid
  files with non-finite, fractional or out-of-range activity IDs. Unlike
  the supplied extractor, this loader never interpolates activity labels
  or sensor rows. The ten local files had no non-finite values at audit.

This loader returns raw float32 acceleration arrays `(500, 3)` by default.
With `filter_signals=True`, it additionally returns separate `bandpass_g`
and `lowpass_g` float64 arrays `(500, 3)` for the same windows. The adapted
filter functions in `datasets/mhealth_signal_processing.py` preserve the
functions from Abhishek's 4 November email attachment. The module records
the source SHA-256. Filter settings are low-pass 0.5 Hz, band-pass 0.5-12 Hz,
and SciPy Butterworth order argument 4. Both use b/a coefficients followed
by `filtfilt(axis=0)` with default padding, providing zero-phase offline
forward/backward filtering. For band-pass, order 4 produces an eighth-order
transfer function per pass. Forward/backward filtering squares the magnitude
response. These order conventions should be kept explicit.

Filter each full participant recording separately before the 100-sample
edge trim. In filtered mode, non-finite selected XYZ anywhere in a recording
raise an error to avoid contamination of the entire filtfilt output. Raw
mode continues to reject only affected windows. The low-pass stream is a
slow component containing orientation/gravity and potentially slow motion.
The band-pass and low-pass streams do not exactly reconstruct raw input,
since high frequencies are removed. The filter verification arrays keep
these components separate. Input gain 2.0
is a model-input setting after binary occupancy generation; it must not
scale raw acceleration before trajectory mapping.

`radial_log_with_gravity` implements the partial coordinate transform from
Abhishek's 2 November email. For each band-pass vector v, compute
r = ||v|| and q = clip(log1p(10*r)/log1p(50), 0, 1). The output is
q*v/r + lowpass, with the direction set to zero for r <= 1e-8. The radial
term is normalized; the combined coordinates are the advisor's numerical
encoding convention, not a calibrated acceleration measurement. Small
magnitudes can increase numerically. No additional min/max normalization
or high-frequency component is added. This differs from other generic
log-scaling helpers in the utility attachment.

`scripts/verify_mhealth_radiallog.py` applies this transform to the saved
pure walking window, then uses the existing fixed ±2.5 coordinate bounds
and Bresenham event encoder. This reuses the shared SNN input mapping;
the partial email's image-rendering function was not supplied. Gain 2 is
applied after binary rasterization. The new archive stores model-input
values 0/2 compactly as uint8, to be cast to float32 at the model boundary.
Its GIF is read back from those arrays with mode='exact'. Playback is
25 fps, so the 50 Hz window plays at half speed. The script reports input
activity as nonzero pixel counts divided by 10 s; gain does not double
these counts. Internal LIF activity is not measured by this script.

The loader does not assign roles. `configs/mhealth/development_v1.json`
fixes the working split before fitting: participants 1..8 fit, 9 development,
10 final test. This split was selected locally for MHEALTH; it is not a set
of participant IDs copied from PAMAP2. All windows of a participant remain
in one role. Existing all-participant inventories/filter checks are data
preparation diagnostics, with no recognition metrics or parameter tuning.
The pilot loads only participant 1. Development/final participants are not
loaded by the pilot. Full LOSO has not been agreed or run.

The four-step pilot uses a fresh shared-weight 11-class SNN, seed 0, CPU
threads 2 and Adam lr=0.001. The optimizer settings are a starting choice
for profiling, not a selected optimum. It reuses the generic `_fit_window`
from the archived UCI training module; only that window-update/finite-gradient/
hidden-state-cleanup mechanism is reused, with MHEALTH data, labels, gain
and model configuration. No UCI/PAMAP2 selection or fitting runner is called.
Input encodings are created one at a time. Full within-window BPTT and
independent per-window LIF resets are preserved. Time and memory are
reported for feasibility, and four different windows need not show
monotonically decreasing loss. No macro-F1 is reported from this pilot.

Exclusive track locations:

- Raw: `data/raw/mhealth/`
- Config: `configs/mhealth/`
- Docs: `docs/mhealth/`
- Outputs: `outputs/mhealth/{verification,experiments}/`

The intended design **imports** the shared package (does not copy it):

- trajectory encoder (`G_MAX=2.5`)
- occupancy framing
- shared-Conv three-plane SNN
- spike metrics and three-panel GIF tools
- `crossaxial_snn.paths` for output isolation from PAMAP2 / UCI

See `configs/mhealth/scaffold.yaml`, `src/crossaxial_snn/datasets/mhealth.py`,
`scripts/mhealth_status.py --inventory` and results.md for verified counts.
Run `python scripts/verify_mhealth_preprocessing.py` to compare filtered and
raw window selection for all ten participants and save a walking example.
