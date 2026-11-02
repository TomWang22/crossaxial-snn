# PAMAP2 methodology (Tom track)

## Dataset

- UCI PAMAP2 Physical Activity Monitoring
- Protocol sessions `subject101`–`subject109`
- Chest IMU ±16 g accelerometer columns (21–23), verified against `readme.pdf`
- Raw file units: **m/s²**; converted with `a_g = a_ms2 / 9.80665` before the encoder
- Optional sessions are **not** used in v1
- Work runs **locally** on this Mac; no cloud training

## Windows

- 10 s windows from real timestamps (~100 Hz)
- 5 s hop
- Exclude `activityID=0`
- Keep all 12 protocol activities
- Reject windows with NaN in selected XYZ, mixed labels, or incomplete duration

## Encoder

- Existing validated trajectory encoder
- `IMAGE_SIZE=224`, **`G_MAX=2.5` unchanged**
- Clip fraction at ±2.5 g recorded as a diagnostic only

## Model

- Shared `Conv2d` across XY/YZ/XZ; independent LIF states
- `n_classes=12`

## Results status

Verification artifacts (when present) live under
`outputs/pamap2/verification/`. Full training results are not claimed until
the experimental protocol is approved and a run completes.
