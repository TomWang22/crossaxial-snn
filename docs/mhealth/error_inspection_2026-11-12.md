# Original final10 cycling errors: visual inspection, 12 November 2026

Sergey ran `scripts/inspect_mhealth_errors.py` successfully. Artifacts:
`outputs/mhealth/verification/final10_errors_v1_f4du742x/`.
The completed manifest contains ten cycling → crouching errors, one correct
cycling window, and one pure correct crouching control. All twelve case artifact
hashes were read back and verified after the run. No new model prediction or
training was performed. Examples retain the original 50 Hz preprocessing and
one-pixel marker, corresponding to the model that made the errors.

## What was inspected

- `comparison_three_cases.png`, with common axis scales.
- Actual GIF frames at physical t = 0, 1, 2, 3, 5, 9.98 s for the first
  three examples, on all planes. Diagnostic contact sheets used a shared crop
  per plane and nearest-neighbour display magnification only. Source GIFs and
  model inputs were unchanged. This sampled-frame inspection is not a claim
  to have watched every animation continuously.
- The completed manifest and all twelve case artifact hashes.

Initial comparison (subject 10, original half-open row bounds):

| True → predicted | Rows | Label fraction |
|---|---|---|
| Cycling → crouching | [69600, 70100) | 1.0 |
| Cycling → cycling | [70850, 71350) | 1.0 |
| Crouching → crouching | [59600, 60100) | 1.0 |

## Observations and limits

In the plotted examples, cycling has frequent fluctuations around a relatively
stable slow orientation component. Crouching has slower, repeated changes in
the low-pass orientation component, particularly Y. These differences remain
visible in radial-log + low-pass coordinate traces. The misclassified cycling
window resembles the correct cycling window in these respects. This is a
qualitative observation on the selected comparison, not a classifier or a
measured separability result across all participants.

Individual occupancy frames are sparse points/short segments. They represent
one sample step without temporal accumulation, so they do not resemble a video
of the person or a complete trajectory drawn over ten seconds. Differences
are easier to see in the signal plots than in isolated GIF frames.

Nine of ten cycling errors have pure cycling labels; the remaining error
[69350, 69850) has fraction 0.948. Mixed-label transitions cannot explain all
ten errors. Coordinate clipping fraction is 0.0 in all twelve cases.
Reconstructed active-pixel counts match the saved prediction on every plane
of every case. GIF pixels were sampled against the serialized inputs; every
GIF has 500 frames at 40 ms, giving 20 s playback for 10 s physical data.

These checks do not establish why the trained model confused the activities.
Spatial/temporal pooling, learned features and participant dependence remain
possible avenues for investigation, not demonstrated causes. Increasing the
marker or resampling cannot yet be claimed to fix the confusion.

The proposed 30 Hz mode belongs to the new LOSOCV experiment. Old predictions
must not be assigned to resampled input as if the model had scored it.
LOSOCV and 30 Hz were unimplemented at the time of this visual inspection.
Subsequent work added a separate 30 Hz preprocessing path, documented in
`preprocessing_30hz_v1.md`; it does not change these original error artifacts.
