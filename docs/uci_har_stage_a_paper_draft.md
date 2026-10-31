# Cross-axial trajectory encoding of accelerometer signals for a convolutional spiking network

Status: reviewed manuscript, 30 October 2026. This file reports the frozen
28-fold Stage-A evaluation. It does not start a new experiment, change a
score, or choose an operating point. Subject 30 was not encoded, fitted,
or scored. The 5 October 2026 proposal cited below is a project document,
not an independent peer-reviewed source for these results.

## 1. Abstract

The 5 October 2026 proposal asks whether pairs of accelerometer axes can
be drawn as event images for a convolutional spiking network. The study
that was run implements that idea on official UCI HAR total-acceleration
windows and compares it with a separate per-axis delta encoder. Under
the executed Stage-A protocol, with equal weight on held-out subjects
2–29, trajectory encoding achieved higher mean accuracy,
0.48878559404047695, than the delta encoder, 0.3622990057189105. Mean
macro-F1 was 0.4484064075301526 and 0.24606455658851178. Mean raw
encoder events per window were 807.5335419403864 and 78.95289159964196.
The equal-subject mean of the paired accuracy difference, trajectory
minus delta, was 0.1264865883215664. The comparison demonstrates an
observed recognition-versus-event-count tradeoff. It does not establish
a causal effect of geometry alone, and it does not establish measured
hardware energy savings. Delta accuracy was higher for subjects 14 and
28. Those subjects remain in the mean. The leak was fixed at beta 0.9
and was not learned. Stage A is a development subject-held-out study.
It is not conventional 30-fold leave-one-subject-out, and it is not a
sealed final test. Subject 30 remains sealed.

## 2. Introduction and research motivation

An accelerometer reports three channels. Convolutional and event-camera
spiking tools are usually built for a two-dimensional event image. The
5 October 2026 proposal, `docs/research_proposal.pdf`, is the project
document for this study and is not peer-reviewed evidence for the
measurements below. It suggests drawing
each pair of axes as a pen path so that the joint change of those two
axes becomes a set of pixel events. The proposal names three planes,
XY, YZ, and XZ, a 224 by 224 image with edges at −2.5 g and +2.5 g, a
first sample that only places the pen, and later straight-line steps
that emit every pixel except the start. It asks for a comparison of
accuracy and event count against simpler spike encodings. It also says
that the leak can be learned.

That page does not specify the rounding rule, the raster algorithm, a
dense occupancy frame, a gain, a delta threshold, four temporal bins,
or the UCI HAR subject protocol. Those are implementation choices. The
executed network uses fixed beta 0.9 with `learn_beta=False`. The
learnable leak named in the proposal was not exercised.

The proposal’s phrase for the simpler alternative is a spike train on
each axis, treating the axes separately. This paper does not treat that
phrase as a claim about every published encoder. Section 4 states what
the implemented delta baseline encodes and what it leaves out. The
source-linked method note is `docs/uci_har_stage_a_method_audit.md`.

## 3. Cross-axial trajectory encoding

A window is 128 samples of total acceleration in g,

```text
g[t] = (g_x[t], g_y[t], g_z[t]),    t = 0, ..., 127,
```

at 50 Hz. Plotted time in seconds is `t / 50`. The event field `t` is
the sample index. The window duration is 2.56 s, so the last sample is
at 2.54 s.

The executed map in `src/crossaxial_snn/encoder.py` is

```text
u(g) = clip(rint((clip(g, -2.5, 2.5) + 2.5) / 5.0 * 223), 0, 223).
```

`rint` is round-half-to-even. −2.5 g maps to 0, 0 g produces 111.5 and
maps to 112, and +2.5 g maps to 223. The input −1.9955156950672646 g
evaluates to 22.5 and maps to 22. Adding one half and taking the floor
maps that same input to 23. Values outside ±2.5 g clip to the edge
pixels.

Planes are emitted in this order. The first axis is the column and the
second is the row.

| Plane | Id | Column | Row |
| --- | --- | --- | --- |
| XY | 0 | X | Y |
| YZ | 1 | Y | Z |
| XZ | 2 | X | Z |

Occupancy is stored at `frame[t, 0, row, column]`. Row 0 is the top of
that array.

At `t = 0`, each plane emits one event at the mapped pixel. For
`t = 1, ..., 127`, Bresenham’s line from the previous pixel to the
current pixel is emitted without its start pixel, and the event time is
the destination sample. A stationary step has a one-point segment and
emits nothing. A later revisit of a pixel emits a new raw event.

Several quantities must stay separate.

- A raw emitted encoder event is one record in the sparse event array,
  before occupancy.
- A time-indexed occupied input cell is one `(t, plane, row, column)`
  location that is on after binary OR. Repeated raw events at that same
  location become one cell.
- The gain multiplies those binary cells afterward. A gain of 4 turns
  an occupied cell into amplitude 4. The score files do not store a
  campaign sum of those amplitudes.
- An SNN output spike is a detached Leaky spike inside a convolutional
  branch. It is stored as `snn_spike_count`, separate from the raw
  event total.
- Hardware energy was not measured. None of the counts above is a
  joule measurement.

Figures 1–4 use one illustration window: subject 2, loader row 7431,
activity WALKING, donor partition `test`, the earliest WALKING window
of subject 2 in loader order. It is not a score. It emits 523 XY, 397
YZ, and 449 XZ events, 1369 raw trajectory events.

![Figure 1. Subject 2, row 7431. Total acceleration in g versus time in seconds. This is the continuous input.](figures/figure_01_window_acceleration.png)

![Figure 2. The same samples as continuous XY, YZ, and XZ curves. The top row keeps the ±2.5 g encoder domain. The bottom row is a display zoom only.](figures/figure_02_continuous_phase_space.png)

![Figure 3. Time-collapsed 224 by 224 rasters. Gray cells are binary occupancy. Orange rings are the 128 mapped samples. Row 0 is at the top. The lower row only changes the displayed limits.](figures/figure_03_rasterized_planes.png)

![Figure 4. Time-resolved raw events. The solid curve sums raw events. The dashed curve counts distinct spatial pixels visited on that plane. It is not a count of unique time-indexed occupancy cells.](figures/figure_04_trajectory_time.png)

## 4. Delta-spike baseline

`encode_delta_window` is not the trajectory encoder and does not draw a
joint path.

Sample 0 emits nothing. For each later sample and each axis, one ON
event is emitted when the absolute adjacent difference in g is greater
than or equal to the threshold. A smaller step is silent. The column is
`u(g)` of the current sample on that axis, so the event carries the
current acceleration level of that one axis. The row is fixed at pixel
112, so the row does not carry a second axis. Plane ids 0, 1, and 2 are
the X, Y, and Z streams.

What this baseline encodes is the time of a large enough per-axis
change and the mapped level of that axis at the current sample. What it
does not encode is the paired coordinate `(X, Y)`, `(Y, Z)`, or
`(X, Z)`, and it does not emit the pixels of a line between samples.
Two axes can both emit at the same sample, but those are two events on
two streams, not one point in a coordinate plane.

The Stage-A delta search uses gains 1, 2, and 4 with thresholds 0.05,
0.1, and 0.2 g. Every completed fold selected gain 4 at 0.05 g.
Figure 5 uses that stored threshold on the illustration window. It is
not a new selection. The window emits 66 X, 47 Y, and 31 Z events, 144
raw delta events. Sample 0 is silent, and every emitted row is 112.
Occupancy and gain then follow the same downstream rules as the
trajectory path, on this different event list.

![Figure 5. Delta ON events at fixed row 112, and the raw event totals of the two encoders on the same window, counted before occupancy.](figures/figure_05_delta_time.png)

## 5. Three-branch convolutional SNN

The proposal requires one convolutional spiking branch per plane,
unshared across planes, with the branch outputs joined and a final
activity prediction. The executed module is `CrossAxialThreeBranch`.
Stage A builds `ThreeBranchConfig(n_classes=6, learn_beta=False,
bias=False)`.

The remaining settings are implementation choices, not sentences of the
one-page proposal. Each branch is a Conv2d layer plus an snnTorch
`Leaky` neuron. Beta is fixed at 0.9. Threshold is 1. Reset is
subtract. The kernel is 5, the stride is 4, the padding is 2, and there
are 8 output channels. Spikes are reduced by a 4 by 4 spatial spike sum
and by four temporal bins. The bins concatenate to 1536 features and a
linear layer maps them to six logits. The class index is
`activity_id - 1`. The prediction is `argmax(logits) + 1`.

`learn_beta=False` keeps beta at 0.9. The model did not learn beta.

Each window starts the membrane at zero and carries it across the
timesteps of that window. Outer scoring uses `eval` under `no_grad` and
takes zero optimizer steps. The integer `snn_spike_count` sums detached
Leaky spikes across the three branches.

![Figure 6. The executed path: occupancy and gain, three Conv2d branches with unshared weights and Leaky neurons, spatial spike-sum pooling, four temporal bins, and six logits. This is a diagram of the code, not a scored forward pass.](figures/figure_06_snn_diagram.png)

## 6. Dataset, partitions, calibration, training, and evaluation

The input is official UCI HAR total acceleration, read by
`src/crossaxial_snn/uci_har.py` from `total_acc` only. Body
acceleration and gyroscope channels are not encoder inputs. Each window
has 128 samples. Consecutive official windows overlap by 50%. That
overlap is construction history of the released windows. A window is
not an independent trial.

The repository record of the dataset release is in
`docs/uci_har_pilot.md`. This draft does not re-fetch that page.
Section 13 lists which bibliographic fields are repository records and
which remain unverified.

Roles in the executed study:

- Subject 1 is completed validation. Its score is outside the Stage-A
  mean, and this draft does not retune from it.
- Subjects 2–29 are the Stage-A outer subjects. Each is held out once.
- Subject 30 is sealed. The Stage-A protocol does not define how it
  would be scored.

For outer subject `h`, the pool is subjects 2–29 without `h`.
Calibration is the five highest remaining ids. The representative fit
is the other 22 people. For `h` in 2–24, calibration is 25–29. When
`h` is 25–29, subject 24 enters calibration and the fit group is 2–23.
Each fold trains on 27 other people from 2–29, not on the other 29
people in the archive. This is the labeled departure from conventional
leave-one-subject-out.

Calibration and the representative fit are separate training runs.

- An inner calibration fold trains on the other four calibration
  subjects and scores the remaining one. That inner score subject
  receives no parameter update. Each inner fit uses the one earliest
  loader-order window of each activity, so `4 × 6 × 1 = 24` optimizer
  updates.
- Trajectory calibration repeats that inner fit for 3 gains and 5 inner
  folds: `3 × 5 × 24 = 360` updates, across 15 separate runs.
- Delta calibration repeats it for 9 gain-and-threshold pairs and 5
  inner folds: `9 × 5 × 24 = 1,080` updates, across 45 separate runs.
- The selected trajectory candidate is then fit again, from seed 0, on
  the 22-subject roster. That representative model receives at most
  `22 × 6 × 2 = 264` optimizer updates. The selected delta candidate
  receives its own 264 updates. These two fits are not continuations of
  the inner runs.
- Outer scoring of subject `h` takes zero optimizer steps.

A completed fold therefore records
`360 + 1,080 + 264 + 264 = 1,968` optimizer updates. That total counts
every calibration run and both representative fits. It is not the
number of updates applied to one scored model. The scored trajectory
model and the scored delta model each receive 264 updates. Twenty-eight
completed folds record `28 × 1,968 = 55,104` optimizer updates in the
same summed sense. The searches are unequal: the delta list is three
times the trajectory list. The comparison does not claim matched tuning
effort.

Eligibility requires a finite loss and a nonzero SNN spike count on
every inner subject. The winner is the lowest unweighted mean
cross-entropy, with a 1e-5 earlier-candidate tie. Seed 0 starts each
inner fit and each representative fit. The optimizer is Adam with
learning rate 0.001, betas `(0.9, 0.999)`, and zero weight decay.
Representative-fit losses were not recorded.

All 28 outer folds are complete. Both `n_accuracy` and `n_macro_f1`
are 28 of 28. Each subject has weight 1. Windows are not pooled.
Delta gain 4 at 0.05 g was selected on every completed fold.
Trajectory gain 4 was selected on 24 folds. Trajectory gain 2 was
selected on subjects 25, 26, 27, and 29.

## 7. Results

Under the executed Stage-A protocol, trajectory encoding achieved
higher equal-subject mean accuracy and higher equal-subject mean
macro-F1 than the delta encoder. The means below were recomputed from
the saved score JSON as an unweighted sum divided by 28.

| Quantity | Trajectory | Delta | What the number counts |
| --- | --- | --- | --- |
| Accuracy | 0.48878559404047695 | 0.3622990057189105 | Fraction of held-out windows whose predicted activity id matches the label, then averaged across 28 subjects |
| Macro-F1 | 0.4484064075301526 | 0.24606455658851178 | Unweighted mean of six class F1 scores within a subject, then averaged across 28 subjects |
| Raw events per window | 807.5335419403864 | 78.95289159964196 | Sparse encoder records before occupancy, averaged within a subject, then across subjects |
| SNN output spikes per window | 271.5836717877393 | 49.19150579098262 | Detached Leaky spikes, stored separately from raw events |

The equal-subject mean of trajectory minus delta raw events per window
is 728.5806503407445. Time-indexed occupied cells and gain-scaled
amplitudes are defined in Section 3. The score files do not store a
subject-level total of either one, so this draft does not report those
totals. Hardware energy was not measured.

The per-subject accuracy and macro-F1 values are in Appendix A.
Figure 7 plots accuracy for every held-out subject.

![Figure 7. Stage-A accuracy, one point per held-out subject. Subjects 14 and 28 are marked because delta accuracy is higher there.](figures/figure_07_paired_accuracy.png)

## 8. Paired subject-level description

The unit is the held-out subject. There are 28 pairs. A paired
difference is the trajectory value minus the delta value for that same
subject. Windows inside a subject overlap by 50% and are not
independent observations. Across folds, a person can be in the fit set
of one fold and the calibration set of another, so the 28 outcomes are
dependent. The delta search also had more candidates, and four folds
selected a different trajectory gain. This section therefore reports
descriptions of the 28 saved pairs. It does not report a p-value, a
confidence interval, or a claim of statistical significance.

Quartiles use NumPy’s linear quantile on the 28 subject differences.
With 28 values, that median equals the average of the 14th and 15th
ordered differences. The standard deviation uses divisor `n − 1 = 27`.
The interquartile range is the linear 75th percentile minus the linear
25th percentile. A tie would be exact equality of the two stored
subject values. None occurred.

| Paired difference, trajectory minus delta | Mean | Median | Sample SD | IQR | Minimum | Maximum |
| --- | --- | --- | --- | --- | --- | --- |
| Accuracy | 0.1264865883215664 | 0.1193121887801408 | 0.09434003493489929 | 0.14700212375058375 | −0.031413612565445004 | 0.30194805194805197 |
| Macro-F1 | 0.2023418509416409 | 0.18317936849243838 | 0.09135721082290624 | 0.14521886650849 | 0.04234524220289504 | 0.40139391553936266 |

Trajectory accuracy is higher for 26 subjects. Delta accuracy is higher
for 2 subjects, 14 and 28. There is no accuracy tie. The smallest
accuracy difference is subject 28, −0.031413612565445004. The largest
is subject 7, 0.30194805194805197. Subject 14’s accuracy difference is
−0.02786377708978327, on 323 windows: trajectory accuracy
0.34055727554179566 and delta accuracy 0.3684210526315789. Subject 28,
on 382 windows, has trajectory accuracy 0.36387434554973824 and delta
accuracy 0.39528795811518325. Near ties that remain in the mean are
subject 9, gap 0.00694444444444442, subject 12, gap 0.015625, and
subject 21, gap 0.004901960784313764.

Trajectory macro-F1 is higher for all 28 subjects, including 14 and 28.
The smallest macro-F1 difference is subject 28, 0.04234524220289504.
The largest is subject 19, 0.40139391553936266. An accuracy reversal
on subjects 14 and 28 therefore does not reverse macro-F1.

The per-subject raw-event ratio is that subject’s trajectory events per
window divided by its delta events per window. Every ratio is greater
than 1. Across the 28 subjects the ratio has minimum
9.416376110673715 (subject 24), linear median 10.188951107571413,
maximum 11.114271282589268 (subject 22), sample standard deviation
0.44844524965839283, and linear interquartile range
0.547397959779321. The equal-subject mean of the ratios is
10.215952439773313. That mean of ratios is not the ratio of the two
campaign means.

## 9. Class-specific failures

Recall for one subject and one class is the saved confusion diagonal
divided by that row’s support. The class figure is the unweighted mean
of the 28 subject recalls. Every subject contributed a recall for every
class.

| Activity | Trajectory recall | Delta recall |
| --- | --- | --- |
| WALKING | 0.45380196371981996 | 0.4088579188839013 |
| WALKING_UPSTAIRS | 0.33367591324276163 | 0.07977531597481573 |
| WALKING_DOWNSTAIRS | 0.8560108379402999 | 0.7173202815162375 |
| SITTING | 0.11883909867989684 | 0.0013636363636363635 |
| STANDING | 0.5120940076420081 | 0.0012232351957176312 |
| LAYING | 0.7047261914172943 | 0.9771999779817827 |

WALKING_DOWNSTAIRS is the strongest trajectory class. LAYING is the
strongest delta class. SITTING is weak for both encoders. Delta recall
for SITTING and for STANDING is near zero. WALKING_UPSTAIRS is the weak
locomotion class, and it is weaker for delta than for the trajectory
encoder. These sentences describe the saved counts. They are not a
reason to change the frozen encoders or the selection rule.

![Figure 9. Equal-subject mean recall. The table under the bars repeats the unrounded means. SITTING, STANDING, and WALKING_UPSTAIRS are the weak classes.](figures/figure_09_class_recall.png)

## 10. Recognition and raw event count

Figure 8 plots, for each subject, the raw events per window and that
subject’s accuracy against that rate. The comparison demonstrates an
observed recognition-versus-event-count tradeoff: the trajectory
encoder emits more raw events on every subject and has the higher
equal-subject accuracy and macro-F1. The scatter does not establish a
causal effect of geometry alone. The two encoders also differ in event
placement, gain selection, and the number of calibration candidates.
The scatter does not establish measured hardware energy savings.

The illustration window agrees in kind with the campaign gap, and only
in kind: 1369 raw trajectory events and 144 raw delta events on the
same samples. That window is not one of the 28 subject means. SNN
output spikes per window, reported in Section 7, are lower than the raw
event rates and are still not an energy measurement.

![Figure 8. Equal-subject raw event rates and a descriptive accuracy comparison. The rate is a raw encoder count, not an occupancy count, a gain-scaled amplitude, or an SNN spike count.](figures/figure_08_events_and_accuracy.png)

## 11. Limitations and threats to validity

- Official windows overlap by 50%. The subject is the unit used here.
  A window-level test would treat overlapping windows as independent
  observations. This draft does not report one.
- Training and calibration rosters overlap across folds. The 28 paired
  differences are dependent. A confidence interval that assumed 28
  independent subjects would not match that design. This draft does not
  report one.
- The delta candidate list is three times the trajectory list. Extra
  search can favor delta. The observed trajectory advantage remains
  after that larger search, which makes the advantage harder to
  attribute to search effort alone, and still does not isolate geometry
  from the other implementation differences.
- The accuracy mean mixes trajectory gain 4 with trajectory gain 2 on
  subjects 25, 26, 27, and 29.
- Subject results vary. Subjects 14 and 28 favor delta on accuracy.
  Subjects 9, 12, and 21 are near ties. All of them stay in the mean.
- Representative-fit losses were not recorded.
- Beta was fixed. The proposal’s learnable leak was not implemented.
- Occupied-cell totals and gain-scaled amplitude totals were not stored
  as campaign summaries.
- No physical energy was measured.
- Stage A does not estimate subject 1 and does not estimate subject 30.

## 12. Conclusion

Under the executed Stage-A protocol, the trajectory encoder had higher
equal-subject mean accuracy and macro-F1 than the implemented per-axis
delta encoder, and it emitted more raw events on every held-out
subject. The advantage is not uniform. Delta accuracy is higher for
subjects 14 and 28, while trajectory macro-F1 stays higher for every
subject, including those two. SITTING is weak for both methods. Delta
recall of SITTING and STANDING is near zero, and WALKING_UPSTAIRS is
weak, especially for delta.

These statements belong to the development subject-held-out design.
They are not a conventional leave-one-subject-out result, not an
independent external-test result, and not a measured energy result.
The leak was fixed at beta 0.9. Subject 30 remains sealed. A later
protocol would have to name, before any subject-30 sample is read,
whether that subject is scored, which people are used for training and
calibration, which gain and threshold are allowed, and which step
budget applies. This draft does not choose those values.

## 13. Figures, captions, and sources

Regenerate the nine figures from the repository root with

```text
PYTHONPATH=src python docs/figures/make_stage_a_figures.py
```

The script copies subject 2, row 7431, and reads the saved score JSON
for subjects 2–29. It does not train or rescore. Captions are in
`docs/figures/captions.md`.

| Figure | File | Role in this draft |
| --- | --- | --- |
| 1 | `docs/figures/figure_01_window_acceleration.png` | Continuous input, g versus seconds |
| 2 | `docs/figures/figure_02_continuous_phase_space.png` | Continuous planes; full domain and a labeled display zoom |
| 3 | `docs/figures/figure_03_rasterized_planes.png` | Time-collapsed rasters, row 0 at the top |
| 4 | `docs/figures/figure_04_trajectory_time.png` | Time-resolved raw events versus unique spatial pixels |
| 5 | `docs/figures/figure_05_delta_time.png` | Delta events at row 112 and the two raw totals |
| 6 | `docs/figures/figure_06_snn_diagram.png` | Executed network diagram, fixed beta |
| 7 | `docs/figures/figure_07_paired_accuracy.png` | All 28 subject accuracies, including 14 and 28 |
| 8 | `docs/figures/figure_08_events_and_accuracy.png` | Descriptive event-count comparison |
| 9 | `docs/figures/figure_09_class_recall.png` | Class recall, including the weak classes |

Sources for the method and the numbers:

- `docs/research_proposal.pdf`, 5 October 2026, for the conceptual
  proposal.
- `src/crossaxial_snn/encoder.py`, `delta_encoding.py`,
  `events_to_frames.py`, and `three_branch.py`, for the executed
  encoder and network.
- `docs/uci_har_stage_a_subject_held_out_protocol.md` and
  `src/crossaxial_snn/uci_har_stage_a.py`, for the 24-step inner fits,
  the 264-step representative fits, and the 1,968-step fold total.
- `outputs/results/stage_a/fold_XX/{trajectory,delta}_score.json` for
  subjects 2–29, for every reported accuracy, macro-F1, raw-event
  total, spike total, and confusion count.

### Bibliographic records and open checks

Repository file `docs/uci_har_pilot.md` records the UCI HAR release as
dataset 240, version 1.0, names the page
`https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones`,
records DOI `https://doi.org/10.24432/C54S4K`, and records the citation
string “Anguita, Ghio, Oneto, Parra, and Reyes-Ortiz, ESANN 2013” as
what the dataset names file requires. This review did not re-fetch
that page. Those fields should be checked against the names file before
a submitted manuscript treats them as verified.

`docs/design_decisions.md` points at the snnTorch `Leaky` documentation
URL `https://snntorch.readthedocs.io/en/stable/snn.neurons_leaky.html`
and describes subtract reset with `reset_delay=True`. `pyproject.toml`
lists the optional dependency name `snntorch`. A version pin and a
software citation were not found in those files.

The proposal PDF stores these links beside its related-work
paragraphs. This draft does not convert them into bibliographic
records, because the PDF text does not supply a complete author list,
venue, and year for each one.

- `https://doi.org/10.3389/fnins.2023.1233037`
- `https://ar5iv.labs.arxiv.org/html/2308.00787`
- `https://publications.ait.ac.at/en/publications/a-128x128-120db-15%C2%B5s-latency-asynchronous-temporal-contrast-visio/`
- `https://arxiv.org/pdf/1904.08405`
- `https://openaccess.thecvf.com/content_cvpr_2018/papers/Sironi_HATS_Histograms_of_CVPR_2018_paper.pdf`
- `https://openaccess.thecvf.com/content/ICCV2021/html/Fang_Incorporating_Learnable_Membrane_Time_Constant_To_Enhance_Learning_of_Spiking_ICCV_2021_paper.html`
- `https://arxiv.org/abs/1506.00327`

The decoded proposal text names Li et al. (2023), a Loihi
delta-modulation study, DVS time surfaces including HATS, Fang et al.
(2021), and Wang and Oates (2015). Matching those names to the links
above, and completing any missing authors or venues, is left for
external verification.

## Appendix A. Per-subject accuracy and macro-F1

Each row is one held-out subject. `n` is the number of scored windows.
Both methods use that same `n`. Accuracy and macro-F1 are the values
stored in the score files.

| Subject | n | Trajectory accuracy | Delta accuracy | Trajectory macro-F1 | Delta macro-F1 |
| --- | --- | --- | --- | --- | --- |
| 2 | 302 | 0.5728476821192053 | 0.38079470198675497 | 0.5517479646520852 | 0.2682723943096083 |
| 3 | 341 | 0.6304985337243402 | 0.41642228739002934 | 0.5703064875176024 | 0.2996779692866753 |
| 4 | 317 | 0.5078864353312302 | 0.3312302839116719 | 0.4291001771489576 | 0.2080774319095969 |
| 5 | 302 | 0.4470198675496689 | 0.3344370860927152 | 0.3589598229331819 | 0.18875386603043864 |
| 6 | 325 | 0.5692307692307692 | 0.3507692307692308 | 0.5263233509549065 | 0.2316348415169449 |
| 7 | 308 | 0.6753246753246753 | 0.37337662337662336 | 0.6273776831505246 | 0.28047668308874735 |
| 8 | 281 | 0.5551601423487544 | 0.35587188612099646 | 0.5278892335074432 | 0.23204830727690992 |
| 9 | 288 | 0.3298611111111111 | 0.3229166666666667 | 0.27875490009691367 | 0.18121702259305303 |
| 10 | 294 | 0.36054421768707484 | 0.32653061224489793 | 0.34062683910385066 | 0.17931896228519906 |
| 11 | 316 | 0.6613924050632911 | 0.4208860759493671 | 0.6321578284052181 | 0.3149012521358538 |
| 12 | 320 | 0.36875 | 0.353125 | 0.35601226285814297 | 0.2604641376322792 |
| 13 | 327 | 0.5412844036697247 | 0.40978593272171254 | 0.520820119774768 | 0.31789609828972387 |
| 14 | 323 | 0.34055727554179566 | 0.3684210526315789 | 0.3592568280620542 | 0.244832995121971 |
| 15 | 328 | 0.4695121951219512 | 0.4054878048780488 | 0.4403653683767725 | 0.27532487815572987 |
| 16 | 366 | 0.40437158469945356 | 0.3442622950819672 | 0.41873888767634976 | 0.2635146166516395 |
| 17 | 368 | 0.5380434782608695 | 0.3451086956521739 | 0.5319783595306772 | 0.24328910194634576 |
| 18 | 364 | 0.4642857142857143 | 0.34065934065934067 | 0.44600111173026297 | 0.24984833164812945 |
| 19 | 360 | 0.6527777777777778 | 0.36944444444444446 | 0.6522659521035119 | 0.25087203656414925 |
| 20 | 354 | 0.5819209039548022 | 0.3361581920903955 | 0.4974537284442742 | 0.2331306191687871 |
| 21 | 408 | 0.3700980392156863 | 0.36519607843137253 | 0.3315265940125769 | 0.24519887152255346 |
| 22 | 321 | 0.4672897196261682 | 0.35202492211838005 | 0.4396640506823278 | 0.2405549041321955 |
| 23 | 372 | 0.5725806451612904 | 0.3575268817204301 | 0.5215855185024741 | 0.21496430442979397 |
| 24 | 381 | 0.5039370078740157 | 0.3805774278215223 | 0.435013275400803 | 0.2649123536766364 |
| 25 | 409 | 0.4474327628361858 | 0.34963325183374083 | 0.3784485232932398 | 0.23236592495281383 |
| 26 | 392 | 0.4362244897959184 | 0.34183673469387754 | 0.3830378126573779 | 0.2218257973957666 |
| 27 | 376 | 0.4521276595744681 | 0.35904255319148937 | 0.3705825178838304 | 0.2505898103273063 |
| 28 | 382 | 0.36387434554973824 | 0.39528795811518325 | 0.32222726561078374 | 0.2798820234078887 |
| 29 | 344 | 0.4011627906976744 | 0.35755813953488375 | 0.3071569467733634 | 0.21596204902159347 |
