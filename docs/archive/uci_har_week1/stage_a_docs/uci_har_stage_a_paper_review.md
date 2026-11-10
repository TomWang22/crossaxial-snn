# Review of the Stage-A manuscript

Status: documentation checkpoint, 30 October 2026. It does not change a
score, a checkpoint, or the campaign lock. Subject 30 was not opened.
The numerical check read score JSON and the campaign manifest for
subjects 2–29 only.

## Documentation-status checkpoint

Historical sentences were left in place and labeled with a dated note.
The notes point to the Stage-A protocol, the completion record, this
manuscript, and the unresolved subject-30 plan.

| Location | Historical statement retained | How it was labeled |
| --- | --- | --- |
| `README.md` | Activity-recognition results are not implemented, and the one-split pilot has not been run | Dated note: that paragraph is the earlier repository description |
| `docs/design_decisions.md` | Real-data training is not implemented; the pilot has not been run; short `T=8` is the feasible example | Dated note: those sentences describe the earlier design stage |
| `docs/uci_har_pilot.md` | The plan has not been executed; the only training length executed is `T=8`; subject 30 is the pilot test subject | Dated note: this one-split plan was not the study that was run; Stage A used 128-sample windows and left subject 30 sealed |
| `docs/uci_har_recognition_design.md` | Representative fit, subject-1 validation, and LOSOCV have not been executed; step 5 scores subject 30 in its fold | Dated note: subject-1 validation was later completed outside Stage A; the subject-30 fold was not executed |
| `docs/uci_har_subject_level_evaluation_plan.md` | Nothing in this note has been run; subject 30 is scored in the fold where it is held out | Dated note: that proposal was not adopted |
| `docs/training_forward_design.md` | Synthetic checks at `T=8` and `T=10` | Dated note: those lengths are design checks, not the Stage-A window length |
| `docs/methodology.md` | Proposal restatement, including a learnable leak | Dated note: this file is the proposal, and Stage A fixed beta at 0.9 |
| `docs/uci_har_stage_a_completion.md` | Status line still says draft for review | Dated pointer to the manuscript; the numerical body was not rewritten |

The earlier outline `docs/uci_har_paper_outline.md` stays untracked. It
is a historical draft, and this checkpoint does not commit it.

## Manuscript readiness

The manuscript has an abstract, an executable method, the evaluation
protocol, a concise main-results table, a 28-subject appendix, nine
figure references, the weak classes SITTING, STANDING, and
WALKING_UPSTAIRS, adverse subjects 14 and 28, limitations, and a
conclusion that does not claim a sealed final test. It is ready for
advisor reading. It is not ready for submission until the bibliography
below is completed from external sources and the advisor decides what,
if anything, happens to subject 30.

## Advisor checklist

- Decide whether subject 30 is scored at all.
- If it is scored, name the training roster, calibration roster, gain,
  threshold, and step budget before any subject-30 sample is read.
- Decide whether a dependence-aware interval is wanted. This manuscript
  does not report a p-value or a confidence interval.
- Decide whether a learnable leak is a future experiment. Stage A did
  not train beta.
- Complete the bibliography from the unresolved proposal links and from
  the names-file citation recorded in `docs/uci_har_pilot.md`.
- Resolve the license tension between the dataset zip README and the
  archive page before any redistribution. This checkpoint does not
  resolve it.

The manuscript is `docs/uci_har_stage_a_paper_draft.md`.

## Numerical checks

The 30 October 2026 recheck read the campaign manifest and the 28 pairs
of score files. Every completed fold has status complete, 1,968
optimizer updates, and zero score-time optimizer updates. Each inner
calibration run updates 24 windows, and the inner score subject is not
among those updates. Calibration rosters match the five-highest-id
rule. Delta gain 4 at 0.05 g was selected on all 28 folds. Trajectory
gain 4 was selected on 24 folds, and trajectory gain 2 on subjects 25,
26, 27, and 29. The saved encoded-subject sets are subjects 2–29.
Subjects 1 and 30 are absent. Every headline below, and every appendix
accuracy and macro-F1, is present in the manuscript and matches an
unweighted mean or the stored subject record.

- Trajectory accuracy 0.48878559404047695.
- Delta accuracy 0.3622990057189105.
- Trajectory macro-F1 0.4484064075301526.
- Delta macro-F1 0.24606455658851178.
- Trajectory raw events per window 807.5335419403864.
- Delta raw events per window 78.95289159964196.
- Paired accuracy mean, trajectory minus delta, 0.1264865883215664.
- Paired raw-event mean 728.5806503407445.
- SNN output spikes per window 271.5836717877393 and 49.19150579098262,
  from `neural_snn_spike_count` divided by the subject’s window count,
  then averaged with equal subject weight.
- Class recalls match Figure 9 and the saved confusion diagonals.
  Each class used 28 subject recalls.
- Appendix A reproduces the stored per-subject accuracy, macro-F1, and
  window count. Subjects 14 and 28 remain the only accuracy reversals.
  Subjects 9, 12, and 21 remain the near ties named in the completion
  note.
- Illustration-window counts 1369 and 144 were not recomputed from
  acceleration in this pass. They were checked in the committed figure
  audit against row 7431 and are unchanged in the draft.

No campaign total of time-indexed occupied cells, and no campaign total
of gain-scaled amplitudes, is stored in the score files. Those totals
were omitted. Hardware energy remains unmeasured.

The fold total of 1,968 optimizer updates is the protocol sum
`360 + 1,080 + 264 + 264`. The 360 and 1,080 terms are
`3 × 5 × 24` and `9 × 5 × 24`: separate inner-subject training runs of
24 updates, not one continuous training job. Each scored representative
model receives 264 updates. The second draft states that distinction.
The code constants are `INNER_FIT_STEPS`, `REPRESENTATIVE_FIT_STEPS`,
and `FOLD_OPTIMIZER_STEPS` in `src/crossaxial_snn/uci_har_stage_a.py`.

## Wording corrections

- The introduction no longer says that simpler encoders always discard
  axis relationships. It attributes the proposal’s “spike train on each
  axis” sentence to the proposal, then Section 4 states what the
  implemented delta rule encodes and what it does not.
- Accuracy claims are tied to the executed Stage-A protocol.
- The event-count comparison is described as an observed tradeoff. It
  is not described as a causal effect of geometry or as measured energy
  savings.
- The draft says Stage A is not conventional leave-one-subject-out and
  not a sealed final test. It does not call the result statistically
  significant.
- Learnable beta is described as a proposal possibility that was not
  exercised. The executed setting is fixed beta 0.9.
- The 28-subject numerical table moved to Appendix A. The main results
  table keeps the four equal-subject means and names what each count
  is.

## Descriptive statistics added

Computed from the 28 paired subject records. Differences are trajectory
minus delta. Quartiles use NumPy linear quantiles. The standard
deviation uses divisor 27. Exact equality was the tie rule.

| Quantity | Accuracy difference | Macro-F1 difference | Raw-event ratio |
| --- | --- | --- | --- |
| Median | 0.1193121887801408 | 0.18317936849243838 | 10.188951107571413 |
| Sample SD | 0.09434003493489929 | 0.09135721082290624 | 0.44844524965839283 |
| IQR | 0.14700212375058375 | 0.14521886650849 | 0.547397959779321 |
| Minimum | −0.031413612565445004 (subject 28) | 0.04234524220289504 (subject 28) | 9.416376110673715 (subject 24) |
| Maximum | 0.30194805194805197 (subject 7) | 0.40139391553936266 (subject 19) | 11.114271282589268 (subject 22) |

Accuracy: trajectory higher on 26 subjects, delta higher on 2
(subjects 14 and 28), ties 0. Macro-F1: trajectory higher on all 28
subjects, ties 0. Every raw-event ratio is greater than 1. The
equal-subject mean of the ratios is 10.215952439773313, which is not
the ratio of the two mean event rates.

## References

Verified only as text present in repository files or as URI strings
stored in `docs/research_proposal.pdf`. None of the external pages was
fetched for this review.

Recorded in `docs/uci_har_pilot.md`, and still needing a check against
the dataset names file before submission:

- UCI HAR dataset 240, version 1.0.
- Archive page URL recorded there.
- DOI `https://doi.org/10.24432/C54S4K`.
- Citation string “Anguita, Ghio, Oneto, Parra, and Reyes-Ortiz, ESANN
  2013”.

Recorded in `docs/design_decisions.md` and `pyproject.toml`:

- snnTorch `Leaky` documentation URL on the stable Read the Docs host.
- Dependency name `snntorch`, without a version pin or a software
  citation.

Unresolved. The proposal PDF contains these URIs, and its text names
Li et al. (2023), a Loihi delta-modulation study, HATS, Fang et al.
(2021), and Wang and Oates (2015). Full author lists, venues, and years
were not completed from the PDF text and were not invented.

- `https://doi.org/10.3389/fnins.2023.1233037`
- `https://ar5iv.labs.arxiv.org/html/2308.00787`
- `https://publications.ait.ac.at/en/publications/a-128x128-120db-15%C2%B5s-latency-asynchronous-temporal-contrast-visio/`
- `https://arxiv.org/pdf/1904.08405`
- `https://openaccess.thecvf.com/content_cvpr_2018/papers/Sironi_HATS_Histograms_of_CVPR_2018_paper.pdf`
- `https://openaccess.thecvf.com/content/ICCV2021/html/Fang_Incorporating_Learnable_Membrane_Time_Constant_To_Enhance_Learning_of_Spiking_ICCV_2021_paper.html`
- `https://arxiv.org/abs/1506.00327`

## Limitations that still need advisor review

- Whether the descriptive paired summaries are enough, given dependent
  folds and unequal search budgets, or whether a dependence-aware
  analysis should be designed before any interval is reported.
- Whether subject 30 will be scored at all, and under which roster,
  gain, and step budget. This note does not choose.
- Whether a learnable leak is a future experiment. Stage A did not
  train beta.
- The missing representative-fit loss curves.
- The missing occupied-cell and gain-amplitude campaign totals.
- The absence of a hardware energy measurement.
- Which of the proposal’s related-work links should become citations
  after external verification.
- The UCI HAR license tension recorded elsewhere in the repository,
  between the zip README and the archive page. This review did not
  resolve it and did not redistribute the archive.

## Figures and evidence

The nine committed figures were not regenerated and were not found to
contradict the draft. Figure 4’s dashed curve is unique spatial pixels,
not time-indexed occupancy. Figure 6 states fixed beta. Figure 7 keeps
subjects 14 and 28. Figure 9 keeps SITTING, STANDING, and
WALKING_UPSTAIRS visible, with the unrounded means in the table.
No score file, checkpoint, manifest, journal, authorization, or
`campaign.lock` was edited.
