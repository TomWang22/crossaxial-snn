# Training-forward design

Current status, 30 October 2026. This note records the training-forward checks, including the synthetic `T=8` and `T=10` cases. Those lengths are design checks in this file. They are not the training length of Stage A, which used the released 128-sample windows for subjects 2–29. Subject 30 remains sealed. See `uci_har_stage_a_subject_held_out_protocol.md`, `uci_har_stage_a_completion.md`, and `uci_har_stage_a_paper_draft.md`.

Status: implemented and checked. The training path matched the diagnostic
forward on the gates below. It is the path to use for a later training
pilot. It is not a trained model, and scale 4 was not selected.

Source read for the design: `docs/research_proposal.pdf` (one page, 5 Oct
2026) and `docs/methodology.md`.

## 1. Requirements versus provisional choices

The PDF’s encoding steps are fixed. A few event details are fixed by the
existing encoder contract and are not sentences in the PDF. The network
widths below are provisional.

| Item | October 5 PDF | Fixed here anyway | Provisional code, not a PDF requirement |
| --- | --- | --- | --- |
| Planes | XY, YZ, and XZ, one stream each | Same | — |
| Grid | 224×224 | Same | — |
| Coordinates | −2.5 g and +2.5 g at the edges; clip; no other scaling | Same. These are acceleration samples, not positions or velocities | — |
| First sample | Places the pen and emits one event at that pixel | Same, once per plane, per window | — |
| Later samples | Straight line from the previous pixel to the new one | Bresenham in the current encoder | The line algorithm is not named in the PDF |
| Events on a line | Every pixel except the start emits one event | Same | — |
| Still sensor | No events | Same | — |
| Encoder memory | No memory of past events | Only the previous projected pixel, for the next line. No time surface | — |
| Timestamps | Not stated | Sample index inside the window | — |
| Revisiting a pixel | Not stated | A later visit is a new event | — |
| How events become tensors | Not stated | Current contract: binary occupancy on that sample index | Dense float frames are a code choice |
| SNN | A convolutional layer and leaky spiking neurons | Same role | snnTorch `Leaky`, subtract reset, `reset_delay=True` |
| Branches | One small conv SNN branch per stream, because the planes are not aligned | Separate weights and membranes | Kernel 5, stride 4, padding 2, 8 channels, bias off |
| Leak | The first layer remembers by leak, and the leak can be learned | Capability stays available | β = 0.9 and `learn_beta=False` are defaults, not a selected timescale |
| Join and head | Branch outputs are joined; a final layer predicts the activity | Join, then a linear head | 4×4 spike-sum pool, 4 temporal bins, cross-entropy |
| Threshold and gain | Not stated | — | θ = 1; input scale 4 is a diagnostic, not an approved gain |
| Data and metrics | A public activity dataset; compare with simpler spike encodings on accuracy and event count | UCI HAR total acceleration in g, released 128-sample windows, for the current pilot | LOSOCV, the donor 70/30 split, and the delta baseline are not in the PDF and are not part of this design |
| Training mechanics | Not stated | — | Dense PyTorch tensors, full spike and membrane stacks, Adam |

Subjects 1 and 30 stay sealed. This design does not read them and does not
choose θ, gain, initialization, or `learn_beta` from the six diagnostic
windows.

## 2. What the current forward stores

`PlaneConvLIF.forward` runs `T` steps. At step `t`, with bias off:

```
R[t] = 1{U[t-1] > θ}
U[t] = β U[t-1] + I[t] − R[t] θ
S[t] = 1{U[t] > θ}
I[t] = Conv(X[t])
```

`U[-1] = 0` at the start of each `forward`. The caller passes that zero
tensor, which overwrites `snn.Leaky`’s `self.mem`. Windows do not share a
membrane. Inside the window the membrane tensor is the same Python object
the next step reads, so the graph is connected through time. There is no
`detach` on that path.

The classification head uses only the temporal bins. Bin `i` sums pooled
spikes on `[⌊iT/4⌋, ⌊(i+1)T/4⌋)`. For `T=128` those ranges are `[0,32)`,
`[32,64)`, `[64,96)`, and `[96,128)`. The bins are flattened to `F=1536`
and a linear layer produces logits.

| Tensor | Shape at B=1, T=128 | Float32 bytes | Role |
| --- | --- | --- | --- |
| Occupancy, three planes | `(1, 128, 1, 224, 224)` each | 77,070,336 together | Conv input. Autograd keeps it if each step’s convolution saves its input |
| One conv map | `(1, 8, 56, 56)` | 100,352 | Current, spike, or membrane at one step |
| Spikes and membranes, returned | `(1, 3, 128, 8, 56, 56)` each, two tensors | 77,070,336 | Diagnostics and tests. The loss does not read them |
| One branch’s bins | `(1, 4, 8, 4, 4)` | 2,048 | Head input |
| Three branches’ bins | `(1, 3, 4, 8, 4, 4)` | 6,144 | Joined features, `F=1536` |
| Logits | `(1, 6)` for the UCI head | 24 | Loss |
| Live membrane, three branches | three `(1, 8, 56, 56)` | 301,056 | State carried to the next step only |

The returned spike and membrane stacks are a storage choice. The loss path
is bins → features → logits. Per-plane spike counts are the sums of those
bins, because every spike is pooled once and every timestep falls in one
bin. A diagnostic mode can still count spikes while the full maps are not
returned. Returning the maps is what the feasibility probe used.

Autograd, for the current snnTorch `Leaky` and `Conv2d`, still has to
remember the recurrence until `backward` runs. `Conv2d` saves its input.
The spike surrogate saves the membrane it thresholds. Those saved tensors
are not removed by deleting the Python list after `torch.stack`. This
design does not pretend otherwise.

The measured batch-1 backward on subject 2’s walking window peaked at
423,301,120 bytes. Counted occupancy plus traces are 154,140,672 bytes.
The high-water mark rose only about 0.5 MiB during the forward and
backward, after the dense frames already existed. That measurement is one
window, one process, scale 1, no optimizer step.

## 3. Proposed training forward

Add a second path on the same modules. Keep the current `forward` as the
reference. Do not change the encoder, the occupancy contract, the conv
weights, β, θ, or the bin edges.

For each branch, start from `U = 0`. For `t = 0 … T−1`:

1. Read `X[t]`, shape `(B, 1, 224, 224)`.
2. `I[t] = Conv(X[t])`, shape `(B, 8, 56, 56)`.
3. `S[t], U[t] = Leaky(I[t], U[t-1])`.
4. Pool `S[t]` to `(B, 8, 4, 4)` with the existing `spike_sum_pool`.
5. Add that pool into bin `i` where `⌊iT/4⌋ ≤ t < ⌊(i+1)T/4⌋`.
6. Add `S[t].sum()` into a per-plane spike count.
7. Do not append `S[t]` or `U[t]` to a list and do not stack them.

After the loop, concatenate the three bin tensors to `(B, 1536)` and apply
the same linear layer. Return logits, features, bins, and the three spike
counts. Do not return the `(B, 3, T, 8, 56, 56)` traces.

The membrane passed into step 0 is a new zero tensor, every call. The
module attribute `self.mem` may still hold the last step after the call.
The next call must overwrite it with zeros before the first update. A test
has to run two windows in one process, because a single window cannot show
a stale `self.mem`.

This is output-storage optimization. The conv still runs 128 times per
branch. MAC count stays `3 × 128 × 627,200`. The returned trace volume
drops by 77,070,336 bytes. The bin tensor is 6,144 bytes. Whether process
RSS falls by 73.5 MiB is not known until the benchmark. The phase-B
measurement says the dense frames, not the backward itself, set the
high-water mark, so the wall-clock time may stay near 3.4 s forward and
5.5 s backward.

### What this is not

| Technique | What it does | Equivalent to this full window? |
| --- | --- | --- |
| Output-storage path above | Same recurrence and same bin sums. Drops the returned stacks | Yes, if the tests below pass |
| Activation checkpointing | Forgets some saved tensors and recomputes them on the way back | Gradients can match. Compute goes up. Not part of the first patch |
| Chunked backpropagation | Checkpoints `U` at chunk edges and recomputes inside the chunk, with the graph still tied across chunks | Gradients can match a full window. Not the first patch |
| Truncated BPTT | Detaches `U` at a chunk edge, including `Leaky.detach_hidden` | No. Steps before the detach do not train later bins. Do not describe it as the same training problem |

### Sparse events and Conv2d

The encoder can stay sparse. `Conv2d` cannot. Its input at step `t` is the
dense occupancy frame, the OR of events whose sample index is `t`.

A practical streaming step builds that one frame from the events at index
`t`, runs the conv, and drops the Python reference. One float32 frame is
200,704 bytes; three planes are 602,112 bytes. That matches the current
contract and does not move timestamps.

By the end of the window, convolution backward still holds each step’s
input unless checkpointing is added. The calculated saved-input total
remains 77,070,336 bytes. Streaming avoids a second preallocated copy. It
does not make the convolution sparse.

A true sparse convolution would be a new kernel. It would have to match
dense `Conv2d` on these binary frames, including padding, stride 4, and
groups. That is a separate project and is not required for the first
equivalence result.

## 4. Equivalence tests

Same weights, same frames, same seed, same loss. The reference is the
current `forward`. No optimizer step. No subject 1 or 30.

Gates:

| Check | Gate |
| --- | --- |
| Per-plane spike counts | Exact integer match with `spikes.sum` on the reference |
| Bin tensor | `torch.equal` with the reference bins |
| Logits | Max absolute difference ≤ `1e-5` |
| Conv-weight gradients | Max absolute difference ≤ `1e-5`, all finite |
| β gradient when `learn_beta=True` | Same bound, on a model whose conv and readout weights were copied from the fixed-β pair |
| Membrane reset | Window B’s bins match a freshly constructed copy that saw only window B, after window A ran in the same process |
| `T=128` backward | One training-subject window, loss finite, gradients finite, parameters unchanged |

The `1e-5` bound is a float32 gate for the same operations in the same
order, not a tuned accuracy. Bin sums are integer-valued and should match
exactly. A miss fails the design. The bound is not relaxed to make a miss
pass.

Cases, all CPU:

1. `T=8`, the existing synthetic length, 4 bins of width 2.
2. `T=10`, 4 bins, so the edges are not `t // (T/4)`. The edges are
   `[0,2)`, `[2,5)`, `[5,7)`, `[7,10)`.
3. Two windows back to back, for the reset check.
4. `learn_beta=True` on a small `T`, then once at `T=128` if the small
   case matches.
5. The subject-2 walking window, loader row 7431, shape `(128, 3)`, total
   acceleration in g. Donor directory happens to be `test`. The subject is
   a training subject. Do not swap in subject 1 or 30.

## 5. Benchmark

Two fresh processes, same machine, same window as item 5, seed 0, batch 1,
scale 1, six-class cross-entropy, zero optimizer steps.

Record, separately from the 154,140,672-byte estimate:

- `getrusage.ru_maxrss` before the forward and after the backward
- `mach_task_basic_info.resident_size_max` at the end
- forward seconds and backward seconds

Do not fork `ps` during the convolution. That aborted an earlier run.

Report both processes. A lower RSS or a shorter time is a measurement.
It becomes an equivalence claim only after section 4 passes in that same
build.

## 6. Implementation order, after approval

1. Add the training forward beside the current one. Do not delete the
   diagnostic return and do not change defaults.
2. Pass the small-`T` tests, including `T=10`, reset, and `learn_beta`.
3. Pass the single `T=128` backward on the subject-2 window.
4. Run the fresh-process benchmark.
5. Stop. Do not train the 9,569-window pool, do not start LOSOCV, and do
   not adopt scale 4.

If the benchmark shows RSS almost unchanged and time still about 9 seconds,
the sequential dense conv is the bottleneck. Changing stride, channels, or
the loss is a different decision. Truncated BPTT is not the substitute.

## 7. Measured results, 27 Oct 2026

The diagnostic `forward` is unchanged. `forward_train` pools inside the
timestep loop and returns bins, features, logits, and detached per-plane
spike counts. Bin sums use `torch.stack(...).sum`, not in-place addition.
The membrane is a fresh zero at the start of every call. Defaults are
unchanged.

Focused tests in `tests/test_train_forward.py` passed:

- `T=8` and `T=10` bin tensors are `torch.equal`, including the unequal
  `T=10` widths.
- Features and logits differ by at most `1e-5`. The observed difference
  on those tests was exact equality.
- Per-plane spike counts match exactly.
- A point-current model with diagnostic occupancy scale 4 spikes and
  gives a nonzero classifier-weight gradient. That scale is the existing
  probe, not a selected gain.
- Convolution-weight, classifier-weight, classifier-bias, and learnable-beta
  gradients are finite and within `1e-5`. Input gradients at the first
  timestep are nonzero and match, so the window is not truncated.
- A second window on the same module matches a freshly constructed module.

The full suite then reported 77 passed tests.

One comparison process then ran both paths on subject 2, WALKING, loader
row 7431, total acceleration in g, batch 1, six-class head, seed 0, input
scale 1, zero optimizer steps. Subjects 1 and 30 were not loaded into that
window. Bins and spike counts were `torch.equal`. Feature, logit, and
parameter-gradient maximum absolute differences were `0.0`. Losses were
both `1.7748181819915771`. Forward spike counts were 0, 3, and 0 on XY,
YZ, and XZ. Every gradient was finite.

Fresh-process benchmark, same window, same interpreter, run one after the
other. Timing is `time.perf_counter` around the forward and then the
backward. Memory method is the string stored in the JSON: macOS
`ru_maxrss` in bytes, `mach` `resident_size_max`, and a 0.1 s `task_info`
sample of current resident size during the pass, with no `ps` fork.
Counted tensor bytes stay `154140672` and are not the RSS.

| Path | Forward (s) | Backward (s) | `ru_maxrss` before | `ru_maxrss` after | Sampled RSS peak | `resident_size_max` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | 1.348 | 1.090 | 485715968 | 497127424 | 492544000 | 497127424 |
| Optimized | 0.250 | 0.182 | 483299328 | 511995904 | 511901696 | 511995904 |

Environment: macOS 26.5.1, CPython 3.11.11, the x86_64 interpreter under
Rosetta, PyTorch 2.2.2, 12 threads. Both losses were
`1.7748181819915771`. Parameters were unchanged. Gradients were finite.

The optimized process is faster on this window. Its peak RSS is higher by
14868480 bytes. The dense occupancy frames are built before the timed
forward in both processes, so the high-water mark is already about 460 MiB
before either pass. Not returning the 73.5 MiB trace stacks did not lower
process RSS: the autograd graph still retains the convolution inputs and
the membrane recurrence, and the optimized pass allocates the pooled maps
as separate tensors. The speed difference is the avoided stack and the
smaller backward, not a reduction in convolution MACs.

A later pilot should call `forward_train` for training steps and keep
`forward` for diagnostics. This measurement is one nearly silent window.
It does not make a 9,569-window epoch a small job, and it does not select
a gain. At the measured 0.432 s of forward plus backward, a pass over
9,569 windows would be about 1.1 hours if every window matched this one.
That product was not measured. The remaining bottleneck is 128 sequential
dense convolutions per branch. Checkpointing and a sparse convolution
remain later decisions. Truncated BPTT was not used.
