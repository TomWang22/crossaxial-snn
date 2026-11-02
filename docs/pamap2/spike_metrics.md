# PAMAP2 internal spike metrics

All rates below count **LIF output spikes** from the shared-Conv three-plane
network. They never count logits, linear readout activations, or encoder
events.

## Definitions

| Name | Formula / rule |
|------|----------------|
| Spike count per timestep | Sum of LIF spikes over neurons in XY, YZ, XZ, or all three, at model step `t` |
| Total network spikes / s | `total_spikes / duration_s` for the analysis interval |
| Mean firing rate per neuron (Hz) | `total_spikes / (n_neurons × duration_s)` |
| 10 s per-input-window rate | Same formulas over one accepted window (~10 s real duration); `n_neurons` is the LIF map size for that stream (or all streams) |
| Moving 10 s rate | `moving_spike_rate` over a longer spike-count series with configurable hop |

Time interval: `duration_s = n_timesteps / sample_rate_hz` (nominal 100 Hz for PAMAP2). Neuron count for one plane at default stride-4 maps is `C × 56 × 56` with `C=8`.

## Membrane state

Each window forward (including streaming verification) **resets** LIF membranes
at the first timestep. Therefore:

- Per-window spike rates are **reset-state** rates.
- Concatenating independently reset windows does **not** yield a continuous-state spike train.
- Moving 10 s rates are continuous-state only if the underlying spike series was produced without per-window resets.

## Separated input metrics

Encoder raw-event counts and occupied-cell counts are recorded separately
under an `input` key; they are not LIF rates.
