"""Small structural checks only; no MHEALTH model training on the Mac."""

import torch
from torch.nn.functional import cross_entropy

from crossaxial_snn.mhealth_baseline_batched import MHealthBaselineBatched
from crossaxial_snn.mhealth_training import MHealthMeanXYZReadout
from crossaxial_snn.three_branch import ThreeBranchConfig


def _data(steps=11):
    generator = torch.Generator().manual_seed(71)
    frames = (torch.rand(2, steps, 3, 1, 32, 32, generator=generator) > .8).to(torch.uint8) * 2
    means = torch.tensor([[.1, -.2, .7], [-.3, .4, -.5]])
    return frames, means


def test_batched_baseline_matches_original_logits_counts_and_mean_gradient():
    torch.set_num_threads(2)
    torch.manual_seed(83)
    original = MHealthMeanXYZReadout(ThreeBranchConfig(n_classes=11, share_conv=True))
    batched = MHealthBaselineBatched(checkpoint_steps=None, collect_spike_counts=True)
    batched.load_state_dict(original.state_dict(), strict=True)
    frames, means = _data()
    labels = torch.tensor([2, 7])
    logits, counts = batched(frames, means)
    individual = [original.forward_train(*(frames[i:i+1, :, p].float() for p in range(3)),
                                         means[i:i+1]) for i in range(2)]
    reference = torch.cat([result.logits for result in individual])
    torch.testing.assert_close(logits, reference, atol=1e-6, rtol=1e-6)
    assert torch.equal(counts, torch.cat([result.spike_counts for result in individual]))
    cross_entropy(logits, labels).backward()
    cross_entropy(reference, labels).backward()
    for name, parameter in batched.named_parameters():
        torch.testing.assert_close(parameter.grad, dict(original.named_parameters())[name].grad,
                                   atol=2e-5, rtol=2e-5)


def test_baseline_checkpoint_recomputation_and_counts_do_not_change_gradients():
    torch.set_num_threads(2)
    torch.manual_seed(101)
    chunked = MHealthBaselineBatched(checkpoint_steps=25, collect_spike_counts=True)
    direct = MHealthBaselineBatched(checkpoint_steps=None, collect_spike_counts=False)
    direct.load_state_dict(chunked.state_dict())
    frames, means = _data(steps=104)  # Each 26-step temporal bin crosses a checkpoint boundary.
    a, _ = chunked(frames, means)
    b, counts = direct(frames, means)
    assert counts is None
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
    cross_entropy(a, torch.tensor([2, 7])).backward()
    cross_entropy(b, torch.tensor([2, 7])).backward()
    for name, parameter in chunked.named_parameters():
        torch.testing.assert_close(parameter.grad, dict(direct.named_parameters())[name].grad,
                                   atol=2e-5, rtol=2e-5)


def test_baseline_windows_have_independent_state_and_loading_rejects_foreign_neuron_settings():
    torch.set_num_threads(2)
    torch.manual_seed(111)
    model = MHealthBaselineBatched(checkpoint_steps=None)
    frames, means = _data()
    model.eval()
    with torch.inference_mode():
        before, _ = model(frames, means)
        model(torch.zeros_like(frames), means)
        after, _ = model(frames, means)
    assert torch.equal(before, after)
    state = model.state_dict()
    state['yz.lif.threshold'] = torch.tensor(.5)
    try:
        model.load_state_dict(state)
    except ValueError as error:
        assert 'equal plane LIF threshold' in str(error)
    else:
        raise AssertionError('Different per-plane neuron settings were silently discarded')
