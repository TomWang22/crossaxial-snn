"""Tiny synthetic equivalence checks; these do not train on MHEALTH data."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("snntorch")

from crossaxial_snn.mhealth_vision import MHealthSpikingVision
from crossaxial_snn.mhealth_vision_batched import MHealthSpikingVisionBatched


@pytest.fixture(autouse=True)
def few_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def inputs(batch=3, steps=12, height=32, width=32):
    generator = torch.Generator().manual_seed(912)
    frames = torch.randint(0, 3, (batch, steps, 3, 1, height, width), generator=generator).to(torch.uint8)
    means = torch.randn(batch, 3, generator=generator)
    return frames, means


def paired_models(lif_thresholds=(0.25, 0.15, 0.15), **kwargs):
    torch.manual_seed(19)
    original = MHealthSpikingVision(lif_thresholds)
    with torch.no_grad():
        original.xyz_readout.weight.normal_(std=0.03)
    batched = MHealthSpikingVisionBatched(lif_thresholds, **kwargs)
    assert original.state_dict().keys() == batched.state_dict().keys()
    batched.load_state_dict(original.state_dict(), strict=True)
    return original, batched


@pytest.mark.parametrize("batch", [1, 3])
def test_logits_and_stage_counts_match_individual_windows(batch):
    frames, means = inputs(batch)
    original, batched = paired_models(collect_spike_counts=True)
    original.eval()
    batched.eval()
    with torch.inference_mode():
        expected = [original(x, m[None]) for x, m in zip(frames, means)]
        logits, counts = batched(frames, means)
    torch.testing.assert_close(logits, torch.cat([x[0] for x in expected]), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(counts, torch.stack([x[1] for x in expected]), rtol=0, atol=0)
    assert counts.shape == (batch, 3, 3)
    assert counts[:, -1].sum() > 0, "The test must exercise the final spiking stage"


def test_independent_membranes_batch_order_and_forward_reset():
    frames, means = inputs()
    _, model = paired_models(checkpoint_steps=None, collect_spike_counts=True)
    model.eval()
    order = torch.tensor([2, 0, 1])
    with torch.inference_mode():
        first_logits, first_counts = model(frames, means)
        reordered_logits, reordered_counts = model(frames[order], means[order])
        # Change another batch member radically. The untouched sample is invariant.
        changed = frames.clone()
        changed[1:] = 0
        changed_logits, changed_counts = model(changed, means)
        repeated_logits, repeated_counts = model(frames, means)
    torch.testing.assert_close(reordered_logits, first_logits[order], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(reordered_counts, first_counts[order], rtol=0, atol=0)
    torch.testing.assert_close(changed_logits[0], first_logits[0], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(changed_counts[0], first_counts[0], rtol=0, atol=0)
    torch.testing.assert_close(repeated_logits, first_logits, rtol=0, atol=0)
    torch.testing.assert_close(repeated_counts, first_counts, rtol=0, atol=0)


def test_frozen_thresholds_with_uneven_temporal_and_spatial_bins():
    frames, means = inputs(batch=2, steps=11, height=40, width=48)
    original, batched = paired_models(lif_thresholds=(1.0, 0.25, 0.25), checkpoint_steps=2,
                                      collect_spike_counts=True)
    original.eval()
    batched.eval()
    with torch.inference_mode():
        expected = [original(x, m[None]) for x, m in zip(frames, means)]
        logits, counts = batched(frames, means)
    torch.testing.assert_close(logits, torch.cat([x[0] for x in expected]), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(counts, torch.stack([x[1] for x in expected]), rtol=0, atol=0)
    assert counts[:, -1].sum() > 0


@pytest.mark.parametrize("checkpoint_steps", [None, 2])
def test_batch_mean_loss_gradients_match_individual_examples(checkpoint_steps):
    frames, means = inputs(batch=2)
    labels = torch.tensor([1, 4])
    original, batched = paired_models(checkpoint_steps=checkpoint_steps)
    original.train()
    batched.train()
    expected_losses = [
        torch.nn.functional.cross_entropy(original(x, m[None])[0], label[None])
        for x, m, label in zip(frames, means, labels)
    ]
    expected_loss = torch.stack(expected_losses).mean()
    expected_loss.backward()
    logits, counts = batched(frames, means)
    actual_loss = torch.nn.functional.cross_entropy(logits, labels)
    actual_loss.backward()
    assert counts is None
    torch.testing.assert_close(actual_loss, expected_loss, rtol=1e-5, atol=1e-6)
    for (name, expected), (actual_name, actual) in zip(original.named_parameters(), batched.named_parameters()):
        assert name == actual_name
        assert expected.grad is not None and actual.grad is not None
        torch.testing.assert_close(actual.grad, expected.grad, rtol=3e-4, atol=2e-5, msg=lambda msg: f"{name}: {msg}")
    for convolution in batched.convolutions:
        assert convolution.weight.grad.abs().sum() > 0, "Exercise every convolution's gradient"


@pytest.mark.parametrize("checkpoint_steps", [None, 2])
def test_diagnostic_suppression_preserves_training_logits_and_gradients(checkpoint_steps):
    frames, means = inputs(batch=2)
    _, with_counts = paired_models(checkpoint_steps=checkpoint_steps, collect_spike_counts=True)
    _, without_counts = paired_models(checkpoint_steps=checkpoint_steps, collect_spike_counts=False)
    expected, counts = with_counts(frames, means)
    actual, suppressed = without_counts(frames, means)
    expected.square().sum().backward()
    actual.square().sum().backward()
    assert counts is not None and suppressed is None
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for expected_parameter, actual_parameter in zip(with_counts.parameters(), without_counts.parameters()):
        torch.testing.assert_close(actual_parameter.grad, expected_parameter.grad, rtol=0, atol=0)


def test_input_contract_rejects_swapped_axes_and_mismatched_means():
    frames, means = inputs(batch=2)
    model = MHealthSpikingVisionBatched()
    with pytest.raises(ValueError, match="shape"):
        model(frames[0], means)
    with pytest.raises(ValueError, match="mean acceleration"):
        model(frames, means[:1])
    with pytest.raises(ValueError, match="three 1-channel"):
        model(frames[:, :3], means)
    for invalid in (0, -2, True, 2.5):
        with pytest.raises(ValueError, match="checkpoint_steps"):
            MHealthSpikingVisionBatched(checkpoint_steps=invalid)
