"""Smoke / diagnostic tests for XY Conv2d + LIF branch (requires torch + snntorch)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("snntorch")
import snntorch as snn  # noqa: E402

from crossaxial_snn.conv_lif_branch import (  # noqa: E402
    SMOKE_BETA,
    SMOKE_OUT_CHANNELS,
    SMOKE_SPATIAL,
    SMOKE_THRESHOLD,
    ConvLIFSmokeConfig,
    XYConvLIFBranch,
    estimate_branch_memory_bytes,
)
from crossaxial_snn.encoder import IMAGE_SIZE, PLANE_XY, encode_window  # noqa: E402
from crossaxial_snn.events_to_frames import events_to_occupancy_frames  # noqa: E402


@pytest.fixture
def branch() -> XYConvLIFBranch:
    torch.manual_seed(0)
    model = XYConvLIFBranch(ConvLIFSmokeConfig())
    model.eval()
    return model


def _synth_frames(
    batch: int = 2,
    time_steps: int = 8,
    height: int = SMOKE_SPATIAL,
    width: int = SMOKE_SPATIAL,
) -> torch.Tensor:
    """Synthetic (B, T, 1, H, W) occupancy-like frames in {0, 1}."""
    frames = torch.zeros(batch, time_steps, 1, height, width)
    # Place a few ON pixels that move so conv current is nonzero.
    for t in range(time_steps):
        x = (t * 3) % width
        y = (t * 2) % height
        frames[:, t, 0, y, x] = 1.0
        frames[:, t, 0, (y + 1) % height, (x + 1) % width] = 1.0
    return frames


def _point_source_branch(
    *,
    current_per_on: float,
    beta: float = SMOKE_BETA,
    threshold: float = SMOKE_THRESHOLD,
) -> XYConvLIFBranch:
    """1×1 Conv (bias=False) with deliberate weight → known I at ON pixels."""
    cfg = ConvLIFSmokeConfig(
        out_channels=1,
        kernel_size=1,
        stride=1,
        padding=0,
        beta=beta,
        threshold=threshold,
        bias=False,
    )
    model = XYConvLIFBranch(cfg)
    model.eval()
    with torch.no_grad():
        model.conv.weight.fill_(current_per_on)
    return model


def test_forward_shapes(branch: XYConvLIFBranch) -> None:
    frames = _synth_frames()
    spikes, mem = branch(frames)
    b, t, _, h, w = frames.shape
    c = SMOKE_OUT_CHANNELS
    assert spikes.shape == (b, t, c, h, w)
    assert mem.shape == (b, t, c, h, w)


def test_identical_sequences_after_reset_identical_outs(
    branch: XYConvLIFBranch,
) -> None:
    frames = _synth_frames()
    with torch.no_grad():
        spk1, mem1 = branch(frames)
        spk2, mem2 = branch(frames)
    assert torch.equal(spk1, spk2)
    assert torch.equal(mem1, mem2)


def test_repeated_stimulus_affects_membrane(branch: XYConvLIFBranch) -> None:
    """Same ON pixel every step → membrane integrates (not flat zeros)."""
    h = w = SMOKE_SPATIAL
    t_len = 12
    frames = torch.zeros(1, t_len, 1, h, w)
    frames[:, :, 0, h // 2, w // 2] = 1.0
    with torch.no_grad():
        _, mem = branch(frames)
    # Channel-wise max over space should change across time (integration).
    per_t = mem[0].amax(dim=(1, 2, 3))  # (T,)
    assert not torch.allclose(per_t[0], per_t[-1])
    # Later timesteps generally larger in magnitude before/around thresholding.
    assert per_t[-1].abs() > 0


def test_all_zero_frame_decays_membrane() -> None:
    """After stimulus, zero frames with I_in=0 → mem *= beta (pure leak).

    Uses explicit ``bias=False`` so silent frames truly yield I_in=0;
    default research config keeps bias=True (documented).
    """
    model = XYConvLIFBranch(ConvLIFSmokeConfig(bias=False))
    model.eval()
    h = w = SMOKE_SPATIAL
    t_len = 10
    frames = torch.zeros(1, t_len, 1, h, w)
    frames[:, :3, 0, h // 2, w // 2] = 1.0
    with torch.no_grad():
        spikes, mem = model(frames)

    abs_mem = mem[0, 3].abs()
    flat_idx = int(abs_mem.argmax())
    c = flat_idx // (h * w)
    rem = flat_idx % (h * w)
    y, x = rem // w, rem % w
    silent = mem[0, 3:, c, y, x]
    checked = 0
    for i in range(len(silent) - 1):
        # snnTorch subtract reset uses prior-step R when reset_delay=True;
        # skip transitions where a spike/reset would break pure β decay.
        if spikes[0, 3 + i, c, y, x].item() > 0.5:
            continue
        if spikes[0, 3 + i + 1, c, y, x].item() > 0.5:
            continue
        expected = SMOKE_BETA * silent[i].item()
        assert silent[i + 1].item() == pytest.approx(expected, rel=1e-4, abs=1e-5)
        checked += 1
    assert checked >= 1


def test_blank_frames_with_default_bias_are_not_pure_leak() -> None:
    """Document: default bias=True → blank frames still drive nonzero I_in."""
    torch.manual_seed(1)
    model = XYConvLIFBranch(ConvLIFSmokeConfig(bias=True))
    model.eval()
    assert model.conv.bias is not None
    h = w = 8
    frames = torch.zeros(1, 4, 1, h, w)
    with torch.no_grad():
        current0 = model.conv(frames[:, 0])
        spikes, mem = model(frames)
    assert not torch.allclose(current0, torch.zeros_like(current0))
    # Membrane moves even though occupancy is all zero.
    assert mem.abs().sum() > 0
    assert spikes.shape == (1, 4, SMOKE_OUT_CHANNELS, h, w)


def test_no_state_leak_between_windows(branch: XYConvLIFBranch) -> None:
    """Independent forwards do not carry membrane across windows."""
    frames_a = _synth_frames(batch=1, time_steps=6)
    empty = torch.zeros_like(frames_a)
    with torch.no_grad():
        spk_a1, mem_a1 = branch(frames_a)
        spk_empty_after_a, mem_empty_after_a = branch(empty)
        spk_a2, mem_a2 = branch(frames_a)
        spk_empty_fresh, mem_empty_fresh = branch(empty)
    assert torch.equal(spk_a1, spk_a2)
    assert torch.equal(mem_a1, mem_a2)
    # Empty after A matches a fresh empty run (no residual from A).
    assert torch.equal(spk_empty_after_a, spk_empty_fresh)
    assert torch.equal(mem_empty_after_a, mem_empty_fresh)


def test_memory_estimate_reports_224_before_large_run() -> None:
    """Documented estimate helper for 224² — do not allocate that tensor here."""
    est32 = estimate_branch_memory_bytes(1, 32, 32, 32, store_full_traces=True)
    est224 = estimate_branch_memory_bytes(1, 128, 224, 224, store_full_traces=True)
    assert est224["total_approx"] > est32["total_approx"]
    # Sanity: 224 path is tens–hundreds of MB for float traces (CPU caution).
    assert est224["total_approx"] > 50 * 1024 * 1024


def test_controlled_firing_integrate_spike_subtract_reset() -> None:
    """Known positive conv current → integrate, cross thr, spike, subtract reset.

    Uses actual ``snn.Leaky`` inside ``XYConvLIFBranch`` with deliberate
    1×1 weights (not random untrained). Expected trajectory matches a
    standalone ``snn.Leaky`` reference with the same β / thr / I.
    """
    assert isinstance(snn.Leaky, type)
    i_on = 0.6
    beta = 0.9
    thr = 1.0
    t_len = 8
    h = w = 5
    y0, x0 = 2, 2

    model = _point_source_branch(current_per_on=i_on, beta=beta, threshold=thr)
    assert isinstance(model.lif, snn.Leaky)
    assert model.lif.reset_mechanism == "subtract"

    frames = torch.zeros(1, t_len, 1, h, w)
    frames[:, :, 0, y0, x0] = 1.0

    with torch.no_grad():
        # Confirm conv current at the ON site equals the deliberate weight.
        current = model.conv(frames[:, 0])
        assert current[0, 0, y0, x0].item() == pytest.approx(i_on, abs=1e-6)
        spikes, mem = model(frames)

    # Reference: same neuron, same constant I.
    ref = snn.Leaky(
        beta=beta, threshold=thr, learn_beta=False, reset_mechanism="subtract"
    )
    mem_r = torch.zeros(1)
    ref_spk = []
    ref_mem = []
    for _ in range(t_len):
        spk_r, mem_r = ref(torch.tensor([i_on]), mem_r)
        ref_spk.append(spk_r.item())
        ref_mem.append(mem_r.item())

    got_spk = spikes[0, :, 0, y0, x0]
    got_mem = mem[0, :, 0, y0, x0]
    assert got_spk.sum().item() >= 1.0  # at least one threshold crossing
    for t in range(t_len):
        assert got_spk[t].item() == pytest.approx(ref_spk[t], abs=1e-5)
        assert got_mem[t].item() == pytest.approx(ref_mem[t], rel=1e-4, abs=1e-5)

    # Explicit subtract-reset check around first spike (reset_delay=True):
    # spike when post-update U > thr; R from that spike applied next step.
    first_spk = next(t for t in range(t_len) if ref_spk[t] > 0.5)
    assert first_spk >= 1
    u_pre = ref_mem[first_spk - 1]
    u_at_spike = beta * u_pre + i_on  # no R yet (delay)
    assert u_at_spike > thr
    assert ref_mem[first_spk] == pytest.approx(u_at_spike, rel=1e-4, abs=1e-5)
    if first_spk + 1 < t_len:
        u_after = beta * ref_mem[first_spk] + i_on - thr
        assert ref_mem[first_spk + 1] == pytest.approx(u_after, rel=1e-4, abs=1e-5)
        assert got_mem[first_spk + 1].item() == pytest.approx(u_after, rel=1e-4, abs=1e-5)


def test_subthreshold_no_spikes_membrane_below_thr() -> None:
    """Insufficient constant current → no spikes; U stays below threshold."""
    i_on = 0.05  # steady-state I/(1-β)=0.5 < thr=1.0
    beta = 0.9
    thr = 1.0
    t_len = 24
    h = w = 5
    y0, x0 = 2, 2

    model = _point_source_branch(current_per_on=i_on, beta=beta, threshold=thr)
    frames = torch.zeros(1, t_len, 1, h, w)
    frames[:, :, 0, y0, x0] = 1.0

    with torch.no_grad():
        spikes, mem = model(frames)

    site_spk = spikes[0, :, 0, y0, x0]
    site_mem = mem[0, :, 0, y0, x0]
    assert torch.all(site_spk == 0)
    assert torch.all(site_mem < thr)
    # Integrates toward I/(1-β)=0.5 but never reaches thr.
    ss = i_on / (1.0 - beta)
    assert ss < thr
    assert site_mem[-1].item() > site_mem[0].item()
    assert site_mem[-1].item() < ss
    # Close enough to SS after many steps (geometric approach).
    assert site_mem[-1].item() == pytest.approx(ss * (1.0 - beta**t_len), rel=1e-3, abs=1e-4)


def test_e2e_encoder_frames_branch_keeps_224() -> None:
    """Short accel → encode → occupancy → XYConvLIFBranch at H=W=224 (no resize).

    CPU-feasible via short T only. Checks temporal alignment, frame values,
    output shapes, and membrane zero-init across independent forwards.
    """
    t_len = 8
    # Diagonal-ish motion in XY so Bresenham emits along the shared sample grid.
    accel = np.zeros((t_len, 3), dtype=np.float64)
    for t in range(t_len):
        accel[t, 0] = -1.0 + 0.25 * t  # X
        accel[t, 1] = -0.5 + 0.2 * t  # Y
        accel[t, 2] = 0.1 * t  # Z (unused by XY branch)

    events = encode_window(accel)
    xy, yz, xz = events_to_occupancy_frames(events, t_len)
    assert xy.shape == (t_len, 1, IMAGE_SIZE, IMAGE_SIZE)
    assert yz.shape[2:] == (IMAGE_SIZE, IMAGE_SIZE)
    assert xz.shape[2:] == (IMAGE_SIZE, IMAGE_SIZE)
    assert IMAGE_SIZE == 224

    # Temporal alignment: every XY event lights frame[t, 0, y, x].
    xy_ev = events[events["plane"] == PLANE_XY]
    assert xy_ev.size > 0
    for ev in xy_ev:
        assert xy[int(ev["t"]), 0, int(ev["y"]), int(ev["x"])] == 1
    # Still/empty timesteps stay zero where no XY events landed.
    occupied_t = set(int(t) for t in xy_ev["t"])
    for t in range(t_len):
        if t not in occupied_t:
            assert int(xy[t].sum()) == 0

    frames = torch.from_numpy(xy.astype(np.float32)).unsqueeze(0)  # (1, T, 1, 224, 224)
    assert frames.shape == (1, t_len, 1, 224, 224)

    est = estimate_branch_memory_bytes(1, t_len, 224, 224, store_full_traces=True)
    # Short-T 224 path should stay well under the long-T caution band.
    assert est["total_approx"] < 80 * 1024 * 1024

    torch.manual_seed(0)
    model = XYConvLIFBranch(ConvLIFSmokeConfig())  # default smoke C=8, bias=True
    model.eval()
    with torch.no_grad():
        spikes, mem = model(frames)
        spikes2, mem2 = model(frames)

    c = SMOKE_OUT_CHANNELS
    assert spikes.shape == (1, t_len, c, 224, 224)
    assert mem.shape == (1, t_len, c, 224, 224)
    # Membrane reset between independent forwards (same input → identical outs).
    assert torch.equal(spikes, spikes2)
    assert torch.equal(mem, mem2)
    # Sanity: nonzero activity somewhere (random untrained weights + occupancy).
    assert spikes.sum() + mem.abs().sum() > 0
