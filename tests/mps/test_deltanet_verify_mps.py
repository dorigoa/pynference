"""S47 step 2: the Metal twin of `deltanet.verify` (the speculative chunk of
the gated delta rule, S35) and `conv_rebuild` of qwen35 on MPS, against the
vectorized torch references of `pynference/deltanet.py` run on CPU over the
same numbers (the references the Triton kernels reproduce), with the real
Qwen3.8-27B shapes and small ones.

`deltanet.verify` dispatches at the top to `pynference/mps/deltanet.py`
(C17) when x lives on MPS. The contract under test (C11): neither
`conv_state` nor the live `state` is written — bit for bit — and the state
after every token t lands in `states[t]`; `conv_rebuild` is the pure-torch
copy `rollback` runs on the kept raw rows (checked here on MPS tensors
against the same call on CPU). Random data only; skipped everywhere but the
Mac. Run with `-s` to print the per-case errors.
"""
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS not available (not the Mac)")

from pynference import deltanet
from pynference.models.qwen35 import conv_rebuild

# Qwen3.8-27B DeltaNet sizes (tests/cpu/test_deltanet.py); the Mac runs
# world == 1, so the full shapes.
FULL = dict(H_k=16, H_v=48, S=128)
SMALL = dict(H_k=2, H_v=4, S=8)


def _dev_tensors(rng, T, H_k, H_v, S):
    """Random inputs on CPU (local generator) and their MPS copies:
    x [T, C], conv_state [3, C], w [C, 4], g/beta [T, H_v],
    state [H_v, S, S]."""
    C = (2 * H_k + H_v) * S
    gen = torch.Generator().manual_seed(int(rng.integers(1 << 31)))
    r = lambda *shape: torch.randn(*shape, generator=gen)
    cpu = dict(
        x=r(T, C), hist=r(3, C), w=r(C, 4),
        g=-r(T, H_v).abs() * 2.0,          # decay exp(g) in (e^-2, 1]
        beta=torch.rand(T, H_v, generator=gen),
        state=r(H_v, S, S),
    )
    mps = {k: v.to("mps") for k, v in cpu.items()}
    return cpu, mps


def _rel_err(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _cpu_ref(cpu, H_k, eps=1e-6):
    """The vectorized chain on CPU, token by token: conv -> split q|k|v ->
    l2norm q/k -> delta rule, collecting the state after every token.
    Returns (out [T, H_v, S], states [T, H_v, S, S])."""
    T, C = cpu["x"].shape
    H_v, S, _ = cpu["state"].shape
    y, _ = deltanet.conv_prefill(cpu["x"], cpu["hist"], cpu["w"])
    q = deltanet.l2norm_qk(y[:, :H_k * S].contiguous().view(T, H_k, S), eps)
    k = deltanet.l2norm_qk(y[:, H_k * S:2 * H_k * S].contiguous().view(T, H_k, S), eps)
    v = y[:, 2 * H_k * S:].contiguous().view(T, H_v, S)
    st = cpu["state"].clone()
    outs, sts = [], []
    for t in range(T):
        o, st = deltanet.delta_prefill(q[t:t + 1], k[t:t + 1], v[t:t + 1],
                                       cpu["g"][t:t + 1], cpu["beta"][t:t + 1], st)
        outs.append(o[0])
        sts.append(st.clone())
    return torch.stack(outs), torch.stack(sts)


@pytest.mark.parametrize("T,shapes", [(2, SMALL), (4, SMALL), (8, FULL), (3, FULL)])
def test_verify_matches_cpu(T, shapes):
    rng = np.random.default_rng(47)
    cpu, mps = _dev_tensors(rng, T, **shapes)
    out_ref, st_ref = _cpu_ref(cpu, shapes["H_k"])
    hist_in, state_in = cpu["hist"].clone(), cpu["state"].clone()
    out, states = deltanet.verify(mps["x"], mps["hist"], mps["w"], mps["g"],
                                  mps["beta"], mps["state"], shapes["H_k"])
    assert out.device.type == "mps" and out.dtype == torch.float32
    assert states.shape == (T, shapes["H_v"], shapes["S"], shapes["S"])
    e_out = _rel_err(out.cpu().numpy(), out_ref.numpy())
    e_st = _rel_err(states.cpu().numpy(), st_ref.numpy())
    # the live state and the conv history are left alone, bit for bit
    assert torch.equal(mps["state"].cpu(), state_in), "verify wrote the live state"
    assert torch.equal(mps["hist"].cpu(), hist_in), "verify wrote the conv history"
    if e_out > 1e-5 or e_st > 1e-5:
        pytest.fail(f"deltanet.verify T{T} {shapes}: out rel {e_out:.3e}, "
                    f"states rel {e_st:.3e} > 1e-5")
    print(f"  deltanet.verify T{T} H_k{shapes['H_k']} H_v{shapes['H_v']} "
          f"S{shapes['S']}: out rel {e_out:.3e}, states rel {e_st:.3e}")


def test_verify_static_states_buffer():
    """The model passes a static buffer wider than the block (C11: the
    address survives): rows >= T are not written, the first T are the ones."""
    rng = np.random.default_rng(48)
    T = 3
    cpu, mps = _dev_tensors(rng, T, **SMALL)
    out_ref, st_ref = _cpu_ref(cpu, SMALL["H_k"])
    buf = torch.full((2 * T, SMALL["H_v"], SMALL["S"], SMALL["S"]),
                     float("nan")).to("mps")     # anything unwritten shows up
    out, states = deltanet.verify(mps["x"], mps["hist"], mps["w"], mps["g"],
                                  mps["beta"], mps["state"], SMALL["H_k"],
                                  states=buf)
    assert states is buf                          # the caller's buffer, returned
    assert torch.isnan(states.cpu()[T:]).all(), "rows >= T were written"
    e = _rel_err(states.cpu()[:T].numpy(), st_ref.numpy())
    assert e <= 1e-5, e
    e_out = _rel_err(out.cpu().numpy(), out_ref.numpy())
    assert e_out <= 1e-5, e_out


@pytest.mark.parametrize("keep", [1, 2, 5])
def test_conv_rebuild_on_mps(keep):
    """`conv_rebuild` (the rollback copy of qwen35) on MPS tensors gives the
    CPU result, both out-of-place and in place (out is old)."""
    T, K1, C = 5, 3, 16
    gen = torch.Generator().manual_seed(49)
    old = torch.randn(K1, C, generator=gen)
    raw = torch.randn(T, C, generator=gen)
    assert 1 <= keep <= T
    out_c = old.clone()
    conv_rebuild(keep, out_c, raw, out_c)
    out_m = old.clone().to("mps")
    conv_rebuild(keep, old.clone().to("mps"), raw.to("mps"), out_m)
    assert torch.equal(out_m.cpu(), out_c), f"keep={keep}: out-of-place differs"
    # in place: out is old (the live history), tmp given and not
    out_m2 = old.clone().to("mps")
    conv_rebuild(keep, out_m2, raw.to("mps"), out_m2)
    assert torch.equal(out_m2.cpu(), out_c), f"keep={keep}: in place differs"
    tmp = torch.empty_like(old).to("mps")
    out_m3 = old.clone().to("mps")
    conv_rebuild(keep, out_m3, raw.to("mps"), out_m3, tmp)
    assert torch.equal(out_m3.cpu(), out_c), f"keep={keep}: with tmp differs"