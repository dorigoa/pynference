"""S45 step 2: the T == 1 Metal kernels of the DeltaNet decode
(`conv_decode`, `delta_decode` of shaders/deltanet.metal, reached through
`deltanet.decode` / `deltanet.conv_decode`) and the Metal `norm_sigmoid_decode`
tail, against the CPU references of `pynference/deltanet.py`
(`conv_prefill`, `delta_ops_ref`, the torch chain), with small and real
Qwen3.8-27B shapes (H_k=16, H_v=48, S=128).

The in-place contracts are checked as in `tests/mps/test_deltanet_mps.py`:
`decode` updates conv_state and state in place, `conv_decode` returns a fresh
state and leaves the caller's untouched. Random data only; skipped everywhere
but the Mac. Run with `-s` to print the errors for the report.
"""
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS not available (not the Mac)")

from pynference import deltanet

FULL = dict(H_k=16, H_v=48, S=128)      # Qwen3.8-27B DeltaNet sizes
SMALL = dict(H_k=2, H_v=4, S=8)
EPS = 1e-6


def _rel_err(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-12))


@pytest.fixture
def rng():
    return np.random.default_rng(45)


def _dev(rng, **sizes):
    """Random fp32 CPU tensors + MPS copies for one decode token: x_new [C],
    conv_state [3, C], w [C, 4], g/beta [H_v], state [H_v, S, S]."""
    H_k, H_v, S = sizes["H_k"], sizes["H_v"], sizes["S"]
    C = (2 * H_k + H_v) * S
    gen = torch.Generator().manual_seed(int(rng.integers(1 << 31)))
    r = lambda *s: torch.randn(*s, generator=gen)
    cpu = dict(x=r(C), hist=r(3, C), w=r(C, 4),
               g=-r(H_v).abs() * 2.0, beta=torch.rand(H_v, generator=gen),
               state=r(H_v, S, S))
    return cpu, {k: v.to("mps") for k, v in cpu.items()}


@pytest.mark.parametrize("sizes,tol", [(SMALL, 1e-4), (FULL, 1e-5)])
def test_decode_matches_ops_ref(rng, sizes, tol):
    """One token of `deltanet.decode` on MPS == conv -> l2norm -> delta rule
    of the `*_ops_ref` numpy references on CPU (state in place)."""
    cpu, mps = _dev(rng, **sizes)
    H_k, H_v, S = sizes["H_k"], sizes["H_v"], sizes["S"]
    y_ref, st_ref = deltanet.conv_ops_ref(cpu["x"].numpy()[None],
                                          cpu["hist"].numpy(), cpu["w"].numpy())
    q = y_ref[:, :H_k * S].reshape(1, H_k, S)
    k = y_ref[:, H_k * S:2 * H_k * S].reshape(1, H_k, S)
    for t in (q, k):
        t /= np.sqrt((t * t).sum(-1, keepdims=True) + np.float32(EPS))
    v = y_ref[:, 2 * H_k * S:].reshape(1, H_v, S)
    out_ref, st_ops = deltanet.delta_ops_ref(
        q, k, v, cpu["g"].numpy()[None], cpu["beta"].numpy()[None],
        cpu["state"].numpy())
    got = deltanet.decode(mps["x"], mps["hist"], mps["w"], mps["g"],
                          mps["beta"], mps["state"], H_k, qk_eps=EPS)
    assert got.device.type == "mps" and got.dtype == torch.float32
    e_out = _rel_err(got.cpu().numpy(), out_ref[0])
    e_st = _rel_err(mps["state"].cpu().numpy(), st_ops)
    e_hist = _rel_err(mps["hist"].cpu().numpy(), st_ref)
    print(f"  decode {H_k}/{H_v}/{S}: out {e_out:.3e}, state {e_st:.3e}, "
          f"hist {e_hist:.3e}")
    assert max(e_out, e_st, e_hist) <= tol
    # in place: the caller's state tensor now holds the updated state
    assert not torch.equal(mps["state"].cpu(), cpu["state"])


def test_conv_decode_returns_fresh_state(rng):
    """`conv_decode` leaves the caller's conv_state untouched and returns the
    shifted history, like the torch twin."""
    cpu, mps = _dev(rng, **SMALL)
    hist_before = cpu["hist"].clone()
    y, st = deltanet.conv_decode(mps["x"], mps["hist"], mps["w"])
    y_ref, st_ref = deltanet.conv_decode(cpu["x"], cpu["hist"], cpu["w"])
    assert _rel_err(y.cpu().numpy(), y_ref.numpy()) <= 1e-6
    torch.testing.assert_close(st.cpu(), st_ref, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(mps["hist"].cpu(), hist_before, rtol=0, atol=0)
    # the returned state is the K-1 newest padded rows, as conv_prefill says
    expect = torch.cat([cpu["hist"], cpu["x"][None]], dim=0)[-3:]
    torch.testing.assert_close(st.cpu(), expect, rtol=1e-6, atol=1e-6)


def test_norm_sigmoid_decode(rng):
    """The Flash-Next tail `norm(y)*w*sigmoid(z)` on MPS == the torch chain,
    z row-strided over a wider GEMV output, small and real shapes."""
    for H_v, S in [(4, 8), (48, 128)]:
        gen = torch.Generator().manual_seed(int(rng.integers(1 << 31)))
        r = lambda *s: torch.randn(*s, generator=gen)
        y, w_norm = r(H_v, S), r(S)
        z = r(H_v, 2 * S)[:, :S]
        assert not z.is_contiguous()
        n = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + EPS) * w_norm
        ref = n * torch.sigmoid(z)
        got = deltanet.norm_sigmoid_decode(y.to("mps"), z.to("mps"),
                                           w_norm.to("mps"), EPS)
        assert got.device.type == "mps"
        err = _rel_err(got.cpu().numpy(), ref.numpy())
        assert err <= 1e-6, f"norm_sigmoid_decode {H_v}x{S}: {err:.3e}"
        # out= receives the result in place, like the Triton twin (the kernel
        # writes out, so it lives on the device, as on XPU)
        out = torch.full((H_v, S), float("nan"), device="mps")
        ret = deltanet.norm_sigmoid_decode(y.to("mps"), z.to("mps"),
                                           w_norm.to("mps"), EPS, out=out)
        assert ret.data_ptr() == out.data_ptr()
        torch.testing.assert_close(out.cpu(), ref, rtol=1e-5, atol=1e-6)
        print(f"  norm_sigmoid_decode {H_v}x{S}: rel-L2 {err:.3e}")