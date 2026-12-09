"""S44 step 1: the DeltaNet public functions on MPS against the CPU
references, with the real Qwen3.8-27B shapes.

`deltanet.prefill`/`decode`/`gates`/`norm_gated_decode` dispatch at the top
to the MPS twins in `pynference/mps/deltanet.py` (C17) when the tensors live
on MPS — the Triton kernels cannot run there (no Triton on the Mac, C16), so
these tests exercise the dispatch itself: on the Mac they fail with
"Triton kernels need an XPU device" if the dispatch is missing.

References (independent of the twin glue):
- the vectorized torch references of `pynference/deltanet.py`
  (`conv_prefill`, `l2norm_qk`, `delta_prefill`) run on the same numbers on
  CPU — the references the Triton kernels reproduce;
- for the small shapes, the `*_ops_ref` numpy transcriptions of the
  llama.cpp ops.cpp kernels through the same conv -> l2norm -> delta chain.

Both the in-place contract (`conv_state`, `state` updated in place) and the
decode-vs-prefill per-token agreement are checked, as in
`tests/cpu/test_deltanet.py`. Random data only; skipped everywhere but the
Mac.
"""
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS not available (not the Mac)")

from pynference import deltanet

# Qwen3.8-27B DeltaNet sizes (tests/cpu/test_deltanet.py): the Mac runs
# world == 1, so the full shapes; conv width C = (2*H_k + H_v) * S.
FULL = dict(H_k=16, H_v=48, S=128)
SMALL = dict(H_k=2, H_v=4, S=8)


def _dev_tensors(rng, T, H_k, H_v, S):
    """Random inputs on CPU (local generator, the global RNG stays untouched)
    and their MPS copies: x [T, C], conv_state [3, C], w [C, 4], g/beta
    [T, H_v], state [H_v, S, S]."""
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
    """The vectorized torch reference chain on CPU: conv -> split q|k|v ->
    l2norm q/k -> delta rule (out-of-place state). Returns (out, state)."""
    T, C = cpu["x"].shape
    H_v, S, _ = cpu["state"].shape
    y, _ = deltanet.conv_prefill(cpu["x"], cpu["hist"], cpu["w"])
    q = deltanet.l2norm_qk(y[:, :H_k * S].contiguous().view(T, H_k, S), eps)
    k = deltanet.l2norm_qk(y[:, H_k * S:2 * H_k * S].contiguous().view(T, H_k, S), eps)
    v = y[:, 2 * H_k * S:].contiguous().view(T, H_v, S)
    out, state = deltanet.delta_prefill(q, k, v, cpu["g"], cpu["beta"],
                                        cpu["state"].clone())
    return out, state


# ---------------------------------------------------------------- prefill
def test_prefill_matches_cpu_real_shapes():
    rng = np.random.default_rng(44)
    T = 512                                  # the model's prefill chunk
    cpu, mps = _dev_tensors(rng, T, **FULL)
    out_ref, st_ref = _cpu_ref(cpu, FULL["H_k"])
    out = deltanet.prefill(mps["x"], mps["hist"], mps["w"], mps["g"],
                           mps["beta"], mps["state"], FULL["H_k"])
    assert out.device.type == "mps" and out.dtype == torch.float32
    assert _rel_err(out.cpu().numpy(), out_ref.numpy()) <= 1e-5
    # in place: the very tensors passed in now hold the new conv history
    # (the K-1 newest padded rows) and the new delta state
    hist_ref = torch.cat([cpu["hist"], cpu["x"]], dim=0)[-3:]
    torch.testing.assert_close(mps["hist"].cpu(), hist_ref, rtol=1e-6, atol=1e-6)
    assert _rel_err(mps["state"].cpu().numpy(), st_ref.numpy()) <= 1e-5


def test_prefill_matches_ops_ref_small():
    rng = np.random.default_rng(45)
    T, H_k, H_v, S = 4, SMALL["H_k"], SMALL["H_v"], SMALL["S"]
    cpu, mps = _dev_tensors(rng, T, **SMALL)
    out = deltanet.prefill(mps["x"], mps["hist"], mps["w"], mps["g"],
                           mps["beta"], mps["state"], H_k)
    # CPU reference: the *_ops_ref numpy transcriptions through the same
    # conv -> l2norm -> delta chain
    y, _ = deltanet.conv_ops_ref(cpu["x"].numpy(), cpu["hist"].numpy(),
                                 cpu["w"].numpy())
    q = y[:, :H_k * S].reshape(T, H_k, S)
    k = y[:, H_k * S:2 * H_k * S].reshape(T, H_k, S)
    for t in (q, k):                          # l2norm, eps inside the sqrt
        t /= np.sqrt((t * t).sum(-1, keepdims=True) + np.float32(1e-6))
    v = y[:, 2 * H_k * S:].reshape(T, H_v, S)
    out_ops, st_ops = deltanet.delta_ops_ref(
        q, k, v, cpu["g"].numpy(), cpu["beta"].numpy(), cpu["state"].numpy())
    assert _rel_err(out.cpu().numpy(), out_ops) <= 1e-4
    assert _rel_err(mps["state"].cpu().numpy(), st_ops) <= 1e-4


# ----------------------------------------------------------------- decode
def test_decode_matches_prefill_real_shapes():
    """Decode step by step on MPS == prefill of the whole sequence on CPU,
    with `conv_state` and `state` updated in place at every token."""
    rng = np.random.default_rng(46)
    T = 8
    cpu, mps = _dev_tensors(rng, T, **FULL)
    out_ref, st_ref = _cpu_ref(cpu, FULL["H_k"])
    hist_ref = torch.cat([cpu["hist"], cpu["x"]], dim=0)[-3:]
    for t in range(T):
        y = deltanet.decode(mps["x"][t], mps["hist"], mps["w"], mps["g"][t],
                            mps["beta"][t], mps["state"], FULL["H_k"])
        assert y.device.type == "mps"
        torch.testing.assert_close(y.cpu(), out_ref[t], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(mps["hist"].cpu(), hist_ref, rtol=1e-6, atol=1e-6)
    assert _rel_err(mps["state"].cpu().numpy(), st_ref.numpy()) <= 1e-5


# ------------------------------------------------------------------ gates
def test_gates_matches_cpu():
    H = FULL["H_v"]
    rng = np.random.default_rng(47)
    gen = torch.Generator().manual_seed(7)
    r = lambda *s: torch.randn(*s, generator=gen)
    ab, a_log, dt_bias = r(2 * H), -r(H).abs() - 1.0, r(H)
    g, beta = deltanet.gates(ab.to("mps"), a_log.to("mps"), dt_bias.to("mps"))
    # numpy float64 reference of the kernel math (softplus threshold 20)
    a64 = ab.numpy().astype(np.float64)
    x = a64[:H] + dt_bias.numpy().astype(np.float64)
    sp = np.where(x > 20.0, x, np.log1p(np.exp(x)))
    g_ref = torch.tensor(a_log.numpy().astype(np.float64) * sp, dtype=torch.float32)
    b_ref = torch.tensor(1.0 / (1.0 + np.exp(-a64[H:])), dtype=torch.float32)
    assert g.device.type == "mps" and beta.device.type == "mps"
    torch.testing.assert_close(g.cpu(), g_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(beta.cpu(), b_ref, rtol=1e-5, atol=1e-6)


# ------------------------------------------------------------------- norm
def test_norm_gated_decode_matches_cpu():
    rng = np.random.default_rng(48)
    H_v, S = FULL["H_v"], FULL["S"]
    gen = torch.Generator().manual_seed(9)
    r = lambda *s: torch.randn(*s, generator=gen)
    y, w_norm = r(H_v, S), r(S)
    # z a row-strided view of a wider GEMV output, as in the decode path
    z = r(H_v, 2 * S)[:, :S]
    assert not z.is_contiguous()
    ref = deltanet.norm_gated(y, z, w_norm, 1e-6)
    got = deltanet.norm_gated_decode(y.to("mps"), z.to("mps"), w_norm.to("mps"), 1e-6)
    assert got.device.type == "mps"
    torch.testing.assert_close(got.cpu(), ref, rtol=1e-5, atol=1e-6)
    # out= receives the result in place, like the Triton twin: the Metal
    # kernel writes out, so out lives on the device (S45: the S44 torch twin
    # copied into any device with copy_; the Triton contract is device out)
    out = torch.full((H_v, S), float("nan"), device="mps")
    ret = deltanet.norm_gated_decode(y.to("mps"), z.to("mps"), w_norm.to("mps"),
                                     1e-6, out=out)
    assert ret.data_ptr() == out.data_ptr()
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-5, atol=1e-6)