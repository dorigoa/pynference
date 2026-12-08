"""CPU tests of `deltanet.verify` (S35 step 1), run with TRITON_INTERPRET=1.

`verify` is the speculative-decoding sibling of `prefill`: same chunk math,
but the state after **every** token is written in a `[T, H_v, S, S]` buffer
and neither the conv history nor the delta state is touched (the live states
belong to the sequence being verified, and `rollback` restores them). The
reference is the float32 numpy transcription of the llama.cpp kernels,
`conv_ops_ref` plus `delta_ops_ref` driven one token at a time so that it
produces the intermediate states too.

Acceptance is the S20 bar (state relative error <= 1e-4, output cosine >=
0.9999) plus two S35-specific checks: the live `conv_state` and `state` come
out bit-identical, and the state of step t matches the reference of step t
(not just the final one).
"""
import os

# Same S15 contract as tests/cpu/test_deltanet.py: the env var must be set
# before the first Triton import of the pytest process.
os.environ["TRITON_INTERPRET"] = "1"

import numpy as np
import pytest
import torch

# Every test here runs a Triton kernel under the interpreter (S41 step 4):
# on a machine without Triton the whole file is skipped.
pytest.importorskip("triton")

from pynference import deltanet

EPS = 1e-6
RANK = dict(H_k=8, H_v=24, S=128)          # per-rank Qwen3.8-27B shapes, S19
TOL_REL_STATE = 1e-4
TOL_COS_OUT = 0.9999


def _rel_err(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _cos(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def _inputs(seed, T, H_k, H_v, S, K=4):
    # local generator only: the global torch RNG must stay untouched (S20 note)
    gen = torch.Generator().manual_seed(seed)
    C = (2 * H_k + H_v) * S
    x = torch.randn(T, C, generator=gen)
    hist = torch.randn(K - 1, C, generator=gen)
    w = torch.randn(C, K, generator=gen)
    g = -torch.rand(T, H_v, generator=gen) * 2.0
    beta = torch.rand(T, H_v, generator=gen)
    state = torch.randn(H_v, S, S, generator=gen)
    return x, hist, w, g, beta, state


def _l2n(a, eps=EPS):
    a = np.asarray(a, dtype=np.float32)
    return a * (np.float32(1.0) / np.sqrt((a * a).sum(-1, keepdims=True)
                                          + np.float32(eps)))


def _ref(x, hist, w, g, beta, state, H_k):
    """numpy f32 reference with the state of every step (delta_ops_ref is
    driven one token at a time, which is exactly what `verify` must reproduce).
    q/k are normalized here: the kernel takes the raw conv rows and norm
    internalizes them (same as `_delta_prefill_k`).
    """
    y, hist_ref = deltanet.conv_ops_ref(x, hist, w)
    T = y.shape[0]
    H_v, S, _ = np.asarray(state).shape
    q = _l2n(y[:, :H_k * S].reshape(T, H_k, S))
    k = _l2n(y[:, H_k * S:2 * H_k * S].reshape(T, H_k, S))
    v = y[:, 2 * H_k * S:].reshape(T, H_v, S)
    st = np.asarray(state, dtype=np.float32)
    out = np.empty((T, H_v, S), dtype=np.float32)
    states = np.empty((T, H_v, S, S), dtype=np.float32)
    for t in range(T):
        o, st = deltanet.delta_ops_ref(q[t:t + 1], k[t:t + 1], v[t:t + 1],
                                       np.asarray(g)[t:t + 1],
                                       np.asarray(beta)[t:t + 1], st)
        out[t] = o[0]
        states[t] = st
    return out, states, hist_ref


def _case(seed, T, H_k, H_v, S, K=4, tag=""):
    x, hist, w, g, beta, state = _inputs(seed, T, H_k, H_v, S, K)
    out_ref, st_ref, hist_ref = _ref(x, hist, w, g, beta, state, H_k)
    out, states = deltanet.verify(x, hist, w, g, beta, state, H_k)
    assert states.shape == (T, H_v, S, S) and states.dtype == torch.float32
    assert _rel_err(states, st_ref) <= TOL_REL_STATE, f"states {tag or (T, H_k, H_v, S, K)}"
    assert _cos(out, out_ref) >= TOL_COS_OUT, f"out {tag}"
    for t in range(T):                       # every step, not just the last
        assert _rel_err(states[t], st_ref[t]) <= TOL_REL_STATE, f"state t={t} {tag}"
    # the conv history the caller would have received from prefill
    np.testing.assert_allclose(deltanet.conv_prefill(x, hist, w)[1].numpy(),
                               hist_ref, rtol=0, atol=0)


def test_verify_small():
    _case(1, 5, 2, 4, 16, tag="small")


def test_verify_small_k2():
    _case(2, 4, 2, 3, 16, K=2, tag="K=2")


def test_verify_single_token():
    _case(3, 1, 2, 4, 16, tag="T=1")


def test_verify_rank_shapes():
    # real per-rank DeltaNet shapes (24 value heads, S = 128, C = 5120), T = 8
    _case(4, 8, **RANK, tag="rank")


# --------------------------------------------------- live states and kernels
def _case_live(seed, T, H_k, H_v, S, K=4, tag=""):
    x, hist, w, g, beta, state = _inputs(seed, T, H_k, H_v, S, K)
    hist_c, state_c = hist.clone(), state.clone()
    out, states = deltanet.verify(x, hist_c, w, g, beta, state_c, H_k)
    assert torch.equal(hist_c, hist), f"conv_state touched {tag}"
    assert torch.equal(state_c, state), f"state touched {tag}"
    # prefill on copies: same chunk, same numbers, and its final state must be
    # exactly what verify wrote in the last row of the buffer
    hist_p, state_p = hist.clone(), state.clone()
    out_p = deltanet.prefill(x, hist_p, w, g, beta, state_p, H_k)
    torch.testing.assert_close(hist_p, deltanet.conv_prefill(x, hist, w)[1],
                               rtol=0, atol=0)          # conv kernel unchanged
    torch.testing.assert_close(states[T - 1], state_p, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(out, out_p, rtol=1e-6, atol=1e-6)
    # and the whole chain against the per-token decode kernel: states[t] is
    # the state decode leaves after t+1 tokens (rollback reads it, S35 step 3)
    st_d = state.clone()
    y = deltanet.conv_prefill(x, hist, w)[0]
    for t in range(T):
        _, st_d = deltanet.delta_decode(
            deltanet.l2norm_qk(y[t, :H_k * S].view(H_k, S), EPS),
            deltanet.l2norm_qk(y[t, H_k * S:2 * H_k * S].view(H_k, S), EPS),
            y[t, 2 * H_k * S:].view(H_v, S), g[t], beta[t], st_d)
        torch.testing.assert_close(states[t], st_d, rtol=2e-5, atol=2e-5,
                                   check_device=False)


def test_verify_leaves_live_states_and_matches_kernels():
    _case_live(5, 5, 2, 5, 32, tag="live small")


def test_verify_rank_live_and_matches_kernels():
    _case_live(6, 8, **RANK, tag="live rank")


def test_verify_states_buffer_reused():
    # the model passes a static buffer larger than T (C11): verify must fill
    # the first T rows and leave the rest alone
    T, H_k, H_v, S, Tmax = 3, 2, 4, 32, 8
    x, hist, w, g, beta, state = _inputs(7, T, H_k, H_v, S)
    buf = torch.full((Tmax, H_v, S, S), float("nan"))
    out, states = deltanet.verify(x, hist, w, g, beta, state, H_k, states=buf)
    assert states is buf
    assert torch.isnan(buf[T:]).all(), "rows past T were written"
    _, st_ref, _ = _ref(x, hist, w, g, beta, state, H_k)
    assert _rel_err(states[:T], st_ref) <= TOL_REL_STATE


def test_verify_default_states_shape():
    T, H_k, H_v, S = 4, 2, 3, 16
    x, hist, w, g, beta, state = _inputs(8, T, H_k, H_v, S)
    out, states = deltanet.verify(x, hist, w, g, beta, state, H_k)
    assert states.shape == (T, H_v, S, S)
    with pytest.raises(AssertionError):
        deltanet.verify(x, hist, w, g, beta, state, H_k,
                        states=torch.empty(T - 1, H_v, S, S))
