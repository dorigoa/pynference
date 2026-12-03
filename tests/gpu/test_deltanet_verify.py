"""GPU tests for `pynference.deltanet.verify` (S35 step 1).

Run only inside a GPU job (2.4); skipped when the GPUs are hidden (e.g.
under scripts/cpu.sh). `verify` runs a chunk of `T = 1…8` proposed tokens
through the conv and the gated delta rule while leaving the live conv history
and the live `[H_v, S, S]` state untouched, and returns the state of **every**
step in a `[T, H_v, S, S]` buffer — the buffer `rollback` (S35 step 3) reads.

Reference pipeline: the vectorized torch chain of tests/gpu/test_deltanet.py
(conv+SiLU -> split -> L2 norm -> gated delta) in float64, driven one token at
a time so that it also yields the intermediate states. Acceptance is the S20
bar (state relative error <= 1e-4, output cosine >= 0.9999) on small shapes and
on the real per-rank Qwen3.8-27B shapes (24 value heads, S = 128), plus the
S35 checks: the live states come out bit-identical, every step of the buffer
matches its own reference, and the first step after a chain of decodes — the
step `rollback` re-runs — matches a plain decode.
"""
import numpy as np
import pytest

import torch

if not hasattr(torch, "xpu") or torch.xpu.device_count() == 0:
    pytest.skip("no XPU device available", allow_module_level=True)

from pynference import deltanet

DEV = torch.device("xpu", 0)
EPS = 1e-6
FULL = dict(H_k=16, H_v=48, S=128)
RANK = dict(H_k=8, H_v=24, S=128)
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


def _random_inputs(seed, T, H_k, H_v, S, K=4):
    torch.manual_seed(seed)
    C = (2 * H_k + H_v) * S
    x = torch.randn(T, C)
    hist = torch.randn(K - 1, C)
    w = torch.randn(C, K)
    g = -torch.rand(T, H_v) * 2.0
    beta = torch.rand(T, H_v)
    state = torch.randn(H_v, S, S)
    return x, hist, w, g, beta, state


def _ref_steps(x, hist, w, g, beta, state, H_k):
    """f64 reference, one token at a time: out [T,H_v,S], states [T,H_v,S,S],
    new conv history [K-1,C]."""
    x, hist, w, g, beta, state = (t.double() for t in (x, hist, w, g, beta, state))
    y, _ = deltanet.conv_prefill(x, hist, w)
    H_v, S, _ = state.shape
    T = x.shape[0]
    q = deltanet.l2norm_qk(y[:, :H_k * S].reshape(T, H_k, S), EPS)
    k = deltanet.l2norm_qk(y[:, H_k * S:2 * H_k * S].reshape(T, H_k, S), EPS)
    v = y[:, 2 * H_k * S:].reshape(T, H_v, S)
    out = torch.empty(T, H_v, S, dtype=torch.float64)
    states = torch.empty(T, H_v, S, S, dtype=torch.float64)
    st = state
    for t in range(T):
        o, st = deltanet.delta_prefill(q[t:t + 1], k[t:t + 1], v[t:t + 1],
                                      g[t:t + 1], beta[t:t + 1], st)
        out[t] = o[0]
        states[t] = st
    return out, states, deltanet.conv_prefill(x, hist, w)[1]


def _case(seed, T, H_k, H_v, S, K=4, tag=""):
    x, hist, w, g, beta, state = _random_inputs(seed, T, H_k, H_v, S, K)
    out_ref, st_ref, hist_ref = _ref_steps(x, hist, w, g, beta, state, H_k)
    hist_g, state_g = hist.to(DEV).clone(), state.to(DEV).clone()
    out, states = deltanet.verify(x.to(DEV), hist_g, w.to(DEV), g.to(DEV),
                                  beta.to(DEV), state_g, H_k)
    tag = tag or f"v {H_k}/{H_v}/{S}/T{T}/K{K}"
    assert states.shape == (T, H_v, S, S)
    # the live states belong to the sequence being verified: bit-untouched
    torch.testing.assert_close(hist_g.cpu(), hist, rtol=0, atol=0)
    torch.testing.assert_close(state_g.cpu(), state, rtol=0, atol=0)
    assert _rel_err(states.cpu(), st_ref) <= TOL_REL_STATE, f"states {tag}"
    assert _cos(out.cpu(), out_ref) >= TOL_COS_OUT, f"out {tag}"
    for t in range(T):                       # every step, not just the last
        assert _rel_err(states[t].cpu(), st_ref[t]) <= TOL_REL_STATE, \
            f"state t={t} {tag}"
    # the history verify computed in its scratch buffer is the prefill one
    torch.testing.assert_close(deltanet.conv_prefill(x.to(DEV), hist_g, w.to(DEV))[1].cpu(),
                               hist_ref.float(), rtol=0, atol=0)


def test_verify_small():
    _case(1, 5, 2, 4, 16, tag="v small")


def test_verify_small_k2():
    _case(2, 4, 2, 3, 16, K=2, tag="v K=2")


def test_verify_T1_to_T8_rank_shapes():
    # the card's requirement: T = 1…8 on the real per-rank shapes (24 heads, 128)
    for i, T in enumerate(range(1, 9)):
        _case(100 + i, T, **RANK, tag=f"v rank T={T}")


def test_verify_T8_full_shapes():
    _case(3, 8, **FULL, tag="v full")


def test_verify_matches_decode_step_by_step():
    # the state of step t is what a chain of t+1 decode calls leaves behind:
    # rollback (S35 step 3) copies exactly that into the live buffer
    H_k, H_v, S, T = 2, 5, 32, 6
    x, hist, w, g, beta, state = _random_inputs(4, T, H_k, H_v, S)
    hist_g, state_g = hist.to(DEV).clone(), state.to(DEV).clone()
    _, states = deltanet.verify(x.to(DEV), hist_g, w.to(DEV), g.to(DEV),
                                beta.to(DEV), state_g, H_k)
    st = state.to(DEV).clone()
    for t in range(T):
        # `decode` updates the state buffer in place and returns only the output
        deltanet.decode(x[t].to(DEV), hist_g, w.to(DEV), g[t].to(DEV),
                        beta[t].to(DEV), st, H_k)
        assert _rel_err(states[t].cpu(), st.cpu()) <= TOL_REL_STATE, f"t={t}"


def test_verify_first_step_after_decode():
    # the most sensitive case of the whole contract (S35 card): verify is
    # started from a state a decode chain produced, and its first step must
    # equal the decode step it replaces
    H_k, H_v, S, Td, Tv = 2, 4, 32, 3, 4
    x, hist, w, g, beta, state = _random_inputs(5, Td + Tv, H_k, H_v, S)
    hist_g, state_g = hist.to(DEV).clone(), state.to(DEV).clone()
    for t in range(Td):
        deltanet.decode(x[t].to(DEV), hist_g, w.to(DEV), g[t].to(DEV),
                        beta[t].to(DEV), state_g, H_k)
    out, states = deltanet.verify(x[Td:].to(DEV), hist_g, w.to(DEV),
                                  g[Td:].to(DEV), beta[Td:].to(DEV), state_g, H_k)
    hist_mid, state_mid = hist_g.cpu().clone(), state_g.cpu().clone()
    # the decode step verify replaces: same starting states, one token
    out_d = deltanet.decode(x[Td].to(DEV), hist_g, w.to(DEV), g[Td].to(DEV),
                            beta[Td].to(DEV), state_g, H_k)
    assert _rel_err(states[0].cpu(), state_g.cpu()) <= TOL_REL_STATE, "first state"
    assert _cos(out[0].cpu(), out_d.cpu()) >= TOL_COS_OUT, "first out"
    o1, s1, _ = _ref_steps(x[Td:Td + 1], hist_mid, w.cpu(), g[Td:Td + 1],
                           beta[Td:Td + 1], state_mid, H_k)
    assert _rel_err(states[0].cpu(), s1[0]) <= TOL_REL_STATE, "first state vs f64"
    assert _cos(out[0].cpu(), o1[0]) >= TOL_COS_OUT, "first out vs f64"


def test_verify_static_states_buffer():
    # the model hands verify a static [spec_max, H_v, S, S] buffer (C11): the
    # rows past T must not be touched, the replay must reuse the same address
    T, H_k, H_v, S, Tmax = 3, 8, 24, 128, 8
    x, hist, w, g, beta, state = _random_inputs(6, T, H_k, H_v, S)
    out_ref, st_ref, _ = _ref_steps(x, hist, w, g, beta, state, H_k)
    buf = torch.empty(Tmax, H_v, S, S, dtype=torch.float32, device=DEV)
    buf[T:].fill_(float("nan"))
    out, states = deltanet.verify(x.to(DEV), hist.to(DEV), w.to(DEV), g.to(DEV),
                                  beta.to(DEV), state.to(DEV), H_k, states=buf)
    assert states is buf and states.data_ptr() == buf.data_ptr()
    assert torch.isnan(buf[T:]).all(), "rows past T were written"
    assert _rel_err(states[:T].cpu(), st_ref) <= TOL_REL_STATE
