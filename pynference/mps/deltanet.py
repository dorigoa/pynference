"""MPS (Metal) twin of the DeltaNet public functions (contract C17, S44).

Same signatures as the public functions of `pynference/deltanet.py` that
replace them on an MPS device: `prefill`, `decode`, `gates` and
`norm_gated_decode`. The public functions dispatch here at the top when the
input tensors live on MPS (C17); the Triton kernels never run there (the Mac
has no Triton, C16).

First version (S44 step 1, "prima corretto"): the vectorized torch
references of `pynference/deltanet.py` (`conv_prefill`, `delta_prefill`,
`l2norm_qk`, `norm_gated`) executed on MPS tensors, with the same in-place
state contract as the Triton kernels they replace — `conv_state` and `state`
are written in place, no implicit copies (MPS can copy non-contiguous
tensors, so the q/k/v splits are explicitly `.contiguous()`). S44 step 2
replaces the conv and delta pieces with Metal kernels
(`shaders/deltanet.metal`); the signatures stay.

Layouts and conventions are the ones of `pynference/deltanet.py`: post-conv
rows `C = (2*H_k + H_v) * S` split `q | k | v` (value head `h` uses key head
`h % H_k`, done inside `delta_prefill`), state `[H_v, S, S]` in natural
layout, delta output scaled by `1/sqrt(S)`, q/k L2-normalized with `qk_eps`
inside the rule (as the Triton kernels do, before the recurrence).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..deltanet import conv_prefill, delta_prefill, l2norm_qk, norm_gated


def _split_qkv(y, H_k: int, H_v: int, S: int):
    """Post-conv rows `[..., C]` -> q, k `[..., H_k, S]`, v `[..., H_v, S]`,
    each contiguous (the slices are non-contiguous views of `y`)."""
    C = y.shape[-1]
    assert C == (2 * H_k + H_v) * S, (C, H_k, H_v, S)
    shape = y.shape[:-1]
    q = y[..., :H_k * S].contiguous().view(*shape, H_k, S)
    k = y[..., H_k * S:2 * H_k * S].contiguous().view(*shape, H_k, S)
    v = y[..., 2 * H_k * S:].contiguous().view(*shape, H_v, S)
    return q, k, v


def prefill(x, conv_state, w, g, beta, state, n_key_heads, qk_eps=1e-6):
    """A token chunk through conv+SiLU and the gated delta rule on MPS.

    Same contract as the Triton `pynference.deltanet.prefill`: `conv_state`
    `[K-1, C]` and `state` `[H_v, S, S]` are updated **in place**; returns
    the raw delta output `[T, H_v, S]` scaled by `1/sqrt(S)`.
    """
    T, C = x.shape
    H_v, S, _ = state.shape
    y, _ = conv_prefill(x, conv_state, w, state_out=conv_state)
    q, k, v = _split_qkv(y, n_key_heads, H_v, S)
    q = l2norm_qk(q, qk_eps)
    k = l2norm_qk(k, qk_eps)
    out, _ = delta_prefill(q, k, v, g, beta, state, state_out=state)
    return out


def decode(x_new, conv_state, w, g, beta, state, n_key_heads, qk_eps=1e-6):
    """One token through conv+SiLU and the gated delta rule on MPS.

    Same contract as the Triton `pynference.deltanet.decode`: `conv_state`
    and `state` updated **in place**; returns `[H_v, S]` scaled by
    `1/sqrt(S)`.
    """
    H_v, S, _ = state.shape
    y, _ = conv_prefill(x_new.unsqueeze(0), conv_state, w, state_out=conv_state)
    q, k, v = _split_qkv(y[0], n_key_heads, H_v, S)
    q = l2norm_qk(q, qk_eps)
    k = l2norm_qk(k, qk_eps)
    out, _ = delta_prefill(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),
                           g.unsqueeze(0), beta.unsqueeze(0), state,
                           state_out=state)
    return out[0]


def gates(ab, a_log, dt_bias):
    """`(g, beta)`, each `[H_v]`: `g = a_log * softplus(alpha + dt_bias)`,
    `beta = sigmoid(beta_raw)` — the torch twin of `_delta_gates_k`
    (`F.softplus` has the same threshold 20 as the kernel's `tl.where`).
    `ab` is `[2*H_v] = [alpha | beta_raw]`."""
    H = a_log.shape[0]
    g = a_log * F.softplus(ab[:H] + dt_bias)
    beta = torch.sigmoid(ab[H:])
    return g, beta


def norm_gated_decode(y, z, w_norm, eps, out=None):
    """`norm_gated` for one token on MPS: y/z `[H_v, S]` (z rows may stride
    over a wider GEMV output — torch handles the strided view), `out` (when
    given) receives the result in place, like the Triton twin."""
    res = norm_gated(y, z, w_norm, eps)
    if out is None:
        return res
    out.copy_(res)
    return out