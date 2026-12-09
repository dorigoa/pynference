"""MPS (Metal) twin of the DeltaNet public functions (contract C17, S44).

Same signatures as the public functions of `pynference/deltanet.py` that
replace them on an MPS device: `prefill`, `decode`, `gates` and
`norm_gated_decode`. The public functions dispatch here at the top when the
input tensors live on MPS (C17); the Triton kernels never run there (the Mac
has no Triton, C16).

S44 step 1 ("prima corretto") ran the vectorized torch references of
`pynference/deltanet.py` on MPS tensors. Step 2 replaces the conv and delta
pieces with the Metal kernels of `shaders/deltanet.metal` (`_conv_metal`,
`_delta_metal` below), reproducing the Triton kernels: conv + SiLU one
channel at a time, the gated delta rule sequential in t with the [S, S]
state held per threadgroup (in registers there — the Mac caps threadgroup
memory at 32 KiB, less than the 64 KiB of an S=128 state). The in-place
state contract is unchanged — `conv_state` and `state` are written in place,
no implicit copies — and `gates`/`norm_gated_decode` stay torch references.

Layouts and conventions are the ones of `pynference/deltanet.py`: post-conv
rows `C = (2*H_k + H_v) * S` split `q | k | v` (value head `h` uses key head
`h % H_k`, done inside `delta_prefill`), state `[H_v, S, S]` in natural
layout, delta output scaled by `1/sqrt(S)`, q/k L2-normalized with `qk_eps`
inside the rule (as the Triton kernels do, before the recurrence).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..deltanet import norm_gated
from . import metal

#: state rows per thread and caps of the delta kernel; must match CHUNK,
#: MAXS and MAXTP of shaders/deltanet.metal
_CHUNK = 32
_MAX_S = 128
_MAX_TP = 512


def _conv_metal(x, conv_state, w):
    """Metal conv1d + SiLU: x [T, C] -> y [T, C] float32, and the K-1 newest
    padded rows written into `conv_state` **in place** (staged through a
    second buffer and copied back, like the Triton `prefill`: the kernel
    reads ST and writes STN, since shifting ST in place would race across
    the channel blocks)."""
    T, C = x.shape
    K = w.shape[1]
    x = x.contiguous().float()
    w = w.contiguous().float()
    st = conv_state.contiguous()
    stn = torch.empty_like(st)
    y = torch.empty((T, C), dtype=torch.float32, device=x.device)
    lib = metal.library("deltanet")
    lib.conv_prefill(x, st, stn, w, y, T, C, K, threads=C, group_size=256)
    conv_state.copy_(stn)
    return y


def _delta_metal(y, g, beta, state, n_key_heads, qk_eps):
    """Metal gated delta rule on the post-conv rows: y [T, C] split q | k | v,
    g/beta [T, H_v], state [H_v, S, S] float32 updated **in place** (one
    threadgroup per value head, single writer); returns out [T, H_v, S]
    scaled by `1/sqrt(S)`. The q/k L2 norms happen inside the kernel."""
    T, C = y.shape
    H_v, S, _ = state.shape
    assert S <= _MAX_S, f"delta_prefill: S={S} > {_MAX_S} (shader MAXS)"
    if not (state.is_contiguous() and state.dtype == torch.float32):
        raise ValueError(f"state must be contiguous float32, got "
                         f"{state.dtype} contiguous={state.is_contiguous()}")
    nch = (S + _CHUNK - 1) // _CHUNK
    tp = max(32, -(-nch * S // 32) * 32)          # a multiple of the SIMD width
    assert tp <= _MAX_TP, f"delta_prefill: TP={tp} > {_MAX_TP} (shader MAXTP)"
    g = g.contiguous().float()
    beta = beta.contiguous().float()
    out = torch.empty((T, H_v, S), dtype=torch.float32, device=y.device)
    lib = metal.library("deltanet")
    lib.delta_prefill(y, g, beta, state, out, T, n_key_heads, S, nch,
                      qk_eps, S ** -0.5,
                      y.stride(0), g.stride(0), out.stride(0),
                      threads=H_v * tp, group_size=tp)
    return out


def prefill(x, conv_state, w, g, beta, state, n_key_heads, qk_eps=1e-6):
    """A token chunk through conv+SiLU and the gated delta rule on MPS.

    Same contract as the Triton `pynference.deltanet.prefill`: `conv_state`
    `[K-1, C]` and `state` `[H_v, S, S]` are updated **in place**; returns
    the raw delta output `[T, H_v, S]` scaled by `1/sqrt(S)`.
    """
    y = _conv_metal(x, conv_state, w)
    return _delta_metal(y, g, beta, state, n_key_heads, qk_eps)


def decode(x_new, conv_state, w, g, beta, state, n_key_heads, qk_eps=1e-6):
    """One token through conv+SiLU and the gated delta rule on MPS.

    Same contract as the Triton `pynference.deltanet.decode`: `conv_state`
    and `state` updated **in place**; returns `[H_v, S]` scaled by
    `1/sqrt(S)`.
    """
    y = _conv_metal(x_new.unsqueeze(0), conv_state, w)
    out = _delta_metal(y, g.unsqueeze(0), beta.unsqueeze(0), state,
                       n_key_heads, qk_eps)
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