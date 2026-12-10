"""MPS (Metal) twin of the DeltaNet public functions (contract C17, S44).

Same signatures as the public functions of `pynference/deltanet.py` that
replace them on an MPS device: `prefill`, `decode`, `conv_decode`, `gates`,
`norm_gated_decode` and `norm_sigmoid_decode`. The public functions dispatch
here at the top when the input tensors live on MPS (C17); the Triton kernels
never run there (the Mac has no Triton, C16).

S44 step 1 ("prima corretto") ran the vectorized torch references of
`pynference/deltanet.py` on MPS tensors. S44 step 2 replaced the conv and
delta pieces with the Metal kernels of `shaders/deltanet.metal` (`_conv_metal`,
`_delta_metal` below), reproducing the Triton kernels: conv + SiLU one
channel at a time, the gated delta rule sequential in t with the [S, S]
state held per threadgroup (in registers there — the Mac caps threadgroup
memory at 32 KiB, less than the 64 KiB of an S=128 state). S45 step 2 gives
the decode its own T == 1 kernels (`conv_decode`, `delta_decode` of the same
shader, no staging buffer and no t loop) and turns `gates`,
`norm_gated_decode` and `norm_sigmoid_decode` into Metal kernels too. The
in-place state contract is unchanged — `conv_state` and `state` are written
in place, no implicit copies.

Layouts and conventions are the ones of `pynference/deltanet.py`: post-conv
rows `C = (2*H_k + H_v) * S` split `q | k | v` (value head `h` uses key head
`h % H_k`, done inside `delta_prefill`), state `[H_v, S, S]` in natural
layout, delta output scaled by `1/sqrt(S)`, q/k L2-normalized with `qk_eps`
inside the rule (as the Triton kernels do, before the recurrence).
"""
from __future__ import annotations

import torch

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


def _padded(n: int, group: int) -> int:
    return -(-n // group) * group


def _f32(t, name: str) -> torch.Tensor:
    if t.dtype != torch.float32:
        raise ValueError(f"{name} must be float32 on MPS, got {t.dtype}")
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    return t


def _conv_decode_metal(x, conv_state, w):
    """Metal conv1d + SiLU for one token (S45): x [C] -> y [C] float32, and
    the K-1 newest rows shifted into `conv_state` **in place** (one thread
    per channel, no staging buffer — like the Triton `_conv_decode_k`)."""
    C = x.shape[0]
    K = w.shape[1]
    x = _f32(x, "x_new")
    w = _f32(w, "w")
    if not (conv_state.dtype == torch.float32 and conv_state.is_contiguous()):
        raise ValueError("conv_state must be contiguous float32")
    y = torch.empty(C, dtype=torch.float32, device=x.device)
    lib = metal.library("deltanet")
    lib.conv_decode(x, conv_state, w, y, C, conv_state.stride(0), K,
                    threads=_padded(C, 256), group_size=256)
    return y


def _delta_decode_metal(y, g, beta, state, n_key_heads, qk_eps):
    """Metal gated delta rule for one token (S45): y [C] split q | k | v,
    g/beta [H_v], state [H_v, S, S] float32 updated **in place**; returns out
    [H_v, S] scaled by `1/sqrt(S)`. Same register scheme as `delta_prefill`
    without the t loop (T == 1)."""
    H_v, S, _ = state.shape
    assert S <= _MAX_S, f"delta_decode: S={S} > {_MAX_S} (shader MAXS)"
    if not (state.is_contiguous() and state.dtype == torch.float32):
        raise ValueError(f"state must be contiguous float32, got "
                         f"{state.dtype} contiguous={state.is_contiguous()}")
    nch = (S + _CHUNK - 1) // _CHUNK
    tp = max(32, -(-nch * S // 32) * 32)          # a multiple of the SIMD width
    assert tp <= _MAX_TP, f"delta_decode: TP={tp} > {_MAX_TP} (shader MAXTP)"
    g = _f32(g.contiguous(), "g")
    beta = _f32(beta.contiguous(), "beta")
    out = torch.empty((H_v, S), dtype=torch.float32, device=y.device)
    lib = metal.library("deltanet")
    lib.delta_decode(y, g, beta, state, out, n_key_heads, S, nch,
                     qk_eps, S ** -0.5,
                     threads=H_v * tp, group_size=tp)
    return out


def decode(x_new, conv_state, w, g, beta, state, n_key_heads, qk_eps=1e-6):
    """One token through conv+SiLU and the gated delta rule on MPS (the T == 1
    Metal kernels of S45).

    Same contract as the Triton `pynference.deltanet.decode`: `conv_state`
    and `state` updated **in place**; returns `[H_v, S]` scaled by
    `1/sqrt(S)`.
    """
    y = _conv_decode_metal(x_new, conv_state, w)
    return _delta_decode_metal(y, g, beta, state, n_key_heads, qk_eps)


def conv_decode(x_new, conv_state, w):
    """`(y, new_state)` like the torch `pynference.deltanet.conv_decode`:
    the caller's conv_state is **not** touched — the shifted history comes
    back as a fresh tensor."""
    st = conv_state.clone()
    y = _conv_decode_metal(x_new, st, w)
    return y, st


def verify(x, conv_state, w, g, beta, state, n_key_heads, qk_eps=1e-6,
           states=None):
    """`prefill` for a speculative chunk on MPS (S47, C11): the Metal twin of
    `pynference.deltanet.verify`, same contract — `conv_state` and `state`
    are **not** written (the conv runs on a scratch copy of the history that
    is thrown away; `rollback` rebuilds it from the raw rows the model kept),
    and the state after every token t goes to `states[t]`. Returns
    `(out [T, H_v, S] x 1/sqrt(S), states)`.

    `states` is allocated here when None; the model passes a static buffer
    `[T, H_v, S, S]` float32 whose address must survive (C11)."""
    T, C = x.shape
    H_v, S, S2 = state.shape
    assert S == S2
    assert states is None or (states.shape[0] >= T and states.shape[1:] == (H_v, S, S))
    if not (state.is_contiguous() and state.dtype == torch.float32):
        raise ValueError(f"state must be contiguous float32, got "
                         f"{state.dtype} contiguous={state.is_contiguous()}")
    hist = conv_state.clone()               # the scratch the Triton verify uses
    y = _conv_metal(x, hist, w)
    if states is None:
        states = torch.empty(T, H_v, S, S, dtype=torch.float32, device=x.device)
    out = torch.empty((T, H_v, S), dtype=torch.float32, device=x.device)
    nch = (S + _CHUNK - 1) // _CHUNK
    tp = max(32, -(-nch * S // 32) * 32)          # a multiple of the SIMD width
    assert S <= _MAX_S, f"delta_verify: S={S} > {_MAX_S} (shader MAXS)"
    assert tp <= _MAX_TP, f"delta_verify: TP={tp} > {_MAX_TP} (shader MAXTP)"
    g = g.contiguous().float()
    beta = beta.contiguous().float()
    lib = metal.library("deltanet")
    lib.delta_verify(y, g, beta, state, states, out, T, n_key_heads, S, nch,
                     qk_eps, S ** -0.5,
                     y.stride(0), g.stride(0), out.stride(0), states.stride(0),
                     threads=H_v * tp, group_size=tp)
    return out, states


def gates(ab, a_log, dt_bias):
    """`(g, beta)`, each `[H_v]`: `g = a_log * softplus(alpha + dt_bias)`,
    `beta = sigmoid(beta_raw)` — the Metal twin of `_delta_gates_k` (the
    softplus threshold 20 matches `F.softplus`). `ab` is `[2*H_v] =
    [alpha | beta_raw]`."""
    _f32(ab, "ab"), _f32(a_log, "a_log"), _f32(dt_bias, "dt_bias")
    H = a_log.shape[0]
    g = torch.empty(H, dtype=torch.float32, device=ab.device)
    beta = torch.empty_like(g)
    lib = metal.library("deltanet")
    lib.delta_gates(ab, a_log, dt_bias, g, beta, H,
                    threads=_padded(H, 256), group_size=256)
    return g, beta


def _norm_gated_metal(y, z, w_norm, eps, out, kernel):
    """The per-head RMSNorm + gate tail for one token (S45 Metal): y/z
    `[H_v, S]` (z rows may stride over a wider GEMV output), `out` receives
    the result."""
    H_v, S = y.shape
    _f32(y, "y")
    _f32(w_norm, "w_norm")
    if z.dtype != torch.float32:
        raise ValueError(f"z must be float32 on MPS, got {z.dtype}")
    if z.stride(-1) != 1:
        raise ValueError("z must be contiguous in the last dim")
    lib = metal.library("deltanet")
    getattr(lib, kernel)(y, z, w_norm, out, S, eps, z.stride(0),
                         threads=H_v * 128, group_size=128)
    return out


def norm_gated_decode(y, z, w_norm, eps, out=None):
    """`norm_gated` for one token on MPS: y/z `[H_v, S]` (z rows may stride
    over a wider GEMV output), `out` (when given) receives the result in
    place, like the Triton twin."""
    H_v, S = y.shape
    out = torch.empty(H_v, S, dtype=torch.float32, device=y.device) if out is None else out
    return _norm_gated_metal(y, z, w_norm, eps, out, "norm_gated")


def norm_sigmoid_decode(y, z, w_norm, eps, out=None):
    """`norm(x)*w*sigmoid(z)` for one token on MPS (Flash-Next's gate, S24):
    y/z `[H_v, S]` float32, `out` (when given) receives the result in place,
    like the Triton twin."""
    H_v, S = y.shape
    out = torch.empty(H_v, S, dtype=torch.float32, device=y.device) if out is None else out
    return _norm_gated_metal(y, z, w_norm, eps, out, "norm_sigmoid")