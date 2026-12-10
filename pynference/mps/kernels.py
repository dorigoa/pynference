"""MPS (Metal) twins of the fused decode kernels of `pynference/kernels.py`
(contract C17, S45).

Same signatures as the public functions they replace on an MPS device:
`rms_norm`, `add_norm`, `res_norm`, `norm_rope`, `gelu_mul`, `silu_mul_gu`,
`sigmoid_gate` (and, in `mps/deltanet.py` + the dispatches added there, the
DeltaNet pieces and `attn_decode`). The public functions dispatch here at the
top when the input tensors live on MPS; the Triton kernels never run there
(no Triton on the Mac, C16).

The Metal sources live in `shaders/norm.metal` (compiled once per process by
`metal.library`). Conventions, from S40 "Valori" and 3.4:

- activations and weights are float32 (the MPS GEMVs output fp32, the model
  loads the norm weights fp32); the twins check the dtype and fail loudly
  rather than read a raw pointer of the wrong type;
- only the KV cache is float16: `norm_rope` picks the `norm_rope_f16`
  variant when `out` is a half tensor;
- tensors go to the kernel contiguous in the last dim (S40: the kernels read
  the raw pointer); strided rows are passed as explicit strides;
- positions/slots/lengths are int64 device tensors (the decode buffers of
  the models are `torch.long`); a Python int is accepted and copied.
"""
from __future__ import annotations

import torch

from . import metal

#: threads per row of the norm kernels; must match TP of shaders/norm.metal
_TP = 256

#: group size of the elementwise and per-head kernels (a multiple of 32)
_GROUP = 256

#: dummy int64 tensor for the calls without a position (V rows of gemma4)
_dummy_pos: torch.Tensor | None = None


def _f32(t: torch.Tensor, name: str) -> torch.Tensor:
    if t.dtype != torch.float32:
        raise ValueError(f"{name} must be float32 on MPS, got {t.dtype}")
    if t.stride(-1) != 1:
        raise ValueError(f"{name} must be contiguous in the last dim")
    return t


def _i64(v, dev) -> torch.Tensor:
    """A 1-element (or [T]) int64 device tensor: the kernels read positions
    and slots from memory (as the Triton kernels do)."""
    global _dummy_pos
    if v is None:
        if _dummy_pos is None or _dummy_pos.device != dev:
            _dummy_pos = torch.zeros(1, dtype=torch.int64, device=dev)
        return _dummy_pos
    if torch.is_tensor(v):
        if v.dtype == torch.int64 and v.device == dev:
            return v
        return v.to(device=dev, dtype=torch.int64)
    return torch.tensor([v], dtype=torch.int64, device=dev)


def _i32(v, dev) -> torch.Tensor:
    """A 1-element int32 device tensor (the verify kernels read `pos0` and
    `n_len` from memory, as the Triton ones do); ints and other dtypes are
    converted, an int32 tensor on `dev` is passed through."""
    if torch.is_tensor(v):
        if v.dtype == torch.int32 and v.device == dev:
            return v
        return v.to(device=dev, dtype=torch.int32)
    return torch.tensor([v], dtype=torch.int32, device=dev)


def _group(threads: int) -> int:
    return min(_GROUP, max(32, threads))


def _padded(threads: int, group: int) -> int:
    return -(-threads // group) * group


def rms_norm(x: torch.Tensor, w: torch.Tensor | None, eps: float,
             out: torch.Tensor | None = None) -> torch.Tensor:
    """Row-wise RMSNorm over the last dim of a 2D tensor (float32 out),
    the MPS twin of `pynference.kernels.rms_norm`."""
    M, N = x.shape
    _f32(x, "x")
    if w is not None:
        _f32(w, "w")
    out = torch.empty(M, N, dtype=torch.float32, device=x.device) if out is None else out
    lib = metal.library("norm")
    lib.rms_norm(x, w if w is not None else x, out,
                 N, x.stride(0), out.stride(0), eps, 1 if w is not None else 0,
                 threads=M * _TP, group_size=_TP)
    return out


def add_norm(x, a, w1, eps, scale=None, w2=None, x_out=None, h_out=None):
    """Residual update x + rmsnorm(a)*w1 (times scale), plus the next RMSNorm
    if w2 is given — the MPS twin of `pynference.kernels.add_norm`."""
    M, N = x.shape
    _f32(x, "x"), _f32(a, "a"), _f32(w1, "w1")
    x_out = torch.empty_like(x) if x_out is None else x_out
    if w2 is not None and h_out is None:
        h_out = torch.empty_like(x)
    if w2 is not None:
        _f32(w2, "w2")
    lib = metal.library("norm")
    lib.add_norm(x, a, w1,
                 scale if scale is not None else w1,
                 w2 if w2 is not None else w1,
                 x_out, h_out if h_out is not None else x_out,
                 N, eps,
                 1 if scale is not None else 0, 1 if w2 is not None else 0,
                 threads=M * _TP, group_size=_TP)
    return (x_out, h_out) if w2 is not None else x_out


def res_norm(x, a, w2, eps, x_out=None, h_out=None):
    """Residual update x + a, plus the next RMSNorm of the sum (S22 decode),
    the MPS twin of `pynference.kernels.res_norm`."""
    M, N = x.shape
    _f32(x, "x"), _f32(a, "a"), _f32(w2, "w2")
    x_out = torch.empty_like(x) if x_out is None else x_out
    h_out = torch.empty_like(x) if h_out is None else h_out
    lib = metal.library("norm")
    lib.res_norm(x, a, w2, x_out, h_out, N, eps,
                 threads=M * _TP, group_size=_TP)
    return x_out, h_out


def norm_rope(x, w, eps, cos=None, sin=None, pos=None, out=None, slot=None):
    """x [T, H, D] (strided rows ok): per-head RMSNorm (weight w or none),
    NEOX RoPE on the first 2*cos.shape[1] dims at positions pos [T]. Writes
    to out [T, H, D], or into a KV cache out [H, S, D] at rows slot [T]
    (Gemma ring) — the MPS twin of `pynference.kernels.norm_rope`."""
    T, H, D = x.shape
    _f32(x, "x")
    if w is not None:
        _f32(w, "w")
    if out is None:
        out = torch.empty(T, H, D, dtype=torch.float32, device=x.device)
    if out.dtype == torch.float16:
        kernel = "norm_rope_f16"
    elif out.dtype == torch.float32:
        kernel = "norm_rope"
    else:
        raise ValueError(f"norm_rope: out must be float32 or float16, got {out.dtype}")
    if slot is None:
        so_t, so_h = out.stride(0), out.stride(1)
    else:
        so_t, so_h = out.stride(1), out.stride(0)
    half = cos.shape[1] if cos is not None else 0
    if half:
        cos = _f32(cos.contiguous(), "cos")
        sin = _f32(sin.contiguous(), "sin")
        pos = _i64(pos, x.device)
    else:
        cos = sin = x
        pos = _i64(None, x.device)
    has_slot = slot is not None
    # the kernels read POS/SLOT only when half_n/has_slot say so, but the
    # binding wants a tensor of the right type either way: the cached dummy
    # int64 stands in (no per-call allocation).
    slot_t = _i64(slot, x.device) if has_slot else _i64(None, x.device)
    lib = metal.library("norm")
    threads = T * H
    group = _group(threads)
    getattr(lib, kernel)(
        x, w if w is not None else x, cos, sin, pos, out, slot_t,
        T, H, D, x.stride(0), x.stride(1), so_t, so_h,
        half, eps, 1 if w is not None else 0, 1 if has_slot else 0,
        threads=_padded(threads, group), group_size=group)
    return out


def gelu_mul(gu: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """gu [M, 2F] = [gate | up] -> gelu_tanh(gate) * up, [M, F] — the MPS
    twin of `pynference.kernels.gelu_mul`."""
    M, F2 = gu.shape
    F = F2 // 2
    _f32(gu, "gu")
    out = torch.empty(M, F, dtype=torch.float32, device=gu.device) if out is None else out
    lib = metal.library("norm")
    threads = _padded(M * F, _GROUP)
    lib.gelu_mul(gu, out, M, F, threads=threads, group_size=_GROUP)
    return out


def silu_mul_gu(gu: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """gu [M, 2F] = [gate | up] merged rows -> silu(gate) * up, [M, F] — the
    MPS twin of `pynference.kernels.silu_mul_gu`."""
    M, F2 = gu.shape
    F = F2 // 2
    _f32(gu, "gu")
    out = torch.empty(M, F, dtype=torch.float32, device=gu.device) if out is None else out
    lib = metal.library("norm")
    threads = _padded(M * F, _GROUP)
    lib.silu_mul_gu(gu, out, M, F, threads=threads, group_size=_GROUP)
    return out


def sigmoid_gate(a: torch.Tensor, gu: torch.Tensor, head_dim: int) -> torch.Tensor:
    """a [M, Hq*D] float32, gu [M, 2*Hq*D] the raw interleaved attn_q
    projection; returns a * sigmoid(gate) — the MPS twin of
    `pynference.kernels.sigmoid_gate`."""
    M, ND = a.shape
    _f32(a, "a"), _f32(gu, "gu")
    out = torch.empty_like(a)
    lib = metal.library("norm")
    threads = _padded(M * ND, _GROUP)
    lib.sigmoid_gate(a, gu, out, M, ND, head_dim,
                     threads=threads, group_size=_GROUP)
    return out


# ---------------------------------------------------------------- decode attention
#: threads per threadgroup of the attention kernels; must match TPA of
#: shaders/attn.metal
_TPA = 128

#: max keys per split; must match MAXSP of shaders/attn.metal
_MAXSP = 1024


def attn_decode(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                n_len, n_split: int, split: int, out: torch.Tensor | None = None,
                ws=None, sinks: torch.Tensor | None = None) -> torch.Tensor:
    """q [Hq, D]; caches [Hkv, S, D] float16; n_len int tensor [1] = number
    of valid keys (slots 0..n-1). n_split * split must cover the largest n.
    sinks [Hq] (or None): softmax sinks per query head, added to the
    denominator only, as gpt-oss does (S16 map S3). Returns [Hq, D] float32 —
    the MPS twin of `pynference.kernels.attn_decode` (split of the context +
    combination, the partial softmax in fp32, shaders/attn.metal)."""
    Hq, D = q.shape
    Hkv, S, _ = k_cache.shape
    dev = q.device
    _f32(q, "q")
    for name, t in (("k_cache", k_cache), ("v_cache", v_cache)):
        if t.dtype != torch.float16:
            raise ValueError(f"{name} must be float16 on MPS, got {t.dtype}")
        if not (t.is_contiguous() and t.stride(-1) == 1):
            raise ValueError(f"{name} must be contiguous")
    if n_split > _MAXSP:
        raise ValueError(f"attn_decode: n_split {n_split} > {_MAXSP} (shader MAXSP)")
    if ws is None:
        ws = (torch.empty(Hq * n_split, device=dev), torch.empty(Hq * n_split, device=dev),
              torch.empty(Hq * n_split * D, device=dev))
    pm, pl, po = ws
    out = torch.empty(Hq, D, dtype=torch.float32, device=dev) if out is None else out
    n_len = _i64(n_len, dev)
    lib = metal.library("attn")
    lib.attn_decode(q, k_cache, v_cache, n_len, pm, pl, po,
                    S, D, Hq // Hkv, split, n_split,
                    threads=Hq * n_split * _TPA, group_size=_TPA)
    lib.attn_combine(pm, pl, po, sinks if sinks is not None else q, out,
                     n_split, D, 1 if sinks is not None else 0,
                     threads=Hq * _TPA, group_size=_TPA)
    return out


def attn_verify(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                k_new: torch.Tensor, v_new: torch.Tensor, key_pos: torch.Tensor,
                pos0, n_len, window: int, n_split: int, split: int,
                out: torch.Tensor | None = None, ws=None) -> torch.Tensor:
    """Verify T tokens on MPS (S47, C11): the twin of
    `pynference.kernels.attn_verify` (shaders/attn.metal `attn_verify`, and
    `attn_combine` unchanged — its `hq * NSP + sp` indexing is the verify's
    `pid * NSP + sp` over the T*Hq output rows).

    q [T, Hq, D] float32 (row i at position `pos0`+i, scale folded in);
    caches [Hkv, S, D] float16, read-only; k_new/v_new [T, Hkv, D] float16
    the rows the write would put in the cache; key_pos [S] int32 from
    `kv_key_pos`; pos0/n_len int tensors [1] (or ints). Returns [T, Hq, D]
    float32."""
    T, Hq, D = q.shape
    Hkv, S, _ = k_cache.shape
    dev = q.device
    _f32(q, "q")
    for name, t in (("k_cache", k_cache), ("v_cache", v_cache),
                    ("k_new", k_new), ("v_new", v_new)):
        if t.dtype != torch.float16:
            raise ValueError(f"{name} must be float16 on MPS, got {t.dtype}")
        if not (t.is_contiguous() and t.stride(-1) == 1):
            raise ValueError(f"{name} must be contiguous")
    if n_split > _MAXSP or split > _MAXSP:
        raise ValueError(f"attn_verify: n_split/split above {_MAXSP} (shader MAXSP)")
    if ws is None:
        ws = (torch.empty(T * Hq * n_split, device=dev), torch.empty(T * Hq * n_split, device=dev),
              torch.empty(T * Hq * n_split * D, device=dev))
    pm, pl, po = ws
    out = torch.empty(T * Hq, D, dtype=torch.float32, device=dev) if out is None else out
    kp = key_pos if (key_pos.dtype == torch.int32 and key_pos.device == dev) \
        else key_pos.to(device=dev, dtype=torch.int32)
    pos0 = _i32(pos0, dev)
    n_len = _i32(n_len, dev)
    lib = metal.library("attn")
    lib.attn_verify(q, k_cache, v_cache, k_new, v_new, kp, pos0, n_len, pm, pl, po,
                    T, Hq, Hkv, S, D, Hq // Hkv, window, split, n_split,
                    threads=T * Hq * n_split * _TPA, group_size=_TPA)
    lib.attn_combine(pm, pl, po, q, out, n_split, D, 0,
                     threads=T * Hq * _TPA, group_size=_TPA)
    return out.view(T, Hq, D)