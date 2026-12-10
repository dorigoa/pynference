"""Fused Triton kernels for the decode step (batch 1).

Each one replaces a handful of small torch ops, so a transformer layer needs
~11 launches instead of ~90. All of them take positions/lengths from device
tensors, so a decode step can be captured once as an XPUGraph and replayed.
"""
from __future__ import annotations

import torch
from ._triton import triton, tl


def _np2(n: int) -> int:
    return triton.next_power_of_2(n)


def _is32(v, dev) -> torch.Tensor:
    """A 1-element int32 device tensor: kernels read positions/lengths from memory
    (device tensors keep a step capturable as a graph); a Python int is accepted for
    tests and one-off calls, where the copy does not matter."""
    if torch.is_tensor(v):
        return v if v.dtype == torch.int32 else v.to(torch.int32)
    return torch.tensor([v], dtype=torch.int32, device=dev)


# ---------------------------------------------------------------- RMSNorm
@triton.jit
def _rmsnorm_k(X, W, Y, N, stride_x, stride_y, eps, HAS_W: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    m = c < N
    x = tl.load(X + row * stride_x + c, mask=m, other=0.0).to(tl.float32)
    y = x * tl.rsqrt(tl.sum(x * x, 0) / N + eps)
    if HAS_W:
        y = y * tl.load(W + c, mask=m, other=0.0)
    tl.store(Y + row * stride_y + c, y, mask=m)


def rms_norm(x: torch.Tensor, w: torch.Tensor | None, eps: float, out: torch.Tensor | None = None) -> torch.Tensor:
    """Row-wise RMSNorm over the last dim of a 2D tensor (float32 out)."""
    if x.device.type == "mps":                       # C17: MPS twin
        from .mps import kernels as M
        return M.rms_norm(x, w, eps, out=out)
    M, N = x.shape
    out = torch.empty(M, N, dtype=torch.float32, device=x.device) if out is None else out
    _rmsnorm_k[(M,)](x, w if w is not None else x, out, N, x.stride(0), out.stride(0), eps,
                     HAS_W=w is not None, BLOCK=_np2(N), num_warps=8)
    return out


@triton.jit
def _add_norm_k(X, A, W1, S, W2, XO, HO, N, eps,
                HAS_S: tl.constexpr, HAS_W2: tl.constexpr, BLOCK: tl.constexpr):
    """XO = (X + rmsnorm(A) * W1) * S;  HO = rmsnorm(XO) * W2."""
    row = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    m = c < N
    a = tl.load(A + row * N + c, mask=m, other=0.0).to(tl.float32)
    a = a * tl.rsqrt(tl.sum(a * a, 0) / N + eps) * tl.load(W1 + c, mask=m, other=0.0)
    x = tl.load(X + row * N + c, mask=m, other=0.0) + a
    if HAS_S:
        x = x * tl.load(S)
    tl.store(XO + row * N + c, x, mask=m)
    if HAS_W2:
        h = x * tl.rsqrt(tl.sum(x * x, 0) / N + eps) * tl.load(W2 + c, mask=m, other=0.0)
        tl.store(HO + row * N + c, h, mask=m)


def add_norm(x, a, w1, eps, scale=None, w2=None, x_out=None, h_out=None):
    """Residual update x + rmsnorm(a)*w1 (times scale), plus the next RMSNorm if w2 is given."""
    if x.device.type == "mps":                       # C17: MPS twin
        from .mps import kernels as M
        return M.add_norm(x, a, w1, eps, scale=scale, w2=w2,
                          x_out=x_out, h_out=h_out)
    M, N = x.shape
    x_out = torch.empty_like(x) if x_out is None else x_out
    if w2 is not None and h_out is None:
        h_out = torch.empty_like(x)
    _add_norm_k[(M,)](x, a, w1, scale if scale is not None else w1, w2 if w2 is not None else w1,
                      x_out, h_out if h_out is not None else x_out, N, eps,
                      HAS_S=scale is not None, HAS_W2=w2 is not None, BLOCK=_np2(N), num_warps=8)
    return (x_out, h_out) if w2 is not None else x_out


# ---------------------------------------------------------------- raw residual + norm (qwen35, S22)
@triton.jit
def _res_norm_k(X, A, W2, XO, HO, N, eps, BLOCK: tl.constexpr):
    """XO = X + A;  HO = rmsnorm(XO) * W2. Unlike `add_norm` (gemma4, which
    normalizes the *block output* before the residual) qwen35 adds the block
    output raw and normalizes the sum, so this is a separate kernel."""
    row = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    m = c < N
    x = tl.load(X + row * N + c, mask=m, other=0.0).to(tl.float32) \
        + tl.load(A + row * N + c, mask=m, other=0.0).to(tl.float32)
    tl.store(XO + row * N + c, x, mask=m)
    h = x * tl.rsqrt(tl.sum(x * x, 0) / N + eps) * tl.load(W2 + c, mask=m, other=0.0)
    tl.store(HO + row * N + c, h, mask=m)


def res_norm(x, a, w2, eps, x_out=None, h_out=None):
    """Residual update x + a, plus the next RMSNorm of the sum (S22 decode)."""
    if x.device.type == "mps":                       # C17: MPS twin
        from .mps import kernels as M
        return M.res_norm(x, a, w2, eps, x_out=x_out, h_out=h_out)
    M, N = x.shape
    x_out = torch.empty_like(x) if x_out is None else x_out
    h_out = torch.empty_like(x) if h_out is None else h_out
    _res_norm_k[(M,)](x, a, w2, x_out, h_out, N, eps, BLOCK=_np2(N), num_warps=8)
    return x_out, h_out


# ---------------------------------------------------------------- head norm + RoPE (+ store into KV cache)
@triton.jit
def _norm_rope_k(X, W, COS, SIN, POS, OUT, SLOT, D, stride_xt, stride_xh, stride_ot, stride_oh, eps,
                 HALF: tl.constexpr, HAS_W: tl.constexpr, HAS_SLOT: tl.constexpr, BLOCK_D: tl.constexpr):
    t = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, BLOCK_D)
    m = d < D
    base = X + t * stride_xt + h * stride_xh
    x = tl.load(base + d, mask=m, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, 0) / D + eps)
    x = x * r
    if HAS_W:
        x = x * tl.load(W + d, mask=m, other=0.0)
    if HALF > 0:
        rot = d < 2 * HALF
        p = tl.where(d < HALF, d + HALF, d - HALF)
        xp = tl.load(base + p, mask=rot, other=0.0).to(tl.float32) * r
        if HAS_W:
            xp = xp * tl.load(W + p, mask=rot, other=0.0)
        pos = tl.load(POS + t)
        i = d % HALF
        cs = tl.load(COS + pos * HALF + i, mask=rot, other=1.0)
        sn = tl.load(SIN + pos * HALF + i, mask=rot, other=0.0)
        sgn = tl.where(d < HALF, -1.0, 1.0)
        x = tl.where(rot, x * cs + sgn * xp * sn, x)
    row = t
    if HAS_SLOT:
        row = tl.load(SLOT + t)
    tl.store(OUT + row * stride_ot + h * stride_oh + d, x, mask=m)


def norm_rope(x, w, eps, cos=None, sin=None, pos=None, out=None, slot=None):
    """x [T, H, D] (strided view ok): per-head RMSNorm (weight w or none), NEOX RoPE on the
    first 2*cos.shape[1] dims at positions pos [T]. Writes to out [T, H, D], or into a KV
    cache out [H, S, D] at rows slot [T]."""
    if x.device.type == "mps":                       # C17: MPS twin
        from .mps import kernels as M
        return M.norm_rope(x, w, eps, cos=cos, sin=sin, pos=pos, out=out, slot=slot)
    T, H, D = x.shape
    if out is None:
        out = torch.empty(T, H, D, dtype=torch.float32, device=x.device)
    if slot is None:
        so_t, so_h = out.stride(0), out.stride(1)
    else:
        so_t, so_h = out.stride(1), out.stride(0)
    half = cos.shape[1] if cos is not None else 0
    _norm_rope_k[(T, H)](x, w if w is not None else x, cos if half else x, sin if half else x,
                         pos if half else x, out, slot if slot is not None else x, D,
                         x.stride(0), x.stride(1), so_t, so_h, eps,
                         HALF=half, HAS_W=w is not None, HAS_SLOT=slot is not None,
                         BLOCK_D=_np2(D), num_warps=4)
    return out


# ---------------------------------------------------------------- bias + RoPE (no norm) + KV store
@triton.jit
def _bias_rope_k(X, B, COS, SIN, POS, OUT, SLOT, D,
                 stride_xt, stride_xh, stride_ot, stride_oh, SCALE,
                 HALF: tl.constexpr, HAS_SLOT: tl.constexpr, BLOCK_D: tl.constexpr):
    """gpt-oss decode head op (S18): x + bias, NEOX RoPE on the first 2*HALF dims,
    times a score scale, store. No norm anywhere (gpt-oss has no q/k/v norms)."""
    t = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, BLOCK_D)
    m = d < D
    base = X + t * stride_xt + h * stride_xh
    x = tl.load(base + d, mask=m, other=0.0).to(tl.float32) + tl.load(B + h * D + d, mask=m, other=0.0)
    if HALF > 0:
        rot = d < 2 * HALF
        p = tl.where(d < HALF, d + HALF, d - HALF)
        xp = tl.load(base + p, mask=rot, other=0.0).to(tl.float32) + tl.load(B + h * D + p, mask=rot, other=0.0)
        pos = tl.load(POS + t)
        i = d % HALF
        cs = tl.load(COS + pos * HALF + i, mask=rot, other=1.0)
        sn = tl.load(SIN + pos * HALF + i, mask=rot, other=0.0)
        sgn = tl.where(d < HALF, -1.0, 1.0)
        x = tl.where(rot, x * cs + sgn * xp * sn, x)
    x = x * SCALE
    row = t
    if HAS_SLOT:
        row = tl.load(SLOT + t)
    tl.store(OUT + row * stride_ot + h * stride_oh + d, x, mask=m)


def bias_rope(x, bias, cos=None, sin=None, pos=None, scale=1.0, out=None, slot=None):
    """x [T, H, D] (strided view ok): + bias [H, D], NEOX RoPE on the first
    2*cos.shape[1] dims at positions pos [T] (skip rope if cos is None), * scale.
    Writes to out [T, H, D], or into a KV cache out [H, S, D] at rows slot [T].
    gpt-oss decode (S18): q gets the attention score scale (kernels.attn_decode
    scores at 1.0), k/v stay at 1.0; sinks are unscaled, they are logits."""
    T, H, D = x.shape
    if out is None:
        out = torch.empty(T, H, D, dtype=torch.float32, device=x.device)
    if slot is None:
        so_t, so_h = out.stride(0), out.stride(1)
    else:
        so_t, so_h = out.stride(1), out.stride(0)
    half = cos.shape[1] if cos is not None else 0
    _bias_rope_k[(T, H)](x, bias, cos if half else x, sin if half else x,
                         pos if half else x, out, slot if slot is not None else x, D,
                         x.stride(0), x.stride(1), so_t, so_h, scale,
                         HALF=half, HAS_SLOT=slot is not None,
                         BLOCK_D=_np2(D), num_warps=4)
    return out


# ---------------------------------------------------------------- GPT-OSS swiglu_oai
@triton.jit
def _swiglu_oai_k(G, U, Y, N, stride_g, stride_u, stride_y, alpha, limit, BLOCK: tl.constexpr):
    """y = min(g, limit) * sigmoid(alpha * min(g, limit)) * (clamp(u, +-limit) + 1)."""
    row = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < N
    g = tl.load(G + row * stride_g + c, mask=m, other=0.0)
    u = tl.load(U + row * stride_u + c, mask=m, other=0.0)
    g = tl.minimum(g, limit)
    u = tl.minimum(tl.maximum(u, -limit), limit)
    tl.store(Y + row * stride_y + c, g * tl.sigmoid(alpha * g) * (u + 1.0), mask=m)


def swiglu_oai(g: torch.Tensor, u: torch.Tensor, out: torch.Tensor | None = None,
               alpha: float = 1.702, limit: float = 7.0) -> torch.Tensor:
    """MoE decode activation (gpt-oss): replaces the torch swiglu_oai chain
    (moe.swiglu_oai is the CPU reference), S18."""
    M, N = g.shape
    out = torch.empty(M, N, dtype=torch.float32, device=g.device) if out is None else out
    _swiglu_oai_k[(M, triton.cdiv(N, 1024))](g, u, out, N, g.stride(0), u.stride(0),
                                             out.stride(0), alpha, limit,
                                             BLOCK=1024, num_warps=4)
    return out


# ---------------------------------------------------------------- GELU(tanh)(gate) * up
@triton.jit
def _gelu_mul_k(GU, Y, F, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < F
    g = tl.load(GU + row * 2 * F + c, mask=m, other=0.0)
    u = tl.load(GU + row * 2 * F + F + c, mask=m, other=0.0)
    z = 0.7978845608028654 * (g + 0.044715 * g * g * g)
    t = 1.0 - 2.0 / (tl.exp(2.0 * z) + 1.0)          # tanh(z)
    tl.store(Y + row * F + c, 0.5 * g * (1.0 + t) * u, mask=m)


def gelu_mul(gu: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """gu [M, 2F] = [gate | up] -> gelu_tanh(gate) * up, [M, F]."""
    if gu.device.type == "mps":                      # C17: MPS twin
        from .mps import kernels as M
        return M.gelu_mul(gu, out=out)
    M, F2 = gu.shape
    F = F2 // 2
    out = torch.empty(M, F, dtype=torch.float32, device=gu.device) if out is None else out
    _gelu_mul_k[(M, triton.cdiv(F, 1024))](gu, out, F, BLOCK=1024, num_warps=4)
    return out


# ---------------------------------------------------------------- SwiGLU(gate) * up, merged rows (qwen35 FFN, S22)
@triton.jit
def _silu_mul_gu_k(GU, Y, F, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < F
    g = tl.load(GU + row * 2 * F + c, mask=m, other=0.0)
    u = tl.load(GU + row * 2 * F + F + c, mask=m, other=0.0)
    tl.store(Y + row * F + c, g * tl.sigmoid(g) * u, mask=m)


def silu_mul_gu(gu: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """gu [M, 2F] = [gate | up] merged rows (one GEMV) -> silu(gate) * up, [M, F]
    (S22 decode FFN; the prefill path keeps the separate gate/up GEMVs)."""
    if gu.device.type == "mps":                      # C17: MPS twin
        from .mps import kernels as M
        return M.silu_mul_gu(gu, out=out)
    M, F2 = gu.shape
    F = F2 // 2
    out = torch.empty(M, F, dtype=torch.float32, device=gu.device) if out is None else out
    _silu_mul_gu_k[(M, triton.cdiv(F, 1024))](gu, out, F, BLOCK=1024, num_warps=4)
    return out


# ---------------------------------------------------------------- attention output gate (qwen35, S22)
@triton.jit
def _sigmoid_gate_k(A, GU, Y, ND, D, BLOCK: tl.constexpr):
    """a [M, Hq*D] *= sigmoid(gate), where gate is rows D..2D of each 2*D head
    block of the attn_q projection `gu` [M, 2*Hq*D] (Mappa B.2/B.6). Reading
    the interleaved rows directly avoids the strided-slice copy the torch
    `a * sigmoid(qg.view(...)[..., D:])` chain needs."""
    row = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < ND
    h = c // D
    d = c - h * D
    a = tl.load(A + row * ND + c, mask=m, other=0.0)
    g = tl.load(GU + row * 2 * ND + (h * 2 + 1) * D + d, mask=m, other=0.0)
    tl.store(Y + row * ND + c, a * tl.sigmoid(g), mask=m)


def sigmoid_gate(a: torch.Tensor, gu: torch.Tensor, head_dim: int) -> torch.Tensor:
    """a [M, Hq*D] float32, gu [M, Hq*2*D] the raw attn_q projection; returns
    a * sigmoid(gate) (S22 decode; scale stays in `a` — q_norm_dec)."""
    if a.device.type == "mps":                       # C17: MPS twin
        from .mps import kernels as M
        return M.sigmoid_gate(a, gu, head_dim)
    M, ND = a.shape
    out = torch.empty_like(a)
    _sigmoid_gate_k[(M, triton.cdiv(ND, 1024))](a, gu, out, ND, head_dim, BLOCK=1024, num_warps=4)
    return out


# ---------------------------------------------------------------- decode attention (1 query token, GQA)
@triton.jit
def _attn_decode_k(Q, K, V, NLEN, PM, PL, PO, S, D, G, SPLIT,
                   BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr):
    """One program per (query head, split of the keys): partial softmax over keys
    [split*SPLIT, min((split+1)*SPLIT, n)), scale 1.0. K/V cache [Hkv, S, D]."""
    hq = tl.program_id(0)
    sp = tl.program_id(1)
    nsp = tl.num_programs(1)
    hk = hq // G
    d = tl.arange(0, BLOCK_D)
    dm = d < D
    q = tl.load(Q + hq * D + d, mask=dm, other=0.0).to(tl.float32)
    n = tl.load(NLEN)
    start = sp * SPLIT
    end = tl.minimum(start + SPLIT, n)
    m_i = tl.max(tl.full((BLOCK_S,), -float("inf"), tl.float32), 0)
    l_i = tl.sum(tl.zeros((BLOCK_S,), dtype=tl.float32), 0)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    kb = K + hk * S * D
    vb = V + hk * S * D
    for s0 in range(start, end, BLOCK_S):
        s = s0 + tl.arange(0, BLOCK_S)
        sm = s < end
        k = tl.load(kb + s[:, None] * D + d[None, :], mask=sm[:, None] & dm[None, :], other=0.0).to(tl.float32)
        sc = tl.sum(k * q[None, :], axis=1)
        sc = tl.where(sm, sc, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(sc - m_new)
        v = tl.load(vb + s[:, None] * D + d[None, :], mask=sm[:, None] & dm[None, :], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        l_i = l_i * alpha + tl.sum(p, 0)
        m_i = m_new
    idx = hq * nsp + sp
    tl.store(PM + idx, m_i)
    tl.store(PL + idx, l_i)
    tl.store(PO + idx * D + d, acc, mask=dm)


@triton.jit
def _attn_combine_k(PM, PL, PO, SINKS, O, NSP, D, BLOCK_SP: tl.constexpr, BLOCK_D: tl.constexpr,
                    HAS_SINK: tl.constexpr):
    hq = tl.program_id(0)
    sp = tl.arange(0, BLOCK_SP)
    spm = sp < NSP
    d = tl.arange(0, BLOCK_D)
    dm = d < D
    m = tl.load(PM + hq * NSP + sp, mask=spm, other=-float("inf"))
    l = tl.load(PL + hq * NSP + sp, mask=spm, other=0.0)
    mx = tl.max(m, 0)
    if HAS_SINK:
        sink = tl.load(SINKS + hq)
        mx = tl.maximum(mx, sink)
    w = tl.where(spm & (m > -float("inf")), tl.exp(m - mx), 0.0)
    o = tl.load(PO + (hq * NSP + sp)[:, None] * D + d[None, :], mask=spm[:, None] & dm[None, :], other=0.0)
    den = tl.sum(w * l, 0)
    if HAS_SINK:
        den = den + tl.exp(sink - mx)
    out = tl.sum(w[:, None] * o, axis=0) / den
    tl.store(O + hq * D + d, out, mask=dm)


def attn_decode(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, n_len: torch.Tensor,
                n_split: int, split: int, out: torch.Tensor | None = None, ws=None,
                sinks: torch.Tensor | None = None) -> torch.Tensor:
    """q [Hq, D]; caches [Hkv, S, D]; n_len int tensor [1] = number of valid keys (slots 0..n-1).
    n_split * split must cover the largest n. sinks [Hq] (or None): softmax sinks per query head,
    added to the denominator only, as gpt-oss does (S16 map S3). Returns [Hq, D] float32."""
    if q.device.type == "mps":                       # C17: MPS twin
        from .mps import kernels as M
        return M.attn_decode(q, k_cache, v_cache, n_len, n_split, split,
                             out=out, ws=ws, sinks=sinks)
    Hq, D = q.shape
    Hkv, S, _ = k_cache.shape
    dev = q.device
    if ws is None:
        ws = (torch.empty(Hq * n_split, device=dev), torch.empty(Hq * n_split, device=dev),
              torch.empty(Hq * n_split * D, device=dev))
    pm, pl, po = ws
    out = torch.empty(Hq, D, dtype=torch.float32, device=dev) if out is None else out
    bs = 16 if D >= 512 else 32
    _attn_decode_k[(Hq, n_split)](q, k_cache, v_cache, n_len, pm, pl, po, S, D, Hq // Hkv, split,
                                  BLOCK_S=bs, BLOCK_D=_np2(D), num_warps=4)
    _attn_combine_k[(Hq,)](pm, pl, po, sinks if sinks is not None else q, out, n_split, D,
                           BLOCK_SP=max(_np2(n_split), 2), BLOCK_D=_np2(D), num_warps=4,
                           HAS_SINK=sinks is not None)
    return out


# ---------------------------------------------------------------- verify attention (T queries, S31)
@triton.jit
def _attn_verify_k(Q, KC, VC, KN, VN, KPOS, POS0, NLEN, PM, PL, PO,
                   T, HQ, HKV, S, D, G, WND, SPLIT,
                   BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_T: tl.constexpr,
                   HAS_W: tl.constexpr):
    """T query rows against a read-only KV cache plus the T new rows (speculative
    verify): one program per ([row, head] pair, split of the slots). Q [T,Hq,D],
    caches [Hkv,S,D], new rows [T,Hkv,D]. Row i sits at position POS0+i; slot s
    holds position KPOS[s] (-1 = empty) and is visible when POS0+i-KPOS[s] is in
    [0, WND) (HAS_W: sliding window, else every written slot). The T new rows are
    added by split 0 only, so every key is counted exactly once. Scale 1.0."""
    pid = tl.program_id(0)
    sp = tl.program_id(1)
    nsp = tl.num_programs(1)
    i = pid // HQ
    hq = pid % HQ
    hk = hq // G
    d = tl.arange(0, BLOCK_D)
    dm = d < D
    q = tl.load(Q + pid * D + d, mask=dm, other=0.0).to(tl.float32)
    pos = tl.load(POS0) + i
    n = tl.load(NLEN)
    start = sp * SPLIT
    end = tl.minimum(start + SPLIT, n)
    m_i = tl.max(tl.full((BLOCK_S,), -float("inf"), tl.float32), 0)
    l_i = tl.sum(tl.zeros((BLOCK_S,), dtype=tl.float32), 0)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    kb = KC + hk * S * D
    vb = VC + hk * S * D
    for s0 in range(start, end, BLOCK_S):
        s = s0 + tl.arange(0, BLOCK_S)
        sm = s < end
        kp = tl.load(KPOS + s, mask=sm, other=-1)
        vis = sm & (kp >= 0) & (pos >= kp)
        if HAS_W:
            vis = vis & (pos - kp < WND)
        k = tl.load(kb + s[:, None] * D + d[None, :], mask=sm[:, None] & dm[None, :], other=0.0).to(tl.float32)
        sc = tl.sum(k * q[None, :], axis=1)
        sc = tl.where(vis, sc, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 0))
        alpha = tl.where(m_new > -float("inf"), tl.exp(m_i - m_new), 0.0)
        p = tl.where(vis, tl.exp(sc - m_new), 0.0)
        v = tl.load(vb + s[:, None] * D + d[None, :], mask=sm[:, None] & dm[None, :], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        l_i = l_i * alpha + tl.sum(p, 0)
        m_i = m_new
    if sp == 0:                    # the new rows: row i' is visible to row i when i' <= i
        ip = tl.arange(0, BLOCK_T)
        visn = (ip <= i) & (ip < T)
        if HAS_W:
            visn = visn & (i - ip < WND)
        off = (ip[:, None] * HKV + hk) * D + d[None, :]
        msk = visn[:, None] & dm[None, :]
        k = tl.load(KN + off, mask=msk, other=0.0).to(tl.float32)
        sc = tl.sum(k * q[None, :], axis=1)
        sc = tl.where(visn, sc, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 0))
        alpha = tl.where(m_new > -float("inf"), tl.exp(m_i - m_new), 0.0)
        p = tl.where(visn, tl.exp(sc - m_new), 0.0)
        v = tl.load(VN + off, mask=msk, other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        l_i = l_i * alpha + tl.sum(p, 0)
        m_i = m_new
    idx = pid * nsp + sp
    tl.store(PM + idx, m_i)
    tl.store(PL + idx, l_i)
    tl.store(PO + idx * D + d, acc, mask=dm)


def kv_key_pos(n_past: int, n_slots: int, window: int, device,
               dtype: torch.dtype = torch.int32) -> torch.Tensor:
    """Position held by each of the `n_slots` KV slots after `n_past` tokens
    (-1 = never written): slot j of a sliding layer (ring of `window` slots,
    position p in slot p % window) holds the latest written position == j
    (mod window); a full layer has slot j = position j.

    A layer passes `n_slots` == `window` for a ring and `window` == 0 with
    `n_slots` == max_ctx for a full cache.

    This is the truth about the cache only as long as the cache holds exactly the
    `n_past` tokens: the T rows a `verify` writes are the ones `attn_verify` would
    put in the cache, so `rollback` must restore the rows it saved (3.7) — a
    rejected row keeps sitting in a slot, and here it would be reported with the
    position of the row it overwrote (`pos0 + i - window`), which is inside the
    window of every later query. During the `verify` itself the rows the queries
    are about to overwrite are therefore the OLD ones, and `pos >= key_pos` is
    what keeps a rejected row from being read by a row that does not precede it."""
    j = torch.arange(n_slots, device=device)
    if window:
        kp = (n_past - 1) - torch.remainder(n_past - 1 - j, window)
    else:
        kp = torch.where(j < n_past, j, j * 0 - 1)
    return torch.where(kp >= 0, kp, j * 0 - 1).to(dtype)


def attn_verify(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                k_new: torch.Tensor, v_new: torch.Tensor, key_pos: torch.Tensor,
                pos0, n_len, window: int, n_split: int, split: int,
                out: torch.Tensor | None = None, ws=None) -> torch.Tensor:
    """Verify T tokens: q [T, Hq, D] (row i at position pos0+i), caches [Hkv, S, D]
    read-only, k_new/v_new [T, Hkv, D] the rows that the write would put in the cache,
    key_pos [S] from `kv_key_pos`, pos0/n_len int32/int64 tensors [1] (position of row 0,
    number of slots to scan), window (0 = full attention). Returns [T, Hq, D] float32."""
    if q.device.type == "mps":                       # C17: MPS twin (S47)
        from .mps import kernels as M
        return M.attn_verify(q, k_cache, v_cache, k_new, v_new, key_pos, pos0,
                             n_len, window, n_split, split, out=out, ws=ws)
    T, Hq, D = q.shape
    Hkv, S, _ = k_cache.shape
    dev = q.device
    if ws is None:
        ws = (torch.empty(T * Hq * n_split, device=dev), torch.empty(T * Hq * n_split, device=dev),
              torch.empty(T * Hq * n_split * D, device=dev))
    pm, pl, po = ws
    out = torch.empty(T * Hq, D, dtype=torch.float32, device=dev) if out is None else out
    bs = 16 if D >= 512 else 32
    _attn_verify_k[(T * Hq, n_split)](
        q, k_cache, v_cache, k_new, v_new, key_pos, _is32(pos0, dev), _is32(n_len, dev),
        pm, pl, po, T, Hq, Hkv, S, D, Hq // Hkv, window, split,
        BLOCK_S=bs, BLOCK_D=_np2(D), BLOCK_T=_np2(T), HAS_W=bool(window), num_warps=4)
    _attn_combine_k[(T * Hq,)](pm, pl, po, q, out, n_split, D,
                               BLOCK_SP=max(_np2(n_split), 2), BLOCK_D=_np2(D), num_warps=4,
                               HAS_SINK=False)
    return out.view(T, Hq, D)


# ---------------------------------------------------------------- QSA decode attention (S25)
@triton.jit
def _qsa_attn_decode_k(Q, K, V, IDX, O, NSEL, S, D, G, KSTRIDE, SCALE,
                       BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    """One program per query head: GQA attention over a GATHERED cell set —
    the keep-set of the lightning indexer for one decode token. IDX is int32
    [NSEL] of cache cell ids, negative = padding slot (skipped). K/V caches
    are cell-major [S, Hkv, D] (the QSA state layout), so a row lives at
    `cell * KSTRIDE` with `KSTRIDE = Hkv * D`; q [Hq, D] already carries
    SCALE, out [Hq, D] float32. The kept set is bounded by top_k + tail
    (~2054 cells), so — unlike attn_decode — one kernel, no split/combine."""
    hq = tl.program_id(0)
    hk = hq // G
    d = tl.arange(0, BLOCK_D)
    dm = d < D
    q = tl.load(Q + hq * D + d, mask=dm, other=0.0).to(tl.float32) * SCALE
    m_i = tl.max(tl.full((BLOCK_N,), -float("inf"), tl.float32), 0)
    l_i = tl.sum(tl.zeros((BLOCK_N,), dtype=tl.float32), 0)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    kb = K + hk * D
    vb = V + hk * D
    for n0 in range(0, NSEL, BLOCK_N):
        i = n0 + tl.arange(0, BLOCK_N)
        im = i < NSEL
        cell = tl.load(IDX + i, mask=im, other=-1)
        valid = im & (cell >= 0)
        c = tl.where(valid, cell, 0)
        k = tl.load(kb + c[:, None] * KSTRIDE + d[None, :],
                    mask=valid[:, None] & dm[None, :], other=0.0).to(tl.float32)
        sc = tl.sum(k * q[None, :], axis=1)
        sc = tl.where(valid, sc, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(sc - m_new)
        v = tl.load(vb + c[:, None] * KSTRIDE + d[None, :],
                    mask=valid[:, None] & dm[None, :], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        l_i = l_i * alpha + tl.sum(p, 0)
        m_i = m_new
    tl.store(O + hq * D + d, acc / l_i, mask=dm)


def qsa_attn_decode(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                    idx: torch.Tensor, scale: float, out: torch.Tensor | None = None) -> torch.Tensor:
    """q [Hq, D]; cell-major caches [S, Hkv, D]; idx int32 [M] of cache cell
    ids to attend (negative entries are padding and skipped); scale = 1/sqrt(D)
    folded into q. Returns [Hq, D] float32 (S25 QSA decode)."""
    Hq, D = q.shape
    S, Hkv, _ = k_cache.shape
    if idx.dtype != torch.int32:
        idx = idx.to(torch.int32)
    out = torch.empty(Hq, D, dtype=torch.float32, device=q.device) if out is None else out
    _qsa_attn_decode_k[(Hq,)](q, k_cache, v_cache, idx, out, idx.shape[0],
                              S, D, Hq // Hkv, Hkv * D, scale,
                              BLOCK_N=64, BLOCK_D=_np2(D), num_warps=4)
    return out


# ---------------------------------------------------------------- self-test
def _selftest():
    torch.manual_seed(0)
    dev = torch.device("xpu", 0)
    eps = 1e-6

    def ref_rms(x, w):
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        return y * w if w is not None else y

    x = torch.randn(3, 5376, device=dev) * 3
    w = torch.randn(5376, device=dev)
    print("rms_norm      ", (rms_norm(x, w, eps) - ref_rms(x, w)).abs().max().item())
    a, w2, s = torch.randn_like(x), torch.randn(5376, device=dev), torch.tensor([0.7], device=dev)
    xo, ho = add_norm(x, a, w, eps, scale=s, w2=w2)
    rx = (x + ref_rms(a, w)) * s
    print("add_norm      ", (xo - rx).abs().max().item(), (ho - ref_rms(rx, w2)).abs().max().item())

    from .models.gemma4 import rope_neox, rope_table
    import numpy as np
    T, H, D = 3, 4, 512
    qkv = torch.randn(T, 2 * H * D, device=dev)
    xq = qkv[:, H * D:].view(T, H, D)                    # strided view, like q/k inside qkv
    wq = torch.randn(D, device=dev)
    ff = np.array([1.0] * 64 + [1e30] * 192, dtype=np.float32)
    cos, sin = rope_table(512, 1e6, ff, 64, dev)
    pos = torch.tensor([5, 17, 40], device=dev)
    ref = rope_neox(ref_rms(xq, wq), cos[pos], sin[pos])
    print("norm_rope     ", (norm_rope(xq, wq, eps, cos, sin, pos) - ref).abs().max().item())
    cache = torch.zeros(H, 64, D, dtype=torch.float16, device=dev)
    slot = torch.tensor([9, 3, 60], device=dev)
    norm_rope(xq, wq, eps, cos, sin, pos, out=cache, slot=slot)
    print("norm_rope→kv  ", (cache[:, slot].transpose(0, 1).float() - ref).abs().max().item())
    print("norm (no rope)", (norm_rope(xq, None, eps) - ref_rms(xq, None)).abs().max().item())

    # bias_rope (gpt-oss, S18): no norm, bias + NEOX rope + score scale
    for T, H, D, scale in [(3, 4, 64, 0.125), (1, 32, 64, 1.0 / 8.0)]:   # small + gpt-oss rank slice
        qkv = torch.randn(T, H * D, device=dev) * 2
        xq2 = qkv.view(T, H, D)
        bq = torch.randn(H, D, device=dev)
        cos2, sin2 = rope_table(D, 500000.0, None, 64, dev)
        pos2 = torch.tensor([5, 17, 40][:T], device=dev)
        ref = rope_neox(xq2 + bq, cos2[pos2], sin2[pos2]) * scale
        got = bias_rope(xq2, bq, cos2, sin2, pos2, scale)
        print(f"bias_rope T={T} H={H} D={D}", (got - ref).abs().max().item())
        cache2 = torch.zeros(H, 64, D, dtype=torch.float16, device=dev)
        slot2 = torch.tensor([9, 3, 60][:T], device=dev)
        bias_rope(xq2, bq, None, None, None, 1.0, out=cache2, slot=slot2)
        print("bias_rope->kv", (cache2[:, slot2].transpose(0, 1).float() - (xq2 + bq)).abs().max().item())

    from .moe import swiglu_oai as swiglu_oai_ref
    for M, N in [(2, 100), (4, 2880)]:                     # small + gpt-oss expert rows
        gg = torch.randn(M, N, device=dev) * 4
        uu = torch.randn(M, N, device=dev) * 4
        oo = torch.empty(M, N, dtype=torch.float32, device=dev)
        print(f"swiglu_oai {M}x{N}", (swiglu_oai(gg, uu, out=oo) - swiglu_oai_ref(gg, uu)).abs().max().item())

    gu = torch.randn(2, 2 * 10752, device=dev) * 3
    import torch.nn.functional as F
    print("gelu_mul      ", (gelu_mul(gu) - F.gelu(gu[:, :10752], approximate="tanh") * gu[:, 10752:]).abs().max().item())

    for Hq, Hkv, D, S, n in [(16, 8, 256, 1024, 1024), (16, 8, 256, 1024, 37), (16, 2, 512, 8192, 3000)]:
        q = torch.randn(Hq, D, device=dev)
        kc = (torch.randn(Hkv, S, D, device=dev) * 0.1).half()
        vc = torch.randn(Hkv, S, D, device=dev).half()
        G = Hq // Hkv
        sc = torch.einsum("hgd,hsd->hgs", q.view(Hkv, G, D), kc[:, :n].float())
        ref = torch.einsum("hgs,hsd->hgd", sc.softmax(-1), vc[:, :n].float()).reshape(Hq, D)
        split = 256
        nsp = triton.cdiv(S, split)
        o = attn_decode(q, kc, vc, torch.tensor([n], device=dev, dtype=torch.int32), nsp, split)
        print(f"attn_decode Hq={Hq} Hkv={Hkv} D={D} n={n}: {(o - ref).abs().max().item():.2e}")
        sk = torch.randn(Hq, device=dev) * 2.0
        m2 = torch.maximum(sc.max(-1, keepdim=True).values, sk.view(Hkv, G, 1))
        p2 = (sc - m2).exp()
        ref2 = (p2 @ vc[:, :n].float()) / (p2.sum(-1, keepdim=True) + (sk.view(Hkv, G, 1) - m2).exp())
        o2 = attn_decode(q, kc, vc, torch.tensor([n], device=dev, dtype=torch.int32), nsp, split, sinks=sk)
        print(f"attn_decode+sinks Hq={Hq} Hkv={Hkv} D={D} n={n}: {(o2 - ref2.reshape(Hq, D)).abs().max().item():.2e}")

    for Hq, Hkv, D, S, M in [(4, 2, 32, 4096, 40), (24, 2, 256, 4096, 2054)]:
        q = torch.randn(Hq, D, device=dev)
        kc = torch.randn(S, Hkv, D, device=dev)
        vc = torch.randn(S, Hkv, D, device=dev)
        ids = torch.randperm(S - 1, device=dev)[:M // 2].sort().values
        idx = torch.full((M,), -1, dtype=torch.int32, device=dev)
        idx[: ids.shape[0]] = ids.to(torch.int32)
        scale = D ** -0.5
        o = qsa_attn_decode(q, kc, vc, idx, scale)
        g = Hq // Hkv
        sel = idx[idx >= 0].long()
        ref = torch.stack([(kc[sel, h // g] * (q[h] * scale)).sum(1).softmax(0) @ vc[sel, h // g]
                           for h in range(Hq)])
        print(f"qsa_attn_decode Hq={Hq} Hkv={Hkv} D={D} M={M}: {(o - ref).abs().max().item():.2e}")


if __name__ == "__main__":
    _selftest()
