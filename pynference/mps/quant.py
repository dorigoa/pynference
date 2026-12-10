"""Metal dequant/GEMV for the dense native GGUF weights (contracts C17/C18).

Twin of `pynference/quant/kernels.py` for the MPS backend: the public
functions keep the same signatures; the shaders live in `shaders/quant.metal`
and are compiled once per process by `metal.library("quant")`. The block
layouts mirror gguf-py (`quant/ref.py`); `tests/mps/test_quant.py` checks
every kernel against `ref_dequant`. Only the six dense types of S42 are here:
Q4_K, Q6_K, Q5_K, Q8_0, Q4_0, Q4_1.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..quant.types import TYPES, row_bytes
from ..quant.weight import QWeight
from . import metal

#: qtype -> shader kernel that dequantizes one GGUF block to bf16
_DEQUANT_KERNEL = {
    "Q4_K": "q4_k_dequant",
    "Q6_K": "q6_k_dequant",
    "Q5_K": "q5_k_dequant",
    "Q8_0": "q8_0_dequant",
    "Q4_0": "q4_0_dequant",
    "Q4_1": "q4_1_dequant",
}

#: the types this module supports (the card's six dense types)
DENSE_TYPES = tuple(_DEQUANT_KERNEL)

#: qtype -> shader kernel of the M = 1 GEMV (same block layouts)
_GEMV_KERNEL = {q: f"{q.lower()}_gemv" for q in _DEQUANT_KERNEL}

#: qtype -> shader kernel of the M-row GEMV (2 <= M <= 8, S47/C18)
_GEMM_KERNEL = {q: f"{q.lower()}_gemv_m" for q in _DEQUANT_KERNEL}

#: threads per output row of the GEMV; must match `GROUP` in shaders/quant.metal
_GROUP = 256

#: rows of the M-row GEMV (contract C18: 2 <= M <= 8, the speculative verify)
_GEMM_MAX_M = 8


def supported(qtype: str) -> bool:
    """True if `qtype` has a Metal dequant kernel here."""
    return qtype in _DEQUANT_KERNEL


def dequant_native(qtype: str, raw: torch.Tensor, out: torch.Tensor) -> None:
    """raw [N, row_bytes] uint8 GGUF on MPS -> out [N, K] bf16 on MPS.

    Same signature as `quant.kernels.dequant_native`; `out` must be bf16
    (the Metal kernels write bf16) and contiguous, and K must be a whole
    number of GGUF blocks of `qtype`.
    """
    if qtype not in _DEQUANT_KERNEL:
        raise NotImplementedError(f"no Metal dequant for {qtype}")
    if out.dtype != torch.bfloat16:
        raise ValueError(f"Metal dequant writes bf16, got {out.dtype}")
    n, rb = raw.shape
    k = out.shape[-1]
    t = TYPES[qtype]
    if k % t.block:
        raise ValueError(f"{qtype}: k={k} is not a multiple of the block size {t.block}")
    if rb != k // t.block * t.block_bytes:
        raise ValueError(f"{qtype}: expected row_bytes {k // t.block * t.block_bytes}, got {rb}")
    nblocks = raw.numel() // t.block_bytes
    lib = metal.library("quant")
    getattr(lib, _DEQUANT_KERNEL[qtype])(raw, out, nblocks, threads=nblocks)


def gemv_native(qtype: str, raw: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> None:
    """raw [N, row_bytes] uint8 GGUF, x [K] float32, y [1, N] float32, on MPS.

    Same signature as `quant.kernels.gemv_native`: `y = W @ x` with W the raw
    GGUF bytes, dequantized on the fly, fp32 accumulation (3.4). One
    threadgroup of `_GROUP` threads per row of y, one thread per 32-element
    chunk of the row (S46), reduction with `simd_sum`. All tensors must be
    contiguous (S40 "Valori": non-contiguous tensors are read from the raw
    pointer) and 16-byte aligned (the S46 kernels load words and float4):
    a misaligned `raw`/`x` is copied here.
    """
    if qtype not in _GEMV_KERNEL:
        raise NotImplementedError(f"no Metal GEMV for {qtype}")
    if raw.dtype != torch.uint8 or raw.dim() != 2:
        raise ValueError(f"raw must be uint8 [N, row_bytes], got {raw.dtype} {tuple(raw.shape)}")
    if not (raw.is_contiguous() and x.is_contiguous() and y.is_contiguous()):
        raise ValueError("raw, x and y must be contiguous")
    if x.dtype != torch.float32 or x.dim() != 1:
        raise ValueError(f"x must be float32 [K], got {x.dtype} {tuple(x.shape)}")
    if y.dtype != torch.float32:
        raise ValueError(f"y must be float32, got {y.dtype}")
    n, rb = raw.shape
    k = x.numel()
    if y.numel() != n:
        raise ValueError(f"y has {y.numel()} elements, expected N = {n}")
    t = TYPES[qtype]
    if k % t.block:
        raise ValueError(f"{qtype}: k={k} is not a multiple of the block size {t.block}")
    if rb != k // t.block * t.block_bytes:
        raise ValueError(f"{qtype}: expected row_bytes {k // t.block * t.block_bytes}, got {rb}")
    if n == 0:
        return
    # The S46 kernels load words (ushort/uint) and float4/float2 from raw and
    # x; a misaligned base would fault, so copy here (never the case for the
    # model weights: fresh torch allocations are page-aligned).
    if raw.data_ptr() % 16:
        raw = raw.clone()
    if x.data_ptr() % 16:
        x = x.clone()
    nblocks = k // t.block
    lib = metal.library("quant")
    getattr(lib, _GEMV_KERNEL[qtype])(raw, x, y, nblocks, rb, n,
                                       threads=n * _GROUP, group_size=_GROUP)


def gemm_native(qtype: str, raw: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> None:
    """raw [N, row_bytes] uint8 GGUF, x [M, K] float32, y [M, N] float32, on
    MPS, for 2 <= M <= 8 (contract C18: the speculative verify of C11).

    `y = x @ W^T` with W the raw GGUF bytes dequantized on the fly, fp32
    accumulation (3.4); the weights are read **once** for all M rows (S47),
    where M separate `gemv_native` calls would read them M times. Same rules
    as `gemv_native`: contiguous tensors, 16-byte aligned `raw`/`x` (a
    misaligned one is copied here), K a whole number of GGUF blocks.
    """
    if qtype not in _GEMM_KERNEL:
        raise NotImplementedError(f"no Metal M-row GEMV for {qtype}")
    if raw.dtype != torch.uint8 or raw.dim() != 2:
        raise ValueError(f"raw must be uint8 [N, row_bytes], got {raw.dtype} {tuple(raw.shape)}")
    if not (raw.is_contiguous() and x.is_contiguous() and y.is_contiguous()):
        raise ValueError("raw, x and y must be contiguous")
    if x.dtype != torch.float32 or x.dim() != 2:
        raise ValueError(f"x must be float32 [M, K], got {x.dtype} {tuple(x.shape)}")
    if y.dtype != torch.float32:
        raise ValueError(f"y must be float32, got {y.dtype}")
    n, rb = raw.shape
    m, k = x.shape
    if not 2 <= m <= _GEMM_MAX_M:
        raise ValueError(f"M-row GEMV takes 2..{_GEMM_MAX_M} rows, got M = {m}")
    if tuple(y.shape) != (m, n):
        raise ValueError(f"y must be [{m}, {n}], got {tuple(y.shape)}")
    t = TYPES[qtype]
    if k % t.block:
        raise ValueError(f"{qtype}: k={k} is not a multiple of the block size {t.block}")
    if rb != k // t.block * t.block_bytes:
        raise ValueError(f"{qtype}: expected row_bytes {k // t.block * t.block_bytes}, got {rb}")
    if n == 0:
        return
    if raw.data_ptr() % 16:
        raw = raw.clone()
    if x.data_ptr() % 16:
        x = x.clone()
    nblocks = k // t.block
    lib = metal.library("quant")
    getattr(lib, _GEMM_KERNEL[qtype])(raw, x, y, nblocks, rb, n, m,
                                       threads=n * _GROUP, group_size=_GROUP)


# ---------------------------------------------------------------------------
# C18: dense weights on MPS. `MLinear` is the MPS twin of `quant.weight`'s
# QWeights (same public interface, QWeight); `make_dense` is what the model
# loaders call when the device is MPS.

class MLinear(QWeight):
    """y = x @ W^T for W [N, K] in native GGUF bytes on MPS (contract C18).

    The six dense quantized types run this module's Metal kernels: GEMV for
    M == 1, the fused M-row GEMV for 2 <= M <= 8 (`gemm`, S47), dequant to
    bf16 + torch matmul for M > 8. F16/BF16/F32 hold the raw float bytes and
    run plain torch, like their XPU twins in `quant/weight.py`.
    """

    _FLOAT_DTYPE = {"F32": torch.float32, "F16": torch.float16,
                    "BF16": torch.bfloat16}

    def __init__(self, qtype: str, raw: torch.Tensor, n: int, k: int):
        rb = row_bytes(qtype, k)
        if raw.dtype != torch.uint8 or tuple(raw.shape) != (n, rb):
            raise ValueError(
                f"{qtype}: raw must be uint8 {(n, rb)}, got {raw.dtype} {tuple(raw.shape)}")
        if not raw.is_contiguous():
            raise ValueError("raw must be contiguous (S40: kernels read the raw pointer)")
        self.qtype, self.raw, self.N, self.K = qtype, raw, n, k

    @property
    def nbytes(self) -> int:
        return self.raw.numel()

    def _w(self) -> torch.Tensor:
        """The float view of the raw bytes of F16/BF16/F32."""
        return self.raw.view(self._FLOAT_DTYPE[self.qtype]).view(self.N, self.K)

    def dequant(self, out: torch.Tensor | None = None) -> torch.Tensor:
        """[N, K] bf16."""
        if self.qtype in DENSE_TYPES:
            if out is None:
                out = torch.empty(self.N, self.K, dtype=torch.bfloat16,
                                  device=self.raw.device)
            dequant_native(self.qtype, self.raw, out)
            return out
        w = self._w()
        return out.copy_(w) if out is not None else w.to(torch.bfloat16)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """x [M, K] (or [K]) float32 -> [M, N] float32, fp32 accumulation."""
        if x.shape[-1] != self.K:
            raise ValueError(f"x has K={x.shape[-1]}, weight has K={self.K}")
        if x.numel() == self.K and self.qtype in DENSE_TYPES:   # decode: GEMV
            y = torch.empty(1, self.N, dtype=torch.float32, device=x.device)
            gemv_native(self.qtype, self.raw, x.reshape(-1).float().contiguous(), y)
            return y
        x2 = x.reshape(-1, self.K).float()
        if self.qtype in DENSE_TYPES:
            return F.linear(x2.to(torch.bfloat16), self.dequant()).float()
        if self.qtype == "F32":
            return x2 @ self._w().T
        return F.linear(x2.to(torch.bfloat16), self._w().to(torch.bfloat16)).float()

    def gemm(self, x: torch.Tensor) -> torch.Tensor:
        """y = x @ W^T for 2 <= M <= 8 rows (C11: verify uses it). The dense
        types run the fused M-row Metal GEMV (S47: the weights are read once
        for all the rows, fp32 accumulation); the float types and any other
        M fall back to `__call__`."""
        x2 = x.reshape(-1, self.K)
        m = x2.shape[0]
        if self.qtype in DENSE_TYPES and 2 <= m <= _GEMM_MAX_M:
            y = torch.empty(m, self.N, dtype=torch.float32, device=x.device)
            gemm_native(self.qtype, self.raw, x2.float().contiguous(), y)
            return y
        return self(x)

    def rows(self, a: int, b: int) -> "MLinear":
        """Rows [a, b) as an MLinear sharing the same bytes (zero copy: GGUF
        blocks are row-local). The MPS twin of the loaders' `_rows_view`."""
        return MLinear(self.qtype, self.raw[a:b], b - a, self.K)

    def rows_dequant(self, idx: torch.Tensor) -> torch.Tensor:
        """Rows idx as float32 [len(idx), K] (embedding lookups)."""
        idx = idx.to(self.raw.device)
        if self.qtype in DENSE_TYPES:
            out = torch.empty(idx.numel(), self.K, dtype=torch.bfloat16,
                              device=self.raw.device)
            dequant_native(self.qtype, self.raw[idx].contiguous(), out)
            return out.float()
        return self._w()[idx].float()


class MStacked(QWeight):
    """Several weights stacked along N, the MPS twin of concatenating raw
    rows of same-layout tensors. The qtypes may differ (Gemma 4 stacks the
    mixed Q4_K/Q5_K/Q6_K attn_q/attn_k/attn_v of one layer in a single
    `L.qkv`), so the parts are called in order and the outputs concatenated;
    `qtype` is None when the parts are mixed.
    """

    def __init__(self, parts):
        parts = list(parts)
        if not parts:
            raise ValueError("MStacked needs at least one weight")
        ks = {p.K for p in parts}
        if len(ks) != 1:
            raise ValueError(f"MStacked: different K {[p.K for p in parts]}")
        self.parts, self.K, self.N = parts, ks.pop(), sum(p.N for p in parts)
        types = {p.qtype for p in parts}
        self.qtype = types.pop() if len(types) == 1 else None

    @property
    def raw_device(self):
        return self.parts[0].raw.device

    @property
    def nbytes(self) -> int:
        return sum(p.nbytes for p in self.parts)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([p(x) for p in self.parts], dim=-1)

    def gemm(self, x: torch.Tensor) -> torch.Tensor:
        """y = x @ W^T for 2 <= M <= 8 rows (C11: `verify`): each part runs
        its own `gemm` — the fused M-row Metal GEMV of S47 for the dense
        types — and the outputs are concatenated along N. Any other M falls
        back to `__call__` per part, like `MLinear.gemm` does."""
        return torch.cat([p.gemm(x) for p in self.parts], dim=-1)

    def dequant(self, out: torch.Tensor | None = None) -> torch.Tensor:
        w = torch.cat([p.dequant() for p in self.parts], dim=0)
        return out.copy_(w) if out is not None else w

    def rows_dequant(self, idx: torch.Tensor) -> torch.Tensor:
        """Rows idx of the stacked space, each part serving its own range."""
        idx = idx.to(self.raw_device)
        out = torch.empty(idx.numel(), self.K, dtype=torch.float32,
                          device=self.raw_device)
        a = 0
        for p in self.parts:
            m = (idx >= a) & (idx < a + p.N)
            if bool(m.any()):
                out[m] = p.rows_dequant(idx[m] - a)
            a += p.N
        return out


def make_dense(qtype: str, raw_numpy, n: int, k: int, device):
    """Raw GGUF bytes of an [n, k] matrix -> the dense weight of `device`
    (contract C18).

    mps: `MLinear` for the six dense quantized types and F16/BF16/F32.
    xpu: today's `QLinear.from_q8_0` for Q8_0; the other types raise the
    `NotImplementedError` the loaders raise today.
    """
    raw = np.ascontiguousarray(raw_numpy).reshape(n, row_bytes(qtype, k))
    if torch.device(device).type == "mps":
        if qtype in DENSE_TYPES or qtype in MLinear._FLOAT_DTYPE:
            return MLinear(qtype, torch.from_numpy(raw).to(device), n, k)
        raise NotImplementedError(f"{qtype}: no Metal dense weight yet")
    if qtype == "Q8_0":
        from ..quant.q8_0 import QLinear, q8_0_to_device   # lazy: pulls in Triton
        return QLinear(*q8_0_to_device(raw, n, k, device))
    raise NotImplementedError(f"{qtype} weights not supported yet (Q8_0 only)")


def make_dense_parts(parts, k: int, device):
    """[(qtype, raw [n, row_bytes])] stacked along N -> one `MLinear` when
    all qtypes agree (raw rows concatenate exactly: GGUF blocks are
    row-local), an `MStacked` otherwise. The MPS branch of the loaders."""
    types = {q for q, _ in parts}
    if len(types) == 1:
        raw = parts[0][1] if len(parts) == 1 else \
            np.concatenate([r for _, r in parts], axis=0)
        return make_dense(types.pop(), raw, raw.shape[0], k, device)
    return MStacked([make_dense(q, r, r.shape[0], k, device) for q, r in parts])