"""Metal dequant/GEMV for the dense native GGUF weights (contracts C17/C18).

Twin of `pynference/quant/kernels.py` for the MPS backend: the public
functions keep the same signatures; the shaders live in `shaders/quant.metal`
and are compiled once per process by `metal.library("quant")`. The block
layouts mirror gguf-py (`quant/ref.py`); `tests/mps/test_quant.py` checks
every kernel against `ref_dequant`. Only the six dense types of S42 are here:
Q4_K, Q6_K, Q5_K, Q8_0, Q4_0, Q4_1.
"""
from __future__ import annotations

import torch

from ..quant.types import TYPES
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

#: threads per output row of the GEMV; must match `GROUP` in shaders/quant.metal
_GROUP = 256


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
    threadgroup of `_GROUP` threads per row of y, reduction with `simd_sum`.
    All tensors must be contiguous (S40 "Valori": non-contiguous tensors are
    read from the raw pointer).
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
    nblocks = k // t.block
    lib = metal.library("quant")
    getattr(lib, _GEMV_KERNEL[qtype])(raw, x, y, nblocks, rb, n,
                                       threads=n * _GROUP, group_size=_GROUP)