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