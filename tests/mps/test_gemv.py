"""S42 step 3: Metal GEMV (M = 1) of the six dense types vs the fp32 CPU reference.

`y = ref_dequant(W) @ x` in fp32 on the CPU; the relative error (max |y - ref|
over max |ref|) must be <= 1e-3. Synthetic random blocks for every type (the
fp16 scales d/m are controlled, the rest random) plus the real shapes of the
models: every distinct (qtype, N, K) pair of the Mac's GGUF files, checked on
up to 1024 rows of the first tensor of each pair (the kernel is row
independent; the full-size shapes are timed in the step-3 bandwidth bench).
Run with `-s` to print the per-shape table for the report.

S47 step 1: the same checks for the M-row GEMV (`gemm_native`, 2 <= M <= 8,
contract C18): same reference, same 1e-3 tolerance (fp32 accumulation), on
synthetic blocks and on the real shapes.

Skipped everywhere but the Mac (`pytest.mark.skipif` below).
"""
from pathlib import Path
import zlib

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS not available (not the Mac)")

from pynference.gguf import GGUFFile
from pynference.mps import quant as mq
from pynference.quant.ref import ref_dequant
from pynference.quant.types import TYPES

SIX = ["Q4_K", "Q6_K", "Q5_K", "Q8_0", "Q4_0", "Q4_1"]

MODEL_FILES = [
    "/Volumes/Home/gguf/gemma-4-12b-it-UD-Q4_K_XL.gguf",
    "/Volumes/Home/gguf/mtp-gemma-4-12b-it-Q8_0.gguf",
    "/Volumes/Home/Alvise/gguf/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf",
    "/Volumes/Home/Alvise/gguf/mtp-gemma-4-31B-it-Q4_0.gguf",
    "/Volumes/Home/Alvise/gguf/Qwen3.8-27B-Q4_0.gguf",
]

#: byte offsets of the fp16 d/m fields to control in synthetic blocks
_SCALE_OFFS = {"Q4_0": [(0, 2)], "Q4_1": [(0, 2), (2, 4)], "Q8_0": [(0, 2)],
               "Q4_K": [(0, 2), (2, 4)], "Q5_K": [(0, 2), (2, 4)],
               "Q6_K": [(208, 210)]}


def _synthetic(qtype: str, rows: int, nblocks: int, seed: int) -> np.ndarray:
    """Random GGUF bytes with the d/m fp16 fields drawn uniformly in [-1, 1]."""
    t = TYPES[qtype]
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size=(rows, nblocks * t.block_bytes), dtype=np.uint8)
    view = raw.reshape(rows, nblocks, t.block_bytes)
    for lo, hi in _SCALE_OFFS[qtype]:
        vals = rng.uniform(-1.0, 1.0, size=(rows, nblocks)).astype(np.float16)
        view[:, :, lo:hi] = vals.view(np.uint8).reshape(rows, nblocks, hi - lo)
    return raw


def _gemv_check(raw: np.ndarray, qtype: str, x: torch.Tensor, tol: float = 1e-3) -> float:
    """Metal GEMV of raw vs ref_dequant(W) @ x in fp32; returns the relative error."""
    x = x.to(torch.float32)
    y_ref = torch.from_numpy(ref_dequant(raw, qtype)) @ x          # [R, K] fp32 CPU
    rt = torch.from_numpy(np.ascontiguousarray(raw)).to("mps")
    y = torch.empty(1, raw.shape[0], dtype=torch.float32, device="mps")
    mq.gemv_native(qtype, rt, x.to("mps"), y)
    torch.mps.synchronize()
    yf = y[0].cpu()
    denom = max(y_ref.abs().max().item(), 1e-12)
    rel = (yf - y_ref).abs().max().item() / denom
    assert rel <= tol, f"{qtype}: relative error {rel:.3e} > {tol:g}"
    return rel


@pytest.mark.parametrize("qtype", SIX)
def test_synthetic(qtype):
    """Random blocks with controlled scales: relative error <= 1e-3."""
    t = TYPES[qtype]
    raw = _synthetic(qtype, rows=64, nblocks=16, seed=7)
    k = 16 * t.block
    x = torch.randn((k,), generator=torch.Generator().manual_seed(7))
    rel = _gemv_check(raw, qtype, x)
    print(f"synthetic {qtype}: rel {rel:.3e}")


@pytest.fixture(scope="module")
def real_shapes():
    """{(qtype, N, K): (path, name)}: first tensor of every distinct 2-D shape."""
    found = {}
    for p in MODEL_FILES:
        if not Path(p).is_file():
            continue
        g = GGUFFile(p)
        for name, t in g.tensors.items():
            if t.type in SIX and len(t.shape) == 2:
                found.setdefault((t.type, t.n_rows, t.shape[0]), (p, name))
        g.close()
    return found


def test_real_shapes(real_shapes):
    """Every (qtype, N, K) of the models: <= 1024 rows vs the fp32 reference."""
    assert real_shapes, "no model file found on this Mac"
    rows_max = 1024
    for (qtype, n, k), (path, name) in sorted(real_shapes.items()):
        g = GGUFFile(path)
        t = g.tensors[name]
        r = min(n, rows_max)
        raw = np.array(g.rows(name, 0, r))   # copy: the mmap must close
        g.close()
        x = torch.randn((k,), generator=torch.Generator().manual_seed(
            zlib.crc32(f"{qtype}{n}{k}".encode())))
        rel = _gemv_check(raw, qtype, x)
        print(f"real {qtype} N={n} K={k} rows={r} ({Path(path).name}:{name}): rel {rel:.3e}")


# ---------------------------------------------------------------------------
# S47 step 1: the M-row GEMV (gemm_native, 2 <= M <= 8, contract C18).

def _gemm_check(raw: np.ndarray, qtype: str, x: torch.Tensor, tol: float = 1e-3) -> float:
    """Metal M-row GEMV of raw vs ref_dequant(W) @ x^T in fp32; rel error."""
    x = x.to(torch.float32)
    m = x.shape[0]
    y_ref = (torch.from_numpy(ref_dequant(raw, qtype)) @ x.T).T     # [M, N] fp32 CPU
    rt = torch.from_numpy(np.ascontiguousarray(raw)).to("mps")
    y = torch.empty(m, raw.shape[0], dtype=torch.float32, device="mps")
    mq.gemm_native(qtype, rt, x.to("mps"), y)
    torch.mps.synchronize()
    yc = y.cpu()
    denom = max(y_ref.abs().max().item(), 1e-12)
    rel = (yc - y_ref).abs().max().item() / denom
    assert rel <= tol, f"{qtype} M={m}: relative error {rel:.3e} > {tol:g}"
    return rel


@pytest.mark.parametrize("qtype", SIX)
@pytest.mark.parametrize("m", [2, 5, 8])
def test_multirow_synthetic(qtype, m):
    """Random blocks with controlled scales: relative error <= 1e-3."""
    t = TYPES[qtype]
    raw = _synthetic(qtype, rows=64, nblocks=16, seed=7)
    k = 16 * t.block
    x = torch.randn((m, k), generator=torch.Generator().manual_seed(7 + m))
    rel = _gemm_check(raw, qtype, x)
    print(f"synthetic {qtype} M={m}: rel {rel:.3e}")


def test_multirow_real_shapes(real_shapes):
    """Every (qtype, N, K) of the models at M = 4: <= 1024 rows, <= 1e-3."""
    assert real_shapes, "no model file found on this Mac"
    rows_max = 1024
    for (qtype, n, k), (path, name) in sorted(real_shapes.items()):
        g = GGUFFile(path)
        r = min(n, rows_max)
        raw = np.array(g.rows(name, 0, r))   # copy: the mmap must close
        g.close()
        x = torch.randn((4, k), generator=torch.Generator().manual_seed(
            zlib.crc32(f"{qtype}{n}{k}m4".encode())))
        rel = _gemm_check(raw, qtype, x)
        print(f"real {qtype} N={n} K={k} rows={r} M=4 ({Path(path).name}:{name}): rel {rel:.3e}")


def test_gemm_native_rejects_bad_m():
    """gemm_native takes 2..8 rows; M = 1 and M = 9 are errors."""
    raw = _synthetic("Q4_0", rows=4, nblocks=2, seed=1)
    rt = torch.from_numpy(raw).to("mps")
    k = 2 * TYPES["Q4_0"].block
    for m in (1, 9):
        x = torch.randn(m, k, device="mps")
        y = torch.empty(m, 4, dtype=torch.float32, device="mps")
        with pytest.raises(ValueError):
            mq.gemm_native("Q4_0", rt, x, y)