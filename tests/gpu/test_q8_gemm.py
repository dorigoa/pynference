"""GPU tests for QLinear.gemm: the few-rows Q8_0 GEMM of the verify path (S29).

The reference is the fp32 product of x with the weights dequantized exactly
(int8 * fp16 scale in fp32, no bf16 round trip), so only the order of the
summation differs. Small shapes exercise the masks; the Gemma-4-31B shapes are
the ones the verify path will use. Run only inside a GPU job (2.4); skipped
when the GPUs are hidden. Bandwidth and c(T) are measured by the S29 job
(bench/spec_cost.py), not here.
"""
import pytest

import torch

if not hasattr(torch, "xpu") or torch.xpu.device_count() == 0:
    pytest.skip("no XPU device available", allow_module_level=True)

from pynference.quant import QLinear

DEV = torch.device("xpu", 0)
REL_TOL = 1e-5                      # plan S29 step 3
SMALL = [(32, 32), (37, 96), (128, 320), (256, 640), (1000, 1056)]
GEMMA = [(8192, 5376), (5376, 10752), (21504, 5376), (131072, 5376)]


def _q8_linear(n, k, seed=0):
    """A Q8_0 weight of the same shape as a real one, with random blocks."""
    torch.manual_seed(seed)
    w = torch.randn(n, k, device=DEV) * 0.02
    d = (w.view(n, k // 32, 32).abs().amax(-1) / 127).clamp(min=1e-8).half()
    qs = torch.round(w.view(n, k // 32, 32) / d.float()[..., None]).clamp(-127, 127) \
        .to(torch.int8).view(n, k)
    return QLinear(qs, d)


def _rel_err(y, x, lin):
    """Max |y - x @ W^T| / max |x @ W^T| with W dequantized exactly in fp32."""
    n, k = lin.N, lin.K
    wref = (lin.qs.float().view(n, k // 32, 32) * lin.d.float()[..., None]).view(n, k)
    ref = x @ wref.T
    err = ((y - ref).abs().max() / ref.abs().max()).item()
    del wref, ref
    return err


@pytest.mark.parametrize("n,k", SMALL + GEMMA)
@pytest.mark.parametrize("m", [1, 2, 3, 5, 8])
def test_gemm_matches_fp32(n, k, m):
    lin = _q8_linear(n, k, 1)
    try:
        x = torch.randn(m, k, device=DEV)
        err = _rel_err(lin.gemm(x), x, lin)
        assert err <= REL_TOL, f"{n}x{k} M={m}: rel err {err:.2e}"
    finally:
        del lin


@pytest.mark.parametrize("n,k", SMALL)
def test_gemm_all_m_and_non_contiguous(n, k):
    """Every M from 1 to 8, and an x that is a row slice of a bigger buffer."""
    lin = _q8_linear(n, k, 2)
    try:
        big = torch.randn(9, k, device=DEV)
        for m in range(1, 9):
            x = big[:m]
            assert not x.is_contiguous() or m == 9
            err = _rel_err(lin.gemm(x), x, lin)
            assert err <= REL_TOL, f"{n}x{k} M={m}: rel err {err:.2e}"
        with pytest.raises(AssertionError):
            lin.gemm(torch.randn(9, k, device=DEV))
        with pytest.raises(AssertionError):
            lin.gemm(torch.randn(4, 2 * k, device=DEV))
    finally:
        del lin


@pytest.mark.parametrize("n,k", [(256, 640)] + GEMMA[:2])
def test_gemm_m1_close_to_gemv(n, k):
    """M = 1 must reproduce the decode GEMV within the usual GEMV noise."""
    lin = _q8_linear(n, k, 3)
    try:
        x = torch.randn(1, k, device=DEV)
        err = ((lin.gemm(x) - lin(x)).abs().max() / lin(x).abs().max()).item()
        assert err <= 5e-3, f"{n}x{k}: gemm vs gemv {err:.2e}"
    finally:
        del lin


@pytest.mark.parametrize("n,k", GEMMA)
def test_gemm_reads_weights_once(n, k):
    """T = 8 rows must cost far less than 8 GEMV passes (the point of the kernel)."""
    import time
    lin = _q8_linear(n, k, 4)
    try:
        x1 = torch.randn(1, k, device=DEV)
        x8 = torch.randn(8, k, device=DEV)
        for _ in range(3):
            lin(x1)
            lin.gemm(x8)
        torch.xpu.synchronize()
        it = 30
        t = time.perf_counter()
        for _ in range(it):
            lin(x1)
        torch.xpu.synchronize()
        t_gemv = (time.perf_counter() - t) / it
        t = time.perf_counter()
        for _ in range(it):
            lin.gemm(x8)
        torch.xpu.synchronize()
        t_gemm = (time.perf_counter() - t) / it
        bw = lin.nbytes / t_gemm / 1e9
        assert t_gemm < 2.0 * t_gemv, f"{n}x{k}: gemm M=8 {t_gemm * 1e6:.1f} us vs gemv {t_gemv * 1e6:.1f} us"
        assert bw > 0.5 * (lin.nbytes / t_gemv / 1e9), f"{n}x{k}: bandwidth {bw:.0f} GB/s"
    finally:
        del lin
