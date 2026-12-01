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
    """Every M from 1 to 8, on a row slice and on a strided (non-contiguous) x.

    `big[:m]` is a prefix slice, so it stays contiguous and shares `big`'s
    storage; `wide[:m, :k]` has a row stride of k + 7, so only `gemm`'s
    `x.contiguous()` makes it usable.
    """
    lin = _q8_linear(n, k, 2)
    try:
        big = torch.randn(9, k, device=DEV)
        wide = torch.randn(9, k + 7, device=DEV)
        for m in range(1, 9):
            for x in (big[:m], wide[:m, :k]):
                err = _rel_err(lin.gemm(x), x, lin)
                assert err <= REL_TOL, f"{n}x{k} M={m}: rel err {err:.2e}"
        assert not wide[:4, :k].is_contiguous()     # the strided case really is one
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


CFGS = [(4, 512, 4, False), (8, 256, 8, False), (8, 256, 4, True),
        (16, 256, 8, True), (16, 512, 8, True)]


@pytest.mark.parametrize("cfg", CFGS)
@pytest.mark.parametrize("n,k", [(37, 96), (128, 320), (256, 640), (8192, 5376)])
@pytest.mark.parametrize("m", [2, 8])
def test_gemm_cfg_variants(n, k, m, cfg):
    """Every (BLOCK_N, BLOCK_K, num_warps, THREE_D) the S29 sweep tries is exact.

    The two ranks must be able to run different ones without the logits moving
    (3.4), so all of them stay inside the same fp32 tolerance.
    """
    lin = _q8_linear(n, k, 5)
    try:
        x = torch.randn(m, k, device=DEV)
        err = _rel_err(lin.gemm(x, cfg), x, lin)
        assert err <= REL_TOL, f"{n}x{k} M={m} cfg {cfg}: rel err {err:.2e}"
    finally:
        del lin


@pytest.mark.parametrize("n,k", GEMMA)
def test_gemm_reads_weights_once(n, k):
    """Cost grows sublinearly in M: one pass over the weights, not M of them.

    M GEMV passes would cost M x the GEMV, so 8 rows under ~6 GEMV says the
    weight bytes are read once. Below that the kernel is ALU-bound rather than
    weight-bound (an fp32 accumulate is M multiplies per byte), and how far
    below is exactly the c(T) cost S29 measures: the numbers go in the report,
    the assertion only guards against a regression to M passes.
    """
    import time
    lin = _q8_linear(n, k, 4)
    try:
        x1 = torch.randn(1, k, device=DEV)
        x2 = torch.randn(2, k, device=DEV)
        x8 = torch.randn(8, k, device=DEV)
        for _ in range(3):
            lin(x1)
            lin.gemm(x2)
            lin.gemm(x8)
        torch.xpu.synchronize()
        it = 30

        def t_of(fn):
            t = time.perf_counter()
            for _ in range(it):
                fn()
            torch.xpu.synchronize()
            return (time.perf_counter() - t) / it

        t_gemv = t_of(lambda: lin(x1))
        t_2 = t_of(lambda: lin.gemm(x2))
        t_8 = t_of(lambda: lin.gemm(x8))
        bw = lin.nbytes / t_8 / 1e9
        msg = f"{n}x{k}: gemv {t_gemv * 1e6:.1f} us, gemm M=2 {t_2 * 1e6:.1f} us" \
              f" (x{t_2 / t_gemv:.2f}), M=8 {t_8 * 1e6:.1f} us (x{t_8 / t_gemv:.2f}), {bw:.0f} GB/s"
        assert t_2 < 1.6 * t_gemv, msg          # T = 2 is nearly free
        assert t_8 < 6.0 * t_gemv, msg          # 8 rows, one weight pass
        assert bw > 50, msg                     # not pathologically slow
    finally:
        del lin
