"""S42 step 4: MLinear / MStacked / make_dense (contract C18) against the
fp32 CPU reference (`ref_dequant` via gguf-py), on synthetic blocks.

- M == 1 (the Metal GEMV): relative error <= 1e-3, as in test_gemv.
- M > 1 (`gemm`, the fused M-row Metal GEMV of S47): fp32 accumulation, so
  the same 1e-3 as M == 1 (before S47 this was dequant bf16 + matmul at 5e-2).
- `rows_dequant` within 1 bf16 ulp of the reference (as test_quant).
- `rows(a, b)` zero-copy views and MStacked (mixed qtypes) against the same
  references.

Skipped everywhere but the Mac (`pytest.mark.skipif` below).
"""
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS not available (not the Mac)")

from pynference.mps import quant as mq
from pynference.quant.ref import ref_dequant
from pynference.quant.types import TYPES

SIX = ["Q4_K", "Q6_K", "Q5_K", "Q8_0", "Q4_0", "Q4_1"]

_SCALE_OFFS = {"Q4_0": [(0, 2)], "Q4_1": [(0, 2), (2, 4)], "Q8_0": [(0, 2)],
               "Q4_K": [(0, 2), (2, 4)], "Q5_K": [(0, 2), (2, 4)],
               "Q6_K": [(208, 210)]}


def _synthetic(qtype: str, n: int, nblocks: int, seed: int) -> np.ndarray:
    """Random GGUF bytes with the d/m fp16 fields drawn uniformly in [-1, 1]."""
    t = TYPES[qtype]
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size=(n, nblocks * t.block_bytes), dtype=np.uint8)
    view = raw.reshape(n, nblocks, t.block_bytes)
    for lo, hi in _SCALE_OFFS[qtype]:
        vals = rng.uniform(-1.0, 1.0, size=(n, nblocks)).astype(np.float16)
        view[:, :, lo:hi] = vals.view(np.uint8).reshape(n, nblocks, hi - lo)
    return raw


def _ulp_bf16(x: torch.Tensor) -> torch.Tensor:
    t = x.to(torch.bfloat16)
    up = torch.nextafter(t, torch.full_like(t, float("inf")))
    return (up.to(torch.float32) - t.to(torch.float32)).abs()


def _rel(y: torch.Tensor, ref: torch.Tensor) -> float:
    y = y.detach().to("cpu").float()          # ref is the CPU fp32 reference
    return ((y - ref).abs().max() / ref.abs().max().clamp_min(1e-12)).item()


@pytest.mark.parametrize("qtype", SIX)
def test_mlinear(qtype):
    t = TYPES[qtype]
    n, nblocks = 16, 8
    k = nblocks * t.block
    raw = _synthetic(qtype, n, nblocks, seed=11)
    ref = torch.from_numpy(ref_dequant(raw, qtype))            # [n, k] fp32

    lin = mq.make_dense(qtype, raw, n, k, "mps")
    assert isinstance(lin, mq.MLinear) and lin.qtype == qtype

    # M == 1: the Metal GEMV
    torch.manual_seed(1)
    x1 = torch.randn(1, k, device="mps")
    y1 = lin(x1[0])
    rel1 = _rel(y1, ref @ x1[0].cpu())
    print(f"{qtype} M=1: rel {rel1:.3e}")
    assert rel1 <= 1e-3

    # M = 4: gemm (the fused M-row Metal GEMV of S47, fp32 accumulation)
    torch.manual_seed(2)
    x4 = torch.randn(4, k, device="mps")
    y4 = lin.gemm(x4)
    rel4 = _rel(y4, (ref @ x4.T.cpu()).T)          # [4, n] like y4
    print(f"{qtype} M=4: rel {rel4:.3e}")
    assert rel4 <= 1e-3

    # M = 1 and M = 9 go through `__call__` (GEMV / dequant bf16 + matmul)
    assert _rel(lin.gemm(x1), (ref @ x1[0].cpu()).unsqueeze(0)) <= 1e-3
    torch.manual_seed(3)
    x9 = torch.randn(9, k, device="mps")
    assert _rel(lin.gemm(x9), (ref @ x9.T.cpu()).T) <= 5e-2

    # rows_dequant: the embedding path, within 1 bf16 ulp
    idx = torch.tensor([0, 7, n - 1])
    rd = lin.rows_dequant(idx).cpu()
    err = (rd - ref[idx]).abs()
    bad = err > _ulp_bf16(ref[idx])
    assert not bool(bad.any()), f"{qtype}: rows_dequant beyond 1 ulp"

    # rows(a, b): zero-copy view, same GEMV numerics
    sub = lin.rows(3, 9)
    assert sub.N == 6 and sub.K == k
    rel_sub = _rel(sub(x1[0]), ref[3:9] @ x1[0].cpu())
    assert rel_sub <= 1e-3

    # dequant(): [n, k] bf16, within 1 ulp
    w = lin.dequant()
    assert w.dtype == torch.bfloat16 and w.shape == (n, k)
    assert not bool(((w.cpu().float() - ref).abs() > _ulp_bf16(ref)).any())


def test_mstacked_mixed_qtypes():
    """MStacked of Q4_0 + Q4_1 (the Gemma 4 qkv case) vs the same references."""
    n, nblocks = 12, 8
    k = nblocks * TYPES["Q4_0"].block
    raw0 = _synthetic("Q4_0", n, nblocks, seed=3)
    raw1 = _synthetic("Q4_1", n, nblocks, seed=4)
    ref = torch.cat([torch.from_numpy(ref_dequant(raw0, "Q4_0")),
                     torch.from_numpy(ref_dequant(raw1, "Q4_1"))])

    st = mq.MStacked([mq.make_dense("Q4_0", raw0, n, k, "mps"),
                      mq.make_dense("Q4_1", raw1, n, k, "mps")])
    assert st.N == 2 * n and st.K == k and st.qtype is None

    torch.manual_seed(5)
    x = torch.randn(1, k, device="mps")
    rel = _rel(st(x[0]), ref @ x[0].cpu())
    print(f"MStacked M=1: rel {rel:.3e}")
    assert rel <= 1e-3

    # gemm (S47 step 2, C11): the parts run the M-row Metal GEMV, the
    # outputs are concatenated — same tolerance as `MLinear.gemm` at M = 4
    x4 = torch.randn(4, k, device="mps")
    rel4 = _rel(st.gemm(x4), x4.cpu() @ ref.T)
    print(f"MStacked gemm M=4: rel {rel4:.3e}")
    assert rel4 <= 1e-3

    idx = torch.tensor([0, n - 1, n, 2 * n - 1])          # spans both parts
    rd = st.rows_dequant(idx).cpu()
    assert not bool(((rd - ref[idx]).abs() > _ulp_bf16(ref[idx])).any())


def test_make_dense_f32():
    """F32 dense weights (the Qwen ssm_alpha/beta case): plain torch path."""
    n, k = 8, 64
    w = np.random.default_rng(6).standard_normal((n, k)).astype(np.float32)
    lin = mq.make_dense("F32", w.view(np.uint8).reshape(n, k * 4), n, k, "mps")
    assert isinstance(lin, mq.MLinear)
    torch.manual_seed(7)
    x = torch.randn(1, k, device="mps")
    y = lin(x[0])
    ref = torch.from_numpy(w) @ x[0].cpu()
    assert _rel(y, ref) <= 1e-5
    idx = torch.tensor([2, 5])
    assert torch.equal(lin.rows_dequant(idx).cpu(), torch.from_numpy(w[idx]))


def test_make_dense_rejects_bad_sizes():
    with pytest.raises(ValueError):
        mq.make_dense("Q4_0", np.zeros(10, dtype=np.uint8), 4, 64, "mps")