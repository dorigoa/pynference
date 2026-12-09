"""S45 step 2: the Metal twin of `attn_decode` (split of the context +
combination, partial softmax in fp32, fp16 caches) against the exact softmax
on CPU in float64 over the same fp16-rounded keys/values, with the real
shapes of the Mac's models and small shapes, full and partial contexts.

The public function of `pynference/kernels.py` dispatches at the top to
`pynference/mps/kernels.py` (C17) when q lives on MPS, so these tests
exercise the dispatch itself. Random data only; skipped everywhere but the
Mac. Run with `-s` to print the per-case errors for the report.
"""
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS not available (not the Mac)")

from pynference import kernels as K

REL_TOL = 1e-5


def _ref(q, k, v, n, sinks=None):
    """Exact softmax attention of one query token, float64 on CPU, over the
    first n keys of every head (the splits of the kernel are exact: the
    combination of the partial softmaxes is the full softmax)."""
    Hq, D = q.shape
    Hkv, S, _ = k.shape
    G = Hq // Hkv
    out = torch.empty(Hq, D, dtype=torch.float64)
    for hq in range(Hq):
        kk = k[hq // G, :n].double()
        vv = v[hq // G, :n].double()
        sc = kk @ q[hq].double()
        m = sc.max()
        if sinks is not None:
            m = torch.maximum(m, sinks[hq].double())
        p = torch.exp(sc - m)
        den = p.sum()
        if sinks is not None:
            den = den + torch.exp(sinks[hq].double() - m)
        out[hq] = (p[:, None] * vv).sum(0) / den
    return out


def _rel_err(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-12))


@pytest.mark.parametrize("Hq,Hkv,D,S,n,nsp,split,sinks", [
    (4, 2, 64, 64, 37, 3, 16, False),        # small, partial context
    (4, 2, 64, 64, 64, 4, 16, True),         # small, with sinks
    (16, 8, 256, 1024, 1024, 8, 128, False),  # gemma4-12B swa layer
    (16, 8, 512, 2048, 2048, 8, 256, False),  # gemma4-12B full layer
    (16, 8, 512, 2048, 1000, 8, 256, False),  # full cache, partial context
    (24, 4, 256, 4096, 4096, 16, 256, False),  # Qwen3.8-27B attn layer
])
def test_attn_decode(Hq, Hkv, D, S, n, nsp, split, sinks):
    gen = torch.Generator().manual_seed(45)
    q = torch.randn(Hq, D, generator=gen)
    # the caches are fp16 on device; the reference sees the same rounded values
    k = torch.randn(Hkv, S, D, generator=gen).half()
    v = torch.randn(Hkv, S, D, generator=gen).half()
    n_len = torch.tensor([n], dtype=torch.int64)
    sinks_m = torch.rand(Hq, generator=gen) if sinks else None
    got = K.attn_decode(q.to("mps"), k.to("mps"), v.to("mps"), n_len.to("mps"),
                        nsp, split, sinks=None if sinks_m is None else sinks_m.to("mps"))
    ref = _ref(q, k.float(), v.float(), n,
               None if sinks_m is None else sinks_m)
    assert got.device.type == "mps" and got.dtype == torch.float32
    err = _rel_err(got.cpu().numpy(), ref.numpy())
    if err > REL_TOL:
        pytest.fail(f"attn_decode Hq{Hq} Hkv{Hkv} D{D} S{S} n{n} sinks={sinks}: "
                    f"rel-L2 {err:.3e} > {REL_TOL:g}")
    print(f"  attn_decode Hq{Hq} Hkv{Hkv} D{D} S{S} n{n} nsp{nsp} "
          f"sinks={int(sinks)}  rel-L2 {err:.3e}")


def test_workspace_reuse():
    """The `ws` contract of the Triton twin: the caller's partial buffers are
    written and reused (graph-style decode keeps them static)."""
    gen = torch.Generator().manual_seed(5)
    Hq, Hkv, D, S, n, nsp, split = 4, 2, 64, 64, 50, 4, 16
    q = torch.randn(Hq, D, generator=gen)
    k = torch.randn(Hkv, S, D, generator=gen).half()
    v = torch.randn(Hkv, S, D, generator=gen).half()
    dev = "mps"
    ws = (torch.empty(Hq * nsp, device=dev), torch.empty(Hq * nsp, device=dev),
          torch.empty(Hq * nsp * D, device=dev))
    for n2 in (50, 37):
        got = K.attn_decode(q.to("mps"), k.to("mps"), v.to("mps"),
                            torch.tensor([n2]), nsp, split, ws=ws)
        ref = _ref(q, k.float(), v.float(), n2)
        assert _rel_err(got.cpu().numpy(), ref.numpy()) <= REL_TOL
    # the partial max of an empty split is -inf, as the Triton kernel leaves it
    assert ws[0].min().item() == float("-inf")