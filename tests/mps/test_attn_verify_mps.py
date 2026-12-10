"""S47 step 2: the Metal twin of `attn_verify` (the speculative verify
attention of pynference/kernels.py, S31) against the exact softmax on CPU in
float64 over the same fp16-rounded keys/values, with the real shapes of the
Mac's models and small shapes, ring and full caches, partial and full
contexts.

The public function of `pynference/kernels.py` dispatches at the top to
`pynference/mps/kernels.py` (C17) when q lives on MPS, so these tests
exercise the dispatch itself. The `key_pos` tables are built here slot by
slot with the documented `kv_key_pos` semantics (independent of the
function), and the visibility rule is the contract: slot s is visible to
row i at position `pos0 + i` when `kpos[s] >= 0` and `pos - kpos[s]` is in
`[0, window)` (window == 0: every written slot); the new rows ip are
visible to row i when ip <= i (and in the window). Random data only;
skipped everywhere but the Mac. Run with `-s` to print the per-case errors.
"""
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS not available (not the Mac)")

from pynference import kernels as K

REL_TOL = 1e-5


def _key_pos(n_past: int, n_slots: int, window: int) -> torch.Tensor:
    """The `kv_key_pos` semantics, written slot by slot on CPU: a ring slot j
    holds the latest position < n_past congruent to j (mod window); a full
    layer has slot j = position j, -1 once past the context."""
    kp = torch.full((n_slots,), -1, dtype=torch.int32)
    if window:
        for p in range(n_past):
            kp[p % window] = p
    else:
        m = min(n_past, n_slots)
        kp[:m] = torch.arange(m, dtype=torch.int32)
    return kp


def _ref(q, k, v, kn, vn, kpos, pos0, n_len, window):
    """Exact softmax per (row, head) in float64 on CPU over the visible keys:
    the cache slots s < n_len with kpos[s] >= 0 and pos - kpos[s] in
    [0, window), plus the new rows ip <= i of the same query."""
    T, Hq, D = q.shape
    Hkv, S, _ = k.shape
    G = Hq // Hkv
    qd = q.double()
    kd = k.double()
    vd = v.double()
    knd = kn.double()
    vnd = vn.double()
    hkv = torch.arange(Hq) // G                     # the key head of each query head
    kc = kd[hkv, :n_len]                            # [Hq, n_len, D]
    vc = vd[hkv, :n_len]
    kn2 = knd[:, hkv]                               # [T, Hq, D]
    vn2 = vnd[:, hkv]
    out = torch.empty(T, Hq, D, dtype=torch.float64)
    for i in range(T):
        pos = pos0 + i
        kp = kpos[:n_len].long()
        vis = (kp >= 0) & (kp <= pos)
        if window:
            vis &= pos - kp < window
        sc = torch.einsum("hsd,hd->hs", kc, qd[i])
        sc = torch.where(vis, sc, torch.tensor(-torch.inf, dtype=torch.float64))
        # the new rows: ip <= i (and in the window); row i always sees its own
        # (ip == i), so the max below is finite
        ips = [ip for ip in range(min(i, T - 1) + 1)
               if not window or i - ip < window]
        scn = torch.stack([(kn2[ip] * qd[i]).sum(-1) for ip in ips])   # [n, Hq]
        m = torch.maximum(sc.max(), scn.max())
        p = torch.cat([torch.exp(sc - m), torch.exp(scn - m).t()], dim=1)
        vv = torch.cat([vc, vn2[ips].permute(1, 0, 2)], dim=1)
        out[i] = torch.einsum("hs,hsd->hd", p, vv) / p.sum(-1, keepdim=True)
    return out


def _rel_err(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-12))


# (T, Hq, Hkv, D, n_past, window, nsp, split); window > 0: a ring of
# `window` slots, window == 0: a full cache of max(2*n_past, 2048) slots.
CASES = [
    (2, 4, 2, 64, 40, 0, 2, 32),        # small, full cache, partial context
    (5, 4, 2, 64, 10, 16, 2, 8),        # small, ring, partial context
    (8, 8, 4, 128, 300, 1024, 8, 128),  # ring, partial context
    (4, 16, 8, 256, 1024, 1024, 8, 128),   # gemma4-12B swa layer, full ring
    (4, 16, 8, 512, 1500, 0, 8, 256),      # gemma4-12B full layer, partial
    (2, 24, 4, 256, 4096, 0, 16, 256),     # Qwen3.8-27B attn layer, full
]


@pytest.mark.parametrize("T,Hq,Hkv,D,n_past,window,nsp,split", CASES)
def test_attn_verify(T, Hq, Hkv, D, n_past, window, nsp, split):
    S = window if window else max(2 * n_past, 2048)
    assert nsp * split >= min(n_past, S)
    gen = torch.Generator().manual_seed(47)
    q = torch.randn(T, Hq, D, generator=gen)
    # the caches and the new rows are fp16 on device; the reference sees the
    # same rounded values
    k = torch.randn(Hkv, S, D, generator=gen).half()
    v = torch.randn(Hkv, S, D, generator=gen).half()
    kn = torch.randn(T, Hkv, D, generator=gen).half()
    vn = torch.randn(T, Hkv, D, generator=gen).half()
    kpos = _key_pos(n_past, S, window)
    n_len = min(n_past, S)
    got = K.attn_verify(q.to("mps"), k.to("mps"), v.to("mps"),
                        kn.to("mps"), vn.to("mps"), kpos.to("mps"),
                        torch.tensor([n_past], dtype=torch.int32),
                        torch.tensor([n_len], dtype=torch.int32),
                        window, nsp, split)
    ref = _ref(q, k.float(), v.float(), kn.float(), vn.float(),
               kpos, n_past, n_len, window)
    assert got.device.type == "mps" and got.dtype == torch.float32
    assert got.shape == (T, Hq, D)
    err = _rel_err(got.cpu().numpy(), ref.numpy())
    if err > REL_TOL:
        pytest.fail(f"attn_verify T{T} Hq{Hq} D{D} S{S} n_past{n_past} "
                    f"window{window}: rel-L2 {err:.3e} > {REL_TOL:g}")
    print(f"  attn_verify T{T} Hq{Hq} Hkv{Hkv} D{D} S{S} n_past{n_past} "
          f"window{window}  rel-L2 {err:.3e}")