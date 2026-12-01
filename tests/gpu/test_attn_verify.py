"""GPU tests for kernels.attn_verify (S31 step 1): T queries against a read-only
KV cache plus the T new rows, with the ring position mask.

Run only inside a GPU job (2.4); skipped when the GPUs are hidden. Shapes are the
real per-rank Gemma-4-31B ones (32 query heads -> 16, 16/4 KV heads -> 8/2) with
the 1024-slot ring and the 8192-position full cache, plus small cases. The CPU
transcription of the same contract is tests/cpu/test_attn_verify_interp.py.
"""
import pytest

import torch
import triton

if not hasattr(torch, "xpu") or torch.xpu.device_count() == 0:
    pytest.skip("no XPU device available", allow_module_level=True)

from pynference.kernels import attn_verify, kv_key_pos

DEV = torch.device("xpu", 0)
# same margin as test_attn_decode: fp32 accumulation over fp16 keys/values
ATOL = 1e-4


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def ref(q, kc, vc, kn, vn, kp, pos0, window, n_len):
    """[T, Hq, D] float32: visible keys are the cached slots with key_pos >= 0
    inside the window (up to n_len slots), then the new rows i' <= i."""
    T, Hq, D = q.shape
    Hkv = kc.shape[0]
    G = Hq // Hkv
    pos = (pos0 + torch.arange(T, device=q.device))[:, None]
    kpos = kp[:n_len].long()[None, :]
    vis = (kpos >= 0) & (pos >= kpos)
    if window:
        vis &= pos - kpos < window
    i = torch.arange(T, device=q.device)
    visn = i[None, :] <= i[:, None]
    if window:
        visn &= i[:, None] - i[None, :] < window
    K = torch.cat([kc[:, :n_len].float(), kn.permute(1, 0, 2)], 1)          # [Hkv, S', D]
    V = torch.cat([vc[:, :n_len].float(), vn.permute(1, 0, 2)], 1)
    m = torch.cat([vis, visn], 1)[None, None]                                # [1, 1, T, S']
    q4 = q.view(T, Hkv, G, D).permute(1, 2, 0, 3)                            # [Hkv, G, T, D]
    Kt = K.transpose(1, 2).unsqueeze(1)                                      # [Hkv, 1, D, S']
    s = torch.matmul(q4, Kt).masked_fill(~m, float("-inf"))                  # [Hkv, G, T, S']
    o = torch.matmul(s.softmax(-1), V.unsqueeze(1))                           # [Hkv, G, T, D]
    return o.permute(2, 0, 1, 3).reshape(T, Hkv * G, D)


# T, Hq, Hkv, D, S, window, pos0, n_len(None = min(pos0, S)), split
CASES = [
    (2, 4, 2, 64, 8, 8, 5, None, 4),           # small ring, partially filled
    (3, 4, 2, 64, 8, 8, 40, None, 4),          # small ring, wrapped around
    (4, 4, 2, 64, 8, 8, 5, 8, 4),              # empty slots (key_pos -1) scanned
    (8, 2, 1, 32, 16, 0, 3, None, 4),          # small full attention, 3 keys
    (5, 16, 8, 256, 1024, 1024, 37, None, 256),      # Gemma sliding layer, ring partial
    (8, 16, 8, 256, 1024, 1024, 1500, None, 256),    # Gemma sliding layer, ring full
    (4, 16, 2, 512, 8192, 0, 5, None, 1024),         # Gemma full layer, tiny context
    (8, 16, 2, 512, 8192, 0, 3000, None, 1024),      # Gemma full layer, 3000 keys
]


@pytest.mark.parametrize("T,Hq,Hkv,D,S,window,pos0,n_len,split", CASES)
def test_attn_verify(T, Hq, Hkv, D, S, window, pos0, n_len, split):
    q = torch.randn(T, Hq, D, device=DEV)
    kc = (torch.randn(Hkv, S, D, device=DEV) * 0.1).half()
    vc = (torch.randn(Hkv, S, D, device=DEV) * 0.1).half()
    kn = torch.randn(T, Hkv, D, device=DEV)
    vn = torch.randn(T, Hkv, D, device=DEV)
    kp = kv_key_pos(pos0, S, window, DEV)
    if n_len is None:
        n_len = min(pos0, S)
    n_split = triton.cdiv(n_len, split)
    o = attn_verify(q, kc, vc, kn, vn, kp, pos0, n_len, window, n_split, split)
    assert o.shape == (T, Hq, D) and o.dtype == torch.float32
    err = (o - ref(q, kc, vc, kn, vn, kp, pos0, window, n_len)).abs().max().item()
    assert err < ATOL, (T, Hq, D, S, window, pos0, n_len, err)


@pytest.mark.parametrize("T,Hq,Hkv,D,S,window,pos0,n_len,split", CASES)
def test_cache_untouched(T, Hq, Hkv, D, S, window, pos0, n_len, split):
    kc = (torch.randn(Hkv, S, D, device=DEV) * 0.1).half()
    vc = (torch.randn(Hkv, S, D, device=DEV) * 0.1).half()
    k0, v0 = kc.clone(), vc.clone()
    q = torch.randn(T, Hq, D, device=DEV)
    kn = torch.randn(T, Hkv, D, device=DEV)
    vn = torch.randn(T, Hkv, D, device=DEV)
    kp = kv_key_pos(pos0, S, window, DEV)
    attn_verify(q, kc, vc, kn, vn, kp, pos0, min(pos0, S), window,
                triton.cdiv(min(pos0, S), split), split)
    assert torch.equal(kc, k0) and torch.equal(vc, v0)


def test_key_pos_ring_and_full():
    """ring: slot p % W holds p until the ring wraps; full: slot p holds p, -1 after"""
    kp = kv_key_pos(5, 8, 8, DEV).cpu().tolist()
    assert kp == [0, 1, 2, 3, 4, -1, -1, -1]
    kp = kv_key_pos(8, 8, 8, DEV).cpu().tolist()
    assert kp == [0, 1, 2, 3, 4, 5, 6, 7]
    kp = kv_key_pos(20, 8, 8, DEV).cpu().tolist()
    assert kp == [16, 17, 18, 19, 12, 13, 14, 15]
    kp = kv_key_pos(0, 4, 0, DEV).cpu().tolist()
    assert kp == [-1, -1, -1, -1]
    kp = kv_key_pos(3, 6, 0, DEV).cpu().tolist()
    assert kp == [0, 1, 2, -1, -1, -1]
