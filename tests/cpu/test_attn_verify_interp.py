"""CPU reference test of the verify attention kernel (S31 step 1).

The kernel runs here under the Triton interpreter on CPU tensors (the same trick
as test_gptoss_attn.py): TRITON_INTERPRET must be set before the first Triton
import, and this file sorts before every other test file, so it wins the race.

Small shapes only, random data, fp32 cache: the real Gemma shapes, the fp16 cache
and the timings are covered by tests/gpu/test_attn_verify.py in a GPU job.
"""
import os

os.environ["TRITON_INTERPRET"] = "1"

import pytest

pytest.importorskip("triton")

import torch
import triton

from pynference.kernels import attn_verify, kv_key_pos

EPS = 1e-4


def ref(q, kc, vc, kn, vn, kp, pos0, window, n_len):
    """[T, Hq, D] float64: query row i sits at position pos0+i and sees the cached
    slots with key_pos >= 0 inside the window (the first n_len slots), then the new
    rows i' <= i. Scale 1.0."""
    T, Hq, D = q.shape
    Hkv = kc.shape[0]
    G = Hq // Hkv
    q, kc, vc, kn, vn = (a.double() for a in (q, kc, vc, kn, vn))
    pos = (pos0 + torch.arange(T))[:, None]
    kpos = kp[:n_len].long()[None, :]
    vis = (kpos >= 0) & (pos >= kpos)
    if window:
        vis &= pos - kpos < window
    i = torch.arange(T)
    visn = i[None, :] <= i[:, None]
    if window:
        visn &= i[:, None] - i[None, :] < window
    K = torch.cat([kc[:, :n_len], kn.permute(1, 0, 2)], 1)              # [Hkv, S', D]
    V = torch.cat([vc[:, :n_len], vn.permute(1, 0, 2)], 1)
    m = torch.cat([vis, visn], 1)[None, None]                           # [1, 1, T, S']
    q4 = q.view(T, Hkv, G, D).permute(1, 2, 0, 3)                       # [Hkv, G, T, D]
    Kt = K.transpose(1, 2).unsqueeze(1)                                  # [Hkv, 1, D, S']
    s = torch.matmul(q4, Kt).masked_fill(~m, float("-inf"))              # [Hkv, G, T, S']
    o = torch.matmul(s.softmax(-1), V.unsqueeze(1))                      # [Hkv, G, T, D]
    return o.permute(2, 0, 1, 3).reshape(T, Hkv * G, D)


def _case(T, Hq, Hkv, D, S, window, pos0, seed=0, n_len=None):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.rand(*s, generator=g) * 2 - 1                   # noqa: E731
    q, kn, vn = r(T, Hq, D), r(T, Hkv, D), r(T, Hkv, D)
    kc, vc = r(Hkv, S, D) * 0.2, r(Hkv, S, D) * 0.5
    kp = kv_key_pos(pos0, S, window, "cpu")
    if n_len is None:
        n_len = min(pos0, S)
    return q, kc, vc, kn, vn, kp, pos0, window, n_len


def _check(T, Hq, Hkv, D, S, window, pos0, split, seed=0, n_len=None):
    q, kc, vc, kn, vn, kp, pos0, window, n_len = _case(T, Hq, Hkv, D, S, window, pos0, seed, n_len)
    got = attn_verify(q, kc, vc, kn, vn, kp, pos0, n_len, window,
                      max(triton.cdiv(n_len, split), 1), split)
    assert got.shape == (T, Hq, D) and got.dtype == torch.float32
    err = (got.double() - ref(q, kc, vc, kn, vn, kp, pos0, window, n_len)).abs().max().item()
    assert err < EPS, (T, Hq, D, S, window, pos0, n_len, split, err)


def test_ring_partial_then_wrapped():
    """sliding window, ring of 8 slots: partially filled, exactly full, wrapped"""
    for pos0 in (5, 8, 40):
        _check(3, 4, 2, 8, 8, 8, pos0, split=4, seed=pos0)


def test_ring_empty_slots_scanned():
    """never-written slots (key_pos -1) inside the scanned range are ignored"""
    _check(4, 3, 1, 8, 8, 8, 5, split=4, n_len=8, seed=1)


def test_full_attention():
    """window 0: every written slot, few and many keys, one and two splits"""
    for pos0, split in [(3, 4), (11, 4), (15, 8)]:
        _check(2, 4, 2, 8, 16, 0, pos0, split=split, seed=pos0 + 2)


def test_full_block_rows():
    """T = spec_max: row 0 sees only the old keys, the last row also all 8 new ones"""
    _check(8, 2, 2, 4, 16, 0, 4, split=4, seed=5)


def test_head_per_row_and_odd_D():
    """G > 1 with one KV head, and a head_dim that is not a power of two"""
    _check(3, 4, 1, 8, 16, 0, 7, split=4, seed=6)
    _check(2, 3, 1, 5, 8, 4, 6, split=4, seed=7)


def test_cache_is_not_written():
    q, kc, vc, kn, vn, kp, pos0, window, n_len = _case(3, 2, 2, 8, 8, 8, 20, seed=8)
    k0, v0 = kc.clone(), vc.clone()
    attn_verify(q, kc, vc, kn, vn, kp, pos0, n_len, window, 1, 4)
    assert torch.equal(kc, k0) and torch.equal(vc, v0)


def test_key_pos_ring_and_full():
    """ring: slot p % W holds p until the ring wraps; full: slot p holds p, -1 after"""
    assert kv_key_pos(5, 8, 8, "cpu").tolist() == [0, 1, 2, 3, 4, -1, -1, -1]
    assert kv_key_pos(8, 8, 8, "cpu").tolist() == [0, 1, 2, 3, 4, 5, 6, 7]
    assert kv_key_pos(20, 8, 8, "cpu").tolist() == [16, 17, 18, 19, 12, 13, 14, 15]
    assert kv_key_pos(0, 4, 0, "cpu").tolist() == [-1, -1, -1, -1]
    assert kv_key_pos(3, 6, 0, "cpu").tolist() == [0, 1, 2, -1, -1, -1]
