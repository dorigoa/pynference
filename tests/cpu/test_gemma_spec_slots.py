"""The ring bookkeeping of `verify`/`rollback` (S31 steps 2-3, plan 3.7), on CPU.

`Gemma4._verify_body` writes T rows into the sliding-window ring and saves the rows it
overwrites; `rollback(n)` puts back the ones at a position >= n. Here the cache is a
table of *positions* (the same numbers `kv_key_pos` reports), so the property to check is
plain: after write + restore, slot j must hold exactly the position `kv_key_pos(n)` says
it does -- otherwise a later `attn_verify` would read a rejected row as the position it
overwrote, which is inside its window."""
import torch

from pynference.kernels import kv_key_pos
from pynference.models.gemma4 import ring_restore, spec_restore, spec_slots


def _verify_rollback(n_past: int, W: int, T: int, n: int):
    """One verify + rollback on a ring of W slots; returns (cache, expected)."""
    pos = torch.arange(n_past, n_past + T)
    cache = kv_key_pos(n_past, W, W, "cpu").to(torch.int64)[None, :, None].clone()  # [1,W,1]
    slots = spec_slots(pos, W)
    saved = cache[:, slots].clone()                       # what _verify_body keeps
    cache[:, slots] = pos[None, :, None]                  # ... and writes
    keep = spec_restore(pos, n)
    cache[:, slots[keep]] = saved[:, keep]                # what rollback puts back
    return cache[0, :, 0], kv_key_pos(n, W, W, "cpu").to(torch.int64)


def test_ring_is_exact_after_rollback():
    for W in (4, 8, 1024):
        for n_past in (1, 3, 5, 7, 8, 9, 11, 20, 1030):
            for T in (2, 3, 8):
                if T > W:
                    continue          # one row per slot: the model has T <= 8 < window = 1024
                for n in range(n_past + 1, n_past + T + 1):
                    got, want = _verify_rollback(n_past, W, T, n)
                    assert torch.equal(got, want), (W, n_past, T, n, got.tolist(), want.tolist())


def test_rollback_restores_the_rejected_rows_only():
    pos = torch.arange(100, 108)
    assert spec_restore(pos, 108).tolist() == [False] * 8               # nothing was rejected
    assert spec_restore(pos, 107).tolist() == [False] * 7 + [True]      # 1 rejected
    assert spec_restore(pos, 101).tolist() == [False] + [True] * 7      # 7 rejected
    assert spec_restore(pos, 100).tolist() == [True] * 8                # all (outside C11)


def test_ring_slots_wrap_full_layers_do_not():
    pos = torch.arange(1022, 1026)
    assert spec_slots(pos, 1024).tolist() == [1022, 1023, 0, 1]         # the ring wraps
    assert torch.equal(spec_slots(pos, 0), pos)                         # full: slot = pos


def test_two_verifies_in_a_row():
    """The rows saved by a verify are always right for *that* verify, so a second one
    that keeps some rows and rolls the rest back still leaves an exact cache."""
    W, n_past, T1, T2 = 8, 5, 3, 4
    pos1 = torch.arange(n_past, n_past + T1)
    n1 = n_past + 2                                    # 2 of the first block survive
    cache = kv_key_pos(n_past, W, W, "cpu").to(torch.int64)[None, :, None]
    s1 = spec_slots(pos1, W)
    saved1 = cache[:, s1].clone()
    cache[:, s1] = pos1[None, :, None]
    k1 = spec_restore(pos1, n1)
    cache[:, s1[k1]] = saved1[:, k1]
    pos2 = torch.arange(n1, n1 + T2)
    n2 = n1 + 1
    s2 = spec_slots(pos2, W)
    saved2 = cache[:, s2].clone()
    cache[:, s2] = pos2[None, :, None]
    k2 = spec_restore(pos2, n2)
    cache[:, s2[k2]] = saved2[:, k2]
    assert torch.equal(cache[0, :, 0], kv_key_pos(n2, W, W, "cpu").to(torch.int64))


def _ring_restore_slices():
    """Every (W, pos0, T, n) the model can hit: yields the triples and the rows they must cover."""
    for W in (4, 8, 16, 1024):
        for pos0 in (0, 1, 3, 7, 8, 9, 15, 16, 1022, 1024, 1027, 2049):
            for T in (2, 3, 8):
                if T > W:
                    continue
                for n in range(pos0 + 1, pos0 + T + 1):
                    yield W, pos0, T, n, ring_restore(pos0, n - pos0, T, W)


def test_ring_restore_triples_are_the_rejected_rows():
    """The triples are what `Gemma4.rollback` copies: plain in-ring slices (at most two,
    since T <= 8 < window), covering exactly the slots of positions n .. pos0+T-1."""
    for W, pos0, T, n, tr in _ring_restore_slices():
        rejected = list(range(n, pos0 + T))
        assert sum(b - a for a, b, _ in tr) == len(rejected)
        for a, b, s in tr:
            assert 0 <= a < b <= W, (W, pos0, T, n, tr)          # a whole slice inside the ring
            assert b - a <= T
            for k in range(b - a):
                # column a+k is the slot of the position whose saved row is s+k
                assert (pos0 + s + k) % W == a + k, (W, pos0, T, n, tr)
        cols = sorted(c for a, b, _ in tr for c in range(a, b))
        assert cols == sorted((pos0 + i) % W for i in range(n - pos0, T)), (W, pos0, T, n, tr)
        if len(tr) == 2:                                          # only at a wrap
            assert tr[0][1] == W and tr[1][0] == 0 and tr[0][2] < tr[1][2]


def test_ring_restore_empty_keeps_everything():
    assert ring_restore(100, 8, 8, 1024) == []                    # n == pos0 + T: nothing rejected
    assert ring_restore(100, 4, 4, 1024) == []
    assert ring_restore(100, 8, 8, 4) == []


def test_rollback_with_slices_leaves_an_exact_cache():
    """Same as `test_ring_is_exact_after_rollback`, but restoring with the two slices
    `Gemma4.rollback` really uses instead of an index tensor."""
    for W, pos0, T, n, tr in _ring_restore_slices():
        pos = torch.arange(pos0, pos0 + T)
        cache = kv_key_pos(pos0, W, W, "cpu").to(torch.int64)[None, :, None].clone()
        slots = spec_slots(pos, W)
        saved = cache[:, slots].clone()
        cache[:, slots] = pos[None, :, None]
        for a, b, s in tr:
            cache[:, a:b] = saved[:, s:s + b - a]
        want = kv_key_pos(n, W, W, "cpu").to(torch.int64)
        assert torch.equal(cache[0, :, 0], want), (W, pos0, T, n)
