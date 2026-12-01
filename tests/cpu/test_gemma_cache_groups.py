"""The slot groups the S31 GPU worker's cache probe compares (CPU, pure indexing).

`tests/gpu/_gemma_verify_worker.py` fails the job when the slots no `verify` ever wrote
differ between the speculative path and the token-by-token replay, so the groups come
from `kv_key_pos` -- which slot holds which position -- and a wrong group would either
hide a lost `rollback` row or fail the job over rows a `verify` legitimately rewrote.
Checked against a table built the slow way: replay the writes of positions
0..n_past-1 into the slots (a ring of `window`, or slot = position when window == 0).
"""
import importlib.util
import pathlib

import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "gemma_verify_worker", ROOT / "tests" / "gpu" / "_gemma_verify_worker.py")
w = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(w)

DEV = "cpu"


def held(n_past, n_slots, window):
    """Position each slot holds after writing positions 0..n_past-1 (-1 = never written),
    the way the cache really does it: position p goes to slot p % window (ring) or p."""
    t = torch.full((n_slots,), -1, dtype=torch.int64)
    for p in range(n_past):
        s = p % window if window else p
        if s < n_slots:
            t[s] = p
    return t


def _check(n_past, n_slots, window, L0):
    kp = held(n_past, n_slots, window)
    clean, grown = w.slot_groups(n_past, n_slots, window, L0, DEV)
    assert clean.shape == grown.shape == (n_slots,)
    both = clean & grown
    assert not bool(both.any())                                   # disjoint
    valid = (kp >= 0) & (kp < n_past)
    assert bool((clean | grown).eq(valid).all())                  # and nothing else
    for mask, lo, hi in ((clean, 0, L0), (grown, L0, n_past)):
        got = kp[mask]
        assert bool(((got >= lo) & (got < hi)).all())
        want = torch.arange(lo, max(lo, min(hi, n_past)))   # L0 may sit past the context
        want = want[(want >= 0) & ((want % window if window else want) < n_slots)]
        if window:                                                # a ring keeps the last ones
            want = want[want >= n_past - n_slots] if n_past > n_slots else want
        assert sorted(got.tolist()) == sorted(want.tolist())      # exactly that range


def test_ring_groups_match_a_replayed_ring():
    for window in (4, 8, 16, 1024):
        for n_past in (0, 1, 3, 4, 5, 15, 16, 17, 1030):
            for L0 in (0, 1, 3, 7, n_past, n_past + 1):
                _check(n_past, window, window, L0)


def test_full_cache_groups_match_positions():
    for n_slots in (4, 32, 8192):
        for n_past in (0, 1, 5, n_slots - 1, n_slots):
            for L0 in (0, 2, 6, n_past):
                _check(n_past, n_slots, 0, L0)


def test_a_ring_older_than_itself_has_no_clean_slots():
    """n_past - window > L0: the prompt has fallen out of the ring, so there is nothing
    left to call untouched -- and no slot may be dropped from the grown group."""
    n_past, window, L0 = 1500, 1024, 200
    clean, grown = w.slot_groups(n_past, window, window, L0, DEV)
    assert not bool(clean.any())
    assert int(grown.sum()) == window
    kp = held(n_past, window, window)
    assert int(kp[grown].min()) == n_past - window and int(kp[grown].max()) == n_past - 1


def test_grown_group_is_where_a_verify_wrote():
    """The worker's contract: `verify` only ever writes the positions >= L0, so a full
    cache keeps the rejected rows (positions >= n_past) out of both groups -- they are
    never read again, and comparing them would fail the job for nothing."""
    n_past, n_slots, window, L0 = 100, 512, 0, 40
    clean, grown = w.slot_groups(n_past, n_slots, window, L0, DEV)
    kp = held(n_past, n_slots, window)
    assert int(kp[clean].max()) == L0 - 1 and int(kp[grown].min()) == L0
    assert int(kp[grown].max()) == n_past - 1
    assert bool((kp[~(clean | grown)] == -1).any())               # >= n_past: empty/stale
