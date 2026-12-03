"""CPU tests for `tests/gpu/_qwen35_rollback_worker.py`: the control flow of a round, with
a fake model (no weights, no Triton, no device) and the **real** `Qwen35.rollback`.

The worker only runs inside a GPU job, so without this file its logic would first be
executed 50 seconds into a 40-minute window, on the machine that cannot be debugged. Two
things are worth spending a fake model on:

* the round's bookkeeping -- `Snap.save`/`restore` around three passes, the poisoned rows,
  `n_past`, and where the next round reads its tokens from. A round that quietly resumed
  from a state the previous one had left dirty would look *fine* on GPU (the numbers would
  just be someone else's), which is the worst way for this test to be wrong;
* that the gates can go red. Every gate is seeded with its bug (`_bad_row`: the block's
  state rows shifted, i.e. what a wrong buffer row looks like; `_leak`: attention reading
  past `n_past`, i.e. what a hidden KV row looks like once poisoned) and checked green
  again on the same case. A gate that cannot fail is not a gate.

The fake `verify` and `decode` are the *same* arithmetic applied to a chain of tokens, so
the contract `rollback` has to honour -- "the live state is what decoding the kept prefix
would leave" -- is checkable here rather than assumed: with the true rows the two paths come
out **bit-identical**, and any wrong row shows up. That is also what seeds the worker's
5e-3 state tolerance: consecutive states of this fake differ by ~0.5 in relative L2 while
identical computations differ by 0 (`test_a_wrong_state_row_is_red_and_the_right_one_is_not`).

`main` itself is only checked to exist as an entry point: building it means a GPU.
"""
import importlib.util
import os
import random

os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

from pynference.models.qwen35 import Qwen35  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location(
    "qwen35_rollback_worker",
    os.path.join(ROOT, "tests", "gpu", "_qwen35_rollback_worker.py"))
W = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W)

T_MAX, K1, C, HV, S, HD, MAX_CTX, V, NKV = 4, 3, 12, 2, 3, 4, 64, 24, 1
LAYERS = [True, False, True, False]           # attn/rec, like the model's every 4th


class _Cfg:
    head_dim = HD


class _Layer:
    def __init__(self, is_attn):
        self.is_attn = is_attn


class _TP:
    device, rank, world, is_main = "cpu", 0, 1, True

    @staticmethod
    def all_gather(x):
        return x


POLY = torch.stack([torch.linspace(0.0, 1.0, V) ** (j + 1) for j in range(4)])


def _x(token):
    """The row of raw conv inputs a token produces (what `_vraw` holds, and what
    `conv_rebuild` puts back into the history). Drawn from a per-token seed: deterministic
    for the same token, and as unrelated from the previous token's row as two real tokens'
    are -- which is what makes a wrong buffer row O(1) rather than a rounding error."""
    return torch.randn(C, generator=torch.Generator().manual_seed(token))


def _kv(token, pos, off):
    """A KV row: unrelated per (token, position), so a row read from the wrong slot cannot
    cancel out in a sum."""
    g = torch.Generator().manual_seed(int(1000003 * token + 31 * pos + off))
    return torch.randn(HD, generator=g)


def _conv(hist, x):
    """The 4-tap convolution of the history plus the new input (the fake's `conv_decode`)."""
    return hist[0] * 0.5 + hist[1] * 0.25 + hist[2] * 0.125 + x * 0.0625


def _rec(hist, state, x):
    """One DeltaNet step: the value slice of the convolution (the last channels, as in the
    real q|k|v row) writes the outer product, and 0.5 of forgetting keeps the state
    dominated by recent tokens the way a real delta state is. Two consecutive states are
    then ~1 apart in relative L2: the gap the worker's 5e-3 tolerance has to sit under."""
    out = _conv(hist, x)[C - HV * S:].view(HV, S).unsqueeze(2)
    return torch.cat([hist[1:], x.unsqueeze(0)], 0), state * 0.5 + out


def _sig(m, npast, states, hists):
    """The model's voice: everything a step can see. `npast` is what a rollback moves and
    what hides the rejected KV rows; `_leak` is the planted bug of reading the whole cache
    instead, the mistake a ring-free cache makes easy (3.8)."""
    n = m.max_ctx if getattr(m, "_leak", False) else npast
    st = sum(float(states[il].sum()) for il in m._rec)
    hi = sum(float(hists[il].sum()) for il in m._rec)
    k = sum(float(m.cache[il][0][:, :n].sum()) for il in m._attn)
    v = sum(float(m.cache[il][1][:, :n].sum()) for il in m._attn)
    return torch.tensor([st, hi, k, v]) @ POLY


def _model():
    m = object.__new__(Qwen35)
    m.cfg, m.tp, m.max_ctx, m.kv_dtype = _Cfg(), _TP(), MAX_CTX, torch.float32
    m.n_kv_l, m.spec_max = NKV, T_MAX
    m.layers = [_Layer(a) for a in LAYERS]
    m._rec = [il for il, a in enumerate(LAYERS) if not a]
    m._attn = [il for il, a in enumerate(LAYERS) if a]
    m.n_past, m._vmark, m._bad_row = 0, None, 0
    m.cache, m._vstates, m._vraw = [], [], []
    for a in LAYERS:
        if a:
            m.cache.append((torch.zeros(NKV, MAX_CTX, HD), torch.zeros(NKV, MAX_CTX, HD)))
            m._vstates.append(None)
            m._vraw.append(None)
        else:
            m.cache.append([torch.zeros(K1, C), torch.zeros(HV, S, S)])
            m._vstates.append(torch.zeros(T_MAX, HV, S, S))
            m._vraw.append(torch.zeros(T_MAX, C))
    m._vhist = torch.zeros(K1, C)

    def decode(token):
        pos = m.n_past
        for il, L in enumerate(m.layers):
            if L.is_attn:
                m.cache[il][0][:, pos] = _kv(token, pos, 0.0)
                m.cache[il][1][:, pos] = _kv(token, pos, 1.0)
            else:
                m.cache[il][0], m.cache[il][1] = _rec(m.cache[il][0].clone(),
                                                      m.cache[il][1], _x(token))
        m.n_past += 1
        return _sig(m, m.n_past, {il: m.cache[il][1] for il in m._rec},
                    {il: m.cache[il][0] for il in m._rec})

    def verify(tokens):
        #  the real `Qwen35.verify` refuses a second block while one is uncommitted, and the
        #  worker's `timings` loop runs `verify` + `restore` with no `rollback` in between:
        #  without this guard the fake would never show what job S35-2 hit (the fake's
        #  `rollback` is the real one, so the mark it clears is checked here too)
        if m._vmark is not None:
            raise ValueError("the previous verify is still waiting for its rollback")
        pos0, T = m.n_past, len(tokens)
        for il in m._rec:                       # the block's chain, live states untouched
            hist, state = m.cache[il][0].clone(), m.cache[il][1].clone()
            for i, t in enumerate(tokens):
                hist, state = _rec(hist, state, _x(t))
                j = max(0, i + getattr(m, "_bad_row", 0))      # the planted wrong row
                m._vstates[il][i].copy_(state if j >= i else m._vstates[il][min(j, i - 1)])
                m._vraw[il][i].copy_(_x(t))
        for il in m._attn:                      # the block's rows go in the cache, as usual
            for i, t in enumerate(tokens):
                m.cache[il][0][:, pos0 + i] = _kv(t, pos0 + i, 0.0)
                m.cache[il][1][:, pos0 + i] = _kv(t, pos0 + i, 1.0)
        rows = []
        for i in range(T):                      # logits after tokens[0..i] of the block
            npast = pos0 + i + 1
            states = {il: m._vstates[il][i] for il in m._rec}
            hists = {}
            for il in m._rec:
                raw = torch.cat([m.cache[il][0], m._vraw[il][:i + 1]], 0)[-K1:]
                hists[il] = raw
            rows.append(_sig(m, npast, states, hists))
        m.n_past = pos0 + T
        m._vmark = (pos0, T)
        return torch.stack(rows)

    m.decode, m.verify = decode, verify
    m.rollback = lambda n: Qwen35.rollback(m, n)   # the real one, C11 semantics included
    return m


@pytest.fixture
def fake():
    return _model()


def _say(keep):
    return lambda *a, **k: keep.append(" ".join(str(x) for x in a))


# ---------------------------------------------------------------- the pure arithmetic
def test_hidden_rows_are_what_n_past_hides():
    assert W.hidden_rows(10, 3, 8) == [14, 15, 16, 17]   # pos0+k+1 .. pos0+T-1
    assert W.hidden_rows(10, 8, 8) == []                # the block accepted whole
    assert W.hidden_rows(10, 1, 2) == []
    assert W.hidden_rows(0, 1, 8) == list(range(2, 8))


def test_sample_layers_covers_the_ends():
    recs = [il for il in range(64) if il % 4 != 3]      # the model's 48 recurrent of 64
    assert len(recs) == 48
    s = W.sample_layers(recs, 6)
    assert len(s) == 7 and s[0] == recs[0] and s[-1] == recs[-1] and s == sorted(set(s))
    assert all(il in recs for il in s)
    assert W.sample_layers([3], 6) == [3]


def test_prompt_ids_repeats_to_length():
    ids = W.prompt_ids(type("T", (), {"encode": lambda self, s: [1, 2, 3]})(), 8)
    assert ids == ([1, 2, 3] * 3)[:8]


# ---------------------------------------------------------------- a clean round
def test_a_round_leaves_the_reference_state_and_moves_on(fake):
    for _ in range(9):
        fake.decode(1000 + _)
    snap = W.Snap(fake)
    stream = [2000 + i for i in range(32)]
    keep, pos_before = [], fake.n_past
    off = 0
    for T, k in ((2, 1), (4, 3), (4, 4), (3, 1)):        # k == T is the accepted block
        if T > fake.spec_max:
            T = fake.spec_max
        w, bad = W.one_round(fake, snap, stream, off, T, k, fake._rec, _say(keep))
        assert bad == 0, keep[-1]
        assert w[0] == 0.0 and w[1] == 0.0 and w[3] == 0.0      # identical paths, no leak
        assert w[5] == 0.0 and w[7] == 0.0                      # states and histories exact
        assert fake.n_past == pos_before + k + 1                # the chain consumed k + 1
        pos_before, off = fake.n_past, off + k + 1
    assert all("FAIL" not in line for line in keep)


def test_the_poisoned_rows_are_the_clean_ones(fake):
    # with k < T there is something hidden, and reading it would be a different model
    for _ in range(9):
        fake.decode(1000 + _)
    snap = W.Snap(fake)
    keep = []
    w, bad = W.one_round(fake, snap, [3000 + i for i in range(32)], 0, 4, 1,
                         fake._rec, _say(keep))
    assert bad == 0 and "hidden=2" in keep[-1]


def test_snapshot_restores_everything_a_round_touches(fake):
    for _ in range(9):
        fake.decode(1000 + _)
    snap = W.Snap(fake)
    snap.save(fake, fake.n_past, 4)
    r = fake._rec[0]
    before = [fake.cache[r][0].clone(), fake.cache[r][1].clone(), fake.n_past]
    for t in range(11):
        fake.decode(5000 + t)
    snap.restore(fake)
    assert fake.n_past == before[2]
    assert torch.equal(fake.cache[r][0], before[0]) and torch.equal(fake.cache[r][1], before[1])
    kc, vc = fake.cache[0]
    assert torch.equal(kc[:, snap.pos0:snap.pos0 + snap.T], snap.rows[0][0, :, :snap.T])


def test_a_restored_block_leaves_nothing_waiting(fake):
    """Job S35-2: the battery was green and the worker died in `timings`, which loops
    `verify` + `snap.restore` (neither `verify` nor `rollback` can be looped bare). A
    restore rewinds the states, the KV rows and `n_past`, so the block it undoes must not
    stay marked as waiting for a `rollback` -- the guard of `verify` would refuse the next
    iteration. A round never shows this: there every restore follows a `rollback`."""
    for _ in range(9):
        fake.decode(1000 + _)
    snap = W.Snap(fake)
    pos0 = fake.n_past
    r = fake._rec[0]
    snap.save(fake, pos0, 4)
    before = [fake.cache[r][0].clone(), fake.cache[r][1].clone()]
    for n in range(3):                                    # the `timings` loop, T = 4
        fake.verify([7000 + i for i in range(4)])
        assert fake.n_past == pos0 + 4 and fake._vmark == (pos0, 4)
        with pytest.raises(ValueError, match="still waiting"):  # the guard the fix answers
            fake.verify([7004 + i for i in range(4)])
        snap.restore(fake)
        assert fake.n_past == pos0 and fake._vmark is None      # a repeat is allowed
    assert torch.equal(fake.cache[r][0], before[0])             # and it measured the same
    assert torch.equal(fake.cache[r][1], before[1])             # state every time
    assert W.one_round(fake, snap, [8000 + i for i in range(32)], 0, 4, 2,
                       fake._rec, _say([]))[1] == 0            # the round still fits


# ---------------------------------------------------------------- the gates must be able to fail
def test_a_wrong_state_row_is_red_and_the_right_one_is_not(fake):
    fake._bad_row = -1                                  # each row holds the previous token
    keep = []
    w, bad = W.one_round(fake, W.Snap(fake), [4000 + i for i in range(32)], 0, 4, 2,
                         fake._rec, _say(keep))
    assert bad > 0 and "FAIL" in keep[-1]
    assert w[11] == 1.0 and w[5] > W.STATE_REL_LIM      # STATE saw the wrong row, O(1) apart
    assert w[1] > 0.0                                   # and so did the first step
    fake._bad_row = 0
    w, bad = W.one_round(fake, W.Snap(fake), [4000 + i for i in range(32)], 4, 4, 2,
                         fake._rec, _say([]))
    assert bad == 0 and w[11] == 0.0


def test_reading_past_n_past_is_red_on_the_poison_gate(fake):
    fake._leak = True
    keep = []
    w, bad = W.one_round(fake, W.Snap(fake), [5000 + i for i in range(32)], 0, 4, 1,
                         fake._rec, _say(keep))
    assert bad > 0 and w[10] == 1.0 and w[3] > W.POISON_LIM     # POISON caught the leak
    assert "hidden=2" in keep[-1]
    del fake._leak
    w, bad = W.one_round(fake, W.Snap(fake), [5000 + i for i in range(32)], 4, 4, 1,
                         fake._rec, _say([]))
    assert bad == 0 and w[10] == 0.0


def test_battery_walks_the_text_and_stops_on_a_full_context(fake, monkeypatch):
    monkeypatch.setattr(W, "ROUNDS", 3)
    monkeypatch.setattr(W, "T_CYCLE", (2, 3, 4))
    for _ in range(9):
        fake.decode(1000 + _)
    stream = [6000 + i for i in range(64)]
    keep = []
    assert W.battery(fake, W.Snap(fake), stream, 9, 9, fake._rec, _say(keep)) is True
    res = [line for line in keep if line.startswith("RES")]
    assert len(res) == 1 and "rounds=3" in res[0] and res[0].endswith("OK")
    # the same rng the battery drives, so the widths are the ones it actually drew
    rng = random.Random(W.SEED + 9)
    ks = [rng.randint(1, T) for T in (2, 3, 4)]
    assert fake.n_past == 9 + sum(k + 1 for k in ks)      # each round consumed k + 1
    fake.max_ctx = fake.n_past + 1                        # now there is no room for a block
    keep = []
    assert W.battery(fake, W.Snap(fake), stream, 9, 0, fake._rec, _say(keep)) is False
    assert "context full" in keep[-1]


# ---------------------------------------------------------------- the 32 free steps
def test_the_token_gate_forgives_only_a_near_tie():
    # clause 2 is about the sequences: they may not part, and a step where they do is
    # excused only if the clean path was sitting on a tie
    assert W.first_diff([1, 2, 3], [1, 2, 4]) == 2
    assert W.first_diff([1, 2, 3], [1, 2, 3, 4]) == 3        # one runs past the other
    assert W.token_gate([(True, 5.0), (True, 0.9)])[0] is True       # never parts
    assert W.token_gate([(True, 5.0), (False, 0.01)])[0] is True     # parts at a near tie
    ok, out = W.token_gate([(True, 5.0), (False, 0.9)])              # parts on a wide gap
    assert not ok and out == [1]


def test_a_free_run_walks_the_text_and_leaves_nothing_behind(fake):
    """`TEXT` on the fake is a free run over the reference chain: the fake's `verify` and
    `decode` are the same arithmetic, so 8 self-fed greedy steps must be **identical**
    (same tokens, `drift` exactly 0), and both arms must rewind the model to the state the
    rounds left. A harness that compared a path to itself, or that let an arm leak into the
    next one, is what this catches."""
    for _ in range(9):
        fake.decode(1000 + _)
    snap, stream, keep = W.Snap(fake), [9000 + i for i in range(128)], []
    for T, k in ((4, 1), (4, 4)):                                  # the card's two edges
        assert W.free_run(fake, snap, stream, 9, T, k, _say(keep), n=8) is True
        line = keep[-1]
        assert line.startswith(f"TEXT len=9 ctx=9 T={T} k={k} ") and line.endswith("OK")
        assert f"hidden={len(W.hidden_rows(9, k, T))}" in line and "steps=8/8" in line
        assert "diverges=-" in line and "drift=0.00e+00" in line
        assert fake.n_past == 9                                    # back where the rounds were
    assert fake.cache[0][0][:, 9:12].abs().sum() == 0.0            # arm A's rows are not there


def test_a_wrong_row_or_a_leak_turns_a_free_run_red(fake):
    """Both seeded bugs of the round have to stay red when the two paths are left to walk
    for 8 steps instead of 1 -- a bug the 32 steps could average away is not a gate."""
    for _ in range(9):
        fake.decode(1000 + _)
    snap, stream, keep = W.Snap(fake), [9100 + i for i in range(128)], []
    fake._bad_row = -1                                             # the block's state rows shift
    assert W.free_run(fake, snap, stream, 9, 4, 2, _say(keep), n=8) is False
    assert "FAIL" in keep[-1] and "diverges=" in keep[-1]
    fake._bad_row = 0
    assert W.free_run(fake, snap, stream, 9, 4, 2, _say(keep), n=8) is True
    assert keep[-1].endswith("OK")
    fake._leak = True                                              # attention reads past n_past
    assert W.free_run(fake, snap, stream, 9, 4, 1, _say(keep), n=8) is False
    assert "FAIL" in keep[-1]
    del fake._leak
    assert W.free_run(fake, snap, stream, 9, 4, 1, _say(keep), n=8) is True


def test_a_free_run_stops_when_the_context_is_full(fake):
    for _ in range(fake.max_ctx - 8):
        fake.decode(1000 + _)
    keep = []
    assert W.free_run(fake, W.Snap(fake), [9200 + i for i in range(128)], 9, 4, 1,
                      _say(keep), n=8) is False
    assert "context full" in keep[-1] and fake.n_past == fake.max_ctx - 8


def test_the_worker_has_an_entry_point():
    # `main` needs a GPU, so what is checkable here is that it can be launched at all
    src = open(os.path.join(ROOT, "tests", "gpu", "_qwen35_rollback_worker.py"),
               encoding="utf-8").read()
    assert 'if __name__ == "__main__":\n    main()' in src
    assert "faulthandler.dump_traceback_later" in src        # the watchdog is armed per phase
