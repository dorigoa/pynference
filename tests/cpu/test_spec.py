"""CPU tests for the speculative engine: `pynference.spec` (C13), the
`verify`/`rollback` half of C11 on the fake model, and the loop of C14.

The heart of it is `run_both`: the same command through the token-at-a-time
loop and through the speculative one must give the same tokens, the same
`last_stop` / `last_truncated`, the same context, and the same number of
`sampler` calls, which is what makes the text identical under a temperature
(the random stream must advance the same way, not just land on the same ids).

The file doubles as the worker of `test_two_gloo_ranks_agree`: run as a script
by torchrun it replays one command on two gloo ranks (the same trick as
`tests/cpu/_gloo_worker.py`, which is not a file this section may edit)."""
import ast
import importlib.util
import os
import pathlib
import random
import subprocess
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "tests" / "cpu"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fake_model import GREEDY, FakeModel, FakeTok  # noqa: E402

from pynference.engine import Session  # noqa: E402
from pynference.sampling import Sampler  # noqa: E402
from pynference.spec import MIN_FOLLOW, KEEP, NGramDrafter, SpecController  # noqa: E402

_ss_spec = importlib.util.spec_from_file_location("spec_sim_mod", ROOT / "bench" / "spec_sim.py")
ss = importlib.util.module_from_spec(_ss_spec)
_ss_spec.loader.exec_module(ss)

TEMPERATURES = [  # greedy plus three seeds on the same stream
    {"temp": 0.0, "top_k": 40, "top_p": 0.95, "min_p": 0.0, "seed": 1234},
    {"temp": 0.8, "top_k": 40, "top_p": 0.95, "min_p": 0.0, "seed": 11},
    {"temp": 0.8, "top_k": 40, "top_p": 0.95, "min_p": 0.0, "seed": 22},
    {"temp": 1.5, "top_k": 6, "top_p": 0.8, "min_p": 0.0, "seed": 33},
]


class Counting:
    """A Sampler that says how many tokens it drew: the two loops must draw the
    same stream from the same seed, not merely agree on the result."""

    def __init__(self, **kw):
        self.sampler, self.n = Sampler(**kw), 0

    def __call__(self, logits):
        self.n += 1
        return self.sampler(logits)


class AlwaysRight:
    """Proposes what the fake model will actually emit: greedy is sum % 12 + 1."""

    def begin(self, tokens):
        pass

    def accept(self, tokens):
        pass

    def draft(self, tokens, k):
        ctx, out = list(tokens), []
        for _ in range(k):
            out.append((sum(ctx) % 12) + 1)
            ctx.append(out[-1])
        return out


class AlwaysWrong:
    """The fake model only ever emits 1..12, so 13 is always rejected."""

    def begin(self, tokens):
        pass

    def accept(self, tokens):
        pass

    def draft(self, tokens, k):
        return [13] * k


class RandomDrafter:
    """Legal ids, no rhyme: the loop must stay correct with any proposals."""

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def begin(self, tokens):
        pass

    def accept(self, tokens):
        pass

    def draft(self, tokens, k):
        return [self.rng.randrange(FakeModel.n_vocab) for _ in range(k)]


def run_both(ids, max_tokens, sampling, stop_ids=(), stop_strings=(), drafter=None, k=7):
    """(reference model, reference session, speculative model, speculative session).

    The controller is pinned to one `k` (`adaptive=False`): what this harness compares is the
    engine's arithmetic against the plain loop's, block after block, and several tests below
    read the block sizes back to prove it. The adaptive controller chooses its own k and stops
    proposing when the text is hopeless, so its sizes are the subject of
    `test_spec_controller.py`, which runs the same loop with the adaptation on."""
    ref_model = FakeModel()
    ref = Session(ref_model, FakeTok())
    ref_draws = Counting(**sampling)
    out_ref = ref.generate(ids, max_tokens, ref_draws, stop_ids, stop_strings)

    model = FakeModel()
    spec = Session(model, FakeTok(), drafter() if drafter else None,
                   SpecController(k, adaptive=False))
    draws = Counting(**sampling)
    out = spec.generate(ids, max_tokens, draws, stop_ids, stop_strings)

    assert out == out_ref, "different text"
    assert spec.tokens == ref.tokens, "different context"
    assert spec.tokens == model.ctx, "the session lost track of the context"
    assert spec.last_stop == ref.last_stop
    assert spec.last_truncated == ref.last_truncated
    assert draws.n == ref_draws.n, "different number of draws"
    assert all(t >= 2 for t in model.verify_sizes), "verify called with a single token"
    return ref_model, ref, model, spec


# ------------------------------------------------------------------ NGramDrafter
def _sequences(count=25, seed=7):
    """Contexts with copied blocks: what an n-gram drafter lives on."""
    rng = random.Random(seed)
    for _ in range(count):
        seq = []
        while len(seq) < rng.randint(12, 60):
            if rng.random() < 0.35 and len(seq) > 10:
                ln = rng.randint(2, min(12, len(seq) - 3))
                seq.extend(seq[rng.randint(0, len(seq) - ln - 3):][:ln] + [rng.randrange(16)])
            else:
                seq.append(rng.randrange(16))
        yield seq


def test_ngram_agrees_with_the_bench_reference():
    for max_n, min_n in ((4, 2), (8, 2), (2, 2), (6, 3)):
        for seq in _sequences():
            d = NGramDrafter(max_n=max_n, min_n=min_n)
            d.begin(seq)
            for k in (1, 2, 3, 7):
                got = d.draft(seq, k)
                assert len(got) <= k
                if min_n == 2:                      # bench/spec_sim.py matches at 2 as well
                    assert got == ss.ngram_propose(seq, max_n, k), (max_n, k, seq)


def test_ngram_follows_the_context_token_by_token():
    for seq in _sequences(10, seed=23):
        d = NGramDrafter()
        d.begin(seq[:8])
        for i in range(8, len(seq)):
            assert d.draft(seq[:i], 3) == ss.ngram_propose(seq[:i], 4, 3), seq[:i]
            d.accept(seq[:i + 1])
        assert d.seq == seq


def test_ngram_skips_a_match_too_close_to_the_end():
    # [1,2] occurs at 0 and 3; of the two only the one at 0 has MIN_FOLLOW tokens
    # after it, and the most recent occurrence must not hide the older one
    hist = [1, 2, 3, 1, 2]
    d = NGramDrafter(max_n=2, min_n=2)
    d.begin(hist)
    assert d.draft(hist, 2) == [3, 1]
    assert d.draft(hist, 2) == ss.ngram_propose(hist, 2, 2)


def test_ngram_prefers_the_longest_suffix():
    hist = [1, 2, 3, 4, 50, 1, 2, 3, 4, 60, 3, 4, 1, 2, 3, 4]
    d = NGramDrafter(max_n=4, min_n=2)
    d.begin(hist)
    assert d.draft(hist, 2) == [60, 3]                # the 4-gram at 5, not the pair at 10
    assert d.draft(hist, 1) == [60]
    pairs = NGramDrafter(max_n=2, min_n=2)            # with pairs only, the match changes
    pairs.begin(hist)
    assert pairs.draft(hist, 2) == [1, 2]
    assert d.draft(hist, 2) == ss.ngram_propose(hist, 4, 2)
    assert pairs.draft(hist, 2) == ss.ngram_propose(hist, 2, 2)


def test_ngram_rebuilds_when_the_context_does_not_extend():
    d = NGramDrafter()
    d.begin([1, 2, 3, 4, 5, 1, 2])
    assert d.draft([1, 2, 3, 4, 5, 1, 2], 2) == [3, 4]
    d.accept([9, 9])                                # a different conversation
    assert d.seq == [9, 9] and d.draft([9, 9], 2) == []
    d.accept([9, 9, 7, 7, 9, 9])
    assert d.draft([9, 9, 7, 7, 9, 9], 2) == [7, 7]
    assert d.seq == [9, 9, 7, 7, 9, 9]


def test_ngram_indexes_incrementally():
    hist = list(range(10)) * 2
    d = NGramDrafter(max_n=4, min_n=2)
    d.begin(hist)
    assert d.scanned == {2: 19, 3: 18, 4: 17}       # every window of the 20 tokens
    assert d.draft(hist, 2) == [0, 1]
    keys = set(d.index)

    d.accept(hist + [0, 1])                         # two tokens confirmed: index on from 20
    longer = hist + [0, 1]
    new = set()
    for n in (2, 3, 4):
        for p in range(len(hist) - n + 1, len(longer) - n + 1):
            new.add(tuple(longer[p:p + n]))         # the windows that end on the new tokens
    assert set(d.index) - keys == new - keys        # nothing re-indexed, nothing missed
    assert d.scanned == {2: 21, 3: 20, 4: 19}
    assert d.draft(longer, 2) == [2, 3]             # the match moved one round ahead


def test_ngram_keeps_only_recent_positions():
    hist = [4, 5, 6] * (KEEP + 4)
    d = NGramDrafter(max_n=3, min_n=3)
    d.begin(hist)
    assert len(d.index[tuple(hist[:3])]) <= KEEP
    assert d.draft(hist, 2) == ss.ngram_propose(hist, 3, 2)


def test_ngram_argument_checks_and_short_asks():
    with pytest.raises(ValueError, match="min_n"):
        NGramDrafter(max_n=2, min_n=3)
    d = NGramDrafter()
    assert d.draft([1, 2, 3, 4], 0) == []
    assert d.draft([1, 2], 4) == []                 # nothing long enough to match
    assert d.draft([], 4) == []
    assert MIN_FOLLOW == 2                          # two tokens must prove a match


def test_ngram_proposals_come_from_the_context():
    for seq in _sequences(10, seed=99):
        d = NGramDrafter()
        d.begin(seq)
        for k in (1, 5):
            for t in d.draft(seq, k):
                assert t in seq


def test_the_drafter_module_imports_nothing_but_torch_and_the_heads_it_offers():
    """3.4: no clock, no random, no device calls: the two ranks must decide the same
    draft, so the module stays pure code. `torch` is allowed (S33) because `MTPDrafter`
    needs tensors both to read the target's hidden state and to hand its proposals to
    `tp.broadcast` — the talking is the collective's job, and nothing here picks a token
    off a wall clock or a half-remembered device read.

    The two other names are the model modules `--spec mtp` builds its head from (S33 step
    4, S36 step 3), imported inside the function that does it: a file read and a weight
    load, no decision, and taken identically on every rank because `make_spec` is called
    with the same arguments there too."""
    tree = ast.parse((ROOT / "pynference" / "spec.py").read_text())
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names.append(node.module)
    assert sorted(names) == ["__future__", "models.gemma4_mtp", "models.qwen35_mtp",
                             "torch"], names
    assert "time" not in names and "random" not in names and "os" not in names
    src = (ROOT / "pynference" / "spec.py").read_text()
    assert "xpu" not in src and "cuda" not in src, "no device in the drafter module"


# --------------------------------------------------------------- SpecController
def test_controller_k_and_counters():
    """The old contract: asked for a fixed k, the controller is the counter C15 printed."""
    c = SpecController(3, adaptive=False)
    assert c.k() == 3
    c.update(3, 2)
    c.update(3, 0)
    assert c.stats() == {"blocks": 2, "drafted": 6, "accepted": 2, "accept_rate": 2 / 6}
    assert SpecController(1).stats()["accept_rate"] == 0.0          # no division by zero


def test_a_pinned_controller_never_stops_proposing():
    """`adaptive=False` is what the report's fixed-k arms run on, so it must not read the
    evidence at all: zero acceptances for as long as you like leaves k where it was."""
    c = SpecController(5, adaptive=False)
    for _ in range(100):
        assert c.k() == 5
        c.update(5, 0)
    assert c.stats()["blocks"] == 100 and c.gain == 1.0


def test_two_controllers_fed_the_same_cycles_choose_the_same_ks():
    """3.4 rule 2, the trap of this section: the two ranks call `k()` on their own and must
    agree, so everything the choice reads is a counter fed by `update`. Two controllers driven
    by the same cycles answer the same answer every time, window and sleep included, which is
    the cheapest way to prove no clock and no device read crept in."""
    a, b = SpecController(4), SpecController(4)
    for drafted, accepted in ((4, 1), (4, 4), (2, 0), (1, 1), (4, 0), (3, 2)):
        assert a.k() == b.k()
        a.update(drafted, accepted)
        b.update(drafted, accepted)
    assert a.stats() == b.stats() and a.tune()["rates"] == b.tune()["rates"]


def test_controller_rejects_k_below_one():
    with pytest.raises(ValueError, match="k_max"):
        SpecController(0)
    with pytest.raises(ValueError, match="k_max"):
        SpecController(-1)


# ------------------------------------------------------------------ fake C11 API
def test_verify_needs_2_to_spec_max_tokens():
    m = FakeModel()
    assert m.spec_max == 8
    m.forward([1, 2, 3])
    assert m.verify([7, 2]).shape == (2, FakeModel.n_vocab)
    assert m.verify([7] + [2] * 7).shape == (8, FakeModel.n_vocab)
    with pytest.raises(ValueError, match="2..8"):
        m.verify([7])
    with pytest.raises(ValueError, match="2..8"):
        m.verify([7] * 9)


def test_verify_rows_are_the_model_own_next_tokens():
    m = FakeModel()
    m.forward([1, 2, 3])
    rows = m.verify([7, 2, 4])
    assert [int(r.argmax()) for r in rows] == [2, 4, 8]              # as three decodes would
    assert m.ctx == [1, 2, 3, 7, 2, 4] and m.n_past == 6


def test_rollback_is_only_allowed_right_after_verify():
    m = FakeModel()
    with pytest.raises(ValueError, match="right after verify"):
        m.rollback(0)
    m.forward([1, 2, 3])
    m.verify([7, 2])
    m.forward([4])                                   # anything else closes the window
    with pytest.raises(ValueError, match="right after verify"):
        m.rollback(4)
    m.verify([7, 2])                                 # n_prima 6, n_past 8
    m.rollback(7)
    with pytest.raises(ValueError, match="right after verify"):
        m.rollback(7)                                # and only once


def test_rollback_range():
    m = FakeModel()
    m.forward([1, 2, 3])                             # n_prima = 3
    m.verify([7, 2, 4])                              # n_past = 6
    with pytest.raises(ValueError, match=r"outside \[4, 6\]"):
        m.rollback(3)                                # would drop a confirmed token
    m2 = FakeModel()
    m2.forward([1, 2, 3])
    m2.verify([7, 2, 4])
    m2.rollback(6)                                   # n == n_past: no-op
    assert m2.ctx == [1, 2, 3, 7, 2, 4] and m2.n_past == 6
    assert m2.rollbacks == [6]


def test_last_hidden_covers_the_last_verify():
    m = FakeModel()
    assert m.last_hidden.shape == (1, FakeModel.hidden_size)         # before any step
    m.forward([1, 2, 3])
    assert m.last_hidden.shape == (1, FakeModel.hidden_size)         # only the last token
    m.verify([7, 2, 4])
    assert m.last_hidden.shape == (3, FakeModel.hidden_size)         # every token of the verify
    assert m.last_hidden.dtype == torch.float32


def test_hidden_hook_skips_verify():
    seen = []
    m = FakeModel()
    m.hidden_hook = lambda toks, hid, pos0: seen.append((toks, tuple(hid.shape), pos0))
    m.forward([1, 2])
    m.decode(3)
    m.verify([7, 2])
    assert seen == [([1, 2], (2, 4), 0), ([3], (1, 4), 2)]
    assert m.hook_calls == [(2, 0), (1, 2)]


# ---------------------------------------------------------------- the C14 loop
@pytest.mark.parametrize("sampling", TEMPERATURES, ids=["greedy", "temp1", "temp2", "temp3"])
@pytest.mark.parametrize("max_tokens", [0, 1, 2, 7, 64])
@pytest.mark.parametrize("stop_ids", [frozenset({0}), frozenset({8}), frozenset()])
@pytest.mark.parametrize("drafter", [AlwaysRight, AlwaysWrong, RandomDrafter],
                         ids=["right", "wrong", "random"])
def test_loop_matches_the_plain_loop(sampling, max_tokens, stop_ids, drafter):
    run_both([1, 2, 3], max_tokens, sampling, stop_ids, (), drafter, k=4)


@pytest.mark.parametrize("sampling", TEMPERATURES, ids=["greedy", "temp1", "temp2", "temp3"])
@pytest.mark.parametrize("max_tokens", [0, 1, 2, 7, 64])
@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6, 7])
def test_ngram_loop_matches_the_plain_loop(sampling, max_tokens, k):
    # a prompt with repeated blocks, so the n-gram drafter has something to say
    run_both([5, 3, 5, 3, 8, 5, 3, 5, 3, 8], max_tokens, sampling, {0}, (), NGramDrafter, k=k)


def test_max_tokens_zero_extracts_nothing_and_verifies_nothing():
    _, ref, model, spec = run_both([1, 2, 3], 0, GREEDY, {0}, (), AlwaysRight, k=4)
    assert ref.tokens == spec.tokens == [1, 2, 3]
    assert spec.last_truncated and spec.last_stop is None
    assert model.verify_sizes == [] and model.forward_sizes == [3]    # prefill only


@pytest.mark.parametrize("max_tokens", [0, 1])
def test_no_verify_below_two_tokens(max_tokens):
    _, _, model, _ = run_both([1, 2, 3], max_tokens, GREEDY, {0}, (), AlwaysRight, k=4)
    assert model.verify_sizes == []


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6, 7])
def test_proposal_length_is_what_the_controller_asks(k):
    """Every block asks for k proposals, except the last one, which the tokens
    still missing cut shorter."""
    _, _, model, spec = run_both([1, 2, 3], 20, GREEDY, {0}, (), AlwaysRight, k=k)
    sizes = model.verify_sizes                      # one proposal too many, the pending token
    assert sizes and all(2 <= s <= k + 1 for s in sizes)
    assert set(sizes[:-1]) == {k + 1}
    assert max(sizes) == k + 1
    stats = spec.controller.stats()
    assert stats["blocks"] == len(sizes) and stats["drafted"] == sum(s - 1 for s in sizes)
    assert stats["accepted"] == 20 - len(sizes)     # one pending token per block, the rest match
    assert spec.last_truncated and len(spec.tokens) == 3 + 20


def test_a_right_drafter_needs_no_plain_step_and_a_wrong_one_gains_nothing():
    # k = 3, 20 tokens: four accepted proposals a block, five blocks, no forward at all
    _, _, right, _ = run_both([1, 2, 3], 20, GREEDY, {0}, (), AlwaysRight, k=3)
    assert right.forward_sizes == [3]                 # prefill only: every step was a verify
    assert right.verify_sizes == [4] * 5
    assert right.rollbacks == [7, 11, 15, 19, 23]     # straight to the last confirmed token
    assert right.n_past == 23

    # nothing accepted: one token per block, and the last two blocks shrink with the room
    _, _, wrong, spec = run_both([1, 2, 3], 20, GREEDY, {0}, (), AlwaysWrong, k=3)
    assert wrong.verify_sizes == [4] * 17 + [3, 2]
    assert wrong.rollbacks == list(range(4, 23))      # each rolled back to the pending token
    assert wrong.forward_sizes == [3, 1]              # prefill, then the max_tokens token
    assert wrong.n_past == 23
    stats = spec.controller.stats()
    assert stats["accepted"] == 0 and stats["drafted"] == 3 * 17 + 2 + 1
    assert stats["accept_rate"] == 0.0


def test_stop_id_ends_a_block():
    _, ref, model, spec = run_both([1, 2, 3], 9, GREEDY, {8}, (), AlwaysRight, k=4)
    assert spec.last_stop == 8 == ref.last_stop and not spec.last_truncated
    assert spec.tokens == [1, 2, 3, 7, 2, 4] == model.ctx            # 8 never entered
    assert model.verify_sizes == [5] and model.forward_sizes == [3]


def test_stop_string_cuts_inside_an_accepted_block():
    _, ref, model, spec = run_both([1, 2, 3], 9, GREEDY, {0}, ("4 8",), AlwaysRight, k=4)
    assert spec.last_stop is None and not spec.last_truncated
    assert spec.tokens == ref.tokens == [1, 2, 3, 7, 2, 4] == model.ctx
    assert spec.tokens[-1] == 4                       # 8 was fed, then rolled back


def test_on_token_sees_the_same_stream():
    ids, seen_ref, seen_spec = [1, 2, 3], [], []
    ref = Session(FakeModel(), FakeTok())
    out_ref = ref.generate(ids, 12, dict(GREEDY), {0}, (), lambda i, t: seen_ref.append((i, t)))
    s = Session(FakeModel(), FakeTok(), AlwaysRight(), SpecController(4))
    out = s.generate(ids, 12, dict(GREEDY), {0}, (), lambda i, t: seen_spec.append((i, t)))
    assert out == out_ref and seen_spec == seen_ref
    assert seen_spec == [(i, str(i)) for i in out]


def test_context_nearly_full_keeps_the_model_inside():
    ref_model = FakeModel()
    ref_model.max_ctx = 12
    ref = Session(ref_model, FakeTok())
    out_ref = ref.generate([1, 2, 3], 9, Counting(**GREEDY), {0})
    model = FakeModel()
    model.max_ctx = 12
    s = Session(model, FakeTok(), AlwaysRight(), SpecController(7, adaptive=False))
    out = s.generate([1, 2, 3], 9, Counting(**GREEDY), {0})
    assert out == out_ref and s.tokens == ref.tokens == model.ctx
    assert model.n_past == 12 == model.max_ctx                      # no 13th token fed
    assert set(model.verify_sizes) <= {8}                           # no block longer than the room


def test_one_slot_left_never_verifies():
    """The room the context still has caps k, so with a full context the loop
    falls back to the token-at-a-time one instead of asking for a block."""
    ref_model = FakeModel()
    ref_model.max_ctx = 8
    ref = Session(ref_model, FakeTok())
    out_ref = ref.generate([1, 2, 3, 4, 5, 6, 7], 9, Counting(**GREEDY), {0})
    model = FakeModel()
    model.max_ctx = 8
    s = Session(model, FakeTok(), AlwaysRight(), SpecController(7))
    out = s.generate([1, 2, 3, 4, 5, 6, 7], 9, Counting(**GREEDY), {0})
    assert out == out_ref and s.tokens == ref.tokens == model.ctx
    assert model.verify_sizes == [] and model.forward_sizes == [7] + [1] * 9


def test_second_generate_reuses_the_prefix():
    ids = [1, 2, 3, 1, 2, 3]
    d = NGramDrafter()
    model = FakeModel()
    s = Session(model, FakeTok(), d, SpecController(4, adaptive=False))
    out = s.generate(ids, 4, dict(GREEDY), {0})
    assert out == [1, 2, 4, 8]                        # the plain loop's stream
    assert model.verify_sizes == [4]                  # the drafter had something to say
    assert model.forward_sizes == [6, 1, 1]
    assert s.last_truncated and s.tokens == model.ctx == ids + out

    keys = len(d.index)
    assert d.seq == s.tokens                          # the confirmed prefix, nothing more
    more = s.tokens + [9, 5]
    out2 = s.generate(more, 4, dict(GREEDY), {0})
    assert s.tokens == model.ctx == more + out2
    assert d.seq == s.tokens and len(d.index) > keys  # indexed on, never rebuilt
    assert d.scanned[2] == len(d.seq) - 1

    ref = Session(FakeModel(), FakeTok())             # the same two turns, one token at a time
    assert ref.generate(ids, 4, dict(GREEDY), {0}) == out
    assert ref.generate(more, 4, dict(GREEDY), {0}) == out2


def test_reset_clears_the_loop_state():
    model = FakeModel()
    s = Session(model, FakeTok(), AlwaysRight(), SpecController(3, adaptive=False))
    s.generate([1, 2, 3], 4, dict(GREEDY), {0})
    assert model.verify_sizes == [4]
    s.reset()
    assert s.tokens == [] and s.last_stop is None and not s.last_truncated
    assert model.ctx == [] and model.n_past == 0
    assert s.controller.stats()["blocks"] == 1        # counters are cumulative on purpose


def test_a_model_without_verify_keeps_the_plain_loop():
    m = FakeModel()
    m.spec_max = 0                                    # C11: not supported
    s = Session(m, FakeTok(), AlwaysRight(), SpecController(4))
    assert s.generate([1, 2, 3], 5, dict(GREEDY), {0}) == [7, 2, 4, 8, 4]
    assert m.verify_sizes == [] and m.forward_sizes == [3, 1, 1, 1, 1, 1]
    assert Session(FakeModel(), FakeTok()).controller is None       # no drafter at all


def test_default_controller_is_the_adaptive_one_capped_at_the_longest_block():
    """The controller a session builds for itself (a drafter, no controller argument) is the
    adaptive one since S34, capped at `spec_max - 1` because that is the widest block `verify`
    can take. The cap is a ceiling, not the k: a cold controller asks for the cheapest block,
    and after a turn of drafts the model agreed with it asks for a deeper one -- still short of
    the cap, because where the gain stops paying is `test_spec_controller.py`'s subject."""
    s = Session(FakeModel(), FakeTok(), AlwaysRight())
    assert s.controller.adaptive and s.controller.k_max == FakeModel.spec_max - 1
    assert s.controller.k() == 1                            # no evidence yet: the cheapest block
    s.generate([1, 2, 3], 20, dict(GREEDY), {0})
    assert 1 < s.controller.k() < s.controller.k_max, s.controller.k()
    _, _, model, spec = run_both([1, 2, 3], 20, GREEDY, {0}, (), AlwaysRight, k=7)
    assert model.verify_sizes == [8, 8, 4]          # 8 = the 7 proposals + the pending token,
    assert spec.controller.stats()["blocks"] == 3   # 4 where only three tokens were missing


# ------------------------------------------------------------- two ranks, gloo
def _gloo_main():
    """Worker body: replay one command on two gloo ranks and report the session."""
    from datetime import timedelta

    import torch.distributed as dist

    from pynference.engine import Engine
    from pynference.parallel import TP

    dist.init_process_group("gloo", device_id=torch.device("cpu", 0),
                            timeout=timedelta(seconds=120))
    tp = TP.__new__(TP)                                # skip __init__: no GPU here
    tp.world, tp.rank = int(os.environ["WORLD_SIZE"]), int(os.environ["RANK"])
    cmd = {"op": "generate", "ids": [5, 3, 5, 3, 8, 5, 3, 5, 3, 8], "max_tokens": 24,
           "sampling": {"temp": 0.9, "top_k": 40, "top_p": 0.95, "min_p": 0.0, "seed": 7},
           "stop_ids": [0], "stop_strings": ["8 5"]}
    e = Engine(FakeModel(), FakeTok(), tp, drafter=NGramDrafter(), controller=SpecController(4))
    if tp.rank == 0:
        e.run(cmd)
        e.run({"op": "stop"})
    else:
        e.follow()
    print("SPEC GLOO rank=%d tokens=%s stats=%s stop=%s truncated=%s" % (
        tp.rank, e.session.tokens, e.session.controller.stats(),
        e.session.last_stop, e.session.last_truncated), flush=True)
    dist.destroy_process_group()


def test_two_gloo_ranks_agree():
    r = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone",
         "--nproc_per_node=2", str(pathlib.Path(__file__).resolve())],
        cwd=ROOT, capture_output=True, text=True, timeout=300,
        env={**os.environ, "PYI_SPEC_GLOO": "1"})
    assert r.returncode == 0, r.stdout + "\n" + r.stderr
    lines = sorted(l.split("rank=", 1)[1][2:] for l in r.stdout.splitlines() if "SPEC GLOO" in l)
    assert len(lines) == 2, r.stdout + "\n" + r.stderr
    assert lines[0] == lines[1], "the ranks diverged:\n" + "\n".join(lines)

    s = Session(FakeModel(), FakeTok(), NGramDrafter(), SpecController(4))   # same command alone
    out = s.generate([5, 3, 5, 3, 8, 5, 3, 5, 3, 8], 24,
                     {"temp": 0.9, "top_k": 40, "top_p": 0.95, "min_p": 0.0, "seed": 7},
                     [0], ["8 5"])
    ref = Session(FakeModel(), FakeTok())
    assert out == ref.generate([5, 3, 5, 3, 8, 5, 3, 5, 3, 8], 24,
                               {"temp": 0.9, "top_k": 40, "top_p": 0.95, "min_p": 0.0, "seed": 7},
                               [0], ["8 5"]) and s.tokens == ref.tokens
    assert f"tokens={s.tokens}" in lines[0]
    assert f"stats={s.controller.stats()}" in lines[0]


if __name__ == "__main__":                                # torchrun worker for the test above
    assert os.environ.get("PYI_SPEC_GLOO") == "1", "run me under torchrun, not by hand"
    _gloo_main()
