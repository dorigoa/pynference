"""`MTPDrafter` (contract C13) on the CPU: the protocol between the engine loop
(`Session._generate_spec`, C14), the target's hidden states (C11) and a nextn head.

Two heads are used. `RecordingHead` stands in for `Gemma4MTP.step` so the tests can see
exactly what the drafter fed it -- the token, the hidden state and the position of every
step -- and what it made of the answers; it runs against `fake_model.FakeModel`, which
implements C11 (verify rows, rollback, `last_hidden`, `hidden_hook`) the way the real
model does. `test_drafts_chain_the_way_the_real_head_does` then drives the production
`Gemma4MTP` of `test_gemma_mtp_step.py` (dense weights, `MTPCpu`) through the drafter and
compares the proposals with a hand-written chain of `step`.

The position and the hidden state are the whole contract: every proposal of a cycle sits
at the pending position (`model.n_past`, plan 3.7) and the first step is conditioned on
the target hidden of the last *confirmed* token, which after a verify + rollback is the
row of the last token the model agreed with (`speculative.cpp` 2012-2032, S33-map.md).
"""
import pytest
import torch

from fake_model import FakeModel  # noqa: E402  (sys.path comes from pytest's rootdir)

import test_gemma_mtp_step as step_ref  # noqa: E402  the synthetic drafter of step 2

from pynference.spec import MTPDrafter


class RecTP:
    """A `TP` for the drafter's side: records every `broadcast` (3.4 wants the proposals
    to cross ranks that way) and does nothing else."""

    def __init__(self, world=1, rank=0):
        self.world, self.rank, self.device = world, rank, torch.device("cpu")
        self.broadcasts: list[tuple[tuple[int, ...], str, int]] = []

    def broadcast(self, t, src=0):
        self.broadcasts.append((tuple(t.tolist()), str(t.dtype), t.numel()))
        return t

    def split(self, n):
        assert n % self.world == 0
        s = n // self.world
        return self.rank * s, (self.rank + 1) * s

    def all_reduce(self, t):
        return t

    def all_gather(self, t):
        return t


class RecordingHead:
    """`Gemma4MTP` seen from the drafter: `step(token, h, pos) -> (logit, h_next)`, with
    every call recorded and both answers predictable from its arguments.

    The greedy proposal is `nxt(token)`, so a chain is `nxt` iterated from the pending
    token, and `h_next` carries the token and the position it came from: the tests read it
    back to check that step i+1 really ran on step i's hidden state."""

    def __init__(self, target, tp=None):
        self.target, self.tp = target, tp or RecTP()
        self.calls: list[tuple[int, torch.Tensor, int, int]] = []   # token, h, pos, len(ctx)

    def step(self, token, h, pos):
        self.calls.append((token, h.clone(), pos, len(self.target.ctx)))
        logit = torch.zeros(16, dtype=torch.float32)
        logit[nxt(token)] = 2.0
        return logit, torch.tensor([[float(token), float(pos), float(len(self.calls)), 0.0]])


def nxt(tok: int) -> int:
    return (tok * 7 + 3) % 16


def made_up(n: int, start: int = 5) -> list[int]:
    return [start + i for i in range(n)]


# ---- begin / draft ----
def test_begin_adopts_the_hidden_of_the_last_prompt_token():
    m = FakeModel()
    d = MTPDrafter(RecordingHead(m))
    prompt = made_up(3)
    m.forward(prompt)                       # what `prefill` does
    d.begin(list(m.ctx))
    assert torch.equal(d.h, m.last_hidden)  # [1, D]: the newest token of the prefill
    assert d.conf == len(prompt) and d.desync == 0
    assert d.h.shape == (1, FakeModel.hidden_size)


def test_draft_chains_tokens_and_hidden_at_one_position():
    """k steps: x = pending, then its own proposals; h = the target hidden of the last
    confirmed token, then its own `h_next`; `pos` = `n_past`, the same k times (3.7)."""
    m = FakeModel()
    head = RecordingHead(m)
    d = MTPDrafter(head)
    prompt = made_up(3)
    m.forward(prompt)
    d.begin(list(m.ctx))
    pending = 4
    draft = d.draft(list(m.ctx) + [pending], 3)

    toks = [c[0] for c in head.calls]
    assert [int(t) for t in toks] == [pending, nxt(pending), nxt(nxt(pending))]
    assert not torch.is_tensor(toks[0]), "only the pending token is a host int"
    assert all(torch.is_tensor(t) for t in toks[1:]), \
        "each later step must get the previous step's argmax as it stands on the device: a " \
        "host round trip per step is what makes a chain of k steps k syncs (S34 step 2)"
    assert [c[2] for c in head.calls] == [m.n_past] * 3, "every proposal sits at pending"
    assert torch.equal(head.calls[0][1], d.h)
    for i in (1, 2):            # step i got step i-1's `h_next` (see RecordingHead.step)
        want = torch.tensor([[float(head.calls[i - 1][0]), float(m.n_past), float(i), 0.0]])
        assert torch.equal(head.calls[i][1], want)
    assert draft == [nxt(pending), nxt(nxt(pending)), nxt(nxt(nxt(pending)))]
    assert d.desync == 0 and d.steps == 3


def test_draft_is_empty_for_k_below_one_and_before_any_context():
    m = FakeModel()
    d = MTPDrafter(RecordingHead(m))
    assert d.draft([1, 2], 3) == []          # nothing confirmed, no hidden to condition on
    assert d.steps == 0
    m.forward(made_up(3))
    d.begin(list(m.ctx))
    assert d.draft(list(m.ctx) + [4], 0) == []
    assert d.steps == 0


def test_proposals_cross_ranks_through_broadcast():
    """3.4 rule 2: the ids the ranks will verify are rank 0's, broadcast as one tensor."""
    m = FakeModel()
    head = RecordingHead(m, RecTP(world=2, rank=1))
    d = MTPDrafter(head)
    m.forward(made_up(3))
    d.begin(list(m.ctx))
    draft = d.draft(list(m.ctx) + [4], 2)
    assert head.tp.broadcasts == [(tuple(draft), "torch.int32", len(draft))]


# ---- accept: the hidden state after the engine's verify + rollback ----
@pytest.mark.parametrize("kept", [0, 1, 2, 3])
def test_accept_takes_the_row_of_the_last_kept_token(kept):
    """The engine verifies `[pending] + draft`, keeps `kept` proposals and rolls back: the
    row of the last token left in the context is `kept` (row 0 = pending), and that is the
    hidden state the next cycle must start from (`speculative.cpp` 2012-2032)."""
    m = FakeModel()
    d = MTPDrafter(RecordingHead(m))
    prompt = made_up(3)
    m.forward(prompt)
    d.begin(list(m.ctx))
    block = [4, 9, 11, 2]                   # [pending] + 3 proposals
    m.verify(block)
    tokens = list(m.ctx[:len(prompt) + 1 + kept])
    m.rollback(len(tokens))
    d.accept(tokens)

    assert d.desync == 0
    assert torch.equal(d.h, m.last_hidden[kept:kept + 1])
    m.last_hidden[kept] = 999.0             # the model's rows are static buffers
    assert torch.equal(d.h, FakeModel.hidden_for([block[kept]], len(prompt) + kept)), \
        "the drafter must hold a copy, not a view of a static buffer"


def test_accept_after_a_plain_forward_takes_its_one_row():
    """The `not draft` path: `forward([pending])` then `accept`, one new token, one row."""
    m = FakeModel()
    head = RecordingHead(m)
    d = MTPDrafter(head)
    m.forward(made_up(3))
    d.begin(list(m.ctx))
    m.forward([4])
    d.accept(list(m.ctx))
    assert torch.equal(d.h, m.last_hidden)
    assert d.desync == 0
    head.calls.clear()
    assert d.draft(list(m.ctx) + [9], 1) == [nxt(9)]
    assert head.calls[0][2] == m.n_past and head.calls[0][0] == 9


def test_a_new_generation_does_not_keep_the_old_state():
    m = FakeModel()
    head = RecordingHead(m)
    d = MTPDrafter(head)
    m.forward(made_up(6))
    d.begin(list(m.ctx))
    m.forward([4])
    d.accept(list(m.ctx))
    m.reset()                               # the session resets and prefills elsewhere
    m.forward(made_up(2, start=40))
    d.begin(list(m.ctx))
    assert d.conf == 2 and d.desync == 0
    assert torch.equal(d.h, m.last_hidden)
    head.calls.clear()
    d.draft(list(m.ctx) + [7], 1)
    assert head.calls[0][2] == 2 and head.calls[0][0] == 7


def test_a_context_the_model_never_took_is_counted_not_fatal():
    """A shrink with no model call behind it: no row can be justified, so the drafter
    keeps the hidden state it has, counts it, and the next cycle re-aligns itself."""
    m = FakeModel()
    head = RecordingHead(m)
    d = MTPDrafter(head)
    m.forward(made_up(4))
    d.begin(list(m.ctx))
    m.forward([4])
    d.accept(list(m.ctx))
    before = d.h
    d.accept(list(m.ctx)[:-1])              # shorter, and the model never moved back
    assert d.h is before and d.desync == 1
    head.calls.clear()
    assert d.draft(list(m.ctx)[:-1] + [5], 1) == [nxt(5)], "drafting goes on regardless"


def test_the_hook_is_installed_after_an_existing_one():
    seen: list[tuple[int, int]] = []
    m = FakeModel()
    m.hidden_hook = lambda tokens, hidden, pos0: seen.append((len(tokens), pos0))
    d = MTPDrafter(RecordingHead(m))
    m.forward(made_up(3))
    d.begin(list(m.ctx))
    assert seen == [(3, 0)]                 # the old consumer still gets its call
    m.forward([4, 5])                       # two new tokens, one row: only the hook knows
    d.accept(list(m.ctx))
    assert d.desync == 0 and torch.equal(d.h, FakeModel.hidden_for([5], 4))


# ---- the engine's speculative loop (C14) driving it ----
def runs_of_one_position(calls):
    """Group the recorded steps into cycles: every step of a cycle shares one position and
    the position strictly grows across cycles (a cycle always leaves `pending` behind)."""
    out: list[list] = []
    for c in calls:
        if not out or c[2] != out[-1][0][2]:
            out.append([c])
        else:
            out[-1].append(c)
    return out


def test_the_speculative_loop_agrees_with_the_plain_one():
    """`Session.generate` with this drafter: same text, same context, and the alignment the
    contract needs at every cycle — the pending token sits where the model is (`pos` =
    `n_past` = `len(ctx)`), and the hidden state the cycle starts from is the row of the
    token right before it."""
    from fake_model import GREEDY, FakeTok
    from pynference.engine import Session
    from pynference.spec import SpecController

    m = FakeModel()
    head = RecordingHead(m)
    d = MTPDrafter(head)
    ref = Session(FakeModel(), FakeTok())
    s = Session(m, FakeTok(), drafter=d, controller=SpecController(3))
    ids = made_up(4)
    want = ref.generate(ids, 12, GREEDY, {0})
    got = s.generate(ids, 12, GREEDY, {0})
    assert got == want and s.tokens == ref.tokens
    assert d.desync == 0 and head.calls and m.verify_sizes, "the loop must have verified"

    for run in runs_of_one_position(head.calls):
        assert 1 <= len(run) <= 3             # the last cycle is cut by `max_tokens` (C14)
        for c in run:
            assert c[2] == c[3], "proposals are made before the block is verified"
        assert int(run[0][1][0][1]) == run[0][2] - 1, \
            "the cycle must start from the hidden state of the token before pending"


# ---- the same protocol against the production head ----
def test_drafts_chain_the_way_the_real_head_does():
    """`MTPDrafter` driving the dense `Gemma4MTP` of step 2: the proposals must be the
    greedy tokens of a hand-written `step` chain with `x` = the previous proposal, `h` =
    the previous `h_next` and `pos` = `target.n_past` for all of them."""
    D = step_ref.D
    g_mtp, target, _ = step_ref.make(seed=7)
    tp = RecTP()                            # what the head and the drafter share
    target.tp = tp
    mtp = step_ref.MTPCpu(g_mtp, target, tp)
    h0 = torch.randn(1, D["n_embd_out"]) * 0.5
    target.last_hidden = h0.clone()
    d = MTPDrafter(mtp, model=target, tp=tp)
    ids = [i % D["n_vocab"] for i in range(step_ref.N_PAST)]
    d.begin(ids)
    assert torch.equal(d.h, h0)

    got = d.draft(ids + [13], 3)
    h, tok, want = h0, 13, []
    for _ in range(3):
        logit, h = mtp.step(tok, h, target.n_past)
        tok = int(logit.argmax())
        want.append(tok)
    assert got == want
    assert d.steps == 3 and d.conf == step_ref.N_PAST and d.desync == 0


def test_head_without_a_target_can_be_paired_explicitly():
    m = FakeModel()
    head = RecordingHead(target=None)
    d = MTPDrafter(head, model=m)
    assert d.model is m and d.tp is head.tp
