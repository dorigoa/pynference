"""The gates the S34 step-2 GPU worker judges itself with, tested on CPU.

`tests/gpu/_mtp_step_worker.py` decides pass/fail with its own `row_gate`, `table_check` and
`cycles`, so a wrong gate would turn a red job green -- the reason `test_spec_c12_gate.py`
tests S31's worker the same way. Importing it needs no GPU: at import it only reads torch,
`tests/golden/spec_prompts.json` and `pynference` (no device call, `main()` is guarded).

What each one is here for:

* `row_gate` -- a step that returns the right logits and a **wrong `h_next`** is the failure
  a chain turns into garbage on its second step, and the only quantity of a step that no
  logit row shows. So the hidden term has a test of its own, with a pass and a fail.
* `table_check` -- the gate against a table frozen at capture time (plan 3.4 rule 3), which
  is the bug the whole device-side rebuild of `_ring_table` exists to avoid. Its "good"
  fixture is built from `kv_key_pos`, the same reference the gate reads -- unavoidable, and
  harmless, because what is tested is that a table one step behind, and an unclamped ring
  count, both **fail**.
* `cycles` -- the worker's copy of `engine._generate_spec`'s kept/pending/rollback arithmetic
  (kept = the leading agreements, `rollback(base + 1 + kept)`, `pending` = row `kept`). If
  that arithmetic drifts from the engine's, every acceptance number job S34-2 reports is
  fiction, and no kernel is being measured. It runs against `fake_model.FakeModel` with a
  head that proposes what the model would, so acceptance is total and a wrong rollback moves
  the context instead of raising.
"""
import importlib.util
import pathlib
import types

import pytest
import torch

from fake_model import FakeModel  # noqa: E402  (sys.path comes from pytest's rootdir)
import test_gemma_mtp_drafter as rec  # noqa: E402  the stand-in head and TP of C13's tests

ROOT = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "mtp_step_worker", ROOT / "tests" / "gpu" / "_mtp_step_worker.py")
w = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(w)


def _row(top=20.0):
    """A logit row whose top two are 3 apart: far from `GAPLIM`, so C12's tie clause never
    excuses anything and the gate's verdict is the delta and the argmax alone."""
    r = -torch.arange(64, dtype=torch.float32)
    r[0], r[1] = top, top - 3.0
    return r


def _head(n_past, window=8, frozen=0, clamp=True):
    """A stand-in for the head's device tables: what `_ring_table`/`_init_fast` leave behind
    after a step at `n_past`, i.e. `kv_key_pos` minus the ring slot of the newest row.
    `frozen` builds the table of `n_past - frozen` instead -- the table of a replay that kept
    the one it had at capture; `clamp=False` leaves `n_ring` unclamped past the window."""
    from pynference.kernels import kv_key_pos
    n = n_past - frozen
    key = kv_key_pos(n, window, window, torch.device("cpu")).to(torch.int32)
    key[(n - 1) % window] = -1
    n_ring = min(n, window) if clamp else n
    return types.SimpleNamespace(
        cfg=types.SimpleNamespace(window=window), _fkey=key,
        _f32=torch.tensor([n, n_ring], dtype=torch.int32))


# ---- row_gate: the logits of a step, and the hidden state it hands the next one ----
def test_a_step_that_matches_the_reference_raises_nothing(capsys):
    bad: list[str] = []
    h = torch.tensor([[1.0, -2.0, 0.5]])
    w.row_gate("fused step0 d128", _row(), _row(), h, h.clone(), print, bad)
    assert bad == []
    line = capsys.readouterr().out
    assert "d= 0.00000" in line and "same=1" in line and "OK" in line, line


def test_a_wrong_hidden_state_is_a_violation_even_with_the_right_logits(capsys):
    """The next step of a chain is fed this `h`: a step can be right about the token it
    proposes and still break the chain, and nothing else in the battery would see it."""
    h = torch.tensor([[1.0, -2.0, 0.5]])
    for scale, fails in ((1.01, False), (1.05, True)):     # HLIM is a relative 2e-2
        bad: list[str] = []
        w.row_gate("graph", _row(), _row(), h, h * scale, print, bad)
        line = capsys.readouterr().out
        assert bool(bad) is fails, (scale, line)
        assert ("FAIL" if fails else "OK") in line, line
        if fails:
            assert "h_rel" in bad[0], bad[0]


def test_a_different_greedy_proposal_is_a_violation():
    bad: list[str] = []
    got = _row()
    got[1] = 100.0                       # the other token wins, and by far
    h = torch.tensor([[1.0, -2.0, 0.5]])
    w.row_gate("graph step0", _row(), got, h, h.clone(), print, bad)
    assert len(bad) == 1 and "same=False" in bad[0], bad


# ---- table_check: the tables a replay rebuilds on the device ----
@pytest.mark.parametrize("n_past", [1, 8, 9, 16, 513])
def test_the_table_the_fused_step_leaves_behind_passes(n_past):
    bad: list[str] = []
    w.table_check(_head(n_past), n_past, print, bad, "fused")
    assert bad == []


@pytest.mark.parametrize("frozen,why", [(1, "one step behind"), (2, "two steps behind")])
def test_a_table_frozen_at_capture_fails(frozen, why):
    """The failure mode of plan 3.4 rule 3: a graph that kept the `key_pos` it had at capture
    reads a ring shifted by one -- attention scores a stale slot, and the step is still
    plausible enough that only this comparison says so."""
    bad: list[str] = []
    w.table_check(_head(129, frozen=frozen), 129, print, bad, "graph")
    assert len(bad) == 1 and "key_pos" in bad[0], (why, bad)


def test_an_unclamped_ring_count_fails():
    """`n_ring = min(n_past, window)`: past the wrap it is the window, and a count of `n_past`
    would let the kernel read keys the ring already overwrote."""
    bad: list[str] = []
    w.table_check(_head(129, clamp=False), 129, print, bad, "graph")
    assert len(bad) == 1 and "n_ring=129" in bad[0], bad


# ---- cycles: the engine's arithmetic, as the worker copied it ----
class ModelRuleHead:
    """A stand-in `Gemma4MTP` that proposes what the model itself would put next
    (`(sum(context) % 12) + 1` of `fake_model`), so **every** proposal is accepted: the
    cycle then always keeps `k`, which is the case a rollback off by one corrupts silently.

    The chain is keyed on `pos` because that is what the real head is keyed on: every
    proposal of a cycle sits at `n_past` (plan 3.7), so a new position is a new cycle."""

    def __init__(self, target):
        self.target, self.pos, self.so_far, self.steps = target, None, [], 0

    def step(self, token, h, pos):
        if pos != self.pos:
            self.pos, self.so_far = pos, []
        self.so_far.append(int(token))
        self.steps += 1
        nxt = (sum(self.target.ctx) + sum(self.so_far)) % 12 + 1
        logit = torch.zeros(FakeModel.n_vocab, dtype=torch.float32)
        logit[nxt] = 2.0
        return logit, torch.tensor([[float(nxt), float(pos), 0.0, 0.0]])


def test_the_cycle_loop_leaves_the_context_a_plain_run_would(capsys, monkeypatch):
    monkeypatch.setattr(w.W, "arm", lambda s: None)      # the worker's watchdog: not for pytest
    prompt = [3, 1, 4, 1, 5]
    m = FakeModel()
    m.forward(prompt)
    head = ModelRuleHead(m)
    d = rec.MTPDrafter(head, model=m, tp=rec.RecTP())
    d.begin(list(m.ctx))
    pending = int(FakeModel.logits_for(prompt).argmax())   # what `forward` answered
    bad: list[str] = []
    w.cycles(m, d, list(m.ctx), pending, print, bad, d.tp)
    out = capsys.readouterr().out
    assert bad == [], bad
    assert "ranks_equal=True" in out and "desync=0" in out, out

    n = len(m.rollbacks)
    assert n == w.ROUNDS and all(t == w.DRAFT_K + 1 for t in m.verify_sizes), m.verify_sizes
    assert f"accepted={w.ROUNDS * w.DRAFT_K}/{w.ROUNDS * w.DRAFT_K}" in out, out

    # the model's context must be the plain greedy stream, prompt included
    ref = FakeModel()
    ref.forward(prompt)
    want = list(prompt)
    for _ in range(n * (1 + w.DRAFT_K)):     # a cycle leaves pending *and* its kept proposals
        t = int(FakeModel.logits_for(want).argmax())
        want.append(t)
    assert m.ctx == want, (m.ctx, want)
    assert m.n_past == len(want)
