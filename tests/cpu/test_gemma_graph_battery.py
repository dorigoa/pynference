"""The battery the S32-1 GPU worker runs, checked on CPU.

`tests/gpu/_gemma_verify_graph_worker.py` is what says whether the captured `verify` of
Gemma-4 is the eager one (C12), which widths get a graph and what a speculative step costs. A
worker that quietly compares the wrong thing, or whose `short` level drops the padded case,
turns a red job green -- so everything here is host logic, tested against a stub model with
the same `reset`/`forward`/`verify`/`rollback`/`decode` surface and CPU tensors. Importing the
worker needs no GPU: it reads torch, `pynference` and the golden prompts of S29, and touches
no device.

What is checked, and why:

* the two levels. `full` (job S32-1) runs five lengths, three cases, 32 steps and the timings;
  `short` (what the whole `pytest tests/gpu` suite runs) is cheap but must still run the case
  where a 2-row block runs on the 3-row graph, because that is the case where the graph writes
  a cache row no proposal asked for; a `GEMMA_GRAPH_LENGTHS` resume drops the timings, since a
  rescue run is not the measurement.
* the widths that get timed hold both graphs *and* the widest block a `verify` can take: that
  block is the message that would grow the collective buffer under the graphs.
* the case names say which graph ran and whether it padded: the log of the job is the record.
* `use_graph` wraps the `verify` call and nothing else, so a difference found here is the
  graph's and not another decode path's; both paths rebuild the same context and roll back to
  the same position; the model is left as it was found, also when the case raises.
* the three ways that graph can be wrong are each caught: a row of the block, the hidden rows
  and -- invisible in the rows -- a cache row the `rollback` did not give back, which shows up
  in the decode steps over it.
* the two step gates of `one_case` are tested apart: a walk that drifts *after* the block while
  the greedy tokens stay the same is red for a block of the graph's own width (a replay of the
  same shapes on the same addresses owes its bits) and forgiven for a padded one, where the
  same math is tiled wider and 32 steps amplify the rounding -- but a padded block that leaves
  a cache row is still red at the first step, where that row lands.
* the battery is host-deterministic: two runs print the same text, which is what lets the two
  ranks of the job take the same decisions (3.4).
"""
import importlib
import os
import pathlib
import sys
import types

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
WORKER = ROOT / "tests" / "gpu" / "_gemma_verify_graph_worker.py"
VOCAB = 16                       # >= 10: `c12` reads the 10 highest logits of the clean row


def load(level):
    """The worker, as the job would start it with this `GEMMA_VERIFY_LEVEL`. The level is read
    at import, so each level is its own module object."""
    old = os.environ.get("GEMMA_VERIFY_LEVEL")
    os.environ["GEMMA_VERIFY_LEVEL"] = level
    try:
        spec = importlib.util.spec_from_file_location(f"gvg_{level}", WORKER)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if old is None:
            os.environ.pop("GEMMA_VERIFY_LEVEL", None)
        else:
            os.environ["GEMMA_VERIFY_LEVEL"] = old


@pytest.fixture
def base():
    """The S31 worker the battery borrows `steps`/`c12` from, with a short step count so one
    case here costs milliseconds (`steps` and `steps_driven` read that module's constant)."""
    path = str(ROOT / "tests" / "gpu")
    if path not in sys.path:
        sys.path.insert(0, path)
    w = importlib.import_module("_gemma_verify_worker")
    old = w.CHECK
    w.CHECK = 4
    yield w
    w.CHECK = old


def _say():
    """A `say` for a worker function: collects the lines it would print (they take `flush`)."""
    out = []

    def say(*a, **k):
        out.append(" ".join(str(x) for x in a))
    return out, say


class _Tok:
    """A tokenizer with a 6-token prompt; `prompt_ids` repeats it to reach the length."""

    def encode(self, text):
        return [7, 8, 9, 10, 11, 12]


class _Model:
    """The part of `Gemma4` the battery talks to, on the CPU. Every row is a strictly
    decreasing ramp, so the 10 highest logits are exactly tokens 0..9, the greedy token is 0
    and the near tie of C12 cannot forgive a delta on a row.

    The first three deltas are the three ways a captured `verify` can be wrong: a row of the
    block, the hidden rows the caller keeps, and the cache it leaves behind -- the last one is
    invisible in the rows and lands on the steps that follow. The fourth is not a defect but a
    rounding: the walk of steps over a padded block, which every gate but the per-step one
    already forgives.

    Every delta moves the graph path only -- the eager path is the reference here, exactly as
    in the worker."""

    spec_max, max_ctx = 8, 4096
    v0, v1 = 0, 1000
    verify_graph_ts = (2, 3)          # the class option, as on Gemma4: never an instance one

    def __init__(self, row_delta=0.0, hidden_delta=0.0, state_delta=0.0, walk_delta=0.0):
        self.cfg = types.SimpleNamespace(window=1024)
        self.use_graph = False
        self.n_past, self._vmark, self.last_hidden = 0, None, None
        self._vgraphs, self._graph = {2: object(), 3: object()}, None
        self.calls = []
        self.d = (row_delta, hidden_delta, state_delta, walk_delta)
        self.left_bad, self._walk, self._graph_walk = False, 0, False

    @property
    def vocab(self):
        return VOCAB

    def reset(self):
        self.n_past, self._vmark = 0, None
        self.calls.append(("reset", self.use_graph))

    def forward(self, ids):
        self.n_past += len(ids)
        self.calls.append(("forward", self.use_graph, len(ids)))

    def _ramp(self, n):
        return -torch.arange(VOCAB, dtype=torch.float32)[None, :].repeat(n, 1)

    def verify(self, rows):
        T, pos0, g = len(rows), self.n_past, self.use_graph
        self.calls.append(("verify", g, T))
        out = self._ramp(T) + (self.d[0] if g else 0.0)
        self.last_hidden = torch.zeros(T, 4) + (self.d[1] if g else 0.0)
        self.left_bad = bool(g and self.d[2])
        self._walk, self._graph_walk = 0, bool(g)     # the steps after this belong to one path
        self.n_past, self._vmark = pos0 + T, (pos0, T)
        return out

    def rollback(self, n):
        pos0, T = self._vmark
        assert pos0 + 1 <= n <= pos0 + T, f"illegal rollback {n} of a block at ({pos0}, {T})"
        self._vmark = None
        self.n_past = n
        self.calls.append(("rollback", n))

    def decode(self, token):
        self.calls.append(("decode", self.use_graph, self.left_bad))   # (kind, use_graph, …)
        drift = self.d[2] if self.left_bad else 0.0     # a cache row left behind, from step 0
        if self._graph_walk and self._walk:             # a padded block: the walk drifts after
            drift += self.d[3]                          # the block, and the tokens stay put
        self._walk += 1
        self.n_past += 1
        return self._ramp(1)[0] + drift


def test_full_runs_every_length_every_case_and_the_timings():
    g = load("full")
    assert g.LENGTHS == [5, 1020, 1023, 1024, 1500]
    assert g.CASES == [(2, (2,)), (3, (3,)), (2, (3,))]
    assert g.STEPS == 32 and g.DO_TIME


def test_the_cheap_level_still_runs_the_padded_case():
    # `full` was imported by the test above, in this same process: if the battery took the
    # level from the S31 worker instead of reading the environment itself, this would be the
    # full battery and the suite would silently run the expensive one in every job.
    g = load("short")
    assert g.LENGTHS == [1023]
    assert g.STEPS == 8
    assert not g.DO_TIME
    assert [g.case_name(t, ts) for t, ts in g.CASES] == ["T2/g2", "T2/g3pad"], \
        "the cheap suite must still run a block on a wider graph: that graph writes a cache" \
        " row no proposal asked for, and the rollback has to give it back"


def test_a_resume_reruns_a_few_lengths_and_no_timings(monkeypatch):
    monkeypatch.setenv("GEMMA_GRAPH_LENGTHS", "1023,1500")
    g = load("full")
    assert g.LENGTHS == [1023, 1500] and not g.DO_TIME, "a rescue run is not the measurement"
    monkeypatch.setenv("GEMMA_GRAPH_LENGTHS", " 1500 5 ")
    assert load("full").LENGTHS == [1500, 5], "commas and spaces, as the S31 worker takes them"


def test_the_timed_widths_hold_both_graphs_and_the_widest_block():
    from pynference.models.gemma4 import Gemma4
    g = load("full")
    assert set(Gemma4.verify_graph_ts) <= set(g.TIME_TS)
    assert Gemma4.spec_max in g.TIME_TS, "the widest verify is the message that would grow the" \
                                         " collective buffer under graphs captured earlier"
    assert max(g.TIME_TS) > max(Gemma4.verify_graph_ts), "and a block wider than every graph"


def test_the_case_names_say_which_graph_ran_and_whether_it_padded():
    g = load("full")
    assert [g.case_name(t, ts) for t, ts in g.CASES] == ["T2/g2", "T3/g3", "T2/g3pad"]
    assert g.case_name(3, (2, 3)) == "T3/g3"           # the smallest width that suffices
    assert g.case_name(2, (3, 4)) == "T2/g3pad"        # and that one pads it
    assert g.case_name(4, (2, 3)) == "T4/eager", "no graph is wide enough: say eager, not g3"


def test_ag_out_reads_the_transport_buffer_or_says_none():
    g = load("full")
    assert g.ag_out(types.SimpleNamespace(_bufs={})) is None
    assert g.ag_out(types.SimpleNamespace()) is None, "no buffer yet: nothing to watch"
    assert g.ag_out(types.SimpleNamespace(_bufs={("ar", torch.float32): torch.zeros(4)})) is None
    b = torch.zeros(1 << 20, dtype=torch.float32)
    got = g.ag_out(types.SimpleNamespace(_bufs={("ag_out", torch.float32): b}))
    assert got == (b.data_ptr(), 1 << 20)


def test_a_graph_that_agrees_with_eager_passes_and_only_wraps_the_verify(base):
    g, m = load("full"), _Model()
    out, say = _say()
    assert g.one_case(m, _Tok(), list(range(1023)), 2, (2,), 1, say)
    assert [c for c in m.calls if c[0] == "verify"] == [("verify", False, 2),
                                                        ("verify", True, 2)]
    assert [c for c in m.calls if c[0] != "rollback" and c[1]] == [("verify", True, 2)], \
        "only the verify call runs as a graph: if the steps after the rollback did too, the" \
        " case would be comparing two decode paths and not the graph"
    assert len(out) == 1 and out[0].startswith("RES len=1023 T2/g2 kept=1")
    assert out[0].endswith("-> OK") and "C12" not in out[0]


def test_both_paths_rebuild_the_same_state_and_roll_back_to_the_same_place(base):
    g, m = load("full"), _Model()
    assert g.one_case(m, _Tok(), list(range(20)), 3, (3,), 0, lambda *a, **k: None)
    assert [c for c in m.calls if c[0] == "reset"] == [("reset", False)] * 2
    assert [c for c in m.calls if c[0] == "forward"] == [("forward", False, 20)] * 2
    rb = [c[1] for c in m.calls if c[0] == "rollback"]
    assert rb == [21, 21], "C14 rolls back to base + 1 + kept, on both paths"


def test_a_row_that_differs_is_a_c12_failure(base):
    g, m = load("full"), _Model(row_delta=0.5)
    out, say = _say()
    assert not g.one_case(m, _Tok(), list(range(64)), 2, (2,), 0, say)
    assert out[-1].startswith("RES len=64 T2/g2") and "C12 row0,row1" in out[-1]
    assert "rows dmax 5.0e-01" in out[-1]


def test_a_hidden_row_that_differs_is_a_failure(base):
    g, m = load("full"), _Model(hidden_delta=0.1)
    out, say = _say()
    assert not g.one_case(m, _Tok(), list(range(64)), 2, (2,), 0, say)
    assert "hidden 1.0e-01" in out[-1] and out[-1].endswith("C12 hidden"), \
        "the name of what failed belongs in the line: the job log is all that is left"


def test_a_cache_row_the_graph_left_wrong_shows_up_in_the_steps(base):
    """The rows of the block are the pass that writes the cache, so a row of the ring the
    `rollback` did not give back is invisible in them: only the steps over that position
    cannot agree."""
    g, m = load("full"), _Model(state_delta=0.5)
    out, say = _say()
    assert not g.one_case(m, _Tok(), list(range(64)), 2, (2,), 0, say)
    assert "rows dmax 0.0e+00" in out[-1] and "C12 step0,step1,step2,step3" in out[-1]


def test_a_walk_that_drifts_after_the_block_is_red_only_at_an_equal_shape(base):
    """The two step gates of `one_case`, apart. A block of the graph's own width is the same
    kernels on the same addresses, so its steps owe bit-exactness; a padded block is a wider
    tiling of the same math, and a walk of steps over it amplifies the rounding into numbers no
    absolute limit would survive (S31 measured that as `drift` and stopped gating it per step).
    `_Model` shifts every logit of the graph walk after the first, greedy token unchanged: the
    same numbers, red where the shapes are equal -- and red from `step1`, so `step0` is really
    compared -- and OK where the graph padded."""
    g, m = load("full"), _Model(walk_delta=0.5)
    out, say = _say()
    assert not g.one_case(m, _Tok(), list(range(64)), 2, (2,), 0, say)
    assert "steps dmax 5.0e-01" in out[-1] and out[-1].endswith("C12 step1,step2,step3")

    m = _Model(walk_delta=0.5)
    out, say = _say()
    assert g.one_case(m, _Tok(), list(range(64)), 2, (3,), 0, say)
    assert "steps dmax 5.0e-01" in out[-1] and out[-1].endswith("-> OK"), \
        "the tokens never parted: the walk gate has nothing to say about the rounding"


def test_a_padded_block_that_leaves_a_cache_row_is_red_at_the_first_step(base):
    """The step a padded case still gates: the one right behind the block, where a ring row the
    `rollback` did not give back lands. Without it the padded case would forgive the one defect
    the padding makes easier to commit."""
    g, m = load("full"), _Model(state_delta=0.5)
    out, say = _say()
    assert not g.one_case(m, _Tok(), list(range(64)), 2, (3,), 0, say)
    assert "rows dmax 0.0e+00" in out[-1] and out[-1].endswith("C12 step0"), \
        "only the first step is named: the ones after it are the walk, and the walk is not gated"


def test_a_case_leaves_the_model_as_it_found_it_even_when_it_raises(base):
    g, m = load("full"), _Model()
    assert g.one_case(m, _Tok(), list(range(64)), 2, (3,), 1, lambda *a, **k: None) is True
    assert m.use_graph is False and "verify_graph_ts" not in m.__dict__
    assert m.verify_graph_ts == (2, 3), "the class option, not the case's instance one"

    class Boom(_Model):
        def decode(self, token):
            raise RuntimeError("device is gone")

    m = Boom()
    with pytest.raises(RuntimeError):
        g.one_case(m, _Tok(), list(range(64)), 2, (3,), 1, lambda *a, **k: None)
    assert m.use_graph is False and "verify_graph_ts" not in m.__dict__


def test_the_battery_prints_the_same_text_on_both_ranks(base, monkeypatch):
    """3.4: the two ranks must take the same host-side decisions -- which lengths, which
    blocks, how many rows of a block stay, in which order. The transcript is the proof."""
    g = load("full")
    monkeypatch.setattr(g, "LENGTHS", [8, 1023])
    texts = []
    for _ in range(2):
        out, say = _say()
        assert g.equiv_phase(_Model(), _Tok(), say)
        texts.append("\n".join(out))
    assert texts[0] == texts[1]
    assert texts[0].count("RES len=") == 2 * len(g.CASES)
    assert "len 8 done" in texts[0] and "len 1023 done" in texts[0]
    lines = [ln for ln in texts[0].splitlines() if ln.startswith("RES")]
    assert all(ln.endswith("-> OK") for ln in lines)
    assert [ln.split()[2] for ln in lines] == [g.case_name(t, ts) for t, ts in g.CASES] * 2
