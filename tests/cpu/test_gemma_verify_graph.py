"""S32 step 1: the captured `verify` step of `Gemma4`, driven on the CPU.

The graph needs the two GPUs, but everything that decides *what* the graph runs does not: the
`key_pos` tables the step rebuilds from `pos0` on the device (a replay cannot read the host,
3.4), which of the two widths runs a block, the padding of a proposal shorter than the
graph's width, and the rows a warm-up has to give back. Those are checked here against the
real methods of `Gemma4` (`_fill_vtables`, `_pick_verify_graph`, `verify`, `rollback`,
`_verify_slots`, `_verify_save`/`_verify_restore`) on a stub that holds the same buffers and
writes the cache the way `_verify_body` does -- no Triton, no attention, no device.

The one thing a CPU test cannot do is capture: `torch.xpu.XPUGraph` only exists on the PC. So
the stand-in graph below *wipes the tables before every replay* and *writes the buffers of the
capture that is replaying*, which are the two invariants that would break first: the tables,
if they were still filled from the host, and the rows a replay leaves behind, if the model
pointed at the capture made last instead of at the one that just ran -- which is what job
S32-1 read back. The capture sequence itself (save, warm-up on a side stream, capture,
restore) is read off the source, like `test_gemma_verify_flow.py` does for the GPU worker.
"""
import ast
import gc
import pathlib

import pytest
import torch

from pynference.kernels import kv_key_pos
from pynference.models.gemma4 import Gemma4, spec_slots

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODEL_SRC = ROOT / "pynference" / "models" / "gemma4.py"

WINDOW, MAX_CTX, N_V, FULL = 8, 64, 4, 2      # sliding layers 0-1 (ring), full layer 2


class _Cfg:
    window = WINDOW


class _Layer:
    def __init__(self, swa):
        self.swa = swa


class _Graph:
    """A stand-in `XPUGraph`: `replay` runs the fake body at the captured width and writes the
    static buffers **of this capture** -- the logits and the hidden rows, because a real replay
    re-runs captured kernels and reads nothing from the host -- after wiping the tables the body
    is supposed to rebuild."""

    def __init__(self, m, T):
        self.m, self.T = m, T

    def replay(self):
        for t in self.m._vkey:
            t.zero_()
        self.m._v32[1:] = -7
        self.m._out, self.m._lh = self.m._vgraph_out[self.T], self.m._vgraph_hidden[self.T]
        try:
            self.m._run_body(self.T)
        finally:
            self.m._out, self.m._lh = None, None


class StubGemma:
    """The buffers of `Gemma4._init_verify` and the cache layouts of a three-layer model, on
    the CPU, plus a body that does to the state what `_verify_body` does: rebuild the tables,
    save the ring rows it is about to overwrite, write the rows, one logits row per cache
    row. Everything else -- `verify`, `_pick_verify_graph`, `rollback`, `_fill_vtables`,
    `_verify_slots`/`_verify_save`/`_verify_restore` -- is the real code, called unbound."""

    spec_max = 8
    verify_graph_ts = (2, 3)
    use_graph = True
    cfg = _Cfg()

    def __init__(self, max_ctx=MAX_CTX):
        self.tp = type("TP", (), {"device": "cpu"})()
        self.max_ctx = max_ctx
        self.layers = [_Layer(True), _Layer(True), _Layer(False)]
        self._vlays = [(WINDOW, WINDOW), (max_ctx, 0)]
        self._vlay = [0, 0, 1]
        ncfg = len(self._vlays)
        self.cache = [(torch.zeros(1, n, 2), torch.zeros(1, n, 2))
                      for n, _ in [(WINDOW, WINDOW), (max_ctx, 0), (max_ctx, 0)]]
        self._vhost = torch.zeros(1 + self.spec_max, dtype=torch.long)
        self._vbuf = torch.zeros(1 + self.spec_max, dtype=torch.long)
        self._varange = torch.arange(self.spec_max)
        self._v32host = torch.zeros(1 + ncfg, dtype=torch.int32)
        self._v32 = torch.zeros(1 + ncfg, dtype=torch.int32)
        self._vkey = [torch.zeros(n, dtype=torch.int32) for n, _ in self._vlays]
        self._vkj = [torch.arange(n, dtype=torch.int32) for n, _ in self._vlays]
        self._vgraphs, self._vgraph_out, self._vgraph_hidden = {}, {}, {}
        self._vsav_k = [torch.zeros(1, self.spec_max, 2) for _ in self.layers]
        self._vsav_v = [torch.zeros(1, self.spec_max, 2) for _ in self.layers]
        self._out, self._lh = None, None    # the buffers of the graph replaying right now
        self.last_hidden = None
        self.n_past, self._vmark, self._vT = 0, None, 2
        self.bodies, self.captures = [], []

    def reset(self):
        """Like `Gemma4.reset`: an empty cache and no half-finished block."""
        for kc, vc in self.cache:
            kc.zero_()
            vc.zero_()
        self.n_past, self._vmark, self._vT = 0, None, 2
        self.bodies, self.captures = [], []

    # ---- the fake body and the fake capture: the real ones need Triton and the GPUs ----
    @staticmethod
    def _k(tok, pos, il):
        return float(tok) + 0.0625 * pos + 0.5 * il      # exact in fp32, tellable apart

    def _token_at(self, p):
        """The token of position `p`, read back out of the full cache (slot == position)."""
        return round(float(self.cache[FULL][0][0, p, 0]) - 0.0625 * p - 0.5 * FULL)

    def _run_body(self, T):
        pos0 = int(self._vbuf[0])
        toks = [int(t) for t in self._vbuf[1:1 + T]]
        self._fill_vtables()                            # first thing the real body does
        self.bodies.append({"T": T, "pos0": pos0, "toks": toks, "v32": self._v32.tolist(),
                            "keys_ok": [bool(torch.equal(self._vkey[ci],
                                                         kv_key_pos(pos0, n, w, "cpu")))
                                        for ci, (n, w) in enumerate(self._vlays)]})
        pos = torch.arange(pos0, pos0 + T, dtype=torch.long)
        for il, L in enumerate(self.layers):
            kc, vc = self.cache[il]
            slots = spec_slots(pos, WINDOW) if L.swa else pos
            if L.swa:
                self._vsav_k[il][:, :T] = kc[:, slots]
                self._vsav_v[il][:, :T] = vc[:, slots]
            kv = torch.zeros(T, 1, 2)                          # [rows, Hkv, D], as `_vnew_k`
            for j in range(T):
                kv[j, 0] = self._k(toks[j], pos0 + j, il)
            kv = kv.transpose(0, 1)                            # [Hkv, rows, D], as the body
            kc[:, slots] = kv
            vc[:, slots] = kv + 1.0
        vals = (pos0 + torch.arange(T, dtype=torch.float32))[:, None].repeat(1, N_V)
        if self._lh is None:                            # eager: fresh tensors, as the body
            self.last_hidden = vals[:, :2]
            return vals
        self._out.copy_(vals)                           # graph: its own buffers, rewritten
        self._lh.copy_(vals[:, :2])                     # ... both of them, C11 included
        self.last_hidden = self._lh
        return self._out

    def _verify_body(self):
        return self._run_body(self._vT)

    def _capture_verify(self, T):
        self.captures.append(T)
        self._vgraphs[T] = _Graph(self, T)
        self._vgraph_out[T] = torch.zeros(T, N_V)
        self._vgraph_hidden[T] = torch.zeros(T, 2)
        state = self._verify_save(T)                    # that pass writes real rows, as the
        self._out, self._lh = self._vgraph_out[T], self._vgraph_hidden[T]
        try:                                            # warm-up and the capture of the real
            self._run_body(T)                           # one: the buffers it names become this
        finally:                                        # graph's static ones, the cache back
            self._out, self._lh = None, None
            self._verify_restore(state)

    # the real methods, unbound
    _fill_vtables = Gemma4._fill_vtables
    _pick_verify_graph = Gemma4._pick_verify_graph
    _verify_slots = Gemma4._verify_slots
    _verify_save = Gemma4._verify_save
    _verify_restore = Gemma4._verify_restore
    verify = Gemma4.verify
    rollback = Gemma4.rollback


def _ids(n=12):
    return [(i * 3 + 5) % 9 + 1 for i in range(n)]


def _prep(m, ids):
    """A context written position by position, so the ring is full and the rows a `verify`
    overwrites are rows some later query still needs back."""
    for i, t in enumerate(ids):
        for il in range(len(m.layers)):
            slot = i % (WINDOW if il != FULL else m.max_ctx)
            m.cache[il][0][:, slot] = StubGemma._k(t, i, il)
            m.cache[il][1][:, slot] = StubGemma._k(t, i, il) + 1.0
    m.n_past = len(ids)


def _arm(m, pos0, toks):
    """`verify`'s part in the buffers, for the tests that call the body directly."""
    m._vbuf.zero_()
    m._vbuf[0] = pos0
    m._vbuf[1:1 + len(toks)] = torch.tensor(toks)
    m._v32[0] = pos0
    m.n_past = pos0


# ---- the tables: the numbers `kv_key_pos` reports, now computed on the device ----

@pytest.mark.parametrize("pos0", [0, 1, 3, WINDOW - 1, WINDOW, WINDOW + 1, 4 * WINDOW + 5,
                                  MAX_CTX - 2])
def test_the_tables_are_the_ones_kv_key_pos_reports(pos0):
    m = StubGemma()
    m._v32[0] = pos0
    m._fill_vtables()
    for ci, (n, window) in enumerate(m._vlays):
        assert m._vkey[ci].tolist() == kv_key_pos(pos0, n, window, "cpu").tolist(), (pos0, ci)
        assert int(m._v32[1 + ci]) == min(pos0, n), (pos0, ci)


def test_the_replay_rebuilds_the_tables_it_needs():
    """The tables move with `pos0`, and inside a graph nothing may read the host: the body
    that the graph captured has to recompute them itself, at every replay."""
    m = StubGemma()
    _prep(m, _ids())
    pos0 = m.n_past
    m.verify([4, 5, 6])
    b = m.bodies[-1]
    assert b["keys_ok"], "a replay that read stale tables would attend to the wrong rows"
    assert b["v32"][0] == pos0 and b["v32"][1:] == [min(pos0, WINDOW), min(pos0, MAX_CTX)]


# ---- which width runs ----

def test_the_smallest_graph_that_fits_runs():
    m = StubGemma()
    assert m._pick_verify_graph(2, 0) == 2 and m._pick_verify_graph(3, 0) == 3
    assert m._pick_verify_graph(4, 0) is None and m._pick_verify_graph(8, 0) is None
    m.verify_graph_ts = (3,)
    assert m._pick_verify_graph(2, 0) == 3, "a wider graph is allowed: the extra rows pad"
    m.use_graph = False
    assert m._pick_verify_graph(2, 0) is None, "`off` is today's path"


def test_a_graph_that_would_pass_max_ctx_is_not_used():
    """The padding rows are real cache writes: a full layer writes at the absolute position,
    so a graph wider than the room left would write outside the cache."""
    m = StubGemma()
    m.n_past = pos0 = m.max_ctx - 2
    assert m._pick_verify_graph(2, pos0) == 2, "T = 3 would land outside the cache"
    out = m.verify([7, 8])
    assert m.captures == [2] and m.bodies[-1]["T"] == 2, "the narrow graph, with no padding"
    assert m._vmark == (pos0, 2) and out.shape == (2, N_V) and m.n_past == m.max_ctx
    m.verify_graph_ts = (3,)
    assert m._pick_verify_graph(2, pos0) is None, "the only graph left would overflow"


def test_the_first_block_of_a_width_captures_once():
    m = StubGemma()
    _prep(m, _ids())
    for _ in range(3):
        pos0 = m.n_past
        m.verify([4, 5])
        m.rollback(pos0 + 1)
    assert m.captures == [2], "captured lazily on the first block of that width, then replayed"
    assert [b["T"] for b in m.bodies] == [2, 2, 2, 2], \
        "one pass for the capture itself, then one replay per block: the real capture runs" \
        " two warm-up passes more, which the source test reads off `_capture_verify`"


# ---- the padding of a proposal shorter than the graph ----

def test_a_short_proposal_is_completed_and_the_extra_rows_are_rejected():
    m = StubGemma()
    m.verify_graph_ts = (3,)
    _prep(m, _ids())
    pos0 = m.n_past
    before = [(k.clone(), v.clone()) for k, v in m.cache]
    out = m.verify([7, 8])
    b = m.bodies[-1]
    assert b["T"] == 3 and b["toks"] == [7, 8, 8], "completed with any token"
    assert out.shape == (2, N_V)
    assert out[:, 0].tolist() == [float(pos0), float(pos0 + 1)], \
        "C14 reads the rows of the block, never the padding"
    assert m.last_hidden.shape == (2, 2), "C11: `last_hidden` covers the block only"
    assert m._vmark == (pos0, 3) and m.n_past == pos0 + 3
    m.rollback(pos0 + 2)                               # both proposals were accepted
    assert m.n_past == pos0 + 2
    pad = (pos0 + 2) % WINDOW
    assert pad not in {(pos0 + j) % WINDOW for j in (0, 1)}
    for il in (0, 1):                                  # the ring gives the padding row back
        assert torch.equal(m.cache[il][0][:, pad], before[il][0][:, pad]), il
        assert torch.equal(m.cache[il][1][:, pad], before[il][1][:, pad]), il
    assert m._token_at(pos0) == 7 and m._token_at(pos0 + 1) == 8, "the kept rows are real"
    assert m._token_at(pos0 + 2) == 8                  # the full layer keeps the padding: read


def test_a_rolled_back_padded_block_leaves_a_ring_that_tells_the_truth():
    """After a padded block and a partial acceptance, every ring slot must hold the row of
    the position `kv_key_pos` gives it: the padding wrote rows a later query would read as
    the positions it overwrote (3.7)."""
    for keep in (1, 2):
        m = StubGemma()
        m.verify_graph_ts = (3,)
        _prep(m, _ids())
        pos0 = m.n_past
        m.verify([7, 4])
        m.rollback(pos0 + keep)
        kp = kv_key_pos(m.n_past, WINDOW, WINDOW, "cpu", dtype=torch.int64)
        for j in range(WINDOW):
            pos = int(kp[j])
            assert 0 <= pos < m.n_past
            assert float(m.cache[0][0][0, j, 0]) == StubGemma._k(m._token_at(pos), pos, 0), \
                (keep, j, pos)


def test_the_padding_is_a_property_of_the_graph_not_of_verify():
    """With `verify_graph_ts == (2,)` a block of 2 rows is not padded at all."""
    m = StubGemma()
    m.verify_graph_ts = (2,)
    _prep(m, _ids())
    pos0 = m.n_past
    out = m.verify([7, 8])
    assert m.bodies[-1]["T"] == 2 and out.shape == (2, N_V)
    assert m._vmark == (pos0, 2)


# ---- the buffers a replay writes belong to the graph that captured them (job S32-1) ----

def test_each_graph_gives_back_its_own_hidden_rows():
    """C11 rows, not logits: the drafter of S33 reads `last_hidden`, and a replay runs no
    Python, so only the call that replayed can say which rows are now real. Job S32-1 captured
    T = 2 and T = 3 and found the logits bit-exact and `last_hidden` off by ~1e2 -- the
    attribute still held the capture made last, so every replay of the other width reported
    memory the allocator had been given back."""
    m = StubGemma()
    _prep(m, _ids())
    pos = m.n_past
    m.verify([7, 8])                                    # the first T=2 block captures g2
    assert m.last_hidden is m._vgraph_hidden[2], "the rows the replay wrote, not a copy"
    assert m.last_hidden[:, 0].tolist() == [float(pos), float(pos + 1)]
    m.verify([7, 8, 9])                                 # the first T=3 block captures g3
    assert m.last_hidden is m._vgraph_hidden[3]
    assert m._vgraph_hidden[3] is not m._vgraph_hidden[2]
    assert m._vgraph_hidden[2][:, 0].tolist() == [float(pos), float(pos + 1)], \
        "g3 was captured with g3's buffer: capturing a width cannot move another's rows"
    m.verify([4, 5])                                    # back on g2: its own rows, again
    assert m.last_hidden is m._vgraph_hidden[2] and m.last_hidden is not m._vgraph_hidden[3]
    assert m.last_hidden[:, 0].tolist() == [float(pos + 5), float(pos + 6)]


def test_a_padded_block_gives_back_the_rows_of_the_graph_it_ran_on():
    """The padding is cut from the graph's own rows, so what the caller keeps is a **view** of
    a pinned buffer: valid for as long as the graph lives, and stopping before the row the
    padding wrote."""
    m = StubGemma()
    m.verify_graph_ts = (3,)
    _prep(m, _ids())
    pos = m.n_past
    m.verify([7, 8])
    rows, buf = m.last_hidden, m._vgraph_hidden[3]
    assert rows.shape == (2, 2) and rows.storage_offset() == buf.storage_offset() \
        and rows.untyped_storage().data_ptr() == buf.untyped_storage().data_ptr()
    assert rows[:, 0].tolist() == [float(pos), float(pos + 1)]
    assert float(buf[2, 0]) == float(pos + 2), "the padding row is still in the graph's rows"


def test_the_buffers_a_replay_writes_live_as_long_as_the_graph():
    """A graph-pool block returns to the allocator the moment the last reference to it drops,
    and the next replay would then write memory somebody else was handed. So every buffer the
    replay writes -- logits **and** hidden rows -- is pinned by the model for the life of the
    graph, and the address a caller was given never changes."""
    m = StubGemma()
    _prep(m, _ids())
    m.verify([7, 8])
    out, hid = m._vgraph_out[2], m._vgraph_hidden[2]
    for _ in range(4):                                  # more blocks, and the allocator busy
        m.verify([7, 8])
        m.rollback(m.n_past - 1)                        # one row accepted: a row further on
        junk = [torch.randn(96, 96) for _ in range(8)]
        del junk
        gc.collect()
    assert m._vgraph_out[2] is out and m._vgraph_hidden[2] is hid
    assert m.last_hidden.untyped_storage().data_ptr() == hid.untyped_storage().data_ptr()
    assert m.last_hidden.data_ptr() == hid.data_ptr()


# ---- what the capture owes the cache ----

@pytest.mark.parametrize("pos0,T", [(12, 2), (12, 3), (WINDOW - 1, 3), (WINDOW - 2, 3),
                                    (WINDOW, 2)])
def test_the_capture_saves_and_gives_back_every_row_the_warmup_touches(pos0, T):
    m = StubGemma()
    _arm(m, pos0, [3, 4, 5][:T])
    before = [(k.clone(), v.clone()) for k, v in m.cache]
    state = m._verify_save(T)
    m._run_body(T)                                     # two of these are the warm-up
    assert any(not torch.equal(m.cache[il][0], before[il][0]) for il in range(3)), \
        "the body really moves the cache: the save has something to do"
    m._verify_restore(state)
    for il in range(len(m.layers)):
        assert torch.equal(m.cache[il][0], before[il][0]), (pos0, T, il)
        assert torch.equal(m.cache[il][1], before[il][1]), (pos0, T, il)


def test_the_saved_rows_are_the_ones_the_block_is_about_to_lose():
    m = StubGemma()
    _arm(m, WINDOW - 1, [3, 4, 5])                     # the ring wraps inside the block
    T = 3
    assert [s.tolist() for s in m._verify_slots(m.n_past, T)] == [[7, 0, 1], [7, 8, 9]]
    slots, saved = m._verify_save(T)
    m._run_body(T)
    for il, L in enumerate(m.layers):
        if not L.swa:
            continue
        assert torch.equal(saved[il][1], m._vsav_k[il][:, :T]), il
        assert torch.equal(saved[il][2], m._vsav_v[il][:, :T]), il


# ---- the capture sequence, read off the source (capturing needs the GPUs) ----

def _fn(name):
    return next(n for n in ast.walk(ast.parse(MODEL_SRC.read_text(encoding="utf-8")))
                if isinstance(n, ast.FunctionDef) and n.name == name)


def _calls(node, name):
    return [n.lineno for n in ast.walk(node) if isinstance(n, ast.Call)
            and (getattr(n.func, "id", None) == name or getattr(n.func, "attr", None) == name)]


def test_the_capture_warms_up_on_a_side_stream_between_save_and_restore():
    cap = _fn("_capture_verify")
    save, restore = _calls(cap, "_verify_save"), _calls(cap, "_verify_restore")
    stream, sync, graph = _calls(cap, "Stream"), _calls(cap, "synchronize"), _calls(cap, "XPUGraph")
    assert save and restore and save[0] < min(stream + graph) < restore[0], \
        "save before the warm-up, restore after the capture: the warm-up runs real steps"
    assert stream and sync, "warm up on a side stream and join it, like `_capture`"
    warm = [n for n in ast.walk(cap) if isinstance(n, ast.For) and _calls(n, "_verify_body")]
    assert warm and min(n.lineno for n in warm) < restore[0], \
        "a loop of warm-up passes before the capture: Triton compiles, the pools fill"


def test_the_tables_are_filled_inside_the_body():
    body = _fn("_verify_body")
    fill, attn = _calls(body, "_fill_vtables"), _calls(body, "attn_verify")
    assert fill and attn and max(fill) < min(attn), \
        "the tables must be rebuilt inside the graph, before the attention reads them"


def test_verify_is_captured_at_the_s29_widths_only():
    assert Gemma4.verify_graph_ts == (2, 3) and len(Gemma4.verify_graph_ts) <= 2, \
        "S29 chose T = 2 with T = 3 as the alternative: at most two graphs"


# ---- the transport buffers must be final before a graph records their address ----

class _GatherTP:
    """A `TP` stand-in that records the messages it is asked to move (shape and dtype: the
    transport keeps one buffer per purpose **and dtype**, so both say which buffer grows)."""

    def __init__(self, world=2):
        self.world, self.device, self.msgs = world, "cpu", []

    def all_gather(self, t):
        self.msgs.append((tuple(t.shape), t.dtype))
        return t


class _GatherModel:
    """Only what `_prewarm_spec_gather` reads: the shard of the head it owns and the widest
    block `verify` can send. 262144 / 2 is the Gemma-4 row count of one rank."""

    spec_max = 8
    v0, v1 = 0, 131072
    _prewarm_spec_gather = Gemma4._prewarm_spec_gather

    def __init__(self, world=2):
        self.tp = _GatherTP(world)
        self._sgather = False


def test_the_first_capture_sizes_the_transport_for_the_widest_block():
    """A graph records the address of the collective buffers it was captured with, and
    `parallel.TP._buf` hands out a **new** tensor when a bigger message arrives: a graph
    captured before that reads memory that is gone. So the widest gather of the model --
    the head of a `spec_max`-wide block, which `--spec-k 7` (S33) will send -- has to be
    taken once, before the first capture, not left to the first 8-row block."""
    m = _GatherModel()
    m._prewarm_spec_gather()
    assert m.tp.msgs == [((8, 131072), torch.float32)], "spec_max rows of this rank's head"
    assert m._sgather


def test_that_gather_is_taken_once_and_never_with_one_gpu():
    once = _GatherModel()
    once._prewarm_spec_gather()
    once._prewarm_spec_gather()
    assert once.tp.msgs == [((8, 131072), torch.float32)], "a second call gathers nothing"
    solo = _GatherModel(world=1)
    solo._prewarm_spec_gather()
    assert solo.tp.msgs == [], "with world 1 `all_gather` returns its argument: no buffer"


def test_both_captures_take_the_gather_before_the_graph():
    for name in ("_capture", "_capture_verify"):
        cap = _fn(name)
        pre, graph = _calls(cap, "_prewarm_spec_gather"), _calls(cap, "XPUGraph")
        assert pre and graph and max(pre) < min(graph), \
            f"{name}: the buffers must be final before a graph records their address"


def test_the_flag_starts_unset():
    assert "_sgather = False" in ast.unparse(_fn("_init_verify")), \
        "the flag is born with the verify buffers, so the first capture may still gather"


# ---- the references a capture owes the rows it leaves behind (job S32-1) ----

def _writes(name, target):
    """`{value: lineno}` of every plain `target = value` in a function of the model."""
    return {ast.unparse(n.value): n.lineno for n in ast.walk(_fn(name))
            if isinstance(n, ast.Assign)
            and any(ast.unparse(t) == target for t in n.targets)}


def test_a_capture_keeps_a_reference_to_the_rows_it_leaves():
    """Python runs while a capture is recorded, so the hidden rows the body names are memory of
    the graph's pool: dropped, the allocator takes the block back and the next replay writes
    what it has meanwhile handed to somebody else. `_graph_out` was always pinned; the rows
    were not, and that is the difference between the logits of job S32-1 (bit-exact) and its
    `last_hidden` (off by ~1e2)."""
    for name, pin in (("_capture_verify", "self._vgraph_hidden[T]"),
                      ("_capture", "self._graph_hidden")):
        assert list(_writes(name, pin)) == ["self.last_hidden"], \
            f"{name}: pin the rows the capture named, exactly as it pins the logits"
    assert "_vgraph_hidden: dict = {}" in ast.unparse(_fn("_init_verify")), \
        "one reference per captured width, born with the verify buffers"


def test_the_replay_paths_point_last_hidden_at_their_own_graph():
    """A replay runs no Python, so the public attribute of C11 has to be re-pointed by the call
    that replayed, at the buffer **that** graph writes -- and before the padding cuts the rows,
    which has to slice the fresh ones."""
    v = _writes("verify", "self.last_hidden")
    assert "self._vgraph_hidden[tg]" in v, "the rows of the graph that just replayed"
    assert "self.last_hidden[:T]" in v, "and the rows of the block only, as everywhere else"
    assert v["self._vgraph_hidden[tg]"] < v["self.last_hidden[:T]"], \
        "re-point first: the padding slice must cut the graph's rows, not the stale ones"
    assert list(_writes("decode", "self.last_hidden")) == ["self._graph_hidden"], \
        "the same rule on the decode path, where `_capture` pins the [1, D] of C11"
