"""The S31 GPU worker driven on the CPU against a fake model, so the job cannot die on the
control flow (`battery`, `same_state`, `chaos`, `cache_probe` are ~200 lines that otherwise
only ever run on the two GPUs, once per window).

The fake writes the KV rows where the real one does (`p % window` for a sliding layer, `p`
for a full one, `kv_key_pos`), saves what a `verify` overwrites and gives it back on
`rollback` with the same `ring_restore` the model uses, so the worker's cache probe sees a
ring that behaves. Its logits are a function of the cache itself -- read back from the full
layer, the only one that records the whole context -- which is what makes the checks
decidable here: replaying the kept tokens must give the same logits as the speculative
state (and the probe must catch a row restored from the wrong slot, the case planted below).
What it cannot do is *amplify*: it has no attention, so `DRIFT` and `CHAOS` measure nothing
beyond the flow. Importing the worker needs no GPU.
"""
import ast
import importlib.util
import pathlib
import random
import shutil
import subprocess

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "gemma_verify_worker", ROOT / "tests" / "gpu" / "_gemma_verify_worker.py")
w = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(w)

from pynference.kernels import kv_key_pos          # noqa: E402
from pynference.models.gemma4 import ring_restore  # noqa: E402

WINDOW, MAX_CTX, N_V = 8, 128, 16                  # the ring is crossed by the rounds
FULL = 2                                            # the one full layer of the three


class _Cfg:
    window = WINDOW


class _Layer:
    def __init__(self, swa):
        self.swa = swa


class FakeGemma:
    """Sliding layers 0 and 1 (ring of `WINDOW`), full layer `FULL` (`MAX_CTX` slots), one
    KV head of 4 dims. The K row of position `p`, token `t`, layer `il` is the constant
    `t + 0.25 * il + 0.0625 * (p % 4)`: distinct per (token, position), fp16-exact, and
    identical whether `decode` or `verify` wrote it."""

    spec_max = 8
    max_ctx = MAX_CTX
    cfg = _Cfg()
    tp = type("TP", (), {"device": "cpu"})()

    def __init__(self):
        self.layers = [_Layer(True), _Layer(True), _Layer(False)]
        self.verify_calls = 0
        self.reset()

    def reset(self):
        self.n_past = 0
        self._vmark = None
        self.cache = []
        for L in self.layers:
            n = WINDOW if L.swa else MAX_CTX
            k = torch.zeros(1, n, 4, dtype=torch.float16)
            self.cache.append((k, torch.zeros_like(k)))

    @staticmethod
    def _row(tok, pos, il):
        return float(tok) + 0.25 * il + 0.0625 * (pos % 4)

    def _write(self, pos, tok):
        for il, L in enumerate(self.layers):
            n = WINDOW if L.swa else MAX_CTX
            v = self._row(tok, pos, il)
            self.cache[il][0][:, pos % n] = v
            self.cache[il][1][:, pos % n] = v + 1.0

    def _token_at(self, p):
        """The token of position `p`, read back out of the full cache: slot `p` holds it
        forever, so the full layer is the record of the context (the ring keeps only the
        last `WINDOW`, and a rejected row sits in both until something overwrites it)."""
        v = float(self.cache[FULL][0][0, p, 0])
        return round(v - 0.25 * FULL - 0.0625 * (p % 4))

    def context(self, n=None):
        return [self._token_at(p) for p in range(self.n_past if n is None else n)]

    def _logits(self, ctx):
        """A deterministic function of the context only: the greedy token walks the context,
        so a 32-step run visits 32 different rows, always with a clear winner (no near tie
        that could excuse something the fake did wrong)."""
        out = torch.zeros(N_V)
        out[(sum(ctx) * 7 + len(ctx)) % N_V] = 30.0
        out[(sum(ctx) * 7 + len(ctx) + 5) % N_V] = 20.0
        return out

    def forward(self, tokens, chunk: int = 512, all_logits: bool = False):
        for i, t in enumerate(tokens):
            self._write(self.n_past + i, t)
        self.n_past += len(tokens)
        self._vmark = None
        return self._logits(self.context())

    def decode(self, token):
        self._write(self.n_past, token)
        self.n_past += 1
        return self._logits(self.context())

    def verify(self, tokens):
        T = len(tokens)
        assert 2 <= T <= self.spec_max and self.n_past + T <= self.max_ctx, (T, self.n_past)
        pos0 = self.n_past
        self.verify_calls += 1
        self._save = []
        for il, L in enumerate(self.layers):
            if not L.swa:
                self._save.append(None)
                continue
            slots = [(pos0 + i) % WINDOW for i in range(T)]
            self._save.append((self.cache[il][0][:, slots].clone(),
                               self.cache[il][1][:, slots].clone()))
        for i, t in enumerate(tokens):
            self._write(pos0 + i, t)
        # row i is what the model sees after `ids` + the first i+1 rows, and `attn_verify`
        # really reads only those: `pos >= key_pos` keeps the rows ahead of it out
        lg = torch.stack([self._logits(self.context(pos0 + i + 1)) for i in range(T)])
        self.n_past = pos0 + T
        self._vmark = (pos0, T)
        return lg

    def rollback(self, n):
        pos0, T = self._vmark
        assert self.n_past == pos0 + T and pos0 + 1 <= n <= pos0 + T, (n, pos0, T)
        if n < pos0 + T:
            for il, L in enumerate(self.layers):
                if not L.swa:
                    continue
                ks, vs = self._save[il]
                for j, (a, b, s) in enumerate(ring_restore(pos0, n - pos0, T, WINDOW)):
                    self.cache[il][0][:, a:b] = ks[:, s:s + b - a]
                    self.cache[il][1][:, a:b] = vs[:, s:s + b - a]
        self.n_past = n
        self._vmark = None


def _ids(n=12):
    return [(i * 3 + 5) % 9 + 1 for i in range(n)]            # small tokens, no zeros


def _say():
    lines = []
    return (lambda *a, **k: lines.append(" ".join(str(x) for x in a))), lines


def test_the_fake_ring_restores_what_a_rollback_rejects():
    """Before the worker can be trusted to tell a wrong row from noise, the fake has to be
    a ring that behaves: after `verify` + `rollback`, every slot must hold the row of the
    position `kv_key_pos` gives it, which the full layer records independently."""
    m = FakeGemma()
    rows = [7, 4, 9, 6, 5, 3, 2, 8]
    for keep in (1, 3, 8):
        m.reset()
        ids = _ids(12)
        m.forward(ids)
        pos0 = m.n_past
        m.verify(rows)
        m.rollback(pos0 + keep)
        assert m.n_past == pos0 + keep
        kp = kv_key_pos(m.n_past, WINDOW, WINDOW, "cpu", dtype=torch.int64)
        touched = 0
        for j in range(WINDOW):                                  # every slot, in place
            pos = int(kp[j])
            assert 0 <= pos < m.n_past                           # the ring is full
            assert float(m.cache[0][0][0, j, 0]) == FakeGemma._row(m._token_at(pos), pos, 0)
            touched += 1 if pos >= pos0 else 0                   # kept rows are the verify's
        assert touched == keep
        assert m._token_at(pos0) == rows[0]                      # row 0 always survives


def test_battery_passes_a_worker_shaped_model_and_reads_the_same_lines():
    m = FakeGemma()
    say, lines = _say()
    assert w.battery(m, _ids(12), 3, False, say) is True, "\n".join(lines)
    for tag in ("RES ", "CURVE ", "TEXT ", "CACHE ", "PRE ", "SAME "):
        assert any(l.startswith(tag) for l in lines), (tag, lines)
    res = next(l for l in lines if l.startswith("RES "))
    assert "steps_cmp=32" in res and "steps_out=0" in res and res.endswith("OK")
    assert "drift=0.00e+00" in res                                # same tokens, same state
    assert next(l for l in lines if l.startswith("SAME ")).endswith("OK")
    assert "identical" in next(l for l in lines if l.startswith("TEXT "))
    assert "clean=0.0e+00/0" in next(l for l in lines if l.startswith("CACHE "))
    assert m.verify_calls > 3                                      # the rounds really ran


def _state_the_probe_compares():
    """The pair of states the probe is given in production: a context of `L0` + 3 tokens
    whose last three rows were written by the other path, and the host copy of the cache the
    `verify` rounds left (`snap`) -- the same number of tokens on both sides, which is what
    makes a difference in the grown group rounding rather than a whole row."""
    m = FakeGemma()
    ids = _ids(12)
    m.forward(ids)
    L0 = m.n_past
    for t in (3, 5, 7):                                          # the rows a verify kept
        m.decode(t)
    assert m.n_past == L0 + 3
    snap = [(k.clone(), v.clone()) for k, v in m.cache]
    return m, snap, L0


def test_the_probe_finds_a_row_restored_from_the_wrong_slot():
    """A `rollback` that drops a row leaves it in a slot that is read again as the older
    position: the clean group is the one that must catch it, because no `verify` ever
    touched those slots -- so any difference there is an error, not rounding."""
    m, snap, L0 = _state_the_probe_compares()
    assert int(w.slot_groups(m.n_past, WINDOW, WINDOW, L0, "cpu")[0].sum()) == WINDOW - 3
    snap[0][0][:, 3] += 0.5                                       # the state the rounds "left"
    probe = w.cache_probe(m, snap, m.n_past, L0)
    assert probe["clean_abs"] == pytest.approx(0.5) and probe["clean_nz"] == 1
    assert probe["clean_ulp"] > 100                               # ~100 fp16 steps: a row
    assert probe["clean_abs"] > w.CACHE_LIM                       # what `battery` gates on
    assert probe["grown_abs"] == 0.0 and probe["grown_nz"] == 0   # nothing else moved


def test_the_probe_measures_the_rounding_of_a_verify_written_slot():
    """The grown group holds a row the `verify` wrote and `decode` rewrote: reading it back
    is expected to move by a couple of fp16 steps (that is what job S31-4 measured, 7.8e-3
    on rows of ~4), and `ulp_stats` has to say so in steps, not in absolute values."""
    m, snap, L0 = _state_the_probe_compares()
    slot = L0 + 1                                                 # full layer: slot == position
    ulp = w.fp16_ulp(FakeGemma._row(5, slot, FULL))
    snap[FULL][0][:, slot] += 2 * ulp                             # two roundings, one value
    probe = w.cache_probe(m, snap, m.n_past, L0)
    assert probe["grown_abs"] == pytest.approx(2 * ulp, rel=1e-3) and probe["grown_nz"] == 1
    assert probe["grown_ulp"] == pytest.approx(2.0, rel=1e-3)     # exactly two fp16 steps
    assert probe["grown_rel"] < 1e-2                              # small next to the values
    assert probe["grown_rel"] <= w.GROWN_REL_LIM                  # what `battery` gates on
    assert probe["grown_ulp"] <= w.GROWN_ULP_LIM
    assert probe["clean_abs"] == 0.0


def test_the_grown_gate_is_on_the_slot_scale_not_absolute():
    """The absolute limit S31-5..S31-10 gated `grown` on (5e-2) failed len 500/1020/1023 of
    job S31-11 on slots of magnitude ~16 sitting at 1.1e-2 relative and 23 fp16 steps: two
    paths that keep walking after they part, not a wrong row. An fp16 step of ~16 is four
    steps of ~4, so no absolute number separates that from a row out of place, which is
    O(1) relative and hundreds of steps. Both ends are seeded here at the magnitude the real
    K rows have, because this is the one decision in the job that turns it red or green."""
    m, snap, L0 = _state_the_probe_compares()
    slot, big = L0 + 1, 16.25                     # 16.25 and 16.625 are fp16-exact
    m.cache[FULL][0][:, slot] = big               # the rounds and the replay agree on it
    snap = [(k.clone(), v.clone()) for k, v in m.cache]
    assert w.cache_probe(m, snap, m.n_past, L0)["grown_abs"] == 0.0
    step = w.fp16_ulp(big)
    snap[FULL][0][:, slot] += 24 * step           # what 20 rounds of roundings cost
    probe = w.cache_probe(m, snap, m.n_past, L0)
    assert probe["grown_abs"] == pytest.approx(24 * step)
    assert probe["grown_abs"] > 5e-2                              # the old gate: gross error
    assert probe["grown_ulp"] == pytest.approx(24.0, rel=1e-3)    # the real cost, in steps
    assert probe["grown_ulp"] <= w.GROWN_ULP_LIM
    assert 1e-2 < probe["grown_rel"] < 3e-2                       # S31-11: 8.8e-4..1.1e-2
    assert probe["grown_rel"] <= w.GROWN_REL_LIM
    snap[FULL][0][:, slot] = FakeGemma._row(3, slot, FULL)        # a row out of place
    probe = w.cache_probe(m, snap, m.n_past, L0)
    assert probe["grown_ulp"] > w.GROWN_ULP_LIM and probe["grown_rel"] > 0.5


def test_a_tripped_cache_gate_never_hides_the_clause_one_verdict(monkeypatch):
    """`SAME` is the C12 clause-1 verdict, so no other gate may skip it: job S31-11 wrote
    the return of `battery` as an `and` chain and printed no `SAME` line for len 500/1020/
    1023 -- the two lengths that cross the 1024-slot ring among them."""
    monkeypatch.setattr(w, "GROWN_REL_LIM", -1.0)                 # no grown group can pass
    m = FakeGemma()
    say, lines = _say()
    assert w.battery(m, _ids(12), 3, False, say) is False
    assert any(l.startswith("SAME ") and l.endswith("OK") for l in lines), lines
    assert any(l.startswith("CACHE ") and l.endswith("FAIL") for l in lines), lines


class _TP2:
    """A two-rank `TP` for the CPU. `pynference.parallel.all_gather` concatenates the ranks
    on the last dimension, so the far shard is just the second row of the message. The KV
    heads are split across the ranks, which is what makes this class worth having: the slots
    `cache_probe` measures are one rank's shard, and no CPU test could speak for the other
    one until S31-12 came back with `ALL OK` from rank 0 and exit 1 from rank 1."""
    device, world, rank = "cpu", 2, 0

    def __init__(self, far):
        self.far = torch.tensor(far, dtype=torch.float32)

    def all_gather(self, t):
        return torch.cat([t.view(1, -1), self.far.view(1, -1)], dim=0).reshape(-1)


def _probe(**over):
    """A `cache_probe` reading with nothing in it but the values a test names."""
    p = {f"{g}_{t}": 0.0 for g in ("clean", "grown") for t in ("abs", "rel", "ulp")}
    p.update({f"{g}_nz": 0.0 for g in ("clean", "grown")})
    p.update(over)
    return p


def _row_of(p):
    return [p[k] for k in w.CACHE_KEYS]


def test_the_cache_gate_is_the_worst_reading_over_every_shard():
    """One bad slot on any shard is a C12 violation, so the gate takes the maxima of the
    abs/rel/ulp columns and the sums of the counts -- and the rows come back with it, because
    a red line that cannot say *which* shard it came from is the S31-12 situation again.
    With one rank (the `tp` of `FakeGemma`, which has no `world`) this is the local reading,
    which is what every earlier CPU test of `battery` was written against."""
    mine = _probe(grown_abs=1e-3, grown_rel=1e-3, grown_ulp=2.0, grown_nz=3)
    far = _probe(clean_abs=0.5, clean_rel=0.5, clean_ulp=120.0, clean_nz=1,
                 grown_abs=4e-2, grown_rel=9e-3, grown_ulp=40.0, grown_nz=5)
    agg, rows = w.cache_world(mine, _TP2(_row_of(far)))
    assert rows.shape == (2, len(w.CACHE_KEYS)), rows.shape
    assert agg["clean_abs"] == pytest.approx(0.5) and agg["clean_nz"] == 1   # not mine's 0
    assert agg["grown_abs"] == pytest.approx(4e-2) and agg["grown_ulp"] == 40.0
    assert agg["grown_rel"] == pytest.approx(9e-3)
    assert agg["grown_nz"] == 3 + 5                                # counts add, errors do not
    agg1, rows1 = w.cache_world(mine, FakeGemma.tp)
    assert rows1.shape == (1, len(w.CACHE_KEYS)) and agg1["grown_abs"] == pytest.approx(1e-3)


def test_a_violation_on_the_far_shard_fails_the_battery_and_the_log_names_the_shard():
    """The failure this guards: rank 0's shard was clean at all seven lengths, and whatever
    rank 1's shard did was only visible as an exit code nobody could read. Aggregated, the
    far shard's `clean=0.5` turns the `CACHE` and `RES` lines red -- while `SAME` still
    prints, since clause 1 is another rank's verdict to lose (`test_a_tripped_cache_gate_...`)
    -- and `CACHE-ROWS` puts both shards on paper, so the reading says which one."""
    m = FakeGemma()
    bad = _probe(clean_abs=0.5, clean_rel=0.1, clean_ulp=120.0, clean_nz=1)
    m.tp = _TP2(_row_of(bad))
    say, lines = _say()
    assert w.battery(m, _ids(12), 3, False, say) is False, "\n".join(lines)
    cache = next(l for l in lines if l.startswith("CACHE "))
    assert cache.endswith("FAIL") and "clean=5.0e-01/1" in cache, cache
    assert "max over 2 cache shards" in cache, cache
    rows = next(l for l in lines if l.startswith("CACHE-ROWS "))
    assert "r0 clean=0.0e+00/0" in rows and "r1 clean=5.0e-01/1" in rows, rows
    assert next(l for l in lines if l.startswith("RES ")).endswith("FAIL")
    assert any(l.startswith("SAME ") and l.endswith("OK") for l in lines), lines


def test_a_red_battery_is_reported_by_every_rank_and_not_only_the_main_one():
    """`say` is a no-op on a non-main rank, so a `say`-only explanation of the `SystemExit`
    leaves `torchrun` with `exitcode 1` and `error_file: <N/A>` for the rank that failed --
    which is all S31-12's log had to say about rank 1. The line before the raise goes to
    `print`, which every rank writes into the same log."""
    node = next(n for n in ast.walk(_fn("main")) if isinstance(n, ast.If)
                and any(isinstance(x, ast.Raise) for x in ast.walk(n)))
    calls = {getattr(c.func, "attr", None) or getattr(c.func, "id", None)
             for c in ast.walk(node) if isinstance(c, ast.Call)}
    assert "print" in calls and "say" not in calls, \
        f"the failing rank must print itself, not through `say`: {sorted(calls)}"


def test_same_state_compares_the_rows_of_a_verify_with_the_same_decodes():
    m = FakeGemma()
    say, lines = _say()
    assert w.same_state(m, _ids(12), _ids(30), random.Random(1), say) is True
    line = next(l for l in lines if l.startswith("SAME "))
    assert "pure=0.00e+00" in line and "cont=0.00e+00" in line and line.endswith("OK")
    assert m.verify_calls == len(w.T_SAME)                         # one block per T
    assert m.n_past == 12 + max(w.T_SAME)                          # the chain really ran


def test_chaos_replays_bit_for_bit_and_only_moves_one_element():
    """`CHAOS` is the amplification measurement; here only its plumbing is testable -- the
    fake has no attention, so its logits read the full cache and one ulp of a ring row moves
    nothing (`d` must be 0, and that is a property of the fake, not a promise)."""
    m = FakeGemma()
    m.forward(_ids(12))
    n_past = m.n_past
    snap = [(k.clone(), v.clone()) for k, v in m.cache]
    d, rep, step, ref = w.chaos(m, snap, n_past, start=1, layer=0)
    assert rep == 0.0                                              # a restored cache replays
    assert d == 0.0
    assert step == w.fp16_ulp(ref) and step > 0                    # exactly one ulp was moved
    assert float(snap[0][0][0, (n_past - 3) % WINDOW, 0]) == ref   # the value is still there


def _fn(name):
    src = (ROOT / "tests" / "gpu" / "_gemma_verify_worker.py").read_text(encoding="utf-8")
    return next(n for n in ast.parse(src).body
                if isinstance(n, ast.FunctionDef) and n.name == name)


def _calls(node, name):
    """The lines where `name(...)` is called inside `node`, plain or as an attribute."""
    return [n.lineno for n in ast.walk(node) if isinstance(n, ast.Call)
            and (getattr(n.func, "id", None) == name or getattr(n.func, "attr", None) == name)]


def test_the_worker_is_a_script_that_torchrun_can_run():
    """Job S31-5 lost a whole window this way: restructuring the worker dropped the
    `if __name__ == "__main__"` call, so `torchrun` imported the file, defined everything
    and exited **0** after two seconds -- an empty log, and `pytest tests/gpu` red on
    `assert "RES len="`. Importing the module (what every test here does) cannot see that,
    so the entry point is read off the syntax tree: exactly one top-level guard on
    `__name__ == "__main__"`, and it calls `main`."""
    src = (ROOT / "tests" / "gpu" / "_gemma_verify_worker.py").read_text(encoding="utf-8")
    guards = [n for n in ast.parse(src).body
              if isinstance(n, ast.If) and isinstance(n.test, ast.Compare)
              and isinstance(n.test.left, ast.Name) and n.test.left.id == "__name__"]
    assert len(guards) == 1, "the worker needs one top-level __main__ guard"
    called = {n.func.id for n in ast.walk(guards[0])
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert "main" in called, "the __main__ guard must call main()"


def test_the_watchdog_is_a_c_timer_armed_once_per_phase():
    """Job S31-6 lost a window to a collective that never returned: 24 minutes of silence,
    then the job's own `timeout` and a bare "Received 15 death signal" -- no stack, no
    length, nothing to read. `arm` is the defence, and only the C-level faulthandler timer
    counts: it runs on a thread of its own, so it fires even with the main thread blocked
    inside a backend call, and it exits (verified: it prints `Timeout (h:mm:ss)!`, the
    stacks of every thread, and exits 1). A Python `threading.Timer` would be at the mercy
    of the GIL, i.e. of the very call that is stuck."""
    assert _calls(_fn("arm"), "dump_traceback_later"), \
        "the watchdog must be faulthandler's C timer, not a Python thread"
    m = _fn("main")
    assert len(_calls(m, "arm")) >= 3, "arm the watchdog per phase: load, timings, lengths"
    assert _calls(m, "cancel_dump_traceback_later"), "no timer may outlive the report"
    assert _calls(m, "register"), "a SIGTERM from the job's timeout must also dump"


def test_nothing_touches_the_device_before_the_weights_load():
    """No device call before `load_model`, and none of the old warm-up may come back.
    S31-7 put a `tp.barrier()` there, S31-9 replaced it with `all_reduce`/`all_gather` +
    `torch.xpu.synchronize`: both died on rank1 with `UR_RESULT_ERROR_DEVICE_LOST` about 20 s
    after the ranks came up, with the weights still to load (and in S31-9 the handler meant
    to make the failure non-fatal raised itself, on `empty_cache`, so the "safe" warm-up
    killed the run anyway). In that same window the canary and the 256 two-rank tests were
    green -- every collective taken **after** the load was healthy, and the only processes
    that died were the two that talked before it -- while S31-3, with no warm-up at all, ran
    the whole 7-length battery in 60 s. The loader's blocks are still handed back, but after
    the load, where the defences have never cost a window."""
    m = _fn("main")
    load = _calls(m, "load_model")
    assert load, "main must load the model"
    banned = {"warm_collectives", "barrier", "all_reduce", "all_gather", "synchronize",
              "empty_cache", "empty", "zeros", "ones", "full", "randn", "to"}
    early = [f"{getattr(n.func, 'attr', None) or getattr(n.func, 'id', None)}:{n.lineno}"
             for n in ast.walk(m) if isinstance(n, ast.Call)
             and (getattr(n.func, "attr", None) in banned
                  or getattr(n.func, "id", None) in banned)
             and n.lineno < min(load)]
    assert not early, f"no device call before load_model (S31-7/S31-9): {early}"
    cache = _calls(m, "empty_cache")
    assert cache and min(cache) > min(load), \
        "give the loader's blocks back before the first step: after the load, never before"


def test_the_battery_never_calls_the_device_barrier():
    """Job S31-7 lost the window to `tp.barrier()` (a `dist.barrier()` on the xccl group):
    `UR_RESULT_ERROR_DEVICE_LOST` in 22 of 23 attempts and in the short battery too, while
    the `all_reduce`/`all_gather` right before it passed. Nothing else in the codebase ever
    barriers that group -- `TP.barrier` has no other caller in `pynference/` or `tests/` --
    so this harness is the only thing that can hit it, and a GPU job is far too expensive a
    place to discover it. `synchronize` is enough: both ranks run the same sequence."""
    for name in ("same_state", "battery", "timings", "main"):
        assert not _calls(_fn(name), "barrier"), f"{name} must not call tp.barrier()"


def test_the_prewarm_sizes_the_transport_buffers_after_the_load():
    """Jobs S31-2, S31-4 and S31-10 all died on the first `verify` head gather: `TP._buf`
    reallocates when a message bigger than the 1<<20 it starts at arrives, and the gather of
    T rows of the head (T >= 5) is that message while `decode`'s single row is not -- so the
    first wide round of the battery is where a buffer grows on a device already holding 60 GB
    of weights, the case `parallel.py`'s own comment marks `UR_RESULT_ERROR_OUT_OF_RESOURCES`.
    Sizing that room is a `parallel.py` change (outside S31's perimeter, see the report), so
    the harness takes it instead: one real `verify` at the widest T, after the load, before
    any measurement. Two conditions the last windows taught: it must not be **before** the
    load (S31-7/S31-9), and its handler must not touch the device (S31-9's `except` raised on
    its own `empty_cache` and killed a run meant to survive the failure)."""
    pre = _fn("prewarm_verify_buffers")
    assert _calls(pre, "verify"), "the prewarm must send the real verify message"
    banned = {"synchronize", "empty_cache", "empty", "zeros", "ones", "full", "randn", "to",
              "barrier", "all_gather", "all_reduce"}
    handlers = [n for n in ast.walk(pre) if isinstance(n, ast.ExceptHandler)]
    assert handlers, "a failed prewarm must leave the battery running, not die"
    in_handler = [f"{getattr(n.func, 'attr', None) or getattr(n.func, 'id', None)}"
                  for h in handlers for n in ast.walk(h)
                  if isinstance(n, ast.Call)
                  and (getattr(n.func, "attr", None) in banned
                       or getattr(n.func, "id", None) in banned)]
    assert not in_handler, f"the handler must not touch the device (S31-9): {in_handler}"
    m = _fn("main")
    load = min(_calls(m, "load_model"))
    pre_ = min(_calls(m, "prewarm_verify_buffers"))
    bat = min(_calls(m, "battery"))
    assert load < pre_ < bat, "prewarm after the weights and before the first length"
    assert not ({"warm_collectives", "barrier"} & {
        getattr(n.func, "attr", None) or getattr(n.func, "id", None)
        for n in ast.walk(m) if isinstance(n, ast.Call)}), "the old warm-up must not come back"


BUDGET = ROOT / "tests" / "gpu" / "_gemma_verify_budget.sh"


def _sh(line):
    """Run a line of the job scripts' bash (they run on the PC, so the arithmetic the rerun
    loop uses is testable here). Sourcing the helper must define it and do nothing else."""
    if shutil.which("bash") is None:
        pytest.skip("no bash on this machine")
    p = subprocess.run(["bash", "-c", f'. "{BUDGET}"; {line}'],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return p.stdout.strip()


def test_the_rerun_budget_is_estimated_from_what_the_last_attempt_did():
    """Job S31-9 wasted a whole window on its own rerun guard: an attempt died in **23 s**
    (a collective, before the load), and the guard still costed a rerun of the seven
    lengths as `load + one watchdog phase each` (120 + 480*7 = 3480 s), compared that with
    the 3277 s left, and gave up on the reruns -- with three reruns and 55 minutes unused.
    A cost estimate has to look at the attempt that just died."""
    assert _sh("echo ok") == "ok", "sourcing the helper must not run anything"
    died = int(_sh("rerun_seconds 7 0 23"))          # nothing measured, died at once
    assert 0 < died <= 400, died
    assert _sh(f"fits 3277 {died} && echo yes || echo no") == "yes", \
        "a rerun of the same lengths must be tried after an attempt that died at once"
    # a normal resume: 2 lengths left, the last attempt worked for 900 s -> one phase each
    assert int(_sh("rerun_seconds 2 5 900")) == 120 + 480 * 2
    # and when it genuinely does not fit the loop stops: the canary (~2 min) and
    # `pytest tests/gpu` (~5 min) need the rest of the window (2.9 wants both on record)
    assert _sh("fits 1500 1080 && echo yes || echo no") == "no"
    assert _sh("fits 1980 1080 && echo yes || echo no") == "yes"   # the boundary exactly


def test_the_newest_battery_job_uses_the_budget_helper():
    """The helper only saves a window if the job calls it: a job that re-invents the
    arithmetic in place brings S31-9's dead 55 minutes back, and no test would notice."""
    jobs = sorted((ROOT / "docs" / "plans" / "pynference" / "jobs").glob("S31-*.sh"),
                  key=lambda p: int(p.stem.split("-")[1]))
    assert jobs, "the S31 job scripts are gone"
    src = jobs[-1].read_text(encoding="utf-8")
    if "rerun" in src:
        assert "_gemma_verify_budget.sh" in src, "the job must source the budget helper"
        assert "rerun_seconds" in src and "fits " in src, "the job must use both functions"


def test_the_newest_battery_job_counts_the_clause_one_verdict():
    """S31-11 reported "7 of 7 lengths reported" and still left clause 1 unanswered at three
    of them, and nothing in the job's own summary said so: it counted `RES` lines, the one
    line that always prints. A window that reads as a complete run must show the verdict it
    actually measured, so the newest script prints the `SAME` count next to the `RES` one and
    looks for the `ALL OK` line the worker only prints when every gate held."""
    jobs = sorted((ROOT / "docs" / "plans" / "pynference" / "jobs").glob("S31-*.sh"),
                  key=lambda p: int(p.stem.split("-")[1]))
    src = jobs[-1].read_text(encoding="utf-8")
    assert "'^SAME '" in src and "of 7 lengths" in src, "the job must count SAME per length"
    assert "'^ALL OK'" in src, "the job must say whether every gate held"


def test_the_newest_battery_job_fails_on_a_verdict_and_prints_both_shards():
    """S31-12 was a **red** window that wrote `job_rc=0`: its only failure condition was
    "a length with no `RES` line", so an attempt whose gates failed -- rank 1 exiting 1 while
    rank 0 printed `ALL OK` -- passed for a complete green run. The newest script also fails
    on a `FAIL` on any line the gates print and on no `ALL OK` at all, and it puts the
    per-shard cache rows in the log, which no job of this section has ever printed."""
    jobs = sorted((ROOT / "docs" / "plans" / "pynference" / "jobs").glob("S31-*.sh"),
                  key=lambda p: int(p.stem.split("-")[1]))
    src = jobs[-1].read_text(encoding="utf-8")
    assert "'^CACHE-ROWS '" in src, "the job must count the per-shard cache rows"
    assert "| grep -ac FAIL" in src, "a FAIL on a verdict line must reach the job's exit code"
    assert src.count("fail=1") >= 2, "missing lengths and a failed gate are two conditions"
    assert "reports C12 violations" in src, "the job must name the rank that failed"


def test_the_battery_announces_the_length_it_is_starting():
    """One silent length is what made S31-6 unrerunnable-by-parts: the log could only say
    "the first thing it ever did did not return". `battery` prints its length first, so a
    run that dies says *which* one died and the job reruns only that."""
    m = FakeGemma()
    say, lines = _say()
    assert w.battery(m, _ids(12), 2, False, say) is True, "\n".join(lines)
    assert lines[0].startswith("[gemma4] len 12 start"), lines[:3]


def test_the_verdict_comes_before_the_stopwatch():
    """Job S31-8 was killed from **outside** (both ranks healthy: warm-up, load and warm-up
    steps done, no CCL error, and the job's own bash died with its torchrun, since the
    `echo` after `timeout` never ran) 8 s into `timings`, which used to sit before the
    battery. One model load buys both phases, so their order is what a short window leaves
    behind: `battery` prints a `RES len=L` per length and must come first, while `timings`
    is the phase losing which closes no question (c(2)/c(4)/c(8) are already in the report
    from S31-3)."""
    m = _fn("main")
    bat, tim = _calls(m, "battery"), _calls(m, "timings")
    assert bat and tim, "main must run both the battery and the timings"
    assert max(bat) < min(tim), \
        "the battery must run before the timings: a window cut short keeps the C12 verdict"


def test_a_resume_can_run_only_the_lengths_that_are_missing(monkeypatch):
    """`GEMMA_VERIFY_LENGTHS` lets a job rerun in fresh processes the lengths a dead attempt
    left without a `RES` line, keeping what was already measured (7 lengths, one load: a
    hang in one of them should not cost the other six)."""
    for val, want in (("", w.FULL_LENGTHS), ("1023", [1023]), ("1500", [1500]),
                      ("1020,1023, 1024", [1020, 1023, 1024])):
        monkeypatch.setenv("GEMMA_VERIFY_LENGTHS", val)
        got = w.lengths_from_env(w.FULL_LENGTHS)
        assert got == want and got is not w.FULL_LENGTHS     # a copy: nobody mutates the list
    assert w.LOAD_WATCHDOG >= 240 and w.PHASE_WATCHDOG >= 240   # far above an honest phase
