"""Speculative decoding, measured (contract C15, plan S32 step 3).

Two GPUs (inside a job):

  torchrun --nproc_per_node=2 bench/spec_bench.py -m MODEL.gguf \
      [--spec ngram|mtp] [--spec-k 3] [--spec-draft-model HEAD.gguf] \
      [-o OUT.json] [--ctx 1024] [--max-tokens 256] [--watch 120]

For every prompt of `tests/golden/spec_prompts.json` (S29: 6 prompts, greedy,
256 tokens) the answer is generated **in the same process and the same model**
twice: token at a time (the loop of today, `off`) and with the drafter `--spec`
asks for. One JSON line per prompt, then a summary line; the whole record goes
to `-o` (default `$PYI_JOB_OUT/spec_bench_<model>.json`).

The keys of a record (C15):

  tok_s_off / tok_s_on    tokens per second of the two runs
  speedup                 tok_s_on / tok_s_off
  drafted / accepted      what the drafter proposed, and what the model confirmed
  steps                   verification cycles the speculative run spent (controller blocks)
  identical               the two answers are the same tokens, in the same order (C14)
  first_diff              index of the first token that differs, null when identical
  gap                     when they differ: the probability margin (top1 - top2) the `off`
                          run had at that very step, so a difference is read as C12's
                          near-tie (below 0.02) or as a bug; null when identical
  trace                   when they differ, the two rows that decided it: the greedy row of
                          the `off` walk and the row the speculative run really took, their
                          logit pairs, the |drift| between them at the split and below it,
                          how many accepted blocks it took to get there, and whether the
                          `on` path replayed the same text once the drafter is fed the `off`
                          answer (a replay that differs says the divergence moved the model,
                          not the choice)

A diverging prompt is then asked the same question with no drafter at all: `--control-decode
fused,torch` re-answers it through the other decode paths (untimed, after the measurements),
and the JSON's `control` key maps the prompt to the first token where each of those answers
leaves the graph one. A text that moves there too is C12's clause meeting this model's
amplification (S31 measured 1 ulp on one K element turning into |d| ~ 2 within 32 steps),
not the drafter's — the trace cannot separate the two, this can.

Goals (not blocking): mean speedup >= 1.5x for Gemma and >= 1.3x for
Qwen3.8-27B with MTP, and no prompt below 0.97x. A prompt whose two answers
differ is not a goal, it is a contract question (C12, whole text): the split is
forgiven (a) at a near tie (`gap` < 0.02) or (b) when a control path with no
drafter splits from the same text at the same step or earlier; any other split is
a contract break, the line says BUG and the exit code is 1.

Both runs of a prompt are preceded by a discarded run of the same prompt
(`--warmup 1`, like `_timeit` in `bench/spec_cost.py`): the first block of a
graph width pays the capture (the S32 trap), Triton compiles once, and the MoE
expert cache is otherwise cold for the second run only. `--warmup 0` measures
the cold cost instead.

Greedy only (`temp 0`): the two paths must agree token for token, and the
timings are the point. Like every TP script here, both ranks run the same loop
and make the same host-side decisions (3.4); only rank 0 prints and writes.

`--profile` (plan S34 step 1) measures the pieces of one cycle instead of the
whole answer, on one prompt: what a proposal costs, what a `verify` costs for
each block width the loop can ask for, and what the rest of the cycle costs
(the host sampling of a row, the broadcast of the proposals, the rollback). It
ends with `cost[T]`, the cost of a cycle of `T` rows in decode steps: those are
the constants `SpecController` carries, because a controller that read the
clock would let the two ranks choose a different `k` and one of them would
wait forever on a collective (3.4). One JSON to `-o` (default
`$PYI_JOB_OUT/spec_profile_<model>.json`), lines prefixed `[profile]`, exit 0
when the table came out non-empty.
"""
import argparse
import faulthandler
import json
import os
import statistics
import sys
import threading
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pynference import backend  # noqa: E402
from pynference.engine import Session  # noqa: E402
from pynference.gguf import GGUFFile  # noqa: E402
from pynference.models import load_model  # noqa: E402
from pynference.parallel import TP  # noqa: E402
from pynference.sampling import Sampler  # noqa: E402
from pynference.spec import NGramDrafter, SPEC_KINDS, make_spec  # noqa: E402
from pynference.tokenizer import chat_prompt, load_tokenizer  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPTS = json.loads(open(os.path.join(ROOT, "tests", "golden",
                                       "spec_prompts.json"), encoding="utf-8").read())

GREEDY = {"temp": 0.0, "top_k": 40, "top_p": 0.95, "min_p": 0.0, "seed": 1234}
NEAR_TIE = 0.02          # C12: below this margin a different token is a tie, not a bug
WORST_GOAL = 0.97        # C15: no prompt slower than this (goal, not a gate)
MEAN_GOAL = 1.5          # C15: mean speedup wanted on Gemma (1.3x on Qwen3.8-27B with MTP)
SPEC_KINDS_ON = [k for k in SPEC_KINDS if k != "off"]


def prompt_ids(tok, p) -> list[int]:
    """The ids of one golden prompt, exactly as `bench/spec_cost.py` fed them (so the
    acceptance rates S29 measured and these timings describe the same contexts)."""
    return tok.encode(chat_prompt(p["messages"]) if "messages" in p else p["text"])


def _timed(run, dev, warmup: int, reset=None, label=None, say=None):
    """(tokens, seconds) of `run()`, after `warmup` discarded runs of the same thing.

    The discarded runs are the whole reason the numbers mean something: the capture
    of a graph width, a Triton compile and a MoE expert miss all land on the first
    block that meets them, and the speculative run meets them first. `run()` must be
    called by every rank: it walks the model, and the model walks the collectives.

    `reset` opens the conversation (a `Session.reset`): two `Session`s share one model,
    and a fresh `Session` has nothing to compare the prompt against, so without it the
    second one would continue on the first one's context.

    `label` marks the two halves for `--watch`: the discarded runs are where a capture or
    a compile lands, and they are not the run the timeout is measured against."""
    if reset is not None:
        reset()
    for _ in range(warmup):
        if label:
            _mark(WHERE["prompt"], f"{label} warmup", say)
        run()
    _sync(dev)
    if label:
        _mark(WHERE["prompt"], f"{label} run", say)
    t = time.perf_counter()
    gen = run()
    _sync(dev)
    return gen, time.perf_counter() - t


def _sync(dev):
    """`torch.xpu.synchronize`, or nothing when the caller has no device (the CPU tests
    of this script drive it with the `FakeModel`)."""
    if dev is not None:
        backend.synchronize(dev)


# ---- where a run is, for when it does not finish (job S36-1: four arms hit their
# `timeout` with nothing in the log past the arm's own line) ----
WHERE = {"prompt": "-", "phase": "-", "t0": 0.0, "tphase": 0.0,
         "lock": threading.Lock()}


def _mark(prompt: str, phase: str, say=None) -> None:
    """Say which part of a prompt's measurement is starting, and remember it for `--watch`.

    One line per phase, flushed: they cost nothing next to the run they label, and without
    them a timed-out arm answers no question at all -- `mtp-k3` of job S36-1 stops right
    after the load lines, where the `off` run, the `on` one, the `_margin` walk and the
    `_trace` replay look exactly the same from outside. The mark is what `--watch` prints,
    and what it calls stuck."""
    with WHERE["lock"]:
        WHERE.update(prompt=prompt, phase=phase, tphase=time.perf_counter())
    if say is not None:
        say(f"[spec_bench]   {phase} [{prompt}]"
            f" t+{time.perf_counter() - WHERE['t0']:.0f}s", flush=True)


def _counters(model, drafter, controller) -> dict:
    """The counters a phase is read against: attributes only, never a method -- a method
    of the model would touch the device from a second thread, an `int` cannot."""
    out = {"n_past": getattr(model, "n_past", None)}
    for obj in (drafter, controller):
        for k in ("steps", "desync", "blocks", "drafted", "accepted"):
            v = getattr(obj, k, None)
            if isinstance(v, int):
                out[f"{type(obj).__name__}.{k}"] = v
    return out


def instrument(model, drafter, dev, rank: int = 0) -> None:
    """Say which operation the run is inside, on every rank (`--instrument`).

    Why this is in the bench and not only in the GPU worker. Three executions of the loop
    arms (jobs S36-1, S36-3, S36-4) stopped with the counters frozen -- `blocks 0`,
    `n_past 121 -> 125` and nothing for the rest of the `timeout` -- and the bench cannot
    name the call that left the device waiting: `verify` queues a pass and returns, so the
    stack every rank shows is the sampler's first read of the host
    (`sampling.py:20` via `engine.py:175`), three frames past the operation that never
    finished. `tests/gpu/_qwen35_spec_worker.py` puts the sync around the loop and says the
    loop is fine; what it cannot do is run the bench's *own* sequence (two `Session`s on one
    model, an `off` of 256 steps through the captured graph, then the `on`) without
    replicating it, and a replica that passes proves less than the thing itself.

    One line per call printed **before** it, then a synchronize after it: the call that
    hangs is the one whose line has no `done`. The lines go to `print` and not to `say`, so
    both ranks write them -- a hang where one rank waits on a collective the other never
    issues is only visible with the two sequences side by side, and the shared counter makes
    "rank 1 is one operation behind" readable without diffing.

    It costs a host round trip per call, so an instrumented arm is a diagnostic, not a row
    of the table: the text it compares and the counters it prints are the bench's, its
    `tok_s_on` is not. Wrapping happens before the two `Session`s exist, on the model and
    the drafter they will use.
    """
    n = [0]

    def label(name, a):
        if name in ("verify", "forward") and a:
            return f"T={len(a[0])}"
        if name == "rollback" and a:
            return f"keep={a[0]}"
        if name == "draft" and len(a) > 1:
            return f"k={a[1]}"
        return ""

    def wrap(name, fn):
        def call(*a, **k):
            n[0] += 1
            print(f"[instr r{rank}] {n[0]:4d} {name} {label(name, a)} ...", flush=True)
            out = fn(*a, **k)
            _sync(dev)
            print(f"[instr r{rank}] {n[0]:4d} {name} done", flush=True)
            return out
        return call

    for obj, names in ((model, ("forward", "verify", "rollback")),
                       (drafter, ("draft", "accept"))):
        if obj is not None:
            for name in names:
                if hasattr(obj, name):             # a drafter with no `accept` is not a bug
                    setattr(obj, name, wrap(name, getattr(obj, name)))


def _watch(say, model, drafter, controller, seconds: int) -> None:
    """A daemon thread that says where the run is, and dumps the stacks once it is stuck.

    `--watch 120`: every `seconds` one line -- the current phase and the counters of the
    drafter, of the controller and the model's `n_past`, which tell a loop that is still
    turning from one that is not (both print the same phase). When neither the phase nor
    the counters move for two ticks, the tracebacks of every thread of this rank go to
    stderr. That is the whole point: an arm killed by `timeout` after 20 silent minutes is
    unwinnable otherwise, and the wall clock a job spends is the one thing it cannot get
    back.

    Reading another thread's attributes is all this does. The main thread is inside a C
    call that dropped the GIL (a collective, a kernel wait), which is why this thread gets
    to run at all; and no exception may leave the loop, because a watchdog that raises
    would take the measurement down with it.

    Returns the event that stops it: a watchdog outliving the run it watches would keep
    dumping stacks into the log of whatever comes next."""
    state = {"last": None, "stuck": 0}
    stop = threading.Event()

    def loop():
        while not stop.wait(seconds):
            try:
                with WHERE["lock"]:
                    prompt, phase = WHERE["prompt"], WHERE["phase"]
                    age = time.perf_counter() - WHERE["tphase"]
                    t = time.perf_counter() - WHERE["t0"]
                cnt = ", ".join(f"{k} {v}" for k, v in
                                sorted(_counters(model, drafter, controller).items()))
                say(f"[spec_bench] watch: [{prompt}] {phase} t+{t:.0f}s"
                    f" ({age:.0f}s in this phase), {cnt}", flush=True)
                now = (prompt, phase, cnt)
                state["stuck"] = state["stuck"] + 1 if now == state["last"] else 0
                state["last"] = now
                if state["stuck"] >= 2:
                    say(f"[spec_bench] watch: STUCK in {phase} [{prompt}] for"
                        f" {state['stuck'] * seconds}s -> stacks", flush=True)
                    faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
                    sys.stderr.flush()
            except Exception as exc:                    # never fatal: see the docstring
                say(f"[spec_bench] watch: {type(exc).__name__}: {exc}", flush=True)

    threading.Thread(target=loop, name="spec-bench-watch", daemon=True).start()
    say(f"[spec_bench] watch every {seconds}s (stacks after two ticks without motion)",
        flush=True)
    return stop


def _last_row(logits: torch.Tensor) -> torch.Tensor:
    """The row the loop samples: `forward` answers `[n_vocab]` for a single token or
    `[T, n_vocab]` for a block, and in both shapes it is the last row that decides."""
    return logits.reshape(-1, logits.shape[-1])[-1]


def _top2(logits: torch.Tensor) -> tuple:
    """The four numbers that describe one decision: (top1 id, probability margin
    top1-top2, top1 logit, top2 logit). The margin is C12's (`gap`, in probabilities);
    the two logits are what two paths can be compared on, since a probability says
    nothing without the scale of the distribution it came from."""
    row = _last_row(logits).float()
    p = torch.topk(torch.softmax(row, -1), 2).values
    lg = torch.topk(row, 2)
    return (int(lg.indices[0]), round(float(p[0] - p[1]), 6),
            round(float(lg.values[0]), 4), round(float(lg.values[1]), 4))


def _walk(model, dev, ids, gen, upto) -> list:
    """The `off` walk, read one step at a time: re-feeding the same ids in the same
    order gives the same logits, so row `g` is the decision the `off` run really made
    at generated index `g` -- and greedy makes its top1 `gen[g]`. Only called when the
    two answers differ, and untimed (reading a row is a device sync)."""
    model.reset()
    _sync(dev)
    logits = model.forward(ids)
    rows = []
    for g in range(upto):
        rows.append(_top2(logits))
        if g + 1 < upto:
            logits = model.forward([gen[g]])
    return rows


def _margin(model, dev, ids, gen, at) -> float:
    """C12's probability margin (top1 - top2) of the `off` run at step `at`."""
    return _walk(model, dev, ids, gen, at + 1)[at][1]


class _RowTrace:
    """Reads the rows a speculative run decides on, without touching the run.

    A thin wrapper for one untimed pass: `forward` and `verify` are its own (they read
    the rows and hand back what the model returned), every other attribute is the
    model's. For every row it keeps the four numbers of `_top2` plus the logit that row
    gave to the token the `off` run chose at the same generated index -- the one
    comparison that says how far apart the two walks had already come when the tokens
    were still the same (3.4: `verify` sums in another order; S31 measured how much the
    model amplifies that: one ulp of K into |d| ~1 over 32 steps).

    A row is keyed by the generated index it decides, so a block's rejected rows are
    written first and the row that really decided that index overwrites them. Like
    every read here, only outside a timed run: reading a row is a device sync."""

    def __init__(self, model, off_gen, n_prompt: int):
        self.m, self.off_gen, self.n_prompt = model, list(off_gen), n_prompt
        self.rows: dict[int, dict] = {}
        self.verify_calls = 0

    def __getattr__(self, name):        # not found here -> the model's
        return getattr(self.m, name)

    def _read(self, row, g: int, via: str) -> None:
        row = _last_row(row)
        top = _top2(row)
        rec = {"via": via, "top1": top[0], "gap": top[1],
               "logit": top[2], "second": top[3]}
        if 0 <= g < len(self.off_gen):
            rec["off_logit"] = round(float(row.flatten()[self.off_gen[g]].float()), 4)
        if g >= 0:
            self.rows[g] = rec

    def forward(self, tokens, **kw):
        logits = self.m.forward(tokens, **kw)
        # the last row is the one the loop samples: it decides generated index
        # `n_past - n_prompt` (n_past already counts the tokens just fed)
        self._read(logits, self.m.n_past - self.n_prompt, "forward")
        return logits

    def verify(self, tokens):
        rows = self.m.verify(tokens)
        base = self.m.n_past - len(rows)          # context position of rows[0]'s token
        for i in range(rows.shape[0]):
            self._read(rows[i], base + i + 1 - self.n_prompt, "verify")
        self.verify_calls += 1
        return rows


def _median(values):
    return round(statistics.median(values), 4) if values else None


def _trace(model, dev, sess, ids, off_gen, on_gen, d, stop_ids) -> dict:
    """Why the two answers split: the two rows that decided it, and how far apart the
    walks had come apart while they still agreed.

    The `off` walk is re-fed (see `_walk`), then the `on` path is replayed once,
    untimed, up to the divergence with `_RowTrace` on the model: greedy, same drafter,
    `k` a constant, so its rows are the ones the measured run read -- `replay_ok` says
    so, and a false there is a bug in this script, not in the model.

    `drift_curve` is |logit the on row gave the `off` token - logit the `off` row gave
    it| for every step before the split. A flat curve and a big jump at the split means
    a wide margin was really flipped; a curve growing with the block count is the
    amplification S31 measured, and the `gap` C12 reads (the margin of the `off` path
    alone) cannot see it."""
    off = _walk(model, dev, ids, off_gen, d + 1)          # rows 0..d of the plain walk
    spy = _RowTrace(model, off_gen, len(ids))
    real, sess.model = sess.model, spy
    try:
        sess.reset()
        replay = sess.generate(ids, d + 1, dict(GREEDY), stop_ids)
    finally:
        sess.model = real
        model.reset()
    on = spy.rows.get(d)
    drift = [(g, round(abs(spy.rows[g]["off_logit"] - off[g][2]), 4))
             for g in range(d) if "off_logit" in spy.rows.get(g, {})]
    step = max(1, len(drift) // 40)
    return {
        "off_row": off[d],                                   # (id, margin, logit, second)
        "on_row": on,
        "replay_ok": bool(on is not None
                          and on["top1"] == on_gen[d]
                          and replay[:d + 1] == list(on_gen[:d + 1])),
        "blocks_to_diff": spy.verify_calls,
        "drift_at_diff": None if not on or "off_logit" not in on
        else round(abs(on["off_logit"] - off[d][2]), 4),
        "drift_before": {"n": len(drift), "median": _median([v for _, v in drift]),
                         "max": round(max((v for _, v in drift), default=0.0), 4)},
        "drift_curve": drift[::step][:40],
    }


DECODE_MODES = {"graph": (True, True), "fused": (True, False), "torch": (False, False)}
# the three decode paths `--decode` offers, as (fast_decode, use_graph): the same
# token-at-a-time loop through the captured graph, through the fused kernels, or
# through plain torch. Used by the control below, and by nothing else here.

HEAD_MODES = {"graph": (True, True), "fused": (True, False), "torch": (False, False)}
# the same three paths for the drafter's step (`--head`), as (fast, use_graph) on the
# head: the step is the most expensive part of a proposal (S34-1: 0,173 decode steps per
# proposed token, launch-bound), so the job measures it all three ways before trusting
# the default. `auto` asks for none of them and leaves the head's own choice.


def _control(model, sess, p, ids, max_tokens, stop_ids, modes, base, say) -> dict:
    """C12's whole-text clause asked of paths that have nothing to do with speculation:
    the same prompt and the same token-at-a-time loop, but through `fused`/`torch`
    decode instead of the captured graph (or whatever `--decode` measured with).

    A text that changes here cannot be blamed on `verify`, and one that changes at a
    wide margin says C12's whole-text clause is about this model's amplification, not
    about the drafter. Every rank walks it (it moves the model); only rank 0 prints
    (3.4). The answers are re-generated here, so the measured runs are not touched."""
    texts, out = {}, {}
    for mode in [base] + [m for m in modes if m != base]:
        model.fast_decode, model.use_graph = DECODE_MODES[mode]
        try:
            sess.reset()
            texts[mode] = sess.generate(ids, max_tokens, dict(GREEDY), stop_ids)
        finally:
            model.fast_decode, model.use_graph = DECODE_MODES[base]
            sess.reset()
    ref = texts[base]
    for mode, gen in texts.items():
        if mode == base:
            continue
        d = next((i for i, (a, b) in enumerate(zip(ref, gen)) if a != b),
                 None if len(ref) == len(gen) else min(len(ref), len(gen)))
        out[mode] = d
        say(f"[control] {p['name']}: off {base} vs off {mode}:"
            f" {'identical' if d is None else f'first token differs at {d}'}", flush=True)
    return out


def _asked(controller) -> list[int]:
    """How many times each k was asked for, as the controller counted it (index 0 is k = 1).
    Empty for `off` and for a pinned controller, which was asked for one k only."""
    return controller.tune()["choices"] if (controller is not None and controller.adaptive) else []


def _mean_k(asked: list[int], slept: int) -> tuple[float | None, int | None, list[int]]:
    """(mean k, most frequent k, [lowest, highest] k the prompt ran at), counting **cycles**.

    A cycle is the unit because the cost table is in cycles: the sheet's question is which
    depth the prompt was generated at, and k = 0 (a plain cycle, the sleep) has to be in the
    average or a drafter that correctly gave up reads as k = 1. `slept` needs no new counter:
    a speculative cycle emits its own token plus what it accepted, a plain one emits exactly
    one, so `n_gen - accepted - blocks` is the number of plain cycles."""
    used = ([(0, slept)] if slept else []) + [(k, n) for k, n in enumerate(asked, start=1) if n]
    total = sum(n for _, n in used)
    if not total:
        return None, None, []
    ks = [k for k, _ in used]
    mean = sum(k * n for k, n in used) / total
    mode = max(used, key=lambda kn: (kn[1], -kn[0]))[0]      # ties to the shallower k
    return round(mean, 2), mode, [min(ks), max(ks)]


def bench_one(model, tok, dev, sess_off, sess_on, controller, p, max_tokens, warmup,
              stop_ids, trace=False, say=None) -> dict:
    """The two runs of one prompt and their C15 record.

    `k_mean`/`k_mode`/`k_range` are what the adaptive controller actually asked for on
    **this** prompt (the S34 table: the point is that the depth follows the text, so a row of
    the table that cannot say which k it ran at says nothing).

    `say` labels the phases for `--watch` (see `_mark`); `None` keeps it silent, which is
    what the CPU tests of this script pass."""
    ids = prompt_ids(tok, p)
    rec = {"name": p["name"], "n_prompt": len(ids)}
    _mark(p["name"], "encode", say)
    # the room check is host-side and identical on every rank: nobody waits on a collective
    if len(ids) + max_tokens + 2 > model.max_ctx:
        rec["too_long"] = True
        return rec
    off_gen, t_off = _timed(lambda: sess_off.generate(ids, max_tokens, dict(GREEDY), stop_ids),
                            dev, warmup, reset=sess_off.reset, label="off", say=say)
    asked0 = _asked(controller)
    before = controller.stats() if controller is not None else None
    on_gen, t_on = _timed(lambda: sess_on.generate(ids, max_tokens, dict(GREEDY), stop_ids),
                          dev, warmup, reset=sess_on.reset, label="on", say=say)
    after = controller.stats() if controller is not None else None
    asked1 = _asked(controller)
    asked = [b - a for a, b in zip(asked0, asked1)]

    tok_s_off = len(off_gen) / max(t_off, 1e-9)
    tok_s_on = len(on_gen) / max(t_on, 1e-9)
    _mark(p["name"], "compare", say)
    diff = next((i for i, (a, b) in enumerate(zip(off_gen, on_gen)) if a != b),
                None if len(off_gen) == len(on_gen) else min(len(off_gen), len(on_gen)))
    if diff is not None:      # a second walk of the answer: worth a line of its own
        _mark(p["name"], "margin", say)
    gap = None if diff is None else _margin(model, dev, ids, off_gen, diff)
    rec.update({
        "n_gen": len(off_gen),
        "tok_s_off": round(tok_s_off, 2),
        "tok_s_on": round(tok_s_on, 2),
        "speedup": round(tok_s_on / tok_s_off, 4) if tok_s_off else None,
        "drafted": after["drafted"] - before["drafted"],
        "accepted": after["accepted"] - before["accepted"],
        "steps": after["blocks"] - before["blocks"],
        "identical": diff is None,
        "first_diff": diff,
        "gap": gap,
    })
    rec["accept_rate"] = round(rec["accepted"] / rec["drafted"], 4) if rec["drafted"] else None
    rec["accepted_per_step"] = round(rec["accepted"] / rec["steps"], 3) if rec["steps"] else None
    if asked:                             # empty for `off` and for a pinned k: there was one k
        rec["k_mean"], rec["k_mode"], rec["k_range"] = _mean_k(
            asked, max(len(on_gen) - rec["accepted"] - rec["steps"], 0))
    if diff is not None and trace:
        # the margin of the `off` path alone cannot tell a near tie from a bug once the
        # walks have drifted apart: read the two rows that decided it, and the drift
        # under them (untimed, so it costs nothing when the texts agree)
        _mark(p["name"], "trace", say)
        rec["trace"] = _trace(model, dev, sess_on, ids, off_gen, on_gen, diff, stop_ids)
    _mark(p["name"], "done", say)
    return rec


def c12_split(rec, control=None) -> str | None:
    """C12's whole-text verdict on one record: None when the two answers are the same,
    "near-tie" (a) when the `off` margin at the split is below NEAR_TIE, "control" (b)
    when a decode path with no drafter leaves the `off` text at the same step or
    earlier (`control` = {path: first differing index or None}), else "bug"."""
    if rec["identical"]:
        return None
    if rec["gap"] is not None and rec["gap"] < NEAR_TIE:
        return "near-tie"
    d = rec["first_diff"]
    if any(c is not None and c <= d for c in (control or {}).values()):
        return "control"
    return "bug"


def summarize(recs, spec, k, say, control=None):
    """The summary line, the two goals read out loud (goals are not blocking) and the
    exit code: 1 when a prompt was not measured or its two answers differ in a way C12
    does not forgive (`c12_split` == "bug"). `control` maps a prompt name to the
    `_control` result of that prompt.

    `k` is the pinned number, or the arm's name when the controller chose it (a str from
    `main`: `adaptive k<=7`) -- an adaptive arm has no single k to print, and saying one
    would be the cold-start guess dressed up as a result."""
    k = f"k={k}" if isinstance(k, int) else k
    control = control or {}
    for r in recs:
        if r.get("too_long"):
            say(f"[spec_bench] {r['name']}: TOO LONG for ctx {r['n_prompt']}+... skipped",
                flush=True)
        elif r.get("speedup") and not r["identical"]:
            ctrl = control.get(r["name"])
            why = {"near-tie": "near-tie, C12 (a)",
                   "control": f"no-drafter control splits too {ctrl}, C12 (b)",
                   "bug": "BUG"}[c12_split(r, ctrl)]
            say(f"[spec_bench] {r['name']}: TEXT DIFFERS at {r['first_diff']}"
                f"  off margin {r['gap']}  ({why})", flush=True)
            t = r.get("trace")
            if t is None:
                continue
            say(f"[spec_bench]   rows at {r['first_diff']}: off {t['off_row']}"
                f"  on {t['on_row']}"
                f"  |drift| at the split {t['drift_at_diff']}"
                f"  (before: n {t['drift_before']['n']}"
                f"  median {t['drift_before']['median']}  max {t['drift_before']['max']})"
                f"  in block {t['blocks_to_diff']}  replay {'ok' if t['replay_ok'] else 'NOT OK'}",
                flush=True)
    got = [r for r in recs if r.get("speedup")]
    same = [r for r in got if r["identical"]]
    if not got:
        say("[spec_bench] nothing measured (all prompts too long?)")
        return 1
    mean = sum(r["speedup"] for r in got) / len(got)
    worst = min(got, key=lambda r: r["speedup"])
    drafted = sum(r["drafted"] for r in got)
    accepted = sum(r["accepted"] for r in got)
    steps = sum(r["steps"] for r in got)
    say(f"[spec_bench] {spec} {k} on {len(got)} prompt: mean x{mean:.2f}"
        f"  worst x{worst['speedup']:.2f} ({worst['name']})"
        f"  identical {len(same)}/{len(got)}"
        f"  accepted {accepted}/{drafted}"
        f" ({accepted / max(drafted, 1):.1%}) in {steps} steps"
        f"  = {sum(r['accepted'] / r['steps'] for r in got if r['steps']) / max(1, len(got)):.2f}"
        f" accepted tokens/step", flush=True)
    with_k = [r for r in got if r.get("k_mean") is not None]
    if with_k:               # the adaptive arm: which depth each prompt was generated at,
        # counted in cycles and including the sleep, so a drafter that correctly gave up on a
        # prompt says so (k_mean 0.0) instead of hiding behind the retries at k=1
        say("[spec_bench] k per prompt " +
            "  ".join(f"{r['name']} {r['k_mean']} ({r['k_mode']})" for r in with_k), flush=True)
    say(f"[spec_bench] goals: mean >= {MEAN_GOAL:.2f}x -> {'yes' if mean >= MEAN_GOAL else 'no'},"
        f" no prompt below {WORST_GOAL:.2f}x ->"
        f" {'yes' if worst['speedup'] >= WORST_GOAL else 'no (' + worst['name'] + ')'}",
        flush=True)
    broken = [r for r in got if c12_split(r, control.get(r["name"])) == "bug"]
    return 1 if broken else 0


# ---- `--profile`: the pieces of one cycle (plan S34 step 1) ----

def _timeit(fn, dev, iters: int, warmup: int) -> float:
    """Seconds per call: the median of `iters` timed calls of `fn`, after `warmup`
    discarded ones.

    The same methodology as `_timed` above, `_timeit` in `bench/spec_cost.py` and the
    S33 battery: every rank calls `fn` (it walks the model, and the model walks the
    collectives), and a device sync closes every call so a number is one call and not
    a queued queue. Median rather than mean because one page fault or one Triton
    compile would drag a mean of twenty calls, and nothing here is smoother than
    that: the point of these numbers is to be compared to each other."""
    for _ in range(warmup):
        fn()
    _sync(dev)
    ts = []
    for _ in range(iters):
        _sync(dev)
        t0 = time.perf_counter()
        fn()
        _sync(dev)
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def _cost_table(decode: float, sample: float, draft: dict, verify: dict) -> dict:
    """`cost[T]`: one speculative cycle of `T` rows over one token of the plain loop.

    A cycle spends `verify(T)`, its `rollback`, the proposal that filled the block
    (`draft(T-1)`) and one host sampling per row; a token of the loop spends `decode`
    and one sampling. The sampling is charged at the worst case (`T` rows): the loop
    samples the pending row plus one per accepted token, so `T` is an upper bound and
    the cost stays independent of the acceptance, which is the numerator of the gain.

    These are the constants `SpecController` is given in code (plan S34 step 3): the
    two ranks must divide the same numbers, and reading the clock is how one of them
    ends up waiting forever on a collective (3.4)."""
    base = decode + sample
    return {str(T): round((verify[T]["verify"] + verify[T]["rollback"]
                           + draft.get(T - 1, 0.0) + T * sample) / base, 4)
            if base > 0 else None for T in sorted(verify)}


def _profile_prewarm(model, dev, ids, say) -> bool:
    """The transport buffers at their final size before the first measurement (the job
    rule S33 left to the sections after it): a short `forward`, an `empty_cache`, then one
    `verify` at the widest block this run will ever send.

    `parallel.TP._buf` keeps one buffer per (purpose, dtype) and reallocates when a bigger
    message arrives; oneCCL registering a new address over the weights ends in
    `UR_RESULT_ERROR_OUT_OF_RESOURCES`, which is how jobs S31-2, S31-4 and S31-10 died, in
    the head gather of `_verify_body`. `decode` gathers one row and stays under the floor
    the buffer starts at, `verify` gathers `T` of them.

    Non-fatal, and the handler touches no device call (the shape of S31-9's failure). The
    state it leaves dirty costs nothing: every round below starts with `_profile_prefill`."""
    try:
        model.reset()
        model.forward([int(t) for t in ids[:5]])
        if dev is not None:
            backend.empty_cache(dev)
        T = int(model.spec_max)
        pos0 = model.n_past
        model.verify([int(ids[i % len(ids)]) for i in range(T)])
        model.rollback(pos0 + 1)              # only the first row of the block stays
    except Exception as exc:                  # noqa: BLE001: see the docstring
        say(f"[profile] PREWARM FAILED {type(exc).__name__}: {exc}", flush=True)
        return False
    say(f"[profile] prewarm ok T={model.spec_max}", flush=True)
    return True


def _profile_prefill(model, dev, ids, n: int) -> int:
    """Reset and feed `n` prompt tokens: every round measures on the same context, so a
    `verify` at `T` and the one before it see the same KV to read (the S33 battery did the
    same with 512 tokens, which is what makes these `c(T)` comparable to its c(T))."""
    model.reset()
    model.forward([int(t) for t in ids[:n]])
    _sync(dev)
    return n


@torch.inference_mode()
def profile_model(model, tok, dev, drafter, p, prefill: int, iters: int, warmup: int,
                  say) -> dict:
    """One cycle, taken apart, on one prompt: the numbers of S34 step 1.

    Every loop is driven by constants of the model (`spec_max`) and of the options
    (`iters`, `prefill`) and by nothing else: both ranks walk the same sequence of
    collectives (3.4), only rank 0 prints. The whole thing runs under
    `inference_mode` because that is the regime `decode`/`verify` really live in, and
    the buffers they write are born as inference tensors (the S31-2 failure)."""
    ids = prompt_ids(tok, p)
    if not ids:                               # nothing to prefill: no round means sense
        say(f"[profile] prompt {p['name']} encodes to nothing: nothing to measure",
            flush=True)
        return {}
    spec_max = int(model.spec_max)
    # the rounds of each group re-prefill, but a group's own rounds walk the model a token
    # at a time (a `verify` may only roll back to `pos0 + 1`, C11), so the context of a
    # group ends up a few dozen tokens deeper than it started: this is what pays for that
    room = model.max_ctx - spec_max - 4 * (iters + warmup) - 8
    n_prefill = max(8, min(prefill, room))
    feed = [int(t) for t in ids[:n_prefill]]
    while len(feed) < n_prefill:              # a deeper context than the prompt: repeat it
        feed.append(int(ids[len(feed) % len(ids)]))
    head = getattr(drafter, "head", None)
    say(f"[profile] prompt {p['name']} ({len(ids)} ids), prefill {n_prefill},"
        f" {iters} iterations after {warmup}, decode"
        f" graph={getattr(model, 'use_graph', None)}"
        f" fused={getattr(model, 'fast_decode', None)},"
        f" drafter {type(drafter).__name__}"
        + ("" if head is None else
           f" head fast={getattr(head, 'fast', None)} graph={getattr(head, 'use_graph', None)}"),
        flush=True)
    if not _profile_prewarm(model, dev, ids, say):
        return {}

    out = {"prompt": p["name"], "n_prompt": len(ids), "prefill": n_prefill,
           "iters": iters, "warmup": warmup, "spec_max": spec_max}

    # ---- one token of the plain loop: the unit every other number is divided by ----
    _profile_prefill(model, dev, feed, n_prefill)
    decode = _timeit(lambda: model.decode(int(ids[1])), dev, iters, warmup)
    out["decode_step"] = decode            # not "decode": that key is the --decode path
    say(f"[profile] decode           {decode * 1e3:8.3f} ms   1.000  (the unit)", flush=True)

    # ---- the rest of the cycle: a sampled row, the broadcast, the rollback ----
    # `sampling.sample` moves the whole row to the host (`float().cpu()`), which at
    # n_vocab 262144 is a megabyte per decision, and the speculative loop does one per
    # accepted token: the first thing the "resto del ciclo" question is really about.
    _profile_prefill(model, dev, feed, n_prefill)
    pos0 = model.n_past
    rows = model.verify([feed[i % len(feed)] for i in range(2)])
    model.rollback(pos0 + 1)
    sampler = Sampler(**GREEDY)
    sample = _timeit(lambda: sampler(rows[0]), dev, iters, warmup)
    out["sample"] = sample
    say(f"[profile] sample one row   {sample * 1e3:8.3f} ms"
        f"  {sample / decode:6.3f}  (x T rows per cycle)", flush=True)

    tp = getattr(drafter, "tp", None)
    if tp is not None and hasattr(tp, "broadcast"):
        msg = torch.zeros(max(1, spec_max - 1), dtype=torch.int32, device=tp.device)
        bcast = _timeit(lambda: tp.broadcast(msg, src=0), dev, iters, warmup)
        out["broadcast"] = bcast
        say(f"[profile] broadcast k ids  {bcast * 1e3:8.3f} ms"
            f"  {bcast / decode:6.3f}  (once per cycle)", flush=True)

    # ---- a verify of every width the loop can ask for, and its rollback ----
    verify = {}
    for T in range(2, spec_max + 1):
        _profile_prefill(model, dev, feed, n_prefill)
        toks = [feed[i % len(feed)] for i in range(T)]
        pick = getattr(model, "_pick_verify_graph", None)
        width = pick(T, model.n_past) if pick is not None else None
        for _ in range(max(2, warmup)):       # a width pays its capture once (the S32 trap)
            pos0 = model.n_past
            model.verify(toks)
            model.rollback(pos0 + 1)
        vs, rs = [], []
        for _ in range(iters):                # a rollback keeps one row: the context walks
            _sync(dev)
            t0 = time.perf_counter()
            pos0 = model.n_past
            model.verify(toks)
            _sync(dev)
            t1 = time.perf_counter()
            model.rollback(pos0 + 1)
            _sync(dev)
            vs.append(t1 - t0)
            rs.append(time.perf_counter() - t1)
        v, r = statistics.median(vs), statistics.median(rs)
        verify[T] = {"verify": v, "rollback": r, "graph_width": width}
        say(f"[profile] verify T={T:<2d}     {v * 1e3:8.3f} ms  {v / decode:6.3f}"
            f"   graph {'eager' if width is None else width}"
            f"   rollback {r * 1e3:6.3f} ms", flush=True)
    out["verify"] = verify

    # ---- one proposal: the head's step, the whole draft, and n-gram for reference ----
    draft = {}
    has_head = getattr(drafter, "head", None) is not None
    for k in range(1, spec_max):
        _profile_prefill(model, dev, feed, n_prefill)
        drafter.begin(feed)
        ctx = feed + [feed[-1]]
        t = _timeit(lambda: drafter.draft(ctx, k), dev, iters, warmup)
        draft[k] = t
        per_step = "" if not has_head else f"  {t / k / decode:6.3f}/step"
        say(f"[profile] draft k={k:<2d}     {t * 1e3:8.3f} ms  {t / decode:6.3f}{per_step}",
            flush=True)
    out["draft"] = draft

    if head is not None:
        _profile_prefill(model, dev, feed, n_prefill)
        drafter.begin(feed)
        pos, state = int(model.n_past), [feed[-1], drafter.h]
        if state[1] is not None:              # a head that lost the hidden state has
            # nothing to step on (the drafter says so with its own `desync`)
            def one_step():
                logit, h = head.step(state[0], state[1], pos)
                state[1] = h
                # what `draft` does between two steps: the token stays on the device, so
                # this measures the chain a cycle really runs and not a host round trip
                state[0] = logit.argmax()

            step = _timeit(one_step, dev, iters, warmup)
            out["step"] = step
            say(f"[profile] head step        {step * 1e3:8.3f} ms"
                f"  {step / decode:6.3f}  (one proposal token)", flush=True)
            if getattr(head, "graph_error", None):    # a capture that failed is a result too
                out["head_graph_error"] = head.graph_error
                say(f"[profile] head graph     {head.graph_error}", flush=True)

    ngram = NGramDrafter()
    ngram.begin(feed)
    ctx = feed + [feed[-1]]
    ngram_t = _timeit(lambda: ngram.draft(ctx, spec_max - 1), None, iters, warmup)
    out["ngram"] = ngram_t
    say(f"[profile] ngram draft      {ngram_t * 1e3:8.3f} ms"
        f"  {ngram_t / decode:6.3f}  (host only, no head)", flush=True)

    out["cost"] = _cost_table(decode, sample, draft, verify)
    say("[profile] cost[T] of a cycle, in decode steps (the constants of S34 step 3): "
        + "  ".join(f"T={t} {c}" for t, c in sorted(out["cost"].items())), flush=True)
    model.reset()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="speculative decoding, measured (C15)")
    ap.add_argument("-m", "--model", required=True, help="GGUF file (first shard if split)")
    ap.add_argument("--spec", choices=SPEC_KINDS_ON, default="ngram",
                    help="the drafter to measure against the plain loop (C15 always runs both)")
    ap.add_argument("--spec-k", type=int, default=3, metavar="N",
                    help="tokens proposed per step, pinned to that number: 3 is the depth the"
                         " S32-S33 arms ran at, and with --adaptive it becomes the ceiling the"
                         " controller may ask for instead. Below 1 it proposes nothing, which"
                         " is --spec off with extra steps, so it warns and turns speculation off")
    ap.add_argument("--adaptive", action="store_true",
                    help="let the controller choose k (S34 step 3): it asks for the depth the "
                         "acceptance of the text pays for and stops proposing where proposing "
                         "costs more than it brings. Without it --spec-k is a pinned k, the arm "
                         "S32 and S33 measured, and the two rows of the table are the same "
                         "drafter with and without the rule")
    ap.add_argument("--spec-draft-model", default=None,
                    help="nextn head GGUF for --spec mtp (default: the head file of the "
                         "target's architecture, an error if it is not there)")
    ap.add_argument("--ctx", type=int, default=1024, help="max context length")
    ap.add_argument("--max-tokens", type=int, default=256,
                    help="tokens per answer (the S29 golden prompts were generated with 256)")
    ap.add_argument("--decode", choices=["graph", "fused", "torch"], default="graph",
                    help="decode path (as in pynference.generate)")
    ap.add_argument("--head", choices=["auto"] + sorted(HEAD_MODES), default="auto",
                    help="path of the drafter's step with --spec mtp: the head's own choice"
                         " (the fused kernels, captured), or the captured graph, the fused"
                         " kernels eager, or plain torch (plan S34 step 2)")
    ap.add_argument("--warmup", type=int, default=1,
                    help="discarded runs of each measured run (0 keeps the capture cost in)")
    ap.add_argument("--control-decode", default="fused,torch",
                    help="comma list of non-speculative decode paths to re-answer a diverging"
                         " prompt through ('' skips the control); a text that changes here too"
                         " is not the drafter's doing")
    ap.add_argument("--profile", action="store_true",
                    help="measure the pieces of one cycle instead of the whole answer"
                         " (plan S34 step 1): one proposal, one verify per width, the rest"
                         " of the cycle, and cost[T] in decode steps")
    ap.add_argument("--profile-prompt", default=None,
                    help="which golden prompt to profile (default: the first one)")
    ap.add_argument("--profile-prefill", type=int, default=512,
                    help="prompt tokens fed before each round (512, like the S33 battery,"
                         " so these c(T) compare with its c(T))")
    ap.add_argument("--profile-iters", type=int, default=20,
                    help="timed rounds of each measured piece (their median)")
    ap.add_argument("--prompts", default=None, metavar="FILE",
                    help="JSON file with the prompts to measure, instead of the 6 golden ones"
                         " (same shape: a `name` and exactly one of `text`/`messages`). S36"
                         " asks for a second set: prompts that do not trigger reasoning")
    ap.add_argument("--watch", type=int, default=0, metavar="SECONDS",
                    help="0 is off: every SECONDS print which phase of which prompt the run"
                         " is in with the drafter/controller counters, and once nothing moves"
                         " for two ticks dump every thread's traceback (job S36-1 lost four"
                         " arms to a timeout that left no line to read)")
    ap.add_argument("--instrument", action="store_true",
                    help="print one line per `forward`/`verify`/`rollback`/`draft`/`accept` on"
                         " every rank, with a device sync after it (see `instrument`): the arm"
                         " says which operation it is inside when it stops. The sync costs a"
                         " host round trip per call, so the run is a diagnostic and not a row"
                         " of the table -- its text and counters are, its tok/s are not")
    ap.add_argument("-o", "--out", default=None, help="output JSON (default $PYI_JOB_OUT)")
    args = ap.parse_args(argv)

    # the prompt set, read before anything opens: a wrong file must not cost a model load.
    # The golden file stays the default, so every arm of S29-S34 reads what it read.
    prompts = PROMPTS
    if args.prompts:
        try:
            prompts = json.loads(open(args.prompts, encoding="utf-8").read())
        except (OSError, ValueError) as exc:
            print(f"[spec_bench] --prompts {args.prompts}: {exc}", flush=True)
            return 2
        bad = []
        for p in prompts:
            if not isinstance(p, dict) or not p.get("name"):
                bad.append(repr(p)[:40])
            elif ("text" in p) == ("messages" in p):   # exactly one of the two
                bad.append(p["name"])
        if not prompts or bad:
            print(f"[spec_bench] --prompts {args.prompts}: every entry needs a `name` and"
                  f" exactly one of `text`/`messages` (bad: {bad or 'empty file'})", flush=True)
            return 2
        print(f"[spec_bench] prompts from {args.prompts}: "
              f"{[p['name'] for p in prompts]}", flush=True)

    tp = TP()
    dev = tp.device
    say = (lambda *a, **k: None) if not tp.is_main else print
    g = GGUFFile(args.model)
    tok = load_tokenizer(g)
    model = load_model(g, tp, max_ctx=args.ctx)
    model.fast_decode = args.decode != "torch"
    model.use_graph = args.decode == "graph"
    tag = os.path.splitext(os.path.basename(args.model))[0]

    # one pair for the whole bench, so the controller's counters are cumulative and a
    # record can report the deltas of its own prompt (this is what the chat/server build)
    drafter, controller = make_spec(args.spec, args.spec_k, model,
                                    lambda msg: say(f"[spec_bench] {msg}"),
                                    args.spec_draft_model, adaptive=args.adaptive)
    if drafter is None:
        say(f"[spec_bench] --spec {args.spec} is not available on this model"
            f" (spec_max {getattr(model, 'spec_max', 0)}): nothing to measure")
        tp.close()
        return 2
    head_path = "auto"
    if args.head != "auto":
        head = getattr(drafter, "head", None)
        if head is None:
            say(f"[spec_bench] --head {args.head} is a --spec mtp option: ignored with"
                f" --spec {args.spec}")
        else:                       # asked by name on every rank: the ranks step the same way
            head.fast, head.use_graph = HEAD_MODES[args.head]
            head_path = args.head
    # how the arm is named, in the one line that says what the run measured. `controller.k()`
    # would be a cold-start answer on the adaptive arm (its first cycle has no evidence yet),
    # and the k of that arm is not a number: it is the ceiling and the rule.
    arm = (f"adaptive k<={controller.k_max}" if controller.adaptive else f"k={controller.k_max}")
    say(f"[{tag}] {args.decode}, ctx {args.ctx}, max_tokens {args.max_tokens},"
        f" spec {args.spec} {arm}, head {head_path}, warmup {args.warmup}"
        + (", instrumented (a diagnostic: its tok_s_on is not the table's)"
           if args.instrument else ""),
        flush=True)

    if args.profile:
        # the cycle taken apart (S34 step 1): no Session, no answer, nothing to compare
        # the text against -- just the pieces, on the path --decode selected
        name = args.profile_prompt
        p = next((q for q in prompts if name in (None, q["name"])), None)
        if p is None:
            say(f"[profile] --profile-prompt {name!r} is not one of"
                f" {[q['name'] for q in prompts]}")
            tp.close()
            return 2
        prof = profile_model(model, tok, dev, drafter, p, args.profile_prefill,
                             args.profile_iters, args.warmup, say)
        prof.update({"model": tag, "spec": args.spec, "decode": args.decode, "head": head_path,
                     "ctx": args.ctx, "draft_head": args.spec_draft_model})
        out_path = args.out or os.path.join(os.environ.get("PYI_JOB_OUT", "."),
                                            f"spec_profile_{tag}.json")
        if tp.is_main:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(prof, f)
            say(f"[profile] wrote {out_path}", flush=True)
        tp.close()
        return 0 if prof.get("cost") else 1

    if args.instrument:                               # before the Sessions: they take these
        instrument(model, drafter, dev, tp.rank)

    sess_off = Session(model, tok)                     # the loop of today
    sess_on = Session(model, tok, drafter, controller)
    stop_ids = sorted(tok.eog_ids)

    control_modes = [m.strip() for m in args.control_decode.split(",") if m.strip()]
    bad = [m for m in control_modes if m not in DECODE_MODES]
    if bad:
        say(f"[spec_bench] --control-decode: unknown path(s) {bad},"
            f" known: {sorted(DECODE_MODES)}")
        tp.close()
        return 2

    if args.watch < 0:
        say(f"[spec_bench] --watch {args.watch}: seconds, or 0 to leave it off")
        tp.close()
        return 2
    WHERE["t0"] = time.perf_counter()
    watch = _watch(say, model, drafter, controller, args.watch) if args.watch > 0 else None

    recs, control = [], {}
    for p in prompts:
        rec = bench_one(model, tok, dev, sess_off, sess_on, controller, p,
                        args.max_tokens, args.warmup, stop_ids, trace=True, say=say)
        recs.append(rec)
        if rec.get("first_diff") is not None and control_modes:
            # the case C12 was written for: read the two rows that decided it, and ask the
            # same question of two paths with no drafter in them (both untimed)
            _mark(p["name"], "control", say)
            control[p["name"]] = _control(model, sess_off, p, prompt_ids(tok, p),
                                          args.max_tokens, stop_ids, control_modes,
                                          args.decode, say)
        if tp.is_main:
            print(json.dumps(rec, sort_keys=True), flush=True)

    if watch is not None:
        watch.set()               # the measurements are over: no watchdog for the summary
    # the drafter's own counters, out of the measurements: `desync` (the MTP head of S33)
    # is the first thing to look at when acceptance comes out below the reference's -- a
    # head that lost the model's hidden state costs proposals, never correctness
    dstats = {k: getattr(drafter, k) for k in ("steps", "desync")
              if getattr(drafter, k, None) is not None}
    if dstats:
        say(f"[spec_bench] drafter {args.spec}: "
            + ", ".join(f"{k} {v}" for k, v in sorted(dstats.items())), flush=True)

    out_path = args.out or os.path.join(os.environ.get("PYI_JOB_OUT", "."),
                                        f"spec_bench_{tag}.json")
    if tp.is_main:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"model": tag, "spec": args.spec, "spec_k": controller.k_max,
                       "spec_adaptive": controller.adaptive,   # k_max is a ceiling, not the k
                       "decode": args.decode, "ctx": args.ctx, "warmup": args.warmup,
                       "max_tokens": args.max_tokens, "greedy": GREEDY,
                       "prompt_set": args.prompts or "golden",   # which set these records are
                       "instrumented": bool(args.instrument),    # a diagnostic, not a row
                       "prompts": recs,
                       "control": control}, f)
    code = summarize(recs, args.spec, arm, say, control)
    if tp.is_main:
        say(f"[spec_bench] wrote {out_path}", flush=True)
    tp.close()
    return code


if __name__ == "__main__":
    sys.exit(main())
