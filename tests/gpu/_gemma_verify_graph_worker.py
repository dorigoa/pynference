"""S32 step 4 worker: the captured `verify` of Gemma-4-31B on the two GPUs (TP, under
torchrun). Launched by tests/gpu/test_gemma_verify_graph.py.

Three questions, in the order the card asks them, and in the order that survives a window
cut short (the S31-8 lesson: the verdict first, the milliseconds last):

* `CAPTURE` -- the lazy capture of the two widths of `verify_graph_ts`: the first block of a
  width captures and says what that step cost (the card's trap: it must stay out of the
  timings), the blocks after it replay. A block wider than every graph (`T` = 4, 8) stays
  eager and adds no graph, and `_pick_verify_graph` is shown deciding that -- including the
  `pos0 + t <= max_ctx` guard, which is host-side and needs no device call.
* `RES` -- C12 between the graph and the eager body on **one and the same state**: the same
  prefill, the same block of rows, then 32 greedy decode steps driven by the same tokens.
  Three things are compared: the `T` logits rows the `verify` returned, the `last_hidden` rows
  of C11 it leaves behind (the drafter of S33 reads those, and job S32-1 found a stale
  pointer exactly there), and the logits of the steps that follow a `rollback` into the block
  -- because a ring row the graph path did not give back is invisible in the rows and shows up
  at once in the steps over it. Gate: C12 per row (|delta| <= 2e-2 on the 10 highest logits,
  same greedy token, or a near tie of the eager path), C12 per step for a block whose width is
  the graph's own -- bit-exact there, since it is the same kernels on the same shapes -- and
  for a **padded** block C12 at step 0 plus `token_gate` over the whole walk, because a wider
  tiling is a rounding apart and the walk amplifies it (`one_case`). `use_graph` is raised for
  the `verify` call alone, so what is being
  compared is the graph and not another decode path. The cases cover a proposal shorter than
  the graph that runs it (`T2/g3pad`: the padding row the graph writes must be given back by
  the `rollback` too), and lengths crossing the 1024-slot ring from both sides.
* `TIME` -- one `verify` + `rollback` per T, with the graph and eager, after the capture, so
  the capture cost is out. `c(T)` = verify / one decode step, the number S31 gated at 1.6,
  read against a decode step measured on the same path (graph for graph, eager for eager).

`STATIC` proves the other trap the card names: the rows a replay returns are one static
buffer, and the next replay overwrites them. The worker holds the tensor it was given without
copying it, replays with another block, and shows that the held rows moved while the copy
taken from them kept the old ones. `AGOUT` watches the transport: `parallel.TP._buf` hands out
a **new** tensor when a bigger message arrives, and a captured graph records the address it was
captured with -- so the widest gather of this model (`spec_max` rows, taken by
`Gemma4._prewarm_spec_gather` at the first capture) must already be sized when the first graph
exists, and must never move again. The decode graph, captured last, is the message that would
have grown it.

Every decision here is host-side (the lengths, the blocks, `kept`, the phase order) or comes
from the gathered logits, so the two ranks cannot disagree about it (3.4), and both print a
verdict line of their own at the end: job S31-12 is why (`say` spoke only on rank 0, rank 1
raised, and the log had no number of rank 1's to read).

GEMMA_VERIFY_LEVEL=short trims the battery to one length, two cases and 8 steps and drops the
timings: that is what the whole `pytest tests/gpu` suite runs.
GEMMA_GRAPH_LENGTHS="1023,1500" reruns a few lengths only, after an attempt that died
part-way (the same rescue as the S31 worker).

Run only inside a GPU job (2.4).
"""
import faulthandler
import os
import random
import signal
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pynference.gguf import GGUFFile                      # noqa: E402
from pynference.models import load_model                  # noqa: E402
from pynference.parallel import TP                        # noqa: E402
from pynference.tokenizer import load_tokenizer           # noqa: E402

import _gemma_verify_worker as W                          # noqa: E402

# Both read from the environment here, not taken from `W`: a sibling module reads that
# environment at *its* import, which may have happened earlier in the same process (the CPU
# test of this battery imports it twice, and the first import would win). Same variable, same
# default, so a job still sets one thing: `GEMMA_VERIFY_LEVEL=short` for the whole suite.
MODEL = os.environ.get("GEMMA_GGUF", "/nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf")
LEVEL = os.environ.get("GEMMA_VERIFY_LEVEL", "full")
FULL_LENGTHS = [5, 1020, 1023, 1024, 1500]
FULL_CASES = [(2, (2,)), (3, (3,)), (2, (3,))]            # (block rows, verify_graph_ts)
TIME_TS = (2, 3, 4, 8)          # the two widths, one above them, and the widest verify there is
SEED = 20251202
LOAD_WATCHDOG = 900             # the same 60 GB of weights the S31 worker loads


def lengths_from_env(default):
    out = [int(x) for x in os.environ.get("GEMMA_GRAPH_LENGTHS", "").replace(",", " ").split()]
    return out or list(default)


LENGTHS = lengths_from_env(FULL_LENGTHS if LEVEL == "full" else [1023])
CASES = FULL_CASES if LEVEL == "full" else [(2, (2,)), (2, (3,))]
STEPS = 32 if LEVEL == "full" else 8          # decode steps compared after the rollback
DO_TIME = LEVEL == "full" and LENGTHS == FULL_LENGTHS


def watchdog():
    """A phase budget ~10x its honest cost: far from a false alarm, near enough that a
    collective which never returns costs minutes and leaves the stacks in the log."""
    W.arm(420 if DO_TIME else 240)


def case_name(T, widths):
    """The name a case gets in the log: which of the widths runs the block, and whether that
    graph pads it. `eager` for a block wider than every graph -- there is no graph to name."""
    cand = [t for t in widths if T <= t]
    if not cand:
        return f"T{T}/eager"
    g = min(cand)
    return f"T{T}/g{g}" + ("pad" if g > T else "")


def ag_out(tp):
    """(address, elements) of the head-gather buffer, or None: what a captured graph would be
    left reading if the transport handed out a new one (module docstring, `AGOUT`)."""
    b = getattr(tp, "_bufs", {}).get(("ag_out", torch.float32))
    return None if b is None else (b.data_ptr(), b.numel())


def prefill(model, ids):
    """A fresh context of exactly these tokens: the state every round of this worker starts
    from. Rebuilt rather than rewound -- `rollback` legally stops at `pos0 + 1`, and a
    re-prefill is a few milliseconds that no measurement here reads."""
    model.reset()
    model.forward(ids)
    return model.n_past


def capture_phase(model, tok, tp, say):
    """The widths of `verify_graph_ts` are captured by the blocks that first ask for them, and
    nothing else is. Returns (ok, the cost of the capturing call per width)."""
    ts = tuple(model.verify_graph_ts)
    say(f"[gvg] capture: verify_graph_ts={ts}, verify graphs at start {sorted(model._vgraphs)},"
        f" decode graph: {model._graph is not None} {time.strftime('%T')}", flush=True)
    ids = W.prompt_ids(tok, 64)
    costs, ok = {}, True
    for T in TIME_TS:
        rows = [1000 + i for i in range(T)]
        pick = model._pick_verify_graph(T, len(ids))
        seen = []
        for _ in ("capturing", "next"):
            base = prefill(model, ids)
            t0 = time.perf_counter()
            model.verify(rows)
            torch.xpu.synchronize(tp.device)
            seen.append((time.perf_counter() - t0) * 1e3)
            model.rollback(base + 1)
        first, again = seen
        costs[T] = (pick, first)
        captured = T in model._vgraphs
        good = captured == (pick == T and T in ts)         # only an exact width is captured
        ok = ok and good
        say(f"CAPTURE T={T} pick={pick} graph={captured}  the capturing step {first:8.1f} ms"
            f"  the next one {again:6.2f} ms -> {'OK' if good else 'WRONG'}", flush=True)
    graphs = sorted(model._vgraphs)
    want = sorted(t for t in ts if t <= model.spec_max and t <= model.cfg.window)
    if graphs != want:
        say(f"[gvg] WRONG graphs {graphs}, expected {want}", flush=True)
        ok = False
    # the max_ctx guard, host-side: the padding rows of a graph must not pass max_ctx
    near = [(T, model._pick_verify_graph(T, model.max_ctx - 1)) for T in TIME_TS]
    just = [(T, model._pick_verify_graph(T, model.max_ctx - 4)) for T in TIME_TS]
    if [p for _, p in near] != [None] * len(TIME_TS):
        say(f"[gvg] WRONG pick at pos0 = max_ctx-1: {near}", flush=True)
        ok = False
    say(f"CAPTURE pick at pos0=max_ctx-1 {near} (all None: the guard) and at max_ctx-4 {just}"
        f" (the control), graphs now {graphs} -> {'OK' if ok else 'WRONG'}", flush=True)
    return ok, costs


def static_phase(model, tok, tp, say):
    """The card's other trap: the rows a replay returns are one buffer, and the next replay
    overwrites them. Nothing else gates on this, but the worker must not be fooled by it."""
    ids = W.prompt_ids(tok, 64)
    prefill(model, ids)
    held = model.verify([1002, 1003])             # NOT copied, on purpose
    mine = held[0, :8].clone()
    torch.xpu.synchronize(tp.device)
    model.verify([1004, 1005])                    # the next replay
    torch.xpu.synchronize(tp.device)
    moved = not torch.equal(mine, held[0, :8])    # the alias holds the new rows, mine the old
    say(f"STATIC the rows handed out were rewritten in place by the next replay, the copy kept"
        f" the earlier ones -> {'OK' if moved else 'WRONG, they came out fresh copies'}",
        flush=True)
    return moved


def one_case(model, tok, ids, T, widths, kept, say):
    """One (length, case): the eager body and the graph on the same state, compared on the
    `verify` rows and on the `STEPS` decode steps that follow the same rollback.

    Two gates on the steps, because the two cases run two different things. A block of exactly
    `T` rows runs on a graph of the same width: the same kernels, the same shapes, the same
    addresses, so the replay owes the eager body its bits (S32-1: `bit 32/32`, `rows dmax 0`).
    A **padded** block runs a wider shape instead -- rows 0..T-1 of a `T+k` row pass are a
    different tiling of the same math, and come out a rounding apart (job S32-1: rows
    2e-3..6e-3) -- and every step over those rows amplifies that, which is the `drift` S31
    measured, wrote about next to `GROWN_REL_LIM`, and stopped gating per step. What a padded
    block still owes: the state right behind the block, where a cache row the `rollback` did
    not give back lands at once (step 0, and the third wrong-graph failure mode of
    `tests/cpu/test_gemma_graph_battery.py`), and the greedy sequence, at every step."""
    name = case_name(T, widths)
    padded = name.endswith("pad")
    rows = list(ids[-T:])
    had_ts = "verify_graph_ts" in model.__dict__
    old_ts = model.verify_graph_ts
    model.verify_graph_ts = widths
    try:
        model.use_graph = False
        pos0 = prefill(model, ids)
        e_rows = model.verify(rows).float().cpu().clone()
        e_h = model.last_hidden.float().cpu().clone()
        model.rollback(pos0 + 1 + kept)
        e_lg, fed = W.steps(model, int(e_rows[kept].argmax()))

        pos0 = prefill(model, ids)
        model.use_graph = True                    # the graph wraps the verify, nothing else
        g_rows = model.verify(rows).float().cpu().clone()   # clone: the replay rewrites it
        g_h = model.last_hidden.float().cpu().clone()
        model.use_graph = False
        model.rollback(pos0 + 1 + kept)
        g_lg = W.steps_driven(model, fed)         # the same decode body as the reference
    finally:
        if not had_ts:
            model.__dict__.pop("verify_graph_ts", None)
        else:
            model.verify_graph_ts = old_ts
        model.use_graph = False

    dmax, gmin, tok_ok, bit, bad = 0.0, 1.0, 0, 0, []
    for i, (a, b) in enumerate(zip(g_rows, e_rows)):
        ok, d, gap, same = W.c12(a, b)
        dmax, gmin = max(dmax, d), min(gmin, gap)
        tok_ok += same
        bit += bool(torch.equal(a, b))
        if not ok:
            bad.append(f"row{i}")
    hmax = float((g_h - e_h).abs().max())
    s_dmax, s_bit, s_tok, s_bad, walk = 0.0, 0, 0, [], []
    for i, (a, b) in enumerate(zip(g_lg, e_lg)):
        ok, d, gap, same = W.c12(a, b)
        s_dmax = max(s_dmax, d)
        s_bit += bool(torch.equal(a, b))
        s_tok += same
        walk.append((same, gap))
        if not ok and (not padded or i == 0):
            s_bad.append(f"step{i}")
    walk_ok, ties = W.token_gate(walk)            # C12 clause 2, the S31 gate on a walk
    # the name of every step the sequence parted and no near tie excuses (S31's `parted`)
    names = bad + s_bad + ([] if walk_ok else [f"tok{i}" for i in ties
                                               if walk[i][1] >= W.GAPLIM]) \
        + (["hidden"] if hmax >= W.DLIM else [])
    say(f"RES len={len(ids)} {name} kept={kept} pos0={pos0}"
        f" | rows dmax {dmax:.1e} gapmin {gmin:.3f} tok {tok_ok}/{T} bit {bit}/{T}"
        f" | hidden {hmax:.1e} | steps dmax {s_dmax:.1e} tok {s_tok}/{STEPS} bit"
        f" {s_bit}/{STEPS} -> {'OK' if not names else 'C12 ' + ','.join(names)}", flush=True)
    return not names


def equiv_phase(model, tok, say):
    rng = random.Random(SEED)                     # host-side, seeded: the ranks agree (3.4)
    ok = True
    for L in LENGTHS:
        ids = W.prompt_ids(tok, L)
        for (T, widths) in CASES:
            kept = rng.randrange(T)
            ok = one_case(model, tok, ids, T, widths, kept, say) and ok
        say(f"[gvg] len {L} done {time.strftime('%T')}", flush=True)
    return ok


def timing_phase(model, tok, tp, say, costs):
    """Verify + rollback per T, graph and eager, with the capture already paid for."""
    dev = tp.device
    ids = W.prompt_ids(tok, 1024)
    dt = {}
    for gu in (True, False):
        model.use_graph = gu
        model.reset()
        model.forward(ids[:512])
        dt[gu] = W.timed(lambda: model.decode(1000), dev)   # the first call captures the decode
    say(f"TIME decode  : graph {dt[True] * 1e3:6.2f} ms/step"
        f"  eager {dt[False] * 1e3:6.2f} ms/step", flush=True)
    for T in TIME_TS:
        rows = list(range(1000, 1000 + T))
        res = {}

        def step(rows=rows):
            pos0 = model.n_past
            model.verify(rows)                    # every round the same state, the same rows
            model.rollback(pos0 + 1)

        for gu in (True, False):
            model.use_graph = gu
            pick = model._pick_verify_graph(T, 512) if gu else None
            model.reset()
            model.forward(ids[:512])
            res[gu] = (W.timed(step, dev, n=20, warm=4), pick)   # the warm-up pays a capture
        model.use_graph = False
        (g, pg), (e, _) = res[True], res[False]
        say(f"TIME T={T:<2d}     : graph {g * 1e3:6.2f} ms  eager {e * 1e3:6.2f} ms"
            f"  saved {(1 - g / e) * 100:5.1f}%  c(graph) {g / dt[True]:4.2f}"
            f"  c(eager) {e / dt[False]:4.2f}  pick={pg}"
            f"  [the step that captured paid {costs.get(T, (0, 0.0))[1]:7.1f} ms, excluded]",
            flush=True)
    say("[gvg] the goal c(4) <= 1.60 is S31's and is gated in its battery; the c(graph) column"
        " above is what one speculative step costs on this path now", flush=True)
    return True


@torch.inference_mode()
def main():
    faulthandler.register(signal.SIGTERM, all_threads=True, chain=True)
    W.arm(LOAD_WATCHDOG)
    tp = TP()
    say = (lambda *a, **k: None) if not tp.is_main else print
    say(f"[gvg] ranks up, loading {MODEL} {time.strftime('%T')}", flush=True)
    g = GGUFFile(MODEL)
    tok = load_tokenizer(g)
    model = load_model(g, tp, max_ctx=8192)
    model.fast_decode, model.use_graph = True, False      # no graph until a phase asks
    W.CHECK = STEPS          # `steps`/`steps_driven` read that module's constant
    say(f"[gvg] level={LEVEL} lengths={LENGTHS} cases={[case_name(t, w) for t, w in CASES]}"
        f" steps={STEPS} time={DO_TIME} window={model.cfg.window} spec_max={model.spec_max}"
        f" max_ctx={model.max_ctx} graphs={tuple(model.verify_graph_ts)}"
        f" load={model.load_seconds:.0f}s {time.strftime('%T')}", flush=True)

    torch.xpu.synchronize(tp.device)
    torch.xpu.empty_cache()
    watchdog()
    model.reset()
    model.forward(W.prompt_ids(tok, 5))        # the first real steps, all of them eager
    torch.xpu.synchronize(tp.device)
    before = ag_out(tp)
    say(f"[gvg] warm-up ok, graphs {sorted(model._vgraphs)} ag_out {before}"
        f" {time.strftime('%T')}", flush=True)

    watchdog()
    model.use_graph = True
    ok_cap, costs = capture_phase(model, tok, tp, say)
    after_cap = ag_out(tp)
    model.use_graph = False
    say(f"AGOUT before the first capture {before}, after {after_cap}", flush=True)
    wide = model.spec_max * (model.v1 - model.v0) * tp.world
    if after_cap is None or after_cap[1] < wide:
        say(f"[gvg] WRONG ag_out {after_cap}: the widest gather a verify can send"
            f" ({wide} elements) was never taken, so a wider block would move it under the"
            f" graphs and leave them reading freed memory", flush=True)
        ok_cap = False

    watchdog()
    model.use_graph = True
    ok_static = static_phase(model, tok, tp, say)
    after_static = ag_out(tp)
    model.use_graph = False

    watchdog()
    ok = equiv_phase(model, tok, say)

    if DO_TIME:
        watchdog()
        ok = timing_phase(model, tok, tp, say, costs) and ok
    after_time = ag_out(tp)
    if len({after_cap, after_static, after_time}) != 1:
        say(f"[gvg] WRONG ag_out moved once a graph existed: {after_cap} -> {after_static}"
            f" -> {after_time}: the graphs captured before it point at freed memory", flush=True)
        ok = False
    ok = ok_cap and ok_static and ok

    faulthandler.cancel_dump_traceback_later()
    if not ok:
        print(f"[gvg] rank {tp.rank} FAILED (capture {ok_cap}, static {ok_static},"
              f" C12 {ok}): see the CAPTURE/STATIC/RES lines above", flush=True)
        raise SystemExit("see the CAPTURE/STATIC/RES lines above")
    print(f"[gvg] rank {tp.rank}: capture, static, C12 all OK", flush=True)
    say("ALL OK", flush=True)
    tp.close()


if __name__ == "__main__":
    main()
