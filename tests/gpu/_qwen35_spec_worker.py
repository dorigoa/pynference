"""S36 step 4 worker: the speculative **loop** of `Session._generate_spec` with the real
Qwen3.8-27B weights, on the two GPUs (TP, under torchrun). Launched by
tests/gpu/test_qwen35_spec.py.

Why this exists. The arms of `bench/spec_bench.py` that run the loop have never finished on
this model (job S36-1: five arms dead on a 1200 s `timeout`; job S36-3: the same three of
them, cut by the `--watch` watchdog with `n_past` frozen, on `graph`, on `ngram` and on
`--decode torch`), while `verify`/`rollback` alone are green at 2 ranks in
`tests/gpu/_qwen35_rollback_worker.py` (T = 2/4/8) and the `off` arm of *the same bench
process* is fine. The bench's stacks cannot separate the two hypotheses because everything
here is asynchronous: `verify` queues a kernel pass and returns, so the thread that parks is
whichever one first reads a device value back -- `pynference/sampling.py:20`,
`logits.float().cpu()`, in both of S36-3's dumps -- and not the one that queued the work that
never came back. Both ranks park there, so even the "the ranks diverged on a collective"
reading stays unproven, and the device stays poisoned for every arm that follows.

So this worker does the one thing a bench run cannot: it puts a `torch.xpu.synchronize()`
around every `verify`/`rollback`/`draft`/`accept` (see `instrument`), which costs a few tens
of milliseconds per cycle and buys a log line that **names the operation** that did not
return, printed before it.

The phases, in the order that costs least and answers most. Each is self-sufficient -- it
prefills its own text, so `QWEN_SPEC_FROM=<phase>` restarts the run anywhere -- and each is
closed by a synchronize and a `PHASE <name> ok in Xs` line, under its own `faulthandler`
watchdog that aborts the process rather than eating the window (the S31-6 lesson):

  canary              the three collectives at the sizes and dtypes this loop uses, warmed and
                      timed, then the `_buf` map. If a plain `all_gather` of 4 rows of a
                      vocab-split head hangs here, nothing below is the model's fault.
  verify-alone        `verify` at T = k+1 and `rollback`, `ROUNDS` rounds, fused decode, no
                      graph captured in this process: the S35 battery's situation, reached in
                      a process that is otherwise like the bench's.
  graph-decode        the bench's `off`: capture the decode graph and replay it for `TOKENS`
                      steps. `off` has never failed, so this is the control.
  verify-after-graph  `QWEN_SPEC_DECODE` single-token steps first (that is what captures the
                      decode graph in this process), then `verify` + `rollback` while it is live
                      -- the first thing the bench's `on` arm does that no test of this section
                      has ever done on this model. Self-sufficient, so it runs in `short`
                      without `graph-decode`. The block is put back with `rollback`, as the loop
                      puts it back.
  loop-ngram          the real `Session` with the n-gram drafter: the loop, no head, no new
                      weight loaded.
  loop-mtp            the same with `MTPDrafter(load_head(model))`.
  loop-mtp-fused      the same, fused decode without a graph (the path `regress.sh` runs),
                      which is where the loop would have to live if the capture is the problem.
  long-graph-then-loop
                      the bench's own sequence, not an imitation of it (S36's Aggiunta 1): the
                      `code-write` prompt at its full length, the `off` session run twice at
                      `LONG_TOKENS` (the warmup and the run of `_timed`, ~512 graph replays),
                      then a second `Session` with the n-gram drafter on the **same** model,
                      reset, prefilled, and put through the loop. Job S36-5 died on the first
                      `verify` of that second session (`517 verify T=4`, no `done`) after
                      exactly that; the `long` level runs this alone, with
                      `PYI_VERIFY_SYNC=1` (`pynference/models/qwen35.py:_vprobe`) naming every
                      operation the `verify` queues, so the last line in the log is the kernel
                      that never came back.

The loop phases print one line per cycle and end with the drafter's and the controller's
counters, which is the reading `--watch` gave the job: `blocks 0` with `steps 3` says the head
drafted and no cycle ever committed, and `blocks 2` with `accepted 1` says the opposite.

Text: the C15 golden prompts, and a loop phase prefills its slice **twice** -- an n-gram
drafter on unrepeated ids proposes nothing, `engine.py:164` then takes the `not draft` branch,
and the phase would measure `forward` instead of the `verify` it is here for.

`QWEN_SPEC_LEVEL` picks the phase list and the loop length: `short` (the default, and what
`pytest tests/gpu` runs -- cheap on purpose, since the point of this worker is that a window
can afford it several times) is the canary, the first verify after a capture and the two
loops at 8 tokens; `long` is the canary plus the bench's own sequence, at 24, which is the
diagnosis of S36 and costs the ~512 replays that precede it; `full` runs all eight phases at
24. `QWEN_SPEC_TOKENS`, `QWEN_SPEC_LONG` (the `LONG_TOKENS` of each of the two `off` runs),
`QWEN_SPEC_FROM`,
`QWEN_SPEC_K` (the block depth: 3, the `--spec-k` of every arm that died),
`QWEN_SPEC_ROUNDS` and `QWEN_SPEC_DECODE` (the steps that capture the graph) override the rest.

Run only inside a GPU job (2.4).
"""
import faulthandler
import json
import os
import signal
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from pynference.engine import Session                           # noqa: E402
from pynference.gguf import GGUFFile                            # noqa: E402
from pynference.models import load_model                        # noqa: E402
from pynference.models.qwen35 import verify_sync_flag           # noqa: E402
from pynference.parallel import TP                              # noqa: E402
from pynference.spec import make_spec                           # noqa: E402
from pynference.tokenizer import chat_prompt, load_tokenizer    # noqa: E402

MODEL = os.environ.get("QWEN_GGUF", "/nvme/gguf/qwen3.8/Qwen3.8-27B-Q8_0.gguf")
LEVEL = os.environ.get("QWEN_SPEC_LEVEL", "short")
FULL = ("canary", "verify-alone", "graph-decode", "verify-after-graph",
        "loop-ngram", "loop-mtp", "loop-mtp-fused", "long-graph-then-loop")
SHORT = ("canary", "verify-after-graph", "loop-ngram", "loop-mtp")
LONG = ("canary", "long-graph-then-loop")   # the S36 diagnosis: nothing else pays 512 replays
LEVELS = {"short": SHORT, "long": LONG, "full": FULL}
CTX = int(os.environ.get("QWEN_SPEC_CTX", "1024"))   # the bench's `--ctx` default (1024): a
# phase that hangs here has to hang for the same reason the arm that died did, and 1024 rows is
# also what makes the `verify` workspace (`_init_verify`) the size the arms paid for
PROMPT = 128                     # ids of real text a phase prefills (x2 in the loop phases)
K = int(os.environ.get("QWEN_SPEC_K", "3"))
TOKENS = int(os.environ.get("QWEN_SPEC_TOKENS", "24" if LEVEL in ("full", "long") else "8"))
ROUNDS = int(os.environ.get("QWEN_SPEC_ROUNDS", "3" if LEVEL == "full" else "2"))
# the two `off` runs of `long-graph-then-loop`: `--max-tokens` default of the arms that died,
# twice because `_timed(warmup=1)` runs its argument twice -- ~512 graph replays, which is how
# many the dying arm of job S36-5 had behind it when its first `verify` never came back.
LONG_TOKENS = int(os.environ.get("QWEN_SPEC_LONG", "256"))
DIAG_PROMPT = "code-write"    # the prompt of that arm (`text`, not `messages`: full encode)
DECODE_STEPS = int(os.environ.get("QWEN_SPEC_DECODE", "8"))
GREEDY = {"temp": 0.0, "top_k": 40, "top_p": 0.95, "min_p": 0.0, "seed": 1234}
LOAD_WATCHDOG = 900
# per phase, generous: the watchdog exists to turn a silent 24-minute hole in the log into a
# stack, not to interrupt work that is merely slow (a 4-row `verify` here is ~0.1 s).
WATCHDOG = {"canary": 180, "verify-alone": 420, "graph-decode": 420,
            "verify-after-graph": 420, "loop-ngram": 600, "loop-mtp": 600,
            "loop-mtp-fused": 600,
            # ~512 replays, a capture and the loop under `PYI_VERIFY_SYNC`, which waits for the
            # device after every operation of a `verify` (a few hundred per block): the pass
            # this watchdog guards is the slowest thing this worker does on purpose.
            "long-graph-then-loop": 900}
PROMPTS = json.loads(open(os.path.join(ROOT, "tests", "golden",
                                       "spec_prompts.json"), encoding="utf-8").read())


def phases_from_env():
    """The phase list of the level, cut at `QWEN_SPEC_FROM=<phase>`: after a watchdog abort a
    fresh process can resume where the log stopped instead of paying the load twice to prove
    the same phase again."""
    if LEVEL not in LEVELS:            # a typo here must not quietly run the cheap level
        raise SystemExit(f"QWEN_SPEC_LEVEL={LEVEL!r}: levels are {' '.join(LEVELS)}")
    default = list(LEVELS[LEVEL])
    frm = os.environ.get("QWEN_SPEC_FROM", "").strip()
    if not frm:
        return default
    if frm not in default:
        raise SystemExit(f"QWEN_SPEC_FROM={frm!r}: phases are {' '.join(default)}")
    return default[default.index(frm):]


def prompt_ids(tok, reps=1):
    """`reps` copies of a slice of the golden text (module docstring: the loop phases need the
    repetition, or the n-gram drafter has nothing to propose and `verify` is never called)."""
    text = " ".join(chat_prompt(p["messages"]) if "messages" in p else p["text"]
                    for p in PROMPTS)
    return tok.encode(text)[:PROMPT] * reps


def bench_ids(tok, name):
    """The ids of one golden prompt, exactly as `bench/spec_bench.py:prompt_ids` encodes it: the
    whole text, chat-wrapped when the prompt has messages, no truncation. `long-graph-then-loop`
    runs on these because the question is why **that** run dies, and a slice of a joined prompt
    would be a different prefill (a different `pos0`, a different cache, a different `T`)."""
    p = [p for p in PROMPTS if p["name"] == name]
    if not p:
        raise RuntimeError(f"no {name!r} prompt in tests/golden/spec_prompts.json")
    p = p[0]
    return tok.encode(chat_prompt(p["messages"]) if "messages" in p else p["text"])


# ------------------------------------------------------- the instrumentation (the point of it)
def instrument(model, drafter, tp, say, tag, forward=False):
    """Wrap `verify`/`rollback` (and, in the loop phases, `forward` and the drafter's
    `draft`/`accept`) with a synchronize and a line printed **before** the call.

    Before, not after: the call that hangs is the one whose line has no successor, and the
    synchronize makes sure the hang is attributed to the operation that queued it instead of
    to the next host read (module docstring). The counters make the phase readable against the
    bench's `--watch` lines: `draft k=3 -> verify T=4 -> rollback keep=100` is one cycle.

    `forward` is wrapped in the loop phases only: `engine.py:159` runs a plain `forward` when
    the drafter proposes nothing, and without a line for it a hang there would be silent --
    which is exactly the reading S36-3's `ngram` diag left (a hang with no `verify` in it
    cannot be told from a hang inside the first `verify`).

    The return value is the per-operation count, taken where the line is taken -- before the
    call, so the operation that hangs is counted too. A phase uses it to **require** the
    operation it is about: `long-graph-then-loop` is a false green if the n-gram drafter never
    proposed and the loop ran on plain `forward`s, and no line of the log says so from outside
    (`test_qwen35_spec_worker_phases.py` holds that contract)."""
    n = [0]
    counts = {}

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
            counts[name] = counts.get(name, 0) + 1
            say(f"[{tag}] {n[0]:3d} {name} {label(name, a)} ...", flush=True)
            t0 = time.perf_counter()
            out = fn(*a, **k)
            torch.xpu.synchronize(tp.device)
            say(f"[{tag}] {n[0]:3d} {name} done {time.perf_counter() - t0:.3f}s", flush=True)
            return out
        return call

    step = ("forward", "verify", "rollback") if forward else ("verify", "rollback")
    for obj, names in ((model, step), (drafter, ("draft", "accept"))):
        if obj is not None:
            for name in names:
                setattr(obj, name, wrap(name, getattr(obj, name)))
    return counts


def bufs(tp, say, tag):
    """The persistent collective buffers of `parallel.TP._buf`: purpose, dtype, room, address.

    Two of the three signatures the bench died on are oneCCL registration errors
    (`UR_RESULT_ERROR_OUT_OF_RESOURCES`, `UR_RESULT_ERROR_DEVICE_LOST`), and `_buf` gives up
    an address as soon as a message is wider than what it holds -- which is what the S35
    worker's `prewarm_verify_buffers` exists to avoid doing while the weights hold the device.
    Printed at every phase edge, this map says whether `verify` grew a buffer at all at k = 3
    (it should not: 4 rows of a 124160-word slice stay under the 1<<20 floor) and whether the
    graph capture moved one."""
    for (key, dt), b in sorted(getattr(tp, "_bufs", {}).items(), key=lambda kv: str(kv[0])):
        say(f"[buf {tag}] {key}/{str(dt).split('.')[-1]:>7} numel {b.numel():>9}"
            f" ptr 0x{b.data_ptr():012x}", flush=True)


def counters(tag, sess, drafter, model, say):
    """The loop's own reading, in the words `--watch` used, so the two logs can be compared."""
    st = sess.controller.stats() if sess.controller is not None else {}
    say(f"[{tag}] ctx={len(sess.tokens)} n_past={model.n_past}"
        f" blocks={st.get('blocks')} drafted={st.get('drafted')}"
        f" accepted={st.get('accepted')}"
        f" drafter.steps={getattr(drafter, 'steps', '-')}"
        f" drafter.desync={getattr(drafter, 'desync', '-')}", flush=True)


# ------------------------------------------------------------------------- the decode paths
def set_paths(model, path):
    """The three ways the bench runs a step, named after its `--decode` values: `graph` is
    what the dead arms used (fused + XPUGraph), `fused` what `regress.sh` runs, `torch` what
    the third dead arm asked for."""
    model.fast_decode = path != "torch"
    model.use_graph = path == "graph"
    return path


# ------------------------------------------------------------------------------- the phases
def canary(tp, model, say):
    """The three collectives of the loop, at their sizes and dtypes, warmed then timed.

    `all_reduce` carries a layer's residual (the target's `verify` a T-row one, the MTP head
    a 1-row one), `all_gather` the vocab-split head (1 row for a step, T for a `verify`), and
    `broadcast` the device token the drafter hands to the ranks (int32, k of them)."""
    dev, lv = tp.device, model.v1 - model.v0
    T = K + 1
    probes = [("all_reduce (1,n_embd)",
               lambda: tp.all_reduce(torch.zeros(1, model.cfg.n_embd, device=dev))),
              ("all_reduce (T,n_embd)",
               lambda: tp.all_reduce(torch.zeros(T, model.cfg.n_embd, device=dev))),
              ("all_gather (1,vocab_l)",
               lambda: tp.all_gather(torch.zeros(1, lv, device=dev))),
              ("all_gather (T,vocab_l)",
               lambda: tp.all_gather(torch.zeros(T, lv, device=dev))),
              (f"broadcast k={K}",
               lambda: tp.broadcast(torch.zeros(K, device=dev, dtype=torch.int32), 0))]
    for name, fn in probes:
        for rep in range(2):
            t0 = time.perf_counter()
            fn()
            torch.xpu.synchronize(dev)
            say(f"[canary] {name} {'warm' if rep == 0 else 'timed'}"
                f" {(time.perf_counter() - t0) * 1e3:.1f}ms", flush=True)
    bufs(tp, say, "canary")


def decode_steps(model, tok, say, tag, n):
    """`n` single-token steps: the decode path. With `use_graph` the step is captured on the
    first call and replayed after (`qwen35.py:595`), so this is what makes a graph live in this
    process. Timed as one block and read back each step, as the sampler does: the capture costs
    seconds, a replay milliseconds, and a log line that separates the two is a datum for the
    `verify` that follows.

    It has to happen inside the phase, not in an earlier one: the `short` level runs
    `verify-after-graph` without ever running `graph-decode`, and a `verify` that was told it
    followed a capture but did not is worse than no measurement."""
    ids = prompt_ids(tok)
    t0 = time.perf_counter()
    for step in range(n):
        out = model.forward([ids[step % len(ids)]])
        int(out.argmax())                                   # the host read the sampler does
        torch.xpu.synchronize(model.tp.device)
    say(f"[{tag}] {n} decode steps {time.perf_counter() - t0:.2f}s,"
        f" graph {'captured' if getattr(model, '_graph', None) is not None else 'NOT captured'}",
        flush=True)


def verify_rounds(model, tok, say, tag, path):
    """Prefill, then `verify` k+1 rows and `rollback` to the first of them, `ROUNDS` times.

    The `verify` is the loop's: `[pending] + draft` is what `engine.py:171` passes, and the
    rollback keeps one row (`base + 1`), the widest the loop asks for. `path` says which decode
    runs before the rounds, which is the only difference between `verify-alone` (`fused`: no
    graph in this process, the S35 battery's situation) and `verify-after-graph` (`graph`:
    `DECODE_STEPS` steps capture the decode graph first, and the rounds then run while it is
    live -- the first thing the bench's `on` arm does that no test of this section has ever done
    on this model). No `Session`, so no drafter: a hang here has one fewer explanation."""
    set_paths(model, path)
    sess = Session(model, tok)                              # only for reset(): no drafter here
    sess.reset()
    ids = prompt_ids(tok)
    model.forward(ids)
    if path == "graph":
        decode_steps(model, tok, say, tag, DECODE_STEPS)
        if getattr(model, "_graph", None) is None:
            raise RuntimeError("the decode graph did not capture: this phase is not the "
                               "verify-after-a-capture it is named for")
    instrument(model, None, model.tp, say, tag)
    block = prompt_ids(tok)[17:17 + K]            # k proposals: `verify` runs k+1 rows
    for r in range(ROUNDS):
        base = model.n_past
        rows = model.verify([ids[-1]] + list(block))
        top = int(rows[0].argmax())
        model.rollback(base + 1)
        say(f"[{tag}] round {r} ctx={base} rows {tuple(rows.shape)} top0={top}", flush=True)
    say(f"[{tag}] ctx after the rounds={model.n_past}", flush=True)


def run_loop(model, tok, kind, say, tag, path, tokens):
    """`tokens` steps of the real loop (`Session.generate` with a drafter, or without one for
    `off`), instrumented. Same `k`, same greedy, same controller kind the bench pins
    (`adaptive=False`, which is what the fixed-k arms of the table run)."""
    set_paths(model, path)
    drafter, controller = make_spec(
        kind, K, model, warn=lambda msg: say(f"[{tag}] make_spec: {msg}", flush=True),
        adaptive=False)
    sess = Session(model, tok, drafter, controller)
    sess.reset()
    instrument(model, drafter, model.tp, say, tag, forward=True)
    ids = prompt_ids(tok, reps=2)
    t0 = time.perf_counter()
    out = sess.generate(ids, tokens, dict(GREEDY), sorted(tok.eog_ids))
    dt = time.perf_counter() - t0
    say(f"[{tag}] kind={kind} path={path} gen={len(out)} {dt:.2f}s"
        f" = {len(out) / max(dt, 1e-9):.1f} tok/s (with the per-op syncs)", flush=True)
    counters(tag, sess, drafter, model, say)


def long_graph_then_loop(model, tok, say, tag):
    """The bench's own sequence, up to the `verify` that has never come back (Aggiunta 1).

    `bench/spec_bench.py` dies there and this worker has never been there: the `off` arm of one
    prompt is run twice at `LONG_TOKENS` (`_timed`'s warmup and run, one `reset` for both), and
    the `on` arm -- a **second `Session` on the same model**, the n-gram drafter, the same
    prompt -- follows it. That is the whole difference from `verify-after-graph` and
    `loop-ngram`, which are green: those reset between the capture and the loop, this one does
    512 graph replays in between.

    The numbers line up with the dying arm of job S36-5 by construction, and that is the point:
    its last instrumented lines were `515 forward T=121`, `516 draft k=3`, `517 verify T=4` with
    no `done`, and 514 calls before them are exactly the two `off` runs of a 121-id prompt at 256
    steps (a prefill plus 256 single-token `forward`s each, `_generate_one`). So the first
    `verify` here is numbered 517 too, and if it does not come back the two logs can be read
    side by side, line against line.

    The instrumentation goes on **before** the runs and the `Session`s, as the bench puts it on
    (`spec_bench.py:994`): the 514 replays are wrapped too, because the arm that died was
    instrumented and their device syncs are part of the situation being reproduced. Under
    `PYI_VERIFY_SYNC=1` (`pynference/models/qwen35.py:_vprobe`) the `verify` then names every
    operation it queues, and the last line of the log names the kernel. No MTP head: the n-gram
    arm died too, and without a head there is one weight map less to explain.

    Fails if no `verify` happened: a green here with the loop running on plain `forward`s
    (`engine.py:163`, the drafter proposed nothing) would say nothing about the first `verify`
    and read like an answer."""
    set_paths(model, "graph")
    ids = bench_ids(tok, DIAG_PROMPT)
    if len(ids) + LONG_TOKENS + 2 > model.max_ctx:      # the bench's own room check
        raise RuntimeError(f"ctx {model.max_ctx} cannot hold {DIAG_PROMPT} at {LONG_TOKENS}"
                           f" steps ({len(ids)} + {LONG_TOKENS} + 2): this phase would be the"
                           f" arm that skips its prompt, not the one that died")
    drafter, controller = make_spec(
        "ngram", K, model, warn=lambda msg: say(f"[{tag}] make_spec: {msg}", flush=True),
        adaptive=False)
    counts = instrument(model, drafter, model.tp, say, tag, forward=True)
    off = Session(model, tok)                            # the bench's `sess_off`
    on = Session(model, tok, drafter, controller)        # ... and `sess_on`, same model
    say(f"[{tag}] {DIAG_PROMPT} = {len(ids)} ids, path=graph, off at {LONG_TOKENS} x2 then the"
        f" ngram loop at {TOKENS}: the first verify here is the 517th call, the number the"
        f" dying arm stopped at {time.strftime('%T')}", flush=True)
    steps = 0
    for label in ("warmup", "run"):                      # `_timed(warmup=1)`: one reset, two runs
        off.reset()
        t0 = time.perf_counter()
        out = off.generate(ids, LONG_TOKENS, dict(GREEDY), sorted(tok.eog_ids))
        torch.xpu.synchronize(model.tp.device)           # `_timed` brackets every run with `_sync`
        steps += len(out)
        say(f"[{tag}] off {label}: {len(out)} tokens {time.perf_counter() - t0:.2f}s,"
            f" graph steps so far {steps}/{2 * LONG_TOKENS}", flush=True)
        bufs(model.tp, say, f"{tag}-off-{label}")        # the addresses the verify will find
    on.reset()
    t0 = time.perf_counter()
    out = on.generate(ids, TOKENS, dict(GREEDY), sorted(tok.eog_ids))
    torch.xpu.synchronize(model.tp.device)
    say(f"[{tag}] on: {len(out)} tokens {time.perf_counter() - t0:.2f}s (with the per-op syncs)",
        flush=True)
    counters(tag, on, drafter, model, say)
    if not counts.get("verify"):
        raise RuntimeError(f"{TOKENS} loop steps and no verify at all: the n-gram drafter"
                           " proposed nothing, so nothing here tested the first verify after"
                           f" {steps} replays")


def plan_for(model, tok, say):
    """Phase name -> the call that runs it, as one dict and not inline in `main`.

    A phase a level names but this dict does not know costs a `KeyError` in the middle of a
    window, after the ~2 minutes of load: `tests/cpu/test_qwen35_spec_worker_phases.py` asks
    that question on CPU instead, for every level, together with the watchdog of each phase.
    The canary takes its `tp` from the model so that a CPU test can build this dict with no
    device: the lambdas are never called there, only looked up."""
    return {"canary": lambda: canary(model.tp, model, say),
            "verify-alone": lambda: verify_rounds(model, tok, say, "verify-alone", "fused"),
            "graph-decode": lambda: run_loop(model, tok, "off", say, "graph-decode",
                                             "graph", TOKENS),
            "verify-after-graph": lambda: verify_rounds(model, tok, say,
                                                        "verify-after-graph", "graph"),
            "loop-ngram": lambda: run_loop(model, tok, "ngram", say, "loop-ngram",
                                           "graph", TOKENS),
            "loop-mtp": lambda: run_loop(model, tok, "mtp", say, "loop-mtp", "graph", TOKENS),
            "loop-mtp-fused": lambda: run_loop(model, tok, "mtp", say, "loop-mtp-fused",
                                               "fused", TOKENS),
            "long-graph-then-loop": lambda: long_graph_then_loop(model, tok, say,
                                                                 "long-graph-then-loop")}


def main():
    faulthandler.register(signal.SIGTERM, all_threads=True, chain=True)
    faulthandler.dump_traceback_later(LOAD_WATCHDOG, exit=True)
    tp = TP()
    say = (lambda *a, **k: None) if not tp.is_main else print
    say(f"[qwen35spec] ranks up, loading {MODEL} {time.strftime('%T')}", flush=True)
    g = GGUFFile(MODEL)
    tok = load_tokenizer(g)
    model = load_model(g, tp, max_ctx=CTX)
    phases = phases_from_env()
    say(f"[qwen35spec] level={LEVEL} phases={' '.join(phases)} k={K} tokens={TOKENS}"
        f" rounds={ROUNDS} ctx={CTX} spec_max={model.spec_max} off_runs={LONG_TOKENS}x2"
        f" verify_probe={'on (PYI_VERIFY_SYNC)' if verify_sync_flag() else 'off'}"
        f" load={getattr(model, 'load_seconds', -1):.0f}s {time.strftime('%T')}", flush=True)
    torch.xpu.synchronize(tp.device)
    free, total = torch.xpu.mem_get_info(tp.device)
    say(f"[qwen35spec] device free {free / 2 ** 30:.2f} GB of {total / 2 ** 30:.2f} GB",
        flush=True)

    plan = plan_for(model, tok, say)
    bad = []
    for name in phases:
        faulthandler.dump_traceback_later(WATCHDOG[name], exit=True)
        t0 = time.perf_counter()
        try:
            plan[name]()
            torch.xpu.synchronize(tp.device)
            say(f"PHASE {name} ok in {time.perf_counter() - t0:.1f}s {time.strftime('%T')}",
                flush=True)
        except Exception as e:                       # noqa: BLE001 - the next phase is a datum
            bad.append(name)
            say(f"PHASE {name} FAILED {type(e).__name__}: {e} {time.strftime('%T')}", flush=True)
        bufs(tp, say, name)
    faulthandler.cancel_dump_traceback_later()
    if bad:
        print(f"[qwen35spec] rank {tp.rank}: phases failed: {' '.join(bad)}", flush=True)
        raise SystemExit(f"phases failed: {' '.join(bad)}")
    say("ALL OK", flush=True)
    tp.close()


if __name__ == "__main__":
    main()
