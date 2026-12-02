"""Speculative decoding, measured (contract C15, plan S32 step 3).

Two GPUs (inside a job):

  torchrun --nproc_per_node=2 bench/spec_bench.py -m MODEL.gguf \
      [--spec ngram|mtp] [--spec-k 3] [--spec-draft-model HEAD.gguf] \
      [-o OUT.json] [--ctx 1024] [--max-tokens 256]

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
"""
import argparse
import json
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pynference.engine import Session  # noqa: E402
from pynference.gguf import GGUFFile  # noqa: E402
from pynference.models import load_model  # noqa: E402
from pynference.parallel import TP  # noqa: E402
from pynference.spec import SPEC_KINDS, make_spec  # noqa: E402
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


def _timed(run, dev, warmup: int, reset=None):
    """(tokens, seconds) of `run()`, after `warmup` discarded runs of the same thing.

    The discarded runs are the whole reason the numbers mean something: the capture
    of a graph width, a Triton compile and a MoE expert miss all land on the first
    block that meets them, and the speculative run meets them first. `run()` must be
    called by every rank: it walks the model, and the model walks the collectives.

    `reset` opens the conversation (a `Session.reset`): two `Session`s share one model,
    and a fresh `Session` has nothing to compare the prompt against, so without it the
    second one would continue on the first one's context."""
    if reset is not None:
        reset()
    for _ in range(warmup):
        run()
    _sync(dev)
    t = time.perf_counter()
    gen = run()
    _sync(dev)
    return gen, time.perf_counter() - t


def _sync(dev):
    """`torch.xpu.synchronize`, or nothing when the caller has no device (the CPU tests
    of this script drive it with the `FakeModel`)."""
    if dev is not None:
        torch.xpu.synchronize(dev)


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


def bench_one(model, tok, dev, sess_off, sess_on, controller, p, max_tokens, warmup,
              stop_ids, trace=False) -> dict:
    """The two runs of one prompt and their C15 record."""
    ids = prompt_ids(tok, p)
    rec = {"name": p["name"], "n_prompt": len(ids)}
    # the room check is host-side and identical on every rank: nobody waits on a collective
    if len(ids) + max_tokens + 2 > model.max_ctx:
        rec["too_long"] = True
        return rec
    off_gen, t_off = _timed(lambda: sess_off.generate(ids, max_tokens, dict(GREEDY), stop_ids),
                            dev, warmup, reset=sess_off.reset)
    before = controller.stats() if controller is not None else None
    on_gen, t_on = _timed(lambda: sess_on.generate(ids, max_tokens, dict(GREEDY), stop_ids),
                          dev, warmup, reset=sess_on.reset)
    after = controller.stats() if controller is not None else None

    tok_s_off = len(off_gen) / max(t_off, 1e-9)
    tok_s_on = len(on_gen) / max(t_on, 1e-9)
    diff = next((i for i, (a, b) in enumerate(zip(off_gen, on_gen)) if a != b),
                None if len(off_gen) == len(on_gen) else min(len(off_gen), len(on_gen)))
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
        "gap": None if diff is None else _margin(model, dev, ids, off_gen, diff),
    })
    rec["accept_rate"] = round(rec["accepted"] / rec["drafted"], 4) if rec["drafted"] else None
    rec["accepted_per_step"] = round(rec["accepted"] / rec["steps"], 3) if rec["steps"] else None
    if diff is not None and trace:
        # the margin of the `off` path alone cannot tell a near tie from a bug once the
        # walks have drifted apart: read the two rows that decided it, and the drift
        # under them (untimed, so it costs nothing when the texts agree)
        rec["trace"] = _trace(model, dev, sess_on, ids, off_gen, on_gen, diff, stop_ids)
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
    `_control` result of that prompt."""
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
    say(f"[spec_bench] {spec} k={k} on {len(got)} prompt: mean x{mean:.2f}"
        f"  worst x{worst['speedup']:.2f} ({worst['name']})"
        f"  identical {len(same)}/{len(got)}"
        f"  accepted {accepted}/{drafted}"
        f" ({accepted / max(drafted, 1):.1%}) in {steps} steps"
        f"  = {sum(r['accepted'] / r['steps'] for r in got if r['steps']) / max(1, len(got)):.2f}"
        f" accepted tokens/step", flush=True)
    say(f"[spec_bench] goals: mean >= {MEAN_GOAL:.2f}x -> {'yes' if mean >= MEAN_GOAL else 'no'},"
        f" no prompt below {WORST_GOAL:.2f}x ->"
        f" {'yes' if worst['speedup'] >= WORST_GOAL else 'no (' + worst['name'] + ')'}",
        flush=True)
    broken = [r for r in got if c12_split(r, control.get(r["name"])) == "bug"]
    return 1 if broken else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="speculative decoding, measured (C15)")
    ap.add_argument("-m", "--model", required=True, help="GGUF file (first shard if split)")
    ap.add_argument("--spec", choices=SPEC_KINDS_ON, default="ngram",
                    help="the drafter to measure against the plain loop (C15 always runs both)")
    ap.add_argument("--spec-k", type=int, default=3,
                    help="tokens proposed per step (default 3, as in the CLI and the server)")
    ap.add_argument("--spec-draft-model", default=None,
                    help="nextn head GGUF for --spec mtp (default: the head file of the "
                         "target's architecture, an error if it is not there)")
    ap.add_argument("--ctx", type=int, default=1024, help="max context length")
    ap.add_argument("--max-tokens", type=int, default=256,
                    help="tokens per answer (the S29 golden prompts were generated with 256)")
    ap.add_argument("--decode", choices=["graph", "fused", "torch"], default="graph",
                    help="decode path (as in pynference.generate)")
    ap.add_argument("--warmup", type=int, default=1,
                    help="discarded runs of each measured run (0 keeps the capture cost in)")
    ap.add_argument("--control-decode", default="fused,torch",
                    help="comma list of non-speculative decode paths to re-answer a diverging"
                         " prompt through ('' skips the control); a text that changes here too"
                         " is not the drafter's doing")
    ap.add_argument("-o", "--out", default=None, help="output JSON (default $PYI_JOB_OUT)")
    args = ap.parse_args(argv)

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
                                    args.spec_draft_model)
    if drafter is None:
        say(f"[spec_bench] --spec {args.spec} is not available on this model"
            f" (spec_max {getattr(model, 'spec_max', 0)}): nothing to measure")
        tp.close()
        return 2
    say(f"[{tag}] {args.decode}, ctx {args.ctx}, max_tokens {args.max_tokens},"
        f" spec {args.spec} k={controller.k()}, warmup {args.warmup}", flush=True)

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

    recs, control = [], {}
    for p in PROMPTS:
        rec = bench_one(model, tok, dev, sess_off, sess_on, controller, p,
                        args.max_tokens, args.warmup, stop_ids, trace=True)
        recs.append(rec)
        if rec.get("first_diff") is not None and control_modes:
            # the case C12 was written for: read the two rows that decided it, and ask the
            # same question of two paths with no drafter in them (both untimed)
            control[p["name"]] = _control(model, sess_off, p, prompt_ids(tok, p),
                                          args.max_tokens, stop_ids, control_modes,
                                          args.decode, say)
        if tp.is_main:
            print(json.dumps(rec, sort_keys=True), flush=True)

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
            json.dump({"model": tag, "spec": args.spec, "spec_k": controller.k(),
                       "decode": args.decode, "ctx": args.ctx, "warmup": args.warmup,
                       "max_tokens": args.max_tokens, "greedy": GREEDY, "prompts": recs,
                       "control": control}, f)
    code = summarize(recs, args.spec, controller.k(), say, control)
    if tp.is_main:
        say(f"[spec_bench] wrote {out_path}", flush=True)
    tp.close()
    return code


if __name__ == "__main__":
    sys.exit(main())
