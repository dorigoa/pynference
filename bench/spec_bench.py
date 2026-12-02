"""Speculative decoding, measured (contract C15, plan S32 step 3).

Two GPUs (inside a job):

  torchrun --nproc_per_node=2 bench/spec_bench.py -m MODEL.gguf \
      [--spec ngram] [--spec-k 3] [-o OUT.json] [--ctx 1024] [--max-tokens 256]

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

Goals (not blocking): mean speedup >= 1.5x for Gemma and >= 1.3x for
Qwen3.8-27B with MTP, and no prompt below 0.97x. A prompt whose two answers
differ is not a goal, it is a contract break: the line says so and the exit
code is 1.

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


def _margin(model, dev, ids, gen, at) -> float:
    """Probability margin (top1 - top2) of the `off` run at step `at`, by re-feeding
    the greedy prefix: the same ids in the same order give the same logits, so this is
    the margin that step really had. Only called when the two answers differ."""
    model.reset()
    _sync(dev)
    logits = model.forward(ids)
    for t in gen[:at]:
        logits = model.forward([t])
    p = torch.softmax(logits.float().flatten(), -1)
    top = torch.topk(p, 2).values
    return round(float(top[0] - top[1]), 6)


def bench_one(model, tok, dev, sess_off, sess_on, controller, p, max_tokens, warmup,
              stop_ids) -> dict:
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
    return rec


def summarize(recs, spec, k, say):
    """The summary line, the two goals read out loud (goals are not blocking) and the
    exit code: 1 when a prompt was not measured or its two answers differ (C14)."""
    for r in recs:
        if r.get("too_long"):
            say(f"[spec_bench] {r['name']}: TOO LONG for ctx {r['n_prompt']}+... skipped",
                flush=True)
        elif r.get("speedup") and not r["identical"]:
            say(f"[spec_bench] {r['name']}: TEXT DIFFERS at {r['first_diff']}"
                f"  off margin {r['gap']}"
                f"  ({'near-tie, C12' if r['gap'] is not None and r['gap'] < NEAR_TIE else 'BUG'})",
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
    return 0 if len(same) == len(got) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="speculative decoding, measured (C15)")
    ap.add_argument("-m", "--model", required=True, help="GGUF file (first shard if split)")
    ap.add_argument("--spec", choices=SPEC_KINDS_ON, default="ngram",
                    help="the drafter to measure against the plain loop (C15 always runs both)")
    ap.add_argument("--spec-k", type=int, default=3,
                    help="tokens proposed per step (default 3, as in the CLI and the server)")
    ap.add_argument("--ctx", type=int, default=1024, help="max context length")
    ap.add_argument("--max-tokens", type=int, default=256,
                    help="tokens per answer (the S29 golden prompts were generated with 256)")
    ap.add_argument("--decode", choices=["graph", "fused", "torch"], default="graph",
                    help="decode path (as in pynference.generate)")
    ap.add_argument("--warmup", type=int, default=1,
                    help="discarded runs of each measured run (0 keeps the capture cost in)")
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
                                    lambda msg: say(f"[spec_bench] {msg}"))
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

    recs = []
    for p in PROMPTS:
        rec = bench_one(model, tok, dev, sess_off, sess_on, controller, p,
                        args.max_tokens, args.warmup, stop_ids)
        recs.append(rec)
        if tp.is_main:
            print(json.dumps(rec, sort_keys=True), flush=True)

    out_path = args.out or os.path.join(os.environ.get("PYI_JOB_OUT", "."),
                                        f"spec_bench_{tag}.json")
    if tp.is_main:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"model": tag, "spec": args.spec, "spec_k": controller.k(),
                       "decode": args.decode, "ctx": args.ctx, "warmup": args.warmup,
                       "max_tokens": args.max_tokens, "greedy": GREEDY, "prompts": recs}, f)
    code = summarize(recs, args.spec, controller.k(), say)
    if tp.is_main:
        say(f"[spec_bench] wrote {out_path}", flush=True)
    tp.close()
    return code


if __name__ == "__main__":
    sys.exit(main())
