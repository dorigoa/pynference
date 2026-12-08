"""What does one speculative step cost today? (S29 step 4: c(T))

Modes:

  python bench/spec_cost.py --gemm
      Bandwidth of QLinear.gemm for M = 1, 2, 4, 8 rows on the Gemma-4-31B
      weight shapes, against the autotuned `_q8_gemv` path of `QLinear.__call__`
      (decode) and against `__call__` with M > 1 (dequant + matmul), for a few
      (BLOCK_N, BLOCK_K, num_warps) x scale-path combinations (the S29 sweep).
      Single process, device 0, no TP.

  torchrun --nproc_per_node=2 bench/spec_cost.py -m MODEL.gguf [--ctx 512] [--t 2 4 8]
      Per model: wall time of one decode step (fused, and with XPUGraph) and
      of forward(T tokens, all_logits=True) for each T.

  torchrun --nproc_per_node=2 bench/spec_cost.py -m MODEL.gguf --generate --out F
      256 greedy tokens for each of the 6 prompts of
      tests/golden/spec_prompts.json; token ids and per-prompt checks
      (finite logits, share of the most frequent token) go to F as JSON, for
      bench/spec_sim.py on the Mac (S29 step 5).

  torchrun --nproc_per_node=2 bench/spec_cost.py -m MODEL.gguf --experts GEN.json
      MoE only (S37 step 2): replay a recorded generation (the `--generate`
      JSON) token by token, record the rank-local expert ids every MoE layer
      asks for on every token, and replay that stream through a fresh SlotMap
      for T = 1, 2, 4, 8 to count the distinct experts and the copies a verify
      of T consecutive tokens would need against T single decodes.

Traps from the plan (S29): `model.reset()` and the prompt run before every
measurement (DeltaNet state and the Gemma ring do not rewind back), and the
first measurement of each block is thrown away (kernel compilation / capture).
MoE models also print `store.stats()`.
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pynference import backend  # noqa: E402
from pynference.gguf import GGUFFile  # noqa: E402
from pynference.models import load_model  # noqa: E402
from pynference.parallel import TP  # noqa: E402
from pynference.tokenizer import chat_prompt, load_tokenizer  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPTS = json.loads(open(os.path.join(ROOT, "tests", "golden",
                                       "spec_prompts.json"), encoding="utf-8").read())

GEMM_SHAPES = [(8192, 5376), (5376, 10752), (21504, 5376), (131072, 5376)]
GEMM_MS = [1, 2, 4, 8]
# (BLOCK_N, BLOCK_K, num_warps) candidates for the S29 sweep: a few orders of
# magnitude in tile size, so the winner is not an accident of one guess. Each is
# tried with both scale paths (see `_q8_gemm`).
GEMM_CFGS = [(4, 512, 4), (8, 256, 4), (8, 256, 8), (8, 512, 8), (16, 256, 8), (16, 512, 8)]
GEMM_SWEEP_MS = [4, 8]


def _timeit(fn, it: int, dev, warm: int = 3) -> float:
    """Seconds per call, after a warm-up (compilation, autotune, capture)."""
    for _ in range(warm):
        fn()
    backend.synchronize(dev)
    t = time.perf_counter()
    for _ in range(it):
        fn()
    backend.synchronize(dev)
    return (time.perf_counter() - t) / it


def bench_gemm(it: int = 30):
    """GEMM-vs-GEMV bandwidth on dense Q8_0 weights of the Gemma shapes.

    One line per measured thing (`gemm.log` keeps the whole sweep), then a
    compact BEST/default summary. `call` is the incumbent the verify path would
    use instead: `__call__` with M > 1 (dequantize to bf16 + oneDNN matmul).
    """
    from pynference.quant.q8_0 import QLinear, _gemm_config

    dev = torch.device("xpu", 0)
    torch.manual_seed(0)
    print(f"gemm sweep, device {dev}, weights N x K (Q8_0):", flush=True)
    best: dict = {}
    for n, k in GEMM_SHAPES:
        w = torch.randn(n, k, device=dev) * 0.02
        d = (w.view(n, k // 32, 32).abs().amax(-1) / 127).clamp(min=1e-8).half()
        qs = torch.round(w.view(n, k // 32, 32) / d.float()[..., None]) \
            .clamp(-127, 127).to(torch.int8).view(n, k)
        del w
        lin = QLinear(qs, d)
        nb = lin.nbytes
        x1 = torch.randn(1, k, device=dev)
        dt1 = _timeit(lambda: lin(x1), 50, dev)          # autotuned _q8_gemv
        print(f"gemv  {n:6d}x{k:5d} M={1}  autotuned gemv : {dt1 * 1e6:8.1f} us"
              f"  {nb / dt1 / 1e9:6.1f} GB/s", flush=True)
        for m in GEMM_MS:
            xm = torch.randn(m, k, device=dev)
            dt = _timeit(lambda: lin(xm), it, dev, warm=1)   # dequant + matmul
            path = "gemv (M == 1)   " if m == 1 else "dequant+matmul"
            print(f"call  {n:6d}x{k:5d} M={m}  {path} : {dt * 1e6:8.1f} us"
                  f"  {nb / dt / 1e9:6.1f} GB/s  x{dt / dt1:5.2f}", flush=True)
            cfgs = list(dict.fromkeys(
                [tuple(_gemm_config(m, n, k))]
                + ([c + (td,) for c in GEMM_CFGS for td in (False, True)]
                   if m in GEMM_SWEEP_MS else [])))
            for cfg in cfgs:
                try:
                    dt = _timeit(lambda: lin.gemm(xm, cfg), it, dev, warm=1)
                except Exception as exc:                    # a bad tile must not kill the job
                    print(f"gemm  {n:6d}x{k:5d} M={m}  {str(cfg):24s} FAILED"
                          f" {type(exc).__name__}: {str(exc)[:90]}", flush=True)
                    continue
                if cfg != tuple(_gemm_config(m, n, k)):     # the default is the floor, not a candidate
                    key = (n, k, m)
                    if key not in best or dt < best[key][0]:
                        best[key] = (dt, cfg)
                print(f"gemm  {n:6d}x{k:5d} M={m}  {str(cfg):24s} {dt * 1e6:8.1f} us"
                      f"  {nb / dt / 1e9:6.1f} GB/s  x{dt / dt1:5.2f}", flush=True)
        del lin, qs, d, x1
        backend.empty_cache(dev)
    print("== summary (x = vs the autotuned single-row gemv) ==", flush=True)
    for (n, k, m), (dt, cfg) in sorted(best.items()):
        print(f"BEST {n:6d}x{k:5d} M={m}  {str(cfg):24s} {dt * 1e6:8.1f} us", flush=True)


def measure(model, tp, ids, steps, ts, tag):
    """Decode step and forward(T) wall times on one loaded model."""
    dev = tp.device
    say = (lambda *a, **k: None) if not tp.is_main else print
    def reset_prefill():
        model.reset()
        backend.synchronize(dev)
        logits = model.forward(ids)
        backend.synchronize(dev)
        return logits

    model.fast_decode, model.use_graph = True, False
    logits = reset_prefill()
    nxt = int(logits.argmax())

    def decode_step():
        nonlocal nxt
        logits = model.forward([nxt])
        nxt = int(logits.argmax())

    _timeit(decode_step, 4, dev)                    # compile / warm up
    dt_fused = _timeit(decode_step, steps, dev, warm=0)
    say(f"[{tag}] decode fused: {dt_fused * 1e3:.2f} ms/token"
          f"  ({1 / dt_fused:.1f} tok/s)", flush=True)

    model.use_graph = True
    logits = reset_prefill()
    nxt = int(logits.argmax())
    dt_graph = _timeit(decode_step, steps, dev)     # first pass captures
    say(f"[{tag}] decode graph: {dt_graph * 1e3:.2f} ms/token"
          f"  ({1 / dt_graph:.1f} tok/s)", flush=True)
    model.use_graph = False

    tids = ids[:max(ts)]                            # any T tokens: cost is weights + KV
    for t in ts:
        room = (model.max_ctx - len(ids) - 2) // t
        n = max(4, min(steps, room))
        logits = reset_prefill()

        def fwd_t():
            model.forward(tids[:t], all_logits=True)

        _timeit(fwd_t, 4, dev)                      # discard compilation
        dt = _timeit(fwd_t, n, dev, warm=0)
        say(f"[{tag}] fwd T={t:<2d}    : {dt * 1e3:7.2f} ms/step"
              f"  = {dt / t * 1e3:.2f} ms/token"
              f"  (x{dt / dt_fused:.2f} vs fused decode)", flush=True)

    store = getattr(model, "store", None)           # MoE models only (S29 trap)
    if store is not None:
        st = store.stats()
        say(f"[{tag}] store: hits {st['hits']} misses {st['misses']}"
              f" copied {st['bytes'] / 2**30:.2f} GiB", flush=True)


def generate(model, tok, dev, max_tokens, out_path, write, tag):
    """Greedy generation for the 6 spec prompts; ids + checks -> out_path (JSON)."""
    model.fast_decode, model.use_graph = True, True
    recs = []
    for p in PROMPTS:
        model.reset()
        backend.synchronize(dev)
        text = chat_prompt(p["messages"]) if "messages" in p else p["text"]
        ids = tok.encode(text)
        if len(ids) + max_tokens + 2 > model.max_ctx:    # would raise "context full"
            recs.append({"name": p["name"], "n_prompt": len(ids), "too_long": True})
            if write:
                print(f"[{tag}] {p['name']:<11s}: prompt {len(ids):4d} tok TOO LONG for ctx"
                      f" {model.max_ctx}, skipped", flush=True)
            continue
        logits = model.forward(ids)
        gen = []
        finite = True
        for _ in range(max_tokens):
            finite &= bool(torch.isfinite(logits).all())
            nxt = int(logits.argmax())
            gen.append(nxt)
            logits = model.forward([nxt])
        finite &= bool(torch.isfinite(logits).all())
        top, cnt = Counter(gen).most_common(1)[0]
        recs.append({"name": p["name"], "n_prompt": len(ids),
                     "all_finite": finite, "top1": top,
                     "top1_frac": round(cnt / len(gen), 4),
                     "prompt": ids, "gen": gen})   # the drafter sees the prompt too
        if write:
            print(f"[{tag}] {p['name']:<11s}: prompt {len(ids):4d} tok, finite {finite},"
                  f" top1 x{cnt:3d}/{len(gen)} ({cnt / len(gen):5.1%})", flush=True)
    if write:                                    # rank 0 only: ids are identical
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"model": tag, "max_tokens": max_tokens, "prompts": recs}, f)
        print(f"[{tag}] wrote {out_path}", flush=True)


EXPERT_TS = [1, 2, 4, 8]


def collect_experts(model, prompt_ids, gen_ids):
    """Routing of one teacher-forced pass: layer -> [rank-local expert ids of
    each generated token] (plan S37 step 2).

    The hook sits on `MoE.decode_route`, the one host sync per layer that both
    the eager and the graph decode driver call once per layer per token, so it
    sees exactly the ids `resolve` would be asked for. The prompt goes through
    `forward` as a prefill (not hooked): the loop measures decode tokens only,
    which is where a speculative verify would live.
    """
    import pynference.moe as M

    seen: dict[int, list[list[int]]] = {}
    orig = M.MoE.decode_route

    def patched(self, logits):
        ids, w = orig(self, logits)
        seen.setdefault(self.layer, []).append([e for e in ids if e in self.local])
        return ids, w

    M.MoE.decode_route = patched
    try:
        # the production decode path, and eager: a captured graph would run the
        # old body and the hook would see nothing (the caller asserts on that).
        model.fast_decode, model.use_graph = True, False
        model.reset()
        backend.synchronize(model.tp.device)
        model.forward(list(prompt_ids))
        for t in list(gen_ids):
            model.forward([t])
    finally:
        M.MoE.decode_route = orig
    return seen


def resolve_batches(ids, m):
    """Batch the expert ids the way `MoE.decode_fill` does: residents first
    with up to X misses (X = swap slots), then X misses per batch."""
    X = m.S - m.R
    res = [e for e in ids if e in m.resident]
    mis = [e for e in ids if e not in m.resident]
    step = max(X, 1)
    return [b for b in ([res + mis[:step]] +
                        [mis[i:i + step] for i in range(step, len(mis), step)]) if b] or [[]]


def expert_replay(stream, resident, swap, triple_bytes, ts=EXPERT_TS):
    """{T: numbers} for one layer's routing stream, on a fresh LRU store.

    `stream[i]` are the local expert ids token i asks for. Groups of T
    consecutive tokens ask for the union of their ids; every group is resolved
    through `SlotMap` with `resolve_batches`, so hits and copies are what
    today's residency + LRU policy would give on that stream. Numbers are per
    group (one verify of T tokens, one layer): `distinct` experts asked,
    `singles` = the sum over the same tokens taken one by one, `hits`/`misses`
    and `bytes` copied, `resident` = the share of the asks the store served
    without a copy.
    """
    from pynference.moe import SlotMap

    out = {}
    for T in ts:
        m = SlotMap(sorted(resident), swap)
        groups = distinct = singles = hits = misses = 0
        nbytes = 0
        for i in range(0, len(stream), T):
            chunk = stream[i:i + T]
            group = set()
            for ids in chunk:
                group |= set(ids)
                singles += len(ids)      # the same tokens as T single decodes
            group = sorted(group)
            groups += 1
            distinct += len(group)
            pend = list(group)
            while pend:
                batch = resolve_batches(pend, m)[0]
                pend = [e for e in pend if e not in set(batch)]
                _, ms = m.resolve(batch)
                hits += len(batch) - len(ms)
                misses += len(ms)
                nbytes += len(ms) * triple_bytes
        out[T] = {"groups": groups, "distinct": distinct / max(groups, 1),
                  "singles": singles / max(groups, 1), "hits": hits, "misses": misses,
                  "bytes": nbytes / max(groups, 1),
                  "resident": hits / max(hits + misses, 1)}
    return out


def count_experts(model, data, ts, out_path, write, tag):
    """S37 step 2 for one MoE model: routing of every prompt, replayed per T."""
    store = getattr(model, "store", None)
    if store is None:
        if write:
            print(f"[{tag}] --experts: not a MoE model, skipped", flush=True)
        return
    layers = sorted(store.layers)
    per_prompt: dict = {}
    for rec in data["prompts"]:
        if rec.get("too_long") or not rec.get("gen"):
            if write:
                print(f"[{tag}] {rec['name']:<11s}: skipped", flush=True)
            continue
        store.reset_stats()                          # before the pass: the live
        # store counters are read after it, so resetting here would zero them out
        stream = collect_experts(model, rec.get("prompt") or [], rec["gen"])
        if sorted(stream) != layers:               # a layer never decoded: abort loudly
            raise RuntimeError(f"{rec['name']}: hooked {len(stream)} layers, model has {len(layers)}")
        rows = {}
        for lay in layers:
            rows[lay] = expert_replay(stream[lay], store.maps[lay].resident,
                                      store.maps[lay].S - store.maps[lay].R,
                                      store.triple_bytes[lay], ts)
        per_prompt[rec["name"]] = {
            "n_tokens": len(rec["gen"]),
            "resident_slots": store.maps[layers[0]].R,
            "swap_slots": store.maps[layers[0]].S - store.maps[layers[0]].R,
            "local_experts": len(store.local_ids[layers[0]]),
            "triple_mb": store.triple_bytes[layers[0]] / 2**20,
            "T": {t: {k: sum(rows[l][t][k] for l in layers) / len(layers)
                      for k in ("distinct", "singles", "bytes", "resident")} for t in ts},
            "miss_hits": [sum(rows[l][t]["hits"] for l in layers) for t in ts],
            "miss_count": [sum(rows[l][t]["misses"] for l in layers) for t in ts],
            "live_store": store.stats(),
        }
        if write:
            st = per_prompt[rec["name"]]
            print(f"[{tag}] {rec['name']:<11s}: {st['n_tokens']} tok, store "
                  f"{st['local_experts']} local experts/rank, {st['resident_slots']} resident"
                  f" + {st['swap_slots']} swap, {st['triple_mb']:.2f} MB/expert", flush=True)
            for t in ts:
                d = st["T"][t]
                print(f"    T={t}: {d['distinct']:5.2f} experts/verify"
                      f" ({d['singles']:5.2f} as {t} decodes,"
                      f" x{d['distinct'] / max(d['singles'], 1e-9):4.2f})"
                      f" copies {d['bytes'] / 2**20:8.1f} MB/verify"
                      f" ({d['bytes'] / t / 2**20:7.1f} MB/tok)"
                      f" resident {d['resident']:.1%}", flush=True)
            # sanity check on the replay: the live pass is the same routing but
            # with the real store, warm across prompts and plus the prefill
            # copies, so its misses are the same order of magnitude, not equal.
            live = st["live_store"]
            print(f"    live store (real pass, prefill + warm LRU): hits {live['hits']}"
                  f" misses {live['misses']} copied {live['bytes'] / 2**30:.2f} GiB"
                  f" -> replay T=1 misses {st['miss_count'][0]:.0f}", flush=True)
    if write:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"model": tag, "ts": ts, "prompts": per_prompt}, f)
        print(f"[{tag}] wrote {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--t", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--gemm", action="store_true", help="GEMM bandwidth only, no TP")
    ap.add_argument("--generate", action="store_true", help="S29 step 5 generation")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--experts", default=None, metavar="GEN.json",
                    help="S37 step 2: replay this --generate JSON on a MoE model")
    ap.add_argument("--expert-t", type=int, nargs="+", default=EXPERT_TS,
                    help="verify lengths to replay in --experts mode")
    ap.add_argument("--out", default=None, help="output JSON for --generate")
    args = ap.parse_args()

    if args.gemm:
        bench_gemm()
        return
    if not args.model:
        ap.error("-m MODEL is required unless --gemm")

    tp = TP()
    dev = tp.device
    g = GGUFFile(args.model)
    tok = load_tokenizer(g)
    model = load_model(g, tp, max_ctx=args.ctx)
    tag = os.path.splitext(os.path.basename(args.model))[0]
    if tp.is_main:
        print(f"[{tag}] ctx {args.ctx}", flush=True)
    ids = tok.encode("The quick brown fox jumps over the lazy dog. " * 4)

    if args.experts:
        with open(args.experts, encoding="utf-8") as f:
            data = json.load(f)
        out_path = args.out or os.path.join(os.environ.get("PYI_JOB_OUT", "."),
                                            f"spec_experts_{tag}.json")
        count_experts(model, data, args.expert_t, out_path, tp.is_main, tag)
    elif args.generate:
        out_path = args.out or os.path.join(os.environ.get("PYI_JOB_OUT", "."),
                                            f"spec_gen_{tag}.json")
        generate(model, tok, dev, args.max_tokens, out_path, tp.is_main, tag)
    else:
        measure(model, tp, ids, args.steps, args.t, tag)
    tp.close()


if __name__ == "__main__":
    main()
