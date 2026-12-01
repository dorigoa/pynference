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
    torch.xpu.synchronize(dev)
    t = time.perf_counter()
    for _ in range(it):
        fn()
    torch.xpu.synchronize(dev)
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
        torch.xpu.empty_cache()
    print("== summary (x = vs the autotuned single-row gemv) ==", flush=True)
    for (n, k, m), (dt, cfg) in sorted(best.items()):
        print(f"BEST {n:6d}x{k:5d} M={m}  {str(cfg):24s} {dt * 1e6:8.1f} us", flush=True)


def measure(model, tp, ids, steps, ts, tag):
    """Decode step and forward(T) wall times on one loaded model."""
    dev = tp.device
    say = (lambda *a, **k: None) if not tp.is_main else print
    def reset_prefill():
        model.reset()
        torch.xpu.synchronize(dev)
        logits = model.forward(ids)
        torch.xpu.synchronize(dev)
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
        torch.xpu.synchronize(dev)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--t", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--gemm", action="store_true", help="GEMM bandwidth only, no TP")
    ap.add_argument("--generate", action="store_true", help="S29 step 5 generation")
    ap.add_argument("--max-tokens", type=int, default=256)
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

    if args.generate:
        out_path = args.out or os.path.join(os.environ.get("PYI_JOB_OUT", "."),
                                            f"spec_gen_{tag}.json")
        generate(model, tok, dev, args.max_tokens, out_path, tp.is_main, tag)
    else:
        measure(model, tp, ids, args.steps, args.t, tag)
    tp.close()


if __name__ == "__main__":
    main()
