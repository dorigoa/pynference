"""Where does a decode step spend its time on the Mac? Kernel-family profile (S46).

  scripts/mac.sh 'python bench/mps_profile.py -m MODEL.gguf [--mode fused] [--steps 32]'

Two runs over the same loaded model, per the S46 card's trap:

  1. the measurement run: wall time per token with no internal synchronize
     (the C20 number, the same metric bench/decode_profile.py reports);
  2. the profile run: every kernel-family call wrapped with
     torch.mps.synchronize() around it, in a separate pass. The wrapped run
     is slower than reality (a sync per kernel launch), so from it we read
     only the relative shares and the effective GEMV bandwidth, never the
     wall time.

Families are the public kernel functions the decode bodies call: the
`pynference/kernels.py` dispatches (norms, attn_decode), the DeltaNet
decodes, and the Metal quant calls (`gemv_native` per qtype,
`dequant_native` for the embedding rows). Bytes read are counted per call
from the tensor shapes; for `attn_decode` the KV bytes are the `n_len`
valid keys, not the whole cache allocation.
"""
import argparse
import importlib
import os
import sys
import time
from collections import defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pynference import backend  # noqa: E402
from pynference.gguf import GGUFFile  # noqa: E402
from pynference.models import load_model  # noqa: E402
from pynference.parallel import TP  # noqa: E402
from pynference.tokenizer import load_tokenizer  # noqa: E402

_TIME = defaultdict(float)
_COUNT = defaultdict(int)
_BYTES = defaultdict(int)
_ENABLED = [False]


def _tbytes(*args) -> int:
    """Bytes of every tensor argument (read + the weights it touches)."""
    n = 0
    for a in args:
        if torch.is_tensor(a):
            n += a.numel() * a.element_size()
    return n


def _attn_bytes(args, kw) -> int:
    """attn_decode(q, k_cache, v_cache, n_len, ...): the n_len valid K+V rows
    in fp16 plus q; not the whole cache allocation."""
    q, kc, vc, n_len = args[0], args[1], args[2], args[3]
    n = int(n_len.item()) if torch.is_tensor(n_len) else int(n_len)
    Hkv, _, D = kc.shape
    return 2 * n * Hkv * D * kc.element_size() + q.numel() * q.element_size()


def _norm_rope_bytes(args, kw) -> int:
    """norm_rope(x, w, eps, cos, sin, pos, out=, slot=): x + weights + the
    cos/sin row at pos, plus the written rows — one [T, H, D] slice when
    writing into a KV cache slot, the whole `out` when it is a fresh tensor."""
    x, w = args[0], args[1]
    # the models pass cos/sin/out/slot positionally or by keyword: take both
    cos = kw.get("cos", args[3] if len(args) > 3 else None)
    out = kw.get("out", args[6] if len(args) > 6 else None)
    slot = kw.get("slot", args[7] if len(args) > 7 else None)
    # only the rope row at pos is read, not the whole table
    n = _tbytes(x, w)
    if cos is not None:
        n += 2 * x.shape[0] * cos.shape[-1] * cos.element_size()
    if out is not None:
        if slot is not None:
            T, H, D = x.shape
            n += T * H * D * out.element_size()
        else:
            n += out.numel() * out.element_size()
    return n


def _gemv_family(args, kw):
    return f"gemv[{args[0]}]"


def _dequant_family(args, kw):
    return f"dequant[{args[0]}]"


def _wrap(mod_name: str, func_name: str, family, bytes_fn=None) -> None:
    """Wrap a public kernel function; `family` is a name or a callable of the
    args. The wrapper is inert until ENABLED is set (measurement run clean)."""
    mod = importlib.import_module(mod_name)
    orig = getattr(mod, func_name)

    def wrapped(*a, **kw):
        if not _ENABLED[0]:
            return orig(*a, **kw)
        fam = family(a, kw) if callable(family) else family
        torch.mps.synchronize()
        t0 = time.perf_counter()
        r = orig(*a, **kw)
        torch.mps.synchronize()
        _TIME[fam] += time.perf_counter() - t0
        _COUNT[fam] += 1
        _BYTES[fam] += bytes_fn(a, kw) if bytes_fn is not None else _tbytes(*a, *kw.values())
        return r

    setattr(mod, func_name, wrapped)


def _mlinear_family(args, kw) -> str:
    """MLinear.__call__(self, x): M == 1 is the GEMV decode, M > 1 the
    dequant-bf16 + torch matmul prefill path (C18)."""
    self_, x = args[0], args[1]
    return "mlinear[decode]" if x.numel() == self_.K else "mlinear[M>1]"


def _mlinear_bytes(args, kw) -> int:
    self_, x = args[0], args[1]
    m = 1 if x.numel() == self_.K else x.numel() // self_.K
    return self_.raw.numel() + x.numel() * x.element_size() + m * self_.N * 4


def _wrap_mlinear_call() -> None:
    """Wrap `MLinear.__call__` (a dunder: patched on the class). The nested
    dequant/gemv calls stay wrapped too: `mlinear[M>1]` contains them."""
    mod = importlib.import_module("pynference.mps.quant")
    orig = mod.MLinear.__call__

    def wrapped(self, x):
        if not _ENABLED[0]:
            return orig(self, x)
        fam = _mlinear_family((self, x), {})
        torch.mps.synchronize()
        t0 = time.perf_counter()
        r = orig(self, x)
        torch.mps.synchronize()
        _TIME[fam] += time.perf_counter() - t0
        _COUNT[fam] += 1
        _BYTES[fam] += _mlinear_bytes((self, x), {})
        return r

    mod.MLinear.__call__ = wrapped


def install_wrappers() -> None:
    for fn in ("rms_norm", "add_norm", "res_norm",
               "gelu_mul", "silu_mul_gu", "sigmoid_gate"):
        _wrap("pynference.kernels", fn, fn)
    _wrap("pynference.kernels", "norm_rope", "norm_rope", _norm_rope_bytes)
    _wrap("pynference.kernels", "attn_decode", "attn_decode", _attn_bytes)
    _wrap("pynference.mps.quant", "gemv_native", _gemv_family,
          lambda a, kw: a[1].numel() + a[2].numel() * a[2].element_size())
    _wrap("pynference.mps.quant", "dequant_native", _dequant_family,
          lambda a, kw: a[1].numel())
    _wrap_mlinear_call()
    for fn in ("decode", "gates", "norm_gated_decode"):
        _wrap("pynference.deltanet", fn, f"deltanet.{fn}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model", required=True)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=2048,
                    help="max_ctx for the model (C20 measures with --ctx 8192)")
    ap.add_argument("--mode", choices=["torch", "fused"], default="fused")
    ap.add_argument("--prompt-tokens", type=int, default=0,
                    help="grow the prompt to about this many tokens")
    ap.add_argument("--profile-steps", type=int, default=4,
                    help="decode steps of the wrapped profile run")
    ap.add_argument("--profile-prefill", action="store_true",
                    help="also wrap the prefill pass of run 2 (the M > 1 "
                         "dequant+matmul shares of C18)")
    args = ap.parse_args()
    tp = TP()
    g = GGUFFile(args.model)
    tok = load_tokenizer(g)
    model = load_model(g, tp, max_ctx=args.ctx)
    model.fast_decode = args.mode != "torch"
    dev = tp.device

    def sync():
        backend.synchronize(dev)
        if torch.device(dev).type == "mps":
            torch.mps.synchronize()

    ids = tok.encode("The quick brown fox jumps over the lazy dog. " * 4)
    if args.prompt_tokens > len(ids):
        while len(ids) < args.prompt_tokens:
            ids += tok.encode("The quick brown fox jumps over the lazy dog. ")
        ids = ids[:args.prompt_tokens]

    # ---- run 1: measurement, no internal synchronize (the C20 number) ----
    # Memory high-water marks (S46 step 4): sample torch and driver allocated
    # bytes after prefill and at every decode step of the measurement run.
    def _mem():
        return (torch.mps.current_allocated_memory(),
                torch.mps.driver_allocated_memory())

    model.reset()
    sync()
    t = time.perf_counter()
    logits = model.forward(ids)
    sync()
    pre = (time.perf_counter() - t) / len(ids)
    nxt = int(logits.argmax())
    peak_alloc, peak_drv = _mem()
    t = time.perf_counter()
    for _ in range(args.steps):
        logits = model.forward([nxt])
        nxt = int(logits.argmax())
        a, d = _mem()
        peak_alloc, peak_drv = max(peak_alloc, a), max(peak_drv, d)
    sync()
    wall = (time.perf_counter() - t) / args.steps
    alloc = torch.mps.current_allocated_memory()
    if tp.is_main:
        print(f"[measure {args.mode}] prefill {len(ids)} tokens: {pre * 1e3:.3f} ms/token",
              flush=True)
        print(f"[measure {args.mode}] wall time per token: {wall * 1e3:.1f} ms "
              f"({1 / wall:.2f} tok/s), torch_alloc={alloc / 2**30:.2f}G", flush=True)
        print(f"[measure {args.mode}] memory peak over prefill+decode: "
              f"torch={peak_alloc / 2**30:.2f}G driver={peak_drv / 2**30:.2f}G "
              f"(recommended_max_memory="
              f"{torch.mps.recommended_max_memory() / 2**30:.1f}G)", flush=True)

    # ---- run 2: profile, one synchronize around every kernel-family call ----
    model.reset()
    pre_wall = None
    pre_stats = None
    if args.profile_prefill:
        install_wrappers()
        _ENABLED[0] = True      # wrap this prefill too: same kernels, same state
        t = time.perf_counter()
        model.forward(ids)
        sync()
        pre_wall = time.perf_counter() - t
        _ENABLED[0] = False
        pre_stats = {k: (_TIME[k], _COUNT[k], _BYTES[k]) for k in _TIME}
        _TIME.clear(); _COUNT.clear(); _BYTES.clear()
    else:
        model.forward(ids)      # prefill unwrapped: same kernels, same state
        sync()
        install_wrappers()
    _ENABLED[0] = True
    for _ in range(args.profile_steps):
        logits = model.forward([nxt])
        nxt = int(logits.argmax())
    sync()
    _ENABLED[0] = False
    n = args.profile_steps
    if tp.is_main and pre_stats is not None:
        print(f"\n[prefill {args.mode}] {len(ids)} tokens, wrapped: kernel "
              f"{sum(v[0] for v in pre_stats.values()) / pre_wall * 100:.0f}% "
              f"of the {pre_wall * 1e3:.0f} ms prefill (syncs inflate it)",
              flush=True)
        print(f"{'family':22s} {'calls':>9s} {'ms':>8s} {'ms/token':>9s} "
              f"{'MB':>9s} {'GB/s':>7s}", flush=True)
        for fam, (t_us, cnt, b) in sorted(pre_stats.items(), key=lambda kv: -kv[1][0]):
            print(f"{fam:22s} {cnt:9d} {t_us * 1e3:8.1f} {t_us / len(ids) * 1e3:9.3f} "
                  f"{b / 2**20:9.1f} {b / 1e9 / t_us:7.1f}", flush=True)
    if tp.is_main:
        total = sum(_TIME.values())
        print(f"\n[profile {args.mode}] {n} wrapped decode steps at ctx "
              f"~{len(ids)}: kernel time {total / n * 1e3:.1f} ms/token "
              f"(wall was {wall * 1e3:.1f} ms: the syncs inflate it)", flush=True)
        print(f"{'family':22s} {'calls/tok':>9s} {'ms/tok':>8s} {'MB/tok':>9s} {'GB/s':>7s}",
              flush=True)
        for fam, t_us in sorted(_TIME.items(), key=lambda kv: -kv[1]):
            mb = _BYTES[fam] / n / 2**20
            gbs = _BYTES[fam] / n / 1e9 / (t_us / n) if t_us > 0 else 0.0
            print(f"{fam:22s} {_COUNT[fam] / n:9.1f} {t_us / n * 1e3:8.2f} "
                  f"{mb:9.1f} {gbs:7.1f}", flush=True)
        print(f"{'(sum kernels)':22s} {'':9s} {total / n * 1e3:8.2f}", flush=True)
    tp.close()


if __name__ == "__main__":
    main()