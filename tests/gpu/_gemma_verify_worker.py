"""S31 step 4 worker: `Gemma4.verify` + `rollback` with the real Gemma-4-31B
weights, on 2 GPUs (TP, under torchrun). Launched by tests/gpu/test_gemma_verify.py.

For each prompt length (5, 500, 1000, 1020, 1023, 1024, 1500: the 1024-slot ring
crossed from both sides) the model runs 20 rounds of `verify` with a random
T in 2..8 and `rollback` to a random point, then the logits of the 32 greedy
steps taken from the rolled-back state are compared (C12) with the same 32 steps
on a model that only ever received the kept tokens -- replayed the production
way, one `forward([t])` (a `decode`) per kept token, so that both paths run the
same kernels and only `verify` differs from `decode`. The cache itself is also
compared slot by slot (`CACHE`): the slots a `verify` never touched must be
bit-identical, which is what catches a lost `rollback` row. Last, the cost of one
`verify` (and of its `rollback`) against a decode step: c(T), the S31 target
c(4) <= 1.6.

Both ranks take every decision from one seeded `random.Random` and from the
`all_gather`ed logits, so they can never disagree about a collective (3.4).

GEMMA_VERIFY_LEVEL=short trims the battery to one length and 3 rounds, and drops
the timings: that is what the whole `pytest tests/gpu` suite runs, the job itself
runs `full` first. Run only inside a GPU job (2.4).
"""
import json
import os
import random
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from pynference.gguf import GGUFFile                      # noqa: E402
from pynference.kernels import kv_key_pos                 # noqa: E402
from pynference.models import load_model                  # noqa: E402
from pynference.parallel import TP                        # noqa: E402
from pynference.tokenizer import chat_prompt, load_tokenizer  # noqa: E402

MODEL = os.environ.get("GEMMA_GGUF", "/nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf")
LEVEL = os.environ.get("GEMMA_VERIFY_LEVEL", "full")
LENGTHS = [5, 500, 1000, 1020, 1023, 1024, 1500] if LEVEL == "full" else [1023]
ROUNDS = 20 if LEVEL == "full" else 3
CHECK = 32                       # steps compared after every rollback (C12: 32 passi)
DLIM, GAPLIM = 2e-2, 5e-2        # C12 limits
CACHE_LIM = 1e-3                 # cache slots no `verify` ever wrote: they must be identical
SEED = 20251201

PROMPTS = json.loads(open(os.path.join(ROOT, "tests", "golden",
                                       "spec_prompts.json"), encoding="utf-8").read())


def prompt_text():
    """The 6 C15 prompts as one text, chat prompts in their chat form (the same way
    `bench/spec_cost.py` renders them, through `chat_prompt`)."""
    return " ".join(chat_prompt(p["messages"]) if "messages" in p else p["text"]
                    for p in PROMPTS)


def prompt_ids(tok, n):
    """n token ids of real text. `encode` puts a BOS at the front, so a repeated block
    replays one in the middle: harmless here, what matters is that the ids are real text
    and that the lengths cross the 1024-slot ring from both sides."""
    base = tok.encode(prompt_text())
    return (base * (n // len(base) + 1))[:n]


def c12(a, b):
    """C12 between two logit rows: (ok, delta on the 10 highest of b, gap top1-top2 of b,
    same greedy token)."""
    top = b.topk(10).indices
    d = (a.gather(0, top) - b.gather(0, top)).abs().max().item()
    v = b.topk(2).values
    gap = (v[0] - v[1]).item()
    same = int(a.argmax()) == int(b.argmax())
    return (same and d <= DLIM) or gap < GAPLIM, d, gap, same


def steps(model, start):
    """`CHECK` greedy fused-decode steps from the current state: returns (the logits on
    CPU of each step, the tokens fed -- `start` then the greedy token of each step)."""
    t, lg, fed = start, [], []
    for _ in range(CHECK):
        out = model.decode(t)
        lg.append(out.float().cpu().clone())      # the head output is a reused buffer: clone
        fed.append(t)
        t = int(out.argmax())
    fed.append(t)
    return lg, fed


def steps_driven(model, fed):
    """The same steps driven by an external token list, so both paths see the same
    contexts (`fed` is what `steps` returned)."""
    lg = []
    for t in fed[:CHECK]:
        lg.append(model.decode(t).float().cpu().clone())
    return lg


def replay(model, ids, extra):
    """Rebuild a context the way production does without speculation: the prompt with the
    same `forward` the speculative path made, then every extra token with `forward([t])`,
    which with `fast_decode` *is* the `decode` step. A bulk `forward(ids + extra)` would
    instead run the prefill path, and that is a different implementation: `QLinear.__call__`
    with M > 1 dequantizes the weights to bf16 and calls oneDNN, where `decode` and `verify`
    read the int8 weights in fp32 (quant/q8_0.py). ~4e-3 on every row of the context is
    enough on its own to blow C12 out of the water over 32 steps (job S31-3: dmax 0.15 on a
    99-token context, 9.3 at 1094, with the greedy token identical everywhere)."""
    model.reset()
    model.forward(ids)
    for t in extra:
        model.forward([t])


def slot_groups(n_past: int, n_slots: int, window: int, L0: int, device):
    """The two slot groups the cache probe looks at, as boolean masks over `n_slots`
    (positions from `kv_key_pos`, so they say where a `verify` could have written):
    `clean` holds a position < L0, so no `verify` ever touched it and both paths wrote it
    with the same calls -> it must be bit-identical; `grown` holds one of the positions a
    `verify` wrote and `decode` rewrote, where only the order of the fp32 sums differs.
    Empty slots and slots holding a position >= n_past (a rejected row in a full cache,
    never read again) are in neither group."""
    kp = kv_key_pos(n_past, n_slots, window, device, dtype=torch.int64)
    valid = (kp >= 0) & (kp < n_past)
    return valid & (kp < L0), valid & (kp >= L0)


def _group_max(d, mask):
    """(max value, how many are not zero) over the slots of `mask`, 0 on an empty group."""
    if not bool(mask.any()):
        return 0.0, 0
    v = d[mask]
    return float(v.max()), int((v > 0).sum())


def cache_probe(model, snap, n_past, L0):
    """The cache the `verify` rounds left (`snap`, copied off the GPU before the 32 steps)
    against the one `replay` built. Every layer, K and V, per slot: the largest |delta| and
    the number of differing slots in the two groups of `slot_groups` (see `replay` for why
    the clean group must be exactly 0: `rollback` restores what it saved bit for bit)."""
    dev = model.tp.device
    out = {}
    for key in ("clean", "grown"):
        out[key] = [0.0, 0]
    for L, (kc, vc), (ka, va) in zip(model.layers, model.cache, snap):
        window = model.cfg.window if L.swa else 0
        clean, grown = slot_groups(n_past, window if window else model.max_ctx, window, L0, dev)
        for cache, ref in ((kc, ka), (vc, va)):
            d = (cache.float() - ref.to(dev).float()).abs().amax(dim=(0, 2))   # per slot
            for key, mask in (("clean", clean), ("grown", grown)):
                m, nz = _group_max(d, mask)
                out[key][0] = max(out[key][0], m)
                out[key][1] += nz
    return out["clean"][0], out["clean"][1], out["grown"][0]


def battery(model, ids, rounds, say):
    """`rounds` verify+rollback rounds, then the 32-step C12 check against the same model
    fed only the kept tokens the way the no-speculation loop feeds them. Returns True when
    every step passes C12 and the cache probe finds no stray row."""
    rng = random.Random(SEED + len(ids))              # the same draws on both ranks
    pool = ids[:4096]                                 # draft from real token ids
    L0 = len(ids)
    model.reset()
    pending = int(model.forward(ids).argmax())         # prefill, next token of the prompt
    kept = list(ids)                                  # what a clean model received
    verified = accepted = 0
    for _ in range(rounds):
        T = rng.randint(2, 8)
        pos0 = model.n_past
        assert pos0 == len(kept), (pos0, len(kept))
        rows = [pending] + [pool[rng.randrange(len(pool))] for _ in range(T - 1)]
        lg = model.verify(rows)
        k = rng.randint(1, T)                          # how many of the rows the loop keeps
        pending = int(lg[k - 1].argmax())
        model.rollback(pos0 + k)
        kept.extend(rows[:k])
        verified += T
        accepted += k
    assert model.n_past == len(kept), (model.n_past, len(kept))
    snap = [(k.cpu(), v.cpu()) for k, v in model.cache]     # the state the rounds left

    lA, fed = steps(model, pending)                    # from the rolled-back state
    replay(model, ids, kept[L0:])                       # the clean path, token by token
    cmax, cnz, gmax = cache_probe(model, snap, len(kept), L0)
    del snap
    lB = steps_driven(model, fed)                      # same tokens, so same contexts
    bad = near = 0
    worst_d = worst_gap = 0.0
    curve = []
    for i in range(CHECK):
        ok, d, gap, same = c12(lA[i], lB[i])           # `same` = the greedy token is identical
        worst_d = max(worst_d, d)
        curve.append(d)
        if not ok or not same:
            bad += 1
            worst_gap = max(worst_gap, gap)
            say(f"    step {i} d={d:.2e} gap={gap:.2e} same={same} "
                f"ours={int(lA[i].argmax())} clean={int(lB[i].argmax())}", flush=True)
        elif gap < GAPLIM:
            near += 1
    okc = bad == 0 and cmax <= CACHE_LIM
    say(f"RES len={len(ids):<5d} rounds={rounds} verified={verified:<4d} kept={accepted:<4d} "
        f"ctx={len(kept):<5d} dmax={worst_d:.2e} steps_out={bad} near_ties={near} "
        f"{'OK' if okc else 'FAIL'}", flush=True)
    say("CURVE len=%-5d d=%s" % (len(ids), " ".join(f"{d:.1e}" for d in curve)), flush=True)
    say(f"CACHE len={len(ids):<5d} clean={cmax:.2e}/{cnz} grown={gmax:.2e} (untouched/"
        f"verify-written slots, |d| and count)", flush=True)

    model.reset()
    model.forward(kept)                                # info only: a bulk prefill is the
    lC = steps_driven(model, fed)                      # bf16 path, not a C12 reference
    pmax = max(c12(lA[i], lC[i])[1] for i in range(CHECK))
    say(f"PRE len={len(ids):<5d} dmax={pmax:.2e} (bulk-prefill reference, not a gate)",
        flush=True)
    return okc


def timed(fn, dev, n=30, warm=3):
    """Seconds per call, after a warm-up (kernel compile, autotune)."""
    for _ in range(warm):
        fn()
    torch.xpu.synchronize(dev)
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.xpu.synchronize(dev)
    return (time.perf_counter() - t) / n


def timings(model, ids, tp, say):
    """One `verify` (with its `rollback`) against one decode step: c(T), target c(4) <= 1.6.
    Every round rolls back to the same state, so all the calls see the same context."""
    dev = tp.device
    model.reset()
    model.forward(ids[:512])
    dt_dec = timed(lambda: model.decode(1000), dev)
    say(f"TIME decode  : {dt_dec * 1e3:6.2f} ms/step", flush=True)
    for T in (2, 4, 8):
        model.reset()
        model.forward(ids[:512])
        rows = list(range(1000, 1000 + T))            # any ids: the cost is weights + KV

        def step(rows=rows):
            pos0 = model.n_past
            model.verify(rows)
            model.rollback(pos0 + 1)

        timed(step, dev, n=3)                          # warm-up only
        v, r = [], []
        for _ in range(30):
            pos0 = model.n_past
            t0 = time.perf_counter()
            model.verify(rows)
            torch.xpu.synchronize(dev)
            t1 = time.perf_counter()
            model.rollback(pos0 + 1)
            torch.xpu.synchronize(dev)
            v.append(t1 - t0)
            r.append(time.perf_counter() - t1)
        dt_v, dt_r = sum(v) / len(v), sum(r) / len(r)
        say(f"TIME T={T:<2d}     : verify {dt_v * 1e3:6.2f} ms + rollback {dt_r * 1e3:5.2f} ms"
            f"   c({T}) = {dt_v / dt_dec:4.2f}", flush=True)


@torch.inference_mode()
def main():
    """Whole battery under `inference_mode`, the production regime: `decode` is only
    ever reached through `forward`, which carries the decorator, and the TP buffers
    (`parallel.TP._bufs`) are created on first use -- a buffer born as an inference
    tensor cannot be written in place outside the mode (the S31-2 job failure)."""
    tp = TP()
    say = (lambda *a, **k: None) if not tp.is_main else print
    g = GGUFFile(MODEL)
    tok = load_tokenizer(g)
    model = load_model(g, tp, max_ctx=8192)
    model.fast_decode, model.use_graph = True, False   # the plain fused decode path
    say(f"[gemma4] level={LEVEL} window={model.cfg.window} spec_max={model.spec_max} "
        f"load={model.load_seconds:.0f}s {time.strftime('%T')}", flush=True)

    ok = True
    for L in LENGTHS:
        ok = battery(model, prompt_ids(tok, L), ROUNDS, say) and ok
        say(f"[gemma4] len {L} done {time.strftime('%T')}", flush=True)
    if LEVEL == "full":
        timings(model, prompt_ids(tok, 1024), tp, say)
    if not ok:
        raise SystemExit("C12 violations: see the RES lines above")
    say("ALL OK", flush=True)
    tp.close()


if __name__ == "__main__":
    main()
