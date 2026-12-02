"""S31 step 4 worker: `Gemma4.verify` + `rollback` with the real Gemma-4-31B
weights, on 2 GPUs (TP, under torchrun). Launched by tests/gpu/test_gemma_verify.py.

What "the model after `verify` + `rollback(n)` is indistinguishable from one that only
ever got the first n tokens" (C11/C12) is tested with, in this file:

* `SAME` -- the two paths on **one and the same state**: a fresh prefill, then the T rows
  of a `verify`, then the T `decode` steps over the same tokens from the same state
  (a `rollback` puts the ring rows back, so both see identical caches). Every row must
  pass C12 clause 1 (|delta| <= 2e-2 on the 10 highest logits, same greedy token, or a
  near tie). This isolates `verify` from `decode` with nothing accumulated in between.
* `TEXT` -- the 32 greedy steps after the rounds of the battery, run **free** on both
  paths: the two token sequences must be identical, and a divergence is only allowed at
  a near tie of the clean path (C12 clause 2). The two paths here differ by more than one
  step: the rows a `verify` wrote and kept are the gemm path's, the clean path rebuilt
  token by token (`replay`) has them from `decode`, and their last fp16 bit can differ.
  `DRIFT` prints the largest |delta| over those 32 steps and does not gate: it measures
  how much the model amplifies that bit, which `CHAOS` measures directly (perturb one
  cache element by one fp16 ulp, replay the 32 steps, print the |delta| they reach;
  `REP` first proves that replaying from a restored cache is bit-identical, so the
  measurement is not noise). Job S31-3/S31-4: a handful of rows differing by ~1 ulp
  reached |delta| 2.5e-1 after 32 steps with the greedy token identical everywhere.
* `CACHE` -- the cache itself, slot by slot (`replay` vs the rounds): the slots holding a
  position < the prompt length were never touched by a `verify`, so they must be
  **bit-identical** (this is what catches a lost `rollback` row); the slots a `verify`
  wrote and `decode` rewrote gate as a gross-error limit **on the slot's own scale**
  (relative, and in fp16 steps of that magnitude): the two paths keep walking after they
  part, so their distance grows with the context built on it, while a row restored from the
  wrong slot is O(1) relative and more than 100 ulp (see `GROWN_REL_LIM`). That group is a
  **world** gate (`cache_world`): the cache is split by head, so a reading taken on one rank
  says nothing about the other rank's slots, and `CACHE-ROWS` prints both.

Every decision but the cache one is taken from the seeded `random.Random` and from the
`all_gather`ed logits, so the ranks cannot disagree about it (3.4). The cache numbers are
gathered for exactly that reason: job S31-12 is the case where they did disagree -- rank 0
printed `CACHE ... OK` and `ALL OK` at all seven lengths while rank 1 raised `C12
violations` and exited 1, and the log held no number of rank 1's own to read (`say` speaks
only on the main rank). Nothing about `verify` was thereby known either way: the second
shard had never been measured in twelve jobs.

GEMMA_VERIFY_LEVEL=short trims the battery to one length and 3 rounds, and drops the
timings: that is what the whole `pytest tests/gpu` suite runs, the job itself runs
`full` first. GEMMA_VERIFY_LENGTHS="1023,1500" runs only those lengths, which is how a
job reruns the lengths a dead attempt left without a result (S31-6).

Two defences against losing a whole GPU window: `arm` re-arms a `faulthandler` watchdog
per phase, so a collective that never returns prints the stacks of every thread and dies
instead of sitting silent until the job's own `timeout` kills it (S31-6: 24 minutes of
nothing, exit 124, no clue in the log); and the battery runs **before** `timings`, so a
window that gets cut short still carries the C12 verdict for the lengths it covered, and
loses only the milliseconds (S31-8 was SIGTERMed from outside 8 s into the timings, with a
healthy run behind it and no result in front of it).

What is **not** here any more: a collective before `load_model`. Jobs S31-7/S31-9 added a
`warm_collectives` meant to size `parallel.TP._buf` while the device was still empty (the
theory: the oneCCL deaths of S31-2/S31-4 and the hang of S31-6 all asked for that room on
a full device). It cost two windows instead of saving them -- `dist.barrier()` in S31-7
(22 of 23 ranks, `UR_RESULT_ERROR_DEVICE_LOST`), plain `torch.xpu.synchronize` after an
`all_reduce`/`all_gather` in S31-9 (rank1, ~20 s after the ranks came up, and the handler
meant to make it non-fatal raised too, on `empty_cache`) -- and in that same window of
S31-9 the canary and the 256 two-rank tests of `pytest tests/gpu` passed, i.e. every
collective taken **after** the load was healthy while the only two processes that died
were the two that talked before it. S31-3, with no warm-up at all, ran the whole
7-length battery in 60 s. So: no device call before the weights, and the loader's blocks
are handed back before the first (5-token) step. The room `TP._buf` still needs for a
`verify`-sized collective is taken **after** the load instead, by `prewarm_verify_buffers`.

Run only inside a GPU job (2.4).
"""
import faulthandler
import json
import math
import os
import random
import signal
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
FULL_LENGTHS = [5, 500, 1000, 1020, 1023, 1024, 1500]


def lengths_from_env(default):
    """`GEMMA_VERIFY_LENGTHS="1023,1500"` runs only those lengths. A full attempt that dies
    part-way (a collective hang, a backend death) has already measured the lengths that
    printed a `RES` line, so the job reruns the rest in fresh processes and one bad length
    costs one battery, not the window. Empty or unset -> the default of the level."""
    out = [int(x) for x in os.environ.get("GEMMA_VERIFY_LENGTHS", "").replace(",", " ").split()]
    return out or list(default)


LENGTHS = lengths_from_env(FULL_LENGTHS if LEVEL == "full" else [1023])
ROUNDS = 20 if LEVEL == "full" else 3
# watchdog seconds: a battery of one length is ~40 s of GPU at the outside, so these are
# ~10x the honest cost -- far from a false alarm, near enough that a hang costs minutes
LOAD_WATCHDOG = 600                # GGUF header + tokenizer + 60 GB of weights
PHASE_WATCHDOG = 240 if LEVEL == "short" else 420
CHECK = 32                       # steps compared after every rollback (C12: 32 passi)
DLIM, GAPLIM = 2e-2, 5e-2        # C12 limits
CACHE_LIM = 0.0                  # slots no `verify` ever wrote: bit-identical, nothing more
# The slots a `verify` did write are two kernels rounding the same row (`attn_verify` +
# `gemm` against `attn_decode` + `gemv`), and the two paths then **keep walking**: each kept
# row is a few ulp off the replay's, so the distance of these slots grows with the context
# built on top of them. Only a reading that cancels the magnitude of the slot separates that
# from a bug, so the gate is relative and in fp16 steps of that same magnitude. Job S31-11
# (`full`, 20 rounds): grown rel 8.8e-4..1.1e-2 and 1..23 ulp over ctx 67..1578 with the
# `clean` group bit-identical at all seven lengths, and `CHAOS` in the same run turns **one**
# ulp of one K element into |d| 1.1 on the logits over 32 steps. An absolute limit here
# measures that amplification, not `verify` -- 5e-2 did exactly what S31-4 had already
# written about `drift`, failing len 500/1020/1023 on slots of magnitude ~16.
GROWN_REL_LIM = 5e-2             # a row restored from the wrong slot is O(1) relative
GROWN_ULP_LIM = 64.0             # ... and > 100 fp16 steps of its own magnitude (seeded on
                                 # the CPU: `test_the_probe_finds_a_row_restored_from_the_`
                                 # `wrong_slot`); 23 was the worst legitimate value
T_SAME = (2, 4, 8)               # the block sizes of the `SAME` check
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


def first_diff(a, b):
    """Index of the first entry where two token sequences part (`a` is the speculative
    run, `b` the clean one): the two paths then share the context of every step up to and
    including that index, and of no later one."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def token_gate(rows):
    """C12 clause 2 over the compared steps of a run: `rows` is the per-step
    (same greedy token, gap top1-top2 of the clean path). The greedy sequence must not
    part; a step where it parts is only excused at a near tie of the clean path.
    Returns (ok, the steps where it parted -- all of them, so a report can say where)."""
    out = [i for i, (same, gap) in enumerate(rows) if not same]
    return all(rows[i][1] < GAPLIM for i in out), out


def fp16_ulp(x):
    """Distance to the next fp16 number after |x| (`0.0` for x = 0): the spacing of the
    exponent of |x|. The cache is fp16, so one of these is a single rounded last bit --
    what two kernels computing the same row in fp32 and storing it once each can differ by."""
    return 0.0 if x == 0.0 else 2.0 ** (math.floor(math.log2(abs(x))) - 10)


def ulp_stats(d, ref, mask):
    """Stats of `d` (|delta| per slot) over the slots of `mask`, with `ref` = the clean
    value per slot: (max |delta|, max |delta| over max |ref|, max |delta| / fp16_ulp of
    that slot's own reference, how many slots differ at all). An empty group is (0,)*4."""
    if not bool(mask.any()):
        return 0.0, 0.0, 0.0, 0
    dv, rv = d[mask], ref[mask].abs()
    nz = int((dv > 0).sum())
    # the ulp of the slot's *largest* value: a lower bound for the ratio of any element of
    # the slot, which is what matters here (a whole row from the wrong position is ~100)
    ulp = max((float(x) / (fp16_ulp(r) or 2.0 ** -24))
              for x, r in zip(dv.tolist(), rv.tolist()) if x > 0.0) if nz else 0.0
    return (float(dv.max()), float(dv.max()) / max(float(rv.max()), 1e-30), ulp, nz)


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
    """The same steps driven by an external token list, so both runs see the same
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
    `verify` wrote and `decode` rewrote, where only the last bit of the fp16 store can
    differ. Empty slots and slots holding a position >= n_past (a rejected row in a full
    cache, never read again) are in neither group."""
    kp = kv_key_pos(n_past, n_slots, window, device, dtype=torch.int64)
    valid = (kp >= 0) & (kp < n_past)
    return valid & (kp < L0), valid & (kp >= L0)


def cache_probe(model, snap, n_past, L0):
    """The cache the `verify` rounds left (`snap`, copied off the GPU before the 32 steps)
    against the one `replay` built: over every layer and K/V, in the two groups of
    `slot_groups`, the largest |delta|, that over the largest |value| of the group, the same
    in fp16 ulp of the slot's own exponent, and how many slots differ at all. The clean
    group must be exactly 0: `rollback` restores what it saved bit for bit."""
    dev = model.tp.device
    stats = {f"{g}_{t}": 0.0 for g in ("clean", "grown") for t in ("abs", "rel", "ulp")}
    stats.update({f"{g}_nz": 0 for g in ("clean", "grown")})
    for L, (kc, vc), (ka, va) in zip(model.layers, model.cache, snap):
        window = model.cfg.window if L.swa else 0
        clean, grown = slot_groups(n_past, window if window else model.max_ctx, window, L0, dev)
        for kind, cache, ref in (("K", kc, ka), ("V", vc, va)):
            ref = ref.to(dev)
            d = (cache.float() - ref.float()).abs().amax(dim=(0, 2))   # per slot
            a = ref.float().abs().amax(dim=(0, 2))
            for gname, mask in (("clean", clean), ("grown", grown)):
                abs_, rel, ulp, nz = ulp_stats(d, a, mask)
                stats[f"{gname}_abs"] = max(stats[f"{gname}_abs"], abs_)
                stats[f"{gname}_rel"] = max(stats[f"{gname}_rel"], rel)
                stats[f"{gname}_ulp"] = max(stats[f"{gname}_ulp"], ulp)
                stats[f"{gname}_nz"] += nz
    return stats


CACHE_KEYS = tuple(f"{g}_{t}" for g in ("clean", "grown") for t in ("abs", "rel", "ulp")) \
    + ("clean_nz", "grown_nz")


def cache_world(probe, tp):
    """This rank's `cache_probe` reading, put next to the other ranks'.

    The KV heads are split across the group, so the slots `cache_probe` just measured are
    **this rank's shard**: rank 0 seeing `clean=0.0e+00/0` says nothing about rank 1's, and
    a `rollback` row lost on the far shard would gate green here while the far rank raised
    `C12 violations` (S31-12: rank 0 printed `ALL OK`, `torchrun` reported `Root Cause: rank
    1, exitcode 1`, and the log had no number of that rank to read).

    So the gate is a world gate: the maxima over the ranks -- one bad slot anywhere is a
    violation -- and the sums for the counts. It travels on `tp.all_gather`, the one
    collective this path already uses and production always has; the message is 8 float32,
    far inside the `1 << 20` buffers that exist after `prewarm_verify_buffers`, so no `_buf`
    grows here. Returns `(aggregate, rows)`, `rows` one `CACHE_KEYS` row per rank, so a red
    line can name the shard it came from. With one rank this is the local reading."""
    own = torch.tensor([probe[k] for k in CACHE_KEYS], dtype=torch.float32)
    rows = own.view(1, -1) if getattr(tp, "world", 1) <= 1 else \
        tp.all_gather(own).view(-1, len(CACHE_KEYS))
    agg = {}
    for i, k in enumerate(CACHE_KEYS):
        col = rows[:, i]
        agg[k] = float(col.sum()) if k.endswith("_nz") else float(col.max())
    return agg, rows


def cache_text(a):
    """One cache reading as the log prints it."""
    return (f"clean={a['clean_abs']:.1e}/{int(a['clean_nz'])} "
            f"grown={a['grown_abs']:.1e}/{int(a['grown_nz'])} "
            f"(rel {a['grown_rel']:.1e}, {a['grown_ulp']:.0f} ulp)")


def same_state(model, ids, pool, rng, say):
    """`verify` against `decode` on one and the same starting state, for T in `T_SAME`,
    both from a fresh prefill of `ids`. Row i of the block is the model after `ids` + the
    first i+1 rows, and the reference is the same context walked one `decode` at a time:

    * `pure` -- row i of the `verify` against that reference: `attn_verify` + `gemm`
      against `attn_decode` + `gemv`, one step, nothing accumulated.
    * `cont` -- what the speculative loop really keeps: after `verify` + `rollback(pos0+1)`
      the kept rows are the `verify`'s own, so continuing with `decode` starts from a cache
      whose first row was written by the other kernel. That difference is exactly what the
      32-step `DRIFT` of `battery` goes on amplifying, so it is measured one step at a time.

    Both must pass C12 clause 1 for every row of every T."""
    bad, wpure, wcont, worst_T = 0, 0.0, 0.0, 0
    for T in T_SAME:
        rows = [pool[rng.randrange(len(pool))] for _ in range(T)]
        model.reset()
        model.forward(ids)
        pos0 = model.n_past
        lg = [row.float().cpu().clone() for row in model.verify(rows)]
        model.rollback(pos0 + 1)                              # keep row 0, as the loop does
        cont = [model.decode(t).float().cpu().clone() for t in rows[1:]]
        model.reset()
        model.forward(ids)                                    # the same context, row by row
        ref = [model.decode(t).float().cpu().clone() for t in rows]
        for i in range(T):
            for tag, have in (("pure", lg[i]), ("cont", None if i == 0 else cont[i - 1])):
                if have is None:
                    continue
                ok, d, gap, same = c12(have, ref[i])
                if tag == "pure":
                    wpure = max(wpure, d)
                else:
                    wcont = max(wcont, d)
                worst_T = T if max(wpure, wcont) == d else worst_T
                if not ok:
                    bad += 1
                    say(f"    SAME T={T} row {i} {tag} d={d:.2e} gap={gap:.2e} "
                        f"same={same}", flush=True)
    say(f"SAME T={list(T_SAME)} dmax pure={wpure:.2e} cont={wcont:.2e} (worst T={worst_T}) "
        f"bad={bad} {'OK' if bad == 0 else 'FAIL'}", flush=True)
    return bad == 0


def row_delta(a, b):
    """Largest |delta| over the 10 highest logits of `b`, maxed over the steps of two
    runs of `CHECK` rows each (the same 10 logits C12 looks at)."""
    return max((x.gather(0, y.topk(10).indices) - y.gather(0, y.topk(10).indices))
               .abs().max().item() for x, y in zip(a, b))


def chaos(model, snap, n_past, start, layer):
    """How much the model amplifies one bit of the cache. `snap` is a host copy of the
    cache of the state at `n_past` tokens (all three runs are driven by the same greedy
    tokens, so their contexts are identical). The first run fixes that sequence, the second
    is its copy (bit-identical, or the whole comparison is noise: `REP`), the third after
    moving **one** fp16 element of the row of `layer` at position n_past - 3 by one ulp.
    Returns (|delta| of the third run, |delta| of the replay, the size of the
    perturbation, the value it was applied to)."""
    dev = model.tp.device
    L = model.layers[layer]
    slot = (n_past - 3) % (model.cfg.window if L.swa else model.max_ctx)
    kc = model.cache[layer][0]

    def restore():
        for (a, b), (ka, va) in zip(model.cache, snap):
            a.copy_(ka.to(dev))
            b.copy_(va.to(dev))
        model.n_past = n_past

    fed = steps(model, start)[1]
    restore()
    l1 = steps_driven(model, fed)
    restore()
    rep = row_delta(l1, steps_driven(model, fed))
    restore()
    old = kc[0, slot, 0].clone()
    kc[0, slot, 0] = torch.nextafter(old, torch.full_like(old, float("inf")))
    step, ref = float(kc[0, slot, 0] - old), float(old)
    return row_delta(l1, steps_driven(model, fed)), rep, step, ref


def battery(model, ids, rounds, do_chaos, say):
    """`rounds` verify+rollback rounds, then the C12 checks of the module docstring: the
    32 greedy steps of both paths (free), the cache slot by slot, and `verify` against
    `decode` on one and the same state. Returns True when the gates hold."""
    say(f"[gemma4] len {len(ids)} start {time.strftime('%T')}", flush=True)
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
    # `.cpu()` on a CPU tensor is the same object, so clone: a `snap` that aliases the
    # live cache is no snapshot at all (it only copies for real on a device tensor).
    snap = [(k.cpu().clone(), v.cpu().clone()) for k, v in model.cache]  # the rounds' state

    lA, fedA = steps(model, pending)                   # speculative path, free run
    replay(model, ids, kept[L0:])                      # the clean path, token by token
    probe = cache_probe(model, snap, len(kept), L0)
    del snap
    lB, fedB = steps(model, pending)                   # clean path, free run

    # the two runs share a context up to the first token they feed differently (C12 clause
    # 2 is about the sequences); compare every step that still has one
    j = first_diff(fedA, fedB)
    n = min(j, CHECK - 1)
    curve, gate, bad, near = [], [], 0, 0
    for i in range(n + 1):
        ok, d, gap, same = c12(lA[i], lB[i])
        curve.append(d)
        gate.append((same, gap))
        bad += 0 if ok else 1
        near += 1 if (same and gap < GAPLIM) else 0
    tok_ok, ties = token_gate(gate)
    drift = max(curve) if curve else 0.0
    # the cache gate is over **every** rank's shard (`cache_world`): heads are split, and
    # S31-12's rank 1 failed a gate that rank 0 had printed OK for, invisibly.
    cache, crow = cache_world(probe, model.tp)
    cmax, cnz = cache["clean_abs"], cache["clean_nz"]
    gmax, gz = cache["grown_abs"], cache["grown_nz"]
    gulp, grel = cache["grown_ulp"], cache["grown_rel"]
    cache_ok = cmax <= CACHE_LIM and grel <= GROWN_REL_LIM and gulp <= GROWN_ULP_LIM
    say(f"RES len={len(ids):<5d} rounds={rounds} verified={verified:<4d} kept={accepted:<4d} "
        f"ctx={len(kept):<5d} steps_cmp={n + 1} steps_out={bad} near_ties={near} "
        f"drift={drift:.2e} {'OK' if (cache_ok and tok_ok) else 'FAIL'}", flush=True)
    say("CURVE len=%-5d d=%s" % (len(ids), " ".join(f"{d:.1e}" for d in curve)), flush=True)
    parted = [i for i in ties if gate[i][1] >= GAPLIM]           # a parting no tie excuses
    how = ("identical" if not ties else
           f"parted at {','.join(map(str, ties))}"
           + (" at a near tie only" if not parted
              else f", {','.join(map(str, parted))} at a non-tie"))
    say(f"TEXT len={len(ids):<5d} diverges={'-' if j > CHECK else j} {how}"
        f"{' FAIL' if parted else ''}", flush=True)
    say(f"CACHE len={len(ids):<5d} {cache_text(cache)} "
        f"(max over {crow.shape[0]} cache shards) {'OK' if cache_ok else 'FAIL'}", flush=True)
    say("CACHE-ROWS len=%-5d %s" % (len(ids), " | ".join(
        f"r{r} {cache_text(dict(zip(CACHE_KEYS, (float(v) for v in row))))}"
        for r, row in enumerate(crow))), flush=True)

    if do_chaos:
        replay(model, ids, kept[L0:])
        snap = [(k.cpu().clone(), v.cpu().clone()) for k, v in model.cache]
        lay = next(i for i, L in enumerate(model.layers) if L.swa)
        d, rep, step, ref = chaos(model, snap, len(kept), pending, lay)
        del snap
        say(f"CHAOS len={len(ids):<5d} one fp16 ulp on K of layer {lay} ({step:.1e} on "
            f"{ref:.2f}) -> |d| {d:.1e} over {CHECK} steps (replay {rep:.1e}, must be 0)",
            flush=True)

    model.reset()
    model.forward(kept)                                # info only: a bulk prefill is the
    lC = steps_driven(model, fedA)                     # bf16 path, not a C12 reference
    say(f"PRE len={len(ids):<5d} dmax={row_delta(lA, lC):.2e} "
        f"(bulk-prefill reference, not a gate)", flush=True)

    # `same_state` is **not** behind an `and`: job S31-11 wrote `cache_ok and tok_ok and
    # same_state(...)` and so skipped the clause-1 verdict at exactly the three lengths
    # (500, 1020, 1023) where another gate tripped -- including the two that cross the
    # 1024-slot ring, the ones this section exists to measure. Every length prints `SAME`.
    same_ok = same_state(model, ids, pool, rng, say)
    return cache_ok and tok_ok and same_ok


def arm(seconds):
    """Re-arm the process watchdog. `faulthandler`'s timer lives on a C thread of its own, so
    it fires even with the main thread stuck inside a backend call: it prints the stack of
    every thread and aborts. Every phase re-arms it, so a pending timer is one phase's budget
    and "no line for twenty minutes" (S31-6) becomes a stack naming the call that never
    returned. Only `main` arms it -- a CPU test that imports this module must not leave a
    timer running in its pytest process."""
    faulthandler.dump_traceback_later(seconds, exit=True)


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


def prewarm_verify_buffers(model, tok, say):
    """One `verify` at the widest block the run will ever send (T = spec_max), taken here --
    after the healthy 5-token warm-up, before any measurement -- so that the persistent
    transport buffers reach their final size once, in a line the log names.

    `parallel.TP._buf` keeps one buffer per (purpose, dtype) and reallocates it when a
    bigger message arrives; `parallel.py` itself says what that costs on a device that
    already holds the weights: oneCCL registering a new address ends in
    `UR_RESULT_ERROR_OUT_OF_RESOURCES`. `decode` gathers one row of the head, which stays
    under the 1<<20 floor the buffer starts at, while `verify` gathers T rows: with
    `n_vocab` = 262144 that is T * 262144 fp32 elements in `ag_out`, so **T >= 5** is the
    first message big enough to move it (the layers' `ar` rows never get there: 8 * 5376).
    Jobs S31-2, S31-4 and S31-10 died exactly
    there, in the head gather of `_verify_body`, while the short battery of this same
    worker, the canary and the 257 two-rank tests were green in the same window. Sizing the
    room is the fix the report asks for in `pynference/parallel.py`, which is outside S31's
    perimeter: until that lands, the harness sizes it by sending the real message, through
    the real path, **after** the load -- a pre-load warm-up of the same buffers lost two
    windows (module docstring).

    Non-fatal, and the handler touches no device call: S31-9's `except` raised on its own
    `empty_cache` and killed a run that was meant to survive the failure. If this fails the
    battery runs anyway, fails where it used to fail, and finds one named line in front of
    it. State left dirty costs nothing: `battery` and `timings` both start with a reset."""
    t0 = time.perf_counter()
    try:
        model.verify(prompt_ids(tok, model.spec_max))
    except Exception as exc:                       # noqa: BLE001: see the docstring
        say(f"[gemma4] verify prewarm FAILED {type(exc).__name__}: {exc} "
            f"({time.perf_counter() - t0:.1f}s) {time.strftime('%T')}", flush=True)
        return False
    say(f"[gemma4] verify prewarm ok T={model.spec_max} "
        f"({time.perf_counter() - t0:.1f}s) {time.strftime('%T')}", flush=True)
    return True


@torch.inference_mode()
def main():
    """Whole battery under `inference_mode`, the production regime: `decode` is only
    ever reached through `forward`, which carries the decorator, and the TP buffers
    (`parallel.TP._bufs`) are created on first use -- a buffer born as an inference
    tensor cannot be written in place outside the mode (the S31-2 job failure)."""
    # the outer `timeout` of a job sends SIGTERM: dump where every rank was instead of
    # leaving a bare "Received 15 death signal" in torchrun's own log (S31-6). `chain=True`
    # is not optional: with the default (False) the handler replaces the terminate action,
    # the dump is printed and the process **survives** the kill (measured, scratch/fh_sig.py)
    faulthandler.register(signal.SIGTERM, all_threads=True, chain=True)
    arm(LOAD_WATCHDOG)
    tp = TP()
    say = (lambda *a, **k: None) if not tp.is_main else print
    say(f"[gemma4] ranks up, loading {MODEL} {time.strftime('%T')}", flush=True)
    g = GGUFFile(MODEL)
    tok = load_tokenizer(g)
    # No device call before this line, and nothing of the sort may come back (module
    # docstring): a `dist.barrier()` (S31-7) and then an `all_reduce`/`all_gather` +
    # `synchronize` (S31-9) both lost the device on rank1 ~20 s after the ranks came up,
    # with the weights still to load, while every post-load collective of the same window
    # -- the canary, the 256 two-rank tests -- was fine.
    model = load_model(g, tp, max_ctx=8192)
    model.fast_decode, model.use_graph = True, False   # the plain fused decode path
    say(f"[gemma4] level={LEVEL} lengths={LENGTHS} window={model.cfg.window} "
        f"spec_max={model.spec_max} cache={model.kv_bytes() / 2 ** 30:.1f}GiB "
        f"load={model.load_seconds:.0f}s {time.strftime('%T')}", flush=True)

    # the two S31-6 defences in one place: give the loader's cached blocks back, then run
    # the first real steps (and so the first gather of the head) on the smallest prompt
    torch.xpu.synchronize(tp.device)
    torch.xpu.empty_cache()
    arm(PHASE_WATCHDOG)
    model.reset()
    model.forward(prompt_ids(tok, 5))
    torch.xpu.synchronize(tp.device)
    say(f"[gemma4] warm-up ok {time.strftime('%T')}", flush=True)

    # The widest collective of the run, once, on the way in: `TP._buf` must not have to grow
    # while the weights and the cache already hold the device (see `prewarm_verify_buffers`).
    arm(PHASE_WATCHDOG)
    prewarm_verify_buffers(model, tok, say)

    # The C12 verdict first, the milliseconds last. S31-8 is why: the whole job (bash
    # included, since the `echo` after `timeout` never ran) was SIGTERMed from outside 8 s
    # into `timings` -- ranks warmed, weights loaded, warm-up steps done, no CCL error -- and
    # a window that had everything needed to answer C12 came back with neither, for a number
    # (c(T)) S31-3 had already measured. `battery` prints `RES len=L` per length, so a short
    # window now leaves the verdict for every length it covered; timings is the one thing
    # losing which closes no question. Only for the full set, so a resume of a few lengths
    # does not re-measure (and re-print) them. It stays before the `raise` below: a C12 red
    # should still say what `verify` costs.
    chaos_len = 1023 if 1023 in LENGTHS else LENGTHS[len(LENGTHS) // 2]
    ok = True
    for L in LENGTHS:
        arm(PHASE_WATCHDOG)
        ok = battery(model, prompt_ids(tok, L), ROUNDS, L == chaos_len, say) and ok
        say(f"[gemma4] len {L} done {time.strftime('%T')}", flush=True)
    if LEVEL == "full" and LENGTHS == FULL_LENGTHS:
        arm(PHASE_WATCHDOG)
        timings(model, prompt_ids(tok, 1024), tp, say)
    faulthandler.cancel_dump_traceback_later()       # nothing pending while it reports
    if not ok:
        # every rank, not `say`: an invisible non-main rank is exactly what made S31-12's
        # `battery exit 1` unreadable (rank 0 said `ALL OK`, rank 1 said nothing at all)
        print(f"[gemma4] rank {tp.rank} reports C12 violations "
              f"(see the RES/CACHE lines, aggregated over the shards)", flush=True)
        raise SystemExit("C12 violations: see the RES lines above")
    say("ALL OK", flush=True)
    tp.close()


if __name__ == "__main__":
    main()
