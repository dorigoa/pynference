"""S35 steps 3-4 worker: `Qwen35.verify` + `rollback` with the real Qwen3.8-27B weights, on
the two GPUs (TP, under torchrun). Launched by tests/gpu/test_qwen35_rollback.py.

The card's question is whether the model is **indistinguishable** from one that only ever
got the kept prefix (C11), with the DeltaNet states -- which cannot be rewound -- and the
K-1 rows of the conv history (the card's trap) put back by hand. Every round answers it on
one and the same starting state, three readings deep:

* `STEP` -- the first step after a `rollback`, against the `decode` it replaces. Path A
  verifies T tokens, rolls back keeping k of them, and decodes the next token. Path B
  restores the states, decodes the k kept tokens one at a time, and decodes **that same
  token** at the same position with the same input. C12 clause 1 judges the two logit rows
  (|delta| <= 2e-2 on the 10 highest, same greedy token, or a near tie). This is the test
  the card calls the most sensitive one, taken alone: `rollback` is the only thing between
  the two paths.
* `STATE` -- the live delta state and conv history right after the `rollback`, against the
  same tensors on the reference chain, per layer, in max-abs and relative L2. `STEP` is the
  contract; `STATE` names the layer when it fails, and catches a wrong buffer row that the
  64 layers of attention would otherwise smear into one unreadable number.
* `POISON` -- `n_past` is all that moves on the 16 attention layers (their caches are full:
  3.8), so the rows a rejected token left behind stay in the cache, hidden by nothing but
  `n_past`. They are overwritten with a value no real row holds; if the step read one, its
  logits could not survive C12, and `POISON` says so apart from `STEP`: the same step run
  twice from the same state, once poisoned, must be **bit-identical**.
* `BLOCK` -- the block itself: row k-1 of `verify`'s logits against the k-th `decode` of the
  reference chain. Same state, no rollback in the middle, so it tells `verify` apart from
  `rollback` when one of them is red.
* `TEXT` -- the card's 32 steps: from the state the rounds of a length leave, one
  `verify` + `rollback(pos0+k)` and then 32 greedy steps of the model's own making (arm A),
  against that same state rewound, walked token by token, and the same 32 steps (arm B).
  C12 clause 2 gates it: the two greedy sequences may not part, and where they do the clean
  path must have been at a near tie. `drift` (largest |delta| over the compared steps) is
  printed and does **not** gate -- S31 measured what these models do to one fp16 ulp of a K
  row over 32 steps (|d| 0.29 on Gemma, token identical), and clause 1 is gated where the two
  paths still share their state, in `STEP`. Two arms per length: `k = 1` (the widest
  `rollback`: `T-1` hidden rows) and `k = T` (a block accepted whole, the commit path).

The two paths start from the identical state because `Snap` copies every DeltaNet state,
every conv history and the KV rows the `verify` is about to write, and puts them back
(`models/qwen35.py::_capture` uses the same trick to undo a graph warm-up that corrupts
in-place buffers). No second model, no re-prefill: the round ends on the reference chain,
so the context keeps walking real text and the next round starts from a legitimate state.
That is also how the card's "un modello nuovo" is read here, in `TEXT` as in the rounds: the
clean path is the same weights and the same state with the kept prefix fed token by token,
which starts *bit*-identically (a second `load_model` costs another 15,25 GB per rank -- see
`free_gib` -- on a device that has 15,43 free, to compare two states that were never
identical to begin with), and it is the reading S31 used for Gemma for the same reason.

Every decision (block, k, T) comes from a seeded `random.Random` and every gate from the
`all_gather`ed logits, so the two ranks cannot diverge (3.4 rule 1). The per-rank numbers
(states and histories are sharded by head) are gathered into one world line, and a rank
that fails signs itself with `print` rather than `say`: S31-12 is the case where rank 0
printed `ALL OK` while a silent rank 1 exited 1.

QWEN_VERIFY_LEVEL=short (one length, 3 rounds, no timings) is what the whole
`pytest tests/gpu` suite runs; the job runs `full` first (the four prompt lengths of the
card, 5 / 100 / 1000 / 3000 tokens). QWEN_VERIFY_LENGTHS="1000 3000" runs only those lengths.

`arm` re-arms a `faulthandler` watchdog per phase (S31-6: a collective that never returned
sat silent for 24 minutes and the window ended with nothing in the log), the prewarm takes
the widest collective of the run **after** the load, and `timings` runs last, so a window
cut short loses milliseconds and not the verdict (S31-8). Nothing touches the device
before `load_model` (the S31-7/S31-9 lesson, module docstring of
`tests/gpu/_gemma_verify_worker.py`).

Run only inside a GPU job (2.4).
"""
import faulthandler
import json
import os
import random
import signal
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from pynference.gguf import GGUFFile                          # noqa: E402
from pynference.models import load_model                      # noqa: E402
from pynference.parallel import TP                            # noqa: E402
from pynference.tokenizer import chat_prompt, load_tokenizer  # noqa: E402

MODEL = os.environ.get("QWEN_GGUF", "/nvme/gguf/qwen3.8/Qwen3.8-27B-Q8_0.gguf")
LEVEL = os.environ.get("QWEN_VERIFY_LEVEL", "full")
FULL_LENGTHS = [5, 100, 1000, 3000]     # the four prompt lengths of the card (step 4)


def lengths_from_env(default):
    """`QWEN_VERIFY_LENGTHS="1000"` runs only those lengths, so a dead attempt costs the
    lengths that printed no `RES` line and not the window."""
    out = [int(x) for x in os.environ.get("QWEN_VERIFY_LENGTHS", "").replace(",", " ").split()]
    return out or list(default)


LENGTHS = lengths_from_env(FULL_LENGTHS if LEVEL == "full" else [200])
ROUNDS = 8 if LEVEL == "full" else 3
T_CYCLE = (2, 4, 8)                 # block widths a round uses, in order
SEED = 20251203
DLIM, GAPLIM = 2e-2, 5e-2           # C12 clause 1, as in the Gemma worker
# A state taken from the wrong buffer row is not a perturbation of the right one: two
# consecutive states of one layer are O(1) apart in relative L2, while two kernels that
# round the same token differ at the 1e-5 level in one layer (job S35-1, the S20 bar) and
# grow through the layers above them. 5e-3 sits between, and both sides of it are seeded in
# tests/cpu/test_qwen35_rollback_flow.py (a wrong row red, the same row green).
STATE_REL_LIM = 5e-3
HIST_REL_LIM = 5e-3
POISON_LIM = 1e-6                   # hidden rows read or not: identical, or not at all
POISON = 300.0                      # a value no KV row of real text holds (in fp16 range)
CHECK = 32                          # free steps compared after the rounds (C12: 32 passi)
LOAD_WATCHDOG = 900
PHASE_WATCHDOG = 300 if LEVEL == "short" else 600
PROMPTS = json.loads(open(os.path.join(ROOT, "tests", "golden",
                                       "spec_prompts.json"), encoding="utf-8").read())


def prompt_text():
    """The 6 C15 prompts as one text, chat prompts in their chat form (the same rendering
    the Gemma worker and `bench/spec_cost.py` use)."""
    return " ".join(chat_prompt(p["messages"]) if "messages" in p else p["text"]
                    for p in PROMPTS)


def prompt_ids(tok, n):
    """n token ids of real text, repeated as needed (a round only ever needs the next
    `spec_max` of them, and the sequence is not sampled: what matters is real statistics)."""
    base = tok.encode(prompt_text())
    return (base * (n // len(base) + 1))[:n]


# ------------------------------------------------------------------ the round's arithmetic
def rec_layers(model):
    """Indices of the DeltaNet layers: the ones with a state to put back."""
    return [il for il, L in enumerate(model.layers) if not L.is_attn]


def sample_layers(recs, n=6):
    """Every ~n-th recurrent layer, plus the first and the last: enough of the 48 to name
    the bad one, few enough to keep the reading off the log and off the clock. The states
    are the only big tensors here (1.57 MB each per rank); the histories are compared
    whole, wherever they are."""
    if len(recs) <= n:
        return list(recs)
    out = [recs[i * len(recs) // n] for i in range(n)]
    return sorted(set(out + [recs[0], recs[-1]]))


def hidden_rows(pos0, k, T):
    """The KV rows a `rollback(pos0 + k)` leaves in the cache and out of sight.

    `verify` wrote positions `pos0 .. pos0+T-1`; keeping k of them leaves `n_past = pos0+k`
    and the next step reads slots `0 .. pos0+k`. The row at `pos0+k` is the one the next
    `decode` **rewrites before** it reads the context, so it is not evidence either way and
    stays clean; what must never be read is `pos0+k+1 .. pos0+T-1`, and with k == T (a block
    accepted whole) there is nothing hidden at all -- which the round must still pass."""
    return list(range(pos0 + k + 1, pos0 + T))


def c12(a, b):
    """C12 clause 1 between two logit rows: (ok, delta on the 10 highest of b, gap
    top1-top2 of b, same greedy token)."""
    top = b.topk(10).indices
    d = (a.gather(0, top) - b.gather(0, top)).abs().max().item()
    v = b.topk(2).values
    return ((int(a.argmax()) == int(b.argmax()) and d <= DLIM)
            or (v[0] - v[1]).item() < GAPLIM), d, (v[0] - v[1]).item(), \
        int(a.argmax()) == int(b.argmax())


def gap(a, b):
    """(max |a-b|, ||a-b||/||b||) for two states or histories of one shape, on the device:
    the first for a row that is wrong somewhere, the second to tell a kernel's last bit from
    a state that belongs to another token."""
    d = (a - b).abs()
    return float(d.max()), float(d.norm() / (b.norm() + 1e-30))


def first_diff(a, b):
    """Index of the first entry where two token sequences part (`a` is the speculative run,
    `b` the clean one): the two paths share the context of every step up to and including
    that index, and of no later one -- so that is where comparing them stops making sense."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def token_gate(rows):
    """C12 clause 2 over the compared steps of a run: `rows` is the per-step
    (same greedy token, gap top1-top2 of the clean path). The greedy sequence must not part;
    a step where it does is only excused at a near tie of the clean path. Returns
    (ok, the steps where it parted -- all of them, so a report can say where)."""
    out = [i for i, (same, gp) in enumerate(rows) if not same]
    return all(rows[i][1] < GAPLIM for i in out), out


class Snap:
    """The live DeltaNet states and conv histories of every recurrent layer, plus the KV
    rows a `verify` at `pos0` of width up to `spec_max` is about to write, held on the
    device. `restore` puts them back together with `n_past`, which is what lets one round
    run its step twice (poisoned and clean) and then run the reference chain from the very
    same state."""

    def __init__(self, model):
        dev = model.tp.device
        self.rec = rec_layers(model)
        self.attn = [il for il, L in enumerate(model.layers) if L.is_attn]
        self.st = [torch.empty_like(model.cache[il][1]) for il in self.rec]
        self.hi = [torch.empty_like(model.cache[il][0]) for il in self.rec]
        self.rows = [torch.empty(2, model.n_kv_l, model.spec_max, model.cfg.head_dim,
                                 dtype=model.kv_dtype, device=dev) for _ in self.attn]
        self.pos0 = self.T = 0
        self.bytes = sum(t.numel() * t.element_size() for t in self.st + self.hi + self.rows)

    def save(self, model, pos0, T):
        assert T <= model.spec_max
        for j, il in enumerate(self.rec):
            self.st[j].copy_(model.cache[il][1])
            self.hi[j].copy_(model.cache[il][0])
        for j, il in enumerate(self.attn):
            kc, vc = model.cache[il]
            self.rows[j][0, :, :T].copy_(kc[:, pos0:pos0 + T])
            self.rows[j][1, :, :T].copy_(vc[:, pos0:pos0 + T])
        self.pos0, self.T = pos0, T

    def restore(self, model):
        #  a restore rewinds `n_past` and every state the `verify` wrote, which **is**
        #  discarding its block, so the "waiting for rollback" mark has to go with it:
        #  job S35-2 died here, in `timings`, where `verify` is looped with a restore
        #  between iterations (a `rollback` cannot be looped either) and the second
        #  warm-up call hit the guard. Inside a round nothing changes: every restore
        #  there follows a `rollback`, which has already cleared the mark.
        model._vmark = None
        for j, il in enumerate(self.rec):
            model.cache[il][1].copy_(self.st[j])
            model.cache[il][0].copy_(self.hi[j])
        pos0, T = self.pos0, self.T
        for j, il in enumerate(self.attn):
            kc, vc = model.cache[il]
            kc[:, pos0:pos0 + T].copy_(self.rows[j][0, :, :T])
            vc[:, pos0:pos0 + T].copy_(self.rows[j][1, :, :T])
        model.n_past = pos0


def poison(model, positions):
    """Overwrite the hidden KV rows with `POISON` (see `hidden_rows`). Both ranks, the same
    positions: the list comes from host-side numbers the ranks agree on."""
    if not positions:
        return
    idx = torch.tensor(positions, dtype=torch.long, device=model.tp.device)
    for il in [i for i, L in enumerate(model.layers) if L.is_attn]:
        kc, vc = model.cache[il]
        val = torch.full((len(positions), kc.shape[0], kc.shape[2]), POISON,
                         dtype=kc.dtype, device=kc.device).transpose(0, 1)
        kc.index_copy_(1, idx, val)
        vc.index_copy_(1, idx, val)


def grab(model, sample):
    """The reading `rollback` left behind: clones of the sampled delta states and of
    **every** conv history (48 x 3 x 5120 float32 = 3 MB, small enough to compare whole)."""
    st = {il: model.cache[il][1].clone() for il in sample}
    hi = {il: model.cache[il][0].clone() for il in rec_layers(model)}
    return st, hi


# ------------------------------------------------------------------ one round
def one_round(model, snap, stream, off, T, k, sample, say):
    """A `verify` of T tokens, a `rollback` keeping k of them, and the three readings.

    The round ends on the reference chain, having consumed `stream[off : off+k+1]`: the
    model is where plain decoding of real text would have left it, so the next round needs
    no reset and no second model."""
    pos0 = model.n_past
    block = stream[off:off + T]
    nxt = stream[off + k]                     # the token the first step gets, on both paths
    hrows = hidden_rows(pos0, k, T)
    snap.save(model, pos0, T)

    # 1) the poisoned step: it runs on exactly the states `rollback` produced
    rows = model.verify(block)
    model.rollback(pos0 + k)
    assert model.n_past == pos0 + k, (model.n_past, pos0, k)
    poison(model, hrows)
    la_p = model.decode(nxt).clone()
    snap.restore(model)

    # 2) the same step clean, and the states right before it
    model.verify(block)
    model.rollback(pos0 + k)
    a_st, a_hi = grab(model, sample)
    la = model.decode(nxt).clone()
    snap.restore(model)

    # 3) the reference: the k kept tokens one at a time, then that same step
    lb_blk = None
    for i in range(k):
        lb_blk = model.decode(block[i]).clone()      # row i of `verify` judges this very step
    b_st, b_hi = grab(model, sample)
    lb = model.decode(nxt)

    ok_blk, d_blk, _, _ = c12(rows[k - 1].clone(), lb_blk)
    ok_step, d_step, gap_step, same = c12(la, lb)
    pd = float((la_p - la).abs().max())
    st_gaps = {il: gap(a_st[il], b_st[il]) for il in sample}
    hi_gaps = {il: gap(a_hi[il], b_hi[il]) for il in a_hi}
    worst_stl = max(st_gaps, key=lambda il: st_gaps[il][1])
    worst_hil = max(hi_gaps, key=lambda il: hi_gaps[il][1])
    worst_st, worst_hi = st_gaps[worst_stl], hi_gaps[worst_hil]
    ok = (ok_step and ok_blk and pd <= POISON_LIM
          and worst_st[1] <= STATE_REL_LIM and worst_hi[1] <= HIST_REL_LIM)
    own = torch.tensor([d_blk, d_step, gap_step, pd,
                        worst_st[0], worst_st[1], worst_hi[0], worst_hi[1],
                        0.0 if ok_blk else 1.0, 0.0 if ok_step else 1.0,
                        0.0 if pd <= POISON_LIM else 1.0,
                        0.0 if worst_st[1] <= STATE_REL_LIM else 1.0,
                        0.0 if worst_hi[1] <= HIST_REL_LIM else 1.0],
                       dtype=torch.float32, device=model.tp.device)
    w = model.tp.all_gather(own).view(model.tp.world, -1).max(dim=0).values.tolist()
    bad = int(w[8]) + int(w[9]) + int(w[10]) + int(w[11]) + int(w[12])
    if not ok:
        print(f"[qwen35] rank {model.tp.rank} FAIL pos0={pos0} T={T} k={k} "
              f"blk={d_blk:.2e} step={d_step:.2e} gap={gap_step:.2e} poison={pd:.2e} "
              f"state_rel={worst_st[1]:.2e} (layer {worst_stl}) "
              f"hist_rel={worst_hi[1]:.2e} (layer {worst_hil})", flush=True)
    say(f"ROUND pos0={pos0} T={T} k={k} hidden={len(hrows)} "
        f"blk={w[0]:.2e} step={w[1]:.2e} gap={w[2]:.2e} same={int(same)} "
        f"poison={w[3]:.2e} state {w[4]:.2e}/{w[5]:.1e} hist {w[6]:.2e}/{w[7]:.1e} "
        f"{'OK' if bad == 0 else 'FAIL'}", flush=True)
    return w, bad


# ------------------------------------------------------------------ the battery
def battery(model, snap, stream, length, off, sample, say):
    """`ROUNDS` rounds over the text, the block width cycling over `T_CYCLE` and k drawn
    from a seeded rng (the card's `rollback` a punti casuali; k == T, the block accepted
    whole, comes round every `T_CYCLE` rounds). One line per round, one `RES` per length: a
    length that dies mid-way still leaves the rounds it measured."""
    rng = random.Random(SEED + length)
    worst, bad = [0.0] * 13, 0
    for n in range(ROUNDS):
        T = T_CYCLE[n % len(T_CYCLE)]
        k = rng.randint(1, T)
        if model.n_past + T + 2 > model.max_ctx:
            say(f"RES len={length} rounds={n} ctx={model.n_past} stopped: context full FAIL",
                flush=True)
            return False
        w, b = one_round(model, snap, stream, off, T, k, sample, say)
        bad += b
        worst = [max(x, y) for x, y in zip(worst, w)]
        off += k + 1                          # the reference chain consumed off .. off+k
    say(f"RES len={length} rounds={ROUNDS} ctx={model.n_past} "
        f"blk={worst[0]:.2e} step={worst[1]:.2e} poison={worst[3]:.2e} "
        f"state={worst[4]:.2e}/{worst[5]:.1e} hist={worst[6]:.2e}/{worst[7]:.1e} "
        f"{'OK' if bad == 0 else 'FAIL'}", flush=True)
    return bad == 0


# ---------------------------------------------------------------- the 32 steps after it
def steps(model, start, n=CHECK):
    """`n` greedy fused-decode steps from the current state, fed by the model's own argmax:
    (the logits of every step, the tokens fed -- `start` first, then the greedy token of each
    step). The logits come back to the host: 32 rows of a 248320-word head is 32 MB of pure
    reading, and they feed the gate, not the model. `clone` because `decode` hands out a
    reused buffer."""
    lg, fed, t = [], [], start
    for _ in range(n):
        out = model.decode(t).float().cpu().clone()
        lg.append(out)
        fed.append(t)
        t = int(out.argmax())
    fed.append(t)
    return lg, fed


def free_run(model, snap, stream, length, T, k, say, n=CHECK):
    """`TEXT`: the card's 32 steps against a model that only ever got the kept prefix.

    It runs where the rounds of `length` left the model, so the context is real text walked
    by real `decode`s and the live state has already been through `rollback` several times --
    which is what a round cannot show: a round compares *one* step, and here the difference
    between the two paths is left to walk for 32 steps of its own accord.

    Arm A verifies a block, keeps `k` of it, and runs on. Arm B rewinds to the same `Snap`,
    feeds the kept tokens one at a time, and runs on from there. `n_past`, the delta states
    and the conv histories are then the same on both paths, and the only thing that can
    differ is **how** the rows they kept were written (the `verify` kernel or the `decode`
    one) and which history `rollback` had to rebuild: the thing under test. The runs are
    compared up to the first token they feed differently (clause 2, `token_gate`); `drift` is
    the largest |delta| over those steps, printed and not gated, because over 32 self-fed
    steps it measures how much the model amplifies one rounded bit (module docstring) while
    clause 1 is gated at the step where the paths still share their state, in `STEP`.

    The `restore` that ends the run rewinds the block and `n_past`, not every row the 32 steps
    wrote beyond it: those are out of the model's sight from here on (a full cache, 3.8), and
    the next arm starts over at `pos0` -- so a path that read one would be red, never green.

    The gate needs no `all_gather` of its own, unlike the round's: `verify` and `decode` both
    hand out the gathered head, so what every rank compares here is already the sum over the
    world -- a shard that drifted on rank 1 moves the rows rank 0 is looking at."""
    pos0 = model.n_past
    if pos0 + T + n + 2 > model.max_ctx:
        say(f"TEXT len={length} ctx={pos0} T={T} k={k} skipped: context full FAIL", flush=True)
        return False
    block = stream[pos0:pos0 + T]
    assert len(block) == T, (len(block), T)         # the stream walks on with n_past
    snap.save(model, pos0, T)

    rows = model.verify(block)
    pending = int(rows[k - 1].argmax())             # read before the next verify reuses them
    model.rollback(pos0 + k)
    assert model.n_past == pos0 + k, (model.n_past, pos0, k)
    lA, fedA = steps(model, pending, n)

    snap.restore(model)
    last = None
    for i in range(k):
        last = model.decode(block[i])
    lB, fedB = steps(model, int(last.argmax()), n)
    snap.restore(model)                             # the next arm starts where the rounds left

    m = min(first_diff(fedA, fedB), n - 1)          # steps that still share a context
    curve, gate, near = [], [], 0
    for i in range(m + 1):
        ok, d, gp, same = c12(lA[i], lB[i])
        curve.append(d)
        gate.append((same, gp))
        near += 1 if (same and gp < GAPLIM) else 0
    tok_ok, diverges = token_gate(gate)
    drift = max(curve) if curve else 0.0
    if not tok_ok:
        print(f"[qwen35] rank {model.tp.rank} TEXT FAIL len={length} ctx={pos0} T={T} k={k} "
              f"diverges={diverges} drift={drift:.2e}", flush=True)
    say(f"TEXT len={length} ctx={pos0} T={T} k={k} hidden={len(hidden_rows(pos0, k, T))} "
        f"steps={m + 1}/{n} diverges={diverges or '-'} drift={drift:.2e} "
        f"near_ties={near} {'OK' if tok_ok else 'FAIL'}", flush=True)
    return tok_ok


def prewarm_verify_buffers(model, tok, say):
    """One `verify` at `T = spec_max`, right after the warm-up: `parallel.TP._buf` grows its
    buffer the first time a message needs more room, and `verify` gathers T rows of a
    248320-word head (T >= 5 passes the 1<<20-element floor). Doing that while the weights
    and the cache hold the device is what killed the Gemma battery four times (module
    docstring of `tests/gpu/_gemma_verify_worker.py`). The block is rolled back at once;
    what it leaves dirty is dropped by the `reset()` that opens the first length. Non-fatal,
    and its handler touches no device call."""
    t0 = time.perf_counter()
    try:
        ids = prompt_ids(tok, model.spec_max)
        model.verify(ids)
        model.rollback(model.n_past - len(ids) + 1)
        say(f"[qwen35] verify prewarm ok T={model.spec_max} "
            f"({time.perf_counter() - t0:.1f}s) {time.strftime('%T')}", flush=True)
    except Exception as e:                   # noqa: BLE001 - it must not cost the window
        say(f"[qwen35] verify prewarm FAILED {type(e).__name__}: {e} "
            f"{time.strftime('%T')}", flush=True)


def free_gib(model, snap, say):
    """Memory with the spec buffers live: `memory_report` on the model, not on a probe, plus
    the per-device free bytes (the step-2 note's number, read where it costs)."""
    for d in range(torch.xpu.device_count()):
        free, total = torch.xpu.mem_get_info(d)
        say(f"[mem] dev {d}: libero {free / 2 ** 30:.2f} GB su {total / 2 ** 30:.2f} GB",
            flush=True)
    say(f"[mem] memory_report {json.dumps(model.memory_report())}", flush=True)
    say(f"[mem] snapshot {snap.bytes / 2 ** 20:.0f} MB/rank (stati, storie e righe KV del "
        f"`Snap`, che e il costo del round, non del modello)", flush=True)


def timings(model, snap, tok, say):
    """What `verify` and `rollback` cost, last (S31-8: a cut window loses milliseconds,
    never the verdict). `verify` and `rollback` cannot be looped on their own -- one
    `rollback` per `verify`, and the block would grow the context on every repeat -- so
    each iteration ends on `snap.restore`, which rewinds the block *and* its mark: that
    is what makes `rb = (verify + rollback) - verify` a difference of two loops instead
    of a stopwatch around a single call (job S35-2 died on the missing mark clear)."""
    dev, ids = model.tp.device, prompt_ids(tok, 32)

    def timed(fn, n=10, warm=2):
        for _ in range(warm):
            fn()
        torch.xpu.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        torch.xpu.synchronize(dev)
        return (time.perf_counter() - t0) / n * 1e3

    snap.save(model, model.n_past, model.spec_max)
    base = timed(lambda: model.decode(ids[0]), n=30)
    snap.restore(model)
    out = []
    for T in T_CYCLE:
        pos0 = model.n_past
        snap.save(model, pos0, T)
        v = timed(lambda: (model.verify(ids[:T]), snap.restore(model)))
        vr = timed(lambda: (model.verify(ids[:T]), model.rollback(pos0 + T - 1),
                            snap.restore(model)))
        snap.restore(model)
        out.append(f"c({T})={v:.2f}ms verify+rollback({T})={vr:.2f}ms rb={vr - v:+.2f}ms")
    say(f"TIME decode={base:.2f}ms " + " ".join(out) + " (host wall, sync per call)",
        flush=True)


def arm(seconds):
    """Re-arm the process watchdog (S31-6): stacks of every thread and an abort, per phase,
    instead of twenty silent minutes. Only `main` arms it, so importing the module on the
    CPU leaves no timer running in pytest."""
    faulthandler.dump_traceback_later(seconds, exit=True)


@torch.inference_mode()
def main():
    faulthandler.register(signal.SIGTERM, all_threads=True, chain=True)
    arm(LOAD_WATCHDOG)
    tp = TP()
    say = (lambda *a, **k: None) if not tp.is_main else print
    say(f"[qwen35] ranks up, loading {MODEL} {time.strftime('%T')}", flush=True)
    g = GGUFFile(MODEL)
    tok = load_tokenizer(g)
    model = load_model(g, tp, max_ctx=8192)
    model.fast_decode, model.use_graph = True, False      # the fused decode of regress.sh
    recs = rec_layers(model)
    sample = sample_layers(recs)
    say(f"[qwen35] level={LEVEL} lengths={LENGTHS} rounds={ROUNDS} T={list(T_CYCLE)} "
        f"spec_max={model.spec_max} recurrent={len(recs)}/{len(model.layers)} layers, "
        f"state sample={sample} load={model.load_seconds:.0f}s {time.strftime('%T')}",
        flush=True)

    torch.xpu.synchronize(tp.device)
    torch.xpu.empty_cache()
    arm(PHASE_WATCHDOG)
    model.reset()
    model.forward(prompt_ids(tok, 5))
    torch.xpu.synchronize(tp.device)
    say(f"[qwen35] warm-up ok {time.strftime('%T')}", flush=True)
    arm(PHASE_WATCHDOG)
    prewarm_verify_buffers(model, tok, say)

    # the spec buffers exist now (the first verify took them), so this is where they count
    arm(PHASE_WATCHDOG)
    snap = Snap(model)
    free_gib(model, snap, say)

    ok = True
    for L in LENGTHS:
        arm(PHASE_WATCHDOG)
        model.reset()
        ids = prompt_ids(tok, L + 256)        # the battery walks on past the prefilled part
        model.forward(ids[:L])
        torch.xpu.synchronize(tp.device)
        say(f"[qwen35] len {L} start ctx={model.n_past} {time.strftime('%T')}", flush=True)
        ok = battery(model, snap, ids, L, L, sample, say) and ok
        # the card's two edges of the rollback, over 32 steps: `k = 1` leaves T-1 hidden rows
        # behind, `k = T` accepts the block whole (the commit path, the copy of a state)
        for T, k in ((model.spec_max, 1), (model.spec_max, model.spec_max)):
            arm(PHASE_WATCHDOG)
            ok = free_run(model, snap, ids, L, T, k, say) and ok
        say(f"[qwen35] len {L} done ctx={model.n_past} {time.strftime('%T')}", flush=True)
    if LEVEL == "full":
        arm(PHASE_WATCHDOG)
        timings(model, snap, tok, say)
    faulthandler.cancel_dump_traceback_later()
    if not ok:
        print(f"[qwen35] rank {tp.rank} reports C12/rollback violations "
              f"(see the ROUND/RES lines)", flush=True)
        raise SystemExit("rollback violations: see the RES lines above")
    say("ALL OK", flush=True)
    tp.close()


if __name__ == "__main__":
    main()
