"""S34 step 2 worker: the fused + captured `Gemma4MTP.step` of the MTP drafter, on the real
Gemma-4-31B weights and its real nextn head, on the two GPUs (TP, under torchrun). Launched
by tests/gpu/test_mtp_step_fast.py.

Job S34-1 measured one step of the head at 5,82 ms to read a few KB of KV -- launch-bound,
~25 kernels on a hidden of 1024. This step now has the target's fused kernels
(`K.rms_norm`/`K.norm_rope`/`K.add_norm`/`K.gelu_mul`/`K.attn_decode`/`K.attn_verify`, in
`_step_body`) and can be replayed as one XPUGraph (`_capture_fast`). Three paths run the same
`step(token, h, pos)`, and this file's job is to say they are the same step:

* `STEP` -- the **driven** comparison. The plain-torch step (`fast = False`, S33's reference,
  the one the CPU tests gate) walks a chain of `K` steps first and is the reference; its
  `(token, h)` of every step are then fed to the fused step eager (`fast, use_graph =
  True, False`) and to the captured one (`True, True`), so each path is measured on identical
  inputs and a difference cannot be a divergence that cascaded. Row by row, immediately: with
  a graph the returned rows *are* one static buffer, and the next step overwrites them. Gate
  per row: C12 (|delta| <= 2e-2 on the 10 highest logits of the reference, same greedy token,
  or a near tie of the reference), plus a relative limit on the hidden state the next step is
  fed.
* `TABLE` -- the tables a replay rebuilds on the device (a graph may not read the host). After
  a step, the int32 `key_pos` table and the `n`/`n_ring` scalars of the fused step are read
  back and compared with `kernels.kv_key_pos(n_past, window, window)` minus the one slot whose
  row the step hands to `attn_verify` as the block's own row. Run at two depths **with the
  same graph**, and the `REPLAY` line says the second depth did not capture a second graph: a
  table frozen at capture time is exactly the failure mode this design exists to avoid (plan
  3.4 rule 3), and the second depth is what would catch it.
* `CHAIN` -- the free chain each path really runs (each step fed its own `argmax` and its own
  `h_next`, as `MTPDrafter.draft` does): the `K` proposal ids must be identical across the paths, and a
  divergence is only allowed at the first difference and only at a near tie of the reference,
  because after it the three chains no longer draft the same thing.
* `DRAFT` -- the step back inside a cycle, with the target on its own graphs
  (`fast_decode, use_graph = True, True`): `drafter.draft` + `verify` + `rollback` + `accept`,
  `ROUNDS` times, i.e. a head graph replayed between captured `verify` calls. That is the
  integration the bench will run and the one no CPU test can see: capture order, the transport
  buffers (`_prewarm_spec_gather`), and a second graph pool next to 60 GB of weights. It gates
  on an empty `graph_error`, `desync == 0`, and both ranks having drafted the same ids
  (`DRAFT-RANKS`).
* `TIME` -- median of `ITERS` steps per path (the chain's `argmax` kept on the device, as in
  the drafter) and a `k=4` draft, against a `decode` step measured on the same state and the
  same path as S34-1's `graph-128` round. One gate: the captured step must not be slower than
  the plain-torch one, which is the whole point of capturing it. The rest of the numbers go
  into the S34 report next to S34-1's 5,82 ms.

The three paths are selected by `head.fast` / `head.use_graph` alone -- no second
implementation and no test-only branch in the model.

Every decision is host-side or comes from a broadcast tensor, so the two ranks cannot disagree
about it (3.4). The gate lines are rank 0's (they are the report's table, and twice the same
numbers is noise), but the per-rank summary, every violation with the numbers of the rank that
saw it, and the final line are printed by **every** rank: job S31-12 is why (a `say`-only rank
0 said `ALL OK` while rank 1 raised with no number of its own in the log).

MTP_STEP_LEVEL=short trims this to one depth, a chain of 3, 3 cycles and no timings: that is
what the whole `pytest tests/gpu` suite runs. (The S31/S32 workers default to `full` and let
the job export `short`; here the cheap level is the default instead, so a suite run nobody
meant as a battery cannot spend a window on timings.) A job that wants the battery exports
`MTP_STEP_LEVEL=full`.

Run only inside a GPU job (2.4).
"""
import faulthandler
import os
import signal
import statistics
import sys
import time
import zlib

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _gemma_verify_worker as W                           # noqa: E402
from pynference.gguf import GGUFFile                       # noqa: E402
from pynference.kernels import kv_key_pos                  # noqa: E402
from pynference.models import load_model                   # noqa: E402
from pynference.models.gemma4_mtp import load_head         # noqa: E402
from pynference.parallel import TP                         # noqa: E402
from pynference.spec import MTPDrafter                     # noqa: E402
from pynference.tokenizer import load_tokenizer            # noqa: E402

MODEL = os.environ.get("GEMMA_GGUF", "/nvme/gguf/gemma-4/gemma-4-31B-it-Q8_0.gguf")
HEAD = os.environ.get("GEMMA_MTP_GGUF",
                      "/nvme/gguf/gemma-4/mtp-gemma-4-31B-it-Q8_0.gguf")
LEVEL = os.environ.get("MTP_STEP_LEVEL", "short")
FULL = LEVEL == "full"
DEPTHS = [128, 512] if FULL else [128]     # 128 = the depth of the bench's prompts (S34-1)
K = 6 if FULL else 3                       # steps of a chain (the drafter asks up to 7)
ROUNDS = 8 if FULL else 3                  # draft+verify cycles of the DRAFT group
DRAFT_K = 4                                # proposals per cycle
ITERS, WARM = (20, 4) if FULL else (5, 2)  # timing rounds
HLIM = 2e-2                # relative limit on the hidden state a step hands to the next
PATHS = ("torch", "fused", "graph")
MODES = {"torch": (False, False), "fused": (True, False), "graph": (True, True)}
LOAD_WATCHDOG = 900        # 60 GB of weights, then the head, then the first steps
PHASE_WATCHDOG = 600 if FULL else 300


def set_path(head, path):
    """One of the three `step` paths, on the object every rank built the same way (3.4)."""
    head.fast, head.use_graph = MODES[path]


def chain(head, token, h, pos, k):
    """`k` steps each fed by its own `argmax` **and its own `h_next`**, the way
    `MTPDrafter.draft` chains them (`spec.py`: `logit, h = head.step(tok, h, pos)`): the token
    stays on the device, and the hidden -- the graph's static row -- is cloned before the next
    step can overwrite it (C11's rule for these buffers).

    Both halves of the chain have to move together, and job S34-2 is the lesson: a `chain`
    that advanced only the token fed every step the *same* `h`, so the driven `STEP` group
    compared a step fed `h_{i-1}` against a reference fed `h_0` and called the difference a
    violation of the fused kernel (twelve FAILs, on inputs that were never the same).

    Returns one tuple per step: `(logit, argmax, h)` on the host, plus the device `h` the next
    step was fed."""
    out, tok = [], token
    for _ in range(k):
        logit, hn = head.step(tok, h, pos)
        hn = hn.clone()
        out.append((logit.float().cpu(), int(logit.argmax()), hn.float().cpu(), hn))
        tok, h = logit.argmax(), hn
    return out


def row_gate(tag, ref_row, got_row, ref_h, got_h, say, bad):
    """C12 on one row of the chain, plus the relative distance of the hidden state the next
    step is fed. The numbers are printed either way: they are what the report reads."""
    ok, d, gap, same = W.c12(ref_row, got_row)
    rel = ((got_h - ref_h).abs().max() / max(ref_h.abs().max().item(), 1e-9)).item()
    hop = rel <= HLIM
    say(f"STEP {tag:20s} d={d:8.5f} gap={gap:7.4f} same={int(same)}"
        f"  h_rel={rel:9.6f} {'OK' if ok and hop else 'FAIL'}", flush=True)
    if not (ok and hop):
        bad.append(f"{tag}: logit d={d:.5f} gap={gap:.4f} same={same} h_rel={rel:.6f}")


def table_check(head, n_past, say, bad, tag):
    """The tables a replay rebuilds on the device, read back and compared with the host
    reference. `kv_key_pos` is what the target's kernels are fed; the drafter's table is that
    minus the ring slot of the newest row, which the step hands to `attn_verify` instead."""
    window = head.cfg.window
    got = head._fkey.cpu().to(torch.int64)
    want = kv_key_pos(n_past, window, window, torch.device("cpu")).to(torch.int64)
    want[(n_past - 1) % window] = -1
    n, n_ring = int(head._f32[0]), int(head._f32[1])
    ok = torch.equal(got, want) and n == n_past and n_ring == min(n_past, window)
    say(f"TABLE {tag:14s} n_past={n_past} n={n} n_ring={n_ring}"
        f" {'matches kv_key_pos' if torch.equal(got, want) else 'DIFFERS'}"
        f" key_pos={got.tolist()} {'OK' if ok else 'FAIL'}", flush=True)
    if not ok:
        bad.append(f"{tag}: table n={n} n_ring={n_ring} key_pos={got.tolist()} "
                   f"want={want.tolist()}")


def timed(fn, dev, n=ITERS, warm=WARM):
    """Median seconds per call, a device sync closing every call: the methodology of
    `bench/spec_bench.py::_timeit`, which is what produced S34-1's 33,54/5,82 ms, and not
    `_gemma_verify_worker.timed`'s batch mean -- these numbers only mean something next to
    those."""
    for _ in range(warm):
        fn()
    torch.xpu.synchronize(dev)
    ts = []
    for _ in range(n):
        torch.xpu.synchronize(dev)
        t0 = time.perf_counter()
        fn()
        torch.xpu.synchronize(dev)
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def cycles(model, drafter, ctx, pending, say, bad, tp):
    """`ROUNDS` speculative cycles in the shape of `engine._generate_spec`: draft, `verify`
    `[pending] + draft`, keep the leading agreements, roll back, accept. Greedy, so `kept` is
    the same number on both ranks and every rollback that follows is identical."""
    ids, drafts = list(ctx), []
    W.arm(PHASE_WATCHDOG)
    acc = tot = 0
    for i in range(ROUNDS):
        k = min(DRAFT_K, model.spec_max - 1)
        draft = drafter.draft(ids + [pending], k)
        if len(draft) != k:                 # `verify` needs >= 2 rows: a short draft stops here
            bad.append(f"DRAFT cycle {i}: the head proposed {len(draft)} of {k}")
            break
        drafts.append(zlib.crc32(",".join(str(t) for t in draft).encode()))
        base = model.n_past
        rows = model.verify([pending] + draft)
        kept = 0
        for j, proposed in enumerate(draft):      # row j is the model's answer after draft[:j]
            nxt = int(rows[j].argmax())
            if nxt != proposed:
                break
            kept += 1
        model.rollback(base + 1 + kept)
        ids += [pending] + draft[:kept]
        drafter.accept(ids)
        pending = int(rows[kept].argmax())
        acc, tot = acc + kept, tot + len(draft)
        say(f"DRAFT cycle {i} n_past={base} k={k} draft={draft} kept={kept}", flush=True)
    mine = sum(drafts) % (1 << 31)
    other = torch.tensor([mine], dtype=torch.int32, device=tp.device)
    tp.broadcast(other, src=0)              # both ranks call this, with the **same** root: a
    same = mine == int(other)               # collective whose two ranks name different roots
    say(f"DRAFT-RANKS rank{tp.rank} crc={mine} other={int(other)} equal={same}",
        flush=True)                          # never completes -- job S34-2's short suite hung
    #                                        # here until the watchdog fired, and the launcher
    #                                        # read that as the transport signature. The int32
    #                                        # dtype is the drafter's own buffer, so no `_buf`
    #                                        # growth next to a captured graph.
    print(f"[mtp-step] rank {tp.rank}: cycles={ROUNDS} accepted={acc}/{tot} "
          f"desync={drafter.desync} ranks_equal={same}", flush=True)
    if FULL and acc < 1:
        bad.append(f"DRAFT: the head proposed {tot} tokens and none was ever accepted")
    if drafter.desync:
        bad.append(f"DRAFT: drafter desync={drafter.desync}")
    if not same:
        bad.append(f"DRAFT: rank {tp.rank} drafted a different block than rank {1 - tp.rank}")


@torch.inference_mode()
def main():
    faulthandler.register(signal.SIGTERM, all_threads=True, chain=True)
    W.arm(LOAD_WATCHDOG)
    tp = TP()
    say = (lambda *a, **k: None) if not tp.is_main else print
    say(f"[mtp-step] ranks up, loading {MODEL} {time.strftime('%T')}", flush=True)
    g = GGUFFile(MODEL)
    tok = load_tokenizer(g)
    model = load_model(g, tp, max_ctx=8192)          # no device call before this line (S31)
    model.fast_decode, model.use_graph = True, False  # the fused decode, no target graph yet
    head = load_head(HEAD, model, tp)
    say(f"[mtp-step] level={LEVEL} depths={DEPTHS} k={K} window={head.cfg.window} "
        f"spec_max={model.spec_max} drafter_layers={head.cfg.n_layer} "
        f"load={model.load_seconds:.0f}s {time.strftime('%T')}", flush=True)

    torch.xpu.synchronize(tp.device)
    torch.xpu.empty_cache()
    W.arm(PHASE_WATCHDOG)
    model.reset()
    model.forward(W.prompt_ids(tok, 5))               # the smallest steps first (S31-3)
    torch.xpu.synchronize(tp.device)
    say(f"[mtp-step] warm-up ok {time.strftime('%T')}", flush=True)

    bad: list[str] = []
    graph_id = None
    ids_long: list[int] = []
    for depth in DEPTHS:
        ids = W.prompt_ids(tok, depth)
        ids_long = ids
        model.reset()
        logits = model.forward(ids)
        pending = int(logits.argmax())
        pos = n_past = int(model.n_past)      # a drafter step sits at n_past (3.7)
        # `last_hidden` as it stands: `MTPDrafter` hands the head the target's own dtype, and
        # casting it here would test a step the engine never runs.
        h0 = model.last_hidden.clone()
        say(f"[mtp-step] depth {depth}: n_past={n_past} pending={pending} "
            f"{time.strftime('%T')}", flush=True)

        # ---- STEP: the torch reference walks the chain, the other two get its inputs ----
        W.arm(PHASE_WATCHDOG)
        set_path(head, "torch")
        ref = chain(head, pending, h0, pos, K)
        ins = [(pending, h0)] + [(ref[i][1], ref[i][3]) for i in range(K - 1)]
        say(f"STEP {'reference (torch)':20s} proposals={[r[1] for r in ref]}", flush=True)
        for path in ("fused", "graph"):
            set_path(head, path)
            for i, (tok_i, h_i) in enumerate(ins):
                logit, hn = head.step(tok_i, h_i, pos)
                row_gate(f"{path} step{i} d{depth}", ref[i][0], logit.float().cpu(),
                         ref[i][2], hn.float().cpu(), say, bad)
            if path == "graph":
                if head.graph_error:
                    bad.append(f"graph capture failed: {head.graph_error}")
                    say(f"STEP graph capture       FAILED {head.graph_error}", flush=True)
                elif head._fgraph is None:
                    bad.append("a step asked for a graph and none was captured")
                elif graph_id is None:
                    graph_id = id(head._fgraph)
                else:
                    say(f"REPLAY d{depth} same_graph_as_first_capture="
                        f"{id(head._fgraph) == graph_id}", flush=True)
                    if id(head._fgraph) != graph_id:
                        bad.append(f"a second depth captured a second graph (d{depth})")
            table_check(head, n_past, say, bad, f"{path} d{depth}")

        # ---- CHAIN: each path on its own proposals, which is what the engine gets ----
        want = [r[1] for r in ref]
        for path in PATHS:
            set_path(head, path)
            got = [r[1] for r in chain(head, pending, h0, pos, K)]
            first = next((i for i in range(K) if got[i] != want[i]), None)
            gap = 0.0
            if first is not None:               # C12's `gap` of the reference at that step
                v = ref[first][0].topk(2).values
                gap = float(v[0] - v[1])
            ok = first is None or gap < W.GAPLIM
            say(f"CHAIN {path:14s} d{depth} proposals={got} same_as_torch={got == want}"
                + ("" if first is None else f" first_diff={first} gap={gap:.4f}")
                + f" {'OK' if ok else 'FAIL'}", flush=True)
            if not ok:
                bad.append(f"CHAIN {path} d{depth}: {got} vs {want} (first {first}, "
                           f"gap {gap:.4f})")

    # ---- TIME: the three paths, against the decode step S34-1 measured (target on graphs) --
    model.fast_decode, model.use_graph = True, True
    model.reset()
    model.forward(ids_long)
    pos = int(model.n_past)
    h0 = model.last_hidden.clone()
    if FULL:
        W.arm(PHASE_WATCHDOG)
        dec = timed(lambda: model.decode(ids_long[1]), tp.device)
        say(f"TIME decode            {dec * 1e3:7.3f} ms  (the unit, graph decode, S34-1"
            f" graph-128: 33,54)", flush=True)
        # `timed` just ran `decode` `WARM + ITERS` times, and a decode *appends*: the context
        # is now `WARM + ITERS` tokens longer than the `pos` above, and `step` refuses to
        # propose at a position the target has already passed (job S34-2 died here, at the
        # first path it timed). Rebuild the state the timings are meant to run on.
        model.reset()
        model.forward(ids_long)
        pos = int(model.n_past)
        h0 = model.last_hidden.clone()
        st_ms = {}
        for path in PATHS:
            set_path(head, path)
            st = [pending, h0]

            def one():
                logit, h = head.step(st[0], st[1], pos)
                st[1] = h
                st[0] = logit.argmax()          # the chain of `draft`: no host in the middle

            ms = timed(one, tp.device)

            def draft():
                tok_, h_ = st[0], st[1]
                for _ in range(DRAFT_K):
                    logit, h_ = head.step(tok_, h_, pos)
                    tok_ = logit.argmax()

            say(f"TIME {path:6s} step {ms * 1e3:7.3f} ms ({ms / dec:6.4f} of a decode,"
                f" S34-1 head step 5,82)  draft k={DRAFT_K}"
                f" {timed(draft, tp.device) * 1e3:8.3f} ms", flush=True)
            st_ms[path] = ms
        if st_ms.get("graph", 0.0) > st_ms.get("torch", 0.0):
            bad.append(f"TIME: the captured step ({st_ms['graph'] * 1e3:.3f} ms) is not faster"
                       f" than the plain-torch one ({st_ms['torch'] * 1e3:.3f} ms)")

    # ---- DRAFT: the head graph inside a cycle, the target on its own graphs ----
    W.arm(PHASE_WATCHDOG)
    set_path(head, "graph")
    model.reset()
    logits = model.forward(ids_long)
    drafter = MTPDrafter(head, model, tp)
    drafter.begin(list(ids_long))
    cycles(model, drafter, list(ids_long), int(logits.argmax()), say, bad, tp)
    say(f"[mtp-step] graph_error={head.graph_error!r} head_steps={drafter.steps} "
        f"{time.strftime('%T')}", flush=True)

    faulthandler.cancel_dump_traceback_later()
    if bad:
        for m in bad:
            print(f"[mtp-step] rank {tp.rank} VIOLATION {m}", flush=True)
        raise SystemExit(f"rank {tp.rank}: {len(bad)} MTP step gate(s) failed")
    say("ALL OK", flush=True)
    if not tp.is_main:
        print(f"[mtp-step] rank {tp.rank}: ALL OK", flush=True)
    tp.close()


if __name__ == "__main__":
    main()
