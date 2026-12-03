"""The block's own KV, kept the context's length: plan S36 step 2 on the CPU.

`Qwen35MTP` (S36 step 1) refuses a cache that does not stop where the context does, so
somebody has to keep it there, and the only thing that knows about the tokens the model
takes is C11's `hidden_hook`. This file tests that somebody: `MTPDrafter` with an
`own_kv` head (pynference/spec.py) -- one row per prompt piece and per generated token,
the rows a cycle's steps wrote dropped and rewritten from the target's own hidden states
in `accept`, positions one further per proposal (plan 3.8).

The head is the production one, over the synthetic weights of
`test_qwen35_mtp_step.py`, and the rows are checked against that file's `Ref`: a row
written at the wrong position, from the wrong predecessor or not written at all shows up
as a difference. The target is `SpecTarget` below, `test_qwen35_mtp_step.FakeTarget` plus
the C11 half the drafter reads (`forward` in pieces that reports every row, `verify` that
leaves its rows in `last_hidden` and never reports them, `rollback`, `reset`).

The failure mode this is built around is a request that must not die: a misaligned cache
costs acceptance, never text, so every hole is counted (`desync`) and clamped, and the
only hard rule is the one the head itself enforces -- the cache stops at the context when
a cycle starts.
"""
import pytest
import torch

import test_qwen35_mtp_step as step_ref  # noqa: E402  (sys.path comes from pytest's rootdir)

from pynference.models.qwen35 import Qwen35, Qwen35Config
from pynference.models.qwen35_mtp import Qwen35MTP
from pynference.spec import MTPDrafter, SpecController, make_spec

CFG = step_ref.CFG
PROMPT = [3, 17, 5, 22, 9, 12, 11]          # ids below n_vocab, prefilled in three pieces
TOL = (1e-3, 0.0)                           # the tolerances step 1 fixed on the measured rows


# ---- the target: the fake one of step 1 with the C11 half the drafter reads ----
class BroadTP(step_ref.FakeTP):
    """`FakeTP` plus the one collective `MTPDrafter` calls (3.4: proposals cross ranks
    through `broadcast` from rank 0), so head and drafter share one `tp`."""

    def broadcast(self, t, src=0):
        return t


class BufTP(BroadTP):
    """`BroadTP` with the real `TP`'s persistent buffers (`parallel.TP._buf`: one
    `torch.empty` per `(purpose, dtype)`, kept alive so oneCCL's registrations and the
    graph addresses never move, and every collective copies through a **slice** of it,
    `b[:numel]` -- the buffers are allocated in megabyte units and grow only, so the
    copy always addresses a prefix).

    That copy is what job S36-1 tripped on: a buffer first touched inside
    `torch.inference_mode()` -- which is where a target's forward, `verify` and `step`
    all are -- is an *inference* tensor, and `b.copy_(...)` on one outside inference
    mode raises. `world=1` cannot show it with the real class (its `all_reduce` returns
    the input), so this mirrors the copy at line 86 of `parallel.py`."""

    def __init__(self, world=1, rank=0):
        super().__init__(world, rank)
        self.buffers: dict = {}

    def _buf(self, key, numel, dtype):
        b = self.buffers.get((key, dtype))
        if b is None or b.numel() < numel:
            b = self.buffers[(key, dtype)] = torch.empty(max(numel, 1 << 20), dtype=dtype)
        return b[:numel]                      # parallel.py:80: the collective sees a prefix

    def all_reduce(self, t):
        b = self._buf("ar", t.numel(), t.dtype)
        b.copy_(t.reshape(-1))
        t.reshape(-1).copy_(b)
        return t


class SpecTarget(step_ref.FakeTarget):
    """The target the drafter is paired with: `FakeTarget` for the head, C11 for the
    drafter.

    Its hidden states are a deterministic function of `(token, position)` -- a plain
    `randn` seeded on the pair -- instead of a transformer's, because what is under test
    here is which row reaches which row: the head's and the reference's arithmetic is
    production and `test_qwen35_mtp_step.py` covers it. `hiddens` is the model's row per
    token of its context, so a test can ask what the cache *should* hold without running
    a model. Like the real model, `verify` reports nothing and leaves `T` rows in
    `last_hidden`, and `rollback` moves the context without touching them."""

    spec_max = 8                            # C11: verify accepts 2..spec_max tokens

    def __init__(self, g, cfg, world=1, rank=0):
        super().__init__(g, cfg, world, rank)
        self.tp = BroadTP(world, rank)
        self.n_past = 0
        self.ctx: list[int] = []
        self.hiddens: list[torch.Tensor] = []      # the model's row of each token of ctx
        self.hidden_hook = None                    # C11: f(tokens, hidden [T, D], pos0)
        self.last_hidden = None                    # C11: [1, D], or [T, D] after a verify
        self.forward_sizes: list[int] = []
        self.verify_sizes: list[int] = []
        self.rollbacks: list[int] = []
        self._before_verify: int | None = None

    def embed_tokens(self, ids):
        """The head's embedding path, through the collective: the real
        `Qwen35.embed_tokens` (qwen35.py:410-414) sums the vocab-split rows of the ranks
        with `tp.all_reduce`, and that collective -- not the arithmetic -- is what
        S36-1's `accept` died on, so a fake that hands the rows straight back would let
        `fill` lose its decorator unnoticed. Identity here (`FakeTP`) and in `BufTP`,
        which only copies through its buffer, so no number changes."""
        return self.tp.all_reduce(step_ref.FakeTarget.embed_tokens(self, ids))

    @staticmethod
    def hidden_row(token: int, pos: int, n_embd: int) -> torch.Tensor:
        gen = torch.Generator().manual_seed(97 * pos + token)   # ids below 97 here
        return torch.randn(n_embd, generator=gen)

    def _rows(self, tokens, pos0) -> torch.Tensor:
        rows = [self.hidden_row(t, pos0 + j, self.cfg.n_embd) for j, t in enumerate(tokens)]
        return torch.stack(rows) if rows else torch.zeros(1, self.cfg.n_embd)

    def _take(self, tokens, pos0) -> torch.Tensor:
        self.ctx.extend(tokens)
        self.hiddens.extend([r.clone() for r in self._rows(tokens, pos0)])
        self.n_past = len(self.ctx)
        return self._rows(tokens, pos0)             # same values, a fresh buffer

    def forward(self, tokens, chunk: int = 512, all_logits: bool = False) -> torch.Tensor:
        """One `hidden_hook` call per piece (`prefill` feeds the prompt in pieces of
        `chunk`), `last_hidden` = the newest row, one row per token of the piece."""
        tokens = list(tokens)
        self._before_verify = None
        self.forward_sizes.append(len(tokens))
        for s in range(0, len(tokens), chunk):
            part = tokens[s:s + chunk]
            pos0 = len(self.ctx)
            rows = self._take(part, pos0)
            if self.hidden_hook is not None:
                self.hidden_hook(part, rows, pos0)
            self.last_hidden = rows[-1:]
        return self.logits_for(self.ctx)

    def decode(self, token: int) -> torch.Tensor:
        return self.forward([token])

    def verify(self, tokens: list[int]) -> torch.Tensor:
        tokens = list(tokens)
        if not 2 <= len(tokens) <= self.spec_max:
            raise ValueError(f"verify needs 2..{self.spec_max} tokens, got {len(tokens)}")
        self._before_verify = None
        self.verify_sizes.append(len(tokens))
        pos0 = len(self.ctx)
        rows = self._take(tokens, pos0)
        self.last_hidden = rows                     # every row of the verify, no hook call
        self._before_verify = pos0
        return torch.stack([self.logits_for(self.ctx[:pos0 + i + 1]) for i in range(len(tokens))])

    def rollback(self, n: int) -> None:
        if self._before_verify is None:
            raise ValueError("rollback is only allowed right after verify")
        if not self._before_verify + 1 <= n <= self.n_past:
            raise ValueError(f"rollback to {n} outside [{self._before_verify + 1}, {self.n_past}]")
        self.rollbacks.append(n)
        self._before_verify = None
        self.ctx, self.hiddens = self.ctx[:n], self.hiddens[:n]
        self.n_past = n

    def reset(self) -> None:
        """The cache is gone, `last_hidden` is not: like the real model's, that buffer
        stays where the last call left it until the next one overwrites it."""
        self.ctx, self.hiddens = [], []
        self.n_past = 0
        self._before_verify = None

    def kv_bytes(self) -> int:
        return 0

    def memory_report(self) -> dict:
        return {}

    @staticmethod
    def logits_for(ctx) -> torch.Tensor:
        """Greedy tokens in 1..12, never the (fake) eog 0: the text a plain session and a
        speculative one have to agree on (C12), and never a token the head would propose."""
        logits = torch.zeros(CFG["n_vocab"], dtype=torch.float32)
        logits[(sum(ctx) % 12) + 1] = 2.0
        return logits


class Recorder:
    """`head.step` with every call logged: the production head keeps no log, and the
    token, the hidden state and the position of each step are exactly what the protocol
    is about.

    Transparent in both directions apart from `step` -- reads *and* writes of head state
    (`n_kv`, `kv`) reach the head, or a drafter working through the wrapper would align
    the wrapper instead of the cache -- and it goes on the drafter *after* it was built,
    so the hook is installed on the model and not on the wrapper."""

    own_kv = True

    def __init__(self, head):
        self.head = head
        self.calls: list[tuple] = []   # (token, h, pos, logit, h_next, len(ctx)) per step

    def __getattr__(self, name):
        if name == "head":
            raise AttributeError(name)
        return getattr(self.head, name)

    def __setattr__(self, name, value):
        if name in ("head", "calls"):
            object.__setattr__(self, name, value)
        else:
            setattr(self.head, name, value)     # `n_kv = start` has to move the cache's length

    def step(self, token, h, pos):
        logit, h_next = self.head.step(token, h, pos)
        self.calls.append((token, h.clone(), pos, logit, h_next, len(self.head.target.ctx)))
        return logit, h_next


def build_head(seed=5, tp=None):
    """A production head over a `SpecTarget`, with `Ref` for the same weights.

    `tp` replaces the fake collective on both sides: the embedding `fill` runs is the
    *target's*, so a test that wants a `tp` with the real buffers has to hand the same
    object to the target before the head is built (the head keeps the one it is given)."""
    g = step_ref.FakeGGUF(step_ref.weights(seed))
    cfg = Qwen35Config(**CFG)
    target = SpecTarget(g, cfg)
    if tp is not None:
        target.tp = tp
    head = Qwen35MTP(target, target.tp)
    ref = step_ref.Ref(g.w, cfg, step_ref.Embed(g.w["token_embd.weight"].t()),
                       step_ref.Embed(g.w["output.weight"].t()))
    return head, target, ref, cfg


def setup(seed=5, prompt=None, chunk=3, record=False, tp=None):
    """The drafter installed, then the prompt through `forward` in `chunk`s: `begin` has
    not been called yet, so every prompt row is the hook's doing."""
    head, target, ref, cfg = build_head(seed, tp=tp)
    d = MTPDrafter(head)
    if record:
        d.head = head = Recorder(head)
    prompt = list(PROMPT) if prompt is None else list(prompt)
    target.forward(prompt, chunk=chunk)
    return head, target, ref, cfg, d, prompt


def cached(head, p):
    """(k, v) [n_kv_l, head_dim] the block's cache holds at position `p`, float32."""
    return head.kv[0][:, p].float(), head.kv[1][:, p].float()


def assert_row(ref, head, p, token, h_prev):
    """The cache's row `p` is `graph_mtp`'s row rule over `(token, h_prev, p)`."""
    k, v = ref.row(token, h_prev, p)
    for got, want in zip(cached(head, p), (k, v)):
        assert torch.allclose(got, want.half().float(), *TOL), f"row {p} is not the graph's"


# ---- the prompt ----
def test_the_prompt_rows_are_written_by_the_prefill():
    """Row `p` = `(embedding(token_p), hidden of token_{p-1})`, zeros at `p = 0`, and the
    rows are in the cache before `begin`: `prefill` gave them piece by piece, the hook
    passed each to `fill` with the row in front of it (`_before`), and nothing about the
    prompt has to be buffered anywhere for that."""
    head, target, ref, cfg, d, prompt = setup()
    d.begin(list(target.ctx))
    assert head.n_kv == len(prompt) and target.n_past == len(prompt)
    assert d.conf == len(prompt) and d.desync == 0 and d.steps == 0
    for p, t in enumerate(prompt):
        assert_row(ref, head, p, t, torch.zeros(cfg.n_embd) if p == 0 else target.hiddens[p - 1])
    assert not bool(head.kv[0][:, head.n_kv:].any()), "no row past the context"
    assert torch.equal(d.h[0], target.hiddens[-1]), "the chain starts from the last prompt token"


def test_every_generated_token_adds_one_row():
    """A plain step (the `not draft` path of the loop): one token through `forward`, one
    row, conditioned on the hidden state of the token before it -- which the hook saw and
    nobody else did."""
    head, target, ref, cfg, d, prompt = setup()
    d.begin(list(target.ctx))
    for _ in range(3):
        target.forward([13])
        d.accept(list(target.ctx))
        p = len(target.ctx) - 1
        assert head.n_kv == target.n_past == p + 1 and d.desync == 0
        assert_row(ref, head, p, 13, target.hiddens[p - 1])


# ---- the cycle: positions, then the rewrite ----
def test_a_cycle_writes_one_row_per_proposal_one_position_further():
    """The head's own cache (plan 3.8) puts each proposal one position past the last, and
    each row is conditioned on the previous proposal's `h_next`: the chain the drafter
    runs is what the cache holds, position by position."""
    head, target, ref, cfg, d, prompt = setup(record=True)
    d.begin(list(target.ctx))
    base = target.n_past
    pending = 7
    draft = d.draft(list(target.ctx) + [pending], 3)
    assert [c[2] for c in head.calls] == [base, base + 1, base + 2]
    assert head.n_kv == base + 3 and d.desync == 0 and d.steps == 3
    for i, c in enumerate(head.calls):
        token, h, pos, logit, h_next = c[:5]
        if i == 0:
            assert token == pending and not torch.is_tensor(token), \
                "only the pending token comes from the host"
            assert torch.equal(h, d.h), "the cycle starts from the last confirmed token's row"
        else:
            assert torch.is_tensor(token), "a step gets the previous one's argmax as it stands"
            assert torch.equal(h, head.calls[i - 1][4]), "a step is fed the previous step's h_next"
        assert int(logit.argmax()) == draft[i]
        assert_row(ref, head, pos, int(token), h)


@pytest.mark.parametrize("kept", [0, 1, 2, 3])
def test_accept_rewrites_the_cycle_from_the_targets_rows(kept):
    """`verify` decided which proposals the model keeps; the rows of the block's cache go
    back with the *model's* hidden states in front of them (`last_hidden`, which `verify`
    left and `rollback` did not touch), and the rows of the proposals it dropped go away
    with the context. Row `base` is conditioned on a confirmed token, so it comes out the
    one the first step wrote: rewritten identical, kept for one rule over the whole block.
    """
    head, target, ref, cfg, d, prompt = setup()
    d.begin(list(target.ctx))
    base, pending = target.n_past, 7
    draft = d.draft(list(target.ctx) + [pending], 3)
    assert head.n_kv == base + 3
    first = cached(head, base)
    target.verify([pending] + draft)
    tokens = list(target.ctx[:base + 1 + kept])
    target.rollback(len(tokens))
    d.accept(tokens)

    assert head.n_kv == len(tokens) == target.n_past == base + 1 + kept
    assert d.desync == 0 and torch.equal(d.h, target.last_hidden[kept:kept + 1])
    for p in range(base, len(tokens)):        # the model's rows, not the chain's
        assert_row(ref, head, p, tokens[p], target.hiddens[p - 1])
    if kept >= 2:                             # more than one row: `fill` takes the prefill path
        assert torch.allclose(cached(head, base)[0], first[0], *TOL)
    else:                                     # one row: the same arithmetic the step used
        assert torch.equal(cached(head, base)[0], first[0])
    for p in range(base + 1, len(tokens)):
        wrong, _ = ref.row(tokens[p], torch.zeros(cfg.n_embd), p)
        assert not torch.allclose(cached(head, p)[0], wrong.half().float(), *TOL), \
            "the row must be conditioned on the token before it, not on nothing"


def test_the_dropped_rows_are_gone_from_the_read_too():
    """A rejected proposal leaves a row above the context: `n_kv` is what every read is
    masked by, so truncating it is what deletes the row."""
    head, target, ref, cfg, d, prompt = setup()
    d.begin(list(target.ctx))
    base = target.n_past
    draft = d.draft(list(target.ctx) + [7], 3)
    target.verify([7] + draft)
    target.rollback(base + 1)                 # nothing accepted
    d.accept(list(target.ctx))
    assert head.n_kv == base + 1 < base + 3
    assert target.n_past == len(target.ctx) == base + 1


def test_the_rewrite_of_a_cycle_survives_a_buffer_born_in_inference_mode():
    """Job S36-1's two `mtp-adaptive-*` arms died on the first `accept` with

        RuntimeError: Inplace update to inference tensor outside InferenceMode ...

    in `parallel.py:86`, the `b.copy_(t.view(-1))` of `all_reduce`. The reason is a split
    nobody had to notice before: the target's `forward`/`decode`/`verify` and the head's
    `step` are all `@torch.inference_mode()`, so the persistent buffer of the embedding's
    `all_reduce` is created there and stays an inference tensor for the whole run -- and
    `Session._generate_spec` calls `drafter.accept` *outside* any inference mode, which is
    exactly where `_realign_own` rewrites the cycle's rows. `fill` runs in inference mode
    like `step` now, which is what keeps the two collective calls on one side of it.

    The block below is that split, with a `BufTP` for the collective: the cycle under
    inference mode, the `accept` outside it. Before the decorator this raised; and the
    assertion on the buffer is what pins the precondition -- a buffer born outside
    inference mode would make the test pass for the wrong reason."""
    head, target, ref, cfg, d, prompt = setup(tp=BufTP())
    target.tp.buffers.clear()               # the prefill above is scaffolding: in the real
                                            # Session every path of the target is decorated,
                                            # so the first buffer of a run is created there
    with torch.inference_mode():            # the decorated paths of the real model
        target.forward(prompt, chunk=3)     # the hook fills the cache: the buffer is born here
        d.begin(list(target.ctx))
        base, pending = target.n_past, 7
        draft = d.draft(list(target.ctx) + [pending], 3)
        target.verify([pending] + draft)
        tokens = list(target.ctx[:base + 1])    # nothing kept: the cycle's rows all go
        target.rollback(len(tokens))
    buf = target.tp.buffers[("ar", torch.float32)]
    assert torch.is_inference(buf), "the buffer has to be the inference one the target made"
    # Grad is on by default, and `inference_mode` switches it off: seeing it back on is what
    # says the block is behind us and `accept` runs where the real `Session` runs it.
    assert torch.is_grad_enabled(), "outside the block we are back in grad mode"

    d.accept(tokens)                        # the call that is not in inference mode
    assert head.n_kv == len(tokens) == target.n_past and d.desync == 0
    for p, t in enumerate(tokens):
        assert_row(ref, head, p, t, torch.zeros(cfg.n_embd) if p == 0 else target.hiddens[p - 1])


# ---- a cache that does not line up: counted, clamped, never fatal ----
def test_draft_refuses_a_cache_that_does_not_stop_at_the_context():
    """The head would raise on a `step` past its cache, and an exception on this path
    would cost the whole request: an empty draft costs the cycle's speed-ups and nothing
    else, and the next hook re-aligns the cache."""
    head, target, ref, cfg, d, prompt = setup()
    d.begin(list(target.ctx))
    head.n_kv += 1
    assert d.draft(list(target.ctx) + [7], 3) == []
    assert d.desync == 1 and d.steps == 0 and head.n_kv == target.n_past + 1
    head.n_kv -= 1
    assert len(d.draft(list(target.ctx) + [7], 2)) == 2, "drafting goes on from the next cycle"


def test_a_context_the_drafter_never_followed_costs_rows_not_a_request():
    """The rows of a context that went through the model before the drafter was built: no
    predecessor for the first of the new ones (zeros, the rule of `p = 0`) and a cache
    that does not stop where the context does. Both counted, the rows still exact from the
    second one on, and the drafter still drafts."""
    head, target, ref, cfg = build_head(seed=5)
    target.forward(list(PROMPT))              # no drafter yet: these rows are never written
    d = MTPDrafter(head)
    target.forward([7, 8], chunk=2)
    assert d.desync == 2, "one for the missing predecessor, one for the rows that were not written"
    assert head.n_kv == target.n_past == len(PROMPT) + 2
    assert_row(ref, head, len(PROMPT), 7, torch.zeros(cfg.n_embd))
    assert_row(ref, head, len(PROMPT) + 1, 8, target.hiddens[-2])
    d.begin(list(target.ctx))
    assert d.desync == 2 and len(d.draft(list(target.ctx) + [9], 1)) == 1


def test_a_cache_missing_rows_is_cut_to_the_context_and_fills_on():
    """The other direction: a cache *shorter* than the context (`head.n_kv` cut, a row
    lost). The rows it never had stay stale, and everything from the piece on is exact."""
    head, target, ref, cfg, d, prompt = setup()
    d.begin(list(target.ctx))
    head.n_kv = 3
    target.forward([9])
    assert head.n_kv == target.n_past == len(PROMPT) + 1
    assert d.desync == 1, "the gap, and only the gap: the predecessor was the hook's own row"
    assert_row(ref, head, len(PROMPT), 9, target.hiddens[-2])


def test_a_new_generation_starts_the_cache_over():
    """`pos0 == 0` is a context starting over: the rows of the old one are dropped without
    being read again, and the first row goes back to the zeros rule. `prefill` resets, and
    the stale `last_hidden` the reset leaves behind must not become the drafter's `h`."""
    head, target, ref, cfg, d, prompt = setup()
    d.begin(list(target.ctx))
    target.forward([13])
    d.accept(list(target.ctx))
    target.reset()
    new = [12, 4, 19, 6]
    target.forward(new, chunk=2)
    assert head.n_kv == len(new) and d.desync == 0
    d.begin(new)
    assert d.conf == len(new) and d.desync == 0
    assert torch.equal(d.h[0], target.hiddens[-1]), "the new prefill's row, not the old generation's"
    assert_row(ref, head, 0, new[0], torch.zeros(cfg.n_embd))
    assert_row(ref, head, 1, new[1], target.hiddens[0])
    assert len(d.draft(new + [7], 2)) == 2


# ---- the model side: the C11 call sites of the real Qwen35 ----
def test_forward_and_decode_report_the_rows_the_drafter_reads():
    """The two `hidden_hook` calls of `pynference/models/qwen35.py`, on the real methods.

    The instance is a `Qwen35` with just enough of an object to run them: an empty layer
    list (`n_layer` 0, so the loop is the identity) and a final norm of ones, so the rows
    are the embedding rows under a plain RMSNorm -- written out here rather than taken
    from the function under test. What is under test is the wiring: one call per piece,
    the rows of that piece and only those, `pos0` where they were written, one call and
    not two for a token that `forward` routes to `decode`, and `last_hidden` the [1, D]
    of the newest."""
    from dataclasses import replace

    cfg = replace(Qwen35Config(**CFG), n_layer=0)
    m = Qwen35.__new__(Qwen35)
    emb = torch.randn(CFG["n_vocab"], CFG["n_embd"]) * 0.5
    m.cfg, m.tp, m.layers = cfg, step_ref.FakeTP(), []
    m.max_ctx, m.fast_decode, m.use_graph, m.n_past = 16, True, False, 0
    m.embed_tokens = lambda ids: emb[ids]
    m.logits = step_ref.Dense(torch.randn(CFG["n_embd"], CFG["n_vocab"]))
    m.output_norm = torch.ones(CFG["n_embd"])
    seen: list[tuple] = []
    m.hidden_hook = lambda toks, hid, pos0: seen.append((list(toks), hid.clone(), pos0))

    def normed(x):
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + cfg.eps)

    m.forward([3, 17, 5], chunk=2)
    assert [c[0] for c in seen] == [[3, 17], [5]] and [c[2] for c in seen] == [0, 2]
    assert torch.allclose(seen[0][1], normed(emb[[3, 17]]), atol=1e-6)
    assert torch.allclose(seen[1][1], normed(emb[[5]]), atol=1e-6)
    assert m.last_hidden.shape == (1, CFG["n_embd"]) and m.n_past == 3
    assert torch.equal(m.last_hidden[0], seen[1][1][0]), "last_hidden is the newest row"

    m._init_decode()
    row = normed(emb[[9]])
    m._decode_body = lambda: (setattr(m, "last_hidden", row), torch.zeros(1, CFG["n_vocab"]))[1]
    m.forward([9])                            # fast_decode: forward hands the token to decode
    assert len(seen) == 3, "one hook call per token, not one per method that ran"
    assert seen[2][0] == [9] and seen[2][2] == 3, "the token and the position it was written at"
    assert torch.equal(seen[2][1], row) and m.n_past == 4
    m.decode(8)
    assert len(seen) == 4 and seen[3][0] == [8] and seen[3][2] == 4


# ---- the engine's speculative loop (C14) driving all of it ----
def test_the_speculative_loop_keeps_the_cache_the_contexts_length():
    """`Session.generate` with this drafter on this head: the same text as the plain loop
    (C12 -- the point of the whole section), and at every cycle the block's cache stops
    where the context does, which is the one thing its steps require.

    The head's proposals are not the model's next tokens here (the weights are synthetic),
    so nearly every one is rejected: that is the worst case for the rewrite, and the
    alignment still holds with no `desync` at all."""
    from fake_model import GREEDY, FakeTok
    from pynference.engine import Session
    from pynference.spec import SpecController

    head, target, ref, cfg = build_head(seed=11)
    d = MTPDrafter(head)
    d.head = head = Recorder(head)
    ids = [4, 9, 12, 7]
    plain = Session(SpecTarget(step_ref.FakeGGUF(step_ref.weights(11)), cfg), FakeTok())
    s = Session(target, FakeTok(), drafter=d, controller=SpecController(3, adaptive=False))
    want = plain.generate(ids, 14, GREEDY, {0})
    got = s.generate(ids, 14, GREEDY, {0})
    assert got == want and s.tokens == plain.tokens and got, "the text must be the plain one"
    assert target.verify_sizes and d.steps and d.desync == 0
    assert head.n_kv == target.n_past == len(s.tokens)

    cycles: dict[int, list[int]] = {}       # keyed on the context the cycle drafted on
    for c in head.calls:                    # which is the position of its first step
        cycles.setdefault(c[5], []).append(c[2])
    assert len(cycles) >= 3 and all(len(v) <= 3 for v in cycles.values())
    assert any(len(v) == 3 for v in cycles.values()), "a pinned controller drafts three deep"
    for ctx, pos in cycles.items():
        assert pos == list(range(ctx, ctx + len(pos))), \
            "a proposal is made where the context ends, one position further than the last"


# ---- the mount: what `--spec mtp` builds on this family (step 3) ----
def test_make_spec_mounts_the_block_of_the_model_itself():
    """The option's path to everything above: `make_spec` sees the `arch`, opens **no**
    file, builds the production `load_head` against the loaded target, wraps it in an
    `MTPDrafter` that knows it has a cache of its own, and hands the pair to a `mtp`
    controller priced for it. Everything else in this file assumed that mount; here it
    is what is tested, on the same synthetic target."""
    g = step_ref.FakeGGUF(step_ref.weights(5))
    target = SpecTarget(g, Qwen35Config(**CFG))
    notes: list[str] = []
    drafter, controller = make_spec("mtp", 3, target, notes.append)
    assert notes == [], "qwen35 has a head: nothing to warn about"
    assert isinstance(controller, SpecController)
    assert controller.k_max == 3 and controller.drafter == "mtp"
    assert isinstance(drafter, MTPDrafter) and drafter.own, "the drafter knows about the KV"
    assert isinstance(drafter.head, Qwen35MTP) and drafter.head.il == CFG["n_layer"]
    assert drafter.model is target and drafter.tp is target.tp
    assert target.hidden_hook == drafter._on_hidden, "the hook is the mount's only nerve"
    target.forward(list(PROMPT), chunk=3)
    drafter.begin(list(PROMPT))
    ids = drafter.draft(list(PROMPT) + [target.logits_for(list(PROMPT)).argmax().item()], 3)
    assert len(ids) == 3 and all(0 <= i < CFG["n_vocab"] for i in ids)
    # the pending token is not context yet: the target still sits at the prompt's end,
    # while the block has written one row per step, each one position further (3.8)
    assert target.n_past == len(PROMPT) and drafter.head.n_kv == target.n_past + 3


def test_make_spec_on_qwen_warns_that_the_draft_model_option_names_nothing():
    """The option exists and the user typed it: honest noise, then the in-file block."""
    g = step_ref.FakeGGUF(step_ref.weights(5))
    target = SpecTarget(g, Qwen35Config(**CFG))
    notes: list[str] = []
    drafter, _ = make_spec("mtp", 3, target, notes.append, "/some/other.gguf")
    assert isinstance(drafter.head, Qwen35MTP)
    assert len(notes) == 1 and "--spec-draft-model" in notes[0]
