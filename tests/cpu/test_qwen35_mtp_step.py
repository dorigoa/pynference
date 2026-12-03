"""`Qwen35MTP.fill`/`step` on the CPU, with synthetic weights, against a reimplementation
written straight from llama.cpp `src/models/qwen35.cpp::graph_mtp` (509-669).

The two sides share only the dense weights, the embedding and the output head. The reference
walks the graph's op list with **full heads** and its own RMSNorm, its own RoPE (angles in
float64, one position each) and its own attention, which is handed a list of `(position, key,
value)` and keeps the ones whose position is not past the query's -- visibility decided from
the positions, the other way round from the model's slice of a dense cache, so a row missing
from the cache or read at the wrong position shows up as a difference instead of cancelling
out.

The fake file serves dense float32 weights (GGUF order `[K, N]`, input dim first, so output
rows are columns and input columns are rows, exactly like `GGUFFile.rows`/`_q_rows`), and the
fake target serves the loaders the head delegates to (`_f32`, `_q_rows`, `_q_cols`,
`_q_rows_multi`): `QLinear` needs a GPU, so everything the head does on top of them -- the
split it asks for, the norms, the rope, the row rule of its own cache, the gate, the head --
is production code here. `test_split_asks_for_the_ranks_slice` is the half that checks the
slices themselves; the real `all_reduce`/`all_gather` of a two-rank run is what the S36 GPU
job runs.
"""
import math

import pytest
import torch
import torch.nn.functional as F

from pynference.models.qwen35 import Qwen35Config, rope_table
from pynference.models.qwen35_mtp import NEED, Qwen35MTP

# Small but structurally complete: 2 target layers (so the draft block is `blk.2`), 4 query
# heads and 2 KV heads (splittable over 2 ranks), a head dim of 8 with RoPE on the first 4
# dims (the partial NEOX of the real model: 64 of 256).
CFG = dict(n_layer=2, n_embd=16, n_head=4, n_head_kv=2, head_dim=8, n_rot=4, ffn=32,
           rope_base=1e6, eps=1e-6, n_vocab=23, n_ctx_train=64, is_attn=[False, True],
           conv_kernel=4, ssm_state=4, n_key_heads=2, n_value_heads=6)
IL = CFG["n_layer"]                     # the draft block, like blk.64 of the real model
P = f"blk.{IL}."
MAX_CTX = 64
FULL = {                      # the norms: attribute -> tensor, both ranks load all of them
    "enorm": P + "nextn.enorm.weight",
    "hnorm": P + "nextn.hnorm.weight",
    "head_norm": P + "nextn.shared_head_norm.weight",
    "attn_norm": P + "attn_norm.weight",
    "post_attn_norm": P + "post_attention_norm.weight",
    "q_norm": P + "attn_q_norm.weight",
    "k_norm": P + "attn_k_norm.weight",
}


# ---- the fake file, the fake target, the dense weights ----
class _Info:
    def __init__(self, name, t):
        self.name, self.shape = name, tuple(t.shape)
        self.type = "F32" if t.ndim == 1 else "Q8_0"


class FakeGGUF:
    def __init__(self, w: dict, mtp: int = 1, arch: str = "qwen35"):
        self.arch = arch
        self.w = w
        self.kv = {"block_count": CFG["n_layer"] + mtp, "nextn_predict_layers": mtp}
        self.tensors = {n: _Info(n, t) for n, t in w.items()}

    def get(self, key, default=None):
        return self.kv.get(key, default)


class Dense:
    """`QLinear` on CPU: `y = x @ W` for the `[K, N]` slice a split asked for."""

    def __init__(self, w):
        self.w = w.float()

    def __call__(self, x):
        return x @ self.w


class Embed:
    def __init__(self, w):
        self.w = w.float()              # [n_vocab, n_embd]

    def __call__(self, idx):
        return self.w[idx]


class FakeTP:
    def __init__(self, world=1, rank=0):
        self.world, self.rank, self.device = world, rank, torch.device("cpu")

    def split(self, n):
        assert n % self.world == 0
        s = n // self.world
        return self.rank * s, (self.rank + 1) * s

    def all_reduce(self, t):
        return t

    def all_gather(self, t):
        return t


class FakeTarget:
    """The target side the head touches: `g`, `cfg`, `tp`, `max_ctx`, `kv_dtype`, the head
    counts, `_scale`, the rope table, `embed_tokens`, `lm_head`, and the four loaders the
    head delegates to, reading the same dense file in the target's stead."""

    def __init__(self, g, cfg, world=1, rank=0):
        self.g, self.cfg, self.tp = g, cfg, FakeTP(world, rank)
        self.max_ctx, self.kv_dtype = MAX_CTX, torch.float16
        self.n_head_l = cfg.n_head // world
        self.n_kv_l = cfg.n_head_kv // world
        self._scale = 1.0 / math.sqrt(cfg.head_dim)
        self.cos, self.sin = rope_table(cfg.n_rot, cfg.rope_base, MAX_CTX, self.tp.device)
        self.embed = Embed(g.w["token_embd.weight"].t())
        self.lm_head = Dense(g.w["output.weight"])       # [n_embd, n_vocab], x @ W -> logits

    def embed_tokens(self, ids):
        return self.embed(ids)

    def _f32(self, name):
        return self.g.w[name].float()

    def _q_rows(self, name, runs, cols=None):
        w = self.g.w[name]                                  # [K, N], output rows = columns
        rows = torch.cat([w[:, a:a + l] for a, l in runs], dim=1)
        return Dense(rows[:, cols[0]:cols[1]] if cols else rows)

    def _q_cols(self, name, col_runs):
        return Dense(torch.cat([self.g.w[name][a:a + l, :] for a, l in col_runs], dim=0))

    def _q_rows_multi(self, parts):
        return Dense(torch.cat([self.g.w[n][:, a:a + l] for n, runs in parts for a, l in runs],
                               dim=1))


def weights(seed=0):
    g = torch.Generator().manual_seed(seed)

    def w(*shape, scale=0.2):
        return torch.randn(*shape, generator=g) * scale

    n, hd, nh, nkv, ffn = (CFG[k] for k in ("n_embd", "head_dim", "n_head", "n_head_kv", "ffn"))
    d = {"token_embd.weight": w(n, CFG["n_vocab"]), "output.weight": w(n, CFG["n_vocab"])}
    for t in NEED:
        d[P + t] = w(n, scale=1.0) if t != NEED[0] else w(2 * n, n)
    for t, width in (("attn_norm", n), ("post_attention_norm", n),
                     ("attn_q_norm", hd), ("attn_k_norm", hd)):
        d[P + t + ".weight"] = w(width, scale=1.0)
    d[P + "attn_q.weight"] = w(n, 2 * nh * hd)
    d[P + "attn_k.weight"] = w(n, nkv * hd)
    d[P + "attn_v.weight"] = w(n, nkv * hd)
    d[P + "attn_output.weight"] = w(nh * hd, n)
    for t in ("ffn_gate", "ffn_up"):
        d[P + t + ".weight"] = w(n, ffn)
    d[P + "ffn_down.weight"] = w(ffn, n)
    return d


def build(seed=0, world=1, rank=0):
    g = FakeGGUF(weights(seed))
    cfg = Qwen35Config(**CFG)
    return Qwen35MTP(FakeTarget(g, cfg, world, rank), FakeTP(world, rank)), g.w, cfg


# ---- the reference: llama.cpp `graph_mtp`, full heads, nothing shared with the model ----
def r_norm(x, w, eps):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps) * w


def r_rope(x, pos, base, n_rot):
    """x [H, D]: NEOX over the first n_rot dims of each head, at one position (float64)."""
    half = n_rot // 2
    ang = torch.arange(half, dtype=torch.float64) * 2 / n_rot
    inv = 1.0 / base ** ang
    cs = torch.tensor([math.cos(pos * float(v)) for v in inv], dtype=torch.float32)
    sn = torch.tensor([math.sin(pos * float(v)) for v in inv], dtype=torch.float32)
    x1, x2 = x[:, :half], x[:, half:2 * half]
    return torch.cat([x1 * cs - x2 * sn, x2 * cs + x1 * sn, x[:, 2 * half:]], dim=-1)


class Ref:
    """The graph of `graph_mtp` on full heads: `row` is the cache's row rule, `step` the block.

    Matrices are kept the way the reference multiplies them (`[N, K]`, a projection is `W @ x`);
    the fake file serves them in GGUF order (`[K, N]`, input dim first), which is what the
    head's loaders read."""

    def __init__(self, w, cfg, emb, head):
        self.cfg = cfg
        self.w = {k[len(P):]: (v.float().t().contiguous() if v.ndim > 1 else v.float())
                  for k, v in w.items() if k.startswith(P)}
        self.emb, self.head = emb, head           # both [n_vocab, n_embd]

    def _cur(self, token, h_prev):
        """enorm(embed), hnorm(h_prev), eh_proj of their concatenation: [n_embd] float32."""
        W = self.w
        e = r_norm(self.emb.w[token], W["nextn.enorm.weight"], self.cfg.eps)
        hh = r_norm(h_prev.reshape(-1).float(), W["nextn.hnorm.weight"], self.cfg.eps)
        return W["nextn.eh_proj.weight"] @ torch.cat([e, hh])

    def row(self, token, h_prev, pos):
        """(k, v) [n_head_kv, head_dim] of the block's own cache at `pos`: the two norms, the
        projection of `cat([enorm(embed), hnorm(h_prev)])` -- embedding first -- the attention
        norm, the K/V projections, the K norm, the rope. Nothing else of the block: a row does
        not need q, the attention, `attn_output` or the FFN."""
        c, W = self.cfg, self.w
        cur = r_norm(self._cur(token, h_prev), W["attn_norm.weight"], c.eps)
        hd, nkv = c.head_dim, c.n_head_kv
        k = (W["attn_k.weight"] @ cur).view(nkv, hd)
        v = (W["attn_v.weight"] @ cur).view(nkv, hd)
        return (r_rope(r_norm(k, W["attn_k_norm.weight"], c.eps), pos, c.rope_base, c.n_rot), v)

    def step(self, token, h_prev, pos, rows):
        """`rows` is the cache as [(position, k, v)]: the visible keys are the ones whose
        position is not past `pos`, the query's own row (computed here) included."""
        c, W, eps = self.cfg, self.w, self.cfg.eps
        hd, nh, nkv, D = c.head_dim, c.n_head, c.n_head_kv, c.n_head * c.head_dim
        k, v = self.row(token, h_prev, pos)
        keys = [(p, kk, vv) for (p, kk, vv) in list(rows) + [(pos, k, v)] if p <= pos]
        assert len(keys) == pos + 1, "the reference needs one row per position up to pos"

        inpSA = self._cur(token, h_prev)                    # the block's input, before the norm
        cur = r_norm(inpSA, W["attn_norm.weight"], eps)
        qg = (W["attn_q.weight"] @ cur).view(nh, 2 * hd)      # per head: q, then the gate
        q = r_norm(qg[:, :hd], W["attn_q_norm.weight"], eps)
        q, gate = r_rope(q, pos, c.rope_base, c.n_rot), qg[:, hd:]

        G = nh // nkv
        acc = torch.zeros(nkv, G, hd)
        for h in range(nkv):
            s = torch.stack([q[h * G + j] @ kk[h] for j in range(G) for _, kk, _ in keys])
            s = (s.view(G, len(keys)) * (1.0 / math.sqrt(hd))).softmax(dim=-1)
            acc[h] = torch.stack([s[j] @ torch.stack([vv[h] for _, _, vv in keys])
                                  for j in range(G)])
        a = (acc.view(nh, hd) * torch.sigmoid(gate)).reshape(-1)
        cur = inpSA + W["attn_output.weight"] @ a
        f = r_norm(cur, W["post_attention_norm.weight"], eps)
        gu = torch.cat([W["ffn_gate.weight"] @ f, W["ffn_up.weight"] @ f])
        cur = cur + W["ffn_down.weight"] @ (F.silu(gu[:c.ffn]) * gu[c.ffn:])
        z = r_norm(cur, W["nextn.shared_head_norm.weight"], eps)   # h_next, and the head's input
        return self.head.w @ z, z


def pair(seed=0, world=1):
    """A head and a reference over the same weights, plus the target's embed and output head."""
    head, w, cfg = build(seed, world)
    ref = Ref(w, cfg, Embed(w["token_embd.weight"].t()), Embed(w["output.weight"].t()))
    return head, ref, cfg


# ---- the row rule of the cache ----
def test_fill_writes_the_row_rule_of_the_graph():
    """Two chunks of a prompt: rows 0-1 (the first one built with the zero hidden state) and
    rows 2-4, whose predecessor is passed as `prev_h`. The reference writes the same rows from
    the graph; both round to fp16, and on the synthetic weights they come out equal bit for
    bit (the tolerance is room for a different fp32 path, not for noise)."""
    head, ref, cfg = pair()
    toks = [3, 17, 5, 22, 9]
    hs = torch.randn(len(toks), cfg.n_embd, generator=torch.Generator().manual_seed(1))
    rows = []
    head.fill(toks[:2], hs[:2], 0)                       # pos0 0: the first row has no h_prev
    rows.append(ref.row(toks[0], torch.zeros(cfg.n_embd), 0))
    rows.append(ref.row(toks[1], hs[0], 1))
    assert head.n_kv == 2
    head.fill(toks[2:], hs[2:], 2, prev_h=hs[1])          # the chunk's predecessor comes first
    for j, t in enumerate(toks[2:]):
        rows.append(ref.row(t, hs[2 + j - 1], 2 + j))
    assert head.n_kv == len(toks) == 5
    for p, (k, v) in enumerate(rows):
        assert torch.allclose(head.kv[0][:, p].float(), k.half().float(), atol=1e-3, rtol=0)
        assert torch.allclose(head.kv[1][:, p].float(), v.half().float(), atol=1e-3, rtol=0)
    assert not bool(head.kv[0][:, head.n_kv:].any()), "fill must not touch rows past its own"


def test_reset_forgets_only_the_length():
    head, _, _ = pair()
    head.fill([1, 2, 3], torch.randn(3, CFG["n_embd"]), 0)
    head.reset()
    assert head.n_kv == 0
    head.fill([4], torch.randn(1, CFG["n_embd"]), 0)      # a new context starts at 0 again


# ---- the step ----
def test_step_matches_the_graph():
    """Three chained steps over a filled prompt: the logits of the gathered head and the
    `shared_head_norm` hidden state each step hands to the next one, against the graph. The
    only rounding on the way is the fp16 cache (measured max difference 1.1e-4 on logits of
    |max| 1.8, on the same weights)."""
    head, ref, cfg = pair(seed=3)
    n = 4                                                 # a prompt of 4 tokens
    hs = torch.randn(n, cfg.n_embd, generator=torch.Generator().manual_seed(2))
    toks = [1, 12, 7, 22]
    pending = 6                                           # the token the target just sampled
    head.fill(toks, hs, 0)
    rows = [(p, *ref.row(t, torch.zeros(cfg.n_embd) if p == 0 else hs[p - 1], p))
            for p, t in enumerate(toks)]
    # a cycle: the hidden of the last real token, then the head's own `h_next` at each step
    h, pos = hs[-1], n
    for i in range(3):
        tok = pending if i == 0 else prev
        logit, h_next = head.step(tok, h, pos)
        ref_logit, ref_h = ref.step(tok, h, pos, rows)
        assert logit.shape == (CFG["n_vocab"],) and tuple(h_next.shape) == (1, CFG["n_embd"])
        assert torch.allclose(logit, ref_logit, atol=5e-4, rtol=5e-4), \
            (i, float((logit - ref_logit).abs().max()))
        assert torch.allclose(h_next[0], ref_h, atol=5e-4, rtol=5e-4)
        rows.append((pos, *ref.row(tok, h, pos)))         # the step wrote its own row
        assert head.n_kv == pos + 1
        prev, h, pos = int(logit.argmax()), h_next, pos + 1


def test_the_step_attends_the_rows_before_it():
    """The point of the own cache: a step reads every row up to its own position, the rows
    `fill` wrote and the ones the steps before it wrote (which is what separates this head
    from the gemma4 one, whose proposals all sit at one position of the target's cache)."""
    head, _, cfg = pair(seed=4)
    h0 = torch.randn(cfg.n_embd, generator=torch.Generator().manual_seed(5))
    head.fill([2], h0[None], 0)
    clean = head.step(8, h0, 1)[0].clone()
    head.kv[0][:, 0] += 3.0                               # a visible key, changed
    head.n_kv = 1                                         # step writes row 1 again
    assert not torch.allclose(head.step(8, h0, 1)[0], clean, atol=1e-2)


def test_step_takes_a_device_token():
    """`MTPDrafter` hands a step the previous step's `argmax` as it stands on the device."""
    head, _, cfg = pair(seed=6)
    h = torch.randn(cfg.n_embd, generator=torch.Generator().manual_seed(7))
    head.fill([5], h[None], 0)
    a, _ = head.step(9, h, 1)
    head.n_kv = 1
    b, _ = head.step(torch.tensor(9), h, 1)
    head.n_kv = 1
    c, _ = head.step(torch.tensor([9]), h, 1)
    assert torch.equal(a, b) and torch.equal(a, c)


# ---- the guards: neither exit may be handed a cache it cannot line up with ----
def test_guards():
    head, _, cfg = pair()
    h = torch.randn(2, cfg.n_embd)
    with pytest.raises(ValueError, match="rows are written in order"):
        head.fill([1, 2], h, 1)                            # nothing at 0 yet
    head.fill([1, 2], h, 0)
    with pytest.raises(ValueError, match="rows are written in order"):
        head.fill([3], torch.randn(1, cfg.n_embd), 3)      # a hole at 2
    with pytest.raises(ValueError, match="its cache holds"):
        head.step(4, h[0], 5)                              # rows 0..1 only
    with pytest.raises(ValueError, match="its cache holds"):
        head.step(4, h[0], 0)                              # the cache is past it
    with pytest.raises(ValueError, match="hidden of"):
        head.step(4, torch.randn(CFG["n_embd"] + 1), 2)
    with pytest.raises(ValueError, match="outside the context"):
        head.step(4, h[0], MAX_CTX)
    with pytest.raises(ValueError, match="hidden states"):
        head.fill([3], torch.randn(2, cfg.n_embd), 2)
    with pytest.raises(ValueError, match="hidden state of"):
        head.fill([3], torch.randn(1, cfg.n_embd), 2, prev_h=torch.randn(cfg.n_embd + 1))
    assert head.n_kv == 2, "a rejected call must not have written anything"


# ---- the split ----
def test_split_asks_for_the_ranks_slice():
    w = weights(8)
    cfg = Qwen35Config(**CFG)
    hd, nh, nkv, ffn = (CFG[k] for k in ("head_dim", "n_head", "n_head_kv", "ffn"))
    heads = [Qwen35MTP(FakeTarget(FakeGGUF(w), cfg, 2, r), FakeTP(2, r)) for r in (0, 1)]

    def run(n, r):                                        # split_run's (start, len)
        return n // 2 * r, n // 2

    for r, head in enumerate(heads):
        q0, qn = run(2 * nh * hd, r)
        assert head.q.w.shape == (CFG["n_embd"], 2 * (nh // 2) * hd)
        assert torch.allclose(head.q.w, w[P + "attn_q.weight"][:, q0:q0 + qn])
        k0, kn = run(nkv * hd, r)
        assert torch.allclose(head.k.w, w[P + "attn_k.weight"][:, k0:k0 + kn])
        assert torch.allclose(head.v.w, w[P + "attn_v.weight"][:, k0:k0 + kn])
        o0, on = run(nh * hd, r)
        assert head.o.w.shape == (on, CFG["n_embd"])
        assert torch.allclose(head.o.w, w[P + "attn_output.weight"][o0:o0 + on, :])
        f0, fn = run(ffn, r)
        assert torch.allclose(head.gate_up.w, torch.cat(
            [w[P + "ffn_gate.weight"][:, f0:f0 + fn], w[P + "ffn_up.weight"][:, f0:f0 + fn]], dim=1))
        assert head._ffn_l == fn and head.ffn_down.w.shape == (CFG["n_embd"], fn)
        assert torch.allclose(head.ffn_down.w, w[P + "ffn_down.weight"][f0:f0 + fn, :])
        # eh_proj is not split: every rank projects its own heads from the whole `cur`
        assert head.eh_proj.w.shape == (2 * CFG["n_embd"], CFG["n_embd"])
        assert head.n_head_l == nh // 2 and head.n_kv_l == nkv // 2
        assert head.kv.shape == (2, nkv // 2, MAX_CTX, hd) and head.kv.dtype == torch.float16
        for attr, name in FULL.items():
            assert torch.equal(getattr(head, attr), w[name]), name
    # the two ranks together cover each weight exactly once
    assert torch.equal(torch.cat([h.q.w for h in heads], dim=1), w[P + "attn_q.weight"])
    assert torch.equal(torch.cat([h.k.w for h in heads], dim=1), w[P + "attn_k.weight"])
    assert torch.equal(torch.cat([h.o.w for h in heads], dim=0), w[P + "attn_output.weight"])
    assert torch.equal(torch.cat([h.ffn_down.w for h in heads], dim=0), w[P + "ffn_down.weight"])


# ---- the block must be there, and it must be the one after the target's layers ----
def test_load_head_uses_the_block_after_the_layers():
    from pynference.models.qwen35_mtp import load_head

    cfg = Qwen35Config(**CFG)
    target = FakeTarget(FakeGGUF(weights(9)), cfg)
    head = load_head(target)
    assert head.il == IL == cfg.n_layer and head.g is target.g
    assert head.cos is target.cos and head.sin is target.sin      # one rope table, read-only
    assert head.own_kv and head.target is target and head.tp is target.tp
    assert head.q.w.shape[1] == 2 * CFG["n_head"] * CFG["head_dim"]

    w = weights(9)
    for drop, what in ((NEED, f"blk.{IL}.*not a Qwen3.5 MTP block"), (NEED[:1], "eh_proj")):
        g = FakeGGUF({k: v for k, v in w.items() if k not in {P + t for t in drop}})
        with pytest.raises(ValueError, match=what):
            Qwen35MTP(FakeTarget(g, cfg))
