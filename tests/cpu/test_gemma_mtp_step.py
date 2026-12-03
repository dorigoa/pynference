"""`Gemma4MTP.step` on the CPU, with synthetic weights, against a linear reimplementation
written straight from llama.cpp `gemma4-assistant.cpp` (the map of it is in
`docs/plans/pynference/reports/S33-map.md`).

The two sides share only the dense weights and the target's cache. The reference walks the
reference's op list with full heads and plain torch: its own RMSNorm, its own RoPE (angles in
float64, one position), and a KV visibility built the other way round -- the model scans the
ring slots backwards (`slot j holds the latest position <= n_past-1 congruent to j`, which is
what `Gemma4._attention` does), the reference enumerates the visible positions forwards and
reads slot `p % window`, so a ring bug shows up as a difference instead of cancelling out.

The fake file serves dense float32 weights, so the model is built through `MTPCpu`, which
swaps the Q8_0 loader for a dense one; everything above it (splits, norms, rope, the ring, the
head) is production code. `QLinear` needs a GPU, so the real `_linear` is only checked for its
slicing arithmetic here, and its numbers come from the S33 GPU job.

Weights are stored in GGUF order, `[K, N]` (input dim first), so a split takes `[:, rows]` for
output rows and `[cols, :]` for input columns, exactly like `GGUFFile.rows` / `_linear`.
"""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from pynference.models.gemma4_mtp import Gemma4MTP, Gemma4MTPConfig

# Small but structurally complete: 4 drafter layers (3 window + 1 full), 4 query heads and 2 KV
# heads per layer (splittable over 2 ranks), and a ring of 8 that a context of 11 has already
# wrapped once (so the slot-to-position map is not the identity).
D = dict(n_layer=4, n_embd=16, n_embd_out=12, n_head=4, n_head_kv=[2, 2, 2, 2],
         is_swa=[True, True, True, False], head_dim=8, head_dim_swa=4,
         n_rot=8, n_rot_swa=4, rope_base=1e6, rope_base_swa=1e4, window=8, n_ff=32,
         eps=1e-6, n_vocab=23, shared_kv=4)
T_LAYERS = [True, True, False, True, False]        # the target: last window layer 3, last full 4
T_N_HEAD_KV = [2, 2, 1, 2, 2]
N_PAST = 11                                        # > window: the ring wraps
POS = N_PAST                                       # every proposal sits at the pending position


# ---- the fake file and the fake target ----
class FakeGGUF:
    """A GGUFFile standing in for a `gemma4-assistant` file whose weights are dense float32
    (`w`, GGUF order `[K, N]`) instead of Q8_0 blocks: metadata, tensor infos and `raw` as usual."""

    def __init__(self, meta: dict, w: dict):
        self.arch = "gemma4-assistant"
        self.kv = dict(meta)
        self.w = w
        self.tensors = {n: SimpleNamespace(name=n, shape=tuple(t.shape),
                                           type="F32" if t.ndim == 1 or n.endswith("_freqs.weight")
                                           else "Q8_0")
                        for n, t in w.items()}

    def get(self, key, default=None):
        return self.kv.get(key, default)

    def raw(self, name):
        return self.w[name].detach().cpu().numpy().astype(np.float32).view(np.uint8).reshape(-1)


class Dense:
    """`QLinear` on CPU for the `[K, N]` slice a split asked for: y = x @ W."""

    def __init__(self, w):
        self.w = w

    def __call__(self, x):
        return x @ self.w


class MTPCpu(Gemma4MTP):
    """`Gemma4MTP` with the Q8_0 loader replaced by dense weights, to run on the CPU."""

    def _linear(self, name, rows=None, cols=None):
        w = self.g.w[name]
        if rows:
            w = w[:, rows[0]:rows[1]]
        if cols:
            w = w[cols[0]:cols[1], :]
        return Dense(w.contiguous().float())

    def _linear_stack(self, names):
        """The two `[K, N]` weights stacked on the output columns, which is the GGUF-order
        form of the row-stacked `[2N, K]` matrix `_linear_stack` builds on a GPU."""
        return Dense(torch.cat([self.g.w[n].contiguous().float() for n in names], dim=1))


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
    """The target side of what `Gemma4MTP` touches: `cfg`, `cache`, `n_past`, `max_ctx`,
    `v0`/`v1`, `kv_dtype` and `embed_tokens` (which includes the `sqrt(n_embd)` the drafter's
    input needs). Caches are fp16 like the real ones, `[kv heads of this rank, slots, head
    dim]`."""

    def __init__(self, embed, cache, max_ctx=64):
        self.embed, self.cache, self.max_ctx = embed, cache, max_ctx
        # the real target's own attribute (`gemma4.py:151`), taken from the caches so the two
        # cannot drift apart: `_init_fast` sizes the row it gathers with it.
        self.kv_dtype = cache[0][0].dtype
        self.n_past = N_PAST
        self.v0, self.v1 = 0, D["n_vocab"]
        self.tp = FakeTP()
        self.cfg = SimpleNamespace(n_layer=len(T_LAYERS), n_embd=D["n_embd_out"],
                                   n_head=D["n_head"], n_head_kv=list(T_N_HEAD_KV),
                                   n_vocab=D["n_vocab"], is_swa=list(T_LAYERS), window=D["window"])

    def embed_tokens(self, ids):
        return self.embed[ids].float() * math.sqrt(self.cfg.n_embd)


def make(seed=0, world=1):
    """The synthetic drafter file, a target whose caches are filled, and the dense weights."""
    g = torch.Generator().manual_seed(seed)

    def w(*shape, scale=0.2):
        return torch.randn(*shape, generator=g) * scale

    weights = {"token_embd.weight": w(D["n_embd"], D["n_vocab"]),
               "nextn.pre_projection.weight": w(2 * D["n_embd_out"], D["n_embd"]),
               "nextn.post_projection.weight": w(D["n_embd"], D["n_embd_out"]),
               "output_norm.weight": w(D["n_embd"], scale=1.0),
               "rope_freqs.weight": w(D["n_rot"] // 2, scale=0.0) + 1.0}
    for il, swa in enumerate(D["is_swa"]):
        hd, p = (D["head_dim_swa"] if swa else D["head_dim"]), f"blk.{il}."
        n_q = D["n_head"] * hd
        weights[p + "attn_q.weight"] = w(D["n_embd"], n_q)
        weights[p + "attn_output.weight"] = w(n_q, D["n_embd"])
        weights[p + "ffn_gate.weight"] = w(D["n_embd"], D["n_ff"])
        weights[p + "ffn_up.weight"] = w(D["n_embd"], D["n_ff"])
        weights[p + "ffn_down.weight"] = w(D["n_ff"], D["n_embd"])
        for n in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
            weights[p + n + ".weight"] = w(D["n_embd"], scale=1.0)
        weights[p + "attn_q_norm.weight"] = w(hd, scale=1.0)
        weights[p + "layer_output_scale.weight"] = w(1, scale=0.5) + 0.9

    meta = {"block_count": D["n_layer"], "embedding_length": D["n_embd"],
            "embedding_length_out": D["n_embd_out"], "attention.head_count": D["n_head"],
            "attention.head_count_kv": list(D["n_head_kv"]),
            "attention.sliding_window_pattern": list(D["is_swa"]),
            "attention.key_length": D["head_dim"], "attention.key_length_swa": D["head_dim_swa"],
            "rope.dimension_count": D["n_rot"], "rope.dimension_count_swa": D["n_rot_swa"],
            "rope.freq_base": D["rope_base"], "rope.freq_base_swa": D["rope_base_swa"],
            "attention.sliding_window": D["window"], "feed_forward_length": D["n_ff"],
            "attention.layer_norm_rms_epsilon": D["eps"],
            "attention.shared_kv_layers": D["shared_kv"]}
    g_mtp = FakeGGUF(meta, weights)

    cache = []
    for swa in T_LAYERS:
        il = len(cache)
        n_kv, hd = T_N_HEAD_KV[il] // world, (D["head_dim_swa"] if swa else D["head_dim"])
        slots = D["window"] if swa else 64
        k = (torch.randn(n_kv, slots, hd, generator=g) * 0.3).half()
        cache.append((k, (torch.randn(n_kv, slots, hd, generator=g) * 0.3).half()))
    target = FakeTarget(w(D["n_vocab"], D["n_embd_out"]), cache)
    return g_mtp, target, weights


# ---- the reference, written from gemma4-assistant.cpp ----
def _rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def _lin(w, x):
    return x @ w.float()


def _rope(x, pos, n_rot, base, factors):
    """x [H, D]: rotates the pairs (i, i + n_rot/2) of the first n_rot dims, at one position."""
    half = n_rot // 2
    inv = torch.tensor([base ** (-2.0 * j / n_rot) for j in range(half)], dtype=torch.float64)
    if factors is not None:
        inv = inv / factors.double()
    ang = float(pos) * inv
    c, s = ang.cos().float(), ang.sin().float()
    x1, x2 = x[..., :half], x[..., half:2 * half]
    rot = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)
    return rot if 2 * half == x.shape[-1] else torch.cat([rot, x[..., 2 * half:]], dim=-1)


def ref_kv(target, kv_layer, pos, n_past):
    """(K, V) in float32 of the positions a step at `pos` may read: a window layer sees the last
    `window` positions and reads slot `p % window`, a full one every position written."""
    kc, vc = target.cache[kv_layer]
    if target.cfg.is_swa[kv_layer]:
        ps = list(range(max(0, pos - target.cfg.window + 1), n_past))
        idx = [p % target.cfg.window for p in ps]
    else:
        ps, idx = list(range(n_past)), list(range(n_past))
    return kc[:, idx].float(), vc[:, idx].float(), ps


def ref_step(weights, target, token, h, pos, n_past=N_PAST):
    c, eps = D, D["eps"]
    last = {True: max(i for i, s in enumerate(target.cfg.is_swa) if s),
            False: max(i for i, s in enumerate(target.cfg.is_swa) if not s)}
    x = target.embed[token].float()[None] * math.sqrt(c["n_embd_out"])  # target embedding, scaled
    cur = _lin(weights["nextn.pre_projection.weight"], torch.cat([x, h.float()], dim=-1))
    for il, swa in enumerate(c["is_swa"]):
        hd = c["head_dim_swa"] if swa else c["head_dim"]
        p = f"blk.{il}."
        inpL = cur
        q = _lin(weights[p + "attn_q.weight"], _rms(cur, weights[p + "attn_norm.weight"], eps))
        q = _rope(_rms(q.view(c["n_head"], hd), weights[p + "attn_q_norm.weight"], eps),
                  pos, c["n_rot_swa"] if swa else c["n_rot"],
                  c["rope_base_swa"] if swa else c["rope_base"],
                  None if swa else weights["rope_freqs.weight"])
        K, V, _ = ref_kv(target, last[swa], pos, n_past)
        G = c["n_head"] // K.shape[0]
        a = torch.cat([torch.softmax(q[h] @ K[h // G].t(), dim=-1) @ V[h // G]
                       for h in range(c["n_head"])])
        attn_out = inpL + _rms(_lin(weights[p + "attn_output.weight"], a),
                               weights[p + "post_attention_norm.weight"], eps)
        hh = _rms(attn_out, weights[p + "ffn_norm.weight"], eps)
        f = _lin(weights[p + "ffn_down.weight"],
                 F.gelu(_lin(weights[p + "ffn_gate.weight"], hh), approximate="tanh")
                 * _lin(weights[p + "ffn_up.weight"], hh))
        cur = (attn_out + _rms(f, weights[p + "post_ffw_norm.weight"], eps)) \
            * weights[p + "layer_output_scale.weight"]
    z = _rms(cur, weights["output_norm.weight"], eps)
    return (_lin(weights["token_embd.weight"], z)[0],                 # logit [n_vocab], like step()
            _lin(weights["nextn.post_projection.weight"], z))          # h_next [1, n_embd_out]


def build(seed=0, world=1, rank=0):
    g_mtp, target, weights = make(seed, world)
    return MTPCpu(g_mtp, target, FakeTP(world, rank)), weights, target


# ---- tests ----
def test_config_reads_the_assistant_file():
    cfg = Gemma4MTPConfig.from_gguf(make()[0])
    assert (cfg.n_embd, cfg.n_embd_out, cfg.n_head, cfg.n_vocab) == (16, 12, 4, 23)
    assert cfg.is_swa == [True, True, True, False] and cfg.window == 8
    assert cfg.n_ff == [32] * 4 and cfg.n_head_kv == [2, 2, 2, 2]
    assert cfg.n_rot == 8 and cfg.n_rot_swa == 4 and cfg.eps == D["eps"]


def test_step_matches_the_linear_reference():
    mtp, weights, target = build()
    h = torch.randn(1, D["n_embd_out"]) * 0.5
    logit, h_next = mtp.step(7, h, POS)
    ref, ref_h = ref_step(weights, target, 7, h, POS, target.n_past)
    assert logit.shape == (D["n_vocab"],) and logit.dtype == torch.float32
    assert int(logit.argmax()) == int(ref.argmax()), "the greedy proposal must not move"
    top = ref.topk(10).indices
    assert torch.allclose(logit[top], ref[top], atol=2e-3, rtol=2e-3)
    assert torch.allclose(logit, ref, atol=2e-3, rtol=2e-3)
    assert h_next.shape == (1, D["n_embd_out"])
    assert torch.allclose(h_next, ref_h, atol=2e-3, rtol=2e-3)


def test_chain_shares_one_position_and_feeds_its_own_hidden():
    """k steps: the hidden of step i+1 is `post_projection` of step i's normalized output, every
    step uses the same position and the same (untouched) KV (3.7, `speculative.cpp` 1976-1986)."""
    mtp, weights, target = build(seed=3)
    before = [(k.clone(), v.clone()) for k, v in target.cache]
    h, tok, h_ref = torch.randn(1, D["n_embd_out"]) * 0.5, 5, None
    mine, theirs = [], []
    for _ in range(3):
        logit, h_next = mtp.step(tok, h, POS)
        ref, h_ref = ref_step(weights, target, tok, h_ref if h_ref is not None else h,
                              POS, target.n_past)
        assert torch.allclose(h_next, h_ref, atol=2e-3, rtol=2e-3)
        mine.append(int(logit.argmax()))
        theirs.append(int(ref.argmax()))
        tok, h = mine[-1], h_next
    assert mine == theirs
    assert target.n_past == N_PAST
    assert all((k == old[0]).all() and (v == old[1]).all()
               for (k, v), old in zip(target.cache, before)), \
        "the drafter must read the target's cache, never write it"


def test_window_layer_sees_only_the_last_window_positions():
    """A ring row that is older than the window is made enormous: if the mask let it through, the
    logits would move. And a row that is inside the window must move them."""
    mtp, _, target = build(seed=1)
    layer = max(i for i, s in enumerate(T_LAYERS) if s)
    k, v = target.cache[layer]
    old = (k.clone(), v.clone())
    h = torch.randn(1, D["n_embd_out"]) * 0.5
    for p in range(N_PAST - D["window"], POS - D["window"] + 1):   # too old, still in the ring
        k[:, p % D["window"]] = 1e3
        v[:, p % D["window"]] = 1e3
    poisoned = mtp.step(4, h, POS)[0].clone()
    k.copy_(old[0])
    v.copy_(old[1])
    clean = mtp.step(4, h, POS)[0]
    assert torch.allclose(poisoned, clean, atol=1e-5), "out-of-window KV leaked into the draft"
    k[:, (N_PAST - 1) % D["window"]] = 50.0
    assert not torch.allclose(mtp.step(4, h, POS)[0], clean, atol=1e-3)


def test_reads_the_two_target_layers_it_is_wired_to():
    """Drafter layers 0-2 read the target's last window layer, layer 3 its last full one, and no
    other cache is ever touched."""
    mtp, _, target = build(seed=2)
    last_swa = max(i for i, s in enumerate(T_LAYERS) if s)
    last_full = max(i for i, s in enumerate(T_LAYERS) if not s)
    assert [L.kv for L in mtp.layers] == [last_swa, last_swa, last_swa, last_full]
    h = torch.randn(1, D["n_embd_out"]) * 0.5
    base = mtp.step(9, h, POS)[0].clone()
    for il, (k, v) in enumerate(target.cache):
        if il not in (last_swa, last_full):
            k.add_(7.0)
            v.add_(7.0)
    assert torch.allclose(mtp.step(9, h, POS)[0], base, atol=1e-6), "a drafter read another layer"


def test_head_split_slices_the_way_the_target_does():
    """Only the heads are split (3.7): rows of `attn_q` and columns of `attn_output` over the same
    `tp.split(n_head * head_dim)` the target uses -- so a rank's query heads are exactly the ones
    reading its KV -- and summing the two ranks' `attn_output` reproduces the unsplit projection."""
    m0, weights, _ = build(seed=4, world=2, rank=0)
    m1 = build(seed=4, world=2, rank=1)[0]
    for L0, L1 in zip(m0.layers, m1.layers):
        n_q, il = D["n_head"] * L0.hd, L0.il
        r0, r1 = (0, n_q // 2), (n_q // 2, n_q)
        q_w, o_w = weights[f"blk.{il}.attn_q.weight"], weights[f"blk.{il}.attn_output.weight"]
        assert torch.equal(L0.q.w, q_w[:, r0[0]:r0[1]].float())          # output rows
        assert torch.equal(L1.q.w, q_w[:, r1[0]:r1[1]].float())
        assert torch.equal(L0.o.w, o_w[r0[0]:r0[1], :].float())          # input columns
        assert torch.equal(L1.o.w, o_w[r1[0]:r1[1], :].float())
        gw, uw = (weights[f"blk.{il}.ffn_{n}.weight"] for n in ("gate", "up"))
        assert L0.gate_up.w.shape == (D["n_embd"], 2 * D["n_ff"]), "the FFN is replicated"
        assert torch.equal(L0.gate_up.w[:, :D["n_ff"]], gw.float()) \
            and torch.equal(L0.gate_up.w[:, D["n_ff"]:], uw.float()), \
            "gate_up must be [gate | up], the split K.gelu_mul reads"
        assert L0.out_scale.numel() == 1 and L0.q_norm.shape == (L0.hd,)

        hn = torch.randn(1, D["n_embd"])
        q_full = (hn @ q_w.float()).view(1, D["n_head"], L0.hd)
        half = D["n_head"] // 2
        a0 = m0._attention(L0, q_full[:, :half].contiguous(), POS)
        a1 = m1._attention(L1, q_full[:, half:].contiguous(), POS)
        split = L0.o(a0) + L1.o(a1)                    # what all_reduce gives the two ranks
        whole = _lin(o_w, torch.cat([a0, a1], dim=-1))
        assert torch.allclose(split, whole, atol=1e-4)


def test_rejects_a_model_it_cannot_attach():
    g_mtp, target, _ = make()
    g_mtp.kv["embedding_length_out"] = 8
    with pytest.raises(ValueError, match="hidden"):
        MTPCpu(g_mtp, target)
    g_mtp, target, _ = make()
    g_mtp.kv["attention.shared_kv_layers"] = 0
    with pytest.raises(NotImplementedError, match="shared"):
        MTPCpu(g_mtp, target)
    g_mtp, target, _ = make()
    g_mtp.w["blk.0.attn_k.weight"] = torch.zeros(D["n_embd"], 8)
    g_mtp.tensors["blk.0.attn_k.weight"] = SimpleNamespace(name="blk.0.attn_k.weight",
                                                           shape=(D["n_embd"], 8), type="Q8_0")
    with pytest.raises(NotImplementedError, match="K/V"):
        MTPCpu(g_mtp, target)
    g_mtp, target, _ = make()
    g_mtp.kv["attention.sliding_window"] = 512
    with pytest.raises(ValueError, match="window"):
        MTPCpu(g_mtp, target)
    g_mtp, target, _ = make()
    target.cfg.n_head_kv[3] = 1                         # the layer it reads has other KV heads
    with pytest.raises(ValueError, match="KV heads"):
        MTPCpu(g_mtp, target)


def test_the_step_ring_table_is_kv_key_pos_minus_one_slot():
    """The fused step rebuilds its visibility table on the device (a graph may not read the
    host), from `n_past` alone. Here the two sides can be compared directly: `_ring_table` is
    plain tensor arithmetic, and `kernels.kv_key_pos` is what the target's kernels are fed. The
    table must be that, minus the one slot whose row the step hands to `attn_verify` as the
    block's own row (`(n_past-1) % window`, the newest written), or a key would be counted
    twice or lost."""
    from pynference.kernels import kv_key_pos

    mtp, _, _ = build()
    W = D["window"]
    j = torch.arange(W, dtype=torch.int32)
    for n_past in (1, 2, 7, 8, 9, 11, 16, 17, 64, 1025):     # before, on and past the wrap
        out = torch.zeros(W, dtype=torch.int32)
        mtp._ring_table(torch.tensor([n_past], dtype=torch.int32), out, j,
                        torch.tensor([(n_past - 1) % W], dtype=torch.long))
        want = kv_key_pos(n_past, W, W, torch.device("cpu")).clone()
        want[(n_past - 1) % W] = -1
        assert torch.equal(out, want), (n_past, out.tolist(), want.tolist())


def test_the_fast_buffers_fit_the_caches_they_read():
    """`_init_fast` reads the two target caches the step will attend over: it refuses a ring
    whose slots are not its window (the table above is built for one), and its `attn_*` splits
    must cover every slot of both caches, the ring's and the full one's.

    This is also why `_init_fast` may not pin unconditionally: `_step_body` needs the Triton
    kernels, so the GPU worker is the only place the fast step itself can run, and these
    buffers are the one part of it a CPU test can still look at."""
    mtp, _, target = build()
    mtp._init_fast()
    W = D["window"]
    assert mtp._fready
    assert mtp._fhost.is_pinned() is torch.xpu.is_available(), \
        "pinned where a graph can use the pinned copy, plain on the CPU container (the rule "\
        "of `qwen35.py:487`: `pin_memory()` raises with the XPU backend compiled and no device)"
    assert mtp._fdup.data_ptr() == mtp._fdev[3:4].data_ptr(), \
        "`_step_fast` writes the ring slot once, into the table's and the gather's tensor"
    assert set(mtp._fsplit) == {3, 4}                    # last window layer, last full one
    for kv, (split, nsp) in mtp._fsplit.items():
        slots = target.cache[kv][0].shape[1]
        assert split * nsp >= slots and (split >= W if kv == 3 else split >= 256), (kv, split, nsp)
    assert len(mtp._fnew_k) == len(mtp.layers)
    for L, kn in zip(mtp.layers, mtp._fnew_k):           # the block's one row, per drafter layer
        assert kn.shape == (1, target.cache[L.kv][0].shape[0], L.hd)

    mtp, _, target = build(seed=1)
    kc, vc = target.cache[3]                             # the ring a real target never has
    target.cache[3] = (torch.zeros(kc.shape[0], 2 * W, kc.shape[2], dtype=kc.dtype), vc)
    with pytest.raises(NotImplementedError, match="ring"):
        mtp._init_fast()


def test_step_arguments_are_checked():
    mtp, _, target = build()
    h = torch.randn(1, D["n_embd_out"])
    with pytest.raises(ValueError, match="position"):
        mtp.step(1, h, target.max_ctx)
    with pytest.raises(ValueError, match="hidden"):
        mtp.step(1, torch.randn(1, D["n_embd"]), POS)
    target.n_past = 0
    with pytest.raises(ValueError, match="context"):
        mtp.step(1, h, POS)
    target.n_past = N_PAST + 4
    with pytest.raises(ValueError, match="before the block"):
        mtp.step(1, h, POS)
