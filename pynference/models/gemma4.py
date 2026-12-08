"""Gemma 4 dense models (GGUF arch "gemma4", e.g. Gemma-4-31B), tensor-parallel.

Follows llama.cpp src/models/gemma4.cpp:
- embeddings scaled by sqrt(n_embd); output head tied to token_embd; final
  logits soft-capped (cap * tanh(x / cap));
- sliding-window layers (window 1024, rope base 10k, head dim 256) and full
  attention layers (rope base 1M with per-dimension freq factors, head dim 512,
  K projection reused as V where attn_v is absent);
- per-head RMSNorm on Q and K (with weights) and on V (without), attention
  scale 1.0;
- sandwich norms around attention and FFN (GELU-tanh gated), per-layer output
  scale.

Tensor split over `tp.world` GPUs: attention heads and FFN columns are split,
the output projections are split by input columns and summed with all-reduce;
the vocabulary is split for the embedding lookup and the output head.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from .._triton import triton

from .. import backend
from .. import kernels as K
from ..gguf import GGUFFile
from ..parallel import TP
from ..quant import TYPES, QLinear


@dataclass
class Gemma4Config:
    n_layer: int
    n_embd: int
    n_head: int
    n_head_kv: list[int]
    is_swa: list[bool]
    head_dim: int
    head_dim_swa: int
    n_rot: int
    n_rot_swa: int
    rope_base: float
    rope_base_swa: float
    window: int
    n_ff: list[int]
    eps: float
    softcap: float
    n_vocab: int

    @classmethod
    def from_gguf(cls, g: GGUFFile) -> "Gemma4Config":
        n_layer = int(g.get("block_count"))

        def per_layer(v):
            return [int(x) for x in v] if hasattr(v, "__len__") else [int(v)] * n_layer

        if int(g.get("embedding_length_per_layer_input", 0) or 0):
            raise NotImplementedError("Gemma 4 per-layer embeddings (E2B/E4B) not supported yet")
        if int(g.get("attention.shared_kv_layers", 0) or 0):
            raise NotImplementedError("Gemma 4 shared KV layers not supported yet")
        if g.get("expert_count"):
            raise NotImplementedError("Gemma 4 MoE (26B-A4B) not supported yet")
        return cls(
            n_layer=n_layer,
            n_embd=int(g.get("embedding_length")),
            n_head=int(g.get("attention.head_count")),
            n_head_kv=per_layer(g.get("attention.head_count_kv")),
            is_swa=[bool(x) for x in g.get("attention.sliding_window_pattern")],
            head_dim=int(g.get("attention.key_length")),
            head_dim_swa=int(g.get("attention.key_length_swa")),
            n_rot=int(g.get("rope.dimension_count")),
            n_rot_swa=int(g.get("rope.dimension_count_swa")),
            rope_base=float(g.get("rope.freq_base")),
            rope_base_swa=float(g.get("rope.freq_base_swa")),
            window=int(g.get("attention.sliding_window")),
            n_ff=per_layer(g.get("feed_forward_length")),
            eps=float(g.get("attention.layer_norm_rms_epsilon")),
            softcap=float(g.get("final_logit_softcapping", 0.0) or 0.0),
            n_vocab=int(g.tensors["token_embd.weight"].shape[1]),
        )


def rms_norm(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x * w if w is not None else x


def rope_neox(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [T, H, D]; cos/sin [T, R/2]. Rotates pairs (i, i + R/2) of the first R dims."""
    half = cos.shape[-1]
    x1, x2 = x[..., :half], x[..., half:2 * half]
    c, s = cos[:, None, :], sin[:, None, :]
    rot = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)
    return rot if 2 * half == x.shape[-1] else torch.cat([rot, x[..., 2 * half:]], dim=-1)


def rope_table(n_rot: int, base: float, factors: np.ndarray | None, n_pos: int, device):
    inv = 1.0 / base ** (np.arange(n_rot // 2, dtype=np.float64) * 2 / n_rot)
    if factors is not None:
        inv = inv / factors.astype(np.float64)
    ang = np.arange(n_pos, dtype=np.float64)[:, None] * inv[None, :]
    return (torch.from_numpy(np.cos(ang).astype(np.float32)).to(device),
            torch.from_numpy(np.sin(ang).astype(np.float32)).to(device))


def spec_slots(pos: torch.Tensor, window: int) -> torch.Tensor:
    """Cache rows the `verify` rows sitting at positions `pos` write: a sliding layer
    keeps a ring of `window` rows (position p in slot p % window), a full one slot p."""
    return pos % window if window else pos


def spec_restore(pos: torch.Tensor, n: int) -> torch.Tensor:
    """Which of the rows a `verify` wrote `rollback(n)` must put back: those at a
    position >= n (3.7). A ring slot is read again by every later position, so a
    rejected row must go back or a later query would read it as the position it
    overwrote; a full cache never reads a row past n_past again, so restoring there
    is only tidying."""
    return pos >= n


def ring_restore(pos0: int, keep: int, T: int, window: int):
    """The cache columns `rollback(n)` copies back, as `(start, stop, saved_from)` triples:
    the ring rows of the rejected positions `pos0+keep … pos0+T-1` are consecutive, so a
    restore is at most two slice copies (the ring wraps at most once, T <= spec_max < window)."""
    n = T - keep
    if n <= 0:
        return []
    start = (pos0 + keep) % window
    first = min(n, window - start)
    return [(start, start + first, keep)] + ([(0, n - first, keep + first)] if n > first else [])


class _Layer:
    pass


class Gemma4:
    spec_max = 8        # C11: verify accepts 2..spec_max tokens
    verify_graph_ts = (2, 3)
    # S32: the widths captured as XPUGraphs. T is a kernel constant, so one graph costs one
    # capture: S29's gain curve peaks at T = 2 for all four models, T = 3 is within 1-3% of
    # it on the two dense Q8_0 ones, and from T = 5 on every model is under parity -- so two
    # graphs, and a wider block stays eager.

    def __init__(self, g: GGUFFile, tp: TP, max_ctx: int = 8192, kv_dtype=torch.float16):
        self.g, self.tp, self.cfg = g, tp, Gemma4Config.from_gguf(g)
        self.max_ctx, self.kv_dtype = max_ctx, kv_dtype
        c, dev = self.cfg, tp.device
        if c.n_head % tp.world or any(h % tp.world for h in c.n_head_kv):
            raise ValueError(f"heads not divisible by {tp.world} GPUs")
        self.n_head_l = c.n_head // tp.world
        t0 = time.time()

        self.v0, self.v1 = tp.split(c.n_vocab)
        self.embed = self._qlinear("token_embd.weight", rows=(self.v0, self.v1))
        self.lm_head = self.embed                                        # tied
        if "output.weight" in g.tensors:
            self.lm_head = self._qlinear("output.weight", rows=(self.v0, self.v1))
        self.output_norm = self._f32("output_norm.weight")
        factors = np.array(g.raw("rope_freqs.weight").view(np.float32)) if "rope_freqs.weight" in g.tensors else None
        self.rope = rope_table(c.n_rot, c.rope_base, factors, max_ctx, dev)
        self.rope_swa = rope_table(c.n_rot_swa, c.rope_base_swa, None, max_ctx, dev)

        self.layers = []
        for il in range(c.n_layer):
            self.layers.append(self._load_layer(il))
            if tp.is_main and (il + 1) % 10 == 0:
                print(f"  loaded {il + 1}/{c.n_layer} layers ({time.time() - t0:.0f}s)", flush=True)
        backend.synchronize(dev)
        self.load_seconds = time.time() - t0
        self.fast_decode = True        # fused Triton kernels for single tokens
        self.use_graph = False         # capture the decode step as an XPUGraph
        self.hidden_hook = None        # C11: f(tokens, hidden [T, D], pos0), set by the MTP drafters
        self.reset()
        self._init_decode()
        self._init_verify()

    # ---- loading ----
    def _f32(self, name: str) -> torch.Tensor:
        t = self.g.tensors[name]
        assert t.type == "F32", (name, t.type)
        return torch.from_numpy(np.array(self.g.raw(name).view(np.float32))).to(self.tp.device)

    def _check_q8(self, name: str):
        if self.g.tensors[name].type != "Q8_0":
            raise NotImplementedError(f"{name}: {self.g.tensors[name].type} weights not supported yet (Q8_0 only)")

    def _qlinear(self, *names: str, rows=None, cols=None):
        """Dense weights of one or more [N, K] tensors stacked along N; rows=(r0, r1)
        selects the same output rows of each one, cols=(c0, c1) the input columns.
        Q8_0 only on XPU (today); on MPS the native type of each tensor (C18)."""
        mps = self.tp.device.type == "mps"
        parts = []
        for name in names:
            t = self.g.tensors[name]
            if not mps:
                self._check_q8(name)
            K, N = t.shape
            r0, r1 = rows if rows else (0, N)
            raw = self.g.rows(name, r0, r1)
            if cols:
                ty = TYPES[t.type]
                raw = raw[:, cols[0] // ty.block * ty.block_bytes:
                             cols[1] // ty.block * ty.block_bytes]
                K = cols[1] - cols[0]
            parts.append((t.type, raw))
        if mps:
            from ..mps import quant as mq
            return mq.make_dense_parts(parts, K, self.tp.device)
        raw = parts[0][1] if len(parts) == 1 else np.concatenate([p[1] for p in parts], axis=0)
        return QLinear.from_q8_0(raw, raw.shape[0], raw.shape[1] // 34 * 32, self.tp.device)

    def _load_layer(self, il: int) -> _Layer:
        c, tp = self.cfg, self.tp
        p = f"blk.{il}."
        L = _Layer()
        L.swa = c.is_swa[il]
        L.hd = c.head_dim_swa if L.swa else c.head_dim
        L.n_kv_l = c.n_head_kv[il] // tp.world
        L.has_v = p + "attn_v.weight" in self.g.tensors
        qr = tp.split(c.n_head * L.hd)
        kr = tp.split(c.n_head_kv[il] * L.hd)
        names = [p + "attn_q.weight", p + "attn_k.weight"] + ([p + "attn_v.weight"] if L.has_v else [])
        # q, k (and v) rows of this rank, stacked
        L.qkv = self._stack_rows(names, [qr, kr, kr][:len(names)])
        L.o = self._qlinear(p + "attn_output.weight", cols=qr)
        ff_r = tp.split(c.n_ff[il])
        L.gate_up = self._stack_rows([p + "ffn_gate.weight", p + "ffn_up.weight"], [ff_r, ff_r])
        L.down = self._qlinear(p + "ffn_down.weight", cols=ff_r)
        L.ff_l = ff_r[1] - ff_r[0]
        L.attn_norm = self._f32(p + "attn_norm.weight")
        L.q_norm = self._f32(p + "attn_q_norm.weight")
        L.k_norm = self._f32(p + "attn_k_norm.weight")
        L.post_attn_norm = self._f32(p + "post_attention_norm.weight")
        L.ffn_norm = self._f32(p + "ffn_norm.weight")
        L.post_ffn_norm = self._f32(p + "post_ffw_norm.weight")
        L.out_scale = self._f32(p + "layer_output_scale.weight") if p + "layer_output_scale.weight" in self.g.tensors else None
        return L

    def _stack_rows(self, names, row_ranges):
        """Rows of several tensors stacked along N: one Q8_0 QLinear on XPU
        (today); on MPS one MLinear when the qtypes agree, an MStacked when
        they do not (the UD-Q4_K_XL 12B mixes Q4_K/Q5_K/Q6_K per layer)."""
        mps = self.tp.device.type == "mps"
        parts = []
        for name, (r0, r1) in zip(names, row_ranges):
            t = self.g.tensors[name]
            if not mps:
                self._check_q8(name)
            parts.append((t.type, self.g.rows(name, r0, r1)))
        if mps:
            from ..mps import quant as mq
            return mq.make_dense_parts(parts, t.shape[0], self.tp.device)
        raw = np.concatenate([p[1] for p in parts], axis=0)
        return QLinear.from_q8_0(raw, raw.shape[0], raw.shape[1] // 34 * 32, self.tp.device)

    # ---- KV cache ----
    def reset(self):
        """Allocate (or clear) the KV cache: a ring buffer of `window` positions for
        sliding layers (position p in slot p % window), max_ctx positions for
        full-attention layers. Positions always run 0..n_past-1, so slot contents
        follow from n_past and stale entries are never read."""
        c, dev = self.cfg, self.tp.device
        self.n_past = 0
        self._vmark = None          # C11: the (pos0, T) of the last verify, for rollback
        if getattr(self, "cache", None):
            return
        self.cache = []
        for L in self.layers:
            n = c.window if L.swa else self.max_ctx
            k = torch.zeros(L.n_kv_l, n, L.hd, dtype=self.kv_dtype, device=dev)
            self.cache.append((k, torch.zeros_like(k)))

    def kv_bytes(self) -> int:
        return sum(k.numel() * k.element_size() * 2 for k, _ in self.cache)

    # ---- prompt (T > 1) path: torch ops ----
    def _attention(self, il: int, q, k, v, pos: torch.Tensor, pos0: int) -> torch.Tensor:
        """q [T, Hq, D]; k, v [T, Hkv, D] (already normed/roped). Returns [T, Hq*D]."""
        L = self.layers[il]
        kc, vc = self.cache[il]
        T = q.shape[0]
        mask = None
        if L.swa:
            W = self.cfg.window
            # slot j holds the latest position < pos0 that is == j (mod W), if any
            j = torch.arange(W, device=q.device)
            kp = (pos0 - 1) - torch.remainder(pos0 - 1 - j, W)
            K = torch.cat([kc, k.transpose(0, 1).to(kc.dtype)], dim=1)
            V = torch.cat([vc, v.transpose(0, 1).to(vc.dtype)], dim=1)
            kp = torch.cat([kp, pos])
            d = pos[:, None] - kp[None, :]
            mask = (kp[None, :] >= 0) & (d >= 0) & (d < W)
            n = min(T, W)
            slots = pos[T - n:] % W
            kc[:, slots] = k[T - n:].transpose(0, 1).to(kc.dtype)
            vc[:, slots] = v[T - n:].transpose(0, 1).to(vc.dtype)
        else:
            kc[:, pos0:pos0 + T] = k.transpose(0, 1)
            vc[:, pos0:pos0 + T] = v.transpose(0, 1)
            K, V = kc[:, :pos0 + T], vc[:, :pos0 + T]
            mask = torch.arange(pos0 + T, device=q.device)[None, :] <= pos[:, None]
        Hq, D = q.shape[1], q.shape[2]
        Hkv = K.shape[0]
        G = Hq // Hkv
        qh = q.view(T, Hkv, G, D).permute(1, 2, 0, 3).reshape(Hkv, G * T, D)
        s = torch.matmul(qh, K.float().transpose(1, 2)).view(Hkv, G, T, -1)   # scale 1.0
        s = s.masked_fill(~mask, float("-inf"))
        p = torch.softmax(s, dim=-1).view(Hkv, G * T, -1)
        o = torch.matmul(p, V.float())
        return o.view(Hkv, G, T, D).permute(2, 0, 1, 3).reshape(T, Hq * D)

    def _layer(self, il: int, x: torch.Tensor, pos: torch.Tensor, pos0: int) -> torch.Tensor:
        c, L, tp = self.cfg, self.layers[il], self.tp
        T = x.shape[0]
        Hq, Hkv, D = self.n_head_l, L.n_kv_l, L.hd
        h = rms_norm(x, L.attn_norm, c.eps)
        qkv = L.qkv(h)
        q = qkv[:, :Hq * D].view(T, Hq, D)
        k = qkv[:, Hq * D:(Hq + Hkv) * D].view(T, Hkv, D)
        v = qkv[:, (Hq + Hkv) * D:].view(T, Hkv, D) if L.has_v else k
        cos, sin = self.rope_swa if L.swa else self.rope
        cos, sin = cos[pos], sin[pos]
        q = rope_neox(rms_norm(q, L.q_norm, c.eps), cos, sin)
        v = rms_norm(v, None, c.eps)
        k = rope_neox(rms_norm(k, L.k_norm, c.eps), cos, sin)
        a = self._attention(il, q, k, v, pos, pos0)
        a = tp.all_reduce(L.o(a))
        x = x + rms_norm(a, L.post_attn_norm, c.eps)

        h = rms_norm(x, L.ffn_norm, c.eps)
        gu = L.gate_up(h)
        f = F.gelu(gu[:, :L.ff_l], approximate="tanh") * gu[:, L.ff_l:]
        f = tp.all_reduce(L.down(f))
        x = x + rms_norm(f, L.post_ffn_norm, c.eps)
        if L.out_scale is not None:
            x = x * L.out_scale
        return x

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        local = (ids >= self.v0) & (ids < self.v1)
        rows = self.embed.rows_dequant((ids - self.v0).clamp(0, self.v1 - self.v0 - 1))
        x = self.tp.all_reduce(rows * local[:, None])
        return x * math.sqrt(self.cfg.n_embd)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        """Final norm + output head + soft-cap for the rows of x: [M, n_vocab] float32 on every rank."""
        x = rms_norm(x, self.output_norm, self.cfg.eps)
        out = self.tp.all_gather(self.lm_head(x))
        if self.cfg.softcap:
            out = torch.tanh(out / self.cfg.softcap) * self.cfg.softcap
        return out

    @torch.inference_mode()
    def forward(self, tokens: list[int], chunk: int = 512, all_logits: bool = False) -> torch.Tensor:
        """Append tokens to the context; return the logits of the last token
        ([n_vocab]) or of every token ([len(tokens), n_vocab])."""
        dev = self.tp.device
        if self.n_past + len(tokens) > self.max_ctx:
            raise ValueError(f"context full ({self.n_past} + {len(tokens)} > {self.max_ctx})")
        if len(tokens) == 1 and not all_logits and self.fast_decode:
            return self.decode(tokens[0])
        outs = []
        for s in range(0, len(tokens), chunk):
            part = tokens[s:s + chunk]
            pos0 = self.n_past
            ids = torch.tensor(part, dtype=torch.long, device=dev)
            pos = torch.arange(pos0, pos0 + len(part), dtype=torch.long, device=dev)
            x = self.embed_tokens(ids)
            for il in range(self.cfg.n_layer):
                x = self._layer(il, x, pos, pos0)
            self.n_past += len(part)
            if self.hidden_hook is not None:      # C11: one call per piece, every row normed
                self.hidden_hook(part, rms_norm(x, self.output_norm, self.cfg.eps), pos0)
            if all_logits:
                outs.append(self.logits(x))
        self.last_hidden = rms_norm(x[-1:], self.output_norm, self.cfg.eps)   # C11: [1, D]
        if all_logits:
            return torch.cat(outs)
        return self.logits(x[-1:])[0]

    # ---- decode (T == 1) path: fused Triton kernels, optional XPUGraph ----
    def _init_decode(self):
        c, dev = self.cfg, self.tp.device
        # tok, pos, sliding-window slot, keys visible in sliding / full layers
        self._host = backend.pin(torch.zeros(5, dtype=torch.long))
        self._dbuf = torch.zeros(5, dtype=torch.long, device=dev)
        self._split_swa = 128
        self._nsp_swa = triton.cdiv(c.window, self._split_swa)
        self._split_full = max(256, triton.cdiv(triton.cdiv(self.max_ctx, 64), 16) * 16)
        self._nsp_full = triton.cdiv(self.max_ctx, self._split_full)
        self._graph = None
        self._graph_out = None
        self._graph_hidden = None      # the static [1, D] of C11 the replay writes (see below)

    # ---- verify (2 <= T <= spec_max) path: same fused kernels, T rows (C11) ----
    def _init_verify(self):
        """Buffers for `verify`: the T token ids and the position of row 0 live in device
        tensors so a step stays capturable, and each distinct cache layout (ring / full)
        has one `key_pos` table and one `n_len` shared by the layers that use it."""
        c, dev, T = self.cfg, self.tp.device, self.spec_max
        self._vhost = backend.pin(torch.zeros(1 + T, dtype=torch.long))
        self._vbuf = torch.zeros(1 + T, dtype=torch.long, device=dev)      # pos0, tokens
        self._varange = torch.arange(T, device=dev)
        # distinct (n_slots, window) layouts, in layer order
        self._vlay, self._vlays = [], []
        for L in self.layers:
            key = (c.window, c.window) if L.swa else (self.max_ctx, 0)
            if key not in self._vlays:
                self._vlays.append(key)
            self._vlay.append(self._vlays.index(key))
        ncfg = len(self._vlays)
        self._v32host = backend.pin(torch.zeros(1 + ncfg, dtype=torch.int32))
        self._v32 = torch.zeros(1 + ncfg, dtype=torch.int32, device=dev)   # pos0, n_len per layout
        self._vkey = [torch.zeros(n, dtype=torch.int32, device=dev) for n, _ in self._vlays]
        # the slot index of every layout, static: `_fill_vtables` recomputes the tables from
        # `pos0` on the device (never from the host), so a captured step rebuilds them at
        # every replay (S32)
        self._vkj = [torch.arange(n, dtype=torch.int32, device=dev) for n, _ in self._vlays]
        self._vgraphs: dict = {}       # T -> XPUGraph, captured on the first verify of that T
        self._vgraph_out: dict = {}    # T -> the static [T, n_vocab] the replay writes
        # T -> the static [T, D] of C11 the same replay writes: a reference has to live as
        # long as the graph (see `_vgraph_out` above and `verify`, S32)
        self._vgraph_hidden: dict = {}
        self._sgather = False          # the widest verify gather taken? (see `_capture`)
        self._vsplt = [self._split_swa if w else self._split_full for _, w in self._vlays]
        self._vws: dict = {}
        self._vnew_k, self._vnew_v, self._vsav_k, self._vsav_v = [], [], [], []
        for L in self.layers:
            # the rows the write would put in the cache, and the rows it overwrites
            # (saved for `rollback`, in cache layout [Hkv, T, D] like cache[:, slots]);
            # spec_max (8) < window (1024), so no two rows of a block share a slot
            self._vnew_k.append(torch.zeros(T, L.n_kv_l, L.hd, dtype=self.kv_dtype, device=dev))
            self._vnew_v.append(torch.zeros(T, L.n_kv_l, L.hd, dtype=self.kv_dtype, device=dev))
            self._vsav_k.append(torch.zeros(L.n_kv_l, T, L.hd, dtype=self.kv_dtype, device=dev))
            self._vsav_v.append(torch.zeros(L.n_kv_l, T, L.hd, dtype=self.kv_dtype, device=dev))

    def _decode_body(self) -> torch.Tensor:
        c, tp, eps = self.cfg, self.tp, self.cfg.eps
        b = self._dbuf
        tok, pos, slot, n_swa, n_full = b[0:1], b[1:2], b[2:3], b[3:4], b[4:5]
        x = self.embed_tokens(tok)
        h = K.rms_norm(x, self.layers[0].attn_norm, eps)
        Hq = self.n_head_l
        for il, L in enumerate(self.layers):
            kc, vc = self.cache[il]
            Hkv, D = L.n_kv_l, L.hd
            qkv = L.qkv(h)
            cos, sin = self.rope_swa if L.swa else self.rope
            q = K.norm_rope(qkv[:, :Hq * D].view(1, Hq, D), L.q_norm, eps, cos, sin, pos)
            kv_slot = slot if L.swa else pos
            k_view = qkv[:, Hq * D:(Hq + Hkv) * D].view(1, Hkv, D)
            v_view = qkv[:, (Hq + Hkv) * D:].view(1, Hkv, D) if L.has_v else k_view
            K.norm_rope(k_view, L.k_norm, eps, cos, sin, pos, out=kc, slot=kv_slot)
            K.norm_rope(v_view, None, eps, out=vc, slot=kv_slot)
            if L.swa:
                a = K.attn_decode(q.view(Hq, D), kc, vc, n_swa, self._nsp_swa, self._split_swa)
            else:
                a = K.attn_decode(q.view(Hq, D), kc, vc, n_full, self._nsp_full, self._split_full)
            o = tp.all_reduce(L.o(a.view(1, Hq * D)))
            x, h = K.add_norm(x, o, L.post_attn_norm, eps, w2=L.ffn_norm)
            f = K.gelu_mul(L.gate_up(h))
            d = tp.all_reduce(L.down(f))
            w_next = self.layers[il + 1].attn_norm if il + 1 < c.n_layer else self.output_norm
            x, h = K.add_norm(x, d, L.post_ffn_norm, eps, scale=L.out_scale, w2=w_next)
        self.last_hidden = h        # C11: [1, D] after the final norm (static with a graph)
        out = tp.all_gather(self.lm_head(h))
        if c.softcap:
            out = torch.tanh(out / c.softcap) * c.softcap
        return out

    def decode(self, token: int) -> torch.Tensor:
        """One generated token: logits [n_vocab]. With use_graph the step is captured
        on the first call and replayed afterwards (the result is overwritten by the next call)."""
        W, pos = self.cfg.window, self.n_past
        h = self._host
        h[0], h[1], h[2], h[3], h[4] = token, pos, pos % W, min(pos + 1, W), pos + 1
        self._dbuf.copy_(h)
        if not self.use_graph:
            out = self._decode_body()
        else:
            if self._graph is None:
                self._capture()
            self._graph.replay()
            out = self._graph_out
            self.last_hidden = self._graph_hidden      # C11: this graph's own rows (see `_capture`)
        self.n_past += 1
        if self.hidden_hook is not None:          # C11: the single token just added
            self.hidden_hook([token], self.last_hidden, pos)
        return out[0]

    # ---- verify: T rows in one pass, `forward` for a speculative block (C11) ----
    def _fill_vtables(self) -> None:
        """The `key_pos` tables and the `n_len` scalars of every layout, from the `pos0`
        sitting in `_v32`: the arithmetic of `K.kv_key_pos`, but reading a device tensor and
        writing in place, so the captured step rebuilds them at every replay (3.4: nothing
        inside a graph may read the host). Same values, same int32, every rank."""
        pos0 = self._v32[0:1]                         # int32 [1]: the position of row 0
        for ci, (n_slots, window) in enumerate(self._vlays):
            self._v32[1 + ci:2 + ci].copy_(pos0).clamp_(max=n_slots)   # only written rows
            kp, j = self._vkey[ci], self._vkj[ci]
            if window:      # ring: slot j holds the latest position == j (mod window)
                kp.copy_(pos0).sub_(1).sub_(j).remainder_(window).mul_(-1).add_(pos0).sub_(1)
                kp.masked_fill_(kp < 0, -1)           # slot never written yet
            else:           # full cache: slot j is position j
                kp.copy_(j).masked_fill_(j >= pos0, -1)

    def _verify_body(self) -> torch.Tensor:
        """One pass over the T rows in `self._vbuf`: the same fused kernels as
        `_decode_body`, with `attn_verify` reading the cache and the T new rows from a
        side buffer (the cache is only written after attention, 3.7). Everything it needs
        from the step (ids, `pos0`, the tables it derives) is read from static device
        tensors, so the whole pass is one graph (S32)."""
        c, tp, eps, T = self.cfg, self.tp, self.cfg.eps, self._vT
        self._fill_vtables()
        pos = self._vbuf[0] + self._varange[:T]                    # row i sits at pos0 + i
        x = self.embed_tokens(self._vbuf[1:1 + T])
        h = K.rms_norm(x, self.layers[0].attn_norm, eps)
        Hq = self.n_head_l
        for il, L in enumerate(self.layers):
            kc, vc = self.cache[il]
            Hkv, D = L.n_kv_l, L.hd
            ci = self._vlay[il]
            n_slots, window = self._vlays[ci]
            qkv = L.qkv.gemm(h)
            cos, sin = self.rope_swa if L.swa else self.rope
            q = K.norm_rope(qkv[:, :Hq * D].view(T, Hq, D), L.q_norm, eps, cos, sin, pos)
            kn = self._vnew_k[il][:T]
            k_view = qkv[:, Hq * D:(Hq + Hkv) * D].view(T, Hkv, D)
            v_view = qkv[:, (Hq + Hkv) * D:].view(T, Hkv, D) if L.has_v else k_view
            K.norm_rope(k_view, L.k_norm, eps, cos, sin, pos, out=kn)
            # where attn_v is absent V is the plain RMSNorm of the *raw* K projection:
            # no weight, no RoPE, so it is not the K row and cannot share its buffer
            vn = self._vnew_v[il][:T]
            K.norm_rope(v_view, None, eps, out=vn)
            slots = spec_slots(pos, window)
            if window:            # the ring is about to lose these rows: keep them (3.7)
                self._vsav_k[il][:, :T].copy_(kc[:, slots])
                self._vsav_v[il][:, :T].copy_(vc[:, slots])
            split = self._vsplt[ci]
            nsp = triton.cdiv(n_slots, split)
            ws = self._vws.get((T, nsp, D))
            if ws is None:
                self._vws[(T, nsp, D)] = ws = (torch.empty(T * Hq * nsp, device=tp.device),
                                               torch.empty(T * Hq * nsp, device=tp.device),
                                               torch.empty(T * Hq * nsp * D, device=tp.device))
            a = K.attn_verify(q, kc, vc, kn, vn, self._vkey[ci], self._v32[0:1],
                              self._v32[1 + ci:2 + ci], window, nsp, split, ws=ws)
            kc[:, slots] = kn.transpose(0, 1)
            vc[:, slots] = vn.transpose(0, 1)
            o = tp.all_reduce(L.o.gemm(a.view(T, Hq * D)))
            x, h = K.add_norm(x, o, L.post_attn_norm, eps, w2=L.ffn_norm)
            f = K.gelu_mul(L.gate_up.gemm(h))
            d = tp.all_reduce(L.down.gemm(f))
            w_next = self.layers[il + 1].attn_norm if il + 1 < c.n_layer else self.output_norm
            x, h = K.add_norm(x, d, L.post_ffn_norm, eps, scale=L.out_scale, w2=w_next)
        self.last_hidden = h        # C11: [T, D] after the final norm, every row of the verify
        out = tp.all_gather(self.lm_head.gemm(h))
        if c.softcap:
            out = torch.tanh(out / c.softcap) * c.softcap
        return out

    def _pick_verify_graph(self, T: int, pos0: int) -> int | None:
        """The width of the graph that runs a block of `T` rows (S32): the smallest captured
        one that is wide enough, or None to run the body eager (`use_graph` off, a block
        wider than every graph, or a graph whose extra rows would pass `max_ctx` -- a full
        layer writes at the absolute slot, so those rows would land outside the cache).

        Only host-side values decide (T, n_past, the class options), so both ranks of a
        tensor-parallel run choose the same path and call the same collectives (3.4)."""
        if not self.use_graph:
            return None
        cand = [t for t in self.verify_graph_ts
                if T <= t <= self.spec_max and t <= self.cfg.window
                and pos0 + t <= self.max_ctx]
        return min(cand) if cand else None

    @torch.inference_mode()
    def verify(self, tokens: list[int]) -> torch.Tensor:
        """C11: append 2..spec_max tokens like `forward`, one kernel pass, and return the
        logits after each of them ([T, n_vocab] float32, equal on every rank; a static
        buffer once the step is captured). The rows the block overwrote are saved, so
        `rollback` can put the context back.

        With `use_graph` the pass runs as one of the captured graphs (S32): a proposal
        shorter than the graph's width is completed with the last token, and the padding
        counts as rejected -- `C14` reads rows `0..T-1` only and rolls back to the last
        token the model confirmed, so the extra rows never reach the text and `rollback`
        gives the cache rows they wrote back."""
        T = len(tokens)
        if not 2 <= T <= self.spec_max:
            raise ValueError(f"verify needs 2..{self.spec_max} tokens, got {T}")
        if T > self.cfg.window:
            raise ValueError(f"a verify of {T} rows needs window >= {T} (one row per slot)")
        if self.n_past + T > self.max_ctx:
            raise ValueError(f"context full ({self.n_past} + {T} > {self.max_ctx})")
        pos0 = self.n_past
        tg = self._pick_verify_graph(T, pos0)
        rows = list(tokens) if tg is None or tg == T else \
            list(tokens) + [tokens[-1]] * (tg - T)      # padding: any token, always rejected
        n_rows = len(rows)
        h = self._vhost
        h[0] = pos0
        for i, t in enumerate(rows):
            h[1 + i] = t
        self._vbuf.copy_(h)
        self._v32host[0] = pos0                  # the tables themselves are device-side now
        self._v32.copy_(self._v32host)
        self._vT = n_rows
        if tg is None:
            out = self._verify_body()
        else:
            if tg not in self._vgraphs:
                self._capture_verify(tg)         # lazy: the first step of this width pays
            self._vgraphs[tg].replay()
            out = self._vgraph_out[tg]
            # C11: a replay runs no Python, so this is where the graph's own rows become
            # `last_hidden` -- pointing at the one captured last is what S32-1 caught
            self.last_hidden = self._vgraph_hidden[tg]
        if n_rows > T:                           # the padding is not part of the block
            out = out[:T]
            self.last_hidden = self.last_hidden[:T]      # C11: the rows of the verify only
        self.n_past += n_rows
        self._vmark = (pos0, n_rows)
        # no hidden_hook here (C11): after a rollback only the kept rows are real, and the
        # drafter resyncs itself with accept()
        return out

    @torch.inference_mode()
    def rollback(self, n: int) -> None:
        """C11: bring the context back to `n` tokens, right after a `verify` that started at
        `pos0` and wrote T rows (so `pos0 + 1 <= n <= pos0 + T`). Sliding layers get their
        saved rows back for the rejected positions -- a ring slot is read again by every later
        position, so a rejected row would otherwise be read as the position it overwrote (3.7).
        Full layers need nothing: a row past `n_past` is never read. `n == n_past` does nothing."""
        mark = self._vmark
        if mark is None:
            raise ValueError("rollback is only allowed right after verify")
        pos0, T = mark
        if self.n_past != pos0 + T:
            self._vmark = None
            raise ValueError("rollback is only allowed right after verify, before any other step")
        if not pos0 + 1 <= n <= pos0 + T:
            raise ValueError(f"rollback needs {pos0 + 1} <= n <= {pos0 + T}, got {n}")
        self._vmark = None
        if n < pos0 + T:                # rows of positions >= n were rejected
            ranges = ring_restore(pos0, n - pos0, T, self.cfg.window)
            for il, L in enumerate(self.layers):
                if not L.swa:
                    continue
                kc, vc = self.cache[il]
                for a, b, s in ranges:
                    kc[:, a:b] = self._vsav_k[il][:, s:s + b - a]
                    vc[:, a:b] = self._vsav_v[il][:, s:s + b - a]
        self.n_past = n

    # ---- captured verify (S32): one graph per width in `verify_graph_ts` ----
    def _verify_slots(self, pos0: int, T: int):
        """The cache rows a `verify` of `T` rows starting at `pos0` writes, per layout: the
        ring slots of a sliding layer, the absolute positions of a full one -- the same
        `spec_slots` the body uses, so a capture can put back what its warm-up touched."""
        pos = torch.arange(pos0, pos0 + T, dtype=torch.long, device=self.tp.device)
        return [spec_slots(pos, w) if w else pos for _, w in self._vlays]

    def _verify_save(self, T: int):
        """A copy of the cache rows a `verify` of `T` rows at the current `n_past` would
        overwrite, with the slots they came from (3.6: a warm-up runs real steps, so the
        state it moves has to be saved before it and given back after)."""
        slots = self._verify_slots(self.n_past, T)
        rows = [(il, self.cache[il][0][:, slots[self._vlay[il]]].clone(),
                 self.cache[il][1][:, slots[self._vlay[il]]].clone())
                for il in range(len(self.layers))]
        return slots, rows

    def _verify_restore(self, state) -> None:
        slots, rows = state
        for il, sk, sv in rows:
            kc, vc = self.cache[il]
            kc[:, slots[self._vlay[il]]] = sk
            vc[:, slots[self._vlay[il]]] = sv

    def _prewarm_spec_gather(self) -> None:
        """One all-gather the size of the widest block `verify` can ever send, taken before
        the first graph of the process is captured (once, from `_capture` and
        `_capture_verify`).

        `parallel.TP` keeps one persistent buffer per purpose and dtype exactly because
        oneCCL must not see a new address per message — and `_buf` hands out a **new**
        tensor when a bigger message arrives (parallel.py). A captured graph records the
        address it was captured with, so a buffer that grows later leaves every graph
        captured before it reading memory that is gone. The widest message of this model is
        the head gather of a `spec_max`-wide block: `decode` and a block up to 4 rows stay
        under the `1 << 20` floor the buffer starts at (n_vocab/world rows each), so today
        nothing grows — but `--spec-k spec_max-1` (S33) sends 8-row blocks long after the
        T = 2, 3 graphs exist. Taking the size here, once, is what makes the graphs
        permanent. Both ranks reach it from the same host-side decision (3.4)."""
        if self.tp.world < 2 or self._sgather:
            return
        self._sgather = True
        self.tp.all_gather(torch.zeros(self.spec_max, self.v1 - self.v0,
                                       dtype=torch.float32, device=self.tp.device))

    def _capture_verify(self, T: int) -> None:
        """Capture the `verify` step of `T` rows (S32), the way `_capture` does the decode
        one: warm-up on a side stream first (Triton compile/autotune for this `T`, the
        allocator pools, the `attn_verify` workspaces of `(T, nsp, D)`, which the graph then
        keeps using as static buffers), then the capture itself.

        The warm-up runs two real steps, so the cache rows they write are saved and given
        back afterwards: the step that triggered the capture must see the state it left.
        `n_past` and `_vmark` are not moved by the body, and the tables and the ring save are
        rewritten by the replay, so nothing else needs restoring."""
        self._prewarm_spec_gather()      # the transport must be final before a capture
        dev, T0 = self.tp.device, self._vT
        state = self._verify_save(T)
        s = torch.xpu.Stream(dev)
        s.wait_stream(torch.xpu.current_stream(dev))
        self._vT = T
        with torch.xpu.stream(s):
            for _ in range(2):
                self._verify_body()
        torch.xpu.current_stream(dev).wait_stream(s)
        backend.synchronize(dev)
        g = torch.xpu.XPUGraph()
        with torch.xpu.graph(g):
            out = self._verify_body()
        self._verify_restore(state)
        self._vT = T0
        self._vgraphs[T] = g
        self._vgraph_out[T] = out
        # the hidden rows this graph writes, pinned for the same reason `_vgraph_out` is (see
        # `_capture`): with two widths captured, `self.last_hidden` alone would hold only the
        # last one captured, and a replay of the other would leave it reading a freed block
        self._vgraph_hidden[T] = self.last_hidden

    def _capture(self):
        self._prewarm_spec_gather()      # the decode graph may be the first one captured
        dev = self.tp.device
        s = torch.xpu.Stream(dev)
        s.wait_stream(torch.xpu.current_stream(dev))
        with torch.xpu.stream(s):          # warm-up: Triton compile/autotune, allocator pools
            for _ in range(2):
                self._decode_body()
        torch.xpu.current_stream(dev).wait_stream(s)
        backend.synchronize(dev)
        g = torch.xpu.XPUGraph()
        with torch.xpu.graph(g):
            self._graph_out = self._decode_body()
        # Python runs while a capture is recorded, so `self.last_hidden` is now a tensor of the
        # graph's pool: the address the replay will write. It stays *the graph's* only as long
        # as something holds it -- the block goes back to the pool the moment the reference is
        # dropped (any eager body overwrites the attribute), and the next replay would then
        # write into memory the allocator handed to somebody else. `_graph_out` has always been
        # pinned here; the hidden rows were not, and job S32-1 read them back stale through
        # `verify` (rows bit-exact, `last_hidden` off by ~1e2: the pointer was the bug, not the
        # arithmetic). One reference per graph, for as long as the graph lives.
        self._graph_hidden = self.last_hidden
        self._graph = g
