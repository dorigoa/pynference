"""The Gemma 4 MTP drafter (GGUF arch "gemma4-assistant", plan S33).

`gemma4-assistant` is a 4-block nextn head bolted onto `gemma4`: one step takes the
token the target has just produced plus the target's post-norm hidden state and
returns the logits of the *next* token and the hidden state for the step after that
(`step`). It has no K/V of its own (`attention.shared_kv_layers == block_count`): it
reads the target's cache instead, from its last sliding-window layer for its own
window layers and from its last full layer for the full one (llama.cpp
`build_attn_inp_kv_iswa`, plan 3.7). Because of that the drafter writes nothing to
the cache and needs no rollback: the target's `rollback` is what moves it back.

Follows llama.cpp `src/models/gemma4-assistant.cpp` (the map of every op, with the
tensor names and the line numbers, is in `docs/plans/pynference/reports/S33-map.md`):

- input `concat(x, h)` with `x` = the target's embedding of the token -- already
  scaled by `sqrt(n_embd)` by `Gemma4.embed_tokens` -- and `h` *not* scaled, through
  `nextn.pre_projection` (10752 -> 1024);
- per layer: `attn_norm` -> `attn_q` (this rank's heads only) -> per-head `attn_q_norm`
  -> RoPE -> attention with scale 1.0 over the target's cache -> `attn_output`
  (this rank's columns) -> `all_reduce` -> `post_attention_norm` on the residual ->
  `ffn_norm` -> GELU-tanh gated FFN -> `post_ffw_norm` -> residual -> `layer_output_scale`;
- `output_norm` gives `z`: the logits come from the **drafter's** `token_embd` with no
  soft-capping (the target has 30, this file has no `final_logit_softcapping`), and
  the hidden state handed to the next step is `nextn.post_projection @ z` (1024 -> 5376),
  i.e. the *same* normalized `z`, before the head.

Tensor split (3.4, plan 3.7): only the attention heads are split -- rows of `attn_q`
and columns of `attn_output` over `tp.split(n_head * head_dim)`, the same split the
target uses, so each rank's query heads are exactly the ones reading its own KV. The
projections, the FFN and the norms are replicated on both ranks (the whole file is
0.46 GiB, so copying it costs nothing worth a collective); the output head is split by
vocabulary like the target's, and `all_gather` gives both ranks the same logits, which
is what keeps their greedy choices equal.

Two paths run that arithmetic (plan S34 step 2). `_step_torch` is the plain-torch one
of S33, and stays the reference: it is what the CPU tests run and what a machine
without Triton kernels gets. `_step_fast` runs the same numbers through the fused
kernels the target's decode uses (`K.rms_norm`/`K.norm_rope`/`K.add_norm`/`K.gelu_mul`
plus the stacked `gate_up`), reads everything from static device buffers, and can be
captured as one XPUGraph the way `Gemma4._capture` captures a decode step -- job
S34-1 measured the step at 5,8 ms for a hidden of 1024, identical at prefill 128 and
512, i.e. launch-bound: ~25 launches of a few microseconds are the cost, so the graph
is what actually buys the time and the fused kernels are what make it capturable.
"""
from __future__ import annotations

import os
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
from .gemma4 import Gemma4, rms_norm, rope_neox, rope_table


@dataclass
class Gemma4MTPConfig:
    n_layer: int
    n_embd: int            # hidden of the drafter (1024)
    n_embd_out: int        # hidden of the target (5376)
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
    n_vocab: int

    @classmethod
    def from_gguf(cls, g: GGUFFile) -> "Gemma4MTPConfig":
        n_layer = int(g.get("block_count"))

        def per_layer(v):
            return [int(x) for x in v] if hasattr(v, "__len__") else [int(v)] * n_layer

        return cls(
            n_layer=n_layer,
            n_embd=int(g.get("embedding_length")),
            n_embd_out=int(g.get("embedding_length_out")),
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
            n_vocab=int(g.tensors["token_embd.weight"].shape[1]),
        )


class _Layer:
    pass


class Gemma4MTP:
    """One `gemma4-assistant` head attached to a loaded `Gemma4` target."""

    def __init__(self, g_mtp: GGUFFile, target: Gemma4, tp: TP | None = None):
        self.g, self.target = g_mtp, target
        self.tp = target.tp if tp is None else tp
        c, tc, dev = self.cfg, target.cfg, self.tp.device

        if int(g_mtp.get("attention.shared_kv_layers", 0) or 0) != c.n_layer:
            raise NotImplementedError(
                "only the all-shared-KV gemma4-assistant is supported: a drafter with its "
                f"own K/V ({c.n_layer - int(g_mtp.get('attention.shared_kv_layers', 0) or 0)} "
                "layers of it) needs its own cache and rollback")
        own = [n for n in g_mtp.tensors if n.endswith(".attn_k.weight") or n.endswith(".attn_v.weight")]
        if own:
            raise NotImplementedError(f"drafter K/V projections not supported: {own[:2]}")
        if c.n_embd_out != tc.n_embd:
            raise ValueError(f"drafter feeds a target of {c.n_embd_out} hidden, this one is {tc.n_embd}")
        if c.n_vocab != tc.n_vocab:
            raise ValueError(f"drafter vocab {c.n_vocab} != target vocab {tc.n_vocab}")
        if c.n_head != tc.n_head:
            raise ValueError(f"drafter has {c.n_head} query heads, the target {tc.n_head}: the "
                             "query-to-KV head map (and with it the KV this model reads) would differ")
        if c.n_head % self.tp.world:
            raise ValueError(f"heads not divisible by {self.tp.world} GPUs")
        if c.window != tc.window:
            raise ValueError(f"drafter window {c.window} != target window {tc.window}: the ring it "
                             "reads is the target's, so the visible positions would not line up")
        for il in range(c.n_layer):          # the drafter rotates every dim of the head, like the target
            hd = c.head_dim_swa if c.is_swa[il] else c.head_dim
            rot = c.n_rot_swa if c.is_swa[il] else c.n_rot
            if rot != hd:
                raise NotImplementedError(f"drafter layer {il}: rope {rot} of a head of {hd} not supported")

        self.n_head_l = c.n_head // self.tp.world
        self.v0, self.v1 = target.v0, target.v1     # the target's vocabulary rows, for the tied head
        self.lm_head = self._linear("token_embd.weight", rows=(self.v0, self.v1))
        self.pre = self._linear("nextn.pre_projection.weight")
        self.post = self._linear("nextn.post_projection.weight")
        self.output_norm = self._f32("output_norm.weight")
        if int(g_mtp.tensors["nextn.pre_projection.weight"].shape[0]) != 2 * c.n_embd_out:
            raise ValueError("pre_projection does not take concat(token embedding, target hidden), "
                             f"both {c.n_embd_out}: {g_mtp.tensors['nextn.pre_projection.weight'].shape[0]} "
                             f"inputs, expected {2 * c.n_embd_out}")
        if tuple(g_mtp.tensors["nextn.post_projection.weight"].shape) != (c.n_embd, c.n_embd_out):
            raise ValueError("post_projection does not turn the drafter's normalized output of "
                             f"{c.n_embd} into a target hidden of {c.n_embd_out}: "
                             f"{tuple(g_mtp.tensors['nextn.post_projection.weight'].shape)}")

        factors = self._freqs("rope_freqs.weight")      # this file has its own (F32, 256)
        self.max_pos = target.max_ctx
        self.rope = rope_table(c.n_rot, c.rope_base, factors, self.max_pos, dev)
        self.rope_swa = rope_table(c.n_rot_swa, c.rope_base_swa, None, self.max_pos, dev)

        # The drafter's KV lives in the target: its window layers read the target's last
        # sliding layer, the full one its last full layer (llama.cpp build_attn_inp_kv_iswa).
        last_swa = max(i for i, s in enumerate(tc.is_swa) if s)
        last_full = max(i for i, s in enumerate(tc.is_swa) if not s)
        self.layers = []
        for il in range(c.n_layer):
            L = _Layer()
            L.swa, L.il = c.is_swa[il], il
            L.hd = c.head_dim_swa if L.swa else c.head_dim
            L.kv = last_swa if L.swa else last_full
            L.n_ff = c.n_ff[il]
            if c.n_head_kv[il] != tc.n_head_kv[L.kv]:
                raise ValueError(f"drafter layer {il} has {c.n_head_kv[il]} KV heads, target layer "
                                 f"{L.kv} (whose cache is read) has {tc.n_head_kv[L.kv]}")
            kc, vc = target.cache[L.kv]
            if kc.shape[2] != L.hd:
                raise ValueError(f"drafter layer {il} (head {L.hd}) would read target layer {L.kv} "
                                 f"with head {kc.shape[2]}")
            if kc.shape[0] != tc.n_head_kv[L.kv] // self.tp.world or vc.shape != kc.shape:
                raise ValueError(f"target layer {L.kv} holds {kc.shape[0]} KV heads for this rank, "
                                 f"expected {tc.n_head_kv[L.kv] // self.tp.world}")
            qr = self.tp.split(c.n_head * L.hd)
            L.q = self._linear(f"blk.{il}.attn_q.weight", rows=qr)
            L.o = self._linear(f"blk.{il}.attn_output.weight", cols=qr)
            # gate and up stacked: `K.gelu_mul` takes the one tensor the fused FFN wants
            # (the target's `_load_layer` does the same), and the step reads the weights once
            L.gate_up = self._linear_stack([f"blk.{il}.ffn_gate.weight", f"blk.{il}.ffn_up.weight"])
            L.down = self._linear(f"blk.{il}.ffn_down.weight")
            L.attn_norm = self._f32(f"blk.{il}.attn_norm.weight")
            L.q_norm = self._f32(f"blk.{il}.attn_q_norm.weight")
            L.post_attn_norm = self._f32(f"blk.{il}.post_attention_norm.weight")
            L.ffn_norm = self._f32(f"blk.{il}.ffn_norm.weight")
            L.post_ffn_norm = self._f32(f"blk.{il}.post_ffw_norm.weight")
            L.out_scale = self._f32(f"blk.{il}.layer_output_scale.weight")
            n_q = c.n_head * L.hd
            if (int(self.g.tensors[f"blk.{il}.attn_q.weight"].shape[1]) != n_q
                    or int(self.g.tensors[f"blk.{il}.attn_output.weight"].shape[0]) != n_q):
                raise ValueError(f"drafter layer {il}: query/output widths do not add up to "
                                 f"{n_q} = {c.n_head} heads of {L.hd}")
            self.layers.append(L)

        # the fast step (S34 step 2): `fast` None = the fused kernels wherever Triton runs,
        # `use_graph` captures the step the way the target captures its decode step. The
        # buffers are allocated by `_init_fast`, lazily, so a head built against a fake
        # target (the CPU tests) or driven with `fast = False` allocates no device memory.
        self.fast: bool | None = None
        self.use_graph = True
        self.graph_error: str | None = None
        self._fready = False
        self._fgraph = None
        self._fgraph_out = None      # the two static tensors the replay writes: pinned, for
        self._fgraph_h = None        # the reason `Gemma4._capture` gives for `_graph_hidden`

    @property
    def cfg(self) -> Gemma4MTPConfig:
        if not hasattr(self, "_cfg"):
            self._cfg = Gemma4MTPConfig.from_gguf(self.g)
        return self._cfg

    # ---- loading ----
    def _f32(self, name: str) -> torch.Tensor:
        t = self.g.tensors[name]
        if t.type != "F32":
            raise NotImplementedError(f"{name}: {t.type} weights not supported (F32 expected)")
        return torch.from_numpy(np.array(self.g.raw(name).view(np.float32))).to(self.tp.device)

    def _freqs(self, name: str) -> np.ndarray | None:
        if name not in self.g.tensors:
            return None
        return np.array(self.g.raw(name).view(np.float32))

    def _linear(self, name: str, rows=None, cols=None):
        """The dense weight [N, K] of this file; `rows=(r0, r1)` keeps output
        rows, `cols=(c0, c1)` input columns (the same block arithmetic
        `Gemma4._qlinear` uses). Q8_0 only on XPU (today); on MPS the native
        type of the tensor (C18)."""
        t = self.g.tensors[name]
        mps = self.tp.device.type == "mps"
        if not mps and t.type != "Q8_0":
            raise NotImplementedError(f"{name}: {t.type} weights not supported yet (Q8_0 only)")
        K, N = t.shape
        r0, r1 = rows if rows else (0, N)
        raw = self.g.rows(name, r0, r1)
        if cols:
            ty = TYPES[t.type]
            raw = raw[:, cols[0] // ty.block * ty.block_bytes:
                         cols[1] // ty.block * ty.block_bytes]
            K = cols[1] - cols[0]
        if mps:
            from ..mps import quant as mq
            return mq.make_dense(t.type, raw, raw.shape[0], K, self.tp.device)
        return QLinear.from_q8_0(raw, raw.shape[0], raw.shape[1] // 34 * 32, self.tp.device)

    def _linear_stack(self, names: list[str]):
        """Two [N, K] weights of the same shape stacked on the output rows into one [2N, K]
        weight (`ffn_gate` + `ffn_up` for `K.gelu_mul`), as `Gemma4._stack_rows` does for
        the target. A GGUF block covers whole columns of one row, so raw blocks of two
        same-type matrices of the same `K` concatenate along the rows as they are
        (S34 step 2); on MPS mixed qtypes become an MStacked."""
        mps = self.tp.device.type == "mps"
        parts = []
        for name in names:
            t = self.g.tensors[name]
            if not mps and t.type != "Q8_0":
                raise NotImplementedError(f"{name}: {t.type} weights not supported yet (Q8_0 only)")
            n_out = int(t.shape[1])
            parts.append((t.type, self.g.rows(name, 0, n_out)))
        if mps:
            from ..mps import quant as mq
            return mq.make_dense_parts(parts, t.shape[0], self.tp.device)
        raw = np.concatenate([p[1] for p in parts], axis=0)
        return QLinear.from_q8_0(raw, raw.shape[0], raw.shape[1] // 34 * 32, self.tp.device)

    # ---- the step ----
    def _attention(self, L, q: torch.Tensor, pos: int) -> torch.Tensor:
        """q [1, n_head_l, hd], already normed and roped; K/V are the target's cache rows of
        the positions a step at `pos` may see: 0..n_past-1, and for a window layer only the
        last `window` of them (plan 3.7). The cache is fp16, already normed and roped by the
        target, and holds only this rank's KV heads. Nothing is written. `step` checks the two
        `n_past` preconditions, so this path and the fused one share them."""
        kc, vc = self.target.cache[L.kv]
        n = self.target.n_past
        Hq, hd = q.shape[1], q.shape[2]
        Hkv = kc.shape[0]
        if Hq % Hkv:
            raise ValueError(f"{Hq} query heads cannot share {Hkv} KV heads")
        if L.swa:
            W = kc.shape[1]
            j = torch.arange(W, device=q.device)
            kp = (n - 1) - torch.remainder(n - 1 - j, W)      # latest position <= n-1 in slot j
            vis = (kp >= 0) & (kp > pos - self.cfg.window)
            if not bool(vis.any()):
                raise ValueError("no KV in the drafter's window")
            k, v = kc[:, vis], vc[:, vis]
        else:
            k, v = kc[:, :n], vc[:, :n]
        G = Hq // Hkv
        qh = q.view(Hkv, G, hd)
        s = torch.matmul(qh, k.float().transpose(1, 2))       # scale 1.0, like the target
        p = torch.softmax(s, dim=-1)
        o = torch.matmul(p, v.float())
        return o.reshape(1, Hq * hd)

    @torch.inference_mode()
    def step(self, token, h: torch.Tensor, pos: int) -> tuple[torch.Tensor, torch.Tensor]:
        """One draft step: the last token of the real context (`token`) and the target's
        post-norm hidden state of that token (`h` [1, n_embd_out], or [n_embd_out]), seen at
        position `pos` -- the position of the token this step proposes, which every proposal
        of a cycle shares (plan 3.7).

        `token` is an int or a device tensor holding one: `MTPDrafter` chains the steps of a
        cycle by handing each step the previous step's `argmax` as it stands on the device,
        which is what keeps a `k`-step chain off the host (S34 step 2).

        Returns `(logit, h_next)`: `logit` [n_vocab] float32, equal on every rank, with no
        soft-capping, and `h_next` [1, n_embd_out], the hidden state to feed the next step.
        With a captured step both are the graph's static buffers: the next step reads `h_next`
        before it runs, so nothing has to be cloned between two steps, but a caller that keeps
        either one across a step has to copy it (C11's rule for these buffers)."""
        c = self.cfg
        if h.dim() == 1:
            h = h[None]
        if h.shape[-1] != c.n_embd_out:
            raise ValueError(f"expected the target hidden of {c.n_embd_out}, got {tuple(h.shape)}")
        if not 0 <= pos < self.max_pos:
            raise ValueError(f"position {pos} outside the target context ({self.max_pos})")
        n = self.target.n_past
        if n <= 0:
            raise ValueError("the MTP drafter reads the target's KV: it needs a context, "
                             "call it after a forward/decode/verify")
        if n > pos:
            raise ValueError(f"the drafter steps at position {pos}, but the target already "
                             f"has {n} tokens: proposals come before the block is verified")
        if not self._fast_ok():
            return self._step_torch(token, h, pos)
        return self._step_fast(token, h, pos, n)

    def _step_torch(self, token, h: torch.Tensor, pos: int):
        """The plain-torch step of S33: the reference the fused one is written against, and
        the path of any machine without the Triton kernels (the CPU tests run it)."""
        c = self.cfg
        ids = torch.tensor([int(token)], dtype=torch.long, device=self.tp.device)
        x = self.target.embed_tokens(ids)                     # scaled by sqrt(target n_embd)
        cur = self.pre(torch.cat([x.float(), h.float()], dim=-1))
        for L in self.layers:
            inpL = cur
            hn = rms_norm(inpL, L.attn_norm, c.eps)
            q = L.q(hn).view(1, self.n_head_l, L.hd)
            cos, sin = (self.rope_swa if L.swa else self.rope)
            q = rope_neox(rms_norm(q, L.q_norm, c.eps), cos[pos:pos + 1], sin[pos:pos + 1])
            a = self.tp.all_reduce(L.o(self._attention(L, q, pos)))
            attn_out = inpL + rms_norm(a, L.post_attn_norm, c.eps)
            hh = rms_norm(attn_out, L.ffn_norm, c.eps)
            gu = L.gate_up(hh)                                # gate | up, one weight read
            f = L.down(F.gelu(gu[:, :L.n_ff], approximate="tanh") * gu[:, L.n_ff:])
            cur = (attn_out + rms_norm(f, L.post_ffn_norm, c.eps)) * L.out_scale
        z = rms_norm(cur, self.output_norm, c.eps)            # C11's norm, shared by both exits
        return self.tp.all_gather(self.lm_head(z))[0], self.post(z)

    # ---- the fast step: the fused kernels of the target, and an XPUGraph (S34 step 2) ----
    def _fast_ok(self) -> bool:
        """Whether `step` runs the fused path: `fast` decides when it is set, and by default
        the path runs wherever the Triton kernels of `pynference.kernels` run. Plain torch
        stays on a machine without them, and is what `fast = False` asks for -- which is how
        job S34-2 measures the two against each other."""
        if self.fast is not None:
            return bool(self.fast)
        return getattr(self.tp.device, "type", "cpu") in ("xpu", "cuda")

    def _init_fast(self) -> None:
        """The buffers of the fast step, all of them static: a captured step may only read
        device memory, so the step's scalars (token, position, `n_past`, the ring slot of the
        newest row) travel in one pinned -> one device pair, and the tables the attention needs
        are rebuilt from them on the device at every replay, exactly as `Gemma4._fill_vtables`
        does for a verify. The splits mirror `Gemma4._init_decode`, which is no coincidence:
        the drafter reads those same two caches."""
        c, dev = self.cfg, self.tp.device
        W = c.window
        for L in self.layers:            # the ring trick below needs a window-sized ring
            kc, _ = self.target.cache[L.kv]
            if L.swa and kc.shape[1] != W:
                raise NotImplementedError(
                    f"drafter layer {L.il} reads a cache of {kc.shape[1]} slots, not the "
                    f"{W} of its window: the step's visibility table is built for a ring of "
                    "exactly `window` slots")
        # `pin_memory()` raises on the CPU test container (the XPU backend is compiled in and
        # reports zero devices), so pin only where an accelerator exists -- qwen35.py's rule.
        # A plain host tensor copies to the device identically; only a graph needs the pin, and
        # a graph needs an XPU too. The CPU tests reach here, for the buffers and the guard.
        self._fhost = torch.zeros(4, dtype=torch.long)
        if torch.xpu.is_available():
            self._fhost = backend.pin(self._fhost)
        self._fdev = torch.zeros(4, dtype=torch.long, device=dev)     # tok, pos, n, dup slot
        self._f32 = torch.zeros(2, dtype=torch.int32, device=dev)     # n, keys in the ring
        self._fkey = torch.zeros(W, dtype=torch.int32, device=dev)    # key_pos of the ring
        self._fkj = torch.arange(W, dtype=torch.int32, device=dev)
        self._fdup = self._fdev[3:4]                                  # the slot, int64 for the gathers
        self._fxh = torch.zeros(1, 2 * c.n_embd_out, dtype=torch.float32, device=dev)
        self._hin = torch.zeros(1, c.n_embd_out, dtype=torch.float32, device=dev)
        self._fnew_k, self._fnew_v = [], []
        self._fsplit: dict = {}          # cache layer -> (split, splits) of the attention over it
        for L in self.layers:
            kc, _ = self.target.cache[L.kv]
            self._fnew_k.append(torch.zeros(1, kc.shape[0], L.hd, dtype=self.target.kv_dtype,
                                           device=dev))
            self._fnew_v.append(torch.zeros_like(self._fnew_k[-1]))
            if L.kv not in self._fsplit:
                n_slots = kc.shape[1]           # `window` for a ring, `max_ctx` for a full cache
                split = 128 if L.swa else max(256, triton.cdiv(triton.cdiv(n_slots, 64), 16) * 16)
                self._fsplit[L.kv] = (split, triton.cdiv(n_slots, split))
        self._fws: dict = {}
        self._fready = True

    def _ring_table(self, n: torch.Tensor, out: torch.Tensor, j: torch.Tensor,
                    dup: torch.Tensor) -> None:
        """The `key_pos` table of the ring the drafter reads, for a context of `n` tokens
        (`n` an int32 [1] device tensor, `out` int32[window], `j` its slot index, `dup` an
        int64 [1] holding the slot of the newest row): the ring arithmetic of
        `Gemma4._fill_vtables` / `kernels.kv_key_pos` -- slot j holds the latest position
        == j (mod window), -1 if never written -- plus one mask, the slot of the newest row
        set to -1 because that row is handed to `attn_verify` as the block's own row. That
        mask is a `masked_fill_` of `j == dup` and not a `scatter_`: same result, and it keeps
        the table inside the ops a verify graph already replays (an int64 index into an int32
        table is also the one dtype combination no CPU test here could catch). In place, from
        device tensors only, so a replay rebuilds it (3.4)."""
        window = out.shape[0]
        out.copy_(n).sub_(1).sub_(j).remainder_(window).mul_(-1).add_(n).sub_(1)
        out.masked_fill_(out < 0, -1)
        out.masked_fill_(j == dup, -1)

    def _ws(self, nsp: int, D: int):
        """One `attn_*` workspace per (splits, head_dim), reused across layers the way
        `Gemma4._vws` reuses them; with a graph these addresses become the graph's."""
        ws = self._fws.get((nsp, D))
        if ws is None:
            Hq = self.n_head_l
            self._fws[(nsp, D)] = ws = (torch.empty(Hq * nsp, device=self.tp.device),
                                        torch.empty(Hq * nsp, device=self.tp.device),
                                        torch.empty(Hq * nsp * D, device=self.tp.device))
        return ws

    def _step_body(self) -> tuple[torch.Tensor, torch.Tensor]:
        """One step over the static buffers: `_decode_body`'s kernels for the drafter's four
        layers, reading the target's cache the way `step` says it must be read.

        The full layer is `K.attn_decode` over the prefix `0..n_past-1`, which is exactly the
        visible set. The window layers cannot use it -- the visible set of a ring step is all
        the ring but one slot, not a prefix -- so they go through `K.attn_verify` with a block
        of one row: the newest row of the ring is copied out of the cache into the block's row
        and its slot is marked -1 in the table, so the kernel counts every visible key exactly
        once and no shape depends on `n_past` (a gather of ~4 KB per layer, no `[:, vis]` of
        the whole cache). Nothing is written to the cache, ever, which is what makes the
        drafter need no rollback."""
        c, tp, eps = self.cfg, self.tp, self.cfg.eps
        # the tables, from the scalars of the step: `n_past` decides which ring slots hold a
        # written row and therefore how many of them `attn_verify` may read (the ring fills
        # from slot 0 up, so those are the first `min(n_past, window)`), and `pos` is the
        # position the kernel puts the block's row at, which is what the window mask measures
        # against -- exactly the pair `_attention` uses. `step` rejects `pos < n_past`, and a
        # drafter always steps at `n_past` (3.7), where the two agree.
        self._f32[0:1].copy_(self._fdev[2:3])
        self._f32[1:2].copy_(self._f32[0:1]).clamp_(max=c.window)
        self._ring_table(self._f32[0:1], self._fkey, self._fkj, self._fdup)
        tok, pos = self._fdev[0:1], self._fdev[1:2]   # int64, like the `_dbuf` of `_decode_body`
        n, n_ring = self._f32[0:1], self._f32[1:2]    # rows written, of which visible in a ring
        x = self.target.embed_tokens(tok)
        self._fxh[:, :c.n_embd_out].copy_(x)      # concat(x, h) without a cat per step
        self._fxh[:, c.n_embd_out:].copy_(self._hin)
        cur = self.pre(self._fxh)
        h = K.rms_norm(cur, self.layers[0].attn_norm, eps)
        Hq = self.n_head_l
        for il, L in enumerate(self.layers):
            kc, vc = self.target.cache[L.kv]
            D = L.hd
            inpL = cur
            cos, sin = self.rope_swa if L.swa else self.rope
            q = K.norm_rope(L.q(h).view(1, Hq, D), L.q_norm, eps, cos, sin, pos)
            split, nsp = self._fsplit[L.kv]
            if L.swa:
                kn, vn = self._fnew_k[il], self._fnew_v[il]
                kn.copy_(kc.index_select(1, self._fdup).transpose(0, 1))
                vn.copy_(vc.index_select(1, self._fdup).transpose(0, 1))
                a = K.attn_verify(q, kc, vc, kn, vn, self._fkey, pos, n_ring, c.window,
                                  nsp, split, ws=self._ws(nsp, D))
            else:
                a = K.attn_decode(q.view(Hq, D), kc, vc, n, nsp, split,
                                  ws=self._ws(nsp, D)).view(1, Hq, D)
            o = tp.all_reduce(L.o(a.view(1, Hq * D)))
            cur, hh = K.add_norm(inpL, o, L.post_attn_norm, eps, w2=L.ffn_norm)
            f = L.down(K.gelu_mul(L.gate_up(hh)))        # the FFN is replicated: no collective
            w_next = self.layers[il + 1].attn_norm if il + 1 < c.n_layer else self.output_norm
            cur, h = K.add_norm(cur, f, L.post_ffn_norm, eps, scale=L.out_scale, w2=w_next)
        # `h` out of the last `add_norm` is `z`: the output norm of the step is the `w2` of
        # the layer that closes it, one kernel saved, as in `_decode_body`
        return self.tp.all_gather(self.lm_head(h))[0], self.post(h)

    def _step_fast(self, token, h: torch.Tensor, pos: int, n: int):
        if not self._fready:
            self._init_fast()
        hp = self._fhost
        hp[1], hp[2], hp[3] = pos, n, (n - 1) % self.cfg.window
        self._fdev[1:4].copy_(hp[1:4])
        if torch.is_tensor(token):
            self._fdev[0:1].copy_(token.reshape(1))   # the chain never comes back to the host
        else:
            hp[0] = int(token)
            self._fdev[0:1].copy_(hp[0:1])
        self._hin.copy_(h)
        if self.use_graph:
            if self._fgraph is None:
                self._capture_fast()
            if self._fgraph is not None:
                self._fgraph.replay()
                return self._fgraph_out, self._fgraph_h
        return self._step_body()

    def _capture_fast(self) -> None:
        """Capture the step as one XPUGraph, the schema of `Gemma4._capture`: warm-up on a
        side stream (Triton compile and autotune for these shapes, the allocator pools, the
        workspaces), then the capture. Unlike `_capture_verify` there is no cache state to
        save and give back: the drafter writes nothing.

        It is where the step's cost actually is -- job S34-1 measured 5,8 ms for a step whose
        attention reads a few KB, the same at prefill 128 and 512, i.e. ~25 launches of a few
        microseconds each. The capture runs the same collectives the replay does (`all_reduce`
        per layer, the head gather), and both ranks capture on the same step, so the two keep
        meeting (3.4). A capture that fails is not fatal: `graph_error` records it, the fused
        step goes on running eager, and the ranks stay in step because they all fail the same
        way (the same code, the same shapes)."""
        prewarm = getattr(self.target, "_prewarm_spec_gather", None)
        if prewarm is not None:
            prewarm()                       # the transport buffers must be final before a capture
        dev = self.tp.device
        try:
            s = torch.xpu.Stream(dev)
            s.wait_stream(torch.xpu.current_stream(dev))
            with torch.xpu.stream(s):
                for _ in range(2):
                    self._step_body()
            torch.xpu.current_stream(dev).wait_stream(s)
            backend.synchronize(dev)
            g = torch.xpu.XPUGraph()
            with torch.xpu.graph(g):
                out, hn = self._step_body()
            self._fgraph_out, self._fgraph_h = out, hn      # pinned: see `Gemma4._capture`
            self._fgraph = g
        except Exception as e:      # noqa: BLE001: a machine that cannot capture runs eager
            self.graph_error = repr(e)
            self.use_graph = False
            self._fgraph = None
            if getattr(self.tp, "is_main", True):
                print(f"[mtp] could not capture the drafter's step, running the fused step"
                      f" eager: {self.graph_error}", flush=True)


DRAFT_MODEL = "/nvme/gguf/gemma-4/mtp-gemma-4-31B-it-Q8_0.gguf"
# the `gemma4-assistant` file of plan 3.1, the one that goes with the Gemma target: what
# `--spec-draft-model` falls back to.


def load_head(path: str | None, target: Gemma4, tp: TP | None = None) -> Gemma4MTP:
    """Open a `gemma4-assistant` GGUF and build it against an already loaded target.

    Called by `--spec mtp` through `pynference.spec.make_spec`, which every rank of a
    tensor-parallel run calls with the same arguments: the file is opened and read the
    same way on each of them (3.4), and the head is built *after* the target because it
    reads the target's cache and takes its `max_ctx`.

    `path` defaults to `DRAFT_MODEL`. A file that is not there is an error naming it, not
    a quiet fall back to the slow path: the point of the default is that a plain
    `--spec mtp` works on an installed machine, and that is only worth anything if a
    missing file says so."""
    path = DRAFT_MODEL if path is None or not str(path).strip() else str(path)
    if not os.path.exists(path):
        what = "the default nextn head (--spec-draft-model names another)" if path == DRAFT_MODEL \
            else "the file --spec-draft-model names"
        raise FileNotFoundError(f"{what} was not found: {path}")
    g = GGUFFile(path)
    if g.arch != "gemma4-assistant":
        raise ValueError(f"{path} is a {g.arch!r} model, not a gemma4-assistant nextn head")
    return Gemma4MTP(g, target, tp)
