"""Qwen3.8-27B (GGUF arch "qwen35"): the draft block `blk.64` as an MTP head (S36).

`blk.64` sits right after the 64 layers the target executes and was ignored until now
(D4). Its graph is llama.cpp `src/models/qwen35.cpp::graph_mtp` (lines 509-669), and for
a token that sits at position `p`, given the hidden state of the token at `p-1`, it runs
one transformer block in front of the model's own output head:

    e   = rms_norm(embed(token), nextn.enorm)              # embedding, no scaling
    h   = rms_norm(h_prev,       nextn.hnorm)
    cur = nextn.eh_proj(cat([e, h]))                       # 10240 -> 5120, e FIRST
    inpSA = cur
    cur = rms_norm(cur, attn_norm)
    q|gate = attn_q(cur)              # 512 rows per head: q 256 then gate 256 (Mappa B.2)
    q = rms_norm(q, attn_q_norm)                           # per head, head_dim wide
    k = rms_norm(attn_k(cur), attn_k_norm);  v = attn_v(cur) raw
    rope on q and k              # partial NEOX, first 64 of 256 dims, the target's table
    attend the block's OWN KV over 0..p, scale 1/sqrt(256)
    cur = attn_output(cur * sigmoid(gate));  cur += inpSA
    cur += ffn(rms_norm(cur, post_attention_norm))         # SwiGLU, the target's FFN shape
    h_next = rms_norm(cur, nextn.shared_head_norm)
    logits = model.output @ h_next                         # output.weight, NOT tied

`h_next` is both what the head is fed and what the next step gets as its `h_prev`: the
draft-mtp pilot of llama.cpp (`common/speculative.cpp`, `pending_h` and the `t_h_nextn`
of the verify) chains them exactly like that.

Own KV: unlike the gemma4 head of S33/S34, which reads the target's cache and has every
proposal of a cycle sit at one position, this block has a cache of its own
(`build_attn_inp_kv`), so each proposal is written as a row and sits one position
further than the previous one. Its rows obey the same rule as everything else here:

    row p = (embedding(token_p), hidden of token_{p-1})        # hidden = zeros at p = 0

which is what the pilot feeds the first token of a sequence (`pending_h`,
zero-initialized). `fill` writes rows in a batch -- a row only needs the projections up
to K/V, so it skips `attn_q`, the attention, `attn_output` and the FFN -- and `step`
writes the row it attends. `n_kv` is the number of rows written, so the two agree with
each other and with the drafter by one integer.

Tensor split: the same as the target's attention layers (heads and FFN rows contiguous,
`attn_output`/`ffn_down` by input columns + all-reduce), except `nextn.eh_proj`, which
stays whole on every rank: each rank needs the full `cur` to project its own heads, so
splitting it would buy one GEMV slice and cost one all-reduce per step (deviation,
report S36). `token_embd`/`output.weight` are not re-loaded: the head calls the target's
`embed_tokens` and `lm_head`, which hold the vocabulary split.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..parallel import TP
from .gptoss import attn_prefill, dense_prefill, rms_norm, rope_neox  # Triton-free
from .qwen35 import Qwen35, split_run

# what a GGUF block must carry to be the draft block of a Qwen3.5/3.6 dense model
NEED = ("nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight",
        "nextn.shared_head_norm.weight")


class Qwen35MTP:
    """`blk.{cfg.n_layer}` of a loaded `Qwen35`, as a draft head.

    Built *after* the target, from it: it takes the config, the rope table, the caches'
    dtype and `max_ctx`, the embedding and the output head, and it loads its weights
    through the target's loaders (one Q8_0 arithmetic, `pynference/models/qwen35.py`).
    `own_kv` tells `MTPDrafter` that positions advance across a cycle and that the
    drafter has to keep this cache aligned with the context (plan S36 steps 2-3)."""

    own_kv = True
    fast: bool | None = None        # plain torch only: the fused/graph step is step 4

    def __init__(self, target: Qwen35, tp: TP | None = None):
        self.target, self.tp, self.g, self.cfg = target, tp or target.tp, target.g, target.cfg
        c = self.cfg
        self.il = c.n_layer                      # the MTP block sits right after them
        p = f"blk.{self.il}."
        missing = [p + n for n in NEED if p + n not in self.g.tensors]
        if missing:
            raise ValueError(f"blk.{self.il} of {getattr(self.g, 'path', 'the model file')} is not a "
                             f"Qwen3.5 MTP block: {', '.join(missing)} missing "
                             f"(nextn_predict_layers {self.g.get('nextn_predict_layers', 0)})")
        self.max_ctx = target.max_ctx
        self.n_head_l, self.n_kv_l = target.n_head_l, target.n_kv_l
        self._scale = target._scale
        self.cos, self.sin = target.cos, target.sin          # read-only, shared with the target
        if c.n_head % self.tp.world or c.n_head_kv % self.tp.world:
            raise ValueError(f"attention heads not divisible by {self.tp.world} GPUs")
        self._load(p)
        self._init_kv()

    # ---- loading (the target's loaders, this block's slices) ----
    def _f32(self, name: str) -> torch.Tensor:
        return self.target._f32(name)

    def _q_rows(self, name: str, runs, cols=None):
        return self.target._q_rows(name, runs, cols)

    def _q_cols(self, name: str, col_runs):
        return self.target._q_cols(name, col_runs)

    def _q_rows_multi(self, parts):
        return self.target._q_rows_multi(parts)

    def _load(self, p: str) -> None:
        c, tp = self.cfg, self.tp
        self.enorm = self._f32(p + "nextn.enorm.weight")
        self.hnorm = self._f32(p + "nextn.hnorm.weight")
        self.head_norm = self._f32(p + "nextn.shared_head_norm.weight")
        self.attn_norm = self._f32(p + "attn_norm.weight")
        self.post_attn_norm = self._f32(p + "post_attention_norm.weight")
        self.q_norm = self._f32(p + "attn_q_norm.weight")
        self.k_norm = self._f32(p + "attn_k_norm.weight")
        # whole on every rank: see the module docstring (deviation)
        self.eh_proj = self._q_rows(p + "nextn.eh_proj.weight", [(0, c.n_embd)])
        # heads contiguous, exactly as the target's `_load_layer`: rank r takes heads
        # r*n_head_l.., so the q|gate 512-row interleave stays intact
        self.q = self._q_rows(p + "attn_q.weight",
                              [split_run(2 * c.n_head * c.head_dim, tp.world, tp.rank)])
        self.k = self._q_rows(p + "attn_k.weight",
                              [split_run(c.n_head_kv * c.head_dim, tp.world, tp.rank)])
        self.v = self._q_rows(p + "attn_v.weight",
                              [split_run(c.n_head_kv * c.head_dim, tp.world, tp.rank)])
        self.o = self._q_cols(p + "attn_output.weight",
                              [split_run(c.n_head * c.head_dim, tp.world, tp.rank)])
        fr = split_run(c.ffn, tp.world, tp.rank)
        self.gate_up = self._q_rows_multi([(p + "ffn_gate.weight", [fr]),
                                           (p + "ffn_up.weight", [fr])])
        self.ffn_down = self._q_cols(p + "ffn_down.weight", [fr])
        self._ffn_l = fr[1]

    def _init_kv(self) -> None:
        dev = self.tp.device
        self.kv = torch.zeros(2, self.n_kv_l, self.max_ctx, self.cfg.head_dim,
                              dtype=self.target.kv_dtype, device=dev)
        self.reset()

    def kv_bytes(self) -> int:
        return self.kv.numel() * self.kv.element_size()

    def reset(self) -> None:
        """Forget the cache: `n_kv` is all the readers look at, a row below it is always
        rewritten before it is read, and every read is position-masked, so a reset does
        not have to touch the rows."""
        self.n_kv = 0

    # ---- the two exits ----
    def _proj(self, lin, x: torch.Tensor) -> torch.Tensor:
        """One projection: `QLinear.__call__` for a single row (the target's decode
        numerics), `dense_prefill` for a batch (its prompt numerics, fp32 weights). The
        same choice the target's own paths make."""
        return lin(x) if x.shape[0] == 1 else dense_prefill(lin, x)

    def _kh(self, cur: torch.Tensor, pos0: int, T: int):
        """The K/V rows of `cur` [T, n_embd] (already `rms_norm(cur, attn_norm)`, as
        `graph_mtp` projects them) at positions `pos0`.., normed and roped:
        [T, n_kv_l, head_dim] float32. Shared by `fill` and `step`, the one place the
        row rule of this block's cache lives."""
        c = self.cfg
        k = rms_norm(self._proj(self.k, cur).view(T, self.n_kv_l, c.head_dim),
                     self.k_norm, c.eps)
        v = self._proj(self.v, cur).view(T, self.n_kv_l, c.head_dim)
        sl = slice(pos0, pos0 + T)
        return rope_neox(k, self.cos[sl], self.sin[sl]), v

    def _write_kv(self, pos0: int, k: torch.Tensor, v: torch.Tensor) -> None:
        kc, vc = self.kv[0], self.kv[1]
        T = k.shape[0]
        kc[:, pos0:pos0 + T] = k.transpose(0, 1).to(kc.dtype)
        vc[:, pos0:pos0 + T] = v.transpose(0, 1).to(vc.dtype)
        self.n_kv = pos0 + T

    @torch.inference_mode()
    def fill(self, tokens: list[int], hs, pos0: int, prev_h=None) -> None:
        """Write the rows `pos0`.. of the cache for `tokens`, and only those.

        `hs` [len(tokens), n_embd] holds the post-norm hidden state of each of the
        tokens -- what `hidden_hook` reports and what a `verify` leaves in
        `last_hidden` -- and the row of `tokens[j]` is built from `hs[j-1]`, the hidden
        state of the token *before* it (`graph_mtp`'s `embd_state` shift), with `prev_h`
        in front of the batch: the hidden of `tokens[0]`'s predecessor, or zeros for the
        first token of a sequence (`pos0 == 0`).

        The rows have to arrive in order, so `pos0` is the cache's length. Attention,
        `attn_output` and the FFN are not needed to write a row and are not run.

        Under `inference_mode`, like `step` and like every path of the target: it runs
        `embed_tokens`, and a collective's persistent buffer (`parallel.TP._buf`) is an
        *inference* tensor once the target's forward has created it there, so the same
        collective run outside inference mode -- which is where `MTPDrafter.accept`
        rewrites the cycle rows from -- dies on its `copy_` (job S36-1, arms
        `mtp-adaptive-*`). The decorator is what keeps the two on the same side."""
        T = len(tokens)
        if T == 0:
            return
        if pos0 != self.n_kv:
            raise ValueError(f"fill at position {pos0}, but the drafter's cache holds "
                             f"{self.n_kv} rows: rows are written in order")
        if pos0 + T > self.max_ctx:
            raise ValueError(f"context full ({pos0} + {T} > {self.max_ctx})")
        h = torch.as_tensor(hs, dtype=torch.float32, device=self.tp.device)
        if h.dim() == 1:
            h = h[None]
        if tuple(h.shape) != (T, self.cfg.n_embd):
            raise ValueError(f"expected {T} hidden states of {self.cfg.n_embd}, got {tuple(h.shape)}")
        prev = (torch.zeros_like(h[0]) if prev_h is None
                else torch.as_tensor(prev_h, dtype=torch.float32, device=self.tp.device).reshape(-1))
        if prev.shape != h[0].shape:
            raise ValueError(f"expected a hidden state of {self.cfg.n_embd}, got {tuple(prev.shape)}")
        _, cur = self._concat(tokens, torch.cat([prev[None], h[:-1]]))
        cur = rms_norm(cur, self.attn_norm, self.cfg.eps)      # K/V are projected off the norm
        self._write_kv(pos0, *self._kh(cur, pos0, T))

    def _ids(self, tokens) -> torch.Tensor:
        """Token ids of a batch on the device: a tensor goes through as it stands, so a
        chained step never brings a token to the host and back (S34 step 2)."""
        if isinstance(tokens, torch.Tensor):
            return tokens.reshape(-1).to(self.tp.device, torch.long)
        return torch.tensor(tokens, dtype=torch.long, device=self.tp.device).reshape(-1)

    def _concat(self, tokens, h_prev: torch.Tensor):
        """`e`, `cur` of `graph_mtp`: the two norms and the projection of their
        concatenation (embedding first), e normed `h_prev` second. Returns
        ([T, n_embd], [T, n_embd]) float32."""
        eps = self.cfg.eps
        e = rms_norm(self.target.embed_tokens(self._ids(tokens)), self.enorm, eps)
        cur = self._proj(self.eh_proj, torch.cat([e, rms_norm(h_prev, self.hnorm, eps)], dim=-1))
        return e, cur

    @torch.inference_mode()
    def step(self, token, h: torch.Tensor, pos: int) -> tuple[torch.Tensor, torch.Tensor]:
        """One draft step: `token` (int, or a device tensor holding one -- `MTPDrafter`
        chains a cycle without touching the host) sitting at position `pos`, and `h`
        [1, n_embd] (or [n_embd]), the hidden state of the token before it.

        The row of `pos` is written from exactly that pair and is part of what the step
        attends, so `pos` has to be the cache's length: `fill` covered 0..pos-1.

        Returns `(logit, h_next)`: `logit` [n_vocab] float32, equal on every rank (the
        vocab-split head of the target, gathered), and `h_next` [1, n_embd], the
        `shared_head_norm` output to feed the next step."""
        c, eps = self.cfg, self.cfg.eps
        if h.dim() == 1:
            h = h[None]
        if h.shape[-1] != c.n_embd:
            raise ValueError(f"expected the target hidden of {c.n_embd}, got {tuple(h.shape)}")
        if not 0 <= pos < self.max_ctx:
            raise ValueError(f"position {pos} outside the context ({self.max_ctx})")
        if pos != self.n_kv:
            raise ValueError(f"the drafter steps at position {pos}, but its cache holds "
                             f"{self.n_kv} rows: fill the context up to it first")
        h = h.float()
        _, cur = self._concat(token, h)
        inpSA = cur
        cur = rms_norm(cur, self.attn_norm, eps)
        T, Hq, Hkv, D = 1, self.n_head_l, self.n_kv_l, c.head_dim
        qg = self._proj(self.q, cur).view(T, Hq, 2 * D)
        q, gate = qg[..., :D], qg[..., D:]
        q = rope_neox(rms_norm(q, self.q_norm, eps), self.cos[pos:pos + 1], self.sin[pos:pos + 1])
        k, v = self._kh(cur, pos, T)
        self._write_kv(pos, k, v)
        kc, vc = self.kv[0], self.kv[1]
        kp = torch.arange(pos + 1, device=self.tp.device)
        a = attn_prefill(q, kc[:, :pos + 1], vc[:, :pos + 1], kp,
                         torch.tensor([pos], device=self.tp.device), 0, self._scale)
        cur = inpSA + self.tp.all_reduce(
            self._proj(self.o, a * torch.sigmoid(gate).reshape(T, Hq * D)))
        gu = self._proj(self.gate_up, rms_norm(cur, self.post_attn_norm, eps))
        cur = cur + self.tp.all_reduce(self._proj(self.ffn_down,
                                                  F.silu(gu[:, :self._ffn_l]) * gu[:, self._ffn_l:]))
        h_next = rms_norm(cur, self.head_norm, eps)
        return self.tp.all_gather(self.target.lm_head(h_next))[0], h_next


def load_head(target: Qwen35, tp: TP | None = None) -> Qwen35MTP:
    """The draft head of a Qwen3.8-27B: no file to name, `blk.64` is in the model.

    `--spec mtp` calls this through `pynference.spec.make_spec` with the target every
    rank already loaded, so all of them read the same block the same way (3.4)."""
    return Qwen35MTP(target, tp)
