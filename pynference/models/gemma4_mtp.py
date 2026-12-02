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
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from ..gguf import GGUFFile
from ..parallel import TP
from ..quant import QLinear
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
            L.gate = self._linear(f"blk.{il}.ffn_gate.weight")
            L.up = self._linear(f"blk.{il}.ffn_up.weight")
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

    def _linear(self, name: str, rows=None, cols=None) -> QLinear:
        """The Q8_0 weight [N, K] of this file as a `QLinear`; `rows=(r0, r1)` keeps output
        rows, `cols=(c0, c1)` input columns (the same block arithmetic `Gemma4._qlinear` uses)."""
        t = self.g.tensors[name]
        if t.type != "Q8_0":
            raise NotImplementedError(f"{name}: {t.type} weights not supported yet (Q8_0 only)")
        K, N = t.shape
        r0, r1 = rows if rows else (0, N)
        raw = self.g.rows(name, r0, r1)
        if cols:
            raw = raw[:, cols[0] // 32 * 34: cols[1] // 32 * 34]
        return QLinear.from_q8_0(raw, raw.shape[0], raw.shape[1] // 34 * 32, self.tp.device)

    # ---- the step ----
    def _attention(self, L, q: torch.Tensor, pos: int) -> torch.Tensor:
        """q [1, n_head_l, hd], already normed and roped; K/V are the target's cache rows of
        the positions a step at `pos` may see: 0..n_past-1, and for a window layer only the
        last `window` of them (plan 3.7). The cache is fp16, already normed and roped by the
        target, and holds only this rank's KV heads. Nothing is written."""
        kc, vc = self.target.cache[L.kv]
        n = self.target.n_past
        if n <= 0:
            raise ValueError("the MTP drafter reads the target's KV: it needs a context, "
                             "call it after a forward/decode/verify")
        if n > pos:
            raise ValueError(f"the drafter steps at position {pos}, but the target already "
                             f"has {n} tokens: proposals come before the block is verified")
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
    def step(self, token: int, h: torch.Tensor, pos: int) -> tuple[torch.Tensor, torch.Tensor]:
        """One draft step: the last token of the real context (`token`) and the target's
        post-norm hidden state of that token (`h` [1, n_embd_out], or [n_embd_out]), seen at
        position `pos` -- the position of the token this step proposes, which every proposal
        of a cycle shares (plan 3.7).

        Returns `(logit, h_next)`: `logit` [n_vocab] float32, equal on every rank, with no
        soft-capping, and `h_next` [1, n_embd_out], the hidden state to feed the next step."""
        c = self.cfg
        if h.dim() == 1:
            h = h[None]
        if h.shape[-1] != c.n_embd_out:
            raise ValueError(f"expected the target hidden of {c.n_embd_out}, got {tuple(h.shape)}")
        if not 0 <= pos < self.max_pos:
            raise ValueError(f"position {pos} outside the target context ({self.max_pos})")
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
            f = L.down(F.gelu(L.gate(hh), approximate="tanh") * L.up(hh))
            cur = (attn_out + rms_norm(f, L.post_ffn_norm, c.eps)) * L.out_scale
        z = rms_norm(cur, self.output_norm, c.eps)            # C11's norm, shared by both exits
        return self.tp.all_gather(self.lm_head(z))[0], self.post(z)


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
