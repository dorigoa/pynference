"""Qwen3.8-27B (GGUF arch "qwen35"), tensor-parallel.

Follows llama.cpp src/models/qwen35.cpp + delta-net-base.cpp (S19 map:
reports/S19-map.md):
- 64 main layers: `blk.64` is the MTP draft block, never executed (D4);
  is_attn[il] = (il + 1) % 4 == 0 -> 16 full-attention layers, 48 gated
  DeltaNet layers (Mappa B.11);
- DeltaNet: qkv [10240 = q 2048 | k 2048 | v 6144] + gate, causal depthwise
  conv k=4 + SiLU, per-head L2 norm on q/k, gated delta rule with scalar
  decay g = ssm_a * softplus(ssm_alpha.x + ssm_dt.bias) (ssm_a already
  holds -exp(A_log), Mappa A.4), gated per-head RMS norm with silu(z),
  ssm_out. The value head j uses the key head j mod 16 (llama.cpp
  round-robin, ops.cpp:11079, NOT j // 3 - see S19 map A.12);
- attention: attn_q [5120,12288] with q|gate interleaved per head (512
  rows: q 256, gate 256, Mappa B.2), per-head RMS q/k norms before RoPE,
  partial NEOX RoPE on the first 64 of 256 dims (M-RoPE sections collapse
  to one position for text, Mappa B.4), scale 1/sqrt(256), causal, GQA
  kv-head = h/6, output gate attn_out *= sigmoid(gate) before attn_output;
- dense SwiGLU FFN down(silu(gate.x) * (up.x)); no biases anywhere.

Tensor split (S19 map "Piano TP"): rank r takes the DeltaNet heads of
parity r (j % world == r), gathered contiguous at load, so inside a rank
the key rule stays h % (H_k / world) and `pynference.deltanet` needs no
new API; attention heads and FFN rows split contiguously; ssm_out /
attn_output / ffn_down split by input columns + all-reduce; the
vocabulary is split for the embedding lookup (masked + all-reduce) and
the logits head (all_gather).  Mappa B.9 said token_embd and output.weight
are tied; in the Qwen3.8-27B-Q8_0 checkpoint they are NOT (separate Q8_0
tensors, S21) - load output.weight when present, tie only when absent.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .. import backend
from ..gguf import GGUFFile
from ..parallel import TP
from ..quant.types import TYPES          # block arithmetic; no Triton here
# ..quant (QLinear) and ..deltanet (Triton) are imported inside the helpers
# that need them: importing Triton at module load breaks the TRITON_INTERPRET
# contract of tests/cpu (S15/S20 reports).
from .gptoss import attn_prefill, dense_prefill, rms_norm, rope_neox  # Triton-free


@dataclass
class Qwen35Config:
    n_layer: int          # main layers; the MTP block is excluded (D4)
    n_embd: int
    n_head: int
    n_head_kv: int
    head_dim: int
    n_rot: int            # RoPE rotates the first n_rot of head_dim dims
    ffn: int
    rope_base: float
    eps: float
    n_vocab: int
    n_ctx_train: int
    is_attn: list[bool]
    conv_kernel: int
    ssm_state: int        # S, the delta-state square side (128)
    n_key_heads: int      # ssm.group_count (16)
    n_value_heads: int    # ssm.time_step_rank (48)

    @classmethod
    def from_gguf(cls, g: GGUFFile) -> "Qwen35Config":
        n_blocks = int(g.get("block_count"))
        mtp = int(g.get("nextn_predict_layers", 0))
        if mtp > 1:
            raise NotImplementedError(f"qwen35: {mtp} MTP blocks (D4 loads at most one, and never runs it)")
        n_layer = n_blocks - min(mtp, 1)
        interval = int(g.get("full_attention_interval", 4))
        is_attn = [(il + 1) % interval == 0 for il in range(n_blocks)]
        return cls(
            n_layer=n_layer,
            n_embd=int(g.get("embedding_length")),
            n_head=int(g.get("attention.head_count")),
            n_head_kv=int(g.get("attention.head_count_kv")),
            head_dim=int(g.get("attention.key_length")),
            n_rot=int(g.get("rope.dimension_count", g.get("attention.key_length"))),
            ffn=int(g.get("feed_forward_length")),
            rope_base=float(g.get("rope.freq_base")),
            eps=float(g.get("attention.layer_norm_rms_epsilon")),
            n_vocab=int(g.tensors["token_embd.weight"].shape[1]),
            n_ctx_train=int(g.get("context_length")),
            is_attn=is_attn[:n_layer],
            conv_kernel=int(g.get("ssm.conv_kernel")),
            ssm_state=int(g.get("ssm.state_size")),
            n_key_heads=int(g.get("ssm.group_count")),
            n_value_heads=int(g.get("ssm.time_step_rank")),
        )


def rope_table(n_rot: int, base: float, n_pos: int, device):
    """Plain NEOX cos/sin tables [n_pos, n_rot/2] - gemma4.rope_table with
    factors=None. Copied here because gemma4 imports Triton at module load
    (TRITON_INTERPRET contract, S20 note); M-RoPE sections [11,11,10,0]
    share one position for text (S19 map B.4), so partial RoPE over the
    first n_rot dims is what llama.cpp computes."""
    inv = 1.0 / base ** (np.arange(n_rot // 2, dtype=np.float64) * 2 / n_rot)
    ang = np.arange(n_pos, dtype=np.float64)[:, None] * inv[None, :]
    return (torch.from_numpy(np.cos(ang).astype(np.float32)).to(device),
            torch.from_numpy(np.sin(ang).astype(np.float32)).to(device))


def merge_runs(runs: list[list[int]]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for a, l in runs:
        if out and out[-1][0] + out[-1][1] == a:
            out[-1][1] += l
        else:
            out.append([a, l])
    return [tuple(r) for r in out]


def split_run(n: int, world: int, rank: int) -> tuple[int, int]:
    """This rank's contiguous slice of a dimension of size n as a
    (start, len) run. tp.split returns (start, end) but _q_rows/_q_cols take
    (start, len): feeding the former straight in breaks every rank > 0
    (S21-1: rank 1 read past the tensor into the next one)."""
    assert n % world == 0, (n, world)
    s = n // world
    return rank * s, s


def head_parity_rows(n_heads: int, head_dim: int, world: int, rank: int) -> list[tuple[int, int]]:
    """Output-row runs (start, len) of the head rows this rank keeps: heads
    j with j % world == rank, in global order, merged when adjacent (S19
    map: rank r gathers the parity-r heads contiguous). Covers n_heads //
    world heads exactly."""
    return merge_runs([[j * head_dim, head_dim] for j in range(rank, n_heads, world)])


def qkv_parity_runs(n_key_heads: int, n_value_heads: int, s: int, world: int, rank: int):
    """The DeltaNet head gather of one rank (S19 map "Piano TP").

    qkv output layout is [H_k*S q | H_k*S k | H_v*S v]; returns
    (qkv_runs, value_runs, value_head_ids, value_head_rows):
    - qkv_runs: rows of attn_qkv and channels of ssm_conv1d (same order),
      q/k by key-head parity, v by value-head parity - per rank
      (2*H_k/world + H_v/world) * S channels;
    - value_runs: rows of attn_gate (z), same channels as the v part;
    - value_head_ids: global value-head ids kept, in order (ssm_a,
      ssm_dt.bias, ssm_alpha/ssm_beta output rows via value_head_rows,
      and ssm_out input columns);
    Inside the rank the kernel key rule h % (H_k // world) reproduces the
    global j % H_k exactly for any world dividing H_k (tests/cpu)."""
    q = head_parity_rows(n_key_heads, s, world, rank)
    k_off = n_key_heads * s
    v_off = 2 * n_key_heads * s
    qkv = merge_runs(q + [(a + k_off, l) for a, l in q]
                     + [(a + v_off, l) for a, l in head_parity_rows(n_value_heads, s, world, rank)])
    value_runs = head_parity_rows(n_value_heads, s, world, rank)
    ids = np.arange(rank, n_value_heads, world)
    return qkv, value_runs, ids, [(int(j), 1) for j in ids]


def conv_history_rows(keep: int, rows: int) -> tuple[int, int]:
    """Where the rows of a rolled-back conv history come from (S35 step 3).

    `rollback` keeps the first `keep` tokens of a verified block, so the new
    history is `cat(old, raw[:keep])[-rows:]`: `rows - keep` of its rows (never
    a negative number) are the tail of the old history, starting at
    `old[keep]`, and the rest are the last rows of the block's raw conv inputs,
    starting at `raw[max(0, keep - rows)]`. Returns `(n_old, raw_start)`;
    `conv_rebuild` is the copy, `tests/cpu/test_qwen35_verify.py` the table."""
    assert keep >= 1 and rows >= 1
    n_old = max(0, rows - keep)
    return n_old, keep - (rows - n_old)


def conv_rebuild(keep: int, old: torch.Tensor, raw: torch.Tensor, out: torch.Tensor,
                 tmp: torch.Tensor | None = None) -> None:
    """The conv history after a `verify` keeps its first `keep` rows, in place.

    `old`/`out` [K-1, C] (rows oldest first, the layout of `deltanet.verify`'s
    `conv_state`), `raw` [T, C] the raw qkv rows the block fed the convolution
    (`verify` leaves the live history alone, so `rollback` rebuilds it from
    what the model kept, 3.8). `out` may be `old` -- a history is live storage
    that a captured step points at -- and then the copy goes through `tmp`
    (given by the model, one per step: no allocation inside a capturable
    path)."""
    k1 = old.shape[0]
    assert 1 <= keep <= raw.shape[0], (keep, raw.shape)
    n_old, r0 = conv_history_rows(keep, k1)
    dst = out if out is not old else (tmp if tmp is not None else torch.empty_like(old))
    if n_old:
        dst[:n_old].copy_(old[keep:])
    dst[n_old:].copy_(raw[r0:keep])
    if dst is not out:
        out.copy_(dst)


def verify_sync_flag(env=None) -> bool:
    """`PYI_VERIFY_SYNC=1`: name every operation of `_verify_body` and wait for the device
    between two of them (S36's diagnosis, see `Qwen35._vprobe`). Read **once**, in
    `__init__`, so both ranks take the same branch (3.4) and an unprobed run never builds a
    probe string: `os.environ` is read here and nowhere in the body."""
    return (os.environ if env is None else env).get("PYI_VERIFY_SYNC") == "1"


class _Layer:
    pass


class Qwen35:
    # C11 (S35): the model verifies a speculative block of 2..spec_max tokens and
    # can roll it back. `hidden_hook` is the MTP drafter's feed (S36): `forward`
    # calls it once per piece and `decode` for its one token, `verify` never does
    # -- after a rollback it is `drafter.accept` that picks the rows of the kept
    # tokens. `last_hidden` is written by `forward`, `_decode_body` and
    # `_verify_body`, and `_vmark` is the "a verify is waiting to be rolled back"
    # flag. The buffers behind them are allocated by the first `verify`, not here:
    # with the speculative path off the model's footprint must not change (3.4).
    spec_max = 8
    hidden_hook = None
    last_hidden = None
    _vmark = None
    _vsync = False                      # PYI_VERIFY_SYNC, read in __init__ (see `_vprobe`)
    _vprobe_n = 0                       # how many `verify` this process probed (numbered lines)

    def __init__(self, g: GGUFFile, tp: TP, max_ctx: int = 8192, kv_dtype=torch.float16):
        self.g, self.tp, self.cfg = g, tp, Qwen35Config.from_gguf(g)
        self.max_ctx, self.kv_dtype = max_ctx, kv_dtype
        if not os.environ.get("PYI_NONDETERMINISTIC"):
            torch.backends.mkldnn.deterministic = True   # same C8 rationale as gpt-oss (S17-8)
        c, dev = self.cfg, tp.device
        if c.n_head % tp.world or c.n_head_kv % tp.world:
            raise ValueError(f"attention heads not divisible by {tp.world} GPUs")
        if c.n_key_heads % tp.world or c.n_value_heads % tp.world:
            raise ValueError(f"DeltaNet heads not divisible by {tp.world} GPUs")
        self.n_head_l = c.n_head // tp.world
        self.n_kv_l = c.n_head_kv // tp.world
        self.n_key_l = c.n_key_heads // tp.world          # deltanet kernels: h % n_key_l
        self.n_value_l = c.n_value_heads // tp.world
        self._qkv_l = (2 * self.n_key_l + self.n_value_l) * c.ssm_state   # conv channels per rank
        self._scale = 1.0 / math.sqrt(c.head_dim)
        # split/n_split for kernels.attn_decode over the full KV cache (gpt-oss, S17)
        self._split_full = max(256, ((max_ctx + 63) // 64 + 15) // 16 * 16)
        self._nsp_full = (max_ctx + self._split_full - 1) // self._split_full
        self.fast_decode, self.use_graph = True, False    # C3
        self._vsync = verify_sync_flag()        # S36 diagnosis: `_vprobe`, off unless asked
        self._dense_bytes = 0
        t0 = time.time()

        self.v0, self.v1 = tp.split(c.n_vocab)
        self.embed = self._q_rows("token_embd.weight", [split_run(c.n_vocab, tp.world, tp.rank)])
        # NOT tied in this checkpoint (S21): output.weight is a separate Q8_0
        # tensor at its own offset; the S21-2 tie (lm_head = embed) fed the
        # input-embedding matrix to the final hidden -> flat garbage logits.
        self.lm_head = (self._q_rows("output.weight", [split_run(c.n_vocab, tp.world, tp.rank)])
                        if "output.weight" in self.g.tensors else self.embed)  # tie if absent
        self.output_norm = self._f32("output_norm.weight")
        self.cos, self.sin = rope_table(c.n_rot, c.rope_base, max_ctx, dev)

        self.layers = []
        for il in range(c.n_layer):
            self.layers.append(self._load_layer(il))
            if tp.is_main and (il + 1) % 10 == 0:
                print(f"  loaded {il + 1}/{c.n_layer} layers ({time.time() - t0:.0f}s)", flush=True)
        self.reset()
        self._init_decode()
        self._weights_bytes, self._scratch_bytes = self._dense_bytes, 0
        backend.synchronize(dev)
        self.load_seconds = time.time() - t0
        if tp.is_main:
            print(f"  qwen35: load done in {self.load_seconds:.1f}s", flush=True)

    # ---- loading ----
    def _f32(self, name: str) -> torch.Tensor:
        t = self.g.tensors[name]
        assert t.type == "F32", (name, t.type)
        self._dense_bytes += t.nbytes
        return torch.from_numpy(np.array(self.g.raw(name).view(np.float32))).to(self.tp.device)

    def _f32_gather(self, name: str, shape, sel=None) -> torch.Tensor:
        """F32 tensor reshaped to `shape` (GGUF dim0 fastest) and rows gathered by `sel`."""
        t = self.g.tensors[name]
        assert t.type == "F32", (name, t.type)
        a = np.array(self.g.raw(name).view(np.float32))
        if shape is not None:
            a = a.reshape(shape)
        if sel is not None:
            a = a[sel]
        self._dense_bytes += a.nbytes
        return torch.from_numpy(a).to(self.tp.device)

    def _check_q8(self, name: str):
        if self.g.tensors[name].type != "Q8_0":
            raise NotImplementedError(f"{name}: {self.g.tensors[name].type} weights not supported yet (Q8_0 only)")

    def _q_rows(self, name: str, runs, cols=None):
        """[K, N] weight; output (N) rows gathered by `runs` (start, len),
        optional contiguous input (K) column slice, block-aligned. Q8_0 only
        on XPU (today); on MPS the native type of the tensor (C18)."""
        from ..quant import QLinear
        t = self.g.tensors[name]
        mps = self.tp.device.type == "mps"
        if not mps:
            self._check_q8(name)
        raw = np.concatenate([self.g.rows(name, a, a + l) for a, l in runs], axis=0)
        if cols:
            ty = TYPES[t.type]
            raw = raw[:, cols[0] // ty.block * ty.block_bytes:
                         cols[1] // ty.block * ty.block_bytes]
            k = cols[1] - cols[0]
        else:
            k = t.shape[0]
        self._dense_bytes += raw.nbytes
        if mps:
            from ..mps import quant as mq
            return mq.make_dense(t.type, raw, raw.shape[0], k, self.tp.device)
        return QLinear.from_q8_0(raw, raw.shape[0], raw.shape[1] // 34 * 32, self.tp.device)

    def _q_cols(self, name: str, col_runs):
        """Weight, all rows, input (K) columns gathered by block-aligned `col_runs`.
        Q8_0 only on XPU (today); on MPS the native type (C18)."""
        from ..quant import QLinear
        t = self.g.tensors[name]
        mps = self.tp.device.type == "mps"
        if not mps:
            self._check_q8(name)
        ty = TYPES[t.type]
        N = t.shape[1]
        parts = [self.g.rows(name, 0, N)[:, a // ty.block * ty.block_bytes:
                                        (a + l) // ty.block * ty.block_bytes]
                 for a, l in col_runs]
        raw = np.concatenate(parts, axis=1)
        self._dense_bytes += raw.nbytes
        if mps:
            from ..mps import quant as mq
            return mq.make_dense(t.type, raw, raw.shape[0], sum(l for _, l in col_runs),
                                 self.tp.device)
        return QLinear.from_q8_0(raw, raw.shape[0], raw.shape[1] // 34 * 32, self.tp.device)

    def _q_rows_multi(self, parts):
        """One [sum N, K] weight from the output rows of several same-K
        tensors (S22 merged GEMVs: ffn gate|up, ssm alpha|beta). GGUF blocks
        are row-local, so raw-row concatenation across same-type tensors is
        exact; on MPS mixed qtypes (the Q4_0 file has F32 ssm_alpha/beta)
        become an MStacked instead."""
        from ..quant import QLinear
        mps = self.tp.device.type == "mps"
        typed = []
        for name, runs in parts:
            t = self.g.tensors[name]
            if not mps:
                self._check_q8(name)
            typed.append((t.type, t.shape[0],
                          np.concatenate([self.g.rows(name, a, a + l) for a, l in runs], axis=0)))
        raw = np.concatenate([r for _, _, r in typed], axis=0)
        self._dense_bytes += raw.nbytes
        if mps:
            from ..mps import quant as mq
            return mq.make_dense_parts([(q, r) for q, _, r in typed], typed[0][1],
                                       self.tp.device)
        return QLinear.from_q8_0(raw, raw.shape[0], raw.shape[1] // 34 * 32, self.tp.device)

    def _rows_view(self, lin, a: int, b: int):
        """Rows [a, b) of a dense weight as a sub-weight (zero copy: QLinear
        is qs int8 [N, K] + d fp16 [N, K/32] and MLinear is raw GGUF bytes,
        both row-indexable)."""
        if self.tp.device.type == "mps":
            return lin.rows(a, b)
        from ..quant import QLinear
        return QLinear(lin.qs[a:b], lin.d[a:b])

    def _load_layer(self, il: int) -> _Layer:
        c, tp = self.cfg, self.tp
        p = f"blk.{il}."
        L = _Layer()
        L.is_attn = c.is_attn[il]
        L.attn_norm = self._f32(p + "attn_norm.weight")
        L.post_attn_norm = self._f32(p + "post_attention_norm.weight")
        fr = split_run(c.ffn, tp.world, tp.rank)          # 8704 = 34 x 256, Q8_0-safe
        # S22 C9: one merged gate|up GEMV for decode; the prefill path keeps
        # the separate gate/up weights as zero-copy row slices of the same
        # storage, so `dense_prefill` numerics stay bit-identical to S21.
        L.gate_up = self._q_rows_multi([(p + "ffn_gate.weight", [fr]),
                                        (p + "ffn_up.weight", [fr])])
        L.ffn_gate = self._rows_view(L.gate_up, 0, fr[1])
        L.ffn_up = self._rows_view(L.gate_up, fr[1], 2 * fr[1])
        L.ffn_down = self._q_cols(p + "ffn_down.weight", [fr])
        if L.is_attn:
            # heads split contiguously: rank r takes heads r*n_head_l.., the
            # q|gate 512-row interleave stays intact (Mappa B.2)
            L.q = self._q_rows(p + "attn_q.weight", [split_run(2 * c.n_head * c.head_dim, tp.world, tp.rank)])
            L.k = self._q_rows(p + "attn_k.weight", [split_run(c.n_head_kv * c.head_dim, tp.world, tp.rank)])
            L.v = self._q_rows(p + "attn_v.weight", [split_run(c.n_head_kv * c.head_dim, tp.world, tp.rank)])
            L.q_norm = self._f32(p + "attn_q_norm.weight")
            L.k_norm = self._f32(p + "attn_k_norm.weight")
            # decode: attn_decode scores at scale 1.0 (gemma4 convention), so
            # 1/sqrt(head_dim) rides into the q-norm weight; head_dim 256
            # makes it 2**-4, exact in fp32, so norm_rope(q, q_norm * scale)
            # is bit-identical to the S21 scale-after-norm chain.
            L.q_norm_dec = L.q_norm * self._scale
            L.o = self._q_cols(p + "attn_output.weight", [split_run(c.n_head * c.head_dim, tp.world, tp.rank)])
        else:
            qkv_runs, value_runs, head_ids, head_rows = qkv_parity_runs(
                c.n_key_heads, c.n_value_heads, c.ssm_state, tp.world, tp.rank)
            L.qkv = self._q_rows(p + "attn_qkv.weight", qkv_runs)
            L.gate = self._q_rows(p + "attn_gate.weight", value_runs)
            chans = np.concatenate([np.arange(a, a + l) for a, l in qkv_runs])
            L.conv = self._f32_gather(p + "ssm_conv1d.weight",
                                      (2 * c.n_key_heads * c.ssm_state + c.n_value_heads * c.ssm_state,
                                       c.conv_kernel), chans)   # rows [channel, tap]
            L.ssm_a = self._f32_gather(p + "ssm_a", None, head_ids)
            L.dt_bias = self._f32_gather(p + "ssm_dt.bias", None, head_ids)
            L.alpha_beta = self._q_rows_multi([(p + "ssm_alpha.weight", head_rows),
                                               (p + "ssm_beta.weight", head_rows)])
            nv = len(head_rows)                              # one GEMV (S22), rows [alpha | beta]
            L.alpha = self._rows_view(L.alpha_beta, 0, nv)     # prefill-only slices
            L.beta = self._rows_view(L.alpha_beta, nv, 2 * nv)
            L.ssm_out = self._q_cols(p + "ssm_out.weight", value_runs)
            L.ssm_norm = self._f32(p + "ssm_norm.weight")
        return L

    # ---- caches (C3) ----
    def reset(self):
        """Allocate (or clear) the caches: KV [n_kv_l, max_ctx, head_dim]
        kv_dtype for attention layers; conv history [K-1, qkv_l] and delta
        state [n_value_l, S, S] float32 for DeltaNet layers. The delta
        state and conv history are read on every token, so unlike the KV
        they must be re-zeroed on reuse (gpt-oss reset only reallocates)."""
        c, dev = self.cfg, self.tp.device
        self.n_past = 0
        if getattr(self, "cache", None):
            for L, e in zip(self.layers, self.cache):
                if not L.is_attn:
                    e[0].zero_()
                    e[1].zero_()
            return
        self.cache = []
        for L in self.layers:
            if L.is_attn:
                k = torch.zeros(self.n_kv_l, self.max_ctx, c.head_dim, dtype=self.kv_dtype, device=dev)
                self.cache.append((k, torch.zeros_like(k)))
            else:
                self.cache.append((
                    torch.zeros(c.conv_kernel - 1, self._qkv_l, dtype=torch.float32, device=dev),
                    torch.zeros(self.n_value_l, c.ssm_state, c.ssm_state, dtype=torch.float32, device=dev)))

    def kv_bytes(self) -> int:
        b = 0
        for L, e in zip(self.layers, self.cache):
            if L.is_attn:
                b += e[0].numel() * e[0].element_size() * 2
            else:
                b += sum(t.numel() * t.element_size() for t in e)
        return b

    # ---- embedding and head (C3) ----
    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        """Embedding rows, [T] -> [T, n_embd] float32 (no scaling, Mappa B.9)."""
        local = (ids >= self.v0) & (ids < self.v1)
        rows = self.embed.rows_dequant((ids - self.v0).clamp(0, self.v1 - self.v0 - 1))
        return self.tp.all_reduce(rows * local[:, None])

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        """Final RMSNorm + vocab-split head gathered: [M, n_vocab] float32 on
        every rank. No soft-cap (S19 map B.9)."""
        x = rms_norm(x, self.output_norm, self.cfg.eps)
        return self.tp.all_gather(self.lm_head(x))

    # ---- gated DeltaNet layer (S21 step 2, Mappa A) ----
    def _layer_recurrent(self, il: int, x: torch.Tensor) -> torch.Tensor:
        """One gated DeltaNet layer over a prefill chunk (Mappa A).

        RMSNorm, the qkv/gate/alpha/beta projections in fp32 (dense_prefill,
        same C8 reasoning as gpt-oss), then `deltanet.prefill`: causal conv
        + SiLU and the gated delta rule, holding the conv history and the
        delta state in `self.cache[il]` in place. The key rule inside the
        rank is `h % n_key_l` (S19 map: reproduces global `j % 16`). Then the
        gated per-head RMS norm with silu(z) and `ssm_out` + all-reduce.
        x [T, n_embd] float32 -> block delta [T, n_embd] float32."""
        from .. import deltanet   # Triton at import time only when a GPU path runs
        c, L, tp = self.cfg, self.layers[il], self.tp
        S, Hv, T = c.ssm_state, self.n_value_l, x.shape[0]
        conv_state, state = self.cache[il]
        h = rms_norm(x, L.attn_norm, c.eps)
        qkv = dense_prefill(L.qkv, h)                       # [T, _qkv_l]
        z = dense_prefill(L.gate, h)                        # [T, Hv*S]
        alpha = dense_prefill(L.alpha, h)                   # [T, Hv]
        beta = torch.sigmoid(dense_prefill(L.beta, h))      # Mappa A.3
        g = L.ssm_a * F.softplus(alpha + L.dt_bias)         # ssm_a holds -exp(A_log) (A.4)
        y = deltanet.prefill(qkv, conv_state, L.conv, g, beta, state,
                             self.n_key_l, qk_eps=c.eps)    # [T, Hv, S], scaled 1/sqrt(S)
        y = deltanet.norm_gated(y, z.view(T, Hv, S), L.ssm_norm, c.eps)
        return tp.all_reduce(dense_prefill(L.ssm_out, y.reshape(T, -1)))

    # ---- dense SwiGLU FFN (Mappa B.7/8), shared by both paths ----
    def _ffn(self, il: int, x: torch.Tensor) -> torch.Tensor:
        """post_attention_norm + SwiGLU FFN (fp32) + all-reduce:
        x [T, n_embd] -> block delta [T, n_embd] float32."""
        L, tp = self.layers[il], self.tp
        h = rms_norm(x, L.post_attn_norm, self.cfg.eps)
        g = dense_prefill(L.ffn_gate, h)
        u = dense_prefill(L.ffn_up, h)
        return tp.all_reduce(dense_prefill(L.ffn_down, F.silu(g) * u))

    # ---- full attention layer (S21 step 3, Mappa B) ----
    def _attention(self, il: int, q, k, v, pos: torch.Tensor, pos0: int) -> torch.Tensor:
        """q [T, Hq, D]; k, v [T, Hkv, D], already normed and roped (fp32).
        Stores k/v in the layer's KV cache and runs `attn_prefill` (dense
        causal, no sliding window, no sinks; scale 1/sqrt(head_dim), Mappa
        B.5). Returns [T, Hq*D] float32."""
        kc, vc = self.cache[il]
        T = q.shape[0]
        kc[:, pos0:pos0 + T] = k.transpose(0, 1).to(kc.dtype)
        vc[:, pos0:pos0 + T] = v.transpose(0, 1).to(vc.dtype)
        kp = torch.arange(pos0 + T, device=q.device)
        return attn_prefill(q, kc[:, :pos0 + T], vc[:, :pos0 + T], kp, pos, 0, self._scale)

    def _layer_attn(self, il: int, x: torch.Tensor, pos: torch.Tensor, pos0: int) -> torch.Tensor:
        """RMSNorm, joint q|gate projection (512 rows per head: q 256 then
        gate 256, Mappa B.2), per-head RMS q/k norms before RoPE (B.3),
        partial NEOX RoPE on the first n_rot dims (B.4), dense causal GQA
        (kv-head = h/6 contiguous, B.5), output gate attn_out *=
        sigmoid(gate) before `attn_output` (B.6) + all-reduce.
        x [T, n_embd] float32 -> block delta [T, n_embd] float32."""
        c, L, tp = self.cfg, self.layers[il], self.tp
        T, Hq, Hkv, D = x.shape[0], self.n_head_l, self.n_kv_l, c.head_dim
        h = rms_norm(x, L.attn_norm, c.eps)
        qg = dense_prefill(L.q, h).view(T, Hq, 2 * D)
        q, gate = qg[..., :D], qg[..., D:]
        k = dense_prefill(L.k, h).view(T, Hkv, D)
        v = dense_prefill(L.v, h).view(T, Hkv, D)
        q = rms_norm(q, L.q_norm, c.eps)
        k = rms_norm(k, L.k_norm, c.eps)
        cos, sin = self.cos[pos], self.sin[pos]
        q = rope_neox(q, cos, sin)
        k = rope_neox(k, cos, sin)
        a = self._attention(il, q, k, v, pos, pos0)
        a = a * torch.sigmoid(gate).reshape(T, Hq * D)
        return tp.all_reduce(dense_prefill(L.o, a))

    # ---- C3 driver ----
    @torch.inference_mode()
    def forward(self, tokens: list[int], chunk: int = 512, all_logits: bool = False) -> torch.Tensor:
        """Append tokens to the context; return the logits of the last token
        ([n_vocab]) or of every token ([len(tokens), n_vocab]).

        Layer loop (S19 map B): x += attn_block(x); x += FFN(rms_norm(x,
        post_attn_norm)); the FFN residual re-adds the pre-norm value."""
        c, dev = self.cfg, self.tp.device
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
            for il in range(c.n_layer):
                blk = (self._layer_attn(il, x, pos, pos0) if self.layers[il].is_attn
                       else self._layer_recurrent(il, x))
                x = x + blk
                x = x + self._ffn(il, x)
            self.n_past += len(part)
            if self.hidden_hook is not None:      # C11: one call per piece, every row normed
                self.hidden_hook(part, rms_norm(x, self.output_norm, c.eps), pos0)
            if all_logits:
                outs.append(self.logits(x))
        self.last_hidden = rms_norm(x[-1:], self.output_norm, c.eps)   # C11: [1, D]
        if all_logits:
            return torch.cat(outs)
        return self.logits(x[-1:])[0]

    # ---- decode (T == 1) path: fused Triton kernels, optional XPUGraph (S22) ----
    def _init_decode(self):
        """Static decode inputs (gemma4 pattern): written to pinned host
        memory and copied to the device once per token, so one XPUGraph
        replay works at any position/length."""
        dev = self.tp.device
        # token, position (= KV slot), keys visible to attn_decode (pos + 1).
        # `pin_memory()` raises on the CPU test container (XPU backend
        # compiled, zero devices), so pin only where an accelerator exists;
        # a plain host tensor copies identically without a graph.
        self._host = torch.zeros(3, dtype=torch.long)
        if torch.xpu.is_available():
            self._host = backend.pin(self._host)
        self._dbuf = torch.zeros(3, dtype=torch.long, device=dev)
        self._graph = None
        self._graph_out = None

    def _decode_body(self) -> torch.Tensor:
        """One decode step, fully fused (S22 C9): every per-token op is a
        single kernel — QLinear GEMVs, `deltanet.decode`, norm_rope into the
        KV slot + attn_decode, `gates`/`norm_gated_decode`, `res_norm`,
        `silu_mul_gu` — with token/position/length read from `self._dbuf`, so
        the whole step (xccl all-reduces included) is XPUGraph-capturable.
        The gate/up and alpha/beta projections are merged into single GEMVs
        (prefill keeps the row slices); the attention score scale rides in
        `q_norm_dec`. Returns logits [1, n_vocab] float32."""
        from .. import deltanet, kernels as K   # Triton at call time: module header note
        c, tp, eps = self.cfg, self.tp, self.cfg.eps
        S, Hv = c.ssm_state, self.n_value_l
        Hq, Hkv, D = self.n_head_l, self.n_kv_l, c.head_dim
        b = self._dbuf
        tok, pos, n_past1 = b[0:1], b[1:2], b[2:3]
        x = self.embed_tokens(tok)
        h = K.rms_norm(x, self.layers[0].attn_norm, eps)
        for il, L in enumerate(self.layers):
            if L.is_attn:
                kc, vc = self.cache[il]
                qg = L.q(h)                                  # [1, Hq*2D], q|gate interleaved
                q = K.norm_rope(qg.view(1, Hq, 2 * D)[..., :D], L.q_norm_dec, eps,
                                self.cos, self.sin, pos)     # [1, Hq, D], scale folded in
                K.norm_rope(L.k(h).view(1, Hkv, D), L.k_norm, eps, self.cos, self.sin,
                            pos, out=kc, slot=pos)
                # V is cached RAW (S21 semantics): `norm_rope` always applies
                # its RMSNorm (gemma4 caches normalized V), so the value row
                # goes in through a plain scatter into the fp16 cache slot.
                vc.index_copy_(1, pos, L.v(h).view(1, Hkv, D)
                               .transpose(0, 1).to(vc.dtype))
                a = K.attn_decode(q.view(Hq, D), kc, vc, n_past1,
                                  self._nsp_full, self._split_full)   # [Hq, D]
                blk = tp.all_reduce(L.o(K.sigmoid_gate(a.view(1, Hq * D), qg, D)))
            else:
                conv_state, state = self.cache[il]
                qkv, z = L.qkv(h), L.gate(h)                 # [1, _qkv_l], [1, Hv*S]
                g, beta = deltanet.gates(L.alpha_beta(h)[0], L.ssm_a, L.dt_bias)
                y = deltanet.decode(qkv[0], conv_state, L.conv, g, beta, state,
                                    self.n_key_l, qk_eps=eps)         # [Hv, S], 1/sqrt(S)
                y = deltanet.norm_gated_decode(y, z.view(Hv, S), L.ssm_norm, eps)
                blk = tp.all_reduce(L.ssm_out(y.view(1, -1)))
            x, h = K.res_norm(x, blk, L.post_attn_norm, eps)
            d = tp.all_reduce(L.ffn_down(K.silu_mul_gu(L.gate_up(h))))
            w_next = self.layers[il + 1].attn_norm if il + 1 < c.n_layer else self.output_norm
            x, h = K.res_norm(x, d, w_next, eps)
        self.last_hidden = h        # C11: [1, D] after the final norm (static with a graph)
        return tp.all_gather(self.lm_head(h))

    @torch.inference_mode()
    def decode(self, token: int) -> torch.Tensor:
        """One generated token: logits [n_vocab] float32 on every rank. With
        use_graph the step is captured on the first call and replayed
        afterwards (the result is overwritten by the next call)."""
        if self.n_past >= self.max_ctx:
            raise ValueError(f"context full ({self.n_past} >= {self.max_ctx})")
        pos = self.n_past
        self._host[0], self._host[1], self._host[2] = token, pos, pos + 1
        self._dbuf.copy_(self._host)
        if not self.use_graph:
            out = self._decode_body()
        else:
            if self._graph is None:
                self._capture()
            self._graph.replay()
            out = self._graph_out
        self.n_past += 1
        if self.hidden_hook is not None:          # C11: the single token just added
            self.hidden_hook([token], self.last_hidden, pos)
        return out[0]

    def _capture(self):
        """gemma4's side-stream warm-up + capture, with one qwen35 extra: the
        DeltaNet conv histories and delta states update **in place**, so the
        warm-up runs corrupt them (KV slots are harmless: the replay rewrites
        the same pos). Snapshot before the warm-up, restore after — the
        capture itself only records."""
        dev = self.tp.device
        states = [e for L, e in zip(self.layers, self.cache) if not L.is_attn]
        snaps = [(e[0].clone(), e[1].clone()) for e in states]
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
        self._graph = g
        for e, (cs, st) in zip(states, snaps):    # undo the warm-up's state updates
            e[0].copy_(cs)
            e[1].copy_(st)

    # ---- verify (2 <= T <= spec_max) and rollback (C11, S35) ----
    def _init_verify(self) -> None:
        """The static buffers of `verify`, taken on the first one (3.4: with the
        speculative path off nothing about the model changes, its memory included).

        The heart is one `[spec_max, n_value_l, S, S]` float32 buffer per recurrent
        layer: a delta state cannot be rewound, so `deltanet.verify` writes the
        state after **every** token of the block and `rollback` copies the one the
        kept prefix ends on into the live state (3.8). Next to it
        `[spec_max, _qkv_l]` keeps the block's raw conv inputs, from which
        `rollback` rebuilds the conv history (`conv_rebuild`). Both are static
        because a captured step records their addresses (C11).

        The attention side needs no saved rows: qwen35's caches are **full**, not
        a ring (3.7), so `kv_key_pos` reports every slot at or past `n_past` as
        empty and a rejected row is neither read later nor in need of a restore."""
        if getattr(self, "_vbuf", None) is not None:
            return
        c, dev, T = self.cfg, self.tp.device, self.spec_max
        pin = torch.xpu.is_available()        # pin_memory() raises with no device (S22)
        self._vhost = torch.zeros(1 + T, dtype=torch.long)
        self._v32host = torch.zeros(1, dtype=torch.int32)
        if pin:
            self._vhost, self._v32host = backend.pin(self._vhost), backend.pin(self._v32host)
        self._vbuf = torch.zeros(1 + T, dtype=torch.long, device=dev)     # pos0, the T tokens
        self._varange = torch.arange(T, device=dev)
        # one int32 for `pos0`, also the `n_len` `attn_verify` scans: a verified
        # block stays inside max_ctx, so pos0 < max_ctx and clamping is identity
        self._v32 = torch.zeros(1, dtype=torch.int32, device=dev)
        self._vkey = torch.zeros(self.max_ctx, dtype=torch.int32, device=dev)
        self._vkj = torch.arange(self.max_ctx, dtype=torch.int32, device=dev)
        self._vws: dict = {}                                             # (T, nsp, D) -> attn_verify work
        self._vhist = torch.zeros(c.conv_kernel - 1, self._qkv_l, dtype=torch.float32, device=dev)
        self._vstates, self._vraw, self._vnew_k, self._vnew_v = [], [], [], []
        for L in self.layers:
            if L.is_attn:
                self._vstates.append(None)
                self._vraw.append(None)
                # the rows the write would put in the cache, in cache dtype: `decode`
                # reads back the fp16 cache, so `verify` must score the same fp16 rows
                self._vnew_k.append(torch.zeros(T, self.n_kv_l, c.head_dim,
                                                dtype=self.kv_dtype, device=dev))
                self._vnew_v.append(torch.zeros(T, self.n_kv_l, c.head_dim,
                                                dtype=self.kv_dtype, device=dev))
            else:
                self._vstates.append(torch.zeros(T, self.n_value_l, c.ssm_state, c.ssm_state,
                                                 dtype=torch.float32, device=dev))
                self._vraw.append(torch.zeros(T, self._qkv_l, dtype=torch.float32, device=dev))
                self._vnew_k.append(None)
                self._vnew_v.append(None)
        self._spec_bytes = sum(t.numel() * t.element_size()
                               for t in self._vstates + self._vraw + self._vnew_k + self._vnew_v
                               if t is not None)
        self._spec_bytes += self._vhist.numel() * self._vhist.element_size()

    def _fill_vtables(self) -> None:
        """The `key_pos` table from the `pos0` sitting in `_v32`: `kv_key_pos`'s
        full-cache branch (slot j is position j, `-1` once the context ends), read
        from a device tensor and written in place, so a captured step rebuilds it
        at every replay (3.4: nothing inside a graph may read the host)."""
        pos0 = self._v32[0:1]
        self._vkey.copy_(self._vkj).masked_fill_(self._vkj >= pos0, -1)

    def _vprobe(self, what: str) -> None:
        """S36's diagnosis of a `verify` that eats the device, off unless `PYI_VERIFY_SYNC=1`
        (see `verify_sync_flag`). Waits for the work already queued on this rank's device and
        then names the operation about to be queued, so **the last line in the log is the
        operation that never came back**: a fault raises inside the wait that precedes the next
        line, and a hang leaves this line as the last one for the caller's watchdog to stack.

        Job S36-5 is why this exists: both ranks' last instrumented line was `517 verify T=4`
        with no `done`, and nothing between `bench/spec_bench.py`'s `--instrument` (which wraps
        `verify` from outside) and `tests/gpu/_qwen35_spec_worker.py` (which never reaches the
        bench's situation) could say which of the ~450 operations one `_verify_body` queues did
        it. The line carries the addresses of the buffers that operation reads, because the
        reading this diagnosis was asked for is "old address or wrong size": `parallel.TP`'s
        collective buffers (`_bufs`, read here, never touched -- the fix, if any, is not in
        this file) and the layer's own cache/rows/state. `body` is the geometry line, once per
        `verify`: T, pos0, the widths of every static buffer, and the `_buf` map.

        One host wait per operation (~500 per `verify`), so a probed pass is a diagnosis and
        never a measurement: the S36 job keeps its JSON out of the table."""
        if what == "body":
            self._vprobe_n += 1
        backend.synchronize(self.tp.device)
        if what == "body":
            bufs = " ".join(f"{k}/{str(dt).split('.')[-1]}=0x{b.data_ptr():012x}"
                            for (k, dt), b in sorted(getattr(self.tp, "_bufs", {}).items(),
                                                     key=lambda kv: str(kv[0]))) or "none"
            lh = self.last_hidden
            say = (f"[vprobe r{self.tp.rank}] verify {self._vprobe_n} T={self._vT}"
                   f" pos0={int(self._v32[0])} n_past={self.n_past}"
                   f" ctx={self.max_ctx} split={self._split_full}/{self._nsp_full}"
                   f" graph={'yes' if getattr(self, '_graph', None) is not None else 'no'}"
                   f" ws={sorted(self._vws)}"
                   f" last_hidden={'-' if lh is None else hex(lh.data_ptr())} {bufs}")
        else:
            say = f"[vprobe r{self.tp.rank}] verify {self._vprobe_n} {what}"
        print(say, flush=True)

    def _verify_body(self) -> torch.Tensor:
        """One pass over the T rows in `_vbuf` (C11): `_decode_body`'s fused chain
        widened to T rows with `QLinear.gemm` (one weight read for the whole
        block, S29), `attn_verify` (S31) against the read-only KV cache plus the
        new rows in a side buffer, and `deltanet.verify` (S35 step 1) writing the
        state of every token into the layer's static buffer.

        Nothing here is new maths: projections, gate folding, the raw V cache and
        the `res_norm` residual chain are the decode ones, and `norm_gated` the
        prefill one (a torch per-head RMSNorm, no decode-only fused twin). The
        cache is written after attention, and `n_past` is advanced by `verify`,
        not here, so the pass reads and writes the same state `_decode_body`
        would."""
        from .. import deltanet, kernels as K   # Triton at call time: module header note
        c, tp, eps = self.cfg, self.tp, self.cfg.eps
        S, Hv = c.ssm_state, self.n_value_l
        Hq, Hkv, D = self.n_head_l, self.n_kv_l, c.head_dim
        T = self._vT
        # `PYI_VERIFY_SYNC` (see `_vprobe`): `p` stays None on a normal run, so no probe
        # string is ever built and the only cost is one `if` per operation.
        p = self._vprobe if self._vsync else None
        if p:
            p("body")
        self._fill_vtables()
        if p:
            p("fill_vtables (key_pos from pos0)")
        pos0 = self._v32[0:1]
        pos = self._vbuf[0] + self._varange[:T]            # row i sits at pos0 + i
        if p:
            p("embed_tokens")
        x = self.embed_tokens(self._vbuf[1:1 + T])
        if p:
            p("rms_norm (input rows)")
        h = K.rms_norm(x, self.layers[0].attn_norm, eps)
        ws = self._vws.get((T, self._nsp_full, D))
        if ws is None:                                    # static from here on (C11)
            if p:
                p("attn workspace alloc")
            n = T * Hq * self._nsp_full
            self._vws[(T, self._nsp_full, D)] = ws = (torch.empty(n, device=tp.device),
                                                      torch.empty(n, device=tp.device),
                                                      torch.empty(n * D, device=tp.device))
        for il, L in enumerate(self.layers):
            if L.is_attn:
                kc, vc = self.cache[il]
                if p:
                    p(f"L{il} attn q.gemm (kc 0x{kc.data_ptr():x})")
                qg = L.q.gemm(h)                                   # [T, Hq*2D], q|gate interleaved
                if p:
                    p(f"L{il} attn q.norm_rope (cos 0x{self.cos.data_ptr():x})")
                q = K.norm_rope(qg.view(T, Hq, 2 * D)[..., :D], L.q_norm_dec, eps,
                                self.cos, self.sin, pos)           # [T, Hq, D], scale folded in
                kn, vn = self._vnew_k[il][:T], self._vnew_v[il][:T]
                if p:
                    p(f"L{il} attn k.gemm+norm_rope (kn 0x{kn.data_ptr():x})")
                K.norm_rope(L.k.gemm(h).view(T, Hkv, D), L.k_norm, eps,
                            self.cos, self.sin, pos, out=kn)
                if p:
                    p(f"L{il} attn v.gemm (vn 0x{vn.data_ptr():x})")
                vn.copy_(L.v.gemm(h).view(T, Hkv, D))              # V is cached raw (S21)
                if p:
                    p(f"L{il} attn_verify (ws 0x{ws[0].data_ptr():x}, vkey"
                      f" 0x{self._vkey.data_ptr():x})")
                a = K.attn_verify(q, kc, vc, kn, vn, self._vkey, pos0, pos0, 0,
                                  self._nsp_full, self._split_full, ws=ws)   # [T, Hq, D]
                if p:
                    p(f"L{il} attn cache index_copy_")
                kc.index_copy_(1, pos, kn.transpose(0, 1))         # visible from the next step on
                vc.index_copy_(1, pos, vn.transpose(0, 1))
                if p:
                    p(f"L{il} attn o.gemm+sigmoid_gate")
                blk = tp.all_reduce(L.o.gemm(K.sigmoid_gate(a.reshape(T, Hq * D), qg, D)))
            else:
                conv_state, state = self.cache[il]
                if p:
                    p(f"L{il} delta qkv.gemm+gate.gemm (conv 0x{conv_state.data_ptr():x}"
                      f" state 0x{state.data_ptr():x})")
                qkv, z = L.qkv.gemm(h), L.gate.gemm(h)             # [T, _qkv_l], [T, Hv*S]
                if p:
                    p(f"L{il} delta alpha_beta.gemm+gates")
                ab = L.alpha_beta.gemm(h)                          # [T, 2*Hv] = [alpha | beta]
                # `deltanet.verify` reads g and beta with one shared row stride, so both
                # rows of the merged projection leave it contiguous (an eager sigmoid on a
                # slice would otherwise keep the slice's stride)
                g = (L.ssm_a * F.softplus(ab[:, :Hv] + L.dt_bias)).contiguous()
                beta = torch.sigmoid(ab[:, Hv:]).contiguous()
                if p:
                    p(f"L{il} delta vraw.copy_")
                self._vraw[il][:T].copy_(qkv)                      # for rollback's conv history
                if p:
                    p(f"L{il} deltanet.verify (states 0x{self._vstates[il].data_ptr():x})")
                y, _ = deltanet.verify(qkv, conv_state, L.conv, g, beta, state,
                                       self.n_key_l, qk_eps=eps, states=self._vstates[il])
                if p:
                    p(f"L{il} deltanet.norm_gated")
                y = deltanet.norm_gated(y.view(T, Hv, S), z.view(T, Hv, S), L.ssm_norm, eps)
                if p:
                    p(f"L{il} delta ssm_out.gemm")
                blk = tp.all_reduce(L.ssm_out.gemm(y.reshape(T, -1)))
            if p:
                p(f"L{il} res_norm+ffn.gemm+all_reduce")
            x, h = K.res_norm(x, blk, L.post_attn_norm, eps)
            d = tp.all_reduce(L.ffn_down.gemm(K.silu_mul_gu(L.gate_up.gemm(h))))
            w_next = self.layers[il + 1].attn_norm if il + 1 < c.n_layer else self.output_norm
            x, h = K.res_norm(x, d, w_next, eps)
        if p:
            p("lm_head.gemm")
        self.last_hidden = h        # C11: [T, D] after the final norm, every row of the verify
        logits = self.lm_head.gemm(h)
        if p:
            p("all_gather (logits)")
        return tp.all_gather(logits)

    @torch.inference_mode()
    def verify(self, tokens: list[int]) -> torch.Tensor:
        """C11: append 2..spec_max tokens like `forward`, one kernel pass, and return
        the logits after each of them ([T, n_vocab] float32, equal on every rank).

        Every DeltaNet layer keeps what the block produced -- the state of each
        token and its raw conv rows -- in the buffers of `_init_verify`, and
        leaves the live state and history alone: `rollback` is what moves a
        prefix of the block back into them, so a `verify` that is never rolled
        back leaves the model behind `n_past` and the next `verify` refuses to
        run. Every choice here is host-side (T, `n_past`, `max_ctx`), so both
        ranks of a TP run take the same path and call the same collectives (3.4)."""
        T = len(tokens)
        if not 2 <= T <= self.spec_max:
            raise ValueError(f"verify needs 2..{self.spec_max} tokens, got {T}")
        if self._vmark is not None:
            raise ValueError("the previous verify is still waiting for its rollback")
        if self.n_past + T > self.max_ctx:
            raise ValueError(f"context full ({self.n_past} + {T} > {self.max_ctx})")
        self._init_verify()
        pos0 = self.n_past
        h = self._vhost
        h[0] = pos0
        for i, t in enumerate(tokens):
            h[1 + i] = t
        self._vbuf.copy_(h)
        self._v32host[0] = pos0
        self._v32.copy_(self._v32host)
        self._vT = T
        out = self._verify_body()
        self.n_past = pos0 + T
        self._vmark = (pos0, T)
        return out                                 # [T, n_vocab]: row i = logits after tokens[i]

    @torch.inference_mode()
    def rollback(self, n: int) -> None:
        """C11: bring the context back to `n` tokens, right after a `verify` that
        started at `pos0` and wrote T rows (`pos0 + 1 <= n <= pos0 + T`).

        Per recurrent layer: the live delta state becomes the buffer row of the
        last kept token, and the conv history is rebuilt from the old one plus
        the kept raw rows (`conv_rebuild`) -- the trap of the card, since the
        history is K-1 rows that a rejected token pushed around. The attention
        layers need nothing (their caches are full: `kv_key_pos` hides every slot
        at or past `n_past`), so `n_past` is the only thing that moves there.

        Unlike a ring model, `n == n_past` is **not** a no-op here: `verify`
        never touched the states, so committing the last kept row is exactly the
        work this call has to do for a fully accepted block."""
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
        keep = n - pos0                                    # 1..T tokens of the block are real
        for il, L in enumerate(self.layers):
            if L.is_attn:
                continue
            conv_state, state = self.cache[il]
            state.copy_(self._vstates[il][keep - 1])
            conv_rebuild(keep, conv_state, self._vraw[il][:T], conv_state, self._vhist)
        self.n_past = n

    def memory_report(self) -> dict:
        """Bytes on this GPU (C3), the speculative buffers included once a `verify`
        has taken them (C11, S35: `spec_max` states per recurrent layer)."""
        spec = getattr(self, "_spec_bytes", 0)
        return {"weights": self._weights_bytes,
                "cache": self.kv_bytes(),
                "scratch": self._scratch_bytes,
                "spec": spec,
                "device_total": self._weights_bytes + self.kv_bytes() + self._scratch_bytes + spec}
