"""S44 step 3: the Qwen35 torch path on MPS against the CPU reference, layer
by layer (the card: "2 layer, uno ricorrente e uno di attenzione" — the view
below keeps the first four blocks, three recurrent and the first attention
one, and compares the hidden state after every layer).

The CPU reference is the same code with dense fp32 weights dequantized from
the same GGUF bytes (`ref_dequant`, gguf-py: the reference of 3.4). Two
weight precisions, as in `test_gemma4_layers.py` (numbers in the report):
- `fp32-weights`: the reference in fp32. The MPS prefill dequantizes the
  quantized weights to bf16 and matmuls in bf16 (C18), so the difference is
  the rounding of those (the F32 weights — norms, conv, ssm_a, alpha/beta —
  stay fp32 on both sides);
- `bf16-weights`: the same bytes rounded to bf16 and the same bf16 matmul on
  the CPU. What is left is the accumulation inside the MPS kernels.

`deltanet.prefill` has no CPU implementation on the Mac (no Triton, C16), so
the reference replaces it with the vectorized torch chain of `deltanet.py`
(`conv_prefill` -> `l2norm_qk` -> `delta_prefill`), the references the Triton
and the Metal kernels reproduce, with the same in-place contract; the MPS run
keeps the real dispatch (test_deltanet_mps.py checks the twins against these
same references to ~1e-7). Skipped everywhere but the Mac.
"""
from pathlib import Path

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS not available (not the Mac)")

from pynference import deltanet
from pynference.gguf import GGUFFile
from pynference.models.qwen35 import Qwen35, Qwen35Config
from pynference.parallel import TP
from pynference.quant.ref import ref_dequant
from pynference.quant.types import TYPES
from pynference.tokenizer import BPETokenizer

QWEN35_27B = "/Volumes/Home/Alvise/gguf/Qwen3.8-27B-Q4_0.gguf"
PROMPT = "The history of the Roman Empire began in"
N_LAYERS = 4                     # blk.0-2 recurrent, blk.3 attention (is_attn = (il+1) % 4)
# Measured on the first four blocks of the 27B (S44, report): 1.4e-3 against
# the fp32 reference and 1.1e-3 against the bf16 one, growing slowly over the
# layers. Seven times that, so a real divergence (a wrong head gather, a
# transposed weight) fails while the two precisions pass.
REL_TOL = 1e-2


class _View:
    """The part of a `GGUFFile` a four-layer model reads: the first `n_main`
    blocks and the shared tensors, so the small model holds exactly the
    weights of the first layers of the real one. `block_count` reports
    `n_main + mtp` so `Qwen35Config.from_gguf` derives `n_main` layers (the
    MTP block of the real file is never kept and never run, D4)."""

    def __init__(self, g: GGUFFile, n_main: int):
        self._g = g
        self.n_main = n_main
        mtp = min(int(g.get("nextn_predict_layers", 0)), 1)
        self.block_count = n_main + mtp
        self.tensors = {k: v for k, v in g.tensors.items()
                        if not k.startswith("blk.") or int(k.split(".")[1]) < n_main}

    def get(self, key, default=None):
        if key == "block_count":
            return self.block_count
        return self._g.get(key, default)

    def raw(self, name):
        return self._g.raw(name)

    def rows(self, name, r0, r1):
        return self._g.rows(name, r0, r1)


class _CpuTP:
    """`TP` of a single CPU rank: `TP()` picks the machine's accelerator, and
    this test needs the two devices in the same process."""

    world, rank = 1, 0
    device = torch.device("cpu")

    @property
    def is_main(self):
        return True

    def split(self, n):
        return (0, n)

    def all_reduce(self, x):
        return x

    def all_gather(self, x):
        return x


def _bf16(w: torch.Tensor) -> torch.Tensor:
    """The bf16 rounding of C18, kept in fp32: the values `MLinear` holds and
    multiplies (it dequantizes the weights to bf16 and casts the activations)."""
    return w.to(torch.bfloat16).float()


class _RefDense:
    """y = x @ W^T for W [N, K] fp32 on the CPU: the reference of `MLinear`
    (same interface, same numbers up to the quantization). With `bf16` the
    weights and the activations go through the bf16 rounding of the MPS
    prefill too, so the run differs from the MPS one only by the kernels
    themselves. The F32 weights of Qwen never take the bf16 path (C18)."""

    def __init__(self, w: torch.Tensor, bf16: bool = False):
        self.w = _bf16(w) if bf16 else w
        self.wb = w.to(torch.bfloat16) if bf16 else None
        self.bf16 = bf16
        self.N, self.K = w.shape

    def __call__(self, x):
        x = x.reshape(-1, self.K)
        if not self.bf16:
            return x @ self.w.T
        # what `MLinear` does for M > 1: bf16 operands, bf16 result (torch
        # accumulates in fp32), then float
        return (x.to(torch.bfloat16) @ self.wb.T).float()

    def gemm(self, x):
        return self(x)

    def rows(self, a, b):
        return _RefDense(self.w[a:b], self.bf16)

    def rows_dequant(self, idx):
        return self.w[idx.detach().to(torch.long).cpu()]

    def dequant(self, out=None):
        return self.w.to(torch.bfloat16)


class _RefRows(_RefDense):
    """The tied-free embedding / output head of the CPU reference: it
    dequantizes only the rows it is asked for (the full [n_vocab, n_embd] in
    fp32 would cost gigabytes and the layer test never runs the output
    head)."""

    def __init__(self, g: GGUFFile, name: str, n: int, k: int, bf16: bool = False):
        self.g, self.name, self.N, self.K, self.bf16 = g, name, n, k, bf16

    def rows_dequant(self, idx):
        idx = idx.detach().to(torch.long).cpu()
        first = int(idx.min())
        raw = self.g.rows(self.name, first, int(idx.max()) + 1)
        w = torch.from_numpy(ref_dequant(raw, self.g.tensors[self.name].type))
        return _bf16(w[idx - first]) if self.bf16 else w[idx - first]

    def __call__(self, x):
        raise NotImplementedError("this test compares the layers, not the logits")


class _CpuQwen35(Qwen35):
    """`Qwen35` with dense fp32 weights dequantized (`ref_dequant`) on the
    CPU: the reference of the MPS run. The loaders' XPU branches need Q8_0 +
    QLinear/Triton, which this file (Q4_0/Q4_1/Q5_K/Q6_K mixed) and the Mac
    have neither of; both paths hold the same bytes."""

    def __init__(self, *a, bf16: bool = False, **kw):
        self.bf16 = bf16
        super().__init__(*a, **kw)

    def _flag(self, qtype: str) -> bool:
        """The bf16 rounding applies to the quantized types only: `MLinear`
        multiplies F32 in fp32 (mps/quant.py)."""
        return self.bf16 and qtype != "F32"

    def _dense(self, qtype: str, raw: np.ndarray) -> _RefDense:
        w = torch.from_numpy(ref_dequant(np.ascontiguousarray(raw), qtype))
        return _RefDense(w.contiguous(), self._flag(qtype))

    def _q_rows(self, name, runs, cols=None):
        if name in ("token_embd.weight", "output.weight"):
            t = self.g.tensors[name]
            return _RefRows(self.g, name, t.shape[1], t.shape[0], self.bf16)
        t = self.g.tensors[name]
        raw = np.concatenate([self.g.rows(name, a, a + l) for a, l in runs], axis=0)
        if cols:
            ty = TYPES[t.type]
            raw = raw[:, cols[0] // ty.block * ty.block_bytes:
                         cols[1] // ty.block * ty.block_bytes]
        return self._dense(t.type, raw)

    def _q_cols(self, name, col_runs):
        t = self.g.tensors[name]
        ty = TYPES[t.type]
        N = t.shape[1]
        parts = [self.g.rows(name, 0, N)[:, a // ty.block * ty.block_bytes:
                                        (a + l) // ty.block * ty.block_bytes]
                 for a, l in col_runs]
        return self._dense(t.type, np.concatenate(parts, axis=1))

    def _q_rows_multi(self, parts):
        # this file stacks one qtype per call (gate|up Q4_0, alpha|beta F32),
        # so one bf16 flag serves the whole stack (C18: F32 stays fp32)
        typed = [(self.g.tensors[name].type,
                  np.concatenate([self.g.rows(name, a, a + l) for a, l in runs], axis=0))
                 for name, runs in parts]
        assert len({q for q, _ in typed}) == 1, "the reference stacks one qtype"
        q, _ = typed[0]
        return _RefDense(
            torch.cat([torch.from_numpy(ref_dequant(r, q)) for _, r in typed]).contiguous(),
            self._flag(q))

    def _rows_view(self, lin, a: int, b: int):
        return lin.rows(a, b)


def _prefill_cpu_ref(x, conv_state, w, g, beta, state, n_key_heads, qk_eps=1e-6):
    """The CPU stand-in of `deltanet.prefill` (no Triton on the Mac): the
    vectorized torch chain of `deltanet.py` — conv -> split q|k|v -> l2norm
    q/k -> delta rule — with the same in-place contract (`conv_state` and
    `state` updated on the spot)."""
    T, C = x.shape
    H_v, S, _ = state.shape
    H_k = n_key_heads
    y, new_hist = deltanet.conv_prefill(x, conv_state, w)
    conv_state.copy_(new_hist)
    q = deltanet.l2norm_qk(y[:, :H_k * S].contiguous().view(T, H_k, S), qk_eps)
    k = deltanet.l2norm_qk(y[:, H_k * S:2 * H_k * S].contiguous().view(T, H_k, S), qk_eps)
    v = y[:, 2 * H_k * S:].contiguous().view(T, H_v, S)
    out, _ = deltanet.delta_prefill(q, k, v, g, beta, state, state_out=state)
    return out


@pytest.fixture()
def dispatch_ref(monkeypatch):
    """`deltanet.prefill` on a CPU tensor runs the reference chain; on MPS it
    keeps the real dispatch (the MPS twins), so the MPS run is untouched."""
    orig = deltanet.prefill

    def wrapper(x, conv_state, w, g, beta, state, n_key_heads, qk_eps=1e-6):
        if x.device.type == "mps":
            return orig(x, conv_state, w, g, beta, state, n_key_heads, qk_eps=qk_eps)
        return _prefill_cpu_ref(x, conv_state, w, g, beta, state, n_key_heads,
                                qk_eps=qk_eps)

    monkeypatch.setattr(deltanet, "prefill", wrapper)


def _layers_out(model, ids):
    """The hidden state after the embedding and after every layer (T tokens,
    one prefill from position 0), as fp32 CPU tensors. The loop is the one of
    `Qwen35.forward` (residual: x += attn_block(x); x += FFN(x))."""
    dev = model.tp.device
    model.reset()
    pos = torch.arange(len(ids), dtype=torch.long, device=dev)
    x = model.embed_tokens(torch.tensor(ids, dtype=torch.long, device=dev))
    xs = [x.detach().float().cpu()]
    for il in range(model.cfg.n_layer):
        blk = (model._layer_attn(il, x, pos, 0) if model.layers[il].is_attn
               else model._layer_recurrent(il, x))
        x = x + blk
        x = x + model._ffn(il, x)
        xs.append(x.detach().float().cpu())
    return xs


def _rel(a, ref):
    return ((a - ref).abs().max() / ref.abs().max().clamp_min(1e-12)).item()


@pytest.mark.skipif(not Path(QWEN35_27B).is_file(), reason=f"{QWEN35_27B} not on this Mac")
@pytest.mark.parametrize("bf16", [False, True], ids=["fp32-weights", "bf16-weights"])
def test_qwen35_layers_cpu_vs_mps(bf16, dispatch_ref):
    full = GGUFFile(QWEN35_27B)
    ids = BPETokenizer(full).encode(PROMPT)[:8]
    assert len(ids) == 8, ids
    g = _View(full, N_LAYERS)
    cfg = Qwen35Config.from_gguf(g)
    assert cfg.n_layer == N_LAYERS and cfg.is_attn == [False, False, False, True]

    # The CPU reference first: it is freed before the MPS model is built, so
    # the two never hold memory at the same time.
    cpu = _CpuQwen35(g, _CpuTP(), max_ctx=64, bf16=bf16)
    ref = _layers_out(cpu, ids)
    del cpu
    mps = Qwen35(g, TP(), max_ctx=64)
    mps.fast_decode = False                              # the torch path, like the forward test
    got = _layers_out(mps, ids)
    torch.mps.synchronize()
    del mps, g
    torch.mps.empty_cache()

    assert len(ref) == len(got) == N_LAYERS + 1
    names = (["embed"] + [f"layer {i}{' (attn)' if cfg.is_attn[i] else ''}"
                          for i in range(N_LAYERS)])
    print(f"{'':14s} {'max |diff|':>12s} {'rel':>10s} {'max |ref|':>12s}")
    for name, a, b in zip(names, got, ref):
        err = (a - b).abs().max().item()
        rel = _rel(a, b)
        print(f"{name:14s} {err:12.3e} {rel:10.3e} {b.abs().max().item():12.3e}")
        assert rel <= REL_TOL, f"{name}: relative difference {rel:.3e} > {REL_TOL}"