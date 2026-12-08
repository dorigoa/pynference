"""S43 step 2: the Gemma4 torch path on MPS against the CPU reference, layer by
layer. A two-layer `Gemma4` (the first two blocks of the same GGUF, so the same
weights) runs on MPS through the MLinear/MStacked weights and on CPU through
the fp32 dequantization of those same bytes (`ref_dequant`, gguf-py: the
reference of 3.4); the hidden state after every layer is compared.

Two references, to tell a precision effect from a bug (numbers in the report):
- `fp32-weights`: the reference in fp32. The MPS prefill dequantizes the
  weights to bf16 and matmuls in bf16 (C18) and the embedding lookup dequantizes
  to bf16 too, so the difference is the rounding of those;
- `bf16-weights`: the same bytes rounded to bf16 and the same bf16 matmul on the
  CPU (operands, result). What is left is the accumulation inside the MPS
  kernels; the embedding matches exactly.

The attention softmax and the norms are fp32 on both (3.4). Skipped everywhere
but the Mac (`pytest.mark.skipif` below) and when the model file is not on this
Mac.
"""
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS not available (not the Mac)")

from pynference.gguf import GGUFFile
from pynference.models.gemma4 import Gemma4
from pynference.parallel import TP
from pynference.quant.ref import ref_dequant
from pynference.tokenizer import Tokenizer

GEMMA4_12B = "/Volumes/Home/gguf/gemma-4-12b-it-UD-Q4_K_XL.gguf"
PROMPT = "The history of the Roman Empire began in"
N_LAYERS = 2
# Measured on the first two blocks of the 12B (S43, report): 5.1e-3 relative
# against the fp32 reference and 2.5e-3 against the bf16 one, growing slowly
# over the layers. Four times that, so a real divergence (a wrong rope table, a
# transposed weight) fails while the two precisions pass.
REL_TOL = 2e-2


class _View:
    """The part of a `GGUFFile` a two-layer model reads: the first `n_layers`
    blocks and the shared tensors, so the small model holds exactly the weights
    of the first layers of the real one. The metadata is the real one, except
    `block_count`."""

    def __init__(self, g: GGUFFile, n_layers: int):
        self._g = g
        self.n_layers = n_layers
        self.tensors = {k: v for k, v in g.tensors.items()
                        if not k.startswith("blk.") or int(k.split(".")[1]) < n_layers}

    def get(self, key, default=None):
        if key == "block_count":
            return self.n_layers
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
    weights and the activations go through the bf16 rounding of the MPS prefill
    too, so the run differs from the MPS one only by the kernels themselves."""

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
    """The tied embedding of the CPU reference: it dequantizes only the rows it
    is asked for (the full [n_vocab, n_embd] in fp32 would cost 4 GiB and the
    test never runs the output head)."""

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


class _CpuGemma4(Gemma4):
    """`Gemma4` with dense weights dequantized to fp32 (`ref_dequant`) on the
    CPU: the reference of the MPS run. `QLinear` needs Q8_0 and Triton, which
    the Mac has neither of, and the two paths hold the same bytes."""

    def __init__(self, *a, bf16: bool = False, **kw):
        self.bf16 = bf16
        super().__init__(*a, **kw)

    def _dense(self, parts, cols=None):
        ws = [torch.from_numpy(ref_dequant(raw, qtype)) for qtype, raw in parts]
        w = torch.cat(ws) if len(ws) > 1 else ws[0]
        if cols:
            w = w[:, cols[0]:cols[1]]
        return _RefDense(w.contiguous(), self.bf16)

    def _parts(self, names, ranges):
        out = []
        for name, r in zip(names, ranges):
            t = self.g.tensors[name]
            out.append((t.type, self.g.rows(name, *(r if r else (0, t.shape[1])))))
        return out

    def _qlinear(self, *names, rows=None, cols=None):
        if names == ("token_embd.weight",):
            t = self.g.tensors[names[0]]
            return _RefRows(self.g, names[0], t.shape[1], t.shape[0], self.bf16)
        return self._dense(self._parts(names, [rows] * len(names)), cols)

    def _stack_rows(self, names, row_ranges):
        return self._dense(self._parts(names, row_ranges))


def _layers_out(model, ids):
    """The hidden state after the embedding and after every layer (T tokens,
    one prefill from position 0), as fp32 CPU tensors."""
    dev = model.tp.device
    model.reset()
    pos = torch.arange(len(ids), dtype=torch.long, device=dev)
    x = model.embed_tokens(torch.tensor(ids, dtype=torch.long, device=dev))
    xs = [x.detach().float().cpu()]
    for il in range(model.cfg.n_layer):
        x = model._layer(il, x, pos, 0)
        xs.append(x.detach().float().cpu())
    return xs


def _rel(a, ref):
    return ((a - ref).abs().max() / ref.abs().max().clamp_min(1e-12)).item()


@pytest.mark.skipif(not Path(GEMMA4_12B).is_file(), reason=f"{GEMMA4_12B} not on this Mac")
@pytest.mark.parametrize("bf16", [False, True], ids=["fp32-weights", "bf16-weights"])
def test_gemma4_two_layers_cpu_vs_mps(bf16):
    full = GGUFFile(GEMMA4_12B)
    ids = Tokenizer(full).encode(PROMPT)[:8]
    assert len(ids) == 8, ids
    g = _View(full, N_LAYERS)

    # The CPU reference first: it is freed before the MPS model is built, so the
    # two never hold memory at the same time.
    cpu = _CpuGemma4(g, _CpuTP(), max_ctx=64, bf16=bf16)
    ref = _layers_out(cpu, ids)
    del cpu
    mps = Gemma4(g, TP(), max_ctx=64)
    mps.fast_decode = False                              # the torch path, like step 1
    got = _layers_out(mps, ids)
    torch.mps.synchronize()
    del mps, g
    torch.mps.empty_cache()

    assert len(ref) == len(got) == N_LAYERS + 1
    names = ["embed"] + [f"layer {i}" for i in range(N_LAYERS)]
    print(f"{'':10s} {'max |diff|':>12s} {'rel':>10s} {'max |ref|':>12s}")
    for name, a, b in zip(names, got, ref):
        err = (a - b).abs().max().item()
        rel = _rel(a, b)
        print(f"{name:10s} {err:12.3e} {rel:10.3e} {b.abs().max().item():12.3e}")
        assert rel <= REL_TOL, f"{name}: relative difference {rel:.3e} > {REL_TOL}"