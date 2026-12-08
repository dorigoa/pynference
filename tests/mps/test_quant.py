"""S42 step 2: Metal dequant of the six dense types vs gguf-py ref_dequant.

Synthetic random blocks for every type, plus real rows read from the Mac's
model files (12B for the K types, Qwen3.8-27B for Q4_0; a type with no tensor
in any file is skipped and noted in the report). The Metal result must be
within 1 bf16 ulp of the fp32 reference everywhere.

Skipped everywhere but the Mac (`pytest.mark.skipif` below).
"""
from pathlib import Path

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS not available (not the Mac)")

from pynference.gguf import GGUFFile
from pynference.mps import quant as mq
from pynference.quant.ref import ref_dequant
from pynference.quant.types import TYPES

SIX = ["Q4_K", "Q6_K", "Q5_K", "Q8_0", "Q4_0", "Q4_1"]

MODEL_FILES = [
    "/Volumes/Home/gguf/gemma-4-12b-it-UD-Q4_K_XL.gguf",
    "/Volumes/Home/gguf/mtp-gemma-4-12b-it-Q8_0.gguf",
    "/Volumes/Home/Alvise/gguf/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf",
    "/Volumes/Home/Alvise/gguf/mtp-gemma-4-31B-it-Q4_0.gguf",
    "/Volumes/Home/Alvise/gguf/Qwen3.8-27B-Q4_0.gguf",
]


def _ulp_bf16(x: torch.Tensor) -> torch.Tensor:
    """Spacing between bf16 neighbours at each value of x (fp32 tensor)."""
    t = x.to(torch.bfloat16)
    up = torch.nextafter(t, torch.full_like(t, float("inf")))
    return (up.to(torch.float32) - t.to(torch.float32)).abs()


def _check(raw: np.ndarray, qtype: str) -> float:
    """Metal dequant of raw within 1 bf16 ulp of ref_dequant; returns max err."""
    ref = torch.from_numpy(ref_dequant(raw, qtype))            # fp32 [..., K]
    rt = torch.from_numpy(np.ascontiguousarray(raw)).to("mps")
    rows = raw.shape[0]
    out = torch.empty(rows, ref.shape[-1], dtype=torch.bfloat16, device="mps")
    mq.dequant_native(qtype, rt, out)
    torch.mps.synchronize()
    err = (out.to(torch.float32).cpu() - ref).abs()
    tol = _ulp_bf16(ref)
    bad = err > tol
    assert not bool(bad.any()), (
        f"{qtype}: {int(bad.sum())} values beyond 1 ulp, max err {err.max().item()}")
    return err.max().item()


@pytest.mark.parametrize("qtype", SIX)
def test_synthetic_random_bytes(qtype):
    """Random GGUF bytes: dequant matches gguf-py within 1 bf16 ulp."""
    t = TYPES[qtype]
    raw = np.random.default_rng(7).integers(
        0, 256, size=(3, 2 * t.block_bytes), dtype=np.uint8)
    _check(raw, qtype)


@pytest.fixture(scope="module")
def real_tensors():
    """{qtype: (path, name)}: first 2-D tensor of each type in the files."""
    found = {}
    for p in MODEL_FILES:
        if len(found) == len(SIX) or not Path(p).is_file():
            continue
        g = GGUFFile(p)
        for name, t in g.tensors.items():
            if t.type in SIX and t.type not in found and len(t.shape) == 2:
                found[t.type] = (p, name)
        g.close()
    return found


@pytest.mark.parametrize("qtype", SIX)
def test_real_rows(qtype, real_tensors):
    """Two real rows of a model tensor: dequant matches gguf-py within 1 ulp."""
    if qtype not in real_tensors:
        pytest.skip(f"no {qtype} tensor in the Mac's model files")
    path, name = real_tensors[qtype]
    g = GGUFFile(path)
    t = g.tensors[name]
    raw = np.array(g.rows(name, 0, min(2, t.n_rows)))   # copy: mmap must close
    g.close()
    _check(raw, qtype)