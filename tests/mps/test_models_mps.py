"""S42 step 4: a Gemma4 and a Qwen35 build on MPS from the Mac's files (C18:
the loaders' MPS branch, MLinear/MStacked) and the memory after the load stays
under `torch.mps.recommended_max_memory()` (3.1: 23.4 GiB on this Mac).

Each model is built in its own test and freed before the next one. Skipped
when the model file is not on this Mac. The first error expected *after* this
step is further ahead (the `kernels.py`/`deltanet.py` kernels have no MPS
version yet); the build itself must not touch them.

Skipped everywhere but the Mac (`pytest.mark.skipif` below).
"""
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS not available (not the Mac)")

from pynference import backend
from pynference.gguf import GGUFFile
from pynference.models.gemma4 import Gemma4
from pynference.models.qwen35 import Qwen35
from pynference.parallel import TP

MODELS = [
    ("gemma4-12b", "/Volumes/Home/gguf/gemma-4-12b-it-UD-Q4_K_XL.gguf", Gemma4),
    ("gemma4-31b", "/Volumes/Home/Alvise/gguf/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf", Gemma4),
    ("qwen35-27b", "/Volumes/Home/Alvise/gguf/Qwen3.8-27B-Q4_0.gguf", Qwen35),
]


@pytest.mark.parametrize("tag,path,cls", MODELS, ids=[m[0] for m in MODELS])
def test_build_under_recommended_memory(tag, path, cls):
    if not Path(path).is_file():
        pytest.skip(f"{path} not on this Mac")
    g = GGUFFile(path)
    model = cls(g, TP())
    backend.synchronize(model.tp.device)
    alloc = torch.mps.driver_allocated_memory()
    limit = torch.mps.recommended_max_memory()
    secs = getattr(model, "load_seconds", float("nan"))
    print(f"{tag}: driver_allocated {alloc / 2**30:.2f} GiB, "
          f"limit {limit / 2**30:.2f} GiB, load {secs:.1f}s")
    assert alloc <= limit, f"{tag}: {alloc} > {limit}"
    del model, g
    torch.mps.empty_cache()