"""S41 step 5: the backend on real MPS.

Skipped everywhere but the Mac (no MPS: `pytest.mark.skipif` below). The model
test skips too when the GGUF file is missing (2.3 rule on model files).
"""
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS not available (not the Mac)")

from pynference import backend
from pynference.gguf import GGUFFile
from pynference.models.gemma4 import Gemma4
from pynference.parallel import TP

# The first Mac model (plan, "In breve", order 1): Q4_K/Q5_K/Q6_K/F32.
GEMMA4_12B = "/Volumes/Home/gguf/gemma-4-12b-it-UD-Q4_K_XL.gguf"


def _clean_env(monkeypatch):
    for var in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "PYI_DEVICE"):
        monkeypatch.delenv(var, raising=False)


def test_tp_on_real_mps(monkeypatch):
    """TP() on the Mac: one process, the device is mps, no XPU anywhere."""
    _clean_env(monkeypatch)
    tp = TP()
    assert tp.device.type == "mps"
    assert tp.world == 1 and tp.rank == 0 and tp.is_main
    assert backend.device_type() == "mps"


def test_gemma4_12b_first_expected_error(monkeypatch):
    """S41: building the 12B on MPS reached the first expected error (`_check_q8`
    rejecting the Q4_K/Q5_K embedding). C18 (S42) added the Metal dequant, so the
    model now builds; the first expected error moved further ahead to the fused
    decode kernels (`kernels.py`, no MPS version yet): a single-token forward
    raises the Triton stand-in's "Triton kernels need an XPU device". The prefill
    path (torch matmul over the dequantized weights) already works."""
    _clean_env(monkeypatch)
    if not os.path.exists(GEMMA4_12B):
        pytest.skip(f"{GEMMA4_12B} not present")
    tp = TP()
    assert tp.device.type == "mps"
    g = GGUFFile(GEMMA4_12B)
    model = Gemma4(g, tp)                       # C18: the build no longer raises
    assert model.tp.device.type == "mps"
    # Prefill (torch path over the MLinear weights) works on MPS.
    out = model.forward([1, 2, 3])
    assert out.shape == (model.cfg.n_vocab,)
    # The first error is now the fused single-token decode path (Triton, no MPS).
    with pytest.raises(RuntimeError, match="Triton kernels need an XPU device"):
        model.forward([1])
    del model, g
    torch.mps.empty_cache()