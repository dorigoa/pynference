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
    """Building the 12B on MPS reaches the first expected error: the dense
    models accept Q8_0 only, so `_check_q8` rejects the Q4_K embedding with
    NotImplementedError. C18 (S42) adds the Metal dequant and removes this."""
    _clean_env(monkeypatch)
    if not os.path.exists(GEMMA4_12B):
        pytest.skip(f"{GEMMA4_12B} not present")
    tp = TP()
    assert tp.device.type == "mps"
    g = GGUFFile(GEMMA4_12B)
    with pytest.raises(NotImplementedError) as excinfo:
        Gemma4(g, tp)
    # The first tensor loaded is token_embd.weight: the error must be
    # _check_q8's, not something else on the way (rope tables, config, ...).
    # Its type in this file is Q5_K (the plan's table lists Q4_K first, but
    # the embedding itself is Q5_K), so match the message generically.
    emb_type = g.tensors["token_embd.weight"].type
    assert emb_type != "Q8_0"
    assert (f"token_embd.weight: {emb_type} weights not supported yet "
            "(Q8_0 only)") == str(excinfo.value)