"""S43 step 1: the Gemma4 torch path (`--decode torch`, fast_decode = False)
on MPS. The prefill and the single-token forwards go through `forward` ->
`_layer` (rms_norm, rope_neox, _attention) and the MLinear/MStacked weights:
every operation must have an MPS implementation (no CPU fallback, M6) and the
logits must stay finite. Skipped everywhere but the Mac.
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
from pynference.tokenizer import Tokenizer

GEMMA4_12B = "/Volumes/Home/gguf/gemma-4-12b-it-UD-Q4_K_XL.gguf"


def test_gemma4_forward_torch_path():
    if not Path(GEMMA4_12B).is_file():
        pytest.skip(f"{GEMMA4_12B} not on this Mac")
    g = GGUFFile(GEMMA4_12B)
    tok = Tokenizer(g)
    model = Gemma4(g, TP())
    model.fast_decode = False                       # --decode torch: never the fused path
    ids = tok.encode("The history of the Roman Empire began in")[:8]
    logits = model.forward(ids)                     # 8-token prefill, all 48 layers
    assert logits.shape == (model.cfg.n_vocab,)
    assert torch.isfinite(logits).all(), "prefill logits not finite"
    for i in range(3):                              # single tokens through the same path
        logits = model.forward([int(logits.float().argmax())])
        assert torch.isfinite(logits).all(), f"decode step {i} logits not finite"
    logits = model.forward(ids[:4])                 # a later chunk, cache at pos0 > 0
    assert torch.isfinite(logits).all(), "second prefill logits not finite"
    del model, g
    torch.mps.empty_cache()