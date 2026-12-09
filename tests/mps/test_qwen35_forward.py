"""S44 step 3: the Qwen3.8-27B torch path on MPS (`--decode torch`,
fast_decode = False). The prefill and the single-token forwards go through
`forward` -> `_layer_attn`/`_layer_recurrent`/`_ffn` with the MLinear/MStacked
weights (S42, C18) and the `deltanet.prefill` MPS twins (S44 steps 1-2, C17):
every operation must have an MPS implementation (no CPU fallback, M6) and the
logits must stay finite. The fused decode path (`_decode_body`, Triton) is not
part of this step. Skipped everywhere but the Mac.
"""
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS not available (not the Mac)")

from pynference.gguf import GGUFFile
from pynference.models.qwen35 import Qwen35
from pynference.parallel import TP
from pynference.tokenizer import BPETokenizer

QWEN35_27B = "/Volumes/Home/Alvise/gguf/Qwen3.8-27B-Q4_0.gguf"
PROMPT = "The history of the Roman Empire began in"


def test_qwen35_forward_torch_path():
    if not Path(QWEN35_27B).is_file():
        pytest.skip(f"{QWEN35_27B} not on this Mac")
    g = GGUFFile(QWEN35_27B)
    ids = BPETokenizer(g).encode(PROMPT)[:8]
    assert len(ids) == 8, ids
    model = Qwen35(g, TP())
    model.fast_decode = False                       # --decode torch: never the fused path
    logits = model.forward(ids)                     # 8-token prefill, all 64 layers
    assert logits.shape == (model.cfg.n_vocab,)
    assert torch.isfinite(logits).all(), "prefill logits not finite"
    for i in range(3):                              # single tokens through the same path
        logits = model.forward([int(logits.float().argmax())])
        assert torch.isfinite(logits).all(), f"decode step {i} logits not finite"
    logits = model.forward(ids[:4])                 # a later chunk, cache at pos0 > 0
    assert torch.isfinite(logits).all(), "second prefill logits not finite"
    del model, g
    torch.mps.empty_cache()