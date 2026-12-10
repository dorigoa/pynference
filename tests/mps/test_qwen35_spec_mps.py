"""S47 step 3: the speculative drafters of Qwen3.8-27B on MPS.

C14 on MPS: `--spec ngram` and `--spec mtp` (the `blk.64` draft block of S36,
with its own KV, `own_kv`) produce the same greedy tokens as the plain loop on
top of the `verify`/`rollback` of S47 step 2. The S36 defect (every
speculative cycle of this model losing the device) was a PC one: on MPS the
cycles run, and that is what this test pins — one fixed greedy run per
drafter on the same prefill, compared token for token, the MTP run required
to have proposed. Skipped when the GGUF is not on this Mac.

A fresh `Session` assumes a fresh model (`Session.prefill` does not reset when
its own token list is empty), so every run resets the model first.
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
from pynference.engine import Session
from pynference.spec import make_spec

QWEN35_27B = "/Volumes/Home/Alvise/gguf/Qwen3.8-27B-Q4_0.gguf"
PROMPT = "The history of the Roman Empire began in"
N = 24
K = 3
SAMPLING = {"temp": 0.0, "top_k": 1, "top_p": 1.0, "seed": 0}


def _run(model, tok, ids, kind, draft_model):
    model.reset()                       # a fresh Session assumes a fresh model
    drafter, controller = make_spec(kind, K, model, warn=print,
                                    draft_model=draft_model, adaptive=False)
    s = Session(model, tok, drafter, controller)
    out = s.generate(ids, N, dict(SAMPLING), set())
    return out, (controller.stats() if controller is not None else {})


def test_qwen35_spec_mps():
    if not Path(QWEN35_27B).is_file():
        pytest.skip(f"{QWEN35_27B} not on this Mac")
    g = GGUFFile(QWEN35_27B)
    tok = BPETokenizer(g)
    model = Qwen35(g, TP())
    with torch.inference_mode():
        ids = tok.encode(PROMPT)
        ref, _ = _run(model, tok, ids, "off", None)
        ng, ng_st = _run(model, tok, ids, "ngram", None)
        mt, mt_st = _run(model, tok, ids, "mtp", None)
        assert ng == ref, f"ngram text differs: {ng[:8]} vs {ref[:8]}"
        assert mt == ref, f"mtp text differs: {mt[:8]} vs {ref[:8]}"
        assert mt_st.get("blocks", 0) > 0 and mt_st.get("drafted", 0) > 0, \
            f"the MTP head proposed nothing ({mt_st}): the test would be vacuous"
        print(f"  qwen35: {N} tokens, off == ngram == mtp; "
              f"ngram {ng_st.get('accepted', 0)}/{ng_st.get('drafted', 0)} "
              f"accepted in {ng_st.get('blocks', 0)} blocks, mtp "
              f"{mt_st.get('accepted', 0)}/{mt_st.get('drafted', 0)} in "
              f"{mt_st.get('blocks', 0)} blocks")
    del model, g
    torch.mps.empty_cache()