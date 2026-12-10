"""S47 step 3: the speculative drafters of Gemma-4 on MPS.

`--spec ngram` (no kernel of its own) and `--spec mtp` (the `gemma4-assistant`
head of S33, loaded from its own GGUF) run the engine's speculative loop on
top of the `verify`/`rollback` of S47 step 2. The contract is C14: the two
loops produce the same tokens. One fixed greedy run per drafter on the same
prefill, compared token for token; the MTP run must also have proposed
(otherwise the test would pass without ever exercising the head).

The 12B head is the Q8_0 file, the 31B head the Q4_0 one (the Mac copies of
plan 3.1): the head loads through the native MPS weights (C18), so both types
are covered here. Skipped when the GGUFs are not on this Mac.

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
from pynference.models.gemma4 import Gemma4
from pynference.parallel import TP
from pynference.tokenizer import Tokenizer
from pynference.engine import Session
from pynference.spec import make_spec

GEMMA4_12B = "/Volumes/Home/gguf/gemma-4-12b-it-UD-Q4_K_XL.gguf"
MTP_12B = "/Volumes/Home/gguf/mtp-gemma-4-12b-it-Q8_0.gguf"
GEMMA4_31B = "/Volumes/Home/Alvise/gguf/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf"
MTP_31B = "/Volumes/Home/Alvise/gguf/mtp-gemma-4-31B-it-Q4_0.gguf"
PROMPT = "The history of the Roman Empire began in"
N = 24                    # tokens per run
K = 3                     # proposals per cycle, fixed (adaptive off)
SAMPLING = {"temp": 0.0, "top_k": 1, "top_p": 1.0, "seed": 0}


def _run(model, tok, ids, kind, draft_model):
    model.reset()                       # a fresh Session assumes a fresh model
    drafter, controller = make_spec(kind, K, model, warn=print,
                                    draft_model=draft_model, adaptive=False)
    s = Session(model, tok, drafter, controller)
    out = s.generate(ids, N, dict(SAMPLING), set())
    return out, (controller.stats() if controller is not None else {})


def _check(target, head):
    if not Path(target).is_file():
        pytest.skip(f"{target} not on this Mac")
    if not Path(head).is_file():
        pytest.skip(f"{head} not on this Mac")
    g = GGUFFile(target)
    tok = Tokenizer(g)
    model = Gemma4(g, TP())
    with torch.inference_mode():
        ids = tok.encode(PROMPT)
        ref, _ = _run(model, tok, ids, "off", None)
        ng, ng_st = _run(model, tok, ids, "ngram", None)
        mt, mt_st = _run(model, tok, ids, "mtp", head)
        assert ng == ref, f"ngram text differs: {ng[:8]} vs {ref[:8]}"
        assert mt == ref, f"mtp text differs: {mt[:8]} vs {ref[:8]}"
        assert mt_st.get("blocks", 0) > 0 and mt_st.get("drafted", 0) > 0, \
            f"the MTP head proposed nothing ({mt_st}): the test would be vacuous"
        print(f"  {Path(target).name}: {N} tokens, off == ngram == mtp; "
              f"ngram {ng_st.get('accepted', 0)}/{ng_st.get('drafted', 0)} "
              f"accepted in {ng_st.get('blocks', 0)} blocks, mtp "
              f"{mt_st.get('accepted', 0)}/{mt_st.get('drafted', 0)} in "
              f"{mt_st.get('blocks', 0)} blocks")
    del model, g
    torch.mps.empty_cache()


def test_gemma4_12b_spec_mps():
    _check(GEMMA4_12B, MTP_12B)


def test_gemma4_31b_spec_mps():
    _check(GEMMA4_31B, MTP_31B)