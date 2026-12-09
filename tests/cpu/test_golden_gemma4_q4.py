"""CPU test of the Gemma tokenizer against the gemma4-q4 golden (S44 step 0).

`tests/golden/gemma4-q4/tokens.json` comes from llama.cpp on
gemma-4-31B-it-qat-UD-Q4_K_XL, the only Gemma GGUF whose
`tokenizer.ggml.add_bos_token` flag is False: llama.cpp ignores that flag and
forces BOS for every gemma4 vocabulary (llama-vocab.cpp, PR #21500), and the
golden follows it (every case starts with the BOS id). `Tokenizer` now always
adds BOS (S44 card, owner decision 2026-12-09), so `tok.encode` must match the
golden BOS included. The GGUF lives on this Mac only; the test is skipped
where the file is absent.
"""
import json
import os
import pathlib

import pytest

from pynference.gguf import GGUFFile
from pynference.tokenizer import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests" / "golden" / "gemma4-q4"
MODEL = "/Volumes/Home/Alvise/gguf/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf"

needs_model = pytest.mark.skipif(not os.path.exists(MODEL), reason=f"model file {MODEL} not present")


@needs_model
def test_tokenizer_matches_golden_with_bos():
    g = GGUFFile(MODEL)
    tok = Tokenizer(g)
    assert tok.add_bos, "the Gemma tokenizer must always add BOS (llama.cpp PR #21500)"
    cases = json.loads((GOLDEN / "tokens.json").read_text(encoding="utf-8"))
    assert cases and all(c["ids"][0] == tok.bos_id for c in cases), "golden expected to carry BOS"
    for case in cases:
        ids = tok.encode(case["text"])
        assert ids[0] == tok.bos_id, case["text"]
        assert ids == case["ids"], case["text"]