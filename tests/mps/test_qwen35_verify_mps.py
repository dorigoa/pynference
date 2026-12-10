"""S47 step 2: C11 for Qwen3.8-27B on MPS — after `verify` + `rollback(n)`
the model is indistinguishable from one that only saw the n tokens: the
same 32 greedy steps, compared one per step against the clean decode path
from the same prefill (the C12 tolerance on the Mac: |Δlogit| ≤ 5e-2 on the
top-10 and the same argmax, or a near-tie < 5e-2 in the reference; every
step past 2e-2 is printed, as the C12-on-Mac note asks).

Same two-arms-on-one-model scheme as `test_gemma4_verify_mps.py`, and here
the rollback also commits the DeltaNet layers: the live delta state becomes
the buffer row of the last kept token and the conv history is rebuilt from
the raw rows (`conv_rebuild`, S35) — the recurrent half of C11 runs through
the `deltanet.verify` Metal twin of S47. Four `verify` blocks of 8 with
`rollback(pos0 + 1)` (keep one: the worst case) and 7 `decode`s between.
Skipped when the GGUF is not on this Mac.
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
N_STEPS = 32
BLOCK = 8               # spec_max
TOPK = 10
LIM = 5e-2
TIE = 5e-2
PRINT_ABOVE = 2e-2


def _gate(a, b):
    top = torch.topk(b.float(), TOPK)
    d = float((a.float()[top.indices] - b.float()[top.indices]).abs().max())
    gap = float(top.values[0] - top.values[1])
    ok = (d <= LIM and int(a.argmax()) == int(b.argmax())) or gap < TIE
    return d, gap, ok


def _snapshot(model):
    return [(a.clone(), b.clone()) for a, b in model.cache], model.n_past


def _restore(model, snap):
    for (a, b), (sa, sb) in zip(model.cache, snap[0]):
        a.copy_(sa)
        b.copy_(sb)
    model.n_past = snap[1]
    model._vmark = None


def test_qwen35_verify_rollback_c11():
    if not Path(QWEN35_27B).is_file():
        pytest.skip(f"{QWEN35_27B} not on this Mac")
    g = GGUFFile(QWEN35_27B)
    tok = BPETokenizer(g)
    model = Qwen35(g, TP())
    with torch.inference_mode():
        prompt = tok.encode("The history of the Roman Empire began in")[:16]
        model.forward(prompt)
        L = model.n_past
        toks = tok.encode(
            "and then it fell, and was rebuilt again by later generations "
            "who spoke a different language and wrote a different book, "
            "while the roads fell apart and the rivers changed their course "
            "and the maps were drawn again by people who had never seen the "
            "sea, and the old names survived in the mouths of the people "
            "who stayed, long after the borders had moved far away.")
        toks = [int(t) for t in toks][:N_STEPS]
        assert len(toks) == N_STEPS, "the test paragraph is too short"
        # arm A: the clean path, one decode per token, from the same prefill
        snap = _snapshot(model)
        ref = [model.forward([t]).clone() for t in toks]
        _restore(model, snap)
        del snap
        # arm B: verify blocks of BLOCK with keep = 1, decodes in between
        worst, over = 0.0, []
        for c in range(N_STEPS // BLOCK):
            base = c * BLOCK
            v = model.verify(toks[base:base + BLOCK])
            model.rollback(L + base + 1)
            assert model.n_past == L + base + 1
            rows = [v[0]] + [model.forward([t]) for t in toks[base + 1:base + BLOCK]]
            for i, got in enumerate(rows):
                step = base + i
                d, gap, ok = _gate(got, ref[step])
                worst = max(worst, d)
                if d > PRINT_ABOVE:
                    over.append((step, d, gap))
                assert ok, (f"C11/C12 violation at step {step}: dtop10 {d:.3e}, "
                            f"gap {gap:.3e}")
        del model, g
        torch.mps.empty_cache()
    print(f"  qwen35 verify/rollback C11: {N_STEPS} steps, worst dtop10 "
          f"{worst:.3e}, steps past {PRINT_ABOVE:g}: {len(over)}")