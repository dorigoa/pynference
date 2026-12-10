"""S47 step 2: C11 for Gemma-4-12B on MPS — after `verify` + `rollback(n)`
the model is indistinguishable from one that only saw the n tokens: the
same 32 greedy steps, compared one per step against the clean decode path
from the same prefill (the `SAME`-style gate of S31, with the C12 tolerance
on the Mac: |Δlogit| ≤ 5e-2 on the top-10 and the same argmax, or a
near-tie < 5e-2 in the reference; every step past 2e-2 is printed, as the
C12-on-Mac note asks).

The two arms share one model and one prefill: arm A decodes the 32 tokens
one by one (`forward([t])` → `decode`, the production path); the cache is
snapshotted and restored, then arm B runs the speculative cycles — four
`verify` blocks of 8 with `rollback(pos0 + 1)` (keep one: the worst case,
seven of eight rows rejected every cycle) and 7 `decode`s between — and
compares each step. Random-free: the tokens are a fixed slice of an encoded
paragraph. Skipped when the GGUF is not on this Mac.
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
N_STEPS = 32            # the C11 comparison length
BLOCK = 8               # spec_max: the widest verify
TOPK = 10
LIM = 5e-2              # C12 on the Mac: |Δlogit| on the top-10 + same greedy
TIE = 5e-2              # near-tie in the reference: the step is not judged
PRINT_ABOVE = 2e-2      # every step past this is printed for the report


def _gate(a, b):
    """(dmax on the top-10 of the reference, its top1-top2 gap, ok) under the
    C12-on-Mac clause."""
    top = torch.topk(b.float(), TOPK)
    d = float((a.float()[top.indices] - b.float()[top.indices]).abs().max())
    gap = float(top.values[0] - top.values[1])
    ok = (d <= LIM and int(a.argmax()) == int(b.argmax())) or gap < TIE
    return d, gap, ok


def _snapshot(model):
    return [(k.clone(), v.clone()) for k, v in model.cache], model.n_past


def _restore(model, snap):
    for (k, v), (ks, vs) in zip(model.cache, snap[0]):
        k.copy_(ks)
        v.copy_(vs)
    model.n_past = snap[1]
    model._vmark = None


def test_gemma4_verify_rollback_c11():
    if not Path(GEMMA4_12B).is_file():
        pytest.skip(f"{GEMMA4_12B} not on this Mac")
    g = GGUFFile(GEMMA4_12B)
    tok = Tokenizer(g)
    model = Gemma4(g, TP())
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
            model.rollback(L + base + 1)          # keep one row: the worst case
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
    print(f"  gemma4 verify/rollback C11: {N_STEPS} steps, worst dtop10 "
          f"{worst:.3e}, steps past {PRINT_ABOVE:g}: {len(over)}")