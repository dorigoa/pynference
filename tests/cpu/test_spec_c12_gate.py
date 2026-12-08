"""The gate the S31 GPU worker judges itself with (C12), tested on CPU.

`tests/gpu/_gemma_verify_worker.py` decides pass/fail with its own `c12`, so a wrong
gate would turn a red job green: this checks the rule of C12 -- |delta| <= 2e-2 on the
10 highest logits of the clean path *and* the same greedy token, or a near tie
(top1 - top2 < 5e-2 on the clean path) -- and that the delta really only looks at
those 10 logits. Importing the worker needs no GPU: at import it only reads torch and
`tests/golden/spec_prompts.json`.

Also tested here, same reason: the helpers the worker decides and prints with -- the
sequence clause of C12 (`first_diff`, `token_gate`), the fp16 ulp the cache probe measures
rounding in (`fp16_ulp`, `ulp_stats`) and `row_delta`, the |delta| of a whole run.
"""
import importlib.util
import math
import pathlib

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "gemma_verify_worker", ROOT / "tests" / "gpu" / "_gemma_verify_worker.py")
w = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(w)


def _row(picks, n=64):
    """A logit row with value `v` at each token of `picks`, a strictly decreasing ramp
    (`-token`) elsewhere: the 10 highest logits are then exactly tokens 0..9, no ties."""
    r = -torch.arange(n, dtype=torch.float32)
    for tok, v in picks.items():
        r[tok] = v
    return r


def test_identical_rows_pass():
    a = _row({0: 20.0, 1: 19.0, 2: 18.0})
    ok, d, gap, same = w.c12(a.clone(), a.clone())
    assert ok and same and d == 0.0 and gap == 1.0


def test_small_delta_and_same_token_pass():
    a = _row({0: 20.0, 1: 19.0})
    b = _row({0: 20.015, 1: 19.01})                 # delta 0.015 <= 2e-2, same greedy
    ok, d, gap, same = w.c12(a, b)
    assert ok and same and d <= w.DLIM and gap > w.GAPLIM


def test_big_delta_only_passes_on_a_near_tie():
    b = _row({0: 20.0, 1: 14.0})                    # clean path: gap 6, no tie
    a = _row({0: 20.1, 1: 14.0})                    # ours: same token, delta 0.1
    ok, d, gap, same = w.c12(a, b)
    assert same and d > w.DLIM and gap > w.GAPLIM and not ok

    b2 = _row({0: 20.0, 1: 19.98})                  # near tie: gap 0.02 < 5e-2
    a2 = _row({0: 20.2, 1: 19.98})
    ok2, d2, gap2, same2 = w.c12(a2, b2)
    assert same2 and d2 > w.DLIM and gap2 < w.GAPLIM and ok2


def test_greedy_divergence_needs_a_near_tie_to_pass():
    a = _row({0: 20.0, 1: 14.0})                    # ours says token 0 ...
    b = _row({1: 20.0, 0: 14.0})                    # ... the clean path says token 1, clearly
    ok, d, gap, same = w.c12(a, b)
    assert not same and d > w.DLIM and gap > w.GAPLIM and not ok

    a2 = _row({0: 20.0, 1: 19.98})
    b2 = _row({1: 20.0, 0: 19.98})                  # the same swap at a near tie
    ok2, d2, gap2, same2 = w.c12(a2, b2)
    assert not same2 and gap2 < w.GAPLIM and ok2


def test_only_the_ten_highest_logits_of_the_clean_path_count():
    b = _row({0: 20.0, 1: 19.9})                    # its top 10 = tokens 0..9 (ramp below)
    a = b.clone()
    a[40] = 19.5                                    # jumps from -40 to the 3rd place: not in
    ok, d, gap, same = w.c12(a, b)                  # b's top 10, so C12 never sees it
    assert ok and same and d == 0.0


def test_the_prompt_text_holds_both_prompt_kinds():
    seen = []

    class _Tok:
        def encode(self, text):                     # any text: only the length matters here
            seen.append(text)
            return [7, 8, 9]

    assert w.prompt_ids(_Tok(), 7) == [7, 8, 9, 7, 8, 9, 7]     # repeated, cut to n
    assert w.prompt_ids(_Tok(), 2) == [7, 8]
    assert len(w.prompt_ids(_Tok(), 1500)) == 1500
    assert len(seen) == 3
    plain = [p["text"] for p in w.PROMPTS if "text" in p]
    chat = [p["messages"][0]["content"].strip() for p in w.PROMPTS if "messages" in p]
    assert len(plain) + len(chat) == 6 and plain and chat       # the S29 format, both kinds
    for s in (plain[0][:24], chat[0][:16]):                     # both really rendered
        assert s in seen[0]


def test_battery_shape_is_read_from_the_environment():
    assert w.LEVEL in ("full", "short")
    if w.LEVEL == "full":
        assert w.LENGTHS == [5, 500, 1000, 1020, 1023, 1024, 1500]   # the ring crossed twice
        assert w.ROUNDS == 20
    assert w.CHECK == 32 and w.DLIM == 2e-2 and w.GAPLIM == 5e-2


# ---- the second clause of C12: the greedy sequences of the two paths ----

def test_first_diff_marks_where_the_two_runs_part():
    assert w.first_diff([1, 2, 3], [1, 2, 3]) == 3                  # identical: no divergence
    assert w.first_diff([1, 2, 9, 4], [1, 2, 7, 4]) == 2
    assert w.first_diff([1, 2], [1, 2, 3]) == 2                     # one is the other's prefix
    assert w.first_diff([], [5]) == 0


def test_token_gate_only_forgives_a_near_tie():
    assert w.token_gate([(True, 12.0)] * 32) == (True, [])     # near ties are only reported
    assert w.token_gate([(True, 12.0), (True, 1e-3), (True, 12.0)]) == (True, [])
    ok, at = w.token_gate([(True, 12.0), (False, 11.0)])            # parted at a clear winner
    assert not ok and at == [1]
    ok, at = w.token_gate([(True, 12.0), (False, 1e-3)])            # parted at a near tie
    assert ok and at == [1]


# ---- the fp16 ulp: the unit the cache probe measures rounding in ----

def test_fp16_ulp_is_the_spacing_of_the_exponent():
    assert w.fp16_ulp(0.0) == 0.0
    assert w.fp16_ulp(1.0) == 2.0 ** -10                            # fp16 has 10 explicit bits
    assert w.fp16_ulp(2.0) == 2.0 ** -9 and w.fp16_ulp(0.5) == 2.0 ** -11
    assert w.fp16_ulp(-4.0) == 2.0 ** -8                            # the sign does not matter
    for v in (1.0, 1.5, 3.7, 0.0312):
        t = torch.tensor([v], dtype=torch.float16)
        nxt = torch.nextafter(t, torch.full_like(t, float("inf")))
        assert abs((nxt - t).item() - w.fp16_ulp(v)) < 1e-12         # really one step


def test_fp16_ulp_of_the_value_the_probe_measured():
    # 7.8e-3 (job S31-4, the grown slots) is 2 steps of a value of ~4, 8 of a value of ~1
    assert 7.8e-3 / w.fp16_ulp(4.0) == pytest.approx(2.0, abs=0.2)
    assert 7.8e-3 / w.fp16_ulp(1.0) == pytest.approx(8.0, abs=0.5)


def test_ulp_stats_reads_a_group_of_slots():
    d = torch.tensor([0.0, 0.0, 7.8e-3, 9.9, 0.0])                  # per slot
    ref = torch.tensor([1.0, 4.0, 4.0, 5.0, 0.0])
    mask = torch.tensor([True, True, True, True, False])
    a, rel, ulp, nz = w.ulp_stats(d, ref, mask)
    assert a == pytest.approx(9.9) and nz == 2                       # two slots differ
    assert rel == pytest.approx(9.9 / 5.0)                           # vs the largest |ref|
    assert ulp == pytest.approx(9.9 / w.fp16_ulp(5.0), rel=1e-3)     # 9.9 is the worst ratio
    assert w.ulp_stats(d, ref, torch.zeros(5, dtype=torch.bool)) == (0.0, 0.0, 0.0, 0)


def test_ulp_stats_survives_a_slot_whose_reference_is_zero():
    # a difference where the clean path stored exact 0: reported, never a division by zero
    a, rel, ulp, nz = w.ulp_stats(torch.tensor([1e-3]), torch.tensor([0.0]),
                                  torch.tensor([True]))
    assert nz == 1 and ulp > 0 and rel > 1e6         # 1e-3 over a reference of 0


def test_row_delta_also_only_sees_the_ten_highest():
    v = torch.zeros(64)
    v[:10] = torch.arange(30.0, 20.0, -1.0)  # the 10 highest: 30..21, no ties
    u = v.clone()
    u[20] = 31.0  # top of a, but index 20 is outside v's top 10: ignored
    assert w.row_delta([u], [v]) == 0.0
    u2 = v.clone()
    u2[0] += 0.5
    assert w.row_delta([u2], [v]) == pytest.approx(0.5)
    assert w.row_delta([v], [v]) == 0.0
