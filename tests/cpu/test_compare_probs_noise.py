"""CPU tests for bench/compare_probs.py diff --strict --noise (contract C19).

Hand-made, tiny JSON files: the golden (ref), our run (ours) and llama.cpp
Metal over the same golden (metal). The rules under test:
  - KL limit per prompt = max(C8's 1e-2, 1.5 x Metal's KL);
  - a greedy divergence is allowed on a near-tie or where Metal diverges too;
  - identical prompts >= min(C8's 3, Metal's own).
"""
import copy
import importlib.util
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("compare_probs_mod", ROOT / "bench" / "compare_probs.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)

NAMES = ("p0", "p1", "p2", "p3")


def step(tid, probs):
    return {"id": tid, "top": [{"id": t, "token": "x", "p": p} for t, p in probs]}


def ident_steps(ids):
    return [step(t, [(t, 0.6), (t + 100, 0.4)]) for t in ids]


def make(name, ids, steps):
    return {"name": name, "prompt": ids, "steps": steps, "text": "t"}


def suite(ref_steps, our_steps):
    """Four prompts with the same ids; prompt i gets ref_steps[i] / our_steps[i]."""
    ref, our = [], []
    for i, name in enumerate(NAMES):
        ids = [10 + i, 20 + i]
        ref.append(make(name, ids, ref_steps[i]))
        our.append(make(name, ids, our_steps[i]))
    return ref, our


def same_everywhere():
    return [ident_steps([7, 8]) for _ in NAMES]


def hard_divergence(ids):
    """(ref, ours): a shared prefix, then a greedy divergence that is NOT a near-tie."""
    ref = ident_steps(ids) + [step(5, [(5, 0.9), (9, 0.05)])]           # ref gap 0.85
    our = ident_steps(ids) + [step(9, [(9, 0.5), (5, 0.4)])]
    return ref, our


def metal_also_diverges(ids):
    """llama.cpp Metal on the same prompt: it drifts on every shared step (its own
    spread, which is what raises the limit) and diverges where we do."""
    steps = [step(t, [(t, 0.4), (t + 100, 0.6)]) for t in ids]          # KL ~0.08 per step
    steps.append(step(9, [(9, 0.5), (5, 0.4)]))                         # the same step as ours
    return steps


def near_tie_divergence(ids):
    ref = ident_steps(ids) + [step(5, [(5, 0.5), (9, 0.4)])]            # ref gap 0.10 < 0.15
    our = ident_steps(ids) + [step(9, [(9, 0.48), (5, 0.42)])]
    return ref, our


def write(tmp_path, name, entries):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(entries))
    return str(path)


def test_metal_noise_raises_the_kl_limit(tmp_path):
    """Our KL is above C8's 1e-2 but under 1.5 x Metal's: C19 lets it through."""
    good = same_everywhere()
    our_steps, metal_steps = copy.deepcopy(good), copy.deepcopy(good)
    our_steps[1][0]["top"] = [{"id": 7, "token": "x", "p": 0.75}, {"id": 107, "token": "x", "p": 0.25}]
    metal_steps[1][0]["top"] = [{"id": 7, "token": "x", "p": 0.85}, {"id": 107, "token": "x", "p": 0.15}]
    ref, our = suite(good, our_steps)
    _, metal = suite(good, metal_steps)
    our_kl, metal_kl = cp.step_compare(ref[1], our[1])[2], cp.step_compare(ref[1], metal[1])[2]
    assert our_kl > cp.MAX_KL and metal_kl > our_kl          # plain C8 would fail on us
    problems, lines = cp.noise_problems(ref, our, metal)
    assert problems == []
    limit = max(cp.MAX_KL, cp.NOISE * metal_kl)
    assert any(f"limit {limit:.2e}" in line and f"Metal's {metal_kl:.2e}" in line for line in lines)


def test_kl_above_both_limits_fails(tmp_path):
    good = same_everywhere()
    our_steps = copy.deepcopy(good)
    our_steps[1][0]["top"] = [{"id": 7, "token": "x", "p": 0.99}, {"id": 107, "token": "x", "p": 0.01}]
    ref, our = suite(good, our_steps)
    _, metal = suite(good, good)                             # Metal identical: the limit stays at 1e-2
    problems, _ = cp.noise_problems(ref, our, metal)
    assert any("mean partial KL" in p for p in problems)


def test_divergence_allowed_where_metal_diverges(tmp_path):
    """A non near-tie divergence passes when Metal diverges at the same step or earlier."""
    good = same_everywhere()
    r_div, o_div = hard_divergence([7, 8])
    ref, our = suite(good, good)
    _, metal = suite(good, good)
    ref[2]["steps"], our[2]["steps"] = r_div, o_div          # we diverge at step 2, gap 0.85
    metal[2]["steps"] = metal_also_diverges([7, 8])          # Metal at the same step, and noisy
    problems, lines = cp.noise_problems(ref, our, metal)
    assert problems == []
    assert any("Metal too (at step 2)" in line for line in lines)


def test_divergence_metal_does_not_share_fails(tmp_path):
    good = same_everywhere()
    r_div, o_div = hard_divergence([7, 8])
    ref, our = suite(good, good)
    _, metal = suite(good, good)
    ref[2]["steps"], our[2]["steps"] = r_div, o_div
    problems, _ = cp.noise_problems(ref, our, metal)
    assert any("Metal never diverges" in p for p in problems)


def test_divergence_before_metal_fails(tmp_path):
    """We diverge one step earlier than Metal: neither exception covers it."""
    golden = ident_steps([7, 8, 9]) + [step(5, [(5, 0.9), (9, 0.05)])]     # gap 0.85 at step 3
    ours = ident_steps([7, 8]) + [step(42, [(42, 0.5), (7, 0.4)]), step(43, [(43, 0.5), (8, 0.4)])]
    metals = ident_steps([7, 8, 9]) + [step(77, [(77, 0.5), (5, 0.4)])]    # Metal only at step 3
    good = same_everywhere()
    ref, our = suite(good, good)
    metal = copy.deepcopy(ref)
    ref[2]["steps"], our[2]["steps"], metal[2]["steps"] = golden, ours, metals
    problems, _ = cp.noise_problems(ref, our, metal)
    assert any("Metal diverges only at step 3" in p for p in problems)


def test_identical_count_drops_to_metals_own(tmp_path):
    """Two near-tie divergences: C8 wants 3 of 4, C19 wants min(3, Metal's own)."""
    golden = same_everywhere() + [ident_steps([7, 8]) + [step(6, [(6, 0.6), (106, 0.4)])]] * 4
    ours = [list(s) for s in golden]
    ref, our = [], []
    for i, name in enumerate(NAMES):
        ids = [10 + i, 20 + i]
        if i in (0, 3):                                      # we diverge on p0 and p3, both near ties
            g, o = near_tie_divergence([7, 8])
            ours[i] = o
        else:
            g = o = golden[4 + i]
        ref.append(make(name, ids, g))
        our.append(make(name, ids, ours[i]))
    metal = copy.deepcopy(ref)

    problems, lines = cp.noise_problems(ref, our, metal)     # Metal identical: C8's 3 still required
    assert any("greedy-identical prompts: 2/4, 3 required" in p for p in problems)
    assert not any("near-tie" in p for p in problems)

    late = ident_steps([7, 8]) + [step(9, [(9, 0.5), (6, 0.4)])]     # Metal diverges on p1 and p2
    metal[1]["steps"], metal[2]["steps"] = late, late                # too: min(3, 2) = 2, we match
    problems, lines = cp.noise_problems(ref, our, metal)
    assert problems == []
    assert any("greedy-identical prompts 2/4, limit 2" in line for line in lines)


def test_prompt_mismatch_is_reported(tmp_path):
    good = same_everywhere()
    ref, our = suite(good, good)
    _, metal = suite(good, good)
    problems, _ = cp.noise_problems(ref, our, metal[:3])
    assert any("prompt count differs" in p for p in problems)
    metal[1]["prompt"] = [999]
    problems, _ = cp.noise_problems(ref, our, metal)
    assert any("prompt ids differ" in p for p in problems)


def test_diff_strict_noise_cli(tmp_path, monkeypatch, capsys):
    good = same_everywhere()
    ref, our = suite(good, good)
    _, metal = suite(good, good)
    mfp = write(tmp_path, "metal", metal)
    rfp, ofp = write(tmp_path, "ref", ref), write(tmp_path, "our", our)
    monkeypatch.setattr("sys.argv", ["x", "diff", "--strict", "--noise", mfp, rfp, ofp])
    cp.main()                                                # must not raise SystemExit
    assert "C8 strict (C19, limits vs llama.cpp Metal): PASS" in capsys.readouterr().out

    bad_our = copy.deepcopy(good)
    bad_our[0][0] = step(99, [(99, 0.95), (7, 0.03)])        # divergence with a big reference gap
    bad_ref, bad_our = suite(good, bad_our)
    rfp, ofp = write(tmp_path, "ref", bad_ref), write(tmp_path, "our", bad_our)
    monkeypatch.setattr("sys.argv", ["x", "diff", "--strict", "--noise", mfp, rfp, ofp])
    with pytest.raises(SystemExit) as ei:
        cp.main()
    assert ei.value.code == 1
    assert "C8 strict: FAIL" in capsys.readouterr().out