"""CPU tests for bench/spec_sim.py, the n-gram drafter replay of plan S29 step 5.

The arithmetic is hand-checked on small token sequences: which n-gram the
drafter matches (longest suffix first, most recent occurrence, never the
suffix itself), how many of its proposals greedy sampling keeps, and the
cycle accounting (each cycle consumes the accepted tokens + the target's own
token). Also covers the degenerate-generation flags of the S29 traps and
`main` on a JSON file written by `bench/spec_cost.py --generate`.
"""
import importlib.util
import json
import pathlib
import random

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("spec_sim_mod", ROOT / "bench" / "spec_sim.py")
ss = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ss)


# --------------------------------------------------------------------- propose
def test_propose_longest_suffix_wins():
    # ends with [1,2,3]; that 3-gram occurred once (followed by 40,99), while the
    # bigram [2,3] occurred more recently (followed by 50,1) -> the 3-gram wins.
    hist = [1, 2, 3, 40, 99, 20, 2, 3, 50, 1, 2, 3]
    assert ss.ngram_propose(hist, 3, 2) == [40, 99]
    assert ss.ngram_propose(hist, 2, 2) == [50, 1]          # only the bigram now
    assert ss.ngram_propose(hist, 5, 2) == [40, 99]         # n=5,4 match nothing


def test_propose_most_recent_occurrence():
    hist = [1, 2, 10, 1, 2, 20, 1, 2]
    assert ss.ngram_propose(hist, 2, 2) == [20, 1]          # not [10, 1]


def test_propose_never_matches_the_suffix_itself():
    hist = [1, 2, 1, 2]
    assert ss.ngram_propose(hist, 2, 2) == [1, 2]           # the occurrence at 0


def test_propose_needs_a_bigram():
    # only single tokens repeat: an n-gram drafter with max_n >= 2 cannot guess
    assert ss.ngram_propose([1, 2, 1, 3, 1, 4], 3, 3) == []
    assert ss.ngram_propose([1, 2, 3, 4], 3, 3) == []
    assert ss.ngram_propose([7], 3, 3) == []
    assert ss.ngram_propose([], 3, 3) == []


def test_propose_truncates_to_what_the_history_knows():
    hist = [1, 2, 3, 4, 5, 6, 1, 2, 3]
    assert ss.ngram_propose(hist, 4, 2) == [4, 5]
    assert ss.ngram_propose(hist, 4, 7) == [4, 5, 6, 1, 2, 3]   # k=7, only 6 left to know


# -------------------------------------------------------------------- simulate
def test_simulate_hand_computed():
    # prompt [1,2,3,4], greedy [5,6,1,2,3,4,7,8]: only the [1,2] cycle predicts
    seq, first = [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 7, 8], 3
    assert ss.simulate(seq, first, 4, 2) == (2, 6)
    assert ss.mean_accepted(seq, first, 4, 2) == pytest.approx(2 / 6)
    # the last proposal runs off the end: 1 accepted, the bonus token is not there
    assert ss.simulate([1, 2, 3, 9, 1, 2, 3], 2, 3, 3) == (1, 4)


def test_simulate_nothing_to_generate():
    assert ss.simulate([1, 2, 3], 2, 4, 4) == (0, 0)
    assert ss.mean_accepted([1, 2, 3], 2, 4, 4) == 0.0


def test_simulate_bounds_and_cycle_accounting():
    rnd = random.Random(29)
    for seed in range(6):
        rnd.seed(seed)
        n_prompt, n_gen, k = 8, 40, 3
        seq = [rnd.randrange(6) for _ in range(n_prompt + n_gen)]
        accepted, cycles = ss.simulate(seq, n_prompt - 1, 4, k)
        assert cycles >= 1 and accepted <= cycles * k
        # each cycle consumes accepted + 1; the last one may overrun the record
        assert n_gen <= accepted + cycles <= n_gen + k


# ------------------------------------------------------------------------ flaw
def rec(**kw):
    base = {"name": "p", "n_prompt": 4, "all_finite": True, "top1_frac": 0.1,
            "prompt": [1, 2, 3, 4], "gen": list(range(20))}
    base.update(kw)
    return base


def test_flaw_flags_the_worthless_generations():
    assert ss.flaw(rec()) is None
    assert "finite" in ss.flaw(rec(all_finite=False))
    assert "only" in ss.flaw(rec(gen=[1, 2, 3]))
    assert "fake" in ss.flaw(rec(gen=[5] * 15 + list(range(10))))     # 5 in 15/25
    assert ss.flaw(rec(gen=[5] * 10 + list(range(6, 16)))) is None    # 10/20 is fine


def test_analyze_hand_computed_replay():
    # the prompt [10,11,12,13] recurs three times in the generation, each time
    # worth 2 accepted tokens out of 14 cycles (max_n=3, k=2)
    gen = [10, 11, 12, 13, 20, 21, 10, 11, 12, 13, 30, 31, 10, 11, 12, 13, 40, 41, 42, 43]
    a = ss.analyze(rec(name="code-write", prompt=[10, 11, 12, 13], gen=gen), ks=[2], max_ns=[3])
    assert a["acc"]["3/2"] == pytest.approx(6 / 14)
    assert a["flaw"] is None and a["n_gen"] == 20


def test_analyze_uses_the_prompt_tokens():
    with_prompt = ss.analyze(rec(name="p", prompt=[1, 2, 3], gen=[1, 2, 3, 4]),
                             ks=[3], max_ns=[3])
    assert with_prompt["acc"]["3/3"] == pytest.approx(1 / 3)
    assert with_prompt["n_prompt"] == 3
    # without the prompt ids the drafter only sees a 4-token sequence: no match
    bare = ss.analyze({"name": "p", "gen": [1, 2, 3, 4]}, ks=[3], max_ns=[3])
    assert bare["acc"]["3/3"] == 0.0 and bare["n_prompt"] == 0
    assert set(with_prompt["acc"]) == {"3/3"}


def test_analyze_covers_every_ks_and_max_n():
    a = ss.analyze(rec())
    assert set(a["acc"]) == {f"{m}/{k}" for m in ss.MAX_NS for k in ss.KS}
    assert all(0.0 <= v <= k for key, v in a["acc"].items() for k in [int(key.split("/")[1])])


# ------------------------------------------------------------------------ cost
def test_parse_costs_and_gain():
    assert ss.parse_costs([]) == {}
    assert ss.parse_costs(["2=5.88", "4=9.117"]) == {2: 5.88, 4: 9.117}
    with pytest.raises(ValueError):
        ss.parse_costs(["2"])
    assert ss.gain(0.35, 5.881) == pytest.approx(1.35 / 5.881)
    assert ss.gain(0.0, 1.0) == 1.0                     # no drafter, no gain, no cost


def test_gain_rows_uses_T_equal_k_plus_1():
    acc = {"4/1": 0.35, "4/2": 0.57, "4/3": 0.67, "4/4": 0.72}
    assert ss.gain_rows(acc, [1, 2, 3, 4], 4, {2: 2.0, 4: 4.0}) == [
        (1, 2, 2.0, 0.675), (3, 4, 4.0, 0.4175)]        # k=2,4 have no c(T)


# -------------------------------------------------------------------------- io
def write_suite(tmp_path, name="suite"):
    data = {"model": "test-model", "max_tokens": 20, "prompts": [
        {"name": "code-write", "n_prompt": 4, "all_finite": True, "top1": 9,
         "top1_frac": 0.15, "prompt": [10, 11, 12, 13],
         "gen": [10, 11, 12, 13, 20, 21, 10, 11, 12, 13, 30, 31,
                 10, 11, 12, 13, 40, 41, 42, 43]},
        {"name": "summarize", "n_prompt": 9999, "too_long": True},
        {"name": "chat-it", "n_prompt": 4, "all_finite": True, "top1": 7,
         "top1_frac": 0.75, "prompt": [1, 2, 3, 4], "gen": [7] * 15 + [1, 2, 3, 4, 5]},
    ]}
    path = tmp_path / f"spec_gen_{name}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_main_reports_skipped_flawed_and_sound(tmp_path, capsys):
    rc = ss.main([str(write_suite(tmp_path)), "--ks", "2", "--max-n", "3"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "[test-model]" in out
    assert "summarize      skipped: prompt 9999" in out
    assert "chat-it" in out and "fake" in out
    assert "MODEL MEAN" in out and "over 1 sound prompts" in out
    # one SIM line per prompt (flawed ones are printed too, for the record)
    assert out.count("SIM code-write") == out.count("SIM chat-it") == 1
    sound = [float(l.split("acc=")[1]) for l in out.split("\n") if l.startswith("SIM code-write")]
    assert sound == [pytest.approx(6 / 14, abs=1e-3)]        # the replay above, rounded


def test_main_gain_mode_counts_the_target(tmp_path, capsys):
    # code-write: 6 accepted over 14 cycles at max_n=3, k=2 -> (1 + 0.429) / 1.2 = 1.190
    rc = ss.main([str(write_suite(tmp_path)), "--ks", "2", "--max-n", "3", "--cost", "3=1.2"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "gain = (1 + accepted) / c(T), T = k + 1, max_n = 3" in out
    line = [l for l in out.split("\n") if l.startswith("GAIN code-write")][0]
    assert "k=2 T=3 c=1.20 gain=1.190 above" in line
    assert "GAIN chat-it" not in out                    # the flawed one is not counted
    assert "GAIN MEAN     1.19   mean of 1 sound prompts" in out
    assert "GAIN >= 1.15     1   of 1 sound prompts" in out


def test_main_without_files_is_an_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ss, "DEFAULT_GLOB", str(tmp_path / "nothing" / "spec_gen_*.json"))
    assert ss.main([]) == 1
    err = capsys.readouterr().err
    assert "no spec_gen_*.json" in err and "--generate" in err
