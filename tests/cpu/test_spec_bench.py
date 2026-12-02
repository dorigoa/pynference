"""S32 step 3: `bench/spec_bench.py` (C15), driven on the CPU with the `FakeModel`.

The script needs two GPUs to mean anything, but everything it *decides* is host-side:
which prompts it reads, that it runs the plain loop and the drafter on the same prompt
in the same process, that a record carries the C15 keys, that the two answers are
compared token by token, what "same token, different tie" means (C12's `gap`), and what
the exit code says when the text changes. `dev=None` switches the device syncs off, so
`main` runs end to end here with the fakes of `fake_model.py`.
"""
import importlib.util
import json
import math
import pathlib

import pytest
import torch
from fake_model import FakeModel

ROOT = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("spec_bench_mod",
                                               ROOT / "bench" / "spec_bench.py")
sb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sb)

C15_KEYS = {"tok_s_off", "tok_s_on", "speedup", "drafted", "accepted", "steps",
            "identical", "first_diff", "gap"}


class _Tok:
    """A tokenizer small enough that the fake model's greedy rule stays interesting."""
    bos_id, eos_id = 2, 0
    eog_ids = {0}

    def encode(self, text, add_bos=True):
        ids = [b % 11 + 1 for b in text.encode()]
        return [self.bos_id] + ids if add_bos else ids

    def decode(self, ids, special=False):
        return " ".join(str(i) for i in ids)

    def token_bytes(self, tid, special=True):
        return str(tid).encode()


class _TP:
    is_main, world, device = True, 1, None            # None: `_sync` becomes a no-op

    def close(self):
        pass


def _model(g, tp, max_ctx=4096):
    m = FakeModel()
    m.max_ctx = max_ctx
    return m


@pytest.fixture
def bench(monkeypatch, tmp_path):
    """`main` with fakes in place of the GGUF, the TP group and the model."""
    monkeypatch.setattr(sb, "TP", _TP)
    monkeypatch.setattr(sb, "GGUFFile", lambda path: path)
    monkeypatch.setattr(sb, "load_tokenizer", lambda g: _Tok())
    monkeypatch.setattr(sb, "load_model", _model)
    monkeypatch.setattr(sb, "chat_prompt", lambda msgs: " ".join(m["content"] for m in msgs))
    monkeypatch.setattr(sb, "PROMPTS", [
        {"name": "two-word", "text": "ab ab ab ab ab ab ab ab"},
        {"name": "list", "text": "abc def abc def abc def abc def"},
    ])
    out = tmp_path / "spec.json"
    return out


def _run(bench, extra=()):
    code = sb.main(["-m", "fake.gguf", "-o", str(bench), "--max-tokens", "16",
                    "--warmup", "1", *extra])
    return code, json.loads(bench.read_text(encoding="utf-8"))


# ---- what it reads and offers ----

def test_it_measures_the_s29_prompts():
    assert len(sb.PROMPTS) == 6, "C15: the 6 golden prompts of S29"
    for p in sb.PROMPTS:
        assert p["name"] and (("text" in p) ^ ("messages" in p))


def test_the_plain_path_is_never_the_one_asked_for():
    """C15 always compares two runs: `--spec off` has nothing to compare against, so the
    option only offers the drafters that exist (S33's `mtp` will show up by itself)."""
    assert "off" not in sb.SPEC_KINDS_ON
    assert sb.SPEC_KINDS_ON == [k for k in sb.SPEC_KINDS if k != "off"]


def test_the_defaults_are_the_chat_ones(bench, capsys):
    code, doc = _run(bench)
    assert doc["spec"] == "ngram" and doc["spec_k"] == 3 and doc["max_tokens"] == 16
    assert doc["greedy"]["temp"] == 0.0 and code == 0


def test_a_kind_the_option_does_not_offer_is_refused(bench):
    with pytest.raises(SystemExit):
        sb.main(["-m", "fake.gguf", "--spec", "off"])


# ---- what it does ----

def test_both_answers_are_measured_on_the_same_prompt_in_one_process(bench, capsys):
    code, doc = _run(bench)
    recs = doc["prompts"]
    assert [r["name"] for r in recs] == ["two-word", "list"]
    for r in recs:
        assert C15_KEYS <= set(r), "C15 asks for exactly these keys"
        assert r["n_gen"] == 16 and r["identical"] and r["first_diff"] is None
        assert r["gap"] is None
        assert r["steps"] > 0 and r["drafted"] > 0, "these prompts repeat: the drafter drafts"
        assert r["accepted"] > 0 and r["accepted"] <= r["drafted"]
        assert r["tok_s_off"] > 0 and r["tok_s_on"] > 0
        assert abs(r["speedup"] - r["tok_s_on"] / r["tok_s_off"]) < 0.01
    assert code == 0, "identical answers"


def test_the_records_are_printed_as_json_one_line_per_prompt(bench, capsys):
    assert _run(bench)[0] == 0
    lines = capsys.readouterr().out.splitlines()
    printed = [json.loads(l) for l in lines if l.startswith("{")]
    assert len(printed) == 2 and [p["name"] for p in printed] == ["two-word", "list"]
    assert any("mean x" in l for l in lines), "a summary line"
    assert any("goals" in l for l in lines)


def test_the_second_run_does_not_inherit_the_first_one_s_context(bench, monkeypatch):
    """Two `Session`s share one model: a fresh `Session` has no prefix of its own to
    compare the prompt against, so without the reset the speculative run would continue
    on the answer the plain run left in the cache -- fast, and not the same question."""
    seen = []
    real = sb.Session

    class Spy(real):
        def generate(self, ids, *a, **k):
            seen.append((self.drafter is not None, self.model.n_past))
            return real.generate(self, ids, *a, **k)

    monkeypatch.setattr(sb, "Session", Spy)
    assert _run(bench)[0] == 0
    assert [d for d, _ in seen[:4]] == [False, False, True, True], "off first, then on"
    assert [n for _, n in seen[0:1] + seen[2:3] + seen[4:5] + seen[6:7]] == [0, 0, 0, 0], \
        "each path opens its conversation on an empty cache, prompt re-prefilled"


def test_a_prompt_longer_than_the_context_is_skipped_by_every_rank(bench, capsys):
    code, doc = _run(bench, ["--ctx", "24"])
    assert all(r.get("too_long") and "tok_s_off" not in r for r in doc["prompts"])
    assert "TOO LONG" in capsys.readouterr().out
    assert code == 1, "nothing was measured"


# ---- the timing helper ----

def test_the_warmup_runs_the_same_thing_and_is_discarded():
    calls, resets = [], []
    gen, dt = sb._timed(lambda: calls.append(1) or [7, 8], None, 2,
                        reset=lambda: resets.append(1))
    assert gen == [7, 8] and len(calls) == 3, "2 discarded + 1 measured"
    assert resets == [1], "the conversation opens once, the rest self-resets"


def test_the_margin_is_the_probability_gap_of_the_plain_run():
    m = FakeModel()
    ids, gen = [1, 2, 3], [4, 5]
    gap = sb._margin(m, None, ids, gen, at=2)
    p = torch.softmax(m.logits_for(ids + gen).float(), -1)
    top = torch.topk(p, 2).values
    assert math.isclose(gap, float(top[0] - top[1]), abs_tol=1e-6)
    assert m.ctx == ids + gen, "re-feeding the greedy prefix gives the logits of that step"


# ---- what the summary says ----

def _rec(name, **kw):
    r = {"name": name, "n_prompt": 10, "n_gen": 16, "tok_s_off": 10.0, "tok_s_on": 20.0,
         "speedup": 2.0, "drafted": 10, "accepted": 5, "steps": 5, "identical": True,
         "first_diff": None, "gap": None}
    r.update(kw)
    return r


def test_a_different_token_is_only_forgiven_as_a_near_tie(capsys):
    assert sb.summarize([_rec("a"), _rec("b")], "ngram", 3, lambda *a, **k: None) == 0

    sb.summarize([_rec("tie", identical=False, first_diff=7, gap=0.001)], "ngram", 3, print)
    out = capsys.readouterr().out
    assert "TEXT DIFFERS at 7" in out and "near-tie, C12" in out

    sb.summarize([_rec("bug", identical=False, first_diff=3, gap=0.4)], "ngram", 3, print)
    out = capsys.readouterr().out
    assert "TEXT DIFFERS at 3" in out and "BUG" in out

    for bad in ("tie", "bug"):
        rec = _rec(bad, identical=False, first_diff=1, gap=0.001 if bad == "tie" else 0.4)
        assert sb.summarize([rec], "ngram", 3, lambda *a, **k: None) == 1, "C14 was broken"


def test_the_goals_are_read_out_but_never_gate_a_run(capsys):
    slow = [_rec("a", speedup=0.5, tok_s_on=5.0), _rec("b", speedup=0.4, tok_s_on=4.0)]
    assert sb.summarize(slow, "ngram", 3, print) == 0, "speed is a goal, not a contract"
    out = capsys.readouterr().out
    assert "mean x0.45" in out and "goals: mean >= 1.50x -> no" in out
    assert "no prompt below 0.97x -> no (b)" in out and "worst x0.40 (b)" in out


def test_a_model_without_verify_is_said_so_and_costs_no_run(bench, monkeypatch, capsys):
    monkeypatch.setattr(sb, "load_model",
                        lambda g, tp, max_ctx=4096: type("M", (), {"spec_max": 0,
                                                                    "max_ctx": max_ctx})())
    assert sb.main(["-m", "fake.gguf", "-o", str(bench), "--max-tokens", "4"]) == 2
    assert "not available on this model" in capsys.readouterr().out
