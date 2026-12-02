"""S32 step 3: `bench/spec_bench.py` (C15), driven on the CPU with the `FakeModel`.

The script needs two GPUs to mean anything, but everything it *decides* is host-side:
which prompts it reads, that it runs the plain loop and the drafter on the same prompt
in the same process, that a record carries the C15 keys, that the two answers are
compared token by token, what "same token, different tie" means (C12's `gap`), and what
the exit code says when the text changes. `dev=None` switches the device syncs off, so
`main` runs end to end here with the fakes of `fake_model.py`.

The bottom of the file is the reading of a split: a model whose `verify` rows are not its
`forward` rows lets a trace be checked against arithmetic (`_Drift`), and the same split
asked of the paths with no drafter must come back agreeing.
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


def _model(g, tp, max_ctx=4096, cls=FakeModel):
    m = cls()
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


def test_the_head_file_option_reaches_the_pair(bench, monkeypatch):
    """C15 measures what the chat and the server run, so `--spec mtp` has to be able to
    name its head file here too (S33 step 4)."""
    seen: dict = {}
    real = sb.make_spec

    def spy(kind, k, model, warn=lambda msg: None, draft_model=None):
        seen.update(kind=kind, draft_model=draft_model)
        return real(kind, k, model, warn, draft_model)

    monkeypatch.setattr(sb, "make_spec", spy)
    _run(bench, ["--spec", "ngram", "--spec-draft-model", "/x/mtp.gguf"])
    assert seen == {"kind": "ngram", "draft_model": "/x/mtp.gguf"}


def test_a_drafter_that_counts_its_own_steps_says_so(bench, capsys, monkeypatch):
    """S33 step 5: when our acceptance comes out below llama.cpp's, the first question is
    whether the head was still holding the model's hidden state. `MTPDrafter` counts that
    (`steps`, `desync`), so the bench has to print them -- out of the measurements, and only
    for a drafter that counts (`NGramDrafter` has neither, and stays quiet)."""
    real = sb.make_spec

    def with_counters(kind, k, model, warn=lambda msg: None, draft_model=None):
        drafter, controller = real(kind, k, model, warn, draft_model)
        drafter.steps, drafter.desync = 42, 3
        return drafter, controller

    monkeypatch.setattr(sb, "make_spec", with_counters)
    assert _run(bench)[0] == 0
    lines = capsys.readouterr().out.splitlines()
    said = [l for l in lines if "drafter ngram" in l]
    assert len(said) == 1 and "steps 42" in said[0] and "desync 3" in said[0]


def test_a_drafter_that_counts_nothing_prints_nothing(bench, capsys):
    assert _run(bench)[0] == 0
    assert not [l for l in capsys.readouterr().out.splitlines() if "drafter ngram" in l]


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


def test_a_different_token_is_forgiven_only_as_c12_says(capsys):
    quiet = lambda *a, **k: None  # noqa: E731
    assert sb.summarize([_rec("a"), _rec("b")], "ngram", 3, quiet) == 0

    # (a) a near tie of the plain run: annotated, not a failure
    tie = _rec("tie", identical=False, first_diff=7, gap=0.001)
    assert sb.summarize([tie], "ngram", 3, print) == 0
    out = capsys.readouterr().out
    assert "TEXT DIFFERS at 7" in out and "near-tie, C12 (a)" in out

    # a wide margin with no control, or a control that agrees or splits later: a break
    bug = _rec("bug", identical=False, first_diff=27, gap=0.4)
    assert sb.summarize([bug], "ngram", 3, print) == 1
    out = capsys.readouterr().out
    assert "TEXT DIFFERS at 27" in out and "BUG" in out
    for ctrl in ({"fused": None, "torch": None}, {"fused": 28}):
        assert sb.summarize([bug], "ngram", 3, quiet, {"bug": ctrl}) == 1, ctrl

    # (b) a path with no drafter leaves the text at the same step or earlier (S32-4)
    for ctrl in ({"fused": 27, "torch": 48}, {"fused": None, "torch": 12}):
        assert sb.summarize([bug], "ngram", 3, print, {"bug": ctrl}) == 0, ctrl
        assert "C12 (b)" in capsys.readouterr().out

    # one unforgiven prompt fails the whole run
    assert sb.summarize([tie, bug], "ngram", 3, quiet, {"bug": {"fused": 30}}) == 1


def test_c12_split_reads_the_two_clauses():
    same = _rec("s")
    assert sb.c12_split(same) is None
    assert sb.c12_split(_rec("t", identical=False, first_diff=3, gap=0.0199)) == "near-tie"
    wide = _rec("w", identical=False, first_diff=3, gap=0.02)
    assert sb.c12_split(wide) == "bug"
    assert sb.c12_split(wide, {"torch": 3}) == "control"
    assert sb.c12_split(wide, {"torch": 4}) == "bug"
    unknown = _rec("u", identical=False, first_diff=3, gap=None)
    assert sb.c12_split(unknown, {}) == "bug"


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


# ---- reading why the two answers split ----

def _greedy_run(model, ids, n=32):
    """The plain loop's answer, as the script's `off` run produces it."""
    sess = sb.Session(model, _Tok())
    sess.reset()
    return sess.generate(ids, n, dict(sb.GREEDY), [0])


def test_the_off_walk_reads_the_decisions_the_plain_run_really_made():
    """`_trace`'s `off` side is a re-feed, not a recording: it is only the walk of the run
    that happened if every row's top1 is the token that run took at that index."""
    m, ids = FakeModel(), _Tok().encode("ab ab ab ab ab ab ab ab")
    gen = _greedy_run(m, ids, 12)
    rows = sb._walk(m, None, ids, gen, len(gen))
    assert [r[0] for r in rows] == list(gen)
    assert rows[3][1] == pytest.approx(sb._margin(m, None, ids, gen, 3), abs=1e-6)


class _Drift(FakeModel):
    """A model whose `verify` rows are not its `forward` rows.

    Every verify row is shifted by 0.25 -- the order is untouched, so the run keeps
    agreeing with the plain one token for token -- and from context length `_START` on
    that row's own top1 is pushed 3.0 down while token 15 is lifted: that row decides a
    different token, and that row is the split.

    The point for the trace is that the two kinds of drift stay separable: one the tokens
    never see (0.25, on every step before the split) and one that decides (2.75 on the
    token the other path took, at it), which is what S31's amplification looks like from
    the outside."""

    SHIFT, JUMP, START = 0.25, 3.0, 34

    def verify(self, tokens):
        pos0 = len(self.ctx)
        rows = FakeModel.verify(self, tokens)          # fresh tensor, safe to edit
        for i in range(rows.shape[0]):
            rows[i] += self.SHIFT
            if pos0 + i + 1 >= self.START:
                rows[i][int(rows[i].argmax())] -= self.JUMP
                rows[i][15] = 4.0
        return rows


def _both_paths(model, ids, n=32, k=3):
    """The two runs of one prompt as `bench_one` does them, and where they split."""
    drafter, controller = sb.make_spec("ngram", k, model, lambda msg: None)
    assert drafter is not None, "the fake model has spec_max 8"
    tok = _Tok()
    off, on = sb.Session(model, tok), sb.Session(model, tok, drafter, controller)
    off.reset()
    off_gen = off.generate(ids, n, dict(sb.GREEDY), [0])
    on.reset()
    on_gen = on.generate(ids, n, dict(sb.GREEDY), [0])
    d = next((i for i, (a, b) in enumerate(zip(off_gen, on_gen)) if a != b), None)
    return on, off_gen, on_gen, d


def test_the_trace_reads_the_two_rows_and_the_drift_under_them():
    ids = _Tok().encode("ab ab ab ab ab ab ab ab")
    on, off_gen, on_gen, d = _both_paths(_Drift(), ids)
    assert d is not None and 0 < d < len(on_gen) - 1, "the drift model must split the texts"
    n_verify = len(on.model.verify_sizes)
    t = sb._trace(on.model, None, on, ids, off_gen, on_gen, d, [0])
    assert t["replay_ok"], "the replay is only evidence when it re-ran the measured answer"
    assert t["off_row"][0] == off_gen[d] and t["on_row"]["top1"] == on_gen[d]
    assert t["on_row"]["via"] == "verify", "the row that split them was a drafted one"
    assert t["blocks_to_diff"] == len(on.model.verify_sizes) - n_verify
    assert t["drift_before"]["n"] >= 4 and t["drift_before"]["max"] == pytest.approx(
        _Drift.SHIFT, abs=1e-4), "a drift the tokens never saw"
    # the split row gave the `off` token 2.0 + SHIFT - JUMP, the `off` row gave it 2.0
    assert t["drift_at_diff"] == pytest.approx(_Drift.JUMP - _Drift.SHIFT, abs=1e-4)
    assert t["drift_at_diff"] > t["drift_before"]["max"], "the split row drifted more"
    assert 0 < len(t["drift_curve"]) <= 40


def test_a_split_is_also_read_out_with_the_rows_that_caused_it(capsys):
    t = {"off_row": [7, 0.001, 2.0, 1.9], "on_row": {"via": "verify", "top1": 9},
         "replay_ok": True, "blocks_to_diff": 11, "drift_at_diff": 2.75,
         "drift_before": {"n": 30, "median": 0.25, "max": 0.25}, "drift_curve": []}
    sb.summarize([_rec("a", identical=False, first_diff=7, gap=0.4, trace=t)],
                 "ngram", 3, print)
    out = capsys.readouterr().out
    assert "rows at 7" in out and "|drift| at the split 2.75" in out
    assert "in block 11" in out and "replay ok" in out


def test_the_control_asks_the_same_question_without_a_drafter(bench, monkeypatch, capsys):
    monkeypatch.setattr(sb, "load_model",
                        lambda g, tp, max_ctx=4096: _model(g, tp, max_ctx, cls=_Drift))
    code, doc = _run(bench)
    assert code == 1 and any(r["first_diff"] is not None for r in doc["prompts"])
    assert doc["control"], "a split prompt is asked of the plain paths too"
    assert all(v is None for d in doc["control"].values() for v in d.values()), \
        "no drafter, no verify: the plain paths agree"
    out = capsys.readouterr().out
    assert "off graph vs off fused: identical" in out and "off graph vs off torch" in out


def test_the_control_can_be_switched_off_and_its_paths_are_checked(bench, capsys):
    assert _run(bench, ["--control-decode", ""])[1]["control"] == {}
    assert sb.main(["-m", "fake.gguf", "-o", str(bench), "--control-decode", "graph,zzz"]) == 2
    assert "unknown path(s) ['zzz']" in capsys.readouterr().out
