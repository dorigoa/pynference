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

`--profile` (plan S34 step 1) is checked the same way: the pieces it times, the transport
prewarm that has to come before them, and that taking a cycle apart never runs an answer.
"""
import importlib.util
import json
import math
import pathlib
import re
import time

import pytest
import torch
from fake_model import FakeModel
from pynference.spec import MTPDrafter, SpecController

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
    rank = 0                                          # `parallel.py:49` always has one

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

    def spy(kind, k, model, warn=lambda msg: None, draft_model=None, adaptive=True):
        seen.update(kind=kind, draft_model=draft_model)
        return real(kind, k, model, warn, draft_model, adaptive=adaptive)

    monkeypatch.setattr(sb, "make_spec", spy)
    _run(bench, ["--spec", "ngram", "--spec-draft-model", "/x/mtp.gguf"])
    assert seen == {"kind": "ngram", "draft_model": "/x/mtp.gguf"}


def test_a_drafter_that_counts_its_own_steps_says_so(bench, capsys, monkeypatch):
    """S33 step 5: when our acceptance comes out below llama.cpp's, the first question is
    whether the head was still holding the model's hidden state. `MTPDrafter` counts that
    (`steps`, `desync`), so the bench has to print them -- out of the measurements, and only
    for a drafter that counts (`NGramDrafter` has neither, and stays quiet)."""
    real = sb.make_spec

    def with_counters(kind, k, model, warn=lambda msg: None, draft_model=None, adaptive=True):
        drafter, controller = real(kind, k, model, warn, draft_model, adaptive=adaptive)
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


# ---- the prompt set (plan S36 step 4: prompts that do not trigger reasoning) ----

def test_the_record_says_which_prompt_set_it_belonged_to(bench):
    """S36's table puts the 6 golden prompts and a second, shorter set side by side. A JSON
    that cannot say which set its records came from is unreadable once it leaves the window."""
    code, doc = _run(bench)
    assert code == 0 and doc["prompt_set"] == "golden"


def test_another_prompt_file_replaces_the_six(bench, tmp_path, capsys):
    """`--prompts` is the whole knob: the same two paths (off, on), the same arms, a
    different question. Both shapes are accepted, `text` and `messages`."""
    other = tmp_path / "other.json"
    other.write_text(json.dumps([
        {"name": "count", "text": "uno due tre uno due tre uno due tre"},
        {"name": "ask", "messages": [{"role": "user", "content": "abc abc abc abc"}]},
    ]), encoding="utf-8")
    code, doc = _run(bench, ["--prompts", str(other)])
    assert code == 0
    assert [r["name"] for r in doc["prompts"]] == ["count", "ask"]
    assert doc["prompt_set"] == str(other)
    assert "['count', 'ask']" in capsys.readouterr().out, \
        "the run says out loud which set it is measuring"


@pytest.mark.parametrize("cases", [
    [],                                          # empty: nothing to measure, and no message
    [{"text": "a nameless prompt"}],
    [{"name": "both", "text": "a", "messages": [{"role": "user", "content": "a"}]}],
    [{"name": "neither"}],
])
def test_a_file_that_is_not_the_prompt_shape_is_refused_before_anything_opens(
        bench, tmp_path, monkeypatch, capsys, cases):
    """`prompt_ids` reads `p["text"]` or `chat_prompt(p["messages"])`, so an entry without
    exactly one of them would fail deep in the measured loop, after a 27 GB load."""
    def no_open(path):
        raise AssertionError("the GGUF opened with a bad --prompts file")

    monkeypatch.setattr(sb, "GGUFFile", no_open)
    path = tmp_path / "p.json"
    for entry in cases:
        path.write_text(json.dumps(entry), encoding="utf-8")
        assert sb.main(["-m", "fake.gguf", "-o", str(bench), "--prompts", str(path)]) == 2
    assert capsys.readouterr().out.count("--prompts") == len(cases)
    assert not bench.exists()


def test_a_missing_or_unparsable_prompt_file_is_said_not_crashed(bench, tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    for path in (tmp_path / "nope.json", bad):
        assert sb.main(["-m", "fake.gguf", "-o", str(bench), "--prompts", str(path)]) == 2
    assert capsys.readouterr().out.count("--prompts") == 2


# ---- the adaptive arm (plan S34 step 4) ----

def test_without_the_flag_the_run_is_the_pinned_arm_of_s32_and_s33(bench, capsys):
    """`--spec-k` stays a pinned k unless asked: the two rows of the S34 table are the same
    drafter with and without the rule, so the old arm must not silently become adaptive."""
    code, doc = _run(bench)
    assert doc["spec_adaptive"] is False and doc["spec_k"] == 3
    assert all("k_mean" not in r for r in doc["prompts"]), "one k, nothing to average"
    assert "ngram k=3" in capsys.readouterr().out


def test_the_adaptive_arm_reports_the_k_it_used_on_each_prompt(bench, capsys):
    """The sheet's table is speedup **and** the mean k per prompt: the claim is that the depth
    follows the text, and a row that cannot say which k it ran at cannot show that."""
    code, doc = _run(bench, ["--adaptive"])
    assert code == 0
    assert doc["spec_adaptive"] is True
    assert doc["spec_k"] == 3, "--spec-k is the ceiling the controller may ask for"
    out = capsys.readouterr().out
    assert "ngram adaptive k<=3" in out, "the arm says which rule it ran, not a cold-start k"
    for r in doc["prompts"]:
        lo, hi = r["k_range"]
        assert 0 <= lo <= r["k_mean"] <= hi <= 3
        assert lo <= r["k_mode"] <= hi
        assert r["steps"] > 0, "these prompts repeat: the drafter still drafts"
    assert "k per prompt" in out


def test_the_adaptive_k_follows_the_text_not_the_option(bench, capsys, monkeypatch):
    """One pair for the whole bench, and a per-prompt delta: if the counters were read
    cumulative the second prompt would report the first one's history too, and the table
    would look like the controller had read the whole run before answering."""
    seen = []
    real = sb._mean_k

    def spy(asked, slept):
        seen.append(list(asked))
        return real(asked, slept)

    monkeypatch.setattr(sb, "_mean_k", spy)
    assert _run(bench, ["--adaptive", "--max-tokens", "24"])[0] == 0
    assert len(seen) == 2 and seen[1] != [0] * len(seen[1])
    assert sum(seen[0]) <= 24 and sum(seen[1]) <= 24, "a prompt cannot ask more cycles than it has tokens"


def test_the_sleep_is_part_of_the_k_of_a_prompt():
    """k = 0 is in the average or a drafter that correctly gave up on a text reads as k = 1,
    which is the difference between "it stopped proposing" and "it proposed the cheapest"."""
    assert sb._mean_k([0, 0, 0], 10) == (0.0, 0, [0, 0])
    assert sb._mean_k([2, 1], 0) == (1.33, 1, [1, 2])
    assert sb._mean_k([], 0) == (None, None, []), "nothing ran: no k to claim"
    # the range spans the holes (k = 3 was never asked for) and includes the sleep: it is what
    # the table says about the arm, not about the average
    assert sb._mean_k([0, 1, 0, 3], 1) == (2.8, 4, [0, 4])


# ---- the timing helper ----

def test_the_warmup_runs_the_same_thing_and_is_discarded():
    calls, resets = [], []
    gen, dt = sb._timed(lambda: calls.append(1) or [7, 8], None, 2,
                        reset=lambda: resets.append(1))
    assert gen == [7, 8] and len(calls) == 3, "2 discarded + 1 measured"
    assert resets == [1], "the conversation opens once, the rest self-resets"


# ---- where a run is, and where it stopped (job S36-1: four arms died on their
# `timeout` with one line in the log, and there was nothing to read from that) ----

def test_the_log_says_which_phase_the_run_is_in(bench, capsys):
    """Which of the two runs was it in, and was it still generating or already replaying
    a trace? `--watch` reads a mark, so the marks print whether or not anybody asked to
    watch -- the one line a timed-out arm leaves behind is the one line too few."""
    code, _ = _run(bench)
    lines = [ln[len("[spec_bench]   "):].split(" t+")[0]
             for ln in capsys.readouterr().out.splitlines()
             if ln.startswith("[spec_bench]   ")]
    assert lines[:6] == ["encode [two-word]", "off warmup [two-word]", "off run [two-word]",
                         "on warmup [two-word]", "on run [two-word]",
                         "compare [two-word]"], lines
    assert lines[6] == "done [two-word]", "identical texts: no margin, no trace to walk"
    assert lines[-1] == "done [list]", "the last prompt closes its own sequence"


def test_a_mark_without_a_say_still_reaches_the_watchdog():
    """`bench_one` is called without `say` by the CPU tests and by anything that wants the
    record and no log; the watchdog must still know where the run is, which is the only
    thing it prints."""
    where = dict(sb.WHERE)
    try:
        sb.WHERE.update(t0=time.perf_counter())
        sb._mark("quiet", "on run")
        assert sb.WHERE["prompt"] == "quiet" and sb.WHERE["phase"] == "on run"
    finally:
        sb.WHERE.clear()
        sb.WHERE.update(where)


def test_the_watchdog_dumps_the_stacks_of_a_run_that_stopped(capfd):
    """The dump is the point: a phase that does not move and counters that do not move is
    a hang, and the stacks of this rank are the answer. Ticks of 20 ms so the test costs a
    few hundred of them, and a `FakeModel` for the counters. `faulthandler` writes to the
    descriptor, so this reads `capfd`, not `capsys`."""
    where = dict(sb.WHERE)
    try:
        now = time.perf_counter()
        sb.WHERE.update(prompt="hang", phase="on run", t0=now, tphase=now)
        stop = sb._watch(lambda *a, **k: print(*a, **k), FakeModel(), None, None, 0.02)
        time.sleep(0.25)
        cap = capfd.readouterr()              # one read: a second `readouterr` would answer
        err, out = cap.err, cap.out           # empty, having drained the capture already
        stop.set()
    finally:
        sb.WHERE.clear()
        sb.WHERE.update(where)
    assert "STUCK in on run [hang]" in err + out, err + out
    assert "test_spec_bench.py" in err, "the dump names the frame that is not moving"


def test_the_watchdog_reports_a_run_that_is_still_moving(capfd):
    """The other half, and the half the job reads on a healthy arm: the line says which
    prompt and phase, and carries the counters -- a drafter whose `steps` climb is a
    drafter that is working, however slow the model is."""
    where = dict(sb.WHERE)
    try:
        now = time.perf_counter()
        sb.WHERE.update(prompt="slow", phase="on run 0", t0=now, tphase=now)
        m = FakeModel()
        stop = sb._watch(lambda *a, **k: print(*a, **k), m, None, None, 0.05)
        for i in range(12):                  # the run moves under the watchdog's feet
            time.sleep(0.02)
            m.n_past += 1                    # a context growing one token at a time
            sb._mark("slow", f"on run {i}")  # and a phase that is not the same as before
        time.sleep(0.06)
        cap = capfd.readouterr()              # one read, as above
        err, out = cap.err, cap.out
        stop.set()
    finally:
        sb.WHERE.clear()
        sb.WHERE.update(where)
    assert out.count("watch: [slow] on run") >= 2, out
    assert "STUCK" not in err + out, "a run that moves must not be dumped"
    assert "n_past" in out, out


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


def test_an_adaptive_summary_names_the_rule_instead_of_a_number(capsys):
    """`summarize` takes an int for a pinned arm and the arm's name for an adaptive one: a
    single k there would be the first cycle's cold-start guess printed as a result."""
    r = _rec("a", k_mean=1.5, k_mode=2, k_range=[0, 3])
    assert sb.summarize([r], "mtp", "adaptive k<=7", print) == 0
    out = capsys.readouterr().out
    assert "mtp adaptive k<=7 on 1 prompt" in out
    assert "k per prompt a 1.5 (2)" in out
    assert "k=adaptive" not in out
    assert sb.summarize([_rec("a")], "ngram", 3, print) == 0
    assert "ngram k=3 on 1 prompt" in capsys.readouterr().out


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


# ---- `--profile`: one cycle taken apart (plan S34 step 1) ----

class _Head:
    """A nextn head small enough for the CPU: `step` answers one row and hands the same
    hidden state back, which is all the profile needs to time a step and a draft."""
    def __init__(self, target, tp):
        self.target, self.tp = target, tp
        self.steps = 0

    def step(self, token, h, pos):
        self.steps += 1
        return FakeModel.logits_for([token]), h


class _Dr:
    """The transport a proposal needs: one int32 tensor broadcast from rank 0 (3.4)."""
    device = None

    def broadcast(self, t, src=0):
        return t


def _mtp(kind, k, model, warn=lambda msg: None, draft_model=None, adaptive=True):
    """`--spec mtp` with the fake head: `make_spec` would ask the target's architecture
    for a head file, and the fake model has no architecture to ask. The head is fake, the
    controller is not -- `--profile` times the cycle the arm's controller will ask for."""
    return MTPDrafter(_Head(model, _Dr())), SpecController(k, "mtp", adaptive)


class _NoSession:
    """`--profile` times pieces, never an answer: building a `Session` would mean the
    profile walked the loop it is meant to take apart."""
    def __init__(self, *a, **k):
        raise AssertionError("the profile must not run a generation")


def _profile(bench, monkeypatch, extra=()):
    monkeypatch.setattr(sb, "make_spec", _mtp)
    monkeypatch.setattr(sb, "Session", _NoSession)
    return sb.main(["-m", "fake.gguf", "-o", str(bench), "--spec", "mtp", "--spec-k", "3",
                    "--warmup", "1", "--profile-iters", "3", "--profile", *extra])


def test_the_cost_table_divides_a_cycle_by_one_token_of_the_plain_loop():
    cost = sb._cost_table(decode=10.0, sample=1.0, draft={1: 1.0, 2: 2.0, 3: 3.0},
                          verify={2: {"verify": 11.0, "rollback": 0.5, "graph_width": 2},
                                  3: {"verify": 12.0, "rollback": 0.5, "graph_width": None}})
    assert cost == {"2": round((11.0 + 0.5 + 1.0 + 2 * 1.0) / 11.0, 4),
                    "3": round((12.0 + 0.5 + 2.0 + 3 * 1.0) / 11.0, 4)}, \
        "a cycle is verify + rollback + the proposal + one sample per row"


def test_the_profile_times_every_piece_of_a_cycle(bench, monkeypatch, capsys):
    assert _profile(bench, monkeypatch) == 0
    doc = json.loads(bench.read_text(encoding="utf-8"))
    ts = list(range(2, FakeModel.spec_max + 1))            # every width the loop can ask
    assert doc["decode_step"] > 0 and doc["sample"] > 0 and doc["ngram"] >= 0
    assert doc["decode"] == "graph", "the path it measured, next to the timings"
    assert sorted(doc["verify"], key=int) == [str(t) for t in ts]
    assert sorted(doc["draft"], key=int) == [str(k) for k in range(1, FakeModel.spec_max)]
    assert sorted(doc["cost"], key=int) == [str(t) for t in ts]
    assert doc["step"] > 0 and doc["broadcast"] > 0
    assert doc["prefill"] == 512 and doc["n_prompt"] < 512, \
        "a context deeper than the prompt is measured by repeating it"
    out = capsys.readouterr().out
    assert "prewarm ok" in out and "head step" in out and "cost[T] of a cycle" in out
    assert "graph eager" in out, "the fake model captures no verify width"


def test_the_profile_costs_no_generation_and_names_the_transport_first(bench, monkeypatch,
                                                                       capsys):
    _profile(bench, monkeypatch)                           # _NoSession raises if used
    out = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("[profile]")]
    assert out[0].startswith("[profile] prompt"), "the round says what it measured"
    assert "prewarm ok" in out[1], "the transport buffers are final before any measurement"


def test_a_profile_that_cannot_prewarm_measures_nothing(bench, monkeypatch, capsys):
    class _NoVerify(FakeModel):
        def verify(self, tokens):
            raise RuntimeError("oneCCL said no")

    monkeypatch.setattr(sb, "load_model",
                        lambda g, tp, max_ctx=4096: _model(g, tp, max_ctx, cls=_NoVerify))
    assert _profile(bench, monkeypatch) == 1
    out = capsys.readouterr().out
    assert "PREWARM FAILED RuntimeError: oneCCL said no" in out
    assert "cost[T] of a cycle" not in out
    assert json.loads(bench.read_text(encoding="utf-8")).get("cost") is None, \
        "the settings are still written, with nothing measured in them"


def test_a_prompt_the_option_does_not_offer_is_said_so(bench, monkeypatch, capsys):
    assert _profile(bench, monkeypatch, ["--profile-prompt", "zzz"]) == 2
    assert "--profile-prompt 'zzz' is not one of" in capsys.readouterr().out


# ---- `--instrument` (job S36-3/S36-4): three executions of the loop arms stopped with the
# counters frozen and every rank's stack on the sampler's device read, which is not the call
# that left the device waiting. The GPU worker can say that about its own loop; only the
# bench can say it about the sequence the arms run. ----

INSTR = re.compile(r"^\[instr r(\d+)\] +(\d+) (\w+)")


def _instr_lines(out):
    return [ln for ln in out.splitlines() if INSTR.match(ln)]


def test_instrument_names_the_operation_and_closes_it(bench, capsys, monkeypatch):
    """One line before every call and one after it, with a counter that does not skip: the
    line with no `done` is the whole answer the job is run for, so the pairing -- and the
    shared numbering that lets two ranks' logs be read side by side -- is the mechanism."""
    code, doc = _run(bench, ["--instrument"])
    lines = _instr_lines(capsys.readouterr().out)
    assert code == 0 and doc["instrumented"] is True and lines
    seen, open_op, last = set(), None, 0
    for ln in lines:
        rank, n, name = INSTR.match(ln).groups()
        assert rank == "0", ln                                # whose this run is: see below
        if ln.endswith("..."):                          # the same number opens and closes
            assert int(n) == last + 1, f"counter skipped in {ln}"
            last = int(n)
            assert open_op is None, f"{open_op} never closed before {ln}"
            open_op, _ = name, seen.add(name)
        else:
            assert open_op == name and int(n) == last, f"{ln} does not close {open_op}"
            open_op = None
    assert open_op is None, "the run closed its last call"
    assert {"forward", "verify", "rollback", "draft", "accept"} <= seen, sorted(seen)
    monkeypatch.setattr(_TP, "rank", 1)      # two ranks write these lines at once, so each
    _run(bench, ["--instrument"])            # one has to say who it is: the label is `tp.rank`
    assert {INSTR.match(ln).group(1) for ln in _instr_lines(capsys.readouterr().out)} == {"1"}


def test_instrumenting_changes_the_timing_and_nothing_else(bench, capsys):
    """A diagnostic bolted onto the same run: the text it compares and the counters it
    prints have to be the ones the uninstrumented arm prints, or the diag is a different
    experiment from the row of the table it is here to explain. `tok_s_on` is the one field
    the syncs do move, and the header line says so."""
    _, plain = _run(bench)
    out_plain = capsys.readouterr().out
    _, inst = _run(bench, ["--instrument"])
    out_inst = capsys.readouterr().out
    assert plain["instrumented"] is False and _instr_lines(out_plain) == []
    assert _instr_lines(out_inst), "the instrumented run printed no operation"
    keys = ("n_gen", "drafted", "accepted", "steps", "identical", "first_diff", "accept_rate")
    assert [{k: p[k] for k in keys} for p in plain["prompts"]] == \
        [{k: p[k] for k in keys} for p in inst["prompts"]]
    assert "instrumented" in out_inst and "instrumented" not in out_plain
