"""S32 step 2: the `--spec off|ngram` / `--spec-k N` option, checked on the CPU.

The option does three things and all three are decidable without a device: what the two
entry points accept (defaults `off` and 3), what pair `make_spec` hands the `Engine`
(`off` is the pair the engine already ran with, so `Session.generate` picks today's loop
with no second switch, C14), and the fact that the pair is built on **every** rank, before
the followers branch into `follow()` -- a drafter on rank 0 only would send the two ranks
into different loops and one would wait forever on a collective (3.4).

A model that cannot verify a block is not an error: `make_spec` says so and generation
goes on token at a time, so `off` and `ngram` must produce the *same* text on the same
prompt (C12/C14 again, here with the `FakeModel`). The real timing and the real Gemma
answer live in the S32-2 job."""
import ast
import pathlib

import pytest
from fake_model import GREEDY, FakeModel, FakeTok

from pynference import cli, server
from pynference.cli import _spec_note
from pynference.engine import Engine
from pynference.spec import SPEC_KINDS, NGramDrafter, SpecController, make_spec

ROOT = pathlib.Path(__file__).resolve().parents[2]
ENTRY_POINTS = [(ROOT / "pynference" / "cli.py", "_chat"),
                (ROOT / "pynference" / "server.py", "main")]
PARSERS = [cli._chat_argv, server._server_argv]


class _NoVerify:
    """A family whose `verify` does not exist yet: the card's `spec_max == 0` model."""
    spec_max = 0


class _Half:
    spec_max = 1


class _Old:
    """A model class that predates `spec_max`: asking it is asking for nothing."""
    max_ctx = 4096


class _Room4:
    spec_max = 4


def _kinds(parse, argv):
    return parse(["-m", "x.gguf"] + argv)


# ---- what the factory hands the engine ----

def test_off_is_the_pair_the_engine_already_ran_with():
    notes: list[str] = []
    assert make_spec("off", 3, FakeModel(), notes.append) == (None, None)
    assert notes == []


def test_off_never_warns_about_a_model_it_was_not_asked_to_use():
    notes: list[str] = []
    for model in (_NoVerify(), _Half(), _Old()):
        assert make_spec("off", 3, model, notes.append) == (None, None)
    assert notes == []


def test_ngram_builds_a_drafter_and_a_controller():
    notes: list[str] = []
    drafter, controller = make_spec("ngram", 3, FakeModel(), notes.append)
    assert isinstance(drafter, NGramDrafter) and isinstance(controller, SpecController)
    assert controller.k() == 3, "the k the user asked for, not one invented for them"
    assert notes == []


@pytest.mark.parametrize("model,wanted,got", [
    (FakeModel(), 3, 3),               # FakeModel.spec_max == 8: the k fits as it is
    (FakeModel(), 7, 7),               # spec_max - 1: the last width that fits
    (FakeModel(), 8, 7),               # spec_max rows would verify [pending] + 8 = 9
    (FakeModel(), 20, 7),
    (_Room4(), 6, 3),
    (_Room4(), 1, 1),
])
def test_k_never_asks_for_more_rows_than_verify_can_take(model, wanted, got):
    _, controller = make_spec("ngram", wanted, model)
    assert controller.k() == got


@pytest.mark.parametrize("model", [_NoVerify(), _Half(), _Old()])
def test_a_model_that_cannot_verify_a_block_warns_and_carries_on(model):
    """The card: `spec_max == 0` avvisa e prosegue senza. `spec_max` below 2 is the same
    case (`[pending] + draft` needs at least one proposed token to be worth a verify)."""
    notes: list[str] = []
    assert make_spec("ngram", 3, model, notes.append) == (None, None)
    assert len(notes) == 1 and "spec_max" in notes[0]


@pytest.mark.parametrize("k", [0, -1])
def test_a_k_that_proposes_nothing_is_off_with_extra_steps(k):
    notes: list[str] = []
    assert make_spec("ngram", k, FakeModel(), notes.append) == (None, None)
    assert len(notes) == 1 and "--spec-k" in notes[0]


def test_a_kind_that_does_not_exist_yet_is_a_usage_error():
    with pytest.raises(ValueError, match="SPEC_KINDS|--spec"):
        make_spec("mtp", 3, FakeModel())


# ---- what the two entry points offer ----

@pytest.mark.parametrize("parse", PARSERS)
def test_the_option_defaults_to_off_with_k_3(parse):
    args = _kinds(parse, [])
    assert args.spec == "off" and args.spec_k == 3


@pytest.mark.parametrize("parse", PARSERS)
def test_the_option_takes_the_two_values_it_advertises(parse):
    args = _kinds(parse, ["--spec", "ngram", "--spec-k", "5"])
    assert args.spec == "ngram" and args.spec_k == 5


@pytest.mark.parametrize("parse", PARSERS)
@pytest.mark.parametrize("kind", list(SPEC_KINDS))
def test_every_kind_the_option_offers_parses(parse, kind):
    assert _kinds(parse, ["--spec", kind]).spec == kind


@pytest.mark.parametrize("parse", PARSERS)
def test_a_kind_the_option_does_not_offer_is_refused(parse):
    with pytest.raises(SystemExit):
        _kinds(parse, ["--spec", "mtp"])
    with pytest.raises(SystemExit):
        _kinds(parse, ["--spec-k", "three"])


def test_the_option_list_is_the_drafters_that_exist():
    assert SPEC_KINDS == ("off", "ngram")


# ---- the text the option decides must not depend on it ----

def _run(spec_pair, ids, max_tokens):
    model = FakeModel()
    engine = Engine(model, FakeTok(), drafter=spec_pair[0], controller=spec_pair[1])
    out = engine.run({"op": "generate", "ids": ids, "max_tokens": max_tokens,
                      "sampling": dict(GREEDY), "stop_ids": [0]})
    return model, out


def test_off_and_ngram_answer_the_same_way():
    ids, n = [3, 9, 1, 4, 4, 7, 4, 4, 2], 20
    plain_model, plain = _run(make_spec("off", 3, FakeModel()), ids, n)
    drafter, controller = make_spec("ngram", 3, FakeModel())
    spec_model, spec = _run((drafter, controller), ids, n)
    assert spec == plain, "C14: the speculation cannot change one token of the answer"
    assert plain_model.verify_sizes == [], "`off` runs exactly the loop of today"
    assert spec_model.verify_sizes, "`ngram` really verifies blocks on this context"
    assert controller.stats()["blocks"] > 0
    assert spec_model.forward_sizes[0] == len(ids), "both prefill the same prompt"


def test_the_option_pair_reaches_the_session_that_chooses_the_loop():
    drafter, controller = make_spec("ngram", 2, FakeModel())
    engine = Engine(FakeModel(), FakeTok(), drafter=drafter, controller=controller)
    assert engine.session.drafter is drafter and engine.session.controller is controller
    off_drafter, off_controller = make_spec("off", 3, FakeModel())
    plain = Engine(FakeModel(), FakeTok(), drafter=off_drafter, controller=off_controller)
    assert plain.session.drafter is None and plain.session.controller is None


# ---- the [stats] suffix ----

def test_the_speculation_note_only_appears_when_the_model_checked_something():
    assert _spec_note(None, None) == ""
    untouched = SpecController(3)
    assert _spec_note(untouched, untouched.stats()) == "", "a draft-less answer is quiet"
    controller = SpecController(3)
    controller.update(3, 1)
    controller.update(1, 1)
    assert _spec_note(controller, {"drafted": 0, "accepted": 0}) \
        == ", spec 2/4 confirmed (50%)"
    controller.update(2, 0)
    assert _spec_note(controller, {"drafted": 4, "accepted": 2}) \
        == ", spec 0/2 confirmed (0%)", "only this answer's tokens count"


# ---- the ranks must not split before the pair exists (3.4) ----

def _fn(src: str, name: str) -> ast.FunctionDef:
    return next(n for n in ast.walk(ast.parse(src))
                if isinstance(n, ast.FunctionDef) and n.name == name)


def _calls(node, name: str) -> list[ast.Call]:
    """Calls of `name`, bare or as a method (`engine.follow()`)."""
    def is_call(n):
        return (isinstance(n, ast.Call)
                and (getattr(n.func, "id", None) == name
                     or getattr(n.func, "attr", None) == name))
    return [n for n in ast.walk(node) if is_call(n)]


@pytest.mark.parametrize("path,fn", ENTRY_POINTS)
def test_drafter_and_controller_are_built_before_the_followers_branch(path, fn):
    node = _fn(path.read_text(encoding="utf-8"), fn)
    make = _calls(node, "make_spec")
    engines = _calls(node, "Engine")
    split = [n for n in node.body if isinstance(n, ast.If)
             and ast.unparse(n.test) == "not tp.is_main"]
    assert make and engines and split, f"{fn}: builds the pair, an Engine, then branches"
    assert make[0].lineno < engines[0].lineno < min(n.lineno for n in split), \
        "before follow(): a follower that never returns from it must not need the pair"
    assert any("drafter" in ast.unparse(e) and "controller" in ast.unparse(e)
               for e in engines), "the Engine of every rank gets the pair"
    assert _calls(split[0], "follow"), "and the followers take the plain replay path"
