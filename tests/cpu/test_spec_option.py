"""The `--spec off|ngram|mtp|auto` / `--spec-k N` / `--spec-draft-model FILE` options
(S32 step 2, S33 step 4, S39 step 1), checked on the CPU.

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
import os
import pathlib

import pytest
from fake_model import GREEDY, FakeModel, FakeTok

from pynference import cli, server
from pynference.cli import SPEC_CHOICES, _spec_note, auto_spec_kind
from pynference.engine import Engine
from pynference.spec import (SPEC_KINDS, MTPDrafter, NGramDrafter, SpecController,
                             make_spec)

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
    # S34: `--spec-k` is a **cap** now, the adaptive controller asks for less on its own; the k
    # the user asked for is what it may never go past, and is still what a pinned one asks for
    assert controller.k_max == 3, "the k the user asked for, not one invented for them"
    assert controller.adaptive, "an option given a k is a cap, since S34 the controller is adaptive"
    assert controller.drafter == "ngram", "the price of a proposal is the drafter's"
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
    """On the cap, not on the k of the next cycle: since S34 the controller asks for less than
    the cap on its own, so what `--spec-k` is guaranteed to is that no block is wider than
    `verify` can take -- which is what the adaptive one inherits (`k()` never exceeds `k_max`)."""
    _, controller = make_spec("ngram", wanted, model)
    assert controller.k_max == got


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
        make_spec("ngrammtp", 3, FakeModel())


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
def test_the_head_file_option_defaults_to_the_architecture_s_own(parse):
    """No path means the default of the target's own module, which is a decision the
    entry point cannot take (it does not know the architectures): it hands None."""
    assert _kinds(parse, []).spec_draft_model is None
    args = _kinds(parse, ["--spec", "mtp", "--spec-draft-model", "/x/mtp.gguf"])
    assert args.spec == "mtp" and args.spec_draft_model == "/x/mtp.gguf"


@pytest.mark.parametrize("parse", PARSERS)
def test_a_kind_the_option_does_not_offer_is_refused(parse):
    with pytest.raises(SystemExit):
        _kinds(parse, ["--spec", "ngrammtp"])
    with pytest.raises(SystemExit):
        _kinds(parse, ["--spec-k", "three"])


def test_the_option_list_is_the_drafters_that_exist():
    assert SPEC_KINDS == ("off", "ngram", "mtp")


# ---- --spec mtp: the head file the option names (S33 step 4) ----

class _Gemma:
    """The shape of a loaded target `make_spec` looks at: `spec_max`, and the GGUF it came
    from, whose `arch` is what decides which nextn head fits it."""
    spec_max = 8

    class g:
        arch = "gemma4"


@pytest.fixture
def heads(monkeypatch):
    """A stand-in for `gemma4_mtp.load_head`: `spec.py` imports it inside the function, so
    the module attribute is what a call reads. Records what the ranks asked for."""
    from pynference.models import gemma4_mtp

    calls: list[tuple] = []

    class _Head:
        target = None
        tp = "tp"

    def fake(path, target, tp=None):
        calls.append((path, target, tp))
        head = _Head()
        head.target, head.tp = target, "tp"
        return head

    monkeypatch.setattr(gemma4_mtp, "load_head", fake)
    return calls


def test_mtp_loads_the_head_of_the_target_and_wraps_it(heads):
    model = _Gemma()
    drafter, controller = make_spec("mtp", 3, model)
    assert isinstance(drafter, MTPDrafter) and drafter.model is model
    assert isinstance(controller, SpecController) and controller.k_max == 3
    assert controller.drafter == "mtp", "the head's proposal is priced differently from an n-gram's"
    assert heads == [(None, model, None)], "the option's path, the target, once"


@pytest.mark.parametrize("path", ["mtp.gguf", "/x/mtp.gguf"])
def test_the_draft_model_option_reaches_the_loader(heads, path):
    make_spec("mtp", 3, _Gemma(), draft_model=path)
    assert heads[0][0] == path


def test_mtp_still_respects_what_verify_can_take(heads):
    class _Room4(_Gemma):
        spec_max = 4

    _, controller = make_spec("mtp", 9, _Room4())
    assert controller.k_max == 3                            # 4 rows = the pending + 3 proposals
    for _ in range(20):                                     # every proposal accepted: it climbs
        assert controller.k() <= 3, "the cap holds cycle after cycle, however good the drafter is"
        controller.update(3, 3)
    assert controller.k() == 3


@pytest.mark.parametrize("model", [_NoVerify(), _Half(), _Old()])
def test_mtp_on_a_model_that_cannot_verify_a_block_never_opens_a_file(model, heads):
    notes: list[str] = []
    assert make_spec("mtp", 3, model, notes.append) == (None, None)
    assert heads == [] and len(notes) == 1 and "spec_max" in notes[0]


def test_mtp_on_a_kind_that_has_no_head_says_which_arch_it_knows():
    with pytest.raises(ValueError, match="gemma4"):
        make_spec("mtp", 3, FakeModel())          # FakeModel came from no GGUF
    with pytest.raises(ValueError, match="qwen35"):
        make_spec("mtp", 3, FakeModel())          # the error names both heads that exist


def test_a_draft_model_for_another_kind_is_said_so():
    notes: list[str] = []
    drafter, _ = make_spec("ngram", 3, FakeModel(), notes.append, "mtp.gguf")
    assert isinstance(drafter, NGramDrafter)
    assert len(notes) == 1 and "--spec-draft-model" in notes[0]
    notes = []
    assert make_spec("off", 3, FakeModel(), notes.append, "mtp.gguf") == (None, None)
    assert len(notes) == 1 and "--spec-draft-model" in notes[0]


# ---- --spec mtp on qwen35: the head is the model's own block, no file (S36 step 3) ----

class _Qwen:
    """The shape of a loaded Qwen3.8 target `make_spec` looks at: like `_Gemma`, and the
    `arch` is all that tells the two families apart here."""
    spec_max = 8

    class g:
        arch = "qwen35"


@pytest.fixture
def qwen_heads(monkeypatch):
    """A stand-in for `qwen35_mtp.load_head(target, tp)` (note the order: the head is
    built *from* the target, there is no path in front of it). Records what each rank
    asked for; the head it hands back looks like the production one, own cache included."""
    from pynference.models import qwen35_mtp

    calls: list[tuple] = []

    class _Head:
        own_kv = True

    def fake(target, tp=None):
        calls.append((target, tp))
        head = _Head()
        head.target, head.tp = target, "tp"
        return head

    monkeypatch.setattr(qwen35_mtp, "load_head", fake)
    return calls


def test_mtp_on_qwen_builds_the_head_from_the_model_itself(qwen_heads):
    model = _Qwen()
    drafter, controller = make_spec("mtp", 3, model)
    assert isinstance(drafter, MTPDrafter) and drafter.model is model
    assert drafter.own, "the block attends a cache of its own: positions advance in a cycle"
    assert isinstance(controller, SpecController) and controller.drafter == "mtp"
    assert qwen_heads == [(model, None)], "just the target: there is no head file to open"


def test_mtp_on_qwen_says_the_draft_model_option_there_does_nothing(qwen_heads):
    model, notes = _Qwen(), []
    drafter, _ = make_spec("mtp", 3, model, notes.append, "mtp.gguf")
    assert isinstance(drafter, MTPDrafter)
    assert len(notes) == 1 and "--spec-draft-model" in notes[0]
    assert qwen_heads == [(model, None)], "warned, not obeyed: the block is in the model"
    notes = []
    make_spec("mtp", 3, model, notes.append, "  ")
    assert notes == [] and len(qwen_heads) == 2, "blank is not a file anyone named"


def test_the_default_head_file_is_the_one_of_plan_3_1():
    from pynference.models.gemma4_mtp import DRAFT_MODEL
    assert DRAFT_MODEL == "/nvme/gguf/gemma-4/mtp-gemma-4-31B-it-Q8_0.gguf"


def test_a_head_file_that_is_not_there_names_itself():
    from pynference.models import gemma4_mtp
    with pytest.raises(FileNotFoundError, match="not found"):
        gemma4_mtp.load_head("/nonexistent/mtp-gemma-4.gguf", None)


@pytest.mark.skipif(not os.path.exists(
        "/nvme/gguf/gemma-4/mtp-gemma-4-31B-it-Q8_0.gguf"),
        reason="the nextn head file of plan 3.1 lives only on the PC (/nvme)")
def test_the_default_head_file_is_really_a_nextn_head():
    """The default is a path, so it is a promise about this machine: check the file is the
    architecture the loader accepts, or `--spec mtp` dies at startup with a confusing name."""
    from pynference.gguf import GGUFFile
    from pynference.models.gemma4_mtp import DRAFT_MODEL
    assert GGUFFile(DRAFT_MODEL).arch == "gemma4-assistant"


def test_a_head_file_of_the_wrong_architecture_is_refused(tmp_path, monkeypatch):
    from pynference.models import gemma4_mtp

    gguf = tmp_path / "head.gguf"
    gguf.write_bytes(b"gguf")
    monkeypatch.setattr(gemma4_mtp, "GGUFFile",
                        lambda path: type("G", (), {"arch": "gemma4"})())
    with pytest.raises(ValueError, match="gemma4-assistant"):
        gemma4_mtp.load_head(str(gguf), None)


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


@pytest.mark.parametrize("path,fn", ENTRY_POINTS)
def test_the_head_file_option_is_handed_to_the_pair_like_every_other_spec_option(path, fn):
    """`--spec-draft-model` decides which file each rank opens, so it must reach
    `make_spec` there, and nowhere else: the entry point cannot know the default."""
    node = _fn(path.read_text(encoding="utf-8"), fn)
    assert any("spec_draft_model" in ast.unparse(c) for c in _calls(node, "make_spec")), \
        f"{fn}: the option must reach the pair, or a rank would load another head"


# ---- --spec auto: the chain of S39 step 1 ----
#
# `auto` is resolved in the entry point, before `make_spec`, from the model and its
# files alone (arch, `spec_max`, file existence): host values every rank reads the
# same way, so both ranks ask for the same drafter (3.4). Never from a measurement:
# a choice on the clock could split the ranks mid-run.

@pytest.mark.parametrize("parse", PARSERS)
def test_auto_parses_like_the_kinds_it_offers(parse):
    assert _kinds(parse, ["--spec", "auto"]).spec == "auto"
    assert SPEC_CHOICES == list(SPEC_KINDS) + ["auto"], \
        "the parsers offer the drafters of `make_spec` plus the one resolved here"


@pytest.mark.parametrize("model", [_NoVerify(), _Half(), _Old()])
def test_auto_on_a_model_that_cannot_verify_a_block_says_so(model):
    notes: list[str] = []
    assert auto_spec_kind(model, None, notes.append) == "off"
    assert len(notes) == 1 and "auto" in notes[0] and "spec_max" in notes[0]


def test_auto_on_qwen35_is_off_because_a_cycle_loses_the_device():
    """The S36 decision C, in code: the head is in the file, but a speculative cycle
    of this model costs the device, so `auto` must not start one. `make_spec("mtp")`
    still works when asked by name — `auto` is the one that refuses."""
    notes: list[str] = []
    assert auto_spec_kind(_Qwen(), None, notes.append) == "off"
    assert len(notes) == 1 and "auto" in notes[0]


def test_auto_on_mps_is_off_for_every_model(tmp_path):
    """S47: on MPS no drafter was faster (x0.81-x1.05), so `auto` starts none there,
    even for a Gemma with its head file beside it. Asked by name, they still run."""
    import types
    head = tmp_path / "mtp.gguf"
    head.write_bytes(b"GGUF")
    mps = types.SimpleNamespace(device=types.SimpleNamespace(type="mps"))
    for model in (_Gemma(), _Qwen(), FakeModel()):
        model.tp = mps
        notes: list[str] = []
        assert auto_spec_kind(model, str(head), notes.append) == "off"
        assert len(notes) == 1 and "MPS" in notes[0]


def test_auto_on_any_other_model_that_can_verify_is_ngram():
    """`FakeModel` has no `g` at all: an arch with no head of its own and a working
    `verify` is exactly the n-gram case, and costs no warning."""
    notes: list[str] = []
    assert auto_spec_kind(FakeModel(), None, notes.append) == "ngram"
    assert notes == []


def test_auto_on_gemma_picks_mtp_while_the_head_file_is_there(tmp_path):
    head = tmp_path / "mtp.gguf"
    head.write_bytes(b"GGUF")
    notes: list[str] = []
    assert auto_spec_kind(_Gemma(), str(head), notes.append) == "mtp"
    assert notes == [], "the drafter the model has is not a warning-worthy discovery"


@pytest.mark.parametrize("where", ["option", "default"])
def test_auto_on_gemma_without_the_head_file_falls_back_to_ngram(tmp_path, monkeypatch, where):
    """The card's trap: `Se un drafter manca, il programma avvisa e prosegue senza`.
    `auto` says so and hands the n-gram drafter over; a plain `--spec mtp` still
    errors (S33), because there the user asked for the head by name."""
    from pynference.models import gemma4_mtp

    missing = tmp_path / "absent.gguf"
    notes: list[str] = []
    if where == "option":
        got = auto_spec_kind(_Gemma(), str(missing), notes.append)
    else:
        monkeypatch.setattr(gemma4_mtp, "DRAFT_MODEL", str(missing))
        got = auto_spec_kind(_Gemma(), None, notes.append)
    assert got == "ngram"
    assert len(notes) == 1 and "auto" in notes[0] and str(missing) in notes[0]


def test_auto_on_gemma_uses_the_default_of_the_module_when_told_no_path(tmp_path, monkeypatch):
    from pynference.models import gemma4_mtp

    head = tmp_path / "default-mtp.gguf"
    head.write_bytes(b"GGUF")
    monkeypatch.setattr(gemma4_mtp, "DRAFT_MODEL", str(head))
    assert auto_spec_kind(_Gemma(), "   ", []) == "mtp", "a blank path is no path"


@pytest.mark.parametrize("path,fn", ENTRY_POINTS)
def test_auto_is_resolved_before_the_pair_is_built(path, fn):
    """`make_spec` knows the three drafters, not `auto`: the entry point must resolve
    first, or a rank would hand `make_spec` a kind it raises on — on one rank only if
    the resolution were done past the followers branch (3.4)."""
    node = _fn(path.read_text(encoding="utf-8"), fn)
    make = _calls(node, "make_spec")
    auto = _calls(node, "auto_spec_kind")
    assert auto and make and min(a.lineno for a in auto) < make[0].lineno, \
        f"{fn}: resolve auto, then build the pair"
    assert any('"auto"' in ast.unparse(n) or "'auto'" in ast.unparse(n)
               for n in ast.walk(node) if isinstance(n, ast.Compare)), \
        f"{fn}: the resolution hangs on --spec auto, not on something else"
