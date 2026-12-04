"""The S36 spec worker's phase bookkeeping, tested on CPU.

`tests/gpu/_qwen35_spec_worker.py` runs inside a GPU window, where every mistake costs the
load (~2 minutes) before it can show itself: a phase a level names but `plan_for` does not
know is a `KeyError` at that moment, a phase missing from `WATCHDOG` runs with the previous
phase's watchdog (or not at all), and an `instrument` that stopped counting would let
`long-graph-then-loop` call a loop with no `verify` in it an answer. None of that needs a
device to hold on to, and importing the worker needs none either (no device call at import,
`main()` is guarded) -- the same reading as `test_mtp_step_worker_gates.py` for S34's worker.

The worker is read with the environment of the job that runs it: `QWEN_SPEC_LEVEL` and
`QWEN_SPEC_FROM` are read at import, so each test reloads the module with the env it wants.
"""
import importlib.util
import itertools
import pathlib

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
WORKER = ROOT / "tests" / "gpu" / "_qwen35_spec_worker.py"
_LOADED = itertools.count()


def _load(monkeypatch, level=None, **env):
    """The worker module, imported with `QWEN_SPEC_LEVEL=level` (plus `env`) in the
    environment, so the module-level constants are the ones a job with that env would see.
    A fresh module object every time: those constants are read at import."""
    monkeypatch.delenv("QWEN_SPEC_LEVEL", raising=False)
    monkeypatch.delenv("QWEN_SPEC_FROM", raising=False)
    for name in ("TOKENS", "LONG", "ROUNDS", "K", "DECODE", "CTX"):
        monkeypatch.delenv("QWEN_SPEC_" + name, raising=False)
    if level is not None:
        monkeypatch.setenv("QWEN_SPEC_LEVEL", level)
    for name, value in env.items():
        monkeypatch.setenv("QWEN_SPEC_" + name, value)
    spec = importlib.util.spec_from_file_location(f"s36specworker{next(_LOADED)}", WORKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Model:
    """Enough of a model for `plan_for` and `instrument` to be handed: `tp` is the pair of
    attributes they read, and no call of theirs ever runs."""
    tp = type("TP", (), {"device": "cpu", "rank": 0, "world": 2})()
    spec_max = 8


def test_every_phase_of_every_level_has_a_plan_and_a_watchdog(monkeypatch):
    """The two dicts a missing entry turns into a window lost. `plan_for` only closes over its
    arguments, so a stand-in model and no tokenizer are enough to ask the question."""
    w = _load(monkeypatch)
    say = lambda *a, **k: None                                    # noqa: E731
    for level, phases in w.LEVELS.items():
        plan = w.plan_for(_Model(), None, say)
        for name in phases:
            assert name in plan, f"{level} names {name}, plan_for does not know it"
            assert name in w.WATCHDOG, f"{level} names {name}, WATCHDOG has no seconds for it"
            assert callable(plan[name]), name          # a phase is a callable, not a name
        assert set(phases) == set(dict.fromkeys(phases)), f"{level} runs a phase twice"
    assert set(w.LEVELS) == {"short", "long", "full"}
    # the diagnosis level is the canary plus the bench's sequence, and nothing else: what it
    # is here for costs the 512 replays, and a level that quietly grew would pay them again
    assert w.LEVELS["long"] == ("canary", "long-graph-then-loop")
    assert "long-graph-then-loop" in w.FULL and "long-graph-then-loop" not in w.SHORT


def test_the_long_level_is_the_24_block_one(monkeypatch):
    """`long` is the diagnosis: ~24 blocks of loop after the replays, like `full`, and the
    two `off` runs at the 256 of the dead arms."""
    for level, tokens in (("short", 8), ("long", 24), ("full", 24)):
        w = _load(monkeypatch, level)
        assert w.TOKENS == tokens, level
    assert w.LONG_TOKENS == 256                       # `--max-tokens` of the arms that died
    assert _load(monkeypatch, "long", LONG="64").LONG_TOKENS == 64


def test_from_cuts_the_level_list(monkeypatch):
    w = _load(monkeypatch, "long")
    assert w.phases_from_env() == list(w.LEVELS["long"])
    monkeypatch.setenv("QWEN_SPEC_FROM", "long-graph-then-loop")
    assert w.phases_from_env() == ["long-graph-then-loop"]
    monkeypatch.setenv("QWEN_SPEC_FROM", "loop-mtp")   # a phase of another level is a typo
    with pytest.raises(SystemExit):
        w.phases_from_env()


def test_an_unknown_level_is_not_the_cheap_one(monkeypatch):
    """Falling back to `short` on a typo would spend the window on four cheap phases and look
    like a pass."""
    w = _load(monkeypatch, "Long")
    with pytest.raises(SystemExit):
        w.phases_from_env()


def test_bench_ids_is_the_bench_encode_not_the_worker_slice(monkeypatch):
    """`long-graph-then-loop` runs on the prompt of the dying arm: the whole text, no `PROMPT`
    truncation, chat-wrapped only when the prompt has messages (`code-write` has `text`)."""
    w = _load(monkeypatch, "long")
    seen = {}

    class _Tok:
        def encode(self, text):
            seen["text"] = text
            return list(range(len(text)))

    ids = w.bench_ids(_Tok(), w.DIAG_PROMPT)
    assert seen["text"] == next(p["text"] for p in w.PROMPTS if p["name"] == w.DIAG_PROMPT)
    assert len(ids) == len(seen["text"]) and len(ids) > w.PROMPT   # not the truncated slice
    with pytest.raises(RuntimeError):
        w.bench_ids(_Tok(), "no-such-prompt")


def test_instrument_counts_the_operations_a_phase_requires(monkeypatch):
    """`long-graph-then-loop` fails rather than pass on a loop that never verified, and it
    reads that from the dict `instrument` returns: a count that counted only the calls that
    came back would hide exactly the hang the phase is here to catch."""
    w = _load(monkeypatch, "long")
    monkeypatch.setattr(torch.xpu, "synchronize", lambda dev=None: None)
    boom = {"on": False}

    class Op:
        def __init__(self, name):
            self.name = name

        def __call__(self, *a):
            if self.name == "verify" and boom["on"]:
                raise RuntimeError("UR_RESULT_ERROR_DEVICE_LOST")     # the device dies inside
            return "out"

    class Obj:
        pass

    model, drafter = Obj(), Obj()
    for name in ("forward", "verify", "rollback"):        # `instrument` replaces the methods it
        setattr(model, name, Op(name))                    # wraps, so both must really have them
    for name in ("draft", "accept"):
        setattr(drafter, name, Op(name))
    tp = _Model.tp                      # the instance: `instrument` reads `device` off it
    counts = w.instrument(model, drafter, tp, lambda *a, **k: None, "t", forward=True)
    model.forward([1])
    model.verify([1, 2])
    drafter.draft([1], 3)
    assert counts == {"forward": 1, "verify": 1, "draft": 1}          # wrapped, and counted
    boom["on"] = True
    with pytest.raises(RuntimeError):
        model.verify([1, 2, 3, 4])                             # the call that never comes back
    assert counts["verify"] == 2                     # counted before the call, as the log is
