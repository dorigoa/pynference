"""CPU tests for the S37 step 2 replay in bench/spec_cost.py.

Hand-checked on tiny store configurations (a couple of residents, one or two
swap slots): how the tokens of one verify group share their experts, which
asks the LRU serves from memory and which cost a copy, and the batching the
decode driver uses to keep `SlotMap.resolve` inside its swap slots.
"""
import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("spec_cost_mod",
                                               ROOT / "bench" / "spec_cost.py")
sc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sc)


def test_resolve_batches_residents_first_then_swap_blocks():
    class M:                                       # only .R/.S/.resident matter
        R, S = 2, 4
        resident = {0, 1}

    ids = [0, 2, 3, 4, 5]
    assert sc.resolve_batches(ids, M) == [[0, 2, 3], [4, 5]]      # X = 2 swap slots
    assert sc.resolve_batches([], M) == [[]]
    assert sc.resolve_batches([0, 1], M) == [[0, 1]]


def test_replay_shared_experts_cost_nothing_extra():
    # two residents every token asks: a verify of 4 needs the same 2 experts
    stream = [[0, 1]] * 8
    r = sc.expert_replay(stream, [0, 1], 2, 1000, [1, 4])
    assert r[4]["distinct"] == pytest.approx(2.0)
    assert r[4]["singles"] == pytest.approx(8.0)                   # 4 tokens x 2 asks
    assert r[4]["misses"] == 0 and r[4]["hits"] == 4      # 2 distinct experts x 2 groups
    assert r[4]["resident"] == pytest.approx(1.0) and r[4]["bytes"] == 0.0
    assert r[1]["distinct"] == pytest.approx(2.0) and r[1]["singles"] == pytest.approx(2.0)


def test_replay_alternating_experts_are_shared_between_two_tokens():
    stream = [[2], [3], [2], [3]]                                  # neither is resident
    r = sc.expert_replay(stream, [0, 1], 2, 1000, [1, 2])
    assert r[1]["distinct"] == pytest.approx(1.0) and r[1]["misses"] == 2
    assert r[1]["bytes"] == pytest.approx(2000 / 4)                # 2 copies over 4 groups
    assert r[2]["distinct"] == pytest.approx(2.0) and r[2]["singles"] == pytest.approx(2.0)
    assert r[2]["misses"] == 2 and r[2]["hits"] == 2               # both slots stay warm
    assert r[2]["groups"] == 2


def test_replay_eviction_when_the_group_overflows_the_swap_area():
    # 4 new experts, 2 swap slots: residents never leave, the rest churn
    stream = [[2], [3], [4], [5]]
    r = sc.expert_replay(stream, [0, 1], 2, 1000, [1, 2])
    assert r[1]["misses"] == 4 and r[1]["hits"] == 0
    assert r[2]["misses"] == 4 and r[2]["hits"] == 0               # {2,3} then {4,5}
    assert r[2]["distinct"] == pytest.approx(2.0)
    assert r[2]["bytes"] == pytest.approx(4 * 1000 / 2)


def test_replay_empty_stream_is_safe():
    r = sc.expert_replay([], [0], 2, 1000, [1, 4])
    assert r[4]["groups"] == 0 and r[4]["distinct"] == 0.0
