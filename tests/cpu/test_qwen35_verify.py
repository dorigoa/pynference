"""CPU tests for the S35 verify/rollback machinery of `pynference/models/qwen35.py`.

What runs here is everything that is not a kernel: the raw conv-input rebuild a
rollback has to do (the card's trap, pure torch), the argument and state guards
of `verify`/`rollback`, the step buffers a `verify` fills, the `key_pos` table
of `attn_verify`, and the geometry and accounting of the static speculative
buffers. `_verify_body` is the one piece left to the GPU: it is Triton from end
to end, and `verify` is driven with a stand-in body that records what the step
was handed. `tests/gpu/test_qwen35_rollback.py` (worker
`tests/gpu/_qwen35_rollback_worker.py`) is the parity half: the real model, the decode
chain, C12. Its `BLOCK` gate is `verify` judged against the `decode` it replaces, its
`STEP` gate is `rollback` judged against the step it replaces.

TRITON_INTERPRET is set before the imports (S20 lesson: pytest collects
alphabetically, so any file that can import Triton transitively enables the
interpreter itself)."""
import os

os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

from pynference.models.qwen35 import Qwen35, conv_history_rows, conv_rebuild  # noqa: E402

T, K1, C, HV, S, HD, MAX_CTX = 8, 3, 12, 2, 4, 8, 64


class _Cfg:
    conv_kernel = K1 + 1
    ssm_state = S
    head_dim = HD
    n_layer = 4


class _Layer:
    def __init__(self, is_attn):
        self.is_attn = is_attn


class _TP:
    device = "cpu"


def _stub():
    """A Qwen35 with no weights: the layer loop of `_verify_body` is the only
    thing missing, and the tests below either never reach it or replace it."""
    m = object.__new__(Qwen35)
    m.cfg, m.tp, m.max_ctx, m.kv_dtype = _Cfg(), _TP(), MAX_CTX, torch.float16
    m.n_kv_l, m.n_value_l, m._qkv_l = 1, HV, C
    m.layers = [_Layer(True), _Layer(False), _Layer(True), _Layer(False)]
    m.n_past, m._vmark, m._spec_bytes = 0, None, 0
    m._weights_bytes, m._scratch_bytes = 10, 0
    m.kv_bytes = lambda: 20
    return m


def _seeded(shape, lo=0.0):
    """Values that differ in every element and every row, so a copy of the
    wrong row or the wrong slice cannot pass by luck."""
    n = 1
    for d in shape:
        n *= d
    return (torch.arange(n, dtype=torch.float32) * 0.125 + lo).view(shape)


def _loaded(m, pos0=100, seed=0):
    """The live caches and the static buffers of a `verify` of T rows started at
    `pos0`, filled so that each buffer row of the block is distinguishable."""
    torch.manual_seed(seed)
    m.cache, m._vstates, m._vraw = [], [], []
    for L in m.layers:
        if L.is_attn:
            m.cache.append((torch.zeros(1, MAX_CTX, HD), torch.zeros(1, MAX_CTX, HD)))
            m._vstates.append(None)
            m._vraw.append(None)
        else:
            m.cache.append([_seeded((K1, C), -1000.0), _seeded((HV, S, S), 5000.0)])
            m._vstates.append(_seeded((T, HV, S, S), 10000.0))
            m._vraw.append(_seeded((T, C)))
    m._vhist = torch.zeros(K1, C)
    m.n_past = pos0 + T
    m._vmark = (pos0, T)
    return m


# ---------------------------------------------------------------- conv history (the rollback trap)
def test_conv_history_rows_table():
    # rows of the new history taken from the old one, and where the raw rows start
    assert [conv_history_rows(k, K1) for k in range(1, T + 1)] == [
        (2, 0), (1, 0), (0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5)]
    assert conv_history_rows(1, 1) == (0, 0)               # a single-tap conv has no history
    assert conv_history_rows(100, 3) == (0, 97)


def test_conv_rebuild_matches_reference():
    old, raw = _seeded((K1, C), -1000.0), _seeded((T, C))
    for keep in range(1, T + 1):
        want = torch.cat([old, raw[:keep]], 0)[-K1:]       # what prefill/decode would hold
        got = torch.zeros(K1, C)
        conv_rebuild(keep, old, raw, got)
        assert torch.equal(got, want), keep


def test_conv_rebuild_in_place_is_safe():
    # `out is old` is the model's case (the history is live storage): the shift
    # must not read rows it already overwrote
    old, raw = _seeded((K1, C), -1000.0), _seeded((T, C))
    for keep in range(1, T + 1):
        want = torch.cat([old, raw[:keep]], 0)[-K1:]
        live = old.clone()
        conv_rebuild(keep, live, raw, live, torch.zeros(K1, C))
        assert torch.equal(live, want), keep


# ---------------------------------------------------------------- verify: guards and step buffers
def test_verify_needs_2_to_spec_max_tokens():
    m = _stub()
    for bad in ([1], list(range(2 + Qwen35.spec_max))):
        with pytest.raises(ValueError, match="verify needs"):
            m.verify(bad)


def test_verify_refuses_a_pending_verify_and_a_full_context():
    m = _stub()
    m._vmark = (10, 3)
    with pytest.raises(ValueError, match="rollback"):
        m.verify([1, 2])
    m._vmark = None
    m.n_past = MAX_CTX - 1
    with pytest.raises(ValueError, match="context full"):
        m.verify([1, 2])


def test_verify_fills_the_step_buffers():
    m = _stub()
    m._init_verify()
    seen = {}

    def body():
        m._fill_vtables()                     # what the real body does first
        seen["vbuf"] = m._vbuf.clone()
        seen["v32"] = m._v32.clone()
        seen["vT"] = m._vT
        seen["key"] = m._vkey.clone()
        return torch.zeros(len(seen_tokens), 3)

    seen_tokens = [7, 8, 9]
    m._verify_body = body
    m.n_past = 41
    out = m.verify(seen_tokens)
    assert out.shape == (3, 3)
    assert m.n_past == 44 and m._vmark == (41, 3)
    assert seen["vbuf"].tolist() == [41, 7, 8, 9, 0, 0, 0, 0, 0]     # pos0, tokens, unused
    assert seen["v32"].tolist() == [41] and seen["vT"] == 3
    assert seen["key"][:41].tolist() == list(range(41))               # the table the step saw
    assert (seen["key"][41:] == -1).all()


# ---------------------------------------------------------------- the key_pos table of attn_verify
def test_fill_vtables_is_kv_key_pos_for_a_full_cache():
    from pynference.kernels import kv_key_pos
    m = _stub()
    m._init_verify()
    for pos0 in (0, 1, 41, MAX_CTX - 1):
        m._v32host[0] = pos0
        m._v32.copy_(m._v32host)
        m._fill_vtables()
        assert torch.equal(m._vkey, kv_key_pos(pos0, MAX_CTX, 0, "cpu")), pos0


# ---------------------------------------------------------------- rollback
def test_rollback_needs_a_pending_verify():
    m = _loaded(_stub())
    m._vmark = None
    with pytest.raises(ValueError, match="right after verify"):
        m.rollback(101)


def test_rollback_is_only_valid_before_any_other_step():
    m = _loaded(_stub())
    m.n_past += 1                                    # a decode slipped in
    with pytest.raises(ValueError, match="before any other step"):
        m.rollback(101)
    with pytest.raises(ValueError, match="right after verify"):  # the mark is gone
        m.rollback(101)


def test_rollback_range():
    # pos0 = 100 and T = 8: the block's own rows are 101..108 (the tests above
    # take the two ends), so one short of the block and past it are refused
    for n in (100, 109, 200, 0):
        m = _loaded(_stub())
        with pytest.raises(ValueError, match="rollback needs"):
            m.rollback(n)


def test_rollback_moves_the_state_and_the_history():
    pos0 = 100
    for keep in range(1, T + 1):
        m = _loaded(_stub(), pos0)
        old = [c[0].clone() for c in m.cache if isinstance(c, list)]
        m.rollback(pos0 + keep)
        assert m.n_past == pos0 + keep and m._vmark is None
        for il, L in enumerate(m.layers):
            kc, vc = m.cache[il]
            if L.is_attn:                            # full caches: nothing to touch
                assert not kc.any() and not vc.any()
                continue
            conv_state, state = m.cache[il]
            assert torch.equal(state, m._vstates[il][keep - 1])       # the row the kept prefix ends on
            want = torch.cat([old[il // 2], m._vraw[il][:T][:keep]], 0)[-K1:]
            assert torch.equal(conv_state, want), (keep, il)


def test_rollback_of_a_fully_accepted_block_commits_the_last_row():
    # C11 calls `n == n_past` a no-op; for qwen35 it is the work: `verify` left
    # the live states on the token before the block, so row T-1 has to move in.
    m = _loaded(_stub())
    m.rollback(m.n_past)
    for il, L in enumerate(m.layers):
        if not L.is_attn:
            assert torch.equal(m.cache[il][1], m._vstates[il][T - 1])


def test_rollback_twice_is_a_second_step():
    m = _loaded(_stub())
    m.rollback(103)
    with pytest.raises(ValueError, match="right after verify"):
        m.rollback(102)


# ---------------------------------------------------------------- the static buffers (C11, 3.4)
def test_spec_max_is_a_c11_width():
    assert 2 <= Qwen35.spec_max <= 8


def test_init_verify_geometry_is_idempotent():
    m = _stub()
    m._init_verify()
    first = m._vstates[1]
    assert first.shape == (Qwen35.spec_max, HV, S, S) and first.dtype == torch.float32
    assert m._vraw[1].shape == (Qwen35.spec_max, m._qkv_l)
    assert m._vstates[0] is None and m._vraw[0] is None              # attention layers have none
    assert m._vnew_k[0].shape == (Qwen35.spec_max, 1, HD)             # rows, in cache dtype
    assert m._vnew_k[0].dtype == torch.float16 and m._vnew_v[1] is None
    assert m._vhist.shape == (K1, m._qkv_l)
    assert m._vbuf.shape == (1 + Qwen35.spec_max,) and m._v32.dtype == torch.int32
    assert m._vkey.shape == (MAX_CTX,) and m._vkey.dtype == torch.int32
    m._init_verify()                                                 # the second call is free
    assert m._vstates[1] is first


def test_spec_bytes_and_memory_report():
    m = _stub()
    assert m.memory_report()["spec"] == 0                            # no verify yet: no bytes
    assert m.memory_report()["device_total"] == 30
    m._init_verify()
    rep = m.memory_report()
    want = sum(t.numel() * t.element_size() for t in m._vstates + m._vraw
               + m._vnew_k + m._vnew_v if t is not None)
    want += m._vhist.numel() * m._vhist.element_size()
    assert rep["spec"] == want
    assert rep["device_total"] == 30 + want
