"""CPU tests for the S36 `verify` probe of `pynference/models/qwen35.py`.

S36's fifth job died inside a `verify` with nothing but `517 verify T=4` as its
last word, so `Qwen35._vprobe` names every operation `_verify_body` queues and
waits for the device between two of them: whatever line is last in the log is
the operation that never came back, and the line carries the addresses of the
buffers it reads. This file tests the parts that need no device: the flag that
turns it on (read once, in `__init__`, so both ranks take the same branch --
3.4), the wait-then-name order the whole diagnosis rests on, and the geometry
line's content. The probe itself only calls `torch.xpu.synchronize`, which is
monkeypatched here; on a real device a fault raises inside that wait.

TRITON_INTERPRET is set before the imports (S20 lesson: pytest collects
alphabetically, so any file that can import Triton transitively enables the
interpreter itself)."""
import os

os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest  # noqa: E402
import torch  # noqa: E402

from pynference.models import qwen35 as Q  # noqa: E402

T, D, MAX_CTX, SPLIT, NSP = 4, 8, 64, 256, 1


class _Cfg:
    n_layer = 4


class _TP:
    device = "cpu"
    rank = 1
    world = 2

    def __init__(self, bufs=None):
        self._bufs = {} if bufs is None else bufs


def _stub(bufs=None):
    """A Qwen35 mid-`verify`: enough attributes for `_vprobe` to speak, and a
    `_bufs` map like `parallel.TP` keeps for its collective buffers."""
    m = object.__new__(Q.Qwen35)
    m.cfg, m.tp, m.max_ctx = _Cfg(), _TP(bufs), MAX_CTX
    m._split_full, m._nsp_full = SPLIT, NSP
    m._vT = T
    m._v32 = torch.tensor([121], dtype=torch.int32)
    m._vws = {(T, NSP, D): (torch.zeros(1), torch.zeros(1), torch.zeros(1))}
    m._vkey = torch.zeros(MAX_CTX, dtype=torch.int32)
    m.n_past, m.last_hidden = 121, torch.zeros(D)
    m._vsync, m._vprobe_n = True, 0
    return m


@pytest.fixture
def syncs(monkeypatch):
    """Records every device wait, and says so on stdout so a test can read the
    order of wait and print out of one captured stream."""
    seen = []
    monkeypatch.setattr(torch.xpu, "synchronize",
                        lambda dev=None: (seen.append(dev), print("[sync]")))
    return seen


def test_flag_is_off_unless_asked(monkeypatch):
    monkeypatch.delenv("PYI_VERIFY_SYNC", raising=False)
    assert Q.verify_sync_flag() is False
    assert Q.verify_sync_flag({}) is False
    assert Q.verify_sync_flag({"PYI_VERIFY_SYNC": "0"}) is False
    assert Q.verify_sync_flag({"PYI_VERIFY_SYNC": "yes"}) is False
    monkeypatch.setenv("PYI_VERIFY_SYNC", "1")
    assert Q.verify_sync_flag() is True


def test_class_defaults_keep_the_path_closed():
    """A model that never asked for a probe: `_verify_body` binds its `p` to
    None from `_vsync`, so no probe string is built and no wait is issued."""
    assert Q.Qwen35._vsync is False
    assert Q.Qwen35._vprobe_n == 0


def test_waits_before_naming_the_next_operation(syncs, capsys):
    m = _stub()
    m._vprobe("body")
    m._vprobe(f"L0 attn_verify (ws 0x{m._vws[(T, NSP, D)][0].data_ptr():x})")
    out = capsys.readouterr().out.splitlines()
    assert syncs == ["cpu", "cpu"]                       # one wait per operation
    assert out[0] == "[sync]"
    assert out[1].startswith("[vprobe r1] verify 1 T=")  # `body` speaks geometry, not its name
    assert out[2] == "[sync]" and "L0 attn_verify" in out[3]


def test_the_last_line_names_the_operation_that_hangs(syncs, capsys, monkeypatch):
    """A fault raises in the wait *preceding* the next line, so the line left in
    the log is the operation that was queued and never confirmed."""
    m = _stub()
    m._vprobe("body")
    m._vprobe("L0 deltanet.verify (states 0xdead)")
    m._vprobe("lm_head.gemm")
    said = [ln.split("] ", 1)[1] for ln in capsys.readouterr().out.splitlines()
            if ln.startswith("[vprobe")]
    assert said == [f"verify 1 T={T} pos0=121 n_past=121 ctx={MAX_CTX}"
                    f" split={SPLIT}/{NSP} graph=no ws=[({T}, {NSP}, {D})]"
                    f" last_hidden=0x{m.last_hidden.data_ptr():x} none",
                    "verify 1 L0 deltanet.verify (states 0xdead)",
                    "verify 1 lm_head.gemm"]

    def dead(dev=None):                                  # the device dies on the next wait
        raise RuntimeError("UR_RESULT_ERROR_DEVICE_LOST")
    monkeypatch.setattr(torch.xpu, "synchronize", dead)
    with pytest.raises(RuntimeError):
        m._vprobe("all_gather (logits)")
    assert capsys.readouterr().out == ""                 # `lm_head.gemm` stays the last word


def test_body_line_carries_the_geometry_and_buffers(syncs, capsys):
    bufs = {("all_gather", torch.float32): torch.zeros(1 << 20),
            ("all_reduce", torch.float16): torch.zeros(1310720)}
    m = _stub(bufs)
    m._vprobe("body")
    say = capsys.readouterr().out.splitlines()[1]
    assert f"verify 1 T={T} pos0=121 n_past=121 ctx={MAX_CTX}" in say
    assert f"split={SPLIT}/{NSP}" in say
    assert "graph=no" in say                             # no `_graph` yet: torch decode
    m._graph = object()
    m._vprobe("body")
    assert "graph=yes" in capsys.readouterr().out.splitlines()[1]
    assert f"ws=[({T}, {NSP}, {D})]" in say
    assert f"last_hidden=0x{m.last_hidden.data_ptr():x}" in say
    for key, buf in bufs.items():                        # read here, never touched
        assert f"{key[0]}/{str(key[1]).split('.')[-1]}=0x{buf.data_ptr():012x}" in say


def test_no_buffers_no_crash(syncs, capsys):
    m = _stub()
    m.tp._bufs = {}
    m.last_hidden = None
    m._vws = {}
    m._vprobe("body")
    say = capsys.readouterr().out.splitlines()[1]
    assert "ws=[]" in say and "last_hidden=-" in say     # nothing allocated yet
    assert say.endswith(" none")                         # and no collective buffer either


def test_lines_are_numbered_per_verify(syncs, capsys):
    m = _stub()
    for what in ("body", "embed_tokens", "body", "lm_head.gemm"):
        m._vprobe(what)
    capsys.readouterr()
    assert m._vprobe_n == 2
