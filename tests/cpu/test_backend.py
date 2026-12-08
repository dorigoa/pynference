"""Contract C16: `pynference.backend` device selection and the `_triton` shim.

The backend tests simulate «xpu available», «only mps» and «neither» with
monkeypatching, so they run on the PC (Triton and XPU present) and on the Mac
(neither) with the same assertions. The Triton stub tests exercise the
stand-ins directly (they are importable everywhere); the real-module check
only asserts what the PC sees when Triton is installed.
"""
import pytest
import torch

from pynference import backend
from pynference._triton import (triton as shim_triton, tl as shim_tl,
                                _StubTriton, _StubTL)


# ------------------------------------------------------------- device_type
def test_device_type_prefers_xpu(monkeypatch):
    monkeypatch.delenv("PYI_DEVICE", raising=False)
    monkeypatch.setattr(backend, "_xpu_available", lambda: True)
    monkeypatch.setattr(backend, "_mps_available", lambda: True)
    assert backend.device_type() == "xpu"


def test_device_type_falls_back_to_mps(monkeypatch):
    monkeypatch.delenv("PYI_DEVICE", raising=False)
    monkeypatch.setattr(backend, "_xpu_available", lambda: False)
    monkeypatch.setattr(backend, "_mps_available", lambda: True)
    assert backend.device_type() == "mps"


def test_device_type_raises_when_nothing(monkeypatch):
    monkeypatch.delenv("PYI_DEVICE", raising=False)
    monkeypatch.setattr(backend, "_xpu_available", lambda: False)
    monkeypatch.setattr(backend, "_mps_available", lambda: False)
    with pytest.raises(RuntimeError, match="no accelerator"):
        backend.device_type()


def test_device_type_forced_by_env(monkeypatch):
    monkeypatch.setenv("PYI_DEVICE", "mps")
    monkeypatch.setattr(backend, "_xpu_available", lambda: True)
    assert backend.device_type() == "mps"
    monkeypatch.setenv("PYI_DEVICE", "xpu")
    monkeypatch.setattr(backend, "_mps_available", lambda: False)
    assert backend.device_type() == "xpu"
    monkeypatch.setenv("PYI_DEVICE", "cuda")
    with pytest.raises(RuntimeError, match="PYI_DEVICE"):
        backend.device_type()


def test_xpu_available_tolerates_missing_is_available(monkeypatch):
    """`torch.xpu` exists as a module even on the Mac (empty), and older
    torch versions have no `is_available`: getattr must not raise."""
    real_xpu = torch.xpu
    class FakeXPU:
        pass
    monkeypatch.setattr(torch, "xpu", FakeXPU)
    assert backend._xpu_available() is False
    class FakeXPU2:
        @staticmethod
        def is_available():
            raise RuntimeError("no driver")
    monkeypatch.setattr(torch, "xpu", FakeXPU2)
    assert backend._xpu_available() is False
    assert real_xpu is not None


# ----------------------------------------------------------------- device
def test_device_xpu_and_mps(monkeypatch):
    monkeypatch.setattr(backend, "_xpu_available", lambda: True)
    monkeypatch.setattr(backend, "_mps_available", lambda: True)
    assert backend.device(2) == torch.device("xpu", 2)
    monkeypatch.setattr(backend, "_xpu_available", lambda: False)
    assert backend.device() == torch.device("mps")


# ------------------------------------------------- synchronize/empty_cache
def test_synchronize_and_empty_cache_noop_on_mps(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.xpu, "synchronize",
                        lambda dev=None: calls.append(("sync", dev)),
                        raising=False)
    monkeypatch.setattr(torch.xpu, "empty_cache",
                        lambda: calls.append(("empty", None)), raising=False)
    backend.synchronize(torch.device("mps"))
    backend.empty_cache(torch.device("mps"))
    assert calls == []


def test_synchronize_and_empty_cache_call_xpu(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.xpu, "synchronize",
                        lambda dev=None: calls.append(("sync", dev)),
                        raising=False)
    monkeypatch.setattr(torch.xpu, "empty_cache",
                        lambda: calls.append(("empty", None)), raising=False)
    dev = torch.device("xpu", 0)
    backend.synchronize(dev)
    backend.empty_cache(dev)
    assert calls == [("sync", dev), ("empty", None)]


# ------------------------------------------------------------------ memory
def test_memory_shape(monkeypatch):
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 111,
                        raising=False)
    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: 222,
                        raising=False)
    m = backend.memory(torch.device("mps"))
    assert m == {"allocated": 111, "reserved": 111, "limit": 222}


# --------------------------------------------------------------- has_graphs
def test_has_graphs_only_on_xpu():
    assert backend.has_graphs(torch.device("xpu", 0)) is True
    assert backend.has_graphs(torch.device("mps")) is False


# --------------------------------------------------------------------- pin
def test_pin_identity_on_cpu_and_mps(monkeypatch):
    # no accelerator visible: CPU tests hide the GPUs (job S17-6) and MPS has
    # unified memory, so the host tensor stays as it is
    monkeypatch.setattr(backend, "_xpu_available", lambda: False)
    t = torch.zeros(4)
    assert backend.pin(t) is t


def test_pin_pins_when_xpu_available(monkeypatch):
    # the host buffers the models pin are CPU tensors: on an XPU machine
    # `backend.pin` must still page-lock them (old `t.pin_memory()` call sites).
    # The real pin_memory() needs a visible XPU device -- with the GPUs hidden
    # (scripts/cpu.sh) it raises "No XPU devices are available" -- so this
    # records the call and the tensor it is made on; the real page-lock is
    # proven on the PC by tests/gpu/test_moe_store.py (job S41-2, green).
    monkeypatch.setattr(backend, "_xpu_available", lambda: True)
    seen = []

    def fake_pin_memory(self, *args, **kwargs):
        seen.append(self)
        return self.clone()

    monkeypatch.setattr(torch.Tensor, "pin_memory", fake_pin_memory)
    t = torch.zeros(4)
    p = backend.pin(t)
    assert seen == [t]      # pin_memory was called, on the host tensor itself
    assert p is not t       # and pin returns what pin_memory returned


# ------------------------------------------------------- _triton stand-ins
# The stand-ins are tested directly (the shim itself is the real Triton on
# the PC, where launching a kernel needs a GPU).
def test_stub_jit_returns_launchable_that_raises():
    stub = _StubTriton()
    stl = _StubTL()

    @stub.jit
    def k(X, BLOCK: stl.constexpr):
        pass

    with pytest.raises(RuntimeError, match="Triton kernels need an XPU device"):
        k[(1,)](torch.zeros(4), BLOCK=4)


def test_stub_autotune_returns_function():
    stub = _StubTriton()

    @stub.autotune(configs=[stub.Config({"BLOCK_N": 64})], key=["N", "K"])
    def k(X, N):
        pass

    with pytest.raises(RuntimeError, match="Triton kernels need an XPU device"):
        k[(1,)](torch.zeros(4), N=4)


def test_stub_math_helpers():
    stub = _StubTriton()
    assert stub.cdiv(9, 4) == 3
    assert stub.cdiv(8, 4) == 2
    assert stub.next_power_of_2(5) == 8
    assert stub.next_power_of_2(8) == 8


def test_stub_tl_attributes_exist():
    stl = _StubTL()
    assert stl.constexpr is not None
    assert stl.float32 is not None      # any attribute exists
    assert stl.program_id is not None


def test_real_triton_when_installed():
    """On the PC (Triton installed) the shim must be the real modules."""
    pytest.importorskip("triton")
    import triton
    import triton.language as tl
    assert shim_triton is triton
    assert shim_tl is tl


# ------------------------------------------------------- TP from the backend
# C16: `TP` takes its device from `backend.device`; `torch.xpu.set_device`
# and xccl are XPU-only; on MPS with WORLD_SIZE > 1 the error is clear.
from pynference.parallel import TP


@pytest.fixture
def clean_env(monkeypatch):
    for var in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "PYI_DEVICE"):
        monkeypatch.delenv(var, raising=False)


def test_tp_single_process_on_mps(monkeypatch, clean_env):
    monkeypatch.setattr(backend, "_xpu_available", lambda: False)
    monkeypatch.setattr(backend, "_mps_available", lambda: True)
    calls = []
    monkeypatch.setattr(torch.xpu, "set_device",
                        lambda dev: calls.append(dev), raising=False)
    tp = TP()
    assert tp.device == torch.device("mps")
    assert tp.world == 1 and tp.rank == 0 and tp.is_main
    assert calls == [], "set_device is XPU-only"


def test_tp_world_gt_1_on_mps_raises(monkeypatch, clean_env):
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(backend, "_xpu_available", lambda: False)
    monkeypatch.setattr(backend, "_mps_available", lambda: True)
    with pytest.raises(RuntimeError, match="one process per Mac"):
        TP()


def test_tp_on_xpu_sets_device(monkeypatch, clean_env):
    monkeypatch.setattr(backend, "_xpu_available", lambda: True)
    monkeypatch.setattr(backend, "_mps_available", lambda: True)
    monkeypatch.setenv("LOCAL_RANK", "1")
    calls = []
    monkeypatch.setattr(torch.xpu, "set_device",
                        lambda dev: calls.append(dev), raising=False)
    tp = TP()
    assert tp.device == torch.device("xpu", 1)
    assert calls == [torch.device("xpu", 1)]