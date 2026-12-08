"""S42 step 1: the Metal shader library (C17) on real MPS.

Skipped everywhere but the Mac (`pytest.mark.skipif` below).
"""
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS not available (not the Mac)")

from pynference.mps import metal


def test_smoke_kernel():
    """The smoke shader compiles from file and runs on MPS."""
    lib = metal.library("smoke")
    a = torch.arange(8, dtype=torch.float32, device="mps")
    out = torch.empty(8, dtype=torch.float32, device="mps")
    lib.smoke_scale(a, out, 2.5)
    torch.mps.synchronize()
    assert torch.allclose(out.cpu(), torch.arange(8, dtype=torch.float32) * 2.5)


def test_compiled_once_and_cached(monkeypatch):
    """Two `library` calls compile the source exactly once (per-process cache)."""
    calls = []
    real = torch.mps.compile_shader

    def counting(src):
        calls.append(src)
        return real(src)

    monkeypatch.setattr(torch.mps, "compile_shader", counting)
    metal._cache.pop("smoke", None)
    try:
        lib1 = metal.library("smoke")
        lib2 = metal.library("smoke")
    finally:
        pass
    assert len(calls) == 1
    assert lib1 is lib2


def test_missing_shader():
    with pytest.raises(FileNotFoundError):
        metal.library("no_such_shader")


def test_bad_source_error_is_readable():
    """A broken source raises naming the file and the offending line."""
    src = ("kernel void bad(device float* o, uint i [[thread_position_in_grid]]) {\n"
           "    o[i] = nosuch;\n"
           "}\n")
    with pytest.raises(metal.ShaderCompileError) as ei:
        metal.compile_shader("bad", src)
    msg = str(ei.value)
    assert "bad.metal" in msg
    assert "bad.metal:2" in msg          # the `nosuch` line is cited
    assert "nosuch" in msg               # the compiler message is kept