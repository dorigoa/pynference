"""Triton import shim (contract C16).

`from ._triton import triton, tl` replaces `import triton` /
`import triton.language as tl` everywhere in pynference, so importing
pynference does not require Triton (the Mac has none).

If Triton is installed, `triton` and `tl` are the real modules: no difference
on the PC, `TRITON_INTERPRET` included (the variable must be set before the
first import of Triton; this module does not import it any earlier than the
code it replaces). If Triton is missing, they are stand-ins: `@triton.jit`
and `@triton.autotune(...)` return the function, `triton.Config(...)` and the
`tl` attributes (for example `tl.constexpr`) exist, and launching a kernel
(`k[grid](...)`) raises `RuntimeError("Triton kernels need an XPU device")`.

The stand-in classes are always defined (tests import them directly, on the
PC with real Triton installed and on the Mac without).
"""
from __future__ import annotations


class _StubKernel:
    """A `@triton.jit`-decorated function: importable, not launchable."""

    def __init__(self, fn):
        self._fn = fn
        self.__name__ = getattr(fn, "__name__", "kernel")
        self.__doc__ = fn.__doc__

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            raise RuntimeError("Triton kernels need an XPU device")
        return launch


class _StubTriton:
    """Stand-in for the `triton` module."""

    @staticmethod
    def jit(fn):
        return _StubKernel(fn)

    @staticmethod
    def autotune(configs=None, key=None, **kwargs):
        def deco(fn):
            return _StubKernel(fn)
        return deco

    class Config:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    @staticmethod
    def cdiv(a, b):
        return (a + b - 1) // b

    @staticmethod
    def next_power_of_2(n):
        return 1 << (n - 1).bit_length()


class _StubTL:
    """Stand-in for `triton.language`: any attribute exists."""

    class constexpr:
        def __init__(self, value=None):
            self.value = value

    def __getattr__(self, name):
        # tl.float32, tl.load, tl.program_id, ...: only signatures and
        # kernel bodies reference them, and kernel bodies never run here.
        return type(name, (), {})


try:
    import triton as triton
    import triton.language as tl
except ImportError:
    triton = _StubTriton()
    tl = _StubTL()