"""Device backend selection (contract C16).

One module answers "which device are we on and what does the device API look
like here": XPU on the PC, MPS on the Mac. The choice happens at call time,
from the tensor's device (3.4), never from a flag read at import.

`torch.xpu` exists as a module even on the Mac (empty): availability is asked
with `torch.xpu.is_available()`, guarded with `getattr` because older torch
versions do not have it.
"""
from __future__ import annotations

import os

import torch


def _xpu_available() -> bool:
    is_available = getattr(torch.xpu, "is_available", None)
    if is_available is None:
        return False
    try:
        return bool(is_available())
    except Exception:
        return False


def _mps_available() -> bool:
    return bool(torch.backends.mps.is_available())


def device_type() -> str:
    """"xpu" if torch.xpu is available, else "mps" if MPS is available.

    `PYI_DEVICE=xpu|mps` forces the choice (tests, single-device runs)."""
    forced = os.environ.get("PYI_DEVICE")
    if forced:
        if forced not in ("xpu", "mps"):
            raise RuntimeError(f"PYI_DEVICE must be xpu or mps, got {forced!r}")
        return forced
    if _xpu_available():
        return "xpu"
    if _mps_available():
        return "mps"
    raise RuntimeError(
        "no accelerator: torch.xpu is not available and MPS is not available")


def device(local_rank: int = 0) -> torch.device:
    """`xpu:<local_rank>` on XPU, `mps` on the Mac."""
    if device_type() == "xpu":
        return torch.device("xpu", local_rank)
    return torch.device("mps")


def synchronize(dev) -> None:
    if torch.device(dev).type == "xpu":
        torch.xpu.synchronize(dev)


def empty_cache(dev) -> None:
    if torch.device(dev).type == "xpu":
        torch.xpu.empty_cache()


def memory(dev) -> dict:
    """"allocated"/"reserved" in bytes, "limit" in bytes or None."""
    if torch.device(dev).type == "xpu":
        return {
            "allocated": torch.xpu.memory_allocated(dev),
            "reserved": torch.xpu.memory_reserved(dev),
            "limit": None,
        }
    return {
        "allocated": torch.mps.driver_allocated_memory(),
        "reserved": torch.mps.driver_allocated_memory(),
        "limit": torch.mps.recommended_max_memory(),
    }


def has_graphs(dev) -> bool:
    """CUDA-graph-style capture: only XPU has it today."""
    return torch.device(dev).type == "xpu"


def pin(t: torch.Tensor) -> torch.Tensor:
    """`pin_memory()` on an XPU machine; identity on MPS (unified memory) and
    when no accelerator is visible (CPU tests hide the GPUs).

    The predicate is the machine's, not the tensor's: the host buffers that get
    pinned are CPU tensors (`t.device.type == "cpu"`), and the old call sites
    gated on `torch.xpu.is_available()` / `device_count() > 0` (job S17-6)."""
    if _xpu_available():
        return t.pin_memory()
    return t