"""Metal shader libraries for the MPS backend (contract C17).

`library(name)` compiles `pynference/mps/shaders/<name>.metal` with
`torch.mps.compile_shader` **once per process** and caches the result. The
kernels are attributes of the returned object: `lib.name(tENSOR, SCALAR, ...)`,
launched with `threads=` / `group_size=` (S40 "Valori"; the Mac's MSL has no
`min` and no `atomic_fetch_add`, so kernels avoid both).

A compile failure raises `ShaderCompileError` naming the shader file and the
offending source line(s): `torch.mps.compile_shader` reports errors as
`program_source:LINE:COL: error: ...`, which we map back onto the file.
"""
from __future__ import annotations

import re
from pathlib import Path

import torch

SHADER_DIR = Path(__file__).resolve().parent / "shaders"

_ERROR_LINE = re.compile(r"program_source:(\d+):")

#: compiled libraries by shader name, one compilation per process
_cache: dict[str, object] = {}


class ShaderCompileError(RuntimeError):
    """A Metal shader failed to compile; the message cites file and lines."""


def shader_path(name: str) -> Path:
    """Path of `shaders/<name>.metal`."""
    return SHADER_DIR / f"{name}.metal"


def compile_shader(name: str, source: str):
    """Compile Metal `source` (belonging to shader `name`).

    Returns the library object; raises `ShaderCompileError` quoting the file
    and the offending line(s) on failure.
    """
    try:
        return torch.mps.compile_shader(source)
    except Exception as exc:  # the compiler error type varies; re-raise ours
        lines = source.splitlines()
        bad = sorted({int(m.group(1)) for m in _ERROR_LINE.finditer(str(exc))})
        cited = [f"{shader_path(name).name}:{ln}: {lines[ln - 1].strip()}"
                 for ln in bad if 1 <= ln <= len(lines)]
        where = "; ".join(cited) if cited else f"no line info ({shader_path(name)})"
        raise ShaderCompileError(
            f"{shader_path(name)} failed to compile at {where}:\n{exc}"
        ) from exc


def library(name: str):
    """The compiled library for `shaders/<name>.metal`, compiled once per process."""
    lib = _cache.get(name)
    if lib is None:
        path = shader_path(name)
        if not path.is_file():
            raise FileNotFoundError(f"no Metal shader {path}")
        lib = compile_shader(name, path.read_text())
        _cache[name] = lib
    return lib