"""New values for a tensor, checked, and written to a temporary file where they are too many to hold in memory.

Used by this package (``t.data = ...``) and by tenspile (``save(change=...)``).
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np


def temporary_folder() -> tempfile.TemporaryDirectory[str]:
    """A new folder in ``~/.cache/tensformats`` (``$XDG_CACHE_HOME`` in place of ``~/.cache``), gone with the object."""
    # Not the system's temporary folder, which on many Linux systems is held in memory.
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "tensformats"
    cache.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix="changes-", dir=cache, ignore_cleanup_errors=True)


def is_in_parts(values: Any) -> bool:
    """Whether ``values`` come some rows at a time: a generator or another iterator, not an array or a list."""
    return isinstance(values, Iterator)


def checked(name: str, shape: tuple[int, ...], values: Any) -> np.ndarray:
    """``values``, all of a tensor's, as an array of numbers, of whatever type, in the tensor's shape."""
    array = np.asarray(values)
    if array.shape != shape:
        raise ValueError(f"{name} has the shape {shape}, and the new values {array.shape}")
    return _numbers(name, array)


def _numbers(name: str, array: np.ndarray) -> np.ndarray:
    if array.dtype.kind not in "fiu":
        raise TypeError(f"{name}: values of type {array.dtype} are not numbers it can hold")
    return array


def _rows(name: str, shape: tuple[int, ...], parts: Iterable[Any]) -> Iterator[np.ndarray]:
    """Each of ``parts``, some rows of a tensor in order, checked; together they are all of its rows."""
    if not shape:
        raise ValueError(f"{name} is a single value: give it whole, not in parts")
    count = 0
    for part in parts:
        array = np.asarray(part)
        if array.shape[1:] != shape[1:] or array.ndim != len(shape):
            raise ValueError(f"{name} has the shape {shape}, and a part of the new values {array.shape}")
        count += array.shape[0]
        if count > shape[0]:
            raise ValueError(f"{name} has {shape[0]} rows, and the parts of the new values more")
        yield _numbers(name, array)
    if count != shape[0]:
        raise ValueError(f"{name} has {shape[0]} rows, and the parts of the new values {count}")


def in_memory(name: str, shape: tuple[int, ...], values: Any) -> np.ndarray:
    """``values``, whole or in parts, in a new float32 array."""
    if not is_in_parts(values):
        return np.array(checked(name, shape, values), dtype=np.float32, order="C")
    out = np.empty(shape, dtype=np.float32)
    at = 0
    for rows in _rows(name, shape, values):
        out[at : at + len(rows)] = rows
        at += len(rows)
    return out


def write(file: BinaryIO, name: str, shape: tuple[int, ...], values: Any) -> None:
    """``values``, whole or in parts, written to ``file`` as float32."""
    whole = not is_in_parts(values)
    for array in [checked(name, shape, values)] if whole else _rows(name, shape, values):
        flat = np.ascontiguousarray(array).reshape(-1)
        # Some at a time, so that a change of type needs no second copy of the whole.
        for start in range(0, flat.size, 1 << 24):
            flat[start : start + (1 << 24)].astype("<f4", copy=False).tofile(file)
