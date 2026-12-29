"""Open language models from Python: every tensor a NumPy array, read when you ask for it.

    >>> import tensformats
    >>> model = tensformats.open("my-model/")           # a Hugging Face folder, a .safetensors or a .gguf file
    >>> for t in model.tensors:
    ...     print(t.name, t.shape, t.format, abs(t.data).max())

Opening a model reads only its headers, however large it is. A tensor's values are read from the disk each time
``data`` is asked for, and nothing is kept afterwards, so a loop over a model needs the memory of one tensor. ``t[0:1000]``
reads only those rows.

``t.data`` is float32 whatever the file stores (F16, BF16, Q4_K, ...). ``t.raw`` is the bytes as they are stored.

A tensor can be given new values, which the model then has in place of the file's. The file itself is never changed:

    >>> t = model["model.norm.weight"]
    >>> t.data = t.data * 0.5

``tenspile`` (a package of its own) saves a model, changed or not, as a GGUF file.
"""

from __future__ import annotations

import builtins
import json
import os
import re
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from . import _files, _native
from ._native import FormatError

__all__ = ["open", "Model", "Tensor", "FormatError"]

# How each integer format is given: as NumPy's type of the same name. Every other format is given as float32.
_INTEGERS = {
    "I8": np.int8, "I16": np.int16, "I32": np.int32, "I64": np.int64,
    "U8": np.uint8, "U16": np.uint16, "U32": np.uint32, "U64": np.uint64, "BOOL": np.bool_,
}

# Changed values are held in memory up to this many bytes a model, and in a temporary file past it.
_IN_MEMORY = 1 << 30


def open(path: str | os.PathLike[str]) -> Model:
    """Opens the model at ``path``: a Hugging Face folder, a ``.safetensors`` file, or a ``.gguf`` file (the first of its
    parts, where it is split).

    Only headers are read, so this takes no longer, and no more memory, for a large model.

    Raises FileNotFoundError (or another OSError) for a file that cannot be read, and FormatError, a ValueError, for one
    that is not a model or is damaged.
    """
    return Model(path)


class _Values:
    """Where a model's tensors get their values: its files, and the new values given in place of them.

    The model and its tensors share it, and neither holds the other through it, so all of it goes as soon as they do.
    """

    def __init__(self, path: Path):
        self.native = _native.Model(path)
        self.changes: dict[str, np.ndarray] = {}
        self.folder: tempfile.TemporaryDirectory[str] | None = None

    def change(self, tensor: Tensor, values: Any) -> None:
        """Gives ``tensor`` new values: a copy of them as float32, in memory while a model's come to less than
        ``_IN_MEMORY`` bytes, else in a temporary file, which the system reads back as they are used."""
        if tensor.format in _INTEGERS:
            raise TypeError(f"{tensor.name} holds whole numbers ({tensor.format}), which cannot be changed")
        held = sum(a.nbytes for name, a in self.changes.items() if name != tensor.name)
        if held + tensor.size * 4 <= _IN_MEMORY or tensor.size == 0:
            new = _files.in_memory(tensor.name, tensor.shape, values)
        else:
            new = self.in_file(tensor, values)
        self.changes[tensor.name] = new

    def in_file(self, tensor: Tensor, values: Any) -> np.ndarray:
        """``values`` in a file of this model's temporary folder, mapped."""
        if self.folder is None:
            self.folder = _files.temporary_folder()
        handle, name = tempfile.mkstemp(suffix=".f32", dir=self.folder.name)
        try:
            with builtins.open(handle, "wb") as file:
                _files.write(file, tensor.name, tensor.shape, values)
            return np.memmap(name, dtype="<f4", mode="r", shape=tensor.shape)
        finally:
            if os.name == "posix":
                # A mapping keeps the values without the name, so nothing is left behind however Python ends.
                os.unlink(name)


class Tensor:
    """One tensor of a model: its name, shape and format, and its values when you ask for them."""

    __slots__ = ("_values", "_index", "name", "shape", "format", "nbytes")

    def __init__(self, values: _Values, index: int, name: str, shape: tuple[int, ...], format: str, nbytes: int):
        self._values = values
        self._index = index
        self.name = name
        """Its name in the file: ``model.layers.0.self_attn.q_proj.weight``, or ``blk.0.attn_q.weight`` in a GGUF."""
        self.shape = shape
        """Its dimensions, rows first, as in NumPy and PyTorch."""
        self.format = format
        """The number format it is stored in: ``"BF16"``, ``"F32"``, ``"Q4_K"``, ..."""
        self.nbytes = nbytes
        """The bytes it takes in the file."""

    @property
    def size(self) -> int:
        """How many values it holds."""
        return int(np.prod(self.shape, dtype=np.int64))

    @property
    def block(self) -> int | None:
        """The number of the block (layer) it belongs to, from its name; None outside the blocks."""
        found = re.search(r"(?:^|\.)(?:layers|blk|blocks|h)\.(\d+)\.", self.name)
        return int(found[1]) if found else None

    @property
    def changed(self) -> bool:
        """Whether it was given new values (``t.data = ...``)."""
        return self.name in self._values.changes

    @property
    def data(self) -> np.ndarray:
        """Its values: a float32 array of its shape (integer tensors keep their type).

        They are read from the file at each use, so keep the array in a variable if you need it twice. The array is
        read-only, as changing it would not change the model: assign to ``data`` instead, an array of the same shape or
        a generator of some rows at a time (``parts``). ``del t.data`` goes back to the file's values.
        """
        return self._read(0, None)

    @data.setter
    def data(self, values: Any) -> None:
        self._values.change(self, values)

    @data.deleter
    def data(self) -> None:
        self._values.changes.pop(self.name, None)

    @property
    def raw(self) -> np.ndarray:
        """Its bytes as the file stores them (uint8), whatever the format, and whatever new values it was given."""
        return self._values.native.raw(self._index, 0, self._rows())

    def __getitem__(self, rows: Any) -> np.ndarray:
        """Some of its values: ``t[5]``, ``t[0:1000]``, or any NumPy index. Only the rows the first index names are read
        from the file."""
        first, rest = (rows[0], rows[1:]) if isinstance(rows, tuple) and rows else (rows, ())
        if len(self.shape) < 2 or first is Ellipsis:
            return self.data[rows]
        n = self.shape[0]
        if isinstance(first, slice):
            start, stop, step = first.indices(n)
            if step != 1:
                return self.data[rows]
            part = self._read(start, max(start, stop))
            return part[(slice(None), *rest)] if rest else part
        if isinstance(first, (int, np.integer)) and not isinstance(first, bool):
            row = int(first) + (n if first < 0 else 0)
            if not 0 <= row < n:
                raise IndexError(f"row {first} of {self.name}, which has {n}")
            return self._read(row, row + 1)[(0, *rest)]
        return self.data[rows]

    def parts(self, nbytes: int = 1 << 28) -> Iterator[slice]:
        """The tensor's rows cut into ranges of about ``nbytes`` bytes of float32 (256 MiB), for a tensor too large to
        work on whole:

        >>> largest = max(abs(t[rows]).max() for rows in t.parts())
        >>> t.data = (t[rows] * 0.5 for rows in t.parts())
        """
        if not self.shape:
            raise TypeError("a tensor of one value has no rows")
        n = self.shape[0]
        step = max(1, nbytes // max(1, 4 * (self.size // max(1, n))))
        for start in range(0, n, step):
            yield slice(start, min(n, start + step))

    def _rows(self) -> int:
        """The rows the compiled half counts: the outermost axis, or one for a vector."""
        return self.shape[0] if len(self.shape) > 1 else 1

    def _read(self, start: int, stop: int | None) -> np.ndarray:
        """Rows ``start`` to ``stop`` (all, for None; a vector is always read whole), read-only."""
        given = self._values.changes.get(self.name)
        if given is not None:
            view = given[start:stop] if len(self.shape) > 1 else given[:]
        else:
            end = self._rows() if stop is None else stop
            integer = _INTEGERS.get(self.format)
            if integer is not None:
                view = self._values.native.raw(self._index, start, end).view(integer)
            else:
                view = self._values.native.values(self._index, start, end)
            view = view.reshape((end - start, *self.shape[1:]) if len(self.shape) > 1 else self.shape)
        view.flags.writeable = False
        return view

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        """So that NumPy functions take the tensor itself: ``np.linalg.norm(t)``."""
        if copy is False:
            raise ValueError("a tensor's values are read from its file: they cannot be given without a copy")
        return np.asarray(self.data, dtype=dtype)

    def __len__(self) -> int:
        if not self.shape:
            raise TypeError("a tensor of one value has no length")
        return self.shape[0]

    def __repr__(self) -> str:
        changed = ", changed" if self.changed else ""
        return f"<Tensor {self.name} {self.shape} {self.format}{changed}>"


class Model:
    """An open model (``tensformats.open``): its tensors, by order or by name, and what its files say about it."""

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        """Where it was opened from."""
        self._values = _Values(self.path)
        self.kind: str = self._values.native.kind
        """``"huggingface"`` (a folder), ``"safetensors"`` or ``"gguf"``."""
        self.warnings: list[str] = self._values.native.warnings
        """What the reader noticed about the files and read past; usually empty."""
        self.tensors: tuple[Tensor, ...] = tuple(
            Tensor(self._values, i, name, tuple(shape), format, nbytes)
            for i, (name, shape, format, nbytes) in enumerate(self._values.native.tensors())
        )
        """Every tensor, in the files' order."""
        self._by_name = {t.name: t for t in self.tensors}

    @property
    def config(self) -> dict[str, Any]:
        """A Hugging Face folder's ``config.json``; empty for a file."""
        text = self._values.native.config
        return json.loads(text) if text is not None else {}

    @property
    def metadata(self) -> dict[str, Any]:
        """The file header's keys: a GGUF's settings and vocabulary, a safetensors file's notes."""
        return self._values.native.metadata

    def __getitem__(self, name: str) -> Tensor:
        try:
            return self._by_name[name]
        except KeyError:
            raise KeyError(f"no tensor named {name!r} in {self.path}") from None

    def __contains__(self, name: object) -> bool:
        return name in self._by_name

    def __iter__(self) -> Iterator[Tensor]:
        return iter(self.tensors)

    def __len__(self) -> int:
        return len(self.tensors)

    def __repr__(self) -> str:
        changed = f", {len(self._values.changes)} changed" if self._values.changes else ""
        return f"<Model {self.path} ({self.kind}, {len(self.tensors)} tensors{changed})>"
