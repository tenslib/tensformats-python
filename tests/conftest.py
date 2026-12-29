"""What the tests share: small models written here, so that no published file is needed.

``TENSFORMATS_TEST_MODEL``, a Hugging Face folder of a published model, adds a test on real weights; without it that
test is skipped.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest


def bf16(values: np.ndarray) -> np.ndarray:
    """``values`` cut to BF16's 16 bits (exact for the values the tests use)."""
    return (values.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def write_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]], notes: dict | None = None) -> None:
    """A safetensors file: a JSON header of names, formats, shapes and places, then the bytes."""
    header: dict = {"__metadata__": notes} if notes else {}
    at = 0
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [at, at + len(data)]}
        at += len(data)
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(struct.pack("<Q", len(text)) + text + b"".join(d for _, _, d in tensors.values()))


def write_gguf(path: Path, keys: dict, tensors: dict[str, tuple[int, tuple[int, ...], bytes]]) -> None:
    """A GGUF file, version 3: keys (text, whole numbers and lists of text), then tensors by GGUF type code."""

    def text(s: str) -> bytes:
        return struct.pack("<Q", len(s.encode())) + s.encode()

    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(keys))
    for key, value in keys.items():
        out += text(key)
        if isinstance(value, str):
            out += struct.pack("<I", 8) + text(value)
        elif isinstance(value, list):
            out += struct.pack("<IIQ", 9, 8, len(value)) + b"".join(text(v) for v in value)
        else:
            out += struct.pack("<II", 4, value)
    body = b""
    for name, (code, shape, data) in tensors.items():
        out += text(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in reversed(shape))
        out += struct.pack("<IQ", code, len(body))
        body += data + bytes(-len(data) % 32)
    path.write_bytes(out + bytes(-len(out) % 32) + body)


@pytest.fixture
def values() -> dict[str, np.ndarray]:
    """The values of the small folder's tensors, which BF16 holds exactly."""
    rng = np.random.default_rng(0)
    return {
        "model.embed_tokens.weight": rng.integers(-64, 64, (10, 4)).astype(np.float32) / 8,
        "model.layers.3.mlp.up_proj.weight": rng.integers(-64, 64, (6, 8)).astype(np.float32) / 8,
        "model.norm.weight": rng.integers(-64, 64, 4).astype(np.float32) / 8,
    }


@pytest.fixture
def folder(tmp_path: Path, values: dict[str, np.ndarray]) -> Path:
    """A Hugging Face folder of two files: BF16, F16 and F32 tensors, and one of whole numbers."""
    root = tmp_path / "model"
    root.mkdir()
    embed, up, norm = values
    (root / "config.json").write_text('{"model_type": "llama", "hidden_size": 4}')
    write_safetensors(root / "model-00001-of-00002.safetensors", {
        embed: ("BF16", values[embed].shape, bf16(values[embed]).tobytes()),
        up: ("F16", values[up].shape, values[up].astype(np.float16).tobytes()),
    })
    write_safetensors(root / "model-00002-of-00002.safetensors", {
        norm: ("F32", values[norm].shape, values[norm].tobytes()),
        "steps": ("I64", (2,), np.array([7, -8], dtype=np.int64).tobytes()),
    })
    names = {embed: 1, up: 1, norm: 2, "steps": 2}
    index = {"metadata": {}, "weight_map": {n: f"model-0000{f}-of-00002.safetensors" for n, f in names.items()}}
    (root / "model.safetensors.index.json").write_text(json.dumps(index))
    return root
