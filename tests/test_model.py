"""Opening models, reading their tensors, and giving them new values."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from conftest import write_gguf, write_safetensors

import tensformats

EMBED, UP, NORM = "model.embed_tokens.weight", "model.layers.3.mlp.up_proj.weight", "model.norm.weight"


def test_a_folder(folder: Path, values):
    model = tensformats.open(folder)
    assert (model.kind, len(model), model.warnings) == ("huggingface", 4, [])
    assert [t.name for t in model] == [EMBED, UP, NORM, "steps"]
    assert [t.format for t in model.tensors] == ["BF16", "F16", "F32", "I64"]
    assert model.config == {"model_type": "llama", "hidden_size": 4}
    for name, wanted in values.items():
        t = model[name]
        assert t.data.dtype == np.float32
        np.testing.assert_array_equal(t.data, wanted)
        assert (t.shape, t.size) == (wanted.shape, wanted.size)
    assert (model[UP].block, model[EMBED].block, model[UP].nbytes) == (3, None, 96)
    assert (model["steps"].data.tolist(), model["steps"].data.dtype) == ([7, -8], np.int64)
    assert EMBED in model and "other" not in model
    with pytest.raises(KeyError, match="other"):
        model["other"]
    assert "4 tensors" in repr(model) and UP in repr(model[UP])


def test_some_of_a_tensor(folder: Path, values):
    model = tensformats.open(folder)
    t, whole = model[EMBED], values[EMBED]
    for index in [0, -1, slice(2, 5), slice(None), slice(5, 2), slice(-3, None), slice(0, 100), slice(None, None, 3),
                  (3, 1), (-1, slice(1, 3)), (slice(2, 5), 0), (slice(2, 5), slice(1, 3)), ..., (..., 0),
                  [1, 4, 1], whole[:, 0] > 0, np.int64(2), ()]:
        np.testing.assert_array_equal(t[index], whole[index], err_msg=repr(index))
    for wrong in [10, -11]:
        with pytest.raises(IndexError):
            t[wrong]
    np.testing.assert_array_equal(model[NORM][1:3], values[NORM][1:3])
    assert np.linalg.norm(t) == np.linalg.norm(whole)
    assert len(t) == 10


def test_raw_is_what_the_file_stores(folder: Path, values):
    model = tensformats.open(folder)
    np.testing.assert_array_equal(model[UP].raw.view(np.float16).reshape(6, 8), values[UP])


def test_new_values(folder: Path, values):
    before = {f.name: f.read_bytes() for f in folder.iterdir()}
    model = tensformats.open(folder)
    t = model[EMBED]
    t.data = t.data * 2
    assert t.changed and not model[UP].changed
    np.testing.assert_array_equal(t.data, values[EMBED] * 2)
    np.testing.assert_array_equal(t[2:4], values[EMBED][2:4] * 2)
    assert "1 changed" in repr(model)
    # What was given is copied, and converted.
    given = np.ones((6, 8), dtype=np.float64)
    model[UP].data = given
    given[:] = 5
    assert model[UP].data.dtype == np.float32 and (model[UP].data == 1).all()
    # The stored bytes are still the file's, and so is another opening of it.
    np.testing.assert_array_equal(model[UP].raw.view(np.float16).reshape(6, 8), values[UP])
    np.testing.assert_array_equal(tensformats.open(folder)[EMBED].data, values[EMBED])
    del t.data
    assert not t.changed
    np.testing.assert_array_equal(t.data, values[EMBED])
    assert {f.name: f.read_bytes() for f in folder.iterdir()} == before


def test_what_new_values_may_be(folder: Path):
    model = tensformats.open(folder)
    with pytest.raises(ValueError, match="shape"):
        model[EMBED].data = np.zeros((4, 10))
    with pytest.raises(TypeError, match="whole numbers"):
        model["steps"].data = [1, 2]
    with pytest.raises(TypeError, match="complex"):
        model[NORM].data = np.zeros(4, dtype=complex)
    # An array changed in place would change nothing, so it is refused.
    for array in [model[EMBED].data, model[EMBED][0:2]]:
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 1
    model[EMBED].data = np.zeros((10, 4))
    with pytest.raises(ValueError, match="read-only"):
        model[EMBED].data[0] = 1


def test_many_new_values_go_to_a_file(folder: Path, values, monkeypatch, tmp_path: Path):
    monkeypatch.setattr(tensformats, "_IN_MEMORY", 100)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    model = tensformats.open(folder)
    model[NORM].data = values[NORM] + 1
    assert not (tmp_path / "cache").exists(), "a few values stay in memory"
    model[EMBED].data = values[EMBED].astype(np.float64) * 3
    model[UP].data = (values[UP] * 3).T.copy().T
    assert isinstance(model._values.changes[EMBED], np.memmap)
    np.testing.assert_array_equal(model[EMBED].data, values[EMBED] * 3)
    np.testing.assert_array_equal(model[EMBED][1:3], values[EMBED][1:3] * 3)
    np.testing.assert_array_equal(model[UP].data, values[UP] * 3)
    model[EMBED].data = model[EMBED].data / 3
    np.testing.assert_array_equal(model[EMBED].data, values[EMBED])
    left = [f for d in (tmp_path / "cache" / "tensformats").iterdir() for f in d.iterdir()]
    assert os.name != "posix" or left == []
    del model
    assert list((tmp_path / "cache" / "tensformats").iterdir()) == []


def test_new_values_in_parts(folder: Path, values, monkeypatch, tmp_path: Path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    for in_memory in [1 << 30, 0]:
        monkeypatch.setattr(tensformats, "_IN_MEMORY", in_memory)
        model = tensformats.open(folder)
        for name, whole in values.items():
            t = model[name]
            for nbytes in [1, 50, 1 << 28]:
                assert [r for part in t.parts(nbytes) for r in range(10)[part]] == list(range(len(whole)))
            t.data = (t[rows] * 2 for rows in t.parts(50))
            np.testing.assert_array_equal(t.data, whole * 2)
        assert [s for s in model[EMBED].parts(50)] == [slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 10)]
        t = model[EMBED]
        for wrong in [range(0), range(2), range(4)]:
            with pytest.raises(ValueError, match="rows"):
                t.data = (values[EMBED][:4] for _ in wrong)
        with pytest.raises(ValueError, match="shape"):
            t.data = (row for row in values[EMBED])
        np.testing.assert_array_equal(t.data, values[EMBED] * 2)


def test_a_safetensors_file(tmp_path: Path):
    path = tmp_path / "one.safetensors"
    write_safetensors(path, {"x": ("F32", (2, 0), b""), "y": ("F32", (), np.float32(3).tobytes())}, {"format": "pt"})
    model = tensformats.open(str(path))
    assert (model.kind, model.config, model.metadata) == ("safetensors", {}, {"format": "pt"})
    assert model["x"].data.shape == (2, 0)
    assert model["y"].data.shape == () and model["y"].data == 3


def test_a_gguf_file(tmp_path: Path):
    tensmath = pytest.importorskip("tensmath")
    weights = np.random.default_rng(1).standard_normal((3, 512), dtype=np.float32)
    blocks = tensmath.quantize(weights, "Q4_K")
    path = tmp_path / "small.gguf"
    keys = {"general.architecture": "llama", "llama.block_count": 1, "tokenizer.ggml.tokens": ["a", "b"]}
    write_gguf(path, keys, {"blk.0.attn_q.weight": (12, (3, 512), blocks.tobytes())})
    model = tensformats.open(path)
    assert (model.kind, model.metadata) == ("gguf", keys)
    t = model["blk.0.attn_q.weight"]
    assert (t.format, t.shape, t.block, t.nbytes) == ("Q4_K", (3, 512), 0, blocks.nbytes)
    np.testing.assert_array_equal(t.data, tensmath.dequantize(blocks, "Q4_K"))
    np.testing.assert_array_equal(t[1:3], tensmath.dequantize(blocks[1:3], "Q4_K"))
    np.testing.assert_array_equal(t.raw, blocks.reshape(-1))


def test_what_cannot_be_opened(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        tensformats.open(tmp_path / "nothing")
    with pytest.raises(FileNotFoundError, match="config.json"):
        tensformats.open(tmp_path)
    (tmp_path / "text.gguf").write_text("not a model, whatever its name says")
    with pytest.raises(tensformats.FormatError):
        tensformats.open(tmp_path / "text.gguf")
    assert issubclass(tensformats.FormatError, ValueError)


def test_a_published_model():
    path = os.environ.get("TENSFORMATS_TEST_MODEL")
    if not path:
        pytest.skip("TENSFORMATS_TEST_MODEL is not set")
    for t in tensformats.open(path):
        whole = t.data
        assert whole.shape == t.shape and np.isfinite(whole).all(), t
        if len(t.shape) > 1:
            np.testing.assert_array_equal(t[1:3], whole[1:3])
