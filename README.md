# tensformats-python

Open language models from Python, and get at every tensor in them as a NumPy array.

```bash
pip install tensformats
```

```python
import tensformats

model = tensformats.open("my-model/")
for t in model.tensors:
    print(t.name, t.shape, t.format, abs(t.data).max())
```

It opens a Hugging Face model folder, a `.safetensors` file or a `.gguf` file, and you use them all the same way. You don't need PyTorch.

## Large models

Opening a model only reads the headers, so it's quick and takes very little memory whatever the size. `t.data` then reads that one tensor from disk, and
nothing is kept once you've finished with it. If one tensor is still too much, take some of its rows:

```python
t = model["model.embed_tokens.weight"]
t[0:1000]        # only these rows are read
```

## What you get

| | |
|---|---|
| `model.tensors` | every tensor, in the files' order (`for t in model` works too) |
| `model["name"]` | one tensor by its name |
| `model.config` | the folder's `config.json` |
| `model.metadata` | the file's header: a GGUF's settings and vocabulary |
| `t.name`, `t.shape`, `t.format`, `t.size`, `t.nbytes` | what the file says about a tensor. `format` is `"BF16"`, `"Q4_K"` and so on |
| `t.block` | which block (layer) it's in, or `None` |
| `t.data` | its values, as float32 whatever the file stores (quantised formats too) |
| `t[0:1000]`, `t[5]`, `t[2, 10:20]` | some of its values |
| `t.raw` | its bytes, just as they're stored |

NumPy functions take a tensor directly, as in `np.linalg.norm(t)`.

## Changing a model

Give a tensor new values and the model has those instead. Your files are never touched.

```python
a = tensformats.open("model-a/")
b = tensformats.open("model-b/")
for t in a.tensors:
    t.data = 0.7 * t.data + 0.3 * b[t.name].data
```

`t.changed` says whether a tensor has been changed, and `del t.data` puts it back. Past 1 GiB of changes, they go in a temporary file rather than in memory
(in `~/.cache/tensformats`, deleted afterwards).

The arrays you get are read-only, because changing one in place wouldn't change the model. Write `t.data = t.data * 2`, not `t.data *= 2`.

## Licence

Copyright (c) 2026 Nick Reynolds (goldnode) and contributors.

MIT or Apache-2.0, whichever you prefer: [LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE). The wheels also hold the licences of the Rust
libraries inside them (THIRD-PARTY-LICENSES.txt).
