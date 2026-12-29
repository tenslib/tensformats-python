//! # tensformats._native: the Rust half of the Python package
//!
//! The compiled module that the Python package `tensformats` (in `python/tensformats/`) imports. It opens a model with
//! the Rust library tensformats and gives the values of its tensors as NumPy arrays.
//!
//! ```text
//!   Python caller
//!     |  tensformats.open("model/")["model.norm.weight"].data
//!     v
//!   python/tensformats/__init__.py     Model and Tensor: names, shapes, ranges of rows, changed values
//!     |  _native.Model(path), .values(index, first, end)
//!     v
//!   this module                        the files mapped (tensformats), the rows asked for decoded (tensmath)
//! ```
//!
//! Opening a model reads its headers and maps its files; a tensor's bytes are read from the disk when they are asked
//! for, and only the rows asked for. What is given is a copy, so no array depends on the files or on this module.

use std::path::PathBuf;

use numpy::PyArray1;
use pyo3::exceptions::{PyIndexError, PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use tensformats::canonical::{ArrayValue, CanonicalTensor, Metadata, TypedValue};
use tensformats::hf_dir::HfDirectory;
use tensformats::policy::ReadOptions;
use tensformats::{Detected, Error, detect, gguf, safetensors};
use tensmath::{DTypeId, DTypeKind, dtype, quant};

pyo3::create_exception!(tensformats, FormatError, PyValueError, "A model or file that cannot be read, and why.");

/// A tensformats error as Python's: an `OSError` with its number for a file the system would not give (so that a
/// missing one is a `FileNotFoundError`), else `FormatError`.
fn to_python(error: Error) -> PyErr {
    match &error {
        Error::Io { path, source } => match source.raw_os_error() {
            Some(number) => PyOSError::new_err((number, source.to_string(), path.display().to_string())),
            None => PyOSError::new_err(error.to_string()),
        },
        _ => FormatError::new_err(error.to_string()),
    }
}

/// A GGUF key's value as Python's own: numbers, text, lists and dictionaries.
fn value<'py>(py: Python<'py>, v: &TypedValue) -> PyResult<Bound<'py, PyAny>> {
    Ok(match v {
        TypedValue::Bool(x) => x.into_pyobject(py)?.to_owned().into_any(),
        TypedValue::String(x) => x.into_pyobject(py)?.into_any(),
        TypedValue::Bytes(x) => PyBytes::new(py, x).into_any(),
        TypedValue::Null => py.None().into_bound(py),
        TypedValue::Array(x) => array(py, x)?,
        TypedValue::Map(entries) => {
            let dict = PyDict::new(py);
            for (key, v) in entries {
                dict.set_item(key, value(py, v)?)?;
            }
            dict.into_any()
        }
        TypedValue::F32(x) => x.into_pyobject(py)?.into_any(),
        TypedValue::F64(x) => x.into_pyobject(py)?.into_any(),
        // The integers: every one of them is an i64 or a u64.
        other => match (other.as_i64(), other.as_u64()) {
            (Some(x), _) => x.into_pyobject(py)?.into_any(),
            (None, Some(x)) => x.into_pyobject(py)?.into_any(),
            (None, None) => return Err(FormatError::new_err(format!("a value of type {}", other.type_name()))),
        },
    })
}

/// A GGUF array as a list.
fn array<'py>(py: Python<'py>, a: &ArrayValue) -> PyResult<Bound<'py, PyAny>> {
    Ok(match a {
        ArrayValue::Bool(x) => PyList::new(py, x)?,
        ArrayValue::U8(x) => PyList::new(py, x)?,
        ArrayValue::I8(x) => PyList::new(py, x)?,
        ArrayValue::U16(x) => PyList::new(py, x)?,
        ArrayValue::I16(x) => PyList::new(py, x)?,
        ArrayValue::U32(x) => PyList::new(py, x)?,
        ArrayValue::I32(x) => PyList::new(py, x)?,
        ArrayValue::U64(x) => PyList::new(py, x)?,
        ArrayValue::I64(x) => PyList::new(py, x)?,
        ArrayValue::F32(x) => PyList::new(py, x)?,
        ArrayValue::F64(x) => PyList::new(py, x)?,
        ArrayValue::String(x) => PyList::new(py, x)?,
        ArrayValue::Array(x) => PyList::new(py, x.iter().map(|a| array(py, a)).collect::<PyResult<Vec<_>>>()?)?,
    }
    .into_any())
}

/// The name a tensor's number format goes by: GGUF's where it has one ("BF16", "Q4_K"), else the library's.
fn format_name(dtype: DTypeId) -> &'static str {
    dtype.ggml_type().map_or(dtype.name(), |t| t.name)
}

/// An open model: its files mapped, its tensors listed.
#[pyclass(frozen)]
struct Model {
    kind: &'static str,
    config: Option<String>,
    metadata: Metadata,
    warnings: Vec<String>,
    tensors: Vec<CanonicalTensor>,
}

impl Model {
    /// The tensor at `index`, and the bytes of its rows `first..end` with the values they hold.
    fn rows(&self, index: usize, first: u64, end: u64) -> PyResult<(&CanonicalTensor, &[u8], usize)> {
        let t = self.tensors.get(index).ok_or_else(|| PyIndexError::new_err("no such tensor"))?;
        // A vector's rows are its values taken together: it is read whole.
        let rows = if t.shape.len() < 2 { 1 } else { t.shape[0] };
        if first > end || end > rows {
            return Err(PyIndexError::new_err(format!("rows {first} to {end} of {rows}")));
        }
        let bytes = t.data.bytes().map_err(to_python)?;
        let values = t.element_count() as usize;
        if rows == 0 {
            return Ok((t, &[], 0));
        }
        // Rows of the outermost axis, each a whole number of the format's blocks: a block never spans two rows.
        let (row_bytes, row_values) = (bytes.len() / rows as usize, values / rows as usize);
        let (first, end) = (first as usize, end as usize);
        Ok((t, &bytes[first * row_bytes..end * row_bytes], (end - first) * row_values))
    }
}

#[pymethods]
impl Model {
    /// Opens the model at `path`: a Hugging Face directory, a safetensors file, or a GGUF file (the first of its parts,
    /// where it is split).
    #[new]
    fn open(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        py.detach(|| {
            let options = ReadOptions::default();
            let (kind, config, files, mut warnings) = match detect(&path)? {
                Detected::Directory => {
                    let dir = HfDirectory::open(&path)?;
                    let weights = dir.read_weights(&options)?;
                    ("huggingface", Some(dir.config.to_string()), weights.files, weights.warnings)
                }
                Detected::Safetensors => {
                    ("safetensors", None, vec![safetensors::read_file(&path, &options)?], Vec::new())
                }
                Detected::Gguf => {
                    let first = gguf::read_file(&path, &options)?;
                    ("gguf", None, vec![gguf::join_parts(first, &path, &parts(&path), &options)?], Vec::new())
                }
                Detected::Unsupported(what) => {
                    let detail = format!("this is {what}; Hugging Face folders, safetensors and GGUF files are read");
                    return Err(Error::Unsupported { path: path.clone(), detail });
                }
                _ => {
                    let detail = "Hugging Face folders, safetensors and GGUF files are read".to_string();
                    return Err(Error::Unsupported { path: path.clone(), detail });
                }
            };
            let mut metadata = Metadata::new();
            let mut tensors = Vec::new();
            for file in files {
                warnings.extend(file.provenance.warnings);
                for (key, value) in file.metadata.iter() {
                    metadata.insert(key.to_string(), value.clone());
                }
                tensors.extend(file.tensors);
            }
            let warnings = warnings.into_iter().map(|w| w.message).collect();
            Ok(Model { kind, config, metadata, warnings, tensors })
        })
        .map_err(to_python)
    }

    /// "huggingface", "safetensors" or "gguf".
    #[getter]
    fn kind(&self) -> &'static str {
        self.kind
    }

    /// config.json's text, for a directory.
    #[getter]
    fn config(&self) -> Option<&str> {
        self.config.as_deref()
    }

    /// The header's keys and values.
    #[getter]
    fn metadata<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for (key, v) in self.metadata.iter() {
            dict.set_item(key, value(py, v)?)?;
        }
        Ok(dict)
    }

    /// What the reader noticed and read past.
    #[getter]
    fn warnings(&self) -> Vec<String> {
        self.warnings.clone()
    }

    /// Each tensor's name, dimensions (outermost first), format and size in bytes, in the files' order.
    fn tensors(&self) -> Vec<(&str, Vec<u64>, &'static str, usize)> {
        self.tensors.iter().map(|t| (t.name.as_str(), t.shape.clone(), format_name(t.dtype), t.data.len())).collect()
    }

    /// The values of rows `first..end` of tensor `index` as float32, decoded where its format is a quantised one.
    fn values<'py>(&self, py: Python<'py>, index: usize, first: u64, end: u64) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let (tensor, bytes, count) = self.rows(index, first, end)?;
        let readable = match tensor.dtype.info().kind {
            DTypeKind::Float => true,
            DTypeKind::Block => quant::is_supported(tensor.dtype),
            _ => false,
        };
        if !readable {
            let name = format_name(tensor.dtype);
            return Err(FormatError::new_err(format!("{}: {name} values are not read as numbers", tensor.name)));
        }
        let values = py.detach(|| {
            let mut out = Vec::with_capacity(count);
            dtype::to_f32(tensor.dtype, bytes, &mut out).map(|()| out)
        });
        Ok(PyArray1::from_vec(py, values.map_err(|e| FormatError::new_err(format!("{}: {e}", tensor.name)))?))
    }

    /// The bytes of rows `first..end` of tensor `index`, as the file stores them.
    fn raw<'py>(&self, py: Python<'py>, index: usize, first: u64, end: u64) -> PyResult<Bound<'py, PyArray1<u8>>> {
        let (_, bytes, _) = self.rows(index, first, end)?;
        Ok(PyArray1::from_vec(py, py.detach(|| bytes.to_vec())))
    }
}

/// The parts of the split GGUF model whose first part is `path` (`name-00001-of-00003.gguf`), or `path` alone.
fn parts(path: &std::path::Path) -> Vec<PathBuf> {
    let split = || {
        let name = path.file_name()?.to_str()?;
        let stem = name.strip_suffix(".gguf")?;
        let (rest, count) = stem.rsplit_once("-of-")?;
        let base = rest.strip_suffix("-00001")?;
        let n: u32 = count.parse().ok().filter(|n| (2..=99_999).contains(n))?;
        Some((1..=n).map(|i| path.with_file_name(format!("{base}-{i:05}-of-{count}.gguf"))).collect())
    };
    split().unwrap_or_else(|| vec![path.to_path_buf()])
}

/// The module `tensformats._native`.
#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("FormatError", module.py().get_type::<FormatError>())?;
    module.add_class::<Model>()
}
