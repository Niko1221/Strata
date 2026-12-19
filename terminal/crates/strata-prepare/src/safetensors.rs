use std::fs;
use std::path::Path;

use serde_json::{Map, Value};

use crate::Failure;
use crate::files::{failed, read_range};
use crate::quants::{BF16, F16, F32, dequantize};
use strata_helper::python::tuple;

/// A Hugging Face safetensors file: a little-endian u64 header length, a JSON header of the tensors, then their bytes.
pub struct Checkpoint<'a> {
    path: &'a Path,
    base: u64,
    tensors: Map<String, Value>,
}

/// Where a tensor of a checkpoint lies and how its values are stored.
pub struct Stored {
    /// The ggml type of its values: BF16, F16 or F32.
    pub kind: u32,
    size: u64,
    /// Its dimensions.
    pub shape: Vec<u64>,
    start: u64,
}

impl<'a> Checkpoint<'a> {
    /// Reads the header of the file at `path`.
    pub fn open(path: &'a Path) -> Result<Self, Failure> {
        let length = read_range(path, 0, 8)?;
        let length = u64::from_le_bytes(length.try_into().unwrap_or_default());
        let size = fs::metadata(path)
            .map_err(|error| failed(path, &error))?
            .len();
        if length > size - 8 {
            return Err(Failure(format!(
                "{}: not a safetensors file",
                path.display()
            )));
        }
        let header = read_range(path, 8, length)?;
        let mut tensors: Map<String, Value> = serde_json::from_slice(&header)
            .map_err(|why| Failure(format!("{}: {why}", path.display())))?;
        tensors.remove("__metadata__");
        Ok(Self {
            path,
            base: 8 + length,
            tensors,
        })
    }

    /// The length of the JSON header.
    pub fn header(&self) -> u64 {
        self.base - 8
    }

    /// Whether the file has a tensor named `key`.
    pub fn has(&self, key: &str) -> bool {
        self.tensors.contains_key(key)
    }

    /// The dimensions of a tensor.
    pub fn shape(&self, key: &str) -> Result<Vec<u64>, Failure> {
        self.tensors
            .get(key)
            .and_then(|meta| meta["shape"].as_array())
            .and_then(|dims| dims.iter().map(Value::as_u64).collect())
            .ok_or_else(|| Failure(format!("missing required safetensors key: {key}")))
    }

    /// The first dimension of a tensor.
    pub fn first(&self, key: &str) -> Result<u64, Failure> {
        self.shape(key)?
            .first()
            .copied()
            .ok_or_else(|| Failure(format!("{key}: a tensor without dimensions")))
    }

    /// Where `key` lies, which must hold whole values of `expected` (or any shape).
    pub fn stored(&self, key: &str, expected: Option<&[u64]>) -> Result<Stored, Failure> {
        let meta = self
            .tensors
            .get(key)
            .ok_or_else(|| Failure(format!("missing required safetensors key: {key}")))?;
        let dtype = meta["dtype"].as_str().unwrap_or_default();
        let (kind, size) = match dtype {
            "BF16" => (BF16, 2),
            "F16" => (F16, 2),
            "F32" => (F32, 4),
            other => {
                return Err(Failure(format!(
                    "{key}: unsupported safetensors dtype '{other}'"
                )));
            }
        };
        let shape = self.shape(key)?;
        let offsets: Option<Vec<u64>> = meta["data_offsets"]
            .as_array()
            .and_then(|pair| pair.iter().map(Value::as_u64).collect());
        let Some([start, end]) = offsets
            .as_deref()
            .and_then(|pair| <[u64; 2]>::try_from(pair).ok())
        else {
            return Err(Failure(format!("{key}: no data_offsets")));
        };
        let count = end.saturating_sub(start) / size;
        if count != shape.iter().product::<u64>() {
            return Err(Failure(format!(
                "{key}: element count {count} != shape {}",
                tuple(&shape)
            )));
        }
        if let Some(expected) = expected.filter(|expected| *expected != shape.as_slice()) {
            return Err(Failure(format!(
                "{key}: shape {} != expected {}",
                tuple(&shape),
                tuple(expected)
            )));
        }
        Ok(Stored {
            kind,
            size,
            shape,
            start: self.base + start,
        })
    }

    /// The bytes of `count` values of a stored tensor from value `from`.
    fn bytes(&self, stored: &Stored, from: u64, count: u64) -> Result<Vec<u8>, Failure> {
        read_range(
            self.path,
            stored.start + from * stored.size,
            count * stored.size,
        )
    }

    /// `count` values of a stored tensor from value `from`, widened to float32.
    pub fn read(&self, stored: &Stored, from: u64, count: u64) -> Result<Vec<f32>, Failure> {
        dequantize(stored.kind, &self.bytes(stored, from, count)?).map_err(Failure)
    }

    /// A whole tensor, which must have the shape `expected` when one is given, and its dimensions.
    pub fn load(
        &self,
        key: &str,
        expected: Option<&[u64]>,
    ) -> Result<(Vec<u64>, Vec<f32>), Failure> {
        let stored = self.stored(key, expected)?;
        let count = stored.shape.iter().product();
        Ok((stored.shape.clone(), self.read(&stored, 0, count)?))
    }
}
