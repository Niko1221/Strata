use std::collections::HashSet;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use crate::{ARRAY, GGML_TYPES, GgufError, Reader, STRING};

/// Where tensor data starts and how it is padded when a file names no `general.alignment`.
pub const DEFAULT_ALIGNMENT: u64 = 32;
const MAX_DIMENSIONS: u32 = 4;
const VERSION: u32 = 3;

/// A metadata value as GGUF stores it, by its value type.
#[derive(Debug, Clone, PartialEq)]
pub enum Meta {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Text(String),
    /// The items' value type and the items.
    Array(u32, Vec<Meta>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Meta {
    /// Its value type, as GGUF numbers them.
    pub fn kind(&self) -> u32 {
        match self {
            Self::U8(_) => 0,
            Self::I8(_) => 1,
            Self::U16(_) => 2,
            Self::I16(_) => 3,
            Self::U32(_) => 4,
            Self::I32(_) => 5,
            Self::F32(_) => 6,
            Self::Bool(_) => 7,
            Self::Text(_) => STRING,
            Self::Array(..) => ARRAY,
            Self::U64(_) => 10,
            Self::I64(_) => 11,
            Self::F64(_) => 12,
        }
    }

    /// The integer it holds; None for another value.
    pub fn integer(&self) -> Option<i128> {
        Some(match *self {
            Self::U8(v) => v.into(),
            Self::I8(v) => v.into(),
            Self::U16(v) => v.into(),
            Self::I16(v) => v.into(),
            Self::U32(v) => v.into(),
            Self::I32(v) => v.into(),
            Self::U64(v) => v.into(),
            Self::I64(v) => v.into(),
            _ => return None,
        })
    }

    /// `value` as an integer of this one's type; None when this holds no integer or `value` does not fit.
    pub fn with_integer(&self, value: i128) -> Option<Self> {
        Some(match self {
            Self::U8(_) => Self::U8(value.try_into().ok()?),
            Self::I8(_) => Self::I8(value.try_into().ok()?),
            Self::U16(_) => Self::U16(value.try_into().ok()?),
            Self::I16(_) => Self::I16(value.try_into().ok()?),
            Self::U32(_) => Self::U32(value.try_into().ok()?),
            Self::I32(_) => Self::I32(value.try_into().ok()?),
            Self::U64(_) => Self::U64(value.try_into().ok()?),
            Self::I64(_) => Self::I64(value.try_into().ok()?),
            _ => return None,
        })
    }

    fn read(reader: &mut Reader, kind: u32) -> Result<Self, GgufError> {
        Ok(match kind {
            0 => Self::U8(u8::from_le_bytes(reader.array()?)),
            1 => Self::I8(i8::from_le_bytes(reader.array()?)),
            2 => Self::U16(u16::from_le_bytes(reader.array()?)),
            3 => Self::I16(i16::from_le_bytes(reader.array()?)),
            4 => Self::U32(reader.u32()?),
            5 => Self::I32(i32::from_le_bytes(reader.array()?)),
            6 => Self::F32(f32::from_le_bytes(reader.array()?)),
            7 => Self::Bool(reader.array::<1>()?[0] != 0),
            STRING => Self::Text(reader.string()?),
            ARRAY => {
                let element = reader.u32()?;
                let count = reader.u64()?;
                if count > reader.max_items {
                    return Err(GgufError(format!(
                        "GGUF metadata array of {count} items exceeds the limit"
                    )));
                }
                if element == ARRAY {
                    return Err(GgufError::new(
                        "GGUF metadata arrays of arrays are not supported",
                    ));
                }
                let items = (0..count)
                    .map(|_| Self::read(reader, element))
                    .collect::<Result<_, _>>()?;
                Self::Array(element, items)
            }
            10 => Self::U64(reader.u64()?),
            11 => Self::I64(i64::from_le_bytes(reader.array()?)),
            12 => Self::F64(f64::from_le_bytes(reader.array()?)),
            _ => {
                return Err(GgufError(format!(
                    "GGUF metadata has an unknown value type {kind}"
                )));
            }
        })
    }

    /// Whether it is, or holds, an array of no items (which gguf-py refuses to write).
    fn has_empty_array(&self) -> bool {
        match self {
            Self::Array(_, items) => items.is_empty() || items.iter().any(Self::has_empty_array),
            _ => false,
        }
    }

    fn write(&self, out: &mut Vec<u8>) -> Result<(), GgufError> {
        match self {
            Self::U8(v) => out.extend(v.to_le_bytes()),
            Self::I8(v) => out.extend(v.to_le_bytes()),
            Self::U16(v) => out.extend(v.to_le_bytes()),
            Self::I16(v) => out.extend(v.to_le_bytes()),
            Self::U32(v) => out.extend(v.to_le_bytes()),
            Self::I32(v) => out.extend(v.to_le_bytes()),
            Self::F32(v) => out.extend(v.to_le_bytes()),
            Self::Bool(v) => out.push(u8::from(*v)),
            Self::Text(text) => {
                out.extend((text.len() as u64).to_le_bytes());
                out.extend(text.as_bytes());
            }
            Self::Array(element, items) => {
                if items.iter().any(|item| item.kind() != *element) {
                    return Err(GgufError::new(
                        "the items of a GGUF metadata array must all be of its type",
                    ));
                }
                out.extend(element.to_le_bytes());
                out.extend((items.len() as u64).to_le_bytes());
                for item in items {
                    item.write(out)?;
                }
            }
            Self::U64(v) => out.extend(v.to_le_bytes()),
            Self::I64(v) => out.extend(v.to_le_bytes()),
            Self::F64(v) => out.extend(v.to_le_bytes()),
        }
        Ok(())
    }
}

/// A tensor of a GGUF file: its name, its dimensions (ne0 first), its ggml type and where its data is in the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub kind: u32,
    /// The file offset of its first byte.
    pub start: u64,
    /// Its size in bytes.
    pub bytes: u64,
}

/// The block of ggml type `kind`: the values it holds and its bytes.
pub fn block(kind: u32) -> Result<[u64; 2], GgufError> {
    GGML_TYPES
        .get(&kind)
        .and_then(|found| found.block)
        .ok_or_else(|| GgufError(format!("{kind} is not a ggml type a tensor can have")))
}

/// The name of ggml type `kind` (`type<id>` for an id the table does not have).
pub fn type_name(kind: u32) -> String {
    GGML_TYPES
        .get(&kind)
        .map_or_else(|| format!("type{kind}"), |found| found.name.clone())
}

/// The bytes of a tensor of `dims` stored as ggml type `kind`: the blocks of its rows (ne0 must be whole blocks).
pub fn tensor_bytes(dims: &[u64], kind: u32) -> Result<u64, GgufError> {
    let [elements, size] = block(kind)?;
    let row = dims.first().copied().unwrap_or(1);
    if row % elements != 0 {
        return Err(GgufError(format!(
            "a row of {row} values is not whole blocks of {elements}"
        )));
    }
    dims.iter()
        .try_fold(u128::from(size), |total, dim| {
            total.checked_mul(u128::from(*dim))
        })
        .map(|total| total / u128::from(elements))
        .and_then(|total| u64::try_from(total).ok())
        .ok_or_else(|| GgufError::new("a GGUF tensor is too large"))
}

/// A tensor as a GGUF header lists it: its name, its dimensions (ne0 first), its ggml type and its offset from the start of the data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub name: String,
    pub dims: Vec<u64>,
    pub kind: u32,
    pub offset: u64,
}

/// A GGUF file's header as it is written, not checked against the file's length: its metadata in order and its tensor list.
#[derive(Debug, Clone, PartialEq)]
pub struct Header {
    pub version: u32,
    pub fields: Vec<(String, Meta)>,
    pub entries: Vec<Entry>,
    /// The header's own length: the tensor data starts at the next multiple of the alignment.
    pub length: u64,
    /// The file's length.
    pub size: u64,
}

impl Header {
    /// Reads the header of the GGUF v2 or v3 file at `path`.
    pub fn read(path: &Path) -> Result<Self, GgufError> {
        let mut reader = Reader::whole(path)?;
        if !reader.is_gguf()? {
            return Err(GgufError::new("file does not begin with a GGUF header"));
        }
        let version = reader.u32()?;
        if !matches!(version, 2 | 3) {
            return Err(GgufError(format!(
                "GGUF version {version} cannot be read (2 and 3 can)"
            )));
        }
        let tensor_count = reader.u64()?;
        let key_count = reader.u64()?;
        if tensor_count > reader.max_items || key_count > reader.max_items {
            return Err(GgufError::new(
                "GGUF tensor or metadata count exceeds the limit",
            ));
        }
        let mut fields: Vec<(String, Meta)> = Vec::new();
        for _ in 0..key_count {
            let key = reader.string()?;
            let kind = reader.u32()?;
            let value = Meta::read(&mut reader, kind)?;
            if fields.iter().any(|(seen, _)| *seen == key) {
                return Err(GgufError(format!("GGUF metadata repeats the key {key}")));
            }
            fields.push((key, value));
        }
        let mut entries = Vec::new();
        for _ in 0..tensor_count {
            let name = reader.string()?;
            let count = reader.u32()?;
            if count > MAX_DIMENSIONS {
                return Err(GgufError(format!(
                    "GGUF tensor {name} has {count} dimensions"
                )));
            }
            let dims = (0..count)
                .map(|_| reader.u64())
                .collect::<Result<Vec<_>, _>>()?;
            let kind = reader.u32()?;
            let offset = reader.u64()?;
            entries.push(Entry {
                name,
                dims,
                kind,
                offset,
            });
        }
        Ok(Self {
            version,
            fields,
            entries,
            length: reader.used,
            size: reader.size,
        })
    }

    /// The value of the metadata key `key`.
    pub fn get(&self, key: &str) -> Option<&Meta> {
        field(&self.fields, key)
    }

    /// The file offset where the tensor data starts when it is aligned to `alignment` bytes.
    pub fn data_start(&self, alignment: u64) -> u64 {
        self.length.div_ceil(alignment) * alignment
    }
}

fn field<'a>(fields: &'a [(String, Meta)], key: &str) -> Option<&'a Meta> {
    fields
        .iter()
        .find_map(|(name, value)| (name == key).then_some(value))
}

/// A whole GGUF file's header: its metadata in order and its tensors.
#[derive(Debug, Clone, PartialEq)]
pub struct Gguf {
    pub version: u32,
    pub alignment: u64,
    /// The file offset where the tensor data starts.
    pub data_start: u64,
    pub fields: Vec<(String, Meta)>,
    pub tensors: Vec<Tensor>,
}

impl Gguf {
    /// Reads the header of the GGUF v2 or v3 file at `path`; every tensor must lie inside the file.
    pub fn read(path: &Path) -> Result<Self, GgufError> {
        let header = Header::read(path)?;
        let alignment = match header.get("general.alignment") {
            Some(Meta::U32(value)) if value.is_power_of_two() => u64::from(*value),
            Some(_) => {
                return Err(GgufError::new(
                    "general.alignment must be a power of two of type uint32",
                ));
            }
            None => DEFAULT_ALIGNMENT,
        };
        let data_start = header.data_start(alignment);
        let mut names = HashSet::new();
        let mut tensors = Vec::with_capacity(header.entries.len());
        for Entry {
            name,
            dims,
            kind,
            offset,
        } in header.entries
        {
            if !names.insert(name.clone()) {
                return Err(GgufError(format!("GGUF tensor {name} appears twice")));
            }
            let bytes = tensor_bytes(&dims, kind)
                .map_err(|GgufError(why)| GgufError(format!("{name}: {why}")))?;
            let start = data_start
                .checked_add(offset)
                .filter(|start| {
                    start
                        .checked_add(bytes)
                        .is_some_and(|end| end <= header.size)
                })
                .ok_or_else(|| GgufError(format!("tensor {name} ends past the end of the file")))?;
            tensors.push(Tensor {
                name,
                dims,
                kind,
                start,
                bytes,
            });
        }
        Ok(Self {
            version: header.version,
            alignment,
            data_start,
            fields: header.fields,
            tensors,
        })
    }

    /// The value of the metadata key `key`.
    pub fn get(&self, key: &str) -> Option<&Meta> {
        field(&self.fields, key)
    }
}

/// A GGUF v3 file to write, the way gguf-py writes it: `general.architecture` first, then the metadata and the tensor infos in
/// the order they were given, then each tensor's data padded to the alignment.
pub struct Writer {
    alignment: u64,
    copied: bool,
    fields: Vec<(String, Meta)>,
    tensors: Vec<(String, Vec<u64>, u32, u64)>,
}

impl Writer {
    /// A file of `architecture`, with the default alignment.
    pub fn new(architecture: &str) -> Self {
        Self {
            alignment: DEFAULT_ALIGNMENT,
            copied: false,
            fields: vec![(
                "general.architecture".to_owned(),
                Meta::Text(architecture.to_owned()),
            )],
            tensors: Vec::new(),
        }
    }

    /// A file whose metadata are `fields`, in their order (another file's, copied as they are, empty arrays included), with the
    /// default alignment.
    pub fn with_fields(fields: Vec<(String, Meta)>) -> Self {
        Self {
            alignment: DEFAULT_ALIGNMENT,
            copied: true,
            fields,
            tensors: Vec::new(),
        }
    }

    /// Pads the tensor data to `alignment` (a power of two) without writing a key for it.
    pub fn align(&mut self, alignment: u64) {
        self.alignment = alignment;
    }

    /// Sets the metadata key `key`; a key set before keeps its place.
    pub fn field(&mut self, key: &str, value: Meta) {
        match self.fields.iter_mut().find(|(name, _)| name == key) {
            Some((_, old)) => *old = value,
            None => self.fields.push((key.to_owned(), value)),
        }
    }

    /// Adds a tensor of `dims` (ne0 first) stored as ggml type `kind`; its size in bytes.
    pub fn tensor(&mut self, name: &str, dims: Vec<u64>, kind: u32) -> Result<u64, GgufError> {
        if self.tensors.iter().any(|(seen, ..)| seen == name) {
            return Err(GgufError(format!("the tensor {name} is written twice")));
        }
        let bytes = tensor_bytes(&dims, kind)
            .map_err(|GgufError(why)| GgufError(format!("{name}: {why}")))?;
        self.tensors.push((name.to_owned(), dims, kind, bytes));
        Ok(bytes)
    }

    /// Creates the file at `path` and writes everything before the tensor data; the data follows through the returned output.
    pub fn create(self, path: &Path) -> Result<Output, GgufError> {
        if !self.copied && self.fields.iter().any(|(_, value)| value.has_empty_array()) {
            return Err(GgufError::new(
                "an empty GGUF metadata array cannot be written",
            ));
        }
        let mut head = Vec::new();
        head.extend(b"GGUF");
        head.extend(VERSION.to_le_bytes());
        head.extend((self.tensors.len() as u64).to_le_bytes());
        head.extend((self.fields.len() as u64).to_le_bytes());
        for (key, value) in &self.fields {
            Meta::Text(key.clone()).write(&mut head)?;
            head.extend(value.kind().to_le_bytes());
            value.write(&mut head)?;
        }
        let mut offset = 0u64;
        for (name, dims, kind, bytes) in &self.tensors {
            Meta::Text(name.clone()).write(&mut head)?;
            head.extend((dims.len() as u32).to_le_bytes());
            for dim in dims {
                head.extend(dim.to_le_bytes());
            }
            head.extend(kind.to_le_bytes());
            head.extend(offset.to_le_bytes());
            offset += bytes.div_ceil(self.alignment) * self.alignment;
        }
        head.resize(
            (head.len() as u64).div_ceil(self.alignment) as usize * self.alignment as usize,
            0,
        );
        let cannot = |error: io::Error| {
            GgufError(format!(
                "cannot write {}: {}",
                path.display(),
                strata_helper::reason(&error)
            ))
        };
        let mut file = BufWriter::with_capacity(8 << 20, File::create(path).map_err(cannot)?);
        file.write_all(&head).map_err(cannot)?;
        Ok(Output {
            file,
            alignment: self.alignment,
            sizes: self
                .tensors
                .into_iter()
                .map(|(name, _, _, bytes)| (name, bytes))
                .collect(),
            next: 0,
            written: 0,
        })
    }
}

/// The tensor data of a file being written, given tensor by tensor in the writer's order.
pub struct Output {
    file: BufWriter<File>,
    alignment: u64,
    sizes: Vec<(String, u64)>,
    next: usize,
    written: u64,
}

impl Output {
    fn current(&self) -> io::Result<&(String, u64)> {
        self.sizes
            .get(self.next)
            .ok_or_else(|| io::Error::other("more tensor data than the file has tensors"))
    }

    /// Writes the next bytes of the current tensor.
    pub fn write(&mut self, bytes: &[u8]) -> io::Result<()> {
        let (name, size) = self.current()?;
        if self.written + bytes.len() as u64 > *size {
            return Err(io::Error::other(format!(
                "more data than the {size} bytes of {name}"
            )));
        }
        self.file.write_all(bytes)?;
        self.written += bytes.len() as u64;
        Ok(())
    }

    /// Ends the current tensor, which must be whole, with its padding.
    pub fn end(&mut self) -> io::Result<()> {
        let (name, size) = self.current()?;
        if self.written != *size {
            return Err(io::Error::other(format!(
                "{name} got {} of its {size} bytes",
                self.written
            )));
        }
        let padding = size.div_ceil(self.alignment) * self.alignment - size;
        self.file.write_all(&vec![0; padding as usize])?;
        self.next += 1;
        self.written = 0;
        Ok(())
    }

    /// The file itself, everything written so far flushed to it (to sync it to the disk, or to change how it is cached).
    pub fn file(&mut self) -> io::Result<&File> {
        self.file.flush()?;
        Ok(self.file.get_ref())
    }

    /// Ends the file: every tensor must be whole.
    pub fn finish(mut self) -> io::Result<()> {
        if let Some((name, _)) = self.sizes.get(self.next) {
            return Err(io::Error::other(format!("{name} was not written")));
        }
        self.file.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn written(writer: Writer, data: &[&[u8]]) -> (tempfile::TempDir, std::path::PathBuf) {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("model.gguf");
        let mut output = writer.create(&path).unwrap();
        for bytes in data {
            output.write(bytes).unwrap();
            output.end().unwrap();
        }
        output.finish().unwrap();
        (folder, path)
    }

    #[test]
    fn a_written_file_reads_back() {
        let mut writer = Writer::new("qwen4exp");
        writer.field("qwen4exp.block_count", Meta::U32(3));
        writer.field(
            "tokenizer.ggml.tokens",
            Meta::Array(STRING, vec![Meta::Text("a".into()), Meta::Text("é".into())]),
        );
        writer.field(
            "x.flags",
            Meta::Array(7, vec![Meta::Bool(true), Meta::Bool(false)]),
        );
        writer.field("x.scale", Meta::F64(-0.5));
        writer.field("qwen4exp.block_count", Meta::U32(2));
        assert_eq!(writer.tensor("a", vec![4, 2], 0).unwrap(), 32);
        assert_eq!(writer.tensor("b", vec![256, 1], 19).unwrap(), 50);
        assert!(writer.tensor("a", vec![1], 0).is_err());
        assert!(writer.tensor("c", vec![100], 19).is_err());
        let a: Vec<u8> = (0..32).collect();
        let b = [7; 50];
        let (_folder, path) = written(writer, &[&a, &b]);
        let file = Gguf::read(&path).unwrap();
        assert_eq!(file.version, 3);
        assert_eq!(
            file.fields[0],
            (
                "general.architecture".to_owned(),
                Meta::Text("qwen4exp".into())
            )
        );
        assert_eq!(file.get("qwen4exp.block_count"), Some(&Meta::U32(2)));
        assert_eq!(file.fields.len(), 5);
        assert_eq!(file.tensors[1].dims, [256, 1]);
        assert_eq!(file.tensors[1].start - file.tensors[0].start, 32);
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(bytes.len() as u64, file.tensors[1].start + 64);
        assert_eq!(&bytes[file.tensors[0].start as usize..][..32], &a[..]);
        assert_eq!(file.tensors[0].start % DEFAULT_ALIGNMENT, 0);
    }

    #[test]
    fn integers_keep_their_type() {
        assert_eq!(Meta::U32(41).with_integer(40), Some(Meta::U32(40)));
        assert_eq!(Meta::U32(41).with_integer(-1), None);
        assert_eq!(Meta::I64(1).with_integer(-1), Some(Meta::I64(-1)));
        assert_eq!(Meta::Text("x".into()).with_integer(1), None);
        assert_eq!(Meta::U8(200).integer(), Some(200));
    }

    #[test]
    fn a_wrong_tensor_is_refused() {
        let mut writer = Writer::new("x");
        writer.tensor("a", vec![2], 0).unwrap();
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("short.gguf");
        let mut output = writer.create(&path).unwrap();
        output.write(&[0; 4]).unwrap();
        assert!(output.write(&[0; 8]).is_err());
        assert!(output.end().is_err());
        let mut writer = Writer::new("x");
        writer.field("empty", Meta::Array(4, Vec::new()));
        assert!(writer.create(&path).is_err());
        let mut writer = Writer::new("x");
        writer.field("mixed", Meta::Array(4, vec![Meta::U32(1), Meta::I32(1)]));
        assert!(writer.create(&path).is_err());
    }

    #[test]
    fn a_tensor_past_the_end_is_refused() {
        let mut writer = Writer::new("x");
        writer.tensor("a", vec![8], 0).unwrap();
        let (_folder, path) = written(writer, &[&[1; 32]]);
        let mut bytes = std::fs::read(&path).unwrap();
        bytes.truncate(bytes.len() - 1);
        std::fs::write(&path, bytes).unwrap();
        assert!(
            Gguf::read(&path)
                .unwrap_err()
                .to_string()
                .contains("past the end")
        );
    }
}
