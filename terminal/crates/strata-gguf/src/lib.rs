use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::sync::LazyLock;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Number};

pub mod model;

const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;
const MAX_METADATA_KEYS: u64 = 4096;
const MAX_STRING_BYTES: u64 = 1024 * 1024;
const MAX_ARRAY_ITEMS: u64 = 500_000;
const WHOLE_LIMIT: u64 = 1 << 30;
const MAX_TENSORS: u64 = 100_000;
const MAX_NAME_CHARS: usize = 256;
const STRING: u32 = 8;
const ARRAY: u32 = 9;

/// A file that cannot be read as the GGUF the caller asked for; the message is the one shown to the person.
#[derive(Debug, PartialEq, Eq)]
pub struct GgufError(String);

impl GgufError {
    fn new(message: &str) -> Self {
        Self(message.to_owned())
    }
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Compatibility signals of one GGUF v3 shard, with the field names the Python callers read.
#[derive(Debug, Serialize)]
pub struct Metadata {
    pub architecture: Option<String>,
    pub projector_type: Option<String>,
    pub tokenizer_model: Option<String>,
    pub tokenizer_tokens_present: bool,
    pub tokenizer_merges_present: bool,
    pub tensor_count_reported: u64,
    pub tensor_count_scanned: u64,
    pub tensor_types: BTreeMap<String, u64>,
    pub expert_tensor_types: BTreeMap<String, u64>,
    pub header_bytes_scanned: u64,
    pub payload_bytes_required: u64,
    pub payload_extent_valid: bool,
}

/// What a GGUF v2 or v3 file says about itself, and the names of all its tensors.
#[derive(Debug, Serialize)]
pub struct Identity {
    pub version: u32,
    pub architecture: Option<String>,
    pub name: Option<String>,
    pub basename: Option<String>,
    pub projector: Option<String>,
    pub file_type: Option<Number>,
    pub split_no: Option<Number>,
    pub split_count: Option<Number>,
    pub tensor_count: u64,
    pub tensor_names: Vec<String>,
}

/// The tensor directory of one GGUF v3 file, with the metadata it can be judged by.
#[derive(Debug, Serialize)]
pub struct Directory {
    /// The file offset where the tensor data starts.
    pub data_start: u64,
    /// Every metadata value but the arrays (a float that is not a number is null).
    pub metadata: Map<String, serde_json::Value>,
    pub tensors: Vec<Listed>,
}

/// A tensor of a directory: its name, its dimensions (ne0 first), its ggml type, its offset from the start of the data and its
/// bytes (None for a type without a block, or a row that is not whole blocks).
#[derive(Debug, Serialize)]
pub struct Listed {
    pub name: String,
    pub shape: Vec<u64>,
    #[serde(rename = "type")]
    pub kind: u32,
    pub type_name: String,
    pub offset: u64,
    pub bytes: Option<u64>,
}

#[derive(Deserialize)]
struct TypeTable {
    types: Vec<GgmlType>,
}

#[derive(Deserialize)]
struct GgmlType {
    id: u32,
    name: String,
    block: Option<[u64; 2]>,
}

/// The ggml types of `data/ggml_types.json`, by id: the same table the Python tools read.
static GGML_TYPES: LazyLock<HashMap<u32, GgmlType>> = LazyLock::new(|| {
    serde_json::from_str::<TypeTable>(include_str!("../../../data/ggml_types.json"))
        .expect("data/ggml_types.json is a valid type table")
        .types
        .into_iter()
        .map(|kind| (kind.id, kind))
        .collect()
});

/// The bytes of one metadata scalar of value type `kind`; None for a string, an array or an unknown type.
pub fn scalar_bytes(kind: u32) -> Option<u64> {
    match kind {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

/// A metadata value as far as a caller asked for it.
enum Value {
    Text(String),
    Unsigned(u64),
    Array { element: u32, count: u64 },
    Skipped,
}

impl Value {
    fn into_text(self) -> Option<String> {
        match self {
            Self::Text(text) => Some(text),
            _ => None,
        }
    }

    fn is_string_list(&self) -> bool {
        matches!(self, Self::Array { element: STRING, count } if *count > 0)
    }
}

/// Reads at most the file size and the reader's own limit: a string of at most `max_string` bytes, an array of at most
/// `max_items` items.
struct Reader {
    stream: BufReader<File>,
    size: u64,
    limit: u64,
    used: u64,
    max_string: u64,
    max_items: u64,
}

impl Reader {
    /// A reader of a header to inspect: never more than `MAX_HEADER_BYTES`.
    fn open(path: &Path) -> Result<Self, GgufError> {
        let mut reader = Self::whole(path)?;
        reader.limit = reader.size.min(MAX_HEADER_BYTES);
        reader.max_string = MAX_STRING_BYTES;
        reader.max_items = MAX_ARRAY_ITEMS;
        Ok(reader)
    }

    /// A reader of a whole file, with gguf-py's limits.
    fn whole(path: &Path) -> Result<Self, GgufError> {
        let file =
            File::open(path).map_err(|_| GgufError::new("GGUF metadata could not be read"))?;
        let details = file
            .metadata()
            .map_err(|_| GgufError::new("GGUF metadata could not be read"))?;
        if !details.is_file() {
            return Err(GgufError::new("GGUF shard must be a regular file"));
        }
        Ok(Self {
            stream: BufReader::with_capacity(64 * 1024, file),
            size: details.len(),
            limit: details.len(),
            used: 0,
            max_string: WHOLE_LIMIT,
            max_items: WHOLE_LIMIT,
        })
    }

    fn reserve(&mut self, count: u64) -> Result<(), GgufError> {
        match self.used.checked_add(count) {
            Some(end) if end <= self.limit => {
                self.used = end;
                Ok(())
            }
            Some(end) if end > self.size => Err(GgufError::new("GGUF metadata is truncated")),
            _ => Err(GgufError::new(
                "GGUF metadata exceeds the bounded inspection limit",
            )),
        }
    }

    fn fill(&mut self, buffer: &mut [u8]) -> Result<(), GgufError> {
        self.reserve(buffer.len() as u64)?;
        self.stream
            .read_exact(buffer)
            .map_err(|_| GgufError::new("GGUF metadata is truncated"))
    }

    fn take(&mut self, count: u64) -> Result<Vec<u8>, GgufError> {
        let size = usize::try_from(count)
            .map_err(|_| GgufError::new("GGUF metadata exceeds the bounded inspection limit"))?;
        let mut buffer = vec![0; size];
        self.fill(&mut buffer)?;
        Ok(buffer)
    }

    fn skip(&mut self, count: u64) -> Result<(), GgufError> {
        self.reserve(count)?;
        let offset = i64::try_from(count)
            .map_err(|_| GgufError::new("GGUF metadata exceeds the bounded inspection limit"))?;
        self.stream
            .seek_relative(offset)
            .map_err(|_| GgufError::new("GGUF metadata could not be read"))
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], GgufError> {
        let mut bytes = [0; N];
        self.fill(&mut bytes)?;
        Ok(bytes)
    }

    fn u32(&mut self) -> Result<u32, GgufError> {
        self.array().map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Result<u64, GgufError> {
        self.array().map(u64::from_le_bytes)
    }

    fn is_gguf(&mut self) -> Result<bool, GgufError> {
        Ok(&self.array::<4>()? == b"GGUF")
    }

    fn string(&mut self) -> Result<String, GgufError> {
        let size = self.string_size()?;
        String::from_utf8(self.take(size)?)
            .map_err(|_| GgufError::new("GGUF metadata has invalid UTF-8"))
    }

    fn skip_string(&mut self) -> Result<(), GgufError> {
        let size = self.string_size()?;
        self.skip(size)
    }

    fn string_size(&mut self) -> Result<u64, GgufError> {
        let size = self.u64()?;
        if size > self.max_string {
            return Err(GgufError::new(
                "GGUF metadata string is too large to inspect",
            ));
        }
        Ok(size)
    }

    /// Reads one value of type `kind`: a string is kept when `keep_text`, a u32 or u64 when `keep_unsigned`.
    fn value(
        &mut self,
        kind: u32,
        keep_text: bool,
        keep_unsigned: bool,
    ) -> Result<Value, GgufError> {
        match kind {
            STRING if keep_text => self.string().map(Value::Text),
            STRING => self.skip_string().map(|()| Value::Skipped),
            ARRAY => {
                let element = self.u32()?;
                let count = self.u64()?;
                if count > self.max_items {
                    return Err(GgufError::new(
                        "GGUF metadata array exceeds the inspection limit",
                    ));
                }
                if element == STRING {
                    for _ in 0..count {
                        self.skip_string()?;
                    }
                } else {
                    let size = scalar_bytes(element).ok_or_else(|| {
                        GgufError::new("GGUF metadata has an unsupported array type")
                    })?;
                    self.skip(count * size)?;
                }
                Ok(Value::Array { element, count })
            }
            4 if keep_unsigned => self.u32().map(|v| Value::Unsigned(v.into())),
            10 if keep_unsigned => self.u64().map(Value::Unsigned),
            _ => {
                let size = scalar_bytes(kind)
                    .ok_or_else(|| GgufError::new("GGUF metadata has an unsupported value type"))?;
                self.skip(size).map(|()| Value::Skipped)
            }
        }
    }

    /// One integer of a scalar `kind`, signed or not, or None for a kind that is not an integer.
    fn integer(&mut self, kind: u32) -> Result<Option<Number>, GgufError> {
        Ok(Some(match kind {
            0 => Number::from(self.array::<1>().map(u8::from_le_bytes)?),
            1 => Number::from(self.array::<1>().map(i8::from_le_bytes)?),
            2 => Number::from(self.array::<2>().map(u16::from_le_bytes)?),
            3 => Number::from(self.array::<2>().map(i16::from_le_bytes)?),
            4 => Number::from(self.u32()?),
            5 => Number::from(self.array::<4>().map(i32::from_le_bytes)?),
            10 => Number::from(self.u64()?),
            11 => Number::from(self.array::<8>().map(i64::from_le_bytes)?),
            _ => return Ok(None),
        }))
    }

    fn tensor_name(&mut self) -> Result<String, GgufError> {
        let name = self.string()?;
        if name.is_empty() || name.chars().count() > MAX_NAME_CHARS {
            return Err(GgufError::new("GGUF tensor name is invalid or too long"));
        }
        Ok(name)
    }

    fn dimensions(&mut self) -> Result<u32, GgufError> {
        let dimensions = self.u32()?;
        if !(1..=8).contains(&dimensions) {
            return Err(GgufError::new("GGUF tensor dimension count is invalid"));
        }
        Ok(dimensions)
    }

    /// The tensor and key counts of a v3 header whose magic was read.
    fn v3_counts(&mut self) -> Result<(u64, u64), GgufError> {
        let version = self.u32()?;
        let tensors = self.u64()?;
        let keys = self.u64()?;
        if version != 3 {
            return Err(GgufError::new("Strata metadata preflight requires GGUF v3"));
        }
        if tensors > MAX_TENSORS || keys > MAX_METADATA_KEYS {
            return Err(GgufError::new(
                "GGUF tensor or metadata count exceeds the inspection limit",
            ));
        }
        Ok((tensors, keys))
    }
}

fn require_gguf(reader: &mut Reader) -> Result<(), GgufError> {
    if reader.is_gguf()? {
        Ok(())
    } else {
        Err(GgufError::new("file does not begin with a GGUF header"))
    }
}

/// Bounded compatibility signals of one regular GGUF v3 shard; tensor payloads are never read.
pub fn inspect(path: &Path) -> Result<Metadata, GgufError> {
    let mut reader = Reader::open(path)?;
    require_gguf(&mut reader)?;
    let (tensors, keys) = reader.v3_counts()?;

    let mut architecture = None;
    let mut projector_type = None;
    let mut tokenizer_model = None;
    let mut tokenizer_tokens_present = false;
    let mut tokenizer_merges_present = false;
    let mut alignment = Some(32);
    for _ in 0..keys {
        let key = reader.string()?;
        if key.chars().count() > MAX_NAME_CHARS {
            return Err(GgufError::new("GGUF metadata key is invalid or too long"));
        }
        let kind = reader.u32()?;
        let text = matches!(
            key.as_str(),
            "general.architecture" | "tokenizer.ggml.model" | "clip.projector_type"
        );
        if text && kind != STRING {
            return Err(GgufError::new(
                "GGUF architecture or tokenizer model is not a string",
            ));
        }
        let value = reader.value(kind, text || key == "general.alignment", true)?;
        match key.as_str() {
            "general.architecture" => architecture = value.into_text(),
            "clip.projector_type" => projector_type = value.into_text(),
            "tokenizer.ggml.model" => tokenizer_model = value.into_text(),
            "tokenizer.ggml.tokens" => tokenizer_tokens_present = value.is_string_list(),
            "tokenizer.ggml.merges" => tokenizer_merges_present = value.is_string_list(),
            "general.alignment" => {
                alignment = match value {
                    Value::Unsigned(alignment) => Some(alignment),
                    _ => None,
                }
            }
            _ => {}
        }
    }
    let alignment = alignment
        .filter(|a| (1..=4096).contains(a) && a.is_power_of_two())
        .ok_or_else(|| GgufError::new("GGUF tensor alignment is invalid"))?;

    let mut tensor_types = BTreeMap::new();
    let mut expert_tensor_types = BTreeMap::new();
    let mut required: u128 = 0;
    let mut extents: Vec<(u128, u128)> = Vec::new();
    for _ in 0..tensors {
        let name = reader.tensor_name()?;
        let mut elements: u64 = 1;
        for _ in 0..reader.dimensions()? {
            let size = reader.u64()?;
            if size == 0 || size > 1_000_000_000 || elements > (1 << 63) / size {
                return Err(GgufError::new("GGUF tensor shape is invalid"));
            }
            elements *= size;
        }
        let type_id = reader.u32()?;
        let offset = reader.u64()?;
        let (kind, [block_elements, block_bytes]) = GGML_TYPES
            .get(&type_id)
            .and_then(|kind| kind.block.map(|block| (kind, block)))
            .filter(|(_, [block_elements, _])| elements.is_multiple_of(*block_elements))
            .ok_or_else(|| GgufError::new("GGUF tensor has an unsupported encoding or shape"))?;
        if offset % alignment != 0 {
            return Err(GgufError::new("GGUF tensor offset is not aligned"));
        }
        let needed =
            u128::from(offset) + u128::from(elements / block_elements) * u128::from(block_bytes);
        required = required.max(needed);
        extents.push((offset.into(), needed));
        *tensor_types.entry(kind.name.clone()).or_insert(0) += 1;
        if name.contains("_exps") || name.contains(".experts.") {
            *expert_tensor_types.entry(kind.name.clone()).or_insert(0) += 1;
        }
    }

    let data_start = u128::from(reader.used.div_ceil(alignment) * alignment);
    extents.sort_unstable();
    if extents.windows(2).any(|pair| pair[1].0 < pair[0].1) {
        return Err(GgufError::new("GGUF tensor byte ranges overlap"));
    }
    let file_size = u128::from(reader.size);
    if tensors > 0 && data_start + required > file_size {
        return Err(GgufError::new(
            "GGUF tensor payload is shorter than its directory requires",
        ));
    }
    if tensors == 1 && file_size.saturating_sub(data_start + required) >= 64 {
        return Err(GgufError::new(
            "single-tensor GGUF shard has unexplained trailing bytes",
        ));
    }
    Ok(Metadata {
        architecture,
        projector_type,
        tokenizer_model,
        tokenizer_tokens_present,
        tokenizer_merges_present,
        tensor_count_reported: tensors,
        tensor_count_scanned: tensors,
        tensor_types,
        expert_tensor_types,
        header_bytes_scanned: reader.used,
        payload_bytes_required: u64::try_from(required)
            .expect("the payload fits in the file, so in a u64"),
        payload_extent_valid: true,
    })
}

/// The maker's name of the model (`general.name`), or None when there is none or the header cannot be read.
pub fn general_name(path: &Path) -> Option<String> {
    let mut reader = Reader::open(path).ok()?;
    if !reader.is_gguf().ok()? {
        return None;
    }
    reader.skip(12).ok()?;
    let keys = reader.u64().ok()?;
    if keys > MAX_METADATA_KEYS {
        return None;
    }
    for _ in 0..keys {
        let key = reader.string().ok()?;
        let kind = reader.u32().ok()?;
        let wanted = key == "general.name";
        let value = reader.value(kind, wanted, wanted).ok()?;
        if wanted {
            return value.into_text();
        }
    }
    None
}

/// Name to ggml type id of every tensor of one GGUF v3 shard; the metadata values are skipped.
pub fn tensor_types(path: &Path) -> Result<BTreeMap<String, u32>, GgufError> {
    let mut reader = Reader::open(path)?;
    require_gguf(&mut reader)?;
    let (tensors, keys) = reader.v3_counts()?;
    for _ in 0..keys {
        reader.skip_string()?;
        let kind = reader.u32()?;
        reader.value(kind, false, false)?;
    }
    let mut types = BTreeMap::new();
    for _ in 0..tensors {
        let name = reader.tensor_name()?;
        let dimensions = reader.dimensions()?;
        reader.skip(8 * u64::from(dimensions))?;
        types.insert(name, reader.u32()?);
        reader.skip(8)?;
    }
    Ok(types)
}

/// The identity of a GGUF v2 or v3 file from its header: names, file type, split and every tensor name.
pub fn identity(path: &Path) -> Result<Identity, GgufError> {
    let mut reader = Reader::open(path)?;
    if !reader.is_gguf()? {
        return Err(GgufError::new("not a GGUF file"));
    }
    let version = reader.u32()?;
    let tensors = reader.u64()?;
    let keys = reader.u64()?;
    if !(2..=3).contains(&version) {
        return Err(GgufError::new("an unknown GGUF version"));
    }
    if tensors > MAX_TENSORS || keys > MAX_METADATA_KEYS {
        return Err(GgufError::new("a GGUF header that is too large to read"));
    }
    let mut texts: HashMap<String, String> = HashMap::new();
    let mut integers: HashMap<String, Number> = HashMap::new();
    for _ in 0..keys {
        let key = reader.string()?;
        let kind = reader.u32()?;
        let text = matches!(
            key.as_str(),
            "general.architecture" | "general.name" | "general.basename" | "clip.projector_type"
        );
        let integer = matches!(
            key.as_str(),
            "general.file_type" | "split.no" | "split.count"
        );
        if kind == STRING {
            if let Some(value) = reader.value(kind, text, false)?.into_text() {
                texts.insert(key, value);
            }
            continue;
        }
        let value = if integer { reader.integer(kind)? } else { None };
        match value {
            Some(value) => {
                integers.insert(key, value);
            }
            None => {
                reader.value(kind, false, false)?;
            }
        }
    }
    let mut tensor_names = Vec::new();
    for _ in 0..tensors {
        tensor_names.push(reader.string()?);
        let dimensions = reader.u32()?;
        reader.skip(8 * u64::from(dimensions) + 12)?;
    }
    Ok(Identity {
        version,
        architecture: texts.remove("general.architecture"),
        name: texts.remove("general.name"),
        basename: texts.remove("general.basename"),
        projector: texts.remove("clip.projector_type"),
        file_type: integers.remove("general.file_type"),
        split_no: integers.remove("split.no"),
        split_count: integers.remove("split.count"),
        tensor_count: tensors,
        tensor_names,
    })
}

/// The tensor directory of one GGUF v3 file: where its data starts (`general.alignment` of any integer type, a positive multiple of 8),
/// its metadata but the arrays, and each tensor's place and bytes; nothing is checked against the file's length.
pub fn directory(path: &Path) -> Result<Directory, GgufError> {
    let header = model::Header::read(path)?;
    if header.version != 3 {
        return Err(GgufError(format!(
            "GGUF v{}: Strata reads v3 files",
            header.version
        )));
    }
    let alignment = match header.get("general.alignment") {
        None => model::DEFAULT_ALIGNMENT,
        Some(value) => value
            .integer()
            .filter(|alignment| *alignment > 0 && alignment % 8 == 0)
            .and_then(|alignment| u64::try_from(alignment).ok())
            .ok_or_else(|| GgufError::new("general.alignment must be a positive multiple of 8"))?,
    };
    let data_start = header.data_start(alignment);
    let metadata = header
        .fields
        .into_iter()
        .filter_map(|(key, value)| {
            let value = match value {
                model::Meta::Array(..) => return None,
                model::Meta::Text(text) => serde_json::Value::from(text),
                model::Meta::Bool(flag) => serde_json::Value::from(flag),
                model::Meta::F32(number) => serde_json::Value::from(f64::from(number)),
                model::Meta::F64(number) => serde_json::Value::from(number),
                integer => integer
                    .integer()
                    .and_then(|number| serde_json::to_value(number).ok())
                    .unwrap_or_default(),
            };
            Some((key, value))
        })
        .collect();
    let tensors = header
        .entries
        .into_iter()
        .map(|entry| Listed {
            bytes: model::tensor_bytes(&entry.dims, entry.kind).ok(),
            type_name: model::type_name(entry.kind),
            name: entry.name,
            shape: entry.dims,
            kind: entry.kind,
            offset: entry.offset,
        })
        .collect();
    Ok(Directory {
        data_start,
        metadata,
        tensors,
    })
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use super::*;

    /// A GGUF file built in a test, written into a temporary folder.
    struct Gguf {
        version: u32,
        keys: Vec<(String, u32, Vec<u8>)>,
        tensors: Vec<(String, Vec<u64>, u32, u64)>,
        payload: usize,
    }

    fn text(value: &str) -> Vec<u8> {
        let mut bytes = (value.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(value.as_bytes());
        bytes
    }

    fn strings(values: &[&str]) -> Vec<u8> {
        let mut bytes = STRING.to_le_bytes().to_vec();
        bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            bytes.extend(text(value));
        }
        bytes
    }

    impl Gguf {
        fn new() -> Self {
            Self {
                version: 3,
                keys: Vec::new(),
                tensors: Vec::new(),
                payload: 0,
            }
        }

        fn key(mut self, key: &str, kind: u32, value: Vec<u8>) -> Self {
            self.keys.push((key.to_owned(), kind, value));
            self
        }

        fn version(mut self, version: u32) -> Self {
            self.version = version;
            self
        }

        fn payload(mut self, bytes: usize) -> Self {
            self.payload = bytes;
            self
        }

        fn tensor(mut self, name: &str, shape: &[u64], kind: u32, offset: u64) -> Self {
            self.tensors
                .push((name.to_owned(), shape.to_vec(), kind, offset));
            self
        }

        fn write(&self, folder: &Path) -> PathBuf {
            let mut bytes = b"GGUF".to_vec();
            bytes.extend_from_slice(&self.version.to_le_bytes());
            bytes.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
            bytes.extend_from_slice(&(self.keys.len() as u64).to_le_bytes());
            for (key, kind, value) in &self.keys {
                bytes.extend(text(key));
                bytes.extend_from_slice(&kind.to_le_bytes());
                bytes.extend_from_slice(value);
            }
            for (name, shape, kind, offset) in &self.tensors {
                bytes.extend(text(name));
                bytes.extend_from_slice(&(shape.len() as u32).to_le_bytes());
                for size in shape {
                    bytes.extend_from_slice(&size.to_le_bytes());
                }
                bytes.extend_from_slice(&kind.to_le_bytes());
                bytes.extend_from_slice(&offset.to_le_bytes());
            }
            bytes.resize(bytes.len().div_ceil(32) * 32 + self.payload, 0);
            let path = folder.join("model.gguf");
            fs::write(&path, bytes).unwrap();
            path
        }
    }

    fn message<T: fmt::Debug>(result: Result<T, GgufError>) -> String {
        result.unwrap_err().to_string()
    }

    #[test]
    fn the_type_table_is_the_shared_data_file() {
        assert_eq!(GGML_TYPES[&42].name, "Q2_0");
        assert_eq!(GGML_TYPES[&42].block, Some([64, 18]));
        assert_eq!(GGML_TYPES[&43].block, Some([1, 1]));
        assert_eq!(GGML_TYPES[&4].block, None);
    }

    #[test]
    fn a_two_tensor_shard_is_inspected() {
        let folder = tempfile::tempdir().unwrap();
        let path = Gguf::new()
            .key("general.architecture", STRING, text("qwen3next"))
            .key("tokenizer.ggml.tokens", ARRAY, strings(&["a", "b"]))
            .tensor("blk.0.norm.weight", &[4], 0, 0)
            .tensor("blk.0.ffn_gate_exps.weight", &[32], 2, 32)
            .payload(50)
            .write(folder.path());
        let report = inspect(&path).unwrap();
        assert_eq!(report.architecture.as_deref(), Some("qwen3next"));
        assert!(report.tokenizer_tokens_present);
        assert!(!report.tokenizer_merges_present);
        assert_eq!(report.tensor_count_scanned, 2);
        assert_eq!(report.tensor_types.get("F32"), Some(&1));
        assert_eq!(report.expert_tensor_types.get("Q4_0"), Some(&1));
        assert_eq!(report.payload_bytes_required, 50);
    }

    #[test]
    fn a_directory_lists_every_tensor_and_the_metadata_but_the_arrays() {
        let folder = tempfile::tempdir().unwrap();
        let gguf = Gguf::new()
            .key("general.architecture", STRING, text("qwen4exp"))
            .key("qwen4exp.block_count", 4, 48u32.to_le_bytes().to_vec())
            .key("x.scale", 6, 0.1f32.to_le_bytes().to_vec())
            .key("x.nan", 12, f64::NAN.to_le_bytes().to_vec())
            .key("x.flag", 7, vec![1])
            .key("tokenizer.ggml.tokens", ARRAY, strings(&["a", "b"]))
            .tensor("blk.0.ffn_down_exps.weight", &[64, 2, 3], 42, 0)
            .tensor("odd", &[5], 2, 128)
            .tensor("unknown", &[4], 200, 160);
        let found = directory(&gguf.write(folder.path())).unwrap();
        let value = serde_json::to_value(&found).unwrap();
        assert_eq!(
            value["metadata"],
            serde_json::json!({"general.architecture": "qwen4exp", "qwen4exp.block_count": 48, "x.scale": f64::from(0.1f32),
                               "x.nan": null, "x.flag": true})
        );
        assert_eq!(
            value["tensors"][0],
            serde_json::json!({"name": "blk.0.ffn_down_exps.weight", "shape": [64, 2, 3], "type": 42, "type_name": "Q2_0",
                               "offset": 0, "bytes": 108})
        );
        assert_eq!(
            (
                value["tensors"][1]["bytes"].clone(),
                value["tensors"][2]["type_name"].clone()
            ),
            (serde_json::Value::Null, "type200".into())
        );
        assert_eq!(found.data_start % 32, 0);
        let aligned = |alignment: u32| {
            Gguf::new()
                .key("general.alignment", 4, alignment.to_le_bytes().to_vec())
                .write(folder.path())
        };
        assert_eq!(directory(&aligned(24)).unwrap().data_start % 24, 0);
        assert_eq!(
            message(directory(&aligned(12))),
            "general.alignment must be a positive multiple of 8"
        );
        let version_2 = Gguf::new().version(2).write(folder.path());
        assert_eq!(
            message(directory(&version_2)),
            "GGUF v2: Strata reads v3 files"
        );
        let path = gguf.write(folder.path());
        let bytes = fs::read(&path).unwrap();
        fs::write(&path, &bytes[..60]).unwrap();
        assert_eq!(message(directory(&path)), "GGUF metadata is truncated");
    }

    #[test]
    fn overlapping_tensors_are_refused() {
        let folder = tempfile::tempdir().unwrap();
        let gguf = Gguf::new()
            .tensor("a", &[32], 0, 0)
            .tensor("b", &[32], 0, 32)
            .payload(256);
        assert_eq!(
            message(inspect(&gguf.write(folder.path()))),
            "GGUF tensor byte ranges overlap"
        );
    }

    #[test]
    fn a_single_tensor_with_trailing_bytes_is_refused() {
        let folder = tempfile::tempdir().unwrap();
        let gguf = Gguf::new().tensor("a", &[4], 0, 0).payload(16 + 64);
        assert_eq!(
            message(inspect(&gguf.write(folder.path()))),
            "single-tensor GGUF shard has unexplained trailing bytes"
        );
    }

    #[test]
    fn names_are_measured_in_characters() {
        let folder = tempfile::tempdir().unwrap();
        let gguf = Gguf::new()
            .key(&"é".repeat(200), 4, 1u32.to_le_bytes().to_vec())
            .tensor(&"é".repeat(256), &[4], 0, 0)
            .payload(16);
        assert!(inspect(&gguf.write(folder.path())).is_ok());
    }

    #[test]
    fn an_alignment_that_is_not_an_unsigned_integer_is_refused() {
        let folder = tempfile::tempdir().unwrap();
        let gguf = Gguf::new().key("general.alignment", 5, 32i32.to_le_bytes().to_vec());
        assert_eq!(
            message(inspect(&gguf.write(folder.path()))),
            "GGUF tensor alignment is invalid"
        );
    }

    #[test]
    fn the_general_name_is_read_or_none() {
        let folder = tempfile::tempdir().unwrap();
        let named = Gguf::new()
            .key("general.architecture", STRING, text("inkling2_loop"))
            .key("general.name", STRING, text("Ink Remix 7"))
            .write(folder.path());
        assert_eq!(general_name(&named).as_deref(), Some("Ink Remix 7"));
        let numbered = Gguf::new()
            .key("general.name", 4, 7u32.to_le_bytes().to_vec())
            .write(folder.path());
        assert_eq!(general_name(&numbered), None);
        assert_eq!(general_name(&folder.path().join("missing.gguf")), None);
    }

    #[test]
    fn tensor_types_name_every_tensor() {
        let folder = tempfile::tempdir().unwrap();
        let path = Gguf::new()
            .key("general.architecture", STRING, text("qwen35moe"))
            .tensor("blk.0.attn_q.weight", &[4, 4], 30, 0)
            .tensor("blk.0.ffn_up_exps.weight", &[256], 12, 32)
            .write(folder.path());
        let types = tensor_types(&path).unwrap();
        assert_eq!(types.get("blk.0.attn_q.weight"), Some(&30));
        assert_eq!(types.get("blk.0.ffn_up_exps.weight"), Some(&12));
    }

    #[test]
    fn a_version_2_file_has_an_identity() {
        let folder = tempfile::tempdir().unwrap();
        let gguf = Gguf::new()
            .version(2)
            .key("general.architecture", STRING, text("gemma4"))
            .key("general.basename", STRING, text("Gemma"))
            .key("general.file_type", 5, (-3i32).to_le_bytes().to_vec())
            .key("split.count", 10, 2u64.to_le_bytes().to_vec())
            .key("general.size_label", STRING, text("12B"))
            .tensor("per_layer_token_embd.weight", &[8], 0, 0);
        let found = identity(&gguf.write(folder.path())).unwrap();
        assert_eq!(found.version, 2);
        assert_eq!(found.architecture.as_deref(), Some("gemma4"));
        assert_eq!(found.name, None);
        assert_eq!(found.basename.as_deref(), Some("Gemma"));
        assert_eq!(found.file_type, Some(Number::from(-3)));
        assert_eq!(found.split_count, Some(Number::from(2)));
        assert_eq!(found.split_no, None);
        assert_eq!(found.tensor_names, ["per_layer_token_embd.weight"]);
    }

    #[test]
    fn a_file_that_is_not_gguf_has_no_identity() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("model.gguf");
        fs::write(&path, b"STRATA v1 header").unwrap();
        assert_eq!(message(identity(&path)), "not a GGUF file");
        assert_eq!(
            message(inspect(&path)),
            "file does not begin with a GGUF header"
        );
    }
}
