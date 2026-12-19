use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use serde_json::Value;

use crate::Failure;
use crate::encode::{Rounding, q4_0, q8_0};
use crate::files::failed;
use crate::quants::{BF16, F16, dequantize};
use crate::runtime::Sink;
use crate::safetensors::{Checkpoint, Stored};
use strata_helper::python::{text, tuple};

const MAGIC: &[u8; 4] = b"DF2P";
const ALIGN: u64 = 256;
const PAGE: usize = 4096;
const HEADER_LIMIT: u64 = 64 << 20;
const ROWS_PER_STEP: u64 = 16384;
const BOOKS: [&str; 2] = [
    "candidate_selector.predecessor_codebook",
    "candidate_selector.successor_codebook",
];
const MATRICES: [&str; 9] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
    "attention_conv.kernel_projection",
    "mlp_conv.kernel_projection",
];
const NORMS: [&str; 4] = [
    "input_layernorm",
    "post_attention_layernorm",
    "self_attn.q_norm",
    "self_attn.k_norm",
];

/// How a tensor is stored in a pack.
#[derive(Clone, Copy)]
enum Form {
    Q8,
    Q4,
    F32,
    Bf16,
}

impl Form {
    fn name(self) -> &'static str {
        match self {
            Self::Q8 => "q8_0",
            Self::Q4 => "q4_0",
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
        }
    }

    /// The bytes of `rows` rows of `cols` values.
    fn bytes(self, rows: u64, cols: u64) -> u64 {
        match self {
            Self::Q8 => rows * (cols / 32) * 34,
            Self::Q4 => rows * (cols / 32) * 18,
            Self::F32 => rows * cols * 4,
            Self::Bf16 => rows * cols * 2,
        }
    }

    fn encode(self, values: &[f32]) -> Vec<u8> {
        match self {
            Self::Q8 => q8_0(values, Rounding::Even),
            Self::Q4 => q4_0(values),
            Self::F32 => values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
            Self::Bf16 => values
                .iter()
                .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
                .collect(),
        }
    }
}

/// A tensor of a pack as its index line lists it.
struct Slot {
    name: String,
    dtype: String,
    rows: u64,
    cols: u64,
    offset: u64,
    bytes: u64,
}

impl Slot {
    fn line(&self) -> String {
        format!(
            "t {} {} {} {} {} {}",
            self.name, self.dtype, self.rows, self.cols, self.offset, self.bytes
        )
    }
}

/// Places each slot at the next multiple of 256 bytes after the one before; the end of the last.
fn place(slots: &mut [Slot]) -> u64 {
    let mut end = 0u64;
    for slot in slots {
        slot.offset = end.next_multiple_of(ALIGN);
        end = slot.offset + slot.bytes;
    }
    end
}

/// The file's start: the magic, the version, the index length and the index, padded with spaces so the data starts on a
/// multiple of 4096 bytes.
fn head(lines: &[String]) -> Vec<u8> {
    let mut index = lines
        .iter()
        .map(String::as_str)
        .chain(["end"])
        .collect::<Vec<_>>()
        .join("\n")
        .into_bytes();
    index.push(b'\n');
    let padded = (index.len() + 12).next_multiple_of(PAGE) - 12;
    index.resize(padded, b' ');
    let mut out = MAGIC.to_vec();
    out.extend(1u32.to_le_bytes());
    out.extend((index.len() as u32).to_le_bytes());
    out.extend(index);
    out
}

/// Zero bytes up to `offset`, the tensor's place.
fn pad(sink: &mut Sink, written: &mut u64, offset: u64) -> Result<(), Failure> {
    sink.write(&vec![0; (offset - *written) as usize])?;
    *written = offset;
    Ok(())
}

fn report(out: &Path, tensors: usize, size: u64) {
    println!(
        "wrote {}: {tensors} tensors, {:.1} MB",
        out.display(),
        size as f64 / 1e6
    );
}

/// The rows and columns of a shape as the index lists them: the leading dimensions folded into the rows.
fn folded(shape: &[u64]) -> (u64, u64) {
    match shape {
        [] => (1, 1),
        [n] => (*n, 1),
        [lead @ .., last] => (lead.iter().product(), *last),
    }
}

/// The slot of a checkpoint's tensor in the pack and where its values lie, every rule checked.
fn plan(st: &Checkpoint, name: &str, form: Form) -> Result<(Slot, Stored), Failure> {
    let stored = st.stored(name, None)?;
    let (rows, cols) = match form {
        Form::Q8 | Form::Q4 => {
            let [rows, cols] = stored.shape[..] else {
                return Err(Failure(format!(
                    "{name}: a matrix has two dimensions, not {}",
                    tuple(&stored.shape)
                )));
            };
            if !cols.is_multiple_of(32) {
                return Err(Failure(format!(
                    "{name}: {cols} columns are not whole blocks of 32"
                )));
            }
            (rows, cols)
        }
        Form::Bf16 if stored.kind != BF16 => {
            let found = if stored.kind == F16 { "F16" } else { "F32" };
            return Err(Failure(format!("{name}: expected BF16, found {found}")));
        }
        Form::F32 | Form::Bf16 => folded(&stored.shape),
    };
    let slot = Slot {
        name: name.to_owned(),
        dtype: form.name().to_owned(),
        rows,
        cols,
        offset: 0,
        bytes: form.bytes(rows, cols),
    };
    Ok((slot, stored))
}

fn key<'a>(map: &'a Value, key: &str, what: &str) -> Result<&'a Value, Failure> {
    map.as_object()
        .and_then(|fields| fields.get(key))
        .ok_or_else(|| Failure(format!("{what}: no {key}")))
}

/// Whether a value equals a number as Python's `==` compares them.
fn equals(value: Option<&Value>, number: f64) -> bool {
    match value {
        Some(Value::Number(found)) => found.as_f64() == Some(number),
        Some(Value::Bool(flag)) => f64::from(u8::from(*flag)) == number,
        _ => false,
    }
}

/// The `cfg` lines of the index: the drafter's shape from config.json and the checkpoint it was made from.
fn settings(config: &Value) -> Result<Vec<String>, Failure> {
    let dc = key(config, "dflash_config", "config.json")?;
    let from_config = |name: &str| key(config, name, "config.json");
    let from_dflash = |name: &str| key(dc, name, "dflash_config");
    let taps = from_dflash("target_layer_ids")?;
    let taps = match taps {
        Value::Array(items) => items.iter().map(text).collect::<Vec<_>>().join(","),
        Value::String(chars) => chars
            .chars()
            .map(String::from)
            .collect::<Vec<_>>()
            .join(","),
        Value::Object(fields) => fields.keys().cloned().collect::<Vec<_>>().join(","),
        other => {
            return Err(Failure(format!(
                "dflash_config: target_layer_ids {} is not a list",
                text(other)
            )));
        }
    };
    let qwen4 = equals(config.get("hidden_size"), 2048.0)
        && dc
            .get("target_layer_ids")
            .and_then(Value::as_array)
            .is_some_and(|ids| {
                ids.len() == 5
                    && ids
                        .iter()
                        .zip([19.0, 23.0, 27.0, 31.0, 35.0])
                        .all(|(id, want)| equals(Some(id), want))
            });
    let source = if qwen4 {
        "RadixArk/Qwen4-35B-A3B-Dflash2"
    } else {
        "incoai/Qwen3.8-Flash-Next-DFlash2 a22a1744"
    };
    let rope = key(
        from_config("rope_parameters")?,
        "rope_theta",
        "rope_parameters",
    )?;
    let pairs = [
        ("hidden", text(from_config("hidden_size")?)),
        ("layers", text(from_config("num_hidden_layers")?)),
        ("heads", text(from_config("num_attention_heads")?)),
        ("kv_heads", text(from_config("num_key_value_heads")?)),
        ("head_dim", text(from_config("head_dim")?)),
        ("inter", text(from_config("intermediate_size")?)),
        ("window", text(from_config("sliding_window")?)),
        ("rope_theta", text(rope)),
        ("eps", text(from_config("rms_norm_eps")?)),
        ("block", text(from_dflash("block_size")?)),
        ("conv_group", text(from_dflash("conv_group_size")?)),
        ("conv_kernel", text(from_dflash("conv_kernel_size")?)),
        ("mask_token", text(from_dflash("mask_token_id")?)),
        ("rank", text(from_dflash("selector_rank")?)),
        ("top_k", text(from_dflash("selector_top_k")?)),
        ("taps", taps),
        ("vocab", text(from_config("vocab_size")?)),
        ("source", source.to_owned()),
    ];
    Ok(pairs
        .into_iter()
        .map(|(name, value)| format!("cfg {name} {}", value.replace(' ', "_")))
        .collect())
}

/// The engine's runtime file of the DFlash2 drafter in `model` (safetensors) with its `config`: the matrices as Q8_0 (or Q4_0
/// with `q4`), the norms and the convolutions' base kernels as F32, the selector's two codebooks as BF16 (or Q4_0 rows with
/// `q4_selector`). Everything is checked before the file is opened.
pub fn pack(
    model: &Path,
    config: &Path,
    out: &Path,
    q4: bool,
    q4_selector: bool,
) -> Result<u8, Failure> {
    let raw = fs::read(config).map_err(|error| failed(config, &error))?;
    let config: Value = serde_json::from_slice(&raw)
        .map_err(|why| Failure(format!("{}: {why}", config.display())))?;
    key(&config, "dflash_config", "config.json")?;
    let st = Checkpoint::open(model)?;
    if st.header() > HEADER_LIMIT {
        return Err(Failure(
            "not a safetensors file (header too large)".to_owned(),
        ));
    }
    let layers = match key(&config, "num_hidden_layers", "config.json")? {
        Value::Bool(flag) => i64::from(*flag),
        other => other.as_i64().ok_or_else(|| {
            Failure(format!(
                "config.json: num_hidden_layers {} is not a whole number",
                text(other)
            ))
        })?,
    };
    let matrix = if q4 || q4_selector {
        Form::Q4
    } else {
        Form::Q8
    };
    let mut names: Vec<(String, Form)> = vec![
        ("fc.weight".to_owned(), matrix),
        ("hidden_norm.weight".to_owned(), Form::F32),
        ("norm.weight".to_owned(), Form::F32),
    ];
    for layer in 0..layers {
        let prefix = format!("layers.{layer}.");
        names.extend(
            MATRICES
                .iter()
                .map(|name| (format!("{prefix}{name}.weight"), matrix)),
        );
        names.extend(
            NORMS
                .iter()
                .map(|name| (format!("{prefix}{name}.weight"), Form::F32)),
        );
        for conv in ["attention_conv", "mlp_conv"] {
            names.push((format!("{prefix}{conv}.base_kernel"), Form::F32));
        }
    }
    names.push((
        "candidate_selector.hidden_projection.weight".to_owned(),
        matrix,
    ));
    let book = if q4_selector { Form::Q4 } else { Form::Bf16 };
    names.extend(BOOKS.iter().map(|name| ((*name).to_owned(), book)));
    let (mut slots, stored): (Vec<Slot>, Vec<Stored>) = names
        .iter()
        .map(|(name, form)| plan(&st, name, *form))
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .unzip();
    let mut lines = settings(&config)?;
    let end = place(&mut slots);
    lines.extend(slots.iter().map(Slot::line));
    let start = head(&lines);
    let mut sink = Sink::create(out.to_owned())?;
    sink.write(&start)?;
    let mut written = 0;
    for ((slot, (_, form)), place) in slots.iter().zip(&names).zip(&stored) {
        pad(&mut sink, &mut written, slot.offset)?;
        let mut row = 0;
        while row < slot.rows {
            let rows = ROWS_PER_STEP.min(slot.rows - row);
            let values = st.read(place, row * slot.cols, rows * slot.cols)?;
            sink.write(&form.encode(&values))?;
            row += rows;
        }
        written += slot.bytes;
    }
    sink.close()?;
    report(out, slots.len(), start.len() as u64 + end);
    Ok(0)
}

/// `count` bytes of `reader`, or a refusal naming `name` when the file ends first.
fn take(reader: &mut impl Read, count: u64, name: &str) -> Result<Vec<u8>, Failure> {
    let mut bytes = Vec::with_capacity(count as usize);
    reader
        .take(count)
        .read_to_end(&mut bytes)
        .map_err(|why| Failure(format!("{name}: {why}")))?;
    if bytes.len() as u64 != count {
        return Err(Failure(format!(
            "{name}: the pack is shorter than its index"
        )));
    }
    Ok(bytes)
}

/// A finished pack with the selector's two BF16 codebooks rewritten as Q4_0 rows (ggml's reference quantizer over the exactly
/// widened values), every other tensor's bytes carried over: the same file `pack` writes with `q4_selector` from the same
/// checkpoint.
pub fn convert_selector(src: &Path, dst: &Path) -> Result<u8, Failure> {
    let mut file = File::open(src).map_err(|error| failed(src, &error))?;
    let mut start = Vec::new();
    (&mut file)
        .take(12)
        .read_to_end(&mut start)
        .map_err(|error| failed(src, &error))?;
    if !start.starts_with(MAGIC) {
        return Err(Failure("not a DF2P pack".to_owned()));
    }
    if start.len() < 12 {
        return Err(Failure("the DF2P header is cut short".to_owned()));
    }
    let word =
        |at: usize| u32::from_le_bytes([start[at], start[at + 1], start[at + 2], start[at + 3]]);
    let version = word(4);
    if version != 1 {
        return Err(Failure(format!("unknown DF2P version {version}")));
    }
    let mut index = Vec::new();
    (&mut file)
        .take(u64::from(word(8)))
        .read_to_end(&mut index)
        .map_err(|error| failed(src, &error))?;
    let index =
        String::from_utf8(index).map_err(|_| Failure("the DF2P index is not UTF-8".to_owned()))?;
    let mut lines: Vec<String> = Vec::new();
    let mut tensors: Vec<(Slot, (u64, u64))> = Vec::new();
    for line in index.split('\n') {
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.first() {
            Some(&"cfg") => lines.push(line.to_owned()),
            Some(&"t") => {
                let number = |at: usize| -> Result<u64, Failure> {
                    words
                        .get(at)
                        .and_then(|word| word.parse().ok())
                        .ok_or_else(|| Failure(format!("not a tensor line: {line}")))
                };
                let (Some(name), Some(form)) = (words.get(1), words.get(2)) else {
                    return Err(Failure(format!("not a tensor line: {line}")));
                };
                let book = BOOKS.contains(name);
                let (rows, cols) = (number(3)?, number(4)?);
                if book && *form != "bf16" {
                    return Err(Failure(format!("{name} is already {form}")));
                }
                if book && !cols.is_multiple_of(32) {
                    return Err(Failure(format!("{name}: {cols} columns")));
                }
                let (offset, bytes) = (number(5)?, number(6)?);
                let slot = Slot {
                    name: (*name).to_owned(),
                    dtype: if book { Form::Q4.name() } else { form }.to_owned(),
                    rows,
                    cols,
                    offset: 0,
                    bytes: if book {
                        Form::Q4.bytes(rows, cols)
                    } else {
                        bytes
                    },
                };
                tensors.push((slot, (offset, bytes)));
            }
            _ => {}
        }
    }
    let base = 12 + index.len() as u64;
    let (mut slots, sources): (Vec<Slot>, Vec<(u64, u64)>) = tensors.into_iter().unzip();
    let end = place(&mut slots);
    lines.extend(slots.iter().map(Slot::line));
    let start = head(&lines);
    let mut sink = Sink::create(dst.to_owned())?;
    sink.write(&start)?;
    let mut written = 0;
    for (slot, (offset, bytes)) in slots.iter().zip(sources) {
        pad(&mut sink, &mut written, slot.offset)?;
        file.seek(SeekFrom::Start(base + offset))
            .map_err(|error| failed(src, &error))?;
        if !BOOKS.contains(&slot.name.as_str()) {
            let mut left = bytes;
            while left > 0 {
                let chunk = left.min(1 << 24);
                sink.write(&take(&mut file, chunk, &slot.name)?)?;
                left -= chunk;
            }
        } else {
            let mut row = 0;
            while row < slot.rows {
                let rows = ROWS_PER_STEP.min(slot.rows - row);
                let raw = take(&mut file, rows * slot.cols * 2, &slot.name)?;
                sink.write(&q4_0(&dequantize(BF16, &raw).map_err(Failure)?))?;
                row += rows;
            }
        }
        written += slot.bytes;
    }
    sink.close()?;
    report(dst, slots.len(), start.len() as u64 + end);
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A checkpoint of one layer as BF16 values and its config.json.
    fn drafter(folder: &Path) -> (std::path::PathBuf, std::path::PathBuf) {
        let mut shapes: Vec<(String, Vec<u64>)> = vec![
            ("fc.weight".into(), vec![32, 96]),
            ("hidden_norm.weight".into(), vec![32]),
            ("norm.weight".into(), vec![32]),
        ];
        for name in MATRICES {
            shapes.push((format!("layers.0.{name}.weight"), vec![64, 32]));
        }
        for name in NORMS {
            shapes.push((format!("layers.0.{name}.weight"), vec![32]));
        }
        for conv in ["attention_conv", "mlp_conv"] {
            shapes.push((format!("layers.0.{conv}.base_kernel"), vec![2, 16]));
        }
        shapes.push((
            "candidate_selector.hidden_projection.weight".into(),
            vec![32, 32],
        ));
        for book in BOOKS {
            shapes.push((book.into(), vec![40, 32]));
        }
        let (mut header, mut data) = (serde_json::Map::new(), Vec::new());
        for (k, (name, shape)) in shapes.iter().enumerate() {
            let count: u64 = shape.iter().product();
            let start = data.len();
            data.extend((0..count).flat_map(|i| {
                crate::quants::bf16(((i * 37 + k as u64 * 11) % 97) as f32 / 40.0 - 1.2)
                    .to_le_bytes()
            }));
            header.insert(
                name.clone(),
                json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, data.len()]}),
            );
        }
        let head = Value::Object(header).to_string().into_bytes();
        let mut file = (head.len() as u64).to_le_bytes().to_vec();
        file.extend(head);
        file.extend(data);
        let (model, config) = (folder.join("model.safetensors"), folder.join("config.json"));
        fs::write(&model, file).unwrap();
        let settings = json!({"num_hidden_layers": 1, "hidden_size": 32, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 16, "intermediate_size": 64, "sliding_window": null, "rope_parameters": {"rope_theta": 1e16},
            "rms_norm_eps": 1e-6, "vocab_size": 40, "dflash_config": {"block_size": 8, "conv_group_size": 16,
            "conv_kernel_size": 2, "mask_token_id": 7, "selector_rank": 32, "selector_top_k": 4, "target_layer_ids": [1, 2]}});
        fs::write(&config, settings.to_string()).unwrap();
        (model, config)
    }

    #[test]
    fn the_converted_selector_is_the_pack_made_with_it() {
        let folder = tempfile::tempdir().unwrap();
        let (model, config) = drafter(folder.path());
        let (q4, direct, converted) = (
            folder.path().join("q4.pack"),
            folder.path().join("direct.pack"),
            folder.path().join("converted.pack"),
        );
        assert_eq!(pack(&model, &config, &q4, true, false).ok(), Some(0));
        assert_eq!(pack(&model, &config, &direct, false, true).ok(), Some(0));
        assert_eq!(convert_selector(&q4, &converted).ok(), Some(0));
        let direct = fs::read(direct).unwrap();
        assert_eq!(fs::read(converted).unwrap(), direct);
        let length = u32::from_le_bytes(direct[8..12].try_into().unwrap()) as usize;
        assert_eq!((12 + length) % PAGE, 0);
        let index = String::from_utf8(direct[12..12 + length].to_vec()).unwrap();
        for line in [
            "cfg window None",
            "cfg rope_theta 1e+16",
            "cfg taps 1,2",
            "cfg source incoai/Qwen3.8-Flash-Next-DFlash2_a22a1744",
            "t hidden_norm.weight f32 32 1 1792 128",
            "t candidate_selector.successor_codebook q4_0 40 32",
        ] {
            assert!(index.contains(line), "{line}");
        }
        assert!(
            convert_selector(
                &folder.path().join("converted.pack"),
                &folder.path().join("again.pack")
            )
            .is_err()
        );
    }

    #[test]
    fn a_refused_checkpoint_leaves_no_file() {
        let folder = tempfile::tempdir().unwrap();
        let (model, config) = drafter(folder.path());
        let mut settings: Value = serde_json::from_slice(&fs::read(&config).unwrap()).unwrap();
        settings["dflash_config"]
            .as_object_mut()
            .unwrap()
            .remove("selector_rank");
        fs::write(&config, settings.to_string()).unwrap();
        let out = folder.path().join("refused.pack");
        assert_eq!(
            pack(&model, &config, &out, false, false)
                .err()
                .map(|failure| failure.0),
            Some("dflash_config: no selector_rank".to_owned())
        );
        assert!(!out.exists());
    }
}
