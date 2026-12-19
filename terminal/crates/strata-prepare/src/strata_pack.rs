use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use strata_gguf::model::{Gguf, Tensor, type_name};
use strata_helper::json::dumps;

use crate::Failure;
use crate::canonical::{
    Mapping, decode, encode, floats, mapping_of, pack_codes, plane, unpack_codes,
};
use crate::files::{failed, file_name, read_range, tidy};
use crate::quants::{F16, F32, Q2_0, dequantize, iq4nl_levels};

const FORMAT_VERSION: u64 = 1;
const ALIGN: usize = 64;
const MARKERS: [&str; 3] = ["manifest.json", "index.txt", "native_experts.txt"];
const ROLES: [&str; 3] = ["gate", "up", "down"];
const EMBD: &str = "token_embd.weight";
const PLE: &str = "per_layer_token_embd.weight";
const GIB: f64 = (1u64 << 30) as f64;

const H: usize = 2560;
const FF: usize = 640;
const EXPERTS: usize = 512;
const QK: usize = 64;
const BLOCK: usize = 18;
const ROW_BYTES_GU: usize = H * 2 / 8;
const ROW_BYTES_D: usize = FF * 2 / 8;
const SCALES_GU: usize = H / QK;
const SCALES_D: usize = FF / QK;
const ROLE_BYTES: usize = H * FF * BLOCK / QK;
const BLOB: usize = 3 * ROLE_BYTES;
const GATE_UP_CODES: usize = 0;
const DOWN_CODES: usize = GATE_UP_CODES + 2 * FF * ROW_BYTES_GU;
const GATE_UP_SCALES: usize = DOWN_CODES + H * ROW_BYTES_D;
const DOWN_SCALES: usize = GATE_UP_SCALES + 2 * FF * SCALES_GU * 2;

/// What `strata-pack` does with a canonical pack.
#[derive(clap::Subcommand)]
pub enum Action {
    /// Builds the pack: experts.bin (the Q2_0 experts in the kernel's blob layout), dense.bin and embd.bin (every other tensor
    /// in canonical form), manifest.json last.
    Build {
        /// The model's first shard.
        #[arg(long)]
        gguf: PathBuf,
        /// The pack folder.
        #[arg(long)]
        out: PathBuf,
        /// The expert layers to write (48 by default).
        #[arg(long)]
        layers: Option<usize>,
        /// Leaves the shards' SHA-256 out of the manifest.
        #[arg(long)]
        skip_hash: bool,
        /// Builds into a folder that already holds a pack, unmaking that pack first.
        #[arg(long)]
        force: bool,
    },
    /// Decodes the pack from disk and compares it with the source, bit for bit.
    Verify {
        /// The model's first shard.
        #[arg(long)]
        gguf: PathBuf,
        /// The pack folder.
        #[arg(long)]
        out: PathBuf,
        /// Checks only the first N tensors (by name) and skips the source hash.
        #[arg(long, allow_negative_numbers = true)]
        limit: Option<i64>,
        /// Checks every Nth expert of each layer in the arena (0 checks none).
        #[arg(long, default_value_t = 32, allow_negative_numbers = true)]
        expert_every: i64,
    },
    /// Summarises a pack.
    Info {
        /// The pack folder.
        #[arg(long)]
        out: PathBuf,
    },
}

/// Runs one `strata-pack` action.
pub fn run(action: Action) -> Result<u8, Failure> {
    match action {
        Action::Build {
            gguf,
            out,
            layers,
            skip_hash,
            force,
        } => build(&gguf, &out, layers, skip_hash, force),
        Action::Verify {
            gguf,
            out,
            limit,
            expert_every,
        } => verify(&gguf, &out, limit, expert_every),
        Action::Info { out } => info(&out),
    }
}

fn header(path: &Path) -> Result<Gguf, Failure> {
    Gguf::read(path).map_err(|why| Failure(format!("{}: {why}", path.display())))
}

fn text(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn is_expert(name: &str) -> bool {
    name.starts_with("blk.")
        && ROLES
            .iter()
            .any(|role| name.ends_with(&format!("ffn_{role}_exps.weight")))
}

fn sha256(path: &Path) -> Result<String, Failure> {
    let mut file = File::open(path).map_err(|error| failed(path, &error))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; 1 << 24];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|error| failed(path, &error))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// `path` with its links followed, as an absolute path (Python's `Path.resolve()`).
fn resolved(path: &Path) -> Result<PathBuf, Failure> {
    let full = fs::canonicalize(path).map_err(|error| failed(path, &error))?;
    let shown = text(&full);
    Ok(match shown.strip_prefix(r"\\?\") {
        Some(rest) if rest.as_bytes().get(1) == Some(&b':') => PathBuf::from(rest),
        _ => full,
    })
}

/// A value as Python's `%.3e` writes it.
fn scientific(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.to_owned();
    }
    let written = format!("{value:.3e}");
    let (mantissa, exponent) = written.split_once('e').unwrap_or((&written, "0"));
    let exponent: i32 = exponent.parse().unwrap_or_default();
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{mantissa}e{sign}{:02}", exponent.abs())
}

/// The largest |a - b| in float64, NaN when either holds one (numpy's `max` of the differences).
fn largest_difference(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
        .fold(0.0, |most: f64, d| {
            if d.is_nan() || most.is_nan() {
                f64::NAN
            } else {
                most.max(d)
            }
        })
}

fn same_values(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a == b)
}

/// The expert blobs of `layers` layers of a Q2_0 model in the kernel's layout (1,382,400 bytes each): gate and up rows
/// interleaved (g0, u0, g1, u1, ...), their codes, the down rows' codes, then the same rows' FP16 scales. A pure relayout of the
/// source blocks, written to `path` with its own `experts.json`; the manifest's `experts` entry.
fn arena(gguf: &Path, layers: usize, path: &Path) -> Result<Value, Failure> {
    let file = header(gguf)?;
    let by_name: HashMap<&str, &Tensor> = file
        .tensors
        .iter()
        .map(|tensor| (tensor.name.as_str(), tensor))
        .collect();
    let mut source = File::open(gguf).map_err(|error| failed(gguf, &error))?;
    let mut sink = BufWriter::with_capacity(
        8 << 20,
        File::create(path).map_err(|error| failed(path, &error))?,
    );
    let mut entries = Vec::with_capacity(layers);
    for layer in 0..layers {
        let mut tensors = Vec::with_capacity(3);
        for role in ROLES {
            let name = format!("blk.{layer}.ffn_{role}_exps.weight");
            let tensor = by_name
                .get(name.as_str())
                .copied()
                .ok_or_else(|| Failure(format!("the GGUF has no tensor {name}")))?;
            let elements: u64 = tensor.dims.iter().product();
            if tensor.kind != Q2_0
                || (elements / EXPERTS as u64) as usize * BLOCK / QK != ROLE_BYTES
            {
                return Err(Failure(format!(
                    "{name}: {} of {elements} values, not the Q2_0 experts of {EXPERTS} x {H} x {FF}",
                    type_name(tensor.kind)
                )));
            }
            tensors.push(tensor);
        }
        let offset = (layer * EXPERTS * BLOB) as u64;
        let mut roles = [
            vec![0u8; ROLE_BYTES],
            vec![0u8; ROLE_BYTES],
            vec![0u8; ROLE_BYTES],
        ];
        let mut blob = vec![0u8; BLOB];
        for expert in 0..EXPERTS {
            for (bytes, tensor) in roles.iter_mut().zip(&tensors) {
                source
                    .seek(SeekFrom::Start(tensor.start + (expert * ROLE_BYTES) as u64))
                    .and_then(|_| source.read_exact(bytes))
                    .map_err(|error| failed(gguf, &error))?;
            }
            let [gate, up, down] = &roles;
            for row in 0..FF {
                for (slot, role) in [gate, up].into_iter().enumerate() {
                    let slot = 2 * row + slot;
                    for block in 0..SCALES_GU {
                        let from = (row * SCALES_GU + block) * BLOCK;
                        let codes = GATE_UP_CODES + slot * ROW_BYTES_GU + block * 16;
                        let scale = GATE_UP_SCALES + (slot * SCALES_GU + block) * 2;
                        blob[codes..codes + 16].copy_from_slice(&role[from + 2..from + BLOCK]);
                        blob[scale..scale + 2].copy_from_slice(&role[from..from + 2]);
                    }
                }
            }
            for row in 0..H {
                for block in 0..SCALES_D {
                    let from = (row * SCALES_D + block) * BLOCK;
                    let codes = DOWN_CODES + row * ROW_BYTES_D + block * 16;
                    let scale = DOWN_SCALES + (row * SCALES_D + block) * 2;
                    blob[codes..codes + 16].copy_from_slice(&down[from + 2..from + BLOCK]);
                    blob[scale..scale + 2].copy_from_slice(&down[from..from + 2]);
                }
            }
            sink.write_all(&blob)
                .map_err(|error| failed(path, &error))?;
        }
        let role_offsets: Map<String, Value> = ROLES
            .iter()
            .zip(&tensors)
            .map(|(role, tensor)| ((*role).to_owned(), json!(tensor.start - file.data_start)))
            .collect();
        entries.push(json!({"layer": layer, "offset": offset, "role_offsets": role_offsets}));
        println!("  layer {layer}: wrote {EXPERTS} blobs at {offset}");
    }
    sink.flush().map_err(|error| failed(path, &error))?;
    let offsets = json!({"gate_up_codes": GATE_UP_CODES, "down_codes": DOWN_CODES,
        "gate_up_scales": GATE_UP_SCALES, "down_scales": DOWN_SCALES});
    let total = layers * EXPERTS * BLOB;
    let written = json!({"blob_bytes": BLOB, "offsets": offsets, "layers": entries, "n_layers": layers, "total_bytes": total});
    let listing = path.with_extension("json");
    fs::write(&listing, dumps(&written, Some(2), true))
        .map_err(|error| failed(&listing, &error))?;
    Ok(
        json!({"blob_bytes": BLOB, "offsets": offsets, "layers": written["layers"], "total_bytes": total,
        "scales_fp16": true, "source_type": "Q2_0", "form": "S2"}),
    )
}

/// One tensor in canonical form: its planes, each on a 64-byte boundary of the tensor's own bytes (which start at `base` in
/// its file), and its manifest entry.
fn tensor_entry(
    tensor: &Tensor,
    relative: u64,
    mapping: &Mapping,
    raw: &[u8],
    base: usize,
) -> Result<(Vec<u8>, Map<String, Value>), Failure> {
    let mut body: Vec<u8> = Vec::new();
    let mut put = |bytes: &[u8]| {
        body.resize(body.len().next_multiple_of(ALIGN), 0);
        let place = json!({"offset": base + body.len(), "bytes": bytes.len()});
        body.extend_from_slice(bytes);
        place
    };
    let mut entry = Map::new();
    for (key, value) in [
        ("name", json!(tensor.name)),
        ("source_type", json!(mapping.name)),
        ("form", json!(mapping.form)),
        ("codebook", json!(mapping.codebook)),
        ("code_bias", json!(mapping.code_bias)),
        ("has_offset", json!(mapping.has_offset)),
        ("block_elems", json!(mapping.block_elems)),
        ("block_bytes", json!(mapping.block_bytes)),
        ("group_elems", json!(mapping.group_elems)),
        ("shape", json!(tensor.dims)),
        ("source_offset", json!(relative)),
    ] {
        entry.insert(key.to_owned(), value);
    }
    if mapping.form.starts_with('P') {
        let values = floats(mapping.kind, raw);
        let (bytes, fp16) = if mapping.form == "P32" {
            (
                values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<u8>>(),
                false,
            )
        } else {
            let (bytes, exact) = plane(&values);
            if !exact {
                return Err(Failure(format!(
                    "{}: P16 would lose precision, so this tensor needs P32",
                    tensor.name
                )));
            }
            (bytes, true)
        };
        entry.insert("elements".to_owned(), json!(values.len()));
        entry.insert("values_fp16".to_owned(), json!(fp16));
        entry.insert("values".to_owned(), put(&bytes));
        return Ok((body, entry));
    }
    let planes = encode(mapping, raw);
    let bits = match mapping.form {
        "S2" => 2,
        "S4" => 4,
        _ => 8,
    };
    let codes = pack_codes(&planes.codes, bits).map_err(Failure)?;
    let (scales, scales_fp16) = plane(&planes.scales);
    entry.insert("elements".to_owned(), json!(planes.codes.len()));
    entry.insert("code_bits".to_owned(), json!(bits));
    entry.insert("codes".to_owned(), put(&codes));
    entry.insert("scales".to_owned(), put(&scales));
    entry.insert("scales_fp16".to_owned(), json!(scales_fp16));
    if let Some(offsets) = &planes.offsets {
        let (offsets, offsets_fp16) = plane(offsets);
        entry.insert("offsets".to_owned(), put(&offsets));
        entry.insert("offsets_fp16".to_owned(), json!(offsets_fp16));
    }
    Ok((body, entry))
}

/// The canonical pack of a Qwen3.8-Flash-Next Q2_0 GGUF (docs/pack-format.md) for the AVX-512 kernel: refused when `out` already
/// holds a pack unless `force`, which first removes that pack's markers so a stopped build is never taken for a finished one.
pub fn build(
    gguf: &Path,
    out: &Path,
    layers: Option<usize>,
    skip_hash: bool,
    force: bool,
) -> Result<u8, Failure> {
    let (gguf, out) = (tidy(gguf), tidy(out));
    if !force && let Some(marker) = MARKERS.iter().find(|name| out.join(name).exists()) {
        println!(
            "{} already holds a pack ({marker} is there) - refusing to build; delete the directory, pass another --out, or --force to rebuild it",
            out.display()
        );
        return Ok(1);
    }
    fs::create_dir_all(&out).map_err(|error| failed(&out, &error))?;
    if force {
        for name in MARKERS {
            let marker = out.join(name);
            if marker.exists() {
                fs::remove_file(&marker).map_err(|error| failed(&marker, &error))?;
            }
        }
    }
    let file = header(&gguf)?;
    let data = file.data_start;
    println!(
        "source {}: {} tensors, data at {data}",
        file_name(&gguf),
        file.tensors.len()
    );
    let layers = layers.unwrap_or(48);
    let first = resolved(&gguf)?;
    let shard2 = PathBuf::from(text(&first).replace("00001-of-00002", "00002-of-00002"));
    let mut source = Map::new();
    source.insert("shard1".to_owned(), json!(text(&gguf)));
    source.insert("shard2".to_owned(), json!(text(&shard2)));
    let levels: Vec<f64> = iq4nl_levels()
        .iter()
        .map(|level| f64::from(*level))
        .collect();
    let mut manifest = Map::new();
    manifest.insert("format".to_owned(), json!("strata-pack"));
    manifest.insert("format_version".to_owned(), json!(FORMAT_VERSION));
    manifest.insert("source".to_owned(), Value::Null);
    manifest.insert("n_layers".to_owned(), json!(layers));
    manifest.insert("align".to_owned(), json!(ALIGN));
    manifest.insert("codebooks".to_owned(), json!({"IQ4NL": levels}));
    manifest.insert("tensors".to_owned(), Value::Null);
    manifest.insert("experts".to_owned(), Value::Null);
    manifest.insert("n_experts_per_layer".to_owned(), json!(EXPERTS));
    let experts = out.join("experts.bin");
    println!(
        "experts.bin: {layers} layers, {:.2} GiB",
        (layers * EXPERTS * BLOB) as f64 / GIB
    );
    manifest.insert("experts".to_owned(), arena(&first, layers, &experts)?);

    let (embd, dense): (Vec<&Tensor>, Vec<&Tensor>) = file
        .tensors
        .iter()
        .filter(|tensor| !is_expert(&tensor.name))
        .partition(|tensor| tensor.name == EMBD);
    let mut tensors = Map::new();
    for (name, group) in [("dense.bin", dense), ("embd.bin", embd)] {
        let path = out.join(name);
        let mut sink = BufWriter::new(File::create(&path).map_err(|error| failed(&path, &error))?);
        let mut base = 0;
        for tensor in &group {
            let Some(mapping) = mapping_of(tensor.kind) else {
                println!(
                    "  {}: NO MAPPING for {} - refusing to build",
                    tensor.name,
                    type_name(tensor.kind)
                );
                return Ok(1);
            };
            let raw = read_range(&gguf, tensor.start, tensor.bytes)?;
            let (blob, mut entry) = tensor_entry(tensor, tensor.start - data, mapping, &raw, base)?;
            entry.insert("file".to_owned(), json!(name));
            sink.write_all(&blob)
                .map_err(|error| failed(&path, &error))?;
            base += blob.len();
            tensors.insert(tensor.name.clone(), Value::Object(entry));
        }
        sink.flush().map_err(|error| failed(&path, &error))?;
        drop(sink);
        let size = fs::metadata(&path)
            .map_err(|error| failed(&path, &error))?
            .len();
        println!(
            "{name}: {} tensors, {:.2} GiB",
            group.len(),
            size as f64 / GIB
        );
    }
    manifest.insert("tensors".to_owned(), Value::Object(tensors));
    let mut files = Map::new();
    for name in ["experts.bin", "dense.bin", "embd.bin"] {
        let path = out.join(name);
        let size = fs::metadata(&path)
            .map_err(|error| failed(&path, &error))?
            .len();
        files.insert(name.to_owned(), json!(size));
    }
    manifest.insert("files".to_owned(), Value::Object(files));
    if !skip_hash {
        println!("hashing shards (this is the slow part)...");
        source.insert("shard1_sha256".to_owned(), json!(sha256(&gguf)?));
        let second = if shard2.exists() {
            json!(sha256(&shard2)?)
        } else {
            Value::Null
        };
        source.insert("shard2_sha256".to_owned(), second);
    }
    manifest.insert("source".to_owned(), Value::Object(source));
    if shard2.exists() {
        let file2 = header(&shard2)?;
        let table = file2
            .tensors
            .iter()
            .find(|tensor| tensor.name == PLE)
            .ok_or_else(|| Failure(format!("{}: no {PLE}", shard2.display())))?;
        manifest.insert(
            "shard2_tensor".to_owned(),
            json!({"name": table.name, "type": type_name(table.kind), "shape": table.dims,
                "offset": table.start - file2.data_start, "elements": table.dims.iter().product::<u64>(),
                "path": text(&shard2)}),
        );
    }
    let count = manifest["tensors"].as_object().map_or(0, Map::len);
    let listing = out.join("manifest.json");
    fs::write(&listing, dumps(&Value::Object(manifest), Some(1), true))
        .map_err(|error| failed(&listing, &error))?;
    println!("manifest.json: {count} tensor entries");
    Ok(0)
}

/// The bytes of a plane a manifest entry names.
fn plane_bytes(pack: &[u8], place: &Value) -> Result<Vec<u8>, Failure> {
    let (Some(offset), Some(bytes)) = (place["offset"].as_u64(), place["bytes"].as_u64()) else {
        return Err(Failure(
            "a manifest plane without offset and bytes".to_owned(),
        ));
    };
    pack.get(offset as usize..(offset + bytes) as usize)
        .map(<[u8]>::to_vec)
        .ok_or_else(|| Failure("a plane past the end of its pack file".to_owned()))
}

fn widened(bytes: &[u8], fp16: bool) -> Vec<f32> {
    floats(if fp16 { F16 } else { F32 }, bytes)
}

/// A tensor decoded from its pack file using only what the manifest says.
fn decode_entry(pack: &[u8], entry: &Value) -> Result<Vec<f32>, Failure> {
    let flag = |key: &str| entry[key].as_bool().unwrap_or(false);
    if matches!(entry["form"].as_str(), Some("P16" | "P32")) {
        return Ok(widened(
            &plane_bytes(pack, &entry["values"])?,
            flag("values_fp16"),
        ));
    }
    let number = |key: &str| {
        entry[key]
            .as_i64()
            .ok_or_else(|| Failure(format!("a manifest entry without {key}")))
    };
    let count = number("elements")? as usize;
    let bits = number("code_bits")?;
    if !(1..=8).contains(&bits) {
        return Err(Failure(format!("a manifest entry with {bits}-bit codes")));
    }
    let codes = unpack_codes(&plane_bytes(pack, &entry["codes"])?, bits as u32, count);
    let scales = widened(&plane_bytes(pack, &entry["scales"])?, flag("scales_fp16"));
    let offsets = match entry.get("offsets") {
        Some(place) => Some(widened(&plane_bytes(pack, place)?, flag("offsets_fp16"))),
        None => None,
    };
    let group = number("group_elems")? as usize;
    let groups = if group == 1 {
        1
    } else {
        codes.len() / group.max(1)
    };
    if group == 0
        || (group != 1 && !codes.len().is_multiple_of(group))
        || scales.len() < groups
        || offsets
            .as_ref()
            .is_some_and(|offsets| offsets.len() < groups)
    {
        return Err(Failure(format!(
            "{}: its planes do not fit its groups",
            entry["name"].as_str().unwrap_or_default()
        )));
    }
    Ok(decode(
        &codes,
        entry["codebook"].as_str() == Some("IQ4NL"),
        number("code_bias")? as i32,
        group,
        &scales,
        offsets.as_deref(),
    ))
}

/// The raw Q2_0 bytes of one role, rebuilt from an expert blob: the exact inverse of the arena's layout.
fn rebuild_role(blob: &[u8], role: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(ROLE_BYTES);
    for block in 0..H * FF / QK {
        let (codes, scale) = if role == "down" {
            let (row, inner) = (block / SCALES_D, block % SCALES_D);
            (
                DOWN_CODES + row * ROW_BYTES_D + inner * 16,
                DOWN_SCALES + (row * SCALES_D + inner) * 2,
            )
        } else {
            let (row, inner) = (block / SCALES_GU, block % SCALES_GU);
            let slot = 2 * row + usize::from(role != "gate");
            (
                GATE_UP_CODES + slot * ROW_BYTES_GU + inner * 16,
                GATE_UP_SCALES + (slot * SCALES_GU + inner) * 2,
            )
        };
        out.extend_from_slice(&blob[scale..scale + 2]);
        out.extend_from_slice(&blob[codes..codes + 16]);
    }
    out
}

fn verify_experts(
    gguf: &Path,
    file: &Gguf,
    out: &Path,
    manifest: &Value,
    every: usize,
) -> Result<usize, Failure> {
    let by_name: HashMap<&str, &Tensor> = file
        .tensors
        .iter()
        .map(|tensor| (tensor.name.as_str(), tensor))
        .collect();
    let arena = out.join("experts.bin");
    let blob = manifest["experts"]["blob_bytes"]
        .as_u64()
        .unwrap_or_default() as usize;
    let layers = manifest["n_layers"].as_u64().unwrap_or_default() as usize;
    if layers > 0 && blob != BLOB {
        return Err(Failure(format!(
            "the arena's blobs are {blob} bytes, not the layout's {BLOB}"
        )));
    }
    let mapping = mapping_of(Q2_0).ok_or_else(|| Failure("no Q2_0 mapping".to_owned()))?;
    let (mut checked, mut bad) = (0, 0);
    for layer in 0..layers {
        for expert in (0..EXPERTS).step_by(every) {
            let bytes = read_range(
                &arena,
                ((layer * EXPERTS + expert) * blob) as u64,
                blob as u64,
            )?;
            for role in ROLES {
                let name = format!("blk.{layer}.ffn_{role}_exps.weight");
                let tensor = by_name
                    .get(name.as_str())
                    .ok_or_else(|| Failure(format!("the GGUF has no tensor {name}")))?;
                let per =
                    tensor.dims.iter().product::<u64>() / EXPERTS as u64 * BLOCK as u64 / QK as u64;
                let source = read_range(gguf, tensor.start + expert as u64 * per, per)?;
                let reference = dequantize(Q2_0, &source).map_err(Failure)?;
                let planes = encode(mapping, &rebuild_role(&bytes, role));
                let got = decode(
                    &planes.codes,
                    false,
                    mapping.code_bias,
                    mapping.group_elems,
                    &planes.scales,
                    None,
                );
                checked += 1;
                if !same_values(&reference, &got) {
                    println!(
                        "  layer {layer} expert {expert} {role:<4} *** MISMATCH *** max|d| {}",
                        scientific(largest_difference(&reference, &got))
                    );
                    bad += 1;
                }
            }
        }
    }
    println!(
        "experts: {checked} layer/expert/role checks ({layers} layers, every {every}th expert), {bad} bad"
    );
    Ok(bad)
}

/// The pack decoded from disk and compared with the source shard, bit for bit: every dense and embedding tensor (the first
/// `limit` by name), every `expert_every`th expert of each layer, and the source hash the build recorded (unless `limit`).
pub fn verify(
    gguf: &Path,
    out: &Path,
    limit: Option<i64>,
    expert_every: i64,
) -> Result<u8, Failure> {
    let listing = out.join("manifest.json");
    let raw = fs::read(&listing).map_err(|error| failed(&listing, &error))?;
    let manifest: Value = serde_json::from_slice(&raw)
        .map_err(|why| Failure(format!("{}: {why}", listing.display())))?;
    let verdict = |good: bool| {
        println!(
            "strata-prepare strata-pack verify {}",
            if good { "PASS" } else { "FAIL" }
        );
    };
    let want = &manifest["source"]["shard1_sha256"];
    if limit.is_none() && strata_helper::python::truthy(Some(want)) {
        let got = sha256(gguf)?;
        if want.as_str() != Some(got.as_str()) {
            println!(
                "{}: sha256 {got}, but the pack was built from {}",
                file_name(gguf),
                strata_helper::python::text(want)
            );
            verdict(false);
            return Ok(1);
        }
    }
    let file = header(gguf)?;
    let by_name: HashMap<&str, &Tensor> = file
        .tensors
        .iter()
        .map(|tensor| (tensor.name.as_str(), tensor))
        .collect();
    let entries: BTreeMap<&String, &Value> = manifest["tensors"]
        .as_object()
        .map(|tensors| tensors.iter().collect())
        .unwrap_or_default();
    let mut packs: HashMap<String, Vec<u8>> = HashMap::new();
    let (mut bad, mut count, mut elements) = (0, 0, 0);
    for (index, (name, entry)) in entries.into_iter().enumerate() {
        if limit.is_some_and(|limit| index as i64 >= limit) {
            break;
        }
        let pack_name = entry["file"].as_str().unwrap_or_default().to_owned();
        if !packs.contains_key(&pack_name) {
            let path = out.join(&pack_name);
            packs.insert(
                pack_name.clone(),
                fs::read(&path).map_err(|error| failed(&path, &error))?,
            );
        }
        let tensor = by_name
            .get(name.as_str())
            .ok_or_else(|| Failure(format!("the GGUF has no tensor {name}")))?;
        let reference = dequantize(tensor.kind, &read_range(gguf, tensor.start, tensor.bytes)?)
            .map_err(Failure)?;
        let got = decode_entry(&packs[&pack_name], entry)?;
        count += 1;
        elements += reference.len();
        if !same_values(&reference, &got) {
            let why = if reference.len() == got.len() {
                format!(
                    "max|d| {}",
                    scientific(largest_difference(&reference, &got))
                )
            } else {
                format!("shape ({},) vs ({},)", reference.len(), got.len())
            };
            println!("  {name:<40} *** MISMATCH *** {why}");
            bad += 1;
        } else if index < 3 || index % 200 == 0 {
            println!(
                "  {name:<40} bit-exact  ({} elements, {})",
                reference.len(),
                entry["form"].as_str().unwrap_or_default()
            );
        }
    }
    println!();
    println!("verify: {count} tensors, {elements} elements, {bad} bad");
    if expert_every > 0 {
        bad += verify_experts(gguf, &file, out, &manifest, expert_every as usize)?;
    }
    verdict(bad == 0);
    Ok(u8::from(bad != 0))
}

/// The pack's version, files, forms and experts.
pub fn info(out: &Path) -> Result<u8, Failure> {
    let listing = out.join("manifest.json");
    let raw = fs::read(&listing).map_err(|error| failed(&listing, &error))?;
    let manifest: Value = serde_json::from_slice(&raw)
        .map_err(|why| Failure(format!("{}: {why}", listing.display())))?;
    let number = |value: &Value| value.as_i64().unwrap_or_default();
    println!(
        "strata-pack v{}  layers={}",
        number(&manifest["format_version"]),
        number(&manifest["n_layers"])
    );
    if let Some(files) = manifest["files"].as_object() {
        for (name, size) in files {
            println!("  {name:<12} {:>12.3} GiB", number(size) as f64 / GIB);
        }
    }
    let mut forms: BTreeMap<String, usize> = BTreeMap::new();
    for entry in manifest["tensors"]
        .as_object()
        .into_iter()
        .flat_map(Map::values)
    {
        *forms
            .entry(strata_helper::python::text(&entry["form"]))
            .or_default() += 1;
    }
    let forms: Vec<String> = forms
        .iter()
        .map(|(form, count)| format!("{form}={count}"))
        .collect();
    println!("  dense/embd by form: {}", forms.join(", "));
    let experts = &manifest["experts"];
    println!(
        "  experts: {} blobs x {} B, {}",
        experts["layers"].as_array().map_or(0, Vec::len) as i64
            * number(&manifest["n_experts_per_layer"]),
        number(&experts["blob_bytes"]),
        strata_helper::python::text(&experts["source_type"])
    );
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quants::to_f16;
    use strata_gguf::model::{Meta, Writer};

    fn fp16(value: f32) -> [u8; 2] {
        to_f16(value).to_bits().to_le_bytes()
    }

    #[test]
    fn python_writes_exponents_with_two_digits() {
        assert_eq!(scientific(1.5e-5), "1.500e-05");
        assert_eq!(scientific(123456.0), "1.235e+05");
        assert_eq!(scientific(0.0), "0.000e+00");
        assert_eq!(scientific(f64::NAN), "nan");
    }

    #[test]
    fn a_role_rebuilt_from_its_blob_is_the_source() {
        let roles: Vec<Vec<u8>> = (0..3u8)
            .map(|role| {
                (0..ROLE_BYTES)
                    .map(|i| (i as u8).wrapping_mul(31).wrapping_add(role))
                    .collect()
            })
            .collect();
        let mut blob = vec![0u8; BLOB];
        for row in 0..FF {
            for (slot, role) in roles[..2].iter().enumerate() {
                let slot = 2 * row + slot;
                for block in 0..SCALES_GU {
                    let from = (row * SCALES_GU + block) * BLOCK;
                    let codes = GATE_UP_CODES + slot * ROW_BYTES_GU + block * 16;
                    let scale = GATE_UP_SCALES + (slot * SCALES_GU + block) * 2;
                    blob[codes..codes + 16].copy_from_slice(&role[from + 2..from + BLOCK]);
                    blob[scale..scale + 2].copy_from_slice(&role[from..from + 2]);
                }
            }
        }
        for row in 0..H {
            for block in 0..SCALES_D {
                let from = (row * SCALES_D + block) * BLOCK;
                let codes = DOWN_CODES + row * ROW_BYTES_D + block * 16;
                let scale = DOWN_SCALES + (row * SCALES_D + block) * 2;
                blob[codes..codes + 16].copy_from_slice(&roles[2][from + 2..from + BLOCK]);
                blob[scale..scale + 2].copy_from_slice(&roles[2][from..from + 2]);
            }
        }
        for (role, bytes) in ROLES.iter().zip(&roles) {
            assert!(rebuild_role(&blob, role) == *bytes, "{role}");
        }
        assert_eq!(DOWN_SCALES + H * SCALES_D * 2, BLOB);
    }

    #[test]
    fn a_pack_of_dense_tensors_round_trips_and_an_occupied_folder_is_refused() {
        let folder = tempfile::tempdir().unwrap();
        let gguf = folder.path().join("m-00001-of-00002.gguf");
        let mut writer = Writer::new("qwen35moe");
        writer.field("general.name", Meta::Text("m".into()));
        let q8: Vec<u8> = (0..4)
            .flat_map(|block| {
                let mut bytes = fp16(0.25 * (block + 1) as f32).to_vec();
                bytes.extend((0..32).map(|i| (i * 7 + block) as u8));
                bytes
            })
            .collect();
        writer.tensor(EMBD, vec![32, 2], 8).unwrap();
        writer.tensor("blk.0.attn_norm.weight", vec![4], 0).unwrap();
        writer.tensor("output.weight", vec![32, 2], 8).unwrap();
        let mut output = writer.create(&gguf).unwrap();
        for bytes in [&q8[..68], &[0u8; 16][..], &q8[68..]] {
            output.write(bytes).unwrap();
            output.end().unwrap();
        }
        output.finish().unwrap();
        let out = folder.path().join("pack");
        assert_eq!(build(&gguf, &out, Some(0), true, false).ok(), Some(0));
        assert_eq!(fs::metadata(out.join("experts.bin")).unwrap().len(), 0);
        assert_eq!(verify(&gguf, &out, None, 0).ok(), Some(0));
        let manifest: Value =
            serde_json::from_slice(&fs::read(out.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(manifest["tensors"][EMBD]["file"], "embd.bin");
        assert_eq!(manifest["tensors"]["output.weight"]["form"], "S8");
        assert_eq!(manifest["tensors"]["blk.0.attn_norm.weight"]["form"], "P32");
        assert_eq!(build(&gguf, &out, Some(0), true, false).ok(), Some(1));
        assert_eq!(build(&gguf, &out, Some(0), true, true).ok(), Some(0));
        let mut wrong = manifest.clone();
        wrong["source"]["shard1_sha256"] = json!("0".repeat(64));
        fs::write(out.join("manifest.json"), wrong.to_string()).unwrap();
        assert_eq!(verify(&gguf, &out, None, 0).ok(), Some(1));
        assert_eq!(verify(&gguf, &out, Some(1), 0).ok(), Some(0));
    }
}
