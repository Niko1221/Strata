use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use strata_gguf::model::{Gguf, Meta, type_name};
use strata_helper::json::{dumps, general};
use strata_helper::reason;

use crate::nvfp4::Checkpoint;
use crate::quants::{bf16, dequantize, from_bf16, to_f16};
use crate::{Failure, shown, tokenizer};

const F32: u32 = 0;
const F16: u32 = 1;
const Q8_0: u32 = 8;
const IQ3_XXS: u32 = 18;
const IQ4_XS: u32 = 23;
const BF16: u32 = 30;
const NVFP4: u32 = 40;
const Q2_0: u32 = 42;
const ROLES: [&str; 3] = ["gate", "up", "down"];
const ALIGN: u64 = 64;
const NVFP4_TAIL: u64 = 16;
const PLE_TABLE: &str = "per_layer_token_embd.weight";
const PLE_KEY: &str = "blk.1.ple_key.weight";
const GIB: f64 = (1u64 << 30) as f64;

/// The float form the engine reads a pack tensor in, by its name without `blk.N.`: the residual, router, GDN, QSA and PLE kernels
/// read these small projections as BF16, the norms as F32 and the PLE conv as F16. A tensor stored otherwise is converted (exactly
/// where the values allow it, rounding to nearest-even only with --compat-bf16), and every conversion is recorded in conversions.json.
const FORM: &[(&str, u32)] = &[
    ("ffn_gate_inp.weight", BF16),
    ("ffn_gate_inp_shexp.weight", BF16),
    ("hc_attn_down.weight", BF16),
    ("hc_attn_up.weight", BF16),
    ("hc_attn_inject.weight", BF16),
    ("hc_ffn_down.weight", BF16),
    ("hc_ffn_up.weight", BF16),
    ("hc_ffn_inject.weight", BF16),
    ("output_hc_down.weight", BF16),
    ("output_hc_up.weight", BF16),
    ("indexer.k_proj.weight", BF16),
    ("indexer.q_proj.weight", BF16),
    ("ssm_alpha.weight", BF16),
    ("ssm_beta.weight", BF16),
    ("ple_key.weight", BF16),
    ("ple_value.weight", BF16),
    ("ple_conv1d.weight", F16),
    ("attn_q_norm.weight", F32),
    ("attn_k_norm.weight", F32),
    ("hc_attn_norm.weight", F32),
    ("hc_ffn_norm.weight", F32),
    ("output_hc_norm.weight", F32),
    ("indexer.q_norm.weight", F32),
    ("indexer.k_norm.weight", F32),
    ("ple_norm_conv.weight", F32),
    ("ple_norm_key.weight", F32),
    ("ple_norm_query.weight", F32),
    ("ssm_a", F32),
    ("ssm_conv1d.weight", F32),
    ("ssm_dt.bias", F32),
    ("ssm_norm.weight", F32),
];

/// What the command line asks of a pack.
pub struct Options {
    pub gguf: PathBuf,
    pub base: Option<PathBuf>,
    pub out: PathBuf,
    pub skip_experts: bool,
    pub compat_bf16: bool,
    pub experts_bin: bool,
}

/// Why a pack stops: a refusal said on the output (the pack stays as it was), or an error.
enum Stop {
    Refused(String),
    Failed(Failure),
}

impl From<Failure> for Stop {
    fn from(failure: Failure) -> Self {
        Self::Failed(failure)
    }
}

type Step<T> = Result<T, Stop>;

fn refuse<T>(why: impl Into<String>) -> Step<T> {
    Err(Stop::Refused(why.into()))
}

fn failed(path: &Path, error: &std::io::Error) -> Failure {
    Failure(format!("{}: {}", path.display(), reason(error)))
}

fn is_float(kind: u32) -> bool {
    matches!(kind, F32 | F16 | BF16)
}

fn index_kind(kind: u32) -> &'static str {
    match kind {
        BF16 => "4",
        F16 => "5",
        _ => "2",
    }
}

fn form_of(name: &str) -> Option<u32> {
    let short = name
        .strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
        .filter(|(block, _)| !block.is_empty() && block.bytes().all(|byte| byte.is_ascii_digit()))
        .map_or(name, |(_, rest)| rest);
    FORM.iter()
        .find_map(|(key, form)| (*key == short).then_some(*form))
}

fn lower(kind: u32) -> String {
    type_name(kind).to_lowercase()
}

/// A path as Python's `pathlib` shows it: no `.` component, no doubled or trailing separator.
fn tidy(path: &Path) -> PathBuf {
    let parts: Vec<Component> = path
        .components()
        .filter(|part| *part != Component::CurDir)
        .collect();
    if parts.is_empty() {
        PathBuf::from(".")
    } else {
        parts.iter().collect()
    }
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn read_range(path: &Path, start: u64, length: u64) -> Result<Vec<u8>, Failure> {
    let mut file = File::open(path).map_err(|error| failed(path, &error))?;
    file.seek(SeekFrom::Start(start))
        .map_err(|error| failed(path, &error))?;
    let mut bytes = vec![0; length as usize];
    file.read_exact(&mut bytes)
        .map_err(|error| failed(path, &error))?;
    Ok(bytes)
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<(), Failure> {
    fs::write(path, bytes).map_err(|error| failed(path, &error))
}

fn rename(from: &Path, to: &Path) -> Result<(), Failure> {
    fs::rename(from, to).map_err(|error| failed(from, &error))
}

fn remove(path: &Path) -> Result<(), Failure> {
    match fs::remove_file(path) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(failed(path, &error)),
        _ => Ok(()),
    }
}

fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

/// Where the bytes of a tensor are.
enum Source {
    /// In a shard, from this offset.
    File(u64),
    /// A routed-expert projection decoded from the NVFP4 checkpoint: its layer and role.
    Checkpoint(usize, usize),
    /// Held here.
    Memory(Vec<u8>),
}

struct Entry {
    name: String,
    dims: Vec<u64>,
    kind: u32,
    bytes: u64,
    shard: usize,
    source: Source,
}

/// Every shard of one model: their tensors by name, in the shards' order.
struct Model {
    paths: Vec<PathBuf>,
    sizes: Vec<u64>,
    files: Vec<Gguf>,
    entries: Vec<Entry>,
    index: HashMap<String, usize>,
    checkpoint: Option<Checkpoint>,
}

fn shard_names(first: &Path) -> Vec<PathBuf> {
    let name = file_name(first);
    let split = name.strip_suffix(".gguf").and_then(|stem| {
        let (rest, total) = stem.rsplit_once("-of-")?;
        let (base, number) = rest.rsplit_once('-')?;
        let digits = |text: &str| text.len() == 5 && text.bytes().all(|byte| byte.is_ascii_digit());
        (digits(number) && digits(total)).then(|| (base.to_owned(), total.parse::<usize>().ok()))
    });
    match split {
        Some((base, Some(total))) => (1..=total)
            .map(|number| first.with_file_name(format!("{base}-{number:05}-of-{total:05}.gguf")))
            .collect(),
        _ => vec![first.to_path_buf()],
    }
}

fn integer(file: &Gguf, key: &str) -> Option<i128> {
    file.get(key).and_then(Meta::integer)
}

/// The split keys as the engine checks them: shard 1 carries the metadata, and every shard declares split.count, split.no (and
/// split.tensors.count) consistently.
fn check_split(paths: &[PathBuf], files: &[Gguf]) -> Result<(), Failure> {
    let first = &files[0];
    let count = files.len();
    if count == 1 {
        return match integer(first, "split.count") {
            Some(shards) if shards > 1 => Err(Failure(format!(
                "{} is shard 1 of {shards}, but its name has no -00001-of-0000N.gguf to find the others by",
                file_name(&paths[0])
            ))),
            _ => Ok(()),
        };
    }
    if first.get("general.architecture").is_none() {
        return Err(Failure(format!(
            "{} has no general.architecture; the first shard of a split model carries the metadata",
            file_name(&paths[0])
        )));
    }
    let total = first.get("split.tensors.count");
    for (number, (path, file)) in paths.iter().zip(files).enumerate() {
        let declared = |key: &str| file.get(key).and_then(Meta::integer);
        if declared("split.count") != Some(count as i128)
            || declared("split.no") != Some(number as i128)
            || (total.is_some() && declared("split.tensors.count") != total.and_then(Meta::integer))
        {
            return Err(Failure(format!(
                "{} does not declare itself shard {} of {count} of this model (split.count / split.no / split.tensors.count)",
                file_name(path),
                number + 1
            )));
        }
    }
    let held: usize = files.iter().map(|file| file.tensors.len()).sum();
    if let Some(total) = total.and_then(Meta::integer)
        && held as i128 != total
    {
        return Err(Failure(format!(
            "the {count} shards hold {held} tensors, but split.tensors.count is {total}"
        )));
    }
    Ok(())
}

impl Model {
    fn open(first: &Path) -> Result<Self, Failure> {
        let paths = shard_names(first);
        let missing: Vec<String> = paths
            .iter()
            .filter(|path| !path.is_file())
            .map(|path| path.display().to_string())
            .collect();
        if !missing.is_empty() {
            return Err(Failure(format!(
                "missing model shards (wait for the download): {}",
                missing.join(", ")
            )));
        }
        let mut files = Vec::with_capacity(paths.len());
        let mut sizes = Vec::with_capacity(paths.len());
        for path in &paths {
            let file =
                Gguf::read(path).map_err(|why| Failure(format!("{}: {why}", file_name(path))))?;
            sizes.push(
                fs::metadata(path)
                    .map_err(|error| failed(path, &error))?
                    .len(),
            );
            files.push(file);
        }
        if files.is_empty() {
            return Err(Failure(format!("{}: no shard to read", file_name(first))));
        }
        check_split(&paths, &files)?;
        let mut model = Self {
            paths,
            sizes,
            files,
            entries: Vec::new(),
            index: HashMap::new(),
            checkpoint: None,
        };
        for shard in 0..model.files.len() {
            for tensor in model.files[shard].tensors.clone() {
                if model.index.contains_key(&tensor.name) {
                    return Err(Failure(format!(
                        "{}: duplicate tensor {}",
                        file_name(&model.paths[shard]),
                        tensor.name
                    )));
                }
                model.put(Entry {
                    name: tensor.name,
                    dims: tensor.dims,
                    kind: tensor.kind,
                    bytes: tensor.bytes,
                    shard,
                    source: Source::File(tensor.start),
                });
            }
        }
        Ok(model)
    }

    /// Adds a tensor, or replaces the one of that name where it is.
    fn put(&mut self, entry: Entry) {
        match self.index.get(&entry.name) {
            Some(at) => self.entries[*at] = entry,
            None => {
                self.index.insert(entry.name.clone(), self.entries.len());
                self.entries.push(entry);
            }
        }
    }

    fn get(&self, name: &str) -> Option<&Entry> {
        self.index.get(name).map(|at| &self.entries[*at])
    }

    /// The routed experts of the NVFP4 checkpoint, as tensors of this model whose bytes are decoded when they are read.
    fn add_checkpoint(&mut self, checkpoint: Checkpoint) -> Result<(), Failure> {
        let shard = self.entries.first().map_or(0, |entry| entry.shard);
        for layer in 0..checkpoint.layers() {
            for (role, name) in ROLES.iter().enumerate() {
                let (dims, bytes) = checkpoint.geometry(role);
                self.put(Entry {
                    name: format!("blk.{layer}.ffn_{name}_exps.weight"),
                    dims,
                    kind: NVFP4,
                    bytes,
                    shard,
                    source: Source::Checkpoint(layer, role),
                });
                for (suffix, values) in [
                    (".scale", checkpoint.scales(layer, role, "weight_scale_2")?),
                    (
                        ".input_scale",
                        checkpoint.scales(layer, role, "input_scale")?,
                    ),
                ] {
                    self.put(Entry {
                        name: format!("blk.{layer}.ffn_{name}_exps{suffix}"),
                        dims: vec![values.len() as u64 / 4],
                        kind: F32,
                        bytes: values.len() as u64,
                        shard,
                        source: Source::Memory(values),
                    });
                }
            }
        }
        self.checkpoint = Some(checkpoint);
        Ok(())
    }

    fn read(&self, entry: &Entry) -> Result<Vec<u8>, Failure> {
        self.slice(entry, 0, entry.bytes)
    }

    fn slice(&self, entry: &Entry, start: u64, length: u64) -> Result<Vec<u8>, Failure> {
        let range = start as usize..(start + length) as usize;
        match &entry.source {
            Source::File(offset) => read_range(&self.paths[entry.shard], offset + start, length),
            Source::Memory(bytes) => Ok(bytes[range].to_vec()),
            Source::Checkpoint(layer, role) => {
                let checkpoint = self
                    .checkpoint
                    .as_ref()
                    .ok_or_else(|| Failure("no checkpoint to read the experts from".to_owned()))?;
                Ok(checkpoint.experts(*layer, *role)?[range].to_vec())
            }
        }
    }
}

/// One routing layer of the expert table.
struct Layer {
    ordinal: usize,
    block: usize,
    roles: [usize; 3],
    offset: u64,
    blob: u64,
    nvfp4: bool,
}

struct Layout {
    layers: Vec<Layer>,
    version: u8,
    head: String,
    lines: Vec<String>,
    n_expert: u64,
    total: u64,
}

impl Layout {
    /// native_experts.txt: v3, v4 with per-role shards, or v5 for Hadamard-folded experts (hadamard.txt beside it).
    fn text(&self, hadamard: bool) -> String {
        let mut text = if hadamard {
            format!(
                "# strata native experts v5:{} - v5: Hadamard-folded experts, see hadamard.txt\n",
                self.head
            )
        } else {
            format!("# strata native experts v{}:{}\n", self.version, self.head)
        };
        for line in &self.lines {
            text.push_str(line);
            text.push('\n');
        }
        text
    }
}

fn block_of(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

/// The pack's expert table. Each role is found by name in whichever shard holds it, its offset absolute in that shard.
fn expert_layout(model: &Model, given: Option<usize>, source: &str) -> Step<Layout> {
    let meta = &model.files[0];
    let mut experts: Vec<&Entry> = model
        .entries
        .iter()
        .filter(|entry| entry.name.starts_with("blk.") && entry.name.ends_with("_exps.weight"))
        .collect();
    let mtp = integer(meta, "qwen4exp.nextn_predict_layers").unwrap_or(0);
    if mtp > 0 {
        let blocks = integer(meta, "qwen4exp.block_count")
            .ok_or_else(|| Failure("qwen4exp.block_count is missing".to_owned()))?;
        experts.retain(|entry| {
            block_of(&entry.name).is_some_and(|block| (block as i128) < blocks - mtp)
        });
    }
    if experts.is_empty() {
        return refuse("the model has no expert tensors (blk.N.ffn_{gate,up,down}_exps.weight)");
    }
    let blocks: BTreeSet<usize> = experts
        .iter()
        .map(|entry| {
            block_of(&entry.name).ok_or_else(|| Failure(format!("{}: no block number", entry.name)))
        })
        .collect::<Result<_, _>>()?;
    let blocks: Vec<usize> = blocks.into_iter().collect();
    let base = blocks[0];
    let noun = if base == 0 { "layer" } else { "block" };
    if blocks != (base..base + blocks.len()).collect::<Vec<_>>() {
        let shown: Vec<String> = blocks.iter().map(usize::to_string).collect();
        return refuse(format!(
            "the blocks that route experts are not contiguous ({}); native_experts.txt cannot index them",
            shown.join(",")
        ));
    }
    let routers: Vec<String> = blocks
        .iter()
        .map(|block| format!("blk.{block}.ffn_gate_inp.weight"))
        .collect();
    let missing: Vec<&str> = routers
        .iter()
        .filter(|name| model.get(name).is_none())
        .map(String::as_str)
        .collect();
    if !missing.is_empty() {
        return refuse(format!("no router for {}", missing.join(", ")));
    }
    let experts_of = |name: &str| -> Result<u64, Failure> {
        model
            .get(name)
            .and_then(|entry| entry.dims.get(1).copied())
            .ok_or_else(|| Failure(format!("{name} has no second dimension")))
    };
    let n_expert = experts_of(&routers[0])?;
    if n_expert == 0 {
        return Err(Stop::Failed(Failure(format!(
            "{} routes no experts",
            routers[0]
        ))));
    }
    for router in &routers {
        if experts_of(router)? != n_expert {
            return refuse(
                "the routers disagree on the expert count; a per-layer pruned model cannot be packed",
            );
        }
    }
    let mut layers = Vec::new();
    let mut lines = Vec::new();
    let mut offset = 0u64;
    let mut split = 0;
    for block in &blocks {
        let ordinal = block - base;
        let names: Vec<String> = ROLES
            .iter()
            .map(|role| format!("blk.{block}.ffn_{role}_exps.weight"))
            .collect();
        let absent: Vec<&str> = names
            .iter()
            .filter(|name| model.get(name).is_none())
            .map(String::as_str)
            .collect();
        if !absent.is_empty() {
            return refuse(format!("{noun} {block}: missing {}", absent.join(", ")));
        }
        let roles: [usize; 3] = std::array::from_fn(|at| model.index[&names[at]]);
        let entries = roles.map(|at| &model.entries[at]);
        if entries
            .iter()
            .any(|entry| entry.dims.len() != 3 || entry.dims[2] != n_expert)
        {
            return refuse(format!(
                "{noun} {block}: an expert tensor is not [*, *, {n_expert}] of whole blocks"
            ));
        }
        let per = entries.map(|entry| entry.bytes / n_expert);
        if per[0] != per[1] || entries[0].kind != entries[1].kind {
            return refuse(format!("{noun} {block}: gate and up differ in type"));
        }
        let mut blob = per.iter().sum::<u64>();
        let nvfp4 = entries[0].kind == NVFP4 || entries[2].kind == NVFP4;
        if nvfp4 {
            let scaleless = entries.iter().zip(ROLES).any(|(entry, role)| {
                entry.kind == NVFP4
                    && model
                        .get(&format!("blk.{block}.ffn_{role}_exps.scale"))
                        .is_none()
            });
            if scaleless {
                return refuse(format!(
                    "{noun} {block}: NVFP4 experts without their .scale tensors"
                ));
            }
            blob += NVFP4_TAIL;
        }
        let shards: Vec<String> = entries
            .iter()
            .map(|entry| {
                if Some(entry.shard) == given {
                    String::new()
                } else {
                    file_name(&model.paths[entry.shard])
                }
            })
            .collect();
        let distinct: BTreeSet<&String> = shards.iter().collect();
        let column = if distinct.len() == 1 {
            shards[0].clone()
        } else {
            shards.join(",")
        };
        split += usize::from(distinct.len() != 1);
        let line = if nvfp4 {
            format!(
                "{ordinal} {} {} {offset} {blob}",
                entries[0].kind, entries[2].kind
            )
        } else {
            let starts = entries.map(|entry| match entry.source {
                Source::File(start) => start,
                _ => 0,
            });
            let line = format!(
                "{ordinal} {} {} {offset} {blob} {} {} {}",
                entries[0].kind, entries[2].kind, starts[0], starts[1], starts[2]
            );
            if column.is_empty() {
                line
            } else {
                format!("{line} {column}")
            }
        };
        lines.push(line);
        layers.push(Layer {
            ordinal,
            block: *block,
            roles,
            offset,
            blob,
            nvfp4,
        });
        offset += blob * n_expert;
    }
    let (version, head) = if split > 0 {
        let apart: Vec<String> = layers
            .iter()
            .filter(|layer| lines[layer.ordinal].contains(','))
            .map(|layer| layer.ordinal.to_string())
            .collect();
        println!(
            "{split} layer(s) have their gate/up/down in different shards: native_experts.txt v4, per-role shard column for {}",
            apart.join(", ")
        );
        (
            4,
            format!(
                " layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard | gate,up,down] (n_expert {n_expert}, total \
                 {offset}; absolute offsets in {source}, or in the named shard beside it - per role where the column is gate,up,down)"
            ),
        )
    } else {
        (
            3,
            format!(
                " layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard] (n_expert {n_expert}, total {offset}; \
                 absolute offsets in {source}, or in the named shard beside it)"
            ),
        )
    };
    Ok(Layout {
        layers,
        version,
        head,
        lines,
        n_expert,
        total: offset,
    })
}

/// A metadata value as Python's `int()` reads it.
fn whole(value: &Meta) -> Option<i128> {
    match value {
        Meta::Bool(flag) => Some(i128::from(*flag)),
        Meta::F32(number) if number.is_finite() => Some(number.trunc() as i128),
        Meta::F64(number) if number.is_finite() => Some(number.trunc() as i128),
        Meta::Text(text) => text.trim().parse().ok(),
        other => other.integer(),
    }
}

/// A metadata value as Python's `str()` writes it.
fn plain(value: &Meta) -> String {
    match value {
        Meta::Text(text) => text.clone(),
        Meta::Bool(flag) => if *flag { "True" } else { "False" }.to_owned(),
        Meta::F32(number) => strata_helper::json::float(f64::from(*number)),
        Meta::F64(number) => strata_helper::json::float(*number),
        Meta::Array(_, items) => {
            let shown: Vec<String> = items.iter().map(|item| shown(Some(item))).collect();
            format!("[{}]", shown.join(", "))
        }
        other => shown(Some(other)),
    }
}

fn list_of(values: &[u64]) -> String {
    let shown: Vec<String> = values.iter().map(u64::to_string).collect();
    format!("[{}]", shown.join(", "))
}

fn hadamard_role(name: &str) -> Option<(usize, u8)> {
    let rest = name.strip_prefix("blk.")?;
    let (number, rest) = rest.split_once(".ffn_")?;
    if number.is_empty() || !number.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let bit = match rest {
        "gate_exps.weight" => 1,
        "up_exps.weight" => 2,
        "down_exps.weight" => 4,
        _ => return None,
    };
    Some((number.parse().ok()?, bit))
}

fn integer_list(value: Option<&Meta>) -> Option<Vec<i128>> {
    match value {
        None => Some(Vec::new()),
        Some(Meta::Array(_, items)) => items.iter().map(whole).collect(),
        Some(_) => None,
    }
}

/// prism.hadamard (routed experts stored in a block-Hadamard-rotated basis, whose input activations the runtime must rotate) as the
/// text of hadamard.txt; None for a model without it. Anything this engine cannot apply is refused.
fn hadamard_spec(meta: &Gguf, model: &Model, layout: &Layout) -> Step<Option<String>> {
    let Some(version) = meta.get("prism.hadamard.version") else {
        return Ok(None);
    };
    if whole(version) != Some(1) {
        return refuse(format!(
            "unsupported prism.hadamard.version {}",
            plain(version)
        ));
    }
    let block = meta
        .get("prism.hadamard.block_size")
        .map_or(Some(0), whole)
        .ok_or_else(|| Failure("prism.hadamard.block_size is not a number".to_owned()))?;
    if block <= 1 || block & (block - 1) != 0 {
        return refuse(format!("invalid prism.hadamard.block_size {block}"));
    }
    let block = block as u64;
    let text = |key: &str| {
        meta.get(key).and_then(|value| match value {
            Meta::Text(text) => Some(text.as_str()),
            _ => None,
        })
    };
    for (key, want) in [
        (
            "prism.hadamard.transform",
            "normalized-sylvester-walsh-hadamard",
        ),
        ("prism.hadamard.axis", "input-last-dimension"),
    ] {
        if text(key) != Some(want) {
            return refuse(format!("unsupported {key} {}", shown(meta.get(key))));
        }
    }
    let mode = match text("prism.hadamard.sign_mode") {
        Some(mode @ ("identity" | "explicit")) => mode,
        _ => {
            return refuse(format!(
                "unsupported prism.hadamard.sign_mode {}",
                shown(meta.get("prism.hadamard.sign_mode"))
            ));
        }
    };
    let inverse: Vec<String> = match meta.get("prism.hadamard.inverse_weight_names") {
        Some(Meta::Array(_, names)) => names.iter().take(4).map(plain).collect(),
        Some(Meta::Text(text)) => text.chars().take(4).map(String::from).collect(),
        _ => Vec::new(),
    };
    if !inverse.is_empty() {
        return refuse(format!(
            "prism.hadamard.inverse_weight_names (a rotated token embedding) is not supported by this engine: {}",
            inverse.join(", ")
        ));
    }
    let names: Vec<String> = match meta.get("prism.hadamard.weight_names") {
        Some(Meta::Array(_, items)) => items.iter().map(plain).collect(),
        _ => Vec::new(),
    };
    if names.is_empty() {
        return refuse("prism.hadamard.weight_names is empty");
    }
    let count = layout.layers.len();
    let mut roles = vec![0u8; count];
    for name in &names {
        let Some((layer, bit)) = hadamard_role(name).filter(|(layer, _)| *layer < count) else {
            return refuse(format!(
                "prism.hadamard folds {name}; this engine applies the activation rotation to the routed experts \
                 (blk.N.ffn_{{gate,up,down}}_exps) only"
            ));
        };
        if roles[layer] & bit != 0 {
            return refuse(format!("duplicate prism.hadamard weight {name}"));
        }
        roles[layer] |= bit;
    }
    for (index, role) in roles.iter().enumerate() {
        if (role & 1 != 0) != (role & 2 != 0) {
            return refuse(format!(
                "layer {index}: prism.hadamard folds only one of gate/up (they share one input)"
            ));
        }
        let layer = &layout.layers[index];
        let kinds = [
            model.entries[layer.roles[0]].kind,
            model.entries[layer.roles[2]].kind,
        ];
        if *role != 0
            && ((role & 3 != 0 && kinds[0] == Q2_0) || (role & 4 != 0 && kinds[1] == Q2_0))
        {
            return refuse(format!(
                "layer {index}: a Hadamard-folded Q2_0 expert (the engine's Q2_0 rows cannot rotate)"
            ));
        }
    }
    let first = &layout.layers[0];
    let n_embd = model.entries[first.roles[0]].dims[0];
    let n_ff = model.entries[first.roles[2]].dims[0];
    let mut lines = vec![
        format!(
            "# strata hadamard v1: prism.hadamard (normalized-sylvester-walsh-hadamard, input-last-dimension, sign_mode {mode}), \
             written by strata-prepare iq-pack"
        ),
        format!("block {block}"),
    ];
    let mut widths = BTreeSet::new();
    for role in &roles {
        if role & 3 != 0 {
            widths.insert(n_embd);
        }
        if role & 4 != 0 {
            widths.insert(n_ff);
        }
    }
    if widths.iter().any(|width| width % block != 0) {
        let sorted: Vec<u64> = widths.iter().copied().collect();
        return refuse(format!(
            "prism.hadamard block {block} does not divide the expert widths {}",
            list_of(&sorted)
        ));
    }
    if mode == "explicit" {
        let (Some(sizes), Some(values)) = (
            integer_list(meta.get("prism.hadamard.sign_widths")),
            integer_list(meta.get("prism.hadamard.sign_values")),
        ) else {
            return refuse("prism.hadamard sign_widths / sign_values are inconsistent");
        };
        let distinct: BTreeSet<&i128> = sizes.iter().collect();
        if sizes.is_empty()
            || sizes.iter().sum::<i128>() != values.len() as i128
            || sizes
                .iter()
                .any(|size| *size <= 0 || size % block as i128 != 0)
            || distinct.len() != sizes.len()
        {
            return refuse("prism.hadamard sign_widths / sign_values are inconsistent");
        }
        if values.iter().any(|value| !matches!(value, 1 | -1)) {
            return refuse("prism.hadamard sign values must be +1/-1");
        }
        let mut table = BTreeMap::new();
        let mut at = 0;
        for size in &sizes {
            let size = *size as usize;
            table.insert(size as u64, &values[at..at + size]);
            at += size;
        }
        let missing: Vec<u64> = widths
            .iter()
            .filter(|width| !table.contains_key(width))
            .copied()
            .collect();
        if !missing.is_empty() {
            return refuse(format!(
                "prism.hadamard has no sign vector for width(s) {}",
                list_of(&missing)
            ));
        }
        for (width, signs) in &table {
            let signs: Vec<String> = signs.iter().map(i128::to_string).collect();
            lines.push(format!("signs {width} {}", signs.join(" ")));
        }
    }
    for (index, role) in roles.iter().enumerate() {
        if *role != 0 {
            lines.push(format!(
                "layer {index} {} {} {}",
                role & 1,
                (role >> 1) & 1,
                (role >> 2) & 1
            ));
        }
    }
    Ok(Some(lines.join("\n") + "\n"))
}

/// The pack form of one tensor the engine reads from dense.bin.
struct Converted {
    kind: &'static str,
    data: Vec<u8>,
    loaded: u64,
    record: Option<Map<String, Value>>,
}

fn largest_error(got: &[f64], values: &[f32]) -> f64 {
    got.iter()
        .zip(values)
        .map(|(got, value)| (got - f64::from(*value)).abs())
        .fold(0.0, f64::max)
}

fn record(kind: u32, form: u32) -> Map<String, Value> {
    let mut record = Map::new();
    record.insert("src_type".into(), json!(type_name(kind)));
    record.insert("dst_type".into(), json!(type_name(form)));
    record
}

/// `raw`, a tensor of type `kind`, in the form the engine reads `name` in: as stored, or converted (exactly where the values allow it;
/// rounding to nearest-even only with --compat-bf16). The error is the line to show.
fn convert(name: &str, kind: u32, raw: Vec<u8>, compat: bool) -> Result<Converted, String> {
    let Some(form) = form_of(name).filter(|form| *form != kind) else {
        let loaded = raw.len() as u64;
        return Ok(Converted {
            kind: index_kind(kind),
            data: raw,
            loaded,
            record: None,
        });
    };
    let values = dequantize(kind, &raw)?;
    let mut rec = record(kind, form);
    let finite = values.iter().all(|value| value.is_finite());
    let describe = |method: String, rec: &mut Map<String, Value>| {
        rec.insert("method".into(), json!(method));
    };
    match form {
        BF16 => {
            if kind == F32 && values.iter().all(|value| value.to_bits() & 0xFFFF == 0) {
                if !finite {
                    return Err(format!(
                        "{name} is F32 with non-finite values; refused rather than converted"
                    ));
                }
                let data: Vec<u8> = values
                    .iter()
                    .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
                    .collect();
                describe(
                    "f32->bf16: the values are BF16's (low 16 bits zero)".into(),
                    &mut rec,
                );
                rec.insert("exact".into(), json!(true));
                rec.insert("max_abs_err".into(), json!(0.0));
                let loaded = data.len() as u64;
                return Ok(Converted {
                    kind: "4",
                    data,
                    loaded,
                    record: Some(rec),
                });
            }
            if !compat {
                let what = if kind == F32 {
                    "F32 with values that are not BF16".to_owned()
                } else {
                    type_name(kind)
                };
                return Err(format!(
                    "{name} is {what}, but the engine requires BF16; use --compat-bf16 (rounds to nearest-even)"
                ));
            }
            if !finite {
                return Err("cannot convert non-finite weights to BF16".to_owned());
            }
            let halves: Vec<u16> = values.iter().map(|value| bf16(*value)).collect();
            let got: Vec<f64> = halves
                .iter()
                .map(|half| f64::from(from_bf16(*half)))
                .collect();
            let method = if is_float(kind) {
                format!(
                    "{}->bf16 round-to-nearest-even (--compat-bf16)",
                    lower(kind)
                )
            } else {
                "dequantize->bf16 round-to-nearest-even (--compat-bf16)".to_owned()
            };
            describe(method, &mut rec);
            rec.insert(
                "exact".into(),
                json!(
                    halves
                        .iter()
                        .zip(&values)
                        .all(|(half, value)| from_bf16(*half) == *value)
                ),
            );
            rec.insert("max_abs_err".into(), json!(largest_error(&got, &values)));
            let data: Vec<u8> = halves.iter().flat_map(|half| half.to_le_bytes()).collect();
            let loaded = data.len() as u64;
            Ok(Converted {
                kind: "4",
                data,
                loaded,
                record: Some(rec),
            })
        }
        F16 => {
            if kind != F32 && !compat {
                return Err(format!(
                    "{name} is {}, but the engine reads F16; use --compat-bf16 (rounds to nearest-even)",
                    type_name(kind)
                ));
            }
            if !finite {
                return Err(format!("{name}: cannot convert non-finite weights to F16"));
            }
            let halves: Vec<half::f16> = values.iter().map(|value| to_f16(*value)).collect();
            if !halves.iter().all(|half| half.is_finite()) {
                return Err(format!(
                    "{name}: a value is beyond F16's range, which the engine reads it as"
                ));
            }
            let got: Vec<f64> = halves.iter().map(|half| half.to_f64()).collect();
            rec.insert(
                "exact".into(),
                json!(
                    halves
                        .iter()
                        .zip(&values)
                        .all(|(half, value)| half.to_f32() == *value)
                ),
            );
            rec.insert("max_abs_err".into(), json!(largest_error(&got, &values)));
            if kind == F32 {
                describe(
                    "f32->f16 by the loader (index kind 3, round-to-nearest-even)".into(),
                    &mut rec,
                );
                let loaded = raw.len() as u64 / 2;
                return Ok(Converted {
                    kind: "3",
                    data: raw,
                    loaded,
                    record: Some(rec),
                });
            }
            describe(
                format!("{}->f16 round-to-nearest-even (--compat-bf16)", lower(kind)),
                &mut rec,
            );
            let data: Vec<u8> = halves.iter().flat_map(|half| half.to_le_bytes()).collect();
            let loaded = data.len() as u64;
            Ok(Converted {
                kind: "5",
                data,
                loaded,
                record: Some(rec),
            })
        }
        _ => {
            if !matches!(kind, F16 | BF16) && !compat {
                return Err(format!(
                    "{name} is {}, but the engine reads F32; use --compat-bf16",
                    type_name(kind)
                ));
            }
            describe(format!("{}->f32 widening", lower(kind)), &mut rec);
            rec.insert("exact".into(), json!(true));
            rec.insert("max_abs_err".into(), json!(0.0));
            let data: Vec<u8> = values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            let loaded = data.len() as u64;
            Ok(Converted {
                kind: "2",
                data,
                loaded,
                record: Some(rec),
            })
        }
    }
}

fn shape_fields(dims: &[u64]) -> [String; 3] {
    std::array::from_fn(|at| dims.get(at).copied().unwrap_or(0).to_string())
}

fn padded(length: u64) -> u64 {
    length.div_ceil(ALIGN) * ALIGN
}

/// Writes `<out>/index.txt.tmp` (renamed to index.txt when `publish`): v4 only when a tensor needs ne2, so a 2-D pack stays v3.
fn write_index(
    out: &Path,
    mut rows: Vec<Vec<String>>,
    source: &str,
    served: usize,
    extra: usize,
    publish: bool,
) -> Result<(), Failure> {
    let mut at = 0u64;
    for row in &mut rows {
        row[5] = at.to_string();
        at += padded(row[6].parse().unwrap_or(0));
    }
    let wide = rows
        .iter()
        .any(|row| row.len() >= 20 && row[9].parse::<i64>().unwrap_or(0) != 0);
    if !wide {
        for row in &mut rows {
            if row.len() >= 20 {
                row.remove(9);
            }
        }
    }
    let mut text = format!(
        "# strata pack index v{} -- generated by strata-prepare iq-pack (native experts) from {source}\n# align {ALIGN} pool {at} tensors {}\n",
        if wide { 4 } else { 3 },
        rows.len()
    );
    for row in &rows {
        text.push_str(&row.join(" "));
        text.push('\n');
    }
    let temporary = out.join("index.txt.tmp");
    write_file(&temporary, text.as_bytes())?;
    if publish {
        rename(&temporary, &out.join("index.txt"))?;
    }
    println!(
        "index.txt: {} tensors, {served} served natively, {extra} in extra.bin, arena {:.2} GiB",
        rows.len(),
        at as f64 / GIB
    );
    Ok(())
}

fn row(name: &str, fields: &[&str]) -> Vec<String> {
    std::iter::once(name.to_owned())
        .chain(fields.iter().map(|field| (*field).to_owned()))
        .collect()
}

/// Every non-expert tensor of the model: the floats the engine reads from the pack into dense.bin in the form it reads them,
/// the quantized ones served natively from the GGUF.
fn index_standalone(model: &Model, src: &Path, out: &Path, compat: bool) -> Step<()> {
    if model
        .entries
        .iter()
        .any(|entry| entry.name.ends_with(".attn_qkv_gate.weight"))
    {
        return refuse(
            "this GGUF uses llama.cpp's merged tensors (attn_qkv_gate / ssm_beta_alpha / hc_*_down_inject); write the trunk view \
             with bin/strata-prepare qwen4-trunk and pack that file",
        );
    }
    let mut todo = Vec::new();
    let mut problems = Vec::new();
    for entry in &model.entries {
        if (entry.name.starts_with("blk.") && entry.name.ends_with("_exps.weight"))
            || entry.name == PLE_TABLE
        {
            continue;
        }
        if entry.dims.len() > 3 {
            return refuse(format!(
                "tensor {} has {} dimensions; the index holds three",
                entry.name,
                entry.dims.len()
            ));
        }
        let form = form_of(&entry.name);
        let native = !is_float(entry.kind)
            && (form.is_none()
                || (entry.name == PLE_KEY && matches!(entry.kind, Q2_0 | Q8_0 | IQ3_XXS | IQ4_XS)));
        if !is_float(entry.kind) && !native && !compat {
            problems.push(format!(
                "{} is {}, but the engine requires {}; use --compat-bf16",
                entry.name,
                type_name(entry.kind),
                form.map(type_name).unwrap_or_default()
            ));
        }
        todo.push((entry, native));
    }
    if !problems.is_empty() {
        let mut said: Vec<String> = problems.iter().take(8).cloned().collect();
        if problems.len() > 8 {
            said.push(format!("... and {} more", problems.len() - 8));
        }
        return refuse(said.join("\n"));
    }
    let dense = out.join("dense.bin.tmp");
    let mut writer = BufWriter::with_capacity(
        8 << 20,
        File::create(&dense).map_err(|error| failed(&dense, &error))?,
    );
    let mut rows = Vec::new();
    let mut at = 0u64;
    let mut served = 0;
    let mut converted = Vec::new();
    let mut records = Vec::new();
    for (entry, native) in todo {
        let [ne0, ne1, ne2] = shape_fields(&entry.dims);
        if native {
            served += 1;
            let mut fields = vec![
                "0", "0", "0", "0", "0", "0", &ne0, &ne1, &ne2, "8", "0", "32",
            ];
            fields.extend(["0"; 7]);
            rows.push(row(&entry.name, &fields));
            continue;
        }
        let raw = model.read(entry)?;
        let digest = format!("{:x}", Sha256::digest(&raw));
        let got = match convert(&entry.name, entry.kind, raw, compat) {
            Ok(got) => got,
            Err(why) => {
                drop(writer);
                remove(&dense)?;
                return refuse(why);
            }
        };
        if let Some(mut rec) = got.record {
            let method = rec["method"].as_str().unwrap_or_default().to_owned();
            let mut ordered = Map::new();
            ordered.insert("name".into(), json!(entry.name));
            ordered.insert("shard".into(), json!(file_name(&model.paths[entry.shard])));
            ordered.append(&mut rec);
            ordered.insert("source_sha256".into(), json!(digest));
            records.push(Value::Object(ordered));
            if method.contains("--compat-bf16") {
                converted.push(json!({
                    "name": entry.name,
                    "source_type": type_name(entry.kind),
                    "bytes": got.data.len(),
                }));
            }
        }
        let length = got.data.len() as u64;
        let (offset, size, loaded) = (at.to_string(), length.to_string(), got.loaded.to_string());
        let mut fields = vec![
            "0", got.kind, &offset, &size, "0", &loaded, &ne0, &ne1, &ne2, "0", "0", "1",
        ];
        fields.extend(["0"; 7]);
        rows.push(row(&entry.name, &fields));
        writer
            .write_all(&got.data)
            .and_then(|()| writer.write_all(&vec![0; (padded(length) - length) as usize]))
            .map_err(|error| failed(&dense, &error))?;
        at += padded(length);
    }
    writer
        .into_inner()
        .map_err(|error| failed(&dense, error.error()))?;
    let source = file_name(src);
    write_index(out, rows, &source, served, 0, false)?;
    let shards: Vec<Value> = model
        .paths
        .iter()
        .zip(&model.sizes)
        .map(|(path, size)| json!({"name": file_name(path), "size": size}))
        .collect();
    let conversions = out.join("conversions.json.tmp");
    let document = json!({
        "schema": 1,
        "tool": "strata-prepare iq-pack",
        "compat_bf16": compat,
        "source_shards": shards,
        "tensors": records,
    });
    write_file(
        &conversions,
        (dumps(&document, Some(1), true) + "\n").as_bytes(),
    )?;
    remove(&out.join("native_experts.txt"))?;
    rename(&dense, &out.join("dense.bin"))?;
    rename(&out.join("index.txt.tmp"), &out.join("index.txt"))?;
    rename(&conversions, &out.join("conversions.json"))?;
    if !records.is_empty() {
        let exact = records
            .iter()
            .filter(|rec| rec["exact"] == json!(true))
            .count();
        let worst = records
            .iter()
            .filter_map(|rec| rec["max_abs_err"].as_f64())
            .fold(f64::NEG_INFINITY, f64::max);
        println!(
            "conversions.json: {} tensors converted to the engine's form ({exact} exact, {} rounded; max |err| {})",
            records.len(),
            records.len() - exact,
            general(worst, 3)
        );
        for rec in &records {
            if rec["dst_type"] == json!("F16") {
                println!(
                    "narrowed to F16 by the loader: {} ({}, index kind 3)",
                    rec["name"].as_str().unwrap_or_default(),
                    rec["method"].as_str().unwrap_or_default()
                );
            }
        }
    }
    if compat {
        let bytes: u64 = converted
            .iter()
            .filter_map(|tensor| tensor["bytes"].as_u64())
            .sum();
        let count = converted.len();
        let document = json!({"source": src.display().to_string(), "rounding": "nearest-even", "tensors": converted});
        write_file(
            &out.join("compat-bf16.json"),
            (dumps(&document, Some(2), true) + "\n").as_bytes(),
        )?;
        println!(
            "compat-bf16: {count} tensors, {:.2} GiB; expert and PLE table bytes unchanged",
            bytes as f64 / GIB
        );
    }
    Ok(())
}

fn copy_tree(from: &Path, to: &Path) -> Result<(), Failure> {
    fs::create_dir_all(to).map_err(|error| failed(to, &error))?;
    for item in fs::read_dir(from).map_err(|error| failed(from, &error))? {
        let item = item.map_err(|error| failed(from, &error))?;
        let target = to.join(item.file_name());
        if item.path().is_dir() {
            copy_tree(&item.path(), &target)?;
        } else {
            fs::copy(item.path(), &target).map_err(|error| failed(&item.path(), &error))?;
        }
    }
    Ok(())
}

/// The index of a pack that shares the dense.bin of a base (Q2_0) pack: its float tensors must be the base's, byte for byte.
fn index_from_base(given: &Gguf, src: &Path, base: &Path, out: &Path) -> Step<()> {
    let manifest = base.join("manifest.json");
    let shard = read_json(&manifest)
        .and_then(|value| value["source"]["shard1"].as_str().map(PathBuf::from))
        .ok_or_else(|| Failure(format!("{}: no source.shard1", manifest.display())))?;
    if !shard.exists() {
        return refuse("cannot find the base pack's shard 1 from its manifest.json");
    }
    let base_file =
        Gguf::read(&shard).map_err(|why| Failure(format!("{}: {why}", file_name(&shard))))?;
    let index = base.join("index.txt");
    let text = fs::read_to_string(&index).map_err(|error| failed(&index, &error))?;
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut seen: HashMap<String, usize> = HashMap::new();
    for line in text.lines().filter(|line| !line.starts_with('#')) {
        let fields: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
        let Some(name) = fields.first().cloned() else {
            return Err(Stop::Failed(Failure(format!(
                "{}: an empty line",
                index.display()
            ))));
        };
        match seen.get(&name) {
            Some(at) => rows[*at] = fields,
            None => {
                seen.insert(name, rows.len());
                rows.push(fields);
            }
        }
    }
    let ours: HashMap<&str, &strata_gguf::model::Tensor> = given
        .tensors
        .iter()
        .map(|tensor| (tensor.name.as_str(), tensor))
        .collect();
    let theirs: HashMap<&str, &strata_gguf::model::Tensor> = base_file
        .tensors
        .iter()
        .map(|tensor| (tensor.name.as_str(), tensor))
        .collect();
    let mut new_rows = Vec::new();
    let mut extra: Vec<Vec<u8>> = Vec::new();
    let mut served = 0;
    for fields in rows {
        let name = fields[0].as_str();
        let (Some(tensor), Some(other)) = (ours.get(name), theirs.get(name)) else {
            return refuse(format!("tensor {name} missing from one of the models"));
        };
        let field = |at: usize| fields.get(at).cloned().unwrap_or_default();
        if is_float(tensor.kind) && is_float(other.kind) {
            let same = tensor.kind == other.kind
                && tensor.dims == other.dims
                && read_range(src, tensor.start, tensor.bytes)?
                    == read_range(&shard, other.start, other.bytes)?;
            if !same {
                return refuse(format!(
                    "float tensor {name} differs from the base model; this pack cannot reuse its dense.bin"
                ));
            }
            new_rows.push(fields.clone());
        } else if is_float(tensor.kind) {
            if tensor.kind != BF16 {
                return refuse(format!(
                    "unexpected float type {} for {name}",
                    type_name(tensor.kind)
                ));
            }
            let offset: u64 = extra.iter().map(|bytes| padded(bytes.len() as u64)).sum();
            extra.push(read_range(src, tensor.start, tensor.bytes)?);
            let (offset, bytes) = (offset.to_string(), tensor.bytes.to_string());
            let mut cells = vec!["3", "4", &offset, &bytes, "0", &bytes];
            let (ne0, ne1) = (field(7), field(8));
            cells.extend([ne0.as_str(), ne1.as_str()]);
            cells.extend(["0"; 10]);
            new_rows.push(row(name, &cells));
        } else {
            served += 1;
            let (file, ne0, ne1) = (field(1), field(7), field(8));
            let mut cells = vec![
                file.as_str(),
                "0",
                "0",
                "0",
                "0",
                "0",
                &ne0,
                &ne1,
                "8",
                "0",
                "32",
            ];
            cells.extend(["0"; 7]);
            new_rows.push(row(name, &cells));
        }
    }
    write_index(out, new_rows, &file_name(src), served, extra.len(), true)?;
    let mut blob = Vec::new();
    for bytes in &extra {
        blob.extend_from_slice(bytes);
        blob.resize(
            blob.len() + (padded(bytes.len() as u64) as usize - bytes.len()),
            0,
        );
    }
    write_file(&out.join("extra.bin"), &blob)?;
    let dense = out.join("dense.bin");
    if !dense.exists() && fs::hard_link(base.join("dense.bin"), &dense).is_err() {
        fs::copy(base.join("dense.bin"), &dense).map_err(|error| failed(&dense, &error))?;
    }
    if base.join("tokenizer").exists() && !out.join("tokenizer").exists() {
        copy_tree(&base.join("tokenizer"), &out.join("tokenizer"))?;
    }
    Ok(())
}

impl Model {
    /// The NVFP4 scale tail of every expert of `layer`, `{s_gate, s_up, s_down, 0}` (1.0 for a projection in another format, which the
    /// engine multiplies by all the same); None, said, for a scale that is not finite and positive.
    fn tails(&self, layer: &Layer, n_expert: u64) -> Result<Option<Vec<[f32; 4]>>, Failure> {
        let mut scales = Vec::with_capacity(3);
        for (role, at) in ROLES.iter().zip(layer.roles) {
            if self.entries[at].kind != NVFP4 {
                scales.push(vec![1.0f32; n_expert as usize]);
                continue;
            }
            let name = format!("blk.{}.ffn_{role}_exps.scale", layer.block);
            let entry = self
                .get(&name)
                .ok_or_else(|| Failure(format!("{name} is missing")))?;
            let values: Vec<f32> = self
                .read(entry)?
                .chunks_exact(4)
                .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
                .collect();
            if values.len() as u64 != n_expert {
                return Err(Failure(format!(
                    "{name} has {} values, not {n_expert}",
                    values.len()
                )));
            }
            scales.push(values);
        }
        let tails: Vec<[f32; 4]> = (0..n_expert as usize)
            .map(|expert| [scales[0][expert], scales[1][expert], scales[2][expert], 0.0])
            .collect();
        if tails.iter().any(|tail| {
            tail.iter().any(|value| !value.is_finite())
                || tail[..3].iter().any(|value| *value <= 0.0)
        }) {
            println!(
                "layer {}: a non-finite or non-positive NVFP4 scale",
                layer.ordinal
            );
            return Ok(None);
        }
        Ok(Some(tails))
    }

    /// Every expert of `layer`: gate | up | down [| the NVFP4 scale tail]; None for a bad NVFP4 scale.
    fn blobs(&self, layer: &Layer, n_expert: u64) -> Result<Option<Vec<u8>>, Failure> {
        let tails = if layer.nvfp4 {
            match self.tails(layer, n_expert)? {
                Some(tails) => Some(tails),
                None => return Ok(None),
            }
        } else {
            None
        };
        let parts = layer
            .roles
            .iter()
            .map(|at| self.read(&self.entries[*at]))
            .collect::<Result<Vec<_>, _>>()?;
        let mut chunk = Vec::with_capacity((layer.blob * n_expert) as usize);
        for expert in 0..n_expert as usize {
            for part in &parts {
                let per = part.len() / n_expert as usize;
                chunk.extend_from_slice(&part[expert * per..(expert + 1) * per]);
            }
            if let Some(tails) = &tails {
                chunk.extend(tails[expert].iter().flat_map(|value| value.to_le_bytes()));
            }
        }
        Ok(Some(chunk))
    }

    /// One expert's blob of `layer`, as experts.bin holds it (without the tail when a scale is bad).
    fn blob(&self, layer: &Layer, n_expert: u64, expert: u64) -> Result<Vec<u8>, Failure> {
        let mut blob = Vec::new();
        for at in layer.roles {
            let entry = &self.entries[at];
            let per = entry.bytes / n_expert;
            blob.extend(self.slice(entry, expert * per, per)?);
        }
        if layer.nvfp4
            && let Some(tails) = self.tails(layer, n_expert)?
        {
            blob.extend(
                tails[expert as usize]
                    .iter()
                    .flat_map(|value| value.to_le_bytes()),
            );
        }
        Ok(blob)
    }

    /// hy4-flash's `engram.token_map` (the compressed vocabulary of the Engram lookup), from the first shard that has one.
    fn token_map(&self) -> Result<Option<Vec<i32>>, Failure> {
        for file in &self.files {
            let values = match file.get("hy_v4_flash.engram.token_map") {
                Some(Meta::Array(_, items)) if !items.is_empty() => items
                    .iter()
                    .map(|item| item.integer().map(|value| value as i64 as i32))
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| {
                        Failure("hy_v4_flash.engram.token_map is not a list of integers".to_owned())
                    })?,
                Some(value) => match value.integer() {
                    Some(0) | None => continue,
                    Some(single) => vec![single as i64 as i32],
                },
                None => continue,
            };
            return Ok(Some(values));
        }
        Ok(None)
    }
}

/// What experts.bin is cut from: the shards by name and size, and the hash of native_experts.txt (every per-role file and offset,
/// the formats and the blob sizes).
fn experts_source(model: &Model, text: &str, total: u64) -> Value {
    let shards: Vec<Value> = model
        .paths
        .iter()
        .zip(&model.sizes)
        .map(|(path, size)| json!({"name": file_name(path), "size": size}))
        .collect();
    json!({
        "schema": 1,
        "shards": shards,
        "native_experts_sha256": format!("{:x}", Sha256::digest(text.as_bytes())),
        "bytes": total,
    })
}

fn absolute(path: &Path) -> Result<PathBuf, Failure> {
    if path.is_absolute() {
        Ok(tidy(path))
    } else {
        std::env::current_dir()
            .map(|here| tidy(&here.join(path)))
            .map_err(|error| failed(path, &error))
    }
}

/// Writes the native pack of a model into `options.out`: index.txt, dense.bin (or extra.bin beside a base pack's), conversions.json,
/// tokenizer/, native_experts.txt last (a pack without it is not finished) and, when asked or needed, experts.bin.
pub fn pack(options: Options, checkpoint: Option<Checkpoint>) -> Result<u8, Failure> {
    match run(options, checkpoint) {
        Ok(code) => Ok(code),
        Err(Stop::Refused(why)) => {
            println!("{why}");
            Ok(1)
        }
        Err(Stop::Failed(failure)) => Err(failure),
    }
}

fn run(options: Options, checkpoint: Option<Checkpoint>) -> Step<u8> {
    let src = absolute(&options.gguf)?;
    let out = tidy(&options.out);
    fs::create_dir_all(&out).map_err(|error| failed(&out, &error))?;
    let given_file =
        Gguf::read(&src).map_err(|why| Failure(format!("{}: {why}", file_name(&src))))?;
    let mut model = Model::open(&src)?;
    if let Some(checkpoint) = checkpoint {
        model.add_checkpoint(checkpoint)?;
    }
    if model.paths.len() > 1 {
        let names: Vec<String> = model.paths.iter().map(|path| file_name(path)).collect();
        println!("model shards: {}", names.join(", "));
    }
    let given = model.paths.iter().position(|path| *path == src);
    let source = file_name(&src);
    let layout = expert_layout(&model, given, &source)?;
    let n_expert = layout.n_expert;
    let experts_bin = options.experts_bin
        || layout.layers.iter().any(|layer| {
            layer
                .roles
                .iter()
                .any(|at| model.entries[*at].kind == NVFP4)
        });
    let hadamard = match hadamard_spec(&given_file, &model, &layout) {
        Err(Stop::Refused(why)) => return refuse(format!("prism.hadamard: {why}")),
        other => other?,
    };
    if let Some(spec) = &hadamard {
        let folded = spec
            .lines()
            .filter(|line| line.starts_with("layer "))
            .count();
        let said = |key: &str| given_file.get(key).map(plain).unwrap_or_default();
        println!(
            "prism.hadamard: {folded} layer(s) of Hadamard-folded experts (block {}, {} signs): hadamard.txt, native_experts.txt v5",
            said("prism.hadamard.block_size"),
            said("prism.hadamard.sign_mode")
        );
    }
    let text = layout.text(hadamard.is_some());
    let path = out.join("experts.bin");
    let sidecar = out.join("experts.bin.src.json");
    let sidecar_name = "experts.bin.src.json";
    let want = experts_source(&model, &text, layout.total);
    let mut reuse = fs::metadata(&path).is_ok_and(|found| found.len() == layout.total)
        && read_json(&sidecar).as_ref() == Some(&want);
    if reuse {
        let layers = &layout.layers;
        'check: for layer in [
            &layers[0],
            &layers[layers.len() / 2],
            &layers[layers.len() - 1],
        ] {
            for expert in [0, n_expert - 1] {
                let kept = read_range(&path, layer.offset + expert * layer.blob, layer.blob)
                    .unwrap_or_default();
                if kept != model.blob(layer, n_expert, expert)? {
                    reuse = false;
                    break 'check;
                }
            }
        }
        if !reuse {
            println!(
                "{} matches {sidecar_name} but not this GGUF's expert blobs",
                path.display()
            );
        }
    }
    if path.exists() && !reuse && !experts_bin {
        if sidecar.exists() {
            return refuse(format!(
                "{} was cut from another source than this model ({sidecar_name}): the engine would read it instead of the GGUF.  \
                 Delete it, or rerun with --experts-bin to rewrite it.",
                path.display()
            ));
        }
        println!(
            "warning: {} has no {sidecar_name}, so nothing says it belongs to this model; the engine reads it instead of the GGUF \
             (rerun with --experts-bin to rewrite it)",
            path.display()
        );
    }
    if let Some(base) = &options.base {
        if model
            .entries
            .iter()
            .any(|entry| entry.name != PLE_TABLE && Some(entry.shard) != given)
        {
            return refuse("--base needs a model whose tensors are all in shard 1");
        }
        remove(&out.join("native_experts.txt"))?;
        index_from_base(&given_file, &src, base, &out)?;
    } else {
        index_standalone(&model, &src, &out, options.compat_bf16)?;
    }
    let tokenizer = out.join("tokenizer");
    if !tokenizer.join("vocab.json").exists() || !tokenizer.join("chat_template.jinja").exists() {
        tokenizer::extract(&given_file, &out)?;
    }
    let map = out.join("engram_token_map.bin");
    match model.token_map()? {
        Some(values) => {
            let temporary = out.join("engram_token_map.bin.tmp");
            let bytes: Vec<u8> = values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            write_file(&temporary, &bytes)?;
            rename(&temporary, &map)?;
            println!(
                "engram token map: {} entries -> engram_token_map.bin",
                values.len()
            );
        }
        None => remove(&map)?,
    }
    match &hadamard {
        Some(spec) => {
            let temporary = out.join("hadamard.txt.tmp");
            write_file(&temporary, spec.as_bytes())?;
            rename(&temporary, &out.join("hadamard.txt"))?;
        }
        None => remove(&out.join("hadamard.txt"))?,
    }
    let temporary = out.join("native_experts.txt.tmp");
    write_file(&temporary, text.as_bytes())?;
    rename(&temporary, &out.join("native_experts.txt"))?;
    if options.skip_experts || !experts_bin {
        if path.exists() && !experts_bin {
            println!(
                "note: {}/experts.bin exists; the engine reads it instead of the GGUF",
                out.display()
            );
        }
        return Ok(0);
    }
    if reuse {
        println!("experts.bin was cut from this model's shards ({sidecar_name}); not rewritten");
        return Ok(0);
    }
    remove(&sidecar)?;
    let part = out.join("experts.bin.tmp");
    let progress = out.join("experts.bin.tmp.json");
    let layers = &layout.layers;
    let mut start = 0;
    if part.exists() {
        let done = read_json(&progress)
            .filter(|done| done.get("want") == Some(&want))
            .and_then(|done| done.get("layers").and_then(Value::as_u64));
        if let Some(kept_layers) = done.map(|count| count as usize)
            && 0 < kept_layers
            && kept_layers <= layers.len()
            && fs::metadata(&part).is_ok_and(|found| {
                found.len()
                    >= layers
                        .get(kept_layers)
                        .map_or(layout.total, |layer| layer.offset)
            })
        {
            let layer = &layers[kept_layers - 1];
            if let Some(last) = model.blobs(layer, n_expert)?
                && read_range(&part, layer.offset, n_expert * layer.blob).ok() == Some(last)
            {
                start = kept_layers;
            }
        }
        if start > 0 {
            println!(
                "the earlier packing was interrupted: keeping its first {start} of {} layers and continuing with layer {start}",
                layers.len()
            );
        } else {
            println!(
                "the earlier packing was interrupted and cannot be continued: starting it again"
            );
        }
    }
    let resume_at = layers.get(start).map_or(layout.total, |layer| layer.offset);
    let mut file = if start > 0 {
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&part)
            .map_err(|error| failed(&part, &error))?;
        file.set_len(resume_at)
            .and_then(|()| file.seek(SeekFrom::Start(resume_at)).map(|_| ()))
            .map_err(|error| failed(&part, &error))?;
        file
    } else {
        File::create(&part).map_err(|error| failed(&part, &error))?
    };
    for layer in &layers[start..] {
        let Some(chunk) = model.blobs(layer, n_expert)? else {
            return Ok(1);
        };
        file.write_all(&chunk)
            .and_then(|()| file.sync_all())
            .map_err(|error| failed(&part, &error))?;
        let note = out.join("experts.bin.tmp.json.new");
        let done = json!({"want": want, "layers": layer.ordinal + 1});
        write_file(
            &note,
            strata_helper::json::json_line(&done, true).as_bytes(),
        )?;
        rename(&note, &progress)?;
        if layer.ordinal % 8 == 0 {
            println!(
                "  layer {:2}  {:<8}/{:<7} blob {:8}  at {:.2} GiB",
                layer.ordinal,
                type_name(model.entries[layer.roles[0]].kind),
                type_name(model.entries[layer.roles[2]].kind),
                layer.blob,
                layer.offset as f64 / GIB
            );
        }
    }
    drop(file);
    rename(&part, &path)?;
    remove(&progress)?;
    let temporary = out.join("experts.bin.src.json.tmp");
    write_file(&temporary, (dumps(&want, Some(2), true) + "\n").as_bytes())?;
    rename(&temporary, &sidecar)?;
    println!(
        "experts.bin: {} layers, {:.2} GiB",
        layers.len(),
        layout.total as f64 / GIB
    );
    Ok(0)
}

#[cfg(test)]
mod tests {
    use std::io::Read;

    use flate2::read::GzDecoder;
    use strata_gguf::model::tensor_bytes;

    use super::*;

    /// A model of tensors (name, ggml type, dims) in `paths`' shards, without data: only the layout and the rules read it.
    fn model_of(
        paths: Vec<PathBuf>,
        fields: Vec<(String, Meta)>,
        tensors: Vec<(String, u32, Vec<u64>, usize, u64)>,
    ) -> Model {
        let files = vec![Gguf {
            version: 3,
            alignment: 32,
            fields,
            tensors: Vec::new(),
        }];
        let mut model = Model {
            sizes: vec![0; paths.len()],
            paths,
            files,
            entries: Vec::new(),
            index: HashMap::new(),
            checkpoint: None,
        };
        for (name, kind, dims, shard, start) in tensors {
            let bytes = tensor_bytes(&dims, kind).unwrap_or(0);
            model.put(Entry {
                name,
                dims,
                kind,
                bytes,
                shard,
                source: Source::File(start),
            });
        }
        model
    }

    fn two_layers(gate_up: u32) -> Vec<(String, u32, Vec<u64>, usize, u64)> {
        let mut tensors = Vec::new();
        for layer in 0..2 {
            tensors.push((
                format!("blk.{layer}.ffn_gate_inp.weight"),
                BF16,
                vec![256, 2],
                0,
                0,
            ));
            for role in ROLES {
                let (kind, dims) = if role == "down" {
                    (Q8_0, vec![128, 256, 2])
                } else {
                    (gate_up, vec![256, 128, 2])
                };
                tensors.push((
                    format!("blk.{layer}.ffn_{role}_exps.weight"),
                    kind,
                    dims,
                    0,
                    0,
                ));
            }
        }
        tensors
    }

    fn texts(items: &[&str]) -> Meta {
        Meta::Array(
            8,
            items
                .iter()
                .map(|item| Meta::Text((*item).to_owned()))
                .collect(),
        )
    }

    fn signs(values: &[i32]) -> Meta {
        Meta::Array(5, values.iter().map(|value| Meta::I32(*value)).collect())
    }

    fn hadamard(changes: &[(&str, Meta)]) -> Vec<(String, Meta)> {
        let names: Vec<String> = (0..2)
            .flat_map(|layer| ROLES.map(|role| format!("blk.{layer}.ffn_{role}_exps.weight")))
            .collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let values: Vec<i32> = [1, -1]
            .repeat(64)
            .into_iter()
            .chain([-1, 1].repeat(128))
            .collect();
        let mut fields = vec![
            ("prism.hadamard.version".to_owned(), Meta::U32(1)),
            ("prism.hadamard.block_size".to_owned(), Meta::U32(128)),
            (
                "prism.hadamard.transform".to_owned(),
                Meta::Text("normalized-sylvester-walsh-hadamard".into()),
            ),
            (
                "prism.hadamard.axis".to_owned(),
                Meta::Text("input-last-dimension".into()),
            ),
            (
                "prism.hadamard.sign_mode".to_owned(),
                Meta::Text("explicit".into()),
            ),
            ("prism.hadamard.weight_names".to_owned(), texts(&names)),
            ("prism.hadamard.sign_widths".to_owned(), signs(&[128, 256])),
            ("prism.hadamard.sign_values".to_owned(), signs(&values)),
        ];
        for (key, value) in changes {
            match fields.iter_mut().find(|(name, _)| name == key) {
                Some(field) => field.1 = value.clone(),
                None => fields.push(((*key).to_owned(), value.clone())),
            }
        }
        fields
    }

    fn spec(gate_up: u32, changes: &[(&str, Meta)]) -> Result<Option<String>, String> {
        let model = model_of(
            vec![PathBuf::from("model.gguf")],
            Vec::new(),
            two_layers(gate_up),
        );
        let layout = match expert_layout(&model, Some(0), "model.gguf") {
            Ok(layout) => layout,
            _ => return Err("no layout".to_owned()),
        };
        let meta = Gguf {
            version: 3,
            alignment: 32,
            fields: hadamard(changes),
            tensors: Vec::new(),
        };
        match hadamard_spec(&meta, &model, &layout) {
            Ok(spec) => Ok(spec),
            Err(Stop::Refused(why)) => Err(why),
            Err(Stop::Failed(Failure(why))) => Err(format!("failed: {why}")),
        }
    }

    #[test]
    fn no_hadamard_metadata_no_file() {
        let model = model_of(
            vec![PathBuf::from("model.gguf")],
            Vec::new(),
            two_layers(Q8_0),
        );
        let layout = expert_layout(&model, Some(0), "model.gguf").ok();
        let meta = Gguf {
            version: 3,
            alignment: 32,
            fields: Vec::new(),
            tensors: Vec::new(),
        };
        assert!(matches!(
            layout.map(|layout| hadamard_spec(&meta, &model, &layout)),
            Some(Ok(None))
        ));
    }

    #[test]
    fn explicit_signs_are_written_by_width() {
        let text = spec(Q8_0, &[]).unwrap_or_default().unwrap_or_default();
        let lines: Vec<&str> = text.lines().collect();
        assert!(lines[0].starts_with("# strata hadamard v1"));
        assert_eq!(lines[1], "block 128");
        assert!(lines[2].starts_with("signs 128 1 -1 "));
        assert_eq!(lines[3].split(' ').count(), 2 + 256);
        assert_eq!(&lines[4..], &["layer 0 1 1 1", "layer 1 1 1 1"]);
    }

    #[test]
    fn what_the_engine_cannot_rotate_is_refused() {
        let cases: Vec<(&str, Meta, &str)> = vec![
            (
                "prism.hadamard.transform",
                Meta::Text("dct".into()),
                "unsupported prism.hadamard.transform 'dct'",
            ),
            (
                "prism.hadamard.weight_names",
                texts(&["blk.0.attn_q.weight"]),
                "prism.hadamard folds blk.0.attn_q.weight",
            ),
            (
                "prism.hadamard.inverse_weight_names",
                texts(&["token_embd.weight"]),
                "not supported by this engine: token_embd.weight",
            ),
            (
                "prism.hadamard.weight_names",
                texts(&["blk.0.ffn_gate_exps.weight"]),
                "layer 0: prism.hadamard folds only one of gate/up",
            ),
            ("prism.hadamard.sign_widths", signs(&[256]), "inconsistent"),
            (
                "prism.hadamard.sign_values",
                signs(&[2; 384]),
                "must be +1/-1",
            ),
            (
                "prism.hadamard.block_size",
                Meta::U32(96),
                "invalid prism.hadamard.block_size 96",
            ),
            (
                "prism.hadamard.version",
                Meta::U32(2),
                "unsupported prism.hadamard.version 2",
            ),
        ];
        for (key, value, said) in cases {
            let got = spec(Q8_0, &[(key, value)]);
            assert!(
                got.as_ref().is_err_and(|why| why.contains(said)),
                "{key}: {got:?}"
            );
        }
        let widths = [
            ("prism.hadamard.sign_widths", signs(&[256])),
            ("prism.hadamard.sign_values", signs(&[1; 256])),
        ];
        assert_eq!(
            spec(Q8_0, &widths),
            Err("prism.hadamard has no sign vector for width(s) [128]".to_owned())
        );
        assert_eq!(
            spec(Q2_0, &[]),
            Err(
                "layer 0: a Hadamard-folded Q2_0 expert (the engine's Q2_0 rows cannot rotate)"
                    .to_owned()
            )
        );
    }

    #[test]
    fn hadamard_folded_experts_mark_the_table_v5() {
        let model = model_of(
            vec![PathBuf::from("model.gguf")],
            Vec::new(),
            two_layers(Q8_0),
        );
        let Ok(layout) = expert_layout(&model, Some(0), "model.gguf") else {
            panic!("no layout");
        };
        let plain = layout.text(false);
        let folded = layout.text(true);
        let (head, rows) = folded.split_once('\n').unwrap_or_default();
        assert!(plain.starts_with("# strata native experts v3: layer gu_type"));
        assert!(head.starts_with("# strata native experts v5: layer gu_type"));
        assert!(head.ends_with("absolute offsets in model.gguf, or in the named shard beside it) - v5: Hadamard-folded experts, see hadamard.txt"));
        assert_eq!(Some(rows), plain.split_once('\n').map(|(_, rows)| rows));
    }

    /// The expert table of one of Unsloth's v3.1 sets, from the real tensor directories of tests/fixtures/unsloth_v31 (no weights).
    fn unsloth(set: &str) -> Result<Layout, String> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/unsloth_v31/headers.json.gz");
        let mut text = String::new();
        GzDecoder::new(File::open(path).map_err(|error| error.to_string())?)
            .read_to_string(&mut text)
            .map_err(|error| error.to_string())?;
        let fixture: Value = serde_json::from_str(&text).map_err(|error| error.to_string())?;
        let mut paths = Vec::new();
        let mut tensors = Vec::new();
        for shard in fixture["sets"][set]["shards"]
            .as_array()
            .into_iter()
            .flatten()
        {
            let header = &shard["header"];
            if header.is_null() {
                continue;
            }
            let start = header["data_start"].as_u64().unwrap_or(0);
            for tensor in header["tensors"].as_array().into_iter().flatten() {
                let dims: Vec<u64> = tensor[2]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_u64)
                    .collect();
                tensors.push((
                    tensor[0].as_str().unwrap_or_default().to_owned(),
                    tensor[1].as_u64().unwrap_or(0) as u32,
                    dims,
                    paths.len(),
                    start + tensor[3].as_u64().unwrap_or(0),
                ));
            }
            paths.push(PathBuf::from(shard["name"].as_str().unwrap_or_default()));
        }
        let model = model_of(paths, Vec::new(), tensors);
        match expert_layout(&model, Some(0), "shard.gguf") {
            Ok(layout) => Ok(layout),
            Err(Stop::Refused(why)) => Err(why),
            Err(Stop::Failed(Failure(why))) => Err(format!("failed: {why}")),
        }
    }

    #[test]
    fn unsloth_ud_iq1_s_gate_and_up_must_agree() {
        assert_eq!(
            unsloth("UD-IQ1_S").err(),
            Some("layer 18: gate and up differ in type".to_owned())
        );
    }

    #[test]
    fn unsloth_q5_0_downs_are_packed_with_their_type_id() {
        for (set, q5_0) in [
            ("UD-IQ4_XS", 33),
            ("UD-Q3_K_XL", 20),
            ("UD-IQ2_XS", 1),
            ("UD-Q2_K_XL", 1),
            ("UD-IQ3_XXS", 0),
            ("UD-IQ1_M", 0),
        ] {
            let layout = unsloth(set).unwrap_or_else(|why| panic!("{set}: {why}"));
            assert_eq!(layout.n_expert, 512, "{set}");
            assert_eq!(layout.layers.len(), 48, "{set}");
            let downs = layout
                .lines
                .iter()
                .filter(|line| line.split(' ').nth(2) == Some("6"))
                .count();
            assert_eq!(downs, q5_0, "{set}");
            let total: u64 = layout.layers.iter().map(|layer| layer.blob * 512).sum();
            assert_eq!(layout.total, total, "{set}");
        }
    }

    #[test]
    fn unsloth_a_layer_across_shards_makes_a_v4_table() {
        let layout = unsloth("UD-IQ3_XXS").unwrap_or_else(|why| panic!("{why}"));
        assert!(
            layout
                .text(false)
                .starts_with("# strata native experts v4:")
        );
        let split = layout
            .lines
            .iter()
            .filter(|line| {
                line.rsplit(' ')
                    .next()
                    .is_some_and(|last| last.contains(','))
            })
            .count();
        assert_eq!(split, 1);
    }

    #[test]
    fn forms_and_python_paths() {
        assert_eq!(form_of("blk.12.ffn_gate_inp.weight"), Some(BF16));
        assert_eq!(form_of("ssm_a"), Some(F32));
        assert_eq!(form_of("blk.1.ple_conv1d.weight"), Some(F16));
        assert_eq!(form_of("token_embd.weight"), None);
        assert_eq!(tidy(Path::new("./pack/./x/")), PathBuf::from("pack/x"));
        assert_eq!(tidy(Path::new(".")), PathBuf::from("."));
    }
}
