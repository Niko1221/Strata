use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};
use strata_gguf::model::type_name;
use strata_gguf::scalar_bytes;
use strata_helper::json::{dumps, float};

use crate::Failure;
use crate::files::{failed, read_range, write_file};
use crate::mtp_fetch::{Reader, Trouble};
use crate::values::{int, quoted, repr, round, truthy};

const ARCH: &str = "qwen4exp";
const PREVIEW_ARCHS: [(&str, &str); 1] = [("qwen35moe", "Qwen3.6-35B-A3B")];
const FIRST_READ: u64 = 4 << 20;
const FINGERPRINTS: &str = include_str!("../../../data/gguf_fingerprints.json");

/// A file set setup installs: its family, model and file name prefix.
type Installed = (&'static str, &'static str, &'static str);

/// The file sets setup installs, by ModelScope repository (for `--fingerprints`).
const KNOWN: [(&str, &[Installed]); 4] = [
    (
        "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
        &[
            ("qwen", "Q2_0", "Q2_0/"),
            ("qwen", "IQ2_XS", "IQ2_XS/"),
            ("qwen", "IQ3_XXS", "IQ3_XXS/"),
            ("qwen", "IQ3_S", "IQ3_S/"),
        ],
    ),
    (
        "ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
        &[
            ("swift", "Q2_0", "Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0"),
            ("swift", "IQ2_XS", "Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS"),
            (
                "swift",
                "IQ3_XXS",
                "Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS",
            ),
            ("swift", "IQ3_S", "Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S"),
        ],
    ),
    (
        "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF",
        &[("coder", "IQ1_M", "IQ1_M/")],
    ),
    (
        "unsloth/Qwen3.8-Flash-Next-GGUF",
        &[
            ("unsloth", "UD-IQ4_XS", "UD-IQ4_XS/"),
            ("unsloth", "UD-Q4_K_XL", "UD-Q4_K_XL/"),
            ("unsloth", "UD-Q5_K_XL", "UD-Q5_K_XL/"),
            ("unsloth", "UD-Q6_K_XL", "UD-Q6_K_XL/"),
            ("unsloth", "Q8_0", "Q8_0/"),
        ],
    ),
];

/// The weight groups, in the order a tensor's name is matched against them.
const GROUPS: [&str; 12] = [
    "norms",
    "hyper-connections",
    "routed experts",
    "shared experts",
    "router",
    "n-gram/per-layer embeddings",
    "linear attn/SSM",
    "attention (incl. GDN qkv/gate)",
    "dense FFN",
    "token embedding",
    "output head",
    "MTP / nextn",
];

/// A file whose bytes can be read by ranges, on this computer or at an address, with its size.
struct Source {
    name: String,
    size: u64,
    place: Place,
}

enum Place {
    Path(PathBuf),
    Url(String),
}

impl Source {
    /// Up to `length` bytes at `start`, never past the end.
    fn read(&self, reader: &Reader, start: u64, length: u64) -> Result<Vec<u8>, Failure> {
        let length = length.min(self.size.saturating_sub(start));
        if length == 0 {
            return Ok(Vec::new());
        }
        match &self.place {
            Place::Path(path) => read_range(path, start, length),
            Place::Url(url) => reader
                .get(url, Some((start, start + length - 1)), None)
                .map_err(|why| trouble(url, why)),
        }
    }
}

/// A trouble of the network with `url` as the stop of the run: a host the rule gave up is said in its plain words.
fn trouble(url: &str, trouble: Trouble) -> Failure {
    match trouble {
        Trouble::Net(failure) => Failure(format!(
            "{} {}",
            failure.headline("the model's headers"),
            failure.next_step()
        )),
        Trouble::Other(why) => Failure(format!("{url}: {why}")),
    }
}

/// One tensor of a header: its name, ggml type name, values and the bytes it takes in the file.
#[derive(Debug, Clone, PartialEq)]
struct Tensor {
    name: String,
    kind: String,
    elements: u64,
    bytes: i64,
}

/// A header read in growing pieces: 4 MiB first, then as much again as was read, until what is asked for is there.
struct Buffered<'a> {
    source: &'a Source,
    reader: &'a Reader,
    buffer: Vec<u8>,
    at: usize,
}

impl<'a> Buffered<'a> {
    fn new(source: &'a Source, reader: &'a Reader) -> Result<Self, Failure> {
        Ok(Self {
            buffer: source.read(reader, 0, FIRST_READ)?,
            source,
            reader,
            at: 0,
        })
    }

    fn take(&mut self, count: u64) -> Result<&[u8], Failure> {
        let end = (self.at as u64).saturating_add(count);
        if end > self.source.size {
            return Err(Failure(format!("{}: truncated header", self.source.name)));
        }
        while end > self.buffer.len() as u64 {
            let have = self.buffer.len() as u64;
            let more = self.source.read(self.reader, have, have.max(FIRST_READ))?;
            if more.is_empty() {
                return Err(Failure(format!("{}: truncated header", self.source.name)));
            }
            self.buffer.extend(more);
        }
        let start = self.at;
        self.at = end as usize;
        Ok(&self.buffer[start..self.at])
    }

    fn bytes<const N: usize>(&mut self) -> Result<[u8; N], Failure> {
        let mut out = [0; N];
        out.copy_from_slice(self.take(N as u64)?);
        Ok(out)
    }

    fn u32(&mut self) -> Result<u32, Failure> {
        self.bytes().map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Result<u64, Failure> {
        self.bytes().map(u64::from_le_bytes)
    }

    fn string(&mut self) -> Result<String, Failure> {
        let size = self.u64()?;
        Ok(String::from_utf8_lossy(self.take(size)?).into_owned())
    }

    /// A metadata value of type `kind`, as far as the inspection keeps it (arrays of more than 64 strings and other arrays: none).
    fn value(&mut self, kind: u32) -> Result<Value, Failure> {
        let source = self.source;
        let unknown = |kind: u32| {
            Failure(format!(
                "{}: GGUF metadata has an unknown value type {kind}",
                source.name
            ))
        };
        match kind {
            8 => self.string().map(Value::String),
            9 => {
                let items = self.u32()?;
                let count = self.u64()?;
                match items {
                    8 => {
                        let texts = (0..count)
                            .map(|_| self.string())
                            .collect::<Result<Vec<_>, _>>()?;
                        Ok(if count <= 64 {
                            json!(texts)
                        } else {
                            Value::Null
                        })
                    }
                    9 => Err(Failure("nested GGUF arrays are not supported".to_owned())),
                    _ => {
                        let width = scalar_bytes(items).ok_or_else(|| unknown(items))?;
                        self.take(width.saturating_mul(count))?;
                        Ok(Value::Null)
                    }
                }
            }
            0 => self.bytes().map(|b| json!(u8::from_le_bytes(b))),
            1 => self.bytes().map(|b| json!(i8::from_le_bytes(b))),
            2 => self.bytes().map(|b| json!(u16::from_le_bytes(b))),
            3 => self.bytes().map(|b| json!(i16::from_le_bytes(b))),
            4 => self.u32().map(|v| json!(v)),
            5 => self.bytes().map(|b| json!(i32::from_le_bytes(b))),
            6 => self
                .bytes()
                .map(|b| number(f64::from(f32::from_le_bytes(b)))),
            7 => self.bytes::<1>().map(|b| json!(b[0] != 0)),
            10 => self.u64().map(|v| json!(v)),
            11 => self.bytes().map(|b| json!(i64::from_le_bytes(b))),
            12 => self.bytes().map(|b| number(f64::from_le_bytes(b))),
            _ => Err(unknown(kind)),
        }
    }
}

fn number(value: f64) -> Value {
    serde_json::Number::from_f64(value).map_or(Value::Null, Value::Number)
}

/// Python's floor division.
fn floor_div(a: i128, b: i128) -> i128 {
    let quotient = a / b;
    if a % b != 0 && (a < 0) != (b < 0) {
        quotient - 1
    } else {
        quotient
    }
}

/// The architecture a GGUF names and its tensors, with each tensor's stored bytes taken from the offsets (exact for every type,
/// unknown ones too).
fn read_gguf(source: &Source, reader: &Reader) -> Result<(Value, Vec<Tensor>), Failure> {
    let mut header = Buffered::new(source, reader)?;
    if header.take(4)? != b"GGUF" {
        return Err(Failure(format!("{}: not a GGUF file", source.name)));
    }
    header.u32()?;
    let tensor_count = header.u64()?;
    let key_count = header.u64()?;
    let (mut arch, mut alignment) = (Value::Null, Value::Null);
    for _ in 0..key_count {
        let key = header.string()?;
        let kind = header.u32()?;
        let value = header.value(kind)?;
        match key.as_str() {
            "general.architecture" => arch = value,
            "general.alignment" => alignment = value,
            _ => {}
        }
    }
    let mut tensors = Vec::new();
    let mut offsets = Vec::new();
    for _ in 0..tensor_count {
        let name = header.string()?;
        let dims = header.u32()?;
        let mut elements: u64 = 1;
        for _ in 0..dims {
            elements = elements.saturating_mul(header.u64()?);
        }
        let kind = header.u32()?;
        offsets.push(header.u64()?);
        tensors.push(Tensor {
            name,
            kind: type_name(kind),
            elements,
            bytes: 0,
        });
    }
    let align = if truthy(Some(&alignment)) {
        i128::from(int(Some(&alignment), "general.alignment")?)
    } else {
        32
    };
    if align == 0 {
        return Err(Failure(format!(
            "{}: general.alignment is not usable",
            source.name
        )));
    }
    let data_start = floor_div(header.at as i128 + align - 1, align) * align;
    let mut order: Vec<usize> = (0..tensors.len()).collect();
    order.sort_by_key(|&index| offsets[index]);
    for (place, &index) in order.iter().enumerate() {
        let end = match order.get(place + 1) {
            Some(&next) => i128::from(offsets[next]),
            None => i128::from(source.size) - data_start,
        };
        tensors[index].bytes = i64::try_from(end - i128::from(offsets[index])).unwrap_or(i64::MAX);
    }
    Ok((arch, tensors))
}

/// The weight group of a tensor, by its name.
fn category(name: &str) -> &'static str {
    let name = name.to_lowercase().replace('/', ".");
    let has = |part: &str| name.contains(part);
    let word_end = |part: &str| {
        name.match_indices(part).any(|(at, _)| {
            name[at + part.len()..]
                .chars()
                .next()
                .is_none_or(|next| !(next.is_alphanumeric() || next == '_'))
        })
    };
    let numbered = name.match_indices("experts.").any(|(at, part)| {
        name[at + part.len()..]
            .chars()
            .next()
            .is_some_and(|next| next.is_ascii_digit())
    });
    let tests = [
        has("norm"),
        has("hc_") || has("_hc.") || has("hyper_connection"),
        word_end("_exps") || has(".experts.") || numbered || has("block_sparse_moe.experts"),
        has("_shexp") || has("shared_expert") || has("moe.shared."),
        has("ffn_gate_inp")
            || name.ends_with(".gate.weight")
            || word_end(".router")
            || has("shared_score"),
        has("ngram") || has("per_layer") || has("ple_") || has(".ple."),
        has("ssm_") || has("linear_attn") || has("mamba") || has("conv1d") || has(".gdn."),
        [
            "attn",
            "attention",
            "self_attn",
            "indexer",
            ".q_proj",
            ".k_proj",
            ".v_proj",
            ".o_proj",
        ]
        .iter()
        .any(|part| has(part)),
        has("ffn_") || has(".mlp."),
        has("token_embd") || has("embed_tokens") || has("token_embedding") || has("wte"),
        name.starts_with("output.") || has("lm_head") || has("output_head"),
        has("nextn") || has("mtp"),
    ];
    GROUPS
        .iter()
        .zip(tests)
        .find_map(|(label, matched)| matched.then_some(*label))
        .unwrap_or("other")
}

/// The quantization class of a pace in bits per weight.
fn class(bits: f64) -> &'static str {
    [
        (1.9, "Q1 class"),
        (2.8, "Q2 class"),
        (3.7, "Q3 class"),
        (4.9, "Q4 class"),
        (5.9, "Q5 class"),
        (7.5, "Q6 class"),
        (10.0, "Q8 class"),
        (17.0, "16-bit"),
    ]
    .into_iter()
    .find_map(|(limit, label)| (bits < limit).then_some(label))
    .unwrap_or("32-bit")
}

/// A figure with `decimals` decimals right-aligned in `width`, as Python formats it (`nan` included).
fn fixed(value: f64, decimals: usize, width: usize) -> String {
    let text = if value.is_nan() {
        "nan".to_owned()
    } else {
        format!("{value:.decimals$}")
    };
    format!("{text:>width$}")
}

#[derive(Default)]
struct Group {
    elements: u64,
    bytes: i64,
    kinds: Vec<(String, i64)>,
}

/// The real storage of every weight group of a model: its size, values, bits per weight and the share of each type.
fn summary(title: &str, tensors: &[Tensor]) -> String {
    let mut groups: Vec<(&str, Group)> = Vec::new();
    for tensor in tensors {
        let label = category(&tensor.name);
        let at = match groups.iter().position(|(name, _)| *name == label) {
            Some(at) => at,
            None => {
                groups.push((label, Group::default()));
                groups.len() - 1
            }
        };
        let group = &mut groups[at].1;
        group.elements = group.elements.saturating_add(tensor.elements);
        group.bytes = group.bytes.saturating_add(tensor.bytes);
        match group
            .kinds
            .iter_mut()
            .find(|(kind, _)| *kind == tensor.kind)
        {
            Some((_, bytes)) => *bytes = bytes.saturating_add(tensor.bytes),
            None => group.kinds.push((tensor.kind.clone(), tensor.bytes)),
        }
    }
    let elements: u64 = groups.iter().map(|(_, group)| group.elements).sum();
    let bytes: i64 = groups.iter().map(|(_, group)| group.bytes).sum();
    let mut out = format!("\n=== {title} ===\n");
    out += &format!(
        "total {} GB, {} B weights, {} bits/weight overall\n",
        fixed(bytes as f64 / 1e9, 2, 0),
        fixed(elements as f64 / 1e9, 2, 0),
        fixed(8.0 * bytes as f64 / elements.max(1) as f64, 2, 0)
    );
    out += &format!(
        "{:30} {:>9} {:>8} {:>7}  types (share of bytes)\n",
        "group", "weights", "GB", "bits/w"
    );
    groups.sort_by_key(|(_, group)| std::cmp::Reverse(group.bytes));
    for (label, group) in &mut groups {
        let bits = if group.elements > 0 {
            8.0 * group.bytes as f64 / group.elements as f64
        } else {
            f64::NAN
        };
        group
            .kinds
            .sort_by_key(|(_, bytes)| std::cmp::Reverse(*bytes));
        let kinds: Vec<String> = group
            .kinds
            .iter()
            .map(|(kind, share)| {
                let percent = 100.0 * *share as f64 / group.bytes as f64;
                format!("{kind} {}%", fixed(percent, 0, 0))
            })
            .collect();
        out += &format!(
            "{label:30} {}B {} {}  {}\n",
            fixed(group.elements as f64 / 1e9, 2, 8),
            fixed(group.bytes as f64 / 1e9, 2, 8),
            fixed(bits, 2, 7),
            kinds.join(", ")
        );
    }
    if let Some((_, experts)) = groups.iter().find(|(label, _)| *label == "routed experts")
        && experts.elements > 0
    {
        let bits = 8.0 * experts.bytes as f64 / experts.elements as f64;
        out += &format!(
            "-> routed experts are {} bits/weight ({})\n",
            fixed(bits, 2, 0),
            class(bits)
        );
    }
    out
}

/// What the comparison needs from a model's shards: architecture, tensor count, bytes, routed experts' bytes per quantization type,
/// bits per weight, and the types of each tensor (its layer number left out).
#[derive(Debug, Clone, PartialEq)]
struct Fingerprint {
    arch: Value,
    tensors: u64,
    bytes: i64,
    expert_bytes: BTreeMap<String, i64>,
    experts_bpw: Option<f64>,
    bpw: Option<f64>,
    roles: BTreeMap<String, Vec<String>>,
}

/// A tensor's name without its layer number: `blk.7.ffn_down_exps.weight` -> `blk.N.ffn_down_exps.weight`.
fn role(name: &str) -> String {
    let numbered = name.strip_prefix("blk.").and_then(|rest| {
        let digits = rest.chars().take_while(char::is_ascii_digit).count();
        (digits > 0)
            .then(|| rest[digits..].strip_prefix('.'))
            .flatten()
    });
    numbered.map_or_else(|| name.to_owned(), |rest| format!("blk.N.{rest}"))
}

fn fingerprint(arch: Value, tensors: &[Tensor]) -> Fingerprint {
    let (mut bytes, mut elements, mut expert_elements) = (0i64, 0u64, 0u64);
    let mut expert_bytes: BTreeMap<String, i64> = BTreeMap::new();
    let mut roles: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for tensor in tensors {
        bytes = bytes.saturating_add(tensor.bytes);
        elements = elements.saturating_add(tensor.elements);
        if category(&tensor.name) == "routed experts" {
            *expert_bytes.entry(tensor.kind.clone()).or_default() += tensor.bytes;
            expert_elements = expert_elements.saturating_add(tensor.elements);
        }
        roles
            .entry(role(&tensor.name))
            .or_default()
            .insert(tensor.kind.clone());
    }
    let pace = |bytes: i64, elements: u64| {
        (elements > 0).then(|| round(8.0 * bytes as f64 / elements as f64, 3))
    };
    Fingerprint {
        arch,
        tensors: tensors.len() as u64,
        bytes,
        experts_bpw: pace(expert_bytes.values().sum(), expert_elements),
        expert_bytes,
        bpw: pace(bytes, elements),
        roles: roles
            .into_iter()
            .map(|(role, kinds)| (role, kinds.into_iter().collect()))
            .collect(),
    }
}

/// The fingerprints of the files setup installs, by `family/model`, and every type each tensor has in one of them.
struct Table {
    known: Vec<(String, BTreeMap<String, i64>, i64, u64)>,
    roles: BTreeMap<String, Vec<String>>,
}

fn table(text: &str) -> Result<Table, Failure> {
    let broken = || Failure("data/gguf_fingerprints.json is not a fingerprint table".to_owned());
    let value: Map<String, Value> = serde_json::from_str(text).map_err(|_| broken())?;
    let mut known = Vec::new();
    let mut roles = BTreeMap::new();
    for (key, entry) in &value {
        if key == "_roles" {
            roles = serde_json::from_value(entry.clone()).map_err(|_| broken())?;
        } else if !key.starts_with('_') {
            known.push((
                key.clone(),
                serde_json::from_value(entry["expert_bytes"].clone()).map_err(|_| broken())?,
                entry["bytes"].as_i64().ok_or_else(broken)?,
                entry["tensors"].as_u64().ok_or_else(broken)?,
            ));
        }
    }
    Ok(Table { known, roles })
}

/// Whether Strata runs a model of this fingerprint, and the sentence that says so: `known` (a file setup installs, under any name),
/// `family` (another family Strata runs on its own engine path), `layout` (the routed experts stored as in one: a fine-tune made with
/// the same recipe, untested), `no` (Strata cannot run it) or `untested` (naming the tensors whose types no file Strata runs has).
fn verdict(print: &Fingerprint, table: &Table) -> (&'static str, String) {
    let arch = print.arch.as_str();
    if let Some((_, family)) = PREVIEW_ARCHS.iter().find(|(name, _)| Some(*name) == arch) {
        return (
            "family",
            format!(
                "{family} (architecture {}): Strata runs it on its own engine path in the NVIDIA (CUDA) and AMD (HIP) builds, not yet on \
                 Intel Arc (SYCL); setup installs it with --family qwen36 (Qwen3.6-35B-A3B) or --family ornith (Ornith-1.5-35B-A3B)",
                repr(&print.arch)
            ),
        );
    }
    if arch != Some(ARCH) {
        return (
            "no",
            format!(
                "not Qwen3.8-Flash-Next (architecture {}): Strata runs only that model",
                repr(&print.arch)
            ),
        );
    }
    if let Some((key, ..)) = table.known.iter().find(|(_, experts, bytes, tensors)| {
        *experts == print.expert_bytes && *bytes == print.bytes && *tensors == print.tensors
    }) {
        let (family, model) = key.split_once('/').unwrap_or((key, ""));
        return (
            "known",
            format!(
                "this is setup's --family {family} --model {model} (give its folder with --gguf-dir)"
            ),
        );
    }
    let same: Vec<&str> = table
        .known
        .iter()
        .filter(|(_, experts, ..)| *experts == print.expert_bytes)
        .map(|(key, ..)| key.as_str())
        .collect();
    if !same.is_empty() {
        return (
            "layout",
            format!(
                "the routed experts are stored exactly as in {}, but the file is not one setup knows (a fine-tune with the same \
                 recipe?): it may run as that size; not tested",
                same.join(" / ")
            ),
        );
    }
    let runs: BTreeSet<&str> = table
        .known
        .iter()
        .flat_map(|(_, experts, ..)| experts.keys().map(String::as_str))
        .collect();
    let other: Vec<&str> = print
        .expert_bytes
        .keys()
        .map(String::as_str)
        .filter(|kind| !runs.contains(kind))
        .collect();
    if !other.is_empty() {
        return (
            "no",
            format!(
                "its routed experts use {}, a quantization no file Strata runs uses (Strata's expert kernels cover {})",
                other.join(", "),
                runs.into_iter().collect::<Vec<_>>().join(", ")
            ),
        );
    }
    let new: Vec<String> = print
        .roles
        .iter()
        .filter_map(|(role, kinds)| {
            let seen = table.roles.get(role);
            let unseen: Vec<&str> = kinds
                .iter()
                .map(String::as_str)
                .filter(|kind| seen.is_none_or(|seen| !seen.iter().any(|known| known == kind)))
                .collect();
            (!unseen.is_empty()).then(|| format!("{role} {}", unseen.join("/")))
        })
        .collect();
    let head = format!(
        "its routed experts use only quantizations Strata runs ({}), but this file is not one setup installs: not tested (and setup \
         still refuses the GGUF names it lists as unsupported, such as UD-Q2_K_XL: this is a header reading, not a promise that it runs)",
        print
            .expert_bytes
            .keys()
            .cloned()
            .collect::<Vec<_>>()
            .join(", ")
    );
    if new.is_empty() {
        (
            "untested",
            head + "; every tensor uses a quantization some file Strata runs has for it",
        )
    } else {
        (
            "untested",
            format!(
                "{head}. Stored differently from every file Strata runs: {}",
                new.join(", ")
            ),
        )
    }
}

fn read_headers(sources: &[&Source], reader: &Reader) -> Result<(Value, Vec<Tensor>), Failure> {
    let mut arch = Value::Null;
    let mut tensors = Vec::new();
    for source in sources {
        let (named, found) = read_gguf(source, reader)?;
        if !truthy(Some(&arch)) {
            arch = named;
        }
        tensors.extend(found);
    }
    Ok((arch, tensors))
}

/// Where a repository's files are listed: ModelScope, or Hugging Face at its address (or HF_ENDPOINT's mirror).
#[derive(Clone, Copy)]
enum Hub<'a> {
    ModelScope,
    HuggingFace(&'a str),
}

/// Hugging Face's address: HF_ENDPOINT when it is set.
fn hugging_face() -> String {
    let endpoint = env::var("HF_ENDPOINT").unwrap_or_default();
    if endpoint.is_empty() {
        "https://huggingface.co".to_owned()
    } else {
        endpoint.trim_end_matches('/').to_owned()
    }
}

/// The files of a repository on a hub.
fn hub(hub: Hub<'_>, repo: &str, reader: &Reader) -> Result<Vec<Source>, Failure> {
    let listing = match hub {
        Hub::ModelScope => format!(
            "https://modelscope.cn/api/v1/models/{}/repo/files?Recursive=true",
            escaped(repo)
        ),
        Hub::HuggingFace(base) => format!(
            "{base}/api/models/{}/tree/main?recursive=true",
            escaped(repo)
        ),
    };
    let text = reader
        .get(&listing, None, None)
        .map_err(|why| trouble(&listing, why))?;
    serde_json::from_slice(&text)
        .ok()
        .and_then(|data| listed(hub, repo, &data).transpose())
        .unwrap_or_else(|| Err(Failure(format!("{listing}: not a list of files"))))
}

/// The files a hub's listing `data` names, each at its address; None when it is not a listing.
fn listed(hub: Hub<'_>, repo: &str, data: &Value) -> Result<Option<Vec<Source>>, Failure> {
    let size = |value: Option<&Value>| -> Result<u64, Failure> {
        if truthy(value) {
            Ok(int(value, "a file's size")?.max(0) as u64)
        } else {
            Ok(0)
        }
    };
    let (files, kind, file, path) = match hub {
        Hub::ModelScope => (&data["Data"]["Files"], "Type", "blob", "Path"),
        Hub::HuggingFace(_) => (data, "type", "file", "path"),
    };
    let Some(files) = files.as_array() else {
        return Ok(None);
    };
    let mut out = Vec::new();
    for entry in files.iter().filter(|entry| entry[kind] == file) {
        let name = entry[path].as_str().unwrap_or_default();
        let (bytes, at) = match hub {
            Hub::ModelScope => (
                entry.get("Size"),
                format!(
                    "https://modelscope.cn/models/{}/resolve/master/{}",
                    escaped(repo),
                    escaped(name)
                ),
            ),
            Hub::HuggingFace(base) => {
                let lfs = entry.get("lfs").and_then(|lfs| lfs.get("size"));
                (
                    if truthy(lfs) { lfs } else { entry.get("size") },
                    format!("{base}/{}/resolve/main/{}", escaped(repo), escaped(name)),
                )
            }
        };
        out.push(Source {
            name: name.to_owned(),
            size: size(bytes)?,
            place: Place::Url(at),
        });
    }
    Ok(Some(out))
}

/// `path` with every byte but ASCII letters, digits, `-._~` and `/` written as `%XX`, as `urllib.parse.quote` writes it.
fn escaped(path: &str) -> String {
    path.bytes()
        .map(|byte| {
            if byte.is_ascii_alphanumeric() || b"-._~/".contains(&byte) {
                char::from(byte).to_string()
            } else {
                format!("%{byte:02X}")
            }
        })
        .collect()
}

/// Every file below `folder` whose name and folders do not start with a dot, as `glob("**/*")` lists them.
fn walk(folder: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(folder) else {
        return;
    };
    for entry in entries.flatten() {
        if entry.file_name().to_string_lossy().starts_with('.') {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            walk(&path, out);
        } else if path.is_file() {
            out.push(path);
        }
    }
}

/// The files of a source: `ms:owner/repo`, `hf:owner/repo` (on Hugging Face at `hf`), an http(s) address (that file only), a file,
/// or a folder (every file below it).
fn resolve(spec: &str, hf: &str, reader: &Reader) -> Result<Vec<Source>, Failure> {
    if let Some((kind, repo)) = spec.split_once(':').filter(|(kind, repo)| {
        matches!(*kind, "ms" | "hf")
            && repo.split_once('/').is_some_and(|(owner, name)| {
                !owner.is_empty() && !name.is_empty() && !name.contains(['/', ':'])
            })
    }) {
        let at = if kind == "ms" {
            Hub::ModelScope
        } else {
            Hub::HuggingFace(hf)
        };
        return hub(at, repo, reader);
    }
    if spec.starts_with("http://") || spec.starts_with("https://") {
        return Ok(vec![Source {
            name: spec.rsplit('/').next().unwrap_or(spec).to_owned(),
            size: reader.length(spec).map_err(|why| trouble(spec, why))?,
            place: Place::Url(spec.to_owned()),
        }]);
    }
    let root = Path::new(spec);
    let size = |path: &Path| {
        fs::metadata(path)
            .map(|meta| meta.len())
            .map_err(|error| failed(path, &error))
    };
    if root.is_file() {
        return Ok(vec![Source {
            name: root
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default(),
            size: size(root)?,
            place: Place::Path(root.to_path_buf()),
        }]);
    }
    let mut paths = Vec::new();
    if root.is_dir() {
        walk(root, &mut paths);
    }
    paths.sort_by(|a, b| a.as_os_str().cmp(b.as_os_str()));
    paths
        .into_iter()
        .map(|path| {
            Ok(Source {
                name: path
                    .strip_prefix(root)
                    .unwrap_or(&path)
                    .to_string_lossy()
                    .into_owned(),
                size: size(&path)?,
                place: Place::Path(path),
            })
        })
        .collect()
}

/// The name of the model a file belongs to: its name without `-00001-of-00004` and `.gguf`.
fn variant_of(name: &str) -> &str {
    let bare = name.strip_suffix(".gguf").unwrap_or(name);
    let shard = bare.len().checked_sub(15).and_then(|at| {
        let tail = bare.get(at..)?.as_bytes();
        let digits = |range: std::ops::Range<usize>| tail[range].iter().all(u8::is_ascii_digit);
        (tail[0] == b'-' && digits(1..6) && &tail[6..10] == b"-of-" && digits(10..15)).then_some(at)
    });
    shard.map_or(bare, |at| &bare[..at])
}

/// Whether `name` matches the shell pattern `pattern` (`*`, `?`, `[...]`, `[!...]`), as Python's `fnmatch` decides it (case and
/// separators folded on Windows).
fn matches(name: &str, pattern: &str) -> bool {
    let fold = |text: &str| -> Vec<char> {
        if cfg!(windows) {
            text.to_lowercase().replace('/', "\\").chars().collect()
        } else {
            text.chars().collect()
        }
    };
    fits(&fold(name), &fold(pattern))
}

fn fits(name: &[char], pattern: &[char]) -> bool {
    match pattern.first() {
        None => name.is_empty(),
        Some('*') => (0..=name.len()).any(|skip| fits(&name[skip..], &pattern[1..])),
        Some('?') => !name.is_empty() && fits(&name[1..], &pattern[1..]),
        Some('[') => name.first().is_some_and(|&c| match bracket(pattern, c) {
            Some((end, inside)) => inside && fits(&name[1..], &pattern[end..]),
            None => c == '[' && fits(&name[1..], &pattern[1..]),
        }),
        Some(c) => name.first() == Some(c) && fits(&name[1..], &pattern[1..]),
    }
}

/// The set `[...]` or `[!...]` that opens `pattern`: where it ends and whether `c` is in it; None when it is never closed.
fn bracket(pattern: &[char], c: char) -> Option<(usize, bool)> {
    let negate = pattern.get(1) == Some(&'!');
    let first = if negate { 2 } else { 1 };
    let mut index = first;
    let mut found = false;
    while index < pattern.len() && (pattern[index] != ']' || index == first) {
        let low = pattern[index];
        let high = match (pattern.get(index + 1), pattern.get(index + 2)) {
            (Some('-'), Some(&high)) if high != ']' => {
                index += 2;
                high
            }
            _ => low,
        };
        found |= low <= c && c <= high;
        index += 1;
    }
    (index < pattern.len()).then_some((index + 1, found != negate))
}

fn say(text: &str) {
    let _ = io::stdout().write_all(text.as_bytes());
}

/// Which Strata model the GGUF of `source` (and of the variant `variant`) is and whether Strata runs it, from its headers alone (a few
/// MB a file, by ranges for a remote one): the real storage of every weight group, then the comparison with the files setup installs.
/// Several variants without one chosen: their list. Exit 2: Strata cannot run it.
pub fn run(source: &str, variant: Option<&str>) -> Result<u8, Failure> {
    let reader = Reader::named("strata-inspect");
    let files: Vec<Source> = resolve(source, &hugging_face(), &reader)?
        .into_iter()
        .filter(|file| file.name.ends_with(".gguf") && !file.name.to_lowercase().contains("mmproj"))
        .collect();
    let mut variants: Vec<(String, Vec<&Source>)> = Vec::new();
    for file in &files {
        let name = variant_of(&file.name);
        match variants.iter_mut().find(|(known, _)| known == name) {
            Some((_, shards)) => shards.push(file),
            None => variants.push((name.to_owned(), vec![file])),
        }
    }
    if variants.is_empty() {
        return Err(Failure("no model .gguf files there".to_owned()));
    }
    let mut chosen: Vec<(String, Vec<&Source>)> = variants
        .into_iter()
        .filter(|(name, _)| {
            variant.is_none_or(|wanted| name.contains(wanted) || matches(name, wanted))
        })
        .collect();
    if chosen.len() > 1 {
        chosen.sort_by(|a, b| a.0.cmp(&b.0));
        let mut out = "variants (pass one as the second argument):\n".to_owned();
        for (name, shards) in &chosen {
            let size: u64 = shards.iter().map(|shard| shard.size).sum();
            out += &format!(
                "  {name:70} {} GB  {} file(s)\n",
                fixed(size as f64 / 1e9, 2, 8),
                shards.len()
            );
        }
        say(&out);
        return Ok(0);
    }
    let Some((name, mut shards)) = chosen.pop() else {
        return Err(Failure(format!(
            "no variant matches {}",
            quoted(variant.unwrap_or_default())
        )));
    };
    shards.sort_by(|a, b| a.name.cmp(&b.name));
    let (arch, tensors) = read_headers(&shards, &reader)?;
    say(&summary(&name, &tensors));
    let (kind, sentence) = verdict(&fingerprint(arch, &tensors), &table(FINGERPRINTS)?);
    say(&format!("\nStrata: {sentence}\n"));
    Ok(if kind == "no" { 2 } else { 0 })
}

/// Reads the headers of the files setup installs (from ModelScope) and writes their fingerprint table to `out`.
pub fn fingerprints(out: &Path) -> Result<u8, Failure> {
    let reader = Reader::named("strata-inspect");
    let mut table = Map::new();
    let mut union: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (repo, models) in KNOWN {
        let files = hub(Hub::ModelScope, repo, &reader)?;
        for (family, model, prefix) in models {
            let mut shards: Vec<&Source> = files
                .iter()
                .filter(|file| file.name.starts_with(prefix) && file.name.ends_with(".gguf"))
                .collect();
            shards.sort_by(|a, b| a.name.cmp(&b.name));
            let (arch, tensors) = read_headers(&shards, &reader)?;
            let print = fingerprint(arch, &tensors);
            for (role, kinds) in &print.roles {
                union
                    .entry(role.clone())
                    .or_default()
                    .extend(kinds.iter().cloned());
            }
            let key = format!("{family}/{model}");
            let _ = writeln!(
                io::stderr(),
                "{key}: experts {} bits/weight",
                print.experts_bpw.map_or_else(|| "None".to_owned(), float)
            );
            table.insert(
                key,
                json!({
                    "arch": print.arch,
                    "tensors": print.tensors,
                    "bytes": print.bytes,
                    "expert_bytes": print.expert_bytes,
                    "experts_bpw": print.experts_bpw,
                    "bpw": print.bpw,
                    "files": shards.iter().map(|shard| shard.name.clone()).collect::<Vec<_>>(),
                    "repo": repo,
                }),
            );
        }
    }
    table.insert("_roles".to_owned(), json!(union));
    write_file(out, (dumps(&table, Some(1), true) + "\n").as_bytes())?;
    Ok(0)
}

#[cfg(test)]
mod tests {
    use strata_gguf::model::{Meta, Writer};

    use super::*;
    use crate::mirror::{self, Reply};

    fn print(table: &Table, key: &str) -> Fingerprint {
        let value: Map<String, Value> = serde_json::from_str(FINGERPRINTS).unwrap();
        let entry = &value[key];
        let (_, expert_bytes, bytes, tensors) = table
            .known
            .iter()
            .find(|(name, ..)| name == key)
            .unwrap()
            .clone();
        Fingerprint {
            arch: entry["arch"].clone(),
            tensors,
            bytes,
            expert_bytes,
            experts_bpw: entry["experts_bpw"].as_f64(),
            bpw: entry["bpw"].as_f64(),
            roles: BTreeMap::new(),
        }
    }

    #[test]
    fn every_installed_file_is_known() {
        let table = table(FINGERPRINTS).ok().unwrap();
        assert!(table.known.len() > 20);
        for (key, ..) in &table.known {
            let (kind, sentence) = verdict(&print(&table, key), &table);
            let (family, model) = key.split_once('/').unwrap();
            assert_eq!(kind, "known", "{key}");
            assert!(
                sentence.contains(&format!("--family {family} --model {model}")),
                "{sentence}"
            );
        }
    }

    #[test]
    fn the_other_verdicts() {
        let table = table(FINGERPRINTS).ok().unwrap();
        let mut same = print(&table, "qwen/Q2_0");
        same.bytes += 1234;
        let (kind, sentence) = verdict(&same, &table);
        assert_eq!(kind, "layout");
        assert!(sentence.contains("qwen/Q2_0"));
        let mut other = print(&table, "qwen/Q2_0");
        other.arch = json!("qwen3moe");
        assert_eq!(
            verdict(&other, &table).1,
            "not Qwen3.8-Flash-Next (architecture 'qwen3moe'): Strata runs only that model"
        );
        other.arch = Value::Null;
        assert!(verdict(&other, &table).1.contains("(architecture None)"));
        other.arch = json!("qwen35moe");
        let (kind, sentence) = verdict(&other, &table);
        assert_eq!(kind, "family");
        assert!(
            sentence.starts_with("Qwen3.6-35B-A3B (architecture 'qwen35moe')")
                && sentence.contains("--family qwen36")
        );
        let mut kernel = print(&table, "qwen/IQ3_S");
        kernel.expert_bytes = BTreeMap::from([("IQ1_S".to_owned(), 30_000_000_000)]);
        let (kind, sentence) = verdict(&kernel, &table);
        assert_eq!(kind, "no");
        assert!(
            sentence.starts_with(
                "its routed experts use IQ1_S, a quantization no file Strata runs uses"
            )
        );
        let mut untested = print(&table, "qwen/IQ3_XXS");
        untested.expert_bytes = BTreeMap::from([
            ("IQ2_XS".to_owned(), 1),
            ("IQ3_XXS".to_owned(), 2),
            ("IQ4_NL".to_owned(), 3),
        ]);
        untested.roles = BTreeMap::from([
            ("output.weight".to_owned(), vec!["Q4_K".to_owned()]),
            ("token_embd.weight".to_owned(), vec!["Q3_K".to_owned()]),
        ]);
        let (kind, sentence) = verdict(&untested, &table);
        assert_eq!(kind, "untested");
        assert!(sentence.contains("(IQ2_XS, IQ3_XXS, IQ4_NL)"));
        assert!(
            sentence
                .ends_with("Stored differently from every file Strata runs: output.weight Q4_K"),
            "{sentence}"
        );
        untested.roles.remove("output.weight");
        assert!(
            verdict(&untested, &table)
                .1
                .ends_with("; every tensor uses a quantization some file Strata runs has for it")
        );
    }

    #[test]
    fn names_groups_roles_and_variants() {
        assert_eq!(category("blk.3.ffn_down_exps.weight"), "routed experts");
        assert_eq!(category("blk.3.ffn_down_exps2.weight"), "dense FFN");
        assert_eq!(
            category("model.layers.1.mlp.experts.12.down_proj.weight"),
            "routed experts"
        );
        assert_eq!(category("blk.0.attn_norm.weight"), "norms");
        assert_eq!(category("blk.0.ffn_gate_inp.weight"), "router");
        assert_eq!(category("model/layers/0/mlp/gate.weight"), "router");
        assert_eq!(category("model.router.x"), "router");
        assert_eq!(category("model.routerx"), "other");
        assert_eq!(category("output.weight"), "output head");
        assert_eq!(category("blk.40.nextn.eh_proj.weight"), "MTP / nextn");
        assert_eq!(category("token_embd.weight"), "token embedding");
        assert_eq!(
            role("blk.17.ffn_up_exps.weight"),
            "blk.N.ffn_up_exps.weight"
        );
        assert_eq!(role("blk.x.ffn"), "blk.x.ffn");
        assert_eq!(
            variant_of("IQ3_S/Q-IQ3_S-00001-of-00002.gguf"),
            "IQ3_S/Q-IQ3_S"
        );
        assert_eq!(variant_of("m.gguf"), "m");
        assert_eq!(variant_of("m-1-of-2.gguf"), "m-1-of-2");
        assert!(matches("UD-Q4_K_XL/x", "UD-Q4_*"));
        assert!(matches("a[b", "a[b"));
        assert!(matches("q2", "q[0-9]") && !matches("q2", "q[!0-9]"));
        assert_eq!(class(2.25), "Q2 class");
        assert_eq!(class(40.0), "32-bit");
        assert_eq!(fixed(f64::NAN, 2, 7), "    nan");
        assert_eq!(floor_div(5, -4), -2);
    }

    fn model(path: &Path, tensors: &[(&str, Vec<u64>, u32)]) {
        let mut writer = Writer::new("qwen4exp");
        writer.field("general.name", Meta::Text("tiny".into()));
        writer.field(
            "tokenizer.ggml.tokens",
            Meta::Array(8, (0..70).map(|i| Meta::Text(format!("t{i}"))).collect()),
        );
        writer.field("general.scores", Meta::Array(6, vec![Meta::F32(0.5); 3]));
        for (name, dims, kind) in tensors {
            writer.tensor(name, dims.clone(), *kind).unwrap();
        }
        let mut output = writer.create(path).unwrap();
        for (_, dims, kind) in tensors {
            let bytes = strata_gguf::model::tensor_bytes(dims, *kind).unwrap();
            output.write(&vec![1; bytes as usize]).unwrap();
            output.end().unwrap();
        }
        output.finish().unwrap();
    }

    #[test]
    fn a_local_model_is_summed_up_from_its_headers() {
        let folder = tempfile::tempdir().unwrap();
        let shards = folder.path().join("m");
        fs::create_dir(&shards).unwrap();
        model(
            &shards.join("tiny-00001-of-00002.gguf"),
            &[
                ("token_embd.weight", vec![64, 8], 8),
                ("blk.0.attn_norm.weight", vec![64], 0),
            ],
        );
        model(
            &shards.join("tiny-00002-of-00002.gguf"),
            &[
                ("blk.0.ffn_down_exps.weight", vec![256, 4, 2], 42),
                ("output.weight", vec![64, 8], 1),
            ],
        );
        fs::write(shards.join(".hidden.gguf"), b"not read").unwrap();
        let reader = Reader::quick();
        let files = resolve(&shards.to_string_lossy(), "", &reader)
            .ok()
            .unwrap();
        assert_eq!(
            files
                .iter()
                .map(|file| file.name.as_str())
                .collect::<Vec<_>>(),
            ["tiny-00001-of-00002.gguf", "tiny-00002-of-00002.gguf"]
        );
        let (arch, tensors) = read_headers(&files.iter().collect::<Vec<_>>(), &reader)
            .ok()
            .unwrap();
        assert_eq!(arch, json!("qwen4exp"));
        assert_eq!(tensors[0].bytes, 64 * 8 / 32 * 34);
        assert_eq!(tensors[2].kind, "Q2_0");
        let text = summary("tiny", &tensors);
        assert!(
            text.starts_with("\n=== tiny ===\ntotal 0.00 GB, 0.00 B weights, "),
            "{text}"
        );
        assert!(
            text.contains("routed experts                     0.00B     0.00    2.25  Q2_0 100%\n"),
            "{text}"
        );
        assert!(
            text.ends_with("-> routed experts are 2.25 bits/weight (Q2 class)\n"),
            "{text}"
        );
        let print = fingerprint(arch, &tensors);
        assert_eq!(
            print.expert_bytes,
            BTreeMap::from([("Q2_0".to_owned(), 576)])
        );
        assert_eq!(print.roles["blk.N.ffn_down_exps.weight"], ["Q2_0"]);
        let (kind, sentence) = verdict(&print, &table(FINGERPRINTS).ok().unwrap());
        assert_eq!(kind, "untested");
        assert!(sentence.contains("Strata runs (Q2_0)"), "{sentence}");
        assert!(
            sentence.ends_with("Strata runs: blk.N.attn_norm.weight F32, output.weight F16"),
            "{sentence}"
        );
        let broken = folder.path().join("broken.gguf");
        fs::write(&broken, b"GGUF\x03\x00\x00\x00").unwrap();
        let source = &resolve(&broken.to_string_lossy(), "", &reader)
            .ok()
            .unwrap()[0];
        assert_eq!(
            read_gguf(source, &reader)
                .err()
                .map(|Failure(why)| why)
                .as_deref(),
            Some("broken.gguf: truncated header")
        );
    }

    #[test]
    fn a_hub_lists_its_files_and_its_headers_are_read_by_ranges() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("x.gguf");
        model(&path, &[("blk.0.ffn_up_exps.weight", vec![256, 2], 42)]);
        let data = fs::read(&path).unwrap();
        let size = data.len();
        let served = mirror::serve(move |asked, _| {
            if asked.path.starts_with("/api/models/") {
                let listing = json!([
                    {"type": "file", "path": "x.gguf", "size": 1, "lfs": {"size": size}},
                    {"type": "directory", "path": "d"},
                    {"type": "file", "path": "x-mmproj.gguf", "size": 5},
                ]);
                Reply::Answer(200, Vec::new(), listing.to_string().into_bytes())
            } else if asked.head {
                Reply::Answer(200, Vec::new(), data.clone())
            } else {
                mirror::file(&data, asked.range)
            }
        });
        let reader = Reader::quick();
        let base = served.base.clone();
        let listed = resolve("hf:o/r", &base, &reader).ok().unwrap();
        assert_eq!(
            listed
                .iter()
                .map(|file| (file.name.as_str(), file.size))
                .collect::<Vec<_>>(),
            [("x.gguf", size as u64), ("x-mmproj.gguf", 5)]
        );
        let (_, tensors) = read_headers(&[&listed[0]], &reader).ok().unwrap();
        assert_eq!(tensors[0].bytes, 160);
        let url = format!("{base}/o/r/resolve/main/x.gguf");
        assert!(matches!(&listed[0].place, Place::Url(at) if *at == url));
        assert!(
            served
                .asked()
                .iter()
                .any(|asked| asked.range == Some((0, size as u64 - 1)))
        );
        let one = resolve(&url, "", &reader).ok().unwrap();
        assert_eq!((one[0].name.as_str(), one[0].size), ("x.gguf", size as u64));
    }

    #[test]
    fn a_model_scope_listing_names_its_blobs() {
        let data = json!({"Data": {"Files": [
            {"Type": "tree", "Path": "Q2_0"},
            {"Type": "blob", "Path": "Q2_0/a b+c.gguf", "Size": 12},
            {"Type": "blob", "Path": "README.md", "Size": null},
        ]}});
        let files = listed(Hub::ModelScope, "o/r", &data).ok().unwrap().unwrap();
        let sizes: Vec<(&str, u64)> = files
            .iter()
            .map(|file| (file.name.as_str(), file.size))
            .collect();
        assert_eq!(sizes, [("Q2_0/a b+c.gguf", 12), ("README.md", 0)]);
        assert!(
            matches!(&files[0].place, Place::Url(at) if at == "https://modelscope.cn/models/o/r/resolve/master/Q2_0/a%20b%2Bc.gguf")
        );
        assert!(
            listed(Hub::ModelScope, "o/r", &json!([]))
                .ok()
                .unwrap()
                .is_none()
        );
        assert!(
            listed(Hub::HuggingFace("x"), "o/r", &json!({}))
                .ok()
                .unwrap()
                .is_none()
        );
    }
}
