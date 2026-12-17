use std::fs;
use std::path::Path;

use serde_json::Value;
use strata_gguf::model::{Gguf, Meta, Writer, type_name};
use strata_helper::json::float;

use crate::Failure;
use crate::files::{absolute, failed, read_range, remove, rename, with_suffix, write_file};
use crate::quants::{BF16, F32, Q4_K};
use crate::qwen4_meta::{equal, kinds, repr};
use crate::qwen4_mtp::{Head, f32_bytes, finite};
use crate::runtime::write_dense;
use crate::strata::{Strata, Tensor, manifest, sections};
use crate::values::{int, truthy, tuple};

/// gate + up + down of one expert of the compiled shape in Q4_K (512 rows of 2048 values; down 2048 rows of 512: the same bytes).
const METAL_BLOB: u64 = 3 * 512 * (2048 / 256) * 144;
const ROUTED: [&str; 2] = [
    "mtp.layers.0.mlp.experts.gate_up_proj",
    "mtp.layers.0.mlp.experts.down_proj",
];

/// A tensor of a GGUF to write: its name, dims (ne0 first), ggml type and how its bytes are made.
pub struct Planned<'a> {
    pub name: String,
    pub dims: Vec<u64>,
    pub kind: u32,
    pub bytes: Box<dyn Fn() -> Result<Vec<u8>, Failure> + 'a>,
}

/// The dims of a tensor of numpy `shape`, ne0 first.
pub fn reversed(shape: &[u64]) -> Vec<u64> {
    shape.iter().rev().copied().collect()
}

/// Writes the GGUF of `writer` and `planned` at `out` through `<out>.part`, which becomes `out` once whole; how many tensors.
pub fn write_gguf(mut writer: Writer, planned: &[Planned], out: &Path) -> Result<usize, Failure> {
    let refuse = |why: strata_gguf::GgufError| Failure(why.to_string());
    for tensor in planned {
        writer
            .tensor(&tensor.name, tensor.dims.clone(), tensor.kind)
            .map_err(refuse)?;
    }
    let part = with_suffix(out, ".part");
    let mut output = writer.create(&part).map_err(refuse)?;
    let mut written = planned.iter().try_for_each(|tensor| {
        let bytes = (tensor.bytes)()?;
        output
            .write(&bytes)
            .and_then(|()| output.end())
            .map_err(|error| failed(&part, &error))
    });
    if written.is_ok() {
        written = output.finish().map_err(|error| failed(&part, &error));
    }
    if let Err(why) = written {
        remove(&part)?;
        return Err(why);
    }
    rename(&part, out)?;
    Ok(planned.len())
}

/// A JSON value as Python's `str()` writes it.
fn python_str(value: Option<&Value>) -> String {
    match value {
        None => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(Value::Null) => "None".to_owned(),
        Some(Value::Bool(flag)) => if *flag { "True" } else { "False" }.to_owned(),
        Some(Value::Number(number)) => match number.as_i64() {
            Some(whole) => whole.to_string(),
            None => float(number.as_f64().unwrap_or_default()),
        },
        Some(other) => other.to_string(),
    }
}

fn path_text(path: &Path) -> Result<String, Failure> {
    Ok(absolute(path)?.to_string_lossy().into_owned())
}

/// The engine pack of a converted .strata GGUF made to pass the engine's layout check. By default (the Mac Metal path) each
/// layer's expert blob is set to the compiled Q4_K shape, the layers contiguous; with `q4s`, native_experts.txt v6 is written from
/// section 3 of `strata`, one `sk` line per expert, for the main engine.
pub fn pack_fix(pack: &Path, q4s: Option<&Path>, experts: u64) -> Result<u8, Failure> {
    match q4s {
        Some(strata) => {
            let entries = directory(strata, experts)?;
            let layers = entries.len() as u64 / experts;
            let mut text = format!("# strata native experts v6 (n_expert {experts})\n");
            for line in &entries {
                text.push_str(line);
            }
            fs::create_dir_all(pack).map_err(|error| failed(pack, &error))?;
            let target = pack.join("native_experts.txt");
            let part = pack.join("native_experts.txt.part");
            write_file(&part, text.as_bytes())?;
            rename(&part, &target)?;
            println!(
                "native_experts.txt: v6 Q4S {layers} layers x {experts} experts ({} entries)",
                entries.len()
            );
        }
        None => {
            let folder = pack.to_string_lossy();
            let path = Path::new(folder.trim_end_matches(['/', '\\'])).join("native_experts.txt");
            let text = fs::read_to_string(&path)
                .map_err(|error| failed(&path, &error))?
                .replace("\r\n", "\n")
                .replace('\r', "\n");
            let mut fixed = 0;
            let lines: Vec<String> = text
                .split('\n')
                .map(|line| {
                    if line.is_empty() || line.starts_with('#') {
                        return Ok(line.to_owned());
                    }
                    let mut fields: Vec<String> =
                        line.split_whitespace().map(str::to_owned).collect();
                    let layer: i64 = fields
                        .first()
                        .and_then(|field| field.parse().ok())
                        .ok_or_else(|| {
                            Failure(format!("{}: not a layer line: {line}", path.display()))
                        })?;
                    if fields.len() < 5 {
                        return Err(Failure(format!("{}: a short line: {line}", path.display())));
                    }
                    fields[3] = (layer * 256 * METAL_BLOB as i64).to_string();
                    fields[4] = METAL_BLOB.to_string();
                    fixed += 1;
                    Ok(fields.join(" "))
                })
                .collect::<Result<_, Failure>>()?;
            write_file(&path, lines.join("\n").as_bytes())?;
            println!("native_experts.txt: {fixed} layers set to blob {METAL_BLOB}");
        }
    }
    Ok(0)
}

/// The active entries of a .strata file's expert directory (section 3, 32 bytes each, trailing zero entries the padding) as
/// native_experts.txt v6 lines: layer, expert, gate/up code, down code, down offset and body bytes.
fn directory(strata: &Path, experts: u64) -> Result<Vec<String>, Failure> {
    let found = sections(strata)?;
    if found.len() <= 3 {
        return Err(Failure(format!(
            ".strata file has no Section 3 (nsec={}): {}",
            found.len(),
            strata.display()
        )));
    }
    let (offset, length) = found[3];
    if length < 32 {
        return Err(Failure(format!(
            ".strata Section 3 missing or empty: {}",
            strata.display()
        )));
    }
    let raw = read_range(strata, offset, length)
        .map_err(|_| Failure(format!(".strata Section 3 truncated: {}", strata.display())))?;
    let mut entries = Vec::new();
    let mut padding = false;
    for (i, entry) in raw.chunks_exact(32).enumerate() {
        let id = u16::from_le_bytes([entry[0], entry[1]]);
        let (gu, dn) = (entry[2], entry[3]);
        let word = |at: usize| {
            u32::from_le_bytes([entry[at], entry[at + 1], entry[at + 2], entry[at + 3]])
        };
        let (body, dn_off) = (word(16), word(20));
        if gu == 0 && dn == 0 && body == 0 {
            padding = true;
            continue;
        }
        if padding {
            return Err(Failure(format!(
                "unexpected non-zero Section 3 entry after padding at index {i}"
            )));
        }
        if !(1..=8).contains(&gu) || !(1..=8).contains(&dn) {
            return Err(Failure(format!(
                "Section 3 entry {i}: invalid S_K codes gu={gu} dn={dn}"
            )));
        }
        if body == 0 || dn_off >= body {
            return Err(Failure(format!(
                "Section 3 entry {i}: invalid sizes body_bytes={body} dn_off={dn_off}"
            )));
        }
        let (layer, expert) = (i as u64 / experts, i as u64 % experts);
        if u64::from(id) != expert {
            return Err(Failure(format!(
                "Section 3 entry {i}: expert id {id} != expected {expert}"
            )));
        }
        entries.push(format!("sk {layer} {expert} {gu} {dn} {dn_off} {body} 0\n"));
    }
    if entries.is_empty() || !(entries.len() as u64).is_multiple_of(experts) {
        return Err(Failure(format!(
            "Section 3 active entry count ({}) is not a positive multiple of {experts}",
            entries.len()
        )));
    }
    Ok(entries)
}

/// The GGUF the Metal engine's draft layer reads from MTP.strata (mtp-q2_0.gguf's names and layout): the trunk copied with the
/// GGUF's dimension order (BF16 kept, the rest and the BF16 layer norms as F32), the routed experts left in the .strata (key
/// qwen4exp.strata_experts) behind two placeholder tensors.
pub fn mtp_gguf(path: &Path, out: &Path, json: Option<&Path>) -> Result<u8, Failure> {
    let strata = Strata::open(path, json)?;
    let mut writer = Writer::new("qwen4exp");
    writer.align(16384);
    writer.field("general.alignment", Meta::U32(16384));
    writer.field("qwen4exp.strata_experts", Meta::Text(path_text(path)?));
    writer.field(
        "qwen4exp.mtp_tag",
        Meta::Text(python_str(strata.manifest.get("tag"))),
    );
    let strata = &strata;
    let mut planned: Vec<Planned> = strata
        .tensors()
        .iter()
        .filter(|tensor| tensor.name.starts_with("mtp."))
        .map(|tensor| {
            let raw = tensor.format == "BF16" && !tensor.name.contains("layernorm");
            Planned {
                name: tensor.name.clone(),
                dims: reversed(&tensor.shape),
                kind: if raw { BF16 } else { F32 },
                bytes: if raw {
                    Box::new(move || bf16_raw(strata, tensor))
                } else {
                    Box::new(move || Ok(f32_bytes(&strata.get(tensor)?)))
                },
            }
        })
        .collect();
    planned.extend(ROUTED.iter().map(|name| Planned {
        name: (*name).to_owned(),
        dims: vec![256, 1, 1],
        kind: Q4_K,
        bytes: Box::new(|| Ok(vec![0; 144])),
    }));
    let count = write_gguf(writer, &planned, out)?;
    println!("wrote {}: {count} tensors", out.display());
    Ok(0)
}

/// The stored bytes of a BF16 tensor, which must hold its shape.
fn bf16_raw(strata: &Strata, tensor: &Tensor) -> Result<Vec<u8>, Failure> {
    let raw = strata.raw(tensor)?;
    let count: u64 = tensor.shape.iter().product();
    if raw.len() as u64 != 2 * count {
        return Err(Failure(format!(
            "{}: {} bytes are not BF16 of shape {}",
            tensor.name,
            raw.len(),
            tuple(&tensor.shape)
        )));
    }
    Ok(raw)
}

/// The main engine's draft-layer runtime from MTP.strata: dense.bin and dense.txt (Q8_0 projections, BF16 mixers, router and gate,
/// F32 RMSNorm weights moved by `offset` from the zero-centred ones stored), and experts.txt pointing at the .strata, whose
/// sections 3 and 4 hold the routed experts (no experts.bin).
pub fn mtp_runtime(
    path: &Path,
    out: &Path,
    json: Option<&Path>,
    offset: f64,
) -> Result<u8, Failure> {
    let strata_file = absolute(path)?;
    let strata = Strata::open(&strata_file, json)?;
    let shape = |key: &str| -> Result<&[u64], Failure> {
        strata
            .tensor(key)
            .map(|tensor| tensor.shape.as_slice())
            .ok_or_else(|| Failure(format!("missing required MTP.strata tensor: {key}")))
    };
    let first = |key: &str| -> Result<u64, Failure> {
        shape(key)?
            .first()
            .copied()
            .ok_or_else(|| Failure(format!("{key}: a tensor without dimensions")))
    };
    let load = |key: &str, expected: Option<&[u64]>| -> Result<(Vec<u64>, Vec<f32>), Failure> {
        let tensor = strata
            .tensor(key)
            .ok_or_else(|| Failure(format!("missing required MTP.strata tensor: {key}")))?;
        let values = strata.get(tensor)?;
        finite(key, &values)?;
        match expected {
            Some(expected) if expected != tensor.shape.as_slice() => {
                if expected.iter().product::<u64>() == values.len() as u64 {
                    Ok((expected.to_vec(), values))
                } else {
                    Err(Failure(format!(
                        "{key}: shape {} != expected {}",
                        tuple(&tensor.shape),
                        tuple(expected)
                    )))
                }
            }
            _ => Ok((tensor.shape.clone(), values)),
        }
    };
    let (fc_shape, fc_embedding) = load("mtp.fc_embedding.weight", None)?;
    let n = match fc_shape[..] {
        [rows, cols] if rows == cols => rows,
        _ => {
            return Err(Failure(format!(
                "mtp.fc_embedding.weight: expected square [N, N], got {}",
                tuple(&fc_shape)
            )));
        }
    };
    let head = Head::read(
        n,
        shape("mtp.pre_fc_norm_hidden.weight")?.iter().product(),
        &first,
        &|key| strata.tensor(key).is_some(),
    )?;
    let manifest = &strata.manifest;
    let config = [manifest.get("config"), manifest.get("model_config")]
        .into_iter()
        .find(|config| truthy(*config))
        .flatten();
    let width = config.and_then(|config| config.get("moe_intermediate_size"));
    let ff = if truthy(width) {
        int(width, "config: moe_intermediate_size")?
    } else if truthy(manifest.get("n_ff")) {
        int(manifest.get("n_ff"), "n_ff")?
    } else {
        first("mtp.layers.0.mlp.shared_expert.gate_proj.weight")? as i64
    };
    fs::create_dir_all(out).map_err(|error| failed(out, &error))?;
    let entries = head.dense(&fc_embedding, offset as f32, &|key, shape| {
        load(key, Some(shape)).map(|(_, values)| values)
    })?;
    let (dense_bytes, dense_tensors) = write_dense(out, &entries)?;
    let strata_file = strata_file.to_string_lossy();
    write_file(
        &out.join("experts.txt"),
        format!(
            "format q4s\nn_expert {}\nn_embd {n}\nn_ff {ff}\nstrata_file {strata_file}\n",
            head.ne
        )
        .as_bytes(),
    )?;
    println!(
        "wrote {}: dense.bin {dense_bytes} B ({dense_tensors} tensors), experts.txt format=q4s -> {strata_file}",
        out.display()
    );
    Ok(0)
}

/// How a vision tensor's bytes are made from the stored BF16 one.
enum Vision {
    Bf16,
    F32,
    /// F32 of one index of the third axis (the patch embedding's two time steps).
    Step(u64),
}

/// The mmproj GGUF `strata-vision --mmproj` reads (qwen3vl_merger layout) from Vision.strata, the 27-layer vision tower stored as
/// plain BF16 tensors with Hugging Face names; `template`, another mmproj, is compared with the result key by key and tensor by
/// tensor.
pub fn vision_gguf(
    path: &Path,
    out: &Path,
    json: Option<&Path>,
    template: Option<&Path>,
) -> Result<u8, Failure> {
    let found = sections(path)?;
    let man = manifest(path, &found, json)?;
    let vc = &man["vision_config"];
    let number =
        |key: &str| int(vc.get(key), &format!("vision_config: {key}")).map(|value| value as u64);
    let depth = number("depth")?;
    if man.get("shard_role").and_then(Value::as_str) != Some("vision_encoder") || depth != 27 {
        return Err(Failure("not the Qwen4 vision tower".to_owned()));
    }
    let base = found
        .get(3)
        .map(|(offset, _)| *offset)
        .ok_or_else(|| Failure(format!("{}: no section 3", path.display())))?;
    let listed: Vec<&Value> = man["tensors"]
        .as_array()
        .map(|items| items.iter().collect())
        .unwrap_or_default();
    let stored = |name: &str| -> Result<(Vec<u64>, u64), Failure> {
        let entry = listed
            .iter()
            .rev()
            .find(|entry| entry["name"].as_str() == Some(name))
            .ok_or_else(|| Failure(format!("no tensor {name}")))?;
        if entry["dtype"].as_str() != Some("BF16") {
            return Err(Failure(format!("{name}: not BF16")));
        }
        let shape = entry["shape"]
            .as_array()
            .map(|dims| {
                dims.iter()
                    .map(|dim| int(Some(dim), name).map(|dim| dim as u64))
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?
            .unwrap_or_default();
        Ok((shape, base + int(entry.get("offset"), name)? as u64))
    };
    let (width, heads) = (number("hidden_size")?, number("num_heads")?);
    let (ff, projection) = (number("intermediate_size")?, number("out_hidden_size")?);
    let (patch, merge) = (number("patch_size")?, number("spatial_merge_size")?);
    let image = ((number("num_position_embeddings")? as f64)
        .sqrt()
        .round_ties_even() as u64)
        * patch;
    let deepstack: Vec<f64> = vc["deepstack_visual_indexes"]
        .as_array()
        .map(|items| items.iter().filter_map(Value::as_f64).collect())
        .unwrap_or_default();
    let mut writer = Writer::new("clip");
    let floats =
        |values: &[f32]| Meta::Array(6, values.iter().map(|value| Meta::F32(*value)).collect());
    for (key, value) in [
        ("general.type", Meta::Text("mmproj".to_owned())),
        ("general.sampling.top_k", Meta::I32(20)),
        ("general.sampling.top_p", Meta::F32(0.95)),
        ("general.sampling.temp", Meta::F32(1.0)),
        (
            "general.name",
            Meta::Text("Qwen4-35B-A3B-Vision".to_owned()),
        ),
        ("general.size_label", Meta::Text("447M".to_owned())),
        ("general.license", Meta::Text("apache-2.0".to_owned())),
        ("general.file_type", Meta::U32(32)),
        ("clip.has_vision_encoder", Meta::Bool(true)),
        ("clip.vision.projection_dim", Meta::U32(projection as u32)),
        ("clip.vision.image_size", Meta::U32(image as u32)),
        ("clip.vision.patch_size", Meta::U32(patch as u32)),
        ("clip.vision.embedding_length", Meta::U32(width as u32)),
        ("clip.vision.feed_forward_length", Meta::U32(ff as u32)),
        ("clip.vision.block_count", Meta::U32(depth as u32)),
        ("clip.vision.attention.head_count", Meta::U32(heads as u32)),
        ("clip.vision.image_mean", floats(&[0.5; 3])),
        ("clip.vision.image_std", floats(&[0.5; 3])),
        (
            "clip.projector_type",
            Meta::Text("qwen3vl_merger".to_owned()),
        ),
        ("clip.use_gelu", Meta::Bool(true)),
        ("clip.vision.spatial_merge_size", Meta::U32(merge as u32)),
        ("clip.vision.attention.layer_norm_epsilon", Meta::F32(1e-6)),
        (
            "clip.vision.is_deepstack_layers",
            Meta::Array(
                7,
                (0..depth)
                    .map(|i| Meta::Bool(deepstack.contains(&(i as f64))))
                    .collect(),
            ),
        ),
        ("general.quantization_version", Meta::U32(2)),
    ] {
        writer.field(key, value);
    }
    let visual = "model.visual.";
    let mut plan: Vec<(String, String, Vision)> = vec![
        (
            "v.patch_embd.weight".to_owned(),
            format!("{visual}patch_embed.proj.weight"),
            Vision::Step(0),
        ),
        (
            "v.patch_embd.weight.1".to_owned(),
            format!("{visual}patch_embed.proj.weight"),
            Vision::Step(1),
        ),
        (
            "v.patch_embd.bias".to_owned(),
            format!("{visual}patch_embed.proj.bias"),
            Vision::F32,
        ),
        (
            "v.position_embd.weight".to_owned(),
            format!("{visual}pos_embed.weight"),
            Vision::F32,
        ),
    ];
    for i in 0..depth {
        let (from, to) = (format!("{visual}blocks.{i}."), format!("v.blk.{i}."));
        for (a, b) in [("norm1", "ln1"), ("norm2", "ln2")] {
            plan.push((
                format!("{to}{b}.weight"),
                format!("{from}{a}.weight"),
                Vision::F32,
            ));
            plan.push((
                format!("{to}{b}.bias"),
                format!("{from}{a}.bias"),
                Vision::F32,
            ));
        }
        for (a, b) in [
            ("attn.qkv", "attn_qkv"),
            ("attn.proj", "attn_out"),
            ("mlp.linear_fc1", "ffn_up"),
            ("mlp.linear_fc2", "ffn_down"),
        ] {
            plan.push((
                format!("{to}{b}.weight"),
                format!("{from}{a}.weight"),
                Vision::Bf16,
            ));
            plan.push((
                format!("{to}{b}.bias"),
                format!("{from}{a}.bias"),
                Vision::F32,
            ));
        }
    }
    plan.push((
        "v.post_ln.weight".to_owned(),
        format!("{visual}merger.norm.weight"),
        Vision::F32,
    ));
    plan.push((
        "v.post_ln.bias".to_owned(),
        format!("{visual}merger.norm.bias"),
        Vision::F32,
    ));
    for (a, b) in [("linear_fc1", "mm.0"), ("linear_fc2", "mm.2")] {
        plan.push((
            format!("{b}.weight"),
            format!("{visual}merger.{a}.weight"),
            Vision::Bf16,
        ));
        plan.push((
            format!("{b}.bias"),
            format!("{visual}merger.{a}.bias"),
            Vision::F32,
        ));
    }
    let stored = &stored;
    let planned = plan
        .into_iter()
        .map(|(name, source, how)| {
            let (shape, offset) = stored(&source)?;
            let count: u64 = shape.iter().product();
            let read = move || read_range(path, offset, 2 * count);
            let widen = |raw: &[u8]| -> Vec<u8> {
                raw.chunks_exact(2)
                    .flat_map(|two| {
                        f32::from_bits(u32::from(u16::from_le_bytes([two[0], two[1]])) << 16)
                            .to_le_bytes()
                    })
                    .collect()
            };
            Ok(match how {
                Vision::Bf16 => Planned {
                    name,
                    dims: reversed(&shape),
                    kind: BF16,
                    bytes: Box::new(read),
                },
                Vision::F32 => Planned {
                    name,
                    dims: reversed(&shape),
                    kind: F32,
                    bytes: Box::new(move || Ok(widen(&read()?))),
                },
                Vision::Step(step) => {
                    let (outer, steps, inner) = match shape[..] {
                        [a, b, steps, ref rest @ ..] if step < steps => {
                            (a * b, steps, rest.iter().product::<u64>())
                        }
                        _ => {
                            return Err(Failure(format!(
                                "{source}: shape {} has no time steps",
                                tuple(&shape)
                            )));
                        }
                    };
                    let mut kept = shape.clone();
                    kept.remove(2);
                    Planned {
                        name,
                        dims: reversed(&kept),
                        kind: F32,
                        bytes: Box::new(move || {
                            let raw = read()?;
                            let size = (2 * inner) as usize;
                            Ok((0..outer as usize)
                                .flat_map(|o| {
                                    let at = (o * steps as usize + step as usize) * size;
                                    widen(&raw[at..at + size])
                                })
                                .collect())
                        }),
                    }
                }
            })
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    let count = write_gguf(writer, &planned, out)?;
    println!("wrote {}: {count} tensors", out.display());
    if let Some(template) = template {
        compare(out, template)?;
    }
    Ok(0)
}

/// Compares the GGUF `out` with `template` key by key (type and value) and tensor by tensor (type, shape and bytes) and says what
/// differs.
fn compare(out: &Path, template: &Path) -> Result<(), Failure> {
    let open =
        |path: &Path| Gguf::read(path).map_err(|why| Failure(format!("{}: {why}", path.display())));
    let (mine, theirs) = (open(out)?, open(template)?);
    let mut bad = Vec::new();
    for (key, value) in &theirs.fields {
        if key == "general.quantized_by" || key == "general.repo_url" {
            continue;
        }
        let Some(written) = mine.get(key) else {
            bad.push(format!("{key}: missing"));
            continue;
        };
        if kinds(written) != kinds(value) {
            bad.push(format!(
                "{key}: type {} vs {}",
                kinds(written),
                kinds(value)
            ));
        }
        let near = matches!((written, value), (Meta::F32(a), Meta::F32(b)) if (f64::from(*a) - f64::from(*b)).abs() < 1e-9);
        if !equal(written, value) && !near {
            bad.push(format!("{key}: {} vs {}", repr(written), repr(value)));
        }
    }
    for (key, _) in &mine.fields {
        if theirs.get(key).is_none() {
            bad.push(format!("{key}: written, not in the template"));
        }
    }
    let mut equal = 0;
    for tensor in &theirs.tensors {
        let Some(written) = mine
            .tensors
            .iter()
            .find(|written| written.name == tensor.name)
        else {
            bad.push(format!("tensor {}: missing", tensor.name));
            continue;
        };
        if written.kind != tensor.kind || written.dims != tensor.dims {
            bad.push(format!(
                "tensor {}: {} {:?} vs {} {:?}",
                tensor.name,
                type_name(written.kind),
                written.dims,
                type_name(tensor.kind),
                tensor.dims
            ));
            continue;
        }
        if read_range(out, written.start, written.bytes)?
            == read_range(template, tensor.start, tensor.bytes)?
        {
            equal += 1;
        } else {
            bad.push(format!("tensor {}: bytes differ", tensor.name));
        }
    }
    for written in &mine.tensors {
        if !theirs
            .tensors
            .iter()
            .any(|tensor| tensor.name == written.name)
        {
            bad.push(format!(
                "tensor {}: written, not in the template",
                written.name
            ));
        }
    }
    for line in bad.iter().take(40) {
        println!("DIFFERENCE: {line}");
    }
    println!(
        "check: {equal} of {} tensors byte-identical, {} differences",
        theirs.tensors.len(),
        bad.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strata::tests::write;
    use serde_json::json;

    const LAYER: &str = "mtp.layers.0.";

    #[test]
    fn sets_each_layer_to_the_metal_blob() {
        let folder = tempfile::tempdir().unwrap();
        let text = folder.path().join("native_experts.txt");
        fs::write(
            &text,
            "# strata native experts v4 (n_expert 256)\r\n0 12 12 0 432 100 200 300\n1 12 12 110592 432 400 500 600\n",
        )
        .unwrap();
        assert_eq!(pack_fix(folder.path(), None, 256).ok(), Some(0));
        assert_eq!(
            fs::read_to_string(&text).unwrap(),
            format!(
                "# strata native experts v4 (n_expert 256)\n0 12 12 0 {METAL_BLOB} 100 200 300\n1 12 12 {} {METAL_BLOB} 400 500 600\n",
                256 * METAL_BLOB
            )
        );
    }

    #[test]
    fn writes_one_v6_line_per_expert() {
        let folder = tempfile::tempdir().unwrap();
        let strata = folder.path().join("Compact.strata");
        let codes = [
            (1u8, 1u8, 512_000u32, 720_896u32),
            (7, 7, 614_400, 868_352),
            (3, 4, 884_736, 1_392_640),
            (4, 4, 1_146_880, 1_654_784),
        ];
        let mut directory = Vec::new();
        for layer in 0..2usize {
            for expert in 0..256usize {
                let (gu, dn, dn_off, body) = codes[(layer + expert) % 4];
                directory.extend((expert as u16).to_le_bytes());
                directory.extend([gu, dn, 0, 0, 0, 0]);
                directory.extend(((layer * 256 + expert) as u64 * 64).to_le_bytes());
                directory.extend(body.to_le_bytes());
                directory.extend(dn_off.to_le_bytes());
                directory.extend([0; 8]);
            }
        }
        directory.resize(directory.len() + 3 * 32, 0);
        write(&strata, &json!({"trunk_tensors": []}), &[], &directory);
        let pack = folder.path().join("pack");
        assert_eq!(pack_fix(&pack, Some(&strata), 256).ok(), Some(0));
        let text = fs::read_to_string(pack.join("native_experts.txt")).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 1 + 512);
        assert_eq!(lines[0], "# strata native experts v6 (n_expert 256)");
        assert_eq!(
            lines[1..5],
            [
                "sk 0 0 1 1 512000 720896 0",
                "sk 0 1 7 7 614400 868352 0",
                "sk 0 2 3 4 884736 1392640 0",
                "sk 0 3 4 4 1146880 1654784 0",
            ]
        );
        assert_eq!(lines[257], "sk 1 0 7 7 614400 868352 0");
        assert_eq!(lines[512], "sk 1 255 1 1 512000 720896 0");
        assert!(pack_fix(&pack, Some(&strata), 255).is_err());
    }

    /// An MTP.strata of a draft layer of width 64: two hyper-connection streams, two query heads of 32, one key head, eight
    /// experts, a shared expert of 32 and an indexer.
    fn mtp_strata(path: &Path) -> Vec<(String, Vec<u64>, Vec<f32>)> {
        let (n, hc, lr) = (64, 128, 8);
        let mut shapes: Vec<(String, Vec<u64>)> = vec![
            ("mtp.pre_fc_norm_embedding.weight".into(), vec![n]),
            ("mtp.pre_fc_norm_hidden.weight".into(), vec![hc]),
            ("mtp.fc_embedding.weight".into(), vec![n, n]),
            ("mtp.fc_hidden.weight".into(), vec![n, n]),
            ("mtp.hyper_connection_mixer.hc_norm.weight".into(), vec![hc]),
            (
                "mtp.hyper_connection_mixer.input_mix_weight_down.weight".into(),
                vec![lr, hc],
            ),
            (
                "mtp.hyper_connection_mixer.input_mix_weight_up.weight".into(),
                vec![hc, lr],
            ),
        ];
        for mixer in ["attn_hyper_connection", "mlp_hyper_connection"] {
            for (part, shape) in [
                ("hc_norm", vec![hc]),
                ("input_mix_weight_down", vec![lr, hc]),
                ("block_inject_weight", vec![2, hc]),
                ("input_mix_weight_up", vec![hc, lr]),
            ] {
                shapes.push((format!("{LAYER}{mixer}.{part}.weight"), shape));
            }
        }
        for (part, shape) in [
            ("self_attn.q_proj", vec![128, n]),
            ("self_attn.k_proj", vec![32, n]),
            ("self_attn.v_proj", vec![32, n]),
            ("self_attn.o_proj", vec![n, 64]),
            ("self_attn.q_norm", vec![32]),
            ("self_attn.k_norm", vec![32]),
            ("self_attn.indexer.index_qk_proj", vec![32, n]),
            ("self_attn.indexer.q_layernorm", vec![16]),
            ("self_attn.indexer.k_layernorm", vec![16]),
            ("mlp.gate", vec![8, n]),
            ("mlp.shared_expert_gate", vec![n]),
            ("mlp.shared_expert.gate_proj", vec![32, n]),
            ("mlp.shared_expert.up_proj", vec![32, n]),
            ("mlp.shared_expert.down_proj", vec![n, 32]),
        ] {
            shapes.push((format!("{LAYER}{part}.weight"), shape));
        }
        let mut trunk = Vec::new();
        let mut listed = Vec::new();
        let mut stored = Vec::new();
        for (k, (name, shape)) in shapes.into_iter().enumerate() {
            let count: u64 = shape.iter().product();
            let values: Vec<f32> = (0..count)
                .map(|i| ((i * 31 + k as u64 * 7) % 41) as f32 / 64.0 - 0.25)
                .collect();
            let plain = name.ends_with("norm.weight") && !name.contains("layernorm");
            let bytes: Vec<u8> = if plain {
                values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect()
            } else {
                values
                    .iter()
                    .flat_map(|value| crate::quants::bf16(*value).to_le_bytes())
                    .collect()
            };
            listed.push(
                json!({"name": name, "format": if plain { "F32" } else { "BF16" }, "shape": shape,
                "offset": trunk.len(), "bytes": bytes.len()}),
            );
            trunk.extend(bytes);
            trunk.resize(trunk.len().next_multiple_of(64), 0);
            stored.push((name, shape, values));
        }
        let manifest = json!({"shard_role": "mtp", "tag": "mtp-1", "config": {"moe_intermediate_size": 48},
            "trunk_tensors": listed});
        write(path, &manifest, &trunk, &[]);
        stored
    }

    #[test]
    fn builds_the_draft_runtime_over_the_strata_experts() {
        let folder = tempfile::tempdir().unwrap();
        let strata = folder.path().join("MTP.strata");
        let stored = mtp_strata(&strata);
        let out = folder.path().join("rt");
        assert_eq!(mtp_runtime(&strata, &out, None, 1.0).ok(), Some(0));
        let experts = fs::read_to_string(out.join("experts.txt")).unwrap();
        assert_eq!(
            experts,
            format!(
                "format q4s\nn_expert 8\nn_embd 64\nn_ff 48\nstrata_file {}\n",
                strata.display()
            )
        );
        assert!(!out.join("experts.bin").exists());
        let dense = fs::read(out.join("dense.bin")).unwrap();
        let index = fs::read_to_string(out.join("dense.txt")).unwrap();
        let mut kinds = Vec::new();
        for line in index.lines() {
            let fields: Vec<&str> = line.split(' ').collect();
            let [name, kind, rows, cols, offset, bytes] = fields[..] else {
                panic!("{line}");
            };
            let (rows, cols): (usize, usize) = (rows.parse().unwrap(), cols.parse().unwrap());
            let (offset, bytes): (usize, usize) = (offset.parse().unwrap(), bytes.parse().unwrap());
            assert_eq!(offset % 256, 0, "{name}");
            let raw = &dense[offset..offset + bytes];
            match kind {
                "q8_0" => assert_eq!(bytes, rows * cols / 32 * 34, "{name}"),
                "bf16" => assert_eq!(bytes, rows * cols * 2, "{name}"),
                _ => {
                    let (_, _, values) = stored
                        .iter()
                        .find(|(key, _, _)| key.ends_with(name))
                        .unwrap();
                    for (four, value) in raw.chunks_exact(4).zip(values) {
                        assert_eq!(f32::from_le_bytes(four.try_into().unwrap()), value + 1.0);
                    }
                }
            }
            kinds.push((name.to_owned(), kind.to_owned(), rows));
        }
        assert_eq!(kinds.len(), 29);
        assert!(kinds.contains(&("mlp.shared_expert_gate.weight".into(), "bf16".into(), 1)));
        assert!(kinds.contains(&("fc_embedding.weight".into(), "q8_0".into(), 64)));
        assert!(kinds.contains(&("self_attn.q_norm.weight".into(), "f32".into(), 1)));
    }

    #[test]
    fn copies_the_draft_layer_for_the_metal_engine() {
        let folder = tempfile::tempdir().unwrap();
        let strata = folder.path().join("MTP.strata");
        let stored = mtp_strata(&strata);
        let out = folder.path().join("mtp.gguf");
        assert_eq!(mtp_gguf(&strata, &out, None).ok(), Some(0));
        let file = Gguf::read(&out).unwrap();
        assert_eq!(file.tensors.len(), stored.len() + 2);
        let layernorm = file
            .tensors
            .iter()
            .find(|tensor| tensor.name.ends_with("q_layernorm.weight"))
            .unwrap();
        assert_eq!(
            (layernorm.kind, layernorm.dims.as_slice()),
            (F32, &[16][..])
        );
        let fc = file
            .tensors
            .iter()
            .find(|tensor| tensor.name == "mtp.fc_hidden.weight")
            .unwrap();
        assert_eq!((fc.kind, fc.dims.as_slice()), (BF16, &[64, 64][..]));
        let routed: Vec<&str> = file
            .tensors
            .iter()
            .filter(|tensor| tensor.kind == Q4_K)
            .map(|tensor| tensor.name.as_str())
            .collect();
        assert_eq!(routed, ROUTED);
        assert!(matches!(file.get("qwen4exp.mtp_tag"), Some(Meta::Text(tag)) if tag == "mtp-1"));
    }
}
