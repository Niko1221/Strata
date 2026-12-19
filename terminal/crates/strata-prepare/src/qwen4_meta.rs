use std::fs;
use std::path::Path;

use serde_json::{Map, Value};
use strata_gguf::model::{Gguf, Meta};
use strata_helper::json::float;

use crate::files::failed;
use crate::{Failure, shown};
use strata_helper::python::int;

const BASE_TOKENS: usize = 248_044;
const VOCABULARY: usize = 248_320;
const I32: u32 = 5;
const BOOL: u32 = 7;
const STRING: u32 = 8;
const U64: u32 = 10;

fn required(value: Option<&Value>, what: &str) -> Result<f64, Failure> {
    value
        .and_then(Value::as_f64)
        .ok_or_else(|| Failure(format!("{what} is not a number")))
}

fn json(path: &Path) -> Result<Value, Failure> {
    let text = fs::read(path).map_err(|error| failed(path, &error))?;
    serde_json::from_slice(&text).map_err(|why| Failure(format!("{}: {why}", path.display())))
}

/// The tokens, their types and the merges as llama.cpp stores them for Qwen4.
struct Vocabulary {
    tokens: Vec<String>,
    types: Vec<i32>,
    merges: Vec<String>,
}

/// The BPE vocabulary below 248044 (type 1), the added tokens by id (type 3, control), and the ids left up to the
/// 248320-entry embedding as `[PAD<id>]` (type 5).
fn tokenizer(hf: &Path) -> Result<Vocabulary, Failure> {
    let path = hf.join("tokenizer-compat").join("tokenizer.json");
    let file = json(&path)?;
    let bad = |what: &str| Failure(format!("{}: {what}", path.display()));
    let vocab = file["model"]["vocab"]
        .as_object()
        .ok_or_else(|| bad("no model.vocab"))?;
    let mut tokens: Vec<Option<String>> = vec![None; VOCABULARY];
    let mut types = vec![1; VOCABULARY];
    let mut place = |id: &Value, text: &str, kind: Option<i32>| -> Result<(), Failure> {
        let id = int(Some(id), "a token id")?;
        let slot = usize::try_from(id)
            .ok()
            .filter(|slot| *slot < VOCABULARY)
            .ok_or_else(|| bad(&format!("token id {id} is past the embedding")))?;
        tokens[slot] = Some(text.to_owned());
        if let Some(kind) = kind {
            types[slot] = kind;
        }
        Ok(())
    };
    for (text, id) in vocab {
        place(id, text, None)?;
    }
    for added in file["added_tokens"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default()
    {
        place(
            &added["id"],
            added["content"].as_str().unwrap_or_default(),
            Some(3),
        )?;
    }
    let tokens: Vec<String> = tokens
        .into_iter()
        .enumerate()
        .map(|(i, token)| {
            token.unwrap_or_else(|| {
                types[i] = 5;
                format!("[PAD{i}]")
            })
        })
        .collect();
    let merges = file["model"]["merges"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default()
        .iter()
        .map(|merge| match merge {
            Value::String(text) => text.clone(),
            other => other
                .as_array()
                .map(|parts| {
                    parts
                        .iter()
                        .map(|part| part.as_str().unwrap_or_default())
                        .collect::<Vec<_>>()
                        .join(" ")
                })
                .unwrap_or_default(),
        })
        .collect();
    if vocab.len() != BASE_TOKENS {
        return Err(Failure(format!(
            "tokenizer.json: {} base tokens, expected {BASE_TOKENS}",
            vocab.len()
        )));
    }
    Ok(Vocabulary {
        tokens,
        types,
        merges,
    })
}

/// The PLE hash tables, from the keys of the PLE GGUF.
fn ple(path: &Path) -> Result<[Vec<u64>; 3], Failure> {
    let file = Gguf::read(path).map_err(|why| Failure(format!("{}: {why}", path.display())))?;
    let read = |key: &str| -> Result<Vec<u64>, Failure> {
        let full = format!("qwen4exp.ple.{key}");
        match file.get(&full) {
            Some(Meta::Array(_, items)) => items
                .iter()
                .map(|item| item.integer().and_then(|value| u64::try_from(value).ok()))
                .collect::<Option<_>>()
                .ok_or_else(|| Failure(format!("{full}: not counts"))),
            _ => Err(Failure(format!("{}: no {full}", path.display()))),
        }
    };
    Ok([
        read("head_offsets")?,
        read("head_vocab_sizes")?,
        read("layer_multipliers")?,
    ])
}

/// The first letter upper case and the rest lower case, as Python's `str.capitalize`.
fn capitalize(text: &str) -> String {
    let mut chars = text.chars();
    chars
        .next()
        .map(|first| {
            first
                .to_uppercase()
                .chain(chars.flat_map(char::to_lowercase))
                .collect()
        })
        .unwrap_or_default()
}

/// The qwen4exp header of Qwen4-35B-A3B in the order of Unsloth's trunk view: the model facts from the config in the .strata
/// manifest, the tokenizer and sampling defaults from the Hugging Face files in `hf`, the PLE hash tables from the PLE GGUF.
pub fn entries(
    manifest: &Value,
    hf: &Path,
    ple_gguf: &Path,
    tier: &str,
    alignment: u32,
) -> Result<Vec<(String, Meta)>, Failure> {
    let config = manifest["config"]
        .as_object()
        .ok_or_else(|| Failure("the manifest has no config".to_owned()))?;
    let mut tc: Map<String, Value> = config
        .get("text_config")
        .and_then(Value::as_object)
        .cloned()
        .ok_or_else(|| Failure("the manifest's config has no text_config".to_owned()))?;
    if !tc.contains_key("image_token_id") {
        tc.insert(
            "image_token_id".to_owned(),
            config
                .get("image_token_id")
                .cloned()
                .unwrap_or(Value::from(248_056)),
        );
    }
    let generation_path = hf.join("generation_config.json");
    let generation = if generation_path.exists() {
        json(&generation_path)?
    } else {
        Value::Object(Map::new())
    };
    let tokenizer_config = json(&hf.join("tokenizer-compat").join("tokenizer_config.json"))?;
    let template = hf.join("tokenizer-compat").join("chat_template.jinja");
    let chat = fs::read_to_string(&template)
        .map_err(|error| failed(&template, &error))?
        .replace("\r\n", "\n");
    let Vocabulary {
        tokens,
        types,
        merges,
    } = tokenizer(hf)?;
    let [offsets, sizes, multipliers] = ple(ple_gguf)?;
    let whole = |key: &str| int(tc.get(key), &format!("text_config: {key}"));
    let count = |key: &str| whole(key).map(|value| Meta::U32(value as u32));
    let number =
        |value: Option<&Value>, default: f64| value.and_then(Value::as_f64).unwrap_or(default);
    let layer_types: Vec<String> = tc
        .get("layer_types")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .map(|item| item.as_str().unwrap_or_default().to_owned())
                .collect()
        })
        .ok_or_else(|| Failure("text_config: no layer_types".to_owned()))?;
    let ratio = whole("indexer_compress_ratio")? as i32;
    let eos_id = tokenizer_config
        .get("eos_token")
        .and_then(Value::as_str)
        .and_then(|eos| tokens.iter().position(|token| token == eos))
        .unwrap_or(248_046) as u32;
    let rope = &tc["rope_parameters"];
    let head_dim = whole("head_dim")?;
    let partial = number(
        rope.get("partial_rotary_factor")
            .or_else(|| tc.get("partial_rotary_factor")),
        0.25,
    );
    let rope_dim = (head_dim as f64 * partial).round_ties_even() as u32;
    let mut sections: Vec<Meta> = rope["mrope_section"]
        .as_array()
        .ok_or_else(|| Failure("rope_parameters: no mrope_section".to_owned()))?
        .iter()
        .map(|item| {
            int(Some(item), "rope_parameters: mrope_section").map(|value| Meta::I32(value as i32))
        })
        .collect::<Result<_, _>>()?;
    sections.push(Meta::I32(0));
    let ints = |values: Vec<i64>| {
        Meta::Array(
            I32,
            values
                .into_iter()
                .map(|value| Meta::I32(value as i32))
                .collect(),
        )
    };
    let counts = |values: Vec<u64>| Meta::Array(U64, values.into_iter().map(Meta::U64).collect());
    let ple_layers: Vec<i64> = tc
        .get("ple_layer_ids")
        .and_then(Value::as_array)
        .ok_or_else(|| Failure("text_config: no ple_layer_ids".to_owned()))?
        .iter()
        .map(|id| int(Some(id), "text_config: ple_layer_ids").map(|id| id - 1))
        .collect::<Result<_, _>>()?;
    let padding = if strata_helper::python::truthy(tc.get("pad_token_id")) {
        whole("pad_token_id")?
    } else {
        whole("eos_token_id")?
    };
    let name = if tier.is_empty() {
        "Qwen4-35B-A3B".to_owned()
    } else {
        format!("Qwen4-35B-A3B-{}", capitalize(tier))
    };
    let text = |value: &str| Meta::Text(value.to_owned());
    Ok(vec![
        ("general.alignment", Meta::U32(alignment)),
        ("general.name", Meta::Text(name)),
        ("general.type", text("model")),
        ("general.license", text("apache-2.0")),
        ("general.quantization_version", Meta::U32(2)),
        ("general.size_label", text("256x23B")),
        (
            "general.sampling.temp",
            Meta::F32(number(generation.get("temperature"), 1.0) as f32),
        ),
        (
            "general.sampling.top_k",
            Meta::I32(int(
                Some(generation.get("top_k").unwrap_or(&Value::from(20))),
                "top_k",
            )? as i32),
        ),
        (
            "general.sampling.top_p",
            Meta::F32(number(generation.get("top_p"), 0.95) as f32),
        ),
        (
            "qwen4exp.attention.compress_ratios",
            ints(
                layer_types
                    .iter()
                    .map(|kind| {
                        if kind == "full_attention" {
                            i64::from(ratio)
                        } else {
                            0
                        }
                    })
                    .collect(),
            ),
        ),
        (
            "qwen4exp.attention.head_count",
            count("num_attention_heads")?,
        ),
        (
            "qwen4exp.attention.head_count_kv",
            count("num_key_value_heads")?,
        ),
        (
            "qwen4exp.attention.indexer.head_count",
            count("indexer_n_heads")?,
        ),
        (
            "qwen4exp.attention.indexer.key_length",
            count("indexer_head_dim")?,
        ),
        ("qwen4exp.attention.indexer.top_k", count("indexer_budget")?),
        ("qwen4exp.attention.key_length", Meta::U32(head_dim as u32)),
        (
            "qwen4exp.attention.layer_norm_rms_epsilon",
            Meta::F32(required(tc.get("rms_norm_eps"), "text_config: rms_norm_eps")? as f32),
        ),
        (
            "qwen4exp.attention.recurrent_layers",
            Meta::Array(
                BOOL,
                layer_types
                    .iter()
                    .map(|kind| Meta::Bool(kind == "linear_attention"))
                    .collect(),
            ),
        ),
        (
            "qwen4exp.attention.value_length",
            Meta::U32(head_dim as u32),
        ),
        ("qwen4exp.block_count", count("num_hidden_layers")?),
        ("qwen4exp.context_length", count("max_position_embeddings")?),
        ("qwen4exp.embedding_length", count("hidden_size")?),
        (
            "qwen4exp.embedding_length_per_layer_input",
            Meta::U32(
                (whole("ple_embed_dim")? / (whole("ngram_size")? - 1) / whole("heads_per_ngram")?)
                    as u32,
            ),
        ),
        ("qwen4exp.expert_count", count("num_experts")?),
        (
            "qwen4exp.expert_feed_forward_length",
            count("moe_intermediate_size")?,
        ),
        (
            "qwen4exp.expert_shared_feed_forward_length",
            count("shared_expert_intermediate_size")?,
        ),
        ("qwen4exp.expert_used_count", count("num_experts_per_tok")?),
        (
            "qwen4exp.full_attention_interval",
            count("full_attention_interval")?,
        ),
        ("qwen4exp.hyper_connection.count", count("hc_count")?),
        ("qwen4exp.hyper_connection.low_rank", count("hc_lowrank")?),
        ("qwen4exp.ple.conv_kernel", count("ple_conv_kernel_size")?),
        ("qwen4exp.ple.eos_token_id", count("eos_token_id")?),
        ("qwen4exp.ple.head_offsets", counts(offsets)),
        ("qwen4exp.ple.head_vocab_sizes", counts(sizes)),
        ("qwen4exp.ple.heads_per_ngram", count("heads_per_ngram")?),
        ("qwen4exp.ple.image_token_id", count("image_token_id")?),
        ("qwen4exp.ple.layer_multipliers", counts(multipliers)),
        ("qwen4exp.ple.layers", ints(ple_layers)),
        ("qwen4exp.ple.ngram_size", count("ngram_size")?),
        ("qwen4exp.rope.dimension_count", Meta::U32(rope_dim)),
        (
            "qwen4exp.rope.dimension_sections",
            Meta::Array(I32, sections),
        ),
        (
            "qwen4exp.rope.freq_base",
            Meta::F32(required(rope.get("rope_theta"), "rope_parameters: rope_theta")? as f32),
        ),
        ("qwen4exp.ssm.conv_kernel", count("linear_conv_kernel_dim")?),
        ("qwen4exp.ssm.group_count", count("linear_num_key_heads")?),
        (
            "qwen4exp.ssm.inner_size",
            Meta::U32((whole("linear_num_value_heads")? * whole("linear_value_head_dim")?) as u32),
        ),
        ("qwen4exp.ssm.state_size", count("linear_key_head_dim")?),
        (
            "qwen4exp.ssm.time_step_rank",
            count("linear_num_value_heads")?,
        ),
        ("tokenizer.chat_template", Meta::Text(chat)),
        ("tokenizer.ggml.add_bos_token", Meta::Bool(false)),
        ("tokenizer.ggml.add_eos_token", Meta::Bool(false)),
        ("tokenizer.ggml.clean_spaces", Meta::Bool(false)),
        ("tokenizer.ggml.eos_token_id", Meta::U32(eos_id)),
        (
            "tokenizer.ggml.merges",
            Meta::Array(STRING, merges.into_iter().map(Meta::Text).collect()),
        ),
        ("tokenizer.ggml.model", text("gpt2")),
        ("tokenizer.ggml.padding_token_id", Meta::U32(padding as u32)),
        ("tokenizer.ggml.pre", text("qwen4")),
        (
            "tokenizer.ggml.token_type",
            Meta::Array(I32, types.into_iter().map(Meta::I32).collect()),
        ),
        (
            "tokenizer.ggml.tokens",
            Meta::Array(STRING, tokens.into_iter().map(Meta::Text).collect()),
        ),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_owned(), value))
    .collect())
}

/// A metadata value as Python's `str` writes what gguf-py gives for it.
fn python_str(value: &Meta) -> String {
    match value {
        Meta::Text(text) => text.clone(),
        Meta::Array(_, items) => format!(
            "[{}]",
            items.iter().map(repr).collect::<Vec<_>>().join(", ")
        ),
        other => repr(other),
    }
}

/// A metadata value as Python's `repr` writes what gguf-py gives for it.
pub fn repr(value: &Meta) -> String {
    match value {
        Meta::Text(_) => shown(Some(value)),
        Meta::Bool(flag) => if *flag { "True" } else { "False" }.to_owned(),
        Meta::F32(number) => float(f64::from(*number)),
        Meta::F64(number) => float(*number),
        Meta::Array(..) => python_str(value),
        other => other
            .integer()
            .map(|number| number.to_string())
            .unwrap_or_default(),
    }
}

/// The value type names gguf-py gives a field (its type, and its items' for an array), as Python writes the list.
pub fn kinds(value: &Meta) -> String {
    const NAMES: [&str; 13] = [
        "UINT8", "INT8", "UINT16", "INT16", "UINT32", "INT32", "FLOAT32", "BOOL", "STRING",
        "ARRAY", "UINT64", "INT64", "FLOAT64",
    ];
    let name = |kind: u32| format!("'{}'", NAMES.get(kind as usize).copied().unwrap_or("?"));
    match value {
        Meta::Array(kind, _) => format!("[{}, {}]", name(value.kind()), name(*kind)),
        _ => format!("[{}]", name(value.kind())),
    }
}

fn as_float(value: &Meta) -> Option<f64> {
    match value {
        Meta::F32(number) => Some(f64::from(*number)),
        Meta::F64(number) => Some(*number),
        Meta::Bool(flag) => Some(f64::from(u8::from(*flag))),
        other => other.integer().map(|number| number as f64),
    }
}

/// Whether Python finds what gguf-py gives for the two values equal (`==`).
pub fn equal(a: &Meta, b: &Meta) -> bool {
    match (a, b) {
        (Meta::Text(a), Meta::Text(b)) => a == b,
        (Meta::Array(_, a), Meta::Array(_, b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| equal(a, b))
        }
        (Meta::Text(_) | Meta::Array(..), _) | (_, Meta::Text(_) | Meta::Array(..)) => false,
        _ => as_float(a).zip(as_float(b)).is_some_and(|(a, b)| a == b),
    }
}

/// The header `entries` compared key by key with another qwen4exp GGUF's (type and value; the alignment, the name and the chat
/// template aside): what differs, nothing when every written key equals the template's.
pub fn diff_template(entries: &[(String, Meta)], template: &Path) -> Result<Vec<String>, Failure> {
    let file =
        Gguf::read(template).map_err(|why| Failure(format!("{}: {why}", template.display())))?;
    let mut bad = Vec::new();
    for (key, mine) in entries {
        if [
            "general.alignment",
            "general.name",
            "tokenizer.chat_template",
        ]
        .contains(&key.as_str())
        {
            continue;
        }
        let Some(theirs) = file.get(key) else {
            bad.push(format!("{key}: not in the template"));
            continue;
        };
        let same = match (mine, theirs) {
            (Meta::Array(_, a), Meta::Array(_, b)) if key.ends_with("recurrent_layers") => {
                let truth = |item: &Meta| as_float(item).is_some_and(|number| number != 0.0);
                a.len() == b.len() && a.iter().zip(b).all(|(a, b)| truth(a) == truth(b))
            }
            (Meta::Array(_, a), Meta::Array(_, b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(a, b)| python_str(a) == python_str(b))
            }
            (Meta::Array(..), _) => false,
            (Meta::F32(v), _) => {
                let v = f64::from(*v);
                as_float(theirs).is_some_and(|t| (t - v).abs() < 1e-12 + 1e-7 * v.abs())
            }
            _ => equal(mine, theirs),
        };
        if !same {
            let cut = |value: &Meta| python_str(value).chars().take(60).collect::<String>();
            bad.push(format!(
                "{key}: {} vs {}",
                shown(Some(&Meta::Text(cut(mine)))),
                shown(Some(&Meta::Text(cut(theirs))))
            ));
        }
        if kinds(mine) != kinds(theirs) {
            bad.push(format!("{key}: type {} vs {}", kinds(mine), kinds(theirs)));
        }
    }
    let skip = [
        "general.architecture",
        "general.file_type",
        "general.quantized_by",
        "general.repo_url",
        "general.tags",
    ];
    for (key, _) in &file.fields {
        if !key.starts_with("quantize.")
            && !skip.contains(&key.as_str())
            && !entries.iter().any(|(mine, _)| mine == key)
        {
            bad.push(format!("{key}: in the template, not written"));
        }
    }
    Ok(bad)
}
