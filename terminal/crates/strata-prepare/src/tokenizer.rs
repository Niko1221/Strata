use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;
use std::sync::LazyLock;

use serde::ser::{SerializeMap, Serializer};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use strata_gguf::model::{Gguf, Meta};
use strata_helper::json::dumps;

use crate::files::{failed, write_file};
use crate::{Failure, shown};
use strata_helper::python::{quoted, repr, truthy};

/// How text is split before the merges, by `tokenizer.ggml.pre`: `data/tokenizer_split.json`, which the Python tokenizer reads too.
#[derive(Deserialize)]
struct Split {
    default: String,
    kinds: BTreeMap<String, Vec<String>>,
    kind_prefixes: BTreeMap<String, String>,
    ignore_merges: Vec<String>,
    patterns: Patterns,
}

#[derive(Deserialize)]
struct Patterns {
    qwen35: String,
    o200k: String,
}

static SPLIT: LazyLock<Split> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../../data/tokenizer_split.json"))
        .expect("data/tokenizer_split.json is a valid table of split rules")
});

/// The splitting rule `pre` stands for, or None for a name Strata has no rule for.
fn kind(pre: &str) -> Option<&'static str> {
    let split = &*SPLIT;
    let pre = if pre.is_empty() { &split.default } else { pre };
    split
        .kinds
        .iter()
        .find(|(_, names)| names.iter().any(|name| name == pre))
        .map(|(kind, _)| kind.as_str())
        .or_else(|| {
            split
                .kind_prefixes
                .iter()
                .find(|(prefix, _)| pre.starts_with(prefix.as_str()))
                .map(|(_, kind)| kind.as_str())
        })
}

/// Pairs written as a JSON object in their order.
struct Ordered<'a, K, V>(&'a [(K, V)]);

impl<K: Serialize, V: Serialize> Serialize for Ordered<'_, K, V> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (key, value) in self.0 {
            map.serialize_entry(key, value)?;
        }
        map.end()
    }
}

/// Every token with its id, in id order.
struct Vocabulary<'a>(&'a [String]);

impl Serialize for Vocabulary<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (id, token) in self.0.iter().enumerate() {
            map.serialize_entry(token, &id)?;
        }
        map.end()
    }
}

#[derive(Serialize)]
struct Config<'a> {
    model: &'static str,
    pre: &'a str,
    vocab_size: usize,
    n_merges: usize,
    special_ids: Ordered<'a, String, i128>,
    add_bos_token: bool,
    ignore_merges: bool,
    pre_pattern: &'a str,
    pre_pattern_source: &'a str,
}

fn texts(file: &Gguf, key: &str) -> Option<Vec<String>> {
    match file.get(key)? {
        Meta::Array(_, items) => items
            .iter()
            .map(|item| match item {
                Meta::Text(text) => Some(text.clone()),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

fn integers(file: &Gguf, key: &str) -> Result<Option<Vec<i128>>, Failure> {
    match file.get(key) {
        None => Ok(None),
        Some(Meta::Array(_, items)) if items.is_empty() => Ok(None),
        Some(Meta::Array(_, items)) => items
            .iter()
            .map(Meta::integer)
            .collect::<Option<Vec<_>>>()
            .map(Some)
            .ok_or_else(|| Failure(format!("{key} is not a list of integers"))),
        Some(_) => Err(Failure(format!("{key} is not a list of integers"))),
    }
}

/// The refusal of a tokenizer whose splitting rule Strata does not have, named as `shown`.
fn refused(shown: &str) -> Failure {
    Failure(format!(
        "This model splits text with a rule Strata doesn't have yet ({shown}), so it isn't loaded: running it with the wrong rule \
         would change what it reads."
    ))
}

/// A byte-level BPE tokenizer as a model's files give it, before its vocabulary and merges are checked.
struct Read {
    tokens: Vec<String>,
    merges: Vec<String>,
    token_types: Option<Vec<i128>>,
    pre: String,
    rule: &'static str,
    special: Vec<(String, i128)>,
    ignore_merges: bool,
    template: Option<String>,
    pattern_source: String,
}

/// Writes the tokenizer of `file` into `<out>/tokenizer/` (vocab.json, merges.txt, token_type.json, tokenizer.json and the chat
/// template), so the engine never opens the weights for it, and says what it wrote.
pub fn extract(file: &Gguf, out: &Path) -> Result<(), Failure> {
    let missing: Vec<&str> = ["tokenizer.ggml.tokens", "tokenizer.ggml.merges"]
        .into_iter()
        .filter(|key| file.get(key).is_none())
        .collect();
    if !missing.is_empty() {
        return Err(Failure(format!(
            "GGUF is missing {}; it does not carry a tokenizer",
            missing.join(", ")
        )));
    }
    let model = file.get("tokenizer.ggml.model");
    if model != Some(&Meta::Text("gpt2".to_owned())) {
        return Err(Failure(format!(
            "expected a byte-level BPE tokenizer (model 'gpt2'), got {}",
            shown(model)
        )));
    }
    let mut special: Vec<(String, i128)> = Vec::new();
    for (key, value) in &file.fields {
        if key.starts_with("tokenizer.ggml.") && key.ends_with("_token_id") {
            let id = value
                .integer()
                .ok_or_else(|| Failure(format!("{key} is not an integer")))?;
            special.push((key.clone(), id));
        }
    }
    let pre_value = file.get("tokenizer.ggml.pre");
    let pre = match pre_value {
        None => SPLIT.default.as_str(),
        Some(Meta::Text(text)) => text.as_str(),
        Some(_) => "",
    };
    let rule = match pre_value {
        Some(Meta::Text(_)) | None => kind(pre),
        Some(_) => None,
    }
    .ok_or_else(|| {
        refused(&pre_value.map_or_else(
            || shown(Some(&Meta::Text(pre.to_owned()))),
            |value| shown(Some(value)),
        ))
    })?;
    let token_types = integers(file, "tokenizer.ggml.token_type")?;
    let tokens = texts(file, "tokenizer.ggml.tokens")
        .ok_or_else(|| Failure("tokenizer.ggml.tokens is not a list of strings".to_owned()))?;
    let merges = texts(file, "tokenizer.ggml.merges")
        .ok_or_else(|| Failure("tokenizer.ggml.merges is not a list of strings".to_owned()))?;
    let template = match file.get("tokenizer.chat_template") {
        Some(Meta::Text(template)) if !template.is_empty() => Some(template.clone()),
        _ => None,
    };
    let o200k = rule == "o200k";
    write_folder(
        Read {
            tokens,
            merges,
            token_types,
            pre: pre.to_owned(),
            rule,
            special,
            ignore_merges: false,
            template,
            pattern_source: if o200k {
                "o200k / Inkling-2-Mini pre_tokenizer"
            } else {
                ".ref/llama.cpp src/llama-vocab.cpp L396 (LLAMA_VOCAB_PRE_TYPE_QWEN35)"
            }
            .to_owned(),
        },
        out,
    )
}

/// Writes the tokenizer of the Hugging Face folder `folder` (tokenizer.json, a BPE model; the end-of-text token that
/// tokenizer_config.json names; chat_template.jinja) into `<out>/tokenizer/`, split by the rule `pre` names, and says what it wrote.
pub fn extract_hf(folder: &Path, pre: &str, out: &Path) -> Result<(), Failure> {
    let path = folder.join("tokenizer.json");
    let text = fs::read_to_string(&path).map_err(|error| failed(&path, &error))?;
    let data: Value = serde_json::from_str(&text)
        .map_err(|error| Failure(format!("{}: not JSON ({error})", path.display())))?;
    let model = data
        .get("model")
        .filter(|model| model.is_object())
        .ok_or_else(|| Failure(format!("{}: no tokenizer model", path.display())))?;
    let named = model.get("type").unwrap_or(&Value::Null);
    if named != "BPE" {
        return Err(Failure(format!(
            "expected a BPE tokenizer.json, got {}",
            repr(named)
        )));
    }
    let not_an_id = |token: &str| {
        Failure(format!(
            "tokenizer.json gives {} no token id",
            quoted(token)
        ))
    };
    let mut ids: Map<String, Value> = model
        .get("vocab")
        .and_then(Value::as_object)
        .cloned()
        .ok_or_else(|| Failure("tokenizer.json has no vocabulary".to_owned()))?;
    let mut types: HashMap<u64, i128> = HashMap::new();
    for added in data
        .get("added_tokens")
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice)
    {
        let content = added
            .get("content")
            .and_then(Value::as_str)
            .ok_or_else(|| Failure("an added token of tokenizer.json has no text".to_owned()))?;
        let id = added
            .get("id")
            .and_then(Value::as_u64)
            .ok_or_else(|| not_an_id(content))?;
        ids.insert(content.to_owned(), Value::from(id));
        types.insert(id, if truthy(added.get("special")) { 3 } else { 4 });
    }
    let mut slots: BTreeMap<u64, &str> = BTreeMap::new();
    for (token, id) in &ids {
        slots.insert(id.as_u64().ok_or_else(|| not_an_id(token))?, token);
    }
    let size = slots
        .last_key_value()
        .map(|(id, _)| id + 1)
        .ok_or_else(|| Failure("tokenizer.json has an empty vocabulary".to_owned()))?;
    let holes = size - slots.len() as u64;
    if holes > 0 {
        let first = slots
            .keys()
            .zip(0..)
            .find(|(id, place)| **id != *place)
            .map_or(slots.len() as u64, |(_, place)| place);
        return Err(Failure(format!(
            "tokenizer.json leaves {holes} ids without a token (first {first})"
        )));
    }
    let tokens: Vec<String> = slots.values().map(|token| (*token).to_owned()).collect();
    let merges = model
        .get("merges")
        .and_then(Value::as_array)
        .ok_or_else(|| Failure("tokenizer.json has no merges".to_owned()))?
        .iter()
        .map(|merge| match merge {
            Value::String(text) => Some(text.clone()),
            Value::Array(parts) => parts
                .iter()
                .map(Value::as_str)
                .collect::<Option<Vec<_>>>()
                .map(|parts| parts.join(" ")),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| Failure("a merge of tokenizer.json is not text".to_owned()))?;
    let mut special = Vec::new();
    if let Some(end) = end_of_text(&folder.join("tokenizer_config.json"))
        && let Some(id) = ids.get(&end).and_then(Value::as_u64)
    {
        special.push(("tokenizer.ggml.eos_token_id".to_owned(), i128::from(id)));
    }
    let rule = kind(pre).ok_or_else(|| refused(&quoted(pre)))?;
    let template_path = folder.join("chat_template.jinja");
    let template = if template_path.exists() {
        let text =
            fs::read_to_string(&template_path).map_err(|error| failed(&template_path, &error))?;
        Some(text.replace("\r\n", "\n").replace('\r', "\n"))
    } else {
        None
    };
    write_folder(
        Read {
            token_types: Some(
                (0..size)
                    .map(|id| types.get(&id).copied().unwrap_or(1))
                    .collect(),
            ),
            tokens,
            merges,
            pre: pre.to_owned(),
            rule,
            special,
            ignore_merges: model.get("ignore_merges") == Some(&Value::Bool(true)),
            template,
            pattern_source: format!(
                "{}/tokenizer.json pre_tokenizer",
                folder.file_name().unwrap_or_default().to_string_lossy()
            ),
        },
        out,
    )
}

/// The end-of-text token tokenizer_config.json names (its `eos_token`, as text or as an added token's content); None for a file that
/// is missing or does not say.
fn end_of_text(path: &Path) -> Option<String> {
    let config: Value = serde_json::from_str(&fs::read_to_string(path).ok()?).ok()?;
    let end = config.get("eos_token")?;
    end.get("content")
        .unwrap_or(end)
        .as_str()
        .map(str::to_owned)
}

/// Checks the vocabulary and the merges of `read`, writes its `<out>/tokenizer/` and says what it wrote.
fn write_folder(read: Read, out: &Path) -> Result<(), Failure> {
    let Read {
        tokens,
        merges,
        token_types,
        pre,
        rule,
        mut special,
        ignore_merges,
        template,
        pattern_source,
    } = read;
    if pre == "hy_v4" {
        for name in ["bos", "eos", "padding"] {
            let key = format!("tokenizer.ggml.{name}_token_id");
            let value = special
                .iter()
                .find(|(seen, _)| *seen == key)
                .map(|(_, id)| *id);
            if let Some(id) = value
                && !special.iter().any(|(seen, _)| seen == name)
            {
                special.push((name.to_owned(), id));
            }
        }
    }
    let ids: HashMap<&str, usize> = tokens
        .iter()
        .enumerate()
        .map(|(id, token)| (token.as_str(), id))
        .collect();
    if ids.len() != tokens.len() {
        return Err(Failure(format!(
            "vocabulary has duplicate tokens: {} entries, {} unique",
            tokens.len(),
            ids.len()
        )));
    }
    let mut ranks: HashMap<(usize, usize), usize> = HashMap::with_capacity(merges.len());
    for (rank, merge) in merges.iter().enumerate() {
        let parts: Vec<&str> = merge.split(' ').collect();
        let [left, right] = parts[..] else {
            return Err(Failure(format!(
                "merge {rank} is not a pair: {}",
                quoted(merge)
            )));
        };
        let (Some(left), Some(right)) = (ids.get(left), ids.get(right)) else {
            return Err(Failure(format!(
                "merge {rank} names a token outside the vocabulary: {}",
                quoted(merge)
            )));
        };
        ranks.insert((*left, *right), rank);
    }
    let mut ordered: Vec<(usize, (usize, usize))> =
        ranks.iter().map(|(pair, rank)| (*rank, *pair)).collect();
    ordered.sort_unstable();
    let o200k = rule == "o200k";
    let config = Config {
        model: "gpt2",
        pre: &pre,
        vocab_size: tokens.len(),
        n_merges: ranks.len(),
        special_ids: Ordered(&special),
        add_bos_token: false,
        ignore_merges: ignore_merges || SPLIT.ignore_merges.contains(&pre),
        pre_pattern: if o200k {
            &SPLIT.patterns.o200k
        } else {
            &SPLIT.patterns.qwen35
        },
        pre_pattern_source: &pattern_source,
    };
    let folder = out.join("tokenizer");
    fs::create_dir_all(&folder).map_err(|error| failed(&folder, &error))?;
    let write = |name: &str, text: &str| write_file(&folder.join(name), text.as_bytes());
    write("vocab.json", &dumps(&Vocabulary(&tokens), None, false))?;
    let lines: Vec<String> = ordered
        .iter()
        .map(|(_, (left, right))| format!("{} {}", tokens[*left], tokens[*right]))
        .collect();
    write("merges.txt", &lines.join("\n"))?;
    write("token_type.json", &dumps(&token_types, None, false))?;
    write("tokenizer.json", &dumps(&config, Some(1), false))?;
    if let Some(template) = template {
        write("chat_template.jinja", &template)?;
    }
    let specials: Vec<String> = special
        .iter()
        .map(|(key, id)| format!("{}: {id}", quoted(key)))
        .collect();
    println!(
        "tokenizer/: vocab {}, merges {}, pre {pre}, specials {{{}}}",
        tokens.len(),
        ranks.len(),
        specials.join(", ")
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_split_rule_comes_from_the_pre_tokenizer_name() {
        assert_eq!(kind(""), Some("qwen35"));
        assert_eq!(kind("qwen4"), Some("qwen35"));
        assert_eq!(kind("qwen2"), Some("qwen2"));
        assert_eq!(kind("deepseek-v3"), Some("deepseek3"));
        assert_eq!(kind("hy_v4"), Some("deepseek3"));
        assert_eq!(kind("gpt-4o"), Some("o200k"));
        assert_eq!(kind("llama-bpe"), None);
    }

    fn hugging_face(folder: &Path, model: &Value) {
        let data = serde_json::json!({
            "version": "1.0",
            "added_tokens": [
                {"id": 4, "content": "<|im_end|>", "special": true},
                {"id": 5, "content": "<think>", "special": false},
            ],
            "model": model,
        });
        fs::create_dir_all(folder).unwrap();
        fs::write(folder.join("tokenizer.json"), data.to_string()).unwrap();
    }

    #[test]
    fn a_hugging_face_folder_becomes_the_packs_tokenizer() {
        let temp = tempfile::tempdir().unwrap();
        let folder = temp.path().join("tokenizer-hf");
        let model = serde_json::json!({
            "type": "BPE",
            "vocab": {"a": 0, "b": 1, "ab": 2, "é": 3},
            "merges": ["a b", ["ab", "é"], "a b"],
            "ignore_merges": true,
        });
        hugging_face(&folder, &model);
        fs::write(
            folder.join("tokenizer_config.json"),
            r#"{"eos_token": {"content": "<|im_end|>"}}"#,
        )
        .unwrap();
        fs::write(folder.join("chat_template.jinja"), "{{ a }}\r\nb\rc").unwrap();
        extract_hf(&folder, "qwen35", temp.path()).ok().unwrap();
        let out = temp.path().join("tokenizer");
        let read = |name: &str| fs::read_to_string(out.join(name)).unwrap();
        assert_eq!(
            read("vocab.json"),
            r#"{"a": 0, "b": 1, "ab": 2, "é": 3, "<|im_end|>": 4, "<think>": 5}"#
        );
        assert_eq!(read("merges.txt"), "ab é\na b");
        assert_eq!(read("token_type.json"), "[1, 1, 1, 1, 3, 4]");
        assert_eq!(read("chat_template.jinja"), "{{ a }}\nb\nc");
        let config: Value = serde_json::from_str(&read("tokenizer.json")).unwrap();
        assert_eq!(
            config["special_ids"],
            serde_json::json!({"tokenizer.ggml.eos_token_id": 4})
        );
        assert_eq!(
            (config["vocab_size"].as_u64(), config["n_merges"].as_u64()),
            (Some(6), Some(2))
        );
        assert_eq!(config["ignore_merges"], Value::Bool(true));
        assert_eq!(
            config["pre_pattern_source"],
            "tokenizer-hf/tokenizer.json pre_tokenizer"
        );
    }

    #[test]
    fn a_hugging_face_tokenizer_strata_cannot_read_is_refused() {
        let temp = tempfile::tempdir().unwrap();
        let refusal = |model: Value, pre: &str| {
            let folder = temp.path().join("hf");
            hugging_face(&folder, &model);
            extract_hf(&folder, pre, &temp.path().join("out"))
                .err()
                .map(|Failure(why)| why)
                .unwrap_or_default()
        };
        let model = |vocab: Value| serde_json::json!({"type": "BPE", "vocab": vocab, "merges": []});
        assert_eq!(
            refusal(serde_json::json!({"type": "Unigram"}), "qwen35"),
            "expected a BPE tokenizer.json, got 'Unigram'"
        );
        assert_eq!(
            refusal(model(serde_json::json!({"a": 0, "b": 2})), "qwen35"),
            "tokenizer.json leaves 2 ids without a token (first 1)"
        );
        assert_eq!(
            refusal(model(serde_json::json!({"a": 0, "b": -1})), "qwen35"),
            "tokenizer.json gives 'b' no token id"
        );
        assert!(
            refusal(
                model(serde_json::json!({"a": 0, "b": 1, "c": 2, "d": 3})),
                "llama-bpe"
            )
            .starts_with(
                "This model splits text with a rule Strata doesn't have yet ('llama-bpe')"
            )
        );
        assert!(!temp.path().join("out").exists());
    }
}
