use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;
use std::sync::LazyLock;

use serde::ser::{SerializeMap, Serializer};
use serde::{Deserialize, Serialize};
use strata_gguf::model::{Gguf, Meta};
use strata_helper::json::dumps;
use strata_helper::reason;

use crate::{Failure, shown};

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
    pre_pattern_source: &'static str,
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

fn write(path: &Path, text: &str) -> Result<(), Failure> {
    fs::write(path, text)
        .map_err(|error| Failure(format!("{}: {}", path.display(), reason(&error))))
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
    };
    let Some(rule) = rule else {
        return Err(Failure(format!(
            "This model splits text with a rule Strata doesn't have yet ({}), so it isn't loaded: running it with the wrong rule \
             would change what it reads.",
            pre_value.map_or_else(
                || shown(Some(&Meta::Text(pre.to_owned()))),
                |value| shown(Some(value))
            )
        )));
    };
    let ignore_merges = SPLIT.ignore_merges.iter().any(|name| name == pre);
    let token_types = integers(file, "tokenizer.ggml.token_type")?;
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
    let tokens = texts(file, "tokenizer.ggml.tokens")
        .ok_or_else(|| Failure("tokenizer.ggml.tokens is not a list of strings".to_owned()))?;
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
    let merges = texts(file, "tokenizer.ggml.merges")
        .ok_or_else(|| Failure("tokenizer.ggml.merges is not a list of strings".to_owned()))?;
    let mut ranks: HashMap<(usize, usize), usize> = HashMap::with_capacity(merges.len());
    for (rank, merge) in merges.iter().enumerate() {
        let parts: Vec<&str> = merge.split(' ').collect();
        let [left, right] = parts[..] else {
            return Err(Failure(format!(
                "merge {rank} is not a pair: {}",
                shown(Some(&Meta::Text(merge.clone())))
            )));
        };
        let (Some(left), Some(right)) = (ids.get(left), ids.get(right)) else {
            return Err(Failure(format!(
                "merge {rank} names a token outside the vocabulary: {}",
                shown(Some(&Meta::Text(merge.clone())))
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
        pre,
        vocab_size: tokens.len(),
        n_merges: ranks.len(),
        special_ids: Ordered(&special),
        add_bos_token: false,
        ignore_merges,
        pre_pattern: if o200k {
            &SPLIT.patterns.o200k
        } else {
            &SPLIT.patterns.qwen35
        },
        pre_pattern_source: if o200k {
            "o200k / Inkling-2-Mini pre_tokenizer"
        } else {
            ".ref/llama.cpp src/llama-vocab.cpp L396 (LLAMA_VOCAB_PRE_TYPE_QWEN35)"
        },
    };
    let folder = out.join("tokenizer");
    fs::create_dir_all(&folder)
        .map_err(|error| Failure(format!("{}: {}", folder.display(), reason(&error))))?;
    write(
        &folder.join("vocab.json"),
        &dumps(&Vocabulary(&tokens), None, false),
    )?;
    let lines: Vec<String> = ordered
        .iter()
        .map(|(_, (left, right))| format!("{} {}", tokens[*left], tokens[*right]))
        .collect();
    write(&folder.join("merges.txt"), &lines.join("\n"))?;
    write(
        &folder.join("token_type.json"),
        &dumps(&token_types, None, false),
    )?;
    write(
        &folder.join("tokenizer.json"),
        &dumps(&config, Some(1), false),
    )?;
    if let Some(Meta::Text(template)) = file.get("tokenizer.chat_template")
        && !template.is_empty()
    {
        write(&folder.join("chat_template.jinja"), template)?;
    }
    let specials: Vec<String> = special
        .iter()
        .map(|(key, id)| format!("{}: {id}", shown(Some(&Meta::Text(key.clone())))))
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
}
