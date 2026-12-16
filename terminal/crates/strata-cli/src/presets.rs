//! `strata presets`: save, inspect and edit the saved tuning presets without importing Python.
//!
//! The store is `strata_control/presets.py`: one JSON file per preset beside the profile folder, `active.json` naming
//! the active preset per slot, and a summary shape used by the CLI and the desktop app.  The read-only commands run on
//! every platform; `rename`, `delete`, `apply` and `undo` are native on POSIX and fall back to Python elsewhere.  The
//! status/effective/off/import/recheck subcommands keep the Python path.

use std::collections::HashSet;
use std::ffi::OsString;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{json, Value};

const SCHEMA: &str = "strata.preset/1";

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug)]
enum PresetError {
    Message(String, u8),
    Fallback,
}

fn home() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
}

fn expand_tilde(path: &Path) -> PathBuf {
    let Some(text) = path.to_str() else {
        return path.to_path_buf();
    };
    if text == "~" {
        if let Some(home) = home() {
            return home;
        }
    } else if let Some(rest) = text.strip_prefix("~/") {
        if let Some(home) = home() {
            return home.join(rest);
        }
    }
    path.to_path_buf()
}

fn preset_dir() -> Result<PathBuf, PresetError> {
    if let Some(explicit) = std::env::var_os("STRATA_PRESET_DIR") {
        return Ok(expand_tilde(&PathBuf::from(explicit)));
    }
    let base = if let Some(profile_dir) = std::env::var_os("STRATA_PROFILE_DIR") {
        let directory = expand_tilde(&PathBuf::from(profile_dir));
        directory
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or(directory)
    } else if cfg!(windows) {
        let base = std::env::var_os("APPDATA")
            .map(PathBuf::from)
            .or_else(|| home().map(|h| h.join("AppData").join("Roaming")))
            .unwrap_or_default();
        base.join("Strata")
    } else {
        let base = std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| home().map(|h| h.join(".config")))
            .unwrap_or_default();
        base.join("strata")
    };
    Ok(base.join("presets"))
}

fn read_json(path: &Path) -> Option<Value> {
    let bytes = std::fs::read(path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

fn active_ids(directory: &Path) -> HashSet<String> {
    let Some(Value::Object(index)) = read_json(&directory.join("active.json")) else {
        return HashSet::new();
    };
    index
        .values()
        .filter_map(Value::as_object)
        .filter_map(|row| row.get("active"))
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect()
}

fn list_presets(model: Option<&str>) -> Result<Vec<Value>, PresetError> {
    let directory = preset_dir()?;
    if !directory.is_dir() {
        return Ok(Vec::new());
    }
    let active = active_ids(&directory);
    let Ok(entries) = std::fs::read_dir(&directory) else {
        return Ok(Vec::new());
    };
    let mut files: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.ends_with(".json") && name != "active.json")
        })
        .collect();
    files.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
    let mut out = Vec::new();
    for file in files {
        let Some(mut data) = read_json(&file) else {
            continue;
        };
        let Some(object) = data.as_object_mut() else {
            continue;
        };
        if object.get("schema").and_then(Value::as_str) != Some(SCHEMA) {
            continue;
        }
        if let Some(text) = model.filter(|text| !text.is_empty()) {
            let choices = object.get("choices").cloned().unwrap_or_else(|| json!({}));
            let encoded = serde_json::to_string(&choices).unwrap_or_default();
            if !encoded.to_lowercase().contains(&text.to_lowercase()) {
                continue;
            }
        }
        let id = object.get("id").and_then(Value::as_str).unwrap_or("");
        object.insert("active".to_string(), Value::Bool(active.contains(id)));
        out.push(data);
    }
    out.sort_by(|a, b| {
        let a = a
            .get("created_epoch")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let b = b
            .get("created_epoch")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        b.partial_cmp(&a).unwrap_or(std::cmp::Ordering::Equal)
    });
    Ok(out)
}

fn notice(preset: &Value) -> String {
    let answers = preset.get("answers").and_then(Value::as_object);
    let class = answers
        .and_then(|a| a.get("class"))
        .and_then(Value::as_str)
        .unwrap_or("exact");
    let repeatable = answers
        .and_then(|a| a.get("default_repeatable"))
        .and_then(Value::as_bool);
    if repeatable == Some(false) && class == "exact" {
        return "Answers can differ from run to run on this PC even with the standard setup; this setting does not add to that."
            .to_string();
    }
    match class {
        "exact" => "Answers are identical to the standard setup.",
        "placement" => "Answers may differ slightly from the standard setup.",
        "nonrepeatable" => "Answers are not repeatable run to run.",
        "quality" => "Includes a quality setting that changes the numbers.",
        _ => "",
    }
    .to_string()
}

fn summary(preset: &Value) -> Value {
    let object = preset.as_object();
    let get = |key: &str| {
        object
            .and_then(|o| o.get(key))
            .cloned()
            .unwrap_or(Value::Null)
    };
    let measured = object
        .and_then(|o| o.get("measured"))
        .and_then(Value::as_object);
    let baseline = object
        .and_then(|o| o.get("baseline"))
        .and_then(Value::as_object);
    let measured_field = |key: &str| {
        measured
            .and_then(|m| m.get(key))
            .cloned()
            .unwrap_or(Value::Null)
    };
    json!({
        "id": get("id"),
        "name": get("name"),
        "active": object.and_then(|o| o.get("active")).and_then(Value::as_bool).unwrap_or(false),
        "created": get("created"),
        "choices": get("choices"),
        "settings": get("settings"),
        "answers": get("answers"),
        "notice": notice(preset),
        "gain_pct": measured_field("gain_pct"),
        "decode_tok_s": measured_field("decode_tok_s"),
        "baseline_decode_tok_s": baseline.and_then(|b| b.get("decode_tok_s")).cloned().unwrap_or(Value::Null),
        "tuner": get("tuner"),
        "recheck": get("recheck"),
        "slot": get("slot"),
    })
}

fn find_preset(reference: &str) -> Result<Value, PresetError> {
    let items = list_presets(None)?;
    if let Some(exact) = items
        .iter()
        .find(|p| p.get("id").and_then(Value::as_str) == Some(reference))
    {
        return Ok(exact.clone());
    }
    let by_prefix: Vec<&Value> = items
        .iter()
        .filter(|p| {
            reference.len() >= 4
                && p.get("id")
                    .and_then(Value::as_str)
                    .is_some_and(|id| id.starts_with(reference))
        })
        .collect();
    let by_name: Vec<&Value> = items
        .iter()
        .filter(|p| {
            p.get("name")
                .and_then(Value::as_str)
                .is_some_and(|name| name.to_lowercase() == reference.to_lowercase())
        })
        .collect();
    let found = if !by_name.is_empty() {
        by_name
    } else {
        by_prefix
    };
    match found.as_slice() {
        [] => Err(PresetError::Message(
            format!("no preset called '{reference}'"),
            5,
        )),
        [only] => Ok((*only).clone()),
        many => Err(PresetError::Message(
            format!("'{reference}' matches {} presets; use the id", many.len()),
            5,
        )),
    }
}

fn human_gain(preset: &Value) -> String {
    let gain = preset
        .get("measured")
        .and_then(Value::as_object)
        .and_then(|m| m.get("gain_pct"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    format!("{gain:+.0}")
}

fn run_list(args: &[&str]) -> Result<ExitCode, PresetError> {
    let mut model = None::<String>;
    let mut output = "human";
    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--model" => {
                model = Some(args.get(i + 1).ok_or(PresetError::Fallback)?.to_string());
                i += 2;
            }
            "--output" => {
                output = args.get(i + 1).ok_or(PresetError::Fallback)?;
                i += 2;
            }
            "-h" | "--help" => return Err(PresetError::Fallback),
            _ => return Err(PresetError::Fallback),
        }
    }
    if !matches!(output, "human" | "json") {
        return Err(PresetError::Fallback);
    }
    let machine = output == "json";
    let items = list_presets(model.as_deref())?;
    if machine {
        let presets: Vec<Value> = items.iter().map(summary).collect();
        println!(
            "{}",
            json!({"schema_version": 1, "ok": true, "presets": presets})
        );
    } else if items.is_empty() {
        println!("No saved presets yet. Run: strata tune auto <profile>");
    } else {
        for preset in &items {
            let active = if preset
                .get("active")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                "*"
            } else {
                " "
            };
            let id = preset.get("id").and_then(Value::as_str).unwrap_or("");
            let short_id = id.chars().take(8).collect::<String>();
            let name = preset.get("name").and_then(Value::as_str).unwrap_or("");
            let class = preset
                .get("answers")
                .and_then(Value::as_object)
                .and_then(|a| a.get("class"))
                .and_then(Value::as_str)
                .unwrap_or("");
            println!(
                "{active} {short_id}  {name}  {}%  {class}",
                human_gain(preset)
            );
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn run_show(args: &[&str]) -> Result<ExitCode, PresetError> {
    let mut output = "human";
    let mut reference = None::<String>;
    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--output" => {
                output = args.get(i + 1).ok_or(PresetError::Fallback)?;
                i += 2;
            }
            "-h" | "--help" => return Err(PresetError::Fallback),
            arg if arg.starts_with("--") => return Err(PresetError::Fallback),
            arg => {
                if reference.is_some() {
                    return Err(PresetError::Fallback);
                }
                reference = Some(arg.to_string());
                i += 1;
            }
        }
    }
    if !matches!(output, "human" | "json") {
        return Err(PresetError::Fallback);
    }
    let reference = reference.ok_or(PresetError::Fallback)?;
    let machine = output == "json";
    let preset = find_preset(&reference)?;
    if machine {
        println!(
            "{}",
            json!({"schema_version": 1, "ok": true, "preset": preset})
        );
    } else {
        println!(
            "{}",
            serde_json::to_string_pretty(&preset).unwrap_or_else(|_| "{}".to_string())
        );
    }
    Ok(ExitCode::SUCCESS)
}

fn io_error(error: std::io::Error) -> PresetError {
    PresetError::Message(error.to_string(), 2)
}

fn preset_path(id: &str) -> Result<PathBuf, PresetError> {
    if id.len() != 32
        || !id
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
    {
        return Err(PresetError::Message(
            "that is not a preset id".to_string(),
            5,
        ));
    }
    Ok(preset_dir()?.join(format!("{id}.json")))
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), PresetError> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent).map_err(io_error)?;
    let base = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("file");
    for _ in 0..100 {
        let sequence = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let temp = parent.join(format!(".{base}-{}-{sequence}.tmp", std::process::id()));
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        match options.open(&temp) {
            Ok(mut file) => {
                let result = file.write_all(bytes).and_then(|_| file.sync_all());
                if let Err(error) = result {
                    let _ = std::fs::remove_file(&temp);
                    return Err(io_error(error));
                }
                if let Err(error) = std::fs::rename(&temp, path) {
                    let _ = std::fs::remove_file(&temp);
                    return Err(io_error(error));
                }
                return Ok(());
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(io_error(error)),
        }
    }
    Err(PresetError::Message(
        "preset file is unwritable".to_string(),
        2,
    ))
}

fn write_json_atomic(path: &Path, value: &Value) -> Result<(), PresetError> {
    let mut text = serde_json::to_string_pretty(value)
        .map_err(|error| PresetError::Message(error.to_string(), 2))?;
    text.push('\n');
    write_atomic(path, text.as_bytes())
}

fn write_preset_file(id: &str, value: &Value) -> Result<(), PresetError> {
    let path = preset_path(id)?;
    let mut value = value.clone();
    if let Some(object) = value.as_object_mut() {
        object.remove("active");
    }
    write_json_atomic(&path, &value)
}

fn read_index() -> Result<Value, PresetError> {
    let directory = preset_dir()?;
    Ok(match read_json(&directory.join("active.json")) {
        Some(value @ Value::Object(_)) => value,
        _ => json!({}),
    })
}

fn save_index(index: &Value) -> Result<(), PresetError> {
    write_json_atomic(&preset_dir()?.join("active.json"), index)
}

fn load_preset(id: &str) -> Result<Value, PresetError> {
    let Some(data) = read_json(&preset_path(id)?) else {
        return Err(PresetError::Message(
            "that preset does not exist".to_string(),
            5,
        ));
    };
    if data.get("schema").and_then(Value::as_str) != Some(SCHEMA) {
        return Err(PresetError::Message(
            "that preset does not exist".to_string(),
            5,
        ));
    }
    Ok(data)
}

fn preset_name_taken(name: &str, exclude: &str) -> Result<bool, PresetError> {
    let lowered = name.to_lowercase();
    Ok(list_presets(None)?.iter().any(|preset| {
        preset
            .get("name")
            .and_then(Value::as_str)
            .is_some_and(|other| other.to_lowercase() == lowered)
            && preset.get("id").and_then(Value::as_str) != Some(exclude)
    }))
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(value) => value.as_f64().unwrap_or(0.0) != 0.0,
        Value::String(value) => !value.is_empty(),
        Value::Array(value) => !value.is_empty(),
        Value::Object(value) => !value.is_empty(),
    }
}

fn success(machine: bool, payload: Value, human: String) -> ExitCode {
    if machine {
        let mut outer = serde_json::Map::new();
        outer.insert("schema_version".to_string(), json!(1));
        outer.insert("ok".to_string(), json!(true));
        if let Value::Object(payload) = payload {
            for (key, value) in payload {
                outer.insert(key, value);
            }
        }
        println!("{}", Value::Object(outer));
    } else {
        println!("{human}");
    }
    ExitCode::SUCCESS
}

fn run_rename(args: &[&str]) -> Result<ExitCode, PresetError> {
    let mut output = "human";
    let mut positionals = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--output" => {
                output = args.get(i + 1).ok_or(PresetError::Fallback)?;
                i += 2;
            }
            "-h" | "--help" => return Err(PresetError::Fallback),
            arg if arg.starts_with("--") => return Err(PresetError::Fallback),
            arg => {
                positionals.push(arg);
                i += 1;
            }
        }
    }
    if positionals.len() != 2 || !matches!(output, "human" | "json") {
        return Err(PresetError::Fallback);
    }
    let machine = output == "json";
    let name = positionals[1].trim();
    if name.is_empty() || name.chars().count() > 80 || name.contains(['\r', '\n', '\0']) {
        return Err(PresetError::Message(
            "choose a name of 1 to 80 characters".to_string(),
            5,
        ));
    }
    let preset = find_preset(positionals[0])?;
    let id = preset
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if preset_name_taken(name, &id)? {
        return Err(PresetError::Message(
            "another preset already has that name".to_string(),
            5,
        ));
    }
    let mut updated = preset.clone();
    if let Some(object) = updated.as_object_mut() {
        object.insert("name".to_string(), Value::String(name.to_string()));
        object.remove("active");
    }
    write_preset_file(&id, &updated)?;
    let result = find_preset(&id)?;
    Ok(success(
        machine,
        json!({"preset": summary(&result)}),
        format!("Renamed to '{name}'."),
    ))
}

fn run_delete(args: &[&str]) -> Result<ExitCode, PresetError> {
    let mut output = "human";
    let mut reference = None::<String>;
    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--output" => {
                output = args.get(i + 1).ok_or(PresetError::Fallback)?;
                i += 2;
            }
            "-h" | "--help" => return Err(PresetError::Fallback),
            arg if arg.starts_with("--") => return Err(PresetError::Fallback),
            arg => {
                if reference.is_some() {
                    return Err(PresetError::Fallback);
                }
                reference = Some(arg.to_string());
                i += 1;
            }
        }
    }
    if !matches!(output, "human" | "json") {
        return Err(PresetError::Fallback);
    }
    let reference = reference.ok_or(PresetError::Fallback)?;
    let machine = output == "json";
    let preset = find_preset(&reference)?;
    let id = preset
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let mut index = read_index()?;
    if let Some(entries) = index.as_object_mut() {
        for entry in entries.values_mut() {
            if let Some(object) = entry.as_object_mut() {
                let mut history = object
                    .get("history")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                history.retain(|value| value.as_str() != Some(id.as_str()));
                if object.get("active").and_then(Value::as_str) == Some(id.as_str()) {
                    let next = if history.is_empty() {
                        Value::Null
                    } else {
                        history.pop().unwrap_or(Value::Null)
                    };
                    object.insert("active".to_string(), next);
                }
                object.insert("history".to_string(), Value::Array(history));
            }
        }
    }
    save_index(&index)?;
    let _ = std::fs::remove_file(preset_path(&id)?);
    let name = preset.get("name").and_then(Value::as_str).unwrap_or("");
    Ok(success(
        machine,
        json!({"deleted": id}),
        format!("Deleted '{name}'."),
    ))
}

fn run_apply(args: &[&str]) -> Result<ExitCode, PresetError> {
    let mut output = "human";
    let mut reference = None::<String>;
    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--output" => {
                output = args.get(i + 1).ok_or(PresetError::Fallback)?;
                i += 2;
            }
            "-h" | "--help" => return Err(PresetError::Fallback),
            arg if arg.starts_with("--") => return Err(PresetError::Fallback),
            arg => {
                if reference.is_some() {
                    return Err(PresetError::Fallback);
                }
                reference = Some(arg.to_string());
                i += 1;
            }
        }
    }
    if !matches!(output, "human" | "json") {
        return Err(PresetError::Fallback);
    }
    let reference = reference.ok_or(PresetError::Fallback)?;
    let machine = output == "json";
    let preset = find_preset(&reference)?;
    let id = preset
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let slot = preset
        .get("slot")
        .and_then(Value::as_str)
        .ok_or_else(|| PresetError::Message("that preset has no slot".to_string(), 5))?
        .to_string();
    let mut index = read_index()?;
    let mut entry = index
        .get(&slot)
        .filter(|value| value.is_object())
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_else(|| {
            json!({"active": null, "history": []})
                .as_object()
                .cloned()
                .unwrap_or_default()
        });
    let active = entry.get("active").cloned().unwrap_or(Value::Null);
    if active.as_str() == Some(id.as_str()) {
        let name = preset.get("name").and_then(Value::as_str).unwrap_or("");
        return Ok(success(
            machine,
            json!({"preset": summary(&preset), "notice": notice(&preset)}),
            format!(
                "'{name}' is now active. It is used the next time the model starts. Undo: strata presets undo {}",
                id.chars().take(8).collect::<String>()
            ),
        ));
    }
    if truthy(&active) {
        let mut history = entry
            .get("history")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        history.push(active.clone());
        if history.len() > 20 {
            history = history[history.len() - 20..].to_vec();
        }
        entry.insert("history".to_string(), Value::Array(history));
    }
    entry.insert("active".to_string(), Value::String(id.clone()));
    let mut result = preset.clone();
    if let Some(object) = result.as_object_mut() {
        object.insert("previous".to_string(), active);
    }
    write_preset_file(&id, &result)?;
    if let Some(entries) = index.as_object_mut() {
        entries.insert(slot, Value::Object(entry));
    }
    save_index(&index)?;
    if let Some(object) = result.as_object_mut() {
        object.insert("active".to_string(), Value::Bool(true));
    }
    let name = result.get("name").and_then(Value::as_str).unwrap_or("");
    Ok(success(
        machine,
        json!({"preset": summary(&result), "notice": notice(&result)}),
        format!(
            "'{name}' is now active. It is used the next time the model starts. Undo: strata presets undo {}",
            id.chars().take(8).collect::<String>()
        ),
    ))
}

fn run_undo(args: &[&str]) -> Result<ExitCode, PresetError> {
    let mut output = "human";
    let mut reference = None::<String>;
    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--config" => return Err(PresetError::Fallback),
            "--output" => {
                output = args.get(i + 1).ok_or(PresetError::Fallback)?;
                i += 2;
            }
            "-h" | "--help" => return Err(PresetError::Fallback),
            arg if arg.starts_with("--") => return Err(PresetError::Fallback),
            arg => {
                if reference.is_some() {
                    return Err(PresetError::Fallback);
                }
                reference = Some(arg.to_string());
                i += 1;
            }
        }
    }
    if !matches!(output, "human" | "json") {
        return Err(PresetError::Fallback);
    }
    let reference = reference.ok_or(PresetError::Fallback)?;
    let machine = output == "json";
    let mut index = read_index()?;
    let slot = if index.get(&reference).is_some() {
        reference
    } else {
        find_preset(&reference)?
            .get("slot")
            .and_then(Value::as_str)
            .ok_or_else(|| PresetError::Message("that preset has no slot".to_string(), 5))?
            .to_string()
    };
    let Some(Value::Object(mut entry)) = index.get(&slot).cloned() else {
        return Err(PresetError::Message(
            "there is nothing to undo".to_string(),
            5,
        ));
    };
    let active = entry.get("active").cloned().unwrap_or(Value::Null);
    let mut history = entry
        .get("history")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if history.is_empty() && active.is_null() {
        return Err(PresetError::Message(
            "there is nothing to undo".to_string(),
            5,
        ));
    }
    let mut pending = None::<String>;
    if history.is_empty() {
        entry.insert("active".to_string(), Value::Null);
    } else {
        let previous = history.pop().unwrap_or(Value::Null);
        entry.insert("history".to_string(), Value::Array(history));
        let next = match previous.as_str() {
            Some(id) if preset_path(id)?.is_file() => Value::String(id.to_string()),
            _ => Value::Null,
        };
        if let Some(id) = next.as_str() {
            pending = Some(id.to_string());
        }
        entry.insert("active".to_string(), next);
    }
    if let Some(entries) = index.as_object_mut() {
        entries.insert(slot, Value::Object(entry));
    }
    save_index(&index)?;
    let back = match pending {
        Some(id) => Some(load_preset(&id)?),
        None => None,
    };
    let (payload, human) = match &back {
        Some(preset) => (
            json!({"active": summary(preset)}),
            format!(
                "Back to '{}'.",
                preset.get("name").and_then(Value::as_str).unwrap_or("")
            ),
        ),
        None => (
            json!({"active": null}),
            "Back to the standard settings.".to_string(),
        ),
    };
    Ok(success(machine, payload, human))
}

fn run_export(args: &[&str]) -> Result<ExitCode, PresetError> {
    let mut output = "human";
    let mut file = None::<String>;
    let mut reference = None::<String>;
    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--file" => {
                file = Some(args.get(i + 1).ok_or(PresetError::Fallback)?.to_string());
                i += 2;
            }
            "--output" => {
                output = args.get(i + 1).ok_or(PresetError::Fallback)?;
                i += 2;
            }
            "-h" | "--help" => return Err(PresetError::Fallback),
            arg if arg.starts_with("--") => return Err(PresetError::Fallback),
            arg => {
                if reference.is_some() {
                    return Err(PresetError::Fallback);
                }
                reference = Some(arg.to_string());
                i += 1;
            }
        }
    }
    if !matches!(output, "human" | "json") {
        return Err(PresetError::Fallback);
    }
    let reference = reference.ok_or(PresetError::Fallback)?;
    let machine = output == "json";
    let mut preset = find_preset(&reference)?;
    if let Some(object) = preset.as_object_mut() {
        object.remove("active");
    }
    let text = serde_json::to_string_pretty(&preset)
        .map_err(|error| PresetError::Message(error.to_string(), 2))?;
    if let Some(file) = file {
        std::fs::write(&file, &text).map_err(io_error)?;
        Ok(success(
            machine,
            json!({"file": file}),
            format!("Wrote {file}"),
        ))
    } else {
        println!("{text}");
        Ok(ExitCode::SUCCESS)
    }
}

fn fail(message: String, code: u8, machine: bool) -> ExitCode {
    if machine {
        println!(
            "{}",
            json!({"schema_version": 1, "ok": false, "error": {"code": code, "message": message}})
        );
    } else {
        eprintln!("strata: {message}");
    }
    ExitCode::from(code)
}

pub fn run(args: &[OsString]) -> Option<ExitCode> {
    let words: Vec<&str> = args
        .iter()
        .map(|a| a.to_str())
        .collect::<Option<Vec<_>>>()?;
    let command = words.first().copied()?;
    if !matches!(
        command,
        "list" | "show" | "rename" | "delete" | "apply" | "undo" | "export"
    ) {
        return None;
    }
    if !cfg!(unix) && matches!(command, "rename" | "delete" | "apply" | "undo") {
        return None;
    }
    let rest = &words[1..];
    let machine = rest
        .windows(2)
        .any(|pair| pair[0] == "--output" && pair[1] == "json");
    let result = match command {
        "list" => run_list(rest),
        "show" => run_show(rest),
        "rename" => run_rename(rest),
        "delete" => run_delete(rest),
        "apply" => run_apply(rest),
        "undo" => run_undo(rest),
        _ => run_export(rest),
    };
    match result {
        Ok(code) => Some(code),
        Err(PresetError::Fallback) => None,
        Err(PresetError::Message(message, code)) => Some(fail(message, code, machine)),
    }
}
