//! `strata presets list|show`: read the saved tuning presets without importing Python.
//!
//! The store is `strata_control/presets.py`: one JSON file per preset beside the profile folder, `active.json` naming
//! the active preset per slot, and a summary shape used by the CLI and the desktop app.  This port covers the read-only
//! commands for now; the mutating subcommands keep the Python path.

use std::collections::HashSet;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use serde_json::{json, Value};

const SCHEMA: &str = "strata.preset/1";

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
    if !matches!(command, "list" | "show") {
        return None;
    }
    let rest = &words[1..];
    let machine = rest
        .windows(2)
        .any(|pair| pair[0] == "--output" && pair[1] == "json");
    let result = match command {
        "list" => run_list(rest),
        _ => run_show(rest),
    };
    match result {
        Ok(code) => Some(code),
        Err(PresetError::Fallback) => None,
        Err(PresetError::Message(message, code)) => Some(fail(message, code, machine)),
    }
}
