use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::harness::{RenderedFile, pretty};

/// The line end a text file is written with on this system.
const LINE_END: &str = if cfg!(windows) { "\r\n" } else { "\n" };

/// The output cap older Strata versions wrote on every window: a generated default, never the person's choice.
const OLD_OUTPUT_CAP: i64 = 4096;

/// What writing one file did: `created`, `replaced`, `merged`, `unchanged`, or with a dry run `would_create`, `would_replace`,
/// `would_merge`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Written {
    pub path: PathBuf,
    pub backup: Option<PathBuf>,
    pub action: &'static str,
}

/// How to write a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteOptions {
    /// Copy a file that exists to `<name>.strata-bak-<time>` first.
    pub backup: bool,
    /// Leave alone a file that already holds exactly what would be written (no write, no backup).
    pub if_unchanged: bool,
    /// Change nothing on disk; say what would be done.
    pub dry_run: bool,
}

/// A path whose leading `~` is the home folder.
pub fn expand(path: &str, home: &Path) -> PathBuf {
    match path.strip_prefix('~') {
        Some("") => home.to_path_buf(),
        Some(rest) if rest.starts_with(['/', '\\']) => home.join(&rest[1..]),
        _ => PathBuf::from(path),
    }
}

/// `new` laid over `old`: objects are merged key by key (the new value wins), anything else is replaced.
fn merge(old: &Value, new: &Value) -> Value {
    match (old, new) {
        (Value::Object(old), Value::Object(new)) => {
            let mut out = old.clone();
            for (key, value) in new {
                let merged = old
                    .get(key)
                    .map_or_else(|| value.clone(), |was| merge(was, value));
                out.insert(key.clone(), merged);
            }
            Value::Object(out)
        }
        _ => new.clone(),
    }
}

/// Whether Python reads `value` as true: not null, false, zero or empty.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// The key of the providers of a config: `providers` (OpenCode v2) when it is set, else `provider` (v1).
fn providers_key(config: &Value) -> &'static str {
    if truthy(&config["providers"]) {
        "providers"
    } else {
        "provider"
    }
}

/// A cap the person set in the config being rewritten stays, and so does a larger one from a newer Strata; the 4,096 older versions
/// wrote on every window is replaced (OpenCode's `limit.output`, Claude Code's `CLAUDE_CODE_MAX_OUTPUT_TOKENS`).
fn keep_output_cap(old: &Value, merged: &mut Value) {
    if !(old.is_object() && merged.is_object()) {
        return;
    }
    let kept: Vec<(String, Value)> = old[providers_key(old)]["strata"]["models"]
        .as_object()
        .map(|models| {
            models
                .iter()
                .map(|(name, entry)| (name.clone(), entry["limit"]["output"].clone()))
                .filter(|(_, was)| {
                    (was.is_i64() || was.is_u64()) && was.as_i64() != Some(OLD_OUTPUT_CAP)
                })
                .collect()
        })
        .unwrap_or_default();
    let key = providers_key(merged);
    if let Some(models) = merged
        .get_mut(key)
        .and_then(|p| p.get_mut("strata"))
        .and_then(|s| s.get_mut("models"))
        .and_then(Value::as_object_mut)
    {
        for (name, was) in kept {
            if let Some(limit) = models
                .get_mut(&name)
                .and_then(|entry| entry.get_mut("limit"))
                .and_then(Value::as_object_mut)
            {
                limit.insert("output".to_owned(), was);
            }
        }
    }
    let was_env = &old["env"]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"];
    let generated = was_env.as_str() == Some("4096") || was_env.as_i64() == Some(OLD_OUTPUT_CAP);
    if !was_env.is_null() && !generated {
        if let Some(env) = merged.get_mut("env").and_then(Value::as_object_mut) {
            env.insert("CLAUDE_CODE_MAX_OUTPUT_TOKENS".to_owned(), was_env.clone());
        }
    }
}

/// The file's text read as UTF-8 JSON (a byte order mark allowed), or None.
fn read_json(path: &Path) -> io::Result<Option<Value>> {
    let bytes = fs::read(path)?;
    let bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&bytes);
    Ok(std::str::from_utf8(bytes)
        .ok()
        .and_then(|text| serde_json::from_str(text).ok()))
}

/// Private to the user: the file can hold the API key.
fn private(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
    #[cfg(not(unix))]
    let _ = path;
}

/// Writes one rendered file. A file that exists is copied to a backup first; a JSON file with `merge` keeps the keys it already had
/// (the new ones win on the same key). With `if_unchanged`, a file that already holds exactly the bytes this would write (after the
/// merge) is left alone. With `dry_run`, nothing on disk changes and the planned action is returned.
pub fn write_file(file: &RenderedFile, home: &Path, options: WriteOptions) -> io::Result<Written> {
    let path = expand(&file.path, home);
    let existed = path.is_file();
    let merging = existed && file.merge && file.kind == "json";
    let mut text = file.text.clone();
    if merging {
        if let (Some(old), Ok(new)) = (read_json(&path)?, serde_json::from_str::<Value>(&file.text))
        {
            let mut merged = merge(&old, &new);
            keep_output_cap(&old, &mut merged);
            text = pretty(&merged);
        }
    }
    if !text.ends_with('\n') {
        text.push('\n');
    }
    let bytes = text.replace('\n', LINE_END);
    if existed && options.if_unchanged && fs::read(&path).is_ok_and(|now| now == bytes.as_bytes()) {
        if !options.dry_run {
            private(&path);
        }
        return Ok(Written {
            path,
            backup: None,
            action: "unchanged",
        });
    }
    let backup = (existed && options.backup).then(|| {
        let stamp = chrono::Local::now().format("%Y%m%d-%H%M%S");
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        path.with_file_name(format!("{name}.strata-bak-{stamp}"))
    });
    let action = match (merging, existed, options.dry_run) {
        (true, _, false) => "merged",
        (true, _, true) => "would_merge",
        (false, true, false) => "replaced",
        (false, true, true) => "would_replace",
        (false, false, false) => "created",
        (false, false, true) => "would_create",
    };
    if options.dry_run {
        return Ok(Written {
            path,
            backup,
            action,
        });
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    if let Some(backup) = &backup {
        fs::copy(&path, backup)?;
        if let Ok(modified) = fs::metadata(&path).and_then(|m| m.modified()) {
            let _ = fs::File::options()
                .write(true)
                .open(backup)
                .and_then(|f| f.set_modified(modified));
        }
    }
    fs::write(&path, bytes)?;
    private(&path);
    Ok(Written {
        path,
        backup,
        action,
    })
}

/// The system's words for a failed file operation, without Rust's `(os error N)`.
pub fn reason(error: &io::Error) -> String {
    let text = error.to_string();
    text.rsplit_once(" (os error ")
        .map_or(text.clone(), |(words, _)| words.to_owned())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::harness::{find, render, target};

    const PLAIN: WriteOptions = WriteOptions {
        backup: true,
        if_unchanged: false,
        dry_run: false,
    };

    fn file(path: &Path, text: &str, merge: bool) -> RenderedFile {
        RenderedFile {
            path: path.to_string_lossy().into_owned(),
            kind: if merge { "json" } else { "toml" }.to_owned(),
            merge,
            text: text.to_owned(),
        }
    }

    fn backups(dir: &Path) -> usize {
        fs::read_dir(dir)
            .unwrap()
            .filter(|e| {
                e.as_ref()
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .contains(".strata-bak-")
            })
            .count()
    }

    #[test]
    fn a_write_creates_replaces_with_a_backup_and_merges() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let opencode = render(
            find("opencode").unwrap(),
            &target(
                "http://127.0.0.1:8080",
                "sk-x1234567890abc",
                "m",
                None,
                false,
            ),
        );
        let target = home.join(".config/opencode/opencode.json");
        fs::create_dir_all(target.parent().unwrap()).unwrap();
        fs::write(
            &target,
            r#"{"theme": "dark", "providers": {"other": {"a": 1}}}"#,
        )
        .unwrap();
        let written = write_file(&opencode.files[0], home, PLAIN).unwrap();
        assert_eq!(written.action, "merged");
        let data: Value = serde_json::from_str(&fs::read_to_string(&target).unwrap()).unwrap();
        assert_eq!(data["theme"], "dark");
        assert!(data["providers"]["other"].is_object() && data["providers"]["strata"].is_object());
        let backup = written.backup.unwrap();
        assert!(
            backup
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("opencode.json.strata-bak-")
        );
        let kept: Value = serde_json::from_str(&fs::read_to_string(backup).unwrap()).unwrap();
        assert_eq!(kept["theme"], "dark");
        let toml = home.join("app.toml");
        let first = write_file(&file(&toml, "keep = true", false), home, PLAIN).unwrap();
        assert_eq!((first.action, first.backup), ("created", None));
        assert_eq!(
            fs::read_to_string(&toml).unwrap(),
            format!("keep = true{LINE_END}")
        );
        assert_eq!(
            write_file(&file(&toml, "keep = true\n", false), home, PLAIN)
                .unwrap()
                .action,
            "replaced"
        );
        assert_eq!(backups(home), 1);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(&toml).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        let pasted = file(&home.join("not-json.json"), r#"{"a": 1}"#, true);
        fs::write(home.join("not-json.json"), "not json").unwrap();
        assert_eq!(write_file(&pasted, home, PLAIN).unwrap().action, "merged");
        assert_eq!(
            fs::read_to_string(home.join("not-json.json")).unwrap(),
            format!("{{\"a\": 1}}{LINE_END}")
        );
    }

    #[test]
    fn if_unchanged_compares_the_bytes_after_the_merge() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let unchanged = WriteOptions {
            if_unchanged: true,
            ..PLAIN
        };
        let toml = home.join("app.toml");
        let spec = file(&toml, "keep = true\n", false);
        assert_eq!(
            write_file(&spec, home, unchanged).unwrap().action,
            "created"
        );
        assert_eq!(
            write_file(&spec, home, unchanged).unwrap().action,
            "unchanged"
        );
        assert_eq!(backups(home), 0);
        assert_eq!(write_file(&spec, home, PLAIN).unwrap().action, "replaced");
        assert_eq!(backups(home), 1);
        let other = if LINE_END == "\n" {
            "keep = true\r\n"
        } else {
            "keep = true\n"
        };
        fs::write(&toml, other).unwrap();
        assert_eq!(
            write_file(&spec, home, unchanged).unwrap().action,
            "replaced"
        );
        fs::write(&toml, format!("\u{feff}keep = true{LINE_END}")).unwrap();
        assert_eq!(
            write_file(&spec, home, unchanged).unwrap().action,
            "replaced"
        );
        assert_eq!(
            fs::read(&toml).unwrap(),
            format!("keep = true{LINE_END}").into_bytes()
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&toml, fs::Permissions::from_mode(0o644)).unwrap();
            assert_eq!(
                write_file(&spec, home, unchanged).unwrap().action,
                "unchanged"
            );
            assert_eq!(
                fs::metadata(&toml).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        let config = home.join("settings.json");
        let merged = file(
            &config,
            &pretty(&json!({"provider": {"strata": {"api": "http://x"}}})),
            true,
        );
        write_file(&merged, home, PLAIN).unwrap();
        let before = backups(home);
        assert_eq!(
            write_file(&merged, home, unchanged).unwrap().action,
            "unchanged"
        );
        assert_eq!(backups(home), before);
    }

    #[test]
    fn a_dry_run_changes_nothing_and_names_the_plan() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let dry = WriteOptions {
            dry_run: true,
            ..PLAIN
        };
        let path = home.join(".cline/strata-provider.json");
        let spec = file(&path, r#"{"a": 1}"#, true);
        let plan = write_file(&spec, home, dry).unwrap();
        assert_eq!((plan.action, plan.backup.is_none()), ("would_create", true));
        assert!(!path.exists());
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, "{\"custom\": true}\n").unwrap();
        let plan = write_file(&spec, home, dry).unwrap();
        assert_eq!(plan.action, "would_merge");
        assert!(!plan.backup.unwrap().exists());
        assert_eq!(fs::read_to_string(&path).unwrap(), "{\"custom\": true}\n");
        let toml = home.join("app.toml");
        fs::write(&toml, "x").unwrap();
        assert_eq!(
            write_file(&file(&toml, "y", false), home, dry)
                .unwrap()
                .action,
            "would_replace"
        );
    }

    #[test]
    fn a_rewrite_keeps_the_cap_the_person_chose() {
        let opencode = |old: Option<Value>| {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("opencode.json");
            if let Some(old) = old {
                fs::write(&path, old.to_string()).unwrap();
            }
            let mut spec = render(
                find("opencode").unwrap(),
                &target("http://127.0.0.1:18900", "", "m", Some(131072), false),
            )
            .files
            .remove(0);
            spec.path = path.to_string_lossy().into_owned();
            write_file(
                &spec,
                dir.path(),
                WriteOptions {
                    backup: false,
                    ..PLAIN
                },
            )
            .unwrap();
            let data: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
            (
                data["providers"]["strata"]["models"]["m"]["limit"]["output"].clone(),
                data["theme"].clone(),
            )
        };
        let old = |key: &str, output: Value| json!({"theme": "mine", key: {"strata": {"models": {"m": {"limit": {"context": 131072, "input": 126976, "output": output}}}}}});
        assert_eq!(
            opencode(Some(old("providers", json!(4096)))),
            (json!(16384), json!("mine"))
        );
        assert_eq!(opencode(Some(old("providers", json!(8192)))).0, json!(8192));
        assert_eq!(
            opencode(Some(old("providers", json!(32768)))).0,
            json!(32768)
        );
        assert_eq!(
            opencode(Some(old("provider", json!(32768)))).0,
            json!(32768)
        );
        assert_eq!(opencode(Some(old("provider", json!(4096)))).0, json!(16384));
        assert_eq!(opencode(None).0, json!(16384));
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.json");
        fs::write(
            &path,
            r#"{"env": {"CLAUDE_CODE_MAX_OUTPUT_TOKENS": "32000", "X": "1"}}"#,
        )
        .unwrap();
        let mut spec = render(
            find("claude-code").unwrap(),
            &target("http://127.0.0.1:18900", "", "m", Some(131072), false),
        )
        .files
        .remove(0);
        spec.path = path.to_string_lossy().into_owned();
        write_file(
            &spec,
            dir.path(),
            WriteOptions {
                backup: false,
                ..PLAIN
            },
        )
        .unwrap();
        let env =
            serde_json::from_str::<Value>(&fs::read_to_string(&path).unwrap()).unwrap()["env"]
                .clone();
        assert_eq!(
            (
                env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"].clone(),
                env["X"].clone()
            ),
            (json!("32000"), json!("1"))
        );
        fs::write(
            &path,
            r#"{"env": {"CLAUDE_CODE_MAX_OUTPUT_TOKENS": "4096"}}"#,
        )
        .unwrap();
        write_file(
            &spec,
            dir.path(),
            WriteOptions {
                backup: false,
                ..PLAIN
            },
        )
        .unwrap();
        let env =
            serde_json::from_str::<Value>(&fs::read_to_string(&path).unwrap()).unwrap()["env"]
                .clone();
        assert_eq!(env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], json!("16384"));
    }

    #[test]
    fn the_home_folder_and_the_reason_of_a_failure() {
        let home = Path::new("/home/me");
        assert_eq!(
            expand("~/.codex/config.toml", home),
            home.join(".codex/config.toml")
        );
        assert_eq!(expand("~", home), home.to_path_buf());
        assert_eq!(expand("/etc/x", home), PathBuf::from("/etc/x"));
        assert_eq!(expand("~other/x", home), PathBuf::from("~other/x"));
        assert_eq!(
            reason(&io::Error::from_raw_os_error(2)),
            io::Error::from_raw_os_error(2)
                .to_string()
                .split(" (os error")
                .next()
                .unwrap()
        );
    }
}
