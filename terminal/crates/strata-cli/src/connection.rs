//! `strata connection list|show`: read the saved read-only monitor connections without importing Python.
//!
//! The store's rules are `strata_cli/connections.py`: one JSON file per connection under the owner-only connection folder,
//! a canonical URL and prefix, a reference to a credential environment variable (never the secret), and a content revision.
//! This port covers the read-only commands for now; `create`, `set`, `config` and Windows keep the Python path.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const DEFAULT_MAX: usize = 100;

#[derive(Debug)]
pub(crate) enum ConnError {
    Message(String, u8),
    Fallback,
}

#[derive(Clone)]
struct Record {
    schema_version: u64,
    id: String,
    url: String,
    prefix: String,
    credential_env: String,
}

impl Record {
    fn value(&self) -> Value {
        json!({
            "schema_version": self.schema_version,
            "id": self.id,
            "url": self.url,
            "prefix": self.prefix,
            "credential_env": self.credential_env,
        })
    }
}

fn home() -> Result<PathBuf, ConnError> {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .ok_or(ConnError::Fallback)
}

fn expand_tilde(path: &Path) -> Result<PathBuf, ConnError> {
    let text = path.to_str().ok_or(ConnError::Fallback)?;
    if text == "~" || text.starts_with("~/") {
        let mut out = home()?;
        out.push(&text[1..].trim_start_matches('/'));
        Ok(out)
    } else if text.starts_with('~') {
        Err(ConnError::Fallback)
    } else {
        Ok(path.to_path_buf())
    }
}

fn owner_ok(path: &Path, meta: &std::fs::Metadata, is_dir: bool) -> Result<(), ConnError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let uid = unsafe { libc::geteuid() };
        if meta.uid() != uid {
            return Err(ConnError::Fallback); // the Python path names the owner and the chown command
        }
        if meta.mode() & 0o077 == 0 {
            return Ok(());
        }
        let want = if is_dir { 0o700 } else { 0o600 };
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(want));
        // A filesystem that cannot keep modes is a note in Python and goes on; this path goes on too.
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let _ = (path, meta, is_dir);
        Err(ConnError::Fallback)
    }
}

fn connection_dir(create: bool) -> Result<PathBuf, ConnError> {
    let dir = if let Some(explicit) = std::env::var_os("STRATA_CONNECTION_DIR") {
        let p = expand_tilde(&PathBuf::from(explicit))?;
        if !p.is_absolute() {
            return Err(ConnError::Message(
                "STRATA_CONNECTION_DIR must be absolute".to_string(),
                2,
            ));
        }
        p
    } else {
        let base = std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| home().unwrap_or_default().join(".config"));
        base.join("strata").join("connections")
    };
    if let Ok(meta) = std::fs::symlink_metadata(&dir) {
        if !meta.file_type().is_dir() {
            return Err(ConnError::Message(
                "connection directory must be owner-only".to_string(),
                5,
            ));
        }
        owner_ok(&dir, &meta, true)?;
    } else if create {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::create_dir_all(&dir).map_err(|_| {
                ConnError::Message("connection directory cannot be created".to_string(), 5)
            })?;
            let _ = std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700));
        }
        if let Ok(meta) = std::fs::symlink_metadata(&dir) {
            owner_ok(&dir, &meta, true)?;
        }
    }
    Ok(dir)
}

fn valid_name(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(c) if c.is_ascii_lowercase() => {}
        _ => return false,
    }
    name.len() <= 64
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
}

fn valid_credential(value: &str) -> bool {
    let mut chars = value.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    value.len() <= 128 && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn prefix_path(value: &str) -> Result<String, ()> {
    if value.len() > 256 {
        return Err(());
    }
    if value.is_empty() || value == "/" {
        return Ok(String::new());
    }
    let parts: Vec<&str> = value.split('/').collect();
    if parts.first().copied() != Some("") || parts.len() < 2 {
        return Err(());
    }
    for part in &parts[1..] {
        if part.is_empty()
            || *part == "."
            || *part == ".."
            || !part
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '~' | '-'))
        {
            return Err(());
        }
    }
    Ok(value.to_string())
}

fn is_loopback(host: &str) -> bool {
    matches!(host, "localhost" | "127.0.0.1" | "::1")
}

/// `server_url` from client.py: the canonical server root, or the Python error wording. An HTTP URL to a non-loopback
/// host is left to the Python path (it knows every local address of this computer).
fn server_url(raw: &str) -> Result<String, ConnError> {
    let generic = || {
        ConnError::Message(
            "URL must be an http(s) server root without embedded credentials".to_string(),
            2,
        )
    };
    let Some(pos) = raw.find("://") else {
        return Err(generic());
    };
    let scheme = raw[..pos].to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return Err(generic());
    }
    let rest = &raw[pos + 3..];
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..end];
    let tail = &rest[end..];
    if authority.contains('@') || authority.is_empty() {
        return Err(generic());
    }
    if tail.contains('?') || tail.contains('#') || !(tail.is_empty() || tail == "/") {
        return Err(ConnError::Message(
            "URL must be the server root, without a path, query or fragment".to_string(),
            2,
        ));
    }
    let (host, port) = if let Some(inside) = authority.strip_prefix('[') {
        let Some(close) = inside.find(']') else {
            return Err(generic());
        };
        let host = inside[..close].to_ascii_lowercase();
        let after = &inside[close + 1..];
        let port = if after.is_empty() {
            None
        } else if let Some(p) = after.strip_prefix(':') {
            if p.is_empty() {
                None
            } else {
                Some(p)
            }
        } else {
            return Err(generic());
        };
        (host, port)
    } else {
        if authority.matches(':').count() > 1 {
            return Err(generic());
        }
        match authority.split_once(':') {
            Some((host, port)) => (
                host.to_ascii_lowercase(),
                if port.is_empty() { None } else { Some(port) },
            ),
            None => (authority.to_ascii_lowercase(), None),
        }
    };
    if host.is_empty() {
        return Err(generic());
    }
    let port = match port {
        None => None,
        Some(text) => {
            let parsed: u32 = text
                .parse()
                .map_err(|_| ConnError::Message("invalid server port".to_string(), 2))?;
            if parsed > 65535 {
                return Err(ConnError::Message("invalid server port".to_string(), 2));
            }
            Some(parsed)
        }
    };
    if scheme == "http" && !is_loopback(&host) {
        return Err(ConnError::Fallback); // local addresses of this PC are the Python path's knowledge
    }
    let display_host = if host.contains(':') {
        format!("[{host}]")
    } else {
        host
    };
    Ok(format!(
        "{scheme}://{display_host}{}",
        port.map(|p| format!(":{p}")).unwrap_or_default()
    ))
}

fn validate_record(value: &Value, expected: Option<&str>) -> Result<Record, ConnError> {
    let bad = |message: &str, code: u8| ConnError::Message(message.to_string(), code);
    let Some(object) = value.as_object() else {
        return Err(bad("connection has an unsupported schema", 5));
    };
    const KEYS: [&str; 5] = ["schema_version", "id", "url", "prefix", "credential_env"];
    if object.len() != KEYS.len() || !KEYS.iter().all(|k| object.contains_key(*k)) {
        return Err(bad("connection has an unsupported schema", 5));
    }
    if object.get("schema_version").and_then(Value::as_u64) != Some(1)
        || object.get("schema_version").and_then(Value::as_i64) != Some(1)
    {
        return Err(bad("connection has an unsupported schema version", 5));
    }
    let id = object
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| bad("connection has an unsupported schema", 5))?;
    if !valid_name(id) {
        return Err(bad(
            "connection name must use lowercase a-z, 0-9, _ or - and start with a letter",
            2,
        ));
    }
    if expected.is_some_and(|name| name != id) {
        return Err(bad("connection ID does not match its filename", 5));
    }
    let raw_url = object
        .get("url")
        .and_then(Value::as_str)
        .ok_or_else(|| bad("connection URL must be a safe server root", 5))?;
    let url = server_url(raw_url).map_err(|e| match e {
        ConnError::Fallback => ConnError::Fallback,
        ConnError::Message(_, _) => bad("connection URL must be a safe server root", 5),
    })?;
    let raw_prefix = object
        .get("prefix")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            bad(
                "connection prefix must use simple /path segments without traversal",
                5,
            )
        })?;
    let prefix = prefix_path(raw_prefix).map_err(|_| {
        bad(
            "connection prefix must use simple /path segments without traversal",
            5,
        )
    })?;
    let credential_env = object
        .get("credential_env")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            bad(
                "credential reference must be an ASCII environment variable name",
                5,
            )
        })?;
    if !valid_credential(credential_env) {
        return Err(bad(
            "credential reference must be an ASCII environment variable name",
            5,
        ));
    }
    if url != raw_url || prefix != raw_prefix {
        return Err(bad("connection URL or prefix is not canonical", 5));
    }
    Ok(Record {
        schema_version: 1,
        id: id.to_string(),
        url,
        prefix,
        credential_env: credential_env.to_string(),
    })
}

fn revision(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    hex::encode(&digest[..8])
}

fn record_bytes(record: &Record) -> Result<Vec<u8>, ConnError> {
    let mut map = std::collections::BTreeMap::new();
    map.insert("schema_version", Value::from(record.schema_version));
    map.insert("id", Value::from(record.id.clone()));
    map.insert("url", Value::from(record.url.clone()));
    map.insert("prefix", Value::from(record.prefix.clone()));
    map.insert("credential_env", Value::from(record.credential_env.clone()));
    let mut data = serde_json::to_string_pretty(&map)
        .map_err(|_| ConnError::Message("connection record is not JSON".to_string(), 5))?;
    data.push('\n');
    if data.len() > 4096 {
        return Err(ConnError::Message(
            "connection record exceeds 4 KiB".to_string(),
            5,
        ));
    }
    Ok(data.into_bytes())
}

fn create(
    name: &str,
    url: &str,
    prefix: &str,
    credential_env: &str,
) -> Result<(Record, String), ConnError> {
    let bad_name = || {
        ConnError::Message(
            "connection name must use lowercase a-z, 0-9, _ or - and start with a letter"
                .to_string(),
            2,
        )
    };
    if !valid_name(name) {
        return Err(bad_name());
    }
    let url = server_url(url)?;
    let prefix = prefix_path(prefix).map_err(|_| {
        ConnError::Message(
            "connection prefix must use a short URL path or simple /path segments".to_string(),
            2,
        )
    })?;
    if !valid_credential(credential_env) {
        return Err(ConnError::Message(
            "credential reference must be an ASCII environment variable name".to_string(),
            2,
        ));
    }
    let record = Record {
        schema_version: 1,
        id: name.to_string(),
        url,
        prefix,
        credential_env: credential_env.to_string(),
    };
    let data = record_bytes(&record)?;
    let directory = connection_dir(true)?;
    let path = directory.join(format!("{name}.json"));
    let mut file = {
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
            .map_err(|e| {
                if e.kind() == std::io::ErrorKind::AlreadyExists {
                    ConnError::Message(format!("connection '{name}' already exists"), 2)
                } else {
                    ConnError::Message("connection file is unwritable".to_string(), 5)
                }
            })?
    };
    use std::io::Write;
    if let Err(e) = file.write_all(&data).and_then(|_| file.sync_all()) {
        let _ = std::fs::remove_file(&path);
        return Err(ConnError::Message(
            format!("connection file is unwritable ({e})"),
            5,
        ));
    }
    Ok((record, revision(&data)))
}

fn lock_name(name: &str) -> Result<std::fs::File, ConnError> {
    use std::os::unix::fs::OpenOptionsExt;
    let directory = connection_dir(true)?;
    let path = directory.join(format!(".{name}.lock"));
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .custom_flags(libc::O_NOFOLLOW)
        .mode(0o600)
        .open(&path)
        .map_err(|_| ConnError::Message("connection lock cannot be opened".to_string(), 5))?;
    let meta = file
        .metadata()
        .map_err(|_| ConnError::Message("connection lock cannot be read".to_string(), 5))?;
    if !meta.file_type().is_file() {
        return Err(ConnError::Message(
            "connection lock must be owner-only".to_string(),
            5,
        ));
    }
    owner_ok(&path, &meta, false)?;
    let fd = std::os::unix::io::AsRawFd::as_raw_fd(&file);
    let locked = unsafe { libc::flock(fd, libc::LOCK_EX) };
    if locked != 0 {
        return Err(ConnError::Message(
            "connection lock cannot be taken".to_string(),
            5,
        ));
    }
    Ok(file)
}

fn replace_record(path: &Path, data: &[u8]) -> Result<(), ConnError> {
    use std::io::Write;
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    let parent = path
        .parent()
        .ok_or_else(|| ConnError::Message("connection file is unwritable".to_string(), 5))?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let temp = parent.join(format!(
        ".{}.{}.tmp",
        path.file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("connection"),
        stamp
    ));
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&temp)
        .map_err(|_| ConnError::Message("connection file is unwritable".to_string(), 5))?;
    let result = file.write_all(data).and_then(|_| file.sync_all());
    drop(file);
    if result.is_err() {
        let _ = std::fs::remove_file(&temp);
        return Err(ConnError::Message(
            "connection file is unwritable".to_string(),
            5,
        ));
    }
    if let Err(e) = std::fs::rename(&temp, path) {
        let _ = std::fs::remove_file(&temp);
        return Err(ConnError::Message(
            format!("connection file is unwritable ({e})"),
            5,
        ));
    }
    if let Ok(dir) = std::fs::File::open(parent) {
        let _ = dir.sync_all();
    }
    let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    Ok(())
}

fn propose(name: &str, assignment: &str) -> Result<(Record, String), ConnError> {
    let (current, revision) = load(name)?;
    let Some((key, raw)) = assignment.split_once('=') else {
        return Err(ConnError::Message(
            "expected url=ROOT, prefix=/PATH or credential_env=ENV_NAME".to_string(),
            2,
        ));
    };
    if !matches!(key, "url" | "prefix" | "credential_env") {
        return Err(ConnError::Message(
            "expected url=ROOT, prefix=/PATH or credential_env=ENV_NAME".to_string(),
            2,
        ));
    }
    let mut candidate = current.clone();
    match key {
        "url" => candidate.url = server_url(raw)?,
        "prefix" => {
            candidate.prefix = prefix_path(raw).map_err(|_| {
                let message = if raw.len() > 256 {
                    "connection prefix must be a short URL path"
                } else {
                    "connection prefix must use simple /path segments without traversal"
                };
                ConnError::Message(message.to_string(), 2)
            })?;
        }
        _ => {
            if !valid_credential(raw) {
                return Err(ConnError::Message(
                    "credential reference must be an ASCII environment variable name".to_string(),
                    2,
                ));
            }
            candidate.credential_env = raw.to_string();
        }
    }
    let checked = validate_record(&candidate.value(), Some(name))?;
    Ok((checked, revision))
}

fn save(
    name: &str,
    value: &Record,
    expected_revision: &str,
) -> Result<(Record, String), ConnError> {
    if expected_revision.len() != 16
        || !expected_revision
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
    {
        return Err(ConnError::Message(
            "connection revision must be 16 lowercase hex characters".to_string(),
            2,
        ));
    }
    let _lock = lock_name(name)?;
    let (current, current_revision) = load(name)?;
    if current_revision != expected_revision {
        return Err(ConnError::Message(
            "connection changed since preview; inspect it again".to_string(),
            6,
        ));
    }
    if current.value() == value.value() {
        return Ok((current, current_revision));
    }
    let data = record_bytes(value)?;
    let path = connection_dir(false)?.join(format!("{name}.json"));
    replace_record(&path, &data)?;
    Ok((value.clone(), revision(&data)))
}

fn load(name: &str) -> Result<(Record, String), ConnError> {
    if !valid_name(name) {
        return Err(ConnError::Message(
            "connection name must use lowercase a-z, 0-9, _ or - and start with a letter"
                .to_string(),
            2,
        ));
    }
    let path = connection_dir(false)?.join(format!("{name}.json"));
    let meta = match std::fs::symlink_metadata(&path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(ConnError::Message(
                format!("connection '{name}' is not saved; use strata connection create"),
                5,
            ));
        }
        Err(_) => {
            return Err(ConnError::Message(
                "connection file is unreadable".to_string(),
                5,
            ))
        }
    };
    if !meta.file_type().is_file() || meta.len() > 4096 {
        return Err(ConnError::Message(
            "connection file must be a private regular file under 4 KiB".to_string(),
            5,
        ));
    }
    owner_ok(&path, &meta, false)?;
    let bytes = std::fs::read(&path)
        .map_err(|_| ConnError::Message("connection file is unreadable".to_string(), 5))?;
    let text = std::str::from_utf8(&bytes)
        .map_err(|_| ConnError::Message("connection file is unreadable".to_string(), 5))?;
    let value: Value = serde_json::from_str(text)
        .map_err(|_| ConnError::Message("connection file is unreadable".to_string(), 5))?;
    let record = validate_record(&value, Some(name)).map_err(|e| match e {
        ConnError::Fallback => ConnError::Fallback,
        ConnError::Message(_, _) => ConnError::Message(
            "connection file has invalid values (ConnectionError)".to_string(),
            5,
        ),
    })?;
    Ok((record, revision(&bytes)))
}

fn list() -> Result<Vec<Value>, ConnError> {
    let directory = connection_dir(false)?;
    if !directory.exists() {
        return Ok(Vec::new());
    }
    let entries = std::fs::read_dir(&directory).map_err(|_| ConnError::Fallback)?;
    let mut paths: Vec<PathBuf> = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|_| ConnError::Fallback)?;
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if valid_name(stem) {
            paths.push(path);
        }
    }
    paths.sort();
    if paths.len() > DEFAULT_MAX {
        return Err(ConnError::Message(
            "more than 100 connection records need inspection".to_string(),
            5,
        ));
    }
    let mut rows = Vec::new();
    for path in paths {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        match load(&stem) {
            Ok((record, revision)) => rows.push(json!({
                "id": record.id, "url": record.url, "prefix": record.prefix,
                "credential_env": record.credential_env, "revision": revision,
            })),
            Err(ConnError::Fallback) => return Err(ConnError::Fallback),
            Err(ConnError::Message(message, _)) => rows.push(json!({"id": stem, "error": message})),
        }
    }
    Ok(rows)
}

struct Output {
    machine: bool,
    quiet: bool,
}

fn print_payload(payload: Value, output: &Output) {
    if output.quiet && !output.machine {
        return;
    }
    if output.machine {
        println!(
            "{}",
            serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string())
        );
    } else {
        let mut without = payload.clone();
        if let Some(object) = without.as_object_mut() {
            object.remove("schema_version");
            object.remove("ok");
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&without).unwrap_or_else(|_| "{}".to_string())
        );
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

fn output_options(
    args: &[&str],
    i: &mut usize,
    output: &mut Option<String>,
    json_flag: &mut bool,
    quiet: &mut bool,
) -> bool {
    match args.get(*i).copied() {
        Some("--output") => {
            let Some(value) = args.get(*i + 1).copied() else {
                return false;
            };
            if !matches!(value, "human" | "json") {
                return false;
            }
            *output = Some(value.to_string());
            *i += 2;
            true
        }
        Some("--json") => {
            *json_flag = true;
            *i += 1;
            true
        }
        Some("--quiet") => {
            *quiet = true;
            *i += 1;
            true
        }
        _ => false,
    }
}

fn parse(args: &[&str], command: &str) -> Option<(String, Output)> {
    let mut output_text: Option<String> = None;
    let mut json_flag = false;
    let mut quiet = false;
    let mut positionals: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let arg = args[i];
        if matches!(arg, "-h" | "--help") || arg.starts_with("--") {
            if !output_options(args, &mut i, &mut output_text, &mut json_flag, &mut quiet) {
                return None;
            }
        } else {
            positionals.push(arg.to_string());
            i += 1;
        }
    }
    if command == "list" && !positionals.is_empty() {
        return None;
    }
    if command == "show" && positionals.len() != 1 {
        return None;
    }
    // `machine` in monitor_commands.run: --output json or --json; --quiet never hides a machine record.
    let machine = json_flag || output_text.as_deref() == Some("json");
    Some((
        positionals.first().cloned().unwrap_or_default(),
        Output {
            machine,
            quiet: quiet && !machine,
        },
    ))
}

fn run_list(args: &[&str]) -> Result<ExitCode, ConnError> {
    let Some((_name, output)) = parse(args, "list") else {
        return Err(ConnError::Fallback);
    };
    let rows = list()?;
    print_payload(
        json!({"schema_version": 1, "ok": true, "connections": rows}),
        &output,
    );
    Ok(ExitCode::SUCCESS)
}

fn run_show(args: &[&str]) -> Result<ExitCode, ConnError> {
    let Some((name, output)) = parse(args, "show") else {
        return Err(ConnError::Fallback);
    };
    let (record, revision) = load(&name)?;
    print_payload(
        json!({"schema_version": 1, "ok": true, "connection": record.value(), "revision": revision}),
        &output,
    );
    Ok(ExitCode::SUCCESS)
}

fn parse_create(args: &[&str]) -> Option<(String, String, String, String, Output)> {
    let mut name: Option<String> = None;
    let mut url: Option<String> = None;
    let mut prefix = String::new();
    let mut credential_env = "STRATA_TELEMETRY_KEY".to_string();
    let mut output_text: Option<String> = None;
    let mut json_flag = false;
    let mut quiet = false;
    let mut i = 0;
    while i < args.len() {
        let arg = args[i];
        match arg {
            "--url" => {
                url = Some(args.get(i + 1).map(|v| v.to_string())?);
                i += 2;
            }
            "--prefix" => {
                prefix = args.get(i + 1).map(|v| v.to_string())?;
                i += 2;
            }
            "--credential-env" => {
                credential_env = args.get(i + 1).map(|v| v.to_string())?;
                i += 2;
            }
            "-h" | "--help" => return None,
            _ if arg.starts_with("--") => {
                if !output_options(args, &mut i, &mut output_text, &mut json_flag, &mut quiet) {
                    return None;
                }
            }
            _ => {
                if name.is_some() {
                    return None;
                }
                name = Some(arg.to_string());
                i += 1;
            }
        }
    }
    let name = name?;
    let url = url?;
    let machine = json_flag || output_text.as_deref() == Some("json");
    Some((
        name,
        url,
        prefix,
        credential_env,
        Output {
            machine,
            quiet: quiet && !machine,
        },
    ))
}

fn run_create(args: &[&str]) -> Result<ExitCode, ConnError> {
    let Some((name, url, prefix, credential_env, output)) = parse_create(args) else {
        return Err(ConnError::Fallback);
    };
    let (record, revision) = create(&name, &url, &prefix, &credential_env)?;
    print_payload(
        json!({"schema_version": 1, "ok": true, "connection": record.value(), "revision": revision}),
        &output,
    );
    Ok(ExitCode::SUCCESS)
}

fn parse_set(args: &[&str]) -> Option<(String, String, bool, Option<String>, Output)> {
    let mut name: Option<String> = None;
    let mut assignment: Option<String> = None;
    let mut plan = false;
    let mut if_revision: Option<String> = None;
    let mut output_text: Option<String> = None;
    let mut json_flag = false;
    let mut quiet = false;
    let mut i = 0;
    while i < args.len() {
        let arg = args[i];
        match arg {
            "--plan" => {
                plan = true;
                i += 1;
            }
            "--if-revision" => {
                if_revision = Some(args.get(i + 1).map(|v| v.to_string())?);
                i += 2;
            }
            "-h" | "--help" => return None,
            _ if arg.starts_with("--") => {
                if !output_options(args, &mut i, &mut output_text, &mut json_flag, &mut quiet) {
                    return None;
                }
            }
            _ => {
                if name.is_none() {
                    name = Some(arg.to_string());
                } else if assignment.is_none() {
                    assignment = Some(arg.to_string());
                } else {
                    return None;
                }
                i += 1;
            }
        }
    }
    let name = name?;
    let assignment = assignment?;
    let machine = json_flag || output_text.as_deref() == Some("json");
    Some((
        name,
        assignment,
        plan,
        if_revision,
        Output {
            machine,
            quiet: quiet && !machine,
        },
    ))
}

fn run_set(args: &[&str]) -> Result<ExitCode, ConnError> {
    let Some((name, assignment, plan, if_revision, output)) = parse_set(args) else {
        return Err(ConnError::Fallback);
    };
    let (current, revision) = propose(&name, &assignment)?;
    if let Some(expected) = &if_revision {
        if expected != &revision {
            return Err(ConnError::Message(
                "connection changed since preview; inspect it again".to_string(),
                6,
            ));
        }
    }
    if plan {
        let would_save = current.value() != load(&name)?.0.value();
        return {
            print_payload(
                json!({"schema_version": 1, "ok": true, "connection": current.value(), "revision": revision, "would_save": would_save}),
                &output,
            );
            Ok(ExitCode::SUCCESS)
        };
    }
    let (saved, new_revision) = save(&name, &current, &revision)?;
    print_payload(
        json!({"schema_version": 1, "ok": true, "connection": saved.value(), "previous_revision": revision, "revision": new_revision}),
        &output,
    );
    Ok(ExitCode::SUCCESS)
}

pub(crate) fn resolve_config(
    url: Option<&str>,
    connection: Option<&str>,
    credential_env: Option<&str>,
    timeout: Option<f64>,
) -> Result<Value, ConnError> {
    if url.is_some() && connection.is_some() {
        return Err(ConnError::Message(
            "choose --url or --connection, not both".to_string(),
            2,
        ));
    }
    let env_connection = std::env::var("STRATA_CONNECTION")
        .ok()
        .filter(|v| !v.is_empty());
    let env_url = std::env::var("STRATA_URL").ok().filter(|v| !v.is_empty());
    let selected = connection.map(|s| s.to_string()).or_else(|| {
        if url.is_some() {
            None
        } else {
            env_connection
        }
    });
    let (root, prefix, mut key_ref, revision, mut origins) = if let Some(name) = &selected {
        let (record, revision) = load(name)?;
        (
            record.url,
            record.prefix,
            record.credential_env,
            Some(revision),
            std::collections::BTreeMap::from([
                ("url".to_string(), "connection".to_string()),
                ("prefix".to_string(), "connection".to_string()),
                ("credential_env".to_string(), "connection".to_string()),
            ]),
        )
    } else {
        let root = url
            .map(|s| s.to_string())
            .or_else(|| env_url.clone())
            .unwrap_or_else(|| "http://127.0.0.1:8095".to_string());
        let mut origins = std::collections::BTreeMap::from([
            (
                "url".to_string(),
                if url.is_some() {
                    "flag"
                } else if env_url.is_some() {
                    "environment"
                } else {
                    "default"
                }
                .to_string(),
            ),
            ("prefix".to_string(), "default".to_string()),
            ("credential_env".to_string(), "default".to_string()),
        ]);
        let _ = &mut origins;
        (
            root,
            String::new(),
            "STRATA_API_KEY".to_string(),
            None,
            origins,
        )
    };
    if let Some(reference) = credential_env {
        key_ref = reference.to_string();
        origins.insert("credential_env".to_string(), "flag".to_string());
    }
    if let Some(seconds) = timeout {
        if !(seconds > 0.0 && seconds <= 30.0) {
            return Err(ConnError::Message(
                "timeout must be greater than zero and at most 30 seconds".to_string(),
                2,
            ));
        }
    }
    origins.insert(
        "timeout_s".to_string(),
        if timeout.is_some() { "flag" } else { "default" }.to_string(),
    );
    let normalized_url = server_url(&root)?;
    let normalized_prefix = prefix_path(&prefix).map_err(|_| {
        ConnError::Message(
            "connection prefix must use simple /path segments without traversal".to_string(),
            5,
        )
    })?;
    if !valid_credential(&key_ref) {
        return Err(ConnError::Message(
            "credential reference must be an ASCII environment variable name".to_string(),
            2,
        ));
    }
    let present = std::env::var(&key_ref)
        .map(|v| !v.is_empty())
        .unwrap_or(false);
    Ok(json!({
        "url": normalized_url,
        "prefix": normalized_prefix,
        "base_url": format!("{}{}", normalized_url, normalized_prefix),
        "credential_env": key_ref,
        "credential_present": present,
        "timeout_s": timeout.unwrap_or(3.0),
        "connection": selected.clone().map(Value::from).unwrap_or(Value::Null),
        "connection_revision": revision.map(Value::from).unwrap_or(Value::Null),
        "origins": origins,
    }))
}

fn parse_config(
    args: &[&str],
) -> Option<(
    Option<String>,
    Option<String>,
    Option<String>,
    Option<f64>,
    Output,
)> {
    let mut url: Option<String> = None;
    let mut connection: Option<String> = None;
    let mut credential_env: Option<String> = None;
    let mut timeout: Option<f64> = None;
    let mut output_text: Option<String> = None;
    let mut json_flag = false;
    let mut quiet = false;
    let mut i = 0;
    while i < args.len() {
        let arg = args[i];
        match arg {
            "--effective" => {
                i += 1;
            }
            "--url" => {
                url = Some(args.get(i + 1)?.to_string());
                i += 2;
            }
            "--connection" => {
                connection = Some(args.get(i + 1)?.to_string());
                i += 2;
            }
            "--credential-env" => {
                credential_env = Some(args.get(i + 1)?.to_string());
                i += 2;
            }
            "--timeout" => {
                let value = args.get(i + 1)?;
                timeout = Some(value.parse::<f64>().ok()?);
                i += 2;
            }
            "-h" | "--help" => return None,
            _ if arg.starts_with("--") => {
                if !output_options(args, &mut i, &mut output_text, &mut json_flag, &mut quiet) {
                    return None;
                }
            }
            _ => return None,
        }
    }
    let machine = json_flag || output_text.as_deref() == Some("json");
    Some((
        url,
        connection,
        credential_env,
        timeout,
        Output {
            machine,
            quiet: quiet && !machine,
        },
    ))
}

fn run_config(args: &[&str]) -> Result<ExitCode, ConnError> {
    let Some((url, connection, credential_env, timeout, output)) = parse_config(args) else {
        return Err(ConnError::Fallback);
    };
    let effective = resolve_config(
        url.as_deref(),
        connection.as_deref(),
        credential_env.as_deref(),
        timeout,
    )?;
    if output.quiet && !output.machine {
        return Ok(ExitCode::SUCCESS);
    }
    if output.machine {
        println!(
            "{}",
            serde_json::to_string(
                &json!({"schema_version": 1, "ok": true, "effective": effective})
            )
            .unwrap_or_else(|_| "{}".to_string())
        );
    } else {
        println!(
            "{}",
            serde_json::to_string_pretty(&effective).unwrap_or_else(|_| "{}".to_string())
        );
    }
    Ok(ExitCode::SUCCESS)
}

pub fn run(args: &[OsString]) -> Option<ExitCode> {
    #[cfg(not(unix))]
    {
        let _ = args;
        return None;
    }
    #[cfg(unix)]
    {
        let words: Vec<&str> = args
            .iter()
            .map(|a| a.to_str())
            .collect::<Option<Vec<_>>>()?;
        let Some(command) = words.first().copied() else {
            return None;
        };
        if command == "config" {
            if words.get(1).copied() != Some("show") {
                return None;
            }
            let rest: Vec<&str> = words[2..].to_vec();
            let machine = rest.contains(&"--json")
                || rest
                    .windows(2)
                    .any(|w| w[0] == "--output" && w[1] == "json");
            return match run_config(&rest) {
                Ok(code) => Some(code),
                Err(ConnError::Fallback) => None,
                Err(ConnError::Message(message, code)) => Some(fail(message, code, machine)),
            };
        }
        if !matches!(command, "list" | "show" | "create" | "set") {
            return None;
        }
        let rest = &words[1..];
        let machine = rest.contains(&"--json")
            || rest
                .windows(2)
                .any(|w| w[0] == "--output" && w[1] == "json");
        let result = match command {
            "list" => run_list(rest),
            "show" => run_show(rest),
            "create" => run_create(rest),
            _ => run_set(rest),
        };
        match result {
            Ok(code) => Some(code),
            Err(ConnError::Fallback) => None,
            Err(ConnError::Message(message, code)) => Some(fail(message, code, machine)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_credentials_prefixes_and_urls_are_the_python_rules() {
        assert!(valid_name("edge"));
        assert!(!valid_name("Edge") && !valid_name("../x") && !valid_name(""));
        assert!(valid_credential("STRATA_READ_KEY"));
        assert!(!valid_credential("BAD-NAME"));
        assert_eq!(prefix_path("/proxy/strata").unwrap(), "/proxy/strata");
        assert!(prefix_path("//proxy").is_err());
        assert!(prefix_path("/a/../b").is_err());
        assert_eq!(
            server_url("https://Example.COM:443").unwrap(),
            "https://example.com:443"
        );
        assert_eq!(
            server_url("http://127.0.0.1:8095/").unwrap(),
            "http://127.0.0.1:8095"
        );
        assert!(server_url("https://user@x").is_err());
        assert!(server_url("https://x/path").is_err());
        assert!(server_url("http://example.com").is_err());
    }

    #[test]
    fn a_record_is_validated_strictly_and_the_revision_is_its_bytes() {
        let value = json!({"schema_version": 1, "id": "edge", "url": "https://example.com:443", "prefix": "/p", "credential_env": "KEY"});
        let record = validate_record(&value, Some("edge")).unwrap();
        assert_eq!(record.url, "https://example.com:443");
        assert!(validate_record(&value, Some("other")).is_err());
        let mut bad = value.clone();
        bad["url"] = json!(42);
        assert!(validate_record(&bad, Some("edge")).is_err());
        assert_eq!(revision(b"x").len(), 16);
    }
}
