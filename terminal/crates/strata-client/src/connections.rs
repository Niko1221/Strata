use std::collections::HashMap;
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use fs4::fs_std::FileExt;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::address::{server_url, url_prefix};
use crate::error::ClientError;

/// The largest saved connection, in bytes.
const MAX_BYTES: u64 = 4096;
/// The server a command reads when nothing names one.
pub const DEFAULT_URL: &str = "http://127.0.0.1:8095";

fn refuse(message: impl Into<String>, code: u8) -> ClientError {
    ClientError::new(message, code)
}

/// A connection name: lowercase, starting with a letter, at most 64 characters.
fn name(value: &str) -> Result<&str, ClientError> {
    let mut chars = value.chars();
    let valid = value.len() <= 64
        && chars.next().is_some_and(|c| c.is_ascii_lowercase())
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '_' | '-'));
    if valid {
        Ok(value)
    } else {
        Err(refuse(
            "connection name must use lowercase a-z, 0-9, _ or - and start with a letter",
            2,
        ))
    }
}

/// A reverse-proxy prefix, refused with the exit code of a bad argument.
fn prefix_path(value: &str) -> Result<String, ClientError> {
    url_prefix(value).map_err(|message| refuse(message, 2))
}

/// The name of the environment variable that holds the credential, never the credential itself.
fn credential_name(value: &str) -> Result<&str, ClientError> {
    let mut chars = value.chars();
    let valid = value.len() <= 128
        && chars
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_');
    if valid {
        Ok(value)
    } else {
        Err(refuse(
            "credential reference must be an ASCII environment variable name",
            2,
        ))
    }
}

/// The home folder: `HOME`, or `USERPROFILE` on Windows.
pub fn home() -> PathBuf {
    let variable = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    env::var_os(variable).map(PathBuf::from).unwrap_or_default()
}

/// Creates `path` and its missing parents, private to the user (0700 on Unix).
fn private_dir(path: &Path) -> io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(path)
}

/// The folder of saved connections.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Store {
    directory: PathBuf,
}

impl Store {
    /// The folder in `directory`.
    pub fn new(directory: PathBuf) -> Self {
        Self { directory }
    }

    /// `STRATA_CONNECTION_DIR`, else the user's configuration folder (`%APPDATA%\Strata\connections`,
    /// `$XDG_CONFIG_HOME/strata/connections`).
    pub fn from_environment() -> Result<Self, ClientError> {
        let directory = match env::var("STRATA_CONNECTION_DIR")
            .ok()
            .filter(|v| !v.is_empty())
        {
            Some(explicit) => {
                let path = match explicit.strip_prefix('~') {
                    Some(rest) if rest.is_empty() || rest.starts_with(['/', '\\']) => {
                        home().join(rest.trim_start_matches(['/', '\\']))
                    }
                    _ => PathBuf::from(&explicit),
                };
                if !path.is_absolute() {
                    return Err(refuse("STRATA_CONNECTION_DIR must be absolute", 2));
                }
                path
            }
            None if cfg!(windows) => env::var_os("APPDATA")
                .filter(|v| !v.is_empty())
                .map_or_else(|| home().join("AppData").join("Roaming"), PathBuf::from)
                .join("Strata")
                .join("connections"),
            None => env::var_os("XDG_CONFIG_HOME")
                .filter(|v| !v.is_empty())
                .map_or_else(|| home().join(".config"), PathBuf::from)
                .join("strata")
                .join("connections"),
        };
        Ok(Self::new(directory))
    }

    /// The folder, created private when `create`; refused when it is not a private folder.
    fn folder(&self, create: bool) -> Result<&Path, ClientError> {
        if create {
            private_dir(&self.directory)
                .map_err(|error| refuse(format!("local file operation failed ({error})"), 6))?;
        }
        if let Ok(details) = fs::symlink_metadata(&self.directory) {
            if !details.is_dir() || owner::wrong(&self.directory, &details) {
                return Err(refuse(
                    owner::text("connection directory must be owner-only", &self.directory),
                    5,
                ));
            }
        }
        Ok(&self.directory)
    }
    /// The record's file.
    fn path_of(&self, name_value: &str, create_dir: bool) -> Result<PathBuf, ClientError> {
        let checked = name(name_value)?;
        Ok(self.folder(create_dir)?.join(format!("{checked}.json")))
    }
}

/// The record in its canonical form, or why it is not one.
fn validate(value: &Value, expected: Option<&str>) -> Result<Value, ClientError> {
    let keys = ["credential_env", "id", "prefix", "schema_version", "url"];
    let object = value
        .as_object()
        .filter(|o| o.len() == keys.len() && keys.iter().all(|k| o.contains_key(*k)));
    let Some(object) = object else {
        return Err(refuse("connection has an unsupported schema", 5));
    };
    if object["schema_version"].as_i64() != Some(1) {
        return Err(refuse("connection has an unsupported schema version", 5));
    }
    let id = name(object["id"].as_str().unwrap_or("\u{0}"))?;
    if expected.is_some_and(|e| e != id) {
        return Err(refuse("connection ID does not match its filename", 5));
    }
    let raw_url = object["url"].as_str().unwrap_or("");
    let url =
        server_url(raw_url).map_err(|_| refuse("connection URL must be a safe server root", 5))?;
    let raw_prefix = object["prefix"]
        .as_str()
        .ok_or_else(|| refuse("connection prefix must be a short URL path", 2))?;
    let prefix = prefix_path(raw_prefix)?;
    let credential = credential_name(object["credential_env"].as_str().unwrap_or(""))?;
    if url != raw_url || prefix != raw_prefix {
        return Err(refuse("connection URL or prefix is not canonical", 5));
    }
    Ok(record(id, &url, &prefix, credential))
}

/// A record with its keys in sorted order, as it is saved.
fn record(id: &str, url: &str, prefix: &str, credential: &str) -> Value {
    json!({"credential_env": credential, "id": id, "prefix": prefix, "schema_version": 1, "url": url})
}

/// The saved bytes: sorted keys, two-space indent, a final newline.
fn bytes_of(value: &Value) -> Result<Vec<u8>, ClientError> {
    let mut data = serde_json::to_vec_pretty(value).unwrap_or_default();
    data.push(b'\n');
    if data.len() as u64 > MAX_BYTES {
        return Err(refuse("connection record exceeds 4 KiB", 5));
    }
    Ok(data)
}

/// The first 16 hex digits of the SHA-256 of the saved bytes.
fn revision(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    digest.iter().take(8).map(|b| format!("{b:02x}")).collect()
}

/// A record as the person sees it: keys in the order of the schema.
fn shown(value: &Value) -> Value {
    json!({"schema_version": 1, "id": value["id"], "url": value["url"], "prefix": value["prefix"],
           "credential_env": value["credential_env"]})
}

/// A saved connection and its revision.
pub fn load(store: &Store, name_value: &str) -> Result<(Value, String), ClientError> {
    let path = store.path_of(name_value, false)?;
    let details = match fs::symlink_metadata(&path) {
        Ok(details) => details,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Err(refuse(
                format!("connection '{name_value}' is not saved; use strata connection create"),
                5,
            ));
        }
        Err(_) => return Err(refuse("connection file is unreadable", 5)),
    };
    if !details.is_file() || details.len() > MAX_BYTES || owner::wrong(&path, &details) {
        return Err(refuse(
            owner::text(
                "connection file must be a private regular file under 4 KiB",
                &path,
            ),
            5,
        ));
    }
    let data = fs::read(&path).map_err(|_| refuse("connection file is unreadable", 5))?;
    let value: Value = std::str::from_utf8(&data)
        .ok()
        .and_then(|text| serde_json::from_str(text).ok())
        .ok_or_else(|| refuse("connection file is unreadable", 5))?;
    let canonical = validate(&value, Some(name_value))
        .map_err(|_| refuse("connection file has invalid values (ConnectionError)", 5))?;
    Ok((shown(&canonical), revision(&data)))
}

/// Every saved connection, or the reason one cannot be read.
pub fn list(store: &Store) -> Result<Vec<Value>, ClientError> {
    let directory = store.folder(false)?;
    let Ok(entries) = fs::read_dir(directory) else {
        return Ok(Vec::new());
    };
    let mut names: Vec<String> = entries
        .filter_map(Result::ok)
        .filter_map(|entry| entry.file_name().into_string().ok())
        .filter_map(|file| file.strip_suffix(".json").map(str::to_owned))
        .filter(|stem| name(stem).is_ok())
        .collect();
    names.sort();
    if names.len() > 100 {
        return Err(refuse(
            "more than 100 connection records need inspection",
            5,
        ));
    }
    Ok(names
        .iter()
        .map(|stem| match load(store, stem) {
            Ok((value, revision)) => json!({"id": value["id"], "url": value["url"], "prefix": value["prefix"],
                                            "credential_env": value["credential_env"], "revision": revision}),
            Err(error) => json!({"id": stem, "error": error.message}),
        })
        .collect())
}

/// Writes `data` to `file` and to the disk.
fn write_synced(file: &mut File, data: &[u8]) -> io::Result<()> {
    file.write_all(data)?;
    file.flush()?;
    file.sync_all()
}

/// Saves a new connection; an existing one is never replaced.
pub fn create(
    store: &Store,
    name_value: &str,
    url: &str,
    prefix: &str,
    credential_env: &str,
) -> Result<(Value, String), ClientError> {
    let id = name(name_value)?;
    let root = server_url(url).map_err(|message| refuse(message, 2))?;
    let value = validate(
        &record(
            id,
            &root,
            &prefix_path(prefix)?,
            credential_name(credential_env)?,
        ),
        Some(id),
    )?;
    let data = bytes_of(&value)?;
    let path = store.path_of(id, true)?;
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options
            .mode(0o600)
            .custom_flags(nix::fcntl::OFlag::O_NOFOLLOW.bits());
    }
    let mut file = match options.open(&path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
            return Err(refuse(format!("connection '{id}' already exists"), 2));
        }
        Err(error) => return Err(refuse(format!("local file operation failed ({error})"), 6)),
    };
    if let Err(error) = write_synced(&mut file, &data) {
        drop(file);
        let _ = fs::remove_file(&path);
        return Err(refuse(format!("local file operation failed ({error})"), 6));
    }
    Ok((shown(&value), revision(&data)))
}

/// The record with one `key=value` change, not saved yet, and the revision it was made from.
pub fn propose(
    store: &Store,
    name_value: &str,
    assignment: &str,
) -> Result<(Value, String), ClientError> {
    let (current, revision) = load(store, name_value)?;
    let (key, raw) = assignment
        .split_once('=')
        .filter(|(key, _)| matches!(*key, "url" | "prefix" | "credential_env"))
        .ok_or_else(|| {
            refuse(
                "expected url=ROOT, prefix=/PATH or credential_env=ENV_NAME",
                2,
            )
        })?;
    let changed = match key {
        "url" => server_url(raw).map_err(|message| refuse(message, 2))?,
        "prefix" => prefix_path(raw)?,
        _ => credential_name(raw)?.to_owned(),
    };
    let mut candidate: HashMap<&str, String> = ["id", "url", "prefix", "credential_env"]
        .into_iter()
        .map(|k| (k, current[k].as_str().unwrap_or("").to_owned()))
        .collect();
    candidate.insert(key, changed);
    let value = validate(
        &record(
            &candidate["id"],
            &candidate["url"],
            &candidate["prefix"],
            &candidate["credential_env"],
        ),
        Some(name_value),
    )?;
    Ok((shown(&value), revision))
}

/// Saves `value` over the connection when it is still at `expected_revision`.
pub fn save(
    store: &Store,
    name_value: &str,
    value: &Value,
    expected_revision: &str,
) -> Result<(Value, String), ClientError> {
    let id = name(name_value)?;
    let canonical = validate(value, Some(id))?;
    if expected_revision.len() != 16
        || !expected_revision
            .chars()
            .all(|c| matches!(c, '0'..='9' | 'a'..='f'))
    {
        return Err(refuse(
            "connection revision must be 16 lowercase hex characters",
            2,
        ));
    }
    let path = store.path_of(id, false)?;
    let lock = lock_file(store, id)?;
    lock.lock_exclusive()
        .map_err(|error| refuse(format!("local file operation failed ({error})"), 6))?;
    let (current, revision_now) = load(store, id)?;
    if revision_now != expected_revision {
        return Err(refuse(
            "connection changed since preview; inspect it again",
            6,
        ));
    }
    if shown(&canonical) == current {
        return Ok((current, revision_now));
    }
    let data = bytes_of(&canonical)?;
    let directory = path.parent().map(Path::to_path_buf).unwrap_or_default();
    let mut temporary = tempfile::Builder::new()
        .prefix(&format!(".{id}-"))
        .suffix(".tmp")
        .tempfile_in(&directory)
        .map_err(|error| refuse(format!("local file operation failed ({error})"), 6))?;
    write_synced(temporary.as_file_mut(), &data)
        .map_err(|error| refuse(format!("local file operation failed ({error})"), 6))?;
    temporary
        .persist(&path)
        .map_err(|error| refuse(format!("local file operation failed ({})", error.error), 6))?;
    #[cfg(unix)]
    if let Ok(folder) = File::open(&directory) {
        let _ = folder.sync_all();
    }
    Ok((shown(&canonical), revision(&data)))
}

/// The lock file of one connection, private and never a link.
fn lock_file(store: &Store, id: &str) -> Result<File, ClientError> {
    let path = store.folder(true)?.join(format!(".{id}.lock"));
    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options
            .mode(0o600)
            .custom_flags(nix::fcntl::OFlag::O_NOFOLLOW.bits());
    }
    let file = options
        .open(&path)
        .map_err(|error| refuse(format!("local file operation failed ({error})"), 6))?;
    let details = file
        .metadata()
        .map_err(|error| refuse(format!("local file operation failed ({error})"), 6))?;
    if !details.is_file() || owner::wrong(&path, &details) {
        return Err(refuse(
            owner::text("connection lock must be owner-only", &path),
            5,
        ));
    }
    Ok(file)
}

/// Where a command reads: a flag, a saved connection, the environment or the default, with the origin of each setting.
pub fn resolve(
    store: &Store,
    url: Option<&str>,
    connection: Option<&str>,
    credential_env: Option<&str>,
    timeout: Option<f64>,
    environment: &HashMap<String, String>,
) -> Result<Value, ClientError> {
    let selected = connection.map(str::to_owned).or_else(|| {
        if url.is_some() {
            None
        } else {
            environment
                .get("STRATA_CONNECTION")
                .filter(|v| !v.is_empty())
                .cloned()
        }
    });
    if url.is_some() && connection.is_some() {
        return Err(refuse("choose --url or --connection, not both", 2));
    }
    let mut origins = Map::new();
    let (root, prefix, mut key_ref, revision) = match &selected {
        Some(chosen) => {
            let (saved, revision) = load(store, chosen)?;
            for key in ["url", "prefix", "credential_env"] {
                origins.insert(key.to_owned(), json!("connection"));
            }
            (
                saved["url"].as_str().unwrap_or("").to_owned(),
                saved["prefix"].as_str().unwrap_or("").to_owned(),
                saved["credential_env"].as_str().unwrap_or("").to_owned(),
                Some(revision),
            )
        }
        None => {
            let origin = if url.is_some() {
                "flag"
            } else if environment.contains_key("STRATA_URL") {
                "environment"
            } else {
                "default"
            };
            origins.insert("url".to_owned(), json!(origin));
            origins.insert("prefix".to_owned(), json!("default"));
            origins.insert("credential_env".to_owned(), json!("default"));
            let root = url
                .map(str::to_owned)
                .or_else(|| environment.get("STRATA_URL").cloned())
                .unwrap_or_else(|| DEFAULT_URL.to_owned());
            (root, String::new(), "STRATA_API_KEY".to_owned(), None)
        }
    };
    if let Some(flag) = credential_env {
        key_ref = flag.to_owned();
        origins.insert("credential_env".to_owned(), json!("flag"));
    }
    if timeout.is_some_and(|t| !(t > 0.0 && t <= 30.0)) {
        return Err(refuse(
            "timeout must be greater than zero and at most 30 seconds",
            2,
        ));
    }
    origins.insert(
        "timeout_s".to_owned(),
        json!(if timeout.is_some() { "flag" } else { "default" }),
    );
    let normalized = server_url(&root).map_err(|message| refuse(message, 2))?;
    let prefix = prefix_path(&prefix)?;
    let key_ref = credential_name(&key_ref)?.to_owned();
    let present = environment.get(&key_ref).is_some_and(|v| !v.is_empty());
    Ok(json!({
        "url": normalized, "prefix": prefix, "base_url": format!("{normalized}{prefix}"),
        "credential_env": key_ref, "credential_present": present,
        "timeout_s": timeout.unwrap_or(3.0),
        "connection": selected, "connection_revision": revision, "origins": origins,
    }))
}

/// Private files on Unix: owned by this user, no access for others. A mode that drifted is put back; a folder another account
/// owns is refused with the command that fixes it.
#[cfg(unix)]
mod owner {
    use std::fs::{self, Metadata};
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    use std::path::{Path, PathBuf};

    use nix::unistd::{Uid, User};

    /// True when `path` (whose metadata is `details`) is not private to this user and could not be made so.
    pub fn wrong(path: &Path, details: &Metadata) -> bool {
        let me = Uid::current().as_raw();
        if details.uid() != me {
            return true;
        }
        if details.mode() & 0o077 == 0 {
            return false;
        }
        if details.file_type().is_symlink() {
            return true;
        }
        let want = if details.is_dir() { 0o700 } else { 0o600 };
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(want));
        if let Ok(after) = fs::symlink_metadata(path) {
            if after.uid() == me && after.mode() & 0o077 == 0 {
                return false;
            }
        }
        let folder = if details.is_dir() {
            path.to_path_buf()
        } else {
            path.parent().map(Path::to_path_buf).unwrap_or_default()
        };
        eprintln!(
            "strata: {} is on a drive that cannot keep files private to your account (a Windows drive seen from Linux, a USB stick \
             or a network share). Strata goes on; keep your data on the Linux disk to make it private.",
            folder.display()
        );
        false
    }

    /// The highest folder above `path` (below the home folder) that another account owns.
    fn fix_target(path: &Path) -> PathBuf {
        let home = super::home();
        let me = Uid::current().as_raw();
        let mut best = path.to_path_buf();
        let mut current = path.to_path_buf();
        for _ in 0..6 {
            let Some(parent) = current.parent().map(Path::to_path_buf) else {
                break;
            };
            if parent == home || parent.parent().is_none() {
                break;
            }
            match fs::symlink_metadata(&parent) {
                Ok(details) if details.uid() != me => {}
                _ => break,
            }
            best = parent.clone();
            current = parent;
        }
        best
    }

    /// The message for a refused check: when another account owns `path`, the cause and the exact command.
    pub fn text(sentence: &str, path: &Path) -> String {
        let Ok(details) = fs::symlink_metadata(path) else {
            return sentence.to_owned();
        };
        if details.uid() == Uid::current().as_raw() {
            return sentence.to_owned();
        }
        let owner = User::from_uid(Uid::from_raw(details.uid()))
            .ok()
            .flatten()
            .map_or_else(|| format!("user {}", details.uid()), |user| user.name);
        let subject = sentence.split(" must ").next().unwrap_or(sentence);
        format!(
            "{subject} belongs to {owner}, not to you (usually from running Strata once with sudo). Run this once, then try again: \
             sudo chown -R \"$USER\" {}",
            fix_target(path).display()
        )
    }
}

/// Windows keeps privacy in access lists, which these checks do not read.
#[cfg(not(unix))]
mod owner {
    use std::fs::Metadata;
    use std::path::Path;

    /// Never wrong: Windows has no mode bits.
    pub fn wrong(_path: &Path, _details: &Metadata) -> bool {
        false
    }

    /// The sentence unchanged.
    pub fn text(sentence: &str, _path: &Path) -> String {
        sentence.to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store() -> (tempfile::TempDir, Store) {
        let root = tempfile::tempdir().unwrap();
        let store = Store::new(root.path().join("connections"));
        (root, store)
    }

    #[test]
    fn names_and_credentials_are_checked() {
        assert!(name("home-1_a").is_ok());
        for bad in ["Home", "1home", "", "a b", &"a".repeat(65)] {
            assert_eq!(name(bad).unwrap_err().exit_code, 2, "{bad}");
        }
        assert!(credential_name("STRATA_TELEMETRY_KEY").is_ok());
        assert!(credential_name("_X1").is_ok());
        assert!(credential_name("1X").is_err());
        assert!(credential_name("A-B").is_err());
    }

    #[test]
    fn a_record_is_saved_as_python_saved_it() {
        let value = record(
            "home",
            "https://example.org",
            "/strata",
            "STRATA_TELEMETRY_KEY",
        );
        let data = bytes_of(&value).unwrap();
        assert_eq!(
            String::from_utf8(data.clone()).unwrap(),
            "{\n  \"credential_env\": \"STRATA_TELEMETRY_KEY\",\n  \"id\": \"home\",\n  \"prefix\": \"/strata\",\n  \
             \"schema_version\": 1,\n  \"url\": \"https://example.org\"\n}\n"
        );
        assert_eq!(revision(&data).len(), 16);
        assert_eq!(validate(&value, Some("home")).unwrap(), value);
        let mut not_canonical = value.clone();
        not_canonical["url"] = json!("HTTPS://example.org");
        assert_eq!(validate(&not_canonical, None).unwrap_err().exit_code, 5);
        assert_eq!(validate(&value, Some("other")).unwrap_err().exit_code, 5);
        let mut wrong_version = value.clone();
        wrong_version["schema_version"] = json!(true);
        assert_eq!(validate(&wrong_version, None).unwrap_err().exit_code, 5);
    }

    #[test]
    fn create_show_change_and_list() {
        let (_root, store) = store();
        assert!(list(&store).unwrap().is_empty());
        let (created, first) = create(
            &store,
            "home",
            "https://example.org/",
            "",
            "STRATA_TELEMETRY_KEY",
        )
        .unwrap();
        assert_eq!(created["url"], "https://example.org");
        assert_eq!(
            create(&store, "home", "https://example.org", "", "K")
                .unwrap_err()
                .exit_code,
            2
        );
        let (loaded, revision) = load(&store, "home").unwrap();
        assert_eq!((loaded, revision.clone()), (created, first.clone()));
        let (proposal, from) = propose(&store, "home", "prefix=/strata").unwrap();
        assert_eq!(from, first);
        assert_eq!(propose(&store, "home", "host=x").unwrap_err().exit_code, 2);
        let (saved, second) = save(&store, "home", &proposal, &first).unwrap();
        assert_eq!(saved["prefix"], "/strata");
        assert_ne!(second, first);
        assert_eq!(
            save(&store, "home", &proposal, &first)
                .unwrap_err()
                .exit_code,
            6
        );
        assert_eq!(
            save(&store, "home", &proposal, "nothex")
                .unwrap_err()
                .exit_code,
            2
        );
        let rows = list(&store).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["revision"], second);
        assert_eq!(load(&store, "away").unwrap_err().exit_code, 5);
        fs::write(store.directory.join("broken.json"), "{").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(
                store.directory.join("broken.json"),
                fs::Permissions::from_mode(0o600),
            )
            .unwrap();
        }
        let rows = list(&store).unwrap();
        assert_eq!(rows[0]["error"], "connection file is unreadable");
    }

    #[cfg(unix)]
    #[test]
    fn a_drifted_mode_is_put_back() {
        use std::os::unix::fs::PermissionsExt;
        let (_root, store) = store();
        create(&store, "home", "http://127.0.0.1:1", "", "K").unwrap();
        let file = store.directory.join("home.json");
        fs::set_permissions(&file, fs::Permissions::from_mode(0o644)).unwrap();
        load(&store, "home").unwrap();
        assert_eq!(
            fs::metadata(&file).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }

    #[test]
    fn resolve_follows_flag_connection_environment_and_default() {
        let (_root, store) = store();
        let empty = HashMap::new();
        let resolved = resolve(&store, None, None, None, None, &empty).unwrap();
        assert_eq!(resolved["url"], DEFAULT_URL);
        assert_eq!(resolved["credential_env"], "STRATA_API_KEY");
        assert_eq!(resolved["timeout_s"], 3.0);
        assert_eq!(resolved["origins"]["url"], "default");
        let environment: HashMap<String, String> = [
            ("STRATA_URL".to_owned(), "http://localhost:9".to_owned()),
            ("KEY".to_owned(), "x".to_owned()),
        ]
        .into();
        let resolved = resolve(&store, None, None, Some("KEY"), Some(5.0), &environment).unwrap();
        assert_eq!(resolved["base_url"], "http://localhost:9");
        assert_eq!(resolved["origins"]["url"], "environment");
        assert_eq!(resolved["origins"]["credential_env"], "flag");
        assert_eq!(resolved["credential_present"], true);
        assert_eq!(resolved["timeout_s"], 5.0);
        create(&store, "lab", "http://127.0.0.1:7", "/s", "LAB_KEY").unwrap();
        let resolved = resolve(&store, None, Some("lab"), None, None, &environment).unwrap();
        assert_eq!(resolved["base_url"], "http://127.0.0.1:7/s");
        assert_eq!(resolved["origins"]["prefix"], "connection");
        assert_eq!(resolved["connection"], "lab");
        assert!(resolved["connection_revision"].is_string());
        let resolved = resolve(
            &store,
            Some("http://127.0.0.1:1"),
            None,
            None,
            None,
            &environment,
        )
        .unwrap();
        assert_eq!(resolved["origins"]["url"], "flag");
        for (url, connection, timeout) in [
            (Some("http://a"), Some("b"), None),
            (None, None, Some(0.0)),
            (Some("http://example.org"), None, None),
        ] {
            assert_eq!(
                resolve(&store, url, connection, None, timeout, &empty)
                    .unwrap_err()
                    .exit_code,
                2
            );
        }
    }
}
