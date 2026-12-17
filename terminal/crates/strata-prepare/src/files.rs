use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

use serde_json::Value;
use strata_helper::reason;

use crate::Failure;

/// A failed file operation, said with its path.
pub fn failed(path: &Path, error: &std::io::Error) -> Failure {
    Failure(format!("{}: {}", path.display(), reason(error)))
}

/// A path as Python's `pathlib` shows it: no `.` component, no doubled or trailing separator.
pub fn tidy(path: &Path) -> PathBuf {
    let parts: Vec<Component> = path
        .components()
        .filter(|part| *part != Component::CurDir)
        .collect();
    if parts.is_empty() {
        PathBuf::from(".")
    } else {
        parts.iter().collect()
    }
}

/// The last component of a path (empty for none).
pub fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// `length` bytes of a file from `start`.
pub fn read_range(path: &Path, start: u64, length: u64) -> Result<Vec<u8>, Failure> {
    let mut file = File::open(path).map_err(|error| failed(path, &error))?;
    file.seek(SeekFrom::Start(start))
        .map_err(|error| failed(path, &error))?;
    let mut bytes = vec![0; length as usize];
    file.read_exact(&mut bytes)
        .map_err(|error| failed(path, &error))?;
    Ok(bytes)
}

/// `path` with `suffix` added to its file name.
pub fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

/// Writes a whole file.
pub fn write_file(path: &Path, bytes: &[u8]) -> Result<(), Failure> {
    fs::write(path, bytes).map_err(|error| failed(path, &error))
}

/// Renames a file over another.
pub fn rename(from: &Path, to: &Path) -> Result<(), Failure> {
    fs::rename(from, to).map_err(|error| failed(from, &error))
}

/// Removes a file; one that is not there is fine.
pub fn remove(path: &Path) -> Result<(), Failure> {
    match fs::remove_file(path) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(failed(path, &error)),
        _ => Ok(()),
    }
}

/// A JSON file, or None for one that is missing or not JSON.
pub fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

/// A path made absolute against the working folder and tidied as Python's `os.path.abspath` does (`..` taken back lexically).
pub fn absolute(path: &Path) -> Result<PathBuf, Failure> {
    let whole = std::path::absolute(path).map_err(|error| failed(path, &error))?;
    let mut out = PathBuf::new();
    for part in whole.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(out.components().next_back(), Some(Component::Normal(_))) {
                    out.pop();
                }
            }
            other => out.push(other),
        }
    }
    Ok(out)
}
