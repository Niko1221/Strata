use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

/// `<part>` with `suffix` added to its name (`.chunks`, `.src`).
pub fn beside(part: &Path, suffix: &str) -> PathBuf {
    let mut name = part.file_name().unwrap_or_default().to_owned();
    name.push(suffix);
    part.with_file_name(name)
}

/// Opens (creating it) the `.part` and holds it for this process alone: a download of the same file by another process (one whose
/// caller was killed and that is still ending) is waited for.
pub fn hold(part: &Path) -> io::Result<File> {
    if let Some(folder) = part.parent() {
        fs::create_dir_all(folder)?;
    }
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(part)?;
    file.lock()?;
    Ok(file)
}

/// Writes `data` at `position`, all of it.
#[cfg(unix)]
pub fn write_at(file: &File, position: u64, data: &[u8]) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.write_all_at(data, position)
}

/// Writes `data` at `position`, all of it.
#[cfg(windows)]
pub fn write_at(file: &File, mut position: u64, mut data: &[u8]) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !data.is_empty() {
        let written = file.seek_write(data, position)?;
        if written == 0 {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "the disk took no more bytes",
            ));
        }
        position += written as u64;
        data = &data[written..];
    }
    Ok(())
}

/// Reads up to `buffer.len()` bytes at `position`; fewer only at the end of the file.
#[cfg(unix)]
pub fn read_at(file: &File, position: u64, buffer: &mut [u8]) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;
    let mut filled = 0;
    while filled < buffer.len() {
        match file.read_at(&mut buffer[filled..], position + filled as u64)? {
            0 => break,
            count => filled += count,
        }
    }
    Ok(filled)
}

/// Reads up to `buffer.len()` bytes at `position`; fewer only at the end of the file.
#[cfg(windows)]
pub fn read_at(file: &File, position: u64, buffer: &mut [u8]) -> io::Result<usize> {
    use std::os::windows::fs::FileExt;
    let mut filled = 0;
    while filled < buffer.len() {
        match file.seek_read(&mut buffer[filled..], position + filled as u64)? {
            0 => break,
            count => filled += count,
        }
    }
    Ok(filled)
}

/// Renames `from` over `to`; on Windows a file another program holds (a virus scanner, the indexer) is waited for, five seconds at
/// most.
fn replace(from: &Path, to: &Path) -> io::Result<()> {
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut step = Duration::from_millis(20);
    loop {
        match fs::rename(from, to) {
            Err(error)
                if cfg!(windows)
                    && error.kind() == io::ErrorKind::PermissionDenied
                    && Instant::now() < deadline =>
            {
                thread::sleep(step);
                step = (step * 3 / 2).min(Duration::from_millis(250));
            }
            other => return other,
        }
    }
}

/// Runs of neighbouring pieces, as the piece list records them: `[[first, one past the last], ...]`.
pub fn ranges(done: &BTreeSet<u64>) -> Vec<[u64; 2]> {
    let mut out: Vec<[u64; 2]> = Vec::new();
    for &piece in done {
        match out.last_mut() {
            Some(last) if last[1] == piece => last[1] = piece + 1,
            _ => out.push([piece, piece + 1]),
        }
    }
    out
}

/// Bytes of the unbroken run of finished pieces from the start of the file.
pub fn prefix(done: &BTreeSet<u64>, total: u64, chunk: u64) -> u64 {
    let mut piece = 0;
    while done.contains(&piece) {
        piece += 1;
    }
    (piece * chunk).min(total)
}

fn listed(value: &Value, total: u64, chunk: u64) -> Option<BTreeSet<u64>> {
    let sound =
        value.get("v")? == 1 && value.get("total")? == total && value.get("chunk")? == chunk;
    if !sound {
        return None;
    }
    let pieces = total.div_ceil(chunk);
    let mut done = BTreeSet::new();
    for span in value.get("done")?.as_array()? {
        let [first, end] = span.as_array()?.as_slice() else {
            return None;
        };
        done.extend(first.as_u64()?..end.as_u64()?.min(pieces));
    }
    Some(done)
}

/// The finished pieces of an earlier run in `file` (the held `.part`). `<part>.chunks` lists them; a `.part` without it comes from
/// one stream (an older setup, or one connection): its bytes are a run from the start. A list of another file, or a `.part` longer
/// than the file, starts the file over.
pub fn load(file: &File, part: &Path, total: u64, chunk: u64) -> BTreeSet<u64> {
    let side = beside(part, ".chunks");
    let size = file.metadata().map(|meta| meta.len()).unwrap_or(0);
    let pieces = total.div_ceil(chunk);
    if side.is_file() {
        let found = fs::read_to_string(&side)
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .and_then(|value| listed(&value, total, chunk));
        if let Some(done) = found {
            return done
                .into_iter()
                .filter(|piece| ((piece + 1) * chunk).min(total) <= size)
                .collect();
        }
        let _ = fs::remove_file(&side);
        let _ = file.set_len(0);
        return BTreeSet::new();
    }
    if size > total {
        let _ = file.set_len(0);
        return BTreeSet::new();
    }
    if size >= total {
        (0..pieces).collect()
    } else {
        (0..size / chunk).collect()
    }
}

/// Records the finished pieces: the data is flushed first, so a list never names bytes the disk does not have. False when the list
/// could not be written (an older one stays, which only costs a few pieces again after a stop).
pub fn save(file: &File, part: &Path, total: u64, chunk: u64, done: &BTreeSet<u64>) -> bool {
    let side = beside(part, ".chunks");
    let temporary = beside(part, ".chunks.tmp");
    let text = json!({ "v": 1, "total": total, "chunk": chunk, "done": ranges(done) }).to_string();
    let written = file.sync_all().is_ok()
        && fs::write(&temporary, text).is_ok()
        && File::open(&temporary)
            .and_then(|written| written.sync_all())
            .is_ok();
    written && replace(&temporary, &side).is_ok()
}

/// Records where the `.part`'s bytes come from (`<part>.src`: the address asked for, and the file's ETag when the server names
/// one). A `.part` written from another address or from another version of the file starts over with its piece list: two sources
/// are not mixed inside one file. `mirrors`: addresses known to hold the same bytes (checked by their pinned SHA-256 at the end),
/// from which a `.part` is continued.
pub fn claim(file: &File, part: &Path, url: &str, etag: Option<&str>, mirrors: &[String]) {
    let source = beside(part, ".src");
    let record = |etag: Option<&str>| {
        let _ = fs::write(&source, json!({ "url": url, "etag": etag }).to_string());
    };
    let old = if source.is_file() {
        Some(
            fs::read_to_string(&source)
                .ok()
                .and_then(|text| serde_json::from_str::<Value>(&text).ok())
                .unwrap_or_else(|| json!({})),
        )
        .filter(|value| !value.is_null())
    } else {
        None
    };
    let Some(old) = old else {
        record(etag);
        return;
    };
    let old_url = old.get("url").and_then(Value::as_str);
    let old_etag = old
        .get("etag")
        .and_then(Value::as_str)
        .filter(|tag| !tag.is_empty());
    if old_url == Some(url) {
        if matches!((old_etag, etag), (Some(old), Some(new)) if !new.is_empty() && old != new) {
            start_over(file, part);
            record(etag);
        } else if old_etag.is_none() && etag.is_some_and(|tag| !tag.is_empty()) {
            record(etag);
        }
        return;
    }
    let mirrored = old_url.is_some_and(|old| !old.is_empty() && mirrors.iter().any(|m| m == old))
        && mirrors.iter().any(|m| m == url);
    if !mirrored {
        start_over(file, part);
    }
    record(etag);
}

fn start_over(file: &File, part: &Path) {
    let _ = file.set_len(0);
    let _ = fs::remove_file(beside(part, ".chunks"));
}

/// Before one stream continues a `.part`: only the unbroken run from the start of the file is kept (what a parallel download left
/// may have gaps behind it), by the pieces its list names, and the list goes.
pub fn single_ready(file: &File, part: &Path) {
    let side = beside(part, ".chunks");
    if !side.is_file() {
        return;
    }
    let keep = fs::read_to_string(&side)
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|value| {
            let total = value.get("total")?.as_u64()?;
            let chunk = value.get("chunk")?.as_u64().filter(|chunk| *chunk > 0)?;
            let mut done = BTreeSet::new();
            for span in value.get("done")?.as_array()? {
                let [first, end] = span.as_array()?.as_slice() else {
                    return None;
                };
                done.extend(first.as_u64()?..end.as_u64()?);
            }
            Some(prefix(&done, total, chunk))
        })
        .unwrap_or(0);
    let size = file.metadata().map(|meta| meta.len()).unwrap_or(0);
    let _ = file.set_len(keep.min(size));
    let _ = fs::remove_file(side);
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHUNK: u64 = 64;

    fn part_in(folder: &Path, bytes: usize) -> (PathBuf, File) {
        let part = folder.join("t.gguf.part");
        fs::write(&part, vec![7; bytes]).unwrap();
        let file = hold(&part).unwrap();
        (part, file)
    }

    #[test]
    fn ranges_and_the_unbroken_start() {
        let done: BTreeSet<u64> = [0, 1, 2, 5, 6, 9].into();
        assert_eq!(ranges(&done), [[0, 3], [5, 7], [9, 10]]);
        assert_eq!(prefix(&done, 1000, CHUNK), 3 * CHUNK);
        assert_eq!(prefix(&done, 100, CHUNK), 100);
    }

    #[test]
    fn a_list_is_saved_and_read_back() {
        let folder = tempfile::tempdir().unwrap();
        let (part, file) = part_in(folder.path(), 5 * 64);
        let done: BTreeSet<u64> = [0, 1, 3].into();
        assert!(save(&file, &part, 1000, CHUNK, &done));
        assert_eq!(load(&file, &part, 1000, CHUNK), done);
        assert!(!beside(&part, ".chunks.tmp").exists());
        file.set_len(2 * 64).unwrap();
        assert_eq!(load(&file, &part, 1000, CHUNK), [0, 1].into());
    }

    #[test]
    fn a_list_of_another_file_starts_over() {
        let folder = tempfile::tempdir().unwrap();
        let (part, file) = part_in(folder.path(), 3 * 64);
        fs::write(
            beside(&part, ".chunks"),
            r#"{"v": 1, "total": 999, "chunk": 64, "done": [[0, 3]]}"#,
        )
        .unwrap();
        assert_eq!(load(&file, &part, 1000, CHUNK), BTreeSet::new());
        assert_eq!(fs::metadata(&part).unwrap().len(), 0);
        assert!(!beside(&part, ".chunks").exists());
    }

    #[test]
    fn a_part_without_a_list_is_a_run_from_the_start() {
        let folder = tempfile::tempdir().unwrap();
        let (part, file) = part_in(folder.path(), 3 * 64 + 10);
        assert_eq!(load(&file, &part, 1000, CHUNK), [0, 1, 2].into());
        file.set_len(1000).unwrap();
        assert_eq!(load(&file, &part, 1000, CHUNK).len(), 16);
        file.set_len(1001).unwrap();
        assert_eq!(load(&file, &part, 1000, CHUNK), BTreeSet::new());
        assert_eq!(file.metadata().unwrap().len(), 0);
    }

    #[test]
    fn the_source_record() {
        let folder = tempfile::tempdir().unwrap();
        let (part, file) = part_in(folder.path(), 64);
        let source = beside(&part, ".src");
        let mirrors = ["https://a/x".to_owned(), "https://b/x".to_owned()];
        claim(&file, &part, "https://a/x", None, &[]);
        assert_eq!(file.metadata().unwrap().len(), 64);
        claim(&file, &part, "https://a/x", Some("e1"), &[]);
        assert!(fs::read_to_string(&source).unwrap().contains("e1"));
        claim(&file, &part, "https://b/x", None, &mirrors);
        assert_eq!(file.metadata().unwrap().len(), 64);
        assert!(fs::read_to_string(&source).unwrap().contains("https://b/x"));
        claim(&file, &part, "https://b/x", Some("e2"), &[]);
        assert_eq!(file.metadata().unwrap().len(), 64);
        claim(&file, &part, "https://b/x", Some("e3"), &[]);
        assert_eq!(file.metadata().unwrap().len(), 0);
        file.set_len(64).unwrap();
        claim(&file, &part, "https://c/x", None, &mirrors);
        assert_eq!(file.metadata().unwrap().len(), 0);
    }

    #[test]
    fn one_stream_keeps_the_unbroken_start() {
        let folder = tempfile::tempdir().unwrap();
        let (part, file) = part_in(folder.path(), 20 * 64);
        fs::write(
            beside(&part, ".chunks"),
            r#"{"v": 1, "total": 2700, "chunk": 64, "done": [[0, 8], [9, 20]]}"#,
        )
        .unwrap();
        single_ready(&file, &part);
        assert_eq!(file.metadata().unwrap().len(), 8 * 64);
        assert!(!beside(&part, ".chunks").exists());
        fs::write(
            beside(&part, ".chunks"),
            r#"{"v": 1, "total": 2700, "chunk": 0, "done": [[0, 8]]}"#,
        )
        .unwrap();
        single_ready(&file, &part);
        assert_eq!(file.metadata().unwrap().len(), 0);
    }
}
