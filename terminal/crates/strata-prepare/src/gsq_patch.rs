use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};
use strata_helper::reason;
use strata_net::rule::Gone;

use crate::files::file_name;
use crate::mtp_fetch::{OFFLINE, Progress, Reader, Trouble, connections, pick_chunk};
use crate::parent;

const NOT_THIS_FILE: u8 = 3;
const FAILED: u8 = 6;
const NOT_WRITABLE: u8 = 7;
const BLOCK: usize = 16 << 20;
const MIB: f64 = (1 << 20) as f64;

fn say(text: &str) {
    let _ = writeln!(io::stdout(), "{text}");
}

/// The SHA-256 state after the first `offset` bytes of the file, with a line every 10 s.
fn hash_head(path: &Path, offset: u64, label: &str) -> io::Result<Sha256> {
    let mut file = File::open(path)?;
    let mut digest = Sha256::new();
    let mut block = vec![0; BLOCK];
    let (mut done, mut last) = (0, Instant::now());
    while done < offset {
        let want = (offset - done).min(BLOCK as u64) as usize;
        let count = file.read(&mut block[..want])?;
        if count == 0 {
            return Err(io::Error::other("the file is shorter than expected"));
        }
        digest.update(&block[..count]);
        done += count as u64;
        if last.elapsed() >= Duration::from_secs(10) {
            last = Instant::now();
            say(&format!(
                "  checking {label}: {}%",
                100 * done / offset.max(1)
            ));
        }
    }
    Ok(digest)
}

/// `head` followed by the file's bytes from `offset` to its end, in hex.
fn with_tail(head: &Sha256, path: &Path, offset: u64) -> io::Result<String> {
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(offset))?;
    let mut digest = head.clone();
    io::copy(&mut file, &mut digest)?;
    Ok(format!("{:x}", digest.finalize()))
}

fn host(url: &str) -> &str {
    if url.contains("//") {
        url.split('/').nth(2).unwrap_or("")
    } else {
        url
    }
}

/// The bytes `offset..size` of the new file, from the first of `urls` that delivers them (each range a 206 with exactly the range
/// asked for).
fn fetch_tail(
    reader: &Reader,
    urls: &[String],
    (offset, size): (u64, u64),
    workers: usize,
) -> Result<Vec<u8>, Trouble> {
    let chunk = pick_chunk(size - offset, workers);
    let mut problem = None;
    for url in urls {
        let progress = Progress::new(size - offset, 0);
        let mut data = Vec::new();
        let read = reader.ranged(
            url,
            (offset, size - 1),
            chunk,
            workers,
            Some(&progress),
            |piece| {
                data.extend_from_slice(&piece);
                Ok(())
            },
        );
        let trouble = match read {
            Ok(()) => return Ok(data),
            Err(Trouble::Net(failure)) if failure.kind == Gone::Offline => {
                return Err(Trouble::Net(failure));
            }
            Err(trouble) => trouble,
        };
        say(&format!(
            "  {} did not deliver the changed part ({trouble})",
            host(url)
        ));
        problem = Some(trouble);
    }
    Err(problem
        .unwrap_or_else(|| Trouble::Other("no address to read the changed part from".to_owned())))
}

/// `gsq-mtp-patch`: brings a GSQ-RCO model file (shard 1) from its December 4 draft layer to the December 7 one by fetching only the
/// changed stretch (from `offset` to the end), checking the whole file against `sha256` before anything is written and again after.
/// Exit codes: 0 the file is the new one, 3 it is not a file this can fix (nothing changed), 5 no connection, 6 the stretch could
/// not be fetched or did not check, 7 the file could not be written.
pub fn patch(
    path: &Path,
    offset: u64,
    size: u64,
    sha256: &str,
    urls: &[String],
    workers: usize,
) -> u8 {
    parent::exit_with_parent();
    patch_with(
        &Reader::default(),
        path,
        (offset, size),
        sha256,
        urls,
        workers,
    )
}

fn patch_with(
    reader: &Reader,
    path: &Path,
    (offset, size): (u64, u64),
    sha256: &str,
    urls: &[String],
    workers: usize,
) -> u8 {
    let sha256 = sha256.to_lowercase();
    let workers = if workers == 0 {
        connections().min(4)
    } else {
        workers
    };
    let label = file_name(path);
    let have = match path.metadata() {
        Ok(meta) => meta.len(),
        Err(error) => {
            say(&format!("  {label}: {}", reason(&error)));
            return NOT_THIS_FILE;
        }
    };
    if have != size || !(0 < offset && offset < size) {
        say(&format!(
            "  {label} is {have} bytes, not {size}: not the file this fixes"
        ));
        return NOT_THIS_FILE;
    }
    say(&format!(
        "  checking {label} (SHA-256 of the part before the draft layer, {:.1} GB) ...",
        offset as f64 / 1e9
    ));
    let read = hash_head(path, offset, &label)
        .and_then(|head| with_tail(&head, path, offset).map(|already| (head, already)));
    let head = match read {
        Ok((_, already)) if already == sha256 => {
            say(&format!("  {label} already has the new draft layer"));
            return 0;
        }
        Ok((head, _)) => head,
        Err(error) => {
            say(&format!("  {label} could not be read: {}", reason(&error)));
            return FAILED;
        }
    };
    say(&format!(
        "  {label} has the earlier draft layer: fetching only the changed part ({:.0} MiB of {:.1} GB) ...",
        (size - offset) as f64 / MIB,
        size as f64 / 1e9
    ));
    let new = match fetch_tail(reader, urls, (offset, size), workers) {
        Ok(new) => new,
        Err(Trouble::Net(failure)) => {
            say(&format!("  {failure}"));
            return if failure.kind == Gone::Offline {
                OFFLINE
            } else {
                FAILED
            };
        }
        Err(trouble) => {
            say(&format!(
                "  the changed part could not be fetched: {trouble}"
            ));
            return FAILED;
        }
    };
    if new.len() as u64 != size - offset {
        say(&format!(
            "  the changed part is {} bytes, not {}",
            new.len(),
            size - offset
        ));
        return FAILED;
    }
    let mut check = head.clone();
    check.update(&new);
    let check = format!("{:x}", check.finalize());
    if check != sha256 {
        say(&format!(
            "  the part of {label} before the draft layer plus the fetched part is not the new file (SHA-256 {}...): nothing was changed",
            &check[..12]
        ));
        return NOT_THIS_FILE;
    }
    let written = OpenOptions::new()
        .write(true)
        .open(path)
        .and_then(|mut file| {
            file.seek(SeekFrom::Start(offset))?;
            file.write_all(&new)?;
            file.sync_all()
        });
    if let Err(error) = written {
        say(&format!(
            "  {label} could not be written ({}): is a model using it?",
            reason(&error)
        ));
        return NOT_WRITABLE;
    }
    match with_tail(&head, path, offset) {
        Ok(back) if back == sha256 => {
            say(&format!(
                "  {label} now has the new draft layer ({} MiB written, SHA-256 {}... checked)",
                new.len() >> 20,
                &sha256[..12.min(sha256.len())]
            ));
            0
        }
        Ok(back) => {
            say(&format!(
                "  {label} does not check after the write (SHA-256 {}...): it is left for the next run to complete",
                &back[..12]
            ));
            NOT_WRITABLE
        }
        Err(error) => {
            say(&format!("  {label} could not be read: {}", reason(&error)));
            FAILED
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::mirror::{Mirror, file, serve, status};

    const SIZE: u64 = 4096;
    const OFFSET: u64 = 3000;

    fn new_file() -> Vec<u8> {
        (0..SIZE).map(|at| (at % 251) as u8).collect()
    }

    fn old_file() -> Vec<u8> {
        let mut old = new_file();
        for byte in &mut old[OFFSET as usize..] {
            *byte ^= 0x5a;
        }
        old
    }

    fn sha(data: &[u8]) -> String {
        format!("{:x}", Sha256::digest(data))
    }

    fn sending(data: Vec<u8>) -> (Mirror, Arc<AtomicUsize>) {
        let sent = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&sent);
        let mirror = serve(move |asked, _| {
            if let Some((start, end)) = asked.range {
                count.fetch_add((end - start + 1) as usize, Ordering::SeqCst);
            }
            file(&data, asked.range)
        });
        (mirror, sent)
    }

    fn run(path: &Path, urls: &[String]) -> u8 {
        patch_with(
            &Reader::quick(),
            path,
            (OFFSET, SIZE),
            &sha(&new_file()).to_uppercase(),
            urls,
            2,
        )
    }

    fn written(data: &[u8]) -> (tempfile::TempDir, std::path::PathBuf) {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("shard1.gguf");
        fs::write(&path, data).unwrap();
        (folder, path)
    }

    #[test]
    fn the_old_file_becomes_the_new_one_from_its_last_stretch_alone() {
        let (mirror, sent) = sending(new_file());
        let (_folder, path) = written(&old_file());
        assert_eq!(run(&path, &[format!("{}/new.gguf", mirror.base)]), 0);
        assert_eq!(fs::read(&path).unwrap(), new_file());
        assert_eq!(sent.load(Ordering::SeqCst) as u64, SIZE - OFFSET);
        assert_eq!(run(&path, &[format!("{}/new.gguf", mirror.base)]), 0);
        assert_eq!(
            sent.load(Ordering::SeqCst) as u64,
            SIZE - OFFSET,
            "a new file fetches nothing"
        );
    }

    #[test]
    fn a_half_written_stretch_is_completed() {
        let (mirror, _) = sending(new_file());
        let mut half = old_file();
        half[OFFSET as usize..3500].copy_from_slice(&new_file()[OFFSET as usize..3500]);
        let (_folder, path) = written(&half);
        assert_eq!(run(&path, &[format!("{}/new.gguf", mirror.base)]), 0);
        assert_eq!(fs::read(&path).unwrap(), new_file());
    }

    #[test]
    fn a_file_that_is_not_the_new_one_before_its_stretch_is_never_touched() {
        let (mirror, _) = sending(new_file());
        let mut other = old_file();
        other[10] ^= 1;
        let (_folder, path) = written(&other);
        assert_eq!(
            run(&path, &[format!("{}/new.gguf", mirror.base)]),
            NOT_THIS_FILE
        );
        assert_eq!(fs::read(&path).unwrap(), other);
        let (_folder, path) = written(&old_file()[..4000]);
        assert_eq!(
            run(&path, &[format!("{}/new.gguf", mirror.base)]),
            NOT_THIS_FILE
        );
        assert_eq!(run(&path.with_extension("missing"), &[]), NOT_THIS_FILE);
    }

    #[test]
    fn a_server_that_sends_other_bytes_changes_nothing() {
        let (mirror, _) = sending(old_file());
        let (_folder, path) = written(&old_file());
        assert_eq!(
            run(&path, &[format!("{}/new.gguf", mirror.base)]),
            NOT_THIS_FILE
        );
        assert_eq!(fs::read(&path).unwrap(), old_file());
    }

    #[test]
    fn offline_and_a_failing_server_leave_the_file_as_it_is() {
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let (_folder, path) = written(&old_file());
        assert_eq!(
            run(&path, &[format!("http://127.0.0.1:{port}/new.gguf")]),
            OFFLINE
        );
        let failing = serve(|_, _| status(404));
        assert_eq!(run(&path, &[format!("{}/new.gguf", failing.base)]), FAILED);
        assert_eq!(fs::read(&path).unwrap(), old_file());
    }

    #[test]
    fn the_next_address_gets_its_turn() {
        let failing = serve(|_, _| status(404));
        let (mirror, _) = sending(new_file());
        let (_folder, path) = written(&old_file());
        let urls = [
            format!("{}/gone.gguf", failing.base),
            format!("{}/new.gguf", mirror.base),
        ];
        assert_eq!(run(&path, &urls), 0);
        assert_eq!(fs::read(&path).unwrap(), new_file());
        assert_eq!(host("https://huggingface.co/a/b"), "huggingface.co");
        assert_eq!(host("plain"), "plain");
    }
}
