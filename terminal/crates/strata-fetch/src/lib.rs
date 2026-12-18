mod download;
mod engine;
mod net;
mod pieces;
mod probe;
mod small;
mod stream;
mod tuning;

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use sha2::{Digest, Sha256};
use strata_helper::{Refusal, Stop, reason};

pub use download::{Ended, Event, Outcome, Repair, parallel, range_total, repair};
pub use probe::measure;
pub use small::{Fetched, Unread, read};
pub use stream::single;
pub use tuning::{Job, Probe, Small, Stream, times};

/// The code of a refusal for a file that cannot be read or written.
pub const IO_ERROR: u8 = 74;

/// The bytes read at a time: an event follows each block.
const BLOCK: usize = 16 << 20;

fn unreadable(path: &Path, error: &io::Error) -> Refusal {
    Refusal::new(
        IO_ERROR,
        format!("cannot read {}: {}", path.display(), reason(error)),
    )
}

/// The SHA-256 of the file at `path` (lowercase hex) and the bytes read. `read` is told the bytes so far after every 16 MiB
/// block; the reading ends with the stopped refusal once `stopped` says so.
pub fn hash(
    path: &Path,
    stopped: impl Fn() -> bool,
    mut read: impl FnMut(u64),
) -> Result<(String, u64), Refusal> {
    let mut file = File::open(path).map_err(|error| unreadable(path, &error))?;
    let mut digest = Sha256::new();
    let mut block = vec![0; BLOCK];
    let mut done = 0;
    loop {
        if stopped() {
            return Err(Stop::refusal());
        }
        let mut filled = 0;
        while filled < BLOCK {
            match file.read(&mut block[filled..]) {
                Ok(0) => break,
                Ok(count) => filled += count,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return Err(unreadable(path, &error)),
            }
        }
        if filled == 0 {
            break;
        }
        digest.update(&block[..filled]);
        done += filled as u64;
        read(done);
    }
    Ok((format!("{:x}", digest.finalize()), done))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_is_hashed_block_by_block() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("big.gguf");
        let data: Vec<u8> = (0..BLOCK * 2 + 3).map(|at| (at % 251) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let mut seen = Vec::new();
        let (sha, size) = hash(&path, || false, |done| seen.push(done)).unwrap();
        assert_eq!(sha, format!("{:x}", Sha256::digest(&data)));
        assert_eq!(size, data.len() as u64);
        assert_eq!(seen, [BLOCK as u64, 2 * BLOCK as u64, data.len() as u64]);
    }

    #[test]
    fn a_stop_ends_the_reading() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("f");
        std::fs::write(&path, b"abc").unwrap();
        assert_eq!(hash(&path, || true, |_| {}).unwrap_err(), Stop::refusal());
    }

    #[test]
    fn an_empty_file_and_a_missing_one() {
        let folder = tempfile::tempdir().unwrap();
        let empty = folder.path().join("empty");
        std::fs::write(&empty, b"").unwrap();
        assert_eq!(
            hash(&empty, || false, |_| panic!("no block")).unwrap(),
            (
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".to_owned(),
                0
            )
        );
        let missing = hash(&folder.path().join("none"), || false, |_| {}).unwrap_err();
        assert_eq!(missing.code, IO_ERROR);
        assert!(
            missing.message.starts_with("cannot read "),
            "{}",
            missing.message
        );
    }
}
