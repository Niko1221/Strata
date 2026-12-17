use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::Failure;
use crate::files::{failed, write_file};
use crate::qwen4_mtp::Entry;

const DENSE_ALIGN: u64 = 256;

/// A file of a draft layer's runtime, written through a large buffer.
pub struct Sink {
    path: PathBuf,
    writer: BufWriter<File>,
}

impl Sink {
    /// Creates (or empties) the file.
    pub fn create(path: PathBuf) -> Result<Self, Failure> {
        let file = File::create(&path).map_err(|error| failed(&path, &error))?;
        Ok(Self {
            writer: BufWriter::with_capacity(8 << 20, file),
            path,
        })
    }

    /// Appends bytes.
    pub fn write(&mut self, bytes: &[u8]) -> Result<(), Failure> {
        self.writer
            .write_all(bytes)
            .map_err(|error| failed(&self.path, &error))
    }

    /// Writes out what is buffered.
    pub fn close(self) -> Result<(), Failure> {
        self.writer
            .into_inner()
            .map(drop)
            .map_err(|error| failed(&self.path, error.error()))
    }
}

/// dense.bin and dense.txt of a draft layer's runtime: each tensor at a multiple of 256 bytes, and a line
/// `name kind rows cols offset bytes` for it.
pub struct Dense {
    sink: Sink,
    listing: PathBuf,
    lines: Vec<String>,
    at: u64,
}

impl Dense {
    /// Starts dense.bin in the runtime folder `out`.
    pub fn create(out: &Path) -> Result<Self, Failure> {
        Ok(Self {
            sink: Sink::create(out.join("dense.bin"))?,
            listing: out.join("dense.txt"),
            lines: Vec::new(),
            at: 0,
        })
    }

    /// Adds a tensor.
    pub fn add(
        &mut self,
        name: &str,
        kind: &str,
        rows: u64,
        cols: u64,
        bytes: &[u8],
    ) -> Result<(), Failure> {
        let pad = self.at.next_multiple_of(DENSE_ALIGN) - self.at;
        self.sink.write(&vec![0; pad as usize])?;
        self.sink.write(bytes)?;
        self.at += pad;
        self.lines.push(format!(
            "{name} {kind} {rows} {cols} {} {}",
            self.at,
            bytes.len()
        ));
        self.at += bytes.len() as u64;
        Ok(())
    }

    /// Ends dense.bin and writes dense.txt; dense.bin's size and the lines.
    pub fn finish(self) -> Result<(u64, Vec<String>), Failure> {
        self.sink.close()?;
        write_file(&self.listing, (self.lines.join("\n") + "\n").as_bytes())?;
        Ok((self.at, self.lines))
    }
}

/// The experts.txt of a runtime whose experts.bin holds, per expert, the gate, up and down rows in their ggml types.
pub fn native_experts(
    out: &Path,
    gu_type: u32,
    d_type: u32,
    experts: u64,
    hidden: u64,
    width: u64,
    blob: u64,
) -> Result<(), Failure> {
    write_file(
        &out.join("experts.txt"),
        format!(
            "format native\ngu_type {gu_type}\nd_type {d_type}\nn_expert {experts}\nn_embd {hidden}\nn_ff {width}\nblob_bytes {blob}\n"
        )
        .as_bytes(),
    )
}

/// dense.bin and dense.txt of the runtime folder `out` from its dense tensors in order; dense.bin's size and how many tensors.
pub fn write_dense(out: &Path, entries: &[Entry]) -> Result<(u64, usize), Failure> {
    let mut dense = Dense::create(out)?;
    for (name, kind, rows, cols, bytes) in entries {
        dense.add(name, kind, *rows, *cols, bytes)?;
    }
    let (size, lines) = dense.finish()?;
    Ok((size, lines.len()))
}
