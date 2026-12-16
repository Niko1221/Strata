mod qwen4;

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use strata_gguf::model::{Meta, Output};

/// Prepares downloaded model files for the engine.
#[derive(Parser)]
#[command(name = "strata-prepare")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// The trunk view of a published Qwen4-35B-A3B GGUF: the trunk's blocks alone, the merged tensors apart, without the in-file MTP
    /// block and the PLE table.
    Qwen4Trunk {
        /// The model's first shard.
        #[arg(long)]
        gguf: PathBuf,
        /// The file to write.
        #[arg(long)]
        out: PathBuf,
        /// Writes IQ1_S routed-expert tensors as IQ1_M with the same values (for engine builds without IQ1_S expert kernels).
        #[arg(long)]
        iq1s_as_iq1m: bool,
    },
}

/// Why a file was not prepared.
pub struct Failure(String);

/// Copies the `bytes` bytes at `start` of `source` into the current tensor of `output`.
fn copy(source: &mut File, start: u64, bytes: u64, output: &mut Output) -> io::Result<()> {
    source.seek(SeekFrom::Start(start))?;
    let mut buffer = vec![0; (8 << 20).min(bytes as usize)];
    let mut left = bytes;
    while left > 0 {
        let take = left.min(buffer.len() as u64) as usize;
        source.read_exact(&mut buffer[..take])?;
        output.write(&buffer[..take])?;
        left -= take as u64;
    }
    Ok(())
}

/// A metadata value as Python's `repr` shows it in a message.
fn shown(value: Option<&Meta>) -> String {
    match value {
        None => "None".to_owned(),
        Some(Meta::Text(text)) => {
            let quote = if text.contains('\'') && !text.contains('"') {
                '"'
            } else {
                '\''
            };
            let mut out = String::from(quote);
            for c in text.chars() {
                match c {
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if c == quote => {
                        out.push('\\');
                        out.push(c);
                    }
                    c => out.push(c),
                }
            }
            out.push(quote);
            out
        }
        Some(other) => other
            .integer()
            .map_or_else(|| format!("{other:?}"), |value| value.to_string()),
    }
}

fn main() -> ExitCode {
    let result = match Cli::parse().command {
        Command::Qwen4Trunk {
            gguf,
            out,
            iq1s_as_iq1m,
        } => qwen4::trunk(&gguf, &out, iq1s_as_iq1m),
    };
    match result {
        Ok(code) => ExitCode::from(code),
        Err(Failure(why)) => {
            eprintln!("strata-prepare: {why}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_are_shown_as_python_shows_them() {
        assert_eq!(shown(None), "None");
        assert_eq!(shown(Some(&Meta::Text("llama".into()))), "'llama'");
        assert_eq!(shown(Some(&Meta::Text("it's".into()))), "\"it's\"");
        assert_eq!(shown(Some(&Meta::Text("a'\"b".into()))), "'a\\'\"b'");
        assert_eq!(shown(Some(&Meta::U32(4))), "4");
    }
}
