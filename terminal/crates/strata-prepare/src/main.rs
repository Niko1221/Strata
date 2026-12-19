mod canonical;
mod dflash2;
mod encode;
mod files;
mod gsq_patch;
mod inspect;
mod metal;
#[cfg(test)]
mod mirror;
mod mtp;
mod mtp_fetch;
mod mtp_pack;
mod nvfp4;
mod pack;
mod pack_index;
mod parent;
mod quants;
mod qwen4;
mod qwen4_dense;
mod qwen4_meta;
mod qwen4_mtp;
mod qwen4_strata;
mod runtime;
mod safetensors;
mod strata;
mod strata_pack;
mod tokenizer;

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use strata_gguf::model::{Gguf, Meta, Output};

/// Prepares downloaded model files for the engine.
#[derive(Parser)]
#[command(name = "strata-prepare")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// The native pack of a model: index.txt, dense.bin, conversions.json, tokenizer/ and native_experts.txt (the engine reads the
    /// experts from the GGUF itself, or from experts.bin).
    IqPack {
        /// The model's first shard (the others are found beside it).
        #[arg(long)]
        gguf: PathBuf,
        /// A Q2_0 canonical pack whose dense.bin holds the shared float tensors.
        #[arg(long, conflicts_with = "compat_bf16")]
        base: Option<PathBuf>,
        /// The pack folder.
        #[arg(long)]
        out: PathBuf,
        /// Rewrites the index only.
        #[arg(long)]
        skip_experts: bool,
        /// Dequantizes small non-native projections to BF16 for ordinary GGUFs (rounds weights; leaves the experts and the PLE table
        /// unchanged).
        #[arg(long)]
        compat_bf16: bool,
        /// Also writes experts.bin (the engine otherwise reads the experts from the GGUF itself).
        #[arg(long)]
        experts_bin: bool,
    },
    /// The pack of NVIDIA's Qwen3.8-Flash-Next-FP4-Local: the dense-only GGUF's pack, with the routed experts read from the checkpoint
    /// into experts.bin (no full GGUF in between).
    Nvfp4Pack {
        /// The checkpoint folder.
        #[arg(long)]
        model: PathBuf,
        /// The dense-only GGUF (nvfp4_local_pack.py convert --dense-only).
        #[arg(long)]
        dense_gguf: PathBuf,
        /// The pack folder.
        #[arg(long)]
        out: PathBuf,
    },
    /// The draft layer's `mtp.*` tensors from the BF16 checkpoint (Qwen/Qwen3.8-Flash-Next at its pinned revision, or `--repo`), by
    /// range requests: the checkpoint itself is never downloaded.
    MtpFetch {
        /// What to do.
        #[arg(value_enum)]
        action: mtp_fetch::Action,
        /// The folder of the fetched tensors.
        #[arg(long)]
        out: PathBuf,
        /// Only the tensors whose name holds this.
        #[arg(long)]
        only: Option<String>,
        /// Another checkpoint's resolve address to read the tensors from (a finetune that keeps them,
        /// `https://huggingface.co/<user>/<repo>/resolve/main/`): its tensors are not checked against the pinned SHA-256.
        #[arg(long)]
        repo: Option<String>,
    },
    /// Brings a GSQ-RCO model file (shard 1) to the draft layer of December 7 by fetching only its last stretch, the whole file
    /// checked against the new SHA-256 before anything is written and again after.
    GsqMtpPatch {
        /// The model file.
        #[arg(long)]
        file: PathBuf,
        /// Where the draft layer's stretch starts; it runs to the end of the file.
        #[arg(long)]
        offset: u64,
        /// The size of the new (and the old) file.
        #[arg(long)]
        size: u64,
        /// The new file's SHA-256.
        #[arg(long)]
        sha256: String,
        /// Where the new file is (the whole file's address; only the stretch is read), in the order they are tried.
        #[arg(long, required = true)]
        url: Vec<String>,
        /// Ranges read at once (0: STRATA_DL_CONNECTIONS, at most 4).
        #[arg(long, default_value_t = 0)]
        workers: usize,
    },
    /// The draft layer's GGUF from its `mtp.*` tensors fetched by `mtp-fetch`: the routed experts quantized, the rest kept.
    MtpPack {
        /// The folder `mtp-fetch` fetched into.
        #[arg(long)]
        src: PathBuf,
        /// The format of the routed experts.
        #[arg(long, value_enum, default_value = "q2_0")]
        experts: mtp_pack::Format,
        /// The GGUF to write.
        #[arg(long)]
        out: PathBuf,
        /// Experts per tensor used for the error report.
        #[arg(long, default_value_t = 8, value_parser = clap::value_parser!(u64).range(1..))]
        check_experts: u64,
    },
    /// The draft layer's runtime folder (experts.bin, dense.bin, dense.txt) from the packed MTP GGUF.
    MtpRt {
        /// The packed MTP GGUF (strata-prepare mtp-pack).
        #[arg(long)]
        gguf: PathBuf,
        /// The runtime folder.
        #[arg(long)]
        out: PathBuf,
    },
    /// The draft layer's runtime folder from a Qwen4 MTP block: `blk.<trunk>` of a qwen4exp GGUF (the MTP sidecar, or shard 1 of a
    /// model that carries it), or a Hugging Face MTP head in safetensors.
    Qwen4MtpRt {
        /// The qwen4exp GGUF.
        #[arg(
            long,
            required_unless_present = "safetensors",
            conflicts_with = "safetensors"
        )]
        gguf: Option<PathBuf>,
        /// The MTP head in safetensors (CodeMTP's mtp-coding-head.safetensors).
        #[arg(long)]
        safetensors: Option<PathBuf>,
        /// The runtime folder.
        #[arg(long)]
        out: PathBuf,
        /// The format of the routed experts in experts.bin.
        #[arg(long, value_enum, default_value = "iq4_nl")]
        experts: qwen4_mtp::Experts,
        /// Added to every RMSNorm weight of a safetensors head, whose norms are stored zero-centred.
        #[arg(long, default_value_t = 1.0, allow_negative_numbers = true)]
        norm_offset: f64,
    },
    /// The dense half of a Qwen4-35B-A3B .strata tier as a qwen4exp GGUF (the routed experts stay in the .strata), for the Metal
    /// window and the main engine.
    Qwen4StrataGguf(qwen4_dense::Conversion),
    /// The engine pack of a converted Qwen4 .strata GGUF made to pass the engine's layout check: the Mac's expert blob sizes, or with
    /// `--q4s` native_experts.txt v6 from the .strata's expert directory for the main engine.
    Qwen4PackFix {
        /// The pack folder.
        pack: PathBuf,
        /// Writes native_experts.txt v6 from `--strata`.
        #[arg(long, requires = "strata")]
        q4s: bool,
        /// The .strata file of the model.
        #[arg(long)]
        strata: Option<PathBuf>,
        /// Experts per layer.
        #[arg(long, default_value_t = 256, value_parser = clap::value_parser!(u64).range(1..))]
        n_expert: u64,
    },
    /// The Metal engine's draft-layer GGUF from Qwen4-35B-A3B-MTP.strata, the routed experts left in the .strata.
    Qwen4MtpStrataGguf {
        /// MTP.strata.
        #[arg(long)]
        strata: PathBuf,
        /// The GGUF to write.
        #[arg(long)]
        out: PathBuf,
        /// A manifest JSON to read in place of the file's own.
        #[arg(long)]
        manifest: Option<PathBuf>,
    },
    /// The main engine's draft-layer runtime folder from Qwen4-35B-A3B-MTP.strata, the routed experts read from the .strata.
    Qwen4MtpStrataRt {
        /// MTP.strata.
        #[arg(long)]
        strata: PathBuf,
        /// The runtime folder.
        #[arg(long)]
        out: PathBuf,
        /// A manifest JSON to read in place of the file's own.
        #[arg(long)]
        manifest: Option<PathBuf>,
        /// Added to every RMSNorm weight, which MTP.strata stores zero-centred.
        #[arg(long, default_value_t = 1.0, allow_negative_numbers = true)]
        norm_offset: f64,
    },
    /// The picture reader's mmproj GGUF from Qwen4-35B-A3B-Vision.strata.
    Qwen4VisionGguf {
        /// Vision.strata.
        #[arg(long)]
        strata: PathBuf,
        /// The GGUF to write.
        #[arg(long)]
        out: PathBuf,
        /// A manifest JSON to read in place of the file's own.
        #[arg(long)]
        manifest: Option<PathBuf>,
        /// Another mmproj to compare the result with, key by key and tensor by tensor.
        #[arg(long)]
        check_template: Option<PathBuf>,
    },
    /// The DFlash2 drafter's runtime file (DF2P) from its safetensors checkpoint and config.json: the matrices as Q8_0, or Q4_0
    /// with `--q4_0`; `--q4_0-selector` makes the selector's two codebooks Q4_0 rows too.
    Dflash2Pack {
        /// The checkpoint (model.safetensors).
        model: PathBuf,
        /// Its config.json.
        config: PathBuf,
        /// The pack to write.
        out: PathBuf,
        /// The matrices as ggml Q4_0.
        #[arg(long = "q4_0")]
        q4_0: bool,
        /// The matrices and the selector's codebooks as ggml Q4_0.
        #[arg(long = "q4_0-selector")]
        q4_0_selector: bool,
    },
    /// A finished Q4_0 DFlash2 pack with the selector's BF16 codebooks as Q4_0 rows, every other tensor unchanged.
    Dflash2Selector {
        /// The pack to read.
        pack: PathBuf,
        /// The pack to write.
        out: PathBuf,
    },
    /// Unsloth's multi-shard GGUF as one file for the Metal engine: shard 1's metadata, every tensor but the n-gram table (the dense
    /// ones first, then each layer's experts), each on a 16 KiB boundary.
    MetalRepack {
        /// The set's first shard (`<name>-00001-of-0000N.gguf`).
        #[arg(long)]
        shard1: PathBuf,
        /// The GGUF to write.
        #[arg(long)]
        out: PathBuf,
        /// Hashes every tensor of the output against its source shard.
        #[arg(long)]
        verify: bool,
    },
    /// The routed experts of a 48-layer, 512-expert GGUF re-laid for SSD streaming: each expert's gate, up and down slices together.
    StreamExperts {
        /// The model's GGUF (shard 1 or the repacked file).
        #[arg(long)]
        gguf: PathBuf,
        /// The file to write (by default `<gguf>.experts`).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Compares every expert of the result with the GGUF.
        #[arg(long)]
        verify: bool,
        /// Prints the size the file will have, in bytes, and writes nothing.
        #[arg(long, conflicts_with_all = ["out", "verify"])]
        size: bool,
    },
    /// The canonical pack of a Qwen3.8-Flash-Next Q2_0 GGUF (docs/pack-format.md) for the AVX-512 kernel: build, verify or
    /// summarise it.
    StrataPack {
        #[command(subcommand)]
        action: strata_pack::Action,
    },
    /// The flat index of a canonical pack's dense tensors (its manifest.json) for the engine's loader.
    PackIndex {
        /// The pack folder (strata-prepare strata-pack build).
        #[arg(long, default_value = "pack/full")]
        pack: PathBuf,
        /// The index to write (by default `<pack>/index.txt`).
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
    /// The tokenizer of a GGUF, or of a Hugging Face folder, as `<out>/tokenizer/`, so the engine never opens the weights for it.
    Tokenizer {
        /// The model's first shard.
        #[arg(long, required_unless_present = "hf", conflicts_with = "hf")]
        gguf: Option<PathBuf>,
        /// A Hugging Face folder: tokenizer.json (a BPE model), and tokenizer_config.json and chat_template.jinja when it has them.
        #[arg(long, requires = "pre")]
        hf: Option<PathBuf>,
        /// How the Hugging Face tokenizer splits text, by its `tokenizer.ggml.pre` name (qwen35, gpt-4o...).
        #[arg(long, requires = "hf")]
        pre: Option<String>,
        /// The pack folder.
        #[arg(long)]
        out: PathBuf,
    },
    /// Which Strata model a GGUF is, and whether Strata runs it, from its headers alone (a few MB a file, by range requests for a
    /// remote one): the real storage of every weight group, then the comparison with the files setup installs
    /// (data/gguf_fingerprints.json). Exit 2: Strata cannot run it.
    Inspect {
        /// `ms:owner/repo` (ModelScope), `hf:owner/repo` (Hugging Face; HF_ENDPOINT is honoured), an address, a .gguf file or a
        /// folder.
        #[arg(required_unless_present = "fingerprints")]
        source: Option<String>,
        /// A variant name or pattern (IQ3_S, UD-Q2_K_XL, UD-Q4_*).
        variant: Option<String>,
        /// Reads the headers of the files setup installs and writes their table to this file.
        #[arg(long, value_name = "OUT")]
        fingerprints: Option<PathBuf>,
    },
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

impl From<String> for Failure {
    fn from(why: String) -> Self {
        Self(why)
    }
}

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
        Some(Meta::Text(text)) => strata_helper::python::quoted(text),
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
        Command::IqPack {
            gguf,
            base,
            out,
            skip_experts,
            compat_bf16,
            experts_bin,
        } => {
            parent::exit_with_parent();
            pack::pack(
                pack::Options {
                    gguf,
                    base,
                    out,
                    skip_experts,
                    compat_bf16,
                    experts_bin,
                },
                None,
            )
        }
        Command::Nvfp4Pack {
            model,
            dense_gguf,
            out,
        } => {
            parent::exit_with_parent();
            nvfp4::Checkpoint::open(&model).and_then(|checkpoint| {
                pack::pack(
                    pack::Options {
                        gguf: dense_gguf,
                        base: None,
                        out,
                        skip_experts: false,
                        compat_bf16: false,
                        experts_bin: true,
                    },
                    Some(checkpoint),
                )
            })
        }
        Command::MtpPack {
            src,
            experts,
            out,
            check_experts,
        } => mtp_pack::pack(&src, experts, &out, check_experts),
        Command::MtpFetch {
            action,
            out,
            only,
            repo,
        } => mtp_fetch::run(action, &out, only.as_deref(), repo.as_deref()),
        Command::GsqMtpPatch {
            file,
            offset,
            size,
            sha256,
            url,
            workers,
        } => Ok(gsq_patch::patch(
            &file, offset, size, &sha256, &url, workers,
        )),
        Command::MtpRt { gguf, out } => mtp::runtime(&gguf, &out),
        Command::PackIndex { pack, out } => pack_index::index(&pack, out),
        Command::Qwen4MtpRt {
            gguf,
            safetensors,
            out,
            experts,
            norm_offset,
        } => qwen4_mtp::runtime(
            gguf.as_deref(),
            safetensors.as_deref(),
            &out,
            experts,
            norm_offset,
        ),
        Command::Qwen4StrataGguf(conversion) => qwen4_dense::strata_gguf(&conversion),
        Command::Qwen4PackFix {
            pack,
            q4s,
            strata,
            n_expert,
        } => qwen4_strata::pack_fix(&pack, strata.as_deref().filter(|_| q4s), n_expert),
        Command::Qwen4MtpStrataGguf {
            strata,
            out,
            manifest,
        } => qwen4_strata::mtp_gguf(&strata, &out, manifest.as_deref()),
        Command::Qwen4MtpStrataRt {
            strata,
            out,
            manifest,
            norm_offset,
        } => qwen4_strata::mtp_runtime(&strata, &out, manifest.as_deref(), norm_offset),
        Command::Qwen4VisionGguf {
            strata,
            out,
            manifest,
            check_template,
        } => qwen4_strata::vision_gguf(
            &strata,
            &out,
            manifest.as_deref(),
            check_template.as_deref(),
        ),
        Command::Dflash2Pack {
            model,
            config,
            out,
            q4_0,
            q4_0_selector,
        } => dflash2::pack(&model, &config, &out, q4_0, q4_0_selector),
        Command::Dflash2Selector { pack, out } => dflash2::convert_selector(&pack, &out),
        Command::MetalRepack {
            shard1,
            out,
            verify,
        } => metal::repack(&shard1, &out, verify),
        Command::StreamExperts {
            gguf,
            out,
            verify,
            size,
        } => metal::stream_experts(&gguf, out.as_deref(), verify, size),
        Command::StrataPack { action } => strata_pack::run(action),
        Command::Inspect {
            source,
            variant,
            fingerprints,
        } => match (fingerprints, source) {
            (Some(out), _) => inspect::fingerprints(&out),
            (None, source) => inspect::run(&source.unwrap_or_default(), variant.as_deref()),
        },
        Command::Tokenizer { gguf, hf, pre, out } => match gguf {
            Some(gguf) => Gguf::read(&gguf)
                .map_err(|why| Failure(format!("{}: {why}", gguf.display())))
                .and_then(|file| tokenizer::extract(&file, &out)),
            None => tokenizer::extract_hf(&hf.unwrap_or_default(), &pre.unwrap_or_default(), &out),
        }
        .map(|()| 0),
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
