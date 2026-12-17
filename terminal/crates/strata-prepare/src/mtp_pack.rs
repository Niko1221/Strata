use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::ValueEnum;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use strata_gguf::model::{Meta, Output, Writer, block};
use strata_helper::json::dumps;

use crate::Failure;
use crate::encode::{Rounding, iq4_nl, q2_0, q4_0, q8_0, sum};
use crate::files::{failed, read_range, remove, rename, tidy, write_file};
use crate::quants::{BF16, F32, IQ4_NL, Q2_0, Q4_0, Q8_0, dequantize};

const EXPERTS: [&str; 2] = [
    "mtp.layers.0.mlp.experts.gate_up_proj",
    "mtp.layers.0.mlp.experts.down_proj",
];

/// The format of the routed experts in the packed draft layer.
#[derive(Clone, Copy, ValueEnum)]
pub enum Format {
    #[value(name = "iq4_nl")]
    Iq4Nl,
    #[value(name = "q2_0")]
    Q2_0,
    #[value(name = "q4_0")]
    Q4_0,
    #[value(name = "q8_0")]
    Q8_0,
}

impl Format {
    fn name(self) -> String {
        self.to_possible_value()
            .map(|value| value.get_name().to_owned())
            .unwrap_or_default()
    }

    fn kind(self) -> u32 {
        match self {
            Self::Iq4Nl => IQ4_NL,
            Self::Q2_0 => Q2_0,
            Self::Q4_0 => Q4_0,
            Self::Q8_0 => Q8_0,
        }
    }

    fn quantizer(self) -> &'static str {
        match self {
            Self::Q2_0 => "per-block MSE scale search",
            Self::Iq4Nl => "IQ4_NL least-squares scale search",
            Self::Q4_0 | Self::Q8_0 => "ggml reference",
        }
    }

    fn encode(self, values: &[f32]) -> Vec<u8> {
        match self {
            Self::Iq4Nl => iq4_nl(values, 2),
            Self::Q2_0 => q2_0(values),
            Self::Q4_0 => q4_0(values),
            Self::Q8_0 => q8_0(values, Rounding::Even),
        }
    }
}

/// A tensor of the fetched draft layer, as `tools/mtp_fetch.py` lists it.
#[derive(Deserialize)]
struct Entry {
    name: String,
    shape: Vec<u64>,
    file: PathBuf,
    sha256: Value,
}

fn values(bytes: &[u8]) -> Result<Vec<f32>, Failure> {
    dequantize(BF16, bytes).map_err(Failure)
}

fn mean(values: &[f32]) -> f32 {
    (f64::from(sum(values)) / values.len() as f64) as f32
}

/// `value` rounded to `digits` decimals, as Python's `round` gives it.
fn round(value: f64, digits: usize) -> f64 {
    format!("{value:.digits$}").parse().unwrap_or(value)
}

/// The RMS error of an expert's blocks relative to the RMS of its values.
fn relative_error(format: Format, blob: &[u8], reference: &[f32]) -> Result<f64, Failure> {
    let got = dequantize(format.kind(), blob).map_err(Failure)?;
    let misses: Vec<f32> = got
        .iter()
        .zip(reference)
        .map(|(got, want)| (got - want) * (got - want))
        .collect();
    let squares: Vec<f32> = reference.iter().map(|value| value * value).collect();
    Ok(f64::from(
        mean(&misses).sqrt() / (mean(&squares).sqrt() + 1e-12),
    ))
}

/// Writes the experts of one tensor, an expert at a time, and its report entry.
fn experts(
    entry: &Entry,
    path: &Path,
    format: Format,
    check: u64,
    output: &mut Output,
    part: &Path,
) -> Result<Value, Failure> {
    let started = Instant::now();
    let per: u64 = entry.shape[1..].iter().product();
    let mut errors = Vec::new();
    let mut bytes = 0;
    for expert in 0..entry.shape[0] {
        let reference = values(&read_range(path, expert * per * 2, per * 2)?)?;
        let blob = format.encode(&reference);
        if expert < check {
            errors.push(relative_error(format, &blob, &reference)?);
        }
        output.write(&blob).map_err(|error| failed(part, &error))?;
        bytes += blob.len();
    }
    Ok(json!({
        "tensor": entry.name,
        "format": format.name(),
        "bytes": bytes,
        "relative_rms_error_first_experts": round(sum(&errors) / errors.len() as f64, 5),
        "seconds": round(started.elapsed().as_secs_f64(), 1),
    }))
}

/// Packs the fetched `mtp.*` tensors of `src` into the draft layer's GGUF at `out`: the routed experts in `format`, 1-D norms as
/// F32, the rest as BF16; `<out>.report.json` gives each tensor's size and the experts' error on the first `check` experts.
pub fn pack(src: &Path, format: Format, out: &Path, check: u64) -> Result<u8, Failure> {
    let listing = src.join("mtp-manifest.json");
    let text = fs::read(&listing).map_err(|error| failed(&listing, &error))?;
    let mut entries: Vec<Entry> = serde_json::from_slice(&text)
        .map_err(|why| Failure(format!("{}: {why}", tidy(&listing).display())))?;
    let digests: BTreeMap<&str, &Value> = entries
        .iter()
        .map(|entry| (entry.name.as_str(), &entry.sha256))
        .collect();
    let source = format!("{:x}", Sha256::digest(dumps(&digests, None, true)));
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    let [per_block, _] = block(format.kind()).map_err(|why| Failure(why.to_string()))?;
    let mut writer = Writer::new("qwen4exp-mtp");
    for (key, value) in [
        (
            "strata.mtp.source",
            "Qwen/Qwen3.8-Flash-Next BF16 checkpoint, mtp.* tensors".to_owned(),
        ),
        ("strata.mtp.source_sha256", source),
        ("strata.mtp.expert_format", format.name()),
        ("strata.mtp.expert_quantizer", format.quantizer().to_owned()),
    ] {
        writer.field(key, Meta::Text(value));
    }
    for entry in &entries {
        let path = tidy(&src.join(&entry.file));
        let count: u64 = entry.shape.iter().product();
        let size = fs::metadata(&path)
            .map_err(|error| failed(&path, &error))?
            .len();
        if size != count * 2 {
            return Err(Failure(format!(
                "{}: {} values, expected shape {:?}",
                path.display(),
                size / 2,
                entry.shape
            )));
        }
        let kind = if EXPERTS.contains(&entry.name.as_str()) {
            let inner = match entry.shape[..] {
                [_, .., inner] => inner,
                _ => {
                    return Err(Failure(format!(
                        "{}: shape {:?} has no expert axis",
                        entry.name, entry.shape
                    )));
                }
            };
            if !inner.is_multiple_of(per_block) {
                return Err(Failure(format!(
                    "{}: inner dim {inner} not a multiple of {per_block}",
                    entry.name
                )));
            }
            format.kind()
        } else if entry.shape.len() == 1 {
            F32
        } else {
            BF16
        };
        writer
            .tensor(
                &entry.name,
                entry.shape.iter().rev().copied().collect(),
                kind,
            )
            .map_err(|why| Failure(why.to_string()))?;
    }
    let mut part = OsString::from(out);
    part.push(".part");
    let part = PathBuf::from(part);
    let mut output = writer
        .create(&part)
        .map_err(|why| Failure(why.to_string()))?;
    let written = write(src, &entries, format, check, &mut output, &part).and_then(|report| {
        output.finish().map_err(|error| failed(&part, &error))?;
        Ok(report)
    });
    let report = match written {
        Ok(report) => report,
        Err(why) => {
            remove(&part)?;
            return Err(why);
        }
    };
    rename(&part, out)?;
    let total: u64 = report
        .iter()
        .filter_map(|entry| entry["bytes"].as_u64())
        .sum();
    let mut name = OsString::from(out);
    name.push(".report.json");
    write_file(
        Path::new(&name),
        dumps(
            &json!({"total_bytes": total, "tensors": report}),
            Some(1),
            true,
        )
        .as_bytes(),
    )?;
    println!(
        "wrote {}: {:.3} GB of tensor data",
        out.display(),
        total as f64 / 1e9
    );
    Ok(0)
}

/// Writes every tensor's data in the writer's order, saying each one; the report entries.
fn write(
    src: &Path,
    entries: &[Entry],
    format: Format,
    check: u64,
    output: &mut Output,
    part: &Path,
) -> Result<Vec<Value>, Failure> {
    let mut report = Vec::new();
    for entry in entries {
        let path = tidy(&src.join(&entry.file));
        let row = if EXPERTS.contains(&entry.name.as_str()) {
            experts(entry, &path, format, check, output, part)?
        } else {
            let raw = fs::read(&path).map_err(|error| failed(&path, &error))?;
            let (data, kind) = if entry.shape.len() == 1 {
                let floats: Vec<u8> = values(&raw)?
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect();
                (floats, "F32")
            } else {
                (raw, "BF16")
            };
            output.write(&data).map_err(|error| failed(part, &error))?;
            json!({"tensor": entry.name, "format": kind, "bytes": data.len()})
        };
        output.end().map_err(|error| failed(part, &error))?;
        println!(
            "{}: {} {:.1} MB",
            entry.name,
            row["format"].as_str().unwrap_or_default(),
            row["bytes"].as_u64().unwrap_or_default() as f64 / 1e6
        );
        report.push(row);
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use strata_gguf::model::Gguf;

    fn fetched(src: &Path, tensors: &[(&str, Vec<u64>)]) {
        let mut listing = Vec::new();
        for (name, shape) in tensors {
            let count: u64 = shape.iter().product();
            let bytes: Vec<u8> = (0..count)
                .flat_map(|i| crate::quants::bf16((i % 13) as f32 / 8.0 - 0.75).to_le_bytes())
                .collect();
            fs::write(src.join(name), bytes).unwrap();
            listing.push(json!({"name": name, "shape": shape, "file": name, "sha256": "x"}));
        }
        fs::write(
            src.join("mtp-manifest.json"),
            Value::from(listing).to_string(),
        )
        .unwrap();
    }

    #[test]
    fn packs_the_experts_and_keeps_the_rest() {
        let folder = tempfile::tempdir().unwrap();
        let out = folder.path().join("mtp.gguf");
        fetched(
            folder.path(),
            &[
                ("mtp.norm.weight", vec![64]),
                (EXPERTS[0], vec![2, 128, 64]),
                (EXPERTS[1], vec![2, 64, 64]),
                ("mtp.fc.weight", vec![3, 64]),
            ],
        );
        assert_eq!(pack(folder.path(), Format::Q2_0, &out, 1).ok(), Some(0));
        let file = Gguf::read(&out).unwrap();
        let tensors: Vec<(&str, &[u64], u32)> = file
            .tensors
            .iter()
            .map(|tensor| (tensor.name.as_str(), tensor.dims.as_slice(), tensor.kind))
            .collect();
        assert_eq!(
            tensors,
            [
                ("mtp.fc.weight", &[64, 3][..], BF16),
                (EXPERTS[1], &[64, 64, 2][..], Q2_0),
                (EXPERTS[0], &[64, 128, 2][..], Q2_0),
                ("mtp.norm.weight", &[64][..], F32),
            ]
        );
        let mut name = out.into_os_string();
        name.push(".report.json");
        let report: Value = serde_json::from_slice(&fs::read(name).unwrap()).unwrap();
        assert_eq!(report["total_bytes"], 384 + 2304 + 4608 + 256);
        let error = report["tensors"][1]["relative_rms_error_first_experts"].as_f64();
        assert!(error.is_some_and(|error| error > 0.0 && error < 0.5));
    }

    #[test]
    fn refuses_experts_that_are_not_whole_blocks_and_writes_nothing() {
        let folder = tempfile::tempdir().unwrap();
        let out = folder.path().join("mtp.gguf");
        fetched(folder.path(), &[(EXPERTS[0], vec![2, 4, 48])]);
        let Err(Failure(why)) = pack(folder.path(), Format::Q8_0, &out, 8) else {
            panic!("packed");
        };
        assert_eq!(
            why,
            format!("{}: inner dim 48 not a multiple of 32", EXPERTS[0])
        );
        assert!(!out.exists());
    }
}
