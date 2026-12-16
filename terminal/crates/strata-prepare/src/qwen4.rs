use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use strata_gguf::GgufError;
use strata_gguf::model::{Gguf, Meta, Output, Writer, block};

use crate::{Failure, copy, shown};

const ARCHITECTURE: &str = "qwen4exp";
const PREFIX: &str = "qwen4exp.";
const PLE: &str = "per_layer_token_embd.weight";
const IQ1_S: u32 = 19;
const IQ1_M: u32 = 29;
const IQ1_S_BYTES: usize = 50;
const IQ1_M_BYTES: usize = 56;
const BLOCKS: usize = 1 << 16;

/// What one tensor of the trunk view is made of: a source tensor (by its place in the file), a range of its bytes, or its IQ1_S
/// blocks written as IQ1_M.
enum Part {
    Copy(usize),
    Rows(usize, u64, u64),
    Iq1m(usize),
}

fn number(file: &Gguf, key: &str) -> Result<i128, Failure> {
    file.get(key)
        .and_then(Meta::integer)
        .ok_or_else(|| Failure(format!("the file has no integer {key}")))
}

/// A merged tensor and the canonical pair it splits into: (name, first row, end row) each.
type Split = (String, [(String, i128, i128); 2]);

/// Each merged tensor of the trunk's layers and the pair it splits into, in llama.cpp's order (qkv then gate, beta then alpha,
/// down then inject).
fn merged_splits(file: &Gguf, trunk: i128) -> Result<Vec<Split>, Failure> {
    let get = |key: &str| number(file, &format!("{PREFIX}{key}"));
    get("embedding_length")?;
    let state = get("ssm.state_size")?;
    let group = get("ssm.group_count")?;
    let inner = get("ssm.inner_size")?;
    let hc = get("hyper_connection.count")?;
    let low_rank = get("hyper_connection.low_rank")?;
    if state == 0 {
        return Err(Failure(format!("{PREFIX}ssm.state_size is 0")));
    }
    let qkv = 2 * state * group + inner;
    let beta = inner.div_euclid(state);
    let mut out = Vec::new();
    for layer in 0..trunk.max(0) {
        let b = format!("blk.{layer}.");
        let pair = |merged: &str, first: &str, second: &str, cut: i128, end: i128| {
            (
                format!("{b}{merged}.weight"),
                [
                    (format!("{b}{first}.weight"), 0, cut),
                    (format!("{b}{second}.weight"), cut, end),
                ],
            )
        };
        out.push(pair(
            "attn_qkv_gate",
            "attn_qkv",
            "attn_gate",
            qkv,
            qkv + inner,
        ));
        out.push(pair(
            "ssm_beta_alpha",
            "ssm_beta",
            "ssm_alpha",
            beta,
            2 * beta,
        ));
        out.push(pair(
            "hc_attn_down_inject",
            "hc_attn_down",
            "hc_attn_inject",
            low_rank,
            low_rank + hc,
        ));
        out.push(pair(
            "hc_ffn_down_inject",
            "hc_ffn_down",
            "hc_ffn_inject",
            low_rank,
            low_rank + hc,
        ));
    }
    Ok(out)
}

/// `blk.N.ffn_{gate,up,down}_exps.weight`: a routed-expert tensor.
fn routed_expert(name: &str) -> bool {
    name.strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
        .is_some_and(|(layer, rest)| {
            !layer.is_empty()
                && layer.bytes().all(|byte| byte.is_ascii_digit())
                && matches!(
                    rest,
                    "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight"
                )
        })
}

/// Python's `list[:stop]`: a negative stop counts from the end.
fn first(items: &[Meta], stop: i128) -> Vec<Meta> {
    let len = items.len() as i128;
    let end = if stop < 0 {
        (len + stop).max(0)
    } else {
        stop.min(len)
    };
    items[..end as usize].to_vec()
}

/// One IQ1_S block as the IQ1_M block with the same values. Both use the same 2048-entry grid and the same +-0.125 delta; IQ1_M
/// stores a 3-bit scale per 16 values (IQ1_S: per 32), a delta sign per 8 values (IQ1_S: per 32) and the fp16 block scale spread
/// over the top nibbles of its four scale words. So the grid indices' low bytes are kept, and each scale and delta sign is
/// repeated for the halves and eighths of its 32 values.
fn iq1s_to_iq1m(block: &[u8]) -> [u8; IQ1_M_BYTES] {
    let d = u16::from_le_bytes([block[0], block[1]]);
    let mut out = [0; IQ1_M_BYTES];
    out[..32].copy_from_slice(&block[2..34]);
    let mut scales = [0u16; 8];
    for (i, scale) in scales.iter_mut().enumerate() {
        let qh = u16::from_le_bytes([block[34 + 2 * i], block[35 + 2 * i]]);
        let high = |l: u16| ((qh >> (3 * l)) & 7) as u8;
        let sign = ((qh >> 15) & 1) as u8;
        out[32 + 2 * i] = high(0) | sign << 3 | high(1) << 4 | sign << 7;
        out[33 + 2 * i] = high(2) | sign << 3 | high(3) << 4 | sign << 7;
        *scale = (qh >> 12) & 7;
    }
    for k in 0..4 {
        let (a, b) = (scales[2 * k], scales[2 * k + 1]);
        let word = a | a << 3 | b << 6 | b << 9 | ((d >> (4 * k)) & 0xF) << 12;
        out[48 + 2 * k..50 + 2 * k].copy_from_slice(&word.to_le_bytes());
    }
    out
}

fn transcode(
    source: &mut File,
    start: u64,
    bytes: u64,
    output: &mut Output,
) -> std::io::Result<()> {
    source.seek(SeekFrom::Start(start))?;
    let mut input = vec![0; BLOCKS * IQ1_S_BYTES];
    let mut converted = Vec::with_capacity(BLOCKS * IQ1_M_BYTES);
    let mut left = bytes;
    while left > 0 {
        let take = left.min(input.len() as u64) as usize;
        source.read_exact(&mut input[..take])?;
        converted.clear();
        for block in input[..take].chunks_exact(IQ1_S_BYTES) {
            converted.extend(iq1s_to_iq1m(block));
        }
        output.write(&converted)?;
        left -= take as u64;
    }
    Ok(())
}

fn write_parts(
    file: &Gguf,
    parts: &[Part],
    source: &mut File,
    mut output: Output,
) -> std::io::Result<()> {
    for part in parts {
        match *part {
            Part::Copy(index) => {
                let tensor = &file.tensors[index];
                copy(source, tensor.start, tensor.bytes, &mut output)?;
            }
            Part::Rows(index, from, to) => copy(
                source,
                file.tensors[index].start + from,
                to - from,
                &mut output,
            )?,
            Part::Iq1m(index) => {
                let tensor = &file.tensors[index];
                transcode(source, tensor.start, tensor.bytes, &mut output)?;
            }
        }
        output.end()?;
    }
    output.finish()
}

/// Writes the trunk view of the qwen4exp file `gguf` (the published llama.cpp layout, whose last `nextn_predict_layers` blocks are
/// the in-file MTP block) to `out`: `block_count` the trunk's, `nextn_predict_layers` dropped, the per-layer arrays cut to the
/// trunk, no `split.*` keys; the merged tensors split along the output dimension into byte-exact slices of their rows; the MTP
/// block and the PLE table left out. With `iq1s_as_iq1m` a routed-expert IQ1_S tensor is written as IQ1_M, which dequantizes to
/// the same values. The exit code: 1 when the file is not one this cuts.
pub fn trunk(gguf: &Path, out: &Path, iq1s_as_iq1m: bool) -> Result<u8, Failure> {
    let file = Gguf::read(gguf).map_err(|error| Failure(error.to_string()))?;
    let architecture = file.get("general.architecture");
    if !matches!(architecture, Some(Meta::Text(name)) if name == ARCHITECTURE) {
        println!("this is {}, not a qwen4exp file", shown(architecture));
        return Ok(1);
    }
    let block_count = number(&file, &format!("{PREFIX}block_count"))?;
    let mtp = match file.get(&format!("{PREFIX}nextn_predict_layers")) {
        None => 0,
        Some(value) => value
            .integer()
            .ok_or_else(|| Failure(format!("{PREFIX}nextn_predict_layers is not an integer")))?,
    };
    let trunk = block_count - mtp;
    if mtp <= 0 {
        println!("the file has no in-file MTP block (block_count {block_count}); nothing to cut");
    }
    let splits = merged_splits(&file, trunk)?;
    let dropped = format!("blk.{trunk}.");

    let mut writer = Writer::new(ARCHITECTURE);
    writer.align(file.alignment);
    for (key, value) in &file.fields {
        if key == "general.architecture" || key.starts_with("split.") {
            continue;
        }
        let value = match key.strip_prefix(PREFIX) {
            Some("block_count") => value
                .with_integer(trunk)
                .ok_or_else(|| Failure(format!("{key} cannot hold {trunk}")))?,
            Some("nextn_predict_layers") => continue,
            Some("attention.compress_ratios" | "attention.recurrent_layers") => match value {
                Meta::Array(kind, items) => Meta::Array(*kind, first(items, trunk)),
                _ => return Err(Failure(format!("{key} is not an array"))),
            },
            _ => value.clone(),
        };
        writer.field(key, value);
    }

    let mut parts = Vec::new();
    let (mut written, mut transcoded, mut kept) = (0, 0, 0);
    let refuse = |error: GgufError| Failure(error.to_string());
    for (index, tensor) in file.tensors.iter().enumerate() {
        if tensor.name.starts_with(&dropped) || tensor.name == PLE {
            continue;
        }
        let routed = tensor.kind == IQ1_S && routed_expert(&tensor.name);
        if let Some((_, pair)) = splits.iter().find(|(merged, _)| *merged == tensor.name) {
            let rows = tensor.dims.get(1).copied().unwrap_or(1);
            if rows == 0 {
                println!("{}: no output rows", tensor.name);
                return Ok(1);
            }
            let row_bytes = tensor.bytes / rows;
            let [values, size] = block(tensor.kind).map_err(refuse)?;
            if row_bytes % size != 0 {
                return Err(Failure(format!(
                    "{}: a row of {row_bytes} bytes is not whole blocks",
                    tensor.name
                )));
            }
            for (name, from, to) in pair {
                let (from, to) = (u64::try_from(*from), u64::try_from(*to));
                let (Ok(from), Ok(to)) = (from, to) else {
                    return Err(Failure(format!("{}: a negative row", tensor.name)));
                };
                if to * row_bytes > tensor.bytes || from > to {
                    return Err(Failure(format!(
                        "{}: rows {from}-{to} are not in its {rows} rows",
                        tensor.name
                    )));
                }
                writer
                    .tensor(
                        name,
                        vec![row_bytes / size * values, to - from],
                        tensor.kind,
                    )
                    .map_err(refuse)?;
                parts.push(Part::Rows(index, from * row_bytes, to * row_bytes));
                written += 1;
            }
        } else if routed && iq1s_as_iq1m {
            writer
                .tensor(&tensor.name, tensor.dims.clone(), IQ1_M)
                .map_err(refuse)?;
            parts.push(Part::Iq1m(index));
            written += 1;
            transcoded += 1;
            println!(
                "{}: IQ1_S -> IQ1_M (the same values; {} -> {} bytes)",
                tensor.name,
                tensor.bytes,
                tensor.bytes / IQ1_S_BYTES as u64 * IQ1_M_BYTES as u64
            );
        } else {
            if routed {
                kept += 1;
            } else if tensor.kind == IQ1_S && iq1s_as_iq1m {
                println!(
                    "{}: IQ1_S, copied unchanged (not a routed-expert tensor)",
                    tensor.name
                );
            }
            writer
                .tensor(&tensor.name, tensor.dims.clone(), tensor.kind)
                .map_err(refuse)?;
            parts.push(Part::Copy(index));
            written += 1;
        }
        if written % 64 == 0 {
            println!("{written} tensors");
        }
    }

    let output = writer.create(out).map_err(refuse)?;
    let mut source = File::open(gguf).map_err(|error| {
        Failure(format!(
            "cannot read {}: {}",
            gguf.display(),
            strata_helper::reason(&error)
        ))
    })?;
    write_parts(&file, &parts, &mut source, output).map_err(|error| {
        Failure(format!(
            "cannot write {}: {}",
            out.display(),
            strata_helper::reason(&error)
        ))
    })?;
    let suffix = if iq1s_as_iq1m {
        format!(", {transcoded} IQ1_S -> IQ1_M")
    } else {
        String::new()
    };
    println!(
        "wrote {}: {written} tensors, trunk {trunk} (+{mtp} MTP left out), {} splits{suffix}",
        out.display(),
        splits.len() * 2
    );
    if kept > 0 {
        println!(
            "note: {kept} routed-expert tensors are IQ1_S; an engine build without IQ1_S expert kernels refuses them at start. \
             --iq1s-as-iq1m writes them as IQ1_M with the same values."
        );
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_routed_experts() {
        assert!(routed_expert("blk.0.ffn_gate_exps.weight"));
        assert!(routed_expert("blk.39.ffn_down_exps.weight"));
        assert!(!routed_expert("blk.x.ffn_up_exps.weight"));
        assert!(!routed_expert("blk..ffn_up_exps.weight"));
        assert!(!routed_expert("blk.0.ffn_up_shexp.weight"));
        assert!(!routed_expert("blk.0.ffn_up_exps.weight.x"));
    }

    #[test]
    fn a_slice_counts_a_negative_stop_from_the_end() {
        let items: Vec<Meta> = (0..4).map(Meta::U32).collect();
        assert_eq!(first(&items, 2), items[..2]);
        assert_eq!(first(&items, 9), items);
        assert_eq!(first(&items, -1), items[..3]);
        assert_eq!(first(&items, -9), []);
    }

    #[test]
    fn an_iq1s_block_keeps_its_indices_scales_and_signs() {
        let mut block = [0u8; IQ1_S_BYTES];
        block[0..2].copy_from_slice(&0xABCDu16.to_le_bytes());
        for (i, byte) in block[2..34].iter_mut().enumerate() {
            *byte = i as u8;
        }
        let qh = 0b1_101_011_010_001_000u16;
        block[34..36].copy_from_slice(&qh.to_le_bytes());
        let out = iq1s_to_iq1m(&block);
        assert_eq!(&out[..32], &block[2..34]);
        assert_eq!(out[32], 1 << 3 | 1 << 4 | 1 << 7);
        assert_eq!(out[33], 2 | 1 << 3 | 3 << 4 | 1 << 7);
        assert_eq!(&out[34..48], &[0; 14]);
        let word = u16::from_le_bytes([out[48], out[49]]);
        assert_eq!(word & 0x0FFF, 5 | 5 << 3);
        let nibbles: Vec<u16> = (0..4)
            .map(|k| u16::from_le_bytes([out[48 + 2 * k], out[49 + 2 * k]]) >> 12)
            .collect();
        assert_eq!(nibbles, [0xD, 0xC, 0xB, 0xA]);
    }
}
