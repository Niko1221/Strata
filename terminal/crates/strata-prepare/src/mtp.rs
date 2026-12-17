use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use half::f16;
use strata_gguf::model::{Gguf, Tensor, block, type_name};

use crate::Failure;
use crate::files::{failed, read_range, remove, tidy, write_file};

const F32: u32 = 0;
const BF16: u32 = 30;
const Q2_0: u32 = 42;
const GATE_UP: &str = "mtp.layers.0.mlp.experts.gate_up_proj";
const DOWN: &str = "mtp.layers.0.mlp.experts.down_proj";
/// The large projections the engine runs as Q8_0 (its multi-column MMVQ); the other matrices stay BF16.
const Q8: [&str; 10] = [
    "fc_embedding.weight",
    "fc_hidden.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.indexer.index_qk_proj.weight",
    "mlp.shared_expert.gate_proj.weight",
    "mlp.shared_expert.up_proj.weight",
    "mlp.shared_expert.down_proj.weight",
];
const DENSE_ALIGN: u64 = 256;

/// ggml's reference Q8_0 over rows of float32 values: 32-value blocks, an fp16 scale amax / 127, codes rounded half away from zero.
fn q8_0(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 32 * 34);
    for block in values.chunks_exact(32) {
        let amax = block.iter().fold(0f32, |most, value| most.max(value.abs()));
        let d = amax / 127.0;
        let inverse = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
        out.extend(block.iter().map(|value| {
            let v = value * inverse;
            (v.signum() * (v.abs() + 0.5).floor()) as i8 as u8
        }));
    }
    out
}

fn tensor<'a>(file: &'a Gguf, name: &str) -> Result<&'a Tensor, Failure> {
    file.tensors
        .iter()
        .find(|tensor| tensor.name == name)
        .ok_or_else(|| Failure(format!("the draft layer's file has no tensor {name}")))
}

/// The bytes of expert `expert` of a tensor whose experts are its last dimension.
fn expert(gguf: &Path, tensor: &Tensor, expert: u64, count: u64) -> Result<Vec<u8>, Failure> {
    let per = tensor.bytes / count;
    read_range(gguf, tensor.start + expert * per, per)
}

/// One expert in the engine's S2 layout (include/strata/kernels/cpu/expert.hpp): gate and up rows interleaved (2r = gate r,
/// 2r+1 = up r), then the down rows; every row's codes first, then every row's fp16 scales.
fn s2_blob(gate_up: &[u8], down: &[u8], hidden: usize, width: usize) -> Vec<u8> {
    const BLOCK: usize = 18;
    let gu_row = hidden / 64 * BLOCK;
    let rows: Vec<&[u8]> = (0..width)
        .flat_map(|row| {
            [
                &gate_up[row * gu_row..(row + 1) * gu_row],
                &gate_up[(width + row) * gu_row..(width + row + 1) * gu_row],
            ]
        })
        .chain(down.chunks_exact(width / 64 * BLOCK))
        .collect();
    let mut out = Vec::with_capacity(gate_up.len() + down.len());
    for range in [2..BLOCK, 0..2] {
        for row in &rows {
            for block in row.chunks_exact(BLOCK) {
                out.extend_from_slice(&block[range.clone()]);
            }
        }
    }
    out
}

/// The draft layer's runtime folder from the packed MTP GGUF: experts.bin (the S2 layout for Q2_0 experts, or the GGUF's own blocks
/// per expert with experts.txt), dense.bin and dense.txt (Q8_0 for the large projections, BF16 for the others, F32 RMSNorm weights
/// with Gemma's +1 applied).
pub fn runtime(gguf: &Path, out: &Path) -> Result<u8, Failure> {
    let out = tidy(out);
    fs::create_dir_all(&out).map_err(|error| failed(&out, &error))?;
    let file = Gguf::read(gguf).map_err(|why| Failure(format!("{}: {why}", gguf.display())))?;
    let (gate_up, down) = (tensor(&file, GATE_UP)?, tensor(&file, DOWN)?);
    if gate_up.dims.len() != 3 || down.dims.len() != 3 {
        return Err(Failure(
            "the draft layer's experts are not 3-D tensors".to_owned(),
        ));
    }
    let (experts, width, hidden) = (gate_up.dims[2], gate_up.dims[1] / 2, down.dims[1]);
    let shapes_hold =
        gate_up.dims == [hidden, 2 * width, experts] && down.dims == [width, hidden, experts];
    let shapes = format!("{:?}, {:?}", gate_up.dims, down.dims);
    let manifest = out.join("experts.txt");
    let mut writer = BufWriter::with_capacity(
        8 << 20,
        File::create(out.join("experts.bin")).map_err(|error| failed(&out, &error))?,
    );
    let (written, described) = if gate_up.kind == Q2_0 && down.kind == Q2_0 {
        if !shapes_hold || !hidden.is_multiple_of(64) || !width.is_multiple_of(64) {
            return Err(Failure(format!("unexpected Q2_0 expert shapes {shapes}")));
        }
        for at in 0..experts {
            let blob = s2_blob(
                &expert(gguf, gate_up, at, experts)?,
                &expert(gguf, down, at, experts)?,
                hidden as usize,
                width as usize,
            );
            writer
                .write_all(&blob)
                .map_err(|error| failed(&out, &error))?;
        }
        remove(&manifest)?;
        (
            experts * 3 * (hidden * width * 18 / 64),
            "q2_0 (s2)".to_owned(),
        )
    } else {
        let names = (type_name(gate_up.kind), type_name(down.kind));
        let elements = |kind: u32| matches!(kind, 0 | 1 | 25..=28);
        let (Ok([gu_block, gu_bytes]), Ok([d_block, d_bytes])) =
            (block(gate_up.kind), block(down.kind))
        else {
            return Err(Failure(format!(
                "the draft layer's experts are {}/{}",
                names.0, names.1
            )));
        };
        if !hidden.is_multiple_of(gu_block) || !width.is_multiple_of(d_block) {
            return Err(Failure(format!(
                "expert dims ({hidden}, {width}) incompatible with {}/{} blocks ({gu_block}, {d_block})",
                names.0, names.1
            )));
        }
        if !shapes_hold || elements(gate_up.kind) || elements(down.kind) {
            return Err(Failure(format!(
                "unexpected expert shapes {shapes} for {}/{}",
                names.0, names.1
            )));
        }
        let blob =
            2 * width * (hidden / gu_block * gu_bytes) + hidden * (width / d_block * d_bytes);
        for at in 0..experts {
            let blob = [
                expert(gguf, gate_up, at, experts)?,
                expert(gguf, down, at, experts)?,
            ]
            .concat();
            writer
                .write_all(&blob)
                .map_err(|error| failed(&out, &error))?;
        }
        write_file(
            &manifest,
            format!(
                "format native\ngu_type {}\nd_type {}\nn_expert {experts}\nn_embd {hidden}\nn_ff {width}\nblob_bytes {blob}\n",
                gate_up.kind, down.kind
            )
            .as_bytes(),
        )?;
        (experts * blob, format!("native {}/{}", names.0, names.1))
    };
    writer
        .into_inner()
        .map_err(|error| failed(&out, error.error()))?;
    let dense = out.join("dense.bin");
    let mut writer = BufWriter::with_capacity(
        8 << 20,
        File::create(&dense).map_err(|error| failed(&dense, &error))?,
    );
    let mut lines = Vec::new();
    let mut at = 0u64;
    for tensor in file
        .tensors
        .iter()
        .filter(|tensor| !tensor.name.contains("experts."))
    {
        let short: String = tensor.name.chars().skip(4).collect();
        let short = short.strip_prefix("layers.0.").unwrap_or(&short).to_owned();
        let raw = read_range(gguf, tensor.start, tensor.bytes)?;
        let count: u64 = tensor.dims.iter().product();
        let (bytes, kind, rows, cols) = match tensor.kind {
            F32 => {
                let values: Vec<u8> = raw
                    .chunks_exact(4)
                    .flat_map(|four| {
                        (f32::from_le_bytes([four[0], four[1], four[2], four[3]]) + 1.0)
                            .to_le_bytes()
                    })
                    .collect();
                (values, "f32", 1, count)
            }
            BF16 if tensor.dims.len() >= 2 => {
                let rows = tensor.dims[tensor.dims.len() - 1];
                if Q8.contains(&short.as_str()) {
                    if !count.is_multiple_of(32) {
                        return Err(Failure(format!(
                            "{}: {count} values are not whole Q8_0 blocks",
                            tensor.name
                        )));
                    }
                    let values: Vec<f32> = raw
                        .chunks_exact(2)
                        .map(|two| {
                            f32::from_bits(u32::from(u16::from_le_bytes([two[0], two[1]])) << 16)
                        })
                        .collect();
                    (q8_0(&values), "q8_0", rows, count / rows)
                } else {
                    (raw, "bf16", rows, count / rows)
                }
            }
            other => {
                return Err(Failure(format!(
                    "{}: a {} tensor of {} dimension(s); the draft layer's dense tensors are F32 norms and BF16 matrices",
                    tensor.name,
                    type_name(other),
                    tensor.dims.len()
                )));
            }
        };
        let pad = at.next_multiple_of(DENSE_ALIGN) - at;
        writer
            .write_all(&vec![0; pad as usize])
            .and_then(|()| writer.write_all(&bytes))
            .map_err(|error| failed(&dense, &error))?;
        at += pad;
        lines.push(format!("{short} {kind} {rows} {cols} {at} {}", bytes.len()));
        at += bytes.len() as u64;
    }
    writer
        .into_inner()
        .map_err(|error| failed(&dense, error.error()))?;
    write_file(&out.join("dense.txt"), (lines.join("\n") + "\n").as_bytes())?;
    println!(
        "experts.bin {written} B [{described}], dense.bin {at} B, {} tensors -> {}",
        lines.len(),
        out.display()
    );
    for line in &lines {
        println!("  {line}");
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_0_rounds_half_away_from_zero() {
        let mut values = vec![0f32; 32];
        values[0] = 127.0;
        values[1] = -0.5;
        values[2] = 0.5;
        values[3] = 1.5;
        let block = q8_0(&values);
        assert_eq!(&block[..2], &f16::from_f32(1.0).to_bits().to_le_bytes());
        assert_eq!(&block[2..6], &[127, 0xFF, 1, 2]);
        assert_eq!(q8_0(&[0.0; 32])[2..], [0; 32]);
    }

    #[test]
    fn s2_interleaves_gate_and_up_and_puts_the_codes_first() {
        let block = |tag: u8| [vec![tag, tag], vec![tag.wrapping_add(100); 16]].concat();
        let gate_up: Vec<u8> = (0..128).flat_map(block).collect();
        let down: Vec<u8> = (0..64).flat_map(|row| block(200 + row % 50)).collect();
        let blob = s2_blob(&gate_up, &down, 64, 64);
        assert_eq!(blob.len(), 192 * 18);
        let codes: Vec<u8> = blob.chunks_exact(16).take(4).map(|row| row[0]).collect();
        assert_eq!(codes, vec![100, 164, 101, 165]);
        assert_eq!(blob[128 * 16], 200u8.wrapping_add(100));
        let scales = 192 * 16;
        assert_eq!(&blob[scales..scales + 6], &[0, 0, 64, 64, 1, 1]);
    }
}
