use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use half::f16;
use serde_json::Value;

use crate::Failure;
use crate::encode::rint;
use crate::files::{failed, read_range};
use strata_helper::python::{int, tuple};

const MAGIC: &[u8; 8] = b"STRATA\x00\x01";
const HEADER: u64 = 4096;
const WEIGHTS: usize = 256;

/// The sections of a .strata file, (file offset, byte length) by section id, from its header's table (at 0x20 in the 16 KiB
/// layout, at 0x10 in the first one).
pub fn sections(path: &Path) -> Result<Vec<(u64, u64)>, Failure> {
    let size = fs::metadata(path)
        .map_err(|error| failed(path, &error))?
        .len();
    let header = read_range(path, 0, size.min(HEADER))?;
    let word = |at: usize| -> Option<u64> {
        Some(u64::from_le_bytes(header.get(at..at + 8)?.try_into().ok()?))
    };
    let not_strata = || Failure(format!("not a valid .strata file: {}", path.display()));
    if !header.starts_with(MAGIC) || header.len() < 0x20 {
        return Err(not_strata());
    }
    let count = usize::from(u16::from_le_bytes([header[14], header[15]]));
    let table = if word(0x10).ok_or_else(not_strata)? < HEADER {
        0x20
    } else {
        0x10
    };
    (0..count)
        .map(|i| {
            let at = table + i * 64;
            let (Some(offset), Some(length), Some(id)) = (
                word(at),
                word(at + 8),
                header
                    .get(at + 48..at + 52)
                    .map(|id| u32::from_le_bytes([id[0], id[1], id[2], id[3]])),
            ) else {
                return Err(not_strata());
            };
            if id as usize != i {
                return Err(Failure(format!(
                    ".strata section table mismatch at index {i} (sid={id})"
                )));
            }
            Ok((offset, length))
        })
        .collect()
}

/// The manifest: `json` when given, else the zstd frame of section 0.
pub fn manifest(
    path: &Path,
    sections: &[(u64, u64)],
    json: Option<&Path>,
) -> Result<Value, Failure> {
    let text = match json {
        Some(json) => fs::read(json).map_err(|error| failed(json, &error))?,
        None => {
            let (offset, length) = sections
                .first()
                .copied()
                .ok_or_else(|| Failure(format!("{}: no manifest section", path.display())))?;
            let frame = read_range(path, offset, length)?;
            let mut text = Vec::new();
            ruzstd::decoding::StreamingDecoder::new(frame.as_slice())
                .map_err(|why| Failure(format!("{}: the manifest: {why}", path.display())))?
                .read_to_end(&mut text)
                .map_err(|why| Failure(format!("{}: the manifest: {why}", path.display())))?;
            text
        }
    };
    serde_json::from_slice(&text)
        .map_err(|why| Failure(format!("{}: the manifest: {why}", path.display())))
}

/// A trunk tensor as the manifest lists it.
pub struct Tensor {
    pub name: String,
    pub format: String,
    pub shape: Vec<u64>,
    offset: u64,
    bytes: u64,
}

/// A .strata file of trunk tensors (`trunk_tensors` of its manifest, their bytes in section 1).
pub struct Strata {
    path: PathBuf,
    trunk: u64,
    pub manifest: Value,
    tensors: Vec<Tensor>,
    index: HashMap<String, usize>,
    e8p: Option<Vec<u8>>,
}

impl Strata {
    /// Opens a .strata file; `json` is a manifest to read in place of section 0's.
    pub fn open(path: &Path, json: Option<&Path>) -> Result<Self, Failure> {
        let found = sections(path)?;
        let manifest = manifest(path, &found, json)?;
        let trunk = found
            .get(1)
            .map(|(offset, _)| *offset)
            .ok_or_else(|| Failure(format!("{}: no trunk section", path.display())))?;
        let listed = manifest["trunk_tensors"]
            .as_array()
            .ok_or_else(|| Failure(format!("{}: no trunk_tensors", path.display())))?;
        let mut tensors: Vec<Tensor> = Vec::new();
        let mut index = HashMap::new();
        for entry in listed {
            let name = entry["name"].as_str().unwrap_or_default().to_owned();
            let what = |key: &str| format!("{name}: {key}");
            let shape = entry["shape"]
                .as_array()
                .map(|dims| {
                    dims.iter()
                        .map(|dim| int(Some(dim), &what("shape")).map(|dim| dim as u64))
                        .collect::<Result<Vec<_>, _>>()
                })
                .transpose()?
                .unwrap_or_default();
            let tensor = Tensor {
                format: entry["format"].as_str().unwrap_or_default().to_owned(),
                shape,
                offset: int(entry.get("offset"), &what("offset"))? as u64,
                bytes: int(entry.get("bytes"), &what("bytes"))? as u64,
                name: name.clone(),
            };
            match index.get(&name) {
                Some(&at) => tensors[at] = tensor,
                None => {
                    index.insert(name, tensors.len());
                    tensors.push(tensor);
                }
            }
        }
        let mut strata = Self {
            path: path.to_owned(),
            trunk,
            manifest,
            tensors,
            index,
            e8p: None,
        };
        if let Some(table) = strata.tensor("sq.e8p_tables") {
            strata.e8p = Some(strata.raw(table)?);
        }
        Ok(strata)
    }

    /// The trunk tensors in the manifest's order.
    pub fn tensors(&self) -> &[Tensor] {
        &self.tensors
    }

    /// The trunk tensor named `name`.
    pub fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.index.get(name).map(|&at| &self.tensors[at])
    }

    /// The stored bytes of a trunk tensor.
    pub fn raw(&self, tensor: &Tensor) -> Result<Vec<u8>, Failure> {
        read_range(&self.path, self.trunk + tensor.offset, tensor.bytes)
    }

    /// A trunk tensor decoded to float32, as many values as its shape holds.
    pub fn get(&self, tensor: &Tensor) -> Result<Vec<f32>, Failure> {
        let raw = self.raw(tensor)?;
        let values: Vec<f32> = match tensor.format.as_str() {
            "F32" => raw
                .chunks_exact(4)
                .map(|four| f32::from_le_bytes([four[0], four[1], four[2], four[3]]))
                .collect(),
            "BF16" => raw
                .chunks_exact(2)
                .map(|two| f32::from_bits(u32::from(u16::from_le_bytes([two[0], two[1]])) << 16))
                .collect(),
            "F16" => raw
                .chunks_exact(2)
                .map(|two| f16::from_le_bytes([two[0], two[1]]).to_f32())
                .collect(),
            code => decode_sk(&raw, code, self.e8p.as_deref())?,
        };
        let count: u64 = tensor.shape.iter().product();
        if values.len() as u64 != count {
            return Err(Failure(format!(
                "{}: cannot reshape {} values into shape {}",
                tensor.name,
                values.len(),
                tuple(&tensor.shape)
            )));
        }
        Ok(values)
    }
}

/// The bytes of a superblock of 256 weights in an S_K code.
fn superblock(code: &str) -> Option<usize> {
    Some(match code {
        "S1.25" => 48,
        "S1.5" => 58,
        "S2_K" | "S2_E8P" => 70,
        "S3_K" => 102,
        "S4_K" => 134,
        "S5_K" => 166,
        "S6_K" => 198,
        "S8_K" => 262,
        _ => return None,
    })
}

/// Whether a format's weights are integer codes over group scales that `decode_sk_parts` gives exactly.
pub fn exact_codes(format: &str) -> bool {
    superblock(format).is_some() && format != "S2_E8P"
}

/// A superblock's payload and the scale of each of its four 64-weight groups.
type Block<'a> = (&'a [u8], [f32; 4]);

/// The superblocks of `raw`, each group scale fp16 D times u / 255.
fn blocks<'a>(raw: &'a [u8], code: &str) -> Result<Vec<Block<'a>>, Failure> {
    let size = superblock(code).ok_or_else(|| Failure(format!("unknown tensor format {code}")))?;
    if !raw.len().is_multiple_of(size) {
        return Err(Failure(format!(
            "{} bytes are not whole {code} superblocks",
            raw.len()
        )));
    }
    Ok(raw
        .chunks_exact(size)
        .map(|block| {
            let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
            (
                &block[6..],
                std::array::from_fn(|g| d * (f32::from(block[2 + g]) / 255.0)),
            )
        })
        .collect())
}

/// The value -1, 0 or 1 of trit `j` of a byte (five to a byte, base 3, lowest first; a byte past 242 holds zeros).
fn trit(byte: u8, j: u32) -> i8 {
    if byte < 243 {
        (byte / 3u8.pow(j) % 3) as i8 - 1
    } else {
        0
    }
}

/// The integer codes of the 256 weights of an S1.5 block's payload.
fn trits(payload: &[u8]) -> [i8; WEIGHTS] {
    std::array::from_fn(|i| trit(payload[i / 5], (i % 5) as u32))
}

/// The unsigned codes of the 256 weights of an S2_K..S6_K block's payload.
fn codes(payload: &[u8], bits: u32) -> [u8; WEIGHTS] {
    let crumb = |part: &[u8], i: usize| (part[i / 4] >> (2 * (i % 4))) & 3;
    let nibble = |part: &[u8], i: usize| (part[i / 2] >> (4 * (i % 2))) & 15;
    let bit = |part: &[u8], i: usize| (part[i / 8] >> (i % 8)) & 1;
    std::array::from_fn(|i| match bits {
        2 => crumb(payload, i),
        3 => crumb(&payload[..64], i) | (bit(&payload[64..96], i) << 2),
        4 => nibble(payload, i),
        5 => nibble(&payload[..128], i) | (bit(&payload[128..160], i) << 4),
        _ => nibble(&payload[..128], i) | (crumb(&payload[128..192], i) << 4),
    })
}

fn bits(code: &str) -> Result<u32, Failure> {
    match code {
        "S2_K" => Ok(2),
        "S3_K" => Ok(3),
        "S4_K" => Ok(4),
        "S5_K" => Ok(5),
        "S6_K" => Ok(6),
        _ => Err(Failure(format!("{code} cannot be decoded"))),
    }
}

/// The weights of S_K superblocks as float32; S2_E8P takes its magnitudes from `e8p` (256 rows of 8).
pub fn decode_sk(raw: &[u8], code: &str, e8p: Option<&[u8]>) -> Result<Vec<f32>, Failure> {
    let mut out = Vec::with_capacity(raw.len() / superblock(code).unwrap_or(1) * WEIGHTS);
    for (payload, eff) in blocks(raw, code)? {
        match code {
            "S2_E8P" => {
                let table = e8p.ok_or_else(|| Failure("no sq.e8p_tables for S2_E8P".to_owned()))?;
                for i in 0..WEIGHTS {
                    let pair = &payload[2 * (i / 8)..2 * (i / 8) + 2];
                    let magnitude = f32::from(table[usize::from(pair[0]) * 8 + i % 8]);
                    let negative = f32::from((pair[1] >> (i % 8)) & 1);
                    out.push(magnitude * (1.0 - 2.0 * negative) * eff[i / 64]);
                }
            }
            "S1.5" => {
                let codes = trits(payload);
                out.extend((0..WEIGHTS).map(|i| f32::from(codes[i]) * eff[i / 64]));
            }
            "S8_K" => out.extend(
                payload
                    .iter()
                    .enumerate()
                    .map(|(i, q)| f32::from(*q as i8) * eff[i / 64]),
            ),
            _ => {
                let bits = bits(code)?;
                let half = ((1u32 << bits) - 1) as f32 / 2.0;
                let codes = codes(payload, bits);
                out.extend((0..WEIGHTS).map(|i| (f32::from(codes[i]) - half) * eff[i / 64]));
            }
        }
    }
    Ok(out)
}

/// The same weights as `decode_sk` as integer codes and the scale of each 64-group, weight = code x scale exactly: S2_K..S6_K
/// codes doubled (2 (q - half), the scale halved), S1.5 the trits, S8_K the bytes. Not for S2_E8P.
pub fn decode_sk_parts(raw: &[u8], code: &str) -> Result<(Vec<i8>, Vec<f32>), Failure> {
    let mut ints = Vec::with_capacity(raw.len());
    let mut scales = Vec::new();
    match code {
        "S1.5" | "S8_K" => {
            for (payload, eff) in blocks(raw, code)? {
                if code == "S1.5" {
                    ints.extend(trits(payload));
                } else {
                    ints.extend(payload.iter().map(|q| *q as i8));
                }
                scales.extend(eff);
            }
        }
        _ => {
            bits(code)?;
            let full = decode_sk(raw, code, None)?;
            for ((_, eff), weights) in blocks(raw, code)?.iter().zip(full.chunks_exact(WEIGHTS)) {
                for (i, weight) in weights.iter().enumerate() {
                    let scale = eff[i / 64];
                    let doubled = if scale > 0.0 {
                        rint(2.0 * weight / scale)
                    } else {
                        0.0
                    };
                    if doubled.abs() > 127.0 {
                        return Err(Failure(format!("{code}: code out of the int8 range")));
                    }
                    ints.push(doubled as i8);
                }
                scales.extend(eff.map(|scale| scale / 2.0));
            }
        }
    }
    Ok((ints, scales))
}

/// The normalised Walsh-Hadamard transform (Sylvester order) of every run of 128 values, in place.
pub fn fwht128(values: &mut [f32]) {
    let norm = (1.0 / 128f64.sqrt()) as f32;
    for block in values.chunks_exact_mut(128) {
        let mut h = 1;
        while h < 128 {
            for start in (0..128).step_by(2 * h) {
                for k in start..start + h {
                    let (u, v) = (block[k], block[k + h]);
                    block[k] = u + v;
                    block[k + h] = u - v;
                }
            }
            h *= 2;
        }
        for value in block.iter_mut() {
            *value *= norm;
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use serde_json::json;

    const PAGE: usize = 16384;

    /// Writes a .strata file in the 16 KiB layout: the trunk in section 1, the expert directory in section 3, the zstd manifest
    /// last.
    pub fn write(path: &Path, manifest: &Value, trunk: &[u8], directory: &[u8]) {
        let frame = ruzstd::encoding::compress_to_vec(
            manifest.to_string().as_bytes(),
            ruzstd::encoding::CompressionLevel::Fastest,
        );
        let mut file = vec![0u8; PAGE];
        let mut table = [(0, 0); 6];
        for (id, body) in [(1, trunk), (3, directory), (0, frame.as_slice())] {
            table[id] = (file.len() as u64, body.len() as u64);
            file.extend_from_slice(body);
            file.resize(file.len().next_multiple_of(PAGE), 0);
        }
        file[..8].copy_from_slice(MAGIC);
        file[14..16].copy_from_slice(&6u16.to_le_bytes());
        for (id, (offset, length)) in table.iter().enumerate() {
            let at = 0x20 + id * 64;
            file[at..at + 8].copy_from_slice(&offset.to_le_bytes());
            file[at + 8..at + 16].copy_from_slice(&length.to_le_bytes());
            file[at + 48..at + 52].copy_from_slice(&(id as u32).to_le_bytes());
        }
        fs::write(path, file).unwrap();
    }

    fn block(code: &str, d: f32, u: [u8; 4], payload: impl Fn(usize) -> u8) -> Vec<u8> {
        let mut block = f16::from_f32(d).to_le_bytes().to_vec();
        block.extend(u);
        block.extend((0..superblock(code).unwrap() - 6).map(payload));
        block
    }

    #[test]
    fn reads_the_table_the_manifest_and_the_last_entry_of_a_name() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("m.strata");
        let trunk: Vec<u8> = [1.5f32, -2.0]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let listed = json!({"trunk_tensors": [
            {"name": "a", "format": "F32", "shape": [2], "offset": 0, "bytes": 8},
            {"name": "a", "format": "F32", "shape": [1], "offset": 4, "bytes": 4},
        ]});
        write(&path, &listed, &trunk, &[]);
        let strata = Strata::open(&path, None).ok().unwrap();
        assert_eq!(strata.tensors().len(), 1);
        assert_eq!(
            strata.get(strata.tensor("a").unwrap()).ok().unwrap(),
            [-2.0]
        );
        let mut bytes = fs::read(&path).unwrap();
        bytes[0x20 + 64 + 48] = 5;
        fs::write(&path, &bytes).unwrap();
        assert_eq!(
            sections(&path).err().map(|failure| failure.0).as_deref(),
            Some(".strata section table mismatch at index 1 (sid=5)")
        );
        bytes[7] = 2;
        fs::write(&path, &bytes).unwrap();
        assert!(sections(&path).is_err());
    }

    #[test]
    fn integer_codes_times_scales_give_the_weights() {
        for code in ["S1.5", "S2_K", "S3_K", "S4_K", "S5_K", "S6_K", "S8_K"] {
            let raw: Vec<u8> = [0.5, 0.031_25]
                .iter()
                .flat_map(|d| block(code, *d, [255, 128, 7, 0], |i| (i * 37 % 251) as u8))
                .collect();
            let weights = decode_sk(&raw, code, None).ok().unwrap();
            let (ints, scales) = decode_sk_parts(&raw, code).ok().unwrap();
            assert_eq!(weights.len(), 2 * WEIGHTS);
            for (i, weight) in weights.iter().enumerate() {
                assert_eq!(f32::from(ints[i]) * scales[i / 64], *weight, "{code} {i}");
            }
        }
        assert!(decode_sk(&[0; 69], "S2_K", None).is_err());
    }

    #[test]
    fn trits_past_242_and_e8p_signs() {
        let trits = decode_sk(
            &block("S1.5", 1.0, [255; 4], |i| if i == 0 { 250 } else { 0 }),
            "S1.5",
            None,
        )
        .ok()
        .unwrap();
        assert_eq!(
            trits[..10],
            [0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0, -1.0, -1.0, -1.0]
        );
        let table: Vec<u8> = (0..256 * 8).map(|i| (i % 8 + 1) as u8).collect();
        let e8p = block("S2_E8P", 1.0, [255; 4], |i| {
            if i % 2 == 1 { 0b1010_1010 } else { 3 }
        });
        let weights = decode_sk(&e8p, "S2_E8P", Some(&table)).ok().unwrap();
        assert_eq!(weights[..8], [1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0]);
        assert!(decode_sk(&e8p, "S2_E8P", None).is_err());
        assert!(decode_sk_parts(&e8p, "S2_E8P").is_err());
    }

    #[test]
    fn the_hadamard_transform_is_its_own_inverse() {
        let original: Vec<f32> = (0..256)
            .map(|i| ((i * 7 % 19) as f32 - 9.0) / 4.0)
            .collect();
        let mut values = original.clone();
        fwht128(&mut values);
        let sum: f32 = original[..128].iter().sum();
        assert!((values[0] - sum / 128f32.sqrt()).abs() < 1e-4);
        fwht128(&mut values);
        for (value, start) in values.iter().zip(&original) {
            assert!((value - start).abs() < 1e-5);
        }
    }
}
