use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use serde_json::Value;
use strata_helper::reason;

use crate::Failure;

const CSF_FIXED: &str = ".nvfp4_csf_fixed";
const CSF_EXCEPTIONS: &str = ".nvfp4_csf_exceptions";
const ROLES: [&str; 3] = ["gate", "up", "down"];

/// The last role decoded: its layer and role, and its bytes.
type Decoded = Option<((usize, usize), Rc<Vec<u8>>)>;

struct Stored {
    file: String,
    shape: Vec<u64>,
    start: u64,
    end: u64,
}

/// NVIDIA's ModelOpt NVFP4 checkpoint, read from its safetensors shards: the routed experts as ggml's NVFP4 blocks.
pub struct Checkpoint {
    folder: PathBuf,
    tensors: HashMap<String, Stored>,
    layers: usize,
    experts: usize,
    /// Each role's K and rows (gate, up, down), from the first expert's weight.
    geometry: [(u64, u64); 3],
    decoded: RefCell<Decoded>,
}

fn failed(path: &Path, why: impl std::fmt::Display) -> Failure {
    Failure(format!("{}: {why}", path.display()))
}

fn shape_of(shape: &[u64]) -> String {
    let parts: Vec<String> = shape.iter().map(u64::to_string).collect();
    if parts.len() == 1 {
        format!("({},)", parts[0])
    } else {
        format!("({})", parts.join(", "))
    }
}

/// The CSF stream pair as the plain E4M3 block-scale matrix `[rows, cols]` (cols = K / 16). `fixed` is `[rows / 16,
/// 16 * (1 + cols / 2)]`: per slab of 16 rows, their base bytes, then each row's 4-bit codes (low nibble first), a scale being base
/// + code; each exception word is a flat position (low 24 bits) and the scale byte there (high 8).
fn csf_decode(
    fixed: &[u8],
    shape: &[u64],
    exceptions: &[u32],
) -> Result<(usize, usize, Vec<u8>), String> {
    let [slabs, width] = shape[..] else {
        return Err(format!(
            "invalid CSF fixed stream uint8 {}",
            shape_of(shape)
        ));
    };
    if width % 16 != 0 || width < 32 {
        return Err(format!(
            "invalid CSF fixed stream uint8 {}",
            shape_of(shape)
        ));
    }
    let (slabs, width) = (slabs as usize, width as usize);
    let rows = slabs * 16;
    let cols = (width / 16 - 1) * 2;
    let mut out = vec![0u8; rows * cols];
    for slab in 0..slabs {
        let line = &fixed[slab * width..(slab + 1) * width];
        for row in 0..16 {
            let base = line[row];
            if base > 240 {
                return Err("CSF row bases must be in 0..240".to_owned());
            }
            let codes = &line[16 + row * cols / 2..16 + (row + 1) * cols / 2];
            let target = &mut out[(slab * 16 + row) * cols..(slab * 16 + row + 1) * cols];
            for (col, value) in target.iter_mut().enumerate() {
                let byte = codes[col / 2];
                *value = base
                    + if col.is_multiple_of(2) {
                        byte & 0x0F
                    } else {
                        byte >> 4
                    };
            }
        }
    }
    for word in exceptions {
        let position = (word & 0x00FF_FFFF) as usize;
        if position >= rows * cols {
            return Err("CSF exception position out of range".to_owned());
        }
        out[position] = (word >> 24) as u8;
    }
    Ok((rows, cols, out))
}

/// ModelOpt NVFP4 rows (two E2M1 codes a byte, element 2i low) and their E4M3 scales as ggml's block_nvfp4 rows: super-blocks of
/// `[4 scales | 32 code bytes]` (the scale's sign bit dropped).
fn nvfp4_blocks(weight: &[u8], rows: usize, blocks: usize, scales: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * blocks / 4 * 36);
    for row in 0..rows {
        for group in 0..blocks / 4 {
            for block in 0..4 {
                out.push(scales[row * blocks + group * 4 + block] & 0x7F);
            }
            for block in 0..4 {
                let codes = &weight[(row * blocks + group * 4 + block) * 8..][..8];
                let value = |at: usize| {
                    let byte = codes[at / 2];
                    if at.is_multiple_of(2) {
                        byte & 0x0F
                    } else {
                        byte >> 4
                    }
                };
                out.extend((0..8).map(|at| value(at) | (value(8 + at) << 4)));
            }
        }
    }
    out
}

impl Checkpoint {
    /// The tensors of the checkpoint in `folder` (model.safetensors.index.json, or every .safetensors file).
    pub fn open(folder: &Path) -> Result<Self, Failure> {
        let index = folder.join("model.safetensors.index.json");
        let mut files: Vec<String> = if index.exists() {
            let text = fs::read(&index).map_err(|error| failed(&index, reason(&error)))?;
            let value: Value =
                serde_json::from_slice(&text).map_err(|error| failed(&index, error))?;
            value["weight_map"]
                .as_object()
                .ok_or_else(|| failed(&index, "no weight_map"))?
                .values()
                .filter_map(|file| file.as_str().map(str::to_owned))
                .collect()
        } else {
            fs::read_dir(folder)
                .map_err(|error| failed(folder, reason(&error)))?
                .filter_map(|item| item.ok())
                .map(|item| item.file_name().to_string_lossy().into_owned())
                .filter(|name| name.ends_with(".safetensors"))
                .collect()
        };
        files.sort();
        files.dedup();
        if files.is_empty() {
            return Err(Failure(format!(
                "no .safetensors files in {}",
                folder.display()
            )));
        }
        let mut tensors = HashMap::new();
        for name in files {
            let path = folder.join(&name);
            let mut file = File::open(&path).map_err(|error| failed(&path, reason(&error)))?;
            let mut length = [0u8; 8];
            file.read_exact(&mut length)
                .map_err(|error| failed(&path, reason(&error)))?;
            let length = u64::from_le_bytes(length);
            let mut header = vec![0u8; length as usize];
            file.read_exact(&mut header)
                .map_err(|error| failed(&path, reason(&error)))?;
            let header: Value =
                serde_json::from_slice(&header).map_err(|error| failed(&path, error))?;
            for (key, value) in header.as_object().into_iter().flatten() {
                if key == "__metadata__" {
                    continue;
                }
                let numbers = |field: &str| -> Option<Vec<u64>> {
                    value[field].as_array()?.iter().map(Value::as_u64).collect()
                };
                let (Some(shape), Some(offsets)) = (numbers("shape"), numbers("data_offsets"))
                else {
                    return Err(failed(&path, format!("{key} has no shape or data offsets")));
                };
                let [start, end] = offsets[..] else {
                    return Err(failed(&path, format!("{key} has no data offsets")));
                };
                tensors.insert(
                    key.clone(),
                    Stored {
                        file: name.clone(),
                        shape,
                        start: 8 + length + start,
                        end: 8 + length + end,
                    },
                );
            }
        }
        let weight = |layer: usize, expert: usize, role: usize| {
            format!("{}weight", Self::prefix(layer, expert, role))
        };
        let layers = (0..)
            .take_while(|layer| tensors.contains_key(&weight(*layer, 0, 0)))
            .count();
        let experts = (0..)
            .take_while(|expert| tensors.contains_key(&weight(0, *expert, 0)))
            .count();
        if layers == 0 || experts == 0 {
            return Err(Failure(format!(
                "{}: no routed experts in the checkpoint",
                folder.display()
            )));
        }
        let mut geometry = [(0, 0); 3];
        for (role, slot) in geometry.iter_mut().enumerate() {
            let name = weight(0, 0, role);
            match tensors.get(&name).map(|stored| &stored.shape[..]) {
                Some([rows, half]) if (half * 2) % 64 == 0 => *slot = (half * 2, *rows),
                _ => {
                    return Err(Failure(format!(
                        "{name} is not NVFP4 rows of whole 64-value blocks"
                    )));
                }
            }
        }
        Ok(Self {
            folder: folder.to_path_buf(),
            tensors,
            layers,
            experts,
            geometry,
            decoded: RefCell::new(None),
        })
    }

    fn stored(&self, name: &str) -> Result<&Stored, Failure> {
        self.tensors
            .get(name)
            .ok_or_else(|| Failure(format!("the checkpoint has no tensor {name}")))
    }

    fn raw(&self, name: &str) -> Result<Vec<u8>, Failure> {
        let stored = self.stored(name)?;
        let path = self.folder.join(&stored.file);
        let mut file = File::open(&path).map_err(|error| failed(&path, reason(&error)))?;
        file.seek(SeekFrom::Start(stored.start))
            .map_err(|error| failed(&path, reason(&error)))?;
        let mut bytes = vec![0u8; (stored.end - stored.start) as usize];
        file.read_exact(&mut bytes).map_err(|_| {
            Failure(format!(
                "{name}: shard {} ended early at {}",
                stored.file, stored.start
            ))
        })?;
        Ok(bytes)
    }

    fn prefix(layer: usize, expert: usize, role: usize) -> String {
        format!(
            "model.language_model.layers.{layer}.mlp.experts.{expert}.{}_proj.",
            ROLES[role]
        )
    }

    /// The routing layers the experts come in.
    pub fn layers(&self) -> usize {
        self.layers
    }

    /// The ggml dimensions (K, rows, experts) of a role's expert tensor and its NVFP4 bytes.
    pub fn geometry(&self, role: usize) -> (Vec<u64>, u64) {
        let (k, rows) = self.geometry[role];
        let experts = self.experts as u64;
        (vec![k, rows, experts], experts * rows * (k / 64) * 36)
    }

    /// The per-expert F32 scale `key` (weight_scale_2 or input_scale) of a layer's role, as the bytes of a tensor of one value an expert.
    pub fn scales(&self, layer: usize, role: usize, key: &str) -> Result<Vec<u8>, Failure> {
        let mut values = Vec::with_capacity(self.experts * 4);
        for expert in 0..self.experts {
            let name = Self::prefix(layer, expert, role) + key;
            let raw = self.raw(&name)?;
            if raw.len() < 4 || raw.len() % 4 != 0 {
                return Err(Failure(format!("{name} is not a float32 value")));
            }
            values.extend_from_slice(&raw[..4]);
        }
        Ok(values)
    }

    /// Every expert of a layer's role as ggml NVFP4 rows, expert after expert (the last one asked for is kept).
    pub fn experts(&self, layer: usize, role: usize) -> Result<Rc<Vec<u8>>, Failure> {
        if let Some((key, bytes)) = &*self.decoded.borrow()
            && *key == (layer, role)
        {
            return Ok(Rc::clone(bytes));
        }
        let (_, size) = self.geometry(role);
        let mut out = Vec::with_capacity(size as usize);
        for expert in 0..self.experts {
            let prefix = Self::prefix(layer, expert, role);
            let fixed_name = format!("{prefix}weight_scale{CSF_FIXED}");
            let fixed = self.raw(&fixed_name)?;
            let words: Vec<u32> = self
                .raw(&format!("{prefix}weight_scale{CSF_EXCEPTIONS}"))?
                .chunks_exact(4)
                .map(|bytes| u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
                .collect();
            let (rows, blocks, scales) =
                csf_decode(&fixed, &self.stored(&fixed_name)?.shape, &words).map_err(Failure)?;
            let weight = self.raw(&format!("{prefix}weight"))?;
            if weight.len() != rows * blocks * 8 || blocks % 4 != 0 {
                return Err(Failure(format!(
                    "{prefix}weight does not hold {rows} rows of {blocks} blocks"
                )));
            }
            out.extend(nvfp4_blocks(&weight, rows, blocks, &scales));
        }
        if out.len() as u64 != size {
            return Err(Failure(format!(
                "layer {layer} {}: the checkpoint's experts are {} bytes, not {size}",
                ROLES[role],
                out.len()
            )));
        }
        let out = Rc::new(out);
        *self.decoded.borrow_mut() = Some(((layer, role), Rc::clone(&out)));
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csf_scales_are_bases_plus_codes_unless_an_exception_says_otherwise() {
        let mut fixed = vec![0u8; 32];
        fixed[..16].copy_from_slice(&[10; 16]);
        fixed[16] = 0x21;
        let (rows, cols, scales) =
            csf_decode(&fixed, &[1, 32], &[(200 << 24) | 2]).unwrap_or_default();
        assert_eq!((rows, cols), (16, 2));
        assert_eq!(&scales[..4], &[11, 12, 200, 10]);
        assert!(csf_decode(&fixed, &[1, 16], &[]).is_err());
        assert!(csf_decode(&fixed, &[1, 32], &[32]).is_err());
    }

    #[test]
    fn nvfp4_rows_become_super_blocks_of_four_scales_and_their_codes() {
        let codes: Vec<u8> = (0..64).map(|at| at % 16).collect();
        let weight: Vec<u8> = codes
            .chunks(2)
            .map(|pair| pair[0] | (pair[1] << 4))
            .collect();
        let blocks = nvfp4_blocks(&weight, 1, 4, &[0xB8, 0x39, 0x3A, 0x3B]);
        assert_eq!(blocks.len(), 36);
        assert_eq!(&blocks[..4], &[0x38, 0x39, 0x3A, 0x3B]);
        let first: Vec<(u8, u8)> = blocks[4..12]
            .iter()
            .map(|byte| (byte & 15, byte >> 4))
            .collect();
        assert_eq!(first, (0..8).map(|at| (at, at + 8)).collect::<Vec<_>>());
    }
}
