use crate::quants::{
    BF16, F16, F32, IQ4_NL, IQ4_XS, Q2_0, Q3_K, Q4_0, Q4_K, Q5_0, Q5_K, Q6_K, Q8_0, half,
    iq4nl_levels, to_f16,
};

/// How a ggml type is stored in a canonical pack (docs/pack-format.md): its form, the elements sharing a scale, and how a code
/// becomes a number before `* scale + offset` (a table lookup in `codebook`, else the code plus `code_bias`).
pub struct Mapping {
    pub kind: u32,
    pub name: &'static str,
    pub form: &'static str,
    pub block_bytes: usize,
    pub block_elems: usize,
    pub group_elems: usize,
    pub codebook: Option<&'static str>,
    pub code_bias: i32,
    pub has_offset: bool,
}

const fn mapping(
    kind: u32,
    name: &'static str,
    form: &'static str,
    [block_bytes, block_elems, group_elems]: [usize; 3],
    codebook: Option<&'static str>,
    code_bias: i32,
    has_offset: bool,
) -> Mapping {
    Mapping {
        kind,
        name,
        form,
        block_bytes,
        block_elems,
        group_elems,
        codebook,
        code_bias,
        has_offset,
    }
}

const IQ4NL: Option<&str> = Some("IQ4NL");

/// Every type a canonical pack holds.
pub const MAPPINGS: [Mapping; 13] = [
    mapping(Q2_0, "Q2_0", "S2", [18, 64, 64], None, -1, false),
    mapping(Q3_K, "Q3_K", "S4", [110, 256, 16], None, -4, false),
    mapping(Q4_0, "Q4_0", "S4", [18, 32, 32], None, -8, false),
    mapping(Q4_K, "Q4_K", "S4", [144, 256, 32], None, 0, true),
    mapping(Q5_0, "Q5_0", "S8", [22, 32, 32], None, -16, false),
    mapping(Q5_K, "Q5_K", "S8", [176, 256, 32], None, 0, true),
    mapping(Q6_K, "Q6_K", "S8", [210, 256, 16], None, -32, false),
    mapping(Q8_0, "Q8_0", "S8", [34, 32, 32], None, -128, false),
    mapping(IQ4_NL, "IQ4_NL", "S4", [18, 32, 32], IQ4NL, 0, false),
    mapping(IQ4_XS, "IQ4_XS", "S4", [136, 256, 32], IQ4NL, 0, false),
    mapping(F32, "F32", "P32", [4, 1, 1], None, 0, false),
    mapping(BF16, "BF16", "P32", [2, 1, 1], None, 0, false),
    mapping(F16, "F16", "P16", [2, 1, 1], None, 0, false),
];

/// The mapping of ggml type `kind`.
pub fn mapping_of(kind: u32) -> Option<&'static Mapping> {
    MAPPINGS.iter().find(|mapping| mapping.kind == kind)
}

/// A tensor in canonical form: one code per element, a scale per group, and an offset per group for the forms that add one.
pub struct Planes {
    pub codes: Vec<u8>,
    pub scales: Vec<f32>,
    pub offsets: Option<Vec<f32>>,
}

/// `get_scale_min_k4` of ggml: the 6-bit scale and min of group `j` from a K-quant block's 12 packed bytes.
fn scale_min_k4(packed: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (packed[j] & 63, packed[j + 4] & 63)
    } else {
        (
            (packed[j + 4] & 0xF) | ((packed[j - 4] >> 6) << 4),
            (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4),
        )
    }
}

/// The scales `d * sc` and offsets `-(dmin * m)` of a Q4_K or Q5_K block's eight groups.
fn k_groups(block: &[u8], scales: &mut Vec<f32>, offsets: &mut Vec<f32>) {
    let (d, dmin) = (half(block, 0), half(block, 2));
    for g in 0..8 {
        let (sc, m) = scale_min_k4(&block[4..16], g);
        scales.push(d * f32::from(sc));
        offsets.push(-(dmin * f32::from(m)));
    }
}

/// Low nibbles then high nibbles of `bytes`.
fn nibbles(bytes: &[u8], codes: &mut Vec<u8>) {
    codes.extend(bytes.iter().map(|byte| byte & 0x0F));
    codes.extend(bytes.iter().map(|byte| byte >> 4));
}

fn encode_block(kind: u32, block: &[u8], planes: &mut Planes) {
    let (codes, scales) = (&mut planes.codes, &mut planes.scales);
    match kind {
        Q2_0 => {
            scales.push(half(block, 0));
            codes.extend((0..64).map(|i| (block[2 + i / 4] >> (2 * (i % 4))) & 3));
        }
        Q3_K => {
            let (hmask, qs, packed) = (&block[0..32], &block[32..96], &block[96..108]);
            let d = half(block, 108);
            let mut six = [0i32; 16];
            for j in 0..4 {
                let (lo, hi, top) = (
                    i32::from(packed[j]),
                    i32::from(packed[4 + j]),
                    i32::from(packed[8 + j]),
                );
                six[j] = (lo & 0x0F) | ((top & 3) << 4);
                six[4 + j] = (hi & 0x0F) | (((top >> 2) & 3) << 4);
                six[8 + j] = ((lo >> 4) & 0x0F) | (((top >> 4) & 3) << 4);
                six[12 + j] = ((hi >> 4) & 0x0F) | (((top >> 6) & 3) << 4);
            }
            scales.extend(six.iter().map(|sc| d * (sc - 32) as f32));
            for half in 0..2 {
                for j in 0..4 {
                    for sub in 0..2 {
                        let base = half * 32 + sub * 16;
                        codes.extend((0..16).map(|l| {
                            let low = (qs[base + l] >> (2 * j)) & 3;
                            let high = (hmask[sub * 16 + l] >> (4 * half + j)) & 1;
                            low + 4 * high
                        }));
                    }
                }
            }
        }
        Q4_0 | IQ4_NL => {
            scales.push(half(block, 0));
            nibbles(&block[2..18], codes);
        }
        Q4_K => {
            k_groups(block, scales, planes.offsets.get_or_insert_with(Vec::new));
            for j in 0..4 {
                nibbles(&block[16 + 32 * j..48 + 32 * j], codes);
            }
        }
        Q5_0 => {
            scales.push(half(block, 0));
            let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
            let qs = &block[6..22];
            codes.extend((0..16).map(|j| (qs[j] & 0x0F) | ((((qh >> j) & 1) as u8) << 4)));
            codes.extend((0..16).map(|j| (qs[j] >> 4) | ((((qh >> (j + 16)) & 1) as u8) << 4)));
        }
        Q5_K => {
            k_groups(block, scales, planes.offsets.get_or_insert_with(Vec::new));
            let (qh, qs) = (&block[16..48], &block[48..176]);
            for j in 0..4 {
                let (u1, u2) = (1u8 << (2 * j), 2u8 << (2 * j));
                let quants = &qs[32 * j..32 * j + 32];
                codes.extend(
                    (0..32).map(|l| (quants[l] & 0x0F) + if qh[l] & u1 != 0 { 16 } else { 0 }),
                );
                codes.extend(
                    (0..32).map(|l| (quants[l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 }),
                );
            }
        }
        Q6_K => {
            let (ql, qh) = (&block[0..128], &block[128..192]);
            let d = half(block, 208);
            scales.extend(block[192..208].iter().map(|sc| d * f32::from(*sc as i8)));
            for half in 0..2 {
                let (low, high) = (
                    &ql[64 * half..64 * half + 64],
                    &qh[32 * half..32 * half + 32],
                );
                for (quad, shift) in [0u8, 2, 4, 6].into_iter().enumerate() {
                    let nibble = |l: usize| match quad {
                        0 => low[l] & 0x0F,
                        1 => low[32 + l] & 0x0F,
                        2 => low[l] >> 4,
                        _ => low[32 + l] >> 4,
                    };
                    codes.extend((0..32).map(|l| nibble(l) | (((high[l] >> shift) & 3) << 4)));
                }
            }
        }
        Q8_0 => {
            scales.push(half(block, 0));
            codes.extend(
                block[2..34]
                    .iter()
                    .map(|code| (*code as i8 as i16 + 128) as u8),
            );
        }
        IQ4_XS => {
            let d = half(block, 0);
            let (scales_h, scales_l) = (u16::from_le_bytes([block[2], block[3]]), &block[4..8]);
            for ib in 0..8 {
                let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) as i32
                    | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                scales.push(d * (ls - 32) as f32);
            }
            for ib in 0..8 {
                nibbles(&block[8 + 16 * ib..24 + 16 * ib], codes);
            }
        }
        _ => {}
    }
}

/// The canonical planes of `raw`, whole blocks of a coded type.
pub fn encode(mapping: &Mapping, raw: &[u8]) -> Planes {
    let blocks = raw.len() / mapping.block_bytes;
    let mut planes = Planes {
        codes: Vec::with_capacity(blocks * mapping.block_elems),
        scales: Vec::with_capacity(blocks * mapping.block_elems / mapping.group_elems),
        offsets: None,
    };
    for block in raw.chunks_exact(mapping.block_bytes) {
        encode_block(mapping.kind, block, &mut planes);
    }
    planes
}

/// The values a float type's bytes hold, widened to float32.
pub fn floats(kind: u32, raw: &[u8]) -> Vec<f32> {
    match kind {
        F32 => raw
            .chunks_exact(4)
            .map(|four| f32::from_le_bytes([four[0], four[1], four[2], four[3]]))
            .collect(),
        BF16 => raw
            .chunks_exact(2)
            .map(|two| f32::from_bits(u32::from(u16::from_le_bytes([two[0], two[1]])) << 16))
            .collect(),
        _ => raw.chunks_exact(2).map(|two| half(two, 0)).collect(),
    }
}

/// The values of a canonical tensor: each code through the codebook (or plus the bias), times its group's scale, plus its
/// group's offset; one group for the whole tensor when `group` is 1.
pub fn decode(
    codes: &[u8],
    codebook: bool,
    bias: i32,
    group: usize,
    scales: &[f32],
    offsets: Option<&[f32]>,
) -> Vec<f32> {
    let levels = iq4nl_levels();
    let number = |code: u8| {
        if codebook {
            levels[usize::from(code)]
        } else {
            (i32::from(code) + bias) as f32
        }
    };
    let place = |i: usize| if group == 1 { 0 } else { i / group };
    codes
        .iter()
        .enumerate()
        .map(|(i, code)| {
            let value = number(*code) * scales[place(i)];
            match offsets {
                Some(offsets) => value + offsets[place(i)],
                None => value,
            }
        })
        .collect()
}

/// A scale or offset plane as stored: FP16 when every value survives the round trip, else FP32; whether it is FP16.
pub fn plane(values: &[f32]) -> (Vec<u8>, bool) {
    let halves: Vec<u16> = values
        .iter()
        .map(|value| to_f16(*value).to_bits())
        .collect();
    if halves
        .iter()
        .zip(values)
        .all(|(bits, value)| half(&bits.to_le_bytes(), 0) == *value)
    {
        (
            halves.iter().flat_map(|bits| bits.to_le_bytes()).collect(),
            true,
        )
    } else {
        (
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
            false,
        )
    }
}

/// One code per element packed LSB first, `8 / bits` to a byte.
pub fn pack_codes(codes: &[u8], bits: u32) -> Result<Vec<u8>, String> {
    if bits == 8 {
        return Ok(codes.to_vec());
    }
    let per = (8 / bits) as usize;
    if !codes.len().is_multiple_of(per) {
        return Err(format!(
            "code count {} is not a multiple of {per} per byte",
            codes.len()
        ));
    }
    let mask = (1u8 << bits) - 1;
    Ok(codes
        .chunks_exact(per)
        .map(|group| {
            group.iter().enumerate().fold(0u8, |byte, (k, code)| {
                byte | ((code & mask) << (k as u32 * bits))
            })
        })
        .collect())
}

/// `count` codes unpacked from bytes of `8 / bits` codes each.
pub fn unpack_codes(bytes: &[u8], bits: u32, count: usize) -> Vec<u8> {
    if bits == 8 {
        return bytes.iter().take(count).copied().collect();
    }
    let per = 8 / bits;
    let mask = (1u8 << bits) - 1;
    bytes
        .iter()
        .flat_map(|byte| (0..per).map(move |k| (byte >> (k * bits)) & mask))
        .take(count)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quants::dequantize;

    /// Blocks of `bytes` pseudo-random bytes with a finite fp16 at each of `halves` (the scales).
    fn blocks(count: usize, bytes: usize, halves: &[usize], seed: u64) -> Vec<u8> {
        let mut state = seed;
        let mut raw: Vec<u8> = (0..count * bytes)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                (state >> 33) as u8
            })
            .collect();
        for block in raw.chunks_exact_mut(bytes) {
            for at in halves {
                let value = to_f16(f32::from(block[*at]) / 512.0 - 0.2).to_bits();
                block[*at..*at + 2].copy_from_slice(&value.to_le_bytes());
            }
        }
        raw
    }

    #[test]
    fn every_coded_type_decodes_to_ggmls_values_bit_for_bit() {
        for mapping in MAPPINGS
            .iter()
            .filter(|mapping| !mapping.form.starts_with('P'))
        {
            let halves: &[usize] = match mapping.kind {
                Q3_K => &[108],
                Q4_K | Q5_K => &[0, 2],
                Q6_K => &[208],
                _ => &[0],
            };
            let raw = blocks(9, mapping.block_bytes, halves, u64::from(mapping.kind));
            let planes = encode(mapping, &raw);
            assert_eq!(
                planes.codes.len(),
                9 * mapping.block_elems,
                "{}",
                mapping.name
            );
            assert_eq!(
                planes.offsets.is_some(),
                mapping.has_offset,
                "{}",
                mapping.name
            );
            let got = decode(
                &planes.codes,
                mapping.codebook.is_some(),
                mapping.code_bias,
                mapping.group_elems,
                &planes.scales,
                planes.offsets.as_deref(),
            );
            let want = dequantize(mapping.kind, &raw).unwrap();
            assert_eq!(got.len(), want.len(), "{}", mapping.name);
            for (i, (got, want)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "{} element {i}",
                    mapping.name
                );
            }
        }
    }

    #[test]
    fn codes_pack_lsb_first() {
        let codes = [1, 2, 3, 0, 3, 3, 0, 1];
        let packed = pack_codes(&codes, 2).unwrap();
        assert_eq!(packed, [0b0011_1001, 0b0100_1111]);
        assert_eq!(unpack_codes(&packed, 2, 8), codes);
        assert!(pack_codes(&codes[..3], 2).is_err());
        assert!(plane(&[0.5, -2.0]).1);
        assert!(!plane(&[0.1]).1);
    }
}
