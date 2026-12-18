use std::sync::LazyLock;

use half::f16;
use strata_gguf::model::{block, type_name};

/// The codebooks of the GGUF format, from the data files the Python tools and the engine headers are made from.
struct Codebook {
    ksigns: Vec<u8>,
    iq4nl: Vec<f32>,
    fp4: Vec<f32>,
    iq2xxs: Vec<[f32; 8]>,
    iq2xs: Vec<[f32; 8]>,
    iq2s: Vec<[f32; 8]>,
    iq3xxs: Vec<[f32; 4]>,
    iq3s: Vec<[f32; 4]>,
    iq1s: Vec<[f32; 8]>,
}

static CODEBOOK: LazyLock<Codebook> = LazyLock::new(|| {
    let small = include_str!("../../../tools/format_tables/small_tables.txt");
    Codebook {
        ksigns: small_table(small, "ksigns_iq2xs", 128)
            .into_iter()
            .map(|value| value as u8)
            .collect(),
        iq4nl: small_table(small, "kvalues_iq4nl", 16)
            .into_iter()
            .map(|value| value as f32)
            .collect(),
        fp4: small_table(small, "kvalues_fp4", 16)
            .into_iter()
            .map(|value| value as f32)
            .collect(),
        iq2xxs: grid(
            include_str!("../../../tools/format_tables/iq2xxs_grid.txt"),
            256,
        ),
        iq2xs: grid(
            include_str!("../../../tools/format_tables/iq2xs_grid.txt"),
            512,
        ),
        iq2s: grid(
            include_str!("../../../tools/format_tables/iq2s_grid.txt"),
            1024,
        ),
        iq3xxs: grid(
            include_str!("../../../tools/format_tables/iq3xxs_grid.txt"),
            256,
        ),
        iq3s: grid(
            include_str!("../../../tools/format_tables/iq3s_grid.txt"),
            512,
        ),
        iq1s: grid(
            include_str!("../../../tools/format_tables/iq1s_grid.txt"),
            2048,
        ),
    }
});

fn values(text: &str) -> Vec<i32> {
    text.split_whitespace()
        .map(|value| value.parse().expect("a codebook value is an integer"))
        .collect()
}

fn small_table(text: &str, name: &str, count: usize) -> Vec<i32> {
    let found = text
        .lines()
        .filter(|line| !line.starts_with('#'))
        .find_map(|line| {
            let (key, rest) = line.split_once(':')?;
            (key.trim() == name).then(|| values(rest))
        })
        .expect("the small codebook tables are in small_tables.txt");
    assert_eq!(found.len(), count, "{name} has {count} values");
    found
}

fn grid<const N: usize>(text: &str, count: usize) -> Vec<[f32; N]> {
    let rows: Vec<[f32; N]> = text
        .lines()
        .filter(|line| !line.trim().is_empty() && !line.starts_with('#'))
        .enumerate()
        .map(|(index, line)| {
            let (key, rest) = line
                .split_once(':')
                .expect("a codebook row is index: values");
            assert_eq!(key.trim().parse(), Ok(index), "codebook rows are in order");
            let row = values(rest);
            std::array::from_fn(|at| row[at] as f32)
        })
        .collect();
    assert_eq!(rows.len(), count, "a codebook has {count} rows");
    rows
}

pub const F32: u32 = 0;
pub const F16: u32 = 1;
pub const Q4_0: u32 = 2;
pub const Q5_0: u32 = 6;
pub const Q8_0: u32 = 8;
pub const Q3_K: u32 = 11;
pub const Q4_K: u32 = 12;
pub const Q5_K: u32 = 13;
pub const Q6_K: u32 = 14;
pub const IQ3_XXS: u32 = 18;
pub const IQ1_S: u32 = 19;
pub const IQ4_NL: u32 = 20;
pub const IQ4_XS: u32 = 23;
pub const IQ1_M: u32 = 29;
pub const BF16: u32 = 30;
pub const NVFP4: u32 = 40;
pub const Q2_0: u32 = 42;

type Decode = fn(&[u8], &mut [f32]);

/// The F16 at `at` of `bytes`, widened.
pub fn half(bytes: &[u8], at: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([bytes[at], bytes[at + 1]])).to_f32()
}

fn word(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

fn long(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

/// Value `i` of 4-bit codes `qs`: every low nibble first, then every high one.
fn nibble(qs: &[u8], i: usize) -> u8 {
    let half = qs.len();
    if i < half {
        qs[i] & 0x0F
    } else {
        qs[i - half] >> 4
    }
}

fn sign(bits: u8, j: usize) -> f32 {
    if (bits >> j) & 1 == 0 { 1.0 } else { -1.0 }
}

fn f32_values(b: &[u8], out: &mut [f32]) {
    out[0] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
}

fn f16_values(b: &[u8], out: &mut [f32]) {
    out[0] = half(b, 0);
}

fn bf16_values(b: &[u8], out: &mut [f32]) {
    out[0] = f32::from_bits(u32::from(word(b, 0)) << 16);
}

fn q4_0(b: &[u8], out: &mut [f32]) {
    let d = half(b, 0);
    for (i, value) in out.iter_mut().enumerate() {
        *value = d * f32::from(nibble(&b[2..18], i) as i8 - 8);
    }
}

fn q4_1(b: &[u8], out: &mut [f32]) {
    let (d, m) = (half(b, 0), half(b, 2));
    for (i, value) in out.iter_mut().enumerate() {
        *value = d * f32::from(nibble(&b[4..20], i)) + m;
    }
}

fn fifth_bit(b: &[u8], at: usize, i: usize) -> u8 {
    (((long(b, at) >> i) & 1) as u8) << 4
}

fn q5_0(b: &[u8], out: &mut [f32]) {
    let d = half(b, 0);
    for (i, value) in out.iter_mut().enumerate() {
        *value = d * f32::from((nibble(&b[6..22], i) | fifth_bit(b, 2, i)) as i8 - 16);
    }
}

fn q5_1(b: &[u8], out: &mut [f32]) {
    let (d, m) = (half(b, 0), half(b, 2));
    for (i, value) in out.iter_mut().enumerate() {
        *value = d * f32::from(nibble(&b[8..24], i) | fifth_bit(b, 4, i)) + m;
    }
}

fn q8_0(b: &[u8], out: &mut [f32]) {
    let d = half(b, 0);
    for (value, q) in out.iter_mut().zip(&b[2..34]) {
        *value = f32::from(*q as i8) * d;
    }
}

/// Element `index` of 256 two-bit codes packed four to a byte in two halves of 32 bytes.
fn crumb(qs: &[u8], index: usize) -> u8 {
    let (h, j, i) = (index / 128, index % 128 / 32, index % 32);
    (qs[h * 32 + i] >> (2 * j)) & 3
}

fn q2_k(b: &[u8], out: &mut [f32]) {
    let (scales, qs) = (&b[..16], &b[16..80]);
    let (d, dmin) = (half(b, 80), half(b, 82));
    for (index, value) in out.iter_mut().enumerate() {
        let scale = scales[index / 16];
        let dl = d * f32::from(scale & 0xF);
        let ml = dmin * f32::from(scale >> 4);
        *value = dl * f32::from(crumb(qs, index)) - ml;
    }
}

fn q3_k(b: &[u8], out: &mut [f32]) {
    let (hmask, qs, sc) = (&b[..32], &b[32..96], &b[96..108]);
    let d = half(b, 108);
    let dl: [f32; 16] = std::array::from_fn(|k| {
        let lo = sc[k % 8] >> (4 * (k / 8));
        let hi = sc[8 + k % 4] >> (2 * (k / 4));
        d * f32::from(((lo & 0x0F) | ((hi & 3) << 4)) as i8 - 32)
    });
    for (index, value) in out.iter_mut().enumerate() {
        let high = ((hmask[index % 32] >> (index / 32)) & 1) ^ 1;
        let q = crumb(qs, index) as i8 - (high << 2) as i8;
        *value = dl[index / 16] * f32::from(q);
    }
}

/// The 6-bit scales and mins of Q4_K and Q5_K.
fn scale_min(sc: &[u8]) -> ([u8; 8], [u8; 8]) {
    let scales = std::array::from_fn(|j| {
        if j < 4 {
            sc[j] & 0x3F
        } else {
            (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 2) & 0x30)
        }
    });
    let mins = std::array::from_fn(|j| {
        if j < 4 {
            sc[j + 4] & 0x3F
        } else {
            (sc[j + 4] >> 4) | ((sc[j] >> 2) & 0x30)
        }
    });
    (scales, mins)
}

/// The low four bits of value `index` of Q4_K and Q5_K: 32-value groups alternate between the low and the high nibbles of 32 bytes.
fn k_nibble(qs: &[u8], index: usize) -> u8 {
    let group = index / 32;
    (qs[group / 2 * 32 + index % 32] >> (4 * (group % 2))) & 0x0F
}

fn q4_k(b: &[u8], out: &mut [f32]) {
    let (d, dmin) = (half(b, 0), half(b, 2));
    let (scales, mins) = scale_min(&b[4..16]);
    for (index, value) in out.iter_mut().enumerate() {
        let group = index / 32;
        let dd = d * f32::from(scales[group]);
        let dm = dmin * f32::from(mins[group]);
        *value = dd * f32::from(k_nibble(&b[16..144], index)) - dm;
    }
}

fn q5_k(b: &[u8], out: &mut [f32]) {
    let (d, dmin) = (half(b, 0), half(b, 2));
    let (scales, mins) = scale_min(&b[4..16]);
    let qh = &b[16..48];
    for (index, value) in out.iter_mut().enumerate() {
        let group = index / 32;
        let dd = d * f32::from(scales[group]);
        let dm = dmin * f32::from(mins[group]);
        let high = (qh[index % 32] >> group) & 1;
        *value = dd * f32::from(k_nibble(&b[48..176], index) | (high << 4)) - dm;
    }
}

fn q6_k(b: &[u8], out: &mut [f32]) {
    let (ql, qh, sc) = (&b[..128], &b[128..192], &b[192..208]);
    let d = half(b, 208);
    for (index, value) in out.iter_mut().enumerate() {
        let (h, rest) = (index / 128, index % 128);
        let lo = (ql[h * 64 + rest % 64] >> (4 * (rest / 64))) & 0x0F;
        let hi = (qh[h * 32 + rest % 32] >> (2 * (rest / 32))) & 3;
        let dl = d * f32::from(sc[index / 16] as i8);
        *value = dl * f32::from((lo | (hi << 4)) as i8 - 32);
    }
}

fn e8m0_half(x: u8) -> f32 {
    let x = u32::from(x);
    f32::from_bits(if x < 2 {
        0x0020_0000 << x
    } else {
        (x - 1) << 23
    })
}

fn mxfp4(b: &[u8], out: &mut [f32]) {
    let d = e8m0_half(b[0]);
    let fp4 = &CODEBOOK.fp4;
    for (i, value) in out.iter_mut().enumerate() {
        *value = d * fp4[usize::from(nibble(&b[1..17], i))];
    }
}

fn ue4m3_half(x: u8) -> f32 {
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let exponent = i32::from((x >> 3) & 0x0F);
    let mantissa = f32::from(x & 7);
    let raw = if exponent == 0 {
        mantissa * 2f32.powi(-9)
    } else {
        (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7)
    };
    raw * 0.5
}

fn nvfp4(b: &[u8], out: &mut [f32]) {
    let fp4 = &CODEBOOK.fp4;
    for (index, value) in out.iter_mut().enumerate() {
        let (sub, at) = (index / 16, index % 16);
        let byte = b[4 + sub * 8 + at % 8];
        let code = if at < 8 { byte & 0x0F } else { byte >> 4 };
        *value = ue4m3_half(b[sub]) * fp4[usize::from(code)];
    }
}

fn iq2_xxs(b: &[u8], out: &mut [f32]) {
    let book = &*CODEBOOK;
    let d = half(b, 0);
    for (ib, values) in out.chunks_exact_mut(32).enumerate() {
        let (grid, signs) = (long(b, 2 + 8 * ib), long(b, 6 + 8 * ib));
        let db = d * (0.5 + (signs >> 28) as f32) * 0.25;
        for (l, eight) in values.chunks_exact_mut(8).enumerate() {
            let row = &book.iq2xxs[((grid >> (8 * l)) & 0xFF) as usize];
            let bits = book.ksigns[((signs >> (7 * l)) & 0x7F) as usize];
            for (j, value) in eight.iter_mut().enumerate() {
                *value = db * row[j] * sign(bits, j);
            }
        }
    }
}

/// The 4-bit scales of IQ2_XS and IQ2_S, two to a byte, low nibble first.
fn four_bit_scale(sc: &[u8], group: usize) -> f32 {
    f32::from((sc[group / 2] >> (4 * (group % 2))) & 0x0F)
}

fn iq2_xs(b: &[u8], out: &mut [f32]) {
    let book = &*CODEBOOK;
    let d = half(b, 0);
    for (qi, eight) in out.chunks_exact_mut(8).enumerate() {
        let q = word(b, 2 + 2 * qi);
        let db = d * (0.5 + four_bit_scale(&b[66..74], qi / 2)) * 0.25;
        let row = &book.iq2xs[usize::from(q & 511)];
        let bits = book.ksigns[usize::from(q >> 9)];
        for (j, value) in eight.iter_mut().enumerate() {
            *value = db * row[j] * sign(bits, j);
        }
    }
}

fn iq2_s(b: &[u8], out: &mut [f32]) {
    let book = &*CODEBOOK;
    let d = half(b, 0);
    let (qs, sg, qh) = (&b[2..34], &b[34..66], &b[66..74]);
    for (qi, eight) in out.chunks_exact_mut(8).enumerate() {
        let high = u16::from((qh[qi / 4] >> (2 * (qi % 4))) & 3) << 8;
        let db = d * (0.5 + four_bit_scale(&b[74..82], qi / 2)) * 0.25;
        let row = &book.iq2s[usize::from(u16::from(qs[qi]) | high)];
        for (j, value) in eight.iter_mut().enumerate() {
            *value = db * row[j] * sign(sg[qi], j);
        }
    }
}

fn iq3_xxs(b: &[u8], out: &mut [f32]) {
    let book = &*CODEBOOK;
    let d = half(b, 0);
    let qs = &b[2..66];
    for (ib, values) in out.chunks_exact_mut(32).enumerate() {
        let signs = long(b, 66 + 4 * ib);
        let db = d * (0.5 + (signs >> 28) as f32) * 0.5;
        for (l, eight) in values.chunks_exact_mut(8).enumerate() {
            let bits = book.ksigns[((signs >> (7 * l)) & 0x7F) as usize];
            for (j, value) in eight.iter_mut().enumerate() {
                let row = &book.iq3xxs[usize::from(qs[ib * 8 + l * 2 + j / 4])];
                *value = db * row[j % 4] * sign(bits, j);
            }
        }
    }
}

fn iq3_s(b: &[u8], out: &mut [f32]) {
    let book = &*CODEBOOK;
    let d = half(b, 0);
    let (qs, qh, sg, sc) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
    for (index, value) in out.iter_mut().enumerate() {
        let (t, v, ib) = (index / 4, index % 4, index / 32);
        let scale = (sc[ib / 2] >> (4 * (ib % 2))) & 0x0F;
        let db = d * f32::from(1 + 2 * scale);
        let high = u16::from((qh[t / 8] >> (t % 8)) & 1) << 8;
        let row = &book.iq3s[usize::from(u16::from(qs[t]) | high)];
        *value = db * row[v] * sign(sg[index / 8], index % 8);
    }
}

fn delta(negative: bool) -> f32 {
    if negative { -0.125 } else { 0.125 }
}

fn iq1_s(b: &[u8], out: &mut [f32]) {
    let book = &*CODEBOOK;
    let d = half(b, 0);
    let qs = &b[2..34];
    for (t, eight) in out.chunks_exact_mut(8).enumerate() {
        let qh = word(b, 34 + 2 * (t / 4));
        let dl = d * f32::from(2 * ((qh >> 12) & 7) + 1);
        let step = delta(qh & 0x8000 != 0);
        let high = ((qh >> (3 * (t % 4))) & 7) << 8;
        let row = &book.iq1s[usize::from(u16::from(qs[t]) | high)];
        for (j, value) in eight.iter_mut().enumerate() {
            *value = dl * (row[j] + step);
        }
    }
}

fn iq1_m(b: &[u8], out: &mut [f32]) {
    let book = &*CODEBOOK;
    let (qs, qh) = (&b[..32], &b[32..48]);
    let sc: [u16; 4] = std::array::from_fn(|i| word(b, 48 + 2 * i));
    let bits = ((sc[0] & 0xF000) >> 12)
        | ((sc[1] & 0xF000) >> 8)
        | ((sc[2] & 0xF000) >> 4)
        | (sc[3] & 0xF000);
    let d = f16::from_bits(bits).to_f32();
    for (t, eight) in out.chunks_exact_mut(8).enumerate() {
        let m = t / 2;
        let scale = (sc[m / 4] >> (3 * (m % 4))) & 7;
        let dl = d * f32::from(2 * scale + 1);
        let code = qh[t / 2] >> (4 * (t % 2));
        let step = delta(code & 0x08 != 0);
        let row = &book.iq1s[usize::from(u16::from(qs[t]) | (u16::from(code & 7) << 8))];
        for (j, value) in eight.iter_mut().enumerate() {
            *value = dl * (row[j] + step);
        }
    }
}

fn iq4_nl(b: &[u8], out: &mut [f32]) {
    let d = half(b, 0);
    let iq4nl = &CODEBOOK.iq4nl;
    for (i, value) in out.iter_mut().enumerate() {
        *value = d * iq4nl[usize::from(nibble(&b[2..18], i))];
    }
}

fn iq4_xs(b: &[u8], out: &mut [f32]) {
    let iq4nl = &CODEBOOK.iq4nl;
    let d = half(b, 0);
    let high_bits = word(b, 2);
    for (j, values) in out.chunks_exact_mut(32).enumerate() {
        let lo = (b[4 + j / 2] >> (4 * (j % 2))) & 0x0F;
        let hi = ((high_bits >> (2 * j)) & 3) as u8;
        let dl = d * f32::from((lo | (hi << 4)) as i8 - 32);
        for (i, value) in values.iter_mut().enumerate() {
            *value = dl * iq4nl[usize::from(nibble(&b[8 + 16 * j..24 + 16 * j], i))];
        }
    }
}

fn q2_0(b: &[u8], out: &mut [f32]) {
    let d = half(b, 0);
    for (index, value) in out.iter_mut().enumerate() {
        let q = (b[2 + index / 4] >> (2 * (index % 4))) & 3;
        *value = (f32::from(q) - 1.0) * d;
    }
}

fn decoder(kind: u32) -> Option<Decode> {
    Some(match kind {
        0 => f32_values,
        1 => f16_values,
        2 => q4_0,
        3 => q4_1,
        6 => q5_0,
        7 => q5_1,
        8 => q8_0,
        10 => q2_k,
        11 => q3_k,
        12 => q4_k,
        13 => q5_k,
        14 => q6_k,
        16 => iq2_xxs,
        17 => iq2_xs,
        18 => iq3_xxs,
        19 => iq1_s,
        20 => iq4_nl,
        21 => iq3_s,
        22 => iq2_s,
        23 => iq4_xs,
        29 => iq1_m,
        30 => bf16_values,
        39 => mxfp4,
        40 => nvfp4,
        42 => q2_0,
        _ => return None,
    })
}

/// The values of `data`, whole blocks of ggml type `kind`, as float32: bit for bit what `tools/strata_quants.py` (and gguf-py)
/// computes.
pub fn dequantize(kind: u32, data: &[u8]) -> Result<Vec<f32>, String> {
    let name = type_name(kind);
    let (Some(decode), Ok([values, bytes])) = (decoder(kind), block(kind)) else {
        return Err(format!("Dequantization for {name} is not yet implemented"));
    };
    let (values, bytes) = (values as usize, bytes as usize);
    if !data.len().is_multiple_of(bytes) {
        return Err(format!(
            "Quantized tensor bytes per row ({}) is not a multiple of {name} type size ({bytes})",
            data.len()
        ));
    }
    let mut out = vec![0f32; data.len() / bytes * values];
    for (block, values) in data.chunks_exact(bytes).zip(out.chunks_exact_mut(values)) {
        decode(block, values);
    }
    Ok(out)
}

/// `value` as BF16, rounded to the nearest even (a NaN made quiet), as ggml and `tools/strata_quants.py` round it.
pub fn bf16(value: f32) -> u16 {
    let mut bits = value.to_bits();
    if bits & 0x7FFF_FFFF > 0x7F80_0000 {
        bits = (bits & 0xFFFF_0000) | (64 << 16);
    }
    ((u64::from(bits) + 0x7FFF + u64::from((bits >> 16) & 1)) >> 16) as u16
}

/// The float32 a BF16 stands for.
pub fn from_bf16(value: u16) -> f32 {
    f32::from_bits(u32::from(value) << 16)
}

/// The 16 levels of IQ4_NL codes, lowest first.
pub fn iq4nl_levels() -> &'static [f32] {
    &CODEBOOK.iq4nl
}

/// `value` as F16, rounded to the nearest even as numpy rounds it (too large a value becomes an infinity).
pub fn to_f16(value: f32) -> f16 {
    f16::from_f32(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_codebooks_are_whole() {
        let book = &*CODEBOOK;
        assert_eq!(book.ksigns[1], 129);
        assert_eq!(book.iq4nl[0], -127.0);
        assert_eq!(book.fp4[15], -12.0);
        assert_eq!(book.iq1s[0], [-1.0; 8]);
        assert_eq!(book.iq3s[1], [3.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn q8_0_scales_its_codes() {
        let mut block = vec![0u8; 34];
        block[..2].copy_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());
        block[2] = 4;
        block[3] = 0xFE;
        let values = dequantize(8, &block).unwrap_or_default();
        assert_eq!(&values[..3], &[2.0, -1.0, 0.0]);
    }

    #[test]
    fn bf16_rounds_to_nearest_even() {
        assert_eq!(bf16(1.0), 0x3F80);
        assert_eq!(bf16(f32::from_bits(0x3F80_8000)), 0x3F80);
        assert_eq!(bf16(f32::from_bits(0x3F81_8000)), 0x3F82);
        assert_eq!(bf16(f32::from_bits(0x7FC0_0001)), 0x7FC0);
        assert_eq!(from_bf16(0x3F80), 1.0);
    }

    #[test]
    fn an_unknown_type_or_a_partial_block_is_refused() {
        assert_eq!(
            dequantize(15, &[0; 292]),
            Err("Dequantization for Q8_K is not yet implemented".to_owned())
        );
        assert_eq!(
            dequantize(8, &[0; 35]),
            Err(
                "Quantized tensor bytes per row (35) is not a multiple of Q8_0 type size (34)"
                    .to_owned()
            )
        );
    }
}
