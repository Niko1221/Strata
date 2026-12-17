use std::ops::Add;

use crate::quants::{bf16, iq4nl_levels, to_f16};

/// How a Q8_0 code is rounded from its scaled value.
#[derive(Clone, Copy)]
pub enum Rounding {
    /// `floor(|v| + 0.5)` with the sign of `v`.
    AddHalf,
    /// To the nearest even (numpy's `rint`).
    Even,
    /// Half away from zero (ggml's `roundf`).
    Away,
}

impl Rounding {
    fn apply(self, value: f32) -> f32 {
        match self {
            Self::AddHalf => value.signum() * (value.abs() + 0.5).floor(),
            Self::Even => rint(value),
            Self::Away => value.round(),
        }
    }
}

/// `value` rounded to the nearest integer, ties to even (numpy's `rint`), without a call into the C library: past 2^23 every
/// float32 is an integer already.
pub fn rint(value: f32) -> f32 {
    const TWO_23: f32 = 8_388_608.0;
    if value.abs() < TWO_23 {
        ((value.abs() + TWO_23) - TWO_23).copysign(value)
    } else {
        value
    }
}

/// The sum numpy gives along a contiguous axis: zero plus a pairwise sum with eight running sums in blocks of up to 128.
pub fn sum<T: Copy + Default + Add<Output = T>>(values: &[T]) -> T {
    T::default() + pairwise(values)
}

fn pairwise<T: Copy + Default + Add<Output = T>>(values: &[T]) -> T {
    let n = values.len();
    if n < 8 {
        values
            .iter()
            .fold(T::default(), |total, value| total + *value)
    } else if n <= 128 {
        let whole = n - n % 8;
        let mut r = [T::default(); 8];
        r.copy_from_slice(&values[..8]);
        for eight in values[8..whole].chunks_exact(8) {
            for (total, value) in r.iter_mut().zip(eight) {
                *total = *total + *value;
            }
        }
        let head = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        values[whole..]
            .iter()
            .fold(head, |total, value| total + *value)
    } else {
        let half = n / 2 - n / 2 % 8;
        pairwise(&values[..half]) + pairwise(&values[half..])
    }
}

fn inverse(d: f32) -> f32 {
    if d != 0.0 { 1.0 / d } else { 0.0 }
}

fn scale(d: f32) -> [u8; 2] {
    to_f16(d).to_bits().to_le_bytes()
}

/// The first value of largest magnitude, with its sign.
fn signed_max(block: &[f32]) -> f32 {
    block.iter().fold(block[0], |best, value| {
        if value.abs() > best.abs() {
            *value
        } else {
            best
        }
    })
}

/// Sixteen bytes of 4-bit codes: the first half of the block in the low nibbles, the second in the high ones.
fn nibbles(codes: &[u8; 32]) -> [u8; 16] {
    std::array::from_fn(|i| (codes[i] & 0x0F) | (codes[i + 16] << 4))
}

/// Q8_0 blocks of 32 values: an fp16 scale amax / 127 and the values over it, rounded as `rounding` says.
pub fn q8_0(values: &[f32], rounding: Rounding) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 32 * 34);
    for block in values.chunks_exact(32) {
        let d = block.iter().fold(0f32, |most, value| most.max(value.abs())) / 127.0;
        let inv = inverse(d);
        out.extend(scale(d));
        out.extend(
            block
                .iter()
                .map(|value| rounding.apply(value * inv) as i8 as u8),
        );
    }
    out
}

/// ggml's reference Q4_0 blocks of 32 values: the scale is the signed largest value over -8.
pub fn q4_0(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / 32 * 18);
    for block in values.chunks_exact(32) {
        let d = signed_max(block) / -8.0;
        let inv = inverse(d);
        let codes: [u8; 32] = std::array::from_fn(|i| ((block[i] * inv + 8.5) as u8).min(15));
        out.extend(scale(d));
        out.extend(nibbles(&codes));
    }
    out
}

/// IQ4_NL blocks of 32 values: codes into the non-linear levels, the scale refined `refinements` times by least squares.
pub fn iq4_nl(values: &[f32], refinements: usize) -> Vec<u8> {
    let levels = iq4nl_levels();
    let middles: Vec<f32> = levels
        .windows(2)
        .map(|pair| 0.5 * (pair[0] + pair[1]))
        .collect();
    let codes = |block: &[f32], d: f32| -> [u8; 32] {
        let inv = inverse(d);
        std::array::from_fn(|i| middles.partition_point(|middle| *middle < block[i] * inv) as u8)
    };
    let mut out = Vec::with_capacity(values.len() / 32 * 18);
    for block in values.chunks_exact(32) {
        let mut d = signed_max(block) / -127.0;
        for _ in 0..refinements {
            let picked = codes(block, d).map(|code| levels[usize::from(code)]);
            let weight = sum(&picked.map(|level| level * level));
            let dot: [f32; 32] = std::array::from_fn(|i| block[i] * picked[i]);
            d = if weight > 0.0 {
                sum(&dot) / weight
            } else {
                0.0
            };
        }
        let d16 = scale(d);
        out.extend(d16);
        out.extend(nibbles(&codes(
            block,
            half::f16::from_le_bytes(d16).to_f32(),
        )));
    }
    out
}

/// Q2_0 blocks of 64 values on the grid {-1, 0, 1, 2} x d: of 17 scales from amax / 2 to amax, the one of least squared error.
pub fn q2_0(values: &[f32]) -> Vec<u8> {
    let grid = |value: f32, inv: f32| rint(value * inv).clamp(-1.0, 2.0);
    let mut out = Vec::with_capacity(values.len() / 64 * 18);
    for block in values.chunks_exact(64) {
        let amax = block.iter().fold(0f32, |most, value| most.max(value.abs()));
        let mut best = (f32::INFINITY, 0f32);
        for step in 0..17u8 {
            let d = amax * (0.5 + f32::from(step) / 32.0);
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            let squares: [f32; 64] = std::array::from_fn(|i| {
                let miss = grid(block[i], inv) * d - block[i];
                miss * miss
            });
            let err = sum(&squares);
            if err < best.0 {
                best = (err, d);
            }
        }
        let d16 = scale(best.1);
        let d = half::f16::from_le_bytes(d16).to_f32();
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend(d16);
        out.extend(block.chunks_exact(4).map(|four| {
            four.iter().enumerate().fold(0u8, |byte, (k, value)| {
                byte | ((grid(*value, inv) + 1.0) as u8) << (2 * k)
            })
        }));
    }
    out
}

/// BF16 values, rounded to the nearest even.
pub fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| bf16(*value).to_le_bytes())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quants::dequantize;

    #[test]
    fn rint_rounds_ties_to_even() {
        for value in [
            0.5f32,
            1.5,
            2.5,
            -0.5,
            -2.5,
            0.49999997,
            3.7,
            -3.7,
            1e9,
            -0.0,
            8_388_607.5,
        ] {
            assert_eq!(
                rint(value).to_bits(),
                value.round_ties_even().to_bits(),
                "{value}"
            );
        }
        assert!(rint(f32::NAN).is_nan());
    }

    #[test]
    fn sum_runs_pairwise_like_numpy() {
        let values: Vec<f32> = (0..300).map(|i| 1.0 / (i as f32 + 1.0)).collect();
        let head = values[..8].to_vec();
        assert_eq!(sum(&values[..3]), (values[0] + values[1]) + values[2]);
        assert_eq!(
            sum(&head),
            ((head[0] + head[1]) + (head[2] + head[3]))
                + ((head[4] + head[5]) + (head[6] + head[7]))
        );
        assert_eq!(
            sum(&values),
            pairwise(&values[..144]) + pairwise(&values[144..])
        );
        assert_eq!(sum(&[-0.0f32; 9]).to_bits(), 0.0f32.to_bits());
    }

    #[test]
    fn roundings_differ_where_they_should() {
        let mut values = [0.0f32; 32];
        values[0] = 127.0;
        values[1] = 2.5;
        values[2] = -2.5;
        values[3] = -0.5;
        values[4] = 0.49999997;
        let block = q8_0(&values, Rounding::Even);
        assert_eq!(block[..2], to_f16(1.0).to_bits().to_le_bytes());
        assert_eq!(block[3..7], [2, 254, 0, 0]);
        assert_eq!(q8_0(&values, Rounding::Away)[3..7], [3, 253, 255, 0]);
        assert_eq!(q8_0(&values, Rounding::AddHalf)[3..7], [3, 253, 255, 1]);
    }

    #[test]
    fn every_format_reads_back_close() {
        let values: Vec<f32> = (0..256)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0)
            .collect();
        for (kind, bytes) in [
            (8, q8_0(&values, Rounding::Even)),
            (2, q4_0(&values)),
            (20, iq4_nl(&values, 2)),
            (42, q2_0(&values)),
        ] {
            let back = dequantize(kind, &bytes).unwrap();
            let worst = back
                .iter()
                .zip(&values)
                .fold(0f32, |most, (got, want)| most.max((got - want).abs()));
            assert!(worst < 1.0, "type {kind}: off by {worst}");
        }
    }

    #[test]
    fn zero_blocks_keep_numpys_signs() {
        assert_eq!(q4_0(&[0.0; 32])[..2], [0, 0x80]);
        assert_eq!(iq4_nl(&[-0.0; 32], 1)[..2], [0, 0]);
        assert_eq!(q8_0(&[0.0; 32], Rounding::Even)[..2], [0, 0]);
        assert_eq!(q2_0(&[0.0; 64])[2..], [0x55; 16]);
    }
}
