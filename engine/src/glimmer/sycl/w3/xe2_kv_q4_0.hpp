// SPDX-License-Identifier: MIT
// xe2_kv_q4_0.hpp - cell format of a Q4_0 KV cache for Xe2 (bmg-g21, bmg-g31): tile layout, operands of the matrix unit, loading Q4_0 rows, the GPU writer.
//
// Strata's Q4_0 block (block_q4_0 in strata-quant-common.h): fp16 scale d, then 16 bytes; byte j holds value j in its low and value j + 16 in its high four bits.
//   A code c is 0..15 and stands for (c - 8) * d; d may be negative.
//
// Tile: 32 cells of one KV head, 18 * D bytes, exactly the size of Q4_0:
//     fp16 scale[D / 32][32 cells], then per 32 dimensions 512 bytes
//       K: 4 bits [32 cells][32 dimensions]                 V: 4 bits [32 dimensions][32 cells]
//   The four bits are c - 8 as a signed number, which is c with its top bit flipped, so nothing is lost.  One row is 16 bytes, and 8 rows are the activation operand
//   (s4) of one dpas.8x8 whose weights are int8: keys and values go from the cache to the matrix unit without being unpacked.
#pragma once
#include "xe2_attn.hpp"

namespace strata::xe2 {

// ---------------------------------------------------------------------------------------------------- the ESIMD layer: device, or host model
#if defined(STRATA_XE2_HOST_MODEL)
/// integer DPAS with int8 weights and signed 4-bit activations, from the pseudocode of the public vISA document: OPS_PER_CHAN = 4 because one side has 8 bits,
///   temp.DW[i] += dot4(Src1.R[m].DW[i].n[3:0], Src2.k[3:0]);  k += OPS_PER_CHAN        so a repetition consumes 32 elements of Src2 = 16 bytes
template <WP P, int R> XE2_FN es::simd<int, 16 * R> dpas_a4(es::simd<int, 16 * R> acc, es::simd<uint32_t, 128> w, es::simd<uint32_t, 4 * R> a) {
    static_assert(P == WP::u8 || P == WP::s8);
    int k = 0;
    for (int r = 0; r < R; ++r)
        for (int d = 0; d < 8; ++d, k += 4)
            for (int i = 0; i < 16; ++i)
                for (int e = 0; e < 4; ++e) {
                    const uint32_t x = w.v[d * 16 + i] >> (8 * e) & 255u, y = a.v[(k + e) / 8] >> (4 * ((k + e) % 8)) & 15u;
                    acc.v[r * 16 + i] += (P == WP::s8 ? (int) (int8_t) x : (int) x) * ((int) (y ^ 8u) - 8);
                }
    return acc;
}
/// 16-bit unsigned times 16-bit signed, plus a rounding constant: exact in 32 bits
XE2_FN es::simd<int, 16> mul_round(es::simd<uint16_t, 16> p, int s, es::simd<int, 16> half) {
    es::simd<int, 16> r;
    for (int i = 0; i < 16; ++i) { const int64_t x = (int64_t) p.v[i] * s + half.v[i]; if (x > INT32_MAX || x < INT32_MIN || s > 32767 || s < -32768) es::die("p times V scale does not fit in 32 bits", nullptr, 0); r.v[i] = (int) x; }
    return r;
}
XE2_FN bool any_less(es::simd<float, 16> a, es::simd<float, 16> b) { for (int i = 0; i < 16; ++i) if (a.v[i] < b.v[i]) return true; return false; }
template <int N> XE2_FN es::simd<float, N> vmax(es::simd<float, N> a, es::simd<float, N> b) { for (int i = 0; i < N; ++i) a.v[i] = a.v[i] > b.v[i] ? a.v[i] : b.v[i]; return a; }
/// every lane by its own number of bits
XE2_FN es::simd<uint16_t, 32> shift_down(es::simd<uint16_t, 32> x, es::simd<uint16_t, 32> n) { for (int i = 0; i < 32; ++i) x.v[i] = (uint16_t) (x.v[i] >> n.v[i]); return x; }
/// is the first of the values whose magnitude is `top` negative?
XE2_FN bool first_is_negative(es::simd<float, 32> x, float top) { for (int i = 0; i < 32; ++i) if (std::fabs(x.v[i]) == top) return x.v[i] < 0.0f; return false; }
XE2_FN float fma1(float a, float b, float c) { return std::fma(a, b, c); }
XE2_FN es::simd<float, 32> log_two(es::simd<float, 32> a) { for (int i = 0; i < 32; ++i) a.v[i] = std::log2(a.v[i]); return a; }
XE2_FN es::simd<uint16_t, 32> umax(es::simd<uint16_t, 32> a, es::simd<uint16_t, 32> b) { for (int i = 0; i < 32; ++i) a.v[i] = a.v[i] > b.v[i] ? a.v[i] : b.v[i]; return a; }
XE2_FN es::simd<int, 16> hidden_const(int x, int zero) { if (zero) es::die("hidden_const wants 0", nullptr, 0); return es::simd<int, 16>(x); }
#else
template <WP P, int R> XE2_FN es::simd<int, 16 * R> dpas_a4(es::simd<int, 16 * R> acc, es::simd<uint32_t, 128> w, es::simd<uint32_t, 4 * R> a) {
    using T = es::xmx::dpas_argument_type;
    static_assert(P == WP::u8 || P == WP::s8);
    return es::xmx::dpas<8, R, int, int, uint32_t, uint32_t, P == WP::u8 ? T::u8 : T::s8, T::s4>(acc, w, a);
}
XE2_FN es::simd<int, 16> mul_round(es::simd<uint16_t, 16> p, int s, es::simd<int, 16> half) {
    es::simd<int, 16> r = p * es::simd<int16_t, 16>((int16_t) s);
    return es::simd<int, 16>(r + half);
}
XE2_FN bool any_less(es::simd<float, 16> a, es::simd<float, 16> b) { return (a < b).any(); }
template <int N> XE2_FN es::simd<float, N> vmax(es::simd<float, N> a, es::simd<float, N> b) { return es::max<float>(a, b); }
XE2_FN es::simd<uint16_t, 32> shift_down(es::simd<uint16_t, 32> x, es::simd<uint16_t, 32> n) { return x >> n; }
XE2_FN bool first_is_negative(es::simd<float, 32> x, float top) {
    const uint32_t is_top = es::pack_mask(es::simd<float, 32>(es::abs(x)) == top), neg = es::pack_mask(x < 0.0f);
    return (neg & is_top & (0u - is_top)) != 0u;                // the lowest set bit is the first value
}
XE2_FN es::simd<float, 32> log_two(es::simd<float, 32> a) { return es::log2(a); }
XE2_FN es::simd<uint16_t, 32> umax(es::simd<uint16_t, 32> a, es::simd<uint16_t, 32> b) { return es::max<uint16_t>(a, b); }
XE2_FN float fma1(float a, float b, float c) { return mul_add<1>(es::simd<float, 1>(a), es::simd<float, 1>(b), es::simd<float, 1>(c))[0]; }
/// x in every lane, written as the ramp x + i * zero with a "zero" the compiler cannot see through.  If it knows x, it makes mul and add of "a * b + x" instead of one mad;
/// if it sees a broadcast, it keeps a copy of it for every mad of a loop, 32 registers for one number.
XE2_FN es::simd<int, 16> hidden_const(int x, int zero) { return es::simd<int, 16>(x, zero); }
#endif

struct KvQ4_0 {
    static constexpr int CELLS = 32;                            // cells per tile
    static constexpr int BLOCK = 18;                            // bytes of a Q4_0 block of 32 values
    static constexpr size_t tile_bytes(int D) { return (size_t) D / 32 * CELLS * BLOCK; }
    static constexpr size_t head_stride(int D, int cap) { return (size_t) (pad_to(cap, CELLS) / CELLS) * tile_bytes(D); }
    static constexpr size_t bytes(int HKV, int D, int cap) { return HKV * head_stride(D, cap); }                         // K or V of a layer
    static constexpr size_t row_bytes(int D) { return (size_t) D / 32 * BLOCK; }
    // place of (cell, dimension) inside a tile
    static constexpr size_t scale_at(int c, int j) { return (size_t) (j / 32) * 64 + c % CELLS * 2; }
    static constexpr size_t data_at(int D, int b) { return (size_t) D * 2 + (size_t) b * 512; }                          // the 512 bytes of dimensions 32 b ..
    struct Nibble { size_t byte; int shift; };
    static constexpr Nibble nibble_at(int D, int c, int j, bool is_v) {
        const int row = is_v ? j % 32 : c % CELLS, col = is_v ? c % CELLS : j % 32;
        return {data_at(D, j / 32) + (size_t) row * 16 + col / 2, col % 2 * 4};
    }

    /// A Q4_0 row of D values -> cell c of a KV head.  For loading a saved cache, and for tests; append() is the GPU version.
    static void put(uint8_t* head, int D, int c, const uint8_t* row, bool is_v) {
        uint8_t* t = head + (size_t) (c / CELLS) * tile_bytes(D);
        for (int j = 0; j < D; ++j) {
            const uint8_t* b = row + j / 32 * BLOCK; const Nibble n = nibble_at(D, c, j, is_v);
            if (j % 32 == 0) std::memcpy(t + scale_at(c, j), b, 2);
            const int code = b[2 + j % 16] >> (j % 32 / 16 * 4) & 15;
            t[n.byte] = (uint8_t) ((t[n.byte] & ~(15 << n.shift)) | ((code ^ 8) << n.shift));
        }
    }
    /// the inverse: cell c -> a Q4_0 row, byte for byte what was loaded
    static void get(const uint8_t* head, int D, int c, uint8_t* row, bool is_v) {
        const uint8_t* t = head + (size_t) (c / CELLS) * tile_bytes(D);
        std::memset(row, 0, row_bytes(D));
        for (int j = 0; j < D; ++j) {
            uint8_t* b = row + j / 32 * BLOCK; const Nibble n = nibble_at(D, c, j, is_v);
            if (j % 32 == 0) std::memcpy(b, t + scale_at(c, j), 2);
            b[2 + j % 16] |= (uint8_t) (((t[n.byte] >> n.shift & 15) ^ 8) << (j % 32 / 16 * 4));
        }
    }

    // ------------------------------------------------------------------------------------------------ operands
    /// scales of the 32 cells of a tile for dimensions 32 b ..
    template <bool Once> XE2_FN static es::simd<float, 32> scales(const uint8_t* tile, int b) {
        es::simd<uint32_t, 16> h = ld_run<16, Once>(tile + b * 64);
        return fp16_to_f32<32>(es::simd<uint16_t, 32>(h.template bit_cast_view<uint16_t>()));
    }
    /// 32 rows of 16 bytes.  K: a row is a cell, 8 of them are one operand of 32 dimensions.  V: a row is a dimension, 8 of them are one operand of 32 cells
    template <bool Once> XE2_FN static es::simd<uint32_t, 128> rows(const uint8_t* tile, int D, int b) { return ld_run<128, Once>(tile + data_at(D, b)); }
    template <Prefetch PF> XE2_FN static void fetch(const uint8_t* tile, int D, int b) { pf<PF, 16>(tile + b * 64); pf_run<PF, 512>(tile + data_at(D, b)); }
    template <Prefetch PF> XE2_FN static void fetch_codes(const uint8_t* tile, int D, int b) { pf_run<PF, 512>(tile + data_at(D, b)); }
    template <Prefetch PF, int D> XE2_FN static void fetch_scales(const uint8_t* tile) { pf_run<PF, 2 * D>(tile); }
    /// All scales of a tile, and the largest magnitude of each cell among them.  Two functions, so that a thread can ask for these scales, then for keys, and wait once.
    /// At least 2^-26: an fp16 number other than 0 is at least 2^-24, and the result must have an inverse and a logarithm.
    template <int D> XE2_FN static es::simd<uint32_t, D / 2> all_scales(const uint8_t* tile) { return ld_run<D / 2, false>(tile); }
    template <int D> XE2_FN static es::simd<float, 32> largest(es::simd<uint32_t, D / 2>& raw) {
        es::simd<uint16_t, 32> m((uint16_t) 0);
        urange<D / 32>([&](auto b) XE2_LAMBDA { es::simd<uint32_t, 16> r = es::simd<uint32_t, 16>(raw.template select<16, 1>(16 * b)) & 0x7FFF7FFFu; m = umax(m, es::simd<uint16_t, 32>(r.template bit_cast_view<uint16_t>())); });
        return vmax<32>(fp16_to_f32<32>(m), es::simd<float, 32>(0x1p-26f));
    }

    // ------------------------------------------------------------------------------------------------ writing
    /// threads of append(): each quantizes the K or V values of one tile, 32 dimensions
    static constexpr int append_threads(const KvAppendArgs& a) { return a.HKV * ((a.pos + a.M + CELLS - 1) / CELLS - a.pos / CELLS) * (a.D / 32) * 2; }
    /// Float rows -> cache.  d = -(value of largest magnitude, the first of equals) / 8, code = min(15, floor(x / d + 8.5)); a block whose values all lie below
    /// 1e-30 gets the scale 0 and the codes 8.  a.vmax is not used.  Cells of the tile that are not written keep their bytes.
    XE2_FN static void append(const KvAppendArgs& a, int id) {
        const int B = a.D / 32, t0 = a.pos / CELLS, nt = (a.pos + a.M + CELLS - 1) / CELLS - t0, is_v = id % 2, b = id / 2 % B, t = t0 + id / 2 / B % nt, g = id / 2 / B / nt;
        const int first = a.pos > CELLS * t ? a.pos : CELLS * t, end = a.pos + a.M, last = end < CELLS * t + CELLS ? end : CELLS * t + CELLS;
        uint8_t* tile = (is_v ? a.vc : a.kc) + (size_t) g * head_stride(a.D, a.cap) + (size_t) t * tile_bytes(a.D); uint8_t* o = tile + data_at(a.D, b);
        const float* src = (is_v ? a.v : a.k) + (size_t) g * a.D + b * 32;
        es::simd<uint32_t, 128> old;
        if (is_v) urange<2>([&](auto i) XE2_LAMBDA { old.template select<64, 1>(64 * i) = ld_shared<uint32_t, 64>(o + 256 * i); });
        for (int c0 = first; c0 < last; c0 += 8) {
            es::simd<float, 256> xs;                            // 8 cells are asked for before the first is needed
            urange<8>([&](auto i) XE2_LAMBDA { const int c = c0 + i < last ? c0 + i : c0; xs.template select<32, 1>(32 * i) = ld_cached<float, 32>(reinterpret_cast<const uint8_t*>(src + (size_t) (c - a.pos) * a.HKV * a.D)); });
            for (int i = 0; i < 8 && c0 + i < last; ++i) {
                es::simd<float, 32> x = xs.template select<32, 1>(32 * i); const int c = c0 + i;
                const float amax = es::hmax<float>(es::simd<float, 32>(es::abs(x)));
                float d = 0.0f, id1 = 0.0f;
                if (amax > 1e-30f) {
                    d = (first_is_negative(x, amax) ? -amax : amax) * -0.125f;
                    const float r = es::inv(es::simd<float, 1>(d))[0];
                    id1 = fma1(fma1(-d, r, 1.0f), r, r);        // one Newton step: 1 / d as a correctly rounded division gives it
                }
                es::simd<float, 32> y = es::simd<float, 32>(x * id1) + 8.5f;
                es::simd<int, 32> q = y;                        // y >= 0.5 - rounding, so cutting off is rounding down
                q.merge(es::simd<int, 32>(15), q > 15);
                es::simd<int, 32> qs = q ^ 8; es::simd<uint32_t, 32> s4 = qs.template bit_cast_view<uint32_t>();
                st_u16(tile + b * 64 + c % CELLS * 2, half_bits(d));
                if (!is_v) {                                    // 32 values -> 16 bytes
                    es::simd<uint32_t, 4> w(0u);
                    urange<8>([&](auto j) XE2_LAMBDA { w = w | (es::simd<uint32_t, 4>(s4.template select<4, 8>(j)) << (4 * j)); });
                    st<uint32_t, 4>(o + c % CELLS * 16, w);
                } else {                                        // one column: dword c / 8 of every row
                    const int sh = c % 8 * 4;
                    es::simd<uint32_t, 32> col = old.template select<32, 4>(c % CELLS / 8);
                    col = (col & ~(15u << sh)) | (s4 << sh);
                    old.template select<32, 4>(c % CELLS / 8) = col;
                }
            }
        }
        if (is_v) urange<2>([&](auto i) XE2_LAMBDA { st<uint32_t, 64>(o + 256 * i, es::simd<uint32_t, 64>(old.template select<64, 1>(64 * i))); });
    }
    /// fp16 bits of a float, ties to even, from integer steps: small scales become subnormal fp16 numbers instead of 0
    XE2_FN static uint16_t half_bits(float d) {
        es::simd<float, 1> df(d); es::simd<uint32_t, 1> bits = df.template bit_cast_view<uint32_t>();
        const uint32_t all = bits[0], f = all & 0x7FFFFFFFu; const int e = (int) (f >> 23) - 112;
        const uint32_t m = (f & 0x7FFFFFu) | 0x800000u, sh = e >= 1 ? 13u : (uint32_t) (14 - e > 25 ? 25 : 14 - e);
        const uint32_t r = (m >> sh) + ((((m >> (sh - 1)) & 1u) != 0u) && (((m & ((1u << (sh - 1)) - 1u)) | ((m >> sh) & 1u)) != 0u) ? 1u : 0u);
        return (uint16_t) ((all >> 16 & 0x8000u) | (f == 0u ? 0u : e >= 1 ? ((uint32_t) (e - 1) << 10) + r : r));
    }
};

}  // namespace strata::xe2
