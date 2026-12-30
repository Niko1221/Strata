// SPDX-License-Identifier: MIT
// xe2_kv_q5_0.hpp - Q5_0 cells of a KV cache on Xe2 (bmg-g21, bmg-g31): where the bits lie, how they become int8 matrix operands, and the writer.
//
// Q5_0 block, 32 values in 22 bytes: fp16 scale d, 4 bytes of fifth bits, 16 bytes of low nibbles (values 0-15 in the low halves of the bytes, 16-31 in the
//   high ones).  Value = d * (code - 16), code 0..31.  d has a sign: it is the value of largest magnitude divided by -16, so that value gets code 0.
//
// Tile: 32 cells x D dimensions of one KV head, 22 * D bytes, exactly the size of Q5_0.  First the scales, fp16 [D / 32][32 cells], then 640 bytes of codes per
//   32 dimensions: two halves of 5 registers.  A half holds 16 rows x 32 columns; for keys a row is a cell and a column a dimension, for values a row is a
//   dimension and a column a cell.  So one DPAS row of 32 int8 values is a cell of keys, or one dimension of 32 cells of values.
//
// Half: registers X0..X3 and Y.  Codes are stored as 5-bit two's complement, v = code - 16.  With i = 0..3 and one byte per column:
//   X_i bits 3-7 = v of rows 2i, 2i + 1                       X_i bits 0-2 = upper 3 bits of v of rows 8 + 2i, 9 + 2i
//   Y   bits 3-4, 1-2, 5-6 = lower 2 bits of v of rows 8 + 2i, 9 + 2i for i = 0, 1, 2; for i = 3: bit 7 of this byte and bit 0 of the next byte of the same dword
//   An operand is 8 v, a signed byte whose low 3 bits are 0.  Rows 0-7 need one mask per register.  Rows 8-15 need a shift of X, a shift of Y (none for i = 0),
//   a select and a mask.  That is 19 operations for 8 registers; plain nibbles and a bit plane need 28.  The factor 8 goes into the scales.
#pragma once
#include "xe2_kv_ops.hpp"

namespace strata::xe2 {

struct KvQ5_0 {
    static constexpr int CELLS = 32;                          // cells of a tile
    static constexpr int SCALES = 64, CODES = 640;            // bytes per 32 cells x 32 dimensions
    static constexpr float UNIT = 0.125f;                     // what 1 in a matrix operand stands for, in steps of the scale
    static constexpr uint32_t STEP = 8;                       // operands are multiples of this
    static constexpr int ROW_BLOCK = 22;                      // bytes of a Q5_0 block

    // ------------------------------------------------ sizes and places (plain C++)
    static constexpr size_t row_bytes(int D) { return (size_t) D / 32 * ROW_BLOCK; }
    static constexpr size_t tile_bytes(int D) { return (size_t) D / 32 * (SCALES + CODES); }
    static constexpr size_t head_stride(int D, int cap) { return (size_t) (pad_to(cap, CELLS) / CELLS) * tile_bytes(D); }         // one KV head with room for cap cells
    static constexpr size_t bytes(int HKV, int D, int cap) { return HKV * head_stride(D, cap); }                                  // keys, or values, of a layer
    static constexpr size_t scales_at(int b) { return (size_t) b * SCALES; }                                                      // of dimensions 32 b .. in a tile
    static constexpr size_t codes_at(int D, int b) { return (size_t) D / 32 * SCALES + (size_t) b * CODES; }

    /// code (0..31) of row r, column c of the 640 bytes at p
    static void put_code(uint8_t* p, int r, int c, unsigned code) {
        uint8_t* h = p + r / 16 * 320; const int m = r % 16 / 2, i = m % 4, at = r % 2 * 32 + c; const unsigned v = code ^ 16u; uint8_t &x = h[i * 64 + at], &y = h[256 + at];
        if (m < 4) { x = (uint8_t) ((x & 0x07u) | v << 3); return; }
        x = (uint8_t) ((x & 0xF8u) | v >> 2);
        if (i < 3) { const int s = i == 0 ? 3 : i == 1 ? 1 : 5; y = (uint8_t) ((y & ~(3u << s)) | (v & 3u) << s); return; }
        uint8_t& n = h[256 + at / 4 * 4 + (at + 1) % 4];
        y = (uint8_t) ((y & 0x7Fu) | (v & 1u) << 7); n = (uint8_t) ((n & 0xFEu) | (v >> 1 & 1u));
    }
    static unsigned get_code(const uint8_t* p, int r, int c) {
        const uint8_t* h = p + r / 16 * 320; const int m = r % 16 / 2, i = m % 4, at = r % 2 * 32 + c; const unsigned x = h[i * 64 + at], y = h[256 + at];
        if (m < 4) return x >> 3 ^ 16u;
        const unsigned lo = i < 3 ? y >> (i == 0 ? 3 : i == 1 ? 1 : 5) & 3u : (y >> 7) | (h[256 + at / 4 * 4 + (at + 1) % 4] & 1u) << 1;
        return ((x & 7u) << 2 | lo) ^ 16u;
    }
    /// Q5_0 row of D values -> cell c of a KV head, and back.  Nothing is lost.  For tests and for loading a saved cache; append is the GPU version for floats.
    static void put(uint8_t* head, int D, int c, const uint8_t* row, bool is_v) {
        uint8_t* t = head + (size_t) (c / CELLS) * tile_bytes(D); const int cell = c % CELLS;
        for (int j = 0; j < D; ++j) {
            const uint8_t* b = row + j / 32 * ROW_BLOCK; const int l = j % 32;
            if (l == 0) std::memcpy(t + scales_at(j / 32) + cell * 2, b, 2);
            const unsigned code = (b[6 + l % 16] >> (l / 16 * 4) & 15u) | (b[2 + l / 8] >> (l % 8) & 1u) << 4;
            put_code(t + codes_at(D, j / 32), is_v ? l : cell, is_v ? cell : l, code);
        }
    }
    static void get(const uint8_t* head, int D, int c, uint8_t* row, bool is_v) {
        const uint8_t* t = head + (size_t) (c / CELLS) * tile_bytes(D); const int cell = c % CELLS;
        std::memset(row, 0, row_bytes(D));
        for (int j = 0; j < D; ++j) {
            uint8_t* b = row + j / 32 * ROW_BLOCK; const int l = j % 32;
            if (l == 0) std::memcpy(b, t + scales_at(j / 32) + cell * 2, 2);
            const unsigned code = get_code(t + codes_at(D, j / 32), is_v ? l : cell, is_v ? cell : l);
            b[6 + l % 16] |= (uint8_t) ((code & 15u) << (l / 16 * 4)); b[2 + l / 8] |= (uint8_t) ((code >> 4) << (l % 8));
        }
    }

    // ------------------------------------------------ what the attention kernel asks for.  Scales: the fp16 bits of 32 cells; Codes: 32 rows x 32 columns
    using Scales = es::simd<uint32_t, SCALES / 4>;
    using Codes = es::simd<uint32_t, CODES / 4>;
    XE2_FN static es::simd<float, 32> to_float(Scales d) { return fp16_to_f32<32>(es::simd<uint16_t, 32>(d.template bit_cast_view<uint16_t>())); }
    /// the signs of the scales as bytes [2][32 columns]: 0xF8 where negative
    XE2_FN static es::simd<uint32_t, 16> negative(Scales d) {
        es::simd<uint32_t, 16> m;
        es::simd<int8_t, 32> b = es::simd<int16_t, 32>(es::simd<int16_t, 32>(d.template bit_cast_view<int16_t>()) >> 15);
        m.template bit_cast_view<int8_t>().template select<32, 1>(0) = b; m.template bit_cast_view<int8_t>().template select<32, 1>(32) = b;
        return es::simd<uint32_t, 16>(m & 0xF8F8F8F8u);
    }
    /// rows 16 H .. 16 H + 15 as int8, 8 times the value
    template <int H> XE2_FN static es::simd<int8_t, 512> operand(Codes& r) {
        es::simd<uint32_t, 128> w = expand(r.template select<80, 1>(80 * H));
        return es::simd<int8_t, 512>(w.template bit_cast_view<int8_t>());
    }
    /// the same with m = negative(scales): -8 v - 8 instead of 8 v in the columns with a negative scale
    template <int H> XE2_FN static es::simd<int8_t, 512> operand(Codes& r, es::simd<uint32_t, 16> m) {
        es::simd<uint32_t, 128> w; es::simd<uint32_t, 64> hi, lo; es::simd<uint32_t, 80> h = r.template select<80, 1>(80 * H);
        parts(h, hi, lo);
        urange<4>([&](auto i) XE2_LAMBDA {
            w.template select<16, 1>(16 * i) = mask_flip<16>(h.template select<16, 1>(16 * i), 0xF8F8F8F8u, m);
            w.template select<16, 1>(64 + 16 * i) = mask_flip<16>(pick_bits<16>(0xE0E0E0E0u, hi.template select<16, 1>(16 * i), lo.template select<16, 1>(16 * i)), 0xF8F8F8F8u, m);
        });
        return es::simd<int8_t, 512>(w.template bit_cast_view<int8_t>());
    }
    /// rows 8-15 of a half: their upper 3 and lower 2 bits in place, with other bits around them
    XE2_FN static void parts(es::simd<uint32_t, 80> h, es::simd<uint32_t, 64>& hi, es::simd<uint32_t, 64>& lo) {
        es::simd<uint32_t, 64> x = h.template select<64, 1>(0); es::simd<uint32_t, 16> y = h.template select<16, 1>(64);
        hi = x << 5;
        lo.template select<16, 1>(0) = y; lo.template select<16, 1>(16) = y << 2; lo.template select<16, 1>(32) = y >> 2; lo.template select<16, 1>(48) = rotate_right<16>(y, 4);
    }
    XE2_FN static es::simd<uint32_t, 128> expand(es::simd<uint32_t, 80> h) {
        es::simd<uint32_t, 128> w; es::simd<uint32_t, 64> x = h.template select<64, 1>(0), hi, lo;
        parts(h, hi, lo);
        w.template select<64, 1>(0) = es::simd<uint32_t, 64>(x & 0xF8F8F8F8u);
        w.template select<64, 1>(64) = es::simd<uint32_t, 64>(pick_bits<64>(0xE0E0E0E0u, hi, lo) & 0xF8F8F8F8u);
        return w;
    }
    XE2_FN static es::simd<uint32_t, 80> pack(es::simd<uint32_t, 128> w) {
        es::simd<uint32_t, 80> h; es::simd<uint32_t, 64> first = w.template select<64, 1>(0), hi = w.template select<64, 1>(64), lo = hi & 0x18181818u;
        h.template select<64, 1>(0) = es::simd<uint32_t, 64>(first & 0xF8F8F8F8u) | es::simd<uint32_t, 64>(es::simd<uint32_t, 64>(hi >> 5) & 0x07070707u);
        es::simd<uint32_t, 16> y0 = lo.template select<16, 1>(0), y1 = lo.template select<16, 1>(16), y2 = lo.template select<16, 1>(32), y3 = lo.template select<16, 1>(48);
        h.template select<16, 1>(64) = es::simd<uint32_t, 16>(y0 | es::simd<uint32_t, 16>(y1 >> 2)) | es::simd<uint32_t, 16>(es::simd<uint32_t, 16>(y2 << 2) | rotate_right<16>(y3, 28));
        return h;
    }

    // ------------------------------------------------ writing new cells
    /// Launch append_threads(a) threads; each one owns 32 cells x 32 dimensions of keys or of values.  Cells it does not write keep their bits.  a.vmax is not used.
    static constexpr int append_threads(const KvAppendArgs& a) { return 2 * a.HKV * (a.D / 32) * ((a.pos + a.M + CELLS - 1) / CELLS - a.pos / CELLS); }
    XE2_FN static void append(const KvAppendArgs& a, int id) {
        const int t0 = a.pos / CELLS, nt = (a.pos + a.M + CELLS - 1) / CELLS - t0, blocks = a.D / 32;
        const int is_v = id % 2, b = id / 2 % blocks, u = id / 2 / blocks, g = u / nt, t = t0 + u % nt;
        const int lo = a.pos > CELLS * t ? a.pos : CELLS * t, end = a.pos + a.M, hi = end < CELLS * t + CELLS ? end : CELLS * t + CELLS;
        uint8_t* tile = (is_v ? a.vc : a.kc) + (size_t) g * head_stride(a.D, a.cap) + (size_t) t * tile_bytes(a.D);
        Scales sc = ld_shared<uint32_t, 16>(tile + scales_at(b));
        Codes codes = ld_shared_run<CODES / 4>(tile + codes_at(a.D, b));
        es::simd<uint32_t, 256> w;                            // int8 [32 rows][32 columns]
        urange<2>([&](auto h) XE2_LAMBDA { w.template select<128, 1>(128 * h) = expand(codes.template select<80, 1>(80 * h)); });
        for (int c = lo; c < hi; ++c) {
            es::simd<float, 32> x = ld_cached<float, 32>(reinterpret_cast<const uint8_t*>((is_v ? a.v : a.k) + ((size_t) (c - a.pos) * a.HKV + g) * a.D + b * 32));
            // the value of largest magnitude; if both signs reach it, the one that comes first
            const float amax = es::hmax<float>(es::simd<float, 32>(es::abs(x)));
            es::simd<int, 32> plus, minus, none(0);
            urange<32>([&](auto i) XE2_LAMBDA { plus.template select<1, 1>(i) = 32 - i; });
            minus = plus;
            plus.merge(none, x < es::simd<float, 32>(amax)); minus.merge(none, es::simd<float, 32>(-amax) < x);
            const float top = es::hmax<int>(plus) >= es::hmax<int>(minus) ? amax : -amax;
            es::simd<float, 1> d(top * -0.0625f), id1(0.0f);
            if (amax > 1e-30f) {                              // 1 / d; the second step makes it the correctly rounded one
                es::simd<float, 1> y = es::inv(d), rest = mul_add<1>(es::simd<float, 1>(d * -1.0f), y, es::simd<float, 1>(1.0f));
                id1 = mul_add<1>(y, rest, y);
            }
            es::simd<float, 32> f = x * (float) id1[0];
            es::simd<int, 32> q = es::simd<float, 32>(f + 16.5f);                                                 // 0 .. 32, towards zero
            q.merge(es::simd<int, 32>(31), es::simd<int, 32>(31) < q);
            es::simd<uint8_t, 32> v = es::simd<int, 32>((q << 3) ^ 128);                                          // 8 (code - 16)
            es::simd<uint32_t, 1> bits = d.template bit_cast_view<uint32_t>();
            sc.template bit_cast_view<uint16_t>().template select<1, 1>(c % CELLS) = (uint16_t) bits_to_fp16((uint32_t) bits[0]);
            if (is_v) w.template bit_cast_view<uint8_t>().template select<32, 32>(c % CELLS) = v;
            else w.template bit_cast_view<uint8_t>().template select<32, 1>(c % CELLS * 32) = v;
        }
        urange<2>([&](auto h) XE2_LAMBDA { codes.template select<80, 1>(80 * h) = pack(w.template select<128, 1>(128 * h)); });
        st<uint32_t, 16>(tile + scales_at(b), sc);
        st_run<CODES / 4>(tile + codes_at(a.D, b), codes);
    }
};

}  // namespace strata::xe2
