// src/kernels/cpu/q4s_avx2.cpp - the AVX2 + FMA + F16C tier of the Q4S (.strata S_K) expert rows of the CPU pool (q4s_cpu_kern.hpp).
//
// The only Q4S file compiled with -mavx2 -mfma -mf16c (/arch:AVX2 on MSVC, clang-cl and icx; cmake/backends/cpu.cmake), so it holds
// nothing but the two kernels (#795): internal linkage for every helper, no STL, no shared inline function (the superblock geometry
// comes in as arguments), no static initialiser.  q4s_cpu.cpp calls them only after cpu_avx2_ok().
//
// Arithmetic: q4_moe_cpu.cpp's scalar dot_row bit for bit (q4s_layout_cpu_test): the same per-superblock FMA chain in the same order
// and the same 0-ULP butterfly reduction; contraction is off for this file, so every multiply-add is the one written.
#include "q4s_cpu_kern.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu::q4s {

namespace {
#include "q4s_unpack.inl"

static float q4s_reduce_avx2(const __m256* v) {
    const __m256 v16_lo = _mm256_add_ps(v[0], v[2]);
    const __m256 v16_hi = _mm256_add_ps(v[1], v[3]);
    const __m256 v8 = _mm256_add_ps(v16_lo, v16_hi);
    const __m128 v4 = _mm_add_ps(_mm256_castps256_ps128(v8), _mm256_extractf128_ps(v8, 1));
    const __m128 v2 = _mm_add_ps(v4, _mm_movehl_ps(v4, v4));
    const __m128 v1 = _mm_add_ss(v2, _mm_shuffle_ps(v2, v2, 1));
    return _mm_cvtss_f32(v1);
}

// Codes 1, 2, 3, 7 and 8 without the int32 buffer: q4s_group<Code> puts weights j of lanes 8 g .. 8 g + 7 into q[j], the same integers as
// q4s_unpack_sb_transposed.

// Eight lanes of eight signed bytes (a: lanes 0-3, b: lanes 4-7), sign-extended.
static inline void q4s_group_bytes(__m256i a, __m256i b, __m256i q[8]) {
    const __m256 fa = _mm256_castsi256_ps(a), fb = _mm256_castsi256_ps(b);
    const __m256i lo = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(fa, fb, 0x88)), 0xD8);
    const __m256i hi = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(fa, fb, 0xDD)), 0xD8);
    q[0] = _mm256_srai_epi32(_mm256_slli_epi32(lo, 24), 24);
    q[1] = _mm256_srai_epi32(_mm256_slli_epi32(lo, 16), 24);
    q[2] = _mm256_srai_epi32(_mm256_slli_epi32(lo, 8), 24);
    q[3] = _mm256_srai_epi32(lo, 24);
    q[4] = _mm256_srai_epi32(_mm256_slli_epi32(hi, 24), 24);
    q[5] = _mm256_srai_epi32(_mm256_slli_epi32(hi, 16), 24);
    q[6] = _mm256_srai_epi32(_mm256_slli_epi32(hi, 8), 24);
    q[7] = _mm256_srai_epi32(hi, 24);
}

// Code 7: four lanes of codebook magnitudes with bit j of the lane's sign byte negating weight j.
static inline __m256i q4s_e8p_lanes4(const uint8_t* p, const uint8_t* book) {
    const __m256i pair = _mm256_cvtepu16_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
    const __m256i mag = _mm256_i64gather_epi64(reinterpret_cast<const long long*>(book),
                                               _mm256_and_si256(pair, _mm256_set1_epi64x(255)), 8);
    const __m256i sign = _mm256_shuffle_epi8(pair, _mm256_setr_epi8(1, 1, 1, 1, 1, 1, 1, 1, 9, 9, 9, 9, 9, 9, 9, 9,
                                                                     1, 1, 1, 1, 1, 1, 1, 1, 9, 9, 9, 9, 9, 9, 9, 9));
    const __m256i bit = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ull));
    const __m256i neg = _mm256_cmpeq_epi8(_mm256_and_si256(sign, bit), bit);
    return _mm256_sub_epi8(_mm256_xor_si256(mag, neg), neg);
}

template <int Code>
static inline void q4s_group(const uint8_t* pl, int g, const uint8_t* book, __m256i q[8]);

template <>
inline void q4s_group<2>(const uint8_t* pl, int g, const uint8_t*, __m256i q[8]) {
    const __m256i u = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pl + 16 * g)));
    const __m256i m3 = _mm256_set1_epi32(3);
    for (int j = 0; j < 8; ++j) q[j] = _mm256_and_si256(_mm256_srli_epi32(u, 2 * j), m3);
}

template <>
inline void q4s_group<3>(const uint8_t* pl, int g, const uint8_t*, __m256i q[8]) {
    const __m256i u = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pl + 16 * g)));
    // bit j of a lane's high byte is the third bit of weight j
    const __m256i hi = _mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(pl + 64 + 8 * g))), 2);
    const __m256i m3 = _mm256_set1_epi32(3), m4 = _mm256_set1_epi32(4);
    for (int j = 0; j < 8; ++j)
        q[j] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(u, 2 * j), m3), _mm256_and_si256(_mm256_srli_epi32(hi, j), m4));
}

template <>
inline void q4s_group<7>(const uint8_t* pl, int g, const uint8_t* book, __m256i q[8]) {
    q4s_group_bytes(q4s_e8p_lanes4(pl + 16 * g, book), q4s_e8p_lanes4(pl + 16 * g + 8, book), q);
}

template <>
inline void q4s_group<8>(const uint8_t* pl, int g, const uint8_t*, __m256i q[8]) {
    const __m256i* p = reinterpret_cast<const __m256i*>(pl + 64 * g);
    q4s_group_bytes(_mm256_loadu_si256(p), _mm256_loadu_si256(p + 1), q);
}

// The FMA chain, the scales and the reduction of the general path below, one group of eight lanes at a time.
template <int Code>
static void dot_direct(int sbb, float half, const uint8_t* wbase, int r0, int r1, int nsb, const float* const* x, int nt,
                       const strata::q4lite::cpu::Rdna23Tables& tab, const uint8_t* book, float* out, int stride, int base) {
    if (nt > 8) {   // 16 activations in one pass measured slower than 8 + 8
        dot_direct<Code>(sbb, half, wbase, r0, r1, nsb, x, 8, tab, book, out, stride, base);
        x += 8, out += static_cast<size_t>(8) * stride, nt -= 8;
    }
    const __m256 vhalf = _mm256_set1_ps(half);
    __m256 acc[8][4];
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = wbase + static_cast<size_t>(r) * nsb * sbb;
        for (int t = 0; t < nt; ++t)
            for (int g = 0; g < 4; ++g) acc[t][g] = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + static_cast<size_t>(sb) * sbb;
            const float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(blk[0] | blk[1] << 8)));
            const uint8_t* pl = blk + 6;
            alignas(32) uint8_t trits[264];
            if constexpr (Code == 1) {   // five trits per byte; the next store overwrites the three spare bytes
                for (int k = 0; k < 52; ++k)
                    _mm_storel_epi64(reinterpret_cast<__m128i*>(trits + 5 * k), _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&tab.s15_u64[pl[k]])));
                pl = trits;
            }
            for (int g = 0; g < 4; ++g) {
                __m256i q[8];
                q4s_group<Code == 1 ? 8 : Code>(pl, g, book, q);
                __m256 w[8];
                for (int j = 0; j < 8; ++j) {
                    w[j] = _mm256_cvtepi32_ps(q[j]);
                    if constexpr (Code == 2 || Code == 3) w[j] = _mm256_sub_ps(w[j], vhalf);
                }
                const __m256 scale = _mm256_set1_ps(d * tab.div255[blk[2 + g]]);
                for (int t = 0; t < nt; ++t) {
                    const float* xt = x[t] + sb * 256 + g * 8;
                    __m256 y = _mm256_setzero_ps();
                    for (int j = 0; j < 8; ++j) y = _mm256_fmadd_ps(w[j], _mm256_load_ps(xt + j * 32), y);
                    acc[t][g] = _mm256_fmadd_ps(scale, y, acc[t][g]);
                }
            }
        }
        for (int t = 0; t < nt; ++t) out[static_cast<size_t>(t) * stride + (r - base)] = q4s_reduce_avx2(acc[t]);
    }
}

// For one or two activations, unpack eight adjacent lanes directly into
// registers. Lane l owns weights [8*l, 8*l+8) in the scalar reference.
// Keep the eight FMAs, per-group scales and final butterfly in that order.
template <int Code, int NT>
static void dot_short(const uint8_t* wbase, int r0, int r1, int nsb, const float* const* x,
                      const strata::q4lite::cpu::Rdna23Tables& tab, const uint8_t* book, float* out, int stride,
                      int base) {
    constexpr int sb = Code == 3 ? 102 : Code == 4 ? 134 : Code == 5 ? 166 : 70;
    constexpr int bits = Code == 3 ? 2 : 4;
    constexpr float half = Code == 3 ? 3.5f : Code == 4 ? 7.5f : 15.5f;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = wbase + size_t(r) * nsb * sb;
        __m256 acc[NT][4]{};
        for (int k = 0; k < nsb; ++k) {
            const uint8_t* block = row + k * sb;
            const auto* p = block + 6;
            const auto dh = _mm_cvtsi32_si128(block[0] | block[1] << 8);
            const float d = _mm_cvtss_f32(_mm_cvtph_ps(dh));
            for (int g = 0; g < 4; ++g) {
                __m256i lo, hi, low4, high4;
                if constexpr (Code == 3 || Code == 7) {
                    const auto words = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + g * 16));
                    lo = _mm256_cvtepu16_epi32(words);
                } else {
                    lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + g * 32));
                }
                if constexpr (Code == 3 || Code == 5) {
                    const auto* h = p + bits * 32 + g * 8;
                    hi = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(h)));
                }
                if constexpr (Code == 7) {
                    // E8P has a codebook index and a sign mask per eight values.
                    const auto ids = _mm256_and_si256(lo, _mm256_set1_epi32(255));
                    low4 = _mm256_i32gather_epi32(reinterpret_cast<const int*>(book), ids, 8);
                    high4 = _mm256_i32gather_epi32(reinterpret_cast<const int*>(book + 4), ids, 8);
                }
                const __m256 scale = _mm256_set1_ps(d * tab.div255[block[2 + g]]);
                __m256 y[NT]{};
#if defined(__clang__)
#pragma unroll
#endif
                for (int j = 0; j < 8; ++j) {
                    __m256 q;
                    if constexpr (Code == 7) {
                        const auto m = _mm256_and_si256(_mm256_srli_epi32(j < 4 ? low4 : high4, 8 * (j % 4)),
                                                        _mm256_set1_epi32(255));
                        // Bit j of the sign byte becomes bit 31. A zero control would
                        // clear a positive magnitude in vpsignd, so set the low bit.
                        const auto sign = _mm256_slli_epi32(lo, 23 - j);
                        q = _mm256_cvtepi32_ps(_mm256_sign_epi32(m, _mm256_or_si256(sign, _mm256_set1_epi32(1))));
                    } else {
                        auto v = _mm256_and_si256(_mm256_srli_epi32(lo, bits * j), _mm256_set1_epi32((1 << bits) - 1));
                        if constexpr (Code != 4) {
                            const auto top = _mm256_and_si256(_mm256_srli_epi32(_mm256_slli_epi32(hi, bits), j),
                                                              _mm256_set1_epi32(1 << bits));
                            v = _mm256_or_si256(v, top);
                        }
                        q = _mm256_sub_ps(_mm256_cvtepi32_ps(v), _mm256_set1_ps(half));
                    }
#if defined(__clang__)
#pragma unroll
#endif
                    for (int t = 0; t < NT; ++t)
                        y[t] = _mm256_fmadd_ps(q, _mm256_load_ps(x[t] + k * 256 + j * 32 + g * 8), y[t]);
                }
#if defined(__clang__)
#pragma unroll
#endif
                for (int t = 0; t < NT; ++t)
                    acc[t][g] = _mm256_fmadd_ps(scale, y[t], acc[t][g]);
            }
        }
        for (int t = 0; t < NT; ++t)
            out[size_t(t) * stride + (r - base)] = q4s_reduce_avx2(acc[t]);
    }
}
}  // namespace

void avx2_transpose_vec(const float* src, int K, float* dst) {
    const int nsb = K >> 8;
    for (int sb = 0; sb < nsb; ++sb) {
        const float* s = src + sb * 256;
        float* d = dst + sb * 256;
        for (int b = 0; b < 4; ++b) {
            const float* p = s + b * 64;
            __m256 r0 = _mm256_loadu_ps(p + 0);
            __m256 r1 = _mm256_loadu_ps(p + 8);
            __m256 r2 = _mm256_loadu_ps(p + 16);
            __m256 r3 = _mm256_loadu_ps(p + 24);
            __m256 r4 = _mm256_loadu_ps(p + 32);
            __m256 r5 = _mm256_loadu_ps(p + 40);
            __m256 r6 = _mm256_loadu_ps(p + 48);
            __m256 r7 = _mm256_loadu_ps(p + 56);
            __m256 t0 = _mm256_unpacklo_ps(r0, r1);
            __m256 t1 = _mm256_unpackhi_ps(r0, r1);
            __m256 t2 = _mm256_unpacklo_ps(r2, r3);
            __m256 t3 = _mm256_unpackhi_ps(r2, r3);
            __m256 t4 = _mm256_unpacklo_ps(r4, r5);
            __m256 t5 = _mm256_unpackhi_ps(r4, r5);
            __m256 t6 = _mm256_unpacklo_ps(r6, r7);
            __m256 t7 = _mm256_unpackhi_ps(r6, r7);
            __m256 u0 = _mm256_shuffle_ps(t0, t2, 0x44);
            __m256 u1 = _mm256_shuffle_ps(t0, t2, 0xEE);
            __m256 u2 = _mm256_shuffle_ps(t1, t3, 0x44);
            __m256 u3 = _mm256_shuffle_ps(t1, t3, 0xEE);
            __m256 u4 = _mm256_shuffle_ps(t4, t6, 0x44);
            __m256 u5 = _mm256_shuffle_ps(t4, t6, 0xEE);
            __m256 u6 = _mm256_shuffle_ps(t5, t7, 0x44);
            __m256 u7 = _mm256_shuffle_ps(t5, t7, 0xEE);
            _mm256_store_ps(d + 0 * 32 + b * 8, _mm256_permute2f128_ps(u0, u4, 0x20));
            _mm256_store_ps(d + 1 * 32 + b * 8, _mm256_permute2f128_ps(u1, u5, 0x20));
            _mm256_store_ps(d + 2 * 32 + b * 8, _mm256_permute2f128_ps(u2, u6, 0x20));
            _mm256_store_ps(d + 3 * 32 + b * 8, _mm256_permute2f128_ps(u3, u7, 0x20));
            _mm256_store_ps(d + 4 * 32 + b * 8, _mm256_permute2f128_ps(u0, u4, 0x31));
            _mm256_store_ps(d + 5 * 32 + b * 8, _mm256_permute2f128_ps(u1, u5, 0x31));
            _mm256_store_ps(d + 6 * 32 + b * 8, _mm256_permute2f128_ps(u2, u6, 0x31));
            _mm256_store_ps(d + 7 * 32 + b * 8, _mm256_permute2f128_ps(u3, u7, 0x31));
        }
    }
}

void avx2_dot_rows(int code, int sbb, float half, const uint8_t* wbase, int r0, int r1, int nsb, const float* const* x_t_ptrs,
                   int nt, const strata::q4lite::cpu::Rdna23Tables& tab, const uint8_t* e8p, float* out_base, int out_stride,
                   int out_row_base, bool short_rows) {
    if (short_rows && (nt == 1 || nt == 2)) {
        auto run = [&]<int Code>() {
            if (nt == 1) dot_short<Code, 1>(wbase, r0, r1, nsb, x_t_ptrs, tab, e8p, out_base, out_stride, out_row_base);
            else dot_short<Code, 2>(wbase, r0, r1, nsb, x_t_ptrs, tab, e8p, out_base, out_stride, out_row_base);
        };
        switch (code) {
        case 3:
            return run.template operator()<3>();
        case 4:
            return run.template operator()<4>();
        case 5:
            return run.template operator()<5>();
        case 7:
            return run.template operator()<7>();
        }
    }
    switch (code) {
    case 1: return dot_direct<1>(sbb, half, wbase, r0, r1, nsb, x_t_ptrs, nt, tab, e8p, out_base, out_stride, out_row_base);
    case 2: return dot_direct<2>(sbb, half, wbase, r0, r1, nsb, x_t_ptrs, nt, tab, e8p, out_base, out_stride, out_row_base);
    case 3: return dot_direct<3>(sbb, half, wbase, r0, r1, nsb, x_t_ptrs, nt, tab, e8p, out_base, out_stride, out_row_base);
    case 7: return dot_direct<7>(sbb, half, wbase, r0, r1, nsb, x_t_ptrs, nt, tab, e8p, out_base, out_stride, out_row_base);
    case 8: return dot_direct<8>(sbb, half, wbase, r0, r1, nsb, x_t_ptrs, nt, tab, e8p, out_base, out_stride, out_row_base);
    default: break;   // 4, 5 and 6 below
    }
    const size_t row_bytes = static_cast<size_t>(nsb) * static_cast<size_t>(sbb);
    const bool has_half = (half != 0.0f);
    const __m256 vhalf = _mm256_set1_ps(half);

    alignas(32) int32_t qt[8][32];
    __m256 acc[16][4];

    // SIMD unpack for the three codes the Qwen4 native pack actually uses (4, 5, 6 - see native_experts.txt:
    // gu codes {4,5,6}, dn codes {4,5,6,8}).  Produces the SAME integers as q4s_unpack_sb_transposed, so the
    // cvt + FMA chain below is untouched and 0-ULP parity with the scalar reference holds; only the
    // byte->nibble extraction moves from ~20 scalar ops per lane to ~2 vector ops per 8 lanes.
    const __m256i m15 = _mm256_set1_epi32(15);

    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = wbase + static_cast<size_t>(r) * row_bytes;
        for (int t = 0; t < nt; ++t) {
            acc[t][0] = _mm256_setzero_ps();
            acc[t][1] = _mm256_setzero_ps();
            acc[t][2] = _mm256_setzero_ps();
            acc[t][3] = _mm256_setzero_ps();
        }
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + static_cast<size_t>(sb) * static_cast<size_t>(sbb);
            const uint16_t dh = static_cast<uint16_t>(blk[0] | (blk[1] << 8));
            const float D = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(dh))));
            const __m256 eff[4] = {
                _mm256_set1_ps(D * tab.div255[blk[2]]),
                _mm256_set1_ps(D * tab.div255[blk[3]]),
                _mm256_set1_ps(D * tab.div255[blk[4]]),
                _mm256_set1_ps(D * tab.div255[blk[5]]),
            };
            const uint8_t* pl = blk + 6;
            if (code == 4 || code == 5 || code == 6) {
                // 4 chunks of 8 lanes; lane w of chunk c is superblock lane l = 8c + w.
                // u holds the 8 little-endian u32 words of the low payload: word w = p[0..3] of lane w,
                // so nibble j of p is (u >> 4j) & 15 - exactly the scalar extraction, vectorised.
                for (int c = 0; c < 4; ++c) {
                    const int l0 = 8 * c;
                    const __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + 4 * l0));
                    if (code == 4) {
                        for (int j = 0; j < 8; ++j)
                            _mm256_store_si256(reinterpret_cast<__m256i*>(&qt[j][l0]),
                                               _mm256_and_si256(_mm256_srli_epi32(u, 4 * j), m15));
                    } else if (code == 5) {
                        // one high byte per lane: bit j of it is the 5th bit of lane value j
                        const __m256i hi = _mm256_cvtepu8_epi32(
                            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(pl + 128 + l0)));
                        const __m256i m1 = _mm256_set1_epi32(1);
                        for (int j = 0; j < 8; ++j) {
                            const __m256i v = _mm256_and_si256(_mm256_srli_epi32(u, 4 * j), m15);
                            const __m256i hb = _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(hi, j), m1), 4);
                            _mm256_store_si256(reinterpret_cast<__m256i*>(&qt[j][l0]), _mm256_or_si256(v, hb));
                        }
                    } else {
                        // two high bytes per lane (h0 for j<4, h1 for j>=4), two bits each
                        const __m128i w = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pl + 128 + 2 * l0));
                        const __m256i h0 = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(
                            w, _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1)));
                        const __m256i h1 = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(
                            w, _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1)));
                        const __m256i m3 = _mm256_set1_epi32(3);
                        for (int j = 0; j < 4; ++j) {
                            const __m256i v = _mm256_and_si256(_mm256_srli_epi32(u, 4 * j), m15);
                            const __m256i hb = _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h0, 2 * j), m3), 4);
                            _mm256_store_si256(reinterpret_cast<__m256i*>(&qt[j][l0]), _mm256_or_si256(v, hb));
                        }
                        for (int k = 0; k < 4; ++k) {
                            const __m256i v = _mm256_and_si256(_mm256_srli_epi32(u, 16 + 4 * k), m15);
                            const __m256i hb = _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h1, 2 * k), m3), 4);
                            _mm256_store_si256(reinterpret_cast<__m256i*>(&qt[4 + k][l0]), _mm256_or_si256(v, hb));
                        }
                    }
                }
            } else {
                q4s_unpack_sb_transposed(code, pl, tab, e8p, qt);
            }

            __m256 qf[4][8];
            for (int g = 0; g < 4; ++g) {
                for (int j = 0; j < 8; ++j) {
                    __m256 v = _mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(&qt[j][g * 8])));
                    if (has_half) v = _mm256_sub_ps(v, vhalf);
                    qf[g][j] = v;
                }
            }
            const int sb_off = sb * 256;
            for (int t = 0; t < nt; ++t) {
                const float* xt = x_t_ptrs[t] + sb_off;
                for (int g = 0; g < 4; ++g) {
                    __m256 s = _mm256_setzero_ps();
                    s = _mm256_fmadd_ps(qf[g][0], _mm256_load_ps(xt + 0 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][1], _mm256_load_ps(xt + 1 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][2], _mm256_load_ps(xt + 2 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][3], _mm256_load_ps(xt + 3 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][4], _mm256_load_ps(xt + 4 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][5], _mm256_load_ps(xt + 5 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][6], _mm256_load_ps(xt + 6 * 32 + g * 8), s);
                    s = _mm256_fmadd_ps(qf[g][7], _mm256_load_ps(xt + 7 * 32 + g * 8), s);
                    acc[t][g] = _mm256_fmadd_ps(eff[g], s, acc[t][g]);
                }
            }
        }
        for (int t = 0; t < nt; ++t) {
            out_base[static_cast<size_t>(t) * out_stride + (r - out_row_base)] = q4s_reduce_avx2(acc[t]);
        }
    }
}

}  // namespace strata::kernels::cpu::q4s
