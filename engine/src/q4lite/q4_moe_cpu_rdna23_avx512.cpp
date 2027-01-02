// src/q4lite/q4_moe_cpu_rdna23_avx512.cpp - the AVX-512 kernels of the STRATA_RDNA23 CPU expert pool (q4_moe_cpu_rdna23_kern.hpp).
//
// The only file of the pool compiled with -mavx512f/bw/dq/vl/vnni -mfma -mf16c (q4lite/CMakeLists.txt), so it holds only the kernels (#795): a
// function compiled for AVX-512 may use it anywhere in its body, and an inline function or template instance of a shared header compiled here is a
// COMDAT the linker may pick for every caller in the program.  So: internal linkage for every helper, the three entry points below, no STL, no
// shared inline function (half_to_float is q4_moe_cpu.cpp's out-of-line one; sb_bytes / kNorm128 are constants), no static initialiser.  The
// pool calls these only after rdna23_avx512_supported() (q4_moe_cpu_rdna23.cpp, baseline ISA).
//
// Arithmetic: q4_moe_cpu.cpp's scalar expert bit for bit (rdna23_cpu_moe_selftest); -ffp-contract=off keeps every multiply-add the one written.
#include "q4_moe_cpu_rdna23_kern.hpp"
#include "q4_moe_cpu.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

namespace strata::q4lite::cpu {

namespace {

// Transpose x[256] into x_T[8][32] so x_T[j][l] = x[8*l + j] (64-byte aligned dst).
inline void transpose_sb_256(const float* __restrict__ src, float* __restrict__ dst) {
    for (int b = 0; b < 4; ++b) {
        const float* p = src + b * 64;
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

        _mm256_store_ps(dst + 0 * 32 + b * 8, _mm256_permute2f128_ps(u0, u4, 0x20));
        _mm256_store_ps(dst + 1 * 32 + b * 8, _mm256_permute2f128_ps(u1, u5, 0x20));
        _mm256_store_ps(dst + 2 * 32 + b * 8, _mm256_permute2f128_ps(u2, u6, 0x20));
        _mm256_store_ps(dst + 3 * 32 + b * 8, _mm256_permute2f128_ps(u3, u7, 0x20));
        _mm256_store_ps(dst + 4 * 32 + b * 8, _mm256_permute2f128_ps(u0, u4, 0x31));
        _mm256_store_ps(dst + 5 * 32 + b * 8, _mm256_permute2f128_ps(u1, u5, 0x31));
        _mm256_store_ps(dst + 6 * 32 + b * 8, _mm256_permute2f128_ps(u2, u6, 0x31));
        _mm256_store_ps(dst + 7 * 32 + b * 8, _mm256_permute2f128_ps(u3, u7, 0x31));
    }
}

inline void transpose_vec(const float* src, int K, float* dst) {
    const int nsb = K >> 8;
    for (int sb = 0; sb < nsb; ++sb) transpose_sb_256(src + sb * 256, dst + sb * 256);
}

// 0-ULP butterfly reduction matching q4_moe.cu warp_sum (xor 16, 8, 4, 2, 1 for lane 0).
inline float warp_sum_avx512(__m512 lane_lo, __m512 lane_hi) {
    const __m512 v16 = _mm512_add_ps(lane_lo, lane_hi);
    const __m256 v8 = _mm256_add_ps(_mm512_castps512_ps256(v16), _mm512_extractf32x8_ps(v16, 1));
    const __m128 v4 = _mm_add_ps(_mm256_castps256_ps128(v8), _mm256_extractf128_ps(v8, 1));
    const __m128 v2 = _mm_add_ps(v4, _mm_movehl_ps(v4, v4));
    const __m128 v1 = _mm_add_ss(v2, _mm_shuffle_ps(v2, v2, 1));
    return _mm_cvtss_f32(v1);
}

inline void load_eff(const uint8_t* blk, const float* div255_tab, __m512& eff_lo, __m512& eff_hi) {
    const uint16_t h = static_cast<uint16_t>(blk[0] | (blk[1] << 8));
    const float D = half_to_float(h);
    const float e0 = D * div255_tab[blk[2]];
    const float e1 = D * div255_tab[blk[3]];
    const float e2 = D * div255_tab[blk[4]];
    const float e3 = D * div255_tab[blk[5]];
    eff_lo = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(e0)), _mm256_set1_ps(e1), 1);
    eff_hi = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(e2)), _mm256_set1_ps(e3), 1);
}

template <int C>
inline void unpack_sb_to_floats(const uint8_t* pl, const Rdna23Tables& tab, const uint8_t* e8p, __m512 q_lo[8], __m512 q_hi[8]) {
    if constexpr (C == 8) {
        const __m512i idx_even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        const __m512i idx_odd = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
        const __m512i a0 = _mm512_loadu_si512(pl);
        const __m512i a1 = _mm512_loadu_si512(pl + 64);
        const __m512i d_lo0 = _mm512_permutex2var_epi32(a0, idx_even, a1);
        const __m512i d_hi0 = _mm512_permutex2var_epi32(a0, idx_odd, a1);
        const __m512i b0 = _mm512_loadu_si512(pl + 128);
        const __m512i b1 = _mm512_loadu_si512(pl + 192);
        const __m512i d_lo1 = _mm512_permutex2var_epi32(b0, idx_even, b1);
        const __m512i d_hi1 = _mm512_permutex2var_epi32(b0, idx_odd, b1);

        q_lo[0] = _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(d_lo0, 24), 24));
        q_lo[1] = _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(d_lo0, 16), 24));
        q_lo[2] = _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(d_lo0, 8), 24));
        q_lo[3] = _mm512_cvtepi32_ps(_mm512_srai_epi32(d_lo0, 24));
        q_lo[4] = _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(d_hi0, 24), 24));
        q_lo[5] = _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(d_hi0, 16), 24));
        q_lo[6] = _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(d_hi0, 8), 24));
        q_lo[7] = _mm512_cvtepi32_ps(_mm512_srai_epi32(d_hi0, 24));

        q_hi[0] = _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(d_lo1, 24), 24));
        q_hi[1] = _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(d_lo1, 16), 24));
        q_hi[2] = _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(d_lo1, 8), 24));
        q_hi[3] = _mm512_cvtepi32_ps(_mm512_srai_epi32(d_lo1, 24));
        q_hi[4] = _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(d_hi1, 24), 24));
        q_hi[5] = _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(d_hi1, 16), 24));
        q_hi[6] = _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(d_hi1, 8), 24));
        q_hi[7] = _mm512_cvtepi32_ps(_mm512_srai_epi32(d_hi1, 24));
    } else if constexpr (C == 4) {
        const __m512i m0f = _mm512_set1_epi32(0x0F);
        const __m512 vhalf = _mm512_set1_ps(7.5f);
        const __m512i r0 = _mm512_loadu_si512(pl);
        const __m512i r1 = _mm512_loadu_si512(pl + 64);
        for (int j = 0; j < 8; ++j) {
            const __m512i s0 = j == 0 ? r0 : _mm512_srli_epi32(r0, 4 * j);
            const __m512i s1 = j == 0 ? r1 : _mm512_srli_epi32(r1, 4 * j);
            q_lo[j] = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_and_epi32(s0, m0f)), vhalf);
            q_hi[j] = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_and_epi32(s1, m0f)), vhalf);
        }
    } else if constexpr (C == 5) {
        const __m512i m0f = _mm512_set1_epi32(0x0F);
        const __m512i m10 = _mm512_set1_epi32(0x10);
        const __m512 vhalf = _mm512_set1_ps(15.5f);
        const __m512i r0 = _mm512_loadu_si512(pl);
        const __m512i r1 = _mm512_loadu_si512(pl + 64);
        const __m512i h0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pl + 128)));
        const __m512i h1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pl + 144)));
        for (int j = 0; j < 8; ++j) {
            const __m512i l0 = _mm512_and_epi32(j == 0 ? r0 : _mm512_srli_epi32(r0, 4 * j), m0f);
            const __m512i l1 = _mm512_and_epi32(j == 0 ? r1 : _mm512_srli_epi32(r1, 4 * j), m0f);
            const __m512i b0 = j < 4 ? _mm512_slli_epi32(h0, 4 - j) : (j == 4 ? h0 : _mm512_srli_epi32(h0, j - 4));
            const __m512i b1 = j < 4 ? _mm512_slli_epi32(h1, 4 - j) : (j == 4 ? h1 : _mm512_srli_epi32(h1, j - 4));
            q_lo[j] = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_or_epi32(l0, _mm512_and_epi32(b0, m10))), vhalf);
            q_hi[j] = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_or_epi32(l1, _mm512_and_epi32(b1, m10))), vhalf);
        }
    } else if constexpr (C == 6) {
        const __m512i m0f = _mm512_set1_epi32(0x0F);
        const __m512i m30 = _mm512_set1_epi32(0x30);
        const __m512 vhalf = _mm512_set1_ps(31.5f);
        const __m512i r0 = _mm512_loadu_si512(pl);
        const __m512i r1 = _mm512_loadu_si512(pl + 64);
        const __m512i h0 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + 128)));
        const __m512i h1 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + 160)));
        for (int j = 0; j < 8; ++j) {
            const __m512i l0 = _mm512_and_epi32(j == 0 ? r0 : _mm512_srli_epi32(r0, 4 * j), m0f);
            const __m512i l1 = _mm512_and_epi32(j == 0 ? r1 : _mm512_srli_epi32(r1, 4 * j), m0f);
            const __m512i b0 = j < 2 ? _mm512_slli_epi32(h0, 4 - 2 * j) : (j == 2 ? h0 : _mm512_srli_epi32(h0, 2 * j - 4));
            const __m512i b1 = j < 2 ? _mm512_slli_epi32(h1, 4 - 2 * j) : (j == 2 ? h1 : _mm512_srli_epi32(h1, 2 * j - 4));
            q_lo[j] = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_or_epi32(l0, _mm512_and_epi32(b0, m30))), vhalf);
            q_hi[j] = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_or_epi32(l1, _mm512_and_epi32(b1, m30))), vhalf);
        }
    } else if constexpr (C == 3) {
        const __m512i m03 = _mm512_set1_epi32(0x03);
        const __m512i m04 = _mm512_set1_epi32(0x04);
        const __m512 vhalf = _mm512_set1_ps(3.5f);
        const __m512i r0 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl)));
        const __m512i r1 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + 32)));
        const __m512i h0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pl + 64)));
        const __m512i h1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pl + 80)));
        for (int j = 0; j < 8; ++j) {
            const __m512i l0 = _mm512_and_epi32(j == 0 ? r0 : _mm512_srli_epi32(r0, 2 * j), m03);
            const __m512i l1 = _mm512_and_epi32(j == 0 ? r1 : _mm512_srli_epi32(r1, 2 * j), m03);
            const __m512i b0 = j < 2 ? _mm512_slli_epi32(h0, 2 - j) : (j == 2 ? h0 : _mm512_srli_epi32(h0, j - 2));
            const __m512i b1 = j < 2 ? _mm512_slli_epi32(h1, 2 - j) : (j == 2 ? h1 : _mm512_srli_epi32(h1, j - 2));
            q_lo[j] = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_or_epi32(l0, _mm512_and_epi32(b0, m04))), vhalf);
            q_hi[j] = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_or_epi32(l1, _mm512_and_epi32(b1, m04))), vhalf);
        }
    } else if constexpr (C == 2) {
        const __m512i m03 = _mm512_set1_epi32(0x03);
        const __m512 vhalf = _mm512_set1_ps(1.5f);
        const __m512i r0 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl)));
        const __m512i r1 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + 32)));
        for (int j = 0; j < 8; ++j) {
            const __m512i l0 = _mm512_and_epi32(j == 0 ? r0 : _mm512_srli_epi32(r0, 2 * j), m03);
            const __m512i l1 = _mm512_and_epi32(j == 0 ? r1 : _mm512_srli_epi32(r1, 2 * j), m03);
            q_lo[j] = _mm512_sub_ps(_mm512_cvtepi32_ps(l0), vhalf);
            q_hi[j] = _mm512_sub_ps(_mm512_cvtepi32_ps(l1), vhalf);
        }
    } else if constexpr (C == 7) {
        alignas(64) uint8_t tmp[256];
        uint64_t* dst = reinterpret_cast<uint64_t*>(tmp);
        for (int l = 0; l < 32; ++l) {
            const uint32_t idx = pl[2 * l];
            const uint32_t sg = pl[2 * l + 1];
            uint64_t m = e8p ? (static_cast<uint64_t>(e8p[idx * 8 + 0]) | (static_cast<uint64_t>(e8p[idx * 8 + 1]) << 8) |
                                (static_cast<uint64_t>(e8p[idx * 8 + 2]) << 16) | (static_cast<uint64_t>(e8p[idx * 8 + 3]) << 24) |
                                (static_cast<uint64_t>(e8p[idx * 8 + 4]) << 32) | (static_cast<uint64_t>(e8p[idx * 8 + 5]) << 40) |
                                (static_cast<uint64_t>(e8p[idx * 8 + 6]) << 48) | (static_cast<uint64_t>(e8p[idx * 8 + 7]) << 56))
                             : tab.e8p_u64[idx];
            const uint64_t n = ((((sg & 0x0Full) * 0x00204081ull) & 0x01010101ull) * 255ull) |
                               ((((((sg >> 4) & 0x0Full) * 0x00204081ull) & 0x01010101ull) * 255ull) << 32);
            const uint64_t x = m ^ n;
            dst[l] = ((x | 0x8080808080808080ull) - (n & 0x7F7F7F7F7F7F7F7Full)) ^ ((x ^ ~n) & 0x8080808080808080ull);
        }
        unpack_sb_to_floats<8>(tmp, tab, nullptr, q_lo, q_hi);
    } else if constexpr (C == 1) {
        alignas(64) uint8_t tmp[256];
        uint64_t* dst = reinterpret_cast<uint64_t*>(tmp);
        for (int l = 0; l < 32; ++l) {
            const int p = 8 * l, k0 = p / 5, o = p - 5 * k0;
            const uint64_t u0 = tab.s15_u64[pl[k0]];
            const uint64_t u1 = tab.s15_u64[pl[k0 + 1]];
            const uint64_t u2 = tab.s15_u64[pl[k0 + 2]];
            const uint64_t lo = u0 | (u1 << 40);
            const uint64_t hi = (u1 >> 24) | (u2 << 16);
            dst[l] = (lo >> (8 * o)) | ((hi << (63 - 8 * o)) << 1);
        }
        unpack_sb_to_floats<8>(tmp, tab, nullptr, q_lo, q_hi);
    }
}

template <int C, int BT>
inline void row_dot_bt(const uint8_t* __restrict__ rowp, int nsb, const float* const* __restrict__ x_t_ptrs, int nt,
                       const Rdna23Tables& tab, const uint8_t* e8p, float* __restrict__ out_vals, int out_stride) {
    constexpr int SBB = sb_bytes(C);
    __m512 lane_lo[BT], lane_hi[BT];
    for (int t = 0; t < BT; ++t) {
        lane_lo[t] = _mm512_setzero_ps();
        lane_hi[t] = _mm512_setzero_ps();
    }
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = rowp + static_cast<size_t>(sb) * SBB;
        __m512 eff_lo, eff_hi;
        load_eff(blk, tab.div255, eff_lo, eff_hi);
        __m512 q_lo[8], q_hi[8];
        unpack_sb_to_floats<C>(blk + 6, tab, e8p, q_lo, q_hi);
        for (int t = 0; t < nt; ++t) {
            const float* xp = x_t_ptrs[t] + static_cast<size_t>(sb) * 256;
            __m512 s_lo = _mm512_setzero_ps();
            __m512 s_hi = _mm512_setzero_ps();
            for (int j = 0; j < 8; ++j) {
                const __m512 x_lo = _mm512_load_ps(xp + j * 32);
                const __m512 x_hi = _mm512_load_ps(xp + j * 32 + 16);
                s_lo = _mm512_fmadd_ps(q_lo[j], x_lo, s_lo);
                s_hi = _mm512_fmadd_ps(q_hi[j], x_hi, s_hi);
            }
            lane_lo[t] = _mm512_fmadd_ps(eff_lo, s_lo, lane_lo[t]);
            lane_hi[t] = _mm512_fmadd_ps(eff_hi, s_hi, lane_hi[t]);
        }
    }
    for (int t = 0; t < nt; ++t) {
        out_vals[t * out_stride] = warp_sum_avx512(lane_lo[t], lane_hi[t]);
    }
}

template <int C>
void dot_rows_chunk_code(const uint8_t* wbase, int r0, int r1, int nsb, const float* const* x_t_ptrs, int nt,
                         const Rdna23Tables& tab, const uint8_t* e8p, float* out_base, int out_stride, int out_row_base) {
    constexpr int SBB = sb_bytes(C);
    const size_t row_bytes = static_cast<size_t>(nsb) * SBB;
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int cur_nt = nt - t0 < 4 ? nt - t0 : 4;
        const float* xpt[4] = {};
        for (int k = 0; k < cur_nt; ++k) xpt[k] = x_t_ptrs[t0 + k];
        for (int r = r0; r < r1; ++r) {
            const uint8_t* rowp = wbase + static_cast<size_t>(r) * row_bytes;
            float* dst = out_base + static_cast<size_t>(t0) * out_stride + (r - out_row_base);
            if (cur_nt == 1) row_dot_bt<C, 1>(rowp, nsb, xpt, 1, tab, e8p, dst, out_stride);
            else if (cur_nt == 2) row_dot_bt<C, 2>(rowp, nsb, xpt, 2, tab, e8p, dst, out_stride);
            else if (cur_nt == 3) row_dot_bt<C, 3>(rowp, nsb, xpt, 3, tab, e8p, dst, out_stride);
            else row_dot_bt<C, 4>(rowp, nsb, xpt, 4, tab, e8p, dst, out_stride);
        }
    }
}

void dot_rows_chunk(int code, const uint8_t* wbase, int r0, int r1, int nsb, const float* const* x_t_ptrs, int nt,
                    const Rdna23Tables& tab, const uint8_t* e8p, float* out_base, int out_stride, int out_row_base = 0) {
    switch (code) {
    case 1: dot_rows_chunk_code<1>(wbase, r0, r1, nsb, x_t_ptrs, nt, tab, e8p, out_base, out_stride, out_row_base); break;
    case 2: dot_rows_chunk_code<2>(wbase, r0, r1, nsb, x_t_ptrs, nt, tab, e8p, out_base, out_stride, out_row_base); break;
    case 3: dot_rows_chunk_code<3>(wbase, r0, r1, nsb, x_t_ptrs, nt, tab, e8p, out_base, out_stride, out_row_base); break;
    case 4: dot_rows_chunk_code<4>(wbase, r0, r1, nsb, x_t_ptrs, nt, tab, e8p, out_base, out_stride, out_row_base); break;
    case 5: dot_rows_chunk_code<5>(wbase, r0, r1, nsb, x_t_ptrs, nt, tab, e8p, out_base, out_stride, out_row_base); break;
    case 6: dot_rows_chunk_code<6>(wbase, r0, r1, nsb, x_t_ptrs, nt, tab, e8p, out_base, out_stride, out_row_base); break;
    case 7: dot_rows_chunk_code<7>(wbase, r0, r1, nsb, x_t_ptrs, nt, tab, e8p, out_base, out_stride, out_row_base); break;
    case 8: dot_rows_chunk_code<8>(wbase, r0, r1, nsb, x_t_ptrs, nt, tab, e8p, out_base, out_stride, out_row_base); break;
    default: break;
    }
}

// 0-ULP bit-exact AVX-512 FWHT-128 preserving h = 1, 2, 4, 8, 16, 32, 64 butterfly a+c / a-c and * kNorm128.
inline void fwht128_avx512(const float* src, float* dst, int K) {
    const __m512i idx_h4 = _mm512_setr_epi32(4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11);
    const __m512i idx_h8 = _mm512_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7);
    const __m512 vnorm = _mm512_set1_ps(kNorm128);
    for (int b = 0; b < K / 128; ++b) {
        const float* s = src + b * 128;
        float* d = dst + b * 128;
        __m512 z[8];
        for (int k = 0; k < 8; ++k) z[k] = _mm512_loadu_ps(s + k * 16);
        // h = 1
        for (int k = 0; k < 8; ++k) {
            const __m512 p = _mm512_permute_ps(z[k], 0xB1);
            z[k] = _mm512_mask_mov_ps(_mm512_add_ps(z[k], p), 0xAAAAu, _mm512_sub_ps(p, z[k]));
        }
        // h = 2
        for (int k = 0; k < 8; ++k) {
            const __m512 p = _mm512_permute_ps(z[k], 0x4E);
            z[k] = _mm512_mask_mov_ps(_mm512_add_ps(z[k], p), 0xCCCCu, _mm512_sub_ps(p, z[k]));
        }
        // h = 4
        for (int k = 0; k < 8; ++k) {
            const __m512 p = _mm512_permutexvar_ps(idx_h4, z[k]);
            z[k] = _mm512_mask_mov_ps(_mm512_add_ps(z[k], p), 0xF0F0u, _mm512_sub_ps(p, z[k]));
        }
        // h = 8
        for (int k = 0; k < 8; ++k) {
            const __m512 p = _mm512_permutexvar_ps(idx_h8, z[k]);
            z[k] = _mm512_mask_mov_ps(_mm512_add_ps(z[k], p), 0xFF00u, _mm512_sub_ps(p, z[k]));
        }
        // h = 16
        for (int k = 0; k < 8; k += 2) {
            const __m512 a = z[k], c = z[k + 1];
            z[k] = _mm512_add_ps(a, c);
            z[k + 1] = _mm512_sub_ps(a, c);
        }
        // h = 32
        for (int k = 0; k < 8; k += 4) {
            for (int j = 0; j < 2; ++j) {
                const __m512 a = z[k + j], c = z[k + j + 2];
                z[k + j] = _mm512_add_ps(a, c);
                z[k + j + 2] = _mm512_sub_ps(a, c);
            }
        }
        // h = 64
        for (int j = 0; j < 4; ++j) {
            const __m512 a = z[j], c = z[j + 4];
            z[j] = _mm512_add_ps(a, c);
            z[j + 4] = _mm512_sub_ps(a, c);
        }
        for (int k = 0; k < 8; ++k) _mm512_storeu_ps(d + k * 16, _mm512_mul_ps(z[k], vnorm));
    }
}

}  // namespace

void r23_avx512_transpose_vec(const float* src, int K, float* dst) { transpose_vec(src, K, dst); }

void r23_avx512_dot_rows(int code, const uint8_t* wbase, int r0, int r1, int nsb, const float* const* x_t_ptrs, int nt, const Rdna23Tables& tab,
                         const uint8_t* e8p, float* out_base, int out_stride, int out_row_base) {
    dot_rows_chunk(code, wbase, r0, r1, nsb, x_t_ptrs, nt, tab, e8p, out_base, out_stride, out_row_base);
}

void r23_avx512_fwht128_transpose(float* act, int I, float* act_t) {
    fwht128_avx512(act, act, I);
    transpose_vec(act, I, act_t);
}

}  // namespace strata::q4lite::cpu
