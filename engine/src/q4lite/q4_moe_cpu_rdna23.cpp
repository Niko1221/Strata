// src/q4lite/q4_moe_cpu_rdna23.cpp - 0-ULP bit-exact Zen 5 AVX-512 hybrid MoE worker pool.
// Built with -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni -mfma -mf16c -ffp-contract=off on x86_64 non-MSVC.
#include "q4_moe_cpu_rdna23.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#if defined(Q4LITE_HAVE_RDNA23_AVX512) && (defined(__x86_64__) || defined(_M_X64)) && (!defined(_MSC_VER) || defined(__clang__))
#include <immintrin.h>
#define Q4_RDNA23_USE_AVX512 1
#else
#define Q4_RDNA23_USE_AVX512 0
#endif

namespace strata::q4lite::cpu {

namespace {

int detect_default_threads() {
    if (const char* e = std::getenv("STRATA_RDNA23_THREADS")) {
        const int v = std::atoi(e);
        if (v > 0) return std::min(v, 64);
    }
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 8;
#ifdef __linux__
    bool smt = false;
    if (FILE* f = std::fopen("/sys/devices/system/cpu/smt/active", "r")) {
        int c = std::fgetc(f);
        std::fclose(f);
        smt = (c == '1');
    }
    if (smt && hw >= 2) return static_cast<int>(std::min(16u, hw / 2));
    return static_cast<int>(std::min(16u, hw));
#else
    if (hw >= 16) return static_cast<int>(std::min(16u, hw / 2));
    return static_cast<int>(std::min(16u, hw));
#endif
}

inline float div255_exact(uint32_t u) {
    const float uf = static_cast<float>(u);
    const float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    const float r = std::fmaf(-q, 255.0f, uf);
    return std::fmaf(r, rcp, q);
}

struct LookupTables {
    float div255[256];
    uint64_t e8p_u64[256];
    uint64_t s15_u64[256];
    LookupTables() {
        for (uint32_t u = 0; u < 256; ++u) div255[u] = div255_exact(u);
        const uint8_t* tab = e8p_table();
        for (int i = 0; i < 256; ++i) {
            uint64_t v = 0;
            for (int j = 0; j < 8; ++j) v |= static_cast<uint64_t>(tab[i * 8 + j]) << (8 * j);
            e8p_u64[i] = v;
        }
        for (int b = 0; b < 256; ++b) {
            uint64_t v = 0;
            if (b < 243) {
                int x = b;
                for (int j = 0; j < 5; ++j) {
                    const uint8_t tr = static_cast<uint8_t>((x % 3) - 1);
                    v |= static_cast<uint64_t>(tr) << (8 * j);
                    x /= 3;
                }
            }
            s15_u64[b] = v;
        }
    }
};

const LookupTables& tables() {
    static const LookupTables t;
    return t;
}

inline void cpu_pause() {
#if Q4_RDNA23_USE_AVX512
    _mm_pause();
#endif
}

#if Q4_RDNA23_USE_AVX512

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
inline void unpack_sb_to_floats(const uint8_t* pl, const LookupTables& tab, const uint8_t* e8p, __m512 q_lo[8], __m512 q_hi[8]) {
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
                       const LookupTables& tab, const uint8_t* e8p, float* __restrict__ out_vals, int out_stride) {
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
                         const LookupTables& tab, const uint8_t* e8p, float* out_base, int out_stride, int out_row_base) {
    constexpr int SBB = sb_bytes(C);
    const size_t row_bytes = static_cast<size_t>(nsb) * SBB;
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int cur_nt = std::min(4, nt - t0);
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
                    const LookupTables& tab, const uint8_t* e8p, float* out_base, int out_stride, int out_row_base = 0) {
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

inline void expert_act_avx512(const ExpertSlab& e, int I, const float* gu, float lim, bool post_silu, float* act_tmp, float* act_t) {
    for (int i = 0; i < I; ++i) {
        const uint16_t h = static_cast<uint16_t>(e.body[2 * i] | (e.body[2 * i + 1] << 8));
        act_tmp[i] = q4_swiglu(gu[i], gu[I + i], lim, post_silu ? 1 : 0) / half_to_float(h);
    }
    fwht128_avx512(act_tmp, act_tmp, I);
    transpose_vec(act_tmp, I, act_t);
}

#endif  // Q4_RDNA23_USE_AVX512

struct MissedGroup {
    ExpertSlab slab{};
    int gu_chunks = 0;
    int dn_chunks = 0;
    int n_pairs = 0;
    int pair_base = 0;   // index into pair_list[0..n_missed_pairs-1]
    uint16_t pairs[16]{};
    uint16_t tok_ids[16]{};
};

struct Align64FloatBuf {
    std::vector<float> raw;
    float* aligned = nullptr;
    size_t cap = 0;
    void ensure(size_t n) {
        if (n <= cap && aligned) return;
        raw.resize(n + 16);
        uintptr_t p = reinterpret_cast<uintptr_t>(raw.data());
        p = (p + 63ull) & ~63ull;
        aligned = reinterpret_cast<float*>(p);
        cap = n;
    }
};

}  // namespace

bool rdna23_avx512_supported() {
#if Q4_RDNA23_USE_AVX512
    static const bool ok = []() -> bool {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq") &&
               __builtin_cpu_supports("avx512vnni");
#else
        return false;
#endif
    }();
    return ok;
#else
    return false;
#endif
}

struct Rdna23CpuMoePool::Impl {
    static constexpr int kRowChunk = 64;

    int n_threads = 1;
    int max_tokens = 16, top_k = 8, D = 2048, I = 512;
    const uint8_t* e8p = nullptr;
    const LookupTables& tab = tables();

    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv;
    bool stop = false;

    alignas(64) std::atomic<uint64_t> job_epoch{0};
    alignas(64) std::atomic<int> workers_parked{0};
    alignas(64) std::atomic<int> next_gu_task{0};
    alignas(64) std::atomic<int> next_act_task{0};
    alignas(64) std::atomic<int> next_dn_task{0};
    alignas(64) std::atomic<int> phase_done[3]{};

    // Per-layer scratch
    Align64FloatBuf xr_t;
    Align64FloatBuf gu_buf;
    Align64FloatBuf act_t;
    std::vector<MissedGroup> groups;
    std::vector<int> pair_to_group;
    std::vector<int> pair_to_local;
    std::vector<int> tok_to_xslot;

    struct ActiveJob {
        int N = 0, top_k = 0, D = 0, I = 0;
        int n_groups = 0, n_missed_pairs = 0;
        int total_gu_tasks = 0, total_dn_tasks = 0;
        float lim = 0.0f;
        bool post_silu = false;
        float* ye_out = nullptr;
    } job;

    void worker_exec(int tid, uint64_t epoch) {
        (void)tid;
#if Q4_RDNA23_USE_AVX512
        const int D_cur = job.D, I_cur = job.I;
        const int nsb_d = D_cur >> 8, nsb_i = I_cur >> 8;
        const int gu_rows = 2 * I_cur;
        const int n_groups = job.n_groups;
        const int n_pairs = job.n_missed_pairs;
        const int total_gu = job.total_gu_tasks;
        const int total_dn = job.total_dn_tasks;

        // Phase A: gu
        for (;;) {
            const int t = next_gu_task.fetch_add(1, std::memory_order_relaxed);
            if (t >= total_gu) break;
            int rem = t, gidx = 0;
            while (gidx < n_groups && rem >= groups[gidx].gu_chunks) {
                rem -= groups[gidx].gu_chunks;
                ++gidx;
            }
            const MissedGroup& g = groups[gidx];
            const int r0 = rem * kRowChunk;
            const int r1 = std::min(gu_rows, r0 + kRowChunk);
            const float* xpt[16];
            for (int k = 0; k < g.n_pairs; ++k) xpt[k] = xr_t.aligned + static_cast<size_t>(tok_to_xslot[g.tok_ids[k]]) * D_cur;
            float* gu_dst = gu_buf.aligned + static_cast<size_t>(g.pair_base) * gu_rows;
            dot_rows_chunk(g.slab.gu_code, g.slab.body + 2 * I_cur, r0, r1, nsb_d, xpt, g.n_pairs, tab, e8p, gu_dst, gu_rows);
        }
        if (n_threads > 1) {
            phase_done[0].fetch_add(1, std::memory_order_acq_rel);
            while (phase_done[0].load(std::memory_order_acquire) < n_threads) cpu_pause();
        }

        // Phase B: act
        alignas(64) float act_tmp[2048];
        for (;;) {
            const int p_local = next_act_task.fetch_add(1, std::memory_order_relaxed);
            if (p_local >= n_pairs) break;
            const int gidx = pair_to_group[p_local];
            const MissedGroup& g = groups[gidx];
            const float* gu_src = gu_buf.aligned + static_cast<size_t>(p_local) * gu_rows;
            float* act_dst = act_t.aligned + static_cast<size_t>(p_local) * I_cur;
            expert_act_avx512(g.slab, I_cur, gu_src, job.lim, job.post_silu, act_tmp, act_dst);
        }
        if (n_threads > 1) {
            phase_done[1].fetch_add(1, std::memory_order_acq_rel);
            while (phase_done[1].load(std::memory_order_acquire) < n_threads) cpu_pause();
        }

        // Phase C: dn
        for (;;) {
            const int t = next_dn_task.fetch_add(1, std::memory_order_relaxed);
            if (t >= total_dn) break;
            int rem = t, gidx = 0;
            while (gidx < n_groups && rem >= groups[gidx].dn_chunks) {
                rem -= groups[gidx].dn_chunks;
                ++gidx;
            }
            const MissedGroup& g = groups[gidx];
            const int r0 = rem * kRowChunk;
            const int r1 = std::min(D_cur, r0 + kRowChunk);
            const float* apt[16];
            for (int k = 0; k < g.n_pairs; ++k) apt[k] = act_t.aligned + static_cast<size_t>(g.pair_base + k) * I_cur;
            // Write into contiguous temporary buffer? No, write directly to ye_out[g.pairs[k] * D + r] via a tiny adapter or scratch,
            // wait: dot_rows_chunk expects stride out_stride between consecutive k. Notice g.pairs[k] can be non-contiguous in ye_out!
            // So compute into a small stack buffer [16 * 64] = 4 KiB per chunk, then scatter to ye_out!
            alignas(64) float chunk_ye[16 * kRowChunk];
            dot_rows_chunk(g.slab.dn_code, g.slab.body + g.slab.dn_off, r0, r1, nsb_i, apt, g.n_pairs, tab, e8p, chunk_ye, kRowChunk, r0);
            for (int k = 0; k < g.n_pairs; ++k) {
                std::memcpy(job.ye_out + static_cast<size_t>(g.pairs[k]) * D_cur + r0, chunk_ye + static_cast<size_t>(k) * kRowChunk,
                            static_cast<size_t>(r1 - r0) * sizeof(float));
            }
        }
        if (n_threads > 1) {
            phase_done[2].fetch_add(1, std::memory_order_acq_rel);
            if (tid != 0) {
                // Worker returns immediately to spin/wait loop; main thread waits on phase_done[2].
            }
        }
#endif
        (void)epoch;
    }

    void worker_loop(int tid) {
        uint64_t seen = 0;
        for (;;) {
            // Spin briefly (~200 us) before parking
            const auto t0 = std::chrono::steady_clock::now();
            uint64_t cur = job_epoch.load(std::memory_order_acquire);
            while (cur == seen) {
                if (stop) return;
                for (int i = 0; i < 64; ++i) cpu_pause();
                cur = job_epoch.load(std::memory_order_acquire);
                if (cur != seen) break;
                if (std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count() >= 200) {
                    workers_parked.fetch_add(1, std::memory_order_seq_cst);
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&] { return stop || job_epoch.load(std::memory_order_acquire) != seen; });
                    lk.unlock();
                    workers_parked.fetch_sub(1, std::memory_order_relaxed);
                    if (stop) return;
                    cur = job_epoch.load(std::memory_order_acquire);
                    break;
                }
            }
            seen = cur;
            worker_exec(tid, seen);
        }
    }
};

Rdna23CpuMoePool::Rdna23CpuMoePool() : p_(new Impl) {}
Rdna23CpuMoePool::~Rdna23CpuMoePool() { destroy(); delete p_; p_ = nullptr; }

bool Rdna23CpuMoePool::init(int max_tokens, int top_k, int D, int I, const uint8_t* e8p) {
    destroy();
    if (!rdna23_avx512_supported()) return false;
    Impl& S = *p_;
    S.max_tokens = std::max(16, max_tokens);
    S.top_k = std::max(8, top_k);
    S.D = D;
    S.I = I;
    S.e8p = e8p;
    S.n_threads = detect_default_threads();
    n_threads_ = S.n_threads;

    const size_t max_pairs = static_cast<size_t>(S.max_tokens) * S.top_k;
    S.xr_t.ensure(static_cast<size_t>(S.max_tokens) * D);
    S.gu_buf.ensure(max_pairs * 2 * I);
    S.act_t.ensure(max_pairs * I);
    S.groups.reserve(max_pairs);
    S.pair_to_group.reserve(max_pairs);
    S.pair_to_local.reserve(max_pairs);
    S.tok_to_xslot.resize(S.max_tokens);

    S.stop = false;
    S.job_epoch.store(0, std::memory_order_relaxed);
    S.workers_parked.store(0, std::memory_order_relaxed);
    for (int tid = 1; tid < S.n_threads; ++tid) {
        S.workers.emplace_back([this, tid] { p_->worker_loop(tid); });
    }
    return true;
}

void Rdna23CpuMoePool::destroy() {
    if (!p_) return;
    Impl& S = *p_;
    if (!S.workers.empty()) {
        {
            std::lock_guard<std::mutex> lk(S.mu);
            S.stop = true;
            S.job_epoch.fetch_add(1, std::memory_order_seq_cst);
        }
        S.cv.notify_all();
        for (auto& th : S.workers) if (th.joinable()) th.join();
        S.workers.clear();
    }
    S.stop = false;
    n_threads_ = 0;
}

int Rdna23CpuMoePool::run_layer(const ExpertSlab* host_slabs, int n_exp, const int* ridx, int N, int top_k, int D, int I,
                                const float* xr, float* ye_out, int* missed_pairs_out, const uint8_t* expert_mask,
                                float lim, bool post_silu) {
#if !Q4_RDNA23_USE_AVX512
    (void)host_slabs; (void)n_exp; (void)ridx; (void)N; (void)top_k; (void)D; (void)I;
    (void)xr; (void)ye_out; (void)missed_pairs_out; (void)expert_mask; (void)lim; (void)post_silu;
    return 0;
#else
    Impl& S = *p_;
    if (S.n_threads <= 0 || N <= 0) return 0;

    // Group missed pairs by expert id
    const int P = N * top_k;
    int exp_to_group[1024];
    const int ecap = std::min(n_exp, 1024);
    for (int i = 0; i < ecap; ++i) exp_to_group[i] = -1;

    S.groups.clear();
    int n_missed = 0;
    int tok_used[64] = {};
    for (int p = 0; p < P; ++p) {
        const int e = ridx[p];
        if (e < 0 || e >= n_exp) continue;
        if (expert_mask && !expert_mask[e]) continue;
        const ExpertSlab& sl = host_slabs[e];
        if (!sl.body) continue;

        int gidx = (e < 1024) ? exp_to_group[e] : -1;
        if (gidx >= 0 && S.groups[gidx].n_pairs >= 16) gidx = -1;
        if (gidx < 0) {
            for (size_t k = 0; k < S.groups.size(); ++k) {
                if (S.groups[k].slab.body == sl.body && S.groups[k].n_pairs < 16) { gidx = static_cast<int>(k); break; }
            }
        }
        if (gidx < 0) {
            gidx = static_cast<int>(S.groups.size());
            if (e < 1024) exp_to_group[e] = gidx;
            MissedGroup mg;
            mg.slab = sl;
            mg.gu_chunks = (2 * I + Impl::kRowChunk - 1) / Impl::kRowChunk;
            mg.dn_chunks = (D + Impl::kRowChunk - 1) / Impl::kRowChunk;
            mg.n_pairs = 0;
            S.groups.push_back(mg);
        }
        MissedGroup& mg = S.groups[gidx];
        const int tok = p / top_k;
        mg.pairs[mg.n_pairs] = static_cast<uint16_t>(p);
        mg.tok_ids[mg.n_pairs] = static_cast<uint16_t>(tok);
        ++mg.n_pairs;
        if (tok < 64) tok_used[tok] = 1;
        if (missed_pairs_out) missed_pairs_out[n_missed] = p;
        ++n_missed;
    }
    if (n_missed == 0) return 0;

    // Ensure scratch sizes
    S.xr_t.ensure(static_cast<size_t>(N) * D);
    S.gu_buf.ensure(static_cast<size_t>(n_missed) * 2 * I);
    S.act_t.ensure(static_cast<size_t>(n_missed) * I);
    if (static_cast<int>(S.tok_to_xslot.size()) < N) S.tok_to_xslot.resize(N);

    // Pre-transpose active tokens' xr once
    int xslot = 0;
    for (int t = 0; t < N; ++t) {
        if (t < 64 && !tok_used[t]) continue;
        S.tok_to_xslot[t] = xslot;
        transpose_vec(xr + static_cast<size_t>(t) * D, D, S.xr_t.aligned + static_cast<size_t>(xslot) * D);
        ++xslot;
    }

    // Assign pair_base and lookup tables
    S.pair_to_group.resize(n_missed);
    S.pair_to_local.resize(n_missed);
    int pbase = 0, total_gu = 0, total_dn = 0;
    for (size_t g = 0; g < S.groups.size(); ++g) {
        S.groups[g].pair_base = pbase;
        total_gu += S.groups[g].gu_chunks;
        total_dn += S.groups[g].dn_chunks;
        for (int k = 0; k < S.groups[g].n_pairs; ++k) {
            S.pair_to_group[pbase + k] = static_cast<int>(g);
            S.pair_to_local[pbase + k] = k;
        }
        pbase += S.groups[g].n_pairs;
    }

    S.job.N = N;
    S.job.top_k = top_k;
    S.job.D = D;
    S.job.I = I;
    S.job.n_groups = static_cast<int>(S.groups.size());
    S.job.n_missed_pairs = n_missed;
    S.job.total_gu_tasks = total_gu;
    S.job.total_dn_tasks = total_dn;
    S.job.lim = lim;
    S.job.post_silu = post_silu;
    S.job.ye_out = ye_out;

    S.next_gu_task.store(0, std::memory_order_relaxed);
    S.next_act_task.store(0, std::memory_order_relaxed);
    S.next_dn_task.store(0, std::memory_order_relaxed);
    S.phase_done[0].store(0, std::memory_order_relaxed);
    S.phase_done[1].store(0, std::memory_order_relaxed);
    S.phase_done[2].store(0, std::memory_order_relaxed);

    const uint64_t next_ep = S.job_epoch.fetch_add(1, std::memory_order_seq_cst) + 1;
    if (S.n_threads > 1 && S.workers_parked.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(S.mu);
        S.cv.notify_all();
    }

    S.worker_exec(0, next_ep);

    if (S.n_threads > 1) {
        while (S.phase_done[2].load(std::memory_order_acquire) < S.n_threads) cpu_pause();
    }
    return n_missed;
#endif
}

bool rdna23_cpu_moe_selftest(std::string& report) {
    if (!rdna23_avx512_supported()) {
        report = "rdna23_cpu_moe_selftest: SKIP (AVX-512F/BW/VL/DQ/VNNI not supported on this CPU/build)";
        return true;
    }
#if Q4_RDNA23_USE_AVX512
    const int D = 2048, I = 512, top_k = 8, n_exp = 8, N = 7;
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> f_dist(-1.5f, 1.5f);

    const int codes[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<std::vector<uint8_t>> slab_bufs(n_exp);
    std::vector<ExpertSlab> slabs(n_exp);

    for (int e = 0; e < n_exp; ++e) {
        const int gc = codes[e];
        const int dc = codes[(e + 3) & 7];
        const size_t sx = static_cast<size_t>(I) * 2;
        const size_t gu_b = static_cast<size_t>(2 * I) * (D / 256) * sb_bytes(gc);
        const size_t dn_b = static_cast<size_t>(D) * (I / 256) * sb_bytes(dc);
        const size_t dn_off = (sx + gu_b + 255) & ~size_t(255);
        slab_bufs[e].resize(dn_off + dn_b);
        for (size_t i = 0; i < slab_bufs[e].size(); ++i) slab_bufs[e][i] = static_cast<uint8_t>(byte_dist(rng));
        // Valid fp16 scales (avoid NaN/Inf/0 in S_xd and superblock D)
        for (int i = 0; i < I; ++i) {
            const uint16_t h = 0x3800u + static_cast<uint16_t>((i * 17 + e * 31) & 0x07FFu);
            slab_bufs[e][2 * i] = static_cast<uint8_t>(h & 0xFFu);
            slab_bufs[e][2 * i + 1] = static_cast<uint8_t>(h >> 8);
        }
        auto fix_d = [&](size_t off, int rows, int cols, int code) {
            const int sbb = sb_bytes(code);
            const int nsb = cols / 256;
            for (int r = 0; r < rows; ++r) {
                for (int sb = 0; sb < nsb; ++sb) {
                    uint8_t* blk = slab_bufs[e].data() + off + (static_cast<size_t>(r) * nsb + sb) * sbb;
                    const uint16_t h = 0x3400u + static_cast<uint16_t>((r + sb * 7 + e * 13) & 0x03FFu);
                    blk[0] = static_cast<uint8_t>(h & 0xFFu);
                    blk[1] = static_cast<uint8_t>(h >> 8);
                    if (code == 1) {
                        for (int k = 0; k < 52; ++k) blk[6 + k] = static_cast<uint8_t>(byte_dist(rng) % 243);
                    }
                }
            }
        };
        fix_d(sx, 2 * I, D, gc);
        fix_d(dn_off, D, I, dc);
        slabs[e] = ExpertSlab{slab_bufs[e].data(), gc, dc, static_cast<uint32_t>(dn_off)};
    }

    // Check div255 exact parity for all 256 values
    for (uint32_t u = 0; u < 256; ++u) {
        const float a = div255_exact(u);
        const float b = static_cast<float>(u) / 255.0f;
        uint32_t ua, ub;
        std::memcpy(&ua, &a, 4);
        std::memcpy(&ub, &b, 4);
        if (ua != ub) {
            report = "rdna23_cpu_moe_selftest: FAIL div255 mismatch at u=" + std::to_string(u);
            return false;
        }
    }

    std::vector<float> xr(static_cast<size_t>(N) * D);
    for (float& v : xr) v = f_dist(rng);

    std::vector<int> ridx(static_cast<size_t>(N) * top_k);
    for (int t = 0; t < N; ++t) {
        for (int k = 0; k < top_k; ++k) ridx[t * top_k + k] = (t + k) % n_exp;
    }

    std::vector<float> ye_ref(static_cast<size_t>(N) * top_k * D, 0.0f);
    std::vector<float> ye_avx(static_cast<size_t>(N) * top_k * D, 0.0f);
    for (int p = 0; p < N * top_k; ++p) {
        const int t = p / top_k;
        expert_forward(slabs[ridx[p]], D, I, xr.data() + static_cast<size_t>(t) * D, 0.0f, false, false,
                       ye_ref.data() + static_cast<size_t>(p) * D, nullptr);
    }

    Rdna23CpuMoePool pool;
    if (!pool.init(N, top_k, D, I, nullptr)) {
        report = "rdna23_cpu_moe_selftest: FAIL pool init";
        return false;
    }
    std::vector<int> missed(N * top_k);
    const int n_missed = pool.run_layer(slabs.data(), n_exp, ridx.data(), N, top_k, D, I, xr.data(), ye_avx.data(), missed.data());
    pool.destroy();

    if (n_missed != N * top_k) {
        report = "rdna23_cpu_moe_selftest: FAIL missed count mismatch";
        return false;
    }

    uint64_t diff_bits = 0;
    size_t first_bad = 0;
    uint32_t bad_ref = 0, bad_avx = 0;
    for (size_t i = 0; i < ye_ref.size(); ++i) {
        uint32_t u0 = 0, u1 = 0;
        std::memcpy(&u0, &ye_ref[i], 4);
        std::memcpy(&u1, &ye_avx[i], 4);
        if (u0 != u1) {
            if (diff_bits == 0) { first_bad = i; bad_ref = u0; bad_avx = u1; }
            ++diff_bits;
        }
    }
    if (diff_bits != 0) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "rdna23_cpu_moe_selftest: FAIL %llu bitwise mismatches (first at %zu: ref=0x%08x avx=0x%08x)",
                      static_cast<unsigned long long>(diff_bits), first_bad, bad_ref, bad_avx);
        report = buf;
        return false;
    }
    char buf[256];
    std::snprintf(buf, sizeof(buf), "rdna23_cpu_moe_selftest: PASS AVX-512 pool == scalar CPU expert, bit for bit, codes 1..8 (%zu floats, %d threads; the GPU is not part of this test)",
                  ye_ref.size(), detect_default_threads());
    report = buf;
    return true;
#else
    report = "rdna23_cpu_moe_selftest: SKIP";
    return true;
#endif
}

}  // namespace strata::q4lite::cpu
