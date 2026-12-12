// src/q4lite/q4_moe_cpu_avx2.cpp - the AVX2 + FMA + F16C kernels of q4_moe_cpu.cpp's SpecMoEOff++ CPU expert pool on MSVC-style compilers
// (cl.exe, clang-cl, icx; q4_moe_cpu_avx2_kern.hpp).
//
// GCC and Clang on Linux compile these three kernels inside q4_moe_cpu.cpp under a GCC target attribute (avx2, fma, f16c); cl.exe has no
// such attribute, so there the pool ran its scalar tier.  This file is compiled with /arch:AVX2 (q4lite/CMakeLists.txt) and holds only
// the kernels (#795): internal linkage for every helper, no STL, no shared inline function (the superblock geometry and the E8P table
// come in as arguments), no static initialiser.  The pool calls them only after its CPU check (spec_avx2_supported, baseline ISA).
//
// Arithmetic: the text of q4_moe_cpu.cpp's AVX2 kernels, so q4_moe_cpu.cpp's scalar expert bit for bit (q4_specmoeoff_cpu_test); contraction
// is off for this file, so every multiply-add is the one written.
#include "q4_moe_cpu_avx2_kern.hpp"
#include "q4_codec.hpp"   // kNorm128 (a constant)

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

namespace strata::q4lite::cpu {

namespace {

static void unpack_sb_transposed(int code, const uint8_t* pl, const Rdna23Tables& tab, const uint8_t* e8p, int32_t qt[8][32]) {
    switch (code) {
    case 1: {
        // S1.5: 5 trits per byte, 52 bytes -> 256 trits
        int8_t tmp[260];
        for (int k = 0; k < 52; ++k) {
            const uint64_t v = tab.s15_u64[pl[k]];
            tmp[5 * k + 0] = static_cast<int8_t>(v & 0xFFu);
            tmp[5 * k + 1] = static_cast<int8_t>((v >> 8) & 0xFFu);
            tmp[5 * k + 2] = static_cast<int8_t>((v >> 16) & 0xFFu);
            tmp[5 * k + 3] = static_cast<int8_t>((v >> 24) & 0xFFu);
            tmp[5 * k + 4] = static_cast<int8_t>((v >> 32) & 0xFFu);
        }
        for (int l = 0; l < 32; ++l) {
            const int8_t* p = tmp + 8 * l;
            for (int j = 0; j < 8; ++j) qt[j][l] = static_cast<int32_t>(p[j]);
        }
        break;
    }
    case 2:
        for (int l = 0; l < 32; ++l) {
            const uint8_t b0 = pl[2 * l], b1 = pl[2 * l + 1];
            qt[0][l] = b0 & 3;
            qt[1][l] = (b0 >> 2) & 3;
            qt[2][l] = (b0 >> 4) & 3;
            qt[3][l] = (b0 >> 6) & 3;
            qt[4][l] = b1 & 3;
            qt[5][l] = (b1 >> 2) & 3;
            qt[6][l] = (b1 >> 4) & 3;
            qt[7][l] = (b1 >> 6) & 3;
        }
        break;
    case 3:
        for (int l = 0; l < 32; ++l) {
            const uint8_t b0 = pl[2 * l], b1 = pl[2 * l + 1], hi = pl[64 + l];
            qt[0][l] = (b0 & 3) | ((hi & 1) << 2);
            qt[1][l] = ((b0 >> 2) & 3) | (((hi >> 1) & 1) << 2);
            qt[2][l] = ((b0 >> 4) & 3) | (((hi >> 2) & 1) << 2);
            qt[3][l] = ((b0 >> 6) & 3) | (((hi >> 3) & 1) << 2);
            qt[4][l] = (b1 & 3) | (((hi >> 4) & 1) << 2);
            qt[5][l] = ((b1 >> 2) & 3) | (((hi >> 5) & 1) << 2);
            qt[6][l] = ((b1 >> 4) & 3) | (((hi >> 6) & 1) << 2);
            qt[7][l] = ((b1 >> 6) & 3) | (((hi >> 7) & 1) << 2);
        }
        break;
    case 4:
        for (int l = 0; l < 32; ++l) {
            const uint8_t* p = pl + 4 * l;
            qt[0][l] = p[0] & 15; qt[1][l] = p[0] >> 4;
            qt[2][l] = p[1] & 15; qt[3][l] = p[1] >> 4;
            qt[4][l] = p[2] & 15; qt[5][l] = p[2] >> 4;
            qt[6][l] = p[3] & 15; qt[7][l] = p[3] >> 4;
        }
        break;
    case 5:
        for (int l = 0; l < 32; ++l) {
            const uint8_t* p = pl + 4 * l;
            const uint8_t hi = pl[128 + l];
            qt[0][l] = (p[0] & 15) | ((hi & 1) << 4);
            qt[1][l] = (p[0] >> 4) | (((hi >> 1) & 1) << 4);
            qt[2][l] = (p[1] & 15) | (((hi >> 2) & 1) << 4);
            qt[3][l] = (p[1] >> 4) | (((hi >> 3) & 1) << 4);
            qt[4][l] = (p[2] & 15) | (((hi >> 4) & 1) << 4);
            qt[5][l] = (p[2] >> 4) | (((hi >> 5) & 1) << 4);
            qt[6][l] = (p[3] & 15) | (((hi >> 6) & 1) << 4);
            qt[7][l] = (p[3] >> 4) | (((hi >> 7) & 1) << 4);
        }
        break;
    case 6:
        for (int l = 0; l < 32; ++l) {
            const uint8_t* p = pl + 4 * l;
            const uint8_t h0 = pl[128 + 2 * l], h1 = pl[128 + 2 * l + 1];
            qt[0][l] = (p[0] & 15) | ((h0 & 3) << 4);
            qt[1][l] = (p[0] >> 4) | (((h0 >> 2) & 3) << 4);
            qt[2][l] = (p[1] & 15) | (((h0 >> 4) & 3) << 4);
            qt[3][l] = (p[1] >> 4) | (((h0 >> 6) & 3) << 4);
            qt[4][l] = (p[2] & 15) | ((h1 & 3) << 4);
            qt[5][l] = (p[2] >> 4) | (((h1 >> 2) & 3) << 4);
            qt[6][l] = (p[3] & 15) | (((h1 >> 4) & 3) << 4);
            qt[7][l] = (p[3] >> 4) | (((h1 >> 6) & 3) << 4);
        }
        break;
    case 7: {
        const uint8_t* et = e8p;   // never null here (the pool passes its built-in codebook when it has none)
        for (int l = 0; l < 32; ++l) {
            const int idx = pl[2 * l], sg = pl[2 * l + 1];
            const uint8_t* m = et + idx * 8;
            for (int j = 0; j < 8; ++j) {
                const int v = m[j];
                qt[j][l] = ((sg >> j) & 1) ? -v : v;
            }
        }
        break;
    }
    case 8:
        for (int l = 0; l < 32; ++l) {
            const uint8_t* p = pl + 8 * l;
            for (int j = 0; j < 8; ++j) qt[j][l] = static_cast<int8_t>(p[j]);
        }
        break;
    default:
        for (int j = 0; j < 8; ++j)
            for (int l = 0; l < 32; ++l) qt[j][l] = 0;
        break;
    }
}

}  // namespace

void spec_avx2_tu_transpose_vec(const float* src, int K, float* dst) {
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

void spec_avx2_tu_fwht128_transpose(float* act, int I, float* act_t) {
    const __m256 vnorm = _mm256_set1_ps(kNorm128);
    for (int b = 0; b < I / 128; ++b) {
        float* v = act + b * 128;
        // Stages h = 1, 2, 4 in scalar or shuffle; h = 8, 16, 32, 64 in 8-wide AVX2
        for (int h = 1; h < 8; h <<= 1) {
            for (int i = 0; i < 128; i += 2 * h) {
                for (int j = i; j < i + h; ++j) {
                    const float a = v[j], c = v[j + h];
                    v[j] = a + c;
                    v[j + h] = a - c;
                }
            }
        }
        for (int h = 8; h < 128; h <<= 1) {
            for (int i = 0; i < 128; i += 2 * h) {
                for (int j = i; j < i + h; j += 8) {
                    const __m256 a = _mm256_loadu_ps(v + j);
                    const __m256 c = _mm256_loadu_ps(v + j + h);
                    _mm256_storeu_ps(v + j, _mm256_add_ps(a, c));
                    _mm256_storeu_ps(v + j + h, _mm256_sub_ps(a, c));
                }
            }
        }
        for (int i = 0; i < 128; i += 8) {
            _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), vnorm));
        }
    }
    spec_avx2_tu_transpose_vec(act, I, act_t);
}

void spec_avx2_tu_dot_rows(int code, int sbb, float half, const uint8_t* wbase, int r0, int r1, int nsb,
                           const float* const* x_t_ptrs, int nt, const Rdna23Tables& tab,
                           const uint8_t* e8p, float* out_base, int out_stride, int out_row_base) {
    const size_t row_bytes = static_cast<size_t>(nsb) * sbb;
    const bool has_half = (half != 0.0f);
    const __m256 vhalf = _mm256_set1_ps(half);

    alignas(32) int32_t qt[8][32];
    __m256 acc[16][4];

    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = wbase + static_cast<size_t>(r) * row_bytes;
        for (int t = 0; t < nt; ++t) {
            acc[t][0] = _mm256_setzero_ps();
            acc[t][1] = _mm256_setzero_ps();
            acc[t][2] = _mm256_setzero_ps();
            acc[t][3] = _mm256_setzero_ps();
        }
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row + static_cast<size_t>(sb) * sbb;
            const uint16_t dh = static_cast<uint16_t>(blk[0] | (blk[1] << 8));
            const float D = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(dh))));
            const __m256 eff[4] = {
                _mm256_set1_ps(D * tab.div255[blk[2]]),
                _mm256_set1_ps(D * tab.div255[blk[3]]),
                _mm256_set1_ps(D * tab.div255[blk[4]]),
                _mm256_set1_ps(D * tab.div255[blk[5]]),
            };
            unpack_sb_transposed(code, blk + 6, tab, e8p, qt);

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
        // Exact 32-lane XOR butterfly reduction (16, 8, 4, 2, 1) matching GPU warp_sum bit-for-bit
        for (int t = 0; t < nt; ++t) {
            const __m256 v16_lo = _mm256_add_ps(acc[t][0], acc[t][2]);
            const __m256 v16_hi = _mm256_add_ps(acc[t][1], acc[t][3]);
            const __m256 v8 = _mm256_add_ps(v16_lo, v16_hi);
            const __m128 v4 = _mm_add_ps(_mm256_castps256_ps128(v8), _mm256_extractf128_ps(v8, 1));
            const __m128 v2 = _mm_add_ps(v4, _mm_movehl_ps(v4, v4));
            const __m128 v1 = _mm_add_ss(v2, _mm_shuffle_ps(v2, v2, 1));
            out_base[static_cast<size_t>(t) * out_stride + (r - out_row_base)] = _mm_cvtss_f32(v1);
        }
    }
}

}  // namespace strata::q4lite::cpu
