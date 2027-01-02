// =============================================================================
// engine/src/nemochonk/nemochonk_cpu_kernels.cpp
//
// Multi-ISA quantized CPU kernels (`AVX-512BW/VNNI`, `AVX2 + AVXVNNI`,
// `ARM64 NEON`, portable scalar), hybrid P-core / E-core topology auto-tuner,
// and persistent `JoinWord`-coupled async expert worker pool.
// =============================================================================

#include "strata/nemochonk/nemochonk_cpu_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

#if defined(__AVX512F__) && defined(__AVX512BW__)
#include <immintrin.h>
#define STRATA_NC_AVX512 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define STRATA_NC_AVX2 1
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif
#if (defined(_MSC_VER) && _MSC_VER >= 1930) || (defined(__clang__) && __clang_major__ >= 12) || \
    (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 11)
#define STRATA_NC_HAVE_AVXVNNI 1
#endif
#if (defined(_MSC_VER) && _MSC_VER >= 1938) || (defined(__clang__) && __clang_major__ >= 16) || \
    (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 13)
#define STRATA_NC_HAVE_AVXVNNI_INT8 1
#endif
#elif defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define STRATA_NC_NEON 1
#endif

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace strata::nemochonk {
namespace {

constexpr uint32_t kTileBatchM = 8u;

#if defined(STRATA_NC_AVX512) || defined(STRATA_NC_AVX2)
inline int32_t hsum256_epi32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}
#endif

#if defined(STRATA_NC_AVX2)
inline void avx2_unpack_2bit_16(const uint8_t* p, __m256i& u0, __m256i& u1) noexcept {
    const __m128i v    = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m128i m3   = _mm_set1_epi8(3);
    const __m128i a0   = _mm_and_si128(v, m3);
    const __m128i a1   = _mm_and_si128(_mm_srli_epi16(v, 2), m3);
    const __m128i a2   = _mm_and_si128(_mm_srli_epi16(v, 4), m3);
    const __m128i a3   = _mm_and_si128(_mm_srli_epi16(v, 6), m3);
    const __m128i p01l = _mm_unpacklo_epi8(a0, a1);
    const __m128i p01h = _mm_unpackhi_epi8(a0, a1);
    const __m128i p23l = _mm_unpacklo_epi8(a2, a3);
    const __m128i p23h = _mm_unpackhi_epi8(a2, a3);
    u0 = _mm256_set_m128i(_mm_unpackhi_epi16(p01l, p23l), _mm_unpacklo_epi16(p01l, p23l));
    u1 = _mm256_set_m128i(_mm_unpackhi_epi16(p01h, p23h), _mm_unpacklo_epi16(p01h, p23h));
}

inline void avx2_unpack_nibbles_32(const uint8_t* p, __m256i& u0, __m256i& u1) noexcept {
    const __m256i v   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i lo  = _mm256_and_si256(v, m0f);
    const __m256i hi  = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0f);
    const __m256i ul  = _mm256_unpacklo_epi8(lo, hi);
    const __m256i uh  = _mm256_unpackhi_epi8(lo, hi);
    u0 = _mm256_permute2x128_si256(ul, uh, 0x20);
    u1 = _mm256_permute2x128_si256(ul, uh, 0x31);
}

inline void avx2_unpack_flag_bytes_8(const uint8_t* p8, int value, __m256i& f0, __m256i& f1) noexcept {
    const __m256i t    = _mm256_broadcastsi128_si256(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p8)));
    const __m256i idx0 = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i idx1 = _mm256_setr_epi8(
        4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
        6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7);
    const __m256i sel = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ull));
    const __m256i val = _mm256_set1_epi8(static_cast<char>(value));
    f0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(t, idx0), sel), sel), val);
    f1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(t, idx1), sel), sel), val);
}
#endif

// Unpack a 64-weight subgroup `g in 0..3` of a superblock payload `pl` into `q_u8[64]`
// for unsigned codecs (`CODEC_S2_K..CODEC_S6_K`), OR `w_s8[64]` for signed codecs (`S2_E8P`, `S8_K`).
inline void unpack_sk_subgroup_u8(
    uint8_t        code_id,
    const uint8_t* pl,
    int            g,
    uint8_t        q_u8[64]
) noexcept {
    if (code_id == CODEC_S2_K) {
        const uint8_t* p = pl + g * 16;
        for (int i = 0; i < 16; ++i) {
            const uint8_t b = p[i];
            q_u8[4 * i + 0] = b & 0x03u;
            q_u8[4 * i + 1] = (b >> 2) & 0x03u;
            q_u8[4 * i + 2] = (b >> 4) & 0x03u;
            q_u8[4 * i + 3] = (b >> 6) & 0x03u;
        }
    } else if (code_id == CODEC_S3_K) {
        const uint8_t* p_lo = pl + g * 16;
        const uint8_t* p_hi = pl + 64 + g * 8;
        for (int i = 0; i < 16; ++i) {
            const uint8_t b = p_lo[i];
            q_u8[4 * i + 0] = b & 0x03u;
            q_u8[4 * i + 1] = (b >> 2) & 0x03u;
            q_u8[4 * i + 2] = (b >> 4) & 0x03u;
            q_u8[4 * i + 3] = (b >> 6) & 0x03u;
        }
        for (int m = 0; m < 8; ++m) {
            const uint8_t h = p_hi[m];
            for (int c = 0; c < 8; ++c) {
                q_u8[8 * m + c] |= static_cast<uint8_t>(((h >> c) & 0x01u) << 2);
            }
        }
    } else if (code_id == CODEC_S4_K) {
        const uint8_t* p = pl + g * 32;
        for (int i = 0; i < 32; ++i) {
            const uint8_t b = p[i];
            q_u8[2 * i + 0] = b & 0x0Fu;
            q_u8[2 * i + 1] = (b >> 4) & 0x0Fu;
        }
    } else if (code_id == CODEC_S5_K) {
        const uint8_t* p_lo = pl + g * 32;
        const uint8_t* p_hi = pl + 128 + g * 8;
        for (int i = 0; i < 32; ++i) {
            const uint8_t b = p_lo[i];
            q_u8[2 * i + 0] = b & 0x0Fu;
            q_u8[2 * i + 1] = (b >> 4) & 0x0Fu;
        }
        for (int m = 0; m < 8; ++m) {
            const uint8_t h = p_hi[m];
            for (int c = 0; c < 8; ++c) {
                q_u8[8 * m + c] |= static_cast<uint8_t>(((h >> c) & 0x01u) << 4);
            }
        }
    } else if (code_id == CODEC_S6_K) {
        const uint8_t* p_lo = pl + g * 32;
        const uint8_t* p_hi = pl + 128 + g * 16;
        for (int i = 0; i < 32; ++i) {
            const uint8_t b = p_lo[i];
            q_u8[2 * i + 0] = b & 0x0Fu;
            q_u8[2 * i + 1] = (b >> 4) & 0x0Fu;
        }
        for (int m = 0; m < 16; ++m) {
            const uint8_t h = p_hi[m];
            q_u8[4 * m + 0] |= static_cast<uint8_t>((h & 0x03u) << 4);
            q_u8[4 * m + 1] |= static_cast<uint8_t>(((h >> 2) & 0x03u) << 4);
            q_u8[4 * m + 2] |= static_cast<uint8_t>(((h >> 4) & 0x03u) << 4);
            q_u8[4 * m + 3] |= static_cast<uint8_t>(((h >> 6) & 0x03u) << 4);
        }
    }
}

inline void unpack_e8p_subgroup_s8(
    const uint8_t* pl,
    int            g,
    const uint8_t  tab[256][8],
    int8_t         w_s8[64]
) noexcept {
    const uint8_t* pg = pl + g * 16;
    for (int b8 = 0; b8 < 8; ++b8) {
        const uint8_t  idx8  = pg[2 * b8 + 0];
        const uint8_t  sgn8  = pg[2 * b8 + 1];
        const uint32_t gx_lo = ld32_u16(&tab[idx8][0]);
        const uint32_t gx_hi = ld32_u16(&tab[idx8][4]);
        const uint32_t sx_lo = signed8_e8p(gx_lo, static_cast<uint32_t>(sgn8 & 0x0Fu));
        const uint32_t sx_hi = signed8_e8p(gx_hi, static_cast<uint32_t>(sgn8 >> 4));
        std::memcpy(w_s8 + b8 * 8 + 0, &sx_lo, sizeof(uint32_t));
        std::memcpy(w_s8 + b8 * 8 + 4, &sx_hi, sizeof(uint32_t));
    }
}

// -----------------------------------------------------------------------------
// MXFP4 (`G32`) Multi-Token Kernels (`m_tile <= 8`)
// -----------------------------------------------------------------------------
void gemm_mxfp4_tile(
    const uint8_t*       weight_plane,
    const uint8_t*       scale_plane,
    const BlockQ8_1_G32* const x_rows[kTileBatchM],
    const uint8_t*       tile128_nz,
    uint32_t             m_tile,
    uint32_t             N_out,
    uint32_t             K_in,
    float*               y_out_base,
    uint32_t             y_stride
) noexcept {
    const uint32_t k_half = K_in / 2u;
    const uint32_t k_blk  = K_in / kMxfp4BlockWeights;

#if defined(STRATA_NC_AVX512)
    const __m256i lut256 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kMxfp4DoubledInt8Lut)));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
#if defined(__AVX512VNNI__)
    const __m512i bias12 = _mm512_set1_epi8(12);
#else
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
#elif defined(STRATA_NC_AVX2)
    const __m256i lut256 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kMxfp4DoubledInt8Lut)));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
#if defined(__AVXVNNI__)
    const __m256i bias12 = _mm256_set1_epi8(12);
#else
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
#elif defined(STRATA_NC_NEON) && defined(__aarch64__)
    const int8x16_t lut128 = vld1q_s8(kMxfp4DoubledInt8Lut);
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
#endif

    for (uint32_t r = 0; r < N_out; ++r) {
        const uint8_t* w_row = weight_plane + static_cast<size_t>(r) * k_half;
        const uint8_t* s_row = scale_plane  + static_cast<size_t>(r) * k_blk;
        float acc[kTileBatchM]{};

        for (uint32_t b = 0; b < k_blk; ++b) {
            if (tile128_nz && tile128_nz[b >> 2] == 0u) {
                continue;
            }
            const float half_sc = std::ldexp(1.0f, static_cast<int>(s_row[b]) - 128);
            const uint8_t* wb = w_row + static_cast<size_t>(b) * 16u;

#if defined(STRATA_NC_AVX512)
            const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb));
            const __m128i lo    = _mm_and_si128(raw16, mask0f);
            const __m128i hi    = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask0f);
            const __m256i idx   = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
            const __m256i w2x   = _mm256_shuffle_epi8(lut256, idx);
#if defined(__AVX512VNNI__)
            const __m512i w_u8  = _mm512_add_epi8(_mm512_zextsi256_si512(w2x), bias12);
            for (uint32_t t = 0; t < m_tile; ++t) {
                const BlockQ8_1_G32& xb = x_rows[t][b];
                if (xb.d == 0.0f) continue;
                const __m256i x256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                const __m512i dp   = _mm512_dpbusd_epi32(
                    _mm512_setzero_si512(), w_u8, _mm512_zextsi256_si512(x256));
                const int32_t isum = _mm512_reduce_add_epi32(dp) - 12 * static_cast<int32_t>(xb.sum_q);
                acc[t] += (half_sc * xb.d) * static_cast<float>(isum);
            }
#else
            const __m256i aw = _mm256_abs_epi8(w2x);
            for (uint32_t t = 0; t < m_tile; ++t) {
                const BlockQ8_1_G32& xb = x_rows[t][b];
                if (xb.d == 0.0f) continue;
                const __m256i x256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                const __m256i prod = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(x256, w2x));
                const int32_t isum = hsum256_epi32(_mm256_madd_epi16(prod, ones16));
                acc[t] += (half_sc * xb.d) * static_cast<float>(isum);
            }
#endif
#elif defined(STRATA_NC_AVX2)
            const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb));
            const __m128i lo    = _mm_and_si128(raw16, mask0f);
            const __m128i hi    = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask0f);
            const __m256i idx   = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
            const __m256i w2x   = _mm256_shuffle_epi8(lut256, idx);
#if defined(__AVXVNNI__)
            const __m256i w_u8  = _mm256_add_epi8(w2x, bias12);
            for (uint32_t t = 0; t < m_tile; ++t) {
                const BlockQ8_1_G32& xb = x_rows[t][b];
                if (xb.d == 0.0f) continue;
                const __m256i x256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                const __m256i dp   = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w_u8, x256);
                const int32_t isum = hsum256_epi32(dp) - 12 * static_cast<int32_t>(xb.sum_q);
                acc[t] += (half_sc * xb.d) * static_cast<float>(isum);
            }
#else
            const __m256i aw = _mm256_abs_epi8(w2x);
            for (uint32_t t = 0; t < m_tile; ++t) {
                const BlockQ8_1_G32& xb = x_rows[t][b];
                if (xb.d == 0.0f) continue;
                const __m256i x256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                const __m256i prod = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(x256, w2x));
                const int32_t isum = hsum256_epi32(_mm256_madd_epi16(prod, ones16));
                acc[t] += (half_sc * xb.d) * static_cast<float>(isum);
            }
#endif
#elif defined(STRATA_NC_NEON) && defined(__aarch64__)
            const uint8x16_t raw = vld1q_u8(wb);
            const uint8x16_t lo  = vandq_u8(raw, mask0f);
            const uint8x16_t hi  = vshrq_n_u8(raw, 4);
            const uint8x16_t idx0 = vzip1q_u8(lo, hi);
            const uint8x16_t idx1 = vzip2q_u8(lo, hi);
            const int8x16_t  w0   = vqtbl1q_s8(lut128, idx0);
            const int8x16_t  w1   = vqtbl1q_s8(lut128, idx1);
            for (uint32_t t = 0; t < m_tile; ++t) {
                const BlockQ8_1_G32& xb = x_rows[t][b];
                if (xb.d == 0.0f) continue;
                const int8x16_t x0 = vld1q_s8(xb.qs + 0);
                const int8x16_t x1 = vld1q_s8(xb.qs + 16);
#if defined(__ARM_FEATURE_DOTPROD)
                int32x4_t s = vdotq_s32(vdupq_n_s32(0), w0, x0);
                s = vdotq_s32(s, w1, x1);
                const int32_t isum = vaddvq_s32(s);
#else
                int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
                p0 = vmlal_s8(p0, vget_high_s8(w0), vget_high_s8(x0));
                int16x8_t p1 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
                p1 = vmlal_s8(p1, vget_high_s8(w1), vget_high_s8(x1));
                const int32x4_t s = vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1));
                const int32_t isum = vaddvq_s32(s);
#endif
                acc[t] += (half_sc * xb.d) * static_cast<float>(isum);
            }
#else
            int8_t w2x[32];
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint8_t bv = wb[j];
                w2x[2u * j + 0u] = kMxfp4DoubledInt8Lut[bv & 0x0Fu];
                w2x[2u * j + 1u] = kMxfp4DoubledInt8Lut[(bv >> 4) & 0x0Fu];
            }
            for (uint32_t t = 0; t < m_tile; ++t) {
                const BlockQ8_1_G32& xb = x_rows[t][b];
                if (xb.d == 0.0f) continue;
                int32_t isum = 0;
                for (uint32_t j = 0; j < 32u; ++j) {
                    isum += static_cast<int32_t>(w2x[j]) * static_cast<int32_t>(xb.qs[j]);
                }
                acc[t] += (half_sc * xb.d) * static_cast<float>(isum);
            }
#endif
        }

        for (uint32_t t = 0; t < m_tile; ++t) {
            y_out_base[static_cast<size_t>(t) * y_stride + r] = acc[t];
        }
    }
}

// -----------------------------------------------------------------------------
// Superblock (`G64`: `S2_E8P`, `S2_K..S6_K`, `S8_K`) Multi-Token Kernels
// -----------------------------------------------------------------------------
void gemm_sk_tile(
    const uint8_t*       weight_bytes,
    uint8_t              code_id,
    const BlockQ8_1_G64* const x_rows[kTileBatchM],
    const uint8_t*       half_sb_nz,
    uint32_t             m_tile,
    uint32_t             N_out,
    uint32_t             K_in,
    const uint8_t        e8p_tab[256][8],
    float*               y_out_base,
    uint32_t             y_stride
) noexcept {
    const uint32_t n_sb      = K_in / kSuperblockWeights;
    const uint32_t sb_bytes  = codec_bytes_per_256(code_id);
    const size_t   row_bytes = static_cast<size_t>(n_sb) * sb_bytes;

    float half = 0.0f;
    switch (code_id) {
        case CODEC_S2_K: half = 1.5f;  break;
        case CODEC_S3_K: half = 3.5f;  break;
        case CODEC_S4_K: half = 7.5f;  break;
        case CODEC_S5_K: half = 15.5f; break;
        case CODEC_S6_K: half = 31.5f; break;
        default:         half = 0.0f;  break;
    }

#if defined(STRATA_NC_AVX512)
    const __m512i zero512 = _mm512_setzero_si512();
#if defined(__AVX512VNNI__)
    const __m512i bias80  = _mm512_set1_epi8(static_cast<char>(0x80));
    const __m512i bias4   = _mm512_set1_epi8(4);
#else
    const __m512i ones16  = _mm512_set1_epi16(1);
#endif
#elif defined(STRATA_NC_AVX2)
#if defined(__AVXVNNI__)
    const __m256i bias80  = _mm256_set1_epi8(static_cast<char>(0x80));
    const __m256i bias4   = _mm256_set1_epi8(4);
#else
    const __m256i ones16  = _mm256_set1_epi16(1);
#endif
#endif

    for (uint32_t r = 0; r < N_out; ++r) {
        const uint8_t* row_ptr = weight_bytes + static_cast<size_t>(r) * row_bytes;
        float acc[kTileBatchM]{};

        for (uint32_t sb = 0; sb < n_sb; ++sb) {
            if (half_sb_nz && half_sb_nz[2u * sb + 0u] == 0u && half_sb_nz[2u * sb + 1u] == 0u) {
                continue;
            }
            const uint8_t* bp = row_ptr + static_cast<size_t>(sb) * sb_bytes;
            uint16_t d_bits = 0;
            std::memcpy(&d_bits, bp, sizeof(uint16_t));
            const float    d_eff = fp16_to_fp32(d_bits);
            const uint8_t* pl    = bp + 6u;

            for (int g = 0; g < 4; ++g) {
                if (half_sb_nz && half_sb_nz[2u * sb + static_cast<uint32_t>(g >> 1)] == 0u) {
                    continue;
                }
                const float    eff = d_eff * (static_cast<float>(bp[2 + g]) / 255.0f);
                const uint32_t xb_idx = sb * 4u + static_cast<uint32_t>(g);

                if (code_id == CODEC_S8_K) {
                    const int8_t* wg = reinterpret_cast<const int8_t*>(pl + g * 64);
#if defined(STRATA_NC_AVX512)
                    const __m512i w = _mm512_loadu_si512(wg);
#if defined(__AVX512VNNI__)
                    const __m512i wu = _mm512_xor_si512(w, bias80);
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const __m512i vx = _mm512_loadu_si512(xb.qs);
                        const __m512i dp = _mm512_dpbusd_epi32(zero512, wu, vx);
                        const int32_t isum = _mm512_reduce_add_epi32(dp) - 128 * static_cast<int32_t>(xb.sum_q);
                        acc[t] += (eff * xb.d) * static_cast<float>(isum);
                    }
#else
                    const __m512i   aw  = _mm512_abs_epi8(w);
                    const __mmask64 neg = _mm512_cmplt_epi8_mask(w, zero512);
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const __m512i vx   = _mm512_loadu_si512(xb.qs);
                        const __m512i sx   = _mm512_mask_sub_epi8(vx, neg, zero512, vx);
                        const __m512i prod = _mm512_maddubs_epi16(aw, sx);
                        const int32_t isum = _mm512_reduce_add_epi32(_mm512_madd_epi16(prod, ones16));
                        acc[t] += (eff * xb.d) * static_cast<float>(isum);
                    }
#endif
#elif defined(STRATA_NC_AVX2)
                    const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wg + 0));
                    const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wg + 32));
#if defined(__AVXVNNI__)
                    const __m256i wu0 = _mm256_xor_si256(w0, bias80);
                    const __m256i wu1 = _mm256_xor_si256(w1, bias80);
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 0));
                        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 32));
                        __m256i dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu0, x0);
                        dp         = _mm256_dpbusd_epi32(dp, wu1, x1);
                        const int32_t isum = hsum256_epi32(dp) - 128 * static_cast<int32_t>(xb.sum_q);
                        acc[t] += (eff * xb.d) * static_cast<float>(isum);
                    }
#else
                    const __m256i aw0 = _mm256_abs_epi8(w0);
                    const __m256i aw1 = _mm256_abs_epi8(w1);
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 0));
                        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 32));
                        const __m256i p0 = _mm256_maddubs_epi16(aw0, _mm256_sign_epi8(x0, w0));
                        const __m256i p1 = _mm256_maddubs_epi16(aw1, _mm256_sign_epi8(x1, w1));
                        const __m256i s  = _mm256_add_epi32(_mm256_madd_epi16(p0, ones16), _mm256_madd_epi16(p1, ones16));
                        const int32_t isum = hsum256_epi32(s);
                        acc[t] += (eff * xb.d) * static_cast<float>(isum);
                    }
#endif
#elif defined(STRATA_NC_NEON) && defined(__aarch64__)
                    const int8x16_t w0 = vld1q_s8(wg + 0);
                    const int8x16_t w1 = vld1q_s8(wg + 16);
                    const int8x16_t w2 = vld1q_s8(wg + 32);
                    const int8x16_t w3 = vld1q_s8(wg + 48);
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const int8x16_t x0 = vld1q_s8(xb.qs + 0);
                        const int8x16_t x1 = vld1q_s8(xb.qs + 16);
                        const int8x16_t x2 = vld1q_s8(xb.qs + 32);
                        const int8x16_t x3 = vld1q_s8(xb.qs + 48);
#if defined(__ARM_FEATURE_DOTPROD)
                        int32x4_t s0 = vdotq_s32(vdupq_n_s32(0), w0, x0);
                        int32x4_t s1 = vdotq_s32(vdupq_n_s32(0), w1, x1);
                        s0 = vdotq_s32(s0, w2, x2);
                        s1 = vdotq_s32(s1, w3, x3);
                        const int32_t isum = vaddvq_s32(vaddq_s32(s0, s1));
#else
                        int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
                        p0 = vmlal_s8(p0, vget_high_s8(w0), vget_high_s8(x0));
                        int16x8_t p1 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
                        p1 = vmlal_s8(p1, vget_high_s8(w1), vget_high_s8(x1));
                        int16x8_t p2 = vmull_s8(vget_low_s8(w2), vget_low_s8(x2));
                        p2 = vmlal_s8(p2, vget_high_s8(w2), vget_high_s8(x2));
                        int16x8_t p3 = vmull_s8(vget_low_s8(w3), vget_low_s8(x3));
                        p3 = vmlal_s8(p3, vget_high_s8(w3), vget_high_s8(x3));
                        const int32x4_t s = vaddq_s32(
                            vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                            vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
                        const int32_t isum = vaddvq_s32(s);
#endif
                        acc[t] += (eff * xb.d) * static_cast<float>(isum);
                    }
#else
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        int32_t isum = 0;
                        for (int i = 0; i < 64; ++i) {
                            isum += static_cast<int32_t>(wg[i]) * static_cast<int32_t>(xb.qs[i]);
                        }
                        acc[t] += (eff * xb.d) * static_cast<float>(isum);
                    }
#endif
                } else if (code_id == CODEC_S2_E8P) {
                    alignas(64) int8_t w_s8[64];
                    unpack_e8p_subgroup_s8(pl, g, e8p_tab, w_s8);
#if defined(STRATA_NC_AVX512)
                    const __m512i w = _mm512_loadu_si512(w_s8);
#if defined(__AVX512VNNI__)
                    const __m512i wu = _mm512_add_epi8(w, bias4);
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const __m512i vx = _mm512_loadu_si512(xb.qs);
                        const __m512i dp = _mm512_dpbusd_epi32(zero512, wu, vx);
                        const int32_t isum = _mm512_reduce_add_epi32(dp) - 4 * static_cast<int32_t>(xb.sum_q);
                        acc[t] += (eff * xb.d) * static_cast<float>(isum);
                    }
#else
                    const __m512i   aw  = _mm512_abs_epi8(w);
                    const __mmask64 neg = _mm512_cmplt_epi8_mask(w, zero512);
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const __m512i vx   = _mm512_loadu_si512(xb.qs);
                        const __m512i sx   = _mm512_mask_sub_epi8(vx, neg, zero512, vx);
                        const __m512i prod = _mm512_maddubs_epi16(aw, sx);
                        const int32_t isum = _mm512_reduce_add_epi32(_mm512_madd_epi16(prod, ones16));
                        acc[t] += (eff * xb.d) * static_cast<float>(isum);
                    }
#endif
#elif defined(STRATA_NC_AVX2)
                    const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_s8 + 0));
                    const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_s8 + 32));
#if defined(__AVXVNNI__)
                    const __m256i wu0 = _mm256_add_epi8(w0, bias4);
                    const __m256i wu1 = _mm256_add_epi8(w1, bias4);
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 0));
                        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 32));
                        __m256i dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu0, x0);
                        dp         = _mm256_dpbusd_epi32(dp, wu1, x1);
                        const int32_t isum = hsum256_epi32(dp) - 4 * static_cast<int32_t>(xb.sum_q);
                        acc[t] += (eff * xb.d) * static_cast<float>(isum);
                    }
#else
                    const __m256i aw0 = _mm256_abs_epi8(w0);
                    const __m256i aw1 = _mm256_abs_epi8(w1);
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 0));
                        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 32));
                        const __m256i p0 = _mm256_maddubs_epi16(aw0, _mm256_sign_epi8(x0, w0));
                        const __m256i p1 = _mm256_maddubs_epi16(aw1, _mm256_sign_epi8(x1, w1));
                        const __m256i s  = _mm256_add_epi32(_mm256_madd_epi16(p0, ones16), _mm256_madd_epi16(p1, ones16));
                        const int32_t isum = hsum256_epi32(s);
                        acc[t] += (eff * xb.d) * static_cast<float>(isum);
                    }
#endif
#elif defined(STRATA_NC_NEON) && defined(__aarch64__)
                    const int8x16_t w0 = vld1q_s8(w_s8 + 0);
                    const int8x16_t w1 = vld1q_s8(w_s8 + 16);
                    const int8x16_t w2 = vld1q_s8(w_s8 + 32);
                    const int8x16_t w3 = vld1q_s8(w_s8 + 48);
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const int8x16_t x0 = vld1q_s8(xb.qs + 0);
                        const int8x16_t x1 = vld1q_s8(xb.qs + 16);
                        const int8x16_t x2 = vld1q_s8(xb.qs + 32);
                        const int8x16_t x3 = vld1q_s8(xb.qs + 48);
#if defined(__ARM_FEATURE_DOTPROD)
                        int32x4_t s0 = vdotq_s32(vdupq_n_s32(0), w0, x0);
                        int32x4_t s1 = vdotq_s32(vdupq_n_s32(0), w1, x1);
                        s0 = vdotq_s32(s0, w2, x2);
                        s1 = vdotq_s32(s1, w3, x3);
                        const int32_t isum = vaddvq_s32(vaddq_s32(s0, s1));
#else
                        int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
                        p0 = vmlal_s8(p0, vget_high_s8(w0), vget_high_s8(x0));
                        int16x8_t p1 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
                        p1 = vmlal_s8(p1, vget_high_s8(w1), vget_high_s8(x1));
                        int16x8_t p2 = vmull_s8(vget_low_s8(w2), vget_low_s8(x2));
                        p2 = vmlal_s8(p2, vget_high_s8(w2), vget_high_s8(x2));
                        int16x8_t p3 = vmull_s8(vget_low_s8(w3), vget_low_s8(x3));
                        p3 = vmlal_s8(p3, vget_high_s8(w3), vget_high_s8(x3));
                        const int32x4_t s = vaddq_s32(
                            vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                            vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
                        const int32_t isum = vaddvq_s32(s);
#endif
                        acc[t] += (eff * xb.d) * static_cast<float>(isum);
                    }
#else
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        int32_t isum = 0;
                        for (int i = 0; i < 64; ++i) {
                            isum += static_cast<int32_t>(w_s8[i]) * static_cast<int32_t>(xb.qs[i]);
                        }
                        acc[t] += (eff * xb.d) * static_cast<float>(isum);
                    }
#endif
                } else {
                    // Unsigned centered superblock codecs: CODEC_S2_K .. CODEC_S6_K
#if defined(STRATA_NC_AVX512)
                    __m512i qv{};
                    if (code_id == CODEC_S2_K || code_id == CODEC_S3_K) {
                        const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pl + g * 16));
                        const __m512i w32 = _mm512_cvtepu8_epi32(b16);
                        const __m512i m3  = _mm512_set1_epi32(0x03);
                        const __m512i q0  = _mm512_and_si512(w32, m3);
                        const __m512i q1  = _mm512_and_si512(_mm512_srli_epi32(w32, 2), m3);
                        const __m512i q2  = _mm512_and_si512(_mm512_srli_epi32(w32, 4), m3);
                        const __m512i q3  = _mm512_srli_epi32(w32, 6);
                        qv = _mm512_or_si512(
                            _mm512_or_si512(q0, _mm512_slli_epi32(q1, 8)),
                            _mm512_or_si512(_mm512_slli_epi32(q2, 16), _mm512_slli_epi32(q3, 24)));
                        if (code_id == CODEC_S3_K) {
                            uint64_t mask64 = 0;
                            std::memcpy(&mask64, pl + 64 + g * 8, sizeof(uint64_t));
                            qv = _mm512_or_si512(
                                qv, _mm512_maskz_mov_epi8(static_cast<__mmask64>(mask64), _mm512_set1_epi8(4)));
                        }
                    } else {
                        const __m256i b32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + g * 32));
                        const __m512i w16 = _mm512_cvtepu8_epi16(b32);
                        const __m512i q0  = _mm512_and_si512(w16, _mm512_set1_epi16(0x000F));
                        const __m512i q1  = _mm512_slli_epi16(_mm512_srli_epi16(w16, 4), 8);
                        qv = _mm512_or_si512(q0, q1);
                        if (code_id == CODEC_S5_K) {
                            uint64_t mask64 = 0;
                            std::memcpy(&mask64, pl + 128 + g * 8, sizeof(uint64_t));
                            qv = _mm512_or_si512(
                                qv, _mm512_maskz_mov_epi8(static_cast<__mmask64>(mask64), _mm512_set1_epi8(16)));
                        } else if (code_id == CODEC_S6_K) {
                            const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pl + 128 + g * 16));
                            const __m512i w32 = _mm512_cvtepu8_epi32(b16);
                            const __m512i m3  = _mm512_set1_epi32(0x03);
                            const __m512i h0  = _mm512_and_si512(w32, m3);
                            const __m512i h1  = _mm512_and_si512(_mm512_srli_epi32(w32, 2), m3);
                            const __m512i h2  = _mm512_and_si512(_mm512_srli_epi32(w32, 4), m3);
                            const __m512i h3  = _mm512_srli_epi32(w32, 6);
                            const __m512i hi  = _mm512_or_si512(
                                _mm512_or_si512(h0, _mm512_slli_epi32(h1, 8)),
                                _mm512_or_si512(_mm512_slli_epi32(h2, 16), _mm512_slli_epi32(h3, 24)));
                            qv = _mm512_or_si512(qv, _mm512_slli_epi16(hi, 4));
                        }
                    }
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const __m512i vx = _mm512_loadu_si512(xb.qs);
#if defined(__AVX512VNNI__)
                        const int32_t isum = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(zero512, qv, vx));
#else
                        const __m512i prod = _mm512_maddubs_epi16(qv, vx);
                        const int32_t isum = _mm512_reduce_add_epi32(_mm512_madd_epi16(prod, ones16));
#endif
                        acc[t] += (eff * xb.d) * (static_cast<float>(isum) - half * xb.sum_q);
                    }
#elif defined(STRATA_NC_AVX2)
                    __m256i q0{}, q1{};
                    if (code_id == CODEC_S2_K) {
                        avx2_unpack_2bit_16(pl + g * 16, q0, q1);
                    } else if (code_id == CODEC_S3_K) {
                        __m256i f0{}, f1{};
                        avx2_unpack_2bit_16(pl + g * 16, q0, q1);
                        avx2_unpack_flag_bytes_8(pl + 64 + g * 8, 4, f0, f1);
                        q0 = _mm256_or_si256(q0, f0);
                        q1 = _mm256_or_si256(q1, f1);
                    } else if (code_id == CODEC_S4_K) {
                        avx2_unpack_nibbles_32(pl + g * 32, q0, q1);
                    } else if (code_id == CODEC_S5_K) {
                        __m256i f0{}, f1{};
                        avx2_unpack_nibbles_32(pl + g * 32, q0, q1);
                        avx2_unpack_flag_bytes_8(pl + 128 + g * 8, 16, f0, f1);
                        q0 = _mm256_or_si256(q0, f0);
                        q1 = _mm256_or_si256(q1, f1);
                    } else {
                        __m256i h0{}, h1{};
                        avx2_unpack_nibbles_32(pl + g * 32, q0, q1);
                        avx2_unpack_2bit_16(pl + 128 + g * 16, h0, h1);
                        q0 = _mm256_or_si256(q0, _mm256_slli_epi16(h0, 4));
                        q1 = _mm256_or_si256(q1, _mm256_slli_epi16(h1, 4));
                    }
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 0));
                        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 32));
#if defined(__AVXVNNI__)
                        __m256i dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q0, x0);
                        dp         = _mm256_dpbusd_epi32(dp, q1, x1);
                        const int32_t isum = hsum256_epi32(dp);
#else
                        const __m256i p0 = _mm256_maddubs_epi16(q0, x0);
                        const __m256i p1 = _mm256_maddubs_epi16(q1, x1);
                        const __m256i s  = _mm256_add_epi32(_mm256_madd_epi16(p0, ones16), _mm256_madd_epi16(p1, ones16));
                        const int32_t isum = hsum256_epi32(s);
#endif
                        acc[t] += (eff * xb.d) * (static_cast<float>(isum) - half * xb.sum_q);
                    }
#elif defined(STRATA_NC_NEON) && defined(__aarch64__)
                    alignas(16) uint8_t q_u8[64];
                    unpack_sk_subgroup_u8(code_id, pl, g, q_u8);
                    // Values in q_u8 are <= 63 <= 127, so signed int8 interpretation is exact.
                    const int8x16_t w0 = vreinterpretq_s8_u8(vld1q_u8(q_u8 + 0));
                    const int8x16_t w1 = vreinterpretq_s8_u8(vld1q_u8(q_u8 + 16));
                    const int8x16_t w2 = vreinterpretq_s8_u8(vld1q_u8(q_u8 + 32));
                    const int8x16_t w3 = vreinterpretq_s8_u8(vld1q_u8(q_u8 + 48));
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const int8x16_t x0 = vld1q_s8(xb.qs + 0);
                        const int8x16_t x1 = vld1q_s8(xb.qs + 16);
                        const int8x16_t x2 = vld1q_s8(xb.qs + 32);
                        const int8x16_t x3 = vld1q_s8(xb.qs + 48);
#if defined(__ARM_FEATURE_DOTPROD)
                        int32x4_t s0 = vdotq_s32(vdupq_n_s32(0), w0, x0);
                        int32x4_t s1 = vdotq_s32(vdupq_n_s32(0), w1, x1);
                        s0 = vdotq_s32(s0, w2, x2);
                        s1 = vdotq_s32(s1, w3, x3);
                        const int32_t isum = vaddvq_s32(vaddq_s32(s0, s1));
#else
                        int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
                        p0 = vmlal_s8(p0, vget_high_s8(w0), vget_high_s8(x0));
                        int16x8_t p1 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
                        p1 = vmlal_s8(p1, vget_high_s8(w1), vget_high_s8(x1));
                        int16x8_t p2 = vmull_s8(vget_low_s8(w2), vget_low_s8(x2));
                        p2 = vmlal_s8(p2, vget_high_s8(w2), vget_high_s8(x2));
                        int16x8_t p3 = vmull_s8(vget_low_s8(w3), vget_low_s8(x3));
                        p3 = vmlal_s8(p3, vget_high_s8(w3), vget_high_s8(x3));
                        const int32x4_t s = vaddq_s32(
                            vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                            vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
                        const int32_t isum = vaddvq_s32(s);
#endif
                        acc[t] += (eff * xb.d) * (static_cast<float>(isum) - half * xb.sum_q);
                    }
#else
                    uint8_t q_u8[64];
                    unpack_sk_subgroup_u8(code_id, pl, g, q_u8);
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        int32_t isum = 0;
                        for (int i = 0; i < 64; ++i) {
                            isum += static_cast<int32_t>(q_u8[i]) * static_cast<int32_t>(xb.qs[i]);
                        }
                        acc[t] += (eff * xb.d) * (static_cast<float>(isum) - half * xb.sum_q);
                    }
#endif
                }
            }
        }

        for (uint32_t t = 0; t < m_tile; ++t) {
            y_out_base[static_cast<size_t>(t) * y_stride + r] = acc[t];
        }
    }
}

#if defined(STRATA_NC_AVX2) && defined(STRATA_NC_HAVE_AVXVNNI)
// Runtime probe: 0 = AVX2 only, 1 = VEX AVX-VNNI (leaf 7.1 EAX[4]), 2 = + AVX-VNNI-INT8 (EDX[4])
int nc_pack_vnni_tier() noexcept {
    static const int tier = []() -> int {
        const char* no_vnni = std::getenv("STRATA_NO_AVXVNNI");
        if (no_vnni && no_vnni[0] == '1') return 0;
        const char* force_isa = std::getenv("STRATA_FORCE_ISA");
        if (force_isa && std::strcmp(force_isa, "avx2") == 0) return 0;
        unsigned r[4] = {0, 0, 0, 0};
        auto cpuid = [&](unsigned leaf, unsigned sub) {
#if defined(_MSC_VER)
            int x[4];
            __cpuidex(x, static_cast<int>(leaf), static_cast<int>(sub));
            for (int i = 0; i < 4; ++i) r[i] = static_cast<unsigned>(x[i]);
#else
            __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
        };
        cpuid(0, 0);
        if (r[0] < 7) return 0;
        cpuid(1, 0);
        if (!((r[2] >> 27) & 1u) || !((r[2] >> 12) & 1u) || !((r[2] >> 29) & 1u)) return 0;
#if defined(_MSC_VER)
        const unsigned long long xcr0 = _xgetbv(0);
#else
        unsigned lo = 0, hi = 0;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        const unsigned long long xcr0 = (static_cast<unsigned long long>(hi) << 32) | lo;
#endif
        if ((xcr0 & 0x6u) != 0x6u) return 0;
        cpuid(7, 0);
        if (!((r[1] >> 5) & 1u) || r[0] < 1) return 0;
        cpuid(7, 1);
        if (!((r[0] >> 4) & 1u)) return 0;
        if (force_isa && std::strcmp(force_isa, "avxvnni") == 0) return 1;
#if defined(STRATA_NC_HAVE_AVXVNNI_INT8)
        if ((r[3] >> 4) & 1u) return 2;
#endif
        return 1;
    }();
    return tier;
}

#if defined(__GNUC__) || defined(__clang__)
#define STRATA_NC_VNNI_FN __attribute__((target("avxvnni")))
#define STRATA_NC_VNNI_I8_FN __attribute__((target("avxvnni,avxvnniint8")))
#else
#define STRATA_NC_VNNI_FN
#define STRATA_NC_VNNI_I8_FN
#endif

STRATA_NC_VNNI_FN void gemm_mxfp4_tile_avxvnni(
    const uint8_t* weight_plane, const uint8_t* scale_plane,
    const BlockQ8_1_G32* const x_rows[kTileBatchM], const uint8_t* tile128_nz,
    uint32_t m_tile, uint32_t N_out, uint32_t K_in, float* y_out_base, uint32_t y_stride
) noexcept {
    const uint32_t k_blk = K_in / kMxfp4BlockWeights;
    const uint32_t k_half = K_in / 2u;
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kMxfp4DoubledInt8Lut));
    const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i bias12 = _mm256_set1_epi8(12);
    for (uint32_t r = 0; r < N_out; ++r) {
        const uint8_t* w_row = weight_plane + static_cast<size_t>(r) * k_half;
        const uint8_t* s_row = scale_plane + static_cast<size_t>(r) * k_blk;
        float acc[kTileBatchM]{};
        for (uint32_t b = 0; b < k_blk; ++b) {
            if (tile128_nz && tile128_nz[b >> 2] == 0u) continue;
            const float half_sc = std::ldexp(1.0f, static_cast<int>(s_row[b]) - 128);
            const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_row + static_cast<size_t>(b) * 16u));
            const __m128i lo = _mm_and_si128(raw16, mask0f);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask0f);
            const __m256i idx = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
            const __m256i w_u8 = _mm256_add_epi8(_mm256_shuffle_epi8(lut256, idx), bias12);
            for (uint32_t t = 0; t < m_tile; ++t) {
                const BlockQ8_1_G32& xb = x_rows[t][b];
                if (xb.d == 0.0f) continue;
                const __m256i x256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                const __m256i dp = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w_u8, x256);
                const int32_t isum = hsum256_epi32(dp) - 12 * static_cast<int32_t>(xb.sum_q);
                acc[t] += (half_sc * xb.d) * static_cast<float>(isum);
            }
        }
        for (uint32_t t = 0; t < m_tile; ++t) y_out_base[static_cast<size_t>(t) * y_stride + r] = acc[t];
    }
}

#if defined(STRATA_NC_HAVE_AVXVNNI_INT8)
STRATA_NC_VNNI_I8_FN void gemm_mxfp4_tile_avxvnni_i8(
    const uint8_t* weight_plane, const uint8_t* scale_plane,
    const BlockQ8_1_G32* const x_rows[kTileBatchM], const uint8_t* tile128_nz,
    uint32_t m_tile, uint32_t N_out, uint32_t K_in, float* y_out_base, uint32_t y_stride
) noexcept {
    const uint32_t k_blk = K_in / kMxfp4BlockWeights;
    const uint32_t k_half = K_in / 2u;
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kMxfp4DoubledInt8Lut));
    const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    for (uint32_t r = 0; r < N_out; ++r) {
        const uint8_t* w_row = weight_plane + static_cast<size_t>(r) * k_half;
        const uint8_t* s_row = scale_plane + static_cast<size_t>(r) * k_blk;
        float acc[kTileBatchM]{};
        for (uint32_t b = 0; b < k_blk; ++b) {
            if (tile128_nz && tile128_nz[b >> 2] == 0u) continue;
            const float half_sc = std::ldexp(1.0f, static_cast<int>(s_row[b]) - 128);
            const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_row + static_cast<size_t>(b) * 16u));
            const __m128i lo = _mm_and_si128(raw16, mask0f);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask0f);
            const __m256i idx = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
            const __m256i w2x = _mm256_shuffle_epi8(lut256, idx);
            for (uint32_t t = 0; t < m_tile; ++t) {
                const BlockQ8_1_G32& xb = x_rows[t][b];
                if (xb.d == 0.0f) continue;
                const __m256i x256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                const __m256i dp = _mm256_dpbssd_epi32(_mm256_setzero_si256(), w2x, x256);
                acc[t] += (half_sc * xb.d) * static_cast<float>(hsum256_epi32(dp));
            }
        }
        for (uint32_t t = 0; t < m_tile; ++t) y_out_base[static_cast<size_t>(t) * y_stride + r] = acc[t];
    }
}

STRATA_NC_VNNI_I8_FN void gemm_sk_s8k_tile_avxvnni_i8(
    const uint8_t* weight_bytes,
    const BlockQ8_1_G64* const x_rows[kTileBatchM], const uint8_t* half_sb_nz,
    uint32_t m_tile, uint32_t N_out, uint32_t K_in,
    float* y_out_base, uint32_t y_stride
) noexcept {
    const uint32_t n_sb = K_in / kSuperblockWeights;
    const uint32_t sb_bytes = codec_bytes_per_256(CODEC_S8_K);
    const size_t row_bytes = static_cast<size_t>(n_sb) * sb_bytes;
    for (uint32_t r = 0; r < N_out; ++r) {
        const uint8_t* row_ptr = weight_bytes + static_cast<size_t>(r) * row_bytes;
        float acc[kTileBatchM]{};
        for (uint32_t sb = 0; sb < n_sb; ++sb) {
            if (half_sb_nz && half_sb_nz[2u * sb + 0u] == 0u && half_sb_nz[2u * sb + 1u] == 0u) continue;
            const uint8_t* bp = row_ptr + static_cast<size_t>(sb) * sb_bytes;
            uint16_t d_bits = 0;
            std::memcpy(&d_bits, bp, sizeof(uint16_t));
            const float d_eff = fp16_to_fp32(d_bits);
            const uint8_t* pl = bp + 6u;
            for (int g = 0; g < 4; ++g) {
                if (half_sb_nz && half_sb_nz[2u * sb + static_cast<uint32_t>(g >> 1)] == 0u) continue;
                const float eff = d_eff * (static_cast<float>(bp[2 + g]) / 255.0f);
                const uint32_t xb_idx = sb * 4u + static_cast<uint32_t>(g);
                const int8_t* wg = reinterpret_cast<const int8_t*>(pl + g * 64);
                const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wg + 0));
                const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wg + 32));
                for (uint32_t t = 0; t < m_tile; ++t) {
                    const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                    if (xb.d == 0.0f) continue;
                    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 0));
                    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 32));
                    __m256i dp = _mm256_dpbssd_epi32(_mm256_setzero_si256(), w0, x0);
                    dp = _mm256_dpbssd_epi32(dp, w1, x1);
                    acc[t] += (eff * xb.d) * static_cast<float>(hsum256_epi32(dp));
                }
            }
        }
        for (uint32_t t = 0; t < m_tile; ++t) y_out_base[static_cast<size_t>(t) * y_stride + r] = acc[t];
    }
}
#endif

STRATA_NC_VNNI_FN void gemm_sk_tile_avxvnni(
    const uint8_t* weight_bytes, uint8_t code_id,
    const BlockQ8_1_G64* const x_rows[kTileBatchM], const uint8_t* half_sb_nz,
    uint32_t m_tile, uint32_t N_out, uint32_t K_in, const uint8_t e8p_tab[256][8],
    float* y_out_base, uint32_t y_stride
) noexcept {
    const uint32_t n_sb = K_in / kSuperblockWeights;
    const uint32_t sb_bytes = codec_bytes_per_256(code_id);
    const size_t row_bytes = static_cast<size_t>(n_sb) * sb_bytes;
    float half = 0.0f;
    switch (code_id) {
        case CODEC_S2_K: half = 1.5f; break;
        case CODEC_S3_K: half = 3.5f; break;
        case CODEC_S4_K: half = 7.5f; break;
        case CODEC_S5_K: half = 15.5f; break;
        case CODEC_S6_K: half = 31.5f; break;
        default: half = 0.0f; break;
    }
    const __m256i bias80 = _mm256_set1_epi8(static_cast<char>(0x80));
    const __m256i bias4 = _mm256_set1_epi8(4);
    for (uint32_t r = 0; r < N_out; ++r) {
        const uint8_t* row_ptr = weight_bytes + static_cast<size_t>(r) * row_bytes;
        float acc[kTileBatchM]{};
        for (uint32_t sb = 0; sb < n_sb; ++sb) {
            if (half_sb_nz && half_sb_nz[2u * sb + 0u] == 0u && half_sb_nz[2u * sb + 1u] == 0u) continue;
            const uint8_t* bp = row_ptr + static_cast<size_t>(sb) * sb_bytes;
            uint16_t d_bits = 0;
            std::memcpy(&d_bits, bp, sizeof(uint16_t));
            const float d_eff = fp16_to_fp32(d_bits);
            const uint8_t* pl = bp + 6u;
            for (int g = 0; g < 4; ++g) {
                if (half_sb_nz && half_sb_nz[2u * sb + static_cast<uint32_t>(g >> 1)] == 0u) continue;
                const float eff = d_eff * (static_cast<float>(bp[2 + g]) / 255.0f);
                const uint32_t xb_idx = sb * 4u + static_cast<uint32_t>(g);
                if (code_id == CODEC_S8_K) {
                    const int8_t* wg = reinterpret_cast<const int8_t*>(pl + g * 64);
                    const __m256i wu0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wg + 0)), bias80);
                    const __m256i wu1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wg + 32)), bias80);
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 0));
                        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 32));
                        __m256i dp = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), wu0, x0);
                        dp = _mm256_dpbusd_avx_epi32(dp, wu1, x1);
                        const int32_t isum = hsum256_epi32(dp) - 128 * static_cast<int32_t>(xb.sum_q);
                        acc[t] += (eff * xb.d) * static_cast<float>(isum);
                    }
                } else if (code_id == CODEC_S2_E8P) {
                    alignas(64) int8_t w_s8[64];
                    unpack_e8p_subgroup_s8(pl, g, e8p_tab, w_s8);
                    const __m256i wu0 = _mm256_add_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_s8 + 0)), bias4);
                    const __m256i wu1 = _mm256_add_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_s8 + 32)), bias4);
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 0));
                        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 32));
                        __m256i dp = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), wu0, x0);
                        dp = _mm256_dpbusd_avx_epi32(dp, wu1, x1);
                        const int32_t isum = hsum256_epi32(dp) - 4 * static_cast<int32_t>(xb.sum_q);
                        acc[t] += (eff * xb.d) * static_cast<float>(isum);
                    }
                } else {
                    __m256i q0{}, q1{};
                    if (code_id == CODEC_S2_K) {
                        avx2_unpack_2bit_16(pl + g * 16, q0, q1);
                    } else if (code_id == CODEC_S3_K) {
                        __m256i f0{}, f1{};
                        avx2_unpack_2bit_16(pl + g * 16, q0, q1);
                        avx2_unpack_flag_bytes_8(pl + 64 + g * 8, 4, f0, f1);
                        q0 = _mm256_or_si256(q0, f0);
                        q1 = _mm256_or_si256(q1, f1);
                    } else if (code_id == CODEC_S4_K) {
                        avx2_unpack_nibbles_32(pl + g * 32, q0, q1);
                    } else if (code_id == CODEC_S5_K) {
                        __m256i f0{}, f1{};
                        avx2_unpack_nibbles_32(pl + g * 32, q0, q1);
                        avx2_unpack_flag_bytes_8(pl + 128 + g * 8, 16, f0, f1);
                        q0 = _mm256_or_si256(q0, f0);
                        q1 = _mm256_or_si256(q1, f1);
                    } else {
                        __m256i h0{}, h1{};
                        avx2_unpack_nibbles_32(pl + g * 32, q0, q1);
                        avx2_unpack_2bit_16(pl + 128 + g * 16, h0, h1);
                        q0 = _mm256_or_si256(q0, _mm256_slli_epi16(h0, 4));
                        q1 = _mm256_or_si256(q1, _mm256_slli_epi16(h1, 4));
                    }
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 0));
                        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 32));
                        __m256i dp = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), q0, x0);
                        dp = _mm256_dpbusd_avx_epi32(dp, q1, x1);
                        acc[t] += (eff * xb.d) * (static_cast<float>(hsum256_epi32(dp)) - half * xb.sum_q);
                    }
                }
            }
        }
        for (uint32_t t = 0; t < m_tile; ++t) y_out_base[static_cast<size_t>(t) * y_stride + r] = acc[t];
    }
}
#undef STRATA_NC_VNNI_FN
#undef STRATA_NC_VNNI_I8_FN
#endif

bool cpu_gemm_quant_impl(
    const uint8_t* weight_bytes,
    uint8_t        code_id,
    const float*   x_in,
    float*         y_out,
    uint32_t       M,
    uint32_t       N_out,
    uint32_t       K_in,
    const uint8_t  e8p_tab[256][8],
    bool           skip_zero_128_tiles
) noexcept {
    if (!weight_bytes || !x_in || !y_out) {
        return false;
    }
    if (M == 0u || N_out == 0u || K_in == 0u) {
        return true;
    }

    const uint8_t (*tab)[8] = e8p_tab ? e8p_tab : default_e8p_table();

    if (code_id == CODEC_F32 || code_id == CODEC_BF16) {
        const size_t n_tiles128 = K_in / 128u;
        std::vector<uint8_t> tile_nz;
        if (skip_zero_128_tiles && (K_in % 128u) == 0u) {
            tile_nz.resize(n_tiles128);
        }
        for (uint32_t t0 = 0; t0 < M; t0 += kTileBatchM) {
            const uint32_t m_tile = std::min(kTileBatchM, M - t0);
            if (!tile_nz.empty()) {
                for (size_t kt = 0; kt < n_tiles128; ++kt) {
                    uint8_t nz = 0u;
                    for (uint32_t t = 0; t < m_tile && !nz; ++t) {
                        const float* xp = x_in + static_cast<size_t>(t0 + t) * K_in + kt * 128u;
                        for (size_t j = 0; j < 128u; ++j) {
                            if (xp[j] != 0.0f) {
                                nz = 1u;
                                break;
                            }
                        }
                    }
                    tile_nz[kt] = nz;
                }
            }
            for (uint32_t r = 0; r < N_out; ++r) {
                float acc[kTileBatchM]{};
                if (code_id == CODEC_F32) {
                    const float* w_row = reinterpret_cast<const float*>(weight_bytes) + static_cast<size_t>(r) * K_in;
                    for (uint32_t k = 0; k < K_in; ++k) {
                        if (!tile_nz.empty() && tile_nz[k >> 7] == 0u) {
                            k += 127u;
                            continue;
                        }
                        const float wv = w_row[k];
                        for (uint32_t t = 0; t < m_tile; ++t) {
                            acc[t] += wv * x_in[static_cast<size_t>(t0 + t) * K_in + k];
                        }
                    }
                } else {
                    const uint8_t* w_row = weight_bytes + static_cast<size_t>(r) * K_in * 2u;
                    for (uint32_t k = 0; k < K_in; ++k) {
                        if (!tile_nz.empty() && tile_nz[k >> 7] == 0u) {
                            k += 127u;
                            continue;
                        }
                        uint16_t b16 = 0;
                        std::memcpy(&b16, w_row + static_cast<size_t>(k) * 2u, sizeof(uint16_t));
                        const float wv = bf16_to_fp32(b16);
                        for (uint32_t t = 0; t < m_tile; ++t) {
                            acc[t] += wv * x_in[static_cast<size_t>(t0 + t) * K_in + k];
                        }
                    }
                }
                for (uint32_t t = 0; t < m_tile; ++t) {
                    y_out[static_cast<size_t>(t0 + t) * N_out + r] = acc[t];
                }
            }
        }
        return true;
    }

    if (code_id == CODEC_MXFP4) {
        if ((K_in % kMxfp4BlockWeights) != 0u) {
            return false;
        }
        const uint32_t n_blk        = K_in / kMxfp4BlockWeights;
        const size_t   plane0_bytes = static_cast<size_t>(N_out) * (K_in / 2u);
        const uint8_t* weight_plane = weight_bytes;
        const uint8_t* scale_plane  = weight_bytes + plane0_bytes;

        std::vector<BlockQ8_1_G32> q_buf(static_cast<size_t>(kTileBatchM) * n_blk);
        std::vector<uint8_t> tile128_nz;
        if (skip_zero_128_tiles && (K_in % 128u) == 0u) {
            tile128_nz.resize(K_in / 128u);
        }

        for (uint32_t t0 = 0; t0 < M; t0 += kTileBatchM) {
            const uint32_t m_tile = std::min(kTileBatchM, M - t0);
            const BlockQ8_1_G32* x_rows[kTileBatchM]{};
            for (uint32_t t = 0; t < m_tile; ++t) {
                BlockQ8_1_G32* dst_q = q_buf.data() + static_cast<size_t>(t) * n_blk;
                quantize_row_q8_1_g32(x_in + static_cast<size_t>(t0 + t) * K_in, dst_q, K_in);
                x_rows[t] = dst_q;
            }
            if (!tile128_nz.empty()) {
                for (size_t kt = 0; kt < tile128_nz.size(); ++kt) {
                    uint8_t nz = 0u;
                    for (uint32_t t = 0; t < m_tile && !nz; ++t) {
                        for (size_t b = 0; b < 4u; ++b) {
                            if (x_rows[t][kt * 4u + b].d > 0.0f) {
                                nz = 1u;
                                break;
                            }
                        }
                    }
                    tile128_nz[kt] = nz;
                }
            }
#if defined(STRATA_NC_AVX2) && defined(STRATA_NC_HAVE_AVXVNNI)
            const int vtier = nc_pack_vnni_tier();
#if defined(STRATA_NC_HAVE_AVXVNNI_INT8)
            if (vtier >= 2) {
                gemm_mxfp4_tile_avxvnni_i8(
                    weight_plane, scale_plane, x_rows,
                    tile128_nz.empty() ? nullptr : tile128_nz.data(),
                    m_tile, N_out, K_in, y_out + static_cast<size_t>(t0) * N_out, N_out);
            } else
#endif
            if (vtier >= 1) {
                gemm_mxfp4_tile_avxvnni(
                    weight_plane, scale_plane, x_rows,
                    tile128_nz.empty() ? nullptr : tile128_nz.data(),
                    m_tile, N_out, K_in, y_out + static_cast<size_t>(t0) * N_out, N_out);
            } else
#endif
            gemm_mxfp4_tile(
                weight_plane,
                scale_plane,
                x_rows,
                tile128_nz.empty() ? nullptr : tile128_nz.data(),
                m_tile,
                N_out,
                K_in,
                y_out + static_cast<size_t>(t0) * N_out,
                N_out);
        }
        return true;
    }

    switch (code_id) {
        case CODEC_S2_E8P:
        case CODEC_S2_K:
        case CODEC_S3_K:
        case CODEC_S4_K:
        case CODEC_S5_K:
        case CODEC_S6_K:
        case CODEC_S8_K:
            break;
        default:
            return false;
    }

    if ((K_in % kSuperblockWeights) != 0u) {
        return false;
    }
    const uint32_t n_blk64 = K_in / kSubgroupWeights;
    const uint32_t n_sb    = K_in / kSuperblockWeights;
    std::vector<BlockQ8_1_G64> q_buf(static_cast<size_t>(kTileBatchM) * n_blk64);
    std::vector<uint8_t> half_sb_nz;
    if (skip_zero_128_tiles) {
        half_sb_nz.resize(static_cast<size_t>(n_sb) * 2u);
    }

    for (uint32_t t0 = 0; t0 < M; t0 += kTileBatchM) {
        const uint32_t m_tile = std::min(kTileBatchM, M - t0);
        const BlockQ8_1_G64* x_rows[kTileBatchM]{};
        for (uint32_t t = 0; t < m_tile; ++t) {
            BlockQ8_1_G64* dst_q = q_buf.data() + static_cast<size_t>(t) * n_blk64;
            quantize_row_q8_1_g64(x_in + static_cast<size_t>(t0 + t) * K_in, dst_q, K_in);
            x_rows[t] = dst_q;
        }
        if (!half_sb_nz.empty()) {
            for (uint32_t sb = 0; sb < n_sb; ++sb) {
                uint8_t nz0 = 0u;
                uint8_t nz1 = 0u;
                for (uint32_t t = 0; t < m_tile; ++t) {
                    if (x_rows[t][sb * 4u + 0u].d > 0.0f || x_rows[t][sb * 4u + 1u].d > 0.0f) {
                        nz0 = 1u;
                    }
                    if (x_rows[t][sb * 4u + 2u].d > 0.0f || x_rows[t][sb * 4u + 3u].d > 0.0f) {
                        nz1 = 1u;
                    }
                }
                half_sb_nz[2u * sb + 0u] = nz0;
                half_sb_nz[2u * sb + 1u] = nz1;
            }
        }
#if defined(STRATA_NC_AVX2) && defined(STRATA_NC_HAVE_AVXVNNI)
        const int vtier = nc_pack_vnni_tier();
#if defined(STRATA_NC_HAVE_AVXVNNI_INT8)
        if (vtier >= 2 && code_id == CODEC_S8_K) {
            gemm_sk_s8k_tile_avxvnni_i8(
                weight_bytes, x_rows,
                half_sb_nz.empty() ? nullptr : half_sb_nz.data(),
                m_tile, N_out, K_in, y_out + static_cast<size_t>(t0) * N_out, N_out);
        } else
#endif
        if (vtier >= 1) {
            gemm_sk_tile_avxvnni(
                weight_bytes, code_id, x_rows,
                half_sb_nz.empty() ? nullptr : half_sb_nz.data(),
                m_tile, N_out, K_in, tab, y_out + static_cast<size_t>(t0) * N_out, N_out);
        } else
#endif
        gemm_sk_tile(
            weight_bytes,
            code_id,
            x_rows,
            half_sb_nz.empty() ? nullptr : half_sb_nz.data(),
            m_tile,
            N_out,
            K_in,
            tab,
            y_out + static_cast<size_t>(t0) * N_out,
            N_out);
    }
    return true;
}

// -----------------------------------------------------------------------------
// Linux Hybrid P-Core / E-Core Topology Detection
// -----------------------------------------------------------------------------
#if defined(__linux__)
std::vector<int> query_allowed_cpus() {
    std::vector<int> cpus;
    for (int cap = CPU_SETSIZE; cap <= 16384; cap *= 2) {
        const size_t bytes = CPU_ALLOC_SIZE(cap);
        cpu_set_t* set = CPU_ALLOC(cap);
        if (!set) {
            break;
        }
        CPU_ZERO_S(bytes, set);
        if (pthread_getaffinity_np(pthread_self(), bytes, set) == 0) {
            for (int c = 0; c < cap; ++c) {
                if (CPU_ISSET_S(c, bytes, set)) {
                    cpus.push_back(c);
                }
            }
            CPU_FREE(set);
            return cpus;
        }
        CPU_FREE(set);
    }
    const unsigned hw = std::thread::hardware_concurrency();
    for (unsigned c = 0; c < hw; ++c) {
        cpus.push_back(static_cast<int>(c));
    }
    return cpus;
}

long read_sysfs_long(const char* path) noexcept {
    std::FILE* f = std::fopen(path, "r");
    if (!f) {
        return -1;
    }
    long v = -1;
    if (std::fscanf(f, "%ld", &v) != 1) {
        v = -1;
    }
    std::fclose(f);
    return v;
}

bool read_sysfs_cpulist(const char* path, std::vector<int>& out) {
    out.clear();
    std::FILE* f = std::fopen(path, "r");
    if (!f) {
        return false;
    }
    char buf[1024]{};
    const size_t n = std::fread(buf, 1, sizeof(buf) - 1u, f);
    std::fclose(f);
    buf[n] = '\0';
    for (const char* p = buf; *p;) {
        char* end = nullptr;
        const long lo = std::strtol(p, &end, 10);
        if (end == p) {
            break;
        }
        long hi = lo;
        if (*end == '-') {
            p  = end + 1;
            hi = std::strtol(p, &end, 10);
        }
        for (long c = lo; c <= hi && c < 4096; ++c) {
            out.push_back(static_cast<int>(c));
        }
        p = end;
        while (*p == ',' || *p == ' ' || *p == '\n' || *p == '\r') {
            ++p;
        }
    }
    return !out.empty();
}

void pin_current_thread_to_cpu(int cpu_id) noexcept {
    if (cpu_id < 0) {
        return;
    }
    const int sz = (cpu_id < CPU_SETSIZE) ? CPU_SETSIZE : (cpu_id + 1);
    const size_t bytes = CPU_ALLOC_SIZE(sz);
    cpu_set_t* set = CPU_ALLOC(sz);
    if (!set) {
        return;
    }
    CPU_ZERO_S(bytes, set);
    CPU_SET_S(cpu_id, bytes, set);
    (void)pthread_setaffinity_np(pthread_self(), bytes, set);
    CPU_FREE(set);
}
#endif

void detect_topology(HybridCpuTuningResult& res) {
#if defined(__linux__)
    const std::vector<int> allowed = query_allowed_cpus();
    struct CpuDesc {
        int  cpu        = -1;
        long pkg        = -1;
        long core       = -1;
        long cap        = -1;
        bool is_sibling = false;
        bool is_e       = false;
    };

    std::vector<int> pmu_core, pmu_atom, pmu_lowpower;
    const bool has_pmu = read_sysfs_cpulist("/sys/devices/cpu_core/cpus", pmu_core) &&
                         read_sysfs_cpulist("/sys/devices/cpu_atom/cpus", pmu_atom);
    read_sysfs_cpulist("/sys/devices/cpu_lowpower/cpus", pmu_lowpower);

    auto in_list = [](const std::vector<int>& v, int c) {
        return std::find(v.begin(), v.end(), c) != v.end();
    };

    std::vector<CpuDesc> descs;
    descs.reserve(allowed.size());
    std::vector<std::pair<long, long>> seen_phys;
    long max_cap = 0;

    for (int cpu : allowed) {
        char path[128]{};
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/online", cpu);
        const long online = read_sysfs_long(path);
        if (online == 0) {
            continue;
        }
        CpuDesc d{};
        d.cpu = cpu;
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu);
        d.pkg = read_sysfs_long(path);
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/core_id", cpu);
        d.core = read_sysfs_long(path);
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpu_capacity", cpu);
        d.cap = read_sysfs_long(path);
        if (d.cap > 0) {
            max_cap = std::max(max_cap, d.cap);
        }
        if (d.pkg >= 0 && d.core >= 0) {
            const std::pair<long, long> key{d.pkg, d.core};
            if (std::find(seen_phys.begin(), seen_phys.end(), key) != seen_phys.end()) {
                d.is_sibling = true;
            } else {
                seen_phys.push_back(key);
            }
        }
        descs.push_back(d);
    }

    for (auto& d : descs) {
        if (has_pmu) {
            d.is_e = in_list(pmu_atom, d.cpu) || in_list(pmu_lowpower, d.cpu);
        } else if (max_cap > 0 && d.cap > 0) {
            d.is_e = (d.cap * 10L < max_cap * 9L);
        }
    }

    std::vector<int> p_ids;
    std::vector<int> e_ids;
    for (const auto& d : descs) {
        if (d.is_sibling) {
            continue;
        }
        if (d.is_e) {
            e_ids.push_back(d.cpu);
        } else {
            p_ids.push_back(d.cpu);
        }
    }

    if (p_ids.empty() && e_ids.empty()) {
        for (const auto& d : descs) {
            p_ids.push_back(d.cpu);
        }
    }

    res.p_cores            = static_cast<int>(p_ids.size());
    res.e_cores            = static_cast<int>(e_ids.size());
    res.is_hybrid_topology = (res.p_cores > 0 && res.e_cores > 0);

    // Reserve 1 P-core for the GPU launch / host coordinator thread when >= 2 P-cores exist
    if (p_ids.size() > 1u) {
        for (size_t i = 1u; i < p_ids.size(); ++i) {
            res.worker_core_ids.push_back(p_ids[i]);
        }
    } else if (!p_ids.empty() && e_ids.empty()) {
        res.worker_core_ids.push_back(p_ids[0]);
    }
    for (int ec : e_ids) {
        res.worker_core_ids.push_back(ec);
    }
#else
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    res.p_cores            = std::max(1, hw);
    res.e_cores            = 0;
    res.is_hybrid_topology = false;
#endif

    const int p_workers = (res.p_cores > 1) ? (res.p_cores - 1) : (res.e_cores > 0 ? 0 : 1);
    res.cand_all_e_threads  = std::max(1, p_workers + res.e_cores);
    res.cand_half_e_threads = res.is_hybrid_topology
        ? std::max(1, p_workers + (res.e_cores / 2))
        : std::max(1, res.cand_all_e_threads / 2);
}

double bench_mxfp4_4tok(
    int                  num_threads,
    const uint8_t*       w_mxfp4,
    const float*         x_in,
    uint32_t             M,
    uint32_t             N_out,
    uint32_t             K_in
) {
    constexpr int kBenchTasks = 8;
    constexpr int kIters      = 4;
    std::vector<float> y_buf(static_cast<size_t>(kBenchTasks) * M * N_out, 0.0f);

    auto run_once = [&]() {
        std::atomic<int> next_idx{0};
        std::vector<std::thread> threads;
        const int nt = std::max(1, std::min(num_threads, kBenchTasks));
        threads.reserve(static_cast<size_t>(nt));
        for (int t = 0; t < nt; ++t) {
            threads.emplace_back([&]() {
                for (;;) {
                    const int i = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= kBenchTasks) {
                        break;
                    }
                    cpu_gemm_quant(
                        w_mxfp4,
                        CODEC_MXFP4,
                        x_in,
                        y_buf.data() + static_cast<size_t>(i) * M * N_out,
                        M,
                        N_out,
                        K_in,
                        nullptr);
                }
            });
        }
        for (auto& th : threads) {
            th.join();
        }
    };

    // 1 warmup pass
    run_once();

    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        run_once();
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return ms / static_cast<double>(kIters);
}

} // namespace

// -----------------------------------------------------------------------------
// Public API Implementations
// -----------------------------------------------------------------------------
const char* active_cpu_simd_isa() noexcept {
#if defined(STRATA_NC_AVX512)
#if defined(__AVX512VNNI__)
    return "avx512-vnni";
#else
    return "avx512-bw";
#endif
#elif defined(STRATA_NC_AVX2)
#if defined(__AVXVNNI__)
    return "avx2-vnni";
#else
    return "avx2";
#endif
#elif defined(STRATA_NC_NEON)
#if defined(__ARM_FEATURE_DOTPROD)
    return "arm64-neon-dotprod";
#else
    return "arm64-neon";
#endif
#else
    return "scalar";
#endif
}

bool cpu_gemm_quant(
    const uint8_t* weight_bytes,
    uint8_t        code_id,
    const float*   x_in,
    float*         y_out,
    uint32_t       M,
    uint32_t       N_out,
    uint32_t       K_in,
    const uint8_t  e8p_tab[256][8]
) noexcept {
    return cpu_gemm_quant_impl(weight_bytes, code_id, x_in, y_out, M, N_out, K_in, e8p_tab, false);
}

bool cpu_moe_expert_forward(
    const uint8_t*              slab_ptr,
    const StrataExpertEntryV11& entry,
    const float*                z_in_batch,
    const uint32_t*             token_rows,
    const float*                gate_weights,
    uint32_t                    n_assigned_rows,
    uint32_t                    latent_dim,
    uint32_t                    expert_hidden_dim,
    float                       clamp_scale,
    float*                      z_out_accum,
    const uint8_t               e8p_tab[256][8]
) noexcept {
    if (n_assigned_rows == 0u) {
        return true;
    }
    if (!slab_ptr || !z_in_batch || !token_rows || !gate_weights || !z_out_accum ||
        latent_dim == 0u || expert_hidden_dim == 0u) {
        return false;
    }

    const uint64_t expected_w1 = encoded_matrix_bytes(expert_hidden_dim, latent_dim, entry.w1_code_id);
    if (expected_w1 == 0ull || entry.w2_offset < expected_w1) {
        return false;
    }

    const uint8_t (*tab)[8] = e8p_tab ? e8p_tab : default_e8p_table();

    std::vector<float> z_gathered(static_cast<size_t>(n_assigned_rows) * latent_dim);
    for (uint32_t i = 0; i < n_assigned_rows; ++i) {
        std::memcpy(
            z_gathered.data() + static_cast<size_t>(i) * latent_dim,
            z_in_batch + static_cast<size_t>(token_rows[i]) * latent_dim,
            static_cast<size_t>(latent_dim) * sizeof(float));
    }
    if (entry.w1_fwht128()) {
        fwht128_inplace(z_gathered.data(), z_gathered.size());
    }

    std::vector<float> h_buf(static_cast<size_t>(n_assigned_rows) * expert_hidden_dim);
    if (!cpu_gemm_quant_impl(
            slab_ptr,
            entry.w1_code_id,
            z_gathered.data(),
            h_buf.data(),
            n_assigned_rows,
            expert_hidden_dim,
            latent_dim,
            tab,
            false)) {
        return false;
    }

    // Clamped-ReLU^2: max(0, clamp_scale * tanh(x / clamp_scale))^2
    const bool  use_clamp = (clamp_scale > 0.0f);
    const float inv_c     = use_clamp ? (1.0f / clamp_scale) : 0.0f;
    for (float& v : h_buf) {
        const float clamped = use_clamp ? (clamp_scale * std::tanh(v * inv_c)) : v;
        const float r       = (clamped > 0.0f) ? clamped : 0.0f;
        v = r * r;
    }

    if (entry.w2_fwht128()) {
        fwht128_inplace(h_buf.data(), h_buf.size());
    }

    std::vector<float> y_buf(static_cast<size_t>(n_assigned_rows) * latent_dim);
    if (!cpu_gemm_quant_impl(
            slab_ptr + entry.w2_offset,
            entry.w2_code_id,
            h_buf.data(),
            y_buf.data(),
            n_assigned_rows,
            latent_dim,
            expert_hidden_dim,
            tab,
            true)) {
        return false;
    }

    for (uint32_t i = 0; i < n_assigned_rows; ++i) {
        const float  gw  = gate_weights[i];
        const float* src = y_buf.data() + static_cast<size_t>(i) * latent_dim;
        float*       dst = z_out_accum + static_cast<size_t>(token_rows[i]) * latent_dim;
        for (uint32_t d = 0; d < latent_dim; ++d) {
            dst[d] += gw * src[d];
        }
    }

    return true;
}

HybridCpuTuningResult auto_tune_hybrid_cpu_workers() {
    HybridCpuTuningResult res{};
    detect_topology(res);

    // Synthetic MXFP4 4-token micro-kernel benchmark
    constexpr uint32_t kM = 4u;
    constexpr uint32_t kN = 512u;
    constexpr uint32_t kK = 768u;
    std::vector<float>   w_f32(static_cast<size_t>(kN) * kK);
    std::vector<float>   x_f32(static_cast<size_t>(kM) * kK);
    std::vector<uint8_t> w_mxfp4(static_cast<size_t>(encoded_matrix_bytes(kN, kK, CODEC_MXFP4)));

    for (size_t i = 0; i < w_f32.size(); ++i) {
        w_f32[i] = static_cast<float>(static_cast<int>((i * 17u) % 13u) - 6) * 0.125f;
    }
    for (size_t i = 0; i < x_f32.size(); ++i) {
        x_f32[i] = static_cast<float>(static_cast<int>((i * 31u) % 11u) - 5) * 0.25f;
    }
    encode_matrix(w_f32.data(), kN, kK, CODEC_MXFP4, w_mxfp4.data(), nullptr);

    res.all_e_ms = bench_mxfp4_4tok(res.cand_all_e_threads, w_mxfp4.data(), x_f32.data(), kM, kN, kK);
    if (res.cand_half_e_threads != res.cand_all_e_threads) {
        res.half_e_ms = bench_mxfp4_4tok(res.cand_half_e_threads, w_mxfp4.data(), x_f32.data(), kM, kN, kK);
    } else {
        res.half_e_ms = res.all_e_ms;
    }

    // Keep all E-cores unless fewer workers win by > 2.0%
    if (res.cand_half_e_threads != res.cand_all_e_threads &&
        res.half_e_ms < res.all_e_ms * 0.98) {
        res.recommended_threads = res.cand_half_e_threads;
        res.kept_all_e_cores    = false;
    } else {
        res.recommended_threads = res.cand_all_e_threads;
        res.kept_all_e_cores    = true;
    }
    return res;
}

// -----------------------------------------------------------------------------
// CpuExpertThreadPool Implementation
// -----------------------------------------------------------------------------
CpuExpertThreadPool::~CpuExpertThreadPool() {
    stop();
}

void CpuExpertThreadPool::start(int num_threads) {
    stop();

    int target_threads = num_threads;
    if (target_threads <= 0) {
        static const HybridCpuTuningResult cached = auto_tune_hybrid_cpu_workers();
        target_threads = cached.recommended_threads;
        worker_cores_  = cached.worker_core_ids;
    } else {
        worker_cores_.clear();
    }
    target_threads = std::max(1, target_threads);

    stop_.store(false, std::memory_order_release);
    in_flight_.store(false, std::memory_order_release);
    epoch_seq_.store(0ull, std::memory_order_release);
    workers_.reserve(static_cast<size_t>(target_threads));
    for (int t = 0; t < target_threads; ++t) {
        workers_.emplace_back(&CpuExpertThreadPool::worker_loop, this, t);
    }
}

void CpuExpertThreadPool::wait_idle() noexcept {
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [this]() {
        return !in_flight_.load(std::memory_order_acquire);
    });
}

void CpuExpertThreadPool::stop() noexcept {
    if (workers_.empty()) {
        return;
    }
    wait_idle();
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_.store(true, std::memory_order_release);
    }
    cv_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) {
            w.join();
        }
    }
    workers_.clear();
    worker_cores_.clear();
}

void CpuExpertThreadPool::dispatch_host_misses_async(
    const std::vector<CpuExpertTask>& tasks,
    uint32_t                          batch_rows,
    uint32_t                          latent_dim,
    uint32_t                          expert_hidden_dim,
    float                             clamp_scale,
    const uint8_t                     e8p_tab[256][8],
    float*                            host_combined_out,
    JoinWord*                         join_word,
    uint64_t                          target_epoch
) {
    if (workers_.empty()) {
        start(0);
    }
    wait_idle();

    if (tasks.empty()) {
        if (host_combined_out != nullptr && batch_rows > 0u && latent_dim > 0u) {
            std::fill_n(host_combined_out, static_cast<size_t>(batch_rows) * latent_dim, 0.0f);
        }
        if (join_word != nullptr) {
            if (join_word->pending_tasks.load(std::memory_order_acquire) == 0u) {
                join_word->arm(1u);
            }
            join_word->complete_one(target_epoch);
        }
        return;
    }

    cur_tasks_             = tasks;
    cur_batch_rows_        = batch_rows;
    cur_latent_dim_        = latent_dim;
    cur_hidden_dim_        = expert_hidden_dim;
    cur_clamp_scale_       = clamp_scale;
    cur_e8p_tab_           = e8p_tab ? e8p_tab : default_e8p_table();
    cur_host_combined_out_ = host_combined_out;
    cur_join_word_         = join_word;
    cur_target_epoch_      = target_epoch;

    task_partials_.resize(cur_tasks_.size());
    for (size_t i = 0; i < cur_tasks_.size(); ++i) {
        const size_t need = cur_tasks_[i].token_rows.size() * latent_dim;
        if (task_partials_[i].size() < need) {
            task_partials_[i].resize(need);
        }
    }

    if (cur_join_word_ != nullptr &&
        cur_join_word_->pending_tasks.load(std::memory_order_acquire) == 0u) {
        cur_join_word_->arm(1u);
    }

    next_task_.store(0u, std::memory_order_relaxed);
    remaining_workers_.store(static_cast<uint32_t>(workers_.size()), std::memory_order_relaxed);
    in_flight_.store(true, std::memory_order_release);

    {
        std::lock_guard<std::mutex> lk(mu_);
        epoch_seq_.fetch_add(1ull, std::memory_order_release);
    }
    cv_.notify_all();
}

void CpuExpertThreadPool::worker_loop(int tid) {
#if defined(__linux__)
    if (tid >= 0 && static_cast<size_t>(tid) < worker_cores_.size()) {
        pin_current_thread_to_cpu(worker_cores_[static_cast<size_t>(tid)]);
    }
#else
    (void)tid;
#endif

    uint64_t seen_epoch = 0ull;
    std::vector<float>    local_z;
    std::vector<uint32_t> local_rows;

    for (;;) {
        uint64_t cur_epoch = epoch_seq_.load(std::memory_order_acquire);
        if (cur_epoch == seen_epoch && !stop_.load(std::memory_order_acquire)) {
            for (int sp = 0; sp < 2000; ++sp) {
                cur_epoch = epoch_seq_.load(std::memory_order_acquire);
                if (cur_epoch != seen_epoch || stop_.load(std::memory_order_acquire)) {
                    break;
                }
            }
        }
        if (cur_epoch == seen_epoch && !stop_.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [this, seen_epoch]() {
                return epoch_seq_.load(std::memory_order_acquire) != seen_epoch ||
                       stop_.load(std::memory_order_acquire);
            });
            cur_epoch = epoch_seq_.load(std::memory_order_acquire);
        }
        if (stop_.load(std::memory_order_acquire) && cur_epoch == seen_epoch) {
            return;
        }
        seen_epoch = cur_epoch;

        const size_t n_tasks = cur_tasks_.size();
        for (;;) {
            const size_t ti = next_task_.fetch_add(1u, std::memory_order_relaxed);
            if (ti >= n_tasks) {
                break;
            }
            const CpuExpertTask& task = cur_tasks_[ti];
            const size_t m = task.token_rows.size();
            float* partial = task_partials_[ti].data();
            if (m == 0u || !task.slab_ptr || !task.z_in || task.gate_weights.size() < m) {
                std::fill_n(partial, m * cur_latent_dim_, 0.0f);
                continue;
            }
            local_z.resize(m * cur_latent_dim_);
            local_rows.resize(m);
            for (size_t r = 0; r < m; ++r) {
                const uint32_t row = task.token_rows[r];
                local_rows[r] = static_cast<uint32_t>(r);
                if (row < cur_batch_rows_) {
                    std::memcpy(
                        local_z.data() + r * cur_latent_dim_,
                        task.z_in + static_cast<size_t>(row) * cur_latent_dim_,
                        static_cast<size_t>(cur_latent_dim_) * sizeof(float));
                } else {
                    std::fill_n(local_z.data() + r * cur_latent_dim_, cur_latent_dim_, 0.0f);
                }
            }
            std::fill_n(partial, m * cur_latent_dim_, 0.0f);
            cpu_moe_expert_forward(
                task.slab_ptr,
                task.entry,
                local_z.data(),
                local_rows.data(),
                task.gate_weights.data(),
                static_cast<uint32_t>(m),
                cur_latent_dim_,
                cur_hidden_dim_,
                cur_clamp_scale_,
                partial,
                cur_e8p_tab_);
        }

        if (remaining_workers_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
            if (cur_host_combined_out_ != nullptr && cur_batch_rows_ > 0u && cur_latent_dim_ > 0u) {
                const size_t total_out = static_cast<size_t>(cur_batch_rows_) * cur_latent_dim_;
                std::fill_n(cur_host_combined_out_, total_out, 0.0f);
                for (size_t ti = 0; ti < n_tasks; ++ti) {
                    const CpuExpertTask& task = cur_tasks_[ti];
                    const float* src = task_partials_[ti].data();
                    for (size_t r = 0; r < task.token_rows.size(); ++r) {
                        const uint32_t row = task.token_rows[r];
                        if (row >= cur_batch_rows_) {
                            continue;
                        }
                        float*       dst  = cur_host_combined_out_ + static_cast<size_t>(row) * cur_latent_dim_;
                        const float* srow = src + r * cur_latent_dim_;
                        for (uint32_t d = 0; d < cur_latent_dim_; ++d) {
                            dst[d] += srow[d];
                        }
                    }
                }
            }
            JoinWord*      jw = cur_join_word_;
            const uint64_t ep = cur_target_epoch_;
            {
                std::lock_guard<std::mutex> lk(mu_);
                in_flight_.store(false, std::memory_order_release);
            }
            done_cv_.notify_all();
            if (jw != nullptr) {
                jw->complete_one(ep);
            }
        }
    }
}

} // namespace strata::nemochonk
