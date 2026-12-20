// engine/src/nemochonk/nc_cpu_mxfp4_avx2.cpp - Isolated AVX2+FMA+F16C translation unit for MXFP4 + K-quant CPU experts.
// Compiled ONLY on x86_64 with -mavx2 -mfma -mf16c (/arch:AVX2 on MSVC).
// Zero static initializers, called strictly behind runtime CPUID check (nc_cpu_has_avx2()).
#include "nc_cpu_mxfp4.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#endif

namespace strata::nemochonk {

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
namespace {

inline float hsum256_ps_avx2(__m256 v) noexcept {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

inline int hsum128_epi32_avx2(__m128i v) noexcept {
    __m128i t = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1)));
}

inline int hsum256_epi32_avx2(__m256i v) noexcept {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    return hsum128_epi32_avx2(s);
}

inline float fp16_u16_to_f32_avx2(uint16_t h) noexcept {
#if defined(__F16C__) || defined(_MSC_VER)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
#else
    return nc_dq::fp16_to_f32(h);
#endif
}

inline uint16_t rd_u16_avx2(const uint8_t* p) noexcept {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline float e8m0_to_f32_avx2(uint8_t e) noexcept {
    if (e == 0) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Returns [sum_lo16, sum_hi16] exact int32 dot products of 32 unsigned bytes u and 32 signed bytes s
inline void dot_u8s8_halves_avx2(__m256i u, __m256i s, int& lo16, int& hi16) noexcept {
    __m256i p16 = _mm256_maddubs_epi16(u, s);
    __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    lo16 = hsum128_epi32_avx2(_mm256_castsi256_si128(p32));
    hi16 = hsum128_epi32_avx2(_mm256_extracti128_si256(p32, 1));
}

inline int dot_u8s8_sum32_avx2(__m256i u, __m256i s) noexcept {
    __m256i p16 = _mm256_maddubs_epi16(u, s);
    __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    return hsum256_epi32_avx2(p32);
}

inline void k4_scale_min_avx2(int j, const uint8_t* s, uint8_t& sc, uint8_t& mn) noexcept {
    nc_dq::k4_scale_min(j, s, sc, mn);
}

}  // namespace
#endif

float nc_mxfp4_dot_f32_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                 const float* x, int K) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    __m256 total_acc = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0) continue;
        const float half_scale = 0.5f * e8m0_to_f32_avx2(e);
        const __m256 vscale = _mm256_set1_ps(half_scale);

        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_row + (b << 4)));
        const __m128i lo_idx = _mm_and_si128(raw, mask_lo);
        const __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
        const __m128i lo_q = _mm_shuffle_epi8(lut_2x, lo_idx);
        const __m128i hi_q = _mm_shuffle_epi8(lut_2x, hi_idx);
        const __m128i q0 = _mm_unpacklo_epi8(lo_q, hi_q);
        const __m128i q1 = _mm_unpackhi_epi8(lo_q, hi_q);

        const float* xb = x + (b << 5);
        __m256 blk_acc = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), _mm256_loadu_ps(xb + 0));
        blk_acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), _mm256_loadu_ps(xb + 8), blk_acc);
        blk_acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), _mm256_loadu_ps(xb + 16), blk_acc);
        blk_acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), _mm256_loadu_ps(xb + 24), blk_acc);
        total_acc = _mm256_fmadd_ps(blk_acc, vscale, total_acc);
    }
    return hsum256_ps_avx2(total_acc);
#else
    (void)packed_row; (void)scale_row; (void)x; (void)K;
    return 0.0f;
#endif
}

void nc_mxfp4_gemv_4rows_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                   const uint8_t* scale_base,  size_t scale_stride,
                                   const float* x, int K, float out4[4]) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    const uint8_t* p0 = packed_base, *p1 = p0 + packed_stride, *p2 = p1 + packed_stride, *p3 = p2 + packed_stride;
    const uint8_t* s0 = scale_base,  *s1 = s0 + scale_stride,  *s2 = s1 + scale_stride,  *s3 = s2 + scale_stride;

    for (int b = 0; b < n_blocks; ++b) {
        const float* xb = x + (b << 5);
        const __m256 x0 = _mm256_loadu_ps(xb + 0),  x1 = _mm256_loadu_ps(xb + 8);
        const __m256 x2 = _mm256_loadu_ps(xb + 16), x3 = _mm256_loadu_ps(xb + 24);
        auto do_row = [&](const uint8_t* pr, uint8_t e, __m256& acc) {
            if (e == 0) return;
            const __m256 vs = _mm256_set1_ps(0.5f * e8m0_to_f32_avx2(e));
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + (b << 4)));
            const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
            const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
            const __m128i q0 = _mm_unpacklo_epi8(lo, hi), q1 = _mm_unpackhi_epi8(lo, hi);
            __m256 ba = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), x0);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), x1, ba);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), x2, ba);
            ba = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), x3, ba);
            acc = _mm256_fmadd_ps(ba, vs, acc);
        };
        do_row(p0, s0[b], acc0); do_row(p1, s1[b], acc1);
        do_row(p2, s2[b], acc2); do_row(p3, s3[b], acc3);
    }
    out4[0] = hsum256_ps_avx2(acc0); out4[1] = hsum256_ps_avx2(acc1);
    out4[2] = hsum256_ps_avx2(acc2); out4[3] = hsum256_ps_avx2(acc3);
#else
    (void)packed_base; (void)packed_stride; (void)scale_base; (void)scale_stride; (void)x; (void)K;
    out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
#endif
}

void nc_mxfp4_row_multi_tok_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                      const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m256 acc[8];
    for (int m = 0; m < cnt; ++m) acc[m] = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0) continue;
        const __m256 vs = _mm256_set1_ps(0.5f * e8m0_to_f32_avx2(e));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_row + (b << 4)));
        const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
        const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
        const __m128i q0 = _mm_unpacklo_epi8(lo, hi);
        const __m128i q1 = _mm_unpackhi_epi8(lo, hi);

        const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), vs);
        const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), vs);
        const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), vs);
        const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), vs);

        const int off = b << 5;
        for (int m = 0; m < cnt; ++m) {
            const float* xb = x_ptrs[m] + off;
            __m256 a = acc[m];
            a = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb + 0),  a);
            a = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8),  a);
            a = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), a);
            a = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), a);
            acc[m] = a;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = hsum256_ps_avx2(acc[m]);
#else
    (void)packed_row; (void)scale_row; (void)x_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

// ============================================================================
// Fast AVX2+FMA+F16C K-Quant CPU Activation Quantizer & Multi-Token Row Dots
// ============================================================================

void nc_quant_f32_to_q8_1_avx2_impl(const float* x, NcCpuActQ8_1* out, int K) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb = K >> 5;
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 vmax127 = _mm256_set1_ps(127.0f);
    const __m256 vmin127 = _mm256_set1_ps(-127.0f);
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (b << 5);
        __m256 v0 = _mm256_loadu_ps(xb + 0),  v1 = _mm256_loadu_ps(xb + 8);
        __m256 v2 = _mm256_loadu_ps(xb + 16), v3 = _mm256_loadu_ps(xb + 24);
        __m256 mx = _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(v0, absmask), _mm256_and_ps(v1, absmask)),
                                  _mm256_max_ps(_mm256_and_ps(v2, absmask), _mm256_and_ps(v3, absmask)));
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0x4E));
        m128 = _mm_max_ps(m128, _mm_shuffle_ps(m128, m128, 0xB1));
        const float amax = _mm_cvtss_f32(m128);
        if (amax < 1e-30f) {
            out[b].d = 0.0f;
            out[b].s = 0.0f;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[b].qs), _mm256_setzero_si256());
            continue;
        }
        const float d = amax / 127.0f;
        const __m256 vid = _mm256_set1_ps(127.0f / amax);
        __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v0, vid))));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v1, vid))));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v2, vid))));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_min_ps(vmax127, _mm256_max_ps(vmin127, _mm256_mul_ps(v3, vid))));
        int sum_q = hsum256_epi32_avx2(_mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3)));
        // Pack 4 x 8 int32 -> 32 int8 in linear lane order
        __m128i p01 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
        __m128i p23 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
        __m128i p45 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
        __m128i p67 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + 0),  _mm_packs_epi16(p01, p23));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + 16), _mm_packs_epi16(p45, p67));
        out[b].d = d;
        out[b].s = d * (float)sum_q;
    }
#else
    (void)x; (void)out; (void)K;
#endif
}

void nc_q4k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nsb = K >> 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    float acc[8] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t)sb * 144u;
        const float d = fp16_u16_to_f32_avx2(rd_u16_avx2(p));
        const float dmin = fp16_u16_to_f32_avx2(rd_u16_avx2(p + 2));
        const uint8_t* sc = p + 4;
        const uint8_t* qs = p + 16;

        __m256i wv[8];
        float ds[8], mn[8];
        for (int g = 0; g < 4; ++g) {
            uint8_t sc0, m0, sc1, m1;
            k4_scale_min_avx2(2 * g,     sc, sc0, m0);
            k4_scale_min_avx2(2 * g + 1, sc, sc1, m1);
            ds[2 * g]     = d * (float)sc0; mn[2 * g]     = dmin * (float)m0;
            ds[2 * g + 1] = d * (float)sc1; mn[2 * g + 1] = dmin * (float)m1;
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + 32 * g));
            wv[2 * g]     = _mm256_and_si256(raw, m4);
            wv[2 * g + 1] = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
        }
        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
            float s = acc[m];
            for (int j = 0; j < 8; ++j) {
                int dot = dot_u8s8_sum32_avx2(wv[j], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[j].qs)));
                s += (ds[j] * a[j].d) * (float)dot - mn[j] * a[j].s;
            }
            acc[m] = s;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_q5k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nsb = K >> 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m1 = _mm256_set1_epi8(0x01);
    float acc[8] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t)sb * 176u;
        const float d = fp16_u16_to_f32_avx2(rd_u16_avx2(p));
        const float dmin = fp16_u16_to_f32_avx2(rd_u16_avx2(p + 2));
        const uint8_t* sc = p + 4;
        const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16));
        const uint8_t* qs = p + 48;

        __m256i wv[8];
        float ds[8], mn[8];
        for (int g = 0; g < 4; ++g) {
            uint8_t sc0, m0, sc1, m1v;
            k4_scale_min_avx2(2 * g,     sc, sc0, m0);
            k4_scale_min_avx2(2 * g + 1, sc, sc1, m1v);
            ds[2 * g]     = d * (float)sc0; mn[2 * g]     = dmin * (float)m0;
            ds[2 * g + 1] = d * (float)sc1; mn[2 * g + 1] = dmin * (float)m1v;
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + 32 * g));
            __m256i h0 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2 * g), m1), 4);
            __m256i h1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2 * g + 1), m1), 4);
            wv[2 * g]     = _mm256_or_si256(_mm256_and_si256(raw, m4), h0);
            wv[2 * g + 1] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m4), h1);
        }
        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
            float s = acc[m];
            for (int j = 0; j < 8; ++j) {
                int dot = dot_u8s8_sum32_avx2(wv[j], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[j].qs)));
                s += (ds[j] * a[j].d) * (float)dot - mn[j] * a[j].s;
            }
            acc[m] = s;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_q6k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nsb = K >> 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m3 = _mm256_set1_epi8(0x03);
    const __m256i bias = _mm256_set1_epi8(32);
    float acc[8] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t)sb * 210u;
        const float d = fp16_u16_to_f32_avx2(rd_u16_avx2(p + 208));
        const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192);

        __m256i qv[8], av[8];
        for (int n = 0; n < 2; ++n) {
            const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 64 * n));
            const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 64 * n + 32));
            const __m256i qh  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 128 + 32 * n));
            qv[4 * n + 0] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql0, m4),
                _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4)), bias);
            qv[4 * n + 1] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql1, m4),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m3), 4)), bias);
            qv[4 * n + 2] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m3), 4)), bias);
            qv[4 * n + 3] = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m3), 4)), bias);
        }
        for (int b = 0; b < 8; ++b) av[b] = _mm256_abs_epi8(qv[b]);

        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
            float s = acc[m];
            for (int b = 0; b < 8; ++b) {
                __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs));
                int lo16, hi16;
                dot_u8s8_halves_avx2(av[b], _mm256_sign_epi8(aq, qv[b]), lo16, hi16);
                s += (d * a[b].d) * (float)((int)sc[2 * b] * lo16 + (int)sc[2 * b + 1] * hi16);
            }
            acc[m] = s;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_q3k_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                    int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nsb = K >> 8;
    const __m256i m3 = _mm256_set1_epi8(0x03);
    const __m256i m1 = _mm256_set1_epi8(0x01);
    const __m256i four = _mm256_set1_epi8(4);
    float acc[8] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t)sb * 110u;
        const __m256i hm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        const uint8_t* sc_raw = p + 96;
        const float d = fp16_u16_to_f32_avx2(rd_u16_avx2(p + 108));
        int sc[16];
        for (int t = 0; t < 16; ++t) {
            const int lo4 = (t < 8) ? (sc_raw[t] & 15) : (sc_raw[t - 8] >> 4);
            const int hi2 = (sc_raw[8 + (t & 3)] >> (2 * (t >> 2))) & 3;
            sc[t] = (lo4 | (hi2 << 4)) - 32;
        }
        __m256i qv[8], av[8];
        for (int n = 0; n < 2; ++n) {
            const __m256i qs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32 + 32 * n));
            for (int k = 0; k < 4; ++k) {
                __m256i lo2 = _mm256_and_si256(_mm256_srli_epi16(qs, 2 * k), m3);
                __m256i hb  = _mm256_and_si256(_mm256_srli_epi16(hm, 4 * n + k), m1);
                __m256i sub = _mm256_slli_epi16(_mm256_xor_si256(hb, m1), 2); // 0 if hb==1, 4 if hb==0
                qv[4 * n + k] = _mm256_sub_epi8(lo2, _mm256_and_si256(sub, four));
                av[4 * n + k] = _mm256_abs_epi8(qv[4 * n + k]);
            }
        }
        __m256i scv[8];
        for (int b = 0; b < 8; ++b) {
            // low 128-bit lane = first 16 weights (scale sc[2b]), high lane = next 16 (scale sc[2b+1])
            scv[b] = _mm256_set_m128i(_mm_set1_epi16((short)sc[2 * b + 1]), _mm_set1_epi16((short)sc[2 * b]));
        }
        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
            float s = acc[m];
            for (int b = 0; b < 8; ++b) {
                __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs));
                const __m256i p16 = _mm256_maddubs_epi16(av[b], _mm256_sign_epi8(aq, qv[b]));
                const int dot = hsum256_epi32_avx2(_mm256_madd_epi16(p16, scv[b]));
                s += (d * a[b].d) * (float)dot;
            }
            acc[m] = s;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_q8_0_row_multi_tok_avx2_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                     int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb = K >> 5;
    float acc[8] = {};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + (size_t)b * 34u;
        const float dw = fp16_u16_to_f32_avx2(rd_u16_avx2(p));
        const __m256i qw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2));
        const __m256i aw = _mm256_abs_epi8(qw);
        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1& a = act_ptrs[m][b];
            __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.qs));
            int dot = dot_u8s8_sum32_avx2(aw, _mm256_sign_epi8(aq, qw));
            acc[m] += (dw * a.d) * (float)dot;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
#else
    (void)row; (void)act_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_f32_to_bf16_avx2_impl(const float* src, uint16_t* dst, size_t n) noexcept {
    size_t i = 0;
    const __m256i v_abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
    const __m256i v_exp_mask = _mm256_set1_epi32(0x7F800000);
    const __m256i v_round    = _mm256_set1_epi32(0x7FFF);
    const __m256i v_one      = _mm256_set1_epi32(1);
    const __m256i v_qnan     = _mm256_set1_epi32(0x0040);
    for (; i + 8 <= n; i += 8) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i abs_v = _mm256_and_si256(v, v_abs_mask);
        const __m256i is_nan = _mm256_cmpgt_epi32(abs_v, v_exp_mask);
        const __m256i hi16 = _mm256_srli_epi32(v, 16);
        const __m256i lsb = _mm256_and_si256(hi16, v_one);
        const __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(v, v_round), lsb), 16);
        const __m256i nan_val = _mm256_or_si256(hi16, v_qnan);
        const __m256i res32 = _mm256_blendv_epi8(rounded, nan_val, is_nan);
        const __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(res32, res32), 0xD8);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm256_castsi256_si128(packed));
    }
    for (; i < n; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, src + i, 4);
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
            dst[i] = static_cast<uint16_t>((u >> 16) | 0x0040u);
        } else {
            u += 0x7FFFu + ((u >> 16) & 1u);
            dst[i] = static_cast<uint16_t>(u >> 16);
        }
    }
}

// ============================================================================
// Fused Sparse ReLU^2 MXFP4 CPU Kernels (De-interleaved Q8_0 / FP32 + w2_col)
// ============================================================================

void nc_quant_f32_to_q8_deint_avx2_impl(const float* x, NcActQ8Deint* out, int K) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int nb = K >> 5;
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (b << 5);
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float a = std::fabs(xb[i]);
            if (a > amax) amax = a;
        }
        if (amax < 1e-30f) {
            out[b].d = 0.0f;
            std::memset(out[b].qs, 0, 32);
            continue;
        }
        const float d = amax / 127.0f;
        const float inv = 127.0f / amax;
        out[b].d = d;
        for (int j = 0; j < 16; ++j) {
            float e = xb[2 * j] * inv;
            float o = xb[2 * j + 1] * inv;
            if (e > 127.0f) e = 127.0f; else if (e < -127.0f) e = -127.0f;
            if (o > 127.0f) o = 127.0f; else if (o < -127.0f) o = -127.0f;
            out[b].qs[j]      = static_cast<int8_t>(std::nearbyintf(e));
            out[b].qs[16 + j] = static_cast<int8_t>(std::nearbyintf(o));
        }
    }
#else
    (void)x; (void)out; (void)K;
#endif
}

inline float e8m0_half_f32_avx2(uint8_t e) noexcept {
    if (e == 0 || e == 255) return 0.0f;
    uint32_t bits = (e > 1) ? (static_cast<uint32_t>(e - 1) << 23) : 0x00400000u;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

void nc_mxfp4_gemv_4rows_deint_f32_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                             const uint8_t* scale_base,  size_t scale_stride,
                                             const float* xd, int K, float out4[4]) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    const uint8_t* p0 = packed_base, *p1 = p0 + packed_stride, *p2 = p1 + packed_stride, *p3 = p2 + packed_stride;
    const uint8_t* s0 = scale_base,  *s1 = s0 + scale_stride,  *s2 = s1 + scale_stride,  *s3 = s2 + scale_stride;

    for (int b = 0; b < n_blocks; ++b) {
        const float* xb = xd + (b << 5);
        const __m256 xe0 = _mm256_loadu_ps(xb + 0),  xe1 = _mm256_loadu_ps(xb + 8);
        const __m256 xo0 = _mm256_loadu_ps(xb + 16), xo1 = _mm256_loadu_ps(xb + 24);
        auto do_row = [&](const uint8_t* pr, uint8_t e, __m256& acc) {
            if (e == 0 || e == 255) return;
            const __m256 vs = _mm256_set1_ps(e8m0_half_f32_avx2(e));
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + (b << 4)));
            const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
            const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
            __m256 ba0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), xe0);
            __m256 ba1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), xe1);
            ba0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), xo0, ba0);
            ba1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), xo1, ba1);
            acc = _mm256_fmadd_ps(_mm256_add_ps(ba0, ba1), vs, acc);
        };
        do_row(p0, s0[b], acc0); do_row(p1, s1[b], acc1);
        do_row(p2, s2[b], acc2); do_row(p3, s3[b], acc3);
    }
    out4[0] = hsum256_ps_avx2(acc0); out4[1] = hsum256_ps_avx2(acc1);
    out4[2] = hsum256_ps_avx2(acc2); out4[3] = hsum256_ps_avx2(acc3);
#else
    (void)packed_base; (void)packed_stride; (void)scale_base; (void)scale_stride; (void)xd; (void)K;
    out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
#endif
}

void nc_mxfp4_row_multi_tok_deint_f32_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                                const float* const* xd_ptrs, int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m256 acc[8];
    for (int m = 0; m < cnt; ++m) acc[m] = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0 || e == 255) continue;
        const __m256 vs = _mm256_set1_ps(e8m0_half_f32_avx2(e));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_row + (b << 4)));
        const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
        const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
        const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vs);
        const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vs);
        const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vs);
        const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vs);
        const int off = b << 5;
        for (int m = 0; m < cnt; ++m) {
            const float* xb = xd_ptrs[m] + off;
            __m256 a = acc[m];
            a = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb + 0),  a);
            a = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8),  a);
            a = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), a);
            a = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), a);
            acc[m] = a;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = hsum256_ps_avx2(acc[m]);
#else
    (void)packed_row; (void)scale_row; (void)xd_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

void nc_mxfp4_gemv_4rows_q8_avx2_impl(const uint8_t* packed_base, size_t packed_stride,
                                      const uint8_t* scale_base,  size_t scale_stride,
                                      const NcActQ8Deint* xa, int K, float out4[4]) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m256i lut_w = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12));
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    const uint8_t* p0 = packed_base, *p1 = p0 + packed_stride, *p2 = p1 + packed_stride, *p3 = p2 + packed_stride;
    const uint8_t* s0 = scale_base,  *s1 = s0 + scale_stride,  *s2 = s1 + scale_stride,  *s3 = s2 + scale_stride;

    for (int b = 0; b < n_blocks; ++b) {
        const __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xa[b].qs));
        const float xd = 0.5f * xa[b].d;
        auto do_row = [&](const uint8_t* pr, uint8_t e, __m256& acc) {
            if (e == 0 || e == 255) return;
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + (b << 4)));
            const __m256i idx = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), m4);
            const __m256i w = _mm256_shuffle_epi8(lut_w, idx);
            const __m256i mag = _mm256_abs_epi8(w);
            const __m256i p16 = _mm256_maddubs_epi16(mag, _mm256_sign_epi8(aq, w));
            const __m256i dot = _mm256_madd_epi16(p16, ones16);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(xd * e8m0_to_f32_avx2(e)), acc);
        };
        do_row(p0, s0[b], acc0); do_row(p1, s1[b], acc1);
        do_row(p2, s2[b], acc2); do_row(p3, s3[b], acc3);
    }
    out4[0] = hsum256_ps_avx2(acc0); out4[1] = hsum256_ps_avx2(acc1);
    out4[2] = hsum256_ps_avx2(acc2); out4[3] = hsum256_ps_avx2(acc3);
#else
    (void)packed_base; (void)packed_stride; (void)scale_base; (void)scale_stride; (void)xa; (void)K;
    out4[0] = out4[1] = out4[2] = out4[3] = 0.0f;
#endif
}

void nc_mxfp4_row_multi_tok_q8_avx2_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                         const NcActQ8Deint* const* xa_ptrs, int cnt, int K, float* out_m) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    const int n_blocks = K >> 5;
    const __m256i lut_w = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12));
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 acc[8];
    for (int m = 0; m < cnt; ++m) acc[m] = _mm256_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0 || e == 255) continue;
        const float hs = 0.5f * e8m0_to_f32_avx2(e);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_row + (b << 4)));
        const __m256i idx = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), m4);
        const __m256i w = _mm256_shuffle_epi8(lut_w, idx);
        const __m256i mag = _mm256_abs_epi8(w);
        for (int m = 0; m < cnt; ++m) {
            const NcActQ8Deint& xb = xa_ptrs[m][b];
            const __m256i aq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
            const __m256i p16 = _mm256_maddubs_epi16(mag, _mm256_sign_epi8(aq, w));
            const __m256i dot = _mm256_madd_epi16(p16, ones16);
            acc[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(hs * xb.d), acc[m]);
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = hsum256_ps_avx2(acc[m]);
#else
    (void)packed_row; (void)scale_row; (void)xa_ptrs; (void)K;
    for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
#endif
}

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
static inline __m256 e8m0_8x_avx2(const uint8_t* sp) noexcept {
    const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sp));
    const __m256i u32 = _mm256_cvtepu8_epi32(bytes);
    const __m256i is_zero = _mm256_cmpeq_epi32(u32, _mm256_setzero_si256());
    const __m256i is_nan  = _mm256_cmpeq_epi32(u32, _mm256_set1_epi32(255));
    const __m256i bad = _mm256_or_si256(is_zero, is_nan);
    const __m256i bits = _mm256_andnot_si256(bad, _mm256_slli_epi32(u32, 23));
    return _mm256_castsi256_ps(bits);
}
#endif

void nc_mxfp4_w2_col_block_accum_avx2_impl(const uint8_t* blk_ptr, int H,
                                           const int* act_l, const float* act_v, int k,
                                           float* my_out) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    if (k <= 0) return;
    alignas(32) float blk_acc[2048]; // supports up to H=2048 (Nano=768, Flash=1536)
    const uint8_t* sc_ptr = blk_ptr;
    const uint8_t* nib_base = blk_ptr + H;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const size_t nstride = static_cast<size_t>(H >> 1);

    // First active lane initializes blk_acc directly (eliminates 3 KiB memset + RMW per non-empty block)
    {
        const __m256 vx = _mm256_set1_ps(0.5f * act_v[0]);
        const uint8_t* np = nib_base + static_cast<size_t>(act_l[0]) * nstride;
        for (int h = 0; h < H; h += 32) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(np + (h >> 1)));
            const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, m4));
            const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), m4));
            _mm256_store_ps(blk_acc + h + 0,  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vx));
            _mm256_store_ps(blk_acc + h + 8,  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vx));
            _mm256_store_ps(blk_acc + h + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vx));
            _mm256_store_ps(blk_acc + h + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vx));
        }
    }
    for (int j = 1; j < k; ++j) {
        const __m256 vx = _mm256_set1_ps(0.5f * act_v[j]);
        const uint8_t* np = nib_base + static_cast<size_t>(act_l[j]) * nstride;
        for (int h = 0; h < H; h += 32) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(np + (h >> 1)));
            const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, m4));
            const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), m4));
            __m256 a0 = _mm256_load_ps(blk_acc + h + 0);
            __m256 a1 = _mm256_load_ps(blk_acc + h + 8);
            __m256 a2 = _mm256_load_ps(blk_acc + h + 16);
            __m256 a3 = _mm256_load_ps(blk_acc + h + 24);
            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vx, a3);
            _mm256_store_ps(blk_acc + h + 0, a0);
            _mm256_store_ps(blk_acc + h + 8, a1);
            _mm256_store_ps(blk_acc + h + 16, a2);
            _mm256_store_ps(blk_acc + h + 24, a3);
        }
    }
    for (int h = 0; h < H; h += 8) {
        const __m256 s = e8m0_8x_avx2(sc_ptr + h);
        const __m256 b = _mm256_load_ps(blk_acc + h);
        const __m256 o = _mm256_loadu_ps(my_out + h);
        _mm256_storeu_ps(my_out + h, _mm256_fmadd_ps(b, s, o));
    }
#else
    (void)blk_ptr; (void)H; (void)act_l; (void)act_v; (void)k; (void)my_out;
#endif
}

void nc_mxfp4_w2_col_block_accum_multi_avx2_impl(const uint8_t* blk_ptr, int H, int cnt,
                                                 const float* inter32_x_wt,
                                                 float* const* out_ptrs) noexcept {
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    // inter32_x_wt layout: [m * 32 + l] for m in 0..cnt-1, l in 0..31 (cnt <= 8)
    uint8_t tok_active = 0;
    uint8_t lane_mask[32];
    int n_active_lanes = 0;
    int active_lanes[32];
    for (int l = 0; l < 32; ++l) {
        uint8_t mask = 0;
        for (int m = 0; m < cnt; ++m) {
            if (inter32_x_wt[m * 32 + l] != 0.0f) mask |= static_cast<uint8_t>(1u << m);
        }
        lane_mask[l] = mask;
        if (mask) {
            active_lanes[n_active_lanes++] = l;
            tok_active |= mask;
        }
    }
    if (n_active_lanes == 0) return;

    alignas(32) float blk_acc[8][2048];
    for (int m = 0; m < cnt; ++m) {
        if (tok_active & (1u << m)) std::memset(blk_acc[m], 0, static_cast<size_t>(H) * sizeof(float));
    }

    const uint8_t* sc_ptr = blk_ptr;
    const uint8_t* nib_base = blk_ptr + H;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const size_t nstride = static_cast<size_t>(H >> 1);

    for (int ai = 0; ai < n_active_lanes; ++ai) {
        const int l = active_lanes[ai];
        const uint8_t mask = lane_mask[l];
        const uint8_t* np = nib_base + static_cast<size_t>(l) * nstride;
        for (int h = 0; h < H; h += 32) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(np + (h >> 1)));
            const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, m4));
            const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), m4));
            const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
            const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
            const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
            const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
            for (int m = 0; m < cnt; ++m) {
                if (!(mask & (1u << m))) continue;
                const __m256 vx = _mm256_set1_ps(0.5f * inter32_x_wt[m * 32 + l]);
                float* ba = blk_acc[m] + h;
                _mm256_store_ps(ba + 0,  _mm256_fmadd_ps(w0, vx, _mm256_load_ps(ba + 0)));
                _mm256_store_ps(ba + 8,  _mm256_fmadd_ps(w1, vx, _mm256_load_ps(ba + 8)));
                _mm256_store_ps(ba + 16, _mm256_fmadd_ps(w2, vx, _mm256_load_ps(ba + 16)));
                _mm256_store_ps(ba + 24, _mm256_fmadd_ps(w3, vx, _mm256_load_ps(ba + 24)));
            }
        }
    }
    for (int h = 0; h < H; h += 8) {
        const __m256 s = e8m0_8x_avx2(sc_ptr + h);
        for (int m = 0; m < cnt; ++m) {
            if (!(tok_active & (1u << m))) continue;
            const __m256 b = _mm256_load_ps(blk_acc[m] + h);
            const __m256 o = _mm256_loadu_ps(out_ptrs[m] + h);
            _mm256_storeu_ps(out_ptrs[m] + h, _mm256_fmadd_ps(b, s, o));
        }
    }
#else
    (void)blk_ptr; (void)H; (void)cnt; (void)inter32_x_wt; (void)out_ptrs;
#endif
}

}  // namespace strata::nemochonk
