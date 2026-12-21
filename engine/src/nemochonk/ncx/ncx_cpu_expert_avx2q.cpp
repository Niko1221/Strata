// ncx_cpu_expert_avx2q.cpp - optional int8-activation row kernels for AVX2 / AVX-VNNI CPUs (no AVX-512), runtime-selected.
// Compiled with AVX2 only; the AVX-VNNI copy (VEX vpdpbusd, bit-identical sums) is compiled under its own
// target("avxvnni") attribute and reached only after a runtime CPUID check.
//   S2_E8P: 8 group indices -> 8 u64 table rows (magnitudes 0..4, unsigned); sign applied to activation bytes
//   S3_K:   16 low bytes -> four 2-bit planes, 64 high bits as nibbles -> q in 0..7 (bias 3.5), AVX2 S3 act order
//   MXFP4:  pshufb with 2x E2M1 int8 LUT, even/odd halves, skips all-zero 32-element blocks (ReLU^2 sparsity in W2)
// Includes fused vpmaddubsw pairs (plain AVX2), hoisted FP16 superblock scale decode, 2-row blocking,
// and AVX2 vectorized single-codec activation quantizer.
#include "ncx_cpu_expert_impl.hpp"

#include <immintrin.h>

namespace ncx::cpux {

namespace {

inline float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

inline float hmax8(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_movehdup_ps(m));
    return _mm_cvtss_f32(m);
}

inline float sb_d_inv255(const uint8_t* sb) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(sb[0] | (sb[1] << 8)))) * (1.0f / 255.0f);
}

// Pack 32 floats -> 32 int8 (round-to-nearest) using AVX2
inline __m256i quant32_avx2(const float* p, __m256 vinv) {
    const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p), vinv));
    const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p + 8), vinv));
    const __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p + 16), vinv));
    const __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p + 24), vinv));
    const __m256i p01 = _mm256_packs_epi32(i0, i1);
    const __m256i p23 = _mm256_packs_epi32(i2, i3);
    const __m256i b = _mm256_packs_epi16(p01, p23);
    // Fix AVX2 lane interleaving from packs_epi32 + packs_epi16:
    // lanes are [0..3, 8..11, 16..19, 24..27 | 4..7, 12..15, 20..23, 28..31] -> permute 32-bit words!
    return _mm256_permutevar8x32_epi32(b, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
}

}  // namespace

namespace ncx_avx2_plain {
#define NCX_Q_VNNI 0
#define NCX_Q_FN
#include "ncx_cpu_expert_avx2q_rows.inc"
#undef NCX_Q_VNNI
#undef NCX_Q_FN
}  // namespace ncx_avx2_plain

#if defined(NCX_CPUX_HAVE_AVXVNNI)
namespace ncx_avxvnni {
#define NCX_Q_VNNI 1
#if defined(__GNUC__) || defined(__clang__)
#define NCX_Q_FN __attribute__((target("avxvnni")))
#else
#define NCX_Q_FN
#endif
#include "ncx_cpu_expert_avx2q_rows.inc"
#undef NCX_Q_VNNI
#undef NCX_Q_FN
}  // namespace ncx_avxvnni
#endif

void quant_act_code_avx2(const float* x, int n, int code, int8_t* qn, int8_t* qs3, int8_t* qmx, float* d, float* qsum) {
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m128i mx_shuf = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    const __m256i s3_shuf = _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);

    for (int b = 0; b < n; b += 64) {
        const float* xb = x + b;
        __m256 m0 = _mm256_and_ps(_mm256_loadu_ps(xb), absmask);
        __m256 m1 = _mm256_and_ps(_mm256_loadu_ps(xb + 8), absmask);
        m0 = _mm256_max_ps(m0, _mm256_and_ps(_mm256_loadu_ps(xb + 16), absmask));
        m1 = _mm256_max_ps(m1, _mm256_and_ps(_mm256_loadu_ps(xb + 24), absmask));
        m0 = _mm256_max_ps(m0, _mm256_and_ps(_mm256_loadu_ps(xb + 32), absmask));
        m1 = _mm256_max_ps(m1, _mm256_and_ps(_mm256_loadu_ps(xb + 40), absmask));
        m0 = _mm256_max_ps(m0, _mm256_and_ps(_mm256_loadu_ps(xb + 48), absmask));
        m1 = _mm256_max_ps(m1, _mm256_and_ps(_mm256_loadu_ps(xb + 56), absmask));
        const float amax = hmax8(_mm256_max_ps(m0, m1));
        const float dd = amax * (1.0f / 127.0f);
        d[b >> 6] = dd;
        if (amax == 0.f) {
            const __m256i z = _mm256_setzero_si256();
            if (code == DC_E8P) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(qn + b), z);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(qn + b + 32), z);
            } else if (code == DC_MX) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(qmx + b), z);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(qmx + b + 32), z);
            } else {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(qs3 + b), z);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(qs3 + b + 32), z);
                qsum[b >> 6] = 0.f;
            }
            continue;
        }
        const __m256 vinv = _mm256_set1_ps(127.0f / amax);
        const __m256i q0 = quant32_avx2(xb, vinv);
        const __m256i q1 = quant32_avx2(xb + 32, vinv);
        if (code == DC_E8P) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qn + b), q0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qn + b + 32), q1);
        } else if (code == DC_MX) {
            // Per 32-block: 16 even elements then 16 odd elements
            auto pack_mx32 = [&](__m256i qv, int8_t* dst) {
                const __m128i lo = _mm_shuffle_epi8(_mm256_castsi256_si128(qv), mx_shuf);  // [e0..e7 | o0..o7]
                const __m128i hi = _mm_shuffle_epi8(_mm256_extracti128_si256(qv, 1), mx_shuf); // [e8..e15 | o8..o15]
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm_unpacklo_epi64(lo, hi));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16), _mm_unpackhi_epi64(lo, hi));
            };
            pack_mx32(q0, qmx + b);
            pack_mx32(q1, qmx + b + 32);
        } else {
            // S3_K AVX2 order: position 16h + i = element 4i + h (h=0..3, i=0..15)
            const __m256i g0 = _mm256_shuffle_epi8(q0, s3_shuf);
            const __m256i g1 = _mm256_shuffle_epi8(q1, s3_shuf);
            const __m128i A = _mm256_castsi256_si128(g0), B = _mm256_extracti128_si256(g0, 1);
            const __m128i C = _mm256_castsi256_si128(g1), D = _mm256_extracti128_si256(g1, 1);
            const __m128i t0 = _mm_unpacklo_epi32(A, B);
            const __m128i t1 = _mm_unpackhi_epi32(A, B);
            const __m128i t2 = _mm_unpacklo_epi32(C, D);
            const __m128i t3 = _mm_unpackhi_epi32(C, D);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(qs3 + b +  0), _mm_unpacklo_epi64(t0, t2));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(qs3 + b + 16), _mm_unpackhi_epi64(t0, t2));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(qs3 + b + 32), _mm_unpacklo_epi64(t1, t3));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(qs3 + b + 48), _mm_unpackhi_epi64(t1, t3));
            // Sum of all 64 int8 values via maddubs(1, q)
            const __m256i s16 = _mm256_add_epi16(_mm256_maddubs_epi16(ones8, q0), _mm256_maddubs_epi16(ones8, q1));
            const __m256i s32 = _mm256_madd_epi16(s16, ones16);
            __m128i h4 = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
            h4 = _mm_add_epi32(h4, _mm_srli_si128(h4, 8));
            h4 = _mm_add_epi32(h4, _mm_srli_si128(h4, 4));
            qsum[b >> 6] = (float)_mm_cvtsi128_si32(h4);
        }
    }
}

void rows_dot_q_avx2(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows, const float* x,
                     const QAct& q, float* out) {
    ncx_avx2_plain::rows_dot_q_impl(T, code, base, rows, K, r0, nrows, x, q, out);
}

void rows_dot_qm_avx2(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows,
                      const float* const* xs, const QAct* qs, int M, float* const* outs) {
    ncx_avx2_plain::rows_dot_qm_impl(T, code, base, rows, K, r0, nrows, xs, qs, M, outs);
}

#if defined(NCX_CPUX_HAVE_AVXVNNI)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avxvnni")))
#endif
void rows_dot_q_avxvnni(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows,
                        const float* x, const QAct& q, float* out) {
    ncx_avxvnni::rows_dot_q_impl(T, code, base, rows, K, r0, nrows, x, q, out);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avxvnni")))
#endif
void rows_dot_qm_avxvnni(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows,
                         const float* const* xs, const QAct* qs, int M, float* const* outs) {
    ncx_avxvnni::rows_dot_qm_impl(T, code, base, rows, K, r0, nrows, xs, qs, M, outs);
}
#endif

}  // namespace ncx::cpux
