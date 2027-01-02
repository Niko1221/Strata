// ncx_cpu_expert_avx2q.cpp - optional int8-activation row kernels for AVX2 / AVX-VNNI CPUs (no AVX-512), runtime-selected.
// Compiled with AVX2 only; the AVX-VNNI copy (VEX vpdpbusd, bit-identical sums) is compiled under its own
// target("avxvnni") attribute and reached only after a runtime CPUID check.
//   S2_E8P: 8 group indices -> 8 u64 table rows (magnitudes 0..4, unsigned); sign applied to activation bytes
//   S3_K:   16 low bytes -> four 2-bit planes, 64 high bits as nibbles -> q in 0..7 (bias 3.5), AVX2 S3 act order
//   MXFP4:  pshufb with 2x E2M1 int8 LUT, even/odd halves, skips all-zero 32-element blocks (ReLU^2 sparsity in W2)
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

inline float sb_eff(const uint8_t* sb, int j) {
    const float D = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(sb[0] | (sb[1] << 8))));
    return D * ((float)sb[2 + j] * (1.0f / 255.0f));
}

namespace plain {
#define NCX_Q_VNNI 0
#define NCX_Q_FN
#include "ncx_cpu_expert_avx2q_rows.inc"
#undef NCX_Q_VNNI
#undef NCX_Q_FN
}  // namespace plain

#if defined(NCX_CPUX_HAVE_AVXVNNI)
namespace vnni {
#define NCX_Q_VNNI 1
#if defined(__GNUC__) || defined(__clang__)
#define NCX_Q_FN __attribute__((target("avxvnni")))
#else
#define NCX_Q_FN
#endif
#include "ncx_cpu_expert_avx2q_rows.inc"
#undef NCX_Q_VNNI
#undef NCX_Q_FN
}  // namespace vnni
#endif

}  // namespace

void rows_dot_q_avx2(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows, const float* x,
                     const QAct& q, float* out) {
    plain::rows_dot_q_impl(T, code, base, rows, K, r0, nrows, x, q, out);
}

#if defined(NCX_CPUX_HAVE_AVXVNNI)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avxvnni")))
#endif
void rows_dot_q_avxvnni(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows,
                        const float* x, const QAct& q, float* out) {
    vnni::rows_dot_q_impl(T, code, base, rows, K, r0, nrows, x, q, out);
}
#endif

}  // namespace ncx::cpux
