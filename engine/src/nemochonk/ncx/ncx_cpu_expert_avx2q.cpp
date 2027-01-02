// ncx_cpu_expert_avx2q.cpp - optional int8-activation row kernels for AVX2 / AVX-VNNI CPUs (no AVX-512), runtime-selected.
// Compiled with AVX2 only; the AVX-VNNI copy (VEX vpdpbusd, bit-identical sums) is compiled under its own
// target("avxvnni") attribute and reached only after a runtime CPUID check.
//   S2_E8P: 8 group indices -> 8 u64 table rows (magnitudes 0..4, unsigned); sign applied to activation bytes
//   S3_K:   16 low bytes -> four 2-bit planes, 64 high bits as nibbles -> q in 0..7 (bias 3.5), AVX2 S3 act order
//   MXFP4:  pshufb with 2x E2M1 int8 LUT, even/odd halves, skips all-zero 32-element blocks (ReLU^2 sparsity in W2)
#include "ncx_cpu_expert_impl.hpp"

#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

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
#define NCX_Q_VNNI_INT8 0
#if defined(__GNUC__) || defined(__clang__)
#define NCX_Q_FN __attribute__((target("avxvnni")))
#else
#define NCX_Q_FN
#endif
#include "ncx_cpu_expert_avx2q_rows.inc"
#undef NCX_Q_VNNI
#undef NCX_Q_VNNI_INT8
#undef NCX_Q_FN
}  // namespace vnni

#if (defined(_MSC_VER) && _MSC_VER >= 1938) || (defined(__clang__) && __clang_major__ >= 16) || \
    (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 13)
#define NCX_Q_HAVE_VNNI_INT8 1
namespace vnni_int8 {
#define NCX_Q_VNNI 1
#define NCX_Q_VNNI_INT8 1
#if defined(__GNUC__) || defined(__clang__)
#define NCX_Q_FN __attribute__((target("avxvnni,avxvnniint8")))
#else
#define NCX_Q_FN
#endif
#include "ncx_cpu_expert_avx2q_rows.inc"
#undef NCX_Q_VNNI
#undef NCX_Q_VNNI_INT8
#undef NCX_Q_FN
}  // namespace vnni_int8

static bool cpu_avxvnni_int8_ok() {
    static const bool ok = [] {
        const char* no_vnni = std::getenv("STRATA_NO_AVXVNNI");
        if (no_vnni && no_vnni[0] == '1') return false;
        const char* force_isa = std::getenv("STRATA_FORCE_ISA");
        if (force_isa && (std::strcmp(force_isa, "avx2") == 0 || std::strcmp(force_isa, "avxvnni") == 0)) return false;
        unsigned r[4] = {0, 0, 0, 0};
        auto cpuid = [&](unsigned leaf, unsigned sub) {
#if defined(_MSC_VER)
            int x[4];
            __cpuidex(x, (int)leaf, (int)sub);
            for (int i = 0; i < 4; ++i) r[i] = (unsigned)x[i];
#else
            __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
        };
        cpuid(0, 0);
        if (r[0] < 7) return false;
        cpuid(1, 0);
        if (!((r[2] >> 27) & 1u) || !((r[2] >> 12) & 1u) || !((r[2] >> 29) & 1u)) return false;
#if defined(_MSC_VER)
        const unsigned long long xcr0 = _xgetbv(0);
#else
        unsigned lo = 0, hi = 0;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        const unsigned long long xcr0 = ((unsigned long long)hi << 32) | lo;
#endif
        if ((xcr0 & 0x6u) != 0x6u) return false;
        cpuid(7, 0);
        if (!((r[1] >> 5) & 1u) || r[0] < 1) return false;
        cpuid(7, 1);
        return (((r[0] >> 4) & 1u) != 0) && (((r[3] >> 4) & 1u) != 0);
    }();
    return ok;
}
#endif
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
#if defined(NCX_Q_HAVE_VNNI_INT8)
    if (code == DC_MX && cpu_avxvnni_int8_ok()) {
        vnni_int8::rows_dot_q_impl(T, code, base, rows, K, r0, nrows, x, q, out);
        return;
    }
#endif
    vnni::rows_dot_q_impl(T, code, base, rows, K, r0, nrows, x, q, out);
}
#endif

}  // namespace ncx::cpux
