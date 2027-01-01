// src/kernels/cpu/nvfp4_avx2.cpp - see include/strata/kernels/cpu/nvfp4_avx2.hpp.
//
// Per 64-value block, once: its E2M1 values in element order as two 32-byte registers via 256-bit vpshufb + vpermq
// (ggml's reordering: sub-block s keeps value j in the low nibble of qs[8 s + j] and value j + 8 in the high one),
// and the four sub-block scales.  Three runtime-dispatched tiers produce identical int32 sub-block sums and float
// accumulation order (bit-equal to ggml_vec_dot_nvfp4_q8_0's AVX2 path):
//   - AVX-VNNI-INT8 (cpu_avxvnni_int8_ok): signed vpdpbssd on kvalues_fp4 directly;
//   - AVX-VNNI (cpu_avxvnni_ok): unsigned-x-signed vpdpbusd on biased (kvalues_fp4 + 12) with per-token -12*sum4(q);
//   - AVX2 fallback: vpsignb + vpmaddubsw + vpmaddwd.
//
// Needs AVX2, FMA and F16C - what cpu_avx2_ok() checks before anything here is called.
#include "strata/kernels/cpu/nvfp4_avx2.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>

#include <cmath>
#include <cstdlib>
#include <cstring>

#if !defined(STRATA_AVXVNNI)
#define STRATA_AVXVNNI 0
#endif
#if !defined(STRATA_AVXVNNI_INT8)
#define STRATA_AVXVNNI_INT8 0
#endif
#if defined(_MSC_VER)
#define STRATA_NVFP4_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define STRATA_NVFP4_NOINLINE __attribute__((noinline))
#else
#define STRATA_NVFP4_NOINLINE
#endif
#if STRATA_AVXVNNI && (defined(__GNUC__) || defined(__clang__))
#define STRATA_AVXVNNI_FN __attribute__((target("avxvnni")))
#else
#define STRATA_AVXVNNI_FN
#endif
#if STRATA_AVXVNNI_INT8 && (defined(__GNUC__) || defined(__clang__))
#define STRATA_AVXVNNI_INT8_FN __attribute__((target("avxvnniint8")))
#else
#define STRATA_AVXVNNI_INT8_FN
#endif

namespace strata::kernels::cpu {
namespace {

// A compile-time table, not a constructor: this file is compiled for a wide ISA, and a namespace-scope object with a
// constructor runs at program start on EVERY CPU - the compiler vectorises the loop with AVX/FMA, and a CPU without them
// (Westmere, Sandy Bridge, ...) died with an illegal instruction before main (#2324).  Powers of two: exact.
constexpr float pow2i(int e) {
    float r = 1.0f;
    for (; e > 0; --e) r *= 2.0f;
    for (; e < 0; ++e) r *= 0.5f;
    return r;
}
struct Ue4m3Table {   // ggml_ue4m3_to_fp32 (ggml-impl.h): halved for the doubled kvalues_fp4, 0x7F read as 0
    float v[256];
    constexpr Ue4m3Table() : v() {
        for (int x = 0; x < 256; ++x) {
            if (x == 0 || x == 0x7F) { v[x] = 0.0f; continue; }
            const int e = (x >> 3) & 0xF, m = x & 0x7;
            const float raw = e == 0 ? (float) m * pow2i(-9) : (1.0f + (float) m / 8.0f) * pow2i(e - 7);
            v[x] = raw * 0.5f;
        }
    }
};
constexpr Ue4m3Table kUe4m3;

// software prefetch distance in bytes (STRATA_NVFP4_PREFETCH, 0 = off), as the AVX-512 rows
// (read on first use, behind the CPU check: a static initialiser here would run on every CPU, see above)
inline int prefetch_distance() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_NVFP4_PREFETCH");
        return e ? std::atoi(e) : 2048;
    }();
    return v;
}

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

inline float hsum8(const __m256 x) {   // ggml's hsum_float_8
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

constexpr int kMaxBlocks = 64;   // rows of up to 4096 values (n_embd 2560)
constexpr int kMaxW = 8;

struct Acts {   // per token and block, the two Q8_0 blocks' scales; built once per call, reused by every row
    int nt = 0, nb = 0;
    const block_q8_0* y[kMaxW] = {};
    float dy[kMaxW * kMaxBlocks * 2];
    Acts(const void* const* act, int nt_, int nb_) : nt(nt_), nb(nb_) {
        for (int t = 0; t < nt; ++t) {
            y[t] = (const block_q8_0*) act[t];
            for (int ib = 0; ib < 2 * nb; ++ib) dy[(size_t) t * 2 * nb + ib] = h2f(y[t][ib].d);
        }
    }
};

struct ActsBias : Acts {   // AVX-VNNI (vpdpbusd) tier adds per-token -12 * sum4(q) bias without bloating other tiers' stack
    alignas(32) int32_t bias[kMaxW * kMaxBlocks * 2 * 8];
    ActsBias(const void* const* act, int nt_, int nb_) : Acts(act, nt_, nb_) {
        const __m256i c12 = _mm256_set1_epi8(12);
        const __m256i ones = _mm256_set1_epi16(1);
        const __m256i zero = _mm256_setzero_si256();
        for (int t = 0; t < nt; ++t) {
            for (int ib = 0; ib < 2 * nb; ++ib) {
                const size_t idx = (size_t) t * 2 * nb + ib;
                const __m256i q = _mm256_loadu_si256((const __m256i*) y[t][ib].qs);
                const __m256i s = _mm256_madd_epi16(_mm256_maddubs_epi16(c12, q), ones);
                _mm256_store_si256((__m256i*) (bias + idx * 8), _mm256_sub_epi32(zero, s));
            }
        }
    }
};

namespace plain {
#define NVFP4_TIER 0
#define STRATA_NVFP4_FN
#include "nvfp4_avx2_rows.inl"
#undef NVFP4_TIER
#undef STRATA_NVFP4_FN
}  // namespace plain

#if STRATA_AVXVNNI
namespace dpbusd {
#define NVFP4_TIER 1
#define STRATA_NVFP4_FN STRATA_AVXVNNI_FN
#include "nvfp4_avx2_rows.inl"
#undef NVFP4_TIER
#undef STRATA_NVFP4_FN
}  // namespace dpbusd
#endif

#if STRATA_AVXVNNI_INT8
namespace vnni_int8 {
#define NVFP4_TIER 2
#define STRATA_NVFP4_FN STRATA_AVXVNNI_INT8_FN
#include "nvfp4_avx2_rows.inl"
#undef NVFP4_TIER
#undef STRATA_NVFP4_FN
}  // namespace vnni_int8
#endif

// 0 = AVX2, 1 = AVX-VNNI (vpdpbusd), 2 = AVX-VNNI-INT8 (vpdpbssd)
inline int nvfp4_tier() {
#if STRATA_AVXVNNI_INT8
    if (cpu_avxvnni_int8_ok()) return 2;
#endif
#if STRATA_AVXVNNI
    if (cpu_avxvnni_ok()) return 1;
#endif
    return 0;
}

// windows wider than kMaxW (not from the pool) run in balanced slices of at most kMaxW
template <typename F>
inline void slices(int nt, F&& run) {
    const int k = (nt + kMaxW - 1) / kMaxW;
    for (int i = 0, t0 = 0; i < k; ++i) {
        const int w = nt / k + (i < nt % k ? 1 : 0);
        run(t0, w);
        t0 += w;
    }
}

}  // namespace

bool nvfp4_256_fits(int n) { return n % QK_NVFP4 == 0 && n / QK_NVFP4 <= kMaxBlocks; }

void nvfp4_256_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                       float* const* ff, int r0, int r1, float s_gate, float s_up) {
    const int tier = nvfp4_tier();
    slices(nt, [&](int t0, int w) {
        float* const* f = ff + t0;
#if STRATA_AVXVNNI_INT8
        if (tier == 2) { const Acts a(act + t0, w, n / QK_NVFP4); vnni_int8::dispatch_gu(blob, gu_row, up_off, a, f, r0, r1, s_gate, s_up); return; }
#endif
#if STRATA_AVXVNNI
        if (tier == 1) { const ActsBias a(act + t0, w, n / QK_NVFP4); dpbusd::dispatch_gu(blob, gu_row, up_off, a, f, r0, r1, s_gate, s_up); return; }
#endif
        const Acts a(act + t0, w, n / QK_NVFP4);
        plain::dispatch_gu(blob, gu_row, up_off, a, f, r0, r1, s_gate, s_up);
    });
}

void nvfp4_256_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                    int r0, int r1, float scale) {
    const int tier = nvfp4_tier();
    slices(nt, [&](int t0, int k) {
        float* const* o = out + t0;
#if STRATA_AVXVNNI_INT8
        if (tier == 2) { const Acts a(act + t0, k, n / QK_NVFP4); vnni_int8::dispatch_dot(w, row_bytes, a, o, r0, r1, scale); return; }
#endif
#if STRATA_AVXVNNI
        if (tier == 1) { const ActsBias a(act + t0, k, n / QK_NVFP4); dpbusd::dispatch_dot(w, row_bytes, a, o, r0, r1, scale); return; }
#endif
        const Acts a(act + t0, k, n / QK_NVFP4);
        plain::dispatch_dot(w, row_bytes, a, o, r0, r1, scale);
    });
}

}  // namespace strata::kernels::cpu
