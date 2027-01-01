// engine/src/hy4flash_gguf/cpu/fused_gu_cpu.cpp
// Clean-room fused CPU Gate+Up+Clamped-SwiGLU+Rule-E Q8_1 (L1-resident) and 2-row SIMD
// row kernels for Hy4.1-Flash experts.
//
// Features:
//   - Tile-hoisted AVX2 2-row activation reuse across all 12 priority formats (zero dp[8] stack spills)
//   - Tile-hoisted AVX-512 VNNI 2-row fused Gate+Up and 2-row Down (explicit register accumulators, zero array spills)
//   - Brand-new x86 SIMD (AVX2 + AVX-512 VNNI) kernels for IQ4_NL (type 20)
//   - L1-tiled 32-row fused Gate+Up + vectorized 0-ULP own_silu + inline Rule-E ActBlock writeback
//   - Zero std::isfinite() hot scans; zero heap allocations; 0-ULP bit-exact with scalar reference
#if defined(_MSC_VER)
#pragma fp_contract(off)
#elif defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include "fused_gu_cpu.hpp"

#include "own/swiglu_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define STRATA_FUSED_X86 1
#else
#define STRATA_FUSED_X86 0
#endif

#if defined(STRATA_FUSED_AVXVNNI_TU)
#if defined(_MSC_VER)
#define FUSED_INLINE __forceinline
#define FUSED_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define FUSED_INLINE __attribute__((always_inline)) inline
#define FUSED_NOINLINE __attribute__((noinline))
#else
#define FUSED_INLINE inline
#define FUSED_NOINLINE
#endif
#define FUSED_AVX2_ATTR
#define FUSED_VNNI_ATTR
#elif defined(_MSC_VER)
#define FUSED_INLINE __forceinline
#define FUSED_NOINLINE __declspec(noinline)
#define FUSED_AVX2_ATTR
#define FUSED_VNNI_ATTR
#elif defined(__GNUC__) || defined(__clang__)
#define FUSED_INLINE __attribute__((always_inline)) inline
#define FUSED_NOINLINE __attribute__((noinline))
#define FUSED_AVX2_ATTR __attribute__((target("avx2,fma,f16c")))
#define FUSED_VNNI_ATTR __attribute__((target("avx2,fma,f16c,avx512f,avx512vl,avx512bw,avx512dq,avx512vnni")))
#else
#define FUSED_INLINE inline
#define FUSED_NOINLINE
#define FUSED_AVX2_ATTR
#define FUSED_VNNI_ATTR
#endif

namespace strata::hy4_flash::cpu::fused_v2 {

using own::ActBlock;
namespace rows = own_rows;

#if !defined(STRATA_FUSED_AVXVNNI_TU)
#if STRATA_FUSED_X86 && defined(STRATA_OWN_ROWS_AVXVNNI)
namespace avxvnni_detail {
void dot_rows_avxvnni_dispatch(int type, const std::uint8_t* w, std::size_t rb, std::int64_t k,
                               const void* const* act, int nt, int r0, int r1, float* const* out) noexcept;
void fused_gu_avxvnni_dispatch(int gate_type, const std::uint8_t* gate_w, std::size_t gate_rb,
                               int up_type, const std::uint8_t* up_w, std::size_t up_rb,
                               std::int64_t k, float swiglu_clamp,
                               const void* const* act, int nt, int r0, int r1,
                               void* const* hq_out, float* const* ff_out) noexcept;
}  // namespace avxvnni_detail
#endif

void DispatchStats::reset() noexcept {
    fused_gu_calls.store(0, std::memory_order_relaxed);
    fused_gu_quant_calls.store(0, std::memory_order_relaxed);
    fused_gu_vnni_hits.store(0, std::memory_order_relaxed);
    fused_gu_avx2_hits.store(0, std::memory_order_relaxed);
    fused_gu_scalar_hits.store(0, std::memory_order_relaxed);
    fused_down_calls.store(0, std::memory_order_relaxed);
    iq4_nl_simd_hits.store(0, std::memory_order_relaxed);
    simd_swiglu_blocks.store(0, std::memory_order_relaxed);
    expert_eval_calls.store(0, std::memory_order_relaxed);
}

DispatchStats& dispatch_stats() noexcept {
    static DispatchStats s;
    return s;
}

DispatchStatsSnapshot dispatch_stats_snapshot() noexcept {
    const auto& s = dispatch_stats();
    DispatchStatsSnapshot snap;
    snap.fused_gu_calls       = s.fused_gu_calls.load(std::memory_order_relaxed);
    snap.fused_gu_quant_calls = s.fused_gu_quant_calls.load(std::memory_order_relaxed);
    snap.fused_gu_vnni_hits   = s.fused_gu_vnni_hits.load(std::memory_order_relaxed);
    snap.fused_gu_avx2_hits   = s.fused_gu_avx2_hits.load(std::memory_order_relaxed);
    snap.fused_gu_scalar_hits = s.fused_gu_scalar_hits.load(std::memory_order_relaxed);
    snap.fused_down_calls     = s.fused_down_calls.load(std::memory_order_relaxed);
    snap.iq4_nl_simd_hits     = s.iq4_nl_simd_hits.load(std::memory_order_relaxed);
    snap.simd_swiglu_blocks   = s.simd_swiglu_blocks.load(std::memory_order_relaxed);
    snap.expert_eval_calls    = s.expert_eval_calls.load(std::memory_order_relaxed);
    return snap;
}

void reset_dispatch_stats() noexcept { dispatch_stats().reset(); }

bool has_fused_simd(int type) noexcept {
    switch (type) {
        case rows::kTypeIQ2_XXS:
        case rows::kTypeIQ2_S:
        case rows::kTypeQ2_K:
        case rows::kTypeQ3_K:
        case rows::kTypeIQ3_XXS:
        case rows::kTypeIQ3_S:
        case rows::kTypeQ4_K:
        case rows::kTypeQ5_K:
        case rows::kTypeQ6_K:
        case rows::kTypeIQ4_XS:
        case rows::kTypeIQ4_NL:
        case rows::kTypeQ8_0:
            return true;
        default:
            return false;
    }
}

rows::Tier active_tier() noexcept {
#if STRATA_FUSED_X86
    const rows::Tier t = rows::best().tier;
    if (t == rows::Tier::Vnni && rows::available(rows::Tier::Vnni)) return rows::Tier::Vnni;
#if defined(STRATA_OWN_ROWS_AVXVNNI)
    if (t == rows::Tier::AvxVnni && rows::available(rows::Tier::AvxVnni)) return rows::Tier::AvxVnni;
#endif
    if (t == rows::Tier::Avx2 && rows::available(rows::Tier::Avx2)) return rows::Tier::Avx2;
#endif
    return rows::Tier::Scalar;
}
#endif  // !STRATA_FUSED_AVXVNNI_TU

namespace {

constexpr int kActCacheBlocks = 128;
constexpr int kTileRows = 32;

inline int imin(int a, int b) noexcept { return a < b ? a : b; }
inline const ActBlock* ab(const void* p) noexcept { return static_cast<const ActBlock*>(p); }
inline std::uint16_t rd16(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>(p[0] | (static_cast<std::uint16_t>(p[1]) << 8));
}
inline std::uint32_t rd32(const std::uint8_t* p) noexcept {
    std::uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
inline std::uint64_t rd64(const std::uint8_t* p) noexcept {
    std::uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

inline bool type_needs_qsum(int type) noexcept {
    return type == rows::kTypeQ2_K || type == rows::kTypeQ3_K;
}
inline bool type_needs_act_s(int type) noexcept {
    return type == rows::kTypeQ4_K || type == rows::kTypeQ5_K;
}

#if !defined(STRATA_FUSED_AVXVNNI_TU)
inline rows::Tier resolve_tier(int tier_override) noexcept {
    if (tier_override < 0) return active_tier();
#if STRATA_FUSED_X86
    const auto t = static_cast<rows::Tier>(tier_override);
    if (t == rows::Tier::Vnni && rows::available(rows::Tier::Vnni)) return rows::Tier::Vnni;
#if defined(STRATA_OWN_ROWS_AVXVNNI)
    if (t == rows::Tier::AvxVnni && rows::available(rows::Tier::AvxVnni)) return rows::Tier::AvxVnni;
#endif
    if (t == rows::Tier::Avx2 && rows::available(rows::Tier::Avx2)) return rows::Tier::Avx2;
#endif
    return rows::Tier::Scalar;
}
#endif  // !STRATA_FUSED_AVXVNNI_TU

inline float swiglu_scalar(float g, float u, float c) noexcept {
    if (c > 0.0f) {
        g = std::fmin(g, c);
        u = std::fmax(-c, std::fmin(u, c));
    }
    const float s = own::own_silu(g);
    volatile float h = s * u;
    return h;
}

#if !defined(STRATA_FUSED_AVXVNNI_TU)
inline void swiglu_quant_tile32_scalar(const float g[32], const float u[32], float clamp,
                                       ActBlock* hq_out, float* h_opt) noexcept {
    alignas(16) float h[32];
    for (int i = 0; i < 32; ++i) {
        h[i] = swiglu_scalar(g[i], u[i], clamp);
        if (h_opt) h_opt[i] = h[i];
    }
    if (hq_out) own::quantize_act_block(h, hq_out);
}
#endif  // !STRATA_FUSED_AVXVNNI_TU

#if STRATA_FUSED_X86

struct EvenSignMaskTable {
    std::uint64_t neg64[128];
    constexpr EvenSignMaskTable() : neg64{} {
        for (int i = 0; i < 128; ++i) {
            int par = 0;
            for (int b = 0; b < 7; ++b) par ^= (i >> b) & 1;
            const std::uint8_t s = static_cast<std::uint8_t>(i | (par << 7));
            std::uint64_t m = 0;
            for (int b = 0; b < 8; ++b) {
                if ((s >> b) & 1u) m |= (0xFFULL << (8 * b));
            }
            neg64[i] = m;
        }
    }
};
alignas(64) constexpr EvenSignMaskTable kEvenSignMask{};

alignas(16) constexpr std::int8_t kSignedIq4nl16[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};
alignas(16) constexpr std::uint8_t kAbsIq4nl16[16] = {
    127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113
};
alignas(64) constexpr std::int8_t kIq2sQhShuf[64] = {
    0, -1, 0, -1, 0, -1, 0, -1,  8, -1, 8, -1, 8, -1, 8, -1,
    0, -1, 0, -1, 0, -1, 0, -1,  8, -1, 8, -1, 8, -1, 8, -1,
    0, -1, 0, -1, 0, -1, 0, -1,  8, -1, 8, -1, 8, -1, 8, -1,
    0, -1, 0, -1, 0, -1, 0, -1,  8, -1, 8, -1, 8, -1, 8, -1,
};
alignas(64) constexpr std::uint16_t kIq2sQhShift[32] = {
    8, 6, 4, 2, 8, 6, 4, 2, 8, 6, 4, 2, 8, 6, 4, 2,
    8, 6, 4, 2, 8, 6, 4, 2, 8, 6, 4, 2, 8, 6, 4, 2,
};

FUSED_INLINE std::uint64_t even_parity8_swar(std::uint64_t x) noexcept {
    std::uint64_t t = (x ^ (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    t ^= (t >> 2);
    t ^= (t >> 1);
    return x | ((t & 0x0101010101010101ULL) << 7);
}
FUSED_INLINE std::uint32_t pack4_7bit(std::uint32_t a) noexcept {
    return (a & 0x7Fu) | ((a << 1) & 0x7F00u) | ((a << 2) & 0x7F0000u) | ((a << 3) & 0x7F000000u);
}
FUSED_INLINE std::uint64_t even_sign_mask64_swar(std::uint32_t a, std::uint32_t b) noexcept {
    const std::uint64_t x = static_cast<std::uint64_t>(pack4_7bit(a)) |
                            (static_cast<std::uint64_t>(pack4_7bit(b)) << 32);
    return even_parity8_swar(x);
}
FUSED_INLINE void pf_t0(const std::uint8_t* p, const std::uint8_t* end) noexcept {
    if (p < end) _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
}

struct SharedActPack {
    alignas(64) std::int8_t q[rows::kMaxTokens][kActCacheBlocks * 32];
    alignas(32) float d[rows::kMaxTokens][kActCacheBlocks];
    alignas(32) float s[rows::kMaxTokens][kActCacheBlocks];
    alignas(32) std::int32_t qsum0[rows::kMaxTokens][kActCacheBlocks];
    alignas(32) std::int32_t qsum1[rows::kMaxTokens][kActCacheBlocks];
    bool cached = false;
};

// ============================================================================================================
// AVX2 + FMA + F16C TIER (tile-hoisted 2-row activation reuse, zero dp[8] spills, L1 fused SwiGLU+Q8_1)
// ============================================================================================================
namespace avx2_ns {

FUSED_AVX2_ATTR FUSED_INLINE float h2f(std::uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}
FUSED_AVX2_ATTR FUSED_INLINE __m256i load256(const void* p) noexcept {
    return _mm256_loadu_si256(static_cast<const __m256i*>(p));
}
FUSED_AVX2_ATTR FUSED_INLINE __m256i dot_u8s8(__m256i u, __m256i s) noexcept {
#if defined(STRATA_FUSED_AVXVNNI_TU)
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, s);
#else
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
#endif
}
FUSED_AVX2_ATTR FUSED_INLINE __m256i sum4x4_256(__m256i a, __m256i b, __m256i c, __m256i d) noexcept {
    const __m256i t0 = _mm256_unpacklo_epi32(a, b);
    const __m256i t1 = _mm256_unpackhi_epi32(a, b);
    const __m256i t2 = _mm256_unpacklo_epi32(c, d);
    const __m256i t3 = _mm256_unpackhi_epi32(c, d);
    const __m256i s01 = _mm256_add_epi32(t0, t1);
    const __m256i s23 = _mm256_add_epi32(t2, t3);
    return _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
}
FUSED_AVX2_ATTR FUSED_INLINE void merge_split2(__m256i h0, __m256i h1, __m256i& isum0, __m256i& isum1) noexcept {
    isum0 = _mm256_permute2x128_si256(h0, h1, 0x20);
    isum1 = _mm256_permute2x128_si256(h0, h1, 0x31);
}
FUSED_AVX2_ATTR FUSED_INLINE __m256i merge_sum8(__m256i h0, __m256i h1) noexcept {
    const __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(h0), _mm256_extracti128_si256(h0, 1));
    const __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(h1), _mm256_extracti128_si256(h1, 1));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(s0), s1, 1);
}
FUSED_AVX2_ATTR FUSED_INLINE int hsum4_128(__m128i v) noexcept {
    const __m128i t = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1)));
}
FUSED_AVX2_ATTR FUSED_INLINE int hsum_epi32(__m256i v) noexcept {
    return hsum4_128(_mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)));
}
FUSED_AVX2_ATTR FUSED_INLINE float butterfly_x4(__m256 a0, __m256 a1, __m256 a2, __m256 a3) noexcept {
    const __m256 u = _mm256_add_ps(_mm256_add_ps(a0, a2), _mm256_add_ps(a1, a3));
    const __m128 w = _mm_add_ps(_mm256_castps256_ps128(u), _mm256_extractf128_ps(u, 1));
    const __m128 x = _mm_add_ps(w, _mm_shuffle_ps(w, w, 0x4E));
    return _mm_cvtss_f32(_mm_add_ps(x, _mm_shuffle_ps(x, x, 0xB1)));
}
FUSED_AVX2_ATTR FUSED_INLINE __m256i sign_mask32(std::uint32_t sn32, __m256i shuf, __m256i bits) noexcept {
    const __m256i b = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(sn32)), shuf);
    return _mm256_cmpeq_epi8(_mm256_and_si256(b, bits), bits);
}
FUSED_AVX2_ATTR FUSED_INLINE __m256 dup_even4(__m256 v) noexcept {
    const __m128 ev = _mm_shuffle_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1), 0x88);
    return _mm256_insertf128_ps(_mm256_castps128_ps256(ev), ev, 1);
}
FUSED_AVX2_ATTR FUSED_INLINE __m256 dup_odd4(__m256 v) noexcept {
    const __m128 od = _mm_shuffle_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1), 0xDD);
    return _mm256_insertf128_ps(_mm256_castps128_ps256(od), od, 1);
}
FUSED_AVX2_ATTR FUSED_INLINE __m256 lo_even4_z(__m256 v) noexcept {
    const __m128 ev = _mm_shuffle_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1), 0x88);
    return _mm256_insertf128_ps(_mm256_castps128_ps256(ev), _mm_setzero_ps(), 1);
}
FUSED_AVX2_ATTR FUSED_INLINE __m256 lo_odd4_z(__m256 v) noexcept {
    const __m128 od = _mm_shuffle_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1), 0xDD);
    return _mm256_insertf128_ps(_mm256_castps128_ps256(od), _mm_setzero_ps(), 1);
}
FUSED_AVX2_ATTR FUSED_INLINE void unpack_kscales(const std::uint8_t* blk, __m256& dsc, __m256& mm) noexcept {
    const float d = h2f(rd16(blk)), dmin = h2f(rd16(blk + 2));
    const std::uint32_t u0 = rd32(blk + 4), u1 = rd32(blk + 8), u2 = rd32(blk + 12);
    const std::uint32_t sc_lo = u0 & 0x3f3f3f3fu, mn_lo = u1 & 0x3f3f3f3fu;
    const std::uint32_t sc_hi = (u2 & 0x0f0f0f0fu) | (((u0 >> 6) & 0x03030303u) << 4);
    const std::uint32_t mn_hi = ((u2 >> 4) & 0x0f0f0f0fu) | (((u1 >> 6) & 0x03030303u) << 4);
    dsc = _mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_set_epi32(0, 0, static_cast<int>(sc_hi), static_cast<int>(sc_lo)))));
    mm  = _mm256_mul_ps(_mm256_set1_ps(dmin), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_set_epi32(0, 0, static_cast<int>(mn_hi), static_cast<int>(mn_lo)))));
}
FUSED_AVX2_ATTR FUSED_INLINE __m256i iq2xxs_load_gv(const std::uint64_t* grid, std::uint32_t a0) noexcept {
    const __m128i lo = _mm_set_epi64x(static_cast<long long>(grid[(a0 >> 8) & 0xFFu]), static_cast<long long>(grid[a0 & 0xFFu]));
    const __m128i hi = _mm_set_epi64x(static_cast<long long>(grid[a0 >> 24]),          static_cast<long long>(grid[(a0 >> 16) & 0xFFu]));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}
FUSED_AVX2_ATTR FUSED_INLINE __m256i iq2s_load_gv(const std::uint64_t* grid, const std::uint8_t* qp, std::uint32_t h) noexcept {
    const std::uint32_t q = rd32(qp);
    const std::uint64_t* const g0 = grid + ((h & 0x03u) << 8);
    const std::uint64_t* const g1 = grid + ((h & 0x0Cu) << 6);
    const std::uint64_t* const g2 = grid + ((h & 0x30u) << 4);
    const std::uint64_t* const g3 = grid + ((h & 0xC0u) << 2);
    const __m128i lo = _mm_set_epi64x(static_cast<long long>(g1[(q >> 8) & 0xFFu]), static_cast<long long>(g0[q & 0xFFu]));
    const __m128i hi = _mm_set_epi64x(static_cast<long long>(g3[q >> 24]),          static_cast<long long>(g2[(q >> 16) & 0xFFu]));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}
FUSED_AVX2_ATTR FUSED_INLINE __m128i iq3s_load_gv128(const std::uint32_t* grid, std::uint32_t q, std::uint32_t h) noexcept {
    const std::uint32_t* const p0 = grid + ((h & 1u) << 8);
    const std::uint32_t* const p1 = grid + ((h & 2u) << 7);
    const std::uint32_t* const p2 = grid + ((h & 4u) << 6);
    const std::uint32_t* const p3 = grid + ((h & 8u) << 5);
    __m128i v = _mm_cvtsi32_si128(static_cast<int>(p0[q & 0xFFu]));
    v = _mm_insert_epi32(v, static_cast<int>(p1[(q >> 8) & 0xFFu]), 1);
    v = _mm_insert_epi32(v, static_cast<int>(p2[(q >> 16) & 0xFFu]), 2);
    v = _mm_insert_epi32(v, static_cast<int>(p3[q >> 24]), 3);
    return v;
}
FUSED_AVX2_ATTR FUSED_INLINE __m256i iq3s_load_gv(const std::uint32_t* grid, const std::uint8_t* qp, std::uint32_t h) noexcept {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(iq3s_load_gv128(grid, rd32(qp), h)),
                                   iq3s_load_gv128(grid, rd32(qp + 4), h >> 4), 1);
}
FUSED_AVX2_ATTR FUSED_INLINE __m128i iq3xxs_load_gv128(const std::uint32_t* grid, std::uint32_t q) noexcept {
    __m128i v = _mm_cvtsi32_si128(static_cast<int>(grid[q & 0xFFu]));
    v = _mm_insert_epi32(v, static_cast<int>(grid[(q >> 8) & 0xFFu]), 1);
    v = _mm_insert_epi32(v, static_cast<int>(grid[(q >> 16) & 0xFFu]), 2);
    v = _mm_insert_epi32(v, static_cast<int>(grid[q >> 24]), 3);
    return v;
}
FUSED_AVX2_ATTR FUSED_INLINE __m256i iq3xxs_load_gv(const std::uint32_t* grid, const std::uint8_t* qp) noexcept {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(iq3xxs_load_gv128(grid, rd32(qp))),
                                   iq3xxs_load_gv128(grid, rd32(qp + 4)), 1);
}
FUSED_AVX2_ATTR FUSED_INLINE __m256 iq4xs_scales(const std::uint8_t* blk, __m256i sh_l, __m256i sh_h,
                                                 __m256i m15_32, __m256i m3_32, __m256i c32_32) noexcept {
    const float d = h2f(rd16(blk));
    const __m256i sl = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(rd32(blk + 4))), sh_l), m15_32);
    const __m256i sh = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(rd16(blk + 2))), sh_h), m3_32), 4);
    return _mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_or_si256(sl, sh), c32_32)));
}
FUSED_AVX2_ATTR FUSED_INLINE __m256 load_d8_stride18(const std::uint8_t* blk0) noexcept {
    const __m128i h8 = _mm_setr_epi16(
        static_cast<short>(rd16(blk0 +   0)), static_cast<short>(rd16(blk0 +  18)),
        static_cast<short>(rd16(blk0 +  36)), static_cast<short>(rd16(blk0 +  54)),
        static_cast<short>(rd16(blk0 +  72)), static_cast<short>(rd16(blk0 +  90)),
        static_cast<short>(rd16(blk0 + 108)), static_cast<short>(rd16(blk0 + 126)));
    return _mm256_cvtph_ps(h8);
}
FUSED_AVX2_ATTR FUSED_INLINE __m256 load_d8_stride34(const std::uint8_t* blk0) noexcept {
    const __m128i h8 = _mm_setr_epi16(
        static_cast<short>(rd16(blk0 +   0)), static_cast<short>(rd16(blk0 +  34)),
        static_cast<short>(rd16(blk0 +  68)), static_cast<short>(rd16(blk0 + 102)),
        static_cast<short>(rd16(blk0 + 136)), static_cast<short>(rd16(blk0 + 170)),
        static_cast<short>(rd16(blk0 + 204)), static_cast<short>(rd16(blk0 + 238)));
    return _mm256_cvtph_ps(h8);
}

FUSED_AVX2_ATTR void fill_act_pack(SharedActPack& ap, const void* const* act, int t0, int nn, int n32,
                                   bool need_s, bool need_qsum) noexcept {
    ap.cached = (n32 <= kActCacheBlocks);
    if (!ap.cached) return;
    const __m256i ones8 = _mm256_set1_epi8(1);
    for (int t = 0; t < nn; ++t) {
        const ActBlock* a = ab(act[t0 + t]);
        for (int b = 0; b < n32; ++b) {
            ap.d[t][b] = a[b].d;
            if (need_s) ap.s[t][b] = a[b].s;
            const __m256i qv = load256(a[b].q);
            _mm256_store_si256(reinterpret_cast<__m256i*>(ap.q[t] + 32 * b), qv);
            if (need_qsum) {
                const __m256i dv = dot_u8s8(ones8, qv);
                ap.qsum0[t][b] = hsum4_128(_mm256_castsi256_si128(dv));
                ap.qsum1[t][b] = hsum4_128(_mm256_extracti128_si256(dv, 1));
            }
        }
    }
}

// Vectorized 0-ULP bit-exact own_expf / own_swiglu / Rule-E Q8_1
FUSED_AVX2_ATTR FUSED_INLINE __m256 own_expf_ps(__m256 x) noexcept {
    const __m256 lo_lim = _mm256_set1_ps(-87.5f), hi_lim = _mm256_set1_ps(88.7f);
    const __m256 zero   = _mm256_setzero_ps(), inf_v = _mm256_set1_ps(std::numeric_limits<float>::infinity());
    const __m256 gt_lo  = _mm256_cmp_ps(x, lo_lim, _CMP_GT_OQ);
    const __m256 is_nan = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
    const __m256 ge_hi  = _mm256_cmp_ps(x, hi_lim, _CMP_GE_OQ);
    const __m256 xs     = _mm256_and_ps(x, _mm256_andnot_ps(ge_hi, gt_lo));

    const __m256 t  = _mm256_add_ps(_mm256_mul_ps(xs, _mm256_set1_ps(1.44269504088896341f)), _mm256_set1_ps(0.5f));
    const __m256 k  = _mm256_floor_ps(t);
    const __m256 nk = _mm256_xor_ps(k, _mm256_set1_ps(-0.0f));
    __m256 r = _mm256_fmadd_ps(nk, _mm256_set1_ps(0.693145751953125f), xs);
    r        = _mm256_fmadd_ps(nk, _mm256_set1_ps(1.42860677e-06f), r);

    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));

    const __m256 y      = _mm256_add_ps(_mm256_fmadd_ps(p, _mm256_mul_ps(r, r), r), _mm256_set1_ps(1.0f));
    const __m256i ki    = _mm256_cvttps_epi32(k);
    const __m256i c127  = _mm256_set1_epi32(127);
    const __m256i gt127 = _mm256_cmpgt_epi32(ki, c127);
    const __m256 res_n  = _mm256_mul_ps(y, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ki, c127), 23)));
    const __m256 res_hi = _mm256_mul_ps(_mm256_mul_ps(y, _mm256_castsi256_ps(_mm256_set1_epi32((127 + 127) << 23))), _mm256_set1_ps(2.0f));
    __m256 res = _mm256_blendv_ps(res_n, res_hi, _mm256_castsi256_ps(gt127));
    res = _mm256_blendv_ps(zero, res, gt_lo);
    res = _mm256_blendv_ps(res, inf_v, ge_hi);
    res = _mm256_blendv_ps(res, x, is_nan);
    return res;
}

FUSED_AVX2_ATTR FUSED_INLINE __m256 own_swiglu_ps(__m256 g, __m256 u, float clamp) noexcept {
    if (clamp > 0.0f) {
        const __m256 c = _mm256_set1_ps(clamp), nc = _mm256_set1_ps(-clamp);
        g = _mm256_min_ps(g, c);
        u = _mm256_max_ps(_mm256_min_ps(u, c), nc);
    }
    const __m256 e = own_expf_ps(_mm256_xor_ps(g, _mm256_set1_ps(-0.0f)));
    return _mm256_mul_ps(_mm256_div_ps(g, _mm256_add_ps(_mm256_set1_ps(1.0f), e)), u);
}

FUSED_AVX2_ATTR void swiglu_quant_tile32_avx2(const float g[32], const float u[32], float clamp,
                                              ActBlock* hq_out, float* h_opt) noexcept {
    __m256 v[4];
    for (int i = 0; i < 4; ++i) {
        v[i] = own_swiglu_ps(_mm256_loadu_ps(g + 8 * i), _mm256_loadu_ps(u + 8 * i), clamp);
        if (h_opt) _mm256_storeu_ps(h_opt + 8 * i, v[i]);
    }
    if (!hq_out) return;
    const __m256 absmask  = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 signmask = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(0x80000000u)));
    const __m256 half = _mm256_set1_ps(0.5f), lim = _mm256_set1_ps(127.0f), nlim = _mm256_set1_ps(-127.0f);
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    __m256 m = _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(v[0], absmask), _mm256_and_ps(v[1], absmask)),
                             _mm256_max_ps(_mm256_and_ps(v[2], absmask), _mm256_and_ps(v[3], absmask)));
    m = _mm256_max_ps(m, _mm256_permute2f128_ps(m, m, 1));
    m = _mm256_max_ps(m, _mm256_shuffle_ps(m, m, 0x4E));
    m = _mm256_max_ps(m, _mm256_shuffle_ps(m, m, 0xB1));
    const float amax = _mm_cvtss_f32(_mm256_castps256_ps128(m));
    if (amax >= own::kActFlush) {
        const __m256 idv = _mm256_set1_ps(127.0f / amax);
        __m256i q[4];
        for (int i = 0; i < 4; ++i) {
            const __m256 t = _mm256_mul_ps(v[i], idv);
            __m256 r = _mm256_floor_ps(_mm256_add_ps(_mm256_and_ps(t, absmask), half));
            r = _mm256_or_ps(r, _mm256_and_ps(t, signmask));
            r = _mm256_min_ps(_mm256_max_ps(r, nlim), lim);
            q[i] = _mm256_cvttps_epi32(r);
        }
        const __m256i p = _mm256_packs_epi16(_mm256_packs_epi32(q[0], q[1]), _mm256_packs_epi32(q[2], q[3]));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(hq_out->q), _mm256_permutevar8x32_epi32(p, order));
        hq_out->d = amax / 127.0f;
        hq_out->s = hq_out->d * static_cast<float>(hsum_epi32(_mm256_add_epi32(_mm256_add_epi32(q[0], q[1]),
                                                                               _mm256_add_epi32(q[2], q[3]))));
    } else {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(hq_out->q), _mm256_setzero_si256());
        hq_out->d = 0.0f;
        hq_out->s = 0.0f;
    }
}

FUSED_AVX2_ATTR void swiglu_partial_avx2(const float* g, const float* u, int cnt, float clamp, float* h_out) noexcept {
    int i = 0;
    for (; i + 7 < cnt; i += 8) {
        _mm256_storeu_ps(h_out + i, own_swiglu_ps(_mm256_loadu_ps(g + i), _mm256_loadu_ps(u + i), clamp));
    }
    for (; i < cnt; ++i) h_out[i] = swiglu_scalar(g[i], u[i], clamp);
}

// ============================================================================================================
// Tile-Hoisted AVX2 2-Row Runners (1 call per tile/range; ZERO dp[8] stack spills; software prefetch!)
// FusedGU=true : processes (w0[r], w1[r]) for r in [r0, r1) -> writes out0[r], out1[r]
// FusedGU=false: processes (w0[r], w0[r+1]) for r in [r0, r1) -> writes out0[r], out0[r+1]
// ============================================================================================================
#define AVX2_LOOP_BEGIN(w0, rb0, w1, rb1, r0, r1, out0, out1)                                       \
    const std::uint8_t* const end0 = (w0) + static_cast<std::size_t>(r1) * (rb0);                   \
    const std::uint8_t* const end1 = FusedGU ? ((w1) + static_cast<std::size_t>(r1) * (rb1)) : end0;\
    const int step = FusedGU ? 1 : 2;                                                               \
    for (int r = (r0); r < (r1); r += step) {                                                       \
        const std::uint8_t* row0 = (w0) + static_cast<std::size_t>(r) * (rb0);                      \
        const bool has_r1 = FusedGU || (r + 1 < (r1));                                              \
        const std::uint8_t* row1 = FusedGU ? ((w1) + static_cast<std::size_t>(r) * (rb1))           \
                                           : (has_r1 ? (row0 + (rb0)) : row0);

#define AVX2_LOOP_STORE(out0, out1, y0, y1)                                                         \
        if constexpr (FusedGU) { (out0)[r] = (y0); (out1)[r] = (y1); }                              \
        else { (out0)[r] = (y0); if (has_r1) (out0)[r + 1] = (y1); }                                \
    }

// 1. IQ2_XXS (type 16, 66 B)
template <bool FusedGU>
FUSED_AVX2_ATTR FUSED_NOINLINE void run_iq2_xxs(const std::uint8_t* w0, std::size_t rb0,
                                                const std::uint8_t* w1, std::size_t rb1,
                                                int nsb, int r0, int r1,
                                                const std::int8_t* aq, const float* ad_buf,
                                                float* out0, float* out1) noexcept {
    const std::uint64_t* const grid = rows::tables::iq2xxs_grid();
    const __m256 half = _mm256_set1_ps(0.5f), quarter = _mm256_set1_ps(0.25f);
    AVX2_LOOP_BEGIN(w0, rb0, w1, rb1, r0, r1, out0, out1)
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk0 = row0 + static_cast<std::size_t>(sb) * 66;
            const std::uint8_t* blk1 = row1 + static_cast<std::size_t>(sb) * 66;
            pf_t0(blk0 + 512, end0); pf_t0(blk1 + 512, end1);
            const std::int8_t* qsb = aq + 256 * sb;
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * sb);
            {
                __m256i h0, h1;
                for (int hi = 0; hi < 2; ++hi) {
                    __m256i d[4];
                    for (int k = 0; k < 4; ++k) {
                        const int ib = 4 * hi + k;
                        const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 32 * ib));
                        const std::uint32_t u0 = rd32(blk0 + 2 + 8 * ib), u1 = rd32(blk0 + 6 + 8 * ib);
                        const __m256i n0 = _mm256_set_epi64x(
                            static_cast<long long>(kEvenSignMask.neg64[(u1 >> 21) & 127u]),
                            static_cast<long long>(kEvenSignMask.neg64[(u1 >> 14) & 127u]),
                            static_cast<long long>(kEvenSignMask.neg64[(u1 >>  7) & 127u]),
                            static_cast<long long>(kEvenSignMask.neg64[ u1        & 127u]));
                        d[k] = dot_u8s8(iq2xxs_load_gv(grid, u0), _mm256_sub_epi8(_mm256_xor_si256(xv, n0), n0));
                    }
                    if (hi == 0) h0 = sum4x4_256(d[0], d[1], d[2], d[3]);
                    else         h1 = sum4x4_256(d[0], d[1], d[2], d[3]);
                }
                const __m256i ax0 = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(
                    _mm256_castsi256_ps(load256(blk0 + 2)), _mm256_castsi256_ps(load256(blk0 + 34)), 0xDD)), 0xD8);
                const __m256 s0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(h2f(rd16(blk0))),
                                                              _mm256_add_ps(half, _mm256_cvtepi32_ps(_mm256_srli_epi32(ax0, 28)))), quarter);
                const __m256 c0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(merge_sum8(h0, h1)), _mm256_mul_ps(s0, ad), a0);
                a0 = a1; a1 = a2; a2 = a3; a3 = c0;
            }
            {
                __m256i h0, h1;
                for (int hi = 0; hi < 2; ++hi) {
                    __m256i d[4];
                    for (int k = 0; k < 4; ++k) {
                        const int ib = 4 * hi + k;
                        const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 32 * ib));
                        const std::uint32_t v0 = rd32(blk1 + 2 + 8 * ib), v1 = rd32(blk1 + 6 + 8 * ib);
                        const __m256i n1 = _mm256_set_epi64x(
                            static_cast<long long>(kEvenSignMask.neg64[(v1 >> 21) & 127u]),
                            static_cast<long long>(kEvenSignMask.neg64[(v1 >> 14) & 127u]),
                            static_cast<long long>(kEvenSignMask.neg64[(v1 >>  7) & 127u]),
                            static_cast<long long>(kEvenSignMask.neg64[ v1        & 127u]));
                        d[k] = dot_u8s8(iq2xxs_load_gv(grid, v0), _mm256_sub_epi8(_mm256_xor_si256(xv, n1), n1));
                    }
                    if (hi == 0) h0 = sum4x4_256(d[0], d[1], d[2], d[3]);
                    else         h1 = sum4x4_256(d[0], d[1], d[2], d[3]);
                }
                const __m256i ax1 = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(
                    _mm256_castsi256_ps(load256(blk1 + 2)), _mm256_castsi256_ps(load256(blk1 + 34)), 0xDD)), 0xD8);
                const __m256 s1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(h2f(rd16(blk1))),
                                                              _mm256_add_ps(half, _mm256_cvtepi32_ps(_mm256_srli_epi32(ax1, 28)))), quarter);
                const __m256 c1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(merge_sum8(h0, h1)), _mm256_mul_ps(s1, ad), b0);
                b0 = b1; b1 = b2; b2 = b3; b3 = c1;
            }
        }
        AVX2_LOOP_STORE(out0, out1, butterfly_x4(a0, a1, a2, a3), butterfly_x4(b0, b1, b2, b3))
}

// 2. IQ2_S (type 22, 82 B)
template <bool FusedGU>
FUSED_AVX2_ATTR FUSED_NOINLINE void run_iq2_s(const std::uint8_t* w0, std::size_t rb0,
                                              const std::uint8_t* w1, std::size_t rb1,
                                              int nsb, int r0, int r1,
                                              const std::int8_t* aq, const float* ad_buf,
                                              float* out0, float* out1) noexcept {
    const std::uint64_t* const grid = rows::tables::iq2s_grid();
    const __m128i m4_128 = _mm_set1_epi8(0x0F);
    const __m256 half = _mm256_set1_ps(0.5f), quarter = _mm256_set1_ps(0.25f);
    const __m256i shuf = _mm256_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bits = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
    AVX2_LOOP_BEGIN(w0, rb0, w1, rb1, r0, r1, out0, out1)
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk0 = row0 + static_cast<std::size_t>(sb) * 82;
            const std::uint8_t* blk1 = row1 + static_cast<std::size_t>(sb) * 82;
            pf_t0(blk0 + 512, end0); pf_t0(blk1 + 512, end1);
            const std::int8_t* qsb = aq + 256 * sb;
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * sb);
            {
                __m256i h0, h1;
                for (int hi = 0; hi < 2; ++hi) {
                    __m256i d[4];
                    for (int k = 0; k < 4; ++k) {
                        const int ib = 4 * hi + k;
                        const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 32 * ib));
                        const __m256i n0 = sign_mask32(rd32(blk0 + 34 + 4 * ib), shuf, bits);
                        d[k] = dot_u8s8(iq2s_load_gv(grid, blk0 + 2 + 4 * ib, blk0[66 + ib]), _mm256_sub_epi8(_mm256_xor_si256(xv, n0), n0));
                    }
                    if (hi == 0) h0 = sum4x4_256(d[0], d[1], d[2], d[3]);
                    else         h1 = sum4x4_256(d[0], d[1], d[2], d[3]);
                }
                const __m128i sb8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk0 + 74));
                const __m256 dv = _mm256_set1_ps(h2f(rd16(blk0)));
                const __m256 db0 = _mm256_mul_ps(_mm256_mul_ps(dv, _mm256_add_ps(half, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(sb8, m4_128))))), quarter);
                const __m256 db1 = _mm256_mul_ps(_mm256_mul_ps(dv, _mm256_add_ps(half, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb8, 4), m4_128))))), quarter);
                __m256i is0, is1; merge_split2(h0, h1, is0, is1);
                __m256 c = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is0), _mm256_mul_ps(db0, ad), a0);
                c = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is1), _mm256_mul_ps(db1, ad), c);
                a0 = a1; a1 = a2; a2 = a3; a3 = c;
            }
            {
                __m256i h0, h1;
                for (int hi = 0; hi < 2; ++hi) {
                    __m256i d[4];
                    for (int k = 0; k < 4; ++k) {
                        const int ib = 4 * hi + k;
                        const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 32 * ib));
                        const __m256i n1 = sign_mask32(rd32(blk1 + 34 + 4 * ib), shuf, bits);
                        d[k] = dot_u8s8(iq2s_load_gv(grid, blk1 + 2 + 4 * ib, blk1[66 + ib]), _mm256_sub_epi8(_mm256_xor_si256(xv, n1), n1));
                    }
                    if (hi == 0) h0 = sum4x4_256(d[0], d[1], d[2], d[3]);
                    else         h1 = sum4x4_256(d[0], d[1], d[2], d[3]);
                }
                const __m128i sb8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk1 + 74));
                const __m256 dv = _mm256_set1_ps(h2f(rd16(blk1)));
                const __m256 db0 = _mm256_mul_ps(_mm256_mul_ps(dv, _mm256_add_ps(half, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(sb8, m4_128))))), quarter);
                const __m256 db1 = _mm256_mul_ps(_mm256_mul_ps(dv, _mm256_add_ps(half, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb8, 4), m4_128))))), quarter);
                __m256i is0, is1; merge_split2(h0, h1, is0, is1);
                __m256 c = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is0), _mm256_mul_ps(db0, ad), b0);
                c = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is1), _mm256_mul_ps(db1, ad), c);
                b0 = b1; b1 = b2; b2 = b3; b3 = c;
            }
        }
        AVX2_LOOP_STORE(out0, out1, butterfly_x4(a0, a1, a2, a3), butterfly_x4(b0, b1, b2, b3))
}

// 3. Q2_K (type 10, 84 B)
template <bool FusedGU>
FUSED_AVX2_ATTR FUSED_NOINLINE void run_q2_k(const std::uint8_t* w0, std::size_t rb0,
                                             const std::uint8_t* w1, std::size_t rb1,
                                             int nsb, int r0, int r1,
                                             const std::int8_t* aq, const float* ad_buf,
                                             const std::int32_t* qsum0, const std::int32_t* qsum1,
                                             float* out0, float* out1) noexcept {
    const __m128i m4_128 = _mm_set1_epi8(0x0F);
    const __m128i ev_idx = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i od_idx = _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i m3 = _mm256_set1_epi8(3);
    AVX2_LOOP_BEGIN(w0, rb0, w1, rb1, r0, r1, out0, out1)
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk0 = row0 + static_cast<std::size_t>(sb) * 84;
            const std::uint8_t* blk1 = row1 + static_cast<std::size_t>(sb) * 84;
            pf_t0(blk0 + 512, end0); pf_t0(blk1 + 512, end1);
            const std::int8_t* qsb = aq + 256 * sb;
            __m256i h0_a, h1_a, h0_b, h1_b;
            for (int n128 = 0; n128 < 2; ++n128) {
                __m256i qa = load256(blk0 + 16 + 32 * n128), qb = load256(blk1 + 16 + 32 * n128);
                __m256i da[4], db[4];
                for (int sub = 0; sub < 4; ++sub) {
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 128 * n128 + 32 * sub));
                    da[sub] = dot_u8s8(_mm256_and_si256(qa, m3), xv);
                    db[sub] = dot_u8s8(_mm256_and_si256(qb, m3), xv);
                    qa = _mm256_srli_epi16(qa, 2);
                    qb = _mm256_srli_epi16(qb, 2);
                }
                if (n128 == 0) { h0_a = sum4x4_256(da[0], da[1], da[2], da[3]); h0_b = sum4x4_256(db[0], db[1], db[2], db[3]); }
                else           { h1_a = sum4x4_256(da[0], da[1], da[2], da[3]); h1_b = sum4x4_256(db[0], db[1], db[2], db[3]); }
            }
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * sb);
            const __m256i qs0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsum0 + 8 * sb));
            const __m256i qs1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsum1 + 8 * sb));
            {
                const __m128i sc16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0));
                const __m128i scn = _mm_and_si128(sc16, m4_128), mnn = _mm_and_si128(_mm_srli_epi16(sc16, 4), m4_128);
                __m256i s0, s1; merge_split2(h0_a, h1_a, s0, s1);
                const __m256i pos = _mm256_add_epi32(_mm256_mullo_epi32(s0, _mm256_cvtepu8_epi32(_mm_shuffle_epi8(scn, ev_idx))),
                                                     _mm256_mullo_epi32(s1, _mm256_cvtepu8_epi32(_mm_shuffle_epi8(scn, od_idx))));
                const __m256i neg = _mm256_add_epi32(_mm256_mullo_epi32(qs0, _mm256_cvtepu8_epi32(_mm_shuffle_epi8(mnn, ev_idx))),
                                                     _mm256_mullo_epi32(qs1, _mm256_cvtepu8_epi32(_mm_shuffle_epi8(mnn, od_idx))));
                __m256 c = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pos), _mm256_mul_ps(_mm256_set1_ps(h2f(rd16(blk0 + 80))), ad), a0);
                c = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(neg), _mm256_mul_ps(_mm256_set1_ps(h2f(rd16(blk0 + 82))), ad), c);
                a0 = a1; a1 = a2; a2 = a3; a3 = c;
            }
            {
                const __m128i sc16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk1));
                const __m128i scn = _mm_and_si128(sc16, m4_128), mnn = _mm_and_si128(_mm_srli_epi16(sc16, 4), m4_128);
                __m256i s0, s1; merge_split2(h0_b, h1_b, s0, s1);
                const __m256i pos = _mm256_add_epi32(_mm256_mullo_epi32(s0, _mm256_cvtepu8_epi32(_mm_shuffle_epi8(scn, ev_idx))),
                                                     _mm256_mullo_epi32(s1, _mm256_cvtepu8_epi32(_mm_shuffle_epi8(scn, od_idx))));
                const __m256i neg = _mm256_add_epi32(_mm256_mullo_epi32(qs0, _mm256_cvtepu8_epi32(_mm_shuffle_epi8(mnn, ev_idx))),
                                                     _mm256_mullo_epi32(qs1, _mm256_cvtepu8_epi32(_mm_shuffle_epi8(mnn, od_idx))));
                __m256 c = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pos), _mm256_mul_ps(_mm256_set1_ps(h2f(rd16(blk1 + 80))), ad), b0);
                c = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(neg), _mm256_mul_ps(_mm256_set1_ps(h2f(rd16(blk1 + 82))), ad), c);
                b0 = b1; b1 = b2; b2 = b3; b3 = c;
            }
        }
        AVX2_LOOP_STORE(out0, out1, butterfly_x4(a0, a1, a2, a3), butterfly_x4(b0, b1, b2, b3))
}

// 4. Q3_K (type 11, 110 B) — split n128=0 then n128=1 so ZERO dp[8] register spills!
template <bool FusedGU>
FUSED_AVX2_ATTR FUSED_NOINLINE void run_q3_k(const std::uint8_t* w0, std::size_t rb0,
                                             const std::uint8_t* w1, std::size_t rb1,
                                             int nsb, int r0, int r1,
                                             const std::int8_t* aq, const float* ad_buf,
                                             const std::int32_t* qsum0, const std::int32_t* qsum1,
                                             float* out0, float* out1) noexcept {
    const __m128i ev_idx = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i od_idx = _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i m3 = _mm256_set1_epi8(3), m4 = _mm256_set1_epi8(4), c32 = _mm256_set1_epi32(32);
    AVX2_LOOP_BEGIN(w0, rb0, w1, rb1, r0, r1, out0, out1)
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk0 = row0 + static_cast<std::size_t>(sb) * 110;
            const std::uint8_t* blk1 = row1 + static_cast<std::size_t>(sb) * 110;
            pf_t0(blk0 + 512, end0); pf_t0(blk0 + 576, end0);
            pf_t0(blk1 + 512, end1); pf_t0(blk1 + 576, end1);
            const std::int8_t* qsb = aq + 256 * sb;
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * sb);
            const __m256i qs0x4 = _mm256_slli_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(qsum0 + 8 * sb)), 2);
            const __m256i qs1x4 = _mm256_slli_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(qsum1 + 8 * sb)), 2);
            {
                const __m256i hm = load256(blk0);
                const __m256i ql0 = load256(blk0 + 32), ql1 = load256(blk0 + 64);
                const __m256i d0 = dot_u8s8(_mm256_or_si256(_mm256_and_si256(ql0, m3), _mm256_and_si256(_mm256_slli_epi16(hm, 2), m4)),
                                            _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb +   0)));
                const __m256i d1 = dot_u8s8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 2), m3), _mm256_and_si256(_mm256_slli_epi16(hm, 1), m4)),
                                            _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb +  32)));
                const __m256i d2 = dot_u8s8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m3), _mm256_and_si256(hm, m4)),
                                            _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb +  64)));
                const __m256i d3 = dot_u8s8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 6), m3), _mm256_and_si256(_mm256_srli_epi16(hm, 1), m4)),
                                            _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb +  96)));
                const __m256i h0 = sum4x4_256(d0, d1, d2, d3);
                const __m256i d4 = dot_u8s8(_mm256_or_si256(_mm256_and_si256(ql1, m3), _mm256_and_si256(_mm256_srli_epi16(hm, 2), m4)),
                                            _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 128)));
                const __m256i d5 = dot_u8s8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 2), m3), _mm256_and_si256(_mm256_srli_epi16(hm, 3), m4)),
                                            _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 160)));
                const __m256i d6 = dot_u8s8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m3), _mm256_and_si256(_mm256_srli_epi16(hm, 4), m4)),
                                            _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 192)));
                const __m256i d7 = dot_u8s8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 6), m3), _mm256_and_si256(_mm256_srli_epi16(hm, 5), m4)),
                                            _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 224)));
                const __m256i h1 = sum4x4_256(d4, d5, d6, d7);
                const std::uint32_t a_0 = rd32(blk0 + 96), a_1 = rd32(blk0 + 100), tmp = rd32(blk0 + 104);
                const std::uint32_t u0 = (a_0 & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
                const std::uint32_t u1 = (a_1 & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
                const std::uint32_t u2 = ((a_0 >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
                const std::uint32_t u3 = ((a_1 >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
                const __m128i sc16 = _mm_set_epi32(static_cast<int>(u3), static_cast<int>(u2), static_cast<int>(u1), static_cast<int>(u0));
                const __m256i sc0 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_shuffle_epi8(sc16, ev_idx)), c32);
                const __m256i sc1 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_shuffle_epi8(sc16, od_idx)), c32);
                __m256i s0_v, s1_v; merge_split2(h0, h1, s0_v, s1_v);
                const __m256i pos = _mm256_add_epi32(_mm256_mullo_epi32(_mm256_sub_epi32(s0_v, qs0x4), sc0),
                                                     _mm256_mullo_epi32(_mm256_sub_epi32(s1_v, qs1x4), sc1));
                const __m256 c = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pos), _mm256_mul_ps(_mm256_set1_ps(h2f(rd16(blk0 + 108))), ad), a0);
                a0 = a1; a1 = a2; a2 = a3; a3 = c;
            }
            {
                const __m256i hm = load256(blk1);
                const __m256i ql0 = load256(blk1 + 32), ql1 = load256(blk1 + 64);
                const __m256i d0 = dot_u8s8(_mm256_or_si256(_mm256_and_si256(ql0, m3), _mm256_and_si256(_mm256_slli_epi16(hm, 2), m4)),
                                            _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb +   0)));
                const __m256i d1 = dot_u8s8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 2), m3), _mm256_and_si256(_mm256_slli_epi16(hm, 1), m4)),
                                            _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb +  32)));
                const __m256i d2 = dot_u8s8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m3), _mm256_and_si256(hm, m4)),
                                            _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb +  64)));
                const __m256i d3 = dot_u8s8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 6), m3), _mm256_and_si256(_mm256_srli_epi16(hm, 1), m4)),
                                            _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb +  96)));
                const __m256i h0 = sum4x4_256(d0, d1, d2, d3);
                const __m256i d4 = dot_u8s8(_mm256_or_si256(_mm256_and_si256(ql1, m3), _mm256_and_si256(_mm256_srli_epi16(hm, 2), m4)),
                                            _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 128)));
                const __m256i d5 = dot_u8s8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 2), m3), _mm256_and_si256(_mm256_srli_epi16(hm, 3), m4)),
                                            _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 160)));
                const __m256i d6 = dot_u8s8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m3), _mm256_and_si256(_mm256_srli_epi16(hm, 4), m4)),
                                            _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 192)));
                const __m256i d7 = dot_u8s8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 6), m3), _mm256_and_si256(_mm256_srli_epi16(hm, 5), m4)),
                                            _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 224)));
                const __m256i h1 = sum4x4_256(d4, d5, d6, d7);
                const std::uint32_t a_0 = rd32(blk1 + 96), a_1 = rd32(blk1 + 100), tmp = rd32(blk1 + 104);
                const std::uint32_t u0 = (a_0 & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
                const std::uint32_t u1 = (a_1 & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
                const std::uint32_t u2 = ((a_0 >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
                const std::uint32_t u3 = ((a_1 >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
                const __m128i sc16 = _mm_set_epi32(static_cast<int>(u3), static_cast<int>(u2), static_cast<int>(u1), static_cast<int>(u0));
                const __m256i sc0 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_shuffle_epi8(sc16, ev_idx)), c32);
                const __m256i sc1 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_shuffle_epi8(sc16, od_idx)), c32);
                __m256i s0_v, s1_v; merge_split2(h0, h1, s0_v, s1_v);
                const __m256i pos = _mm256_add_epi32(_mm256_mullo_epi32(_mm256_sub_epi32(s0_v, qs0x4), sc0),
                                                     _mm256_mullo_epi32(_mm256_sub_epi32(s1_v, qs1x4), sc1));
                const __m256 c = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pos), _mm256_mul_ps(_mm256_set1_ps(h2f(rd16(blk1 + 108))), ad), b0);
                b0 = b1; b1 = b2; b2 = b3; b3 = c;
            }
        }
        AVX2_LOOP_STORE(out0, out1, butterfly_x4(a0, a1, a2, a3), butterfly_x4(b0, b1, b2, b3))
}

// 5. IQ3_XXS (type 18, 98 B)
template <bool FusedGU>
FUSED_AVX2_ATTR FUSED_NOINLINE void run_iq3_xxs(const std::uint8_t* w0, std::size_t rb0,
                                                const std::uint8_t* w1, std::size_t rb1,
                                                int nsb, int r0, int r1,
                                                const std::int8_t* aq, const float* ad_buf,
                                                float* out0, float* out1) noexcept {
    const std::uint32_t* const grid = rows::tables::iq3xxs_grid();
    const __m256 half = _mm256_set1_ps(0.5f);
    AVX2_LOOP_BEGIN(w0, rb0, w1, rb1, r0, r1, out0, out1)
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk0 = row0 + static_cast<std::size_t>(sb) * 98;
            const std::uint8_t* blk1 = row1 + static_cast<std::size_t>(sb) * 98;
            pf_t0(blk0 + 512, end0); pf_t0(blk1 + 512, end1);
            const std::int8_t* qsb = aq + 256 * sb;
            __m256i h0_a, h1_a, h0_b, h1_b;
            for (int half_i = 0; half_i < 2; ++half_i) {
                __m256i da[4], db[4];
                for (int k = 0; k < 4; ++k) {
                    const int ib = 4 * half_i + k;
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 32 * ib));
                    const std::uint32_t s0 = rd32(blk0 + 66 + 4 * ib);
                    const __m256i n0 = _mm256_set_epi64x(
                        static_cast<long long>(kEvenSignMask.neg64[(s0 >> 21) & 127u]),
                        static_cast<long long>(kEvenSignMask.neg64[(s0 >> 14) & 127u]),
                        static_cast<long long>(kEvenSignMask.neg64[(s0 >>  7) & 127u]),
                        static_cast<long long>(kEvenSignMask.neg64[ s0        & 127u]));
                    da[k] = dot_u8s8(iq3xxs_load_gv(grid, blk0 + 2 + 8 * ib), _mm256_sub_epi8(_mm256_xor_si256(xv, n0), n0));
                    const std::uint32_t s1 = rd32(blk1 + 66 + 4 * ib);
                    const __m256i n1 = _mm256_set_epi64x(
                        static_cast<long long>(kEvenSignMask.neg64[(s1 >> 21) & 127u]),
                        static_cast<long long>(kEvenSignMask.neg64[(s1 >> 14) & 127u]),
                        static_cast<long long>(kEvenSignMask.neg64[(s1 >>  7) & 127u]),
                        static_cast<long long>(kEvenSignMask.neg64[ s1        & 127u]));
                    db[k] = dot_u8s8(iq3xxs_load_gv(grid, blk1 + 2 + 8 * ib), _mm256_sub_epi8(_mm256_xor_si256(xv, n1), n1));
                }
                if (half_i == 0) { h0_a = sum4x4_256(da[0], da[1], da[2], da[3]); h0_b = sum4x4_256(db[0], db[1], db[2], db[3]); }
                else             { h1_a = sum4x4_256(da[0], da[1], da[2], da[3]); h1_b = sum4x4_256(db[0], db[1], db[2], db[3]); }
            }
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * sb);
            const __m256 db0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(h2f(rd16(blk0))), _mm256_add_ps(half, _mm256_cvtepi32_ps(_mm256_srli_epi32(load256(blk0 + 66), 28)))), half);
            const __m256 c0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(merge_sum8(h0_a, h1_a)), _mm256_mul_ps(db0, ad), a0);
            a0 = a1; a1 = a2; a2 = a3; a3 = c0;
            const __m256 db1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(h2f(rd16(blk1))), _mm256_add_ps(half, _mm256_cvtepi32_ps(_mm256_srli_epi32(load256(blk1 + 66), 28)))), half);
            const __m256 c1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(merge_sum8(h0_b, h1_b)), _mm256_mul_ps(db1, ad), b0);
            b0 = b1; b1 = b2; b2 = b3; b3 = c1;
        }
        AVX2_LOOP_STORE(out0, out1, butterfly_x4(a0, a1, a2, a3), butterfly_x4(b0, b1, b2, b3))
}

// 6. IQ3_S (type 21, 110 B)
template <bool FusedGU>
FUSED_AVX2_ATTR FUSED_NOINLINE void run_iq3_s(const std::uint8_t* w0, std::size_t rb0,
                                              const std::uint8_t* w1, std::size_t rb1,
                                              int nsb, int r0, int r1,
                                              const std::int8_t* aq, const float* ad_buf,
                                              float* out0, float* out1) noexcept {
    const std::uint32_t* const grid = rows::tables::iq3s_grid();
    const __m128i m4_128 = _mm_set1_epi8(0x0F);
    const __m256i one32 = _mm256_set1_epi32(1);
    const __m256i shuf = _mm256_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bits = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
    AVX2_LOOP_BEGIN(w0, rb0, w1, rb1, r0, r1, out0, out1)
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk0 = row0 + static_cast<std::size_t>(sb) * 110;
            const std::uint8_t* blk1 = row1 + static_cast<std::size_t>(sb) * 110;
            pf_t0(blk0 + 512, end0); pf_t0(blk1 + 512, end1);
            const std::int8_t* qsb = aq + 256 * sb;
            __m256i h0_a, h1_a, h0_b, h1_b;
            for (int half_i = 0; half_i < 2; ++half_i) {
                __m256i da[4], db[4];
                for (int k = 0; k < 4; ++k) {
                    const int ib = 4 * half_i + k;
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 32 * ib));
                    const __m256i n0 = sign_mask32(rd32(blk0 + 74 + 4 * ib), shuf, bits);
                    da[k] = dot_u8s8(iq3s_load_gv(grid, blk0 + 2 + 8 * ib, blk0[66 + ib]), _mm256_sub_epi8(_mm256_xor_si256(xv, n0), n0));
                    const __m256i n1 = sign_mask32(rd32(blk1 + 74 + 4 * ib), shuf, bits);
                    db[k] = dot_u8s8(iq3s_load_gv(grid, blk1 + 2 + 8 * ib, blk1[66 + ib]), _mm256_sub_epi8(_mm256_xor_si256(xv, n1), n1));
                }
                if (half_i == 0) { h0_a = sum4x4_256(da[0], da[1], da[2], da[3]); h0_b = sum4x4_256(db[0], db[1], db[2], db[3]); }
                else             { h1_a = sum4x4_256(da[0], da[1], da[2], da[3]); h1_b = sum4x4_256(db[0], db[1], db[2], db[3]); }
            }
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * sb);
            const __m128i s4_0 = _mm_cvtsi32_si128(static_cast<int>(rd32(blk0 + 106)));
            const __m128i s8_0 = _mm_and_si128(_mm_unpacklo_epi8(s4_0, _mm_srli_epi16(s4_0, 4)), m4_128);
            const __m256 db0 = _mm256_mul_ps(_mm256_set1_ps(h2f(rd16(blk0))), _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_slli_epi32(_mm256_cvtepu8_epi32(s8_0), 1), one32)));
            const __m256 c0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(merge_sum8(h0_a, h1_a)), _mm256_mul_ps(db0, ad), a0);
            a0 = a1; a1 = a2; a2 = a3; a3 = c0;

            const __m128i s4_1 = _mm_cvtsi32_si128(static_cast<int>(rd32(blk1 + 106)));
            const __m128i s8_1 = _mm_and_si128(_mm_unpacklo_epi8(s4_1, _mm_srli_epi16(s4_1, 4)), m4_128);
            const __m256 db1 = _mm256_mul_ps(_mm256_set1_ps(h2f(rd16(blk1))), _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_slli_epi32(_mm256_cvtepu8_epi32(s8_1), 1), one32)));
            const __m256 c1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(merge_sum8(h0_b, h1_b)), _mm256_mul_ps(db1, ad), b0);
            b0 = b1; b1 = b2; b2 = b3; b3 = c1;
        }
        AVX2_LOOP_STORE(out0, out1, butterfly_x4(a0, a1, a2, a3), butterfly_x4(b0, b1, b2, b3))
}

// 7. Q4_K (type 12, 144 B)
template <bool FusedGU>
FUSED_AVX2_ATTR FUSED_NOINLINE void run_q4_k(const std::uint8_t* w0, std::size_t rb0,
                                             const std::uint8_t* w1, std::size_t rb1,
                                             int nsb, int r0, int r1,
                                             const std::int8_t* aq, const float* ad_buf, const float* as_buf,
                                             float* out0, float* out1) noexcept {
    const __m256i m4 = _mm256_set1_epi8(15);
    AVX2_LOOP_BEGIN(w0, rb0, w1, rb1, r0, r1, out0, out1)
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk0 = row0 + static_cast<std::size_t>(sb) * 144;
            const std::uint8_t* blk1 = row1 + static_cast<std::size_t>(sb) * 144;
            pf_t0(blk0 + 512, end0); pf_t0(blk0 + 576, end0);
            pf_t0(blk1 + 512, end1); pf_t0(blk1 + 576, end1);
            const std::int8_t* qsb = aq + 256 * sb;
            __m256i va_e[4], va_o[4], vb_e[4], vb_o[4];
            for (int g = 0; g < 4; ++g) {
                const __m256i xe = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 64 * g));
                const __m256i xo = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 64 * g + 32));
                const __m256i q0 = load256(blk0 + 16 + 32 * g), q1 = load256(blk1 + 16 + 32 * g);
                va_e[g] = dot_u8s8(_mm256_and_si256(q0, m4), xe);
                va_o[g] = dot_u8s8(_mm256_and_si256(_mm256_srli_epi16(q0, 4), m4), xo);
                vb_e[g] = dot_u8s8(_mm256_and_si256(q1, m4), xe);
                vb_o[g] = dot_u8s8(_mm256_and_si256(_mm256_srli_epi16(q1, 4), m4), xo);
            }
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * sb), as = _mm256_load_ps(as_buf + 8 * sb);
            const __m256 dax = dup_even4(ad), day = dup_odd4(ad), say0 = dup_even4(as), say1 = dup_odd4(as);
            {
                __m256 dsc, mm; unpack_kscales(blk0, dsc, mm);
                __m256 c = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum4x4_256(va_e[0], va_e[1], va_e[2], va_e[3])), _mm256_mul_ps(dup_even4(dsc), dax), a0);
                c = _mm256_fnmadd_ps(lo_even4_z(mm), say0, c);
                c = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum4x4_256(va_o[0], va_o[1], va_o[2], va_o[3])), _mm256_mul_ps(dup_odd4(dsc), day), c);
                c = _mm256_fnmadd_ps(lo_odd4_z(mm), say1, c);
                a0 = a1; a1 = a2; a2 = a3; a3 = c;
            }
            {
                __m256 dsc, mm; unpack_kscales(blk1, dsc, mm);
                __m256 c = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum4x4_256(vb_e[0], vb_e[1], vb_e[2], vb_e[3])), _mm256_mul_ps(dup_even4(dsc), dax), b0);
                c = _mm256_fnmadd_ps(lo_even4_z(mm), say0, c);
                c = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum4x4_256(vb_o[0], vb_o[1], vb_o[2], vb_o[3])), _mm256_mul_ps(dup_odd4(dsc), day), c);
                c = _mm256_fnmadd_ps(lo_odd4_z(mm), say1, c);
                b0 = b1; b1 = b2; b2 = b3; b3 = c;
            }
        }
        AVX2_LOOP_STORE(out0, out1, butterfly_x4(a0, a1, a2, a3), butterfly_x4(b0, b1, b2, b3))
}

// 8. Q5_K (type 13, 176 B)
template <bool FusedGU>
FUSED_AVX2_ATTR FUSED_NOINLINE void run_q5_k(const std::uint8_t* w0, std::size_t rb0,
                                             const std::uint8_t* w1, std::size_t rb1,
                                             int nsb, int r0, int r1,
                                             const std::int8_t* aq, const float* ad_buf, const float* as_buf,
                                             float* out0, float* out1) noexcept {
    const __m256i m4 = _mm256_set1_epi8(15), m16 = _mm256_set1_epi8(16);
    AVX2_LOOP_BEGIN(w0, rb0, w1, rb1, r0, r1, out0, out1)
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk0 = row0 + static_cast<std::size_t>(sb) * 176;
            const std::uint8_t* blk1 = row1 + static_cast<std::size_t>(sb) * 176;
            pf_t0(blk0 + 512, end0); pf_t0(blk0 + 576, end0);
            pf_t0(blk1 + 512, end1); pf_t0(blk1 + 576, end1);
            const std::int8_t* qsb = aq + 256 * sb;
            const __m256i qh0 = load256(blk0 + 16), qh1 = load256(blk1 + 16);
            __m256i h0_a, h1_a, h0_b, h1_b;
            for (int half_i = 0; half_i < 2; ++half_i) {
                __m256i da[4], db[4];
                for (int k = 0; k < 2; ++k) {
                    const int g = 2 * half_i + k;
                    const __m256i xe = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 64 * g));
                    const __m256i xo = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 64 * g + 32));
                    const __m256i mv0 = _mm256_set1_epi8(static_cast<char>(1u << (2 * g)));
                    const __m256i mv1 = _mm256_set1_epi8(static_cast<char>(1u << (2 * g + 1)));
                    const __m256i q0 = load256(blk0 + 48 + 32 * g), q1 = load256(blk1 + 48 + 32 * g);
                    da[2 * k]     = dot_u8s8(_mm256_or_si256(_mm256_and_si256(q0, m4), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh0, mv0), mv0), m16)), xe);
                    da[2 * k + 1] = dot_u8s8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q0, 4), m4), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh0, mv1), mv1), m16)), xo);
                    db[2 * k]     = dot_u8s8(_mm256_or_si256(_mm256_and_si256(q1, m4), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh1, mv0), mv0), m16)), xe);
                    db[2 * k + 1] = dot_u8s8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q1, 4), m4), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh1, mv1), mv1), m16)), xo);
                }
                if (half_i == 0) { h0_a = sum4x4_256(da[0], da[1], da[2], da[3]); h0_b = sum4x4_256(db[0], db[1], db[2], db[3]); }
                else             { h1_a = sum4x4_256(da[0], da[1], da[2], da[3]); h1_b = sum4x4_256(db[0], db[1], db[2], db[3]); }
            }
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * sb), as = _mm256_load_ps(as_buf + 8 * sb);
            {
                __m256 dsc, mm; unpack_kscales(blk0, dsc, mm);
                __m256 c = _mm256_fmadd_ps(_mm256_cvtepi32_ps(merge_sum8(h0_a, h1_a)), _mm256_mul_ps(dsc, ad), a0);
                c = _mm256_fnmadd_ps(mm, as, c);
                a0 = a1; a1 = a2; a2 = a3; a3 = c;
            }
            {
                __m256 dsc, mm; unpack_kscales(blk1, dsc, mm);
                __m256 c = _mm256_fmadd_ps(_mm256_cvtepi32_ps(merge_sum8(h0_b, h1_b)), _mm256_mul_ps(dsc, ad), b0);
                c = _mm256_fnmadd_ps(mm, as, c);
                b0 = b1; b1 = b2; b2 = b3; b3 = c;
            }
        }
        AVX2_LOOP_STORE(out0, out1, butterfly_x4(a0, a1, a2, a3), butterfly_x4(b0, b1, b2, b3))
}

// 9. Q6_K (type 14, 210 B)
FUSED_AVX2_ATTR FUSED_INLINE void q6k_sb_half(const std::uint8_t* blk, int n,
                                              const __m256i xv[4], const __m256i s4x32[4],
                                              const float* ad, float d, __m256& acc,
                                              __m256i m4, __m256i m3) noexcept {
    const __m256i ql0 = load256(blk + 64 * n), ql1 = load256(blk + 64 * n + 32), qh = load256(blk + 128 + 32 * n);
    const __m256i w[4] = {
        _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4)),
        _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m3), 4)),
        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m3), 4)),
        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m3), 4)),
    };
    __m256 v = acc;
    for (int p = 0; p < 4; ++p) {
        const int b = 4 * n + p;
        const __m256i is4 = _mm256_sub_epi32(dot_u8s8(w[p], xv[p]), s4x32[p]);
        const int slo = static_cast<std::int8_t>(blk[192 + 2 * b]);
        const int shi = static_cast<std::int8_t>(blk[192 + 2 * b + 1]);
        const __m256i scv = _mm256_setr_epi32(slo, slo, slo, slo, shi, shi, shi, shi);
        v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(is4, scv)), _mm256_set1_ps(d * ad[p]), v);
    }
    acc = v;
}

template <bool FusedGU>
FUSED_AVX2_ATTR FUSED_NOINLINE void run_q6_k(const std::uint8_t* w0, std::size_t rb0,
                                             const std::uint8_t* w1, std::size_t rb1,
                                             int nsb, int r0, int r1,
                                             const std::int8_t* aq, const float* ad_buf,
                                             float* out0, float* out1) noexcept {
    const __m256i m4 = _mm256_set1_epi8(15), m3 = _mm256_set1_epi8(3), ones = _mm256_set1_epi8(1);
    AVX2_LOOP_BEGIN(w0, rb0, w1, rb1, r0, r1, out0, out1)
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk0 = row0 + static_cast<std::size_t>(sb) * 210;
            const std::uint8_t* blk1 = row1 + static_cast<std::size_t>(sb) * 210;
            pf_t0(blk0 + 512, end0); pf_t0(blk0 + 576, end0);
            pf_t0(blk1 + 512, end1); pf_t0(blk1 + 576, end1);
            const float d0 = h2f(rd16(blk0 + 208)), d1 = h2f(rd16(blk1 + 208));
            const std::int8_t* qsb = aq + 256 * sb;
            const float* ad = ad_buf + 8 * sb;
            for (int n = 0; n < 2; ++n) {
                __m256i xv[4], s4[4];
                for (int p = 0; p < 4; ++p) {
                    xv[p] = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 128 * n + 32 * p));
                    s4[p] = _mm256_slli_epi32(dot_u8s8(ones, xv[p]), 5);
                }
                q6k_sb_half(blk0, n, xv, s4, ad + 4 * n, d0, n == 0 ? a0 : a1, m4, m3);
                q6k_sb_half(blk1, n, xv, s4, ad + 4 * n, d1, n == 0 ? b0 : b1, m4, m3);
            }
            const __m256 ta0 = a0, ta1 = a1; a0 = a2; a1 = a3; a2 = ta0; a3 = ta1;
            const __m256 tb0 = b0, tb1 = b1; b0 = b2; b1 = b3; b2 = tb0; b3 = tb1;
        }
        AVX2_LOOP_STORE(out0, out1, butterfly_x4(a0, a1, a2, a3), butterfly_x4(b0, b1, b2, b3))
}

// 10. IQ4_XS (type 23, 136 B)
template <bool FusedGU>
FUSED_AVX2_ATTR FUSED_NOINLINE void run_iq4_xs(const std::uint8_t* w0, std::size_t rb0,
                                               const std::uint8_t* w1, std::size_t rb1,
                                               int nsb, int r0, int r1,
                                               const std::int8_t* aq, const float* ad_buf,
                                               float* out0, float* out1) noexcept {
    const __m256i sh_l = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i sh_h = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i m15_32 = _mm256_set1_epi32(15), m3_32 = _mm256_set1_epi32(3), c32_32 = _mm256_set1_epi32(32);
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kSignedIq4nl16)));
    AVX2_LOOP_BEGIN(w0, rb0, w1, rb1, r0, r1, out0, out1)
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk0 = row0 + static_cast<std::size_t>(sb) * 136;
            const std::uint8_t* blk1 = row1 + static_cast<std::size_t>(sb) * 136;
            pf_t0(blk0 + 512, end0); pf_t0(blk0 + 576, end0);
            pf_t0(blk1 + 512, end1); pf_t0(blk1 + 576, end1);
            const std::int8_t* qsb = aq + 256 * sb;
            __m256i h0_a, h1_a, h0_b, h1_b;
            for (int half_i = 0; half_i < 2; ++half_i) {
                __m256i da[4], db[4];
                for (int k = 0; k < 2; ++k) {
                    const int p = 2 * half_i + k;
                    const __m256i xe = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 64 * p));
                    const __m256i xo = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 64 * p + 32));
                    {
                        const __m256i raw = load256(blk0 + 8 + 32 * p);
                        const __m256i lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(raw, m4));
                        const __m256i hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4));
                        const __m256i k0 = _mm256_permute2x128_si256(lo, hi, 0x20), k1 = _mm256_permute2x128_si256(lo, hi, 0x31);
                        da[2 * k]     = dot_u8s8(_mm256_abs_epi8(k0), _mm256_sign_epi8(xe, k0));
                        da[2 * k + 1] = dot_u8s8(_mm256_abs_epi8(k1), _mm256_sign_epi8(xo, k1));
                    }
                    {
                        const __m256i raw = load256(blk1 + 8 + 32 * p);
                        const __m256i lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(raw, m4));
                        const __m256i hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4));
                        const __m256i k0 = _mm256_permute2x128_si256(lo, hi, 0x20), k1 = _mm256_permute2x128_si256(lo, hi, 0x31);
                        db[2 * k]     = dot_u8s8(_mm256_abs_epi8(k0), _mm256_sign_epi8(xe, k0));
                        db[2 * k + 1] = dot_u8s8(_mm256_abs_epi8(k1), _mm256_sign_epi8(xo, k1));
                    }
                }
                if (half_i == 0) { h0_a = sum4x4_256(da[0], da[1], da[2], da[3]); h0_b = sum4x4_256(db[0], db[1], db[2], db[3]); }
                else             { h1_a = sum4x4_256(da[0], da[1], da[2], da[3]); h1_b = sum4x4_256(db[0], db[1], db[2], db[3]); }
            }
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * sb);
            const __m256 c0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(merge_sum8(h0_a, h1_a)), _mm256_mul_ps(iq4xs_scales(blk0, sh_l, sh_h, m15_32, m3_32, c32_32), ad), a0);
            a0 = a1; a1 = a2; a2 = a3; a3 = c0;
            const __m256 c1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(merge_sum8(h0_b, h1_b)), _mm256_mul_ps(iq4xs_scales(blk1, sh_l, sh_h, m15_32, m3_32, c32_32), ad), b0);
            b0 = b1; b1 = b2; b2 = b3; b3 = c1;
        }
        AVX2_LOOP_STORE(out0, out1, butterfly_x4(a0, a1, a2, a3), butterfly_x4(b0, b1, b2, b3))
}

// 11. IQ4_NL (type 20, 18 B, 32 vals): BRAND-NEW x86 AVX2 2-row SIMD!
FUSED_AVX2_ATTR FUSED_INLINE int iq4_nl_tail_dot(const std::uint8_t* blk, const std::int8_t* aq,
                                                 __m256i m4, __m256i lut) noexcept {
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
    const __m256i nib = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(b), _mm_srli_epi16(b, 4), 1), m4);
    const __m256i kw = _mm256_shuffle_epi8(lut, nib);
    return hsum_epi32(dot_u8s8(_mm256_abs_epi8(kw), _mm256_sign_epi8(load256(aq), kw)));
}

template <bool FusedGU>
FUSED_AVX2_ATTR FUSED_NOINLINE void run_iq4_nl(const std::uint8_t* w0, std::size_t rb0,
                                               const std::uint8_t* w1, std::size_t rb1,
                                               int nb, int r0, int r1,
                                               const std::int8_t* aq, const float* ad_buf,
                                               float* out0, float* out1) noexcept {
    const int ngrp = nb / 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kSignedIq4nl16)));
    AVX2_LOOP_BEGIN(w0, rb0, w1, rb1, r0, r1, out0, out1)
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        for (int g = 0; g < ngrp; ++g) {
            const std::uint8_t* blk0 = row0 + static_cast<std::size_t>(g) * 144;
            const std::uint8_t* blk1 = row1 + static_cast<std::size_t>(g) * 144;
            pf_t0(blk0 + 512, end0); pf_t0(blk1 + 512, end1);
            const std::int8_t* qsb = aq + 256 * g;
            __m256i h0_a, h1_a, h0_b, h1_b;
            for (int half_i = 0; half_i < 2; ++half_i) {
                __m256i da[4], db[4];
                for (int k = 0; k < 4; ++k) {
                    const int j = 4 * half_i + k;
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 32 * j));
                    const __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + 18 * j + 2));
                    const __m256i kw0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(s0), _mm_srli_epi16(s0, 4), 1), m4));
                    da[k] = dot_u8s8(_mm256_abs_epi8(kw0), _mm256_sign_epi8(xv, kw0));
                    const __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk1 + 18 * j + 2));
                    const __m256i kw1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(s1), _mm_srli_epi16(s1, 4), 1), m4));
                    db[k] = dot_u8s8(_mm256_abs_epi8(kw1), _mm256_sign_epi8(xv, kw1));
                }
                if (half_i == 0) { h0_a = sum4x4_256(da[0], da[1], da[2], da[3]); h0_b = sum4x4_256(db[0], db[1], db[2], db[3]); }
                else             { h1_a = sum4x4_256(da[0], da[1], da[2], da[3]); h1_b = sum4x4_256(db[0], db[1], db[2], db[3]); }
            }
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * g);
            const __m256 c0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(merge_sum8(h0_a, h1_a)), _mm256_mul_ps(load_d8_stride18(blk0), ad), a0);
            a0 = a1; a1 = a2; a2 = a3; a3 = c0;
            const __m256 c1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(merge_sum8(h0_b, h1_b)), _mm256_mul_ps(load_d8_stride18(blk1), ad), b0);
            b0 = b1; b1 = b2; b2 = b3; b3 = c1;
        }
        float y0, y1;
        if (ngrp * 8 == nb) {
            y0 = butterfly_x4(a0, a1, a2, a3);
            y1 = butterfly_x4(b0, b1, b2, b3);
        } else {
            for (int rot = ngrp & 3; rot < 4 && rot > 0; ++rot) {
                const __m256 ta = a0; a0 = a1; a1 = a2; a2 = a3; a3 = ta;
                const __m256 tb = b0; b0 = b1; b1 = b2; b2 = b3; b3 = tb;
            }
            alignas(32) float l0[32], l1[32];
            _mm256_store_ps(l0 + 0, a0); _mm256_store_ps(l0 + 8, a1); _mm256_store_ps(l0 + 16, a2); _mm256_store_ps(l0 + 24, a3);
            _mm256_store_ps(l1 + 0, b0); _mm256_store_ps(l1 + 8, b1); _mm256_store_ps(l1 + 16, b2); _mm256_store_ps(l1 + 24, b3);
            for (int b = ngrp * 8; b < nb; ++b) {
                const std::uint8_t* p0 = row0 + static_cast<std::size_t>(b) * 18;
                const std::uint8_t* p1 = row1 + static_cast<std::size_t>(b) * 18;
                const int s0 = iq4_nl_tail_dot(p0, aq + 32 * b, m4, lut);
                const int s1 = iq4_nl_tail_dot(p1, aq + 32 * b, m4, lut);
                l0[b & 31] = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(static_cast<float>(s0)), _mm_set_ss(h2f(rd16(p0)) * ad_buf[b]), _mm_set_ss(l0[b & 31])));
                l1[b & 31] = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(static_cast<float>(s1)), _mm_set_ss(h2f(rd16(p1)) * ad_buf[b]), _mm_set_ss(l1[b & 31])));
            }
            y0 = butterfly_x4(_mm256_load_ps(l0), _mm256_load_ps(l0 + 8), _mm256_load_ps(l0 + 16), _mm256_load_ps(l0 + 24));
            y1 = butterfly_x4(_mm256_load_ps(l1), _mm256_load_ps(l1 + 8), _mm256_load_ps(l1 + 16), _mm256_load_ps(l1 + 24));
        }
        AVX2_LOOP_STORE(out0, out1, y0, y1)
}

// 12. Q8_0 (type 8, 34 B, 32 vals)
template <bool FusedGU>
FUSED_AVX2_ATTR FUSED_NOINLINE void run_q8_0(const std::uint8_t* w0, std::size_t rb0,
                                             const std::uint8_t* w1, std::size_t rb1,
                                             int nb, int r0, int r1,
                                             const std::int8_t* aq, const float* ad_buf,
                                             float* out0, float* out1) noexcept {
    const int ngrp = nb / 8;
    AVX2_LOOP_BEGIN(w0, rb0, w1, rb1, r0, r1, out0, out1)
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        for (int g = 0; g < ngrp; ++g) {
            const std::uint8_t* blk0 = row0 + static_cast<std::size_t>(g) * 272;
            const std::uint8_t* blk1 = row1 + static_cast<std::size_t>(g) * 272;
            pf_t0(blk0 + 512, end0); pf_t0(blk1 + 512, end1);
            const std::int8_t* qsb = aq + 256 * g;
            __m256i h0_a, h1_a, h0_b, h1_b;
            for (int half_i = 0; half_i < 2; ++half_i) {
                __m256i da[4], db[4];
                for (int k = 0; k < 4; ++k) {
                    const int j = 4 * half_i + k;
                    const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 32 * j));
                    const __m256i u0 = load256(blk0 + 34 * j + 2), u1 = load256(blk1 + 34 * j + 2);
                    da[k] = dot_u8s8(_mm256_abs_epi8(u0), _mm256_sign_epi8(xv, u0));
                    db[k] = dot_u8s8(_mm256_abs_epi8(u1), _mm256_sign_epi8(xv, u1));
                }
                if (half_i == 0) { h0_a = sum4x4_256(da[0], da[1], da[2], da[3]); h0_b = sum4x4_256(db[0], db[1], db[2], db[3]); }
                else             { h1_a = sum4x4_256(da[0], da[1], da[2], da[3]); h1_b = sum4x4_256(db[0], db[1], db[2], db[3]); }
            }
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * g);
            {
                __m256i p0, p1; merge_split2(h0_a, h1_a, p0, p1);
                const __m256i lo = _mm256_unpacklo_epi32(p0, p1), hi = _mm256_unpackhi_epi32(p0, p1);
                const __m256 prod = _mm256_mul_ps(load_d8_stride34(blk0), ad);
                const __m256 plo = _mm256_unpacklo_ps(prod, prod), phi = _mm256_unpackhi_ps(prod, prod);
                const __m256 na0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_permute2x128_si256(lo, hi, 0x20)), _mm256_permute2f128_ps(plo, phi, 0x20), a0);
                const __m256 na1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_permute2x128_si256(lo, hi, 0x31)), _mm256_permute2f128_ps(plo, phi, 0x31), a1);
                a0 = a2; a1 = a3; a2 = na0; a3 = na1;
            }
            {
                __m256i p0, p1; merge_split2(h0_b, h1_b, p0, p1);
                const __m256i lo = _mm256_unpacklo_epi32(p0, p1), hi = _mm256_unpackhi_epi32(p0, p1);
                const __m256 prod = _mm256_mul_ps(load_d8_stride34(blk1), ad);
                const __m256 plo = _mm256_unpacklo_ps(prod, prod), phi = _mm256_unpackhi_ps(prod, prod);
                const __m256 nb0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_permute2x128_si256(lo, hi, 0x20)), _mm256_permute2f128_ps(plo, phi, 0x20), b0);
                const __m256 nb1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_permute2x128_si256(lo, hi, 0x31)), _mm256_permute2f128_ps(plo, phi, 0x31), b1);
                b0 = b2; b1 = b3; b2 = nb0; b3 = nb1;
            }
        }
        float y0, y1;
        if (ngrp * 8 == nb) {
            y0 = butterfly_x4(a0, a1, a2, a3);
            y1 = butterfly_x4(b0, b1, b2, b3);
        } else {
            if (ngrp & 1) {
                const __m256 ta0 = a0, ta1 = a1; a0 = a2; a1 = a3; a2 = ta0; a3 = ta1;
                const __m256 tb0 = b0, tb1 = b1; b0 = b2; b1 = b3; b2 = tb0; b3 = tb1;
            }
            alignas(32) float l0[32], l1[32];
            _mm256_store_ps(l0 + 0, a0); _mm256_store_ps(l0 + 8, a1); _mm256_store_ps(l0 + 16, a2); _mm256_store_ps(l0 + 24, a3);
            _mm256_store_ps(l1 + 0, b0); _mm256_store_ps(l1 + 8, b1); _mm256_store_ps(l1 + 16, b2); _mm256_store_ps(l1 + 24, b3);
            for (int b = ngrp * 8; b < nb; ++b) {
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(aq + 32 * b));
                const std::uint8_t* p0 = row0 + static_cast<std::size_t>(b) * 34;
                const std::uint8_t* p1 = row1 + static_cast<std::size_t>(b) * 34;
                const __m256i u0 = load256(p0 + 2), u1 = load256(p1 + 2);
                const __m256i d0 = dot_u8s8(_mm256_abs_epi8(u0), _mm256_sign_epi8(xv, u0));
                const __m256i d1 = dot_u8s8(_mm256_abs_epi8(u1), _mm256_sign_epi8(xv, u1));
                const float dd0 = h2f(rd16(p0)) * ad_buf[b], dd1 = h2f(rd16(p1)) * ad_buf[b];
                const int s0[2] = {hsum4_128(_mm256_castsi256_si128(d0)), hsum4_128(_mm256_extracti128_si256(d0, 1))};
                const int s1[2] = {hsum4_128(_mm256_castsi256_si128(d1)), hsum4_128(_mm256_extracti128_si256(d1, 1))};
                for (int part = 0; part < 2; ++part) {
                    const int idx = 2 * (b & 15) + part;
                    l0[idx] = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(static_cast<float>(s0[part])), _mm_set_ss(dd0), _mm_set_ss(l0[idx])));
                    l1[idx] = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(static_cast<float>(s1[part])), _mm_set_ss(dd1), _mm_set_ss(l1[idx])));
                }
            }
            y0 = butterfly_x4(_mm256_load_ps(l0), _mm256_load_ps(l0 + 8), _mm256_load_ps(l0 + 16), _mm256_load_ps(l0 + 24));
            y1 = butterfly_x4(_mm256_load_ps(l1), _mm256_load_ps(l1 + 8), _mm256_load_ps(l1 + 16), _mm256_load_ps(l1 + 24));
        }
        AVX2_LOOP_STORE(out0, out1, y0, y1)
}

#undef AVX2_LOOP_BEGIN
#undef AVX2_LOOP_STORE

template <bool FusedGU>
FUSED_AVX2_ATTR FUSED_INLINE void dispatch_run_avx2(int type, const std::uint8_t* w0, std::size_t rb0,
                                                    const std::uint8_t* w1, std::size_t rb1,
                                                    std::int64_t k, int r0, int r1,
                                                    const SharedActPack& ap, float* out0, float* out1) noexcept {
    const int nsb = static_cast<int>(k / 256), nb32 = static_cast<int>(k / 32);
    switch (type) {
        case rows::kTypeIQ2_XXS: run_iq2_xxs<FusedGU>(w0, rb0, w1, rb1, nsb, r0, r1, ap.q[0], ap.d[0], out0, out1); return;
        case rows::kTypeIQ2_S:   run_iq2_s<FusedGU>(w0, rb0, w1, rb1, nsb, r0, r1, ap.q[0], ap.d[0], out0, out1); return;
        case rows::kTypeQ2_K:    run_q2_k<FusedGU>(w0, rb0, w1, rb1, nsb, r0, r1, ap.q[0], ap.d[0], ap.qsum0[0], ap.qsum1[0], out0, out1); return;
        case rows::kTypeQ3_K:    run_q3_k<FusedGU>(w0, rb0, w1, rb1, nsb, r0, r1, ap.q[0], ap.d[0], ap.qsum0[0], ap.qsum1[0], out0, out1); return;
        case rows::kTypeIQ3_XXS: run_iq3_xxs<FusedGU>(w0, rb0, w1, rb1, nsb, r0, r1, ap.q[0], ap.d[0], out0, out1); return;
        case rows::kTypeIQ3_S:   run_iq3_s<FusedGU>(w0, rb0, w1, rb1, nsb, r0, r1, ap.q[0], ap.d[0], out0, out1); return;
        case rows::kTypeQ4_K:    run_q4_k<FusedGU>(w0, rb0, w1, rb1, nsb, r0, r1, ap.q[0], ap.d[0], ap.s[0], out0, out1); return;
        case rows::kTypeQ5_K:    run_q5_k<FusedGU>(w0, rb0, w1, rb1, nsb, r0, r1, ap.q[0], ap.d[0], ap.s[0], out0, out1); return;
        case rows::kTypeQ6_K:    run_q6_k<FusedGU>(w0, rb0, w1, rb1, nsb, r0, r1, ap.q[0], ap.d[0], out0, out1); return;
        case rows::kTypeIQ4_XS:  run_iq4_xs<FusedGU>(w0, rb0, w1, rb1, nsb, r0, r1, ap.q[0], ap.d[0], out0, out1); return;
        case rows::kTypeIQ4_NL:  run_iq4_nl<FusedGU>(w0, rb0, w1, rb1, nb32, r0, r1, ap.q[0], ap.d[0], out0, out1); return;
        case rows::kTypeQ8_0:    run_q8_0<FusedGU>(w0, rb0, w1, rb1, nb32, r0, r1, ap.q[0], ap.d[0], out0, out1); return;
        default: return;
    }
}

FUSED_AVX2_ATTR FUSED_NOINLINE void iq4_nl_rows_gen_avx2(const std::uint8_t* w, std::size_t rb, std::int64_t k,
                                                         const void* const* act, int t0, int nn, int r0, int r1,
                                                         float* const* out, const SharedActPack& ap) noexcept {
    const int nb = static_cast<int>(k / 32), ngrp = nb / 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kSignedIq4nl16)));
    for (int r = r0; r < r1; ++r) {
        __m256 acc[rows::kMaxTokens][4];
        for (int t = 0; t < nn; ++t)
            for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
        const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
        for (int g = 0; g < ngrp; ++g) {
            const std::uint8_t* blk0 = row + static_cast<std::size_t>(g) * 144;
            const __m256 dv = load_d8_stride18(blk0);
            __m256i kv[8], av[8];
            for (int j = 0; j < 8; ++j) {
                const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + 18 * j + 2));
                const __m256i nib = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(b), _mm_srli_epi16(b, 4), 1), m4);
                kv[j] = _mm256_shuffle_epi8(lut, nib);
                av[j] = _mm256_abs_epi8(kv[j]);
            }
            const int sbl = g & 3;
            for (int t = 0; t < nn; ++t) {
                __m256i dp[8];
                __m256 ad;
                if (ap.cached) {
                    const std::int8_t* qsb = ap.q[t] + 256 * g;
                    for (int j = 0; j < 8; ++j)
                        dp[j] = dot_u8s8(av[j], _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 32 * j)), kv[j]));
                    ad = _mm256_load_ps(ap.d[t] + 8 * g);
                } else {
                    const ActBlock* a = ab(act[t0 + t]) + 8 * g;
                    for (int j = 0; j < 8; ++j) dp[j] = dot_u8s8(av[j], _mm256_sign_epi8(load256(a[j].q), kv[j]));
                    ad = _mm256_setr_ps(a[0].d, a[1].d, a[2].d, a[3].d, a[4].d, a[5].d, a[6].d, a[7].d);
                }
                const __m256i h0 = sum4x4_256(dp[0], dp[1], dp[2], dp[3]);
                const __m256i h1 = sum4x4_256(dp[4], dp[5], dp[6], dp[7]);
                acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(merge_sum8(h0, h1)), _mm256_mul_ps(dv, ad), acc[t][sbl]);
            }
        }
        if (ngrp * 8 == nb) {
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        } else {
            for (int t = 0; t < nn; ++t) {
                alignas(32) float lane[32];
                for (int i = 0; i < 4; ++i) _mm256_store_ps(lane + 8 * i, acc[t][i]);
                for (int b = ngrp * 8; b < nb; ++b) {
                    const std::uint8_t* blk = row + static_cast<std::size_t>(b) * 18;
                    const ActBlock& a = ab(act[t0 + t])[b];
                    const int s = iq4_nl_tail_dot(blk, a.q, m4, lut);
                    lane[b & 31] = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(static_cast<float>(s)), _mm_set_ss(h2f(rd16(blk)) * a.d), _mm_set_ss(lane[b & 31])));
                }
                out[t0 + t][r] = butterfly_x4(_mm256_load_ps(lane), _mm256_load_ps(lane + 8), _mm256_load_ps(lane + 16), _mm256_load_ps(lane + 24));
            }
        }
    }
}

FUSED_AVX2_ATTR void dot_rows_avx2_dispatch(int type, const std::uint8_t* w, std::size_t rb, std::int64_t k,
                                            const void* const* act, int nt, int r0, int r1, float* const* out) noexcept {
    if (r1 <= r0 || nt <= 0) return;
    const int n32 = static_cast<int>(k / 32);
    if (type == rows::kTypeIQ4_NL) dispatch_stats().iq4_nl_simd_hits.fetch_add(1, std::memory_order_relaxed);
    if (nt == 1 && n32 <= kActCacheBlocks && has_fused_simd(type)) {
        SharedActPack ap;
        fill_act_pack(ap, act, 0, 1, n32, type_needs_act_s(type), type_needs_qsum(type));
        dispatch_run_avx2<false>(type, w, rb, nullptr, 0, k, r0, r1, ap, out[0], nullptr);
        return;
    }
    if (type == rows::kTypeIQ4_NL) {
        SharedActPack ap;
        for (int t0 = 0; t0 < nt; t0 += rows::kMaxTokens) {
            const int nn = imin(rows::kMaxTokens, nt - t0);
            fill_act_pack(ap, act, t0, nn, n32, false, false);
            if (nn == 1 && ap.cached) dispatch_run_avx2<false>(type, w, rb, nullptr, 0, k, r0, r1, ap, out[t0], nullptr);
            else iq4_nl_rows_gen_avx2(w, rb, k, act, t0, nn, r0, r1, out, ap);
        }
        return;
    }
#if defined(STRATA_FUSED_AVXVNNI_TU)
    const rows::DotRowsFn fn = rows::avxvnni_kernels().for_type(type);
#else
    const rows::DotRowsFn fn = rows::avx2_kernels().for_type(type);
#endif
    if (fn) fn(w, rb, k, act, nt, r0, r1, out);
}

FUSED_AVX2_ATTR void fused_gu_avx2_dispatch(int gate_type, const std::uint8_t* gate_w, std::size_t gate_rb,
                                            int up_type, const std::uint8_t* up_w, std::size_t up_rb,
                                            std::int64_t k, float swiglu_clamp,
                                            const void* const* act, int nt, int r0, int r1,
                                            void* const* hq_out, float* const* ff_out) noexcept {
    const int n32 = static_cast<int>(k / 32);
    const bool same_fused = (gate_type == up_type) && has_fused_simd(gate_type);
    const bool need_s = type_needs_act_s(gate_type) || type_needs_act_s(up_type);
    const bool need_qsum = type_needs_qsum(gate_type) || type_needs_qsum(up_type);
    if (gate_type == rows::kTypeIQ4_NL || up_type == rows::kTypeIQ4_NL) {
        dispatch_stats().iq4_nl_simd_hits.fetch_add(1, std::memory_order_relaxed);
    }
    SharedActPack ap;
    alignas(32) float g_tile[rows::kMaxTokens][kTileRows];
    alignas(32) float u_tile[rows::kMaxTokens][kTileRows];
    std::uint64_t swiglu_blocks = 0;

    for (int t0 = 0; t0 < nt; t0 += rows::kMaxTokens) {
        const int nn = imin(rows::kMaxTokens, nt - t0);
        // D8: Route multi-token (shared draft-row) CPU experts through the fast 1-token tile-hoisted
        // fused SIMD kernel (looping per token) instead of falling back to slow scalar-table dispatch!
        if (n32 <= kActCacheBlocks && has_fused_simd(gate_type) && has_fused_simd(up_type)) {
            for (int t = 0; t < nn; ++t) {
                fill_act_pack(ap, act, t0 + t, 1, n32, need_s, need_qsum);
                for (int rb0 = r0; rb0 < r1; rb0 += kTileRows) {
                    const int rb1 = imin(rb0 + kTileRows, r1);
                    const int cnt = rb1 - rb0;
                    const std::uint8_t* gw = gate_w + static_cast<std::size_t>(rb0) * gate_rb;
                    const std::uint8_t* uw = up_w   + static_cast<std::size_t>(rb0) * up_rb;
                    if (same_fused) {
                        dispatch_run_avx2<true>(gate_type, gw, gate_rb, uw, up_rb, k, 0, cnt, ap, g_tile[0], u_tile[0]);
                    } else {
                        dispatch_run_avx2<false>(gate_type, gw, gate_rb, nullptr, 0, k, 0, cnt, ap, g_tile[0], nullptr);
                        dispatch_run_avx2<false>(up_type,   uw, up_rb,   nullptr, 0, k, 0, cnt, ap, u_tile[0], nullptr);
                    }
                    float* fdst = (ff_out && ff_out[t0 + t]) ? (ff_out[t0 + t] + rb0) : nullptr;
                    if (cnt == kTileRows) {
                        ActBlock* hdst = (hq_out && hq_out[t0 + t] && (rb0 & 31) == 0)
                                             ? (static_cast<ActBlock*>(hq_out[t0 + t]) + (rb0 / 32)) : nullptr;
                        swiglu_quant_tile32_avx2(g_tile[0], u_tile[0], swiglu_clamp, hdst, fdst);
                        ++swiglu_blocks;
                    } else if (fdst) {
                        swiglu_partial_avx2(g_tile[0], u_tile[0], cnt, swiglu_clamp, fdst);
                    }
                }
            }
        } else {
            float *gp[rows::kMaxTokens], *up[rows::kMaxTokens];
            for (int rb0 = r0; rb0 < r1; rb0 += kTileRows) {
                const int rb1 = imin(rb0 + kTileRows, r1);
                const int cnt = rb1 - rb0;
                for (int t = 0; t < nn; ++t) { gp[t] = g_tile[t]; up[t] = u_tile[t]; }
                dot_rows_avx2_dispatch(gate_type, gate_w + static_cast<std::size_t>(rb0) * gate_rb, gate_rb, k, act + t0, nn, 0, cnt, gp);
                dot_rows_avx2_dispatch(up_type,   up_w   + static_cast<std::size_t>(rb0) * up_rb,   up_rb,   k, act + t0, nn, 0, cnt, up);
                for (int t = 0; t < nn; ++t) {
                    float* fdst = (ff_out && ff_out[t0 + t]) ? (ff_out[t0 + t] + rb0) : nullptr;
                    if (cnt == kTileRows) {
                        ActBlock* hdst = (hq_out && hq_out[t0 + t] && (rb0 & 31) == 0)
                                             ? (static_cast<ActBlock*>(hq_out[t0 + t]) + (rb0 / 32)) : nullptr;
                        swiglu_quant_tile32_avx2(g_tile[t], u_tile[t], swiglu_clamp, hdst, fdst);
                        ++swiglu_blocks;
                    } else if (fdst) {
                        swiglu_partial_avx2(g_tile[t], u_tile[t], cnt, swiglu_clamp, fdst);
                    }
                }
            }
        }
    }
    if (swiglu_blocks > 0) dispatch_stats().simd_swiglu_blocks.fetch_add(swiglu_blocks, std::memory_order_relaxed);
}

}  // namespace avx2_ns

#if !defined(STRATA_FUSED_AVXVNNI_TU)
// ============================================================================================================
// AVX-512 VNNI TIER (tile-hoisted 2-row explicit-register accumulators, zero array spills, software prefetch)
// ============================================================================================================
namespace vnni_ns {

FUSED_VNNI_ATTR FUSED_INLINE float h2f(std::uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}
FUSED_VNNI_ATTR FUSED_INLINE __m256i load256(const void* p) noexcept {
    return _mm256_loadu_si256(static_cast<const __m256i*>(p));
}
FUSED_VNNI_ATTR FUSED_INLINE __m512i sum4x4_512(__m512i a, __m512i b, __m512i c, __m512i d) noexcept {
    const __m512i t0 = _mm512_unpacklo_epi32(a, b), t1 = _mm512_unpackhi_epi32(a, b);
    const __m512i t2 = _mm512_unpacklo_epi32(c, d), t3 = _mm512_unpackhi_epi32(c, d);
    const __m512i s01 = _mm512_add_epi32(t0, t1), s23 = _mm512_add_epi32(t2, t3);
    return _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));
}
FUSED_VNNI_ATTR FUSED_INLINE void sum4_512_split2(__m512i d0, __m512i d1, __m512i d2, __m512i d3,
                                                  __m256i& isum0, __m256i& isum1) noexcept {
    const __m512i r = sum4x4_512(d0, d1, d2, d3);
    const __m256i lo = _mm512_castsi512_si256(r), hi = _mm512_extracti64x4_epi64(r, 1);
    const __m256i u0 = _mm256_unpacklo_epi32(lo, hi), u1 = _mm256_unpackhi_epi32(lo, hi);
    isum0 = _mm256_permute2x128_si256(u0, u1, 0x20);
    isum1 = _mm256_permute2x128_si256(u0, u1, 0x31);
}
FUSED_VNNI_ATTR FUSED_INLINE __m256i sum4_512_merge8(__m512i d0, __m512i d1, __m512i d2, __m512i d3) noexcept {
    const __m512i r = sum4x4_512(d0, d1, d2, d3);
    const __m256i lo = _mm512_castsi512_si256(r), hi = _mm512_extracti64x4_epi64(r, 1);
    const __m128i se = _mm_add_epi32(_mm256_castsi256_si128(lo), _mm256_extracti128_si256(lo, 1));
    const __m128i so = _mm_add_epi32(_mm256_castsi256_si128(hi), _mm256_extracti128_si256(hi, 1));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi32(se, so)), _mm_unpackhi_epi32(se, so), 1);
}
FUSED_VNNI_ATTR FUSED_INLINE float butterfly_x4(__m256 a0, __m256 a1, __m256 a2, __m256 a3) noexcept {
    const __m256 u = _mm256_add_ps(_mm256_add_ps(a0, a2), _mm256_add_ps(a1, a3));
    const __m128 w = _mm_add_ps(_mm256_castps256_ps128(u), _mm256_extractf128_ps(u, 1));
    const __m128 x = _mm_add_ps(w, _mm_shuffle_ps(w, w, 0x4E));
    return _mm_cvtss_f32(_mm_add_ps(x, _mm_shuffle_ps(x, x, 0xB1)));
}
FUSED_VNNI_ATTR FUSED_INLINE int hsum4_128(__m128i v) noexcept {
    const __m128i t = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1)));
}
FUSED_VNNI_ATTR FUSED_INLINE int hsum_epi32(__m256i v) noexcept {
    return hsum4_128(_mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)));
}
FUSED_VNNI_ATTR FUSED_INLINE __m256 dup_even4(__m256 v) noexcept {
    const __m128 ev = _mm_shuffle_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1), 0x88);
    return _mm256_insertf128_ps(_mm256_castps128_ps256(ev), ev, 1);
}
FUSED_VNNI_ATTR FUSED_INLINE __m256 dup_odd4(__m256 v) noexcept {
    const __m128 od = _mm_shuffle_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1), 0xDD);
    return _mm256_insertf128_ps(_mm256_castps128_ps256(od), od, 1);
}
FUSED_VNNI_ATTR FUSED_INLINE __m256 lo_even4_z(__m256 v) noexcept {
    const __m128 ev = _mm_shuffle_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1), 0x88);
    return _mm256_insertf128_ps(_mm256_castps128_ps256(ev), _mm_setzero_ps(), 1);
}
FUSED_VNNI_ATTR FUSED_INLINE __m256 lo_odd4_z(__m256 v) noexcept {
    const __m128 od = _mm_shuffle_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1), 0xDD);
    return _mm256_insertf128_ps(_mm256_castps128_ps256(od), _mm_setzero_ps(), 1);
}
FUSED_VNNI_ATTR FUSED_INLINE void unpack_kscales(const std::uint8_t* blk, __m256& dsc, __m256& mm) noexcept {
    const float d = h2f(rd16(blk)), dmin = h2f(rd16(blk + 2));
    const std::uint32_t u0 = rd32(blk + 4), u1 = rd32(blk + 8), u2 = rd32(blk + 12);
    const std::uint32_t sc_lo = u0 & 0x3f3f3f3fu, mn_lo = u1 & 0x3f3f3f3fu;
    const std::uint32_t sc_hi = (u2 & 0x0f0f0f0fu) | (((u0 >> 6) & 0x03030303u) << 4);
    const std::uint32_t mn_hi = ((u2 >> 4) & 0x0f0f0f0fu) | (((u1 >> 6) & 0x03030303u) << 4);
    dsc = _mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_set_epi32(0, 0, static_cast<int>(sc_hi), static_cast<int>(sc_lo)))));
    mm  = _mm256_mul_ps(_mm256_set1_ps(dmin), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_set_epi32(0, 0, static_cast<int>(mn_hi), static_cast<int>(mn_lo)))));
}
FUSED_VNNI_ATTR FUSED_INLINE __m256 iq4xs_scales(const std::uint8_t* blk, __m256i sh_l, __m256i sh_h,
                                                 __m256i m15_32, __m256i m3_32, __m256i c32_32) noexcept {
    const float d = h2f(rd16(blk));
    const __m256i sl = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(rd32(blk + 4))), sh_l), m15_32);
    const __m256i sh = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(rd16(blk + 2))), sh_h), m3_32), 4);
    return _mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_or_si256(sl, sh), c32_32)));
}
FUSED_VNNI_ATTR FUSED_INLINE __m256 load_d8_stride18(const std::uint8_t* blk0) noexcept {
    const __m128i h8 = _mm_setr_epi16(
        static_cast<short>(rd16(blk0 +   0)), static_cast<short>(rd16(blk0 +  18)),
        static_cast<short>(rd16(blk0 +  36)), static_cast<short>(rd16(blk0 +  54)),
        static_cast<short>(rd16(blk0 +  72)), static_cast<short>(rd16(blk0 +  90)),
        static_cast<short>(rd16(blk0 + 108)), static_cast<short>(rd16(blk0 + 126)));
    return _mm256_cvtph_ps(h8);
}
FUSED_VNNI_ATTR FUSED_INLINE __m256 load_d8_stride34(const std::uint8_t* blk0) noexcept {
    const __m128i h8 = _mm_setr_epi16(
        static_cast<short>(rd16(blk0 +   0)), static_cast<short>(rd16(blk0 +  34)),
        static_cast<short>(rd16(blk0 +  68)), static_cast<short>(rd16(blk0 + 102)),
        static_cast<short>(rd16(blk0 + 136)), static_cast<short>(rd16(blk0 + 170)),
        static_cast<short>(rd16(blk0 + 204)), static_cast<short>(rd16(blk0 + 238)));
    return _mm256_cvtph_ps(h8);
}

FUSED_VNNI_ATTR FUSED_INLINE __m256i iq2xxs_load_gv256(const std::uint64_t* grid, std::uint32_t a0) noexcept {
    const __m128i lo = _mm_set_epi64x(static_cast<long long>(grid[(a0 >> 8) & 0xFFu]), static_cast<long long>(grid[a0 & 0xFFu]));
    const __m128i hi = _mm_set_epi64x(static_cast<long long>(grid[a0 >> 24]),          static_cast<long long>(grid[(a0 >> 16) & 0xFFu]));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}
FUSED_VNNI_ATTR FUSED_INLINE __m512i iq2xxs_load_gv512(const std::uint64_t* grid, std::uint32_t a0, std::uint32_t b0) noexcept {
    return _mm512_inserti64x4(_mm512_castsi256_si512(iq2xxs_load_gv256(grid, a0)), iq2xxs_load_gv256(grid, b0), 1);
}
FUSED_VNNI_ATTR FUSED_INLINE __m256i iq2s_load4_u64(const std::uint64_t* grid, std::uint64_t w) noexcept {
    const std::uint32_t lo = static_cast<std::uint32_t>(w), hi = static_cast<std::uint32_t>(w >> 32);
    const __m128i a0 = _mm_set_epi64x(static_cast<long long>(grid[lo >> 16]), static_cast<long long>(grid[lo & 0xFFFFu]));
    const __m128i a1 = _mm_set_epi64x(static_cast<long long>(grid[hi >> 16]), static_cast<long long>(grid[hi & 0xFFFFu]));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(a0), a1, 1);
}
FUSED_VNNI_ATTR FUSED_INLINE __m512i iq2s_load8_idx128(const std::uint64_t* grid, __m128i idx8) noexcept {
    const __m256i lo = iq2s_load4_u64(grid, static_cast<std::uint64_t>(_mm_cvtsi128_si64(idx8)));
    const __m256i hi = iq2s_load4_u64(grid, static_cast<std::uint64_t>(_mm_extract_epi64(idx8, 1)));
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}
FUSED_VNNI_ATTR FUSED_INLINE __m512i iq2s_indices32(const std::uint8_t* qs, const std::uint8_t* qh,
                                                    __m512i shuf, __m512i shift, __m512i m0300) noexcept {
    const __m512i q_u16 = _mm512_cvtepu8_epi16(load256(qs));
    const __m512i h_q = _mm512_cvtepu8_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qh)));
    return _mm512_or_si512(q_u16, _mm512_and_si512(_mm512_sllv_epi16(_mm512_shuffle_epi8(h_q, shuf), shift), m0300));
}
FUSED_VNNI_ATTR FUSED_INLINE __m128i iq3s_load4_u64(const std::uint32_t* grid, std::uint64_t w) noexcept {
    const std::uint32_t lo = static_cast<std::uint32_t>(w), hi = static_cast<std::uint32_t>(w >> 32);
    __m128i v = _mm_cvtsi32_si128(static_cast<int>(grid[lo & 0xFFFFu]));
    v = _mm_insert_epi32(v, static_cast<int>(grid[lo >> 16]), 1);
    v = _mm_insert_epi32(v, static_cast<int>(grid[hi & 0xFFFFu]), 2);
    v = _mm_insert_epi32(v, static_cast<int>(grid[hi >> 16]), 3);
    return v;
}
FUSED_VNNI_ATTR FUSED_INLINE __m512i iq3s_load16_idx256(const std::uint32_t* grid, __m256i idx16) noexcept {
    const __m128i x0 = _mm256_castsi256_si128(idx16), x1 = _mm256_extracti128_si256(idx16, 1);
    const __m128i a0 = iq3s_load4_u64(grid, static_cast<std::uint64_t>(_mm_cvtsi128_si64(x0)));
    const __m128i a1 = iq3s_load4_u64(grid, static_cast<std::uint64_t>(_mm_extract_epi64(x0, 1)));
    const __m128i a2 = iq3s_load4_u64(grid, static_cast<std::uint64_t>(_mm_cvtsi128_si64(x1)));
    const __m128i a3 = iq3s_load4_u64(grid, static_cast<std::uint64_t>(_mm_extract_epi64(x1, 1)));
    const __m256i lo = _mm256_inserti128_si256(_mm256_castsi128_si256(a0), a1, 1);
    const __m256i hi = _mm256_inserti128_si256(_mm256_castsi128_si256(a2), a3, 1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}
FUSED_VNNI_ATTR FUSED_INLINE __m128i iq3xxs_load_gv128(const std::uint32_t* grid, std::uint32_t q) noexcept {
    __m128i v = _mm_cvtsi32_si128(static_cast<int>(grid[q & 0xFFu]));
    v = _mm_insert_epi32(v, static_cast<int>(grid[(q >> 8) & 0xFFu]), 1);
    v = _mm_insert_epi32(v, static_cast<int>(grid[(q >> 16) & 0xFFu]), 2);
    v = _mm_insert_epi32(v, static_cast<int>(grid[q >> 24]), 3);
    return v;
}
FUSED_VNNI_ATTR FUSED_INLINE __m256i iq3xxs_load_gv256(const std::uint32_t* grid, const std::uint8_t* qp) noexcept {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(iq3xxs_load_gv128(grid, rd32(qp))),
                                   iq3xxs_load_gv128(grid, rd32(qp + 4)), 1);
}
FUSED_VNNI_ATTR FUSED_INLINE __m512i iq3xxs_load_gv512(const std::uint32_t* grid, const std::uint8_t* qp) noexcept {
    return _mm512_inserti64x4(_mm512_castsi256_si512(iq3xxs_load_gv256(grid, qp)), iq3xxs_load_gv256(grid, qp + 8), 1);
}

FUSED_VNNI_ATTR void fill_act_pack(SharedActPack& ap, const void* const* act, int t0, int nn, int n32,
                                   bool need_s, bool need_qsum) noexcept {
    ap.cached = (n32 <= kActCacheBlocks);
    if (!ap.cached) return;
    const __m256i zero256 = _mm256_setzero_si256(), ones8 = _mm256_set1_epi8(1);
    for (int t = 0; t < nn; ++t) {
        const ActBlock* a = ab(act[t0 + t]);
        for (int b = 0; b < n32; ++b) {
            ap.d[t][b] = a[b].d;
            if (need_s) ap.s[t][b] = a[b].s;
            const __m256i qv = load256(a[b].q);
            _mm256_store_si256(reinterpret_cast<__m256i*>(ap.q[t] + 32 * b), qv);
            if (need_qsum) {
                const __m256i dv = _mm256_dpbusd_epi32(zero256, ones8, qv);
                ap.qsum0[t][b] = hsum4_128(_mm256_castsi256_si128(dv));
                ap.qsum1[t][b] = hsum4_128(_mm256_extracti128_si256(dv, 1));
            }
        }
    }
}

// 256-bit VNNI IQ2_XXS step: avoids GPR->kmovq latency & ZMM assembly overhead on Zen 5!
FUSED_VNNI_ATTR FUSED_INLINE __m256i sum4x4_256_v(__m256i a, __m256i b, __m256i c, __m256i d) noexcept {
    const __m256i t0 = _mm256_unpacklo_epi32(a, b), t1 = _mm256_unpackhi_epi32(a, b);
    const __m256i t2 = _mm256_unpacklo_epi32(c, d), t3 = _mm256_unpackhi_epi32(c, d);
    const __m256i s01 = _mm256_add_epi32(t0, t1), s23 = _mm256_add_epi32(t2, t3);
    return _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
}
FUSED_VNNI_ATTR FUSED_INLINE void sb_iq2_xxs(const std::uint8_t* blk, const std::uint64_t* grid,
                                             const std::int8_t* qsb, __m256 ad,
                                             __m256i zero256, __m256 half, __m256 quarter,
                                             __m256& a0, __m256& a1, __m256& a2, __m256& a3) noexcept {
    const std::uint8_t* qs = blk + 2;
    __m256i h0, h1;
    for (int hi = 0; hi < 2; ++hi) {
        __m256i d[4];
        for (int k = 0; k < 4; ++k) {
            const int ib = 4 * hi + k;
            const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 32 * ib));
            const std::uint32_t u0 = rd32(qs + 8 * ib), u1 = rd32(qs + 8 * ib + 4);
            const __m256i n0 = _mm256_set_epi64x(
                static_cast<long long>(kEvenSignMask.neg64[(u1 >> 21) & 127u]),
                static_cast<long long>(kEvenSignMask.neg64[(u1 >> 14) & 127u]),
                static_cast<long long>(kEvenSignMask.neg64[(u1 >>  7) & 127u]),
                static_cast<long long>(kEvenSignMask.neg64[ u1        & 127u]));
            d[k] = _mm256_dpbusd_epi32(zero256, iq2xxs_load_gv256(grid, u0), _mm256_sub_epi8(_mm256_xor_si256(xv, n0), n0));
        }
        if (hi == 0) h0 = sum4x4_256_v(d[0], d[1], d[2], d[3]);
        else         h1 = sum4x4_256_v(d[0], d[1], d[2], d[3]);
    }
    const __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(h0), _mm256_extracti128_si256(h0, 1));
    const __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(h1), _mm256_extracti128_si256(h1, 1));
    const __m256i isum = _mm256_inserti128_si256(_mm256_castsi128_si256(s0), s1, 1);
    const __m256i aux1 = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(
        _mm256_castsi256_ps(load256(qs)), _mm256_castsi256_ps(load256(qs + 32)), 0xDD)), 0xD8);
    const __m256 db = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(h2f(rd16(blk))),
                                                  _mm256_add_ps(half, _mm256_cvtepi32_ps(_mm256_srli_epi32(aux1, 28)))), quarter);
    const __m256 cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(db, ad), a0);
    a0 = a1; a1 = a2; a2 = a3; a3 = cur;
}

FUSED_VNNI_ATTR FUSED_INLINE void sb_iq2_s(const std::uint8_t* blk, const std::uint64_t* grid,
                                           __m512i x0, __m512i x1, __m512i x2, __m512i x3, __m256 ad,
                                           __m512i zero512, __m512i shuf, __m512i shift, __m512i m0300,
                                           __m128i m4_128, __m256 half, __m256 quarter,
                                           __m256& a0, __m256& a1, __m256& a2, __m256& a3) noexcept {
    const __m128i sb8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk + 74));
    const __m256 dv = _mm256_set1_ps(h2f(rd16(blk)));
    const __m256 db0 = _mm256_mul_ps(_mm256_mul_ps(dv, _mm256_add_ps(half, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(sb8, m4_128))))), quarter);
    const __m256 db1 = _mm256_mul_ps(_mm256_mul_ps(dv, _mm256_add_ps(half, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb8, 4), m4_128))))), quarter);
    const __m512i idx = iq2s_indices32(blk + 2, blk + 66, shuf, shift, m0300);
    const std::uint8_t* sg = blk + 34;
    __m256i is0, is1;
    sum4_512_split2(
        _mm512_dpbusd_epi32(zero512, iq2s_load8_idx128(grid, _mm512_castsi512_si128(idx)),
                            _mm512_mask_sub_epi8(x0, _cvtu64_mask64(rd64(sg +  0)), zero512, x0)),
        _mm512_dpbusd_epi32(zero512, iq2s_load8_idx128(grid, _mm512_extracti32x4_epi32(idx, 1)),
                            _mm512_mask_sub_epi8(x1, _cvtu64_mask64(rd64(sg +  8)), zero512, x1)),
        _mm512_dpbusd_epi32(zero512, iq2s_load8_idx128(grid, _mm512_extracti32x4_epi32(idx, 2)),
                            _mm512_mask_sub_epi8(x2, _cvtu64_mask64(rd64(sg + 16)), zero512, x2)),
        _mm512_dpbusd_epi32(zero512, iq2s_load8_idx128(grid, _mm512_extracti32x4_epi32(idx, 3)),
                            _mm512_mask_sub_epi8(x3, _cvtu64_mask64(rd64(sg + 24)), zero512, x3)),
        is0, is1);
    __m256 cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is0), _mm256_mul_ps(db0, ad), a0);
    cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is1), _mm256_mul_ps(db1, ad), cur);
    a0 = a1; a1 = a2; a2 = a3; a3 = cur;
}

FUSED_VNNI_ATTR FUSED_INLINE void sb_q2_k(const std::uint8_t* blk,
                                          __m512i x0, __m512i x1, __m512i x2, __m512i x3,
                                          __m256 ad, __m256i qs0, __m256i qs1,
                                          __m512i zero512, __m256i m3, __m128i m4_128,
                                          __m128i ev_idx, __m128i od_idx,
                                          __m256& a0, __m256& a1, __m256& a2, __m256& a3) noexcept {
    const __m128i sc16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk));
    const __m128i scn = _mm_and_si128(sc16, m4_128), mnn = _mm_and_si128(_mm_srli_epi16(sc16, 4), m4_128);
    const __m256i ql0 = load256(blk + 16), ql1 = load256(blk + 48);
    const __m512i wp0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(ql0, m3)), _mm256_and_si256(_mm256_srli_epi16(ql0, 2), m3), 1);
    const __m512i wp1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m3)), _mm256_and_si256(_mm256_srli_epi16(ql0, 6), m3), 1);
    const __m512i wp2 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(ql1, m3)), _mm256_and_si256(_mm256_srli_epi16(ql1, 2), m3), 1);
    const __m512i wp3 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m3)), _mm256_and_si256(_mm256_srli_epi16(ql1, 6), m3), 1);
    __m256i s0, s1;
    sum4_512_split2(_mm512_dpbusd_epi32(zero512, wp0, x0), _mm512_dpbusd_epi32(zero512, wp1, x1),
                    _mm512_dpbusd_epi32(zero512, wp2, x2), _mm512_dpbusd_epi32(zero512, wp3, x3), s0, s1);
    const __m256i pos = _mm256_add_epi32(_mm256_mullo_epi32(s0, _mm256_cvtepu8_epi32(_mm_shuffle_epi8(scn, ev_idx))),
                                         _mm256_mullo_epi32(s1, _mm256_cvtepu8_epi32(_mm_shuffle_epi8(scn, od_idx))));
    const __m256i neg = _mm256_add_epi32(_mm256_mullo_epi32(qs0, _mm256_cvtepu8_epi32(_mm_shuffle_epi8(mnn, ev_idx))),
                                         _mm256_mullo_epi32(qs1, _mm256_cvtepu8_epi32(_mm_shuffle_epi8(mnn, od_idx))));
    __m256 cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pos), _mm256_mul_ps(_mm256_set1_ps(h2f(rd16(blk + 80))), ad), a0);
    cur = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(neg), _mm256_mul_ps(_mm256_set1_ps(h2f(rd16(blk + 82))), ad), cur);
    a0 = a1; a1 = a2; a2 = a3; a3 = cur;
}

// Zero-mask Q3_K VNNI step using bit-shifted hmask + single-cycle vpternlogd (A | (B & C))!
FUSED_VNNI_ATTR FUSED_INLINE void sb_q3_k(const std::uint8_t* blk,
                                          __m512i x0, __m512i x1, __m512i x2, __m512i x3,
                                          __m256 ad, __m256i qs0x4, __m256i qs1x4,
                                          __m512i zero512, __m256i m3, __m512i m4_512,
                                          __m128i ev_idx, __m128i od_idx, __m256i c32,
                                          __m256& a0, __m256& a1, __m256& a2, __m256& a3) noexcept {
    const std::uint32_t a_0 = rd32(blk + 96), a_1 = rd32(blk + 100), tmp = rd32(blk + 104);
    const std::uint32_t u0 = (a_0 & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
    const std::uint32_t u1 = (a_1 & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
    const std::uint32_t u2 = ((a_0 >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
    const std::uint32_t u3 = ((a_1 >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
    const __m128i sc16 = _mm_set_epi32(static_cast<int>(u3), static_cast<int>(u2), static_cast<int>(u1), static_cast<int>(u0));
    const __m256i sc0 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_shuffle_epi8(sc16, ev_idx)), c32);
    const __m256i sc1 = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_shuffle_epi8(sc16, od_idx)), c32);
    const __m256i hm = load256(blk), ql0 = load256(blk + 32), ql1 = load256(blk + 64);
    const __m512i l0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(ql0, m3)), _mm256_and_si256(_mm256_srli_epi16(ql0, 2), m3), 1);
    const __m512i l1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m3)), _mm256_and_si256(_mm256_srli_epi16(ql0, 6), m3), 1);
    const __m512i l2 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(ql1, m3)), _mm256_and_si256(_mm256_srli_epi16(ql1, 2), m3), 1);
    const __m512i l3 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m3)), _mm256_and_si256(_mm256_srli_epi16(ql1, 6), m3), 1);
    const __m512i h0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_slli_epi16(hm, 2)), _mm256_slli_epi16(hm, 1), 1);
    const __m512i h1 = _mm512_inserti64x4(_mm512_castsi256_si512(hm), _mm256_srli_epi16(hm, 1), 1);
    const __m512i h2 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_srli_epi16(hm, 2)), _mm256_srli_epi16(hm, 3), 1);
    const __m512i h3 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_srli_epi16(hm, 4)), _mm256_srli_epi16(hm, 5), 1);
    __m256i d0, d1;
    sum4_512_split2(
        _mm512_dpbusd_epi32(zero512, _mm512_ternarylogic_epi32(l0, h0, m4_512, 0xF8), x0),
        _mm512_dpbusd_epi32(zero512, _mm512_ternarylogic_epi32(l1, h1, m4_512, 0xF8), x1),
        _mm512_dpbusd_epi32(zero512, _mm512_ternarylogic_epi32(l2, h2, m4_512, 0xF8), x2),
        _mm512_dpbusd_epi32(zero512, _mm512_ternarylogic_epi32(l3, h3, m4_512, 0xF8), x3),
        d0, d1);
    const __m256i pos = _mm256_add_epi32(_mm256_mullo_epi32(_mm256_sub_epi32(d0, qs0x4), sc0),
                                         _mm256_mullo_epi32(_mm256_sub_epi32(d1, qs1x4), sc1));
    const __m256 cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pos), _mm256_mul_ps(_mm256_set1_ps(h2f(rd16(blk + 108))), ad), a0);
    a0 = a1; a1 = a2; a2 = a3; a3 = cur;
}

FUSED_VNNI_ATTR FUSED_INLINE void sb_iq3_xxs(const std::uint8_t* blk, const std::uint32_t* grid,
                                             __m512i x0, __m512i x1, __m512i x2, __m512i x3, __m256 ad,
                                             __m512i zero512, __m256 half,
                                             __m256& a0, __m256& a1, __m256& a2, __m256& a3) noexcept {
    const std::uint8_t *qs = blk + 2, *sas = blk + 66;
    const __m256 db = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(h2f(rd16(blk))), _mm256_add_ps(half, _mm256_cvtepi32_ps(_mm256_srli_epi32(load256(sas), 28)))), half);
    const __m512i d0 = _mm512_dpbusd_epi32(zero512, iq3xxs_load_gv512(grid, qs +  0), _mm512_mask_sub_epi8(x0, _cvtu64_mask64(even_sign_mask64_swar(rd32(sas +  0), rd32(sas +  4))), zero512, x0));
    const __m512i d1 = _mm512_dpbusd_epi32(zero512, iq3xxs_load_gv512(grid, qs + 16), _mm512_mask_sub_epi8(x1, _cvtu64_mask64(even_sign_mask64_swar(rd32(sas +  8), rd32(sas + 12))), zero512, x1));
    const __m512i d2 = _mm512_dpbusd_epi32(zero512, iq3xxs_load_gv512(grid, qs + 32), _mm512_mask_sub_epi8(x2, _cvtu64_mask64(even_sign_mask64_swar(rd32(sas + 16), rd32(sas + 20))), zero512, x2));
    const __m512i d3 = _mm512_dpbusd_epi32(zero512, iq3xxs_load_gv512(grid, qs + 48), _mm512_mask_sub_epi8(x3, _cvtu64_mask64(even_sign_mask64_swar(rd32(sas + 24), rd32(sas + 28))), zero512, x3));
    const __m256 cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum4_512_merge8(d0, d1, d2, d3)), _mm256_mul_ps(db, ad), a0);
    a0 = a1; a1 = a2; a2 = a3; a3 = cur;
}

FUSED_VNNI_ATTR FUSED_INLINE void sb_iq3_s(const std::uint8_t* blk, const std::uint32_t* grid,
                                           __m512i x0, __m512i x1, __m512i x2, __m512i x3, __m256 ad,
                                           __m512i zero512, __m512i c256_16, __m128i m4_128, __m256i one32,
                                           __m256& a0, __m256& a1, __m256& a2, __m256& a3) noexcept {
    const __m128i s4 = _mm_cvtsi32_si128(static_cast<int>(rd32(blk + 106)));
    const __m128i s8 = _mm_and_si128(_mm_unpacklo_epi8(s4, _mm_srli_epi16(s4, 4)), m4_128);
    const __m256 db = _mm256_mul_ps(_mm256_set1_ps(h2f(rd16(blk))), _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_slli_epi32(_mm256_cvtepu8_epi32(s8), 1), one32)));
    const __m512i q0 = _mm512_cvtepu8_epi16(load256(blk + 2)), q1 = _mm512_cvtepu8_epi16(load256(blk + 34));
    const __m512i idx0 = _mm512_mask_add_epi16(q0, _cvtu32_mask32(rd32(blk + 66)), q0, c256_16);
    const __m512i idx1 = _mm512_mask_add_epi16(q1, _cvtu32_mask32(rd32(blk + 70)), q1, c256_16);
    const std::uint8_t* sg = blk + 74;
    const __m256i isum = sum4_512_merge8(
        _mm512_dpbusd_epi32(zero512, iq3s_load16_idx256(grid, _mm512_castsi512_si256(idx0)), _mm512_mask_sub_epi8(x0, _cvtu64_mask64(rd64(sg +  0)), zero512, x0)),
        _mm512_dpbusd_epi32(zero512, iq3s_load16_idx256(grid, _mm512_extracti64x4_epi64(idx0, 1)), _mm512_mask_sub_epi8(x1, _cvtu64_mask64(rd64(sg +  8)), zero512, x1)),
        _mm512_dpbusd_epi32(zero512, iq3s_load16_idx256(grid, _mm512_castsi512_si256(idx1)), _mm512_mask_sub_epi8(x2, _cvtu64_mask64(rd64(sg + 16)), zero512, x2)),
        _mm512_dpbusd_epi32(zero512, iq3s_load16_idx256(grid, _mm512_extracti64x4_epi64(idx1, 1)), _mm512_mask_sub_epi8(x3, _cvtu64_mask64(rd64(sg + 24)), zero512, x3)));
    const __m256 cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(db, ad), a0);
    a0 = a1; a1 = a2; a2 = a3; a3 = cur;
}

FUSED_VNNI_ATTR FUSED_INLINE void sb_q4_k(const std::uint8_t* blk,
                                          __m512i x0, __m512i x1, __m512i x2, __m512i x3,
                                          __m256 dax, __m256 day, __m256 say0, __m256 say1,
                                          __m512i zero512, __m512i m4_512,
                                          __m256& a0, __m256& a1, __m256& a2, __m256& a3) noexcept {
    __m256 dsc, mm; unpack_kscales(blk, dsc, mm);
    const __m256i r0 = load256(blk + 16), r1 = load256(blk + 48), r2 = load256(blk + 80), r3 = load256(blk + 112);
    const __m512i w0 = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(r0), _mm256_srli_epi16(r0, 4), 1), m4_512);
    const __m512i w1 = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(r1), _mm256_srli_epi16(r1, 4), 1), m4_512);
    const __m512i w2 = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(r2), _mm256_srli_epi16(r2, 4), 1), m4_512);
    const __m512i w3 = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(r3), _mm256_srli_epi16(r3, 4), 1), m4_512);
    const __m512i r = sum4x4_512(_mm512_dpbusd_epi32(zero512, w0, x0), _mm512_dpbusd_epi32(zero512, w1, x1),
                                 _mm512_dpbusd_epi32(zero512, w2, x2), _mm512_dpbusd_epi32(zero512, w3, x3));
    __m256 cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm512_castsi512_si256(r)), _mm256_mul_ps(dup_even4(dsc), dax), a0);
    cur = _mm256_fnmadd_ps(lo_even4_z(mm), say0, cur);
    cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm512_extracti64x4_epi64(r, 1)), _mm256_mul_ps(dup_odd4(dsc), day), cur);
    cur = _mm256_fnmadd_ps(lo_odd4_z(mm), say1, cur);
    a0 = a1; a1 = a2; a2 = a3; a3 = cur;
}

FUSED_VNNI_ATTR FUSED_INLINE void sb_q5_k(const std::uint8_t* blk,
                                          __m512i x0, __m512i x1, __m512i x2, __m512i x3,
                                          __m256 ad, __m256 as,
                                          __m512i zero512, __m512i m4_512, __m512i m16_512, const __m512i hm512[4],
                                          __m256& a0, __m256& a1, __m256& a2, __m256& a3) noexcept {
    __m256 dsc, mm; unpack_kscales(blk, dsc, mm);
    const __m512i qh = _mm512_broadcast_i64x4(load256(blk + 16));
    const __m256i r0 = load256(blk + 48), r1 = load256(blk + 80), r2 = load256(blk + 112), r3 = load256(blk + 144);
    const __m512i q0 = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(r0), _mm256_srli_epi16(r0, 4), 1), m4_512);
    const __m512i q1 = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(r1), _mm256_srli_epi16(r1, 4), 1), m4_512);
    const __m512i q2 = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(r2), _mm256_srli_epi16(r2, 4), 1), m4_512);
    const __m512i q3 = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(r3), _mm256_srli_epi16(r3, 4), 1), m4_512);
    const __m256i isum = sum4_512_merge8(
        _mm512_dpbusd_epi32(zero512, _mm512_mask_add_epi8(q0, _mm512_test_epi8_mask(qh, hm512[0]), q0, m16_512), x0),
        _mm512_dpbusd_epi32(zero512, _mm512_mask_add_epi8(q1, _mm512_test_epi8_mask(qh, hm512[1]), q1, m16_512), x1),
        _mm512_dpbusd_epi32(zero512, _mm512_mask_add_epi8(q2, _mm512_test_epi8_mask(qh, hm512[2]), q2, m16_512), x2),
        _mm512_dpbusd_epi32(zero512, _mm512_mask_add_epi8(q3, _mm512_test_epi8_mask(qh, hm512[3]), q3, m16_512), x3));
    __m256 cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(dsc, ad), a0);
    cur = _mm256_fnmadd_ps(mm, as, cur);
    a0 = a1; a1 = a2; a2 = a3; a3 = cur;
}

FUSED_VNNI_ATTR FUSED_INLINE void sb_q6_k(const std::uint8_t* blk,
                                          __m512i x0, __m512i x1, __m512i x2, __m512i x3,
                                          __m512i s4_0, __m512i s4_1, __m512i s4_2, __m512i s4_3,
                                          const float* ad, __m512i zero512, __m256i m4, __m256i m3,
                                          __m256& a0, __m256& a1, __m256& a2, __m256& a3) noexcept {
    const float d = h2f(rd16(blk + 208));
    const __m512i xs[4] = {x0, x1, x2, x3}, s4[4] = {s4_0, s4_1, s4_2, s4_3};
    for (int n = 0; n < 2; ++n) {
        const __m256i ql0 = load256(blk + 64 * n), ql1 = load256(blk + 64 * n + 32), qh = load256(blk + 128 + 32 * n);
        const __m256i w0 = _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4));
        const __m256i w1 = _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m3), 4));
        const __m256i w2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m3), 4));
        const __m256i w3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m3), 4));
        const __m512i pair0 = _mm512_sub_epi32(_mm512_dpbusd_epi32(zero512, _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1), xs[2 * n]), s4[2 * n]);
        const __m512i pair1 = _mm512_sub_epi32(_mm512_dpbusd_epi32(zero512, _mm512_inserti64x4(_mm512_castsi256_si512(w2), w3, 1), xs[2 * n + 1]), s4[2 * n + 1]);
        const __m256i is[4] = {
            _mm512_castsi512_si256(pair0), _mm512_extracti64x4_epi64(pair0, 1),
            _mm512_castsi512_si256(pair1), _mm512_extracti64x4_epi64(pair1, 1),
        };
        __m256 v = (n == 0) ? a0 : a1;
        for (int p = 0; p < 4; ++p) {
            const int b = 4 * n + p;
            const int slo = static_cast<std::int8_t>(blk[192 + 2 * b]), shi = static_cast<std::int8_t>(blk[192 + 2 * b + 1]);
            const __m256i scv = _mm256_setr_epi32(slo, slo, slo, slo, shi, shi, shi, shi);
            v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_mullo_epi32(is[p], scv)), _mm256_set1_ps(d * ad[b]), v);
        }
        if (n == 0) a0 = v; else a1 = v;
    }
    const __m256 t0 = a0, t1 = a1; a0 = a2; a1 = a3; a2 = t0; a3 = t1;
}

FUSED_VNNI_ATTR FUSED_INLINE __m512i iq4xs_step64(const std::uint8_t* p, __m512i xv, __m512i zero512,
                                                  __m512i m4_512, __m512i bit3_512, __m512i abs_lut) noexcept {
    const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16));
    const __m256i n0 = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), _mm_srli_epi16(b0, 4), 1);
    const __m256i n1 = _mm256_inserti128_si256(_mm256_castsi128_si256(b1), _mm_srli_epi16(b1, 4), 1);
    const __m512i nib = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1), m4_512);
    return _mm512_dpbusd_epi32(zero512, _mm512_shuffle_epi8(abs_lut, nib),
                               _mm512_mask_sub_epi8(xv, _mm512_testn_epi8_mask(nib, bit3_512), zero512, xv));
}
FUSED_VNNI_ATTR FUSED_INLINE void sb_iq4_xs(const std::uint8_t* blk,
                                            __m512i x0, __m512i x1, __m512i x2, __m512i x3, __m256 ad,
                                            __m512i zero512, __m512i m4_512, __m512i bit3_512, __m512i abs_lut,
                                            __m256i sh_l, __m256i sh_h, __m256i m15_32, __m256i m3_32, __m256i c32_32,
                                            __m256& a0, __m256& a1, __m256& a2, __m256& a3) noexcept {
    const __m256i isum = sum4_512_merge8(
        iq4xs_step64(blk +   8, x0, zero512, m4_512, bit3_512, abs_lut),
        iq4xs_step64(blk +  40, x1, zero512, m4_512, bit3_512, abs_lut),
        iq4xs_step64(blk +  72, x2, zero512, m4_512, bit3_512, abs_lut),
        iq4xs_step64(blk + 104, x3, zero512, m4_512, bit3_512, abs_lut));
    const __m256 cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(iq4xs_scales(blk, sh_l, sh_h, m15_32, m3_32, c32_32), ad), a0);
    a0 = a1; a1 = a2; a2 = a3; a3 = cur;
}

FUSED_VNNI_ATTR FUSED_INLINE __m512i iq4nl_step64(const std::uint8_t* blk_pair, __m512i xv, __m512i zero512,
                                                  __m512i m4_512, __m512i bit3_512, __m512i abs_lut) noexcept {
    const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_pair + 2));
    const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_pair + 20));
    const __m256i n0 = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), _mm_srli_epi16(b0, 4), 1);
    const __m256i n1 = _mm256_inserti128_si256(_mm256_castsi128_si256(b1), _mm_srli_epi16(b1, 4), 1);
    const __m512i nib = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1), m4_512);
    return _mm512_dpbusd_epi32(zero512, _mm512_shuffle_epi8(abs_lut, nib),
                               _mm512_mask_sub_epi8(xv, _mm512_testn_epi8_mask(nib, bit3_512), zero512, xv));
}
FUSED_VNNI_ATTR FUSED_INLINE void sb_iq4_nl(const std::uint8_t* blk0,
                                            __m512i x0, __m512i x1, __m512i x2, __m512i x3, __m256 ad,
                                            __m512i zero512, __m512i m4_512, __m512i bit3_512, __m512i abs_lut,
                                            __m256& a0, __m256& a1, __m256& a2, __m256& a3) noexcept {
    const __m256i isum = sum4_512_merge8(
        iq4nl_step64(blk0 +   0, x0, zero512, m4_512, bit3_512, abs_lut),
        iq4nl_step64(blk0 +  36, x1, zero512, m4_512, bit3_512, abs_lut),
        iq4nl_step64(blk0 +  72, x2, zero512, m4_512, bit3_512, abs_lut),
        iq4nl_step64(blk0 + 108, x3, zero512, m4_512, bit3_512, abs_lut));
    const __m256 cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(load_d8_stride18(blk0), ad), a0);
    a0 = a1; a1 = a2; a2 = a3; a3 = cur;
}

FUSED_VNNI_ATTR FUSED_INLINE __m512i q8_0_step64(const std::uint8_t* blk_pair, __m512i xv, __m512i zero512) noexcept {
    const __m512i w = _mm512_inserti64x4(_mm512_castsi256_si512(load256(blk_pair + 2)), load256(blk_pair + 36), 1);
    return _mm512_dpbusd_epi32(zero512, _mm512_abs_epi8(w), _mm512_mask_sub_epi8(xv, _mm512_movepi8_mask(w), zero512, xv));
}
FUSED_VNNI_ATTR FUSED_INLINE void sb_q8_0(const std::uint8_t* blk0,
                                          __m512i x0, __m512i x1, __m512i x2, __m512i x3, __m256 ad,
                                          __m512i zero512, __m256& a0, __m256& a1, __m256& a2, __m256& a3) noexcept {
    __m256i p0, p1;
    sum4_512_split2(q8_0_step64(blk0 + 0, x0, zero512), q8_0_step64(blk0 + 68, x1, zero512),
                    q8_0_step64(blk0 + 136, x2, zero512), q8_0_step64(blk0 + 204, x3, zero512), p0, p1);
    const __m256i lo = _mm256_unpacklo_epi32(p0, p1), hi = _mm256_unpackhi_epi32(p0, p1);
    const __m256 prod = _mm256_mul_ps(load_d8_stride34(blk0), ad);
    const __m256 plo = _mm256_unpacklo_ps(prod, prod), phi = _mm256_unpackhi_ps(prod, prod);
    const __m256 na0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_permute2x128_si256(lo, hi, 0x20)), _mm256_permute2f128_ps(plo, phi, 0x20), a0);
    const __m256 na1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_permute2x128_si256(lo, hi, 0x31)), _mm256_permute2f128_ps(plo, phi, 0x31), a1);
    a0 = a2; a1 = a3; a2 = na0; a3 = na1;
}

// Tile-hoisted 2-row VNNI loops: explicit registers a0..a3, b0..b3 (ZERO array/stack spills, ZERO per-row calls!)
#define VNNI_LOOP_BEGIN(w0, rb0, w1, rb1, r0, r1)                                                    \
    const std::uint8_t* const end0 = (w0) + static_cast<std::size_t>(r1) * (rb0);                    \
    const std::uint8_t* const end1 = FusedGU ? ((w1) + static_cast<std::size_t>(r1) * (rb1)) : end0; \
    const int step = FusedGU ? 1 : 2;                                                                \
    for (int r = (r0); r < (r1); r += step) {                                                        \
        const std::uint8_t* row0 = (w0) + static_cast<std::size_t>(r) * (rb0);                       \
        const bool has_r1 = FusedGU || (r + 1 < (r1));                                               \
        const std::uint8_t* row1 = FusedGU ? ((w1) + static_cast<std::size_t>(r) * (rb1))            \
                                           : (has_r1 ? (row0 + (rb0)) : row0);                       \
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps(); \
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();

#define VNNI_LOOP_STORE(out0, out1, y0, y1)                                                          \
        if constexpr (FusedGU) { (out0)[r] = (y0); (out1)[r] = (y1); }                               \
        else { (out0)[r] = (y0); if (has_r1) (out0)[r + 1] = (y1); }                                 \
    }

template <bool FusedGU>
FUSED_VNNI_ATTR FUSED_NOINLINE void run_iq2_xxs(const std::uint8_t* w0, std::size_t rb0,
                                                const std::uint8_t* w1, std::size_t rb1,
                                                int nsb, int r0, int r1,
                                                const std::int8_t* aq, const float* ad_buf,
                                                float* out0, float* out1) noexcept {
    const std::uint64_t* const grid = rows::tables::iq2xxs_grid();
    const __m256i zero256 = _mm256_setzero_si256();
    const __m256 half = _mm256_set1_ps(0.5f), quarter = _mm256_set1_ps(0.25f);
    VNNI_LOOP_BEGIN(w0, rb0, w1, rb1, r0, r1)
        for (int sb = 0; sb < nsb; ++sb) {
            const std::size_t off = static_cast<std::size_t>(sb) * 66;
            pf_t0(row0 + off + 512, end0); pf_t0(row1 + off + 512, end1);
            const std::int8_t* qsb = aq + 256 * sb;
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * sb);
            sb_iq2_xxs(row0 + off, grid, qsb, ad, zero256, half, quarter, a0, a1, a2, a3);
            sb_iq2_xxs(row1 + off, grid, qsb, ad, zero256, half, quarter, b0, b1, b2, b3);
        }
        VNNI_LOOP_STORE(out0, out1, butterfly_x4(a0, a1, a2, a3), butterfly_x4(b0, b1, b2, b3))
}

template <bool FusedGU>
FUSED_VNNI_ATTR FUSED_NOINLINE void run_iq2_s(const std::uint8_t* w0, std::size_t rb0,
                                              const std::uint8_t* w1, std::size_t rb1,
                                              int nsb, int r0, int r1,
                                              const std::int8_t* aq, const float* ad_buf,
                                              float* out0, float* out1) noexcept {
    const std::uint64_t* const grid = rows::tables::iq2s_grid();
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i shuf = _mm512_load_si512(kIq2sQhShuf), shift = _mm512_load_si512(kIq2sQhShift);
    const __m512i m0300 = _mm512_set1_epi16(0x0300);
    const __m128i m4_128 = _mm_set1_epi8(0x0F);
    const __m256 half = _mm256_set1_ps(0.5f), quarter = _mm256_set1_ps(0.25f);
    VNNI_LOOP_BEGIN(w0, rb0, w1, rb1, r0, r1)
        for (int sb = 0; sb < nsb; ++sb) {
            const std::size_t off = static_cast<std::size_t>(sb) * 82;
            pf_t0(row0 + off + 512, end0); pf_t0(row1 + off + 512, end1);
            const std::int8_t* qsb = aq + 256 * sb;
            const __m512i x0 = _mm512_load_si512(qsb + 0), x1 = _mm512_load_si512(qsb + 64);
            const __m512i x2 = _mm512_load_si512(qsb + 128), x3 = _mm512_load_si512(qsb + 192);
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * sb);
            sb_iq2_s(row0 + off, grid, x0, x1, x2, x3, ad, zero512, shuf, shift, m0300, m4_128, half, quarter, a0, a1, a2, a3);
            sb_iq2_s(row1 + off, grid, x0, x1, x2, x3, ad, zero512, shuf, shift, m0300, m4_128, half, quarter, b0, b1, b2, b3);
        }
        VNNI_LOOP_STORE(out0, out1, butterfly_x4(a0, a1, a2, a3), butterfly_x4(b0, b1, b2, b3))
}

template <bool FusedGU>
FUSED_VNNI_ATTR FUSED_NOINLINE void run_q2_k(const std::uint8_t* w0, std::size_t rb0,
                                             const std::uint8_t* w1, std::size_t rb1,
                                             int nsb, int r0, int r1,
                                             const std::int8_t* aq, const float* ad_buf,
                                             const std::int32_t* qsum0, const std::int32_t* qsum1,
                                             float* out0, float* out1) noexcept {
    const __m512i zero512 = _mm512_setzero_si512();
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m4_128 = _mm_set1_epi8(0x0F);
    const __m128i ev_idx = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i od_idx = _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1);
    VNNI_LOOP_BEGIN(w0, rb0, w1, rb1, r0, r1)
        for (int sb = 0; sb < nsb; ++sb) {
            const std::size_t off = static_cast<std::size_t>(sb) * 84;
            pf_t0(row0 + off + 512, end0); pf_t0(row1 + off + 512, end1);
            const std::int8_t* qsb = aq + 256 * sb;
            const __m512i x0 = _mm512_load_si512(qsb + 0), x1 = _mm512_load_si512(qsb + 64);
            const __m512i x2 = _mm512_load_si512(qsb + 128), x3 = _mm512_load_si512(qsb + 192);
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * sb);
            const __m256i qs0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsum0 + 8 * sb));
            const __m256i qs1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsum1 + 8 * sb));
            sb_q2_k(row0 + off, x0, x1, x2, x3, ad, qs0, qs1, zero512, m3, m4_128, ev_idx, od_idx, a0, a1, a2, a3);
            sb_q2_k(row1 + off, x0, x1, x2, x3, ad, qs0, qs1, zero512, m3, m4_128, ev_idx, od_idx, b0, b1, b2, b3);
        }
        VNNI_LOOP_STORE(out0, out1, butterfly_x4(a0, a1, a2, a3), butterfly_x4(b0, b1, b2, b3))
}

template <bool FusedGU>
FUSED_VNNI_ATTR FUSED_NOINLINE void run_q3_k(const std::uint8_t* w0, std::size_t rb0,
                                             const std::uint8_t* w1, std::size_t rb1,
                                             int nsb, int r0, int r1,
                                             const std::int8_t* aq, const float* ad_buf,
                                             const std::int32_t* qsum0, const std::int32_t* qsum1,
                                             float* out0, float* out1) noexcept {
    const __m512i zero512 = _mm512_setzero_si512(), m4_512 = _mm512_set1_epi8(4);
    const __m256i m3 = _mm256_set1_epi8(3), c32 = _mm256_set1_epi32(32);
    const __m128i ev_idx = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i od_idx = _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1);
    VNNI_LOOP_BEGIN(w0, rb0, w1, rb1, r0, r1)
        for (int sb = 0; sb < nsb; ++sb) {
            const std::size_t off = static_cast<std::size_t>(sb) * 110;
            pf_t0(row0 + off + 512, end0); pf_t0(row0 + off + 576, end0);
            pf_t0(row1 + off + 512, end1); pf_t0(row1 + off + 576, end1);
            const std::int8_t* qsb = aq + 256 * sb;
            const __m512i x0 = _mm512_load_si512(qsb + 0), x1 = _mm512_load_si512(qsb + 64);
            const __m512i x2 = _mm512_load_si512(qsb + 128), x3 = _mm512_load_si512(qsb + 192);
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * sb);
            const __m256i qs0x4 = _mm256_slli_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(qsum0 + 8 * sb)), 2);
            const __m256i qs1x4 = _mm256_slli_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(qsum1 + 8 * sb)), 2);
            sb_q3_k(row0 + off, x0, x1, x2, x3, ad, qs0x4, qs1x4, zero512, m3, m4_512, ev_idx, od_idx, c32, a0, a1, a2, a3);
            sb_q3_k(row1 + off, x0, x1, x2, x3, ad, qs0x4, qs1x4, zero512, m3, m4_512, ev_idx, od_idx, c32, b0, b1, b2, b3);
        }
        VNNI_LOOP_STORE(out0, out1, butterfly_x4(a0, a1, a2, a3), butterfly_x4(b0, b1, b2, b3))
}

template <bool FusedGU>
FUSED_VNNI_ATTR FUSED_NOINLINE void run_iq3_xxs(const std::uint8_t* w0, std::size_t rb0,
                                                const std::uint8_t* w1, std::size_t rb1,
                                                int nsb, int r0, int r1,
                                                const std::int8_t* aq, const float* ad_buf,
                                                float* out0, float* out1) noexcept {
    const std::uint32_t* const grid = rows::tables::iq3xxs_grid();
    const __m512i zero512 = _mm512_setzero_si512();
    const __m256 half = _mm256_set1_ps(0.5f);
    VNNI_LOOP_BEGIN(w0, rb0, w1, rb1, r0, r1)
        for (int sb = 0; sb < nsb; ++sb) {
            const std::size_t off = static_cast<std::size_t>(sb) * 98;
            pf_t0(row0 + off + 512, end0); pf_t0(row1 + off + 512, end1);
            const std::int8_t* qsb = aq + 256 * sb;
            const __m512i x0 = _mm512_load_si512(qsb + 0), x1 = _mm512_load_si512(qsb + 64);
            const __m512i x2 = _mm512_load_si512(qsb + 128), x3 = _mm512_load_si512(qsb + 192);
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * sb);
            sb_iq3_xxs(row0 + off, grid, x0, x1, x2, x3, ad, zero512, half, a0, a1, a2, a3);
            sb_iq3_xxs(row1 + off, grid, x0, x1, x2, x3, ad, zero512, half, b0, b1, b2, b3);
        }
        VNNI_LOOP_STORE(out0, out1, butterfly_x4(a0, a1, a2, a3), butterfly_x4(b0, b1, b2, b3))
}

template <bool FusedGU>
FUSED_VNNI_ATTR FUSED_NOINLINE void run_iq3_s(const std::uint8_t* w0, std::size_t rb0,
                                              const std::uint8_t* w1, std::size_t rb1,
                                              int nsb, int r0, int r1,
                                              const std::int8_t* aq, const float* ad_buf,
                                              float* out0, float* out1) noexcept {
    const std::uint32_t* const grid = rows::tables::iq3s_grid();
    const __m512i zero512 = _mm512_setzero_si512(), c256_16 = _mm512_set1_epi16(256);
    const __m128i m4_128 = _mm_set1_epi8(0x0F);
    const __m256i one32 = _mm256_set1_epi32(1);
    VNNI_LOOP_BEGIN(w0, rb0, w1, rb1, r0, r1)
        for (int sb = 0; sb < nsb; ++sb) {
            const std::size_t off = static_cast<std::size_t>(sb) * 110;
            pf_t0(row0 + off + 512, end0); pf_t0(row0 + off + 576, end0);
            pf_t0(row1 + off + 512, end1); pf_t0(row1 + off + 576, end1);
            const std::int8_t* qsb = aq + 256 * sb;
            const __m512i x0 = _mm512_load_si512(qsb + 0), x1 = _mm512_load_si512(qsb + 64);
            const __m512i x2 = _mm512_load_si512(qsb + 128), x3 = _mm512_load_si512(qsb + 192);
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * sb);
            sb_iq3_s(row0 + off, grid, x0, x1, x2, x3, ad, zero512, c256_16, m4_128, one32, a0, a1, a2, a3);
            sb_iq3_s(row1 + off, grid, x0, x1, x2, x3, ad, zero512, c256_16, m4_128, one32, b0, b1, b2, b3);
        }
        VNNI_LOOP_STORE(out0, out1, butterfly_x4(a0, a1, a2, a3), butterfly_x4(b0, b1, b2, b3))
}

template <bool FusedGU>
FUSED_VNNI_ATTR FUSED_NOINLINE void run_q4_k(const std::uint8_t* w0, std::size_t rb0,
                                             const std::uint8_t* w1, std::size_t rb1,
                                             int nsb, int r0, int r1,
                                             const std::int8_t* aq, const float* ad_buf, const float* as_buf,
                                             float* out0, float* out1) noexcept {
    const __m512i zero512 = _mm512_setzero_si512(), m4_512 = _mm512_set1_epi8(15);
    VNNI_LOOP_BEGIN(w0, rb0, w1, rb1, r0, r1)
        for (int sb = 0; sb < nsb; ++sb) {
            const std::size_t off = static_cast<std::size_t>(sb) * 144;
            pf_t0(row0 + off + 512, end0); pf_t0(row0 + off + 576, end0);
            pf_t0(row1 + off + 512, end1); pf_t0(row1 + off + 576, end1);
            const std::int8_t* qsb = aq + 256 * sb;
            const __m512i x0 = _mm512_load_si512(qsb + 0), x1 = _mm512_load_si512(qsb + 64);
            const __m512i x2 = _mm512_load_si512(qsb + 128), x3 = _mm512_load_si512(qsb + 192);
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * sb), as = _mm256_load_ps(as_buf + 8 * sb);
            const __m256 dax = dup_even4(ad), day = dup_odd4(ad), say0 = dup_even4(as), say1 = dup_odd4(as);
            sb_q4_k(row0 + off, x0, x1, x2, x3, dax, day, say0, say1, zero512, m4_512, a0, a1, a2, a3);
            sb_q4_k(row1 + off, x0, x1, x2, x3, dax, day, say0, say1, zero512, m4_512, b0, b1, b2, b3);
        }
        VNNI_LOOP_STORE(out0, out1, butterfly_x4(a0, a1, a2, a3), butterfly_x4(b0, b1, b2, b3))
}

template <bool FusedGU>
FUSED_VNNI_ATTR FUSED_NOINLINE void run_q5_k(const std::uint8_t* w0, std::size_t rb0,
                                             const std::uint8_t* w1, std::size_t rb1,
                                             int nsb, int r0, int r1,
                                             const std::int8_t* aq, const float* ad_buf, const float* as_buf,
                                             float* out0, float* out1) noexcept {
    const __m512i zero512 = _mm512_setzero_si512(), m4_512 = _mm512_set1_epi8(15), m16_512 = _mm512_set1_epi8(16);
    const __m512i hm512[4] = {
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x01)), _mm256_set1_epi8(0x02), 1),
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x04)), _mm256_set1_epi8(0x08), 1),
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x10)), _mm256_set1_epi8(0x20), 1),
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x40)), _mm256_set1_epi8(static_cast<char>(0x80)), 1),
    };
    VNNI_LOOP_BEGIN(w0, rb0, w1, rb1, r0, r1)
        for (int sb = 0; sb < nsb; ++sb) {
            const std::size_t off = static_cast<std::size_t>(sb) * 176;
            pf_t0(row0 + off + 512, end0); pf_t0(row0 + off + 576, end0);
            pf_t0(row1 + off + 512, end1); pf_t0(row1 + off + 576, end1);
            const std::int8_t* qsb = aq + 256 * sb;
            const __m512i x0 = _mm512_load_si512(qsb + 0), x1 = _mm512_load_si512(qsb + 64);
            const __m512i x2 = _mm512_load_si512(qsb + 128), x3 = _mm512_load_si512(qsb + 192);
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * sb), as = _mm256_load_ps(as_buf + 8 * sb);
            sb_q5_k(row0 + off, x0, x1, x2, x3, ad, as, zero512, m4_512, m16_512, hm512, a0, a1, a2, a3);
            sb_q5_k(row1 + off, x0, x1, x2, x3, ad, as, zero512, m4_512, m16_512, hm512, b0, b1, b2, b3);
        }
        VNNI_LOOP_STORE(out0, out1, butterfly_x4(a0, a1, a2, a3), butterfly_x4(b0, b1, b2, b3))
}

template <bool FusedGU>
FUSED_VNNI_ATTR FUSED_NOINLINE void run_q6_k(const std::uint8_t* w0, std::size_t rb0,
                                             const std::uint8_t* w1, std::size_t rb1,
                                             int nsb, int r0, int r1,
                                             const std::int8_t* aq, const float* ad_buf,
                                             float* out0, float* out1) noexcept {
    const __m512i zero512 = _mm512_setzero_si512(), ones512 = _mm512_set1_epi8(1);
    const __m256i m4 = _mm256_set1_epi8(15), m3 = _mm256_set1_epi8(3);
    VNNI_LOOP_BEGIN(w0, rb0, w1, rb1, r0, r1)
        for (int sb = 0; sb < nsb; ++sb) {
            const std::size_t off = static_cast<std::size_t>(sb) * 210;
            pf_t0(row0 + off + 512, end0); pf_t0(row0 + off + 576, end0);
            pf_t0(row1 + off + 512, end1); pf_t0(row1 + off + 576, end1);
            const std::int8_t* qsb = aq + 256 * sb;
            const __m512i x0 = _mm512_load_si512(qsb + 0), x1 = _mm512_load_si512(qsb + 64);
            const __m512i x2 = _mm512_load_si512(qsb + 128), x3 = _mm512_load_si512(qsb + 192);
            const __m512i s4_0 = _mm512_slli_epi32(_mm512_dpbusd_epi32(zero512, ones512, x0), 5);
            const __m512i s4_1 = _mm512_slli_epi32(_mm512_dpbusd_epi32(zero512, ones512, x1), 5);
            const __m512i s4_2 = _mm512_slli_epi32(_mm512_dpbusd_epi32(zero512, ones512, x2), 5);
            const __m512i s4_3 = _mm512_slli_epi32(_mm512_dpbusd_epi32(zero512, ones512, x3), 5);
            const float* ad = ad_buf + 8 * sb;
            sb_q6_k(row0 + off, x0, x1, x2, x3, s4_0, s4_1, s4_2, s4_3, ad, zero512, m4, m3, a0, a1, a2, a3);
            sb_q6_k(row1 + off, x0, x1, x2, x3, s4_0, s4_1, s4_2, s4_3, ad, zero512, m4, m3, b0, b1, b2, b3);
        }
        VNNI_LOOP_STORE(out0, out1, butterfly_x4(a0, a1, a2, a3), butterfly_x4(b0, b1, b2, b3))
}

template <bool FusedGU>
FUSED_VNNI_ATTR FUSED_NOINLINE void run_iq4_xs(const std::uint8_t* w0, std::size_t rb0,
                                               const std::uint8_t* w1, std::size_t rb1,
                                               int nsb, int r0, int r1,
                                               const std::int8_t* aq, const float* ad_buf,
                                               float* out0, float* out1) noexcept {
    const __m512i zero512 = _mm512_setzero_si512(), m4_512 = _mm512_set1_epi8(0x0F), bit3_512 = _mm512_set1_epi8(0x08);
    const __m512i abs_lut = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kAbsIq4nl16)));
    const __m256i sh_l = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i sh_h = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i m15_32 = _mm256_set1_epi32(15), m3_32 = _mm256_set1_epi32(3), c32_32 = _mm256_set1_epi32(32);
    VNNI_LOOP_BEGIN(w0, rb0, w1, rb1, r0, r1)
        for (int sb = 0; sb < nsb; ++sb) {
            const std::size_t off = static_cast<std::size_t>(sb) * 136;
            pf_t0(row0 + off + 512, end0); pf_t0(row0 + off + 576, end0);
            pf_t0(row1 + off + 512, end1); pf_t0(row1 + off + 576, end1);
            const std::int8_t* qsb = aq + 256 * sb;
            const __m512i x0 = _mm512_load_si512(qsb + 0), x1 = _mm512_load_si512(qsb + 64);
            const __m512i x2 = _mm512_load_si512(qsb + 128), x3 = _mm512_load_si512(qsb + 192);
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * sb);
            sb_iq4_xs(row0 + off, x0, x1, x2, x3, ad, zero512, m4_512, bit3_512, abs_lut, sh_l, sh_h, m15_32, m3_32, c32_32, a0, a1, a2, a3);
            sb_iq4_xs(row1 + off, x0, x1, x2, x3, ad, zero512, m4_512, bit3_512, abs_lut, sh_l, sh_h, m15_32, m3_32, c32_32, b0, b1, b2, b3);
        }
        VNNI_LOOP_STORE(out0, out1, butterfly_x4(a0, a1, a2, a3), butterfly_x4(b0, b1, b2, b3))
}

FUSED_VNNI_ATTR FUSED_INLINE int iq4_nl_tail_dot_vnni(const std::uint8_t* blk, const std::int8_t* aq,
                                                      __m256i m4, __m256i bit3, __m256i abs_lut) noexcept {
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
    const __m256i nib = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(b), _mm_srli_epi16(b, 4), 1), m4);
    const __m256i ax = _mm256_shuffle_epi8(abs_lut, nib);
    const __mmask32 neg = _mm256_testn_epi8_mask(nib, bit3);
    const __m256i xv = load256(aq), zero256 = _mm256_setzero_si256();
    return hsum_epi32(_mm256_dpbusd_epi32(zero256, ax, _mm256_mask_sub_epi8(xv, neg, zero256, xv)));
}

template <bool FusedGU>
FUSED_VNNI_ATTR FUSED_NOINLINE void run_iq4_nl(const std::uint8_t* w0, std::size_t rb0,
                                               const std::uint8_t* w1, std::size_t rb1,
                                               int nb, int r0, int r1,
                                               const std::int8_t* aq, const float* ad_buf,
                                               float* out0, float* out1) noexcept {
    const int ngrp = nb / 8;
    const __m512i zero512 = _mm512_setzero_si512(), m4_512 = _mm512_set1_epi8(0x0F), bit3_512 = _mm512_set1_epi8(0x08);
    const __m512i abs_lut = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kAbsIq4nl16)));
    VNNI_LOOP_BEGIN(w0, rb0, w1, rb1, r0, r1)
        for (int g = 0; g < ngrp; ++g) {
            const std::size_t off = static_cast<std::size_t>(g) * 144;
            pf_t0(row0 + off + 512, end0); pf_t0(row1 + off + 512, end1);
            const std::int8_t* qsb = aq + 256 * g;
            const __m512i x0 = _mm512_load_si512(qsb + 0), x1 = _mm512_load_si512(qsb + 64);
            const __m512i x2 = _mm512_load_si512(qsb + 128), x3 = _mm512_load_si512(qsb + 192);
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * g);
            sb_iq4_nl(row0 + off, x0, x1, x2, x3, ad, zero512, m4_512, bit3_512, abs_lut, a0, a1, a2, a3);
            sb_iq4_nl(row1 + off, x0, x1, x2, x3, ad, zero512, m4_512, bit3_512, abs_lut, b0, b1, b2, b3);
        }
        float y0, y1;
        if (ngrp * 8 == nb) {
            y0 = butterfly_x4(a0, a1, a2, a3);
            y1 = butterfly_x4(b0, b1, b2, b3);
        } else {
            const __m256i m4_256 = _mm256_set1_epi8(0x0F), bit3_256 = _mm256_set1_epi8(0x08);
            const __m256i lut_256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kAbsIq4nl16)));
            for (int rot = ngrp & 3; rot < 4 && rot > 0; ++rot) {
                const __m256 ta = a0; a0 = a1; a1 = a2; a2 = a3; a3 = ta;
                const __m256 tb = b0; b0 = b1; b1 = b2; b2 = b3; b3 = tb;
            }
            alignas(32) float l0[32], l1[32];
            _mm256_store_ps(l0 + 0, a0); _mm256_store_ps(l0 + 8, a1); _mm256_store_ps(l0 + 16, a2); _mm256_store_ps(l0 + 24, a3);
            _mm256_store_ps(l1 + 0, b0); _mm256_store_ps(l1 + 8, b1); _mm256_store_ps(l1 + 16, b2); _mm256_store_ps(l1 + 24, b3);
            for (int b = ngrp * 8; b < nb; ++b) {
                const std::uint8_t* p0 = row0 + static_cast<std::size_t>(b) * 18;
                const std::uint8_t* p1 = row1 + static_cast<std::size_t>(b) * 18;
                const int s0 = iq4_nl_tail_dot_vnni(p0, aq + 32 * b, m4_256, bit3_256, lut_256);
                const int s1 = iq4_nl_tail_dot_vnni(p1, aq + 32 * b, m4_256, bit3_256, lut_256);
                l0[b & 31] = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(static_cast<float>(s0)), _mm_set_ss(h2f(rd16(p0)) * ad_buf[b]), _mm_set_ss(l0[b & 31])));
                l1[b & 31] = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(static_cast<float>(s1)), _mm_set_ss(h2f(rd16(p1)) * ad_buf[b]), _mm_set_ss(l1[b & 31])));
            }
            y0 = butterfly_x4(_mm256_load_ps(l0), _mm256_load_ps(l0 + 8), _mm256_load_ps(l0 + 16), _mm256_load_ps(l0 + 24));
            y1 = butterfly_x4(_mm256_load_ps(l1), _mm256_load_ps(l1 + 8), _mm256_load_ps(l1 + 16), _mm256_load_ps(l1 + 24));
        }
        VNNI_LOOP_STORE(out0, out1, y0, y1)
}

template <bool FusedGU>
FUSED_VNNI_ATTR FUSED_NOINLINE void run_q8_0(const std::uint8_t* w0, std::size_t rb0,
                                             const std::uint8_t* w1, std::size_t rb1,
                                             int nb, int r0, int r1,
                                             const std::int8_t* aq, const float* ad_buf,
                                             float* out0, float* out1) noexcept {
    const int ngrp = nb / 8;
    const __m512i zero512 = _mm512_setzero_si512();
    VNNI_LOOP_BEGIN(w0, rb0, w1, rb1, r0, r1)
        for (int g = 0; g < ngrp; ++g) {
            const std::size_t off = static_cast<std::size_t>(g) * 272;
            pf_t0(row0 + off + 512, end0); pf_t0(row1 + off + 512, end1);
            const std::int8_t* qsb = aq + 256 * g;
            const __m512i x0 = _mm512_load_si512(qsb + 0), x1 = _mm512_load_si512(qsb + 64);
            const __m512i x2 = _mm512_load_si512(qsb + 128), x3 = _mm512_load_si512(qsb + 192);
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * g);
            sb_q8_0(row0 + off, x0, x1, x2, x3, ad, zero512, a0, a1, a2, a3);
            sb_q8_0(row1 + off, x0, x1, x2, x3, ad, zero512, b0, b1, b2, b3);
        }
        float y0, y1;
        if (ngrp * 8 == nb) {
            y0 = butterfly_x4(a0, a1, a2, a3);
            y1 = butterfly_x4(b0, b1, b2, b3);
        } else {
            const __m256i zero256 = _mm256_setzero_si256();
            if (ngrp & 1) {
                const __m256 ta0 = a0, ta1 = a1; a0 = a2; a1 = a3; a2 = ta0; a3 = ta1;
                const __m256 tb0 = b0, tb1 = b1; b0 = b2; b1 = b3; b2 = tb0; b3 = tb1;
            }
            alignas(32) float l0[32], l1[32];
            _mm256_store_ps(l0 + 0, a0); _mm256_store_ps(l0 + 8, a1); _mm256_store_ps(l0 + 16, a2); _mm256_store_ps(l0 + 24, a3);
            _mm256_store_ps(l1 + 0, b0); _mm256_store_ps(l1 + 8, b1); _mm256_store_ps(l1 + 16, b2); _mm256_store_ps(l1 + 24, b3);
            for (int b = ngrp * 8; b < nb; ++b) {
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(aq + 32 * b));
                const std::uint8_t* p0 = row0 + static_cast<std::size_t>(b) * 34;
                const std::uint8_t* p1 = row1 + static_cast<std::size_t>(b) * 34;
                const __m256i u0 = load256(p0 + 2), u1 = load256(p1 + 2);
                const __m256i d0 = _mm256_dpbusd_epi32(zero256, _mm256_abs_epi8(u0), _mm256_mask_sub_epi8(xv, _mm256_movepi8_mask(u0), zero256, xv));
                const __m256i d1 = _mm256_dpbusd_epi32(zero256, _mm256_abs_epi8(u1), _mm256_mask_sub_epi8(xv, _mm256_movepi8_mask(u1), zero256, xv));
                const float dd0 = h2f(rd16(p0)) * ad_buf[b], dd1 = h2f(rd16(p1)) * ad_buf[b];
                const int s0[2] = {hsum4_128(_mm256_castsi256_si128(d0)), hsum4_128(_mm256_extracti128_si256(d0, 1))};
                const int s1[2] = {hsum4_128(_mm256_castsi256_si128(d1)), hsum4_128(_mm256_extracti128_si256(d1, 1))};
                for (int part = 0; part < 2; ++part) {
                    const int idx = 2 * (b & 15) + part;
                    l0[idx] = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(static_cast<float>(s0[part])), _mm_set_ss(dd0), _mm_set_ss(l0[idx])));
                    l1[idx] = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(static_cast<float>(s1[part])), _mm_set_ss(dd1), _mm_set_ss(l1[idx])));
                }
            }
            y0 = butterfly_x4(_mm256_load_ps(l0), _mm256_load_ps(l0 + 8), _mm256_load_ps(l0 + 16), _mm256_load_ps(l0 + 24));
            y1 = butterfly_x4(_mm256_load_ps(l1), _mm256_load_ps(l1 + 8), _mm256_load_ps(l1 + 16), _mm256_load_ps(l1 + 24));
        }
        VNNI_LOOP_STORE(out0, out1, y0, y1)
}

#undef VNNI_LOOP_BEGIN
#undef VNNI_LOOP_STORE

template <bool FusedGU>
FUSED_VNNI_ATTR FUSED_INLINE void dispatch_run_vnni(int type, const std::uint8_t* w0, std::size_t rb0,
                                                    const std::uint8_t* w1, std::size_t rb1,
                                                    std::int64_t k, int r0, int r1,
                                                    const SharedActPack& ap, float* out0, float* out1) noexcept {
    const int nsb = static_cast<int>(k / 256), nb32 = static_cast<int>(k / 32);
    switch (type) {
        case rows::kTypeIQ2_XXS: run_iq2_xxs<FusedGU>(w0, rb0, w1, rb1, nsb, r0, r1, ap.q[0], ap.d[0], out0, out1); return;
        case rows::kTypeIQ2_S:   run_iq2_s<FusedGU>(w0, rb0, w1, rb1, nsb, r0, r1, ap.q[0], ap.d[0], out0, out1); return;
        case rows::kTypeQ2_K:    run_q2_k<FusedGU>(w0, rb0, w1, rb1, nsb, r0, r1, ap.q[0], ap.d[0], ap.qsum0[0], ap.qsum1[0], out0, out1); return;
        case rows::kTypeQ3_K:    run_q3_k<FusedGU>(w0, rb0, w1, rb1, nsb, r0, r1, ap.q[0], ap.d[0], ap.qsum0[0], ap.qsum1[0], out0, out1); return;
        case rows::kTypeIQ3_XXS: run_iq3_xxs<FusedGU>(w0, rb0, w1, rb1, nsb, r0, r1, ap.q[0], ap.d[0], out0, out1); return;
        case rows::kTypeIQ3_S:   run_iq3_s<FusedGU>(w0, rb0, w1, rb1, nsb, r0, r1, ap.q[0], ap.d[0], out0, out1); return;
        case rows::kTypeQ4_K:    run_q4_k<FusedGU>(w0, rb0, w1, rb1, nsb, r0, r1, ap.q[0], ap.d[0], ap.s[0], out0, out1); return;
        case rows::kTypeQ5_K:    run_q5_k<FusedGU>(w0, rb0, w1, rb1, nsb, r0, r1, ap.q[0], ap.d[0], ap.s[0], out0, out1); return;
        case rows::kTypeQ6_K:    run_q6_k<FusedGU>(w0, rb0, w1, rb1, nsb, r0, r1, ap.q[0], ap.d[0], out0, out1); return;
        case rows::kTypeIQ4_XS:  run_iq4_xs<FusedGU>(w0, rb0, w1, rb1, nsb, r0, r1, ap.q[0], ap.d[0], out0, out1); return;
        case rows::kTypeIQ4_NL:  run_iq4_nl<FusedGU>(w0, rb0, w1, rb1, nb32, r0, r1, ap.q[0], ap.d[0], out0, out1); return;
        case rows::kTypeQ8_0:    run_q8_0<FusedGU>(w0, rb0, w1, rb1, nb32, r0, r1, ap.q[0], ap.d[0], out0, out1); return;
        default: return;
    }
}

FUSED_VNNI_ATTR FUSED_NOINLINE void iq4_nl_rows_gen_vnni(const std::uint8_t* w, std::size_t rb, std::int64_t k,
                                                         const void* const* act, int t0, int nn, int r0, int r1,
                                                         float* const* out, const SharedActPack& ap) noexcept {
    const int nb = static_cast<int>(k / 32), ngrp = nb / 8;
    const __m512i zero512 = _mm512_setzero_si512(), m4_512 = _mm512_set1_epi8(0x0F), bit3_512 = _mm512_set1_epi8(0x08);
    const __m512i abs_lut = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kAbsIq4nl16)));
    const __m256i m4_256 = _mm256_set1_epi8(0x0F), bit3_256 = _mm256_set1_epi8(0x08);
    const __m256i lut_256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kAbsIq4nl16)));
    for (int r = r0; r < r1; ++r) {
        __m256 acc[rows::kMaxTokens][4];
        for (int t = 0; t < nn; ++t)
            for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
        const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
        for (int g = 0; g < ngrp; ++g) {
            const std::uint8_t* blk0 = row + static_cast<std::size_t>(g) * 144;
            const __m256 dv = load_d8_stride18(blk0);
            __m512i ax[4]; __mmask64 neg[4];
            for (int p = 0; p < 4; ++p) {
                const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + (2 * p) * 18 + 2));
                const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + (2 * p + 1) * 18 + 2));
                const __m256i n0 = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), _mm_srli_epi16(b0, 4), 1);
                const __m256i n1 = _mm256_inserti128_si256(_mm256_castsi128_si256(b1), _mm_srli_epi16(b1, 4), 1);
                const __m512i nib = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1), m4_512);
                ax[p] = _mm512_shuffle_epi8(abs_lut, nib);
                neg[p] = _mm512_testn_epi8_mask(nib, bit3_512);
            }
            const int sbl = g & 3;
            for (int t = 0; t < nn; ++t) {
                __m512i dp[4]; __m256 ad;
                if (ap.cached) {
                    const std::int8_t* qsb = ap.q[t] + 256 * g;
                    for (int p = 0; p < 4; ++p) {
                        const __m512i xv = _mm512_load_si512(qsb + 64 * p);
                        dp[p] = _mm512_dpbusd_epi32(zero512, ax[p], _mm512_mask_sub_epi8(xv, neg[p], zero512, xv));
                    }
                    ad = _mm256_load_ps(ap.d[t] + 8 * g);
                } else {
                    const ActBlock* a = ab(act[t0 + t]) + 8 * g;
                    for (int p = 0; p < 4; ++p) {
                        const __m512i xv = _mm512_inserti64x4(_mm512_castsi256_si512(load256(a[2 * p].q)), load256(a[2 * p + 1].q), 1);
                        dp[p] = _mm512_dpbusd_epi32(zero512, ax[p], _mm512_mask_sub_epi8(xv, neg[p], zero512, xv));
                    }
                    ad = _mm256_setr_ps(a[0].d, a[1].d, a[2].d, a[3].d, a[4].d, a[5].d, a[6].d, a[7].d);
                }
                acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum4_512_merge8(dp[0], dp[1], dp[2], dp[3])),
                                              _mm256_mul_ps(dv, ad), acc[t][sbl]);
            }
        }
        if (ngrp * 8 == nb) {
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        } else {
            for (int t = 0; t < nn; ++t) {
                alignas(32) float lane[32];
                for (int i = 0; i < 4; ++i) _mm256_store_ps(lane + 8 * i, acc[t][i]);
                for (int b = ngrp * 8; b < nb; ++b) {
                    const std::uint8_t* blk = row + static_cast<std::size_t>(b) * 18;
                    const ActBlock& a = ab(act[t0 + t])[b];
                    const int s = iq4_nl_tail_dot_vnni(blk, a.q, m4_256, bit3_256, lut_256);
                    lane[b & 31] = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(static_cast<float>(s)), _mm_set_ss(h2f(rd16(blk)) * a.d), _mm_set_ss(lane[b & 31])));
                }
                out[t0 + t][r] = butterfly_x4(_mm256_load_ps(lane), _mm256_load_ps(lane + 8), _mm256_load_ps(lane + 16), _mm256_load_ps(lane + 24));
            }
        }
    }
}

FUSED_VNNI_ATTR void dot_rows_vnni_dispatch(int type, const std::uint8_t* w, std::size_t rb, std::int64_t k,
                                            const void* const* act, int nt, int r0, int r1, float* const* out) noexcept {
    if (r1 <= r0 || nt <= 0) return;
    const int n32 = static_cast<int>(k / 32);
    if (type == rows::kTypeIQ4_NL) dispatch_stats().iq4_nl_simd_hits.fetch_add(1, std::memory_order_relaxed);
    if (nt == 1 && n32 <= kActCacheBlocks && has_fused_simd(type)) {
        SharedActPack ap;
        fill_act_pack(ap, act, 0, 1, n32, type_needs_act_s(type), type_needs_qsum(type));
        dispatch_run_vnni<false>(type, w, rb, nullptr, 0, k, r0, r1, ap, out[0], nullptr);
        return;
    }
    if (type == rows::kTypeIQ4_NL) {
        SharedActPack ap;
        for (int t0 = 0; t0 < nt; t0 += rows::kMaxTokens) {
            const int nn = imin(rows::kMaxTokens, nt - t0);
            fill_act_pack(ap, act, t0, nn, n32, false, false);
            if (nn == 1 && ap.cached) dispatch_run_vnni<false>(type, w, rb, nullptr, 0, k, r0, r1, ap, out[t0], nullptr);
            else iq4_nl_rows_gen_vnni(w, rb, k, act, t0, nn, r0, r1, out, ap);
        }
        return;
    }
    const rows::DotRowsFn fn = rows::vnni_kernels().for_type(type);
    if (fn) fn(w, rb, k, act, nt, r0, r1, out);
}

FUSED_VNNI_ATTR void fused_gu_vnni_dispatch(int gate_type, const std::uint8_t* gate_w, std::size_t gate_rb,
                                            int up_type, const std::uint8_t* up_w, std::size_t up_rb,
                                            std::int64_t k, float swiglu_clamp,
                                            const void* const* act, int nt, int r0, int r1,
                                            void* const* hq_out, float* const* ff_out) noexcept {
    const int n32 = static_cast<int>(k / 32);
    const bool same_fused = (gate_type == up_type) && has_fused_simd(gate_type);
    const bool need_s = type_needs_act_s(gate_type) || type_needs_act_s(up_type);
    const bool need_qsum = type_needs_qsum(gate_type) || type_needs_qsum(up_type);
    if (gate_type == rows::kTypeIQ4_NL || up_type == rows::kTypeIQ4_NL) {
        dispatch_stats().iq4_nl_simd_hits.fetch_add(1, std::memory_order_relaxed);
    }
    SharedActPack ap;
    alignas(32) float g_tile[rows::kMaxTokens][kTileRows];
    alignas(32) float u_tile[rows::kMaxTokens][kTileRows];
    std::uint64_t swiglu_blocks = 0;

    for (int t0 = 0; t0 < nt; t0 += rows::kMaxTokens) {
        const int nn = imin(rows::kMaxTokens, nt - t0);
        // D8: Route multi-token (shared draft-row) CPU experts through the fast 1-token tile-hoisted
        // VNNI fused SIMD kernel (looping per token) instead of slow multi-token fallback!
        if (n32 <= kActCacheBlocks && has_fused_simd(gate_type) && has_fused_simd(up_type)) {
            for (int t = 0; t < nn; ++t) {
                fill_act_pack(ap, act, t0 + t, 1, n32, need_s, need_qsum);
                for (int rb0 = r0; rb0 < r1; rb0 += kTileRows) {
                    const int rb1 = imin(rb0 + kTileRows, r1);
                    const int cnt = rb1 - rb0;
                    const std::uint8_t* gw = gate_w + static_cast<std::size_t>(rb0) * gate_rb;
                    const std::uint8_t* uw = up_w   + static_cast<std::size_t>(rb0) * up_rb;
                    if (same_fused) {
                        dispatch_run_vnni<true>(gate_type, gw, gate_rb, uw, up_rb, k, 0, cnt, ap, g_tile[0], u_tile[0]);
                    } else {
                        dispatch_run_vnni<false>(gate_type, gw, gate_rb, nullptr, 0, k, 0, cnt, ap, g_tile[0], nullptr);
                        dispatch_run_vnni<false>(up_type,   uw, up_rb,   nullptr, 0, k, 0, cnt, ap, u_tile[0], nullptr);
                    }
                    float* fdst = (ff_out && ff_out[t0 + t]) ? (ff_out[t0 + t] + rb0) : nullptr;
                    if (cnt == kTileRows) {
                        ActBlock* hdst = (hq_out && hq_out[t0 + t] && (rb0 & 31) == 0)
                                             ? (static_cast<ActBlock*>(hq_out[t0 + t]) + (rb0 / 32)) : nullptr;
                        avx2_ns::swiglu_quant_tile32_avx2(g_tile[0], u_tile[0], swiglu_clamp, hdst, fdst);
                        ++swiglu_blocks;
                    } else if (fdst) {
                        avx2_ns::swiglu_partial_avx2(g_tile[0], u_tile[0], cnt, swiglu_clamp, fdst);
                    }
                }
            }
        } else {
            float *gp[rows::kMaxTokens], *up[rows::kMaxTokens];
            for (int rb0 = r0; rb0 < r1; rb0 += kTileRows) {
                const int rb1 = imin(rb0 + kTileRows, r1);
                const int cnt = rb1 - rb0;
                for (int t = 0; t < nn; ++t) { gp[t] = g_tile[t]; up[t] = u_tile[t]; }
                dot_rows_vnni_dispatch(gate_type, gate_w + static_cast<std::size_t>(rb0) * gate_rb, gate_rb, k, act + t0, nn, 0, cnt, gp);
                dot_rows_vnni_dispatch(up_type,   up_w   + static_cast<std::size_t>(rb0) * up_rb,   up_rb,   k, act + t0, nn, 0, cnt, up);
                for (int t = 0; t < nn; ++t) {
                    float* fdst = (ff_out && ff_out[t0 + t]) ? (ff_out[t0 + t] + rb0) : nullptr;
                    if (cnt == kTileRows) {
                        ActBlock* hdst = (hq_out && hq_out[t0 + t] && (rb0 & 31) == 0)
                                             ? (static_cast<ActBlock*>(hq_out[t0 + t]) + (rb0 / 32)) : nullptr;
                        avx2_ns::swiglu_quant_tile32_avx2(g_tile[t], u_tile[t], swiglu_clamp, hdst, fdst);
                        ++swiglu_blocks;
                    } else if (fdst) {
                        avx2_ns::swiglu_partial_avx2(g_tile[t], u_tile[t], cnt, swiglu_clamp, fdst);
                    }
                }
            }
        }
    }
    if (swiglu_blocks > 0) dispatch_stats().simd_swiglu_blocks.fetch_add(swiglu_blocks, std::memory_order_relaxed);
}

}  // namespace vnni_ns
#endif  // !STRATA_FUSED_AVXVNNI_TU

#endif  // STRATA_FUSED_X86

#if !defined(STRATA_FUSED_AVXVNNI_TU)
void fused_gu_scalar_dispatch(int gate_type, const std::uint8_t* gate_w, std::size_t gate_rb,
                              int up_type, const std::uint8_t* up_w, std::size_t up_rb,
                              std::int64_t k, float swiglu_clamp,
                              const void* const* act, int nt, int r0, int r1,
                              void* const* hq_out, float* const* ff_out) noexcept {
    const rows::DotRowsFn gfn = rows::scalar_kernels().for_type(gate_type);
    const rows::DotRowsFn ufn = rows::scalar_kernels().for_type(up_type);
    if (!gfn || !ufn) return;
    alignas(16) float g_tile[rows::kMaxTokens][kTileRows];
    alignas(16) float u_tile[rows::kMaxTokens][kTileRows];
    float *gp[rows::kMaxTokens], *up[rows::kMaxTokens];
    for (int t0 = 0; t0 < nt; t0 += rows::kMaxTokens) {
        const int nn = imin(rows::kMaxTokens, nt - t0);
        for (int rb0 = r0; rb0 < r1; rb0 += kTileRows) {
            const int rb1 = imin(rb0 + kTileRows, r1);
            const int cnt = rb1 - rb0;
            for (int t = 0; t < nn; ++t) { gp[t] = g_tile[t]; up[t] = u_tile[t]; }
            gfn(gate_w + static_cast<std::size_t>(rb0) * gate_rb, gate_rb, k, act + t0, nn, 0, cnt, gp);
            ufn(up_w   + static_cast<std::size_t>(rb0) * up_rb,   up_rb,   k, act + t0, nn, 0, cnt, up);
            for (int t = 0; t < nn; ++t) {
                float* fdst = (ff_out && ff_out[t0 + t]) ? (ff_out[t0 + t] + rb0) : nullptr;
                if (cnt == kTileRows) {
                    ActBlock* hdst = (hq_out && hq_out[t0 + t] && (rb0 & 31) == 0)
                                         ? (static_cast<ActBlock*>(hq_out[t0 + t]) + (rb0 / 32)) : nullptr;
                    swiglu_quant_tile32_scalar(g_tile[t], u_tile[t], swiglu_clamp, hdst, fdst);
                } else if (fdst) {
                    for (int i = 0; i < cnt; ++i) fdst[i] = swiglu_scalar(g_tile[t][i], u_tile[t][i], swiglu_clamp);
                }
            }
        }
    }
}

}  // namespace

// ============================================================================================================
// Public Entry Points
// ============================================================================================================

void iq4_nl_rows_avx2(const std::uint8_t* w, std::size_t rb, std::int64_t k,
                      const void* const* act, int nt, int r0, int r1, float* const* out) {
#if STRATA_FUSED_X86
    if (rows::available(rows::Tier::Avx2)) {
        avx2_ns::dot_rows_avx2_dispatch(rows::kTypeIQ4_NL, w, rb, k, act, nt, r0, r1, out);
        return;
    }
#endif
    rows::scalar_kernels().for_type(rows::kTypeIQ4_NL)(w, rb, k, act, nt, r0, r1, out);
}

void iq4_nl_rows_vnni(const std::uint8_t* w, std::size_t rb, std::int64_t k,
                      const void* const* act, int nt, int r0, int r1, float* const* out) {
#if STRATA_FUSED_X86
    if (rows::available(rows::Tier::Vnni)) {
        vnni_ns::dot_rows_vnni_dispatch(rows::kTypeIQ4_NL, w, rb, k, act, nt, r0, r1, out);
        return;
    }
    if (rows::available(rows::Tier::Avx2)) {
        avx2_ns::dot_rows_avx2_dispatch(rows::kTypeIQ4_NL, w, rb, k, act, nt, r0, r1, out);
        return;
    }
#endif
    rows::scalar_kernels().for_type(rows::kTypeIQ4_NL)(w, rb, k, act, nt, r0, r1, out);
}

void iq4_nl_rows_x86(const std::uint8_t* w, std::size_t rb, std::int64_t k,
                     const void* const* act, int nt, int r0, int r1, float* const* out) {
#if STRATA_FUSED_X86
    const rows::Tier tier = active_tier();
    if (tier == rows::Tier::Vnni) {
        vnni_ns::dot_rows_vnni_dispatch(rows::kTypeIQ4_NL, w, rb, k, act, nt, r0, r1, out);
        return;
    }
#if defined(STRATA_OWN_ROWS_AVXVNNI)
    if (tier == rows::Tier::AvxVnni) {
        avxvnni_detail::dot_rows_avxvnni_dispatch(rows::kTypeIQ4_NL, w, rb, k, act, nt, r0, r1, out);
        return;
    }
#endif
    if (tier == rows::Tier::Avx2) {
        avx2_ns::dot_rows_avx2_dispatch(rows::kTypeIQ4_NL, w, rb, k, act, nt, r0, r1, out);
        return;
    }
#endif
    rows::scalar_kernels().for_type(rows::kTypeIQ4_NL)(w, rb, k, act, nt, r0, r1, out);
}

void dot_rows_v2(int type, const std::uint8_t* w, std::size_t rb, std::int64_t k,
                 const void* const* act, int nt, int r0, int r1, float* const* out,
                 int tier_override) {
    if (r1 <= r0 || nt <= 0) return;
    const rows::Tier tier = resolve_tier(tier_override);
    (void)tier;
#if STRATA_FUSED_X86
    if (tier == rows::Tier::Vnni) { vnni_ns::dot_rows_vnni_dispatch(type, w, rb, k, act, nt, r0, r1, out); return; }
#if defined(STRATA_OWN_ROWS_AVXVNNI)
    if (tier == rows::Tier::AvxVnni) { avxvnni_detail::dot_rows_avxvnni_dispatch(type, w, rb, k, act, nt, r0, r1, out); return; }
#endif
    if (tier == rows::Tier::Avx2) { avx2_ns::dot_rows_avx2_dispatch(type, w, rb, k, act, nt, r0, r1, out); return; }
#endif
    const rows::DotRowsFn fn = rows::scalar_kernels().for_type(type);
    if (fn) fn(w, rb, k, act, nt, r0, r1, out);
}

void swiglu_quant_tile32(const float g[32], const float u[32], float clamp,
                         ActBlock* hq_out, float* h_opt, int tier_override) {
    const rows::Tier tier = resolve_tier(tier_override);
    (void)tier;
#if STRATA_FUSED_X86
    if (tier == rows::Tier::Vnni || tier == rows::Tier::AvxVnni || tier == rows::Tier::Avx2) {
        avx2_ns::swiglu_quant_tile32_avx2(g, u, clamp, hq_out, h_opt);
        dispatch_stats().simd_swiglu_blocks.fetch_add(1, std::memory_order_relaxed);
        return;
    }
#endif
    swiglu_quant_tile32_scalar(g, u, clamp, hq_out, h_opt);
}

void fused_gu_swiglu_rows(int gate_type, const std::uint8_t* gate_w, std::size_t gate_rb,
                          int up_type, const std::uint8_t* up_w, std::size_t up_rb,
                          std::int64_t k, float swiglu_clamp,
                          const void* const* act, int nt, int r0, int r1,
                          float* const* ff_out, int tier_override) {
    if (r1 <= r0 || nt <= 0) return;
    dispatch_stats().fused_gu_calls.fetch_add(1, std::memory_order_relaxed);
    const rows::Tier tier = resolve_tier(tier_override);
    (void)tier;
#if STRATA_FUSED_X86
    if (tier == rows::Tier::Vnni) {
        dispatch_stats().fused_gu_vnni_hits.fetch_add(1, std::memory_order_relaxed);
        vnni_ns::fused_gu_vnni_dispatch(gate_type, gate_w, gate_rb, up_type, up_w, up_rb,
                                        k, swiglu_clamp, act, nt, r0, r1, nullptr, ff_out);
        return;
    }
#if defined(STRATA_OWN_ROWS_AVXVNNI)
    if (tier == rows::Tier::AvxVnni) {
        // Count 256-bit SIMD hits (AVX2 + AVX-VNNI) under fused_gu_avx2_hits for telemetry compatibility.
        dispatch_stats().fused_gu_avx2_hits.fetch_add(1, std::memory_order_relaxed);
        avxvnni_detail::fused_gu_avxvnni_dispatch(gate_type, gate_w, gate_rb, up_type, up_w, up_rb,
                                                  k, swiglu_clamp, act, nt, r0, r1, nullptr, ff_out);
        return;
    }
#endif
    if (tier == rows::Tier::Avx2) {
        dispatch_stats().fused_gu_avx2_hits.fetch_add(1, std::memory_order_relaxed);
        avx2_ns::fused_gu_avx2_dispatch(gate_type, gate_w, gate_rb, up_type, up_w, up_rb,
                                        k, swiglu_clamp, act, nt, r0, r1, nullptr, ff_out);
        return;
    }
#endif
    dispatch_stats().fused_gu_scalar_hits.fetch_add(1, std::memory_order_relaxed);
    fused_gu_scalar_dispatch(gate_type, gate_w, gate_rb, up_type, up_w, up_rb,
                             k, swiglu_clamp, act, nt, r0, r1, nullptr, ff_out);
}

void fused_gu_swiglu_quant_rows(int gate_type, const std::uint8_t* gate_w, std::size_t gate_rb,
                                int up_type, const std::uint8_t* up_w, std::size_t up_rb,
                                std::int64_t k, float swiglu_clamp,
                                const void* const* act, int nt, int r0, int r1,
                                void* const* hq_out, float* const* ff_out_opt,
                                int tier_override) {
    if (r1 <= r0 || nt <= 0) return;
    dispatch_stats().fused_gu_quant_calls.fetch_add(1, std::memory_order_relaxed);
    const rows::Tier tier = resolve_tier(tier_override);
    (void)tier;
#if STRATA_FUSED_X86
    if (tier == rows::Tier::Vnni) {
        dispatch_stats().fused_gu_vnni_hits.fetch_add(1, std::memory_order_relaxed);
        vnni_ns::fused_gu_vnni_dispatch(gate_type, gate_w, gate_rb, up_type, up_w, up_rb,
                                        k, swiglu_clamp, act, nt, r0, r1, hq_out, ff_out_opt);
        return;
    }
#if defined(STRATA_OWN_ROWS_AVXVNNI)
    if (tier == rows::Tier::AvxVnni) {
        dispatch_stats().fused_gu_avx2_hits.fetch_add(1, std::memory_order_relaxed);
        avxvnni_detail::fused_gu_avxvnni_dispatch(gate_type, gate_w, gate_rb, up_type, up_w, up_rb,
                                                  k, swiglu_clamp, act, nt, r0, r1, hq_out, ff_out_opt);
        return;
    }
#endif
    if (tier == rows::Tier::Avx2) {
        dispatch_stats().fused_gu_avx2_hits.fetch_add(1, std::memory_order_relaxed);
        avx2_ns::fused_gu_avx2_dispatch(gate_type, gate_w, gate_rb, up_type, up_w, up_rb,
                                        k, swiglu_clamp, act, nt, r0, r1, hq_out, ff_out_opt);
        return;
    }
#endif
    dispatch_stats().fused_gu_scalar_hits.fetch_add(1, std::memory_order_relaxed);
    fused_gu_scalar_dispatch(gate_type, gate_w, gate_rb, up_type, up_w, up_rb,
                             k, swiglu_clamp, act, nt, r0, r1, hq_out, ff_out_opt);
}

void fused_down_rows(int down_type, const std::uint8_t* down_w, std::size_t down_rb,
                     std::int64_t ff, const void* const* hq, int nt, int r0, int r1,
                     float* const* out, int tier_override) {
    if (r1 <= r0 || nt <= 0) return;
    dispatch_stats().fused_down_calls.fetch_add(1, std::memory_order_relaxed);
    dot_rows_v2(down_type, down_w, down_rb, ff, hq, nt, r0, r1, out, tier_override);
}

void fused_expert_eval(int gate_type, const std::uint8_t* gate_w, std::size_t gate_rb,
                       int up_type, const std::uint8_t* up_w, std::size_t up_rb,
                       int down_type, const std::uint8_t* down_w, std::size_t down_rb,
                       std::int64_t dim, std::int64_t ff, float swiglu_clamp,
                       const void* const* act_in, int nt, float* const* out,
                       int tier_override) {
    if (dim <= 0 || ff <= 0 || nt <= 0) return;
    dispatch_stats().expert_eval_calls.fetch_add(1, std::memory_order_relaxed);
    const int ff_blocks = static_cast<int>(ff / 32);
    if (nt == 1 && ff_blocks <= 128) {
        alignas(64) ActBlock hq_buf[128];
        void* hp = hq_buf;
        const void* hcp = hq_buf;
        fused_gu_swiglu_quant_rows(gate_type, gate_w, gate_rb, up_type, up_w, up_rb,
                                   dim, swiglu_clamp, act_in, 1, 0, static_cast<int>(ff),
                                   &hp, nullptr, tier_override);
        fused_down_rows(down_type, down_w, down_rb, ff, &hcp, 1, 0, static_cast<int>(dim),
                        out, tier_override);
        return;
    }
    constexpr int kMaxFfBlocks = 256;
    if (ff_blocks <= kMaxFfBlocks) {
        alignas(64) ActBlock hq_buf[rows::kMaxTokens][kMaxFfBlocks];
        void* hq_ptrs[rows::kMaxTokens];
        const void* hq_cptrs[rows::kMaxTokens];
        for (int t0 = 0; t0 < nt; t0 += rows::kMaxTokens) {
            const int nn = imin(rows::kMaxTokens, nt - t0);
            for (int t = 0; t < nn; ++t) { hq_ptrs[t] = hq_buf[t]; hq_cptrs[t] = hq_buf[t]; }
            fused_gu_swiglu_quant_rows(gate_type, gate_w, gate_rb, up_type, up_w, up_rb,
                                       dim, swiglu_clamp, act_in + t0, nn, 0, static_cast<int>(ff),
                                       hq_ptrs, nullptr, tier_override);
            fused_down_rows(down_type, down_w, down_rb, ff, hq_cptrs, nn, 0, static_cast<int>(dim),
                            out + t0, tier_override);
        }
    } else {
        const std::size_t row_hq_blocks = static_cast<std::size_t>(ff_blocks);
        for (int t = 0; t < nt; ++t) {
            auto* hq = new ActBlock[row_hq_blocks];
            void* hp = hq; const void* hcp = hq;
            fused_gu_swiglu_quant_rows(gate_type, gate_w, gate_rb, up_type, up_w, up_rb,
                                       dim, swiglu_clamp, act_in + t, 1, 0, static_cast<int>(ff),
                                       &hp, nullptr, tier_override);
            fused_down_rows(down_type, down_w, down_rb, ff, &hcp, 1, 0, static_cast<int>(dim),
                            out + t, tier_override);
            delete[] hq;
        }
    }
}
#else  // STRATA_FUSED_AVXVNNI_TU
}  // namespace

namespace avxvnni_detail {
void dot_rows_avxvnni_dispatch(int type, const std::uint8_t* w, std::size_t rb, std::int64_t k,
                               const void* const* act, int nt, int r0, int r1, float* const* out) noexcept {
#if STRATA_FUSED_X86
    avx2_ns::dot_rows_avx2_dispatch(type, w, rb, k, act, nt, r0, r1, out);
#else
    (void)type; (void)w; (void)rb; (void)k; (void)act; (void)nt; (void)r0; (void)r1; (void)out;
#endif
}

void fused_gu_avxvnni_dispatch(int gate_type, const std::uint8_t* gate_w, std::size_t gate_rb,
                               int up_type, const std::uint8_t* up_w, std::size_t up_rb,
                               std::int64_t k, float swiglu_clamp,
                               const void* const* act, int nt, int r0, int r1,
                               void* const* hq_out, float* const* ff_out) noexcept {
#if STRATA_FUSED_X86
    avx2_ns::fused_gu_avx2_dispatch(gate_type, gate_w, gate_rb, up_type, up_w, up_rb,
                                    k, swiglu_clamp, act, nt, r0, r1, hq_out, ff_out);
#else
    (void)gate_type; (void)gate_w; (void)gate_rb; (void)up_type; (void)up_w; (void)up_rb;
    (void)k; (void)swiglu_clamp; (void)act; (void)nt; (void)r0; (void)r1; (void)hq_out; (void)ff_out;
#endif
}
}  // namespace avxvnni_detail
#endif  // !STRATA_FUSED_AVXVNNI_TU

}  // namespace strata::hy4_flash::cpu::fused_v2
