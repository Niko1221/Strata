// engine/src/glimmer/glimmer_cpu_ffn_avx2.cpp
// AVX2 + FMA + F16C cleanroom quantized dot-product & activation quantization kernels.
// STRICTLY NO AVX-512 OR AVX-VNNI INSTRUCTIONS. NO STATIC INITIALIZERS.

#include "glimmer_cpu_ffn.hpp"
#include "nc_iq_tables.hpp"

#if defined(__AVX2__)

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::glimmer::detail {
namespace {

using strata::nemochonk::iq::iq1s_grid;
using strata::nemochonk::iq::iq2s_grid;
using strata::nemochonk::iq::iq2xs_grid;
using strata::nemochonk::iq::iq2xxs_grid;
using strata::nemochonk::iq::iq3s_grid;
using strata::nemochonk::iq::iq3xxs_grid;
using strata::nemochonk::iq::kmask_iq2xs;
using strata::nemochonk::iq::ksigns_iq2xs;
using strata::nemochonk::iq::kvalues_iq4nl;
using strata::nemochonk::iq::kvalues_mxfp4x2;

constexpr float kIq1Delta = 0.125f;

inline float fp16_to_f32_fast(uint16_t h) noexcept {
#if defined(__F16C__)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
            const float v = static_cast<float>(mant) * (1.0f / static_cast<float>(1u << 24));
            return (h & 0x8000u) ? -v : v;
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
#endif
}

inline float load_fp16(const uint8_t* p) noexcept {
    uint16_t h = 0;
    std::memcpy(&h, p, 2);
    return fp16_to_f32_fast(h);
}

inline uint16_t load_u16(const uint8_t* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, 2);
    return v;
}

inline uint32_t load_u32(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

inline float e8m0_half_to_f32(uint8_t e) noexcept {
    const uint32_t bits = (e < 2) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1) << 23);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline float ue4m3_half_to_f32(uint8_t x) noexcept {
    if (x == 0 || x == 0x7F) return 0.0f;
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    const float raw = (exp == 0) ? std::ldexp(static_cast<float>(man), -9)
                                 : std::ldexp(1.0f + static_cast<float>(man) * 0.125f, exp - 7);
    return raw * 0.5f;
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

inline float hsum_f32_avx2(__m256 v) noexcept {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

inline int32_t hsum_i32_avx2(__m256i v) noexcept {
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

inline int32_t hsum_i32_128(__m128i s) noexcept {
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

#if defined(GLIMMER_CPU_FFN_AVXVNNI_TU) && (defined(__AVXVNNI__) || defined(_MSC_VER))
#define GLIMMER_FFN_USE_AVXVNNI 1
#else
#define GLIMMER_FFN_USE_AVXVNNI 0
#endif

// 8 x int32 dot of 32 unsigned bytes x 32 signed bytes.
inline __m256i dpbusd_vec(__m256i u, __m256i s) noexcept {
#if GLIMMER_FFN_USE_AVXVNNI
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, s);
#else
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
#endif
}

// 4 x int32 dot of 16 unsigned bytes x 16 signed bytes.
inline __m128i dpbusd_vec128(__m128i u, __m128i s) noexcept {
#if GLIMMER_FFN_USE_AVXVNNI
    return _mm_dpbusd_avx_epi32(_mm_setzero_si128(), u, s);
#else
    return _mm_madd_epi16(_mm_maddubs_epi16(u, s), _mm_set1_epi16(1));
#endif
}

// acc + madd_epi16(p16, sc)
inline __m256i dpwssd_acc(__m256i acc, __m256i p16, __m256i sc) noexcept {
#if GLIMMER_FFN_USE_AVXVNNI
    return _mm256_dpwssd_avx_epi32(acc, p16, sc);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, sc));
#endif
}

// Signed int8 x int8 dot over 32 bytes -> int32 sum (safe for activations in [-127, 127]).
inline int32_t dot_i8x32_avx2(__m256i w, __m256i a) noexcept {
    const __m256i abs_w = _mm256_sign_epi8(w, w);
    const __m256i sgn_a = _mm256_sign_epi8(a, w);
    return hsum_i32_avx2(dpbusd_vec(abs_w, sgn_a));
}

// Unsigned uint8 x signed int8 dot over 32 bytes -> int32 sum (safe when u*a pairs fit in int16).
inline int32_t dot_u8_i8x32_avx2(__m256i u, __m256i a) noexcept {
    return hsum_i32_avx2(dpbusd_vec(u, a));
}

// Unsigned uint8 x signed int8 dot over 16 bytes -> int32 sum.
inline int32_t dot_u8_i8x16_sse(__m128i u, __m128i a) noexcept {
    return hsum_i32_128(dpbusd_vec128(u, a));
}

// Unpack 16 bytes of 2-bit Q2_0 values (4 elements per byte, LSB-first) into two __m256i of uint8 in [0..3].
// Returns 32 elements for low half (bytes 0..7) and high half (bytes 8..15).
inline __m256i unpack_q2_0_8bytes(const uint8_t* p8) noexcept {
    // Load 8 bytes -> replicate each byte 4 times into 32 bytes via shuffle.
    const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p8));
    const __m256i dup = _mm256_set_m128i(raw, raw);
    // Low 128 gets bytes 0..3 repeated 4x; high 128 gets bytes 4..7 repeated 4x.
    const __m256i shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
        4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
    const __m256i rep = _mm256_shuffle_epi8(dup, shuf);
    // Shift right by {0, 2, 4, 6} within each 4-byte group using 32-bit multiply/shift.
    const __m256i v0 = _mm256_and_si256(rep, _mm256_set1_epi32(0x00000003));
    const __m256i v1 = _mm256_and_si256(_mm256_srli_epi32(rep, 2), _mm256_set1_epi32(0x00000300));
    const __m256i v2 = _mm256_and_si256(_mm256_srli_epi32(rep, 4), _mm256_set1_epi32(0x00030000));
    const __m256i v3 = _mm256_and_si256(_mm256_srli_epi32(rep, 6), _mm256_set1_epi32(0x03000000));
    return _mm256_or_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v2, v3));
}

// Convert 8-bit sign mask to -1/+1 byte multiplier applied directly to 8 signed int8 activations.
inline __m128i apply_signs8(__m128i a, uint8_t sign_byte) noexcept {
    // Expand bits 0..7 of sign_byte to 0xFF (bit=1) or 0x01 (bit=0) for _mm_sign_epi8.
    const __m128i bits = _mm_set1_epi8(static_cast<char>(sign_byte));
    const __m128i mask = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, static_cast<char>(128),
                                       0, 0, 0, 0, 0, 0, 0, 0);
    const __m128i neg = _mm_cmpeq_epi8(_mm_and_si128(bits, mask), mask);
    const __m128i mult = _mm_or_si128(neg, _mm_set1_epi8(1));
    return _mm_sign_epi8(a, mult);
}

// --- Multi-token tiled dot helpers (read weight row once across NT tokens) ---
template <int NT>
inline void dot_row_f32_t(const uint8_t* w, int K, const CpuFfnActBuf& act, int t0,
                          float* out, int out_stride, int r) noexcept {
    const auto* wf = reinterpret_cast<const float*>(w);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= K; i += 8) {
        const __m256 wv = _mm256_loadu_ps(wf + i);
        for (int t = 0; t < NT; ++t) {
            const float* xt = act.f32 + static_cast<size_t>(t0 + t) * K + i;
            acc[t] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xt), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        float s = hsum_f32_avx2(acc[t]);
        const float* xt = act.f32 + static_cast<size_t>(t0 + t) * K;
        for (int j = i; j < K; ++j) s += wf[j] * xt[j];
        out[static_cast<size_t>(t) * out_stride + r] = s;
    }
}

template <int NT>
inline void dot_row_f16_t(const uint8_t* w, int K, const CpuFfnActBuf& act, int t0,
                          float* out, int out_stride, int r) noexcept {
    const auto* wh = reinterpret_cast<const uint16_t*>(w);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= K; i += 8) {
        const __m128i hw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wh + i));
        const __m256 wv = _mm256_cvtph_ps(hw);
        for (int t = 0; t < NT; ++t) {
            const float* xt = act.f32 + static_cast<size_t>(t0 + t) * K + i;
            acc[t] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xt), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        float s = hsum_f32_avx2(acc[t]);
        const float* xt = act.f32 + static_cast<size_t>(t0 + t) * K;
        for (int j = i; j < K; ++j) s += fp16_to_f32_fast(wh[j]) * xt[j];
        out[static_cast<size_t>(t) * out_stride + r] = s;
    }
}

template <int NT>
inline void dot_row_bf16_t(const uint8_t* w, int K, const CpuFfnActBuf& act, int t0,
                           float* out, int out_stride, int r) noexcept {
    const auto* wb = reinterpret_cast<const uint16_t*>(w);
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= K; i += 8) {
        const __m128i bv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb + i));
        const __m256i uv = _mm256_slli_epi32(_mm256_cvtepu16_epi32(bv), 16);
        const __m256 wv = _mm256_castsi256_ps(uv);
        for (int t = 0; t < NT; ++t) {
            const float* xt = act.f32 + static_cast<size_t>(t0 + t) * K + i;
            acc[t] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xt), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        float s = hsum_f32_avx2(acc[t]);
        const float* xt = act.f32 + static_cast<size_t>(t0 + t) * K;
        for (int j = i; j < K; ++j) {
            uint32_t u = static_cast<uint32_t>(wb[j]) << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, 4);
            s += f * xt[j];
        }
        out[static_cast<size_t>(t) * out_stride + r] = s;
    }
}

template <int NT>
inline void dot_row_q8_0_t(const uint8_t* w, int nb, const CpuFfnActBuf& act, int t0,
                           float* out, int out_stride, int r) noexcept {
    float acc[NT] = {};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w + b * 34;
        const float d = load_fp16(blk);
        const __m256i wq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 2));
        const __m256i abs_w = _mm256_sign_epi8(wq, wq);
        for (int t = 0; t < NT; ++t) {
            const ActQ8_0Block& ab = act.q80[static_cast<size_t>(t0 + t) * nb + b];
            const __m256i aq = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs));
            const int32_t isum = hsum_i32_avx2(dpbusd_vec(abs_w, _mm256_sign_epi8(aq, wq)));
            acc[t] += d * ab.d * static_cast<float>(isum);
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_q4_0_t(const uint8_t* w, int nb, const CpuFfnActBuf& act, int t0,
                           float* out, int out_stride, int r) noexcept {
    const __m128i mask4 = _mm_set1_epi8(0x0F);
    float acc[NT] = {};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w + b * 18;
        const float d = load_fp16(blk);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
        const __m128i lo = _mm_and_si128(raw, mask4);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask4);
        const __m256i wu = _mm256_set_m128i(hi, lo);
        for (int t = 0; t < NT; ++t) {
            const ActQ8_0Block& ab = act.q80[static_cast<size_t>(t0 + t) * nb + b];
            const __m256i aq = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs));
            const int32_t isum = dot_u8_i8x32_avx2(wu, aq) - 8 * ab.s;
            acc[t] += d * ab.d * static_cast<float>(isum);
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_q4_1_t(const uint8_t* w, int nb, const CpuFfnActBuf& act, int t0,
                           float* out, int out_stride, int r) noexcept {
    const __m128i mask4 = _mm_set1_epi8(0x0F);
    float acc[NT] = {};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w + b * 20;
        const float d = load_fp16(blk);
        const float m = load_fp16(blk + 2);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 4));
        const __m256i wu = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), mask4),
                                            _mm_and_si128(raw, mask4));
        for (int t = 0; t < NT; ++t) {
            const ActQ8_0Block& ab = act.q80[static_cast<size_t>(t0 + t) * nb + b];
            const __m256i aq = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs));
            const int32_t isum = dot_u8_i8x32_avx2(wu, aq);
            acc[t] += (d * static_cast<float>(isum) + m * static_cast<float>(ab.s)) * ab.d;
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_q5_0_t(const uint8_t* w, int nb, const CpuFfnActBuf& act, int t0,
                           float* out, int out_stride, int r) noexcept {
    const __m128i mask4 = _mm_set1_epi8(0x0F);
    const __m128i bit16 = _mm_set1_epi8(0x10);
    const __m128i bmask = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, static_cast<char>(128),
                                        1, 2, 4, 8, 16, 32, 64, static_cast<char>(128));
    float acc[NT] = {};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w + b * 22;
        const float d = load_fp16(blk);
        const uint32_t qh = load_u32(blk + 2);
        const __m128i h0_src = _mm_setr_epi8(
            static_cast<char>(qh & 0xFF), static_cast<char>(qh & 0xFF),
            static_cast<char>(qh & 0xFF), static_cast<char>(qh & 0xFF),
            static_cast<char>(qh & 0xFF), static_cast<char>(qh & 0xFF),
            static_cast<char>(qh & 0xFF), static_cast<char>(qh & 0xFF),
            static_cast<char>((qh >> 8) & 0xFF), static_cast<char>((qh >> 8) & 0xFF),
            static_cast<char>((qh >> 8) & 0xFF), static_cast<char>((qh >> 8) & 0xFF),
            static_cast<char>((qh >> 8) & 0xFF), static_cast<char>((qh >> 8) & 0xFF),
            static_cast<char>((qh >> 8) & 0xFF), static_cast<char>((qh >> 8) & 0xFF));
        const __m128i h1_src = _mm_setr_epi8(
            static_cast<char>((qh >> 16) & 0xFF), static_cast<char>((qh >> 16) & 0xFF),
            static_cast<char>((qh >> 16) & 0xFF), static_cast<char>((qh >> 16) & 0xFF),
            static_cast<char>((qh >> 16) & 0xFF), static_cast<char>((qh >> 16) & 0xFF),
            static_cast<char>((qh >> 16) & 0xFF), static_cast<char>((qh >> 16) & 0xFF),
            static_cast<char>((qh >> 24) & 0xFF), static_cast<char>((qh >> 24) & 0xFF),
            static_cast<char>((qh >> 24) & 0xFF), static_cast<char>((qh >> 24) & 0xFF),
            static_cast<char>((qh >> 24) & 0xFF), static_cast<char>((qh >> 24) & 0xFF),
            static_cast<char>((qh >> 24) & 0xFF), static_cast<char>((qh >> 24) & 0xFF));
        const __m128i h0 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(h0_src, bmask), _mm_setzero_si128()), bit16);
        const __m128i h1 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(h1_src, bmask), _mm_setzero_si128()), bit16);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 6));
        const __m128i lo = _mm_or_si128(_mm_and_si128(raw, mask4), h0);
        const __m128i hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw, 4), mask4), h1);
        const __m256i wu = _mm256_set_m128i(hi, lo);
        for (int t = 0; t < NT; ++t) {
            const ActQ8_0Block& ab = act.q80[static_cast<size_t>(t0 + t) * nb + b];
            const __m256i aq = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs));
            const int32_t isum = dot_u8_i8x32_avx2(wu, aq) - 16 * ab.s;
            acc[t] += d * ab.d * static_cast<float>(isum);
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_q5_1_t(const uint8_t* w, int nb, const CpuFfnActBuf& act, int t0,
                           float* out, int out_stride, int r) noexcept {
    const __m128i mask4 = _mm_set1_epi8(0x0F);
    const __m128i bit16 = _mm_set1_epi8(0x10);
    const __m128i bmask = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, static_cast<char>(128),
                                        1, 2, 4, 8, 16, 32, 64, static_cast<char>(128));
    float acc[NT] = {};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w + b * 24;
        const float d = load_fp16(blk);
        const float m = load_fp16(blk + 2);
        const uint32_t qh = load_u32(blk + 4);
        const __m128i h0_src = _mm_setr_epi8(
            static_cast<char>(qh & 0xFF), static_cast<char>(qh & 0xFF),
            static_cast<char>(qh & 0xFF), static_cast<char>(qh & 0xFF),
            static_cast<char>(qh & 0xFF), static_cast<char>(qh & 0xFF),
            static_cast<char>(qh & 0xFF), static_cast<char>(qh & 0xFF),
            static_cast<char>((qh >> 8) & 0xFF), static_cast<char>((qh >> 8) & 0xFF),
            static_cast<char>((qh >> 8) & 0xFF), static_cast<char>((qh >> 8) & 0xFF),
            static_cast<char>((qh >> 8) & 0xFF), static_cast<char>((qh >> 8) & 0xFF),
            static_cast<char>((qh >> 8) & 0xFF), static_cast<char>((qh >> 8) & 0xFF));
        const __m128i h1_src = _mm_setr_epi8(
            static_cast<char>((qh >> 16) & 0xFF), static_cast<char>((qh >> 16) & 0xFF),
            static_cast<char>((qh >> 16) & 0xFF), static_cast<char>((qh >> 16) & 0xFF),
            static_cast<char>((qh >> 16) & 0xFF), static_cast<char>((qh >> 16) & 0xFF),
            static_cast<char>((qh >> 16) & 0xFF), static_cast<char>((qh >> 16) & 0xFF),
            static_cast<char>((qh >> 24) & 0xFF), static_cast<char>((qh >> 24) & 0xFF),
            static_cast<char>((qh >> 24) & 0xFF), static_cast<char>((qh >> 24) & 0xFF),
            static_cast<char>((qh >> 24) & 0xFF), static_cast<char>((qh >> 24) & 0xFF),
            static_cast<char>((qh >> 24) & 0xFF), static_cast<char>((qh >> 24) & 0xFF));
        const __m128i h0 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(h0_src, bmask), _mm_setzero_si128()), bit16);
        const __m128i h1 = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(h1_src, bmask), _mm_setzero_si128()), bit16);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 8));
        const __m256i wu = _mm256_set_m128i(
            _mm_or_si128(_mm_and_si128(_mm_srli_epi16(raw, 4), mask4), h1),
            _mm_or_si128(_mm_and_si128(raw, mask4), h0));
        for (int t = 0; t < NT; ++t) {
            const ActQ8_0Block& ab = act.q80[static_cast<size_t>(t0 + t) * nb + b];
            const __m256i aq = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs));
            const int32_t isum = dot_u8_i8x32_avx2(wu, aq);
            acc[t] += (d * static_cast<float>(isum) + m * static_cast<float>(ab.s)) * ab.d;
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

// Fast AVX2 Q2_0(42) kernel using Q8_0 32-elem quantized activations (unsigned [0..3] - 1).
template <int NT>
inline void dot_row_q2_0_t(const uint8_t* w, int nblk64, const CpuFfnActBuf& act, int t0,
                           float* out, int out_stride, int r) noexcept {
    const int nb32 = nblk64 * 2;
    float acc[NT] = {};
    for (int b = 0; b < nblk64; ++b) {
        const uint8_t* blk = w + b * 18;
        const float d = load_fp16(blk);
        const __m256i w0 = unpack_q2_0_8bytes(blk + 2);
        const __m256i w1 = unpack_q2_0_8bytes(blk + 10);
        for (int t = 0; t < NT; ++t) {
            const ActQ8_0Block* ab = &act.q80[static_cast<size_t>(t0 + t) * nb32 + b * 2];
            const __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab[0].qs));
            const __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab[1].qs));
            const int32_t s0 = dot_u8_i8x32_avx2(w0, a0) - ab[0].s;
            const int32_t s1 = dot_u8_i8x32_avx2(w1, a1) - ab[1].s;
            acc[t] += d * (ab[0].d * static_cast<float>(s0) + ab[1].d * static_cast<float>(s1));
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_mxfp4_t(const uint8_t* w, int nb, const CpuFfnActBuf& act, int t0,
                            float* out, int out_stride, int r) noexcept {
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4x2));
    const __m128i mask4 = _mm_set1_epi8(0x0F);
    float acc[NT] = {};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w + b * 17;
        const float d = e8m0_half_to_f32(blk[0]);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
        const __m256i wq = _mm256_set_m128i(
            _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask4)),
            _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask4)));
        const __m256i abs_w = _mm256_sign_epi8(wq, wq);
        for (int t = 0; t < NT; ++t) {
            const ActQ8_0Block& ab = act.q80[static_cast<size_t>(t0 + t) * nb + b];
            const __m256i aq = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs));
            const int32_t isum = hsum_i32_avx2(dpbusd_vec(abs_w, _mm256_sign_epi8(aq, wq)));
            acc[t] += d * ab.d * static_cast<float>(isum);
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_nvfp4_t(const uint8_t* w, int nblk64, const CpuFfnActBuf& act, int t0,
                            float* out, int out_stride, int r) noexcept {
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4x2));
    const __m128i mask4 = _mm_set1_epi8(0x0F);
    const int nb32 = nblk64 * 2;
    float acc[NT] = {};
    for (int b = 0; b < nblk64; ++b) {
        const uint8_t* blk = w + b * 36;
        const float d0 = ue4m3_half_to_f32(blk[0]);
        const float d1 = ue4m3_half_to_f32(blk[1]);
        const float d2 = ue4m3_half_to_f32(blk[2]);
        const float d3 = ue4m3_half_to_f32(blk[3]);
        const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 4));
        const __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 20));
        // Sub-block layout: bytes 0..7 -> lo=[0..7], hi=[8..15]; bytes 8..15 -> lo=[16..23], hi=[24..31].
        const __m128i shuf_lo_hi = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        (void)shuf_lo_hi;
        const __m128i w0_l = _mm_shuffle_epi8(lut, _mm_and_si128(raw0, mask4));
        const __m128i w0_h = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw0, 4), mask4));
        const __m128i s0 = _mm_unpacklo_epi64(w0_l, w0_h); // sub 0 (16 elems)
        const __m128i s1 = _mm_unpackhi_epi64(w0_l, w0_h); // sub 1 (16 elems)
        const __m128i w1_l = _mm_shuffle_epi8(lut, _mm_and_si128(raw1, mask4));
        const __m128i w1_h = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw1, 4), mask4));
        const __m128i s2 = _mm_unpacklo_epi64(w1_l, w1_h); // sub 2 (16 elems)
        const __m128i s3 = _mm_unpackhi_epi64(w1_l, w1_h); // sub 3 (16 elems)
        const __m128i as0 = _mm_sign_epi8(s0, s0), as1 = _mm_sign_epi8(s1, s1);
        const __m128i as2 = _mm_sign_epi8(s2, s2), as3 = _mm_sign_epi8(s3, s3);
        for (int t = 0; t < NT; ++t) {
            const ActQ8_0Block* ab = &act.q80[static_cast<size_t>(t0 + t) * nb32 + b * 2];
            const __m128i a0 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab[0].qs));
            const __m128i a1 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab[0].qs + 16));
            const __m128i a2 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab[1].qs));
            const __m128i a3 = _mm_load_si128(reinterpret_cast<const __m128i*>(ab[1].qs + 16));
            const int32_t i0 = dot_u8_i8x16_sse(as0, _mm_sign_epi8(a0, s0));
            const int32_t i1 = dot_u8_i8x16_sse(as1, _mm_sign_epi8(a1, s1));
            const int32_t i2 = dot_u8_i8x16_sse(as2, _mm_sign_epi8(a2, s2));
            const int32_t i3 = dot_u8_i8x16_sse(as3, _mm_sign_epi8(a3, s3));
            acc[t] += ab[0].d * (d0 * static_cast<float>(i0) + d1 * static_cast<float>(i1)) +
                      ab[1].d * (d2 * static_cast<float>(i2) + d3 * static_cast<float>(i3));
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_iq4_nl_t(const uint8_t* w, int nb, const CpuFfnActBuf& act, int t0,
                             float* out, int out_stride, int r) noexcept {
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl));
    const __m128i mask4 = _mm_set1_epi8(0x0F);
    float acc[NT] = {};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w + b * 18;
        const float d = load_fp16(blk);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
        const __m256i wq = _mm256_set_m128i(
            _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask4)),
            _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask4)));
        const __m256i abs_w = _mm256_sign_epi8(wq, wq);
        for (int t = 0; t < NT; ++t) {
            const ActQ8_0Block& ab = act.q80[static_cast<size_t>(t0 + t) * nb + b];
            const __m256i aq = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs));
            // abs_w in [1,127], |aq| in [0,127]: max pair sum = 2*127*127 = 32258 < 32767 (no saturation).
            const int32_t isum = hsum_i32_avx2(dpbusd_vec(abs_w, _mm256_sign_epi8(aq, wq)));
            acc[t] += d * ab.d * static_cast<float>(isum);
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_q2_K_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                           float* out, int out_stride, int r) noexcept {
    const __m256i mask2 = _mm256_set1_epi8(0x03);
    float acc[NT] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 84;
        const uint8_t* scales = blk;
        const uint8_t* q = blk + 16;
        const float d = load_fp16(blk + 80);
        const float dmin = load_fp16(blk + 82);
        __m256i wu[8];
        for (int g = 0; g < 2; ++g) {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + g * 32));
            wu[g * 4 + 0] = _mm256_and_si256(raw, mask2);
            wu[g * 4 + 1] = _mm256_and_si256(_mm256_srli_epi16(raw, 2), mask2);
            wu[g * 4 + 2] = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask2);
            wu[g * 4 + 3] = _mm256_and_si256(_mm256_srli_epi16(raw, 6), mask2);
        }
        for (int t = 0; t < NT; ++t) {
            const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
            int32_t sum_ds = 0, sum_ms = 0;
            for (int k = 0; k < 8; ++k) {
                const uint8_t sc0 = scales[k * 2 + 0];
                const uint8_t sc1 = scales[k * 2 + 1];
                const __m256i aq = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + k * 32));
                const __m256i prod = dpbusd_vec(wu[k], aq);
                const int32_t i0 = hsum_i32_128(_mm256_castsi256_si128(prod));
                const int32_t i1 = hsum_i32_128(_mm256_extracti128_si256(prod, 1));
                sum_ds += static_cast<int32_t>(sc0 & 0xFu) * i0 + static_cast<int32_t>(sc1 & 0xFu) * i1;
                sum_ms += static_cast<int32_t>(sc0 >> 4) * ab.bsums[k * 2 + 0] +
                          static_cast<int32_t>(sc1 >> 4) * ab.bsums[k * 2 + 1];
            }
            acc[t] += ab.d * (d * static_cast<float>(sum_ds) - dmin * static_cast<float>(sum_ms));
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_q3_K_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                           float* out, int out_stride, int r) noexcept {
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    const __m256i mask2 = _mm256_set1_epi8(0x03);
    const __m256i bit4 = _mm256_set1_epi8(0x04);
    float acc[NT] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 110;
        const __m256i hm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk));
        const uint8_t* q = blk + 32;
        uint32_t aux[4];
        std::memcpy(aux, blk + 96, 12);
        const uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const auto* scales = reinterpret_cast<const int8_t*>(aux);
        const float d_all = load_fp16(blk + 108);
        // u3 = q2 | (hm_bit ? 4 : 0) in [0..7], then subtract 4 * bsum.
        __m256i wu[8];
        uint8_t m = 1;
        for (int g = 0; g < 2; ++g) {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + g * 32));
            for (int j = 0; j < 4; ++j) {
                const __m256i q2 = _mm256_and_si256(_mm256_srli_epi16(raw, j * 2), mask2);
                const __m256i hbit = _mm256_andnot_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(hm, _mm256_set1_epi8(static_cast<char>(m))),
                                      _mm256_setzero_si256()),
                    bit4);
                wu[g * 4 + j] = _mm256_or_si256(q2, hbit);
                m = static_cast<uint8_t>(m << 1);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
            int32_t sum_i = 0;
            for (int k = 0; k < 8; ++k) {
                const __m256i aq = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + k * 32));
                const __m256i prod = dpbusd_vec(wu[k], aq);
                const int32_t i0 = hsum_i32_128(_mm256_castsi256_si128(prod)) - 4 * ab.bsums[k * 2 + 0];
                const int32_t i1 = hsum_i32_128(_mm256_extracti128_si256(prod, 1)) - 4 * ab.bsums[k * 2 + 1];
                sum_i += (static_cast<int32_t>(scales[k * 2 + 0]) - 32) * i0 +
                         (static_cast<int32_t>(scales[k * 2 + 1]) - 32) * i1;
            }
            acc[t] += ab.d * d_all * static_cast<float>(sum_i);
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_q4_K_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                           float* out, int out_stride, int r) noexcept {
    const __m256i mask4 = _mm256_set1_epi8(0x0F);
    float acc[NT] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 144;
        const float d = load_fp16(blk);
        const float dmin = load_fp16(blk + 2);
        const uint8_t* sc = blk + 4;
        const uint8_t* q = blk + 16;
        uint8_t sv[8], mv[8];
        for (int is = 0; is < 8; ++is) get_scale_min_k4(is, sc, sv[is], mv[is]);
        __m256i wu[8];
        for (int j = 0; j < 4; ++j) {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + j * 32));
            wu[j * 2 + 0] = _mm256_and_si256(raw, mask4);
            wu[j * 2 + 1] = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask4);
        }
        for (int t = 0; t < NT; ++t) {
            const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
            __m256i sum_ds_v = _mm256_setzero_si256();
            int32_t sum_ms = 0;
            for (int is = 0; is < 8; ++is) {
                const __m256i aq = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + is * 32));
                const __m256i prod = _mm256_maddubs_epi16(wu[is], aq);
                sum_ds_v = dpwssd_acc(sum_ds_v, prod, _mm256_set1_epi16(static_cast<int16_t>(sv[is])));
                sum_ms += static_cast<int32_t>(mv[is]) * (ab.bsums[is * 2 + 0] + ab.bsums[is * 2 + 1]);
            }
            const int32_t sum_ds = hsum_i32_avx2(sum_ds_v);
            acc[t] += ab.d * (d * static_cast<float>(sum_ds) - dmin * static_cast<float>(sum_ms));
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_q5_K_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                           float* out, int out_stride, int r) noexcept {
    const __m256i mask4 = _mm256_set1_epi8(0x0F);
    const __m256i bit16 = _mm256_set1_epi8(0x10);
    float acc[NT] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 176;
        const float d = load_fp16(blk);
        const float dmin = load_fp16(blk + 2);
        const uint8_t* sc = blk + 4;
        const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 16));
        const uint8_t* ql = blk + 48;
        uint8_t sv[8], mv[8];
        for (int is = 0; is < 8; ++is) get_scale_min_k4(is, sc, sv[is], mv[is]);
        __m256i wu[8];
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 4; ++j) {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + j * 32));
            const __m256i h1 = _mm256_andnot_si256(
                _mm256_cmpeq_epi8(_mm256_and_si256(qh, _mm256_set1_epi8(static_cast<char>(u1))), _mm256_setzero_si256()),
                bit16);
            const __m256i h2 = _mm256_andnot_si256(
                _mm256_cmpeq_epi8(_mm256_and_si256(qh, _mm256_set1_epi8(static_cast<char>(u2))), _mm256_setzero_si256()),
                bit16);
            wu[j * 2 + 0] = _mm256_or_si256(_mm256_and_si256(raw, mask4), h1);
            wu[j * 2 + 1] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask4), h2);
            u1 = static_cast<uint8_t>(u1 << 2);
            u2 = static_cast<uint8_t>(u2 << 2);
        }
        for (int t = 0; t < NT; ++t) {
            const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
            __m256i sum_ds_v = _mm256_setzero_si256();
            int32_t sum_ms = 0;
            for (int is = 0; is < 8; ++is) {
                const __m256i aq = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + is * 32));
                const __m256i prod = _mm256_maddubs_epi16(wu[is], aq);
                sum_ds_v = dpwssd_acc(sum_ds_v, prod, _mm256_set1_epi16(static_cast<int16_t>(sv[is])));
                sum_ms += static_cast<int32_t>(mv[is]) * (ab.bsums[is * 2 + 0] + ab.bsums[is * 2 + 1]);
            }
            const int32_t sum_ds = hsum_i32_avx2(sum_ds_v);
            acc[t] += ab.d * (d * static_cast<float>(sum_ds) - dmin * static_cast<float>(sum_ms));
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_q6_K_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                           float* out, int out_stride, int r) noexcept {
    const __m256i mask4 = _mm256_set1_epi8(0x0F);
    const __m256i mask2 = _mm256_set1_epi8(0x03);
    float acc[NT] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const auto* sc = reinterpret_cast<const int8_t*>(blk + 192);
        const float d = load_fp16(blk + 208);
        __m256i wu[8];
        for (int n = 0; n < 2; ++n) {
            const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + n * 64));
            const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + n * 64 + 32));
            const __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh + n * 32));
            wu[n * 4 + 0] = _mm256_or_si256(_mm256_and_si256(ql0, mask4),
                                            _mm256_slli_epi16(_mm256_and_si256(qhv, mask2), 4));
            wu[n * 4 + 1] = _mm256_or_si256(_mm256_and_si256(ql1, mask4),
                                            _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask2), 4));
            wu[n * 4 + 2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask4),
                                            _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), mask2), 4));
            wu[n * 4 + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask4),
                                            _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), mask2), 4));
        }
        for (int t = 0; t < NT; ++t) {
            const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
            int32_t sum_i = 0;
            for (int k = 0; k < 8; ++k) {
                const __m256i aq = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + k * 32));
                const __m256i prod = dpbusd_vec(wu[k], aq);
                const int32_t i0 = hsum_i32_128(_mm256_castsi256_si128(prod)) - 32 * ab.bsums[k * 2 + 0];
                const int32_t i1 = hsum_i32_128(_mm256_extracti128_si256(prod, 1)) - 32 * ab.bsums[k * 2 + 1];
                sum_i += static_cast<int32_t>(sc[k * 2 + 0]) * i0 + static_cast<int32_t>(sc[k * 2 + 1]) * i1;
            }
            acc[t] += ab.d * d * static_cast<float>(sum_i);
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_iq4_xs_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                             float* out, int out_stride, int r) noexcept {
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl));
    const __m128i mask4 = _mm_set1_epi8(0x0F);
    float acc[NT] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 136;
        const float d = load_fp16(blk);
        const uint16_t sh = load_u16(blk + 2);
        const uint8_t* sl = blk + 4;
        const uint8_t* qs = blk + 8;
        int ls[8];
        __m256i wq[8], abs_w[8];
        for (int ib = 0; ib < 8; ++ib) {
            ls[ib] = static_cast<int>(((sl[ib / 2] >> (4 * (ib % 2))) & 0xFu) |
                                      (((sh >> (2 * ib)) & 3u) << 4)) - 32;
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + ib * 16));
            wq[ib] = _mm256_set_m128i(
                _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask4)),
                _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask4)));
            abs_w[ib] = _mm256_sign_epi8(wq[ib], wq[ib]);
        }
        for (int t = 0; t < NT; ++t) {
            const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
            int32_t sum_i = 0;
            for (int ib = 0; ib < 8; ++ib) {
                const __m256i aq = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + ib * 32));
                sum_i += ls[ib] * hsum_i32_avx2(dpbusd_vec(abs_w[ib], _mm256_sign_epi8(aq, wq[ib])));
            }
            acc[t] += ab.d * d * static_cast<float>(sum_i);
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

// Generic AVX2 IQ2/IQ3/IQ1 helpers using vectorized sign-flip + maddubs over 32-elem sub-blocks.
template <int NT>
inline void dot_row_iq2_xxs_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                              float* out, int out_stride, int r) noexcept {
    float acc[NT] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 66;
        const float d = load_fp16(blk);
        const uint8_t* qs = blk + 2;
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t aux[2];
            std::memcpy(aux, qs + ib * 8, 8);
            const auto* aux8 = reinterpret_cast<const uint8_t*>(aux);
            const float db = d * (0.5f + static_cast<float>(aux[1] >> 28)) * 0.25f;
            alignas(32) uint64_t g64[4];
            uint8_t sgn[4];
            for (int l = 0; l < 4; ++l) {
                g64[l] = iq2xxs_grid[aux8[l]];
                sgn[l] = ksigns_iq2xs[(aux[1] >> (7 * l)) & 127u];
            }
            const __m256i gu = _mm256_load_si256(reinterpret_cast<const __m256i*>(g64));
            const __m256i sbits = _mm256_setr_epi8(
                sgn[0], sgn[0], sgn[0], sgn[0], sgn[0], sgn[0], sgn[0], sgn[0],
                sgn[1], sgn[1], sgn[1], sgn[1], sgn[1], sgn[1], sgn[1], sgn[1],
                sgn[2], sgn[2], sgn[2], sgn[2], sgn[2], sgn[2], sgn[2], sgn[2],
                sgn[3], sgn[3], sgn[3], sgn[3], sgn[3], sgn[3], sgn[3], sgn[3]);
            const __m256i bm = _mm256_setr_epi8(
                1, 2, 4, 8, 16, 32, 64, static_cast<char>(128), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(128),
                1, 2, 4, 8, 16, 32, 64, static_cast<char>(128), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(128));
            const __m256i mult = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sbits, bm), bm),
                                                _mm256_set1_epi8(1));
            for (int t = 0; t < NT; ++t) {
                const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
                const __m256i aq = _mm256_sign_epi8(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + ib * 32)), mult);
                acc[t] += ab.d * db * static_cast<float>(dot_u8_i8x32_avx2(gu, aq));
            }
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_iq2_xs_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                             float* out, int out_stride, int r) noexcept {
    const __m256i bm = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, static_cast<char>(128), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(128),
        1, 2, 4, 8, 16, 32, 64, static_cast<char>(128), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(128));
    float acc[NT] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 74;
        const float d = load_fp16(blk);
        const uint8_t* qs = blk + 2;
        const uint8_t* sc = blk + 66;
        for (int ib = 0; ib < 8; ++ib) {
            const float db0 = d * (0.5f + static_cast<float>(sc[ib] & 0xFu)) * 0.25f;
            const float db1 = d * (0.5f + static_cast<float>(sc[ib] >> 4)) * 0.25f;
            alignas(32) uint64_t g64[4];
            uint8_t sgn[4];
            for (int l = 0; l < 4; ++l) {
                const uint16_t qv = load_u16(qs + (4 * ib + l) * 2);
                g64[l] = iq2xs_grid[qv & 511u];
                sgn[l] = ksigns_iq2xs[qv >> 9];
            }
            const __m256i gu = _mm256_load_si256(reinterpret_cast<const __m256i*>(g64));
            const __m256i sbits = _mm256_setr_epi8(
                sgn[0], sgn[0], sgn[0], sgn[0], sgn[0], sgn[0], sgn[0], sgn[0],
                sgn[1], sgn[1], sgn[1], sgn[1], sgn[1], sgn[1], sgn[1], sgn[1],
                sgn[2], sgn[2], sgn[2], sgn[2], sgn[2], sgn[2], sgn[2], sgn[2],
                sgn[3], sgn[3], sgn[3], sgn[3], sgn[3], sgn[3], sgn[3], sgn[3]);
            const __m256i mult = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sbits, bm), bm),
                                                _mm256_set1_epi8(1));
            for (int t = 0; t < NT; ++t) {
                const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
                const __m256i aq = _mm256_sign_epi8(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + ib * 32)), mult);
                const __m256i prod = dpbusd_vec(gu, aq);
                const int32_t i0 = hsum_i32_128(_mm256_castsi256_si128(prod));
                const int32_t i1 = hsum_i32_128(_mm256_extracti128_si256(prod, 1));
                acc[t] += ab.d * (db0 * static_cast<float>(i0) + db1 * static_cast<float>(i1));
            }
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_iq2_s_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                            float* out, int out_stride, int r) noexcept {
    const __m256i bm = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, static_cast<char>(128), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(128),
        1, 2, 4, 8, 16, 32, 64, static_cast<char>(128), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(128));
    float acc[NT] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 82;
        const float d = load_fp16(blk);
        const uint8_t* qs = blk + 2;
        const uint8_t* signs = blk + 34;
        const uint8_t* qh = blk + 66;
        const uint8_t* sc = blk + 74;
        for (int ib = 0; ib < 8; ++ib) {
            const float db0 = d * (0.5f + static_cast<float>(sc[ib] & 0xFu)) * 0.25f;
            const float db1 = d * (0.5f + static_cast<float>(sc[ib] >> 4)) * 0.25f;
            alignas(32) uint64_t g64[4];
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = qs[l] | ((static_cast<uint32_t>(qh[ib]) << (8 - 2 * l)) & 0x300u);
                g64[l] = iq2s_grid[idx];
            }
            const __m256i gu = _mm256_load_si256(reinterpret_cast<const __m256i*>(g64));
            const __m256i sbits = _mm256_setr_epi8(
                signs[0], signs[0], signs[0], signs[0], signs[0], signs[0], signs[0], signs[0],
                signs[1], signs[1], signs[1], signs[1], signs[1], signs[1], signs[1], signs[1],
                signs[2], signs[2], signs[2], signs[2], signs[2], signs[2], signs[2], signs[2],
                signs[3], signs[3], signs[3], signs[3], signs[3], signs[3], signs[3], signs[3]);
            const __m256i mult = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sbits, bm), bm),
                                                _mm256_set1_epi8(1));
            for (int t = 0; t < NT; ++t) {
                const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
                const __m256i aq = _mm256_sign_epi8(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + ib * 32)), mult);
                const __m256i prod = dpbusd_vec(gu, aq);
                const int32_t i0 = hsum_i32_128(_mm256_castsi256_si128(prod));
                const int32_t i1 = hsum_i32_128(_mm256_extracti128_si256(prod, 1));
                acc[t] += ab.d * (db0 * static_cast<float>(i0) + db1 * static_cast<float>(i1));
            }
            qs += 4; signs += 4;
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_iq3_xxs_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                              float* out, int out_stride, int r) noexcept {
    const __m256i bm = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, static_cast<char>(128), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(128),
        1, 2, 4, 8, 16, 32, 64, static_cast<char>(128), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(128));
    float acc[NT] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 98;
        const float d = load_fp16(blk);
        const uint8_t* qs = blk + 2;
        const uint8_t* ss = blk + 66;
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t aux = load_u32(ss + 4 * ib);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            alignas(32) uint32_t g32[8];
            uint8_t sgn[4];
            for (int l = 0; l < 4; ++l) {
                g32[2 * l + 0] = iq3xxs_grid[qs[2 * l + 0]];
                g32[2 * l + 1] = iq3xxs_grid[qs[2 * l + 1]];
                sgn[l] = ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            }
            const __m256i gu = _mm256_load_si256(reinterpret_cast<const __m256i*>(g32));
            const __m256i sbits = _mm256_setr_epi8(
                sgn[0], sgn[0], sgn[0], sgn[0], sgn[0], sgn[0], sgn[0], sgn[0],
                sgn[1], sgn[1], sgn[1], sgn[1], sgn[1], sgn[1], sgn[1], sgn[1],
                sgn[2], sgn[2], sgn[2], sgn[2], sgn[2], sgn[2], sgn[2], sgn[2],
                sgn[3], sgn[3], sgn[3], sgn[3], sgn[3], sgn[3], sgn[3], sgn[3]);
            const __m256i mult = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sbits, bm), bm),
                                                _mm256_set1_epi8(1));
            for (int t = 0; t < NT; ++t) {
                const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
                const __m256i aq = _mm256_sign_epi8(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + ib * 32)), mult);
                acc[t] += ab.d * db * static_cast<float>(dot_u8_i8x32_avx2(gu, aq));
            }
            qs += 8;
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_iq3_s_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                            float* out, int out_stride, int r) noexcept {
    const __m256i bm = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, static_cast<char>(128), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(128),
        1, 2, 4, 8, 16, 32, 64, static_cast<char>(128), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(128));
    float acc[NT] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 110;
        const float d = load_fp16(blk);
        const uint8_t* qs = blk + 2;
        const uint8_t* qh = blk + 66;
        const uint8_t* signs = blk + 74;
        const uint8_t* sc = blk + 106;
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t sbyte = sc[ib / 2];
            const float db = d * static_cast<float>(1 + 2 * ((ib & 1) ? (sbyte >> 4) : (sbyte & 0xFu)));
            const uint8_t qhb = qh[ib];
            alignas(32) uint32_t g32[8];
            for (int l = 0; l < 4; ++l) {
                g32[2 * l + 0] = iq3s_grid[qs[2 * l + 0] | ((static_cast<uint32_t>(qhb) << (8 - 2 * l)) & 256u)];
                g32[2 * l + 1] = iq3s_grid[qs[2 * l + 1] | ((static_cast<uint32_t>(qhb) << (7 - 2 * l)) & 256u)];
            }
            const __m256i gu = _mm256_load_si256(reinterpret_cast<const __m256i*>(g32));
            const __m256i sbits = _mm256_setr_epi8(
                signs[0], signs[0], signs[0], signs[0], signs[0], signs[0], signs[0], signs[0],
                signs[1], signs[1], signs[1], signs[1], signs[1], signs[1], signs[1], signs[1],
                signs[2], signs[2], signs[2], signs[2], signs[2], signs[2], signs[2], signs[2],
                signs[3], signs[3], signs[3], signs[3], signs[3], signs[3], signs[3], signs[3]);
            const __m256i mult = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sbits, bm), bm),
                                                _mm256_set1_epi8(1));
            for (int t = 0; t < NT; ++t) {
                const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
                const __m256i aq = _mm256_sign_epi8(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + ib * 32)), mult);
                acc[t] += ab.d * db * static_cast<float>(dot_u8_i8x32_avx2(gu, aq));
            }
            qs += 8; signs += 4;
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_iq1_s_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                            float* out, int out_stride, int r) noexcept {
    float acc[NT] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 50;
        const float d = load_fp16(blk);
        const uint8_t* qs = blk + 2;
        const uint8_t* qhp = blk + 34;
        for (int ib = 0; ib < 8; ++ib) {
            const uint16_t qhv = load_u16(qhp + ib * 2);
            const float dl = d * static_cast<float>(2 * ((qhv >> 12) & 7u) + 1);
            const float delta = (qhv & 0x8000u) ? -kIq1Delta : kIq1Delta;
            alignas(32) uint64_t g64[4];
            for (int l = 0; l < 4; ++l) g64[l] = iq1s_grid[qs[l] | (((qhv >> (3 * l)) & 7u) << 8)];
            const __m256i gw = _mm256_load_si256(reinterpret_cast<const __m256i*>(g64));
            const __m256i abs_w = _mm256_sign_epi8(gw, gw);
            for (int t = 0; t < NT; ++t) {
                const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
                const __m256i aq = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + ib * 32));
                const int32_t isum = hsum_i32_avx2(dpbusd_vec(abs_w, _mm256_sign_epi8(aq, gw)));
                const int32_t asum = ab.bsums[ib * 2 + 0] + ab.bsums[ib * 2 + 1];
                acc[t] += ab.d * dl * (static_cast<float>(isum) + delta * static_cast<float>(asum));
            }
            qs += 4;
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_iq1_m_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                            float* out, int out_stride, int r) noexcept {
    float acc[NT] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = w + sb * 56;
        const uint8_t* qs = blk;
        const uint8_t* qh = blk + 32;
        uint16_t sc[4];
        for (int k = 0; k < 4; ++k) sc[k] = load_u16(blk + 48 + k * 2);
        const uint16_t d_bits = static_cast<uint16_t>(
            (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
        const float d = fp16_to_f32_fast(d_bits);
        for (int ib = 0; ib < 8; ++ib) {
            const float dl1 = d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 7u) + 1);
            const float dl2 = d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7u) + 1);
            alignas(32) uint64_t g64[4];
            g64[0] = iq1s_grid[qs[0] | ((static_cast<uint32_t>(qh[0]) << 8) & 0x700u)];
            g64[1] = iq1s_grid[qs[1] | ((static_cast<uint32_t>(qh[0]) << 4) & 0x700u)];
            g64[2] = iq1s_grid[qs[2] | ((static_cast<uint32_t>(qh[1]) << 8) & 0x700u)];
            g64[3] = iq1s_grid[qs[3] | ((static_cast<uint32_t>(qh[1]) << 4) & 0x700u)];
            const float del[4] = {
                (qh[0] & 0x08u) ? -kIq1Delta : kIq1Delta,
                (qh[0] & 0x80u) ? -kIq1Delta : kIq1Delta,
                (qh[1] & 0x08u) ? -kIq1Delta : kIq1Delta,
                (qh[1] & 0x80u) ? -kIq1Delta : kIq1Delta,
            };
            const __m256i gw = _mm256_load_si256(reinterpret_cast<const __m256i*>(g64));
            const __m256i abs_w = _mm256_sign_epi8(gw, gw);
            for (int t = 0; t < NT; ++t) {
                const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
                const __m256i aq_raw = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + ib * 32));
                const __m256i prod = dpbusd_vec(abs_w, _mm256_sign_epi8(aq_raw, gw));
                const int32_t i0 = hsum_i32_128(_mm256_castsi256_si128(prod));
                const int32_t i1 = hsum_i32_128(_mm256_extracti128_si256(prod, 1));
                const __m256i ones8 = _mm256_set1_epi8(1);
                const __m256i q4 = dpbusd_vec(ones8, aq_raw);
                const __m256i q8 = _mm256_hadd_epi32(q4, q4);
                const __m128i lo8 = _mm256_castsi256_si128(q8);
                const __m128i hi8 = _mm256_extracti128_si256(q8, 1);
                const int32_t as0 = _mm_cvtsi128_si32(lo8);
                const int32_t as1 = _mm_extract_epi32(lo8, 1);
                const int32_t as2 = _mm_cvtsi128_si32(hi8);
                const int32_t as3 = _mm_extract_epi32(hi8, 1);
                acc[t] += ab.d * (dl1 * (static_cast<float>(i0) + del[0] * as0 + del[1] * as1) +
                                  dl2 * (static_cast<float>(i1) + del[2] * as2 + del[3] * as3));
            }
            qs += 4; qh += 2;
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
void dispatch_rows_nt(int qtype, const uint8_t* wb, size_t rb, int n_in, int r0, int r1,
                      const CpuFfnActBuf& act, int t0, float* out, int out_stride) noexcept {
    const int nb32 = n_in / 32;
    const int nb64 = n_in / 64;
    const int nsb  = n_in / 256;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* wr = wb + static_cast<size_t>(r) * rb;
        switch (qtype) {
            case kQTypeF32:     dot_row_f32_t<NT>(wr, n_in, act, t0, out, out_stride, r); break;
            case kQTypeF16:     dot_row_f16_t<NT>(wr, n_in, act, t0, out, out_stride, r); break;
            case kQTypeBF16:    dot_row_bf16_t<NT>(wr, n_in, act, t0, out, out_stride, r); break;
            case kQTypeQ8_0:    dot_row_q8_0_t<NT>(wr, nb32, act, t0, out, out_stride, r); break;
            case kQTypeQ4_0:    dot_row_q4_0_t<NT>(wr, nb32, act, t0, out, out_stride, r); break;
            case kQTypeQ4_1:    dot_row_q4_1_t<NT>(wr, nb32, act, t0, out, out_stride, r); break;
            case kQTypeQ5_0:    dot_row_q5_0_t<NT>(wr, nb32, act, t0, out, out_stride, r); break;
            case kQTypeQ5_1:    dot_row_q5_1_t<NT>(wr, nb32, act, t0, out, out_stride, r); break;
            case kQTypeQ2_0:    dot_row_q2_0_t<NT>(wr, nb64, act, t0, out, out_stride, r); break;
            case kQTypeMXFP4:   dot_row_mxfp4_t<NT>(wr, nb32, act, t0, out, out_stride, r); break;
            case kQTypeNVFP4:   dot_row_nvfp4_t<NT>(wr, nb64, act, t0, out, out_stride, r); break;
            case kQTypeIQ4_NL:  dot_row_iq4_nl_t<NT>(wr, nb32, act, t0, out, out_stride, r); break;
            case kQTypeQ2_K:    dot_row_q2_K_t<NT>(wr, nsb, act, t0, out, out_stride, r); break;
            case kQTypeQ3_K:    dot_row_q3_K_t<NT>(wr, nsb, act, t0, out, out_stride, r); break;
            case kQTypeQ4_K:    dot_row_q4_K_t<NT>(wr, nsb, act, t0, out, out_stride, r); break;
            case kQTypeQ5_K:    dot_row_q5_K_t<NT>(wr, nsb, act, t0, out, out_stride, r); break;
            case kQTypeQ6_K:    dot_row_q6_K_t<NT>(wr, nsb, act, t0, out, out_stride, r); break;
            case kQTypeIQ2_XXS: dot_row_iq2_xxs_t<NT>(wr, nsb, act, t0, out, out_stride, r); break;
            case kQTypeIQ2_XS:  dot_row_iq2_xs_t<NT>(wr, nsb, act, t0, out, out_stride, r); break;
            case kQTypeIQ2_S:   dot_row_iq2_s_t<NT>(wr, nsb, act, t0, out, out_stride, r); break;
            case kQTypeIQ3_XXS: dot_row_iq3_xxs_t<NT>(wr, nsb, act, t0, out, out_stride, r); break;
            case kQTypeIQ3_S:   dot_row_iq3_s_t<NT>(wr, nsb, act, t0, out, out_stride, r); break;
            case kQTypeIQ1_S:   dot_row_iq1_s_t<NT>(wr, nsb, act, t0, out, out_stride, r); break;
            case kQTypeIQ1_M:   dot_row_iq1_m_t<NT>(wr, nsb, act, t0, out, out_stride, r); break;
            case kQTypeIQ4_XS:  dot_row_iq4_xs_t<NT>(wr, nsb, act, t0, out, out_stride, r); break;
            default: break;
        }
    }
}

inline float hmax_f32_avx2(__m256 v) noexcept {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

} // namespace

#if !defined(GLIMMER_CPU_FFN_AVXVNNI_TU)
bool quantize_acts_avx2(const float* x_f32, int T, int K,
                        bool need_q80, bool need_q8k, CpuFfnActBuf& out) {
    out.T = T;
    out.K = K;
    out.f32 = x_f32;
    out.has_q80 = need_q80 && (K % 32 == 0);
    out.has_q8k = need_q8k && (K % 256 == 0);
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 c_lo = _mm256_set1_ps(-127.0f);
    const __m256 c_hi = _mm256_set1_ps(127.0f);

    if (out.has_q80) {
        const int nb = K / 32;
        out.q80.resize(static_cast<size_t>(T) * nb);
        for (int t = 0; t < T; ++t) {
            const float* xt = x_f32 + static_cast<size_t>(t) * K;
            ActQ8_0Block* dst = out.q80.data() + static_cast<size_t>(t) * nb;
            for (int b = 0; b < nb; ++b) {
                const float* xb = xt + b * 32;
                __m256 vm = _mm256_setzero_ps();
                for (int j = 0; j < 32; j += 8) {
                    vm = _mm256_max_ps(vm, _mm256_and_ps(_mm256_loadu_ps(xb + j), abs_mask));
                }
                const float amax = hmax_f32_avx2(vm);
                const float d = amax / 127.0f;
                const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                const __m256 vid = _mm256_set1_ps(id);
                __m256i qi[4];
                for (int j = 0; j < 4; ++j) {
                    __m256 v = _mm256_mul_ps(_mm256_loadu_ps(xb + j * 8), vid);
                    v = _mm256_round_ps(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    v = _mm256_min_ps(_mm256_max_ps(v, c_lo), c_hi);
                    qi[j] = _mm256_cvtps_epi32(v);
                }
                const __m256i p01 = _mm256_packs_epi32(qi[0], qi[1]);
                const __m256i p23 = _mm256_packs_epi32(qi[2], qi[3]);
                const __m256i packed = _mm256_packs_epi16(
                    _mm256_permute4x64_epi64(p01, _MM_SHUFFLE(3, 1, 2, 0)),
                    _mm256_permute4x64_epi64(p23, _MM_SHUFFLE(3, 1, 2, 0)));
                const __m256i ordered = _mm256_permute4x64_epi64(packed, _MM_SHUFFLE(3, 1, 2, 0));
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst[b].qs), ordered);
                const int32_t s0 = hsum_i32_avx2(_mm256_add_epi32(qi[0], qi[1]));
                const int32_t s1 = hsum_i32_avx2(_mm256_add_epi32(qi[2], qi[3]));
                dst[b].d = d;
                dst[b].s16[0] = static_cast<int16_t>(s0);
                dst[b].s16[1] = static_cast<int16_t>(s1);
                dst[b].s = s0 + s1;
            }
        }
    }
    if (out.has_q8k) {
        const int nsb = K / 256;
        out.q8k.resize(static_cast<size_t>(T) * nsb);
        for (int t = 0; t < T; ++t) {
            const float* xt = x_f32 + static_cast<size_t>(t) * K;
            ActQ8_KBlock* dst = out.q8k.data() + static_cast<size_t>(t) * nsb;
            for (int sb = 0; sb < nsb; ++sb) {
                const float* xb = xt + sb * 256;
                __m256 vm = _mm256_setzero_ps();
                for (int j = 0; j < 256; j += 8) {
                    vm = _mm256_max_ps(vm, _mm256_and_ps(_mm256_loadu_ps(xb + j), abs_mask));
                }
                const float amax = hmax_f32_avx2(vm);
                const float d = amax / 127.0f;
                const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                const __m256 vid = _mm256_set1_ps(id);
                dst[sb].d = d;
                for (int g = 0; g < 16; ++g) {
                    const float* xg = xb + g * 16;
                    __m256 v0 = _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xg), vid),
                                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    __m256 v1 = _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xg + 8), vid),
                                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    v0 = _mm256_min_ps(_mm256_max_ps(v0, c_lo), c_hi);
                    v1 = _mm256_min_ps(_mm256_max_ps(v1, c_lo), c_hi);
                    const __m256i i0 = _mm256_cvtps_epi32(v0);
                    const __m256i i1 = _mm256_cvtps_epi32(v1);
                    const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1),
                                                                 _MM_SHUFFLE(3, 1, 2, 0));
                    const __m128i p8 = _mm_packs_epi16(_mm256_castsi256_si128(p16),
                                                       _mm256_extracti128_si256(p16, 1));
                    _mm_store_si128(reinterpret_cast<__m128i*>(dst[sb].qs + g * 16), p8);
                    dst[sb].bsums[g] = static_cast<int16_t>(hsum_i32_avx2(_mm256_add_epi32(i0, i1)));
                }
            }
        }
    }
    return true;
}
#endif  // !GLIMMER_CPU_FFN_AVXVNNI_TU

#if defined(GLIMMER_CPU_FFN_AVXVNNI_TU) && !GLIMMER_FFN_USE_AVXVNNI
bool dot_rows_tile_avxvnni(int, const void*, size_t, int, int, int,
                           const CpuFfnActBuf&, int, int, float*, int) {
    return false;
}
#else
#if defined(GLIMMER_CPU_FFN_AVXVNNI_TU)
bool dot_rows_tile_avxvnni(
#else
bool dot_rows_tile_avx2(
#endif
    int qtype, const void* w_data, size_t w_row_bytes,
    int n_in, int r0, int r1,
    const CpuFfnActBuf& act, int t0, int nt,
    float* out, int out_stride) {
    if (!cpu_ffn_supported_qtype(qtype)) return false;
    const auto* wb = static_cast<const uint8_t*>(w_data);
    int ti = 0;
    while (ti < nt) {
        const int rem = nt - ti;
        float* o_ptr = out + static_cast<size_t>(ti) * out_stride;
        if (rem >= 8) {
            dispatch_rows_nt<8>(qtype, wb, w_row_bytes, n_in, r0, r1, act, t0 + ti, o_ptr, out_stride);
            ti += 8;
        } else if (rem >= 4) {
            dispatch_rows_nt<4>(qtype, wb, w_row_bytes, n_in, r0, r1, act, t0 + ti, o_ptr, out_stride);
            ti += 4;
        } else if (rem >= 2) {
            dispatch_rows_nt<2>(qtype, wb, w_row_bytes, n_in, r0, r1, act, t0 + ti, o_ptr, out_stride);
            ti += 2;
        } else {
            dispatch_rows_nt<1>(qtype, wb, w_row_bytes, n_in, r0, r1, act, t0 + ti, o_ptr, out_stride);
            ti += 1;
        }
    }
    return true;
}
#endif  // !(GLIMMER_CPU_FFN_AVXVNNI_TU && !GLIMMER_FFN_USE_AVXVNNI)

} // namespace strata::glimmer::detail

#else

namespace strata::glimmer::detail {

#if defined(GLIMMER_CPU_FFN_AVXVNNI_TU)
bool dot_rows_tile_avxvnni(int, const void*, size_t, int, int, int,
                           const CpuFfnActBuf&, int, int, float*, int) { return false; }
#else
bool quantize_acts_avx2(const float*, int, int, bool, bool, CpuFfnActBuf&) { return false; }
bool dot_rows_tile_avx2(int, const void*, size_t, int, int, int,
                        const CpuFfnActBuf&, int, int, float*, int) { return false; }
#endif

} // namespace strata::glimmer::detail

#endif
