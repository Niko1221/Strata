// engine/src/glimmer/glimmer_cpu_ffn_avx512.cpp
// AVX-512F/BW/VL/DQ + VNNI cleanroom quantized dot-product & activation quantization kernels.
// All internal helpers live in an anonymous namespace; NO static initializers.

#include "glimmer_cpu_ffn.hpp"
#include "nc_iq_tables.hpp"

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512VNNI__)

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
using strata::nemochonk::iq::ksigns_iq2xs;
using strata::nemochonk::iq::kvalues_iq4nl;
using strata::nemochonk::iq::kvalues_mxfp4x2;

constexpr float kIq1Delta = 0.125f;

inline float fp16_to_f32_fast(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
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

inline int32_t hsum_i32_256(__m256i v) noexcept {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

inline int32_t hsum_i32_128(__m128i s) noexcept {
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

inline int32_t dot_u8_i8x32_vnni(__m256i u, __m256i a) noexcept {
    return hsum_i32_256(_mm256_dpbusd_epi32(_mm256_setzero_si256(), u, a));
}

inline int32_t dot_u8_i8x64_vnni(__m512i u, __m512i a) noexcept {
    return _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), u, a));
}

// Offset signed int8 weights by +128 -> uint8 [0..255] for direct VNNI vpdpbusd (zero saturation in int32!).
inline __m256i i8_to_u8_bias128(__m256i w) noexcept {
    return _mm256_xor_si256(w, _mm256_set1_epi8(static_cast<char>(0x80)));
}

// Unpack 8 bytes of Q2_0 2-bit values into 32 uint8 lanes in [0..3].
inline __m256i unpack_q2_0_8bytes(const uint8_t* p8) noexcept {
    const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p8));
    const __m256i dup = _mm256_set_m128i(raw, raw);
    const __m256i shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
        4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
    const __m256i rep = _mm256_shuffle_epi8(dup, shuf);
    const __m256i v0 = _mm256_and_si256(rep, _mm256_set1_epi32(0x00000003));
    const __m256i v1 = _mm256_and_si256(_mm256_srli_epi32(rep, 2), _mm256_set1_epi32(0x00000300));
    const __m256i v2 = _mm256_and_si256(_mm256_srli_epi32(rep, 4), _mm256_set1_epi32(0x00030000));
    const __m256i v3 = _mm256_and_si256(_mm256_srli_epi32(rep, 6), _mm256_set1_epi32(0x03000000));
    return _mm256_or_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v2, v3));
}

// Fast masked negate for IQ2/IQ3 sign-bit masks using AVX-512 opmask registers.
inline __m256i apply_signs32_mask(__m256i a, uint32_t sign_bits) noexcept {
    const __mmask32 km = static_cast<__mmask32>(sign_bits);
    return _mm256_mask_sub_epi8(a, km, _mm256_setzero_si256(), a);
}

// --- Multi-token tiled AVX-512 VNNI dot products ---
template <int NT>
inline void dot_row_f32_t(const uint8_t* w, int K, const CpuFfnActBuf& act, int t0,
                          float* out, int out_stride, int r) noexcept {
    const auto* wf = reinterpret_cast<const float*>(w);
    __m512 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= K; i += 16) {
        const __m512 wv = _mm512_loadu_ps(wf + i);
        for (int t = 0; t < NT; ++t) {
            const float* xt = act.f32 + static_cast<size_t>(t0 + t) * K + i;
            acc[t] = _mm512_fmadd_ps(wv, _mm512_loadu_ps(xt), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        float s = _mm512_reduce_add_ps(acc[t]);
        const float* xt = act.f32 + static_cast<size_t>(t0 + t) * K;
        for (int j = i; j < K; ++j) s += wf[j] * xt[j];
        out[static_cast<size_t>(t) * out_stride + r] = s;
    }
}

template <int NT>
inline void dot_row_f16_t(const uint8_t* w, int K, const CpuFfnActBuf& act, int t0,
                          float* out, int out_stride, int r) noexcept {
    const auto* wh = reinterpret_cast<const uint16_t*>(w);
    __m512 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= K; i += 16) {
        const __m512 wv = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wh + i)));
        for (int t = 0; t < NT; ++t) {
            const float* xt = act.f32 + static_cast<size_t>(t0 + t) * K + i;
            acc[t] = _mm512_fmadd_ps(wv, _mm512_loadu_ps(xt), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        float s = _mm512_reduce_add_ps(acc[t]);
        const float* xt = act.f32 + static_cast<size_t>(t0 + t) * K;
        for (int j = i; j < K; ++j) s += fp16_to_f32_fast(wh[j]) * xt[j];
        out[static_cast<size_t>(t) * out_stride + r] = s;
    }
}

template <int NT>
inline void dot_row_bf16_t(const uint8_t* w, int K, const CpuFfnActBuf& act, int t0,
                           float* out, int out_stride, int r) noexcept {
    const auto* wb = reinterpret_cast<const uint16_t*>(w);
    __m512 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= K; i += 16) {
        const __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb + i));
        const __m512 wv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bv), 16));
        for (int t = 0; t < NT; ++t) {
            const float* xt = act.f32 + static_cast<size_t>(t0 + t) * K + i;
            acc[t] = _mm512_fmadd_ps(wv, _mm512_loadu_ps(xt), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        float s = _mm512_reduce_add_ps(acc[t]);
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
        const __m256i wu = i8_to_u8_bias128(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 2)));
        for (int t = 0; t < NT; ++t) {
            const ActQ8_0Block& ab = act.q80[static_cast<size_t>(t0 + t) * nb + b];
            const __m256i aq = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs));
            const int32_t isum = dot_u8_i8x32_vnni(wu, aq) - 128 * ab.s;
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
        const __m256i wu = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), mask4),
                                            _mm_and_si128(raw, mask4));
        for (int t = 0; t < NT; ++t) {
            const ActQ8_0Block& ab = act.q80[static_cast<size_t>(t0 + t) * nb + b];
            const __m256i aq = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs));
            acc[t] += d * ab.d * static_cast<float>(dot_u8_i8x32_vnni(wu, aq) - 8 * ab.s);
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
            acc[t] += (d * static_cast<float>(dot_u8_i8x32_vnni(wu, aq)) + m * static_cast<float>(ab.s)) * ab.d;
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_q5_0_t(const uint8_t* w, int nb, const CpuFfnActBuf& act, int t0,
                           float* out, int out_stride, int r) noexcept {
    const __m128i mask4 = _mm_set1_epi8(0x0F);
    float acc[NT] = {};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w + b * 22;
        const float d = load_fp16(blk);
        const uint32_t qh = load_u32(blk + 2);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 6));
        const __m128i lo_base = _mm_and_si128(raw, mask4);
        const __m128i hi_base = _mm_and_si128(_mm_srli_epi16(raw, 4), mask4);
        const __m128i lo = _mm_mask_add_epi8(lo_base, static_cast<__mmask16>(qh & 0xFFFFu),
                                             lo_base, _mm_set1_epi8(0x10));
        const __m128i hi = _mm_mask_add_epi8(hi_base, static_cast<__mmask16>(qh >> 16),
                                             hi_base, _mm_set1_epi8(0x10));
        const __m256i wu = _mm256_set_m128i(hi, lo);
        for (int t = 0; t < NT; ++t) {
            const ActQ8_0Block& ab = act.q80[static_cast<size_t>(t0 + t) * nb + b];
            const __m256i aq = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs));
            acc[t] += d * ab.d * static_cast<float>(dot_u8_i8x32_vnni(wu, aq) - 16 * ab.s);
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_q5_1_t(const uint8_t* w, int nb, const CpuFfnActBuf& act, int t0,
                           float* out, int out_stride, int r) noexcept {
    const __m128i mask4 = _mm_set1_epi8(0x0F);
    float acc[NT] = {};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w + b * 24;
        const float d = load_fp16(blk);
        const float m = load_fp16(blk + 2);
        const uint32_t qh = load_u32(blk + 4);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 8));
        const __m128i lo_base = _mm_and_si128(raw, mask4);
        const __m128i hi_base = _mm_and_si128(_mm_srli_epi16(raw, 4), mask4);
        const __m256i wu = _mm256_set_m128i(
            _mm_mask_add_epi8(hi_base, static_cast<__mmask16>(qh >> 16), hi_base, _mm_set1_epi8(0x10)),
            _mm_mask_add_epi8(lo_base, static_cast<__mmask16>(qh & 0xFFFFu), lo_base, _mm_set1_epi8(0x10)));
        for (int t = 0; t < NT; ++t) {
            const ActQ8_0Block& ab = act.q80[static_cast<size_t>(t0 + t) * nb + b];
            const __m256i aq = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs));
            acc[t] += (d * static_cast<float>(dot_u8_i8x32_vnni(wu, aq)) + m * static_cast<float>(ab.s)) * ab.d;
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

// Fast AVX-512 VNNI Q2_0(42) kernel using Q8_0 32-elem activations + vpdpbusd.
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
            const int32_t s0 = dot_u8_i8x32_vnni(w0, a0) - ab[0].s;
            const int32_t s1 = dot_u8_i8x32_vnni(w1, a1) - ab[1].s;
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
        const __m256i wu = i8_to_u8_bias128(wq);
        for (int t = 0; t < NT; ++t) {
            const ActQ8_0Block& ab = act.q80[static_cast<size_t>(t0 + t) * nb + b];
            const __m256i aq = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs));
            acc[t] += d * ab.d * static_cast<float>(dot_u8_i8x32_vnni(wu, aq) - 128 * ab.s);
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

// Fast AVX-512 VNNI NVFP4(40) kernel using +16 offset -> uint8 [4..28] + vpdpbusd.
template <int NT>
inline void dot_row_nvfp4_t(const uint8_t* w, int nblk64, const CpuFfnActBuf& act, int t0,
                            float* out, int out_stride, int r) noexcept {
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4x2));
    const __m128i bias16 = _mm_set1_epi8(16);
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
        const __m128i l0 = _mm_add_epi8(_mm_shuffle_epi8(lut, _mm_and_si128(raw0, mask4)), bias16);
        const __m128i h0 = _mm_add_epi8(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw0, 4), mask4)), bias16);
        const __m128i l1 = _mm_add_epi8(_mm_shuffle_epi8(lut, _mm_and_si128(raw1, mask4)), bias16);
        const __m128i h1 = _mm_add_epi8(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw1, 4), mask4)), bias16);
        const __m256i wu0 = _mm256_set_m128i(_mm_unpackhi_epi64(l0, h0), _mm_unpacklo_epi64(l0, h0));
        const __m256i wu1 = _mm256_set_m128i(_mm_unpackhi_epi64(l1, h1), _mm_unpacklo_epi64(l1, h1));
        for (int t = 0; t < NT; ++t) {
            const ActQ8_0Block* ab = &act.q80[static_cast<size_t>(t0 + t) * nb32 + b * 2];
            const __m256i p0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu0,
                                                   _mm256_load_si256(reinterpret_cast<const __m256i*>(ab[0].qs)));
            const __m256i p1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu1,
                                                   _mm256_load_si256(reinterpret_cast<const __m256i*>(ab[1].qs)));
            const int32_t i0 = hsum_i32_128(_mm256_castsi256_si128(p0)) - 16 * ab[0].s16[0];
            const int32_t i1 = hsum_i32_128(_mm256_extracti128_si256(p0, 1)) - 16 * ab[0].s16[1];
            const int32_t i2 = hsum_i32_128(_mm256_castsi256_si128(p1)) - 16 * ab[1].s16[0];
            const int32_t i3 = hsum_i32_128(_mm256_extracti128_si256(p1, 1)) - 16 * ab[1].s16[1];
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
        const __m256i wu = i8_to_u8_bias128(_mm256_set_m128i(
            _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask4)),
            _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask4))));
        for (int t = 0; t < NT; ++t) {
            const ActQ8_0Block& ab = act.q80[static_cast<size_t>(t0 + t) * nb + b];
            const __m256i aq = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs));
            // vpdpbusd accumulates directly into int32 (zero int16 saturation!).
            acc[t] += d * ab.d * static_cast<float>(dot_u8_i8x32_vnni(wu, aq) - 128 * ab.s);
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
                const uint8_t sc0 = scales[k * 2 + 0], sc1 = scales[k * 2 + 1];
                const __m256i p = _mm256_dpbusd_epi32(
                    _mm256_setzero_si256(), wu[k],
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + k * 32)));
                sum_ds += static_cast<int32_t>(sc0 & 0xFu) * hsum_i32_128(_mm256_castsi256_si128(p)) +
                          static_cast<int32_t>(sc1 & 0xFu) * hsum_i32_128(_mm256_extracti128_si256(p, 1));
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
        __m256i wu[8];
        uint8_t m = 1;
        for (int g = 0; g < 2; ++g) {
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + g * 32));
            for (int j = 0; j < 4; ++j) {
                const __m256i q2 = _mm256_and_si256(_mm256_srli_epi16(raw, j * 2), mask2);
                const __mmask32 km = _mm256_test_epi8_mask(hm, _mm256_set1_epi8(static_cast<char>(m)));
                wu[g * 4 + j] = _mm256_mask_add_epi8(q2, km, q2, bit4);
                m = static_cast<uint8_t>(m << 1);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
            int32_t sum_i = 0;
            for (int k = 0; k < 8; ++k) {
                const __m256i p = _mm256_dpbusd_epi32(
                    _mm256_setzero_si256(), wu[k],
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + k * 32)));
                const int32_t i0 = hsum_i32_128(_mm256_castsi256_si128(p)) - 4 * ab.bsums[k * 2 + 0];
                const int32_t i1 = hsum_i32_128(_mm256_extracti128_si256(p, 1)) - 4 * ab.bsums[k * 2 + 1];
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
                const __m256i dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu[is], aq);
                sum_ds_v = _mm256_add_epi32(sum_ds_v, _mm256_mullo_epi32(dp, _mm256_set1_epi32(static_cast<int32_t>(sv[is]))));
                sum_ms += static_cast<int32_t>(mv[is]) * (ab.bsums[is * 2 + 0] + ab.bsums[is * 2 + 1]);
            }
            const int32_t sum_ds = hsum_i32_256(sum_ds_v);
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
            const __mmask32 k1 = _mm256_test_epi8_mask(qh, _mm256_set1_epi8(static_cast<char>(u1)));
            const __mmask32 k2 = _mm256_test_epi8_mask(qh, _mm256_set1_epi8(static_cast<char>(u2)));
            const __m256i l = _mm256_and_si256(raw, mask4);
            const __m256i h = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask4);
            wu[j * 2 + 0] = _mm256_mask_add_epi8(l, k1, l, bit16);
            wu[j * 2 + 1] = _mm256_mask_add_epi8(h, k2, h, bit16);
            u1 = static_cast<uint8_t>(u1 << 2);
            u2 = static_cast<uint8_t>(u2 << 2);
        }
        for (int t = 0; t < NT; ++t) {
            const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
            __m256i sum_ds_v = _mm256_setzero_si256();
            int32_t sum_ms = 0;
            for (int is = 0; is < 8; ++is) {
                const __m256i aq = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + is * 32));
                const __m256i dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu[is], aq);
                sum_ds_v = _mm256_add_epi32(sum_ds_v, _mm256_mullo_epi32(dp, _mm256_set1_epi32(static_cast<int32_t>(sv[is]))));
                sum_ms += static_cast<int32_t>(mv[is]) * (ab.bsums[is * 2 + 0] + ab.bsums[is * 2 + 1]);
            }
            const int32_t sum_ds = hsum_i32_256(sum_ds_v);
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
                const __m256i p = _mm256_dpbusd_epi32(
                    _mm256_setzero_si256(), wu[k],
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + k * 32)));
                const int32_t i0 = hsum_i32_128(_mm256_castsi256_si128(p)) - 32 * ab.bsums[k * 2 + 0];
                const int32_t i1 = hsum_i32_128(_mm256_extracti128_si256(p, 1)) - 32 * ab.bsums[k * 2 + 1];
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
        __m256i wu[8];
        for (int ib = 0; ib < 8; ++ib) {
            ls[ib] = static_cast<int>(((sl[ib / 2] >> (4 * (ib % 2))) & 0xFu) |
                                      (((sh >> (2 * ib)) & 3u) << 4)) - 32;
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + ib * 16));
            wu[ib] = i8_to_u8_bias128(_mm256_set_m128i(
                _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask4)),
                _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask4))));
        }
        for (int t = 0; t < NT; ++t) {
            const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
            int32_t sum_i = 0;
            for (int ib = 0; ib < 8; ++ib) {
                const __m256i aq = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + ib * 32));
                const int32_t bsum = ab.bsums[ib * 2 + 0] + ab.bsums[ib * 2 + 1];
                sum_i += ls[ib] * (dot_u8_i8x32_vnni(wu[ib], aq) - 128 * bsum);
            }
            acc[t] += ab.d * d * static_cast<float>(sum_i);
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

// Fast AVX-512 VNNI IQ2/IQ3/IQ1 kernels using masked negate + vpdpbusd.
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
            uint32_t smask = 0;
            for (int l = 0; l < 4; ++l) {
                g64[l] = iq2xxs_grid[aux8[l]];
                smask |= static_cast<uint32_t>(ksigns_iq2xs[(aux[1] >> (7 * l)) & 127u]) << (8 * l);
            }
            const __m256i gu = _mm256_load_si256(reinterpret_cast<const __m256i*>(g64));
            for (int t = 0; t < NT; ++t) {
                const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
                const __m256i aq = apply_signs32_mask(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + ib * 32)), smask);
                acc[t] += ab.d * db * static_cast<float>(dot_u8_i8x32_vnni(gu, aq));
            }
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_iq2_xs_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                             float* out, int out_stride, int r) noexcept {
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
            uint32_t smask = 0;
            for (int l = 0; l < 4; ++l) {
                const uint16_t qv = load_u16(qs + (4 * ib + l) * 2);
                g64[l] = iq2xs_grid[qv & 511u];
                smask |= static_cast<uint32_t>(ksigns_iq2xs[qv >> 9]) << (8 * l);
            }
            const __m256i gu = _mm256_load_si256(reinterpret_cast<const __m256i*>(g64));
            for (int t = 0; t < NT; ++t) {
                const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
                const __m256i aq = apply_signs32_mask(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + ib * 32)), smask);
                const __m256i p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), gu, aq);
                acc[t] += ab.d * (db0 * static_cast<float>(hsum_i32_128(_mm256_castsi256_si128(p))) +
                                  db1 * static_cast<float>(hsum_i32_128(_mm256_extracti128_si256(p, 1))));
            }
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_iq2_s_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                            float* out, int out_stride, int r) noexcept {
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
            const uint32_t smask = load_u32(signs);
            const __m256i gu = _mm256_load_si256(reinterpret_cast<const __m256i*>(g64));
            for (int t = 0; t < NT; ++t) {
                const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
                const __m256i aq = apply_signs32_mask(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + ib * 32)), smask);
                const __m256i p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), gu, aq);
                acc[t] += ab.d * (db0 * static_cast<float>(hsum_i32_128(_mm256_castsi256_si128(p))) +
                                  db1 * static_cast<float>(hsum_i32_128(_mm256_extracti128_si256(p, 1))));
            }
            qs += 4; signs += 4;
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_iq3_xxs_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                              float* out, int out_stride, int r) noexcept {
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
            uint32_t smask = 0;
            for (int l = 0; l < 4; ++l) {
                g32[2 * l + 0] = iq3xxs_grid[qs[2 * l + 0]];
                g32[2 * l + 1] = iq3xxs_grid[qs[2 * l + 1]];
                smask |= static_cast<uint32_t>(ksigns_iq2xs[(aux >> (7 * l)) & 127u]) << (8 * l);
            }
            const __m256i gu = _mm256_load_si256(reinterpret_cast<const __m256i*>(g32));
            for (int t = 0; t < NT; ++t) {
                const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
                const __m256i aq = apply_signs32_mask(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + ib * 32)), smask);
                acc[t] += ab.d * db * static_cast<float>(dot_u8_i8x32_vnni(gu, aq));
            }
            qs += 8;
        }
    }
    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + r] = acc[t];
}

template <int NT>
inline void dot_row_iq3_s_t(const uint8_t* w, int nsb, const CpuFfnActBuf& act, int t0,
                            float* out, int out_stride, int r) noexcept {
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
            const uint32_t smask = load_u32(signs);
            const __m256i gu = _mm256_load_si256(reinterpret_cast<const __m256i*>(g32));
            for (int t = 0; t < NT; ++t) {
                const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
                const __m256i aq = apply_signs32_mask(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + ib * 32)), smask);
                acc[t] += ab.d * db * static_cast<float>(dot_u8_i8x32_vnni(gu, aq));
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
            const __m256i wu = i8_to_u8_bias128(_mm256_load_si256(reinterpret_cast<const __m256i*>(g64)));
            for (int t = 0; t < NT; ++t) {
                const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
                const __m256i aq = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + ib * 32));
                const int32_t asum = ab.bsums[ib * 2 + 0] + ab.bsums[ib * 2 + 1];
                const int32_t isum = dot_u8_i8x32_vnni(wu, aq) - 128 * asum;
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
            const __m256i wu = i8_to_u8_bias128(_mm256_load_si256(reinterpret_cast<const __m256i*>(g64)));
            for (int t = 0; t < NT; ++t) {
                const ActQ8_KBlock& ab = act.q8k[static_cast<size_t>(t0 + t) * nsb + sb];
                const __m256i aq = _mm256_load_si256(reinterpret_cast<const __m256i*>(ab.qs + ib * 32));
                const __m256i p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu, aq);
                const int32_t i0 = hsum_i32_128(_mm256_castsi256_si128(p)) - 128 * ab.bsums[ib * 2 + 0];
                const int32_t i1 = hsum_i32_128(_mm256_extracti128_si256(p, 1)) - 128 * ab.bsums[ib * 2 + 1];
                const __m256i q4 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_set1_epi8(1), aq);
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

} // namespace

bool quantize_acts_avx512(const float* x_f32, int T, int K,
                          bool need_q80, bool need_q8k, CpuFfnActBuf& out) {
    out.T = T;
    out.K = K;
    out.f32 = x_f32;
    out.has_q80 = need_q80 && (K % 32 == 0);
    out.has_q8k = need_q8k && (K % 256 == 0);
    const __m512 c_lo = _mm512_set1_ps(-127.0f);
    const __m512 c_hi = _mm512_set1_ps(127.0f);

    if (out.has_q80) {
        const int nb = K / 32;
        out.q80.resize(static_cast<size_t>(T) * nb);
        for (int t = 0; t < T; ++t) {
            const float* xt = x_f32 + static_cast<size_t>(t) * K;
            ActQ8_0Block* dst = out.q80.data() + static_cast<size_t>(t) * nb;
            for (int b = 0; b < nb; ++b) {
                const __m512 v0 = _mm512_loadu_ps(xt + b * 32);
                const __m512 v1 = _mm512_loadu_ps(xt + b * 32 + 16);
                const float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1)));
                const float d = amax / 127.0f;
                const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                const __m512 vid = _mm512_set1_ps(id);
                const __m512i i0 = _mm512_cvt_roundps_epi32(
                    _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v0, vid), c_lo), c_hi),
                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                const __m512i i1 = _mm512_cvt_roundps_epi32(
                    _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v1, vid), c_lo), c_hi),
                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                _mm_store_si128(reinterpret_cast<__m128i*>(dst[b].qs), _mm512_cvtsepi32_epi8(i0));
                _mm_store_si128(reinterpret_cast<__m128i*>(dst[b].qs + 16), _mm512_cvtsepi32_epi8(i1));
                const int32_t s0 = _mm512_reduce_add_epi32(i0);
                const int32_t s1 = _mm512_reduce_add_epi32(i1);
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
                __m512 vm = _mm512_setzero_ps();
                for (int j = 0; j < 256; j += 16) {
                    vm = _mm512_max_ps(vm, _mm512_abs_ps(_mm512_loadu_ps(xb + j)));
                }
                const float amax = _mm512_reduce_max_ps(vm);
                const float d = amax / 127.0f;
                const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                const __m512 vid = _mm512_set1_ps(id);
                dst[sb].d = d;
                for (int g = 0; g < 16; ++g) {
                    const __m512 v = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_loadu_ps(xb + g * 16), vid), c_lo), c_hi);
                    const __m512i iv = _mm512_cvt_roundps_epi32(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    _mm_store_si128(reinterpret_cast<__m128i*>(dst[sb].qs + g * 16), _mm512_cvtsepi32_epi8(iv));
                    dst[sb].bsums[g] = static_cast<int16_t>(_mm512_reduce_add_epi32(iv));
                }
            }
        }
    }
    return true;
}

bool dot_rows_tile_avx512(int qtype, const void* w_data, size_t w_row_bytes,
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

} // namespace strata::glimmer::detail

#else

namespace strata::glimmer::detail {

bool quantize_acts_avx512(const float*, int, int, bool, bool, CpuFfnActBuf&) { return false; }
bool dot_rows_tile_avx512(int, const void*, size_t, int, int, int,
                          const CpuFfnActBuf&, int, int, float*, int) { return false; }

} // namespace strata::glimmer::detail

#endif
