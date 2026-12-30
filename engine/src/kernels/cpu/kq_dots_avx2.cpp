// kq_dots_avx2.cpp - see kq_dots_avx2.hpp.  Written from FORMAT-SPEC (Q4_K, Q5_1, Q8_0, Q8_K, Q8_1 layouts) and the float composition measured on the
// single-token Avx2 dots of the quant layer (tests/clean_p2/probe_*.cpp, model_*.cpp):
//   * the integer part of a block is exact, in 8 int32 lanes (lane l = elements 4l .. 4l+3 of each 32-element group, scales applied inside the lane);
//   * acc[l] += fma(D, float(lane l)) per block with D = float(d_w) * d_a, blocks in order; the 8 lanes are added as ((l0+l4)+(l2+l6)) + ((l1+l5)+(l3+l7));
//   * Q4_K: min lanes (sub-block pairs) accumulated the same way with dm = float(dmin) * d_a, and the result is the sum minus their tree (k0+k2)+(k1+k3);
//   * Q5_1: the min part sum_b m_w * s_a (sequential float), added to the lane sum; Q8_0: the sign of a weight moves onto the activation (-128 wraps).
#include "kq_dots_avx2.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace strata::kernels::cpu::kqd {

bool kq256_zen3_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_KQ256_ZEN3");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}
static_assert(sizeof(block_q4_K) == 144 && sizeof(block_q6_K) == 210 && sizeof(block_q5_1) == 24 && sizeof(block_q8_0) == 34 && sizeof(block_q8_K) == 292 && sizeof(block_q8_1) == 36,
              "block layouts of the format spec");

namespace {

#if defined(_MSC_VER)
inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h))); }
#else
inline float h2f(uint16_t h) { return _cvtsh_ss(h); }
#endif

inline uint32_t ld32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t ld16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
inline float ldf(const uint8_t* p) { float v; std::memcpy(&v, p, 4); return v; }
inline __m256i ld256(const uint8_t* p) { return _mm256_loadu_si256((const __m256i*)p); }

inline float tree8(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 b = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 1)));
}
// the four min lanes sit in the even lanes: (k0 + k2) + (k1 + k3)
inline float tree4_even(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_movehl_ps(a, a)));
}
inline __m256i madd_group(__m256i u8, __m256i s8, __m256i scale16) { return _mm256_madd_epi16(_mm256_maddubs_epi16(u8, s8), scale16); }
inline __m256 acc_step(__m256 acc, float D, __m256i lanes) { return _mm256_fmadd_ps(_mm256_set1_ps(D), _mm256_cvtepi32_ps(lanes), acc); }

}  // namespace

// Opt-in Zen 3 (STRATA_KQ256_ZEN3=1) register-aware multi-token templates (NT=1..8):
//   * Q4_K / Q6_K: unpack 1 weight sub-group at a time and accumulate exact int32 lanes across NT tokens so the hot
//     madd loop stays inside AVX2's 16 YMM registers without spilling w[8]/scv[8]; FP32 acc_step order is unchanged.
//   * Q5_1: single weight pass up to NT=8 (eliminates the stock t0 += 4 double weight read for nt=5..8).
namespace {

template<int NT>
inline void q4k_dot_zen3_t(const uint8_t* xr, int nb, const void* const* act, float* res) {
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    alignas(32) __m256 acc[NT];
    alignas(32) __m256 accm[NT];
    for (int t = 0; t < NT; ++t) acc[t] = accm[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 144;
        if (i + 3 < nb) {
            _mm_prefetch((const char*)(xb + 3 * 144), _MM_HINT_T0);
            _mm_prefetch((const char*)(xb + 3 * 144 + 64), _MM_HINT_T0);
        }
        const uint32_t u0 = ld32(xb + 4), u1 = ld32(xb + 8), u2 = ld32(xb + 12);
        const uint32_t sc_lo = u0 & 0x3f3f3f3fu, m_lo = u1 & 0x3f3f3f3fu;
        const uint32_t sc_hi = (u2 & 0x0f0f0f0fu) | (((u0 >> 6) & 0x03030303u) << 4);
        const uint32_t m_hi = ((u2 >> 4) & 0x0f0f0f0fu) | (((u1 >> 6) & 0x03030303u) << 4);
        const __m256i scd = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)((uint64_t)sc_lo | ((uint64_t)sc_hi << 32))));
        alignas(32) uint32_t sc32[8];
        _mm256_store_si256((__m256i*)sc32, _mm256_or_si256(scd, _mm256_slli_epi32(scd, 16)));
        const __m256i mm = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)((uint64_t)m_lo | ((uint64_t)m_hi << 32))));

        __m256i s[NT];
        for (int t = 0; t < NT; ++t) s[t] = _mm256_setzero_si256();

        const size_t yoff = (size_t)i * 292;
        for (int g = 0; g < 4; ++g) {
            const __m256i q = ld256(xb + 16 + 32 * g);
            const __m256i w0 = _mm256_and_si256(q, lowmask);
            const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(q, 4), lowmask);
            const __m256i sc0 = _mm256_set1_epi32((int)sc32[2 * g]);
            const __m256i sc1 = _mm256_set1_epi32((int)sc32[2 * g + 1]);
            const size_t aoff = yoff + 4 + (size_t)(64 * g);
            for (int t = 0; t < NT; ++t) {
                const uint8_t* a = (const uint8_t*)act[t] + aoff;
                s[t] = _mm256_add_epi32(s[t], madd_group(w0, ld256(a), sc0));
                s[t] = _mm256_add_epi32(s[t], madd_group(w1, ld256(a + 32), sc1));
            }
        }
        const float dw = h2f(ld16(xb)), dmin = h2f(ld16(xb + 2));
        for (int t = 0; t < NT; ++t) {
            const uint8_t* yb = (const uint8_t*)act[t] + yoff;
            const float da = ldf(yb);
            acc[t] = acc_step(acc[t], dw * da, s[t]);
            const __m256i bs = ld256(yb + 260);
            const __m256i p = _mm256_madd_epi16(_mm256_add_epi16(bs, _mm256_srli_epi32(bs, 16)), mm);
            const __m256i v = _mm256_add_epi32(p, _mm256_srli_epi64(p, 32));
            accm[t] = _mm256_fmadd_ps(_mm256_set1_ps(dmin * da), _mm256_cvtepi32_ps(v), accm[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = tree8(acc[t]) - tree4_even(accm[t]);
}

template<int NT>
inline void q6k_dot_zen3_t(const uint8_t* xr, int nb, const void* const* act, float* res) {
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i hmask = _mm256_set1_epi8(0x30);
    const __m256i pick = _mm256_set_epi8(3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2,
                                         1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0);
    alignas(32) __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 210;
        if (i + 3 < nb) {
            _mm_prefetch((const char*)(xb + 3 * 210), _MM_HINT_T0);
            _mm_prefetch((const char*)(xb + 3 * 210 + 128), _MM_HINT_T0);
        }
        const uint8_t* ql = xb;
        const uint8_t* qh = xb + 128;
        alignas(32) int16_t sc16[16];
        const __m256i sc16v = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(xb + 192)));
        _mm256_store_si256((__m256i*)sc16, sc16v);

        __m256i s[NT];
        for (int t = 0; t < NT; ++t) s[t] = _mm256_setzero_si256();

        const size_t yoff = (size_t)i * 292;
        for (int h = 0; h < 2; ++h) {
            const __m256i a = ld256(ql + 64 * h);
            const __m256i hb = ld256(qh + 32 * h);
            const size_t base = yoff + 4 + (size_t)(128 * h);
            {
                const __m256i w0 = _mm256_or_si256(_mm256_and_si256(a, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb, 4), hmask));
                int32_t pr0;
                std::memcpy(&pr0, &sc16[8 * h + 0], 4);
                const __m256i sc0 = _mm256_shuffle_epi8(_mm256_set1_epi32(pr0), pick);
                for (int t = 0; t < NT; ++t)
                    s[t] = _mm256_add_epi32(s[t], madd_group(w0, ld256((const uint8_t*)act[t] + base), sc0));
            }
            {
                const __m256i w2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), lowmask), _mm256_and_si256(hb, hmask));
                int32_t pr2;
                std::memcpy(&pr2, &sc16[8 * h + 4], 4);
                const __m256i sc2 = _mm256_shuffle_epi8(_mm256_set1_epi32(pr2), pick);
                for (int t = 0; t < NT; ++t)
                    s[t] = _mm256_add_epi32(s[t], madd_group(w2, ld256((const uint8_t*)act[t] + base + 64), sc2));
            }
            const __m256i b = ld256(ql + 64 * h + 32);
            {
                const __m256i w1 = _mm256_or_si256(_mm256_and_si256(b, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb, 2), hmask));
                int32_t pr1;
                std::memcpy(&pr1, &sc16[8 * h + 2], 4);
                const __m256i sc1 = _mm256_shuffle_epi8(_mm256_set1_epi32(pr1), pick);
                for (int t = 0; t < NT; ++t)
                    s[t] = _mm256_add_epi32(s[t], madd_group(w1, ld256((const uint8_t*)act[t] + base + 32), sc1));
            }
            {
                const __m256i w3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 4), lowmask), _mm256_and_si256(_mm256_srli_epi16(hb, 2), hmask));
                int32_t pr3;
                std::memcpy(&pr3, &sc16[8 * h + 6], 4);
                const __m256i sc3 = _mm256_shuffle_epi8(_mm256_set1_epi32(pr3), pick);
                for (int t = 0; t < NT; ++t)
                    s[t] = _mm256_add_epi32(s[t], madd_group(w3, ld256((const uint8_t*)act[t] + base + 96), sc3));
            }
        }
        const float dw = h2f(ld16(xb + 208));
        for (int t = 0; t < NT; ++t) {
            const uint8_t* yb = (const uint8_t*)act[t] + yoff;
            const float da = ldf(yb);
            const __m256i bias = _mm256_madd_epi16(ld256(yb + 260), sc16v);
            const __m256i lanes = _mm256_sub_epi32(s[t], _mm256_slli_epi32(bias, 5));
            acc[t] = acc_step(acc[t], dw * da, lanes);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = tree8(acc[t]);
}

inline __m256i q5_1_codes_zen3(const uint8_t* xb) {
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i bitsel = _mm256_set1_epi64x((long long)0x8040201008040201ull);
    const __m256i sel = _mm256_set_epi8(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m128i raw = _mm_loadu_si128((const __m128i*)(xb + 8));
    const __m256i nib = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), lowmask);
    const __m256i bits = _mm256_shuffle_epi8(_mm256_set1_epi32((int)ld32(xb + 4)), sel);
    const __m256i fifth = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bits, bitsel), bitsel), _mm256_set1_epi8(0x10));
    return _mm256_or_si256(nib, fifth);
}

template<int NT>
inline void q5_1_dot_zen3_t(const uint8_t* xr, int nb, const void* const* act, float* res) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[NT];
    float summs[NT];
    for (int t = 0; t < NT; ++t) {
        acc[t] = _mm256_setzero_ps();
        summs[t] = 0.f;
    }
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 24;
        if ((i & 3) == 0 && i + 8 < nb) _mm_prefetch((const char*)(xb + 8 * 24), _MM_HINT_T0);
        const __m256i q5 = q5_1_codes_zen3(xb);
        const float dw = h2f(ld16(xb)), mw = h2f(ld16(xb + 2));
        for (int t = 0; t < NT; ++t) {
            const uint8_t* yb = (const uint8_t*)act[t] + (size_t)i * 36;
            const __m256i lanes = _mm256_madd_epi16(_mm256_maddubs_epi16(q5, ld256(yb + 4)), ones);
            acc[t] = acc_step(acc[t], dw * h2f(ld16(yb)), lanes);
            summs[t] += mw * h2f(ld16(yb + 2));
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = tree8(acc[t]) + summs[t];
}

template<int NT>
inline void q4k_gu_chunk_zen3(const uint8_t* blob, size_t gu_row, size_t up_off, int nb, const void* const* act,
                              float* const* ff, int r0, int r1) {
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        q4k_dot_zen3_t<NT>(blob + (size_t)r * gu_row, nb, act, g);
        q4k_dot_zen3_t<NT>(blob + up_off + (size_t)r * gu_row, nb, act, u);
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template<int NT>
inline void q4k_rows_chunk_zen3(const uint8_t* w, size_t row_bytes, int nb, const void* const* act,
                                float* const* out, int r0, int r1) {
    float s[NT];
    for (int r = r0; r < r1; ++r) {
        q4k_dot_zen3_t<NT>(w + (size_t)r * row_bytes, nb, act, s);
        for (int t = 0; t < NT; ++t) out[t][r] = s[t];
    }
}

template<int NT>
inline void q6k_gu_chunk_zen3(const uint8_t* blob, size_t gu_row, size_t up_off, int nb, const void* const* act,
                              float* const* ff, int r0, int r1) {
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        q6k_dot_zen3_t<NT>(blob + (size_t)r * gu_row, nb, act, g);
        q6k_dot_zen3_t<NT>(blob + up_off + (size_t)r * gu_row, nb, act, u);
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

template<int NT>
inline void q6k_rows_chunk_zen3(const uint8_t* w, size_t row_bytes, int nb, const void* const* act,
                                float* const* out, int r0, int r1) {
    float s[NT];
    for (int r = r0; r < r1; ++r) {
        q6k_dot_zen3_t<NT>(w + (size_t)r * row_bytes, nb, act, s);
        for (int t = 0; t < NT; ++t) out[t][r] = s[t];
    }
}

}  // namespace

// ============================================================================================================================================
// Q4_K x Q8_K
// ============================================================================================================================================
void q4k_dot(const block_q4_K* x, int nb, const void* const* act, int nt, float* res) {
    if (kq256_zen3_enabled()) {
        const uint8_t* xr = (const uint8_t*)x;
        switch (nt) {
            case 1: q4k_dot_zen3_t<1>(xr, nb, act, res); return;
            case 2: q4k_dot_zen3_t<2>(xr, nb, act, res); return;
            case 3: q4k_dot_zen3_t<3>(xr, nb, act, res); return;
            case 4: q4k_dot_zen3_t<4>(xr, nb, act, res); return;
            case 5: q4k_dot_zen3_t<5>(xr, nb, act, res); return;
            case 6: q4k_dot_zen3_t<6>(xr, nb, act, res); return;
            case 7: q4k_dot_zen3_t<7>(xr, nb, act, res); return;
            case 8: q4k_dot_zen3_t<8>(xr, nb, act, res); return;
            default: break;
        }
    }
    const uint8_t* xr = (const uint8_t*)x;
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    __m256 acc[8], accm[8];
    for (int t = 0; t < nt; ++t) acc[t] = accm[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 144;
        // 6-bit scales and mins (12 bytes): sc32[j] = scale j in both halves of a 32-bit word, mm = the mins as 32-bit words
        const uint32_t u0 = ld32(xb + 4), u1 = ld32(xb + 8), u2 = ld32(xb + 12);
        const uint32_t sc_lo = u0 & 0x3f3f3f3fu, m_lo = u1 & 0x3f3f3f3fu;
        const uint32_t sc_hi = (u2 & 0x0f0f0f0fu) | (((u0 >> 6) & 0x03030303u) << 4);
        const uint32_t m_hi = ((u2 >> 4) & 0x0f0f0f0fu) | (((u1 >> 6) & 0x03030303u) << 4);
        const __m256i scd = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)((uint64_t)sc_lo | ((uint64_t)sc_hi << 32))));
        alignas(32) uint32_t sc32[8];
        _mm256_store_si256((__m256i*)sc32, _mm256_or_si256(scd, _mm256_slli_epi32(scd, 16)));
        const __m256i mm = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)((uint64_t)m_lo | ((uint64_t)m_hi << 32))));
        // the weights' nibbles, unpacked once for all tokens: sub-block 2g from the low and 2g + 1 from the high nibbles of qs[32g .. 32g+31]
        __m256i w[8];
        for (int g = 0; g < 4; ++g) {
            const __m256i q = ld256(xb + 16 + 32 * g);
            w[2 * g] = _mm256_and_si256(q, lowmask);
            w[2 * g + 1] = _mm256_and_si256(_mm256_srli_epi16(q, 4), lowmask);
        }
        const float dw = h2f(ld16(xb)), dmin = h2f(ld16(xb + 2));
        for (int t = 0; t < nt; ++t) {
            const uint8_t* yb = (const uint8_t*)act[t] + (size_t)i * 292;
            const float da = ldf(yb);
            __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
            for (int g = 0; g < 4; ++g) {
                s0 = _mm256_add_epi32(s0, madd_group(w[2 * g], ld256(yb + 4 + 64 * g), _mm256_set1_epi32((int)sc32[2 * g])));
                s1 = _mm256_add_epi32(s1, madd_group(w[2 * g + 1], ld256(yb + 4 + 64 * g + 32), _mm256_set1_epi32((int)sc32[2 * g + 1])));
            }
            acc[t] = acc_step(acc[t], dw * da, _mm256_add_epi32(s0, s1));
            // min lanes: m_j * (bsums[2j] + bsums[2j+1]) with the pair added as 16-bit integers; lane k = j = 2k and 2k + 1 added
            const __m256i bs = ld256(yb + 260);
            const __m256i p = _mm256_madd_epi16(_mm256_add_epi16(bs, _mm256_srli_epi32(bs, 16)), mm);
            const __m256i v = _mm256_add_epi32(p, _mm256_srli_epi64(p, 32));
            accm[t] = _mm256_fmadd_ps(_mm256_set1_ps(dmin * da), _mm256_cvtepi32_ps(v), accm[t]);
        }
    }
    for (int t = 0; t < nt; ++t) res[t] = tree8(acc[t]) - tree4_even(accm[t]);
}

// ============================================================================================================================================
// Q6_K x Q8_K : 210-byte blocks (ql[128], qh[64], scales[16] int8, d half), bit-identical to dot_q6_K_q8_K_opt
// ============================================================================================================================================
void q6k_dot(const block_q6_K* x, int nb, const void* const* act, int nt, float* res) {
    if (kq256_zen3_enabled()) {
        const uint8_t* xr = (const uint8_t*)x;
        switch (nt) {
            case 1: q6k_dot_zen3_t<1>(xr, nb, act, res); return;
            case 2: q6k_dot_zen3_t<2>(xr, nb, act, res); return;
            case 3: q6k_dot_zen3_t<3>(xr, nb, act, res); return;
            case 4: q6k_dot_zen3_t<4>(xr, nb, act, res); return;
            case 5: q6k_dot_zen3_t<5>(xr, nb, act, res); return;
            case 6: q6k_dot_zen3_t<6>(xr, nb, act, res); return;
            case 7: q6k_dot_zen3_t<7>(xr, nb, act, res); return;
            case 8: q6k_dot_zen3_t<8>(xr, nb, act, res); return;
            default: break;
        }
    }
    const uint8_t* xr = (const uint8_t*)x;
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i hmask = _mm256_set1_epi8(0x30);
    const __m256i pick = _mm256_set_epi8(3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2,
                                         1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0);
    __m256 acc[8];
    for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 210;
        _mm_prefetch((const char*)(xb + 3 * 210), _MM_HINT_T0);
        _mm_prefetch((const char*)(xb + 3 * 210 + 128), _MM_HINT_T0);
        const uint8_t* ql = xb;
        const uint8_t* qh = xb + 128;
        alignas(32) int16_t sc16[16];
        const __m256i sc16v = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(xb + 192)));
        _mm256_store_si256((__m256i*)sc16, sc16v);
        __m256i w[8], scv[8];
        for (int h = 0; h < 2; ++h) {
            const __m256i a = ld256(ql + 64 * h);
            const __m256i b = ld256(ql + 64 * h + 32);
            const __m256i hb = ld256(qh + 32 * h);
            w[4 * h + 0] = _mm256_or_si256(_mm256_and_si256(a, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb, 4), hmask));
            w[4 * h + 1] = _mm256_or_si256(_mm256_and_si256(b, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb, 2), hmask));
            w[4 * h + 2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), lowmask), _mm256_and_si256(hb, hmask));
            w[4 * h + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 4), lowmask), _mm256_and_si256(_mm256_srli_epi16(hb, 2), hmask));
            for (int k = 0; k < 4; ++k) {
                int32_t pr;
                std::memcpy(&pr, &sc16[8 * h + 2 * k], 4);
                scv[4 * h + k] = _mm256_shuffle_epi8(_mm256_set1_epi32(pr), pick);
            }
        }
        const float dw = h2f(ld16(xb + 208));
        for (int t = 0; t < nt; ++t) {
            const uint8_t* yb = (const uint8_t*)act[t] + (size_t)i * 292;
            const float da = ldf(yb);
            __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
            for (int h = 0; h < 2; ++h) {
                const uint8_t* aq = yb + 4 + 128 * h;
                s0 = _mm256_add_epi32(s0, madd_group(w[4 * h + 0], ld256(aq),      scv[4 * h + 0]));
                s1 = _mm256_add_epi32(s1, madd_group(w[4 * h + 1], ld256(aq + 32), scv[4 * h + 1]));
                s0 = _mm256_add_epi32(s0, madd_group(w[4 * h + 2], ld256(aq + 64), scv[4 * h + 2]));
                s1 = _mm256_add_epi32(s1, madd_group(w[4 * h + 3], ld256(aq + 96), scv[4 * h + 3]));
            }
            const __m256i bias = _mm256_madd_epi16(ld256(yb + 260), sc16v);
            const __m256i lanes = _mm256_sub_epi32(_mm256_add_epi32(s0, s1), _mm256_slli_epi32(bias, 5));
            acc[t] = acc_step(acc[t], dw * da, lanes);
        }
    }
    for (int t = 0; t < nt; ++t) res[t] = tree8(acc[t]);
}

// ============================================================================================================================================
// Q5_1 x Q8_1 : 24-byte weight blocks (d, m, qh[4], qs[16]) against 36-byte activation blocks (d, s, qs[32])
// ============================================================================================================================================
void q5_1_dot_nt(const block_q5_1* x, int nb, const void* const* act, int nt, float* res) {
    if (kq256_zen3_enabled()) {
        const uint8_t* xr = (const uint8_t*)x;
        for (int t0 = 0; t0 < nt; t0 += 8) {
            const int n = (nt - t0) < 8 ? (nt - t0) : 8;
            switch (n) {
                case 1: q5_1_dot_zen3_t<1>(xr, nb, act + t0, res + t0); break;
                case 2: q5_1_dot_zen3_t<2>(xr, nb, act + t0, res + t0); break;
                case 3: q5_1_dot_zen3_t<3>(xr, nb, act + t0, res + t0); break;
                case 4: q5_1_dot_zen3_t<4>(xr, nb, act + t0, res + t0); break;
                case 5: q5_1_dot_zen3_t<5>(xr, nb, act + t0, res + t0); break;
                case 6: q5_1_dot_zen3_t<6>(xr, nb, act + t0, res + t0); break;
                case 7: q5_1_dot_zen3_t<7>(xr, nb, act + t0, res + t0); break;
                default: q5_1_dot_zen3_t<8>(xr, nb, act + t0, res + t0); break;
            }
        }
        return;
    }
    const uint8_t* xr = (const uint8_t*)x;
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i bitsel = _mm256_set1_epi64x((long long)0x8040201008040201ull);   // bit (k mod 8) in byte k
    const __m256i pick = _mm256_set_epi64x(0x0303030303030303ll, 0x0202020202020202ll, 0x0101010101010101ll, 0x0000000000000000ll);   // byte k of the 32-bit mask -> element k
    const __m256i ones = _mm256_set1_epi16(1);
    // the mask expansion needs, per element e, byte e / 8 of qh: lane 0 (elements 0..15) uses qh bytes 0, 1 and lane 1 (elements 16..31) bytes 2, 3
    const __m256i sel = _mm256_set_epi8(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    (void)pick;
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int n = (nt - t0) < 4 ? (nt - t0) : 4;
        __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
        float summs[4] = {0.f, 0.f, 0.f, 0.f};
        for (int i = 0; i < nb; ++i) {
            const uint8_t* xb = xr + (size_t)i * 24;
            // element e (0..31): nibble of qs[e % 16] (low for e < 16, high otherwise) plus 16 * bit e of qh
            const __m128i raw = _mm_loadu_si128((const __m128i*)(xb + 8));
            const __m256i nib = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), lowmask);
            const __m256i bits = _mm256_shuffle_epi8(_mm256_set1_epi32((int)ld32(xb + 4)), sel);
            const __m256i fifth = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bits, bitsel), bitsel), _mm256_set1_epi8(0x10));
            const __m256i q5 = _mm256_or_si256(nib, fifth);
            const float dw = h2f(ld16(xb)), mw = h2f(ld16(xb + 2));
            for (int t = 0; t < n; ++t) {
                const uint8_t* yb = (const uint8_t*)act[t0 + t] + (size_t)i * 36;
                const __m256i lanes = _mm256_madd_epi16(_mm256_maddubs_epi16(q5, ld256(yb + 4)), ones);
                acc[t] = acc_step(acc[t], dw * h2f(ld16(yb)), lanes);
                summs[t] += mw * h2f(ld16(yb + 2));
            }
        }
        for (int t = 0; t < n; ++t) res[t0 + t] = tree8(acc[t]) + summs[t];
    }
}

// ============================================================================================================================================
// Q8_0 x Q8_0
// ============================================================================================================================================
namespace {

// The 32-element down formats can keep a short projection's activation tile on
// the worker's stack. Convert its scales and Q8_1 sums once for the row range.
template<int NT, bool Q51>
void down_tile(const uint8_t* w, size_t stride, int nb, const void* const* act, float* const* out, int r0, int r1) {
    __m256i codes[32][NT];
    float ds[32][NT], sums[32][NT];
    for (int i = 0; i < nb; ++i) {
        for (int t = 0; t < NT; ++t) {
            const auto* a = static_cast<const uint8_t*>(act[t]) + (Q51 ? 36 : 34) * i;
            ds[i][t] = h2f(ld16(a));
            if constexpr (Q51) sums[i][t] = h2f(ld16(a + 2));
            codes[i][t] = ld256(a + (Q51 ? 4 : 2));
        }
    }
    auto block = [&](int r, auto width) {
        constexpr int NR = decltype(width)::value;
        __m256 acc[NR][NT] = {};
        float m[NR][NT] = {};
        for (int i = 0; i < nb; ++i) {
            for (int k = 0; k < NR; ++k) {
                const auto* b = w + size_t(r + k) * stride + i * (Q51 ? 24 : 34);
                const float d = h2f(ld16(b));
                __m256i weight, signed_w;
                if constexpr (Q51) {
                    weight = q5_1_codes_zen3(b);
                } else {
                    signed_w = ld256(b + 2);
                    weight = _mm256_sign_epi8(signed_w, signed_w);
                }
                for (int t = 0; t < NT; ++t) {
                    __m256i a = codes[i][t];
                    if constexpr (Q51) m[k][t] += h2f(ld16(b + 2)) * sums[i][t];
                    else a = _mm256_sign_epi8(a, signed_w);
                    const auto lanes = madd_group(weight, a, _mm256_set1_epi16(1));
                    acc[k][t] = acc_step(acc[k][t], d * ds[i][t], lanes);
                }
            }
        }
        for (int k = 0; k < NR; ++k) {
            for (int t = 0; t < NT; ++t) {
                float v = tree8(acc[k][t]);
                if constexpr (Q51) v += m[k][t];
                out[t][r + k] = v;
            }
        }
    };
    int r = r0;
    // Two Q8_0 rows expose four independent accumulators at width two.
    if constexpr (NT == 2 && !Q51) {
        for (; r + 1 < r1; r += 2) block(r, std::integral_constant<int, 2>{});
    }
    for (; r < r1; ++r) block(r, std::integral_constant<int, 1>{});
}

}  // namespace

bool short_down_rows_zen3(int type, const uint8_t* w, size_t stride, int n, const void* const* act, int nt,
                          float* const* out, int r0, int r1) {
    if (nt == 1 && type == 7 && n == 512 && r1 - r0 >= 8) {
        down_tile<1, true>(w, stride, n / 32, act, out, r0, r1);
        return true;
    }
    if ((type != 7 && type != 8) || n <= 0 || n > 1024 || n % 32 || nt < 2 || nt > 4 || r1 - r0 < 8) return false;
    auto run = [&](auto count) {
        constexpr int width = decltype(count)::value;
        if (type == 7) down_tile<width, true>(w, stride, n / 32, act, out, r0, r1);
        else down_tile<width, false>(w, stride, n / 32, act, out, r0, r1);
    };
    switch (nt) {
        case 2: run(std::integral_constant<int, 2>{}); break;
        case 3: run(std::integral_constant<int, 3>{}); break;
        case 4: run(std::integral_constant<int, 4>{}); break;
    }
    return true;
}

void q8_0_dot_nt(const block_q8_0* x, int nb, const void* const* act, int nt, float* res) {
    const uint8_t* xr = (const uint8_t*)x;
    const __m256i ones = _mm256_set1_epi16(1);
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int n = (nt - t0) < 4 ? (nt - t0) : 4;
        __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
        for (int i = 0; i < nb; ++i) {
            const uint8_t* xb = xr + (size_t)i * 34;
            const __m256i w = ld256(xb + 2);
            const __m256i aw = _mm256_sign_epi8(w, w);          // |w| (128 for -128, read as unsigned)
            const float dw = h2f(ld16(xb));
            for (int t = 0; t < n; ++t) {
                const uint8_t* yb = (const uint8_t*)act[t0 + t] + (size_t)i * 34;
                const __m256i sy = _mm256_sign_epi8(ld256(yb + 2), w);   // y with the sign of w (-128 under a negative w wraps)
                acc[t] = acc_step(acc[t], dw * h2f(ld16(yb)), _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sy), ones));
            }
        }
        for (int t = 0; t < n; ++t) res[t0 + t] = tree8(acc[t]);
    }
}

void q4k_gu_rows_zen3(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                      float* const* ff, int r0, int r1) {
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int m = (nt - t0) < 8 ? (nt - t0) : 8;
        switch (m) {
            case 1: q4k_gu_chunk_zen3<1>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 2: q4k_gu_chunk_zen3<2>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 3: q4k_gu_chunk_zen3<3>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 4: q4k_gu_chunk_zen3<4>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 5: q4k_gu_chunk_zen3<5>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 6: q4k_gu_chunk_zen3<6>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 7: q4k_gu_chunk_zen3<7>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            default: q4k_gu_chunk_zen3<8>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
        }
    }
}

void q4k_rows_zen3(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                   int r0, int r1) {
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int m = (nt - t0) < 8 ? (nt - t0) : 8;
        switch (m) {
            case 1: q4k_rows_chunk_zen3<1>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 2: q4k_rows_chunk_zen3<2>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 3: q4k_rows_chunk_zen3<3>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 4: q4k_rows_chunk_zen3<4>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 5: q4k_rows_chunk_zen3<5>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 6: q4k_rows_chunk_zen3<6>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 7: q4k_rows_chunk_zen3<7>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            default: q4k_rows_chunk_zen3<8>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
        }
    }
}

void q6k_gu_rows_zen3(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                      float* const* ff, int r0, int r1) {
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int m = (nt - t0) < 8 ? (nt - t0) : 8;
        switch (m) {
            case 1: q6k_gu_chunk_zen3<1>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 2: q6k_gu_chunk_zen3<2>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 3: q6k_gu_chunk_zen3<3>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 4: q6k_gu_chunk_zen3<4>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 5: q6k_gu_chunk_zen3<5>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 6: q6k_gu_chunk_zen3<6>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            case 7: q6k_gu_chunk_zen3<7>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
            default: q6k_gu_chunk_zen3<8>(blob, gu_row, up_off, nb, act + t0, ff + t0, r0, r1); break;
        }
    }
}

void q6k_rows_zen3(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                   int r0, int r1) {
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int m = (nt - t0) < 8 ? (nt - t0) : 8;
        switch (m) {
            case 1: q6k_rows_chunk_zen3<1>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 2: q6k_rows_chunk_zen3<2>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 3: q6k_rows_chunk_zen3<3>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 4: q6k_rows_chunk_zen3<4>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 5: q6k_rows_chunk_zen3<5>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 6: q6k_rows_chunk_zen3<6>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            case 7: q6k_rows_chunk_zen3<7>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
            default: q6k_rows_chunk_zen3<8>(w, row_bytes, nb, act + t0, out + t0, r0, r1); break;
        }
    }
}

}  // namespace strata::kernels::cpu::kqd
