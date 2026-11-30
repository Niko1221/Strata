// The x86 vector tiers of Strata's own CPU row kernels.  Included by own_rows_avx2.cpp (OWN_VNNI 0: AVX2 + F16C) and
// own_rows_vnni.cpp (OWN_VNNI 1: the same with AVX-512 VNNI byte dot products on 256-bit registers).  Clean-room, see
// own_rows.hpp for the arithmetic they must reproduce bit for bit: exact int32 sums, then the fixed fp32 sequence
// (no fused multiply-add: the including files compile with -ffp-contract=off / #pragma fp_contract(off)).
#include "strata/hy4flash_gguf/cpu/own_rows.hpp"

#include "own/act_format.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

#ifndef OWN_VNNI
#error "define OWN_VNNI to 0 or 1 before including own_rows_x86.inc"
#endif

namespace strata::hy4_flash::cpu::own_rows {
using own::ActBlock;
namespace {

static_assert(sizeof(ActBlock) == 40, "the gathers below assume a 10-float stride");

inline int imin(int a, int b) { return a < b ? a : b; }   // (not std::min: no weak symbol from a TU with wider ISA flags)
inline const ActBlock* ab(const void* p) { return static_cast<const ActBlock*>(p); }
inline std::uint16_t rd16(const std::uint8_t* p) { return static_cast<std::uint16_t>(p[0] | (p[1] << 8)); }
inline float h2f(std::uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }
inline __m256i load256(const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); }

/// 8 int32 lanes whose sum is the exact dot product of 32 unsigned (u) by 32 signed (s) bytes.
inline __m256i dot_u8s8(__m256i u, __m256i s) {
#if OWN_VNNI
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, s);
#else
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
#endif
}

/// lane j of the result = the sum of the 8 lanes of v[j]
inline __m256i reduce8(const __m256i* v) {
    const __m256i s01 = _mm256_hadd_epi32(v[0], v[1]), s23 = _mm256_hadd_epi32(v[2], v[3]);
    const __m256i s45 = _mm256_hadd_epi32(v[4], v[5]), s67 = _mm256_hadd_epi32(v[6], v[7]);
    const __m256i a = _mm256_hadd_epi32(s01, s23), b = _mm256_hadd_epi32(s45, s67);
    const __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
    const __m128i hi = _mm_add_epi32(_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

inline int hsum_epi32(__m256i v) {
    const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    const __m128i t = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1)));
}

/// ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7))
inline float tree8(__m256 acc) {
    __m256 h = _mm256_hadd_ps(acc, acc);
    h = _mm256_hadd_ps(h, h);
    return _mm_cvtss_f32(_mm256_castps256_ps128(h)) + _mm_cvtss_f32(_mm256_extractf128_ps(h, 1));
}

inline float tree8(const float* l) { return ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7])); }

inline __m256 gather_d(const ActBlock* a) {
    return _mm256_i32gather_ps(reinterpret_cast<const float*>(a), _mm256_setr_epi32(0, 10, 20, 30, 40, 50, 60, 70), 4);
}
inline __m256 gather_s(const ActBlock* a) {
    return _mm256_i32gather_ps(reinterpret_cast<const float*>(a) + 1, _mm256_setr_epi32(0, 10, 20, 30, 40, 50, 60, 70), 4);
}

// ---- the activation quantiser (rule E), equal to the scalar tier bit for bit ----------------------------------------
void quant_x86(const float* x, std::int64_t k, void* out) {
    ActBlock* o = static_cast<ActBlock*>(out);
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 signmask = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(0x80000000u)));
    const __m256 half = _mm256_set1_ps(0.5f), lim = _mm256_set1_ps(127.0f), nlim = _mm256_set1_ps(-127.0f);
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (std::int64_t b = 0; b < k / 32; ++b) {
        const float* xb = x + 32 * b;
        __m256 v[4];
        for (int i = 0; i < 4; ++i) v[i] = _mm256_loadu_ps(xb + 8 * i);
        __m256 m = _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(v[0], absmask), _mm256_and_ps(v[1], absmask)),
                                 _mm256_max_ps(_mm256_and_ps(v[2], absmask), _mm256_and_ps(v[3], absmask)));
        m = _mm256_max_ps(m, _mm256_permute2f128_ps(m, m, 1));
        m = _mm256_max_ps(m, _mm256_shuffle_ps(m, m, 0x4E));
        m = _mm256_max_ps(m, _mm256_shuffle_ps(m, m, 0xB1));
        const float amax = _mm_cvtss_f32(_mm256_castps256_ps128(m));
        if (amax >= 1e-30f) {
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
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(o[b].q), _mm256_permutevar8x32_epi32(p, order));
            o[b].d = amax / 127.0f;
            // THE ONE PLACE the vector tier forms s (same as the scalar tier): s = d * float(sum of the rounded integers)
            o[b].s = o[b].d * static_cast<float>(hsum_epi32(_mm256_add_epi32(_mm256_add_epi32(q[0], q[1]), _mm256_add_epi32(q[2], q[3]))));
        } else {  // an all-zero block (or one below 1e-30, flushed): no integers, scale 0
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(o[b].q), _mm256_setzero_si256());
            o[b].d = 0.0f;
            o[b].s = 0.0f;
        }
    }
}

// ---- Q4_K ------------------------------------------------------------------------------------------------------------
void q4k_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
              float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    const __m256i m4 = _mm256_set1_epi8(15);
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        for (int r = r0; r < r1; ++r) {
            __m256 acc[kMaxTokens];
            for (int t = 0; t < nn; ++t) acc[t] = _mm256_setzero_ps();
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 144;
                const float d = h2f(rd16(blk)), dmin = h2f(rd16(blk + 2));
                const std::uint8_t* s = blk + 4;
                std::uint8_t sc8[8], mn8[8];
                for (int j = 0; j < 4; ++j) {
                    sc8[j] = s[j] & 63;
                    mn8[j] = s[j + 4] & 63;
                }
                for (int j = 4; j < 8; ++j) {
                    sc8[j] = static_cast<std::uint8_t>((s[j + 4] & 15) | ((s[j - 4] >> 6) << 4));
                    mn8[j] = static_cast<std::uint8_t>((s[j + 4] >> 4) | ((s[j] >> 6) << 4));
                }
                const __m256 dsc = _mm256_mul_ps(
                    _mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sc8)))));
                const __m256 dmm = _mm256_mul_ps(
                    _mm256_set1_ps(dmin), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(mn8)))));
                __m256i wv[8];
                for (int g = 0; g < 4; ++g) {
                    const __m256i raw = load256(blk + 16 + 32 * g);
                    wv[2 * g] = _mm256_and_si256(raw, m4);
                    wv[2 * g + 1] = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
                }
                for (int t = 0; t < nn; ++t) {
                    const ActBlock* a = ab(act[t0 + t]) + 8 * sb;
                    __m256i v[8];
                    for (int j = 0; j < 8; ++j) v[j] = dot_u8s8(wv[j], load256(a[j].q));
                    const __m256 isum = _mm256_cvtepi32_ps(reduce8(v));
                    const __m256 p1 = _mm256_mul_ps(dsc, gather_d(a));
                    const __m256 p2 = _mm256_mul_ps(p1, isum);
                    const __m256 p3 = _mm256_mul_ps(dmm, gather_s(a));
                    acc[t] = _mm256_add_ps(acc[t], _mm256_sub_ps(p2, p3));
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = tree8(acc[t]);
        }
    }
}

// ---- Q6_K ------------------------------------------------------------------------------------------------------------
// bytes selecting, for activation block b, the scales of its two 16-value halves
struct alignas(16) Mask6 {
    std::uint8_t m[8][16];
    Mask6() {
        for (int b = 0; b < 8; ++b)
            for (int i = 0; i < 16; ++i)
#if OWN_VNNI
                m[b][i] = static_cast<std::uint8_t>(i < 4 ? 2 * b : i < 8 ? 2 * b + 1 : 0);   // 4 lanes of 4 values each half
#else
                m[b][i] = static_cast<std::uint8_t>(i < 8 ? 2 * b : 2 * b + 1);
#endif
    }
};

void q6k_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
              float* const* out) {
    static const Mask6 masks;
    const int nsb = static_cast<int>(k / 256);
    const __m256i m4 = _mm256_set1_epi8(15), m3 = _mm256_set1_epi8(3), bias = _mm256_set1_epi8(32);
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        for (int r = r0; r < r1; ++r) {
            __m256 acc[kMaxTokens];
            for (int t = 0; t < nn; ++t) acc[t] = _mm256_setzero_ps();
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 210;
                const __m256 dv = _mm256_set1_ps(h2f(rd16(blk + 208)));
                const __m128i sc128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 192));
                __m256i qv[8], aq[8], scv[8];
                for (int n = 0; n < 2; ++n) {
                    const __m256i ql0 = load256(blk + 64 * n), ql1 = load256(blk + 64 * n + 32), qh = load256(blk + 128 + 32 * n);
                    const __m256i w0 = _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4));
                    const __m256i w1 = _mm256_or_si256(
                        _mm256_and_si256(ql1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m3), 4));
                    const __m256i w2 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                        _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m3), 4));
                    const __m256i w3 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
                        _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m3), 4));
                    qv[4 * n] = _mm256_sub_epi8(w0, bias);
                    qv[4 * n + 1] = _mm256_sub_epi8(w1, bias);
                    qv[4 * n + 2] = _mm256_sub_epi8(w2, bias);
                    qv[4 * n + 3] = _mm256_sub_epi8(w3, bias);
                }
                for (int b = 0; b < 8; ++b) {
                    aq[b] = _mm256_abs_epi8(qv[b]);
                    const __m128i pick = _mm_shuffle_epi8(sc128, _mm_load_si128(reinterpret_cast<const __m128i*>(masks.m[b])));
#if OWN_VNNI
                    scv[b] = _mm256_cvtepi8_epi32(pick);
#else
                    scv[b] = _mm256_cvtepi8_epi16(pick);
#endif
                }
                for (int t = 0; t < nn; ++t) {
                    const ActBlock* a = ab(act[t0 + t]) + 8 * sb;
                    __m256i v[8];
                    for (int b = 0; b < 8; ++b) {
                        const __m256i sg = _mm256_sign_epi8(load256(a[b].q), qv[b]);
#if OWN_VNNI
                        v[b] = _mm256_mullo_epi32(dot_u8s8(aq[b], sg), scv[b]);
#else
                        v[b] = _mm256_madd_epi16(_mm256_maddubs_epi16(aq[b], sg), scv[b]);
#endif
                    }
                    const __m256 iv = _mm256_cvtepi32_ps(reduce8(v));
                    acc[t] = _mm256_add_ps(acc[t], _mm256_mul_ps(_mm256_mul_ps(dv, gather_d(a)), iv));
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = tree8(acc[t]);
        }
    }
}

// ---- Q8_0 ------------------------------------------------------------------------------------------------------------
void q8_0_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
               float* const* out) {
    const int nb = static_cast<int>(k / 32), ngrp = nb / 8;
    const __m256i idx34 = _mm256_setr_epi32(0, 34, 68, 102, 136, 170, 204, 238);
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        for (int r = r0; r < r1; ++r) {
            __m256 acc[kMaxTokens];
            for (int t = 0; t < nn; ++t) acc[t] = _mm256_setzero_ps();
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int g = 0; g < ngrp; ++g) {
                const std::uint8_t* blk0 = row + static_cast<std::size_t>(g) * 8 * 34;
                __m256i wv[8], aw[8];
                for (int j = 0; j < 8; ++j) {
                    wv[j] = load256(blk0 + 34 * j + 2);
                    aw[j] = _mm256_abs_epi8(wv[j]);
                }
                const __m256i halves = _mm256_and_si256(_mm256_i32gather_epi32(reinterpret_cast<const int*>(blk0), idx34, 1),
                                                        _mm256_set1_epi32(0xFFFF));
                const __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(halves, halves), 0x08);
                const __m256 dw = _mm256_cvtph_ps(_mm256_castsi256_si128(packed));
                for (int t = 0; t < nn; ++t) {
                    const ActBlock* a = ab(act[t0 + t]) + 8 * g;
                    __m256i v[8];
                    for (int j = 0; j < 8; ++j) v[j] = dot_u8s8(aw[j], _mm256_sign_epi8(load256(a[j].q), wv[j]));
                    const __m256 isum = _mm256_cvtepi32_ps(reduce8(v));
                    acc[t] = _mm256_add_ps(acc[t], _mm256_mul_ps(_mm256_mul_ps(dw, gather_d(a)), isum));
                }
            }
            for (int t = 0; t < nn; ++t) {
                float lane[8];
                _mm256_storeu_ps(lane, acc[t]);
                for (int b = ngrp * 8; b < nb; ++b) {   // fewer than 8 blocks left: the same terms, one at a time
                    const std::uint8_t* blk = row + static_cast<std::size_t>(b) * 34;
                    const __m256i wq = load256(blk + 2);
                    const ActBlock& a = ab(act[t0 + t])[b];
                    const int s = hsum_epi32(dot_u8s8(_mm256_abs_epi8(wq), _mm256_sign_epi8(load256(a.q), wq)));
                    const float term = (h2f(rd16(blk)) * a.d) * static_cast<float>(s);
                    lane[b & 7] = lane[b & 7] + term;
                }
                out[t0 + t][r] = tree8(lane);
            }
        }
    }
}

}  // namespace
}  // namespace strata::hy4_flash::cpu::own_rows
