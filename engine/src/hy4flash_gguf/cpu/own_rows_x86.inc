// The x86 vector tiers of Strata's own CPU row kernels.  Included by own_rows_avx2.cpp (OWN_VNNI 0: AVX2 + F16C + FMA) and
// own_rows_vnni.cpp (OWN_VNNI 1: the same with AVX-512 VNNI byte dot products on 256-bit registers).  Clean-room, see
// own_rows.hpp for the arithmetic they must reproduce bit for bit: exact int32 sums, then the fixed fp32 sequence of
// 32 lane partials fed by fused multiply-adds and added by the xor-butterfly of the GPU decode kernels.  The including
// files compile with -ffp-contract=off / #pragma fp_contract(off): every fma below is an explicit intrinsic.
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

namespace iqtab {
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"
}  // namespace iqtab

static_assert(sizeof(ActBlock) == 40, "the gathers below assume a 10-float stride");

inline int imin(int a, int b) { return a < b ? a : b; }   // (not std::min: no weak symbol from a TU with wider ISA flags)
inline const ActBlock* ab(const void* p) { return static_cast<const ActBlock*>(p); }
inline std::uint16_t rd16(const std::uint8_t* p) { return static_cast<std::uint16_t>(p[0] | (p[1] << 8)); }
inline std::uint32_t rd32(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}
inline int q3k_scale_x86(const std::uint8_t* sc, int is) {
    const int lo = is < 8 ? (sc[is] & 15) : (sc[is - 8] >> 4);
    const int hi = (sc[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}
inline float h2f(std::uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }
inline __m256i load256(const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); }

/// 8 int32 lanes: lane j is the exact dot product of bytes 4j..4j+3 of 32 unsigned (u) by 32 signed (s) bytes.
inline __m256i dot_u8s8(__m256i u, __m256i s) {
#if OWN_VNNI
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, s);
#else
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
#endif
}

/// For four dot vectors a, b, c, d (as dot_u8s8 returns them): [sum of the low 4 lanes of a, b, c, d | sum of the high 4 lanes of a, b, c, d],
/// i.e. the exact dot products of the first and of the last 16 bytes of each.
inline __m256i half_sums4(__m256i a, __m256i b, __m256i c, __m256i d) {
    return _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
}

/// The GPU kernels' xor-butterfly 16, 8, 4, 2, 1 over 32 lane partials held as four vectors (a0 = lanes 0..7, ..., a3 = lanes 24..31).
/// Each step adds lane i and lane i^s; both operands of every add are the same pair as in the scalar loop (addition is commutative),
/// and every lane ends with the same bits, so the symmetric half is dropped.
inline float butterfly_x4(__m256 a0, __m256 a1, __m256 a2, __m256 a3) {
    const __m256 s0 = _mm256_add_ps(a0, a2), s1 = _mm256_add_ps(a1, a3);   // xor 16: lanes 0..15
    const __m256 u = _mm256_add_ps(s0, s1);                                  // xor 8:  lanes 0..7
    const __m128 lo = _mm256_castps256_ps128(u), hi = _mm256_extractf128_ps(u, 1);
    const __m128 w = _mm_add_ps(lo, hi);                                     // xor 4:  lanes 0..3
    const __m128 x = _mm_add_ps(w, _mm_shuffle_ps(w, w, 0x4E));              // xor 2:  [w0+w2, w1+w3, w2+w0, w3+w1]
    const __m128 y = _mm_add_ps(x, _mm_shuffle_ps(x, x, 0xB1));              // xor 1:  lane 0 = (w0+w2) + (w1+w3)
    return _mm_cvtss_f32(y);
}

// ---- the activation quantiser (rule E), equal to the scalar tier bit for bit ----------------------------------------
inline int hsum_epi32(__m256i v) {
    const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    const __m128i t = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1)));
}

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
// Lane = 8 * (superblock mod 4) + 4 * half + g; vector k = superblock mod 4 holds the lanes (half, g) as [g0..g3 of half 0 | g0..g3 of half 1].
void q4k_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
              float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    const __m256i m4 = _mm256_set1_epi8(15);
    // activation block 2g (resp. 2g+1) of lane (half, g): float offsets 20 g (+10), repeated for the two halves
    const __m256i idx_even = _mm256_setr_epi32(0, 20, 40, 60, 0, 20, 40, 60);
    const __m256i idx_odd = _mm256_setr_epi32(10, 30, 50, 70, 10, 30, 50, 70);
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        for (int r = r0; r < r1; ++r) {
            __m256 acc[kMaxTokens][4];
            for (int t = 0; t < nn; ++t)
                for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 144;
                const float d = h2f(rd16(blk)), dmin = h2f(rd16(blk + 2));
                const std::uint8_t* s = blk + 4;
                int sc[8], mn[8];
                for (int j = 0; j < 4; ++j) {
                    sc[j] = s[j] & 63;
                    mn[j] = s[j + 4] & 63;
                }
                for (int j = 4; j < 8; ++j) {
                    sc[j] = (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
                    mn[j] = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
                }
                float f_dsc0[8], f_dsc1[8], f_mm0[8], f_mm1[8];
                for (int hf = 0; hf < 2; ++hf)
                    for (int g = 0; g < 4; ++g) {
                        f_dsc0[4 * hf + g] = d * static_cast<float>(sc[2 * g]);
                        f_dsc1[4 * hf + g] = d * static_cast<float>(sc[2 * g + 1]);
                        f_mm0[4 * hf + g] = hf == 0 ? dmin * static_cast<float>(mn[2 * g]) : 0.0f;
                        f_mm1[4 * hf + g] = hf == 0 ? dmin * static_cast<float>(mn[2 * g + 1]) : 0.0f;
                    }
                const __m256 dsc0 = _mm256_loadu_ps(f_dsc0), dsc1 = _mm256_loadu_ps(f_dsc1);
                const __m256 mm0 = _mm256_loadu_ps(f_mm0), mm1 = _mm256_loadu_ps(f_mm1);
                __m256i wv[8];
                for (int g = 0; g < 4; ++g) {
                    const __m256i raw = load256(blk + 16 + 32 * g);
                    wv[2 * g] = _mm256_and_si256(raw, m4);
                    wv[2 * g + 1] = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
                }
                const int k_sbl = sb & 3;
                for (int t = 0; t < nn; ++t) {
                    const ActBlock* a = ab(act[t0 + t]) + 8 * sb;
                    __m256i v[8];
                    for (int j = 0; j < 8; ++j) v[j] = dot_u8s8(wv[j], load256(a[j].q));
                    const __m256 i0 = _mm256_cvtepi32_ps(half_sums4(v[0], v[2], v[4], v[6]));
                    const __m256 i1 = _mm256_cvtepi32_ps(half_sums4(v[1], v[3], v[5], v[7]));
                    const float* af = reinterpret_cast<const float*>(a);
                    const __m256 dax = _mm256_i32gather_ps(af, idx_even, 4), say0 = _mm256_i32gather_ps(af + 1, idx_even, 4);
                    const __m256 day = _mm256_i32gather_ps(af, idx_odd, 4), say1 = _mm256_i32gather_ps(af + 1, idx_odd, 4);
                    __m256 v_acc = acc[t][k_sbl];
                    v_acc = _mm256_fmadd_ps(i0, _mm256_mul_ps(dsc0, dax), v_acc);
                    v_acc = _mm256_fnmadd_ps(mm0, say0, v_acc);
                    v_acc = _mm256_fmadd_ps(i1, _mm256_mul_ps(dsc1, day), v_acc);
                    v_acc = _mm256_fnmadd_ps(mm1, say1, v_acc);
                    acc[t][k_sbl] = v_acc;
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        }
    }
}

// ---- Q6_K ------------------------------------------------------------------------------------------------------------
// Lane = 16 * (superblock mod 2) + 8 * n + u; vector k = 2 * (superblock mod 2) + n holds u = 0..7.  The dot vector of a 32-run has the
// exact 4-quant dot of lane u in its int32 lane u, which is what the lane needs.
void q6k_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
              float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    const __m256i m4 = _mm256_set1_epi8(15), m3 = _mm256_set1_epi8(3), bias = _mm256_set1_epi8(32);
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        for (int r = r0; r < r1; ++r) {
            __m256 acc[kMaxTokens][4];
            for (int t = 0; t < nn; ++t)
                for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 210;
                const float d = h2f(rd16(blk + 208));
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
                    // the scale of run b for lane u: byte 192 + 2b + (u >> 2): the same value for u 0..3, the next one for u 4..7
                    const int s_lo = static_cast<std::int8_t>(blk[192 + 2 * b]), s_hi = static_cast<std::int8_t>(blk[192 + 2 * b + 1]);
                    scv[b] = _mm256_setr_epi32(s_lo, s_lo, s_lo, s_lo, s_hi, s_hi, s_hi, s_hi);
                }
                const int h = sb & 1;
                for (int t = 0; t < nn; ++t) {
                    const ActBlock* a = ab(act[t0 + t]) + 8 * sb;
                    for (int n = 0; n < 2; ++n) {
                        __m256 v_acc = acc[t][2 * h + n];
                        for (int p = 0; p < 4; ++p) {
                            const int b = 4 * n + p;
                            const __m256i sg = _mm256_sign_epi8(load256(a[b].q), qv[b]);
                            const __m256i scaled = _mm256_mullo_epi32(dot_u8s8(aq[b], sg), scv[b]);
                            volatile float dd = d * a[b].d;   // plain multiply
                            v_acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(scaled), _mm256_set1_ps(dd), v_acc);
                        }
                        acc[t][2 * h + n] = v_acc;
                    }
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        }
    }
}

// ---- Q8_0 ------------------------------------------------------------------------------------------------------------
// Lane = 2 * (block mod 16) + part.  Eight blocks at a time (8 g .. 8 g + 7): the lanes of block bl (0..7 of the group) are 2 bl, 2 bl + 1 of
// the vectors k = 2 * (g mod 2) and 2 * (g mod 2) + 1 (four blocks, two parts each, per vector).
void q8_0_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
               float* const* out) {
    const int nb = static_cast<int>(k / 32), ngrp = nb / 8;
    const __m256i idx34 = _mm256_setr_epi32(0, 34, 68, 102, 136, 170, 204, 238);
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        for (int r = r0; r < r1; ++r) {
            __m256 acc[kMaxTokens][4];
            for (int t = 0; t < nn; ++t)
                for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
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
                const int kk = 2 * (g & 1);
                for (int t = 0; t < nn; ++t) {
                    const ActBlock* a = ab(act[t0 + t]) + 8 * g;
                    __m256i v[8];
                    for (int j = 0; j < 8; ++j) v[j] = dot_u8s8(aw[j], _mm256_sign_epi8(load256(a[j].q), wv[j]));
                    // per block j: part 0 = sum of the low 4 int32 lanes, part 1 = the high 4
                    const __m256i hh0 = half_sums4(v[0], v[1], v[2], v[3]), hh1 = half_sums4(v[4], v[5], v[6], v[7]);
                    const __m256i p0 = _mm256_permute2x128_si256(hh0, hh1, 0x20);   // part 0 of blocks 0..7
                    const __m256i p1 = _mm256_permute2x128_si256(hh0, hh1, 0x31);   // part 1 of blocks 0..7
                    const __m256i lo = _mm256_unpacklo_epi32(p0, p1), hi = _mm256_unpackhi_epi32(p0, p1);
                    const __m256 s_k0 = _mm256_cvtepi32_ps(_mm256_permute2x128_si256(lo, hi, 0x20));   // blocks 0..3, parts interleaved
                    const __m256 s_k1 = _mm256_cvtepi32_ps(_mm256_permute2x128_si256(lo, hi, 0x31));   // blocks 4..7
                    const __m256 prod = _mm256_mul_ps(dw, _mm256_i32gather_ps(reinterpret_cast<const float*>(a),
                                                                              _mm256_setr_epi32(0, 10, 20, 30, 40, 50, 60, 70), 4));
                    const __m256 plo = _mm256_unpacklo_ps(prod, prod), phi = _mm256_unpackhi_ps(prod, prod);
                    const __m256 d_k0 = _mm256_permute2f128_ps(plo, phi, 0x20), d_k1 = _mm256_permute2f128_ps(plo, phi, 0x31);
                    acc[t][kk] = _mm256_fmadd_ps(s_k0, d_k0, acc[t][kk]);
                    acc[t][kk + 1] = _mm256_fmadd_ps(s_k1, d_k1, acc[t][kk + 1]);
                }
            }
            for (int t = 0; t < nn; ++t) {
                float lane[32];
                for (int i = 0; i < 4; ++i) _mm256_storeu_ps(lane + 8 * i, acc[t][i]);
                for (int b = ngrp * 8; b < nb; ++b) {   // fewer than 8 blocks left: the same terms, one at a time
                    const std::uint8_t* blk = row + static_cast<std::size_t>(b) * 34;
                    const __m256i wq = load256(blk + 2);
                    const ActBlock& a = ab(act[t0 + t])[b];
                    const __m256i dv = dot_u8s8(_mm256_abs_epi8(wq), _mm256_sign_epi8(load256(a.q), wq));
                    const __m128i lo4 = _mm256_castsi256_si128(dv), hi4 = _mm256_extracti128_si256(dv, 1);
                    const int sums[2] = {_mm_cvtsi128_si32(_mm_hadd_epi32(_mm_hadd_epi32(lo4, lo4), lo4)),
                                         _mm_cvtsi128_si32(_mm_hadd_epi32(_mm_hadd_epi32(hi4, hi4), hi4))};
                    volatile float dd = h2f(rd16(blk)) * a.d;
                    for (int part = 0; part < 2; ++part) {
                        float& l = lane[2 * (b & 15) + part];
                        l = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(static_cast<float>(sums[part])), _mm_set_ss(dd), _mm_set_ss(l)));
                    }
                }
                out[t0 + t][r] = butterfly_x4(_mm256_loadu_ps(lane), _mm256_loadu_ps(lane + 8), _mm256_loadu_ps(lane + 16),
                                              _mm256_loadu_ps(lane + 24));
            }
        }
    }
}

// ---- Q3_K ------------------------------------------------------------------------------------------------------------
// Lane = 8 * (superblock mod 4) + ib (ib = 0..7). Exact int32 half dots scaled by s0/s1, single fma per sub-block.
void q3k_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
              float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    const __m256i idx_da = _mm256_setr_epi32(0, 10, 20, 30, 40, 50, 60, 70);
    const __m256i m3 = _mm256_set1_epi8(3), m1 = _mm256_set1_epi8(1), c4 = _mm256_set1_epi8(4);
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        for (int r = r0; r < r1; ++r) {
            __m256 acc[kMaxTokens][4];
            for (int t = 0; t < nn; ++t)
                for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 110;
                const float d = h2f(rd16(blk + 108));
                const __m256 dv = _mm256_set1_ps(d);
                const __m256i hm = load256(blk);
                const __m256i qs0 = load256(blk + 32), qs1 = load256(blk + 64);
                __m256i qv[8], aw[8];
                int sc0[8], sc1[8];
                for (int ib = 0; ib < 8; ++ib) {
                    const int n = ib >> 2, qj = ib & 3;
                    const __m256i qs = n == 0 ? qs0 : qs1;
                    const __m256i ql = _mm256_and_si256(_mm256_srli_epi16(qs, 2 * qj), m3);
                    const __m256i hb = _mm256_and_si256(_mm256_srli_epi16(hm, 4 * n + qj), m1);
                    const __m256i neg = _mm256_sub_epi8(m1, hb);
                    qv[ib] = _mm256_sub_epi8(ql, _mm256_slli_epi16(neg, 2));
                    aw[ib] = _mm256_abs_epi8(qv[ib]);
                    sc0[ib] = q3k_scale_x86(blk + 96, 8 * n + 2 * qj);
                    sc1[ib] = q3k_scale_x86(blk + 96, 8 * n + 2 * qj + 1);
                }
                const __m256i s0v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sc0));
                const __m256i s1v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sc1));
                const int k_sbl = sb & 3;
                for (int t = 0; t < nn; ++t) {
                    const ActBlock* a = ab(act[t0 + t]) + 8 * sb;
                    __m256i v[8];
                    for (int ib = 0; ib < 8; ++ib)
                        v[ib] = dot_u8s8(aw[ib], _mm256_sign_epi8(load256(a[ib].q), qv[ib]));
                    const __m256i hh0 = half_sums4(v[0], v[1], v[2], v[3]);
                    const __m256i hh1 = half_sums4(v[4], v[5], v[6], v[7]);
                    const __m256i p0 = _mm256_permute2x128_si256(hh0, hh1, 0x20);
                    const __m256i p1 = _mm256_permute2x128_si256(hh0, hh1, 0x31);
                    const __m256i isum = _mm256_add_epi32(_mm256_mullo_epi32(s0v, p0), _mm256_mullo_epi32(s1v, p1));
                    const __m256 da = _mm256_i32gather_ps(reinterpret_cast<const float*>(a), idx_da, 4);
                    acc[t][k_sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(dv, da), acc[t][k_sbl]);
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        }
    }
    (void) c4;
}

// ---- IQ2_XXS ---------------------------------------------------------------------------------------------------------
// Lane = 8 * (superblock mod 4) + ib. Uses ksigns64 + iq2xxs_grid, exact int32 dot * sc, single fma per sub-block.
void iq2_xxs_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
                  float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    const __m256i idx_da = _mm256_setr_epi32(0, 10, 20, 30, 40, 50, 60, 70);
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        for (int r = r0; r < r1; ++r) {
            __m256 acc[kMaxTokens][4];
            for (int t = 0; t < nn; ++t)
                for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 66;
                volatile float deff_s = h2f(rd16(blk)) * 0.125f;
                const __m256 deff = _mm256_set1_ps(deff_s);
                __m256i mag[8], sgn_b[8];
                int sc_a[8];
                for (int ib = 0; ib < 8; ++ib) {
                    const std::uint8_t* qp = blk + 2 + 8 * ib;
                    const std::uint32_t aux = rd32(qp + 4);
                    sc_a[ib] = 2 * static_cast<int>(aux >> 28) + 1;
                    alignas(32) std::uint64_t g4[4], m4[4];
                    for (int l = 0; l < 4; ++l) {
                        g4[l] = iqtab::iq2xxs_grid[qp[l]];
                        // byte mask 0x01 for positive, 0xff (-1) for negative -> _mm256_sign_epi8 applies exact sign
                        m4[l] = iqtab::ksigns64[(aux >> (7 * l)) & 127u] | 0x0101010101010101ull;
                    }
                    mag[ib] = _mm256_load_si256(reinterpret_cast<const __m256i*>(g4));
                    sgn_b[ib] = _mm256_load_si256(reinterpret_cast<const __m256i*>(m4));
                }
                const __m256i scv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sc_a));
                const int k_sbl = sb & 3;
                for (int t = 0; t < nn; ++t) {
                    const ActBlock* a = ab(act[t0 + t]) + 8 * sb;
                    __m256i v[8];
                    for (int ib = 0; ib < 8; ++ib)
                        v[ib] = dot_u8s8(mag[ib], _mm256_sign_epi8(load256(a[ib].q), sgn_b[ib]));
                    const __m256i hh0 = half_sums4(v[0], v[1], v[2], v[3]);
                    const __m256i hh1 = half_sums4(v[4], v[5], v[6], v[7]);
                    const __m256i p0 = _mm256_permute2x128_si256(hh0, hh1, 0x20);
                    const __m256i p1 = _mm256_permute2x128_si256(hh0, hh1, 0x31);
                    const __m256i isum = _mm256_mullo_epi32(_mm256_add_epi32(p0, p1), scv);
                    const __m256 da = _mm256_i32gather_ps(reinterpret_cast<const float*>(a), idx_da, 4);
                    acc[t][k_sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(deff, da), acc[t][k_sbl]);
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        }
    }
}

// ---- IQ3_XXS ---------------------------------------------------------------------------------------------------------
// Lane = 8 * (superblock mod 4) + ib. Uses ksigns64 + iq3xxs_grid, exact int32 dot * sc, single fma per sub-block.
void iq3_xxs_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
                  float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    const __m256i idx_da = _mm256_setr_epi32(0, 10, 20, 30, 40, 50, 60, 70);
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        for (int r = r0; r < r1; ++r) {
            __m256 acc[kMaxTokens][4];
            for (int t = 0; t < nn; ++t)
                for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
            const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 98;
                volatile float deff_s = h2f(rd16(blk)) * 0.25f;
                const __m256 deff = _mm256_set1_ps(deff_s);
                const std::uint8_t* qs = blk + 2;
                __m256i mag[8], sgn_b[8];
                int sc_a[8];
                for (int ib = 0; ib < 8; ++ib) {
                    const std::uint32_t aux = rd32(qs + 64 + 4 * ib);
                    sc_a[ib] = 2 * static_cast<int>(aux >> 28) + 1;
                    alignas(32) std::uint32_t g8[8];
                    alignas(32) std::uint64_t m4[4];
                    for (int l = 0; l < 4; ++l) {
                        g8[2 * l] = iqtab::iq3xxs_grid[qs[8 * ib + 2 * l]];
                        g8[2 * l + 1] = iqtab::iq3xxs_grid[qs[8 * ib + 2 * l + 1]];
                        m4[l] = iqtab::ksigns64[(aux >> (7 * l)) & 127u] | 0x0101010101010101ull;
                    }
                    mag[ib] = _mm256_load_si256(reinterpret_cast<const __m256i*>(g8));
                    sgn_b[ib] = _mm256_load_si256(reinterpret_cast<const __m256i*>(m4));
                }
                const __m256i scv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sc_a));
                const int k_sbl = sb & 3;
                for (int t = 0; t < nn; ++t) {
                    const ActBlock* a = ab(act[t0 + t]) + 8 * sb;
                    __m256i v[8];
                    for (int ib = 0; ib < 8; ++ib)
                        v[ib] = dot_u8s8(mag[ib], _mm256_sign_epi8(load256(a[ib].q), sgn_b[ib]));
                    const __m256i hh0 = half_sums4(v[0], v[1], v[2], v[3]);
                    const __m256i hh1 = half_sums4(v[4], v[5], v[6], v[7]);
                    const __m256i p0 = _mm256_permute2x128_si256(hh0, hh1, 0x20);
                    const __m256i p1 = _mm256_permute2x128_si256(hh0, hh1, 0x31);
                    const __m256i isum = _mm256_mullo_epi32(_mm256_add_epi32(p0, p1), scv);
                    const __m256 da = _mm256_i32gather_ps(reinterpret_cast<const float*>(a), idx_da, 4);
                    acc[t][k_sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(deff, da), acc[t][k_sbl]);
                }
            }
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        }
    }
}

}  // namespace
}  // namespace strata::hy4_flash::cpu::own_rows
