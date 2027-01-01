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
#include <cstring>

#ifndef OWN_VNNI
#error "define OWN_VNNI to 0 or 1 before including own_rows_x86.inc"
#endif
#ifndef OWN_AVXVNNI
#define OWN_AVXVNNI 0
#endif

namespace strata::hy4_flash::cpu::own_rows {
using own::ActBlock;
namespace {

#if defined(_MSC_VER)
#define OWN_INLINE __forceinline
#define OWN_NOINLINE __declspec(noinline)
#else
#define OWN_INLINE __attribute__((always_inline)) inline
#define OWN_NOINLINE __attribute__((noinline))
#endif

static_assert(sizeof(ActBlock) == 40, "the gathers below assume a 10-float stride");

inline int imin(int a, int b) { return a < b ? a : b; }   // (not std::min: no weak symbol from a TU with wider ISA flags)
inline const ActBlock* ab(const void* p) { return static_cast<const ActBlock*>(p); }
inline std::uint16_t rd16(const std::uint8_t* p) { return static_cast<std::uint16_t>(p[0] | (p[1] << 8)); }
inline float h2f(std::uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }
inline __m256i load256(const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); }

/// 8 int32 lanes: lane j is the exact dot product of bytes 4j..4j+3 of 32 unsigned (u) by 32 signed (s) bytes.
inline __m256i dot_u8s8(__m256i u, __m256i s) {
#if OWN_VNNI
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, s);
#elif OWN_AVXVNNI
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, s);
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

// ---- shared helpers for PR #11407 cleanroom AVX2 / AVX-512 VNNI kernels ---------------------------------------------
OWN_INLINE std::uint32_t rd32(const std::uint8_t* p) { std::uint32_t v; std::memcpy(&v, p, 4); return v; }
OWN_INLINE std::uint64_t rd64(const std::uint8_t* p) { std::uint64_t v; std::memcpy(&v, p, 8); return v; }
OWN_INLINE void pf_line(const std::uint8_t* p, const std::uint8_t* end) {
    if (p < end) _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
}

inline float e8m0_half(std::uint8_t e) {
    const std::uint32_t bits = e < 2u ? (0x00200000u << e) : (static_cast<std::uint32_t>(e - 1u) << 23);
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

// Vectorized 8-lane E8M0 scale * 0.5, bit-exact to e8m0_half for all 256 byte values.
OWN_INLINE __m256 e8m0_half8(const std::uint8_t* blk0) {
    const __m256i ev = _mm256_setr_epi32(blk0[0 * 17], blk0[1 * 17], blk0[2 * 17], blk0[3 * 17],
                                         blk0[4 * 17], blk0[5 * 17], blk0[6 * 17], blk0[7 * 17]);
    const __m256i lt2 = _mm256_cmpgt_epi32(_mm256_set1_epi32(2), ev);
    const __m256i lo_b = _mm256_sllv_epi32(_mm256_set1_epi32(0x00200000), ev);
    const __m256i hi_b = _mm256_slli_epi32(_mm256_sub_epi32(ev, _mm256_set1_epi32(1)), 23);
    return _mm256_castsi256_ps(_mm256_blendv_epi8(hi_b, lo_b, lt2));
}

struct Ue4m3HalfTable {
    float v[128];
    constexpr Ue4m3HalfTable() : v{} {
        for (int raw = 0; raw < 128; ++raw) {
            const int e = (raw >> 3) & 15, m = raw & 7;
            if (e == 0) {
                v[raw] = static_cast<float>(m) * (1.0f / 1024.0f);
            } else if (e == 15 && m == 7) {
                v[raw] = 0.0f;
            } else {
                float p = 1.0f;
                int exp = e - 8;
                while (exp > 0) { p *= 2.0f; --exp; }
                while (exp < 0) { p *= 0.5f; ++exp; }
                v[raw] = (1.0f + static_cast<float>(m) * 0.125f) * p;
            }
        }
    }
};
alignas(64) constexpr Ue4m3HalfTable kUe4m3Half{};

// SWAR 8-byte even-parity sign expansion: each input byte has bit 7 == 0 (7-bit index); sets bit 7 to popcount & 1.
// Zero L1D lookups (saves 32 table loads per superblock in IQ2_XXS / IQ2_XS / IQ3_XXS on both AVX2 and AVX-512 VNNI).
OWN_INLINE std::uint64_t even_parity8_swar(std::uint64_t x) {
    std::uint64_t t = (x ^ (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    t ^= (t >> 2);
    t ^= (t >> 1);
    return x | ((t & 0x0101010101010101ULL) << 7);
}

OWN_INLINE std::uint32_t pack4_7bit(std::uint32_t a) {
    return (a & 0x7Fu) | ((a << 1) & 0x7F00u) | ((a << 2) & 0x7F0000u) | ((a << 3) & 0x7F000000u);
}

OWN_INLINE std::uint64_t even_sign_mask64_swar(std::uint32_t a, std::uint32_t b) {
    const std::uint64_t x = static_cast<std::uint64_t>(pack4_7bit(a)) |
                            (static_cast<std::uint64_t>(pack4_7bit(b)) << 32);
    return even_parity8_swar(x);
}

#if !OWN_VNNI
// Compile-time 7-bit -> 64-bit {0x00, 0xFF} even-parity byte masks for AVX2 (1 KB L1-resident, fastest on AVX2).
struct EvenSignTableAvx2 {
    std::uint64_t neg64[128];
    constexpr EvenSignTableAvx2() : neg64{} {
        for (int i = 0; i < 128; ++i) {
            int par = 0;
            for (int k = 0; k < 7; ++k) par ^= (i >> k) & 1;
            const std::uint8_t s = static_cast<std::uint8_t>(i | (par << 7));
            std::uint64_t m64 = 0;
            for (int k = 0; k < 8; ++k) {
                if ((s >> k) & 1u) m64 |= (0xFFULL << (8 * k));
            }
            neg64[i] = m64;
        }
    }
};
alignas(64) constexpr EvenSignTableAvx2 kEvenSignsAvx2{};

alignas(16) constexpr std::int8_t kSignedIq4nl16[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};
#else
alignas(16) constexpr std::uint8_t kAbsIq4nl16[16] = {
    127, 104, 83, 65, 49, 35, 22, 10, 1, 13, 25, 38, 53, 69, 89, 113
};
#endif

alignas(16) constexpr std::uint8_t kFp4Plus12_16[16] = {
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0
};

/// Exact 4x4 in-lane int32 horizontal sum of four 256-bit dot vectors using 1-uop unpacks + adds (no microcoded vphaddd).
/// Returns [sum(a.lo), sum(b.lo), sum(c.lo), sum(d.lo) | sum(a.hi), sum(b.hi), sum(c.hi), sum(d.hi)].
OWN_INLINE __m256i sum4x4_256(__m256i a, __m256i b, __m256i c, __m256i d) {
    const __m256i t0 = _mm256_unpacklo_epi32(a, b);
    const __m256i t1 = _mm256_unpackhi_epi32(a, b);
    const __m256i t2 = _mm256_unpacklo_epi32(c, d);
    const __m256i t3 = _mm256_unpackhi_epi32(c, d);
    const __m256i s01 = _mm256_add_epi32(t0, t1);
    const __m256i s23 = _mm256_add_epi32(t2, t3);
    return _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
}

OWN_INLINE void sum8_256_split2(const __m256i d[8], __m256i& isum0, __m256i& isum1) {
    const __m256i h0 = sum4x4_256(d[0], d[1], d[2], d[3]);
    const __m256i h1 = sum4x4_256(d[4], d[5], d[6], d[7]);
    isum0 = _mm256_permute2x128_si256(h0, h1, 0x20);
    isum1 = _mm256_permute2x128_si256(h0, h1, 0x31);
}

#if !OWN_VNNI
OWN_INLINE __m256i sum8_256_merge8(const __m256i d[8]) {
    const __m256i h0 = sum4x4_256(d[0], d[1], d[2], d[3]);
    const __m256i h1 = sum4x4_256(d[4], d[5], d[6], d[7]);
    const __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(h0), _mm256_extracti128_si256(h0, 1));
    const __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(h1), _mm256_extracti128_si256(h1, 1));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(s0), s1, 1);
}

OWN_INLINE __m256i sign_mask32_avx2(std::uint32_t sn32) {
    const __m256i shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bits = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
    const __m256i b = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(sn32)), shuf);
    return _mm256_cmpeq_epi8(_mm256_and_si256(b, bits), bits);
}
#endif

OWN_INLINE int hsum4_128(__m128i v) {
    const __m128i t = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1)));
}

#if OWN_VNNI
/// 512-bit 4x4 in-lane int32 horizontal sum across four ZMM dot vectors (all 16 128-bit chunks in 9 single-uop ops).
OWN_INLINE __m512i sum4x4_512(__m512i a, __m512i b, __m512i c, __m512i d) {
    const __m512i t0 = _mm512_unpacklo_epi32(a, b);
    const __m512i t1 = _mm512_unpackhi_epi32(a, b);
    const __m512i t2 = _mm512_unpacklo_epi32(c, d);
    const __m512i t3 = _mm512_unpackhi_epi32(c, d);
    const __m512i s01 = _mm512_add_epi32(t0, t1);
    const __m512i s23 = _mm512_add_epi32(t2, t3);
    return _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));
}

OWN_INLINE void sum4_512_split2(__m512i d0, __m512i d1, __m512i d2, __m512i d3, __m256i& isum0, __m256i& isum1) {
    const __m512i r = sum4x4_512(d0, d1, d2, d3);
    const __m256i lo = _mm512_castsi512_si256(r);
    const __m256i hi = _mm512_extracti64x4_epi64(r, 1);
    const __m256i u0 = _mm256_unpacklo_epi32(lo, hi);
    const __m256i u1 = _mm256_unpackhi_epi32(lo, hi);
    isum0 = _mm256_permute2x128_si256(u0, u1, 0x20);
    isum1 = _mm256_permute2x128_si256(u0, u1, 0x31);
}

OWN_INLINE __m256i sum4_512_merge8(__m512i d0, __m512i d1, __m512i d2, __m512i d3) {
    const __m512i r = sum4x4_512(d0, d1, d2, d3);
    const __m256i lo = _mm512_castsi512_si256(r);
    const __m256i hi = _mm512_extracti64x4_epi64(r, 1);
    const __m128i se = _mm_add_epi32(_mm256_castsi256_si128(lo), _mm256_extracti128_si256(lo, 1));
    const __m128i so = _mm_add_epi32(_mm256_castsi256_si128(hi), _mm256_extracti128_si256(hi, 1));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi32(se, so)), _mm_unpackhi_epi32(se, so), 1);
}
#endif

// Contiguous stack cache for ActBlock q[32] and d across all rows in a token chunk.
// Covers K <= 4096 (128 ActBlocks); larger K dispatches once outside the row loop to Cached=false.
constexpr int kActCacheBlocks = 128;

struct ActPack {
    alignas(64) std::int8_t q[kMaxTokens][kActCacheBlocks * 32];
    alignas(32) float d[kMaxTokens][kActCacheBlocks];
    bool cached = false;

    void fill(const void* const* act, int t0, int nn, int n32) {
        cached = (n32 <= kActCacheBlocks);
        if (!cached) return;
        for (int t = 0; t < nn; ++t) {
            const ActBlock* a = ab(act[t0 + t]);
            for (int b = 0; b < n32; ++b) {
                d[t][b] = a[b].d;
                _mm256_store_si256(reinterpret_cast<__m256i*>(q[t] + 32 * b), load256(a[b].q));
            }
        }
    }

    template <bool Cached>
    OWN_INLINE __m256 load_d8(const void* const* act, int t0, int t, int b0) const {
        if constexpr (Cached) {
            return _mm256_load_ps(&d[t][b0]);
        } else {
            const ActBlock* a = ab(act[t0 + t]) + b0;
            return _mm256_setr_ps(a[0].d, a[1].d, a[2].d, a[3].d, a[4].d, a[5].d, a[6].d, a[7].d);
        }
    }

    template <bool Cached>
    OWN_INLINE __m256i load_q32(const void* const* act, int t0, int t, int b) const {
        if constexpr (Cached) {
            return _mm256_load_si256(reinterpret_cast<const __m256i*>(q[t] + 32 * b));
        } else {
            return load256(ab(act[t0 + t])[b].q);
        }
    }

#if OWN_VNNI
    template <bool Cached>
    OWN_INLINE __m512i load_q64(const void* const* act, int t0, int t, int b0) const {
        if constexpr (Cached) {
            return _mm512_load_si512(reinterpret_cast<const void*>(q[t] + 32 * b0));
        } else {
            const ActBlock* a = ab(act[t0 + t]) + b0;
            return _mm512_inserti64x4(_mm512_castsi256_si512(load256(a[0].q)), load256(a[1].q), 1);
        }
    }
#endif
};

// Pure-GPR grid loaders: avoid compiler SLP vectorization into microcoded vpgatherdd and single-port vpextrw/vpextrd.
OWN_INLINE __m256i iq2s_load_gv256(const std::uint64_t* grid, const std::uint8_t* qp, std::uint32_t h) {
    const std::uint32_t q = rd32(qp);
    const std::uint64_t* const g0 = grid + ((h & 0x03u) << 8);
    const std::uint64_t* const g1 = grid + ((h & 0x0Cu) << 6);
    const std::uint64_t* const g2 = grid + ((h & 0x30u) << 4);
    const std::uint64_t* const g3 = grid + ((h & 0xC0u) << 2);
    const __m128i lo = _mm_set_epi64x(static_cast<long long>(g1[(q >> 8) & 0xFFu]), static_cast<long long>(g0[q & 0xFFu]));
    const __m128i hi = _mm_set_epi64x(static_cast<long long>(g3[q >> 24]),          static_cast<long long>(g2[(q >> 16) & 0xFFu]));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

OWN_INLINE __m128i iq3s_load_gv128(const std::uint32_t* grid, std::uint32_t q, std::uint32_t h) {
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

OWN_INLINE __m256i iq3s_load_gv256(const std::uint32_t* grid, const std::uint8_t* qp, std::uint32_t h) {
    const __m128i lo = iq3s_load_gv128(grid, rd32(qp), h);
    const __m128i hi = iq3s_load_gv128(grid, rd32(qp + 4), h >> 4);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

OWN_INLINE __m128i iq3xxs_load_gv128(const std::uint32_t* grid, std::uint32_t q) {
    __m128i v = _mm_cvtsi32_si128(static_cast<int>(grid[q & 0xFFu]));
    v = _mm_insert_epi32(v, static_cast<int>(grid[(q >> 8) & 0xFFu]), 1);
    v = _mm_insert_epi32(v, static_cast<int>(grid[(q >> 16) & 0xFFu]), 2);
    v = _mm_insert_epi32(v, static_cast<int>(grid[q >> 24]), 3);
    return v;
}

OWN_INLINE __m256i iq3xxs_load_gv256(const std::uint32_t* grid, const std::uint8_t* qp) {
    const __m128i lo = iq3xxs_load_gv128(grid, rd32(qp));
    const __m128i hi = iq3xxs_load_gv128(grid, rd32(qp + 4));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

OWN_INLINE __m256i iq2xxs_load_gv256(const std::uint64_t* grid, std::uint32_t a0) {
    const __m128i lo = _mm_set_epi64x(static_cast<long long>(grid[(a0 >> 8) & 0xFFu]), static_cast<long long>(grid[a0 & 0xFFu]));
    const __m128i hi = _mm_set_epi64x(static_cast<long long>(grid[a0 >> 24]),          static_cast<long long>(grid[(a0 >> 16) & 0xFFu]));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

OWN_INLINE __m256i iq2xs_load_gv256(const std::uint64_t* grid, std::uint64_t w) {
    const __m128i lo = _mm_set_epi64x(static_cast<long long>(grid[(w >> 16) & 511u]), static_cast<long long>(grid[w & 511u]));
    const __m128i hi = _mm_set_epi64x(static_cast<long long>(grid[(w >> 48) & 511u]), static_cast<long long>(grid[(w >> 32) & 511u]));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

#if OWN_VNNI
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

OWN_INLINE __m256i iq2s_load4_u64(const std::uint64_t* grid, std::uint64_t w) {
    const std::uint32_t lo = static_cast<std::uint32_t>(w);
    const std::uint32_t hi = static_cast<std::uint32_t>(w >> 32);
    const __m128i a0 = _mm_set_epi64x(static_cast<long long>(grid[lo >> 16]), static_cast<long long>(grid[lo & 0xFFFFu]));
    const __m128i a1 = _mm_set_epi64x(static_cast<long long>(grid[hi >> 16]), static_cast<long long>(grid[hi & 0xFFFFu]));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(a0), a1, 1);
}

OWN_INLINE __m512i iq2s_load8_idx128(const std::uint64_t* grid, __m128i idx8) {
    const __m256i lo = iq2s_load4_u64(grid, static_cast<std::uint64_t>(_mm_cvtsi128_si64(idx8)));
    const __m256i hi = iq2s_load4_u64(grid, static_cast<std::uint64_t>(_mm_extract_epi64(idx8, 1)));
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

OWN_INLINE __m512i iq2s_indices32_vnni(const std::uint8_t* qs, const std::uint8_t* qh, __m512i shuf, __m512i shift,
                                       __m512i m0300) {
    const __m512i q_u16 = _mm512_cvtepu8_epi16(load256(qs));
    const __m512i h_q = _mm512_cvtepu8_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qh)));
    const __m512i h_sh = _mm512_sllv_epi16(_mm512_shuffle_epi8(h_q, shuf), shift);
    return _mm512_or_si512(q_u16, _mm512_and_si512(h_sh, m0300));
}

OWN_INLINE __m128i iq3s_load4_u64(const std::uint32_t* grid, std::uint64_t w) {
    const std::uint32_t lo = static_cast<std::uint32_t>(w);
    const std::uint32_t hi = static_cast<std::uint32_t>(w >> 32);
    __m128i v = _mm_cvtsi32_si128(static_cast<int>(grid[lo & 0xFFFFu]));
    v = _mm_insert_epi32(v, static_cast<int>(grid[lo >> 16]), 1);
    v = _mm_insert_epi32(v, static_cast<int>(grid[hi & 0xFFFFu]), 2);
    v = _mm_insert_epi32(v, static_cast<int>(grid[hi >> 16]), 3);
    return v;
}

OWN_INLINE __m512i iq3s_load16_idx256(const std::uint32_t* grid, __m256i idx16) {
    const __m128i x0 = _mm256_castsi256_si128(idx16);
    const __m128i x1 = _mm256_extracti128_si256(idx16, 1);
    const __m128i a0 = iq3s_load4_u64(grid, static_cast<std::uint64_t>(_mm_cvtsi128_si64(x0)));
    const __m128i a1 = iq3s_load4_u64(grid, static_cast<std::uint64_t>(_mm_extract_epi64(x0, 1)));
    const __m128i a2 = iq3s_load4_u64(grid, static_cast<std::uint64_t>(_mm_cvtsi128_si64(x1)));
    const __m128i a3 = iq3s_load4_u64(grid, static_cast<std::uint64_t>(_mm_extract_epi64(x1, 1)));
    const __m256i lo = _mm256_inserti128_si256(_mm256_castsi128_si256(a0), a1, 1);
    const __m256i hi = _mm256_inserti128_si256(_mm256_castsi128_si256(a2), a3, 1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

OWN_INLINE __m512i iq3xxs_load_gv512(const std::uint32_t* grid, const std::uint8_t* qp) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(iq3xxs_load_gv256(grid, qp)),
                              iq3xxs_load_gv256(grid, qp + 8), 1);
}

OWN_INLINE __m512i iq2xxs_load_gv512(const std::uint64_t* grid, std::uint32_t a0, std::uint32_t b0) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(iq2xxs_load_gv256(grid, a0)),
                              iq2xxs_load_gv256(grid, b0), 1);
}

OWN_INLINE __m512i iq2xs_load_gv512(const std::uint64_t* grid, std::uint64_t w0, std::uint64_t w1) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(iq2xs_load_gv256(grid, w0)),
                              iq2xs_load_gv256(grid, w1), 1);
}

OWN_INLINE __m512i iq3xxs_step64_vnni(const std::uint32_t* grid, const std::uint8_t* qs, const std::uint8_t* sas,
                                      int p, __m512i xv, __m512i zero512) {
    const __m512i gv = iq3xxs_load_gv512(grid, qs + 16 * p);
    const __mmask64 sm = _cvtu64_mask64(even_sign_mask64_swar(rd32(sas + 8 * p), rd32(sas + 8 * p + 4)));
    return _mm512_dpbusd_epi32(zero512, gv, _mm512_mask_sub_epi8(xv, sm, zero512, xv));
}

OWN_INLINE __m512i iq2xxs_step64_vnni(const std::uint64_t* grid, const std::uint8_t* qs, int p, __m512i xv,
                                      __m512i zero512) {
    const std::uint8_t* qp = qs + 16 * p;
    const __m512i gv = iq2xxs_load_gv512(grid, rd32(qp), rd32(qp + 8));
    const __mmask64 sm = _cvtu64_mask64(even_sign_mask64_swar(rd32(qp + 4), rd32(qp + 12)));
    return _mm512_dpbusd_epi32(zero512, gv, _mm512_mask_sub_epi8(xv, sm, zero512, xv));
}

OWN_INLINE __m512i iq2xs_step64_vnni(const std::uint64_t* grid, const std::uint8_t* qs, int p, __m512i xv,
                                     __m512i zero512) {
    const std::uint8_t* qp = qs + 16 * p;
    const __m512i gv = iq2xs_load_gv512(grid, rd64(qp), rd64(qp + 8));
    const __m128i v16 = _mm_srli_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qp)), 9);
    const std::uint64_t x = static_cast<std::uint64_t>(_mm_cvtsi128_si64(_mm_packus_epi16(v16, v16)));
    const __mmask64 sm = _cvtu64_mask64(even_parity8_swar(x));
    return _mm512_dpbusd_epi32(zero512, gv, _mm512_mask_sub_epi8(xv, sm, zero512, xv));
}

OWN_INLINE __m512i iq4xs_step64_vnni(const std::uint8_t* blk, int p, __m512i xv, __m512i zero512, __m512i m4_512,
                                     __m512i bit3_512, __m512i abs_lut) {
    const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 8 + 32 * p));
    const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 24 + 32 * p));
    const __m256i n0 = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), _mm_srli_epi16(b0, 4), 1);
    const __m256i n1 = _mm256_inserti128_si256(_mm256_castsi128_si256(b1), _mm_srli_epi16(b1, 4), 1);
    const __m512i nib = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1), m4_512);
    const __m512i ax = _mm512_shuffle_epi8(abs_lut, nib);
    const __mmask64 neg = _mm512_testn_epi8_mask(nib, bit3_512);
    return _mm512_dpbusd_epi32(zero512, ax, _mm512_mask_sub_epi8(xv, neg, zero512, xv));
}

OWN_INLINE __m512i q5k_step64_vnni(const std::uint8_t* blk, int g, __m512i qh512, __m512i hmg, __m512i xv,
                                   __m512i zero512, __m512i m4_512, __m512i m16_512) {
    const __m256i raw = load256(blk + 48 + 32 * g);
    const __m512i q_lo = _mm512_and_si512(
        _mm512_inserti64x4(_mm512_castsi256_si512(raw), _mm256_srli_epi16(raw, 4), 1), m4_512);
    const __mmask64 hb = _mm512_test_epi8_mask(qh512, hmg);
    const __m512i q5 = _mm512_mask_add_epi8(q_lo, hb, q_lo, m16_512);
    return _mm512_dpbusd_epi32(zero512, q5, xv);
}

OWN_INLINE __m512i nvfp4_unpack64_vnni(const std::uint8_t* q32, __m256i m4_256, __m512i lut512) {
    const __m256i raw = load256(q32);
    const __m256i lo = _mm256_and_si256(raw, m4_256);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4_256);
    const __m256i p0 = _mm256_unpacklo_epi64(lo, hi);
    const __m256i p1 = _mm256_unpackhi_epi64(lo, hi);
    const __m256i h0 = _mm256_permute2x128_si256(p0, p1, 0x20);
    const __m256i h1 = _mm256_permute2x128_si256(p0, p1, 0x31);
    return _mm512_shuffle_epi8(lut512, _mm512_inserti64x4(_mm512_castsi256_si512(h0), h1, 1));
}
#endif

// ---- IQ2_S (type 22): 256 vals, 82 B; lane = 8*(sb&3) + ib -----------------------------------------------------------
// Cyclic 4-register rotation keeps all 32 lane partials in 4 YMM registers with zero stack spills and 1 compact loop
// body: butterfly_x4(a0, a1, a2, a3) = (a0+a2) + (a1+a3) is invariant under any cyclic shift of (a0, a1, a2, a3)
// because IEEE-754 float32 addition is bit-exact commutative.
OWN_NOINLINE void iq2_s_rows_1tok(const std::uint8_t* w, std::size_t rb, int nsb, int r0, int r1,
                                  const std::int8_t* aq, const float* ad_buf, float* out0) {
    const std::uint64_t* const grid = tables::iq2s_grid();
    const std::uint8_t* const w_end = w + static_cast<std::size_t>(r1) * rb;
    const __m128i m4_128 = _mm_set1_epi8(0x0F);
    const __m256 half = _mm256_set1_ps(0.5f), quarter = _mm256_set1_ps(0.25f);
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i qh_shuf = _mm512_load_si512(kIq2sQhShuf);
    const __m512i qh_shift = _mm512_load_si512(kIq2sQhShift);
    const __m512i m0300 = _mm512_set1_epi16(0x0300);
#endif
    int r = r0;
#if OWN_VNNI
    // J7 2-row unrolled AVX-512 VNNI loop: shares all 4 ZMM activation loads + ad_buf across 2 rows (0-ULP bit-exact).
    for (; r + 1 < r1; r += 2) {
        const std::uint8_t* row0 = w + static_cast<std::size_t>(r) * rb;
        const std::uint8_t* row1 = row0 + rb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk0 = row0 + static_cast<std::size_t>(sb) * 82;
            const std::uint8_t* blk1 = row1 + static_cast<std::size_t>(sb) * 82;
            pf_line(blk0 + 512, w_end);
            pf_line(blk1 + 512, w_end);
            const std::int8_t* qsb = aq + 256 * sb;
            const __m512i x0 = _mm512_load_si512(qsb +   0);
            const __m512i x1 = _mm512_load_si512(qsb +  64);
            const __m512i x2 = _mm512_load_si512(qsb + 128);
            const __m512i x3 = _mm512_load_si512(qsb + 192);
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * sb);

            const __m128i sb8_0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk0 + 74));
            const __m256 dv_0 = _mm256_set1_ps(h2f(rd16(blk0)));
            const __m256 db0_0 = _mm256_mul_ps(_mm256_mul_ps(dv_0, _mm256_add_ps(half, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(sb8_0, m4_128))))), quarter);
            const __m256 db1_0 = _mm256_mul_ps(_mm256_mul_ps(dv_0, _mm256_add_ps(half, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb8_0, 4), m4_128))))), quarter);
            const __m512i idx_0 = iq2s_indices32_vnni(blk0 + 2, blk0 + 66, qh_shuf, qh_shift, m0300);
            const std::uint8_t* sg_0 = blk0 + 34;
            __m256i is0_0, is1_0;
            sum4_512_split2(
                _mm512_dpbusd_epi32(zero512, iq2s_load8_idx128(grid, _mm512_castsi512_si128(idx_0)), _mm512_mask_sub_epi8(x0, _cvtu64_mask64(rd64(sg_0 + 0)), zero512, x0)),
                _mm512_dpbusd_epi32(zero512, iq2s_load8_idx128(grid, _mm512_extracti32x4_epi32(idx_0, 1)), _mm512_mask_sub_epi8(x1, _cvtu64_mask64(rd64(sg_0 + 8)), zero512, x1)),
                _mm512_dpbusd_epi32(zero512, iq2s_load8_idx128(grid, _mm512_extracti32x4_epi32(idx_0, 2)), _mm512_mask_sub_epi8(x2, _cvtu64_mask64(rd64(sg_0 + 16)), zero512, x2)),
                _mm512_dpbusd_epi32(zero512, iq2s_load8_idx128(grid, _mm512_extracti32x4_epi32(idx_0, 3)), _mm512_mask_sub_epi8(x3, _cvtu64_mask64(rd64(sg_0 + 24)), zero512, x3)),
                is0_0, is1_0);
            __m256 cur0 = a0;
            cur0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is0_0), _mm256_mul_ps(db0_0, ad), cur0);
            cur0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is1_0), _mm256_mul_ps(db1_0, ad), cur0);
            a0 = a1; a1 = a2; a2 = a3; a3 = cur0;

            const __m128i sb8_1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk1 + 74));
            const __m256 dv_1 = _mm256_set1_ps(h2f(rd16(blk1)));
            const __m256 db0_1 = _mm256_mul_ps(_mm256_mul_ps(dv_1, _mm256_add_ps(half, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(sb8_1, m4_128))))), quarter);
            const __m256 db1_1 = _mm256_mul_ps(_mm256_mul_ps(dv_1, _mm256_add_ps(half, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb8_1, 4), m4_128))))), quarter);
            const __m512i idx_1 = iq2s_indices32_vnni(blk1 + 2, blk1 + 66, qh_shuf, qh_shift, m0300);
            const std::uint8_t* sg_1 = blk1 + 34;
            __m256i is0_1, is1_1;
            sum4_512_split2(
                _mm512_dpbusd_epi32(zero512, iq2s_load8_idx128(grid, _mm512_castsi512_si128(idx_1)), _mm512_mask_sub_epi8(x0, _cvtu64_mask64(rd64(sg_1 + 0)), zero512, x0)),
                _mm512_dpbusd_epi32(zero512, iq2s_load8_idx128(grid, _mm512_extracti32x4_epi32(idx_1, 1)), _mm512_mask_sub_epi8(x1, _cvtu64_mask64(rd64(sg_1 + 8)), zero512, x1)),
                _mm512_dpbusd_epi32(zero512, iq2s_load8_idx128(grid, _mm512_extracti32x4_epi32(idx_1, 2)), _mm512_mask_sub_epi8(x2, _cvtu64_mask64(rd64(sg_1 + 16)), zero512, x2)),
                _mm512_dpbusd_epi32(zero512, iq2s_load8_idx128(grid, _mm512_extracti32x4_epi32(idx_1, 3)), _mm512_mask_sub_epi8(x3, _cvtu64_mask64(rd64(sg_1 + 24)), zero512, x3)),
                is0_1, is1_1);
            __m256 cur1 = b0;
            cur1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is0_1), _mm256_mul_ps(db0_1, ad), cur1);
            cur1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is1_1), _mm256_mul_ps(db1_1, ad), cur1);
            b0 = b1; b1 = b2; b2 = b3; b3 = cur1;
        }
        out0[r] = butterfly_x4(a0, a1, a2, a3);
        out0[r + 1] = butterfly_x4(b0, b1, b2, b3);
    }
#endif
    for (; r < r1; ++r) {
        const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 82;
            pf_line(blk + 512, w_end);
            const float d = h2f(rd16(blk));
            const __m128i sb8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk + 74));
            const __m256 dv = _mm256_set1_ps(d);
            const __m256 sc0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(sb8, m4_128)));
            const __m256 sc1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb8, 4), m4_128)));
            const __m256 db0 = _mm256_mul_ps(_mm256_mul_ps(dv, _mm256_add_ps(half, sc0)), quarter);
            const __m256 db1 = _mm256_mul_ps(_mm256_mul_ps(dv, _mm256_add_ps(half, sc1)), quarter);
            const std::uint8_t *qs = blk + 2, *signs = blk + 34, *qh = blk + 66;
            const std::int8_t* qsb = aq + 256 * sb;
            __m256i isum0, isum1;
#if OWN_VNNI
            const __m512i idx = iq2s_indices32_vnni(qs, qh, qh_shuf, qh_shift, m0300);
            const __m512i x0 = _mm512_load_si512(qsb +   0);
            const __m512i x1 = _mm512_load_si512(qsb +  64);
            const __m512i x2 = _mm512_load_si512(qsb + 128);
            const __m512i x3 = _mm512_load_si512(qsb + 192);
            const __m512i d0 = _mm512_dpbusd_epi32(
                zero512, iq2s_load8_idx128(grid, _mm512_castsi512_si128(idx)),
                _mm512_mask_sub_epi8(x0, _cvtu64_mask64(rd64(signs + 0)), zero512, x0));
            const __m512i d1 = _mm512_dpbusd_epi32(
                zero512, iq2s_load8_idx128(grid, _mm512_extracti32x4_epi32(idx, 1)),
                _mm512_mask_sub_epi8(x1, _cvtu64_mask64(rd64(signs + 8)), zero512, x1));
            const __m512i d2 = _mm512_dpbusd_epi32(
                zero512, iq2s_load8_idx128(grid, _mm512_extracti32x4_epi32(idx, 2)),
                _mm512_mask_sub_epi8(x2, _cvtu64_mask64(rd64(signs + 16)), zero512, x2));
            const __m512i d3 = _mm512_dpbusd_epi32(
                zero512, iq2s_load8_idx128(grid, _mm512_extracti32x4_epi32(idx, 3)),
                _mm512_mask_sub_epi8(x3, _cvtu64_mask64(rd64(signs + 24)), zero512, x3));
            sum4_512_split2(d0, d1, d2, d3, isum0, isum1);
#else
            __m256i dp[8];
            for (int ib = 0; ib < 8; ++ib) {
                const __m256i gv = iq2s_load_gv256(grid, qs + 4 * ib, qh[ib]);
                const __m256i neg = sign_mask32_avx2(rd32(signs + 4 * ib));
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 32 * ib));
                dp[ib] = dot_u8s8(gv, _mm256_sub_epi8(_mm256_xor_si256(xv, neg), neg));
            }
            sum8_256_split2(dp, isum0, isum1);
#endif
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * sb);
            __m256 cur = a0;
            cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum0), _mm256_mul_ps(db0, ad), cur);
            cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum1), _mm256_mul_ps(db1, ad), cur);
            a0 = a1; a1 = a2; a2 = a3; a3 = cur;
        }
        out0[r] = butterfly_x4(a0, a1, a2, a3);
    }
}

template <bool Cached>
OWN_NOINLINE void iq2_s_rows_gen(const std::uint8_t* w, std::size_t rb, int nsb, const void* const* act, int t0, int nn,
                                 int r0, int r1, float* const* out, const ActPack& ap) {
    const std::uint64_t* const grid = tables::iq2s_grid();
    const std::uint8_t* const w_end = w + static_cast<std::size_t>(r1) * rb;
    const __m128i m4_128 = _mm_set1_epi8(0x0F);
    const __m256 half = _mm256_set1_ps(0.5f), quarter = _mm256_set1_ps(0.25f);
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i qh_shuf = _mm512_load_si512(kIq2sQhShuf);
    const __m512i qh_shift = _mm512_load_si512(kIq2sQhShift);
    const __m512i m0300 = _mm512_set1_epi16(0x0300);
#endif
    for (int r = r0; r < r1; ++r) {
        __m256 acc[kMaxTokens][4];
        for (int t = 0; t < nn; ++t)
            for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
        const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 82;
            pf_line(blk + 512, w_end);
            const float d = h2f(rd16(blk));
            const __m128i sb8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk + 74));
            const __m256 dv = _mm256_set1_ps(d);
            const __m256 sc0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(sb8, m4_128)));
            const __m256 sc1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb8, 4), m4_128)));
            const __m256 db0 = _mm256_mul_ps(_mm256_mul_ps(dv, _mm256_add_ps(half, sc0)), quarter);
            const __m256 db1 = _mm256_mul_ps(_mm256_mul_ps(dv, _mm256_add_ps(half, sc1)), quarter);
            const std::uint8_t *qs = blk + 2, *signs = blk + 34, *qh = blk + 66;
            const int sbl = sb & 3;
#if OWN_VNNI
            const __m512i idx = iq2s_indices32_vnni(qs, qh, qh_shuf, qh_shift, m0300);
            const __m512i gv[4] = {
                iq2s_load8_idx128(grid, _mm512_castsi512_si128(idx)),
                iq2s_load8_idx128(grid, _mm512_extracti32x4_epi32(idx, 1)),
                iq2s_load8_idx128(grid, _mm512_extracti32x4_epi32(idx, 2)),
                iq2s_load8_idx128(grid, _mm512_extracti32x4_epi32(idx, 3)),
            };
            const __mmask64 sm[4] = {
                _cvtu64_mask64(rd64(signs + 0)), _cvtu64_mask64(rd64(signs + 8)),
                _cvtu64_mask64(rd64(signs + 16)), _cvtu64_mask64(rd64(signs + 24)),
            };
            for (int t = 0; t < nn; ++t) {
                __m512i dp[4];
                for (int p = 0; p < 4; ++p) {
                    const __m512i xv = ap.load_q64<Cached>(act, t0, t, 8 * sb + 2 * p);
                    dp[p] = _mm512_dpbusd_epi32(zero512, gv[p], _mm512_mask_sub_epi8(xv, sm[p], zero512, xv));
                }
                __m256i isum0, isum1;
                sum4_512_split2(dp[0], dp[1], dp[2], dp[3], isum0, isum1);
                const __m256 ad = ap.load_d8<Cached>(act, t0, t, 8 * sb);
                __m256 v = acc[t][sbl];
                v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum0), _mm256_mul_ps(db0, ad), v);
                v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum1), _mm256_mul_ps(db1, ad), v);
                acc[t][sbl] = v;
            }
#else
            __m256i gv[8], neg[8];
            for (int ib = 0; ib < 8; ++ib) {
                gv[ib] = iq2s_load_gv256(grid, qs + 4 * ib, qh[ib]);
                neg[ib] = sign_mask32_avx2(rd32(signs + 4 * ib));
            }
            for (int t = 0; t < nn; ++t) {
                __m256i dp[8];
                for (int ib = 0; ib < 8; ++ib) {
                    const __m256i xv = ap.load_q32<Cached>(act, t0, t, 8 * sb + ib);
                    dp[ib] = dot_u8s8(gv[ib], _mm256_sub_epi8(_mm256_xor_si256(xv, neg[ib]), neg[ib]));
                }
                __m256i isum0, isum1;
                sum8_256_split2(dp, isum0, isum1);
                const __m256 ad = ap.load_d8<Cached>(act, t0, t, 8 * sb);
                __m256 v = acc[t][sbl];
                v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum0), _mm256_mul_ps(db0, ad), v);
                v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum1), _mm256_mul_ps(db1, ad), v);
                acc[t][sbl] = v;
            }
#endif
        }
        for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
    }
}

void iq2_s_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
                float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    ActPack ap;
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, nsb * 8);
        if (nn == 1 && ap.cached) iq2_s_rows_1tok(w, rb, nsb, r0, r1, ap.q[0], ap.d[0], out[t0]);
        else if (ap.cached) iq2_s_rows_gen<true>(w, rb, nsb, act, t0, nn, r0, r1, out, ap);
        else iq2_s_rows_gen<false>(w, rb, nsb, act, t0, nn, r0, r1, out, ap);
    }
}

// ---- IQ3_S (type 21): 256 vals, 110 B; lane = 8*(sb&3) + ib ----------------------------------------------------------
OWN_NOINLINE void iq3_s_rows_1tok(const std::uint8_t* w, std::size_t rb, int nsb, int r0, int r1,
                                  const std::int8_t* aq, const float* ad_buf, float* out0) {
    const std::uint32_t* const grid = tables::iq3s_grid();
    const std::uint8_t* const w_end = w + static_cast<std::size_t>(r1) * rb;
    const __m128i m4_128 = _mm_set1_epi8(0x0F);
    const __m256i one32 = _mm256_set1_epi32(1);
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i c256_16 = _mm512_set1_epi16(256);
#endif
    int r = r0;
#if OWN_VNNI
    for (; r + 1 < r1; r += 2) {
        const std::uint8_t* row0 = w + static_cast<std::size_t>(r) * rb;
        const std::uint8_t* row1 = row0 + rb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk0 = row0 + static_cast<std::size_t>(sb) * 110;
            const std::uint8_t* blk1 = row1 + static_cast<std::size_t>(sb) * 110;
            pf_line(blk0 + 512, w_end);
            pf_line(blk0 + 576, w_end);
            pf_line(blk1 + 512, w_end);
            pf_line(blk1 + 576, w_end);
            const std::int8_t* qsb = aq + 256 * sb;
            const __m512i x0 = _mm512_load_si512(qsb +   0);
            const __m512i x1 = _mm512_load_si512(qsb +  64);
            const __m512i x2 = _mm512_load_si512(qsb + 128);
            const __m512i x3 = _mm512_load_si512(qsb + 192);
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * sb);

            const __m128i s4_0 = _mm_cvtsi32_si128(static_cast<int>(rd32(blk0 + 106)));
            const __m128i s8_0 = _mm_and_si128(_mm_unpacklo_epi8(s4_0, _mm_srli_epi16(s4_0, 4)), m4_128);
            const __m256 db_0 = _mm256_mul_ps(_mm256_set1_ps(h2f(rd16(blk0))),
                                              _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_slli_epi32(_mm256_cvtepu8_epi32(s8_0), 1), one32)));
            const __m512i q0_0 = _mm512_cvtepu8_epi16(load256(blk0 + 2));
            const __m512i q1_0 = _mm512_cvtepu8_epi16(load256(blk0 + 34));
            const __m512i idx0_0 = _mm512_mask_add_epi16(q0_0, _cvtu32_mask32(rd32(blk0 + 66)), q0_0, c256_16);
            const __m512i idx1_0 = _mm512_mask_add_epi16(q1_0, _cvtu32_mask32(rd32(blk0 + 70)), q1_0, c256_16);
            const std::uint8_t* sg_0 = blk0 + 74;
            const __m256i is_0 = sum4_512_merge8(
                _mm512_dpbusd_epi32(zero512, iq3s_load16_idx256(grid, _mm512_castsi512_si256(idx0_0)), _mm512_mask_sub_epi8(x0, _cvtu64_mask64(rd64(sg_0 + 0)), zero512, x0)),
                _mm512_dpbusd_epi32(zero512, iq3s_load16_idx256(grid, _mm512_extracti64x4_epi64(idx0_0, 1)), _mm512_mask_sub_epi8(x1, _cvtu64_mask64(rd64(sg_0 + 8)), zero512, x1)),
                _mm512_dpbusd_epi32(zero512, iq3s_load16_idx256(grid, _mm512_castsi512_si256(idx1_0)), _mm512_mask_sub_epi8(x2, _cvtu64_mask64(rd64(sg_0 + 16)), zero512, x2)),
                _mm512_dpbusd_epi32(zero512, iq3s_load16_idx256(grid, _mm512_extracti64x4_epi64(idx1_0, 1)), _mm512_mask_sub_epi8(x3, _cvtu64_mask64(rd64(sg_0 + 24)), zero512, x3)));
            const __m256 cur0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is_0), _mm256_mul_ps(db_0, ad), a0);
            a0 = a1; a1 = a2; a2 = a3; a3 = cur0;

            const __m128i s4_1 = _mm_cvtsi32_si128(static_cast<int>(rd32(blk1 + 106)));
            const __m128i s8_1 = _mm_and_si128(_mm_unpacklo_epi8(s4_1, _mm_srli_epi16(s4_1, 4)), m4_128);
            const __m256 db_1 = _mm256_mul_ps(_mm256_set1_ps(h2f(rd16(blk1))),
                                              _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_slli_epi32(_mm256_cvtepu8_epi32(s8_1), 1), one32)));
            const __m512i q0_1 = _mm512_cvtepu8_epi16(load256(blk1 + 2));
            const __m512i q1_1 = _mm512_cvtepu8_epi16(load256(blk1 + 34));
            const __m512i idx0_1 = _mm512_mask_add_epi16(q0_1, _cvtu32_mask32(rd32(blk1 + 66)), q0_1, c256_16);
            const __m512i idx1_1 = _mm512_mask_add_epi16(q1_1, _cvtu32_mask32(rd32(blk1 + 70)), q1_1, c256_16);
            const std::uint8_t* sg_1 = blk1 + 74;
            const __m256i is_1 = sum4_512_merge8(
                _mm512_dpbusd_epi32(zero512, iq3s_load16_idx256(grid, _mm512_castsi512_si256(idx0_1)), _mm512_mask_sub_epi8(x0, _cvtu64_mask64(rd64(sg_1 + 0)), zero512, x0)),
                _mm512_dpbusd_epi32(zero512, iq3s_load16_idx256(grid, _mm512_extracti64x4_epi64(idx0_1, 1)), _mm512_mask_sub_epi8(x1, _cvtu64_mask64(rd64(sg_1 + 8)), zero512, x1)),
                _mm512_dpbusd_epi32(zero512, iq3s_load16_idx256(grid, _mm512_castsi512_si256(idx1_1)), _mm512_mask_sub_epi8(x2, _cvtu64_mask64(rd64(sg_1 + 16)), zero512, x2)),
                _mm512_dpbusd_epi32(zero512, iq3s_load16_idx256(grid, _mm512_extracti64x4_epi64(idx1_1, 1)), _mm512_mask_sub_epi8(x3, _cvtu64_mask64(rd64(sg_1 + 24)), zero512, x3)));
            const __m256 cur1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is_1), _mm256_mul_ps(db_1, ad), b0);
            b0 = b1; b1 = b2; b2 = b3; b3 = cur1;
        }
        out0[r] = butterfly_x4(a0, a1, a2, a3);
        out0[r + 1] = butterfly_x4(b0, b1, b2, b3);
    }
#endif
    for (; r < r1; ++r) {
        const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 110;
            pf_line(blk + 512, w_end);
            pf_line(blk + 576, w_end);
            const float d = h2f(rd16(blk));
            const __m128i s4 = _mm_cvtsi32_si128(static_cast<int>(rd32(blk + 106)));
            const __m128i s8 = _mm_and_si128(_mm_unpacklo_epi8(s4, _mm_srli_epi16(s4, 4)), m4_128);
            const __m256i sc_odd = _mm256_or_si256(_mm256_slli_epi32(_mm256_cvtepu8_epi32(s8), 1), one32);
            const __m256 db = _mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sc_odd));
            const std::uint8_t *qs = blk + 2, *qh = blk + 66, *signs = blk + 74;
            const std::int8_t* qsb = aq + 256 * sb;
            __m256i isum;
#if OWN_VNNI
            const __m512i q0 = _mm512_cvtepu8_epi16(load256(qs));
            const __m512i q1 = _mm512_cvtepu8_epi16(load256(qs + 32));
            const __m512i idx0 = _mm512_mask_add_epi16(q0, _cvtu32_mask32(rd32(qh)), q0, c256_16);
            const __m512i idx1 = _mm512_mask_add_epi16(q1, _cvtu32_mask32(rd32(qh + 4)), q1, c256_16);
            const __m512i x0 = _mm512_load_si512(qsb +   0);
            const __m512i x1 = _mm512_load_si512(qsb +  64);
            const __m512i x2 = _mm512_load_si512(qsb + 128);
            const __m512i x3 = _mm512_load_si512(qsb + 192);
            const __m512i d0 = _mm512_dpbusd_epi32(
                zero512, iq3s_load16_idx256(grid, _mm512_castsi512_si256(idx0)),
                _mm512_mask_sub_epi8(x0, _cvtu64_mask64(rd64(signs + 0)), zero512, x0));
            const __m512i d1 = _mm512_dpbusd_epi32(
                zero512, iq3s_load16_idx256(grid, _mm512_extracti64x4_epi64(idx0, 1)),
                _mm512_mask_sub_epi8(x1, _cvtu64_mask64(rd64(signs + 8)), zero512, x1));
            const __m512i d2 = _mm512_dpbusd_epi32(
                zero512, iq3s_load16_idx256(grid, _mm512_castsi512_si256(idx1)),
                _mm512_mask_sub_epi8(x2, _cvtu64_mask64(rd64(signs + 16)), zero512, x2));
            const __m512i d3 = _mm512_dpbusd_epi32(
                zero512, iq3s_load16_idx256(grid, _mm512_extracti64x4_epi64(idx1, 1)),
                _mm512_mask_sub_epi8(x3, _cvtu64_mask64(rd64(signs + 24)), zero512, x3));
            isum = sum4_512_merge8(d0, d1, d2, d3);
#else
            __m256i dp[8];
            for (int ib = 0; ib < 8; ++ib) {
                const __m256i gv = iq3s_load_gv256(grid, qs + 8 * ib, qh[ib]);
                const __m256i neg = sign_mask32_avx2(rd32(signs + 4 * ib));
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 32 * ib));
                dp[ib] = dot_u8s8(gv, _mm256_sub_epi8(_mm256_xor_si256(xv, neg), neg));
            }
            isum = sum8_256_merge8(dp);
#endif
            const __m256 cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(db, _mm256_load_ps(ad_buf + 8 * sb)), a0);
            a0 = a1; a1 = a2; a2 = a3; a3 = cur;
        }
        out0[r] = butterfly_x4(a0, a1, a2, a3);
    }
}

template <bool Cached>
OWN_NOINLINE void iq3_s_rows_gen(const std::uint8_t* w, std::size_t rb, int nsb, const void* const* act, int t0, int nn,
                                 int r0, int r1, float* const* out, const ActPack& ap) {
    const std::uint32_t* const grid = tables::iq3s_grid();
    const std::uint8_t* const w_end = w + static_cast<std::size_t>(r1) * rb;
    const __m128i m4_128 = _mm_set1_epi8(0x0F);
    const __m256i one32 = _mm256_set1_epi32(1);
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i c256_16 = _mm512_set1_epi16(256);
#endif
    for (int r = r0; r < r1; ++r) {
        __m256 acc[kMaxTokens][4];
        for (int t = 0; t < nn; ++t)
            for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
        const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 110;
            pf_line(blk + 512, w_end);
            pf_line(blk + 576, w_end);
            const float d = h2f(rd16(blk));
            const __m128i s4 = _mm_cvtsi32_si128(static_cast<int>(rd32(blk + 106)));
            const __m128i s8 = _mm_and_si128(_mm_unpacklo_epi8(s4, _mm_srli_epi16(s4, 4)), m4_128);
            const __m256i sc_odd = _mm256_or_si256(_mm256_slli_epi32(_mm256_cvtepu8_epi32(s8), 1), one32);
            const __m256 db = _mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sc_odd));
            const std::uint8_t *qs = blk + 2, *qh = blk + 66, *signs = blk + 74;
            const int sbl = sb & 3;
#if OWN_VNNI
            const __m512i q0 = _mm512_cvtepu8_epi16(load256(qs));
            const __m512i q1 = _mm512_cvtepu8_epi16(load256(qs + 32));
            const __m512i idx0 = _mm512_mask_add_epi16(q0, _cvtu32_mask32(rd32(qh)), q0, c256_16);
            const __m512i idx1 = _mm512_mask_add_epi16(q1, _cvtu32_mask32(rd32(qh + 4)), q1, c256_16);
            const __m512i gv[4] = {
                iq3s_load16_idx256(grid, _mm512_castsi512_si256(idx0)),
                iq3s_load16_idx256(grid, _mm512_extracti64x4_epi64(idx0, 1)),
                iq3s_load16_idx256(grid, _mm512_castsi512_si256(idx1)),
                iq3s_load16_idx256(grid, _mm512_extracti64x4_epi64(idx1, 1)),
            };
            const __mmask64 sm[4] = {
                _cvtu64_mask64(rd64(signs + 0)), _cvtu64_mask64(rd64(signs + 8)),
                _cvtu64_mask64(rd64(signs + 16)), _cvtu64_mask64(rd64(signs + 24)),
            };
            for (int t = 0; t < nn; ++t) {
                __m512i dp[4];
                for (int p = 0; p < 4; ++p) {
                    const __m512i xv = ap.load_q64<Cached>(act, t0, t, 8 * sb + 2 * p);
                    dp[p] = _mm512_dpbusd_epi32(zero512, gv[p], _mm512_mask_sub_epi8(xv, sm[p], zero512, xv));
                }
                const __m256i isum = sum4_512_merge8(dp[0], dp[1], dp[2], dp[3]);
                acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum),
                                              _mm256_mul_ps(db, ap.load_d8<Cached>(act, t0, t, 8 * sb)), acc[t][sbl]);
            }
#else
            __m256i gv[8], neg[8];
            for (int ib = 0; ib < 8; ++ib) {
                gv[ib] = iq3s_load_gv256(grid, qs + 8 * ib, qh[ib]);
                neg[ib] = sign_mask32_avx2(rd32(signs + 4 * ib));
            }
            for (int t = 0; t < nn; ++t) {
                __m256i dp[8];
                for (int ib = 0; ib < 8; ++ib) {
                    const __m256i xv = ap.load_q32<Cached>(act, t0, t, 8 * sb + ib);
                    dp[ib] = dot_u8s8(gv[ib], _mm256_sub_epi8(_mm256_xor_si256(xv, neg[ib]), neg[ib]));
                }
                const __m256i isum = sum8_256_merge8(dp);
                acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum),
                                              _mm256_mul_ps(db, ap.load_d8<Cached>(act, t0, t, 8 * sb)), acc[t][sbl]);
            }
#endif
        }
        for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
    }
}

void iq3_s_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
                float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    ActPack ap;
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, nsb * 8);
        if (nn == 1 && ap.cached) iq3_s_rows_1tok(w, rb, nsb, r0, r1, ap.q[0], ap.d[0], out[t0]);
        else if (ap.cached) iq3_s_rows_gen<true>(w, rb, nsb, act, t0, nn, r0, r1, out, ap);
        else iq3_s_rows_gen<false>(w, rb, nsb, act, t0, nn, r0, r1, out, ap);
    }
}

// ---- IQ4_XS (type 23): 256 vals, 136 B; lane = 8*(sb&3) + ib ---------------------------------------------------------
OWN_INLINE __m256 iq4xs_scales(const std::uint8_t* blk, __m256i sh_l, __m256i sh_h, __m256i m15_32, __m256i m3_32,
                               __m256i c32_32) {
    const float d = h2f(rd16(blk));
    const __m256i sl = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(rd32(blk + 4))), sh_l), m15_32);
    const __m256i sh = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(rd16(blk + 2))), sh_h), m3_32), 4);
    return _mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_or_si256(sl, sh), c32_32)));
}

OWN_NOINLINE void iq4_xs_rows_1tok(const std::uint8_t* w, std::size_t rb, int nsb, int r0, int r1,
                                   const std::int8_t* aq, const float* ad_buf, float* out0) {
    const std::uint8_t* const w_end = w + static_cast<std::size_t>(r1) * rb;
    const __m256i sh_l = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i sh_h = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i m15_32 = _mm256_set1_epi32(15), m3_32 = _mm256_set1_epi32(3), c32_32 = _mm256_set1_epi32(32);
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i m4_512 = _mm512_set1_epi8(0x0F);
    const __m512i bit3_512 = _mm512_set1_epi8(0x08);
    const __m512i abs_lut = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kAbsIq4nl16)));
#else
    const __m256i m4_256 = _mm256_set1_epi8(0x0F);
    const __m256i signed_lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kSignedIq4nl16)));
#endif
    int r = r0;
#if OWN_VNNI
    for (; r + 1 < r1; r += 2) {
        const std::uint8_t* row0 = w + static_cast<std::size_t>(r) * rb;
        const std::uint8_t* row1 = row0 + rb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk0 = row0 + static_cast<std::size_t>(sb) * 136;
            const std::uint8_t* blk1 = row1 + static_cast<std::size_t>(sb) * 136;
            pf_line(blk0 + 512, w_end);
            pf_line(blk0 + 576, w_end);
            pf_line(blk1 + 512, w_end);
            pf_line(blk1 + 576, w_end);
            const std::int8_t* qsb = aq + 256 * sb;
            const __m512i x0 = _mm512_load_si512(qsb +   0);
            const __m512i x1 = _mm512_load_si512(qsb +  64);
            const __m512i x2 = _mm512_load_si512(qsb + 128);
            const __m512i x3 = _mm512_load_si512(qsb + 192);
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * sb);

            const __m256 dl0 = iq4xs_scales(blk0, sh_l, sh_h, m15_32, m3_32, c32_32);
            const __m256i is0 = sum4_512_merge8(
                iq4xs_step64_vnni(blk0, 0, x0, zero512, m4_512, bit3_512, abs_lut),
                iq4xs_step64_vnni(blk0, 1, x1, zero512, m4_512, bit3_512, abs_lut),
                iq4xs_step64_vnni(blk0, 2, x2, zero512, m4_512, bit3_512, abs_lut),
                iq4xs_step64_vnni(blk0, 3, x3, zero512, m4_512, bit3_512, abs_lut));
            const __m256 cur0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is0), _mm256_mul_ps(dl0, ad), a0);
            a0 = a1; a1 = a2; a2 = a3; a3 = cur0;

            const __m256 dl1 = iq4xs_scales(blk1, sh_l, sh_h, m15_32, m3_32, c32_32);
            const __m256i is1 = sum4_512_merge8(
                iq4xs_step64_vnni(blk1, 0, x0, zero512, m4_512, bit3_512, abs_lut),
                iq4xs_step64_vnni(blk1, 1, x1, zero512, m4_512, bit3_512, abs_lut),
                iq4xs_step64_vnni(blk1, 2, x2, zero512, m4_512, bit3_512, abs_lut),
                iq4xs_step64_vnni(blk1, 3, x3, zero512, m4_512, bit3_512, abs_lut));
            const __m256 cur1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is1), _mm256_mul_ps(dl1, ad), b0);
            b0 = b1; b1 = b2; b2 = b3; b3 = cur1;
        }
        out0[r] = butterfly_x4(a0, a1, a2, a3);
        out0[r + 1] = butterfly_x4(b0, b1, b2, b3);
    }
#endif
    for (; r < r1; ++r) {
        const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 136;
            pf_line(blk + 512, w_end);
            pf_line(blk + 576, w_end);
            const __m256 dl = iq4xs_scales(blk, sh_l, sh_h, m15_32, m3_32, c32_32);
            const std::int8_t* qsb = aq + 256 * sb;
            __m256i isum;
#if OWN_VNNI
            isum = sum4_512_merge8(
                iq4xs_step64_vnni(blk, 0, _mm512_load_si512(qsb +   0), zero512, m4_512, bit3_512, abs_lut),
                iq4xs_step64_vnni(blk, 1, _mm512_load_si512(qsb +  64), zero512, m4_512, bit3_512, abs_lut),
                iq4xs_step64_vnni(blk, 2, _mm512_load_si512(qsb + 128), zero512, m4_512, bit3_512, abs_lut),
                iq4xs_step64_vnni(blk, 3, _mm512_load_si512(qsb + 192), zero512, m4_512, bit3_512, abs_lut));
#else
            __m256i dp[8];
            for (int p = 0; p < 4; ++p) {
                const __m256i raw = load256(blk + 8 + 32 * p);
                const __m256i lo = _mm256_shuffle_epi8(signed_lut, _mm256_and_si256(raw, m4_256));
                const __m256i hi = _mm256_shuffle_epi8(signed_lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4_256));
                const __m256i k0 = _mm256_permute2x128_si256(lo, hi, 0x20);
                const __m256i k1 = _mm256_permute2x128_si256(lo, hi, 0x31);
                dp[2 * p + 0] = dot_u8s8(_mm256_abs_epi8(k0), _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 64 * p)), k0));
                dp[2 * p + 1] = dot_u8s8(_mm256_abs_epi8(k1), _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 64 * p + 32)), k1));
            }
            isum = sum8_256_merge8(dp);
#endif
            const __m256 cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(dl, _mm256_load_ps(ad_buf + 8 * sb)), a0);
            a0 = a1; a1 = a2; a2 = a3; a3 = cur;
        }
        out0[r] = butterfly_x4(a0, a1, a2, a3);
    }
}

template <bool Cached>
OWN_NOINLINE void iq4_xs_rows_gen(const std::uint8_t* w, std::size_t rb, int nsb, const void* const* act, int t0,
                                  int nn, int r0, int r1, float* const* out, const ActPack& ap) {
    const std::uint8_t* const w_end = w + static_cast<std::size_t>(r1) * rb;
    const __m256i sh_l = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i sh_h = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i m15_32 = _mm256_set1_epi32(15), m3_32 = _mm256_set1_epi32(3), c32_32 = _mm256_set1_epi32(32);
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i m4_512 = _mm512_set1_epi8(0x0F);
    const __m512i bit3_512 = _mm512_set1_epi8(0x08);
    const __m512i abs_lut = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kAbsIq4nl16)));
#else
    const __m256i m4_256 = _mm256_set1_epi8(0x0F);
    const __m256i signed_lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kSignedIq4nl16)));
#endif
    for (int r = r0; r < r1; ++r) {
        __m256 acc[kMaxTokens][4];
        for (int t = 0; t < nn; ++t)
            for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
        const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 136;
            pf_line(blk + 512, w_end);
            pf_line(blk + 576, w_end);
            const __m256 dl = iq4xs_scales(blk, sh_l, sh_h, m15_32, m3_32, c32_32);
            const int sbl = sb & 3;
#if OWN_VNNI
            __m512i ax[4];
            __mmask64 neg[4];
            for (int p = 0; p < 4; ++p) {
                const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 8 + 32 * p));
                const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 24 + 32 * p));
                const __m256i n0 = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), _mm_srli_epi16(b0, 4), 1);
                const __m256i n1 = _mm256_inserti128_si256(_mm256_castsi128_si256(b1), _mm_srli_epi16(b1, 4), 1);
                const __m512i nib = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1), m4_512);
                ax[p] = _mm512_shuffle_epi8(abs_lut, nib);
                neg[p] = _mm512_testn_epi8_mask(nib, bit3_512);
            }
            for (int t = 0; t < nn; ++t) {
                __m512i dp[4];
                for (int p = 0; p < 4; ++p) {
                    const __m512i xv = ap.load_q64<Cached>(act, t0, t, 8 * sb + 2 * p);
                    dp[p] = _mm512_dpbusd_epi32(zero512, ax[p], _mm512_mask_sub_epi8(xv, neg[p], zero512, xv));
                }
                const __m256i isum = sum4_512_merge8(dp[0], dp[1], dp[2], dp[3]);
                acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum),
                                              _mm256_mul_ps(dl, ap.load_d8<Cached>(act, t0, t, 8 * sb)), acc[t][sbl]);
            }
#else
            __m256i kv[8], av[8];
            for (int p = 0; p < 4; ++p) {
                const __m256i raw = load256(blk + 8 + 32 * p);
                const __m256i lo = _mm256_shuffle_epi8(signed_lut, _mm256_and_si256(raw, m4_256));
                const __m256i hi = _mm256_shuffle_epi8(signed_lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4_256));
                kv[2 * p] = _mm256_permute2x128_si256(lo, hi, 0x20);
                kv[2 * p + 1] = _mm256_permute2x128_si256(lo, hi, 0x31);
                av[2 * p] = _mm256_abs_epi8(kv[2 * p]);
                av[2 * p + 1] = _mm256_abs_epi8(kv[2 * p + 1]);
            }
            for (int t = 0; t < nn; ++t) {
                __m256i dp[8];
                for (int ib = 0; ib < 8; ++ib)
                    dp[ib] = dot_u8s8(av[ib], _mm256_sign_epi8(ap.load_q32<Cached>(act, t0, t, 8 * sb + ib), kv[ib]));
                const __m256i isum = sum8_256_merge8(dp);
                acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum),
                                              _mm256_mul_ps(dl, ap.load_d8<Cached>(act, t0, t, 8 * sb)), acc[t][sbl]);
            }
#endif
        }
        for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
    }
}

void iq4_xs_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
                 float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    ActPack ap;
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, nsb * 8);
        if (nn == 1 && ap.cached) iq4_xs_rows_1tok(w, rb, nsb, r0, r1, ap.q[0], ap.d[0], out[t0]);
        else if (ap.cached) iq4_xs_rows_gen<true>(w, rb, nsb, act, t0, nn, r0, r1, out, ap);
        else iq4_xs_rows_gen<false>(w, rb, nsb, act, t0, nn, r0, r1, out, ap);
    }
}

// ---- Q5_K (type 13): 256 vals, 176 B; lane = 8*(sb&3) + j, ActBlock::s min term -------------------------------------
OWN_INLINE void unpack_q5k_scales_vec(const std::uint8_t* blk, __m256& dsc, __m256& mm) {
    const float d = h2f(rd16(blk)), dmin = h2f(rd16(blk + 2));
    const std::uint32_t u0 = rd32(blk + 4), u1 = rd32(blk + 8), u2 = rd32(blk + 12);
    const std::uint32_t sc_lo = u0 & 0x3f3f3f3fu, mn_lo = u1 & 0x3f3f3f3fu;
    const std::uint32_t sc_hi = (u2 & 0x0f0f0f0fu) | (((u0 >> 6) & 0x03030303u) << 4);
    const std::uint32_t mn_hi = ((u2 >> 4) & 0x0f0f0f0fu) | (((u1 >> 6) & 0x03030303u) << 4);
    const __m256i sci = _mm256_cvtepu8_epi32(_mm_set_epi32(0, 0, static_cast<int>(sc_hi), static_cast<int>(sc_lo)));
    const __m256i mni = _mm256_cvtepu8_epi32(_mm_set_epi32(0, 0, static_cast<int>(mn_hi), static_cast<int>(mn_lo)));
    dsc = _mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sci));
    mm = _mm256_mul_ps(_mm256_set1_ps(dmin), _mm256_cvtepi32_ps(mni));
}

template <bool Cached>
OWN_INLINE __m256 load_act_s8(const void* const* act, int t0, int t, int b0,
                              const float act_s[kMaxTokens][kActCacheBlocks]) {
    if constexpr (Cached) {
        return _mm256_load_ps(&act_s[t][b0]);
    } else {
        const ActBlock* a = ab(act[t0 + t]) + b0;
        return _mm256_setr_ps(a[0].s, a[1].s, a[2].s, a[3].s, a[4].s, a[5].s, a[6].s, a[7].s);
    }
}

OWN_NOINLINE void q5k_rows_1tok(const std::uint8_t* w, std::size_t rb, int nsb, int r0, int r1,
                                const std::int8_t* aq, const float* ad_buf, const float* as_buf, float* out0) {
    const std::uint8_t* const w_end = w + static_cast<std::size_t>(r1) * rb;
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i m4_512 = _mm512_set1_epi8(0x0F);
    const __m512i m16_512 = _mm512_set1_epi8(16);
    const __m512i hm512[4] = {
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x01)), _mm256_set1_epi8(0x02), 1),
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x04)), _mm256_set1_epi8(0x08), 1),
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x10)), _mm256_set1_epi8(0x20), 1),
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x40)), _mm256_set1_epi8(static_cast<char>(0x80)), 1),
    };
#else
    const __m256i m4_256 = _mm256_set1_epi8(0x0F);
    const __m256i m16_256 = _mm256_set1_epi8(16);
#endif
    for (int r = r0; r < r1; ++r) {
        const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 176;
            pf_line(blk + 512, w_end);
            pf_line(blk + 576, w_end);
            __m256 dsc, mm;
            unpack_q5k_scales_vec(blk, dsc, mm);
            const std::int8_t* qsb = aq + 256 * sb;
            __m256i isum;
#if OWN_VNNI
            const __m512i qh512 = _mm512_broadcast_i64x4(load256(blk + 16));
            isum = sum4_512_merge8(
                q5k_step64_vnni(blk, 0, qh512, hm512[0], _mm512_load_si512(qsb +   0), zero512, m4_512, m16_512),
                q5k_step64_vnni(blk, 1, qh512, hm512[1], _mm512_load_si512(qsb +  64), zero512, m4_512, m16_512),
                q5k_step64_vnni(blk, 2, qh512, hm512[2], _mm512_load_si512(qsb + 128), zero512, m4_512, m16_512),
                q5k_step64_vnni(blk, 3, qh512, hm512[3], _mm512_load_si512(qsb + 192), zero512, m4_512, m16_512));
#else
            const __m256i qh = load256(blk + 16);
            __m256i dp[8];
            for (int g = 0; g < 4; ++g) {
                const __m256i raw = load256(blk + 48 + 32 * g);
                const __m256i mv0 = _mm256_set1_epi8(static_cast<char>(1u << (2 * g)));
                const __m256i mv1 = _mm256_set1_epi8(static_cast<char>(1u << (2 * g + 1)));
                const __m256i hb0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, mv0), mv0), m16_256);
                const __m256i hb1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, mv1), mv1), m16_256);
                const __m256i q0 = _mm256_or_si256(_mm256_and_si256(raw, m4_256), hb0);
                const __m256i q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m4_256), hb1);
                dp[2 * g + 0] = dot_u8s8(q0, _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 64 * g)));
                dp[2 * g + 1] = dot_u8s8(q1, _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 64 * g + 32)));
            }
            isum = sum8_256_merge8(dp);
#endif
            __m256 cur = a0;
            cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(dsc, _mm256_load_ps(ad_buf + 8 * sb)), cur);
            cur = _mm256_fnmadd_ps(mm, _mm256_load_ps(as_buf + 8 * sb), cur);
            a0 = a1; a1 = a2; a2 = a3; a3 = cur;
        }
        out0[r] = butterfly_x4(a0, a1, a2, a3);
    }
}

template <bool Cached>
OWN_NOINLINE void q5k_rows_gen(const std::uint8_t* w, std::size_t rb, int nsb, const void* const* act, int t0, int nn,
                               int r0, int r1, float* const* out, const ActPack& ap,
                               const float act_s[kMaxTokens][kActCacheBlocks]) {
    const std::uint8_t* const w_end = w + static_cast<std::size_t>(r1) * rb;
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i m4_512 = _mm512_set1_epi8(0x0F);
    const __m512i m16_512 = _mm512_set1_epi8(16);
    const __m512i hm512[4] = {
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x01)), _mm256_set1_epi8(0x02), 1),
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x04)), _mm256_set1_epi8(0x08), 1),
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x10)), _mm256_set1_epi8(0x20), 1),
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x40)), _mm256_set1_epi8(static_cast<char>(0x80)), 1),
    };
#else
    const __m256i m4_256 = _mm256_set1_epi8(0x0F);
    const __m256i m16_256 = _mm256_set1_epi8(16);
#endif
    for (int r = r0; r < r1; ++r) {
        __m256 acc[kMaxTokens][4];
        for (int t = 0; t < nn; ++t)
            for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
        const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 176;
            pf_line(blk + 512, w_end);
            pf_line(blk + 576, w_end);
            __m256 dsc, mm;
            unpack_q5k_scales_vec(blk, dsc, mm);
            const int sbl = sb & 3;
#if OWN_VNNI
            const __m512i qh512 = _mm512_broadcast_i64x4(load256(blk + 16));
            __m512i q5v[4];
            for (int g = 0; g < 4; ++g) {
                const __m256i raw = load256(blk + 48 + 32 * g);
                const __m512i q_lo = _mm512_and_si512(
                    _mm512_inserti64x4(_mm512_castsi256_si512(raw), _mm256_srli_epi16(raw, 4), 1), m4_512);
                const __mmask64 hb = _mm512_test_epi8_mask(qh512, hm512[g]);
                q5v[g] = _mm512_mask_add_epi8(q_lo, hb, q_lo, m16_512);
            }
            for (int t = 0; t < nn; ++t) {
                __m512i dp[4];
                for (int g = 0; g < 4; ++g)
                    dp[g] = _mm512_dpbusd_epi32(zero512, q5v[g], ap.load_q64<Cached>(act, t0, t, 8 * sb + 2 * g));
                const __m256i isum = sum4_512_merge8(dp[0], dp[1], dp[2], dp[3]);
                __m256 v = acc[t][sbl];
                v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(dsc, ap.load_d8<Cached>(act, t0, t, 8 * sb)), v);
                v = _mm256_fnmadd_ps(mm, load_act_s8<Cached>(act, t0, t, 8 * sb, act_s), v);
                acc[t][sbl] = v;
            }
#else
            const __m256i qh = load256(blk + 16);
            __m256i q5v[8];
            for (int g = 0; g < 4; ++g) {
                const __m256i raw = load256(blk + 48 + 32 * g);
                const __m256i mv0 = _mm256_set1_epi8(static_cast<char>(1u << (2 * g)));
                const __m256i mv1 = _mm256_set1_epi8(static_cast<char>(1u << (2 * g + 1)));
                const __m256i hb0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, mv0), mv0), m16_256);
                const __m256i hb1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, mv1), mv1), m16_256);
                q5v[2 * g] = _mm256_or_si256(_mm256_and_si256(raw, m4_256), hb0);
                q5v[2 * g + 1] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), m4_256), hb1);
            }
            for (int t = 0; t < nn; ++t) {
                __m256i dp[8];
                for (int j = 0; j < 8; ++j) dp[j] = dot_u8s8(q5v[j], ap.load_q32<Cached>(act, t0, t, 8 * sb + j));
                const __m256i isum = sum8_256_merge8(dp);
                __m256 v = acc[t][sbl];
                v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(dsc, ap.load_d8<Cached>(act, t0, t, 8 * sb)), v);
                v = _mm256_fnmadd_ps(mm, load_act_s8<Cached>(act, t0, t, 8 * sb, act_s), v);
                acc[t][sbl] = v;
            }
#endif
        }
        for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
    }
}

void q5k_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
              float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    const int n32 = nsb * 8;
    ActPack ap;
    alignas(32) float act_s[kMaxTokens][kActCacheBlocks];
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, n32);
        if (ap.cached) {
            for (int t = 0; t < nn; ++t) {
                const ActBlock* a = ab(act[t0 + t]);
                for (int b = 0; b < n32; ++b) act_s[t][b] = a[b].s;
            }
        }
        if (nn == 1 && ap.cached) q5k_rows_1tok(w, rb, nsb, r0, r1, ap.q[0], ap.d[0], act_s[0], out[t0]);
        else if (ap.cached) q5k_rows_gen<true>(w, rb, nsb, act, t0, nn, r0, r1, out, ap, act_s);
        else q5k_rows_gen<false>(w, rb, nsb, act, t0, nn, r0, r1, out, ap, act_s);
    }
}

// ---- IQ3_XXS (type 18): 256 vals, 98 B; lane = 8*(sb&3) + ib ---------------------------------------------------------
OWN_NOINLINE void iq3_xxs_rows_1tok(const std::uint8_t* w, std::size_t rb, int nsb, int r0, int r1,
                                    const std::int8_t* aq, const float* ad_buf, float* out0) {
    const std::uint32_t* const grid = tables::iq3xxs_grid();
    const std::uint8_t* const w_end = w + static_cast<std::size_t>(r1) * rb;
    const __m256 half = _mm256_set1_ps(0.5f);
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
#endif
    int r = r0;
#if OWN_VNNI
    for (; r + 1 < r1; r += 2) {
        const std::uint8_t* row0 = w + static_cast<std::size_t>(r) * rb;
        const std::uint8_t* row1 = row0 + rb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk0 = row0 + static_cast<std::size_t>(sb) * 98;
            const std::uint8_t* blk1 = row1 + static_cast<std::size_t>(sb) * 98;
            pf_line(blk0 + 512, w_end);
            pf_line(blk0 + 576, w_end);
            pf_line(blk1 + 512, w_end);
            pf_line(blk1 + 576, w_end);
            const std::int8_t* qsb = aq + 256 * sb;
            const __m512i x0 = _mm512_load_si512(qsb +   0);
            const __m512i x1 = _mm512_load_si512(qsb +  64);
            const __m512i x2 = _mm512_load_si512(qsb + 128);
            const __m512i x3 = _mm512_load_si512(qsb + 192);
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * sb);

            const __m256 sc_0 = _mm256_cvtepi32_ps(_mm256_srli_epi32(load256(blk0 + 66), 28));
            const __m256 db_0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(h2f(rd16(blk0))), _mm256_add_ps(half, sc_0)), half);
            const __m256i is_0 = sum4_512_merge8(
                iq3xxs_step64_vnni(grid, blk0 + 2, blk0 + 66, 0, x0, zero512),
                iq3xxs_step64_vnni(grid, blk0 + 2, blk0 + 66, 1, x1, zero512),
                iq3xxs_step64_vnni(grid, blk0 + 2, blk0 + 66, 2, x2, zero512),
                iq3xxs_step64_vnni(grid, blk0 + 2, blk0 + 66, 3, x3, zero512));
            const __m256 cur0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is_0), _mm256_mul_ps(db_0, ad), a0);
            a0 = a1; a1 = a2; a2 = a3; a3 = cur0;

            const __m256 sc_1 = _mm256_cvtepi32_ps(_mm256_srli_epi32(load256(blk1 + 66), 28));
            const __m256 db_1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(h2f(rd16(blk1))), _mm256_add_ps(half, sc_1)), half);
            const __m256i is_1 = sum4_512_merge8(
                iq3xxs_step64_vnni(grid, blk1 + 2, blk1 + 66, 0, x0, zero512),
                iq3xxs_step64_vnni(grid, blk1 + 2, blk1 + 66, 1, x1, zero512),
                iq3xxs_step64_vnni(grid, blk1 + 2, blk1 + 66, 2, x2, zero512),
                iq3xxs_step64_vnni(grid, blk1 + 2, blk1 + 66, 3, x3, zero512));
            const __m256 cur1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is_1), _mm256_mul_ps(db_1, ad), b0);
            b0 = b1; b1 = b2; b2 = b3; b3 = cur1;
        }
        out0[r] = butterfly_x4(a0, a1, a2, a3);
        out0[r + 1] = butterfly_x4(b0, b1, b2, b3);
    }
#endif
    for (; r < r1; ++r) {
        const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 98;
            pf_line(blk + 512, w_end);
            pf_line(blk + 576, w_end);
            const float d = h2f(rd16(blk));
            const __m256 sc = _mm256_cvtepi32_ps(_mm256_srli_epi32(load256(blk + 66), 28));
            const __m256 db = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(d), _mm256_add_ps(half, sc)), half);
            const std::uint8_t *qs = blk + 2, *sas = blk + 66;
            const std::int8_t* qsb = aq + 256 * sb;
            __m256i isum;
#if OWN_VNNI
            isum = sum4_512_merge8(
                iq3xxs_step64_vnni(grid, qs, sas, 0, _mm512_load_si512(qsb +   0), zero512),
                iq3xxs_step64_vnni(grid, qs, sas, 1, _mm512_load_si512(qsb +  64), zero512),
                iq3xxs_step64_vnni(grid, qs, sas, 2, _mm512_load_si512(qsb + 128), zero512),
                iq3xxs_step64_vnni(grid, qs, sas, 3, _mm512_load_si512(qsb + 192), zero512));
#else
            __m256i dp[8];
            for (int ib = 0; ib < 8; ++ib) {
                const __m256i gv = iq3xxs_load_gv256(grid, qs + 8 * ib);
                const std::uint32_t s32 = rd32(sas + 4 * ib);
                const __m256i neg = _mm256_set_epi64x(
                    static_cast<long long>(kEvenSignsAvx2.neg64[(s32 >> 21) & 127u]),
                    static_cast<long long>(kEvenSignsAvx2.neg64[(s32 >> 14) & 127u]),
                    static_cast<long long>(kEvenSignsAvx2.neg64[(s32 >>  7) & 127u]),
                    static_cast<long long>(kEvenSignsAvx2.neg64[ s32        & 127u]));
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 32 * ib));
                dp[ib] = dot_u8s8(gv, _mm256_sub_epi8(_mm256_xor_si256(xv, neg), neg));
            }
            isum = sum8_256_merge8(dp);
#endif
            const __m256 cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(db, _mm256_load_ps(ad_buf + 8 * sb)), a0);
            a0 = a1; a1 = a2; a2 = a3; a3 = cur;
        }
        out0[r] = butterfly_x4(a0, a1, a2, a3);
    }
}

template <bool Cached>
OWN_NOINLINE void iq3_xxs_rows_gen(const std::uint8_t* w, std::size_t rb, int nsb, const void* const* act, int t0,
                                   int nn, int r0, int r1, float* const* out, const ActPack& ap) {
    const std::uint32_t* const grid = tables::iq3xxs_grid();
    const std::uint8_t* const w_end = w + static_cast<std::size_t>(r1) * rb;
    const __m256 half = _mm256_set1_ps(0.5f);
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
#endif
    for (int r = r0; r < r1; ++r) {
        __m256 acc[kMaxTokens][4];
        for (int t = 0; t < nn; ++t)
            for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
        const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 98;
            pf_line(blk + 512, w_end);
            pf_line(blk + 576, w_end);
            const float d = h2f(rd16(blk));
            const __m256 sc = _mm256_cvtepi32_ps(_mm256_srli_epi32(load256(blk + 66), 28));
            const __m256 db = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(d), _mm256_add_ps(half, sc)), half);
            const std::uint8_t *qs = blk + 2, *sas = blk + 66;
            const int sbl = sb & 3;
#if OWN_VNNI
            __m512i gv[4];
            __mmask64 sm[4];
            for (int p = 0; p < 4; ++p) {
                gv[p] = iq3xxs_load_gv512(grid, qs + 16 * p);
                sm[p] = _cvtu64_mask64(even_sign_mask64_swar(rd32(sas + 8 * p), rd32(sas + 8 * p + 4)));
            }
            for (int t = 0; t < nn; ++t) {
                __m512i dp[4];
                for (int p = 0; p < 4; ++p) {
                    const __m512i xv = ap.load_q64<Cached>(act, t0, t, 8 * sb + 2 * p);
                    dp[p] = _mm512_dpbusd_epi32(zero512, gv[p], _mm512_mask_sub_epi8(xv, sm[p], zero512, xv));
                }
                const __m256i isum = sum4_512_merge8(dp[0], dp[1], dp[2], dp[3]);
                acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum),
                                              _mm256_mul_ps(db, ap.load_d8<Cached>(act, t0, t, 8 * sb)), acc[t][sbl]);
            }
#else
            __m256i gv[8], neg[8];
            for (int ib = 0; ib < 8; ++ib) {
                gv[ib] = iq3xxs_load_gv256(grid, qs + 8 * ib);
                const std::uint32_t s32 = rd32(sas + 4 * ib);
                neg[ib] = _mm256_set_epi64x(
                    static_cast<long long>(kEvenSignsAvx2.neg64[(s32 >> 21) & 127u]),
                    static_cast<long long>(kEvenSignsAvx2.neg64[(s32 >> 14) & 127u]),
                    static_cast<long long>(kEvenSignsAvx2.neg64[(s32 >>  7) & 127u]),
                    static_cast<long long>(kEvenSignsAvx2.neg64[ s32        & 127u]));
            }
            for (int t = 0; t < nn; ++t) {
                __m256i dp[8];
                for (int ib = 0; ib < 8; ++ib) {
                    const __m256i xv = ap.load_q32<Cached>(act, t0, t, 8 * sb + ib);
                    dp[ib] = dot_u8s8(gv[ib], _mm256_sub_epi8(_mm256_xor_si256(xv, neg[ib]), neg[ib]));
                }
                const __m256i isum = sum8_256_merge8(dp);
                acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum),
                                              _mm256_mul_ps(db, ap.load_d8<Cached>(act, t0, t, 8 * sb)), acc[t][sbl]);
            }
#endif
        }
        for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
    }
}

void iq3_xxs_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
                  float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    ActPack ap;
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, nsb * 8);
        if (nn == 1 && ap.cached) iq3_xxs_rows_1tok(w, rb, nsb, r0, r1, ap.q[0], ap.d[0], out[t0]);
        else if (ap.cached) iq3_xxs_rows_gen<true>(w, rb, nsb, act, t0, nn, r0, r1, out, ap);
        else iq3_xxs_rows_gen<false>(w, rb, nsb, act, t0, nn, r0, r1, out, ap);
    }
}

// ---- IQ2_XXS (type 16): 256 vals, 66 B; lane = 8*(sb&3) + ib ---------------------------------------------------------
OWN_NOINLINE void iq2_xxs_rows_1tok(const std::uint8_t* w, std::size_t rb, int nsb, int r0, int r1,
                                    const std::int8_t* aq, const float* ad_buf, float* out0) {
    const std::uint64_t* const grid = tables::iq2xxs_grid();
    const std::uint8_t* const w_end = w + static_cast<std::size_t>(r1) * rb;
    const __m256 half = _mm256_set1_ps(0.5f), quarter = _mm256_set1_ps(0.25f);
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
#endif
    int r = r0;
#if OWN_VNNI
    for (; r + 1 < r1; r += 2) {
        const std::uint8_t* row0 = w + static_cast<std::size_t>(r) * rb;
        const std::uint8_t* row1 = row0 + rb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk0 = row0 + static_cast<std::size_t>(sb) * 66;
            const std::uint8_t* blk1 = row1 + static_cast<std::size_t>(sb) * 66;
            pf_line(blk0 + 512, w_end);
            pf_line(blk1 + 512, w_end);
            const std::int8_t* qsb = aq + 256 * sb;
            const __m512i x0 = _mm512_load_si512(qsb +   0);
            const __m512i x1 = _mm512_load_si512(qsb +  64);
            const __m512i x2 = _mm512_load_si512(qsb + 128);
            const __m512i x3 = _mm512_load_si512(qsb + 192);
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * sb);

            const __m256i aux1_0 = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(
                _mm256_castsi256_ps(load256(blk0 + 2)), _mm256_castsi256_ps(load256(blk0 + 34)), 0xDD)), 0xD8);
            const __m256 db_0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(h2f(rd16(blk0))),
                                                            _mm256_add_ps(half, _mm256_cvtepi32_ps(_mm256_srli_epi32(aux1_0, 28)))), quarter);
            const __m256i is_0 = sum4_512_merge8(
                iq2xxs_step64_vnni(grid, blk0 + 2, 0, x0, zero512),
                iq2xxs_step64_vnni(grid, blk0 + 2, 1, x1, zero512),
                iq2xxs_step64_vnni(grid, blk0 + 2, 2, x2, zero512),
                iq2xxs_step64_vnni(grid, blk0 + 2, 3, x3, zero512));
            const __m256 cur0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is_0), _mm256_mul_ps(db_0, ad), a0);
            a0 = a1; a1 = a2; a2 = a3; a3 = cur0;

            const __m256i aux1_1 = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(
                _mm256_castsi256_ps(load256(blk1 + 2)), _mm256_castsi256_ps(load256(blk1 + 34)), 0xDD)), 0xD8);
            const __m256 db_1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(h2f(rd16(blk1))),
                                                            _mm256_add_ps(half, _mm256_cvtepi32_ps(_mm256_srli_epi32(aux1_1, 28)))), quarter);
            const __m256i is_1 = sum4_512_merge8(
                iq2xxs_step64_vnni(grid, blk1 + 2, 0, x0, zero512),
                iq2xxs_step64_vnni(grid, blk1 + 2, 1, x1, zero512),
                iq2xxs_step64_vnni(grid, blk1 + 2, 2, x2, zero512),
                iq2xxs_step64_vnni(grid, blk1 + 2, 3, x3, zero512));
            const __m256 cur1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is_1), _mm256_mul_ps(db_1, ad), b0);
            b0 = b1; b1 = b2; b2 = b3; b3 = cur1;
        }
        out0[r] = butterfly_x4(a0, a1, a2, a3);
        out0[r + 1] = butterfly_x4(b0, b1, b2, b3);
    }
#endif
    for (; r < r1; ++r) {
        const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 66;
            pf_line(blk + 512, w_end);
            const float d = h2f(rd16(blk));
            const __m256 q0f = _mm256_castsi256_ps(load256(blk + 2));
            const __m256 q1f = _mm256_castsi256_ps(load256(blk + 34));
            const __m256i aux1_v = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(q0f, q1f, 0xDD)), 0xD8);
            const __m256 sc = _mm256_cvtepi32_ps(_mm256_srli_epi32(aux1_v, 28));
            const __m256 db = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(d), _mm256_add_ps(half, sc)), quarter);
            const std::uint8_t* qs = blk + 2;
            const std::int8_t* qsb = aq + 256 * sb;
            __m256i isum;
#if OWN_VNNI
            isum = sum4_512_merge8(
                iq2xxs_step64_vnni(grid, qs, 0, _mm512_load_si512(qsb +   0), zero512),
                iq2xxs_step64_vnni(grid, qs, 1, _mm512_load_si512(qsb +  64), zero512),
                iq2xxs_step64_vnni(grid, qs, 2, _mm512_load_si512(qsb + 128), zero512),
                iq2xxs_step64_vnni(grid, qs, 3, _mm512_load_si512(qsb + 192), zero512));
#else
            __m256i dp[8];
            for (int ib = 0; ib < 8; ++ib) {
                const std::uint32_t a0w = rd32(qs + 8 * ib), a1w = rd32(qs + 8 * ib + 4);
                const __m256i gv = iq2xxs_load_gv256(grid, a0w);
                const __m256i neg = _mm256_set_epi64x(
                    static_cast<long long>(kEvenSignsAvx2.neg64[(a1w >> 21) & 127u]),
                    static_cast<long long>(kEvenSignsAvx2.neg64[(a1w >> 14) & 127u]),
                    static_cast<long long>(kEvenSignsAvx2.neg64[(a1w >>  7) & 127u]),
                    static_cast<long long>(kEvenSignsAvx2.neg64[ a1w        & 127u]));
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 32 * ib));
                dp[ib] = dot_u8s8(gv, _mm256_sub_epi8(_mm256_xor_si256(xv, neg), neg));
            }
            isum = sum8_256_merge8(dp);
#endif
            const __m256 cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(db, _mm256_load_ps(ad_buf + 8 * sb)), a0);
            a0 = a1; a1 = a2; a2 = a3; a3 = cur;
        }
        out0[r] = butterfly_x4(a0, a1, a2, a3);
    }
}

template <bool Cached>
OWN_NOINLINE void iq2_xxs_rows_gen(const std::uint8_t* w, std::size_t rb, int nsb, const void* const* act, int t0,
                                   int nn, int r0, int r1, float* const* out, const ActPack& ap) {
    const std::uint64_t* const grid = tables::iq2xxs_grid();
    const std::uint8_t* const w_end = w + static_cast<std::size_t>(r1) * rb;
    const __m256 half = _mm256_set1_ps(0.5f), quarter = _mm256_set1_ps(0.25f);
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
#endif
    for (int r = r0; r < r1; ++r) {
        __m256 acc[kMaxTokens][4];
        for (int t = 0; t < nn; ++t)
            for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
        const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 66;
            pf_line(blk + 512, w_end);
            const float d = h2f(rd16(blk));
            const __m256 q0f = _mm256_castsi256_ps(load256(blk + 2));
            const __m256 q1f = _mm256_castsi256_ps(load256(blk + 34));
            const __m256i aux1_v = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(q0f, q1f, 0xDD)), 0xD8);
            const __m256 sc = _mm256_cvtepi32_ps(_mm256_srli_epi32(aux1_v, 28));
            const __m256 db = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(d), _mm256_add_ps(half, sc)), quarter);
            const std::uint8_t* qs = blk + 2;
            const int sbl = sb & 3;
#if OWN_VNNI
            __m512i gv[4];
            __mmask64 sm[4];
            for (int p = 0; p < 4; ++p) {
                const std::uint8_t* qp = qs + 16 * p;
                gv[p] = iq2xxs_load_gv512(grid, rd32(qp), rd32(qp + 8));
                sm[p] = _cvtu64_mask64(even_sign_mask64_swar(rd32(qp + 4), rd32(qp + 12)));
            }
            for (int t = 0; t < nn; ++t) {
                __m512i dp[4];
                for (int p = 0; p < 4; ++p) {
                    const __m512i xv = ap.load_q64<Cached>(act, t0, t, 8 * sb + 2 * p);
                    dp[p] = _mm512_dpbusd_epi32(zero512, gv[p], _mm512_mask_sub_epi8(xv, sm[p], zero512, xv));
                }
                const __m256i isum = sum4_512_merge8(dp[0], dp[1], dp[2], dp[3]);
                acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum),
                                              _mm256_mul_ps(db, ap.load_d8<Cached>(act, t0, t, 8 * sb)), acc[t][sbl]);
            }
#else
            __m256i gv[8], neg[8];
            for (int ib = 0; ib < 8; ++ib) {
                const std::uint32_t a0w = rd32(qs + 8 * ib), a1w = rd32(qs + 8 * ib + 4);
                gv[ib] = iq2xxs_load_gv256(grid, a0w);
                neg[ib] = _mm256_set_epi64x(
                    static_cast<long long>(kEvenSignsAvx2.neg64[(a1w >> 21) & 127u]),
                    static_cast<long long>(kEvenSignsAvx2.neg64[(a1w >> 14) & 127u]),
                    static_cast<long long>(kEvenSignsAvx2.neg64[(a1w >>  7) & 127u]),
                    static_cast<long long>(kEvenSignsAvx2.neg64[ a1w        & 127u]));
            }
            for (int t = 0; t < nn; ++t) {
                __m256i dp[8];
                for (int ib = 0; ib < 8; ++ib) {
                    const __m256i xv = ap.load_q32<Cached>(act, t0, t, 8 * sb + ib);
                    dp[ib] = dot_u8s8(gv[ib], _mm256_sub_epi8(_mm256_xor_si256(xv, neg[ib]), neg[ib]));
                }
                const __m256i isum = sum8_256_merge8(dp);
                acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum),
                                              _mm256_mul_ps(db, ap.load_d8<Cached>(act, t0, t, 8 * sb)), acc[t][sbl]);
            }
#endif
        }
        for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
    }
}

void iq2_xxs_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
                  float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    ActPack ap;
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, nsb * 8);
        if (nn == 1 && ap.cached) iq2_xxs_rows_1tok(w, rb, nsb, r0, r1, ap.q[0], ap.d[0], out[t0]);
        else if (ap.cached) iq2_xxs_rows_gen<true>(w, rb, nsb, act, t0, nn, r0, r1, out, ap);
        else iq2_xxs_rows_gen<false>(w, rb, nsb, act, t0, nn, r0, r1, out, ap);
    }
}

// ---- IQ2_XS (type 17): 256 vals, 74 B; lane = 8*(sb&3) + ib ----------------------------------------------------------
OWN_NOINLINE void iq2_xs_rows_1tok(const std::uint8_t* w, std::size_t rb, int nsb, int r0, int r1,
                                   const std::int8_t* aq, const float* ad_buf, float* out0) {
    const std::uint64_t* const grid = tables::iq2xs_grid();
    const std::uint8_t* const w_end = w + static_cast<std::size_t>(r1) * rb;
    const __m128i m4_128 = _mm_set1_epi8(0x0F);
    const __m256 half = _mm256_set1_ps(0.5f), quarter = _mm256_set1_ps(0.25f);
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
#endif
    int r = r0;
#if OWN_VNNI
    for (; r + 1 < r1; r += 2) {
        const std::uint8_t* row0 = w + static_cast<std::size_t>(r) * rb;
        const std::uint8_t* row1 = row0 + rb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk0 = row0 + static_cast<std::size_t>(sb) * 74;
            const std::uint8_t* blk1 = row1 + static_cast<std::size_t>(sb) * 74;
            pf_line(blk0 + 512, w_end);
            pf_line(blk1 + 512, w_end);
            const std::int8_t* qsb = aq + 256 * sb;
            const __m512i x0 = _mm512_load_si512(qsb +   0);
            const __m512i x1 = _mm512_load_si512(qsb +  64);
            const __m512i x2 = _mm512_load_si512(qsb + 128);
            const __m512i x3 = _mm512_load_si512(qsb + 192);
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * sb);

            const __m128i sb8_0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk0 + 66));
            const __m256 dv_0 = _mm256_set1_ps(h2f(rd16(blk0)));
            const __m256 db0_0 = _mm256_mul_ps(_mm256_mul_ps(dv_0, _mm256_add_ps(half, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(sb8_0, m4_128))))), quarter);
            const __m256 db1_0 = _mm256_mul_ps(_mm256_mul_ps(dv_0, _mm256_add_ps(half, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb8_0, 4), m4_128))))), quarter);
            __m256i is0_0, is1_0;
            sum4_512_split2(
                iq2xs_step64_vnni(grid, blk0 + 2, 0, x0, zero512),
                iq2xs_step64_vnni(grid, blk0 + 2, 1, x1, zero512),
                iq2xs_step64_vnni(grid, blk0 + 2, 2, x2, zero512),
                iq2xs_step64_vnni(grid, blk0 + 2, 3, x3, zero512), is0_0, is1_0);
            __m256 cur0 = a0;
            cur0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is0_0), _mm256_mul_ps(db0_0, ad), cur0);
            cur0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is1_0), _mm256_mul_ps(db1_0, ad), cur0);
            a0 = a1; a1 = a2; a2 = a3; a3 = cur0;

            const __m128i sb8_1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk1 + 66));
            const __m256 dv_1 = _mm256_set1_ps(h2f(rd16(blk1)));
            const __m256 db0_1 = _mm256_mul_ps(_mm256_mul_ps(dv_1, _mm256_add_ps(half, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(sb8_1, m4_128))))), quarter);
            const __m256 db1_1 = _mm256_mul_ps(_mm256_mul_ps(dv_1, _mm256_add_ps(half, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb8_1, 4), m4_128))))), quarter);
            __m256i is0_1, is1_1;
            sum4_512_split2(
                iq2xs_step64_vnni(grid, blk1 + 2, 0, x0, zero512),
                iq2xs_step64_vnni(grid, blk1 + 2, 1, x1, zero512),
                iq2xs_step64_vnni(grid, blk1 + 2, 2, x2, zero512),
                iq2xs_step64_vnni(grid, blk1 + 2, 3, x3, zero512), is0_1, is1_1);
            __m256 cur1 = b0;
            cur1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is0_1), _mm256_mul_ps(db0_1, ad), cur1);
            cur1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is1_1), _mm256_mul_ps(db1_1, ad), cur1);
            b0 = b1; b1 = b2; b2 = b3; b3 = cur1;
        }
        out0[r] = butterfly_x4(a0, a1, a2, a3);
        out0[r + 1] = butterfly_x4(b0, b1, b2, b3);
    }
#endif
    for (; r < r1; ++r) {
        const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 74;
            pf_line(blk + 512, w_end);
            const float d = h2f(rd16(blk));
            const __m128i sb8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk + 66));
            const __m256 dv = _mm256_set1_ps(d);
            const __m256 sc0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(sb8, m4_128)));
            const __m256 sc1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb8, 4), m4_128)));
            const __m256 db0 = _mm256_mul_ps(_mm256_mul_ps(dv, _mm256_add_ps(half, sc0)), quarter);
            const __m256 db1 = _mm256_mul_ps(_mm256_mul_ps(dv, _mm256_add_ps(half, sc1)), quarter);
            const std::uint8_t* qs = blk + 2;
            const std::int8_t* qsb = aq + 256 * sb;
            __m256i isum0, isum1;
#if OWN_VNNI
            sum4_512_split2(
                iq2xs_step64_vnni(grid, qs, 0, _mm512_load_si512(qsb +   0), zero512),
                iq2xs_step64_vnni(grid, qs, 1, _mm512_load_si512(qsb +  64), zero512),
                iq2xs_step64_vnni(grid, qs, 2, _mm512_load_si512(qsb + 128), zero512),
                iq2xs_step64_vnni(grid, qs, 3, _mm512_load_si512(qsb + 192), zero512),
                isum0, isum1);
#else
            __m256i dp[8];
            for (int ib = 0; ib < 8; ++ib) {
                const std::uint64_t w64 = rd64(qs + 8 * ib);
                const __m256i gv = iq2xs_load_gv256(grid, w64);
                const __m256i neg = _mm256_set_epi64x(
                    static_cast<long long>(kEvenSignsAvx2.neg64[(w64 >> 57) & 127u]),
                    static_cast<long long>(kEvenSignsAvx2.neg64[(w64 >> 41) & 127u]),
                    static_cast<long long>(kEvenSignsAvx2.neg64[(w64 >> 25) & 127u]),
                    static_cast<long long>(kEvenSignsAvx2.neg64[(w64 >>  9) & 127u]));
                const __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 32 * ib));
                dp[ib] = dot_u8s8(gv, _mm256_sub_epi8(_mm256_xor_si256(xv, neg), neg));
            }
            sum8_256_split2(dp, isum0, isum1);
#endif
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * sb);
            __m256 cur = a0;
            cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum0), _mm256_mul_ps(db0, ad), cur);
            cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum1), _mm256_mul_ps(db1, ad), cur);
            a0 = a1; a1 = a2; a2 = a3; a3 = cur;
        }
        out0[r] = butterfly_x4(a0, a1, a2, a3);
    }
}

template <bool Cached>
OWN_NOINLINE void iq2_xs_rows_gen(const std::uint8_t* w, std::size_t rb, int nsb, const void* const* act, int t0,
                                  int nn, int r0, int r1, float* const* out, const ActPack& ap) {
    const std::uint64_t* const grid = tables::iq2xs_grid();
    const std::uint8_t* const w_end = w + static_cast<std::size_t>(r1) * rb;
    const __m128i m4_128 = _mm_set1_epi8(0x0F);
    const __m256 half = _mm256_set1_ps(0.5f), quarter = _mm256_set1_ps(0.25f);
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
#endif
    for (int r = r0; r < r1; ++r) {
        __m256 acc[kMaxTokens][4];
        for (int t = 0; t < nn; ++t)
            for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
        const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 74;
            pf_line(blk + 512, w_end);
            const float d = h2f(rd16(blk));
            const __m128i sb8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk + 66));
            const __m256 dv = _mm256_set1_ps(d);
            const __m256 sc0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(sb8, m4_128)));
            const __m256 sc1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(sb8, 4), m4_128)));
            const __m256 db0 = _mm256_mul_ps(_mm256_mul_ps(dv, _mm256_add_ps(half, sc0)), quarter);
            const __m256 db1 = _mm256_mul_ps(_mm256_mul_ps(dv, _mm256_add_ps(half, sc1)), quarter);
            const std::uint8_t* qs = blk + 2;
            const int sbl = sb & 3;
#if OWN_VNNI
            __m512i gv[4];
            __mmask64 sm[4];
            for (int p = 0; p < 4; ++p) {
                const std::uint8_t* qp = qs + 16 * p;
                gv[p] = iq2xs_load_gv512(grid, rd64(qp), rd64(qp + 8));
                const __m128i v16 = _mm_srli_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qp)), 9);
                const std::uint64_t x = static_cast<std::uint64_t>(_mm_cvtsi128_si64(_mm_packus_epi16(v16, v16)));
                sm[p] = _cvtu64_mask64(even_parity8_swar(x));
            }
            for (int t = 0; t < nn; ++t) {
                __m512i dp[4];
                for (int p = 0; p < 4; ++p) {
                    const __m512i xv = ap.load_q64<Cached>(act, t0, t, 8 * sb + 2 * p);
                    dp[p] = _mm512_dpbusd_epi32(zero512, gv[p], _mm512_mask_sub_epi8(xv, sm[p], zero512, xv));
                }
                __m256i isum0, isum1;
                sum4_512_split2(dp[0], dp[1], dp[2], dp[3], isum0, isum1);
                const __m256 ad = ap.load_d8<Cached>(act, t0, t, 8 * sb);
                __m256 vv = acc[t][sbl];
                vv = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum0), _mm256_mul_ps(db0, ad), vv);
                vv = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum1), _mm256_mul_ps(db1, ad), vv);
                acc[t][sbl] = vv;
            }
#else
            __m256i gv[8], neg[8];
            for (int ib = 0; ib < 8; ++ib) {
                const std::uint64_t w64 = rd64(qs + 8 * ib);
                gv[ib] = iq2xs_load_gv256(grid, w64);
                neg[ib] = _mm256_set_epi64x(
                    static_cast<long long>(kEvenSignsAvx2.neg64[(w64 >> 57) & 127u]),
                    static_cast<long long>(kEvenSignsAvx2.neg64[(w64 >> 41) & 127u]),
                    static_cast<long long>(kEvenSignsAvx2.neg64[(w64 >> 25) & 127u]),
                    static_cast<long long>(kEvenSignsAvx2.neg64[(w64 >>  9) & 127u]));
            }
            for (int t = 0; t < nn; ++t) {
                __m256i dp[8];
                for (int ib = 0; ib < 8; ++ib) {
                    const __m256i xv = ap.load_q32<Cached>(act, t0, t, 8 * sb + ib);
                    dp[ib] = dot_u8s8(gv[ib], _mm256_sub_epi8(_mm256_xor_si256(xv, neg[ib]), neg[ib]));
                }
                __m256i isum0, isum1;
                sum8_256_split2(dp, isum0, isum1);
                const __m256 ad = ap.load_d8<Cached>(act, t0, t, 8 * sb);
                __m256 vv = acc[t][sbl];
                vv = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum0), _mm256_mul_ps(db0, ad), vv);
                vv = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum1), _mm256_mul_ps(db1, ad), vv);
                acc[t][sbl] = vv;
            }
#endif
        }
        for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
    }
}

void iq2_xs_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
                 float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    ActPack ap;
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, nsb * 8);
        if (nn == 1 && ap.cached) iq2_xs_rows_1tok(w, rb, nsb, r0, r1, ap.q[0], ap.d[0], out[t0]);
        else if (ap.cached) iq2_xs_rows_gen<true>(w, rb, nsb, act, t0, nn, r0, r1, out, ap);
        else iq2_xs_rows_gen<false>(w, rb, nsb, act, t0, nn, r0, r1, out, ap);
    }
}

// Precompute half-block sums qsum0[b] = sum(q[0..15]), qsum1[b] = sum(q[16..31]) for Q2_K / Q3_K / MXFP4 / NVFP4.
inline void fill_qsums(int nn, int n32, const ActPack& ap,
                       std::int32_t qsum0[kMaxTokens][kActCacheBlocks], std::int32_t qsum1[kMaxTokens][kActCacheBlocks]) {
    if (!ap.cached) return;
    const __m256i ones8 = _mm256_set1_epi8(1);
    for (int t = 0; t < nn; ++t) {
        for (int b = 0; b < n32; ++b) {
            const __m256i dv = dot_u8s8(ones8, _mm256_load_si256(reinterpret_cast<const __m256i*>(ap.q[t] + 32 * b)));
            qsum0[t][b] = hsum4_128(_mm256_castsi256_si128(dv));
            qsum1[t][b] = hsum4_128(_mm256_extracti128_si256(dv, 1));
        }
    }
}

template <bool Cached>
OWN_INLINE void load_qsums8(const void* const* act, int t0, int t, int b0,
                            const std::int32_t qsum0[kMaxTokens][kActCacheBlocks],
                            const std::int32_t qsum1[kMaxTokens][kActCacheBlocks], __m256i& qs0, __m256i& qs1) {
    if constexpr (Cached) {
        qs0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&qsum0[t][b0]));
        qs1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&qsum1[t][b0]));
    } else {
        const __m256i ones8 = _mm256_set1_epi8(1);
        const ActBlock* a = ab(act[t0 + t]) + b0;
        __m256i dv[8];
        for (int i = 0; i < 8; ++i) dv[i] = dot_u8s8(ones8, load256(a[i].q));
        sum8_256_split2(dv, qs0, qs1);
    }
}

// ---- Q2_K (type 10): 256 vals, 84 B; lane = 8*(sb&3) + ib ------------------------------------------------------------
OWN_NOINLINE void q2k_rows_1tok(const std::uint8_t* w, std::size_t rb, int nsb, int r0, int r1,
                                const std::int8_t* aq, const float* ad_buf, const std::int32_t* qsum0,
                                const std::int32_t* qsum1, float* out0) {
    const std::uint8_t* const w_end = w + static_cast<std::size_t>(r1) * rb;
    const __m128i m4_128 = _mm_set1_epi8(0x0F);
    const __m128i ev_idx = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i od_idx = _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i m3_256 = _mm256_set1_epi8(3);
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
#endif
    for (int r = r0; r < r1; ++r) {
        const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 84;
            pf_line(blk + 512, w_end);
            const __m128i sc16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk));
            const __m128i sc_n = _mm_and_si128(sc16, m4_128);
            const __m128i mn_n = _mm_and_si128(_mm_srli_epi16(sc16, 4), m4_128);
            const __m256i sc0_v = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(sc_n, ev_idx));
            const __m256i sc1_v = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(sc_n, od_idx));
            const __m256i m0_v = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(mn_n, ev_idx));
            const __m256i m1_v = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(mn_n, od_idx));
            const __m256 dv = _mm256_set1_ps(h2f(rd16(blk + 80)));
            const __m256 dminv = _mm256_set1_ps(h2f(rd16(blk + 82)));
            const __m256i ql0 = load256(blk + 16), ql1 = load256(blk + 48);
            const __m256i wv[8] = {
                _mm256_and_si256(ql0, m3_256),
                _mm256_and_si256(_mm256_srli_epi16(ql0, 2), m3_256),
                _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m3_256),
                _mm256_and_si256(_mm256_srli_epi16(ql0, 6), m3_256),
                _mm256_and_si256(ql1, m3_256),
                _mm256_and_si256(_mm256_srli_epi16(ql1, 2), m3_256),
                _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m3_256),
                _mm256_and_si256(_mm256_srli_epi16(ql1, 6), m3_256),
            };
            const std::int8_t* qsb = aq + 256 * sb;
            __m256i s0, s1;
#if OWN_VNNI
            __m512i dp[4];
            for (int p = 0; p < 4; ++p) {
                const __m512i wp = _mm512_inserti64x4(_mm512_castsi256_si512(wv[2 * p]), wv[2 * p + 1], 1);
                dp[p] = _mm512_dpbusd_epi32(zero512, wp, _mm512_load_si512(qsb + 64 * p));
            }
            sum4_512_split2(dp[0], dp[1], dp[2], dp[3], s0, s1);
#else
            __m256i dp[8];
            for (int ib = 0; ib < 8; ++ib)
                dp[ib] = dot_u8s8(wv[ib], _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 32 * ib)));
            sum8_256_split2(dp, s0, s1);
#endif
            const __m256i qs0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsum0 + 8 * sb));
            const __m256i qs1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsum1 + 8 * sb));
            const __m256i pos = _mm256_add_epi32(_mm256_mullo_epi32(s0, sc0_v), _mm256_mullo_epi32(s1, sc1_v));
            const __m256i neg = _mm256_add_epi32(_mm256_mullo_epi32(qs0, m0_v), _mm256_mullo_epi32(qs1, m1_v));
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * sb);
            __m256 cur = a0;
            cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pos), _mm256_mul_ps(dv, ad), cur);
            cur = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(neg), _mm256_mul_ps(dminv, ad), cur);
            a0 = a1; a1 = a2; a2 = a3; a3 = cur;
        }
        out0[r] = butterfly_x4(a0, a1, a2, a3);
    }
}

template <bool Cached>
OWN_NOINLINE void q2k_rows_gen(const std::uint8_t* w, std::size_t rb, int nsb, const void* const* act, int t0, int nn,
                               int r0, int r1, float* const* out, const ActPack& ap,
                               const std::int32_t qsum0[kMaxTokens][kActCacheBlocks],
                               const std::int32_t qsum1[kMaxTokens][kActCacheBlocks]) {
    const std::uint8_t* const w_end = w + static_cast<std::size_t>(r1) * rb;
    const __m128i m4_128 = _mm_set1_epi8(0x0F);
    const __m128i ev_idx = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i od_idx = _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i m3_256 = _mm256_set1_epi8(3);
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
#endif
    for (int r = r0; r < r1; ++r) {
        __m256 acc[kMaxTokens][4];
        for (int t = 0; t < nn; ++t)
            for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
        const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 84;
            pf_line(blk + 512, w_end);
            const __m128i sc16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk));
            const __m128i sc_n = _mm_and_si128(sc16, m4_128);
            const __m128i mn_n = _mm_and_si128(_mm_srli_epi16(sc16, 4), m4_128);
            const __m256i sc0_v = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(sc_n, ev_idx));
            const __m256i sc1_v = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(sc_n, od_idx));
            const __m256i m0_v = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(mn_n, ev_idx));
            const __m256i m1_v = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(mn_n, od_idx));
            const __m256 dv = _mm256_set1_ps(h2f(rd16(blk + 80)));
            const __m256 dminv = _mm256_set1_ps(h2f(rd16(blk + 82)));
            const __m256i ql0 = load256(blk + 16), ql1 = load256(blk + 48);
            const __m256i wv[8] = {
                _mm256_and_si256(ql0, m3_256),
                _mm256_and_si256(_mm256_srli_epi16(ql0, 2), m3_256),
                _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m3_256),
                _mm256_and_si256(_mm256_srli_epi16(ql0, 6), m3_256),
                _mm256_and_si256(ql1, m3_256),
                _mm256_and_si256(_mm256_srli_epi16(ql1, 2), m3_256),
                _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m3_256),
                _mm256_and_si256(_mm256_srli_epi16(ql1, 6), m3_256),
            };
            const int sbl = sb & 3;
            for (int t = 0; t < nn; ++t) {
                __m256i s0, s1;
#if OWN_VNNI
                __m512i dp[4];
                for (int p = 0; p < 4; ++p) {
                    const __m512i wp = _mm512_inserti64x4(_mm512_castsi256_si512(wv[2 * p]), wv[2 * p + 1], 1);
                    dp[p] = _mm512_dpbusd_epi32(zero512, wp, ap.load_q64<Cached>(act, t0, t, 8 * sb + 2 * p));
                }
                sum4_512_split2(dp[0], dp[1], dp[2], dp[3], s0, s1);
#else
                __m256i dp[8];
                for (int ib = 0; ib < 8; ++ib) dp[ib] = dot_u8s8(wv[ib], ap.load_q32<Cached>(act, t0, t, 8 * sb + ib));
                sum8_256_split2(dp, s0, s1);
#endif
                __m256i qs0, qs1;
                load_qsums8<Cached>(act, t0, t, 8 * sb, qsum0, qsum1, qs0, qs1);
                const __m256i pos = _mm256_add_epi32(_mm256_mullo_epi32(s0, sc0_v), _mm256_mullo_epi32(s1, sc1_v));
                const __m256i neg = _mm256_add_epi32(_mm256_mullo_epi32(qs0, m0_v), _mm256_mullo_epi32(qs1, m1_v));
                const __m256 ad = ap.load_d8<Cached>(act, t0, t, 8 * sb);
                __m256 v = acc[t][sbl];
                v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pos), _mm256_mul_ps(dv, ad), v);
                v = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(neg), _mm256_mul_ps(dminv, ad), v);
                acc[t][sbl] = v;
            }
        }
        for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
    }
}

void q2k_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
              float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    ActPack ap;
    alignas(32) std::int32_t qsum0[kMaxTokens][kActCacheBlocks], qsum1[kMaxTokens][kActCacheBlocks];
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, nsb * 8);
        fill_qsums(nn, nsb * 8, ap, qsum0, qsum1);
        if (nn == 1 && ap.cached) q2k_rows_1tok(w, rb, nsb, r0, r1, ap.q[0], ap.d[0], qsum0[0], qsum1[0], out[t0]);
        else if (ap.cached) q2k_rows_gen<true>(w, rb, nsb, act, t0, nn, r0, r1, out, ap, qsum0, qsum1);
        else q2k_rows_gen<false>(w, rb, nsb, act, t0, nn, r0, r1, out, ap, qsum0, qsum1);
    }
}

// ---- Q3_K (type 11): 256 vals, 110 B; lane = 8*(sb&3) + ib -----------------------------------------------------------
OWN_NOINLINE void q3k_rows_1tok(const std::uint8_t* w, std::size_t rb, int nsb, int r0, int r1,
                                const std::int8_t* aq, const float* ad_buf, const std::int32_t* qsum0,
                                const std::int32_t* qsum1, float* out0) {
    const std::uint8_t* const w_end = w + static_cast<std::size_t>(r1) * rb;
    const __m128i ev_idx = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i od_idx = _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i m3_256 = _mm256_set1_epi8(3), c32_32 = _mm256_set1_epi32(32);
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512(), m4_512 = _mm512_set1_epi8(4);
    const __m512i hm512[4] = {
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x01)), _mm256_set1_epi8(0x02), 1),
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x04)), _mm256_set1_epi8(0x08), 1),
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x10)), _mm256_set1_epi8(0x20), 1),
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x40)), _mm256_set1_epi8(static_cast<char>(0x80)), 1),
    };
#else
    const __m256i m4_256 = _mm256_set1_epi8(4);
#endif
    for (int r = r0; r < r1; ++r) {
        const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 110;
            pf_line(blk + 512, w_end);
            pf_line(blk + 576, w_end);
            std::uint32_t aux[4];
            aux[0] = rd32(blk + 96);
            aux[1] = rd32(blk + 100);
            aux[2] = rd32(blk + 104);
            const std::uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
            aux[3] = ((aux[1] >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
            aux[0] = (aux[0] & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
            aux[1] = (aux[1] & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
            const __m128i sc16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(aux));
            const __m256i sc0_v = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_shuffle_epi8(sc16, ev_idx)), c32_32);
            const __m256i sc1_v = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_shuffle_epi8(sc16, od_idx)), c32_32);
            const __m256 dv = _mm256_set1_ps(h2f(rd16(blk + 108)));
            const __m256i ql0 = load256(blk + 32), ql1 = load256(blk + 64);
            const __m256i lo2[8] = {
                _mm256_and_si256(ql0, m3_256),
                _mm256_and_si256(_mm256_srli_epi16(ql0, 2), m3_256),
                _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m3_256),
                _mm256_and_si256(_mm256_srli_epi16(ql0, 6), m3_256),
                _mm256_and_si256(ql1, m3_256),
                _mm256_and_si256(_mm256_srli_epi16(ql1, 2), m3_256),
                _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m3_256),
                _mm256_and_si256(_mm256_srli_epi16(ql1, 6), m3_256),
            };
            const std::int8_t* qsb = aq + 256 * sb;
            __m256i d0, d1;
#if OWN_VNNI
            const __m512i hm = _mm512_broadcast_i64x4(load256(blk));
            __m512i dp[4];
            for (int p = 0; p < 4; ++p) {
                const __m512i l2 = _mm512_inserti64x4(_mm512_castsi256_si512(lo2[2 * p]), lo2[2 * p + 1], 1);
                const __mmask64 hb = _mm512_test_epi8_mask(hm, hm512[p]);
                const __m512i uv = _mm512_mask_add_epi8(l2, hb, l2, m4_512);
                dp[p] = _mm512_dpbusd_epi32(zero512, uv, _mm512_load_si512(qsb + 64 * p));
            }
            sum4_512_split2(dp[0], dp[1], dp[2], dp[3], d0, d1);
#else
            const __m256i hm = load256(blk);
            __m256i dp[8];
            for (int ib = 0; ib < 8; ++ib) {
                const __m256i mv = _mm256_set1_epi8(static_cast<char>(1u << ib));
                const __m256i hb = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, mv), mv), m4_256);
                dp[ib] = dot_u8s8(_mm256_or_si256(lo2[ib], hb), _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 32 * ib)));
            }
            sum8_256_split2(dp, d0, d1);
#endif
            const __m256i qs0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsum0 + 8 * sb));
            const __m256i qs1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsum1 + 8 * sb));
            const __m256i s0 = _mm256_sub_epi32(d0, _mm256_slli_epi32(qs0, 2));
            const __m256i s1 = _mm256_sub_epi32(d1, _mm256_slli_epi32(qs1, 2));
            const __m256i pos = _mm256_add_epi32(_mm256_mullo_epi32(s0, sc0_v), _mm256_mullo_epi32(s1, sc1_v));
            const __m256 cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pos), _mm256_mul_ps(dv, _mm256_load_ps(ad_buf + 8 * sb)), a0);
            a0 = a1; a1 = a2; a2 = a3; a3 = cur;
        }
        out0[r] = butterfly_x4(a0, a1, a2, a3);
    }
}

template <bool Cached>
OWN_NOINLINE void q3k_rows_gen(const std::uint8_t* w, std::size_t rb, int nsb, const void* const* act, int t0, int nn,
                               int r0, int r1, float* const* out, const ActPack& ap,
                               const std::int32_t qsum0[kMaxTokens][kActCacheBlocks],
                               const std::int32_t qsum1[kMaxTokens][kActCacheBlocks]) {
    const std::uint8_t* const w_end = w + static_cast<std::size_t>(r1) * rb;
    const __m128i ev_idx = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i od_idx = _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i m3_256 = _mm256_set1_epi8(3), c32_32 = _mm256_set1_epi32(32);
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512(), m4_512 = _mm512_set1_epi8(4);
    const __m512i hm512[4] = {
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x01)), _mm256_set1_epi8(0x02), 1),
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x04)), _mm256_set1_epi8(0x08), 1),
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x10)), _mm256_set1_epi8(0x20), 1),
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi8(0x40)), _mm256_set1_epi8(static_cast<char>(0x80)), 1),
    };
#else
    const __m256i m4_256 = _mm256_set1_epi8(4);
#endif
    for (int r = r0; r < r1; ++r) {
        __m256 acc[kMaxTokens][4];
        for (int t = 0; t < nn; ++t)
            for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
        const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
        for (int sb = 0; sb < nsb; ++sb) {
            const std::uint8_t* blk = row + static_cast<std::size_t>(sb) * 110;
            pf_line(blk + 512, w_end);
            pf_line(blk + 576, w_end);
            std::uint32_t aux[4];
            aux[0] = rd32(blk + 96);
            aux[1] = rd32(blk + 100);
            aux[2] = rd32(blk + 104);
            const std::uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
            aux[3] = ((aux[1] >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
            aux[0] = (aux[0] & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
            aux[1] = (aux[1] & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
            const __m128i sc16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(aux));
            const __m256i sc0_v = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_shuffle_epi8(sc16, ev_idx)), c32_32);
            const __m256i sc1_v = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_shuffle_epi8(sc16, od_idx)), c32_32);
            const __m256 dv = _mm256_set1_ps(h2f(rd16(blk + 108)));
            const __m256i ql0 = load256(blk + 32), ql1 = load256(blk + 64);
            const __m256i lo2[8] = {
                _mm256_and_si256(ql0, m3_256),
                _mm256_and_si256(_mm256_srli_epi16(ql0, 2), m3_256),
                _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m3_256),
                _mm256_and_si256(_mm256_srli_epi16(ql0, 6), m3_256),
                _mm256_and_si256(ql1, m3_256),
                _mm256_and_si256(_mm256_srli_epi16(ql1, 2), m3_256),
                _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m3_256),
                _mm256_and_si256(_mm256_srli_epi16(ql1, 6), m3_256),
            };
            const int sbl = sb & 3;
#if OWN_VNNI
            const __m512i hm = _mm512_broadcast_i64x4(load256(blk));
            __m512i uv[4];
            for (int p = 0; p < 4; ++p) {
                const __m512i l2 = _mm512_inserti64x4(_mm512_castsi256_si512(lo2[2 * p]), lo2[2 * p + 1], 1);
                const __mmask64 hb = _mm512_test_epi8_mask(hm, hm512[p]);
                uv[p] = _mm512_mask_add_epi8(l2, hb, l2, m4_512);
            }
            for (int t = 0; t < nn; ++t) {
                __m512i dp[4];
                for (int p = 0; p < 4; ++p)
                    dp[p] = _mm512_dpbusd_epi32(zero512, uv[p], ap.load_q64<Cached>(act, t0, t, 8 * sb + 2 * p));
                __m256i d0, d1, qs0, qs1;
                sum4_512_split2(dp[0], dp[1], dp[2], dp[3], d0, d1);
                load_qsums8<Cached>(act, t0, t, 8 * sb, qsum0, qsum1, qs0, qs1);
                const __m256i s0 = _mm256_sub_epi32(d0, _mm256_slli_epi32(qs0, 2));
                const __m256i s1 = _mm256_sub_epi32(d1, _mm256_slli_epi32(qs1, 2));
                const __m256i pos = _mm256_add_epi32(_mm256_mullo_epi32(s0, sc0_v), _mm256_mullo_epi32(s1, sc1_v));
                acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pos),
                                              _mm256_mul_ps(dv, ap.load_d8<Cached>(act, t0, t, 8 * sb)), acc[t][sbl]);
            }
#else
            const __m256i hm = load256(blk);
            __m256i uv[8];
            for (int ib = 0; ib < 8; ++ib) {
                const __m256i mv = _mm256_set1_epi8(static_cast<char>(1u << ib));
                const __m256i hb = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, mv), mv), m4_256);
                uv[ib] = _mm256_or_si256(lo2[ib], hb);
            }
            for (int t = 0; t < nn; ++t) {
                __m256i dp[8];
                for (int ib = 0; ib < 8; ++ib) dp[ib] = dot_u8s8(uv[ib], ap.load_q32<Cached>(act, t0, t, 8 * sb + ib));
                __m256i d0, d1, qs0, qs1;
                sum8_256_split2(dp, d0, d1);
                load_qsums8<Cached>(act, t0, t, 8 * sb, qsum0, qsum1, qs0, qs1);
                const __m256i s0 = _mm256_sub_epi32(d0, _mm256_slli_epi32(qs0, 2));
                const __m256i s1 = _mm256_sub_epi32(d1, _mm256_slli_epi32(qs1, 2));
                const __m256i pos = _mm256_add_epi32(_mm256_mullo_epi32(s0, sc0_v), _mm256_mullo_epi32(s1, sc1_v));
                acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pos),
                                              _mm256_mul_ps(dv, ap.load_d8<Cached>(act, t0, t, 8 * sb)), acc[t][sbl]);
            }
#endif
        }
        for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
    }
}

void q3k_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
              float* const* out) {
    const int nsb = static_cast<int>(k / 256);
    ActPack ap;
    alignas(32) std::int32_t qsum0[kMaxTokens][kActCacheBlocks], qsum1[kMaxTokens][kActCacheBlocks];
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, nsb * 8);
        fill_qsums(nn, nsb * 8, ap, qsum0, qsum1);
        if (nn == 1 && ap.cached) q3k_rows_1tok(w, rb, nsb, r0, r1, ap.q[0], ap.d[0], qsum0[0], qsum1[0], out[t0]);
        else if (ap.cached) q3k_rows_gen<true>(w, rb, nsb, act, t0, nn, r0, r1, out, ap, qsum0, qsum1);
        else q3k_rows_gen<false>(w, rb, nsb, act, t0, nn, r0, r1, out, ap, qsum0, qsum1);
    }
}

// ---- MXFP4 (type 39): 32 vals, 17 B; lane = b & 31 -------------------------------------------------------------------
OWN_NOINLINE void mxfp4_rows_1tok(const std::uint8_t* w, std::size_t rb, int ngrp, int r0, int r1,
                                  const std::int8_t* aq, const float* ad_buf, const std::int32_t* qsum0,
                                  const std::int32_t* qsum1, float* out0) {
    const std::uint8_t* const w_end = w + static_cast<std::size_t>(r1) * rb;
    const __m256i c12_32 = _mm256_set1_epi32(12);
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i m4_512 = _mm512_set1_epi8(0x0F);
    const __m512i lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kFp4Plus12_16)));
#else
    const __m256i m4_256 = _mm256_set1_epi8(0x0F);
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kFp4Plus12_16)));
#endif
    for (int r = r0; r < r1; ++r) {
        const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int g = 0; g < ngrp; ++g) {
            const std::uint8_t* blk0 = row + static_cast<std::size_t>(g) * 136;
            pf_line(blk0 + 512, w_end);
            pf_line(blk0 + 576, w_end);
            const __m256 dv = e8m0_half8(blk0);
            const std::int8_t* qsb = aq + 256 * g;
            __m256i raw_sum;
#if OWN_VNNI
            __m512i dp[4];
            for (int p = 0; p < 4; ++p) {
                const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + (2 * p) * 17 + 1));
                const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + (2 * p + 1) * 17 + 1));
                const __m256i n0 = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), _mm_srli_epi16(b0, 4), 1);
                const __m256i n1 = _mm256_inserti128_si256(_mm256_castsi128_si256(b1), _mm_srli_epi16(b1, 4), 1);
                const __m512i nib = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1), m4_512);
                const __m512i uv = _mm512_shuffle_epi8(lut512, nib);
                dp[p] = _mm512_dpbusd_epi32(zero512, uv, _mm512_load_si512(qsb + 64 * p));
            }
            raw_sum = sum4_512_merge8(dp[0], dp[1], dp[2], dp[3]);
#else
            __m256i dp[8];
            for (int j = 0; j < 8; ++j) {
                const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + j * 17 + 1));
                const __m256i nib = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(b), _mm_srli_epi16(b, 4), 1), m4_256);
                dp[j] = dot_u8s8(_mm256_shuffle_epi8(lut256, nib), _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 32 * j)));
            }
            raw_sum = sum8_256_merge8(dp);
#endif
            const __m256i qs0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsum0 + 8 * g));
            const __m256i qs1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsum1 + 8 * g));
            const __m256i bias = _mm256_mullo_epi32(_mm256_add_epi32(qs0, qs1), c12_32);
            const __m256i isum = _mm256_sub_epi32(raw_sum, bias);
            const __m256 cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(dv, _mm256_load_ps(ad_buf + 8 * g)), a0);
            a0 = a1; a1 = a2; a2 = a3; a3 = cur;
        }
        out0[r] = butterfly_x4(a0, a1, a2, a3);
    }
}

template <bool Cached>
OWN_NOINLINE void mxfp4_rows_gen(const std::uint8_t* w, std::size_t rb, int nb, int ngrp, const void* const* act,
                                 int t0, int nn, int r0, int r1, float* const* out, const ActPack& ap,
                                 const std::int32_t qsum0[kMaxTokens][kActCacheBlocks],
                                 const std::int32_t qsum1[kMaxTokens][kActCacheBlocks]) {
    const std::uint8_t* const w_end = w + static_cast<std::size_t>(r1) * rb;
    const __m256i c12_32 = _mm256_set1_epi32(12);
    const std::int8_t* const kfp4 = tables::kvalues_fp4();
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i m4_512 = _mm512_set1_epi8(0x0F);
    const __m512i lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kFp4Plus12_16)));
#else
    const __m256i m4_256 = _mm256_set1_epi8(0x0F);
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kFp4Plus12_16)));
#endif
    for (int r = r0; r < r1; ++r) {
        __m256 acc[kMaxTokens][4];
        for (int t = 0; t < nn; ++t)
            for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
        const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
        for (int g = 0; g < ngrp; ++g) {
            const std::uint8_t* blk0 = row + static_cast<std::size_t>(g) * 8 * 17;
            pf_line(blk0 + 512, w_end);
            pf_line(blk0 + 576, w_end);
            const __m256 dv = e8m0_half8(blk0);
            const int sbl = g & 3;
#if OWN_VNNI
            __m512i uv[4];
            for (int p = 0; p < 4; ++p) {
                const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + (2 * p) * 17 + 1));
                const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + (2 * p + 1) * 17 + 1));
                const __m256i n0 = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), _mm_srli_epi16(b0, 4), 1);
                const __m256i n1 = _mm256_inserti128_si256(_mm256_castsi128_si256(b1), _mm_srli_epi16(b1, 4), 1);
                const __m512i nib = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1), m4_512);
                uv[p] = _mm512_shuffle_epi8(lut512, nib);
            }
            for (int t = 0; t < nn; ++t) {
                __m512i dp[4];
                for (int p = 0; p < 4; ++p)
                    dp[p] = _mm512_dpbusd_epi32(zero512, uv[p], ap.load_q64<Cached>(act, t0, t, 8 * g + 2 * p));
                __m256i qs0, qs1;
                load_qsums8<Cached>(act, t0, t, 8 * g, qsum0, qsum1, qs0, qs1);
                const __m256i bias = _mm256_mullo_epi32(_mm256_add_epi32(qs0, qs1), c12_32);
                const __m256i isum = _mm256_sub_epi32(sum4_512_merge8(dp[0], dp[1], dp[2], dp[3]), bias);
                acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum),
                                              _mm256_mul_ps(dv, ap.load_d8<Cached>(act, t0, t, 8 * g)), acc[t][sbl]);
            }
#else
            __m256i uv[8];
            for (int j = 0; j < 8; ++j) {
                const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk0 + j * 17 + 1));
                const __m256i nib = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(b), _mm_srli_epi16(b, 4), 1), m4_256);
                uv[j] = _mm256_shuffle_epi8(lut256, nib);
            }
            for (int t = 0; t < nn; ++t) {
                __m256i dp[8];
                for (int j = 0; j < 8; ++j) dp[j] = dot_u8s8(uv[j], ap.load_q32<Cached>(act, t0, t, 8 * g + j));
                __m256i qs0, qs1;
                load_qsums8<Cached>(act, t0, t, 8 * g, qsum0, qsum1, qs0, qs1);
                const __m256i bias = _mm256_mullo_epi32(_mm256_add_epi32(qs0, qs1), c12_32);
                const __m256i isum = _mm256_sub_epi32(sum8_256_merge8(dp), bias);
                acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum),
                                              _mm256_mul_ps(dv, ap.load_d8<Cached>(act, t0, t, 8 * g)), acc[t][sbl]);
            }
#endif
        }
        if (ngrp * 8 == nb) {
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        } else {
            for (int t = 0; t < nn; ++t) {
                float lane[32];
                for (int i = 0; i < 4; ++i) _mm256_storeu_ps(lane + 8 * i, acc[t][i]);
                for (int b = ngrp * 8; b < nb; ++b) {
                    const std::uint8_t* blk = row + static_cast<std::size_t>(b) * 17;
                    const float d = e8m0_half(blk[0]);
                    const ActBlock& a = ab(act[t0 + t])[b];
                    int isum = 0;
                    for (int j = 0; j < 16; ++j) {
                        isum += static_cast<int>(kfp4[blk[1 + j] & 0x0Fu]) * static_cast<int>(a.q[j]);
                        isum += static_cast<int>(kfp4[blk[1 + j] >> 4]) * static_cast<int>(a.q[j + 16]);
                    }
                    float& l = lane[b & 31];
                    volatile float dd = d * a.d;
                    l = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(static_cast<float>(isum)), _mm_set_ss(dd), _mm_set_ss(l)));
                }
                out[t0 + t][r] = butterfly_x4(_mm256_loadu_ps(lane), _mm256_loadu_ps(lane + 8),
                                              _mm256_loadu_ps(lane + 16), _mm256_loadu_ps(lane + 24));
            }
        }
    }
}

void mxfp4_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
                float* const* out) {
    const int nb = static_cast<int>(k / 32), ngrp = nb / 8;
    ActPack ap;
    alignas(32) std::int32_t qsum0[kMaxTokens][kActCacheBlocks], qsum1[kMaxTokens][kActCacheBlocks];
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, nb);
        fill_qsums(nn, nb, ap, qsum0, qsum1);
        if (nn == 1 && ap.cached && ngrp * 8 == nb) mxfp4_rows_1tok(w, rb, ngrp, r0, r1, ap.q[0], ap.d[0], qsum0[0], qsum1[0], out[t0]);
        else if (ap.cached) mxfp4_rows_gen<true>(w, rb, nb, ngrp, act, t0, nn, r0, r1, out, ap, qsum0, qsum1);
        else mxfp4_rows_gen<false>(w, rb, nb, ngrp, act, t0, nn, r0, r1, out, ap, qsum0, qsum1);
    }
}

// ---- NVFP4 (type 40): 64 vals, 36 B; lane = b & 31 (h = 0 then h = 1) -----------------------------------------------
OWN_INLINE __m256i deinterleave_even_256(__m256i a, __m256i b) {
    return _mm256_permute4x64_epi64(
        _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), 0x88)), 0xD8);
}
OWN_INLINE __m256i deinterleave_odd_256(__m256i a, __m256i b) {
    return _mm256_permute4x64_epi64(
        _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), 0xDD)), 0xD8);
}

#if !OWN_VNNI
OWN_INLINE __m256i nvfp4_unpack32(const std::uint8_t* q16, __m128i m4_128, __m256i lut256) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q16));
    const __m128i lo = _mm_and_si128(raw, m4_128);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m4_128);
    const __m256i nib = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi64(lo, hi)),
                                                _mm_unpackhi_epi64(lo, hi), 1);
    return _mm256_shuffle_epi8(lut256, nib);
}
#endif

OWN_NOINLINE void nvfp4_rows_1tok(const std::uint8_t* w, std::size_t rb, int ngrp, int r0, int r1,
                                  const std::int8_t* aq, const float* ad_buf, const std::int32_t* qsum0,
                                  const std::int32_t* qsum1, float* out0) {
    const std::uint8_t* const w_end = w + static_cast<std::size_t>(r1) * rb;
    const __m256i c12_32 = _mm256_set1_epi32(12);
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
    const __m256i m4_256 = _mm256_set1_epi8(0x0F);
    const __m512i lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kFp4Plus12_16)));
#else
    const __m128i m4_128 = _mm_set1_epi8(0x0F);
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kFp4Plus12_16)));
#endif
    for (int r = r0; r < r1; ++r) {
        const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int g = 0; g < ngrp; ++g) {
            const std::uint8_t* blk0 = row + static_cast<std::size_t>(g) * 288;
            pf_line(blk0 + 512, w_end);
            pf_line(blk0 + 576, w_end);
            pf_line(blk0 + 640, w_end);
            const int b_base = 16 * g;
            const std::int8_t* qsb = aq + 512 * g;
            float fd0[8], fd1[8], fd2[8], fd3[8];
            __m256i s0, s1, s2, s3;
#if OWN_VNNI
            __m512i dp[8];
            for (int j = 0; j < 8; ++j) {
                const std::uint8_t* blk = blk0 + j * 36;
                fd0[j] = kUe4m3Half.v[blk[0] & 0x7Fu];
                fd1[j] = kUe4m3Half.v[blk[1] & 0x7Fu];
                fd2[j] = kUe4m3Half.v[blk[2] & 0x7Fu];
                fd3[j] = kUe4m3Half.v[blk[3] & 0x7Fu];
                const __m512i uv = nvfp4_unpack64_vnni(blk + 4, m4_256, lut512);
                dp[j] = _mm512_dpbusd_epi32(zero512, uv, _mm512_load_si512(qsb + 64 * j));
            }
            const __m512i r0_v = sum4x4_512(dp[0], dp[1], dp[2], dp[3]);
            const __m512i r1_v = sum4x4_512(dp[4], dp[5], dp[6], dp[7]);
            const __m256i r0_lo = _mm512_castsi512_si256(r0_v), r1_lo = _mm512_castsi512_si256(r1_v);
            const __m256i r0_hi = _mm512_extracti64x4_epi64(r0_v, 1), r1_hi = _mm512_extracti64x4_epi64(r1_v, 1);
            s0 = _mm256_permute2x128_si256(r0_lo, r1_lo, 0x20);
            s1 = _mm256_permute2x128_si256(r0_lo, r1_lo, 0x31);
            s2 = _mm256_permute2x128_si256(r0_hi, r1_hi, 0x20);
            s3 = _mm256_permute2x128_si256(r0_hi, r1_hi, 0x31);
#else
            __m256i dp0[8], dp1[8];
            for (int j = 0; j < 8; ++j) {
                const std::uint8_t* blk = blk0 + j * 36;
                fd0[j] = kUe4m3Half.v[blk[0] & 0x7Fu];
                fd1[j] = kUe4m3Half.v[blk[1] & 0x7Fu];
                fd2[j] = kUe4m3Half.v[blk[2] & 0x7Fu];
                fd3[j] = kUe4m3Half.v[blk[3] & 0x7Fu];
                dp0[j] = dot_u8s8(nvfp4_unpack32(blk + 4, m4_128, lut256), _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 64 * j)));
                dp1[j] = dot_u8s8(nvfp4_unpack32(blk + 20, m4_128, lut256), _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 64 * j + 32)));
            }
            sum8_256_split2(dp0, s0, s1);
            sum8_256_split2(dp1, s2, s3);
#endif
            const __m256 d0v = _mm256_loadu_ps(fd0), d1v = _mm256_loadu_ps(fd1);
            const __m256 d2v = _mm256_loadu_ps(fd2), d3v = _mm256_loadu_ps(fd3);
            const __m256 ad_lo = _mm256_load_ps(ad_buf + b_base);
            const __m256 ad_hi = _mm256_load_ps(ad_buf + b_base + 8);
            const __m256 ad_ev = _mm256_castsi256_ps(deinterleave_even_256(_mm256_castps_si256(ad_lo), _mm256_castps_si256(ad_hi)));
            const __m256 ad_od = _mm256_castsi256_ps(deinterleave_odd_256(_mm256_castps_si256(ad_lo), _mm256_castps_si256(ad_hi)));
            const __m256i q0_lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsum0 + b_base));
            const __m256i q1_lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsum1 + b_base));
            const __m256i q0_hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsum0 + b_base + 8));
            const __m256i q1_hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsum1 + b_base + 8));
            s0 = _mm256_sub_epi32(s0, _mm256_mullo_epi32(deinterleave_even_256(q0_lo, q0_hi), c12_32));
            s1 = _mm256_sub_epi32(s1, _mm256_mullo_epi32(deinterleave_even_256(q1_lo, q1_hi), c12_32));
            s2 = _mm256_sub_epi32(s2, _mm256_mullo_epi32(deinterleave_odd_256(q0_lo, q0_hi), c12_32));
            s3 = _mm256_sub_epi32(s3, _mm256_mullo_epi32(deinterleave_odd_256(q1_lo, q1_hi), c12_32));
            __m256 cur = a0;
            cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_mul_ps(d0v, ad_ev), cur);
            cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_mul_ps(d1v, ad_ev), cur);
            cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s2), _mm256_mul_ps(d2v, ad_od), cur);
            cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s3), _mm256_mul_ps(d3v, ad_od), cur);
            a0 = a1; a1 = a2; a2 = a3; a3 = cur;
        }
        out0[r] = butterfly_x4(a0, a1, a2, a3);
    }
}

template <bool Cached>
OWN_NOINLINE void nvfp4_rows_gen(const std::uint8_t* w, std::size_t rb, int nb, int ngrp, const void* const* act,
                                 int t0, int nn, int r0, int r1, float* const* out, const ActPack& ap,
                                 const std::int32_t qsum0[kMaxTokens][kActCacheBlocks],
                                 const std::int32_t qsum1[kMaxTokens][kActCacheBlocks]) {
    const std::uint8_t* const w_end = w + static_cast<std::size_t>(r1) * rb;
    const __m256i c12_32 = _mm256_set1_epi32(12);
    const std::int8_t* const kfp4 = tables::kvalues_fp4();
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
    const __m256i m4_256 = _mm256_set1_epi8(0x0F);
    const __m512i lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kFp4Plus12_16)));
#else
    const __m128i m4_128 = _mm_set1_epi8(0x0F);
    const __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kFp4Plus12_16)));
#endif
    for (int r = r0; r < r1; ++r) {
        __m256 acc[kMaxTokens][4];
        for (int t = 0; t < nn; ++t)
            for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
        const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
        for (int g = 0; g < ngrp; ++g) {
            const std::uint8_t* blk0 = row + static_cast<std::size_t>(g) * 8 * 36;
            pf_line(blk0 + 512, w_end);
            pf_line(blk0 + 576, w_end);
            pf_line(blk0 + 640, w_end);
            float fd0[8], fd1[8], fd2[8], fd3[8];
#if OWN_VNNI
            __m512i uv[8];
            for (int j = 0; j < 8; ++j) {
                const std::uint8_t* blk = blk0 + j * 36;
                fd0[j] = kUe4m3Half.v[blk[0] & 0x7Fu];
                fd1[j] = kUe4m3Half.v[blk[1] & 0x7Fu];
                fd2[j] = kUe4m3Half.v[blk[2] & 0x7Fu];
                fd3[j] = kUe4m3Half.v[blk[3] & 0x7Fu];
                uv[j] = nvfp4_unpack64_vnni(blk + 4, m4_256, lut512);
            }
#else
            __m256i u_h0[8], u_h1[8];
            for (int j = 0; j < 8; ++j) {
                const std::uint8_t* blk = blk0 + j * 36;
                fd0[j] = kUe4m3Half.v[blk[0] & 0x7Fu];
                fd1[j] = kUe4m3Half.v[blk[1] & 0x7Fu];
                fd2[j] = kUe4m3Half.v[blk[2] & 0x7Fu];
                fd3[j] = kUe4m3Half.v[blk[3] & 0x7Fu];
                u_h0[j] = nvfp4_unpack32(blk + 4, m4_128, lut256);
                u_h1[j] = nvfp4_unpack32(blk + 20, m4_128, lut256);
            }
#endif
            const __m256 d0v = _mm256_loadu_ps(fd0), d1v = _mm256_loadu_ps(fd1);
            const __m256 d2v = _mm256_loadu_ps(fd2), d3v = _mm256_loadu_ps(fd3);
            const int sbl = g & 3;
            for (int t = 0; t < nn; ++t) {
                const int b_base = 16 * g;
                __m256i s0, s1, s2, s3;
#if OWN_VNNI
                __m512i dp[8];
                for (int j = 0; j < 8; ++j)
                    dp[j] = _mm512_dpbusd_epi32(zero512, uv[j], ap.load_q64<Cached>(act, t0, t, b_base + 2 * j));
                const __m512i r0_v = sum4x4_512(dp[0], dp[1], dp[2], dp[3]);
                const __m512i r1_v = sum4x4_512(dp[4], dp[5], dp[6], dp[7]);
                const __m256i r0_lo = _mm512_castsi512_si256(r0_v), r1_lo = _mm512_castsi512_si256(r1_v);
                const __m256i r0_hi = _mm512_extracti64x4_epi64(r0_v, 1), r1_hi = _mm512_extracti64x4_epi64(r1_v, 1);
                s0 = _mm256_permute2x128_si256(r0_lo, r1_lo, 0x20);
                s1 = _mm256_permute2x128_si256(r0_lo, r1_lo, 0x31);
                s2 = _mm256_permute2x128_si256(r0_hi, r1_hi, 0x20);
                s3 = _mm256_permute2x128_si256(r0_hi, r1_hi, 0x31);
#else
                __m256i dp0[8], dp1[8];
                for (int j = 0; j < 8; ++j) {
                    dp0[j] = dot_u8s8(u_h0[j], ap.load_q32<Cached>(act, t0, t, b_base + 2 * j));
                    dp1[j] = dot_u8s8(u_h1[j], ap.load_q32<Cached>(act, t0, t, b_base + 2 * j + 1));
                }
                sum8_256_split2(dp0, s0, s1);
                sum8_256_split2(dp1, s2, s3);
#endif
                const __m256 ad_lo = ap.load_d8<Cached>(act, t0, t, b_base);
                const __m256 ad_hi = ap.load_d8<Cached>(act, t0, t, b_base + 8);
                const __m256 ad_ev = _mm256_castsi256_ps(deinterleave_even_256(_mm256_castps_si256(ad_lo), _mm256_castps_si256(ad_hi)));
                const __m256 ad_od = _mm256_castsi256_ps(deinterleave_odd_256(_mm256_castps_si256(ad_lo), _mm256_castps_si256(ad_hi)));
                __m256i q0_lo, q1_lo, q0_hi, q1_hi;
                load_qsums8<Cached>(act, t0, t, b_base, qsum0, qsum1, q0_lo, q1_lo);
                load_qsums8<Cached>(act, t0, t, b_base + 8, qsum0, qsum1, q0_hi, q1_hi);
                s0 = _mm256_sub_epi32(s0, _mm256_mullo_epi32(deinterleave_even_256(q0_lo, q0_hi), c12_32));
                s1 = _mm256_sub_epi32(s1, _mm256_mullo_epi32(deinterleave_even_256(q1_lo, q1_hi), c12_32));
                s2 = _mm256_sub_epi32(s2, _mm256_mullo_epi32(deinterleave_odd_256(q0_lo, q0_hi), c12_32));
                s3 = _mm256_sub_epi32(s3, _mm256_mullo_epi32(deinterleave_odd_256(q1_lo, q1_hi), c12_32));
                __m256 v = acc[t][sbl];
                v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_mul_ps(d0v, ad_ev), v);
                v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_mul_ps(d1v, ad_ev), v);
                v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s2), _mm256_mul_ps(d2v, ad_od), v);
                v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s3), _mm256_mul_ps(d3v, ad_od), v);
                acc[t][sbl] = v;
            }
        }
        if (ngrp * 8 == nb) {
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        } else {
            for (int t = 0; t < nn; ++t) {
                float lane[32];
                for (int i = 0; i < 4; ++i) _mm256_storeu_ps(lane + 8 * i, acc[t][i]);
                for (int b = ngrp * 8; b < nb; ++b) {
                    const std::uint8_t* blk = row + static_cast<std::size_t>(b) * 36;
                    for (int h = 0; h < 2; ++h) {
                        const float d0 = kUe4m3Half.v[blk[2 * h] & 0x7Fu];
                        const float d1 = kUe4m3Half.v[blk[2 * h + 1] & 0x7Fu];
                        const std::uint8_t* q = blk + 4 + 16 * h;
                        const ActBlock& a = ab(act[t0 + t])[2 * b + h];
                        int s0 = 0, s1 = 0;
                        for (int j = 0; j < 8; ++j) {
                            s0 += static_cast<int>(kfp4[q[j] & 0x0Fu]) * static_cast<int>(a.q[j]);
                            s0 += static_cast<int>(kfp4[q[j] >> 4]) * static_cast<int>(a.q[j + 8]);
                            s1 += static_cast<int>(kfp4[q[j + 8] & 0x0Fu]) * static_cast<int>(a.q[j + 16]);
                            s1 += static_cast<int>(kfp4[q[j + 8] >> 4]) * static_cast<int>(a.q[j + 24]);
                        }
                        float& l = lane[b & 31];
                        volatile float dd0 = d0 * a.d, dd1 = d1 * a.d;
                        l = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(static_cast<float>(s0)), _mm_set_ss(dd0), _mm_set_ss(l)));
                        l = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(static_cast<float>(s1)), _mm_set_ss(dd1), _mm_set_ss(l)));
                    }
                }
                out[t0 + t][r] = butterfly_x4(_mm256_loadu_ps(lane), _mm256_loadu_ps(lane + 8),
                                              _mm256_loadu_ps(lane + 16), _mm256_loadu_ps(lane + 24));
            }
        }
    }
}

void nvfp4_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
                float* const* out) {
    const int nb = static_cast<int>(k / 64), ngrp = nb / 8, n32 = nb * 2;
    ActPack ap;
    alignas(32) std::int32_t qsum0[kMaxTokens][kActCacheBlocks], qsum1[kMaxTokens][kActCacheBlocks];
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, n32);
        fill_qsums(nn, n32, ap, qsum0, qsum1);
        if (nn == 1 && ap.cached && ngrp * 8 == nb) nvfp4_rows_1tok(w, rb, ngrp, r0, r1, ap.q[0], ap.d[0], qsum0[0], qsum1[0], out[t0]);
        else if (ap.cached) nvfp4_rows_gen<true>(w, rb, nb, ngrp, act, t0, nn, r0, r1, out, ap, qsum0, qsum1);
        else nvfp4_rows_gen<false>(w, rb, nb, ngrp, act, t0, nn, r0, r1, out, ap, qsum0, qsum1);
    }
}

// ---- Q1_0 (type 41): 128 vals, 18 B ({ fp16 d; uint8 qs[16]; }); lane = 4*(b&7) + g ----------------------------------
OWN_NOINLINE void q1_0_rows_1tok(const std::uint8_t* w, std::size_t rb, int npair, int r0, int r1,
                                 const std::int8_t* aq, const float* ad_buf, float* out0) {
    const std::uint8_t* const w_end = w + static_cast<std::size_t>(r1) * rb;
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i ones512 = _mm512_set1_epi8(1);
#else
    const __m256i ones256 = _mm256_set1_epi8(1);
#endif
    int r = r0;
#if OWN_VNNI
    for (; r + 1 < r1; r += 2) {
        const std::uint8_t* row0 = w + static_cast<std::size_t>(r) * rb;
        const std::uint8_t* row1 = row0 + rb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
        for (int p = 0; p < npair; ++p) {
            const std::uint8_t* p0 = row0 + static_cast<std::size_t>(p) * 36;
            const std::uint8_t* p1 = row1 + static_cast<std::size_t>(p) * 36;
            pf_line(p0 + 512, w_end);
            pf_line(p1 + 512, w_end);
            const std::int8_t* qsb = aq + 256 * p;
            const __m512i x0 = _mm512_load_si512(qsb +   0);
            const __m512i x1 = _mm512_load_si512(qsb +  64);
            const __m512i x2 = _mm512_load_si512(qsb + 128);
            const __m512i x3 = _mm512_load_si512(qsb + 192);
            const __m256 ad = _mm256_load_ps(ad_buf + 8 * p);

            const __m256 dv0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(h2f(rd16(p0)))),
                                                    _mm_set1_ps(h2f(rd16(p0 + 18))), 1);
            const __m256i is0 = sum4_512_merge8(
                _mm512_dpbusd_epi32(zero512, ones512, _mm512_mask_sub_epi8(x0, _cvtu64_mask64(~rd64(p0 + 2)), zero512, x0)),
                _mm512_dpbusd_epi32(zero512, ones512, _mm512_mask_sub_epi8(x1, _cvtu64_mask64(~rd64(p0 + 10)), zero512, x1)),
                _mm512_dpbusd_epi32(zero512, ones512, _mm512_mask_sub_epi8(x2, _cvtu64_mask64(~rd64(p0 + 20)), zero512, x2)),
                _mm512_dpbusd_epi32(zero512, ones512, _mm512_mask_sub_epi8(x3, _cvtu64_mask64(~rd64(p0 + 28)), zero512, x3)));
            const __m256 cur0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is0), _mm256_mul_ps(dv0, ad), a0);
            a0 = a1; a1 = a2; a2 = a3; a3 = cur0;

            const __m256 dv1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(h2f(rd16(p1)))),
                                                    _mm_set1_ps(h2f(rd16(p1 + 18))), 1);
            const __m256i is1 = sum4_512_merge8(
                _mm512_dpbusd_epi32(zero512, ones512, _mm512_mask_sub_epi8(x0, _cvtu64_mask64(~rd64(p1 + 2)), zero512, x0)),
                _mm512_dpbusd_epi32(zero512, ones512, _mm512_mask_sub_epi8(x1, _cvtu64_mask64(~rd64(p1 + 10)), zero512, x1)),
                _mm512_dpbusd_epi32(zero512, ones512, _mm512_mask_sub_epi8(x2, _cvtu64_mask64(~rd64(p1 + 20)), zero512, x2)),
                _mm512_dpbusd_epi32(zero512, ones512, _mm512_mask_sub_epi8(x3, _cvtu64_mask64(~rd64(p1 + 28)), zero512, x3)));
            const __m256 cur1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is1), _mm256_mul_ps(dv1, ad), b0);
            b0 = b1; b1 = b2; b2 = b3; b3 = cur1;
        }
        out0[r] = butterfly_x4(a0, a1, a2, a3);
        out0[r + 1] = butterfly_x4(b0, b1, b2, b3);
    }
#endif
    for (; r < r1; ++r) {
        const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int p = 0; p < npair; ++p) {
            const std::uint8_t* blk0 = row + static_cast<std::size_t>(p) * 36;
            const std::uint8_t* blk1 = blk0 + 18;
            pf_line(blk0 + 512, w_end);
            const __m256 dv = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(h2f(rd16(blk0)))),
                                                   _mm_set1_ps(h2f(rd16(blk1))), 1);
            const std::int8_t* qsb = aq + 256 * p;
            __m256i isum;
#if OWN_VNNI
            const __m512i x0 = _mm512_load_si512(qsb +   0);
            const __m512i x1 = _mm512_load_si512(qsb +  64);
            const __m512i x2 = _mm512_load_si512(qsb + 128);
            const __m512i x3 = _mm512_load_si512(qsb + 192);
            isum = sum4_512_merge8(
                _mm512_dpbusd_epi32(zero512, ones512, _mm512_mask_sub_epi8(x0, _cvtu64_mask64(~rd64(blk0 + 2)), zero512, x0)),
                _mm512_dpbusd_epi32(zero512, ones512, _mm512_mask_sub_epi8(x1, _cvtu64_mask64(~rd64(blk0 + 10)), zero512, x1)),
                _mm512_dpbusd_epi32(zero512, ones512, _mm512_mask_sub_epi8(x2, _cvtu64_mask64(~rd64(blk1 + 2)), zero512, x2)),
                _mm512_dpbusd_epi32(zero512, ones512, _mm512_mask_sub_epi8(x3, _cvtu64_mask64(~rd64(blk1 + 10)), zero512, x3)));
#else
            __m256i dp[8];
            for (int g = 0; g < 4; ++g) {
                const __m256i neg0 = sign_mask32_avx2(~rd32(blk0 + 2 + 4 * g));
                const __m256i xv0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 32 * g));
                dp[g] = dot_u8s8(ones256, _mm256_sub_epi8(_mm256_xor_si256(xv0, neg0), neg0));
                const __m256i neg1 = sign_mask32_avx2(~rd32(blk1 + 2 + 4 * g));
                const __m256i xv1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qsb + 128 + 32 * g));
                dp[4 + g] = dot_u8s8(ones256, _mm256_sub_epi8(_mm256_xor_si256(xv1, neg1), neg1));
            }
            isum = sum8_256_merge8(dp);
#endif
            const __m256 cur = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum),
                                               _mm256_mul_ps(dv, _mm256_load_ps(ad_buf + 8 * p)), a0);
            a0 = a1; a1 = a2; a2 = a3; a3 = cur;
        }
        out0[r] = butterfly_x4(a0, a1, a2, a3);
    }
}

template <bool Cached>
OWN_NOINLINE void q1_0_rows_gen(const std::uint8_t* w, std::size_t rb, int nb, int npair, const void* const* act,
                                int t0, int nn, int r0, int r1, float* const* out, const ActPack& ap) {
    const std::uint8_t* const w_end = w + static_cast<std::size_t>(r1) * rb;
#if OWN_VNNI
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i ones512 = _mm512_set1_epi8(1);
#else
    const __m256i ones256 = _mm256_set1_epi8(1);
#endif
    for (int r = r0; r < r1; ++r) {
        __m256 acc[kMaxTokens][4];
        for (int t = 0; t < nn; ++t)
            for (int i = 0; i < 4; ++i) acc[t][i] = _mm256_setzero_ps();
        const std::uint8_t* row = w + static_cast<std::size_t>(r) * rb;
        for (int p = 0; p < npair; ++p) {
            const std::uint8_t* blk0 = row + static_cast<std::size_t>(p) * 36;
            const std::uint8_t* blk1 = blk0 + 18;
            pf_line(blk0 + 512, w_end);
            const __m256 dv = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(h2f(rd16(blk0)))),
                                                   _mm_set1_ps(h2f(rd16(blk1))), 1);
            const int sbl = p & 3;
#if OWN_VNNI
            const __mmask64 sm[4] = {
                _cvtu64_mask64(~rd64(blk0 + 2)), _cvtu64_mask64(~rd64(blk0 + 10)),
                _cvtu64_mask64(~rd64(blk1 + 2)), _cvtu64_mask64(~rd64(blk1 + 10)),
            };
            for (int t = 0; t < nn; ++t) {
                __m512i dp[4];
                for (int q = 0; q < 4; ++q) {
                    const __m512i xv = ap.load_q64<Cached>(act, t0, t, 8 * p + 2 * q);
                    dp[q] = _mm512_dpbusd_epi32(zero512, ones512, _mm512_mask_sub_epi8(xv, sm[q], zero512, xv));
                }
                const __m256i isum = sum4_512_merge8(dp[0], dp[1], dp[2], dp[3]);
                acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum),
                                              _mm256_mul_ps(dv, ap.load_d8<Cached>(act, t0, t, 8 * p)), acc[t][sbl]);
            }
#else
            __m256i neg[8];
            for (int g = 0; g < 4; ++g) {
                neg[g] = sign_mask32_avx2(~rd32(blk0 + 2 + 4 * g));
                neg[4 + g] = sign_mask32_avx2(~rd32(blk1 + 2 + 4 * g));
            }
            for (int t = 0; t < nn; ++t) {
                __m256i dp[8];
                for (int ib = 0; ib < 8; ++ib) {
                    const __m256i xv = ap.load_q32<Cached>(act, t0, t, 8 * p + ib);
                    dp[ib] = dot_u8s8(ones256, _mm256_sub_epi8(_mm256_xor_si256(xv, neg[ib]), neg[ib]));
                }
                const __m256i isum = sum8_256_merge8(dp);
                acc[t][sbl] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum),
                                              _mm256_mul_ps(dv, ap.load_d8<Cached>(act, t0, t, 8 * p)), acc[t][sbl]);
            }
#endif
        }
        if (npair * 2 == nb) {
            for (int t = 0; t < nn; ++t) out[t0 + t][r] = butterfly_x4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        } else {
            const int b = nb - 1;
            const std::uint8_t* blk = row + static_cast<std::size_t>(b) * 18;
            const float d = h2f(rd16(blk));
            const int bl = b & 7;
            for (int t = 0; t < nn; ++t) {
                float lane[32];
                for (int i = 0; i < 4; ++i) _mm256_storeu_ps(lane + 8 * i, acc[t][i]);
                for (int g = 0; g < 4; ++g) {
                    const std::uint32_t m32 = rd32(blk + 2 + 4 * g);
                    const ActBlock& a = ab(act[t0 + t])[4 * b + g];
                    int isum = 0;
                    for (int j = 0; j < 32; ++j) {
                        const int aq = static_cast<int>(a.q[j]);
                        isum += ((m32 >> j) & 1u) ? aq : -aq;
                    }
                    float& l = lane[4 * bl + g];
                    volatile float dd = d * a.d;
                    l = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(static_cast<float>(isum)), _mm_set_ss(dd), _mm_set_ss(l)));
                }
                out[t0 + t][r] = butterfly_x4(_mm256_loadu_ps(lane), _mm256_loadu_ps(lane + 8),
                                              _mm256_loadu_ps(lane + 16), _mm256_loadu_ps(lane + 24));
            }
        }
    }
}

void q1_0_rows(const std::uint8_t* w, std::size_t rb, std::int64_t k, const void* const* act, int nt, int r0, int r1,
               float* const* out) {
    const int nb = static_cast<int>(k / 128), npair = nb / 2, n32 = nb * 4;
    ActPack ap;
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int nn = imin(kMaxTokens, nt - t0);
        ap.fill(act, t0, nn, n32);
        if (nn == 1 && ap.cached && npair * 2 == nb) q1_0_rows_1tok(w, rb, npair, r0, r1, ap.q[0], ap.d[0], out[t0]);
        else if (ap.cached) q1_0_rows_gen<true>(w, rb, nb, npair, act, t0, nn, r0, r1, out, ap);
        else q1_0_rows_gen<false>(w, rb, nb, npair, act, t0, nn, r0, r1, out, ap);
    }
}

}  // namespace
}  // namespace strata::hy4_flash::cpu::own_rows
