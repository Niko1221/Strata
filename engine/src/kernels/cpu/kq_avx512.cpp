// src/kernels/cpu/kq_avx512.cpp - Unsloth UD-Q4_K_XL's expert rows (Q4_K gate/up, Q5_1 and Q8_0 down) for several tokens at
// once on AVX-512 VNNI, BIT-EXACT against the AVX2 contract's one-token dot (ggml-cpu's AVX2 branches, which the quant layer's
// Arith::Avx2 reproduces): the same rows kq_avx2.cpp gives, with the integer part of every block on vpdpbusd.
//
// What is the same as the AVX2 chain, token by token and block by block:
//   - the eight-lane float accumulator `acc` (fmadd of d * the block's eight integer lanes), ONE per token, blocks in order, and its
//     hsum last (ggml's hsum_float_8); for Q4_K the second, four-lane accumulator of the mins part and its hsum added last;
//   - the integer lane values.  They are exact integer sums (no saturation: a Q4_K pair of byte products is at most 15 * 128 * 2,
//     a Q5_1 pair 31 * 127 * 2, a Q8_0 pair 128 * 128 * 2 = 32768 - the same bound the AVX2 code's maddubs lives with), so any order of
//     adding them gives the same i32; here one vpdpbusd adds four consecutive byte products into a lane, exactly the four bytes
//     maddubs + madd add in ggml's AVX2 code, and Q4_K's per-32-value scale multiplies a lane's sum with vpdpwssd (the scale as the
//     low 16 bits of the i32, the high half zero, the lane's sum - at most 4 * 15 * 128 in magnitude - as its low 16 bits).
// What is different: the weights are decoded ONCE per row (a Q4_K block's nibbles and scales into 64-byte vectors, a Q5_1 block's
// five-bit values), not once per token, and the tokens of a tile run on them from the L1: ggml's dot decodes a block for every token.
//
// The caller checks cpu_avx512_ok() (F/BW/VL/DQ/VNNI/VBMI); native_expert.cpp checks the first use against the quant layer's dot.
// #795: this file is compiled for AVX-512, so it holds kernels only: no std:: container or algorithm (their instances are COMDAT, and the linker
// may keep this file's copy for every caller), no shared inline header code (STRATA_RDNA23's `direct` rows are a parameter, decided by
// native_expert.cpp), heap scratch from calloc / free.
#include "strata/kernels/cpu/kq_avx512.hpp"
#include "strata/kernels/cpu/kq_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace strata::kernels::cpu {
namespace {

constexpr int kTile = 6;     // tokens a tile of the row walk runs on the decoded row
constexpr int kMaxNbK = 16;  // Q4_K: blocks of 256 a decoded row may hold (n <= 4096); a longer row goes to the AVX2 kernel
constexpr int kMaxNb32 = 128;  // Q5_1 / Q8_0: blocks of 32 (n <= 4096)

inline int imin(int a, int b) { return a < b ? a : b; }
inline int imax(int a, int b) { return a > b ? a : b; }
// zero-filled, 64-byte aligned heap scratch (as a sized vector of these alignas(64) types was), freed on scope exit
template <typename T> struct Scratch {
    T* p = nullptr;
    Scratch() = default;
    explicit Scratch(size_t n) { alloc(n); }
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
    ~Scratch() { if (p) _mm_free(p); }
    T* alloc(size_t n) {
        if (p) _mm_free(p);
        const size_t bytes = (n > 0 ? n : 1) * sizeof(T);
        p = (T*) _mm_malloc(bytes, 64);
        if (p) std::memset((void*) p, 0, bytes);
        return p;
    }
    T* data() const { return p; }
};

inline float h2f(ggml_half h) {
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) u)));
}
inline float half_at(const void* block, int i) {
    ggml_half h;
    std::memcpy(&h, (const uint8_t*) block + 2 * i, 2);
    return h2f(h);
}
// ggml's hsum_float_8 (ggml-cpu/arch/x86/quants.c), verbatim
inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}
inline __m256i bytes_from_bits_32(const uint8_t* x) {
    uint32_t x32;
    std::memcpy(&x32, x, sizeof(uint32_t));
    const __m256i shuf_mask = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0x0000000000000000);
    __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32((int) x32), shuf_mask);
    const __m256i bit_mask = _mm256_set1_epi64x(0x7fbfdfeff7fbfdfe);
    bytes = _mm256_or_si256(bytes, bit_mask);
    return _mm256_cmpeq_epi8(bytes, _mm256_set1_epi64x(-1));
}
inline __m256i bytes_from_nibbles_32(const uint8_t* rsi) {
    const __m128i tmp = _mm_loadu_si128((const __m128i*) rsi);
    const __m256i bytes = _mm256_insertf128_si256(_mm256_castsi128_si256(tmp), _mm_srli_epi16(tmp, 4), 1);
    return _mm256_and_si256(_mm256_set1_epi8(0xF), bytes);
}

// ---- Q4_K x Q8_K.  A decoded block: the four 64-byte weight vectors (low nibbles of 32 bytes | high nibbles of the same 32 bytes, so a
// vector lines up with 64 consecutive activation bytes), the four scale vectors (lanes 0-7 the scale of the low 32 values, lanes 8-15 the
// high 32's), the eight mins as i16, d and dmin.
struct alignas(64) Q4KExp {
    __m512i w[4];
    __m512i s[4];
    __m128i mins;
    float xd, xdmin;
};

inline void q4k_decode_blk(const block_q4_K& src, Q4KExp& dst) {
    static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    dst.xd = half_at(&src, 0);
    dst.xdmin = half_at(&src, 1);
    uint32_t utmp[4];
    std::memcpy(utmp, src.scales, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;
    uint8_t sc[16];
    std::memcpy(sc, utmp, 16);
    dst.mins = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*) (sc + 8)));
    for (int j = 0; j < 4; ++j) {
        dst.s[j] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc[2 * j])), _mm256_set1_epi32(sc[2 * j + 1]), 1);
        const __m256i q4bits = _mm256_loadu_si256((const __m256i*) (src.qs + 32 * j));
        dst.w[j] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(q4bits, m4)),
                                      _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4), 1);
    }
}

inline void q4k_expand(const block_q4_K* x, int nb, Q4KExp* e) {
    for (int i = 0; i < nb; ++i) q4k_decode_blk(x[i], e[i]);
}

inline void q4k_accum_loaded(const Q4KExp& b, float yd, __m128i q8s,
                             __m512i y0, __m512i y1, __m512i y2, __m512i y3,
                             __m256& acc, __m128& acc_m) {
    const __m512i zero = _mm512_setzero_si512();
    const float d = yd * b.xd;
    const float dmin = -yd * b.xdmin;
    const __m128i prod = _mm_madd_epi16(b.mins, q8s);
    acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);
    __m512i a16 = _mm512_dpwssd_epi32(zero, b.s[0], _mm512_dpbusd_epi32(zero, b.w[0], y0));
    a16 = _mm512_dpwssd_epi32(a16, b.s[1], _mm512_dpbusd_epi32(zero, b.w[1], y1));
    a16 = _mm512_dpwssd_epi32(a16, b.s[2], _mm512_dpbusd_epi32(zero, b.w[2], y2));
    a16 = _mm512_dpwssd_epi32(a16, b.s[3], _mm512_dpbusd_epi32(zero, b.w[3], y3));
    const __m256i sumi = _mm256_add_epi32(_mm512_castsi512_si256(a16), _mm512_extracti64x4_epi64(a16, 1));
    acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
}

inline float q4k_finish(__m256 acc, __m128 m) {
    m = _mm_add_ps(m, _mm_movehl_ps(m, m));
    m = _mm_add_ss(m, _mm_movehdup_ps(m));
    return hsum_float_8(acc) + _mm_cvtss_f32(m);
}

template <int NT>
inline void q4k_gu_direct(const block_q4_K* wg, const block_q4_K* wu, int nb, const void* const* act,
                          const __m128i* q8s_all, float* g_out, float* u_out) {
    __m256 acc_g[NT], acc_u[NT];
    __m128 acc_mg[NT], acc_mu[NT];
    for (int t = 0; t < NT; ++t) {
        acc_g[t] = _mm256_setzero_ps();
        acc_u[t] = _mm256_setzero_ps();
        acc_mg[t] = _mm_setzero_ps();
        acc_mu[t] = _mm_setzero_ps();
    }
    for (int i = 0; i < nb; ++i) {
        Q4KExp bg, bu;
        q4k_decode_blk(wg[i], bg);
        q4k_decode_blk(wu[i], bu);
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float yd = y->d;
            const __m128i q8s = q8s_all[(size_t) t * (size_t) nb + (size_t) i];
            const __m512i y0 = _mm512_loadu_si512((const void*) (y->qs));
            const __m512i y1 = _mm512_loadu_si512((const void*) (y->qs + 64));
            const __m512i y2 = _mm512_loadu_si512((const void*) (y->qs + 128));
            const __m512i y3 = _mm512_loadu_si512((const void*) (y->qs + 192));
            q4k_accum_loaded(bg, yd, q8s, y0, y1, y2, y3, acc_g[t], acc_mg[t]);
            q4k_accum_loaded(bu, yd, q8s, y0, y1, y2, y3, acc_u[t], acc_mu[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        g_out[t] = q4k_finish(acc_g[t], acc_mg[t]);
        u_out[t] = q4k_finish(acc_u[t], acc_mu[t]);
    }
}

template <int NT>
inline void q4k_rows_direct(const block_q4_K* w, int nb, const void* const* act, const __m128i* q8s_all, float* out) {
    __m256 acc[NT];
    __m128 acc_m[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); acc_m[t] = _mm_setzero_ps(); }
    for (int i = 0; i < nb; ++i) {
        Q4KExp b;
        q4k_decode_blk(w[i], b);
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const __m128i q8s = q8s_all[(size_t) t * (size_t) nb + (size_t) i];
            const __m512i y0 = _mm512_loadu_si512((const void*) (y->qs));
            const __m512i y1 = _mm512_loadu_si512((const void*) (y->qs + 64));
            const __m512i y2 = _mm512_loadu_si512((const void*) (y->qs + 128));
            const __m512i y3 = _mm512_loadu_si512((const void*) (y->qs + 192));
            q4k_accum_loaded(b, y->d, q8s, y0, y1, y2, y3, acc[t], acc_m[t]);
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = q4k_finish(acc[t], acc_m[t]);
}

template <int NT>
inline void q4k_tile(const Q4KExp* e, int nb, const void* const* act, const __m128i* q8s_all, float* res) {
    __m256 acc[NT];
    __m128 acc_m[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); acc_m[t] = _mm_setzero_ps(); }
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nb; ++i) {
        const Q4KExp& b = e[i];
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float d = y->d * b.xd;
            const float dmin = -y->d * b.xdmin;
            const __m128i q8s = q8s_all[(size_t) t * (size_t) nb + (size_t) i];   // ggml's hadd of the 16 bsums, once a call (q8s_prep)
            const __m128i prod = _mm_madd_epi16(b.mins, q8s);
            acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m[t]);
            const __m512i y0 = _mm512_loadu_si512((const void*) (y->qs));
            const __m512i y1 = _mm512_loadu_si512((const void*) (y->qs + 64));
            const __m512i y2 = _mm512_loadu_si512((const void*) (y->qs + 128));
            const __m512i y3 = _mm512_loadu_si512((const void*) (y->qs + 192));
            __m512i a16 = _mm512_dpwssd_epi32(zero, b.s[0], _mm512_dpbusd_epi32(zero, b.w[0], y0));
            a16 = _mm512_dpwssd_epi32(a16, b.s[1], _mm512_dpbusd_epi32(zero, b.w[1], y1));
            a16 = _mm512_dpwssd_epi32(a16, b.s[2], _mm512_dpbusd_epi32(zero, b.w[2], y2));
            a16 = _mm512_dpwssd_epi32(a16, b.s[3], _mm512_dpbusd_epi32(zero, b.w[3], y3));
            const __m256i sumi = _mm256_add_epi32(_mm512_castsi512_si256(a16), _mm512_extracti64x4_epi64(a16, 1));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        __m128 m = acc_m[t];
        m = _mm_add_ps(m, _mm_movehl_ps(m, m));
        m = _mm_add_ss(m, _mm_movehdup_ps(m));
        res[t] = hsum_float_8(acc[t]) + _mm_cvtss_f32(m);
    }
}

inline void q4k_tile_n(int k, const Q4KExp* e, int nb, const void* const* act, const __m128i* q8s, float* res) {
    switch (k) {
        case 1: q4k_tile<1>(e, nb, act, q8s, res); break;
        case 2: q4k_tile<2>(e, nb, act, q8s, res); break;
        case 3: q4k_tile<3>(e, nb, act, q8s, res); break;
        case 4: q4k_tile<4>(e, nb, act, q8s, res); break;
        case 5: q4k_tile<5>(e, nb, act, q8s, res); break;
        default: q4k_tile<6>(e, nb, act, q8s, res); break;
    }
}

// ---- Q5_K x Q8_K: same block structure as Q4_K plus 1 high bit per element from qh[32], and scalar summs accumulator
// matching dot_q5_K_q8_K_zmm / dot_q5_K_q8_K_opt bit-for-bit.
struct alignas(64) Q5KExp {
    __m512i w[4];
    __m512i s[4];
    __m128i mins;
    float xd, xdmin;
};

inline __m512i q5k_hbit_mask_zmm(int j) {
    const __m256i lo = _mm256_set1_epi8((char) (1u << (2 * j + 0)));
    const __m256i hi = _mm256_set1_epi8((char) (1u << (2 * j + 1)));
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

inline void q5k_expand(const block_q5_K* x, int nb, Q5KExp* e) {
    static constexpr uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m512i m16 = _mm512_set1_epi8(16);
    const __m512i hm[4] = {q5k_hbit_mask_zmm(0), q5k_hbit_mask_zmm(1), q5k_hbit_mask_zmm(2), q5k_hbit_mask_zmm(3)};
    for (int i = 0; i < nb; ++i) {
        e[i].xd = half_at(&x[i], 0);
        e[i].xdmin = half_at(&x[i], 1);
        uint32_t utmp[4];
        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        uint8_t sc[16];
        std::memcpy(sc, utmp, 16);
        e[i].mins = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*) (sc + 8)));
        const __m512i hbits512 = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*) x[i].qh));
        for (int j = 0; j < 4; ++j) {
            e[i].s[j] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(sc[2 * j])),
                                           _mm256_set1_epi32(sc[2 * j + 1]), 1);
            const __m256i q5bits = _mm256_loadu_si256((const __m256i*) (x[i].qs + 32 * j));
            const __m512i q5_lo = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_and_si256(q5bits, m4)),
                _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4), 1);
            const __mmask64 hb = _mm512_test_epi8_mask(hbits512, hm[j]);
            e[i].w[j] = _mm512_mask_add_epi8(q5_lo, hb, q5_lo, m16);
        }
    }
}

template <int NT>
inline void q5k_tile(const Q5KExp* e, int nb, const void* const* act, const __m128i* q8s_all, float* res) {
    __m256 acc[NT];
    float summs[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); summs[t] = 0.0f; }
    const __m512i zero = _mm512_setzero_si512();
    const __m128i mzero = _mm_setzero_si128();
    for (int i = 0; i < nb; ++i) {
        const Q5KExp& b = e[i];
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float d = y->d * b.xd;
            const float dmin = -y->d * b.xdmin;
            const __m128i q8s = q8s_all[(size_t) t * (size_t) nb + (size_t) i];
            const __m128i prod = _mm_madd_epi16(b.mins, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            const int mtot = _mm_extract_epi32(hsum, 0);
#if defined(_MSC_VER) && !defined(__clang__)
            summs[t] = summs[t] + dmin * (float) mtot;
#else
            summs[t] = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(dmin), _mm_cvtsi32_ss(_mm_setzero_ps(), mtot), _mm_set_ss(summs[t])));
#endif
            const __m512i y0 = _mm512_loadu_si512((const void*) (y->qs));
            const __m512i y1 = _mm512_loadu_si512((const void*) (y->qs + 64));
            const __m512i y2 = _mm512_loadu_si512((const void*) (y->qs + 128));
            const __m512i y3 = _mm512_loadu_si512((const void*) (y->qs + 192));
            __m512i sumi0 = _mm512_dpwssd_epi32(zero, b.s[0], _mm512_dpbusd_epi32(zero, b.w[0], y0));
            __m512i sumi1 = _mm512_dpwssd_epi32(zero, b.s[1], _mm512_dpbusd_epi32(zero, b.w[1], y1));
            sumi0 = _mm512_dpwssd_epi32(sumi0, b.s[2], _mm512_dpbusd_epi32(zero, b.w[2], y2));
            sumi1 = _mm512_dpwssd_epi32(sumi1, b.s[3], _mm512_dpbusd_epi32(zero, b.w[3], y3));
            const __m512i sumi512 = _mm512_add_epi32(sumi0, sumi1);
            const __m256i sumi = _mm256_add_epi32(_mm512_castsi512_si256(sumi512), _mm512_extracti64x4_epi64(sumi512, 1));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]) + summs[t];
}

inline void q5k_tile_n(int k, const Q5KExp* e, int nb, const void* const* act, const __m128i* q8s, float* res) {
    switch (k) {
        case 1: q5k_tile<1>(e, nb, act, q8s, res); break;
        case 2: q5k_tile<2>(e, nb, act, q8s, res); break;
        case 3: q5k_tile<3>(e, nb, act, q8s, res); break;
        case 4: q5k_tile<4>(e, nb, act, q8s, res); break;
        case 5: q5k_tile<5>(e, nb, act, q8s, res); break;
        default: q5k_tile<6>(e, nb, act, q8s, res); break;
    }
}

// ---- Q6_K x Q8_K: 4 x 64-byte decoded weight vectors [0..63], 4 x 512-bit int16 scale vectors, scales_16 for q8sclsub.
struct alignas(64) Q6KExp {
    __m512i w[4];
    __m512i s[4];
    __m256i scales_16;
    float xd;
};

inline __m128i q6k_scale_shuffle(int i) {
    static constexpr uint8_t k_shuffle[128] = {
         0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,
         2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3,
         4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5,
         6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7,
         8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9,
        10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,
        12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,
        14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15,
    };
    return _mm_loadu_si128((const __m128i*) k_shuffle + i);
}

inline void q6k_decode_blk(const block_q6_K& src, Q6KExp& dst) {
    const __m512i m15 = _mm512_set1_epi8(15);
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i m12 = _mm256_set1_epi8(12);
    const __m256i m48 = _mm256_set1_epi8(48);
    const __m256i m192 = _mm256_set1_epi8((char) 0xC0);
    dst.xd = h2f(src.d);
    const __m128i scales = _mm_loadu_si128((const __m128i*) src.scales);
    dst.scales_16 = _mm256_cvtepi8_epi16(scales);
    const uint8_t* q4 = src.ql;
    const uint8_t* qh = src.qh;
    int is = 0;
    for (int j = 0; j < 2; ++j) {
        const __m512i q4bits12 = _mm512_loadu_si512((const __m512i*) q4);
        q4 += 64;
        const __m256i q4bitsH = _mm256_loadu_si256((const __m256i*) qh);
        qh += 32;
        const __m256i q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4);
        const __m256i q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m12), 2);
        const __m256i q4h_2 = _mm256_and_si256(q4bitsH, m48);
        const __m256i q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsH, m192), 2);
        dst.w[2 * j + 0] = _mm512_or_si512(_mm512_and_si512(q4bits12, m15),
                                            _mm512_inserti64x4(_mm512_castsi256_si512(q4h_0), q4h_1, 1));
        dst.w[2 * j + 1] = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(q4bits12, 4), m15),
                                            _mm512_inserti64x4(_mm512_castsi256_si512(q4h_2), q4h_3, 1));
        const __m256i sc_01 = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_shuffle_epi8(scales, q6k_scale_shuffle(is + 0))),
            _mm_shuffle_epi8(scales, q6k_scale_shuffle(is + 1)), 1);
        const __m256i sc_23 = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_shuffle_epi8(scales, q6k_scale_shuffle(is + 2))),
            _mm_shuffle_epi8(scales, q6k_scale_shuffle(is + 3)), 1);
        is += 4;
        dst.s[2 * j + 0] = _mm512_cvtepi8_epi16(sc_01);
        dst.s[2 * j + 1] = _mm512_cvtepi8_epi16(sc_23);
    }
}

inline void q6k_expand(const block_q6_K* x, int nb, Q6KExp* e) {
    for (int i = 0; i < nb; ++i) q6k_decode_blk(x[i], e[i]);
}

inline void q6k_accum_loaded(const Q6KExp& b, float yd, __m256i q8sums,
                             __m512i y0, __m512i y1, __m512i y2, __m512i y3, __m256& acc) {
    const __m512i zero = _mm512_setzero_si512();
    const float d = yd * b.xd;
    const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, b.scales_16), 5);
    __m512i sumi0 = _mm512_dpwssd_epi32(zero, b.s[0], _mm512_maddubs_epi16(b.w[0], y0));
    __m512i sumi1 = _mm512_dpwssd_epi32(zero, b.s[1], _mm512_maddubs_epi16(b.w[1], y1));
    sumi0 = _mm512_dpwssd_epi32(sumi0, b.s[2], _mm512_maddubs_epi16(b.w[2], y2));
    sumi1 = _mm512_dpwssd_epi32(sumi1, b.s[3], _mm512_maddubs_epi16(b.w[3], y3));
    const __m512i sumi512 = _mm512_add_epi32(sumi0, sumi1);
    __m256i sumi = _mm256_add_epi32(_mm512_castsi512_si256(sumi512), _mm512_extracti64x4_epi64(sumi512, 1));
    sumi = _mm256_sub_epi32(sumi, q8sclsub);
    acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), acc);
}

template <int NT>
inline void q6k_gu_direct(const block_q6_K* wg, const block_q6_K* wu, int nb, const void* const* act,
                          float* g_out, float* u_out) {
    __m256 acc_g[NT], acc_u[NT];
    for (int t = 0; t < NT; ++t) { acc_g[t] = _mm256_setzero_ps(); acc_u[t] = _mm256_setzero_ps(); }
    for (int i = 0; i < nb; ++i) {
        Q6KExp bg, bu;
        q6k_decode_blk(wg[i], bg);
        q6k_decode_blk(wu[i], bu);
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float yd = y->d;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m512i y0 = _mm512_loadu_si512((const void*) (y->qs));
            const __m512i y1 = _mm512_loadu_si512((const void*) (y->qs + 64));
            const __m512i y2 = _mm512_loadu_si512((const void*) (y->qs + 128));
            const __m512i y3 = _mm512_loadu_si512((const void*) (y->qs + 192));
            q6k_accum_loaded(bg, yd, q8sums, y0, y1, y2, y3, acc_g[t]);
            q6k_accum_loaded(bu, yd, q8sums, y0, y1, y2, y3, acc_u[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        g_out[t] = hsum_float_8(acc_g[t]);
        u_out[t] = hsum_float_8(acc_u[t]);
    }
}

template <int NT>
inline void q6k_rows_direct(const block_q6_K* w, int nb, const void* const* act, float* out) {
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        Q6KExp b;
        q6k_decode_blk(w[i], b);
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m512i y0 = _mm512_loadu_si512((const void*) (y->qs));
            const __m512i y1 = _mm512_loadu_si512((const void*) (y->qs + 64));
            const __m512i y2 = _mm512_loadu_si512((const void*) (y->qs + 128));
            const __m512i y3 = _mm512_loadu_si512((const void*) (y->qs + 192));
            q6k_accum_loaded(b, y->d, q8sums, y0, y1, y2, y3, acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum_float_8(acc[t]);
}

template <int NT>
inline void q6k_tile(const Q6KExp* e, int nb, const void* const* act, float* res) {
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nb; ++i) {
        const Q6KExp& b = e[i];
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float d = y->d * b.xd;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, b.scales_16), 5);
            const __m512i y0 = _mm512_loadu_si512((const void*) (y->qs));
            const __m512i y1 = _mm512_loadu_si512((const void*) (y->qs + 64));
            const __m512i y2 = _mm512_loadu_si512((const void*) (y->qs + 128));
            const __m512i y3 = _mm512_loadu_si512((const void*) (y->qs + 192));
            __m512i sumi0 = _mm512_dpwssd_epi32(zero, b.s[0], _mm512_maddubs_epi16(b.w[0], y0));
            __m512i sumi1 = _mm512_dpwssd_epi32(zero, b.s[1], _mm512_maddubs_epi16(b.w[1], y1));
            sumi0 = _mm512_dpwssd_epi32(sumi0, b.s[2], _mm512_maddubs_epi16(b.w[2], y2));
            sumi1 = _mm512_dpwssd_epi32(sumi1, b.s[3], _mm512_maddubs_epi16(b.w[3], y3));
            const __m512i sumi512 = _mm512_add_epi32(sumi0, sumi1);
            __m256i sumi = _mm256_add_epi32(_mm512_castsi512_si256(sumi512), _mm512_extracti64x4_epi64(sumi512, 1));
            sumi = _mm256_sub_epi32(sumi, q8sclsub);
            acc[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

inline void q6k_tile_n(int k, const Q6KExp* e, int nb, const void* const* act, float* res) {
    switch (k) {
        case 1: q6k_tile<1>(e, nb, act, res); break;
        case 2: q6k_tile<2>(e, nb, act, res); break;
        case 3: q6k_tile<3>(e, nb, act, res); break;
        case 4: q6k_tile<4>(e, nb, act, res); break;
        case 5: q6k_tile<5>(e, nb, act, res); break;
        default: q6k_tile<6>(e, nb, act, res); break;
    }
}

// ---- Q5_1 x Q8_1: ggml's AVX2 dot per token with the integer lanes from vpdpbusd (256-bit: a block's 32 values are one vector)
struct Q51Exp {
    __m256i qx;
    float dx, xm;
};

inline void q51_expand(const block_q5_1* x, int nb, Q51Exp* e) {
    for (int ib = 0; ib < nb; ++ib) {
        e[ib].dx = half_at(&x[ib], 0);
        e[ib].xm = half_at(&x[ib], 1);
        __m256i qx = bytes_from_nibbles_32(x[ib].qs);
        __m256i bxhi = bytes_from_bits_32(x[ib].qh);
        bxhi = _mm256_and_si256(bxhi, _mm256_set1_epi8(0x10));
        e[ib].qx = _mm256_or_si256(qx, bxhi);
    }
}

template <int NT>
inline void q51_tile(const Q51Exp* e, int nb, const void* const* act, const float* yt, float* res) {
    __m256 acc[NT];
    float summs[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); summs[t] = 0.0f; }
    const __m256i zero = _mm256_setzero_si256();
    for (int ib = 0; ib < nb; ++ib) {
        const __m256 dx = _mm256_set1_ps(e[ib].dx);
        const float xm = e[ib].xm;
        const __m256i qx = e[ib].qx;
        for (int t = 0; t < NT; ++t) {
            const block_q8_1* y = (const block_q8_1*) act[t] + ib;
            const float* yv = yt + 2 * ((size_t) t * (size_t) nb + (size_t) ib);   // d and s of the activation block, converted once a call (q51_prep)
            summs[t] += xm * yv[1];
            const __m256 dy = _mm256_set1_ps(yv[0]);
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256 q = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, qx, qy));
            acc[t] = _mm256_fmadd_ps(q, _mm256_mul_ps(dx, dy), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]) + summs[t];
}

inline void q51_tile_n(int k, const Q51Exp* e, int nb, const void* const* act, const float* yt, float* res) {
    switch (k) {
        case 1: q51_tile<1>(e, nb, act, yt, res); break;
        case 2: q51_tile<2>(e, nb, act, yt, res); break;
        case 3: q51_tile<3>(e, nb, act, yt, res); break;
        case 4: q51_tile<4>(e, nb, act, yt, res); break;
        case 5: q51_tile<5>(e, nb, act, yt, res); break;
        default: q51_tile<6>(e, nb, act, yt, res); break;
    }
}

// ---- Q8_0 x Q8_0
struct Q80Exp {
    __m256i qx, ax;
    float xd;
};

inline void q80_expand(const block_q8_0* x, int nb, Q80Exp* e) {
    for (int ib = 0; ib < nb; ++ib) {
        e[ib].xd = h2f(x[ib].d);
        e[ib].qx = _mm256_loadu_si256((const __m256i*) x[ib].qs);
        e[ib].ax = _mm256_sign_epi8(e[ib].qx, e[ib].qx);
    }
}

template <int NT>
inline void q80_tile(const Q80Exp* e, int nb, const void* const* act, const float* yd, float* res) {
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    const __m256i zero = _mm256_setzero_si256();
    for (int ib = 0; ib < nb; ++ib) {
        const float xd = e[ib].xd;
        const __m256i qx = e[ib].qx, ax = e[ib].ax;
        for (int t = 0; t < NT; ++t) {
            const block_q8_0* y = (const block_q8_0*) act[t] + ib;
            const __m256 d = _mm256_set1_ps(xd * yd[(size_t) t * (size_t) nb + (size_t) ib]);
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256i sy = _mm256_sign_epi8(qy, qx);
            const __m256 q = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, ax, sy));
            acc[t] = _mm256_fmadd_ps(d, q, acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

inline void q80_tile_n(int k, const Q80Exp* e, int nb, const void* const* act, const float* yd, float* res) {
    switch (k) {
        case 1: q80_tile<1>(e, nb, act, yd, res); break;
        case 2: q80_tile<2>(e, nb, act, yd, res); break;
        case 3: q80_tile<3>(e, nb, act, yd, res); break;
        case 4: q80_tile<4>(e, nb, act, yd, res); break;
        case 5: q80_tile<5>(e, nb, act, yd, res); break;
        default: q80_tile<6>(e, nb, act, yd, res); break;
    }
}

template <int NT>
inline void q80_gu_direct(const block_q8_0* wg, const block_q8_0* wu, int nb, const void* const* act,
                          const float* yd, float* g_out, float* u_out) {
    __m256 acc_g[NT], acc_u[NT];
    for (int t = 0; t < NT; ++t) { acc_g[t] = _mm256_setzero_ps(); acc_u[t] = _mm256_setzero_ps(); }
    const __m256i zero = _mm256_setzero_si256();
    for (int ib = 0; ib < nb; ++ib) {
        const float xdg = h2f(wg[ib].d);
        const float xdu = h2f(wu[ib].d);
        const __m256i qxg = _mm256_loadu_si256((const __m256i*) wg[ib].qs);
        const __m256i axg = _mm256_sign_epi8(qxg, qxg);
        const __m256i qxu = _mm256_loadu_si256((const __m256i*) wu[ib].qs);
        const __m256i axu = _mm256_sign_epi8(qxu, qxu);
        for (int t = 0; t < NT; ++t) {
            const block_q8_0* y = (const block_q8_0*) act[t] + ib;
            const float ydf = yd[(size_t) t * (size_t) nb + (size_t) ib];
            const __m256 dg = _mm256_set1_ps(xdg * ydf);
            const __m256 du = _mm256_set1_ps(xdu * ydf);
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256i syg = _mm256_sign_epi8(qy, qxg);
            const __m256i syu = _mm256_sign_epi8(qy, qxu);
            const __m256 qg = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, axg, syg));
            const __m256 qu = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, axu, syu));
            acc_g[t] = _mm256_fmadd_ps(dg, qg, acc_g[t]);
            acc_u[t] = _mm256_fmadd_ps(du, qu, acc_u[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        g_out[t] = hsum_float_8(acc_g[t]);
        u_out[t] = hsum_float_8(acc_u[t]);
    }
}

inline void q80_gu_direct_n(int k, const block_q8_0* wg, const block_q8_0* wu, int nb, const void* const* act,
                            const float* yd, float* g_out, float* u_out) {
    switch (k) {
        case 1: q80_gu_direct<1>(wg, wu, nb, act, yd, g_out, u_out); break;
        case 2: q80_gu_direct<2>(wg, wu, nb, act, yd, g_out, u_out); break;
        case 3: q80_gu_direct<3>(wg, wu, nb, act, yd, g_out, u_out); break;
        case 4: q80_gu_direct<4>(wg, wu, nb, act, yd, g_out, u_out); break;
        case 5: q80_gu_direct<5>(wg, wu, nb, act, yd, g_out, u_out); break;
        default: q80_gu_direct<6>(wg, wu, nb, act, yd, g_out, u_out); break;
    }
}

template <int NT>
inline void q80_rows_direct(const block_q8_0* w, int nb, const void* const* act, const float* yd, float* res) {
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    const __m256i zero = _mm256_setzero_si256();
    for (int ib = 0; ib < nb; ++ib) {
        const float xd = h2f(w[ib].d);
        const __m256i qx = _mm256_loadu_si256((const __m256i*) w[ib].qs);
        const __m256i ax = _mm256_sign_epi8(qx, qx);
        for (int t = 0; t < NT; ++t) {
            const block_q8_0* y = (const block_q8_0*) act[t] + ib;
            const __m256 d = _mm256_set1_ps(xd * yd[(size_t) t * (size_t) nb + (size_t) ib]);
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256i sy = _mm256_sign_epi8(qy, qx);
            const __m256 q = _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(zero, ax, sy));
            acc[t] = _mm256_fmadd_ps(d, q, acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_8(acc[t]);
}

// The part of a Q4_K token's mins term that does not depend on the row: ggml's hadd of a block's 16 bsums (eight 32-value sums), once a call for every token and block (q8s[t * nb + i]),
// not once a row.  A call of up to 8 tokens and 32 blocks keeps them on the stack.
constexpr size_t kQ8sStack = 256;
inline void q8s_prep(const void* const* act, int nt, int nb, __m128i* q8s) {
    for (int t = 0; t < nt; ++t)
        for (int i = 0; i < nb; ++i) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            q8s[(size_t) t * (size_t) nb + (size_t) i] = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
        }
}

// The same for the Q8_1 / Q8_0 activation blocks of the down rows: their fp16 scales (d, and s of Q8_1) as floats, once a call (the conversion is exact: any order gives the bits).
constexpr size_t kYStack = 1024;
inline void q51_prep(const void* const* act, int nt, int nb, float* yt) {
    for (int t = 0; t < nt; ++t)
        for (int ib = 0; ib < nb; ++ib) {
            const block_q8_1* y = (const block_q8_1*) act[t] + ib;
            yt[2 * ((size_t) t * (size_t) nb + (size_t) ib)] = half_at(y, 0);
            yt[2 * ((size_t) t * (size_t) nb + (size_t) ib) + 1] = half_at(y, 1);
        }
}
inline void q80_prep(const void* const* act, int nt, int nb, float* yd) {
    for (int t = 0; t < nt; ++t)
        for (int ib = 0; ib < nb; ++ib) yd[(size_t) t * (size_t) nb + (size_t) ib] = h2f(((const block_q8_0*) act[t] + ib)->d);
}

}  // namespace

// (kq512_supported is native_expert.cpp's, next to kq256_supported: an answer that is only a comparison must not come from a wide-ISA file, #795)

void kq512_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1, bool direct) {
    if (type == 8) {
        const int nb = n / 32;
        if (direct) {
            float yd_stack[kYStack];
            const size_t need = (size_t) nt * (size_t) nb;
            float* yd = need <= kYStack ? yd_stack : (float*) std::malloc(need * sizeof(float));
            q80_prep(act, nt, nb, yd);
            for (int r = r0; r < r1; ++r) {
                const auto* wg = (const block_q8_0*) (blob + (size_t) r * gu_row);
                const auto* wu = (const block_q8_0*) (blob + up_off + (size_t) r * gu_row);
                for (int t0 = 0; t0 < nt; t0 += kTile) {
                    const int k = nt - t0 < kTile ? nt - t0 : kTile;
                    float g[kTile], u[kTile];
                    q80_gu_direct_n(k, wg, wu, nb, act + t0, yd + (size_t) t0 * (size_t) nb, g, u);
                    for (int t = 0; t < k; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
                }
            }
            if (yd != yd_stack) std::free(yd);
            return;
        }
        if (nb > kMaxNb32) {
            kq256_gu_rows(type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
            return;
        }
        Q80Exp eg[kMaxNb32], eu[kMaxNb32];
        float yd_stack[kYStack];
        const size_t need = (size_t) nt * (size_t) nb;
        float* yd = need <= kYStack ? yd_stack : (float*) std::malloc(need * sizeof(float));
        q80_prep(act, nt, nb, yd);
        for (int r = r0; r < r1; ++r) {
            q80_expand((const block_q8_0*) (blob + (size_t) r * gu_row), nb, eg);
            q80_expand((const block_q8_0*) (blob + up_off + (size_t) r * gu_row), nb, eu);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                float g[kTile], u[kTile];
                q80_tile_n(k, eg, nb, act + t0, yd + (size_t) t0 * (size_t) nb, g);
                q80_tile_n(k, eu, nb, act + t0, yd + (size_t) t0 * (size_t) nb, u);
                for (int t = 0; t < k; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
            }
        }
        if (yd != yd_stack) std::free(yd);
        return;
    }
    const int nb = n / QK_K;
    if (type == 12 && (nb <= kMaxNbK || direct)) {
        __m128i q8s_stack[kQ8sStack];
        const size_t need = (size_t) nt * (size_t) nb;
        __m128i* q8s = need <= kQ8sStack ? q8s_stack : (__m128i*) std::malloc(need * sizeof(__m128i));
        q8s_prep(act, nt, nb, q8s);
        if (direct && (nt == 1 || nt == 2)) {
            for (int r = r0; r < r1; ++r) {
                const auto* wg = (const block_q4_K*) (blob + (size_t) r * gu_row);
                const auto* wu = (const block_q4_K*) (blob + up_off + (size_t) r * gu_row);
                float g[2], u[2];
                if (nt == 1) q4k_gu_direct<1>(wg, wu, nb, act, q8s, g, u);
                else q4k_gu_direct<2>(wg, wu, nb, act, q8s, g, u);
                for (int t = 0; t < nt; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
            }
            if (q8s != q8s_stack) std::free(q8s);
            return;
        }
        if (nb > kMaxNbK) {
            if (q8s != q8s_stack) std::free(q8s);
            kq256_gu_rows(type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
            return;
        }
        Q4KExp eg[kMaxNbK], eu[kMaxNbK];
        for (int r = r0; r < r1; ++r) {
            q4k_expand((const block_q4_K*) (blob + (size_t) r * gu_row), nb, eg);
            q4k_expand((const block_q4_K*) (blob + up_off + (size_t) r * gu_row), nb, eu);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                float g[kTile], u[kTile];
                q4k_tile_n(k, eg, nb, act + t0, q8s + (size_t) t0 * (size_t) nb, g);
                q4k_tile_n(k, eu, nb, act + t0, q8s + (size_t) t0 * (size_t) nb, u);
                // native_gu_rows' own SwiGLU expression: the same bits as the per-token path
                for (int t = 0; t < k; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
            }
        }
        if (q8s != q8s_stack) std::free(q8s);
        return;
    }
    if (type == 13) {
        Q5KExp eg_stack[kMaxNbK], eu_stack[kMaxNbK];
        Scratch<Q5KExp> eg_heap, eu_heap;
        Q5KExp* eg = eg_stack;
        Q5KExp* eu = eu_stack;
        if (nb > kMaxNbK) {
            eg_heap.alloc((size_t) nb);
            eu_heap.alloc((size_t) nb);
            eg = eg_heap.data();
            eu = eu_heap.data();
        }
        __m128i q8s_stack[kQ8sStack];
        const size_t need = (size_t) nt * (size_t) nb;
        __m128i* q8s = need <= kQ8sStack ? q8s_stack : (__m128i*) std::malloc(need * sizeof(__m128i));
        q8s_prep(act, nt, nb, q8s);
        for (int r = r0; r < r1; ++r) {
            q5k_expand((const block_q5_K*) (blob + (size_t) r * gu_row), nb, eg);
            q5k_expand((const block_q5_K*) (blob + up_off + (size_t) r * gu_row), nb, eu);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                float g[kTile], u[kTile];
                q5k_tile_n(k, eg, nb, act + t0, q8s + (size_t) t0 * (size_t) nb, g);
                q5k_tile_n(k, eu, nb, act + t0, q8s + (size_t) t0 * (size_t) nb, u);
                for (int t = 0; t < k; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
            }
        }
        if (q8s != q8s_stack) std::free(q8s);
        return;
    }
    if (type == 14) {
        if (direct && (nt == 1 || nt == 2)) {
            for (int r = r0; r < r1; ++r) {
                const auto* wg = (const block_q6_K*) (blob + (size_t) r * gu_row);
                const auto* wu = (const block_q6_K*) (blob + up_off + (size_t) r * gu_row);
                float g[2], u[2];
                if (nt == 1) q6k_gu_direct<1>(wg, wu, nb, act, g, u);
                else q6k_gu_direct<2>(wg, wu, nb, act, g, u);
                for (int t = 0; t < nt; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
            }
            return;
        }
        Q6KExp eg_stack[kMaxNbK], eu_stack[kMaxNbK];
        Scratch<Q6KExp> eg_heap, eu_heap;
        Q6KExp* eg = eg_stack;
        Q6KExp* eu = eu_stack;
        if (nb > kMaxNbK) {
            eg_heap.alloc((size_t) nb);
            eu_heap.alloc((size_t) nb);
            eg = eg_heap.data();
            eu = eu_heap.data();
        }
        for (int r = r0; r < r1; ++r) {
            q6k_expand((const block_q6_K*) (blob + (size_t) r * gu_row), nb, eg);
            q6k_expand((const block_q6_K*) (blob + up_off + (size_t) r * gu_row), nb, eu);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                float g[kTile], u[kTile];
                q6k_tile_n(k, eg, nb, act + t0, g);
                q6k_tile_n(k, eu, nb, act + t0, u);
                for (int t = 0; t < k; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
            }
        }
        return;
    }
    kq256_gu_rows(type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
}

void kq512_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1, bool direct) {
    if (type == 12) {
        const int nb = n / QK_K;
        if (direct && (nt == 1 || nt == 2)) {
            __m128i q8s_stack[kQ8sStack];
            const size_t need = (size_t) nt * (size_t) nb;
            __m128i* q8s = need <= kQ8sStack ? q8s_stack : (__m128i*) std::malloc(need * sizeof(__m128i));
            q8s_prep(act, nt, nb, q8s);
            for (int r = r0; r < r1; ++r) {
                const auto* row = (const block_q4_K*) (w + (size_t) r * row_bytes);
                float s[2];
                if (nt == 1) q4k_rows_direct<1>(row, nb, act, q8s, s);
                else q4k_rows_direct<2>(row, nb, act, q8s, s);
                for (int t = 0; t < nt; ++t) out[t][r] = s[t];
            }
            if (q8s != q8s_stack) std::free(q8s);
            return;
        }
        if (nb > kMaxNbK) { kq256_rows(type, w, row_bytes, n, act, nt, out, r0, r1); return; }
        Q4KExp e[kMaxNbK];
        __m128i q8s_stack[kQ8sStack];
        const size_t need = (size_t) nt * (size_t) nb;
        __m128i* q8s = need <= kQ8sStack ? q8s_stack : (__m128i*) std::malloc(need * sizeof(__m128i));
        q8s_prep(act, nt, nb, q8s);
        for (int r = r0; r < r1; ++r) {
            q4k_expand((const block_q4_K*) (w + (size_t) r * row_bytes), nb, e);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                float s[kTile];
                q4k_tile_n(k, e, nb, act + t0, q8s + (size_t) t0 * (size_t) nb, s);
                for (int t = 0; t < k; ++t) out[t0 + t][r] = s[t];
            }
        }
        if (q8s != q8s_stack) std::free(q8s);
        return;
    }
    if (type == 13) {
        const int nb = n / QK_K;
        Q5KExp e_stack[kMaxNbK];
        Scratch<Q5KExp> e_heap;
        Q5KExp* e = e_stack;
        if (nb > kMaxNbK) {
            e_heap.alloc((size_t) nb);
            e = e_heap.data();
        }
        __m128i q8s_stack[kQ8sStack];
        const size_t need = (size_t) nt * (size_t) nb;
        __m128i* q8s = need <= kQ8sStack ? q8s_stack : (__m128i*) std::malloc(need * sizeof(__m128i));
        q8s_prep(act, nt, nb, q8s);
        for (int r = r0; r < r1; ++r) {
            q5k_expand((const block_q5_K*) (w + (size_t) r * row_bytes), nb, e);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                float s[kTile];
                q5k_tile_n(k, e, nb, act + t0, q8s + (size_t) t0 * (size_t) nb, s);
                for (int t = 0; t < k; ++t) out[t0 + t][r] = s[t];
            }
        }
        if (q8s != q8s_stack) std::free(q8s);
        return;
    }
    if (type == 14) {
        const int nb = n / QK_K;
        if (direct && (nt == 1 || nt == 2)) {
            for (int r = r0; r < r1; ++r) {
                const auto* row = (const block_q6_K*) (w + (size_t) r * row_bytes);
                float s[2];
                if (nt == 1) q6k_rows_direct<1>(row, nb, act, s);
                else q6k_rows_direct<2>(row, nb, act, s);
                for (int t = 0; t < nt; ++t) out[t][r] = s[t];
            }
            return;
        }
        Q6KExp e_stack[kMaxNbK];
        Scratch<Q6KExp> e_heap;
        Q6KExp* e = e_stack;
        if (nb > kMaxNbK) {
            e_heap.alloc((size_t) nb);
            e = e_heap.data();
        }
        for (int r = r0; r < r1; ++r) {
            q6k_expand((const block_q6_K*) (w + (size_t) r * row_bytes), nb, e);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                float s[kTile];
                q6k_tile_n(k, e, nb, act + t0, s);
                for (int t = 0; t < k; ++t) out[t0 + t][r] = s[t];
            }
        }
        return;
    }
    const int nb = n / 32;
    if (type == 8 && direct && (nt == 1 || nt == 2)) {
        float yd_stack[kYStack];
        const size_t need = (size_t) nt * (size_t) nb;
        float* yd = need <= kYStack ? yd_stack : (float*) std::malloc(need * sizeof(float));
        q80_prep(act, nt, nb, yd);
        for (int r = r0; r < r1; ++r) {
            const auto* row = (const block_q8_0*) (w + (size_t) r * row_bytes);
            float s[2];
            if (nt == 1) q80_rows_direct<1>(row, nb, act, yd, s);
            else q80_rows_direct<2>(row, nb, act, yd, s);
            for (int t = 0; t < nt; ++t) out[t][r] = s[t];
        }
        if (yd != yd_stack) std::free(yd);
        return;
    }
    if ((type != 7 && type != 8) || nb > kMaxNb32) {
        kq256_rows(type, w, row_bytes, n, act, nt, out, r0, r1);
        return;
    }
    if (type == 7) {
        Q51Exp e[kMaxNb32];
        float yt_stack[kYStack];
        const size_t need = 2 * (size_t) nt * (size_t) nb;
        float* yt = need <= kYStack ? yt_stack : (float*) std::malloc(need * sizeof(float));
        q51_prep(act, nt, nb, yt);
        for (int r = r0; r < r1; ++r) {
            q51_expand((const block_q5_1*) (w + (size_t) r * row_bytes), nb, e);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                float s[kTile];
                q51_tile_n(k, e, nb, act + t0, yt + 2 * (size_t) t0 * (size_t) nb, s);
                for (int t = 0; t < k; ++t) out[t0 + t][r] = s[t];
            }
        }
        if (yt != yt_stack) std::free(yt);
    } else {
        Q80Exp e[kMaxNb32];
        float yd_stack[kYStack];
        const size_t need = (size_t) nt * (size_t) nb;
        float* yd = need <= kYStack ? yd_stack : (float*) std::malloc(need * sizeof(float));
        q80_prep(act, nt, nb, yd);
        for (int r = r0; r < r1; ++r) {
            q80_expand((const block_q8_0*) (w + (size_t) r * row_bytes), nb, e);
            for (int t0 = 0; t0 < nt; t0 += kTile) {
                const int k = nt - t0 < kTile ? nt - t0 : kTile;
                float s[kTile];
                q80_tile_n(k, e, nb, act + t0, yd + (size_t) t0 * (size_t) nb, s);
                for (int t = 0; t < k; ++t) out[t0 + t][r] = s[t];
            }
        }
        if (yd != yd_stack) std::free(yd);
    }
}

namespace {

constexpr int kI8Tile = 8;
constexpr int kI8MaxStackSb = 128;   // up to 4096 floats along K on stack

inline void q8_1_block_sums(const uint8_t* qs_bytes, int& sum0, int& sum1) noexcept {
    const __m256i v = _mm256_loadu_si256((const __m256i*) qs_bytes);
    const __m256i p16 = _mm256_maddubs_epi16(_mm256_set1_epi8(1), v);
    const __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    const __m128i lo = _mm256_castsi256_si128(p32);
    const __m128i hi = _mm256_extracti128_si256(p32, 1);
    auto hsum4 = [](__m128i x) noexcept {
        x = _mm_add_epi32(x, _mm_srli_si128(x, 8));
        x = _mm_add_epi32(x, _mm_srli_si128(x, 4));
        return _mm_cvtsi128_si32(x);
    };
    sum0 = hsum4(lo);
    sum1 = hsum4(hi);
}

template <typename Ptr>
inline void i8_prep_act(int type, const Ptr* act_q8_1, int nt, int n_sb, float* ax, float* sb_sums,
                        int32_t* sum0_all, int32_t* sum1_all) noexcept {
    const bool need_sum = (type == 8 || type == 12 || type == 13 || type == 14);
    for (int t = 0; t < nt; ++t) {
        const uint8_t* a = (const uint8_t*) act_q8_1[t];
        for (int sb = 0; sb < n_sb; ++sb) {
            const uint8_t* blk = a + (size_t) sb * 36;
            float d_ax = 0.0f;
            std::memcpy(&d_ax, blk, 4);
            const size_t idx = (size_t) t * (size_t) n_sb + (size_t) sb;
            ax[idx] = d_ax;
            if (need_sum) {
                int s0 = 0, s1 = 0;
                q8_1_block_sums(blk + 4, s0, s1);
                sum0_all[idx] = s0;
                sum1_all[idx] = s1;
                sb_sums[idx] = d_ax * (float) (s0 + s1);
            }
        }
    }
}

template <int T>
inline void i8_unpack_16rows(const uint8_t* w_base, size_t row_bytes, int r0, int count, int sb,
                             uint32_t (&wcols)[8][16], float (&wbase)[16], int32_t (&wm0)[16],
                             int32_t (&wm1)[16], float (&wminv)[16]) noexcept {
    const int bi = sb >> 3;
    const int ib = sb & 7;
    for (int i = 0; i < count; ++i) {
        const uint8_t* row = w_base + (size_t) (r0 + i) * row_bytes;
        if constexpr (T == 8) {
            const uint8_t* blk = row + (size_t) sb * 34;
            wbase[i] = half_at(blk, 0);
            for (int j = 0; j < 8; ++j) {
                uint32_t dw = 0;
                std::memcpy(&dw, blk + 2 + 4 * j, 4);
                wcols[j][i] = dw ^ 0x80808080u;
            }
        } else if constexpr (T == 12 || T == 13) {
            constexpr size_t BB = T == 12 ? sizeof(block_q4_K) : sizeof(block_q5_K);
            const uint8_t* blk = row + (size_t) bi * BB;
            wbase[i] = half_at(blk, 0);
            const uint8_t* sc_ptr = blk + 4;
            uint32_t sc = 0, m = 0;
            if (ib < 4) {
                sc = sc_ptr[ib] & 63u;
                m = sc_ptr[ib + 4] & 63u;
            } else {
                sc = (sc_ptr[ib + 4] & 15u) | ((sc_ptr[ib - 4] >> 6) << 4);
                m = (sc_ptr[ib + 4] >> 4) | ((sc_ptr[ib] >> 6) << 4);
            }
            wm0[i] = (int32_t) sc;
            wminv[i] = -half_at(blk, 1) * (float) m;
            const uint8_t* qs = blk + (T == 12 ? 16 : 48) + 32 * (ib >> 1);
            const int nshift = 4 * (ib & 1);
            if constexpr (T == 12) {
                for (int j = 0; j < 8; ++j) {
                    uint32_t dw = 0;
                    std::memcpy(&dw, qs + 4 * j, 4);
                    wcols[j][i] = (dw >> nshift) & 0x0F0F0F0Fu;
                }
            } else {
                const uint8_t* qh = blk + 16;
                for (int j = 0; j < 8; ++j) {
                    uint32_t dw = 0, qhdw = 0;
                    std::memcpy(&dw, qs + 4 * j, 4);
                    std::memcpy(&qhdw, qh + 4 * j, 4);
                    wcols[j][i] = ((dw >> nshift) & 0x0F0F0F0Fu) | (((qhdw >> ib) & 0x01010101u) << 4);
                }
            }
        } else if constexpr (T == 14) {
            const block_q6_K* blk = (const block_q6_K*) row + bi;
            const int h = ib >> 2, k4 = ib & 3;
            wbase[i] = h2f(blk->d);
            wm0[i] = (int32_t) blk->scales[2 * ib];
            wm1[i] = (int32_t) blk->scales[2 * ib + 1];
            const uint8_t* ql = blk->ql + 64 * h + 32 * (k4 & 1);
            const uint8_t* qh = blk->qh + 32 * h;
            const int lshift = 4 * (k4 >> 1);
            const int hshift = 2 * k4;
            for (int j = 0; j < 8; ++j) {
                uint32_t qldw = 0, qhdw = 0;
                std::memcpy(&qldw, ql + 4 * j, 4);
                std::memcpy(&qhdw, qh + 4 * j, 4);
                const uint32_t lo = (qldw >> lshift) & 0x0F0F0F0Fu;
                const uint32_t hi = ((qhdw >> hshift) & 0x03030303u) << 4;
                wcols[j][i] = (lo | hi) + 0x60606060u;   // (v - 32) + 128 == v + 96 for exact dpbusd
            }
        }
    }
    for (int i = count; i < 16; ++i) {
        wbase[i] = 0.0f;
        wm0[i] = 0;
        wm1[i] = 0;
        wminv[i] = 0.0f;
        for (int j = 0; j < 8; ++j) wcols[j][i] = 0u;
    }
}

template <int T>
inline void i8_proj_step_sb(const __m512i w0, const __m512i w1, const __m512i w2, const __m512i w3,
                            const __m512i w4, const __m512i w5, const __m512i w6, const __m512i w7,
                            const __m512 base_v, const __m512i m0_v, const __m512i m1_v, const __m512 minv_v,
                            const uint8_t* aq, float ax_v, float sb_sum_v, int32_t sum0_v, int32_t sum1_v,
                            __m512& acc) noexcept {
    int32_t adw[8];
    std::memcpy(adw, aq, 32);
    const __m512 scale = _mm512_mul_ps(base_v, _mm512_set1_ps(ax_v));

    if constexpr (T == 8) {
        __m512i s = _mm512_setzero_si512();
        s = _mm512_dpbusd_epi32(s, w0, _mm512_set1_epi32(adw[0]));
        s = _mm512_dpbusd_epi32(s, w1, _mm512_set1_epi32(adw[1]));
        s = _mm512_dpbusd_epi32(s, w2, _mm512_set1_epi32(adw[2]));
        s = _mm512_dpbusd_epi32(s, w3, _mm512_set1_epi32(adw[3]));
        s = _mm512_dpbusd_epi32(s, w4, _mm512_set1_epi32(adw[4]));
        s = _mm512_dpbusd_epi32(s, w5, _mm512_set1_epi32(adw[5]));
        s = _mm512_dpbusd_epi32(s, w6, _mm512_set1_epi32(adw[6]));
        s = _mm512_dpbusd_epi32(s, w7, _mm512_set1_epi32(adw[7]));
        s = _mm512_sub_epi32(s, _mm512_set1_epi32((sum0_v + sum1_v) << 7));
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s), scale, acc);
    } else if constexpr (T == 12 || T == 13) {
        __m512i s = _mm512_setzero_si512();
        s = _mm512_dpbusd_epi32(s, w0, _mm512_set1_epi32(adw[0]));
        s = _mm512_dpbusd_epi32(s, w1, _mm512_set1_epi32(adw[1]));
        s = _mm512_dpbusd_epi32(s, w2, _mm512_set1_epi32(adw[2]));
        s = _mm512_dpbusd_epi32(s, w3, _mm512_set1_epi32(adw[3]));
        s = _mm512_dpbusd_epi32(s, w4, _mm512_set1_epi32(adw[4]));
        s = _mm512_dpbusd_epi32(s, w5, _mm512_set1_epi32(adw[5]));
        s = _mm512_dpbusd_epi32(s, w6, _mm512_set1_epi32(adw[6]));
        s = _mm512_dpbusd_epi32(s, w7, _mm512_set1_epi32(adw[7]));
        const __m512i tvec = _mm512_mullo_epi32(s, m0_v);
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(tvec), scale, acc);
        acc = _mm512_fmadd_ps(minv_v, _mm512_set1_ps(sb_sum_v), acc);
    } else if constexpr (T == 14) {
        __m512i s0 = _mm512_setzero_si512();
        s0 = _mm512_dpbusd_epi32(s0, w0, _mm512_set1_epi32(adw[0]));
        s0 = _mm512_dpbusd_epi32(s0, w1, _mm512_set1_epi32(adw[1]));
        s0 = _mm512_dpbusd_epi32(s0, w2, _mm512_set1_epi32(adw[2]));
        s0 = _mm512_dpbusd_epi32(s0, w3, _mm512_set1_epi32(adw[3]));
        s0 = _mm512_sub_epi32(s0, _mm512_set1_epi32(sum0_v << 7));
        __m512i s1 = _mm512_setzero_si512();
        s1 = _mm512_dpbusd_epi32(s1, w4, _mm512_set1_epi32(adw[4]));
        s1 = _mm512_dpbusd_epi32(s1, w5, _mm512_set1_epi32(adw[5]));
        s1 = _mm512_dpbusd_epi32(s1, w6, _mm512_set1_epi32(adw[6]));
        s1 = _mm512_dpbusd_epi32(s1, w7, _mm512_set1_epi32(adw[7]));
        s1 = _mm512_sub_epi32(s1, _mm512_set1_epi32(sum1_v << 7));
        const __m512i tvec = _mm512_add_epi32(_mm512_mullo_epi32(s1, m1_v), _mm512_mullo_epi32(s0, m0_v));
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(tvec), scale, acc);
    }
}

template <int T>
inline void i8_proj_16rows_tile(const uint8_t* w_base, size_t row_bytes, int r0, int count, int n_sb,
                                const void* const* act_q8_1, int nt, const float* ax, const float* sb_sums,
                                const int32_t* sum0_all, const int32_t* sum1_all, float (&out_rows)[kI8Tile][16]) noexcept {
    __m512 acc[kI8Tile];
    for (int t = 0; t < nt; ++t) acc[t] = _mm512_setzero_ps();

    alignas(64) uint32_t wcols[8][16];
    alignas(64) float wbase[16];
    alignas(64) int32_t wm0[16];
    alignas(64) int32_t wm1[16];
    alignas(64) float wminv[16];

    for (int sb = 0; sb < n_sb; ++sb) {
        i8_unpack_16rows<T>(w_base, row_bytes, r0, count, sb, wcols, wbase, wm0, wm1, wminv);
        const __m512i w0 = _mm512_load_si512((const __m512i*) wcols[0]);
        const __m512i w1 = _mm512_load_si512((const __m512i*) wcols[1]);
        const __m512i w2 = _mm512_load_si512((const __m512i*) wcols[2]);
        const __m512i w3 = _mm512_load_si512((const __m512i*) wcols[3]);
        const __m512i w4 = _mm512_load_si512((const __m512i*) wcols[4]);
        const __m512i w5 = _mm512_load_si512((const __m512i*) wcols[5]);
        const __m512i w6 = _mm512_load_si512((const __m512i*) wcols[6]);
        const __m512i w7 = _mm512_load_si512((const __m512i*) wcols[7]);
        const __m512 base_v = _mm512_load_ps(wbase);
        const __m512i m0_v = (T == 12 || T == 13 || T == 14) ? _mm512_load_si512((const __m512i*) wm0) : _mm512_setzero_si512();
        const __m512i m1_v = (T == 14) ? _mm512_load_si512((const __m512i*) wm1) : _mm512_setzero_si512();
        const __m512 minv_v = (T == 12 || T == 13) ? _mm512_load_ps(wminv) : _mm512_setzero_ps();

        for (int t = 0; t < nt; ++t) {
            const size_t idx = (size_t) t * (size_t) n_sb + (size_t) sb;
            const uint8_t* aq = (const uint8_t*) act_q8_1[t] + (size_t) sb * 36 + 4;
            i8_proj_step_sb<T>(w0, w1, w2, w3, w4, w5, w6, w7, base_v, m0_v, m1_v, minv_v,
                               aq, ax[idx], sb_sums[idx], sum0_all[idx], sum1_all[idx], acc[t]);
        }
    }
    alignas(64) float tmp[16];
    for (int t = 0; t < nt; ++t) {
        _mm512_store_ps(tmp, acc[t]);
        for (int i = 0; i < count; ++i) out_rows[t][i] = tmp[i];
    }
}

constexpr int kWideSbTile = 32;   // 32 subblocks x 16 rows = 16 KiB weights + <= 6 KiB scales (fits inside Zen 5 48 KiB L1-D)
constexpr int kWideStackTok = 96;

template <int T, typename WriteOut>
inline void i8_proj_16rows_wide_impl(const uint8_t* w_base, size_t row_bytes, int r0, int count, int n_sb,
                                     const uint8_t* const* act_q8_1, int nt, const float* ax, const float* sb_sums,
                                     const int32_t* sum0_all, const int32_t* sum1_all, float* acc_buf,
                                     WriteOut&& write_out) noexcept {
    alignas(64) uint32_t wcols[kWideSbTile][8][16];
    alignas(64) float wbase[kWideSbTile][16];
    alignas(64) int32_t wm0[kWideSbTile][16];
    alignas(64) int32_t wm1[kWideSbTile][16];
    alignas(64) float wminv[kWideSbTile][16];

    for (int sb0 = 0; sb0 < n_sb; sb0 += kWideSbTile) {
        const int sb1 = imin(n_sb, sb0 + kWideSbTile);
        const int sb_cnt = sb1 - sb0;
        for (int s = 0; s < sb_cnt; ++s) {
            i8_unpack_16rows<T>(w_base, row_bytes, r0, count, sb0 + s,
                                wcols[s], wbase[s], wm0[s], wm1[s], wminv[s]);
        }
        const bool first_sb = (sb0 == 0);
        const bool last_sb = (sb1 == n_sb);
        for (int t0 = 0; t0 < nt; t0 += kI8Tile) {
            const int k = imin(kI8Tile, nt - t0);
            __m512 acc[kI8Tile];
            if (first_sb) {
                for (int t = 0; t < k; ++t) acc[t] = _mm512_setzero_ps();
            } else {
                for (int t = 0; t < k; ++t) acc[t] = _mm512_load_ps(acc_buf + (size_t) (t0 + t) * 16);
            }
            for (int s = 0; s < sb_cnt; ++s) {
                const int sb = sb0 + s;
                const __m512i w0 = _mm512_load_si512((const __m512i*) wcols[s][0]);
                const __m512i w1 = _mm512_load_si512((const __m512i*) wcols[s][1]);
                const __m512i w2 = _mm512_load_si512((const __m512i*) wcols[s][2]);
                const __m512i w3 = _mm512_load_si512((const __m512i*) wcols[s][3]);
                const __m512i w4 = _mm512_load_si512((const __m512i*) wcols[s][4]);
                const __m512i w5 = _mm512_load_si512((const __m512i*) wcols[s][5]);
                const __m512i w6 = _mm512_load_si512((const __m512i*) wcols[s][6]);
                const __m512i w7 = _mm512_load_si512((const __m512i*) wcols[s][7]);
                const __m512 base_v = _mm512_load_ps(wbase[s]);
                const __m512i m0_v = (T == 12 || T == 13 || T == 14) ? _mm512_load_si512((const __m512i*) wm0[s]) : _mm512_setzero_si512();
                const __m512i m1_v = (T == 14) ? _mm512_load_si512((const __m512i*) wm1[s]) : _mm512_setzero_si512();
                const __m512 minv_v = (T == 12 || T == 13) ? _mm512_load_ps(wminv[s]) : _mm512_setzero_ps();
                for (int t = 0; t < k; ++t) {
                    const size_t idx = (size_t) (t0 + t) * (size_t) n_sb + (size_t) sb;
                    const uint8_t* aq = act_q8_1[t0 + t] + (size_t) sb * 36 + 4;
                    i8_proj_step_sb<T>(w0, w1, w2, w3, w4, w5, w6, w7, base_v, m0_v, m1_v, minv_v,
                                       aq, ax[idx], sb_sums[idx], sum0_all[idx], sum1_all[idx], acc[t]);
                }
            }
            if (!last_sb) {
                for (int t = 0; t < k; ++t) _mm512_store_ps(acc_buf + (size_t) (t0 + t) * 16, acc[t]);
            } else {
                alignas(64) float tmp[16];
                for (int t = 0; t < k; ++t) {
                    _mm512_store_ps(tmp, acc[t]);
                    write_out(t0 + t, tmp, count);
                }
            }
        }
    }
}

template <typename WriteOut>
inline void i8_proj_16rows_wide(int type, const uint8_t* w_base, size_t row_bytes, int r0, int count, int n_sb,
                                const uint8_t* const* act_q8_1, int nt, const float* ax, const float* sb_sums,
                                const int32_t* sum0_all, const int32_t* sum1_all, float* acc_buf,
                                WriteOut&& write_out) noexcept {
    switch (type) {
        case 8:  i8_proj_16rows_wide_impl<8>(w_base, row_bytes, r0, count, n_sb, act_q8_1, nt, ax, sb_sums, sum0_all, sum1_all, acc_buf, write_out); break;
        case 12: i8_proj_16rows_wide_impl<12>(w_base, row_bytes, r0, count, n_sb, act_q8_1, nt, ax, sb_sums, sum0_all, sum1_all, acc_buf, write_out); break;
        case 13: i8_proj_16rows_wide_impl<13>(w_base, row_bytes, r0, count, n_sb, act_q8_1, nt, ax, sb_sums, sum0_all, sum1_all, acc_buf, write_out); break;
        case 14: i8_proj_16rows_wide_impl<14>(w_base, row_bytes, r0, count, n_sb, act_q8_1, nt, ax, sb_sums, sum0_all, sum1_all, acc_buf, write_out); break;
        default: break;
    }
}

template <int T>
inline void i8_proj_dispatch(const uint8_t* w_base, size_t row_bytes, int r0, int count, int n_sb,
                             const void* const* act_q8_1, int nt, const float* ax, const float* sb_sums,
                             const int32_t* sum0_all, const int32_t* sum1_all, float (&out_rows)[kI8Tile][16]) noexcept {
    i8_proj_16rows_tile<T>(w_base, row_bytes, r0, count, n_sb, act_q8_1, nt, ax, sb_sums, sum0_all, sum1_all, out_rows);
}

inline void i8_proj_16rows(int type, const uint8_t* w_base, size_t row_bytes, int r0, int count, int n_sb,
                           const void* const* act_q8_1, int nt, const float* ax, const float* sb_sums,
                           const int32_t* sum0_all, const int32_t* sum1_all, float (&out_rows)[kI8Tile][16]) noexcept {
    switch (type) {
        case 8:  i8_proj_dispatch<8>(w_base, row_bytes, r0, count, n_sb, act_q8_1, nt, ax, sb_sums, sum0_all, sum1_all, out_rows); break;
        case 12: i8_proj_dispatch<12>(w_base, row_bytes, r0, count, n_sb, act_q8_1, nt, ax, sb_sums, sum0_all, sum1_all, out_rows); break;
        case 13: i8_proj_dispatch<13>(w_base, row_bytes, r0, count, n_sb, act_q8_1, nt, ax, sb_sums, sum0_all, sum1_all, out_rows); break;
        case 14: i8_proj_dispatch<14>(w_base, row_bytes, r0, count, n_sb, act_q8_1, nt, ax, sb_sums, sum0_all, sum1_all, out_rows); break;
        default: break;
    }
}

}  // namespace

void i8_cpu_avx512_quantize(const float* x, void* dst_q8_1, int K) {
    const int n_sb = K / 32;
    const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    uint8_t* dst = (uint8_t*) dst_q8_1;
    for (int sb = 0; sb < n_sb; ++sb) {
        const float* xp = x + (size_t) sb * 32;
        uint8_t* dp = dst + (size_t) sb * 36;
        const __m512 v0 = _mm512_and_ps(_mm512_loadu_ps(xp), abs_mask);
        const __m512 v1 = _mm512_and_ps(_mm512_loadu_ps(xp + 16), abs_mask);
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(v0, v1));
        if (amax == 0.0f) {
            std::memset(dp, 0, 36);
        } else {
            const float d_inv = 127.0f / amax;
            const float d_f32 = 1.0f / d_inv;
            std::memcpy(dp, &d_f32, 4);
            int8_t* qs = (int8_t*) dp + 4;
            for (int k = 0; k < 32; ++k) qs[k] = (int8_t) std::roundf(xp[k] * d_inv);
        }
    }
}

// (i8_cpu_avx512_supported is native_expert.cpp's: a probe every CPU may run must not come from a wide-ISA file, #795)

void i8_cpu_avx512_expert(int gu_type, int d_type, int n_embd, int n_ff, const uint8_t* blob, size_t gu_row, size_t up_off,
                          size_t down_off, size_t d_row, const void* const* act_q8_1, int nt, float* const* out) {
    if (nt <= 0) return;
    const int n_sb_gu = n_embd / 32;
    const int n_sb_d = n_ff / 32;
    const size_t hq_bytes = (size_t) n_sb_d * 36;

    float ax_stack[kI8Tile * kI8MaxStackSb], sb_stack[kI8Tile * kI8MaxStackSb];
    int32_t s0_stack[kI8Tile * kI8MaxStackSb], s1_stack[kI8Tile * kI8MaxStackSb];
    Scratch<float> ax_heap, sb_heap;
    Scratch<int32_t> s0_heap, s1_heap;
    const int max_sb = n_sb_gu > n_sb_d ? n_sb_gu : n_sb_d;
    float* ax = ax_stack;
    float* sb_sums = sb_stack;
    int32_t* sum0_all = s0_stack;
    int32_t* sum1_all = s1_stack;
    if (max_sb > kI8MaxStackSb) {
        const size_t need = (size_t) kI8Tile * (size_t) max_sb;
        ax_heap.alloc(need);
        sb_heap.alloc(need);
        s0_heap.alloc(need);
        s1_heap.alloc(need);
        ax = ax_heap.data();
        sb_sums = sb_heap.data();
        sum0_all = s0_heap.data();
        sum1_all = s1_heap.data();
    }

    uint8_t hq_stack[kI8Tile * 2304];   // up to n_ff = 2048 (64 * 36 = 2304 B per token)
    Scratch<uint8_t> hq_heap;
    uint8_t* hq_buf = hq_stack;
    if (hq_bytes > 2304) {
        hq_heap.alloc((size_t) kI8Tile * hq_bytes);
        hq_buf = hq_heap.data();
    }

    const uint8_t* gate_w = blob;
    const uint8_t* up_w = blob + up_off;
    const uint8_t* down_w = blob + down_off;

    for (int t0 = 0; t0 < nt; t0 += kI8Tile) {
        const int k = nt - t0 < kI8Tile ? nt - t0 : kI8Tile;
        const void* const* act_tile = act_q8_1 + t0;
        i8_prep_act(gu_type, act_tile, k, n_sb_gu, ax, sb_sums, sum0_all, sum1_all);

        for (int f0 = 0; f0 < n_ff; f0 += 32) {
            const int c0 = n_ff - f0 < 16 ? n_ff - f0 : 16;
            const int c1 = n_ff - (f0 + 16) > 0 ? (n_ff - (f0 + 16) < 16 ? n_ff - (f0 + 16) : 16) : 0;
            float g0[kI8Tile][16], u0[kI8Tile][16], g1[kI8Tile][16], u1[kI8Tile][16];
            i8_proj_16rows(gu_type, gate_w, gu_row, f0, c0, n_sb_gu, act_tile, k, ax, sb_sums, sum0_all, sum1_all, g0);
            i8_proj_16rows(gu_type, up_w, gu_row, f0, c0, n_sb_gu, act_tile, k, ax, sb_sums, sum0_all, sum1_all, u0);
            if (c1 > 0) {
                i8_proj_16rows(gu_type, gate_w, gu_row, f0 + 16, c1, n_sb_gu, act_tile, k, ax, sb_sums, sum0_all, sum1_all, g1);
                i8_proj_16rows(gu_type, up_w, gu_row, f0 + 16, c1, n_sb_gu, act_tile, k, ax, sb_sums, sum0_all, sum1_all, u1);
            }
            const int blk = f0 / 32;
            for (int t = 0; t < k; ++t) {
                float hblk[32] = {};
                for (int i = 0; i < c0; ++i) {
                    const float g = g0[t][i];
                    hblk[i] = (g / (1.0f + std::exp(-g))) * u0[t][i];
                }
                for (int i = 0; i < c1; ++i) {
                    const float g = g1[t][i];
                    hblk[16 + i] = (g / (1.0f + std::exp(-g))) * u1[t][i];
                }
                i8_cpu_avx512_quantize(hblk, hq_buf + (size_t) t * hq_bytes + (size_t) blk * 36, 32);
            }
        }

        const void* hq_ptrs[kI8Tile];
        for (int t = 0; t < k; ++t) hq_ptrs[t] = hq_buf + (size_t) t * hq_bytes;
        i8_prep_act(d_type, hq_ptrs, k, n_sb_d, ax, sb_sums, sum0_all, sum1_all);

        for (int r0 = 0; r0 < n_embd; r0 += 16) {
            const int cnt = n_embd - r0 < 16 ? n_embd - r0 : 16;
            float d_rows[kI8Tile][16];
            i8_proj_16rows(d_type, down_w, d_row, r0, cnt, n_sb_d, hq_ptrs, k, ax, sb_sums, sum0_all, sum1_all, d_rows);
            for (int t = 0; t < k; ++t) {
                std::memcpy(out[t0 + t] + r0, d_rows[t], (size_t) cnt * sizeof(float));
            }
        }
    }
}

void i8_cpu_avx512_expert_wide(int gu_type, int d_type, int n_embd, int n_ff, const uint8_t* blob, size_t gu_row, size_t up_off,
                               size_t down_off, size_t d_row, const uint8_t* const* act_ptrs, int nt, float* const* out_ptrs) {
    if (nt <= 0) return;
    if (nt <= kI8Tile) {
        i8_cpu_avx512_expert(gu_type, d_type, n_embd, n_ff, blob, gu_row, up_off, down_off, d_row,
                             (const void* const*) act_ptrs, nt, out_ptrs);
        return;
    }
    const int n_sb_gu = n_embd / 32;
    const int n_sb_d = n_ff / 32;
    const size_t hq_bytes = (size_t) n_sb_d * 36;
    const int max_sb = n_sb_gu > n_sb_d ? n_sb_gu : n_sb_d;

    const size_t need_prep = (size_t) nt * (size_t) max_sb;
    Scratch<float> ax(need_prep), sb_sums(need_prep);
    Scratch<int32_t> sum0_all(need_prep), sum1_all(need_prep);

    alignas(64) float acc_stack[kWideStackTok * 16];
    Scratch<float> acc_heap;
    float* acc_buf = acc_stack;
    if (nt > kWideStackTok) {
        acc_heap.alloc((size_t) nt * 16);
        acc_buf = acc_heap.data();
    }

    float g0_stack[kWideStackTok * 16], u0_stack[kWideStackTok * 16];
    float g1_stack[kWideStackTok * 16], u1_stack[kWideStackTok * 16];
    Scratch<float> g0_heap, u0_heap, g1_heap, u1_heap;
    float* g0_buf = g0_stack;
    float* u0_buf = u0_stack;
    float* g1_buf = g1_stack;
    float* u1_buf = u1_stack;
    if (nt > kWideStackTok) {
        const size_t fg = (size_t) nt * 16;
        g0_heap.alloc(fg); u0_heap.alloc(fg); g1_heap.alloc(fg); u1_heap.alloc(fg);
        g0_buf = g0_heap.data(); u0_buf = u0_heap.data(); g1_buf = g1_heap.data(); u1_buf = u1_heap.data();
    }

    Scratch<uint8_t> hq_buf((size_t) nt * hq_bytes);
    Scratch<const uint8_t*> hq_ptrs((size_t) nt);
    for (int t = 0; t < nt; ++t) hq_ptrs.p[(size_t) t] = hq_buf.data() + (size_t) t * hq_bytes;

    const uint8_t* gate_w = blob;
    const uint8_t* up_w = blob + up_off;
    const uint8_t* down_w = blob + down_off;

    i8_prep_act(gu_type, act_ptrs, nt, n_sb_gu, ax.data(), sb_sums.data(), sum0_all.data(), sum1_all.data());

    for (int f0 = 0; f0 < n_ff; f0 += 32) {
        const int c0 = imin(16, n_ff - f0);
        const int c1 = imax(0, imin(16, n_ff - (f0 + 16)));
        i8_proj_16rows_wide(gu_type, gate_w, gu_row, f0, c0, n_sb_gu, act_ptrs, nt,
                            ax.data(), sb_sums.data(), sum0_all.data(), sum1_all.data(), acc_buf,
                            [&](int t, const float* vals, int cnt) noexcept {
                                std::memcpy(g0_buf + (size_t) t * 16, vals, (size_t) cnt * sizeof(float));
                            });
        i8_proj_16rows_wide(gu_type, up_w, gu_row, f0, c0, n_sb_gu, act_ptrs, nt,
                            ax.data(), sb_sums.data(), sum0_all.data(), sum1_all.data(), acc_buf,
                            [&](int t, const float* vals, int cnt) noexcept {
                                std::memcpy(u0_buf + (size_t) t * 16, vals, (size_t) cnt * sizeof(float));
                            });
        if (c1 > 0) {
            i8_proj_16rows_wide(gu_type, gate_w, gu_row, f0 + 16, c1, n_sb_gu, act_ptrs, nt,
                                ax.data(), sb_sums.data(), sum0_all.data(), sum1_all.data(), acc_buf,
                                [&](int t, const float* vals, int cnt) noexcept {
                                    std::memcpy(g1_buf + (size_t) t * 16, vals, (size_t) cnt * sizeof(float));
                                });
            i8_proj_16rows_wide(gu_type, up_w, gu_row, f0 + 16, c1, n_sb_gu, act_ptrs, nt,
                                ax.data(), sb_sums.data(), sum0_all.data(), sum1_all.data(), acc_buf,
                                [&](int t, const float* vals, int cnt) noexcept {
                                    std::memcpy(u1_buf + (size_t) t * 16, vals, (size_t) cnt * sizeof(float));
                                });
        }
        const int blk = f0 / 32;
        for (int t = 0; t < nt; ++t) {
            float hblk[32] = {};
            const float* g0p = g0_buf + (size_t) t * 16;
            const float* u0p = u0_buf + (size_t) t * 16;
            for (int i = 0; i < c0; ++i) {
                const float g = g0p[i];
                hblk[i] = (g / (1.0f + std::exp(-g))) * u0p[i];
            }
            if (c1 > 0) {
                const float* g1p = g1_buf + (size_t) t * 16;
                const float* u1p = u1_buf + (size_t) t * 16;
                for (int i = 0; i < c1; ++i) {
                    const float g = g1p[i];
                    hblk[16 + i] = (g / (1.0f + std::exp(-g))) * u1p[i];
                }
            }
            i8_cpu_avx512_quantize(hblk, hq_buf.data() + (size_t) t * hq_bytes + (size_t) blk * 36, 32);
        }
    }

    i8_prep_act(d_type, hq_ptrs.data(), nt, n_sb_d, ax.data(), sb_sums.data(), sum0_all.data(), sum1_all.data());
    for (int r0 = 0; r0 < n_embd; r0 += 16) {
        const int cnt = imin(16, n_embd - r0);
        i8_proj_16rows_wide(d_type, down_w, d_row, r0, cnt, n_sb_d, hq_ptrs.data(), nt,
                            ax.data(), sb_sums.data(), sum0_all.data(), sum1_all.data(), acc_buf,
                            [&](int t, const float* vals, int nout) noexcept {
                                std::memcpy(out_ptrs[t] + r0, vals, (size_t) nout * sizeof(float));
                            });
    }
}

}  // namespace strata::kernels::cpu
