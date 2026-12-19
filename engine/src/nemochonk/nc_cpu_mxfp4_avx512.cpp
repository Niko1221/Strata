// engine/src/nemochonk/nc_cpu_mxfp4_avx512.cpp - Isolated AVX-512 F/BW/VL/DQ + VNNI translation unit for
// K-quant CPU expert rows (Q4_K, Q5_K, Q6_K, Q3_K, Q8_0, GGUF MXFP4).
// Compiled ONLY on x86_64 with AVX-512 flags; every entry point is called strictly behind nc_cpu_has_avx512().
// No static initializers, no STL containers: the whole unit is safe to link next to baseline code.
//
// The integer dot products are exact (vpdpbusd/vpmaddubsw+vpmaddwd and 16-bit scale multiply-adds); the float
// accumulation reproduces the AVX2 multi-token kernels' operation order and FMAs, so results are bit-identical.
#include "nc_cpu_mxfp4.hpp"

#include <cstdint>
#include <cstring>

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512VNNI__)
#define NC_AVX512_KERNELS 1
#elif defined(_MSC_VER)
#define NC_AVX512_KERNELS 1
#endif

#if defined(NC_AVX512_KERNELS)
#include <immintrin.h>

namespace strata::nemochonk {
namespace {

inline float half_at(const uint8_t* p) noexcept {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (uint8_t)((q[j + 4] & 15u) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

inline __m512i load2_256(const int8_t* lo, const int8_t* hi) noexcept {
    const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo));
    const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi));
    return _mm512_inserti64x4(_mm512_castsi256_si512(a), b, 1);
}

inline int hsum256_i32(__m256i v) noexcept {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

// Q4_K / Q5_K: s += (ds * a.d) * dot - mn * a.s, as AVX2 emits it:
// t_ds = ds*a.d; t_mn = mn*a.s; term = dot*t_ds - t_mn (fmsub); s = s + term.
inline void kq_upd_scale_min(float& acc, int dot, float ds, float ad, float mn, float as) noexcept {
    const __m128 tds = _mm_mul_ss(_mm_set_ss(ds), _mm_set_ss(ad));
    const __m128 tmn = _mm_mul_ss(_mm_set_ss(mn), _mm_set_ss(as));
    const __m128 d = _mm_cvtsi32_ss(_mm_setzero_ps(), dot);
    const __m128 term = _mm_fmsub_ss(d, tds, tmn);
    acc = _mm_cvtss_f32(_mm_add_ss(_mm_set_ss(acc), term));
}

// Q6_K / Q3_K / Q8_0: acc += (d * a.d) * (float)dot, as AVX2 emits it:
// t = d*a.d; acc = fma(dot, t, acc).
inline void kq_upd_fma(float& acc, int dot, float d, float ad) noexcept {
    const __m128 t = _mm_mul_ss(_mm_set_ss(d), _mm_set_ss(ad));
    const __m128 df = _mm_cvtsi32_ss(_mm_setzero_ps(), dot);
    acc = _mm_cvtss_f32(_mm_fmadd_ss(df, t, _mm_set_ss(acc)));
}

// Q6_K scale shuffle row: 8 copies of scale[2*row], 8 copies of scale[2*row+1] (16 bytes).
inline __m128i q6k_scale_row(const __m128i scales, int row) noexcept {
    const char a = (char)(2 * row), b = (char)(2 * row + 1);
    const __m128i mask = _mm_setr_epi8(a, a, a, a, a, a, a, a, b, b, b, b, b, b, b, b);
    return _mm_shuffle_epi8(scales, mask);
}

}  // namespace

// ---- GGUF MXFP4 ---------------------------------------------------------------------------------------------------
// Two 32-weight blocks per 512-bit register: E2M1 magnitudes (doubled, so int8) from a nibble LUT, and the sign bits
// as a 64-bit mask that negates the activations (mask_sub); vpdpbusd gives 16 int32 lanes, 4 per 16 weights. This
// kernel sums in its own order (not the AVX2 one); the unit test checks it against the scalar reference.
// IQ2/IQ3 stay on AVX2: building their 512-bit grid vectors (inserts or gathers) costs more than it saves on
// Cascade Lake (4.5-7.6 vs 7-9 Gweights/s per core).
namespace {

struct Mx4Pair {
    __m512i mag;
    __mmask64 neg;
    __m512 sc;  // per lane: lanes 0..7 block 0 (0..3 weights 0..15, 4..7 weights 16..31), lanes 8..15 block 1
};

inline __m512 mx4_pair_dot(const Mx4Pair& w, const NcCpuActQ8_1& x0, const NcCpuActQ8_1& x1) noexcept {
    const __m512i a = load2_256(x0.qs, x1.qs);
    const __m512i as = _mm512_mask_sub_epi8(a, w.neg, _mm512_setzero_si512(), a);
    const __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w.mag, as);
    const __m512 ad = _mm512_insertf32x8(_mm512_set1_ps(x0.d), _mm256_set1_ps(x1.d), 1);
    return _mm512_mul_ps(_mm512_cvtepi32_ps(p), _mm512_mul_ps(w.sc, ad));
}

inline float hsum512_ps(__m512 v) noexcept {
    const __m256 s = _mm256_add_ps(_mm512_castps512_ps256(v), _mm512_extractf32x8_ps(v, 1));
    __m128 t = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    t = _mm_add_ps(t, _mm_movehl_ps(t, t));
    t = _mm_add_ss(t, _mm_movehdup_ps(t));
    return _mm_cvtss_f32(t);
}

// Decode(pair, w) fills blocks 2*pair and 2*pair+1 of the row. npairs = K / 64.
template <class Decode>
inline void mx4_pairs_accumulate_avx512(const Decode& decode, int npairs, const NcCpuActQ8_1* const* act_ptrs,
                                        int cnt, float* out_m) noexcept {
    if (cnt == 1) {
        const NcCpuActQ8_1* a = act_ptrs[0];
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        int p = 0;
        for (; p + 1 < npairs; p += 2) {
            Mx4Pair w0, w1;
            decode(p, w0);
            decode(p + 1, w1);
            acc0 = _mm512_add_ps(acc0, mx4_pair_dot(w0, a[2 * p], a[2 * p + 1]));
            acc1 = _mm512_add_ps(acc1, mx4_pair_dot(w1, a[2 * p + 2], a[2 * p + 3]));
        }
        if (p < npairs) {
            Mx4Pair w0;
            decode(p, w0);
            acc0 = _mm512_add_ps(acc0, mx4_pair_dot(w0, a[2 * p], a[2 * p + 1]));
        }
        out_m[0] = hsum512_ps(_mm512_add_ps(acc0, acc1));
        return;
    }
    __m512 acc[NC_KQUANT_MAX_GROUP];
    for (int m = 0; m < cnt; ++m) acc[m] = _mm512_setzero_ps();
    for (int p = 0; p < npairs; ++p) {
        Mx4Pair w;
        decode(p, w);
        for (int m = 0; m < cnt; ++m) acc[m] = _mm512_add_ps(acc[m], mx4_pair_dot(w, act_ptrs[m][2 * p], act_ptrs[m][2 * p + 1]));
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = hsum512_ps(acc[m]);
}

inline __m512 mx4_scale_pair(float lo0, float hi0, float lo1, float hi1) noexcept {
    return _mm512_setr_ps(lo0, lo0, lo0, lo0, hi0, hi0, hi0, hi0, lo1, lo1, lo1, lo1, hi1, hi1, hi1, hi1);
}

}  // namespace

void nc_mxfp4blk_row_multi_tok_avx512_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                           int cnt, int K, float* out_m) noexcept {
    const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12));
    const __m512i m4 = _mm512_set1_epi8(0x0F), m8 = _mm512_set1_epi8(0x08);
    static const NcCpuActQ8_1 kZeroAct = {};
    const int nb = K >> 5;
    // Pairs of blocks; an odd last block pairs with a zero block (scale 0, zero activations).
    auto decode = [row, nb, &lut, &m4, &m8](int p, Mx4Pair& w) {
        const uint8_t* b0 = row + (size_t)(2 * p) * 17u;
        const bool two = 2 * p + 1 < nb;
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0 + 1));
        const __m128i r1 = two ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(b0 + 18)) : _mm_setzero_si128();
        __m512i v = _mm512_inserti32x4(_mm512_castsi128_si512(r0), r0, 1);
        v = _mm512_inserti32x4(_mm512_inserti32x4(v, r1, 2), r1, 3);
        v = _mm512_and_si512(_mm512_mask_blend_epi64(0xCC, v, _mm512_srli_epi16(v, 4)), m4);
        w.mag = _mm512_shuffle_epi8(lut, v);
        w.neg = _mm512_test_epi8_mask(v, m8);
        const float d0 = e8m0_half_to_f32(b0[0]), d1 = two ? e8m0_half_to_f32(b0[17]) : 0.0f;
        w.sc = mx4_scale_pair(d0, d0, d1, d1);
    };
    const int npairs = (nb + 1) >> 1;
    if (nb & 1) {
        if (nb > 1) mx4_pairs_accumulate_avx512(decode, npairs - 1, act_ptrs, cnt, out_m);
        else for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f;
        Mx4Pair w;
        decode(npairs - 1, w);
        for (int m = 0; m < cnt; ++m) out_m[m] += hsum512_ps(mx4_pair_dot(w, act_ptrs[m][nb - 1], kZeroAct));
        return;
    }
    mx4_pairs_accumulate_avx512(decode, npairs, act_ptrs, cnt, out_m);
}

void nc_q4k_row_multi_tok_avx512_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                      int cnt, int K, float* out_m) noexcept {
    const int nsb = K >> 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    float acc[NC_KQUANT_MAX_GROUP] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t)sb * 144u;
        const float d = half_at(p);
        const float dmin = half_at(p + 2);
        const uint8_t* sc = p + 4;
        const uint8_t* qs = p + 16;

        __m512i w[4];
        float ds[8], mn[8];
        for (int g = 0; g < 4; ++g) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(2 * g, sc, sc0, m0);
            get_scale_min_k4(2 * g + 1, sc, sc1, m1);
            ds[2 * g] = d * (float)sc0;
            mn[2 * g] = dmin * (float)m0;
            ds[2 * g + 1] = d * (float)sc1;
            mn[2 * g + 1] = dmin * (float)m1;
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + 32 * g));
            const __m256i lo = _mm256_and_si256(raw, m4);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
            w[g] = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
        }
        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
            float s = acc[m];
            for (int g = 0; g < 4; ++g) {
                const NcCpuActQ8_1& a0 = a[2 * g];
                const NcCpuActQ8_1& a1 = a[2 * g + 1];
                const __m512i av = load2_256(a0.qs, a1.qs);
                const __m512i prod = _mm512_dpbusd_epi32(zero, w[g], av);
                const int dot0 = hsum256_i32(_mm512_castsi512_si256(prod));
                const int dot1 = hsum256_i32(_mm512_extracti64x4_epi64(prod, 1));
                kq_upd_scale_min(s, dot0, ds[2 * g], a0.d, mn[2 * g], a0.s);
                kq_upd_scale_min(s, dot1, ds[2 * g + 1], a1.d, mn[2 * g + 1], a1.s);
            }
            acc[m] = s;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
}

void nc_q5k_row_multi_tok_avx512_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                      int cnt, int K, float* out_m) noexcept {
    const int nsb = K >> 8;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m512i m16 = _mm512_set1_epi8(16);
    const __m512i zero = _mm512_setzero_si512();
    float acc[NC_KQUANT_MAX_GROUP] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t)sb * 176u;
        const float d = half_at(p);
        const float dmin = half_at(p + 2);
        const uint8_t* sc = p + 4;
        const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16));
        const __m512i hbits = _mm512_broadcast_i64x4(qh);
        const uint8_t* qs = p + 48;

        __m512i w[4];
        float ds[8], mn[8];
        for (int g = 0; g < 4; ++g) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(2 * g, sc, sc0, m0);
            get_scale_min_k4(2 * g + 1, sc, sc1, m1);
            ds[2 * g] = d * (float)sc0;
            mn[2 * g] = dmin * (float)m0;
            ds[2 * g + 1] = d * (float)sc1;
            mn[2 * g + 1] = dmin * (float)m1;
            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + 32 * g));
            const __m256i lo = _mm256_and_si256(raw, m4);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
            const __m512i q5 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            const __m256i ml = _mm256_set1_epi8((char)(1u << (2 * g)));
            const __m256i mh = _mm256_set1_epi8((char)(1u << (2 * g + 1)));
            const __m512i hm = _mm512_inserti64x4(_mm512_castsi256_si512(ml), mh, 1);
            const __mmask64 hb = _mm512_test_epi8_mask(hbits, hm);
            w[g] = _mm512_mask_add_epi8(q5, hb, q5, m16);
        }
        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
            float s = acc[m];
            for (int g = 0; g < 4; ++g) {
                const NcCpuActQ8_1& a0 = a[2 * g];
                const NcCpuActQ8_1& a1 = a[2 * g + 1];
                const __m512i av = load2_256(a0.qs, a1.qs);
                const __m512i prod = _mm512_dpbusd_epi32(zero, w[g], av);
                const int dot0 = hsum256_i32(_mm512_castsi512_si256(prod));
                const int dot1 = hsum256_i32(_mm512_extracti64x4_epi64(prod, 1));
                kq_upd_scale_min(s, dot0, ds[2 * g], a0.d, mn[2 * g], a0.s);
                kq_upd_scale_min(s, dot1, ds[2 * g + 1], a1.d, mn[2 * g + 1], a1.s);
            }
            acc[m] = s;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
}

void nc_q6k_row_multi_tok_avx512_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                      int cnt, int K, float* out_m) noexcept {
    const int nsb = K >> 8;
    const __m512i m15 = _mm512_set1_epi8(15);
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i m12 = _mm256_set1_epi8(12);
    const __m256i m48 = _mm256_set1_epi8(48);
    const __m256i m192 = _mm256_set1_epi8((char)0xC0);
    const __m512i c32 = _mm512_set1_epi8(32);
    const __m512i zero = _mm512_setzero_si512();
    float acc[NC_KQUANT_MAX_GROUP] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t)sb * 210u;
        const uint8_t* ql = p;
        const uint8_t* qh = p + 128;
        const __m128i scales = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 192));
        const float d = half_at(p + 208);

        __m512i w[4], sv[4];
        for (int j = 0; j < 2; ++j) {
            const __m512i q4bits12 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ql + 64 * j));
            const __m256i q4bitsH = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh + 32 * j));
            const __m256i q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4);
            const __m256i q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m12), 2);
            const __m256i q4h_2 = _mm256_and_si256(q4bitsH, m48);
            const __m256i q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsH, m192), 2);
            w[2 * j + 0] = _mm512_or_si512(_mm512_and_si512(q4bits12, m15),
                                           _mm512_inserti64x4(_mm512_castsi256_si512(q4h_0), q4h_1, 1));
            w[2 * j + 1] = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(q4bits12, 4), m15),
                                           _mm512_inserti64x4(_mm512_castsi256_si512(q4h_2), q4h_3, 1));
            const int is = 4 * j;
            const __m256i sc_01 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(q6k_scale_row(scales, is + 0)),
                q6k_scale_row(scales, is + 1), 1);
            const __m256i sc_23 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(q6k_scale_row(scales, is + 2)),
                q6k_scale_row(scales, is + 3), 1);
            sv[2 * j + 0] = _mm512_cvtepi8_epi16(sc_01);
            sv[2 * j + 1] = _mm512_cvtepi8_epi16(sc_23);
        }
        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
            float s = acc[m];
            for (int j = 0; j < 4; ++j) {
                const NcCpuActQ8_1& a0 = a[2 * j];
                const NcCpuActQ8_1& a1 = a[2 * j + 1];
                const __m512i q = _mm512_sub_epi8(w[j], c32);
                const __m512i aq = _mm512_abs_epi8(q);
                const __mmask64 neg = _mm512_movepi8_mask(q);
                const __m512i av = load2_256(a0.qs, a1.qs);
                const __m512i sgn = _mm512_mask_sub_epi8(av, neg, zero, av);
                const __m512i p16 = _mm512_maddubs_epi16(aq, sgn);
                const __m512i p32 = _mm512_madd_epi16(p16, sv[j]);
                const int term0 = hsum256_i32(_mm512_castsi512_si256(p32));
                const int term1 = hsum256_i32(_mm512_extracti64x4_epi64(p32, 1));
                kq_upd_fma(s, term0, d, a0.d);
                kq_upd_fma(s, term1, d, a1.d);
            }
            acc[m] = s;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
}

void nc_q3k_row_multi_tok_avx512_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                      int cnt, int K, float* out_m) noexcept {
    const int nsb = K >> 8;
    const __m256i m3_256 = _mm256_set1_epi8(3);
    const __m512i four = _mm512_set1_epi8(4);
    const __m512i ones8 = _mm512_set1_epi8(1);
    const __m256i m1_256 = _mm256_set1_epi8(1);
    const __m512i zero = _mm512_setzero_si512();
    float acc[NC_KQUANT_MAX_GROUP] = {};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t)sb * 110u;
        const uint8_t* hm = p;
        const uint8_t* qs = p + 32;
        const uint8_t* sc_raw = p + 96;
        const float d = half_at(p + 108);
        int sc[16];
        for (int t = 0; t < 16; ++t) {
            const int lo4 = (t < 8) ? (sc_raw[t] & 15) : (sc_raw[t - 8] >> 4);
            const int hi2 = (sc_raw[8 + (t & 3)] >> (2 * (t >> 2))) & 3;
            sc[t] = (lo4 | (hi2 << 4)) - 32;
        }
        const __m256i hmv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hm));
        __m512i w[4], sv[4];
        for (int j = 0; j < 4; ++j) {
            const int n = j >> 1;
            const int k0 = 2 * (j & 1);
            const int k1 = k0 + 1;
            const __m256i qsb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + 32 * n));
            const __m256i lo0 = _mm256_and_si256(_mm256_srlv_epi16(qsb, _mm256_set1_epi16((short)(2 * k0))), m3_256);
            const __m256i lo1 = _mm256_and_si256(_mm256_srlv_epi16(qsb, _mm256_set1_epi16((short)(2 * k1))), m3_256);
            const __m512i lo64 = _mm512_inserti64x4(_mm512_castsi256_si512(lo0), lo1, 1);
            const __m256i hb0 = _mm256_and_si256(_mm256_srlv_epi16(hmv, _mm256_set1_epi16((short)(4 * n + k0))), m1_256);
            const __m256i hb1 = _mm256_and_si256(_mm256_srlv_epi16(hmv, _mm256_set1_epi16((short)(4 * n + k1))), m1_256);
            const __m512i hb64 = _mm512_inserti64x4(_mm512_castsi256_si512(hb0), hb1, 1);
            const __mmask64 mask = _mm512_test_epi8_mask(hb64, ones8);
            // hb == 1 -> lo (0..3), hb == 0 -> lo - 4 (-4..-1)
            w[j] = _mm512_mask_mov_epi8(_mm512_sub_epi8(lo64, four), mask, lo64);
            alignas(64) int16_t sarr[32];
            const int b = 2 * j;
            for (int i = 0; i < 8; ++i) {
                sarr[i]      = (int16_t)sc[2 * b];
                sarr[8 + i]  = (int16_t)sc[2 * b + 1];
                sarr[16 + i] = (int16_t)sc[2 * b + 2];
                sarr[24 + i] = (int16_t)sc[2 * b + 3];
            }
            sv[j] = _mm512_load_si512(reinterpret_cast<const void*>(sarr));
        }
        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
            float s = acc[m];
            for (int j = 0; j < 4; ++j) {
                const NcCpuActQ8_1& a0 = a[2 * j];
                const NcCpuActQ8_1& a1 = a[2 * j + 1];
                const __m512i q = w[j];
                const __m512i aq = _mm512_abs_epi8(q);
                const __mmask64 neg = _mm512_movepi8_mask(q);
                const __m512i av = load2_256(a0.qs, a1.qs);
                const __m512i sgn = _mm512_mask_sub_epi8(av, neg, zero, av);
                const __m512i p16 = _mm512_maddubs_epi16(aq, sgn);
                const __m512i p32 = _mm512_madd_epi16(p16, sv[j]);
                const int term0 = hsum256_i32(_mm512_castsi512_si256(p32));
                const int term1 = hsum256_i32(_mm512_extracti64x4_epi64(p32, 1));
                kq_upd_fma(s, term0, d, a0.d);
                kq_upd_fma(s, term1, d, a1.d);
            }
            acc[m] = s;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
}

void nc_q8_0_row_multi_tok_avx512_impl(const uint8_t* row, const NcCpuActQ8_1* const* act_ptrs,
                                       int cnt, int K, float* out_m) noexcept {
    const int nb = K >> 5;
    const __m512i ones16 = _mm512_set1_epi16(1);
    const __m512i zero = _mm512_setzero_si512();
    float acc[NC_KQUANT_MAX_GROUP] = {};
    int b = 0;
    for (; b + 1 < nb; b += 2) {
        const uint8_t* p0 = row + (size_t)b * 34u;
        const uint8_t* p1 = row + (size_t)(b + 1) * 34u;
        const float dw0 = half_at(p0);
        const float dw1 = half_at(p1);
        const __m512i q = load2_256(reinterpret_cast<const int8_t*>(p0 + 2),
                                    reinterpret_cast<const int8_t*>(p1 + 2));
        const __m512i aq = _mm512_abs_epi8(q);
        const __mmask64 neg = _mm512_movepi8_mask(q);
        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1& a0 = act_ptrs[m][b];
            const NcCpuActQ8_1& a1 = act_ptrs[m][b + 1];
            const __m512i av = load2_256(a0.qs, a1.qs);
            const __m512i sgn = _mm512_mask_sub_epi8(av, neg, zero, av);
            const __m512i p16 = _mm512_maddubs_epi16(aq, sgn);
            const __m512i p32 = _mm512_madd_epi16(p16, ones16);
            const int dot0 = hsum256_i32(_mm512_castsi512_si256(p32));
            const int dot1 = hsum256_i32(_mm512_extracti64x4_epi64(p32, 1));
            float s = acc[m];
            kq_upd_fma(s, dot0, dw0, a0.d);
            kq_upd_fma(s, dot1, dw1, a1.d);
            acc[m] = s;
        }
    }
    if (b < nb) {
        const uint8_t* p = row + (size_t)b * 34u;
        const float dw = half_at(p);
        const int8_t* q = reinterpret_cast<const int8_t*>(p + 2);
        for (int m = 0; m < cnt; ++m) {
            const NcCpuActQ8_1& a = act_ptrs[m][b];
            int dot = 0;
            for (int l = 0; l < 32; ++l) dot += (int)q[l] * (int)a.qs[l];
            float s = acc[m];
            kq_upd_fma(s, dot, dw, a.d);
            acc[m] = s;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
}

namespace {

inline float e8m0_to_f32_avx512(uint8_t e) noexcept {
    if (e == 0 || e == 255) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

}  // namespace

float nc_mxfp4_dot_f32_avx512_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                   const float* x, int K) noexcept {
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    __m512 total_acc = _mm512_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0 || e == 255) continue;
        const __m512 vscale = _mm512_set1_ps(0.5f * e8m0_to_f32_avx512(e));

        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_row + (b << 4)));
        const __m128i lo_q = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
        const __m128i hi_q = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
        const __m128i q0 = _mm_unpacklo_epi8(lo_q, hi_q);
        const __m128i q1 = _mm_unpackhi_epi8(lo_q, hi_q);

        const float* xb = x + (b << 5);
        __m512 blk_acc = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)), _mm512_loadu_ps(xb + 0));
        blk_acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)), _mm512_loadu_ps(xb + 16), blk_acc);
        total_acc = _mm512_fmadd_ps(blk_acc, vscale, total_acc);
    }
    return _mm512_reduce_add_ps(total_acc);
}

void nc_mxfp4_gemv_4rows_avx512_impl(const uint8_t* packed_base, size_t packed_stride,
                                     const uint8_t* scale_base,  size_t scale_stride,
                                     const float* x, int K, float out4[4]) noexcept {
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    const uint8_t* p0 = packed_base, *p1 = p0 + packed_stride, *p2 = p1 + packed_stride, *p3 = p2 + packed_stride;
    const uint8_t* s0 = scale_base,  *s1 = s0 + scale_stride,  *s2 = s1 + scale_stride,  *s3 = s2 + scale_stride;

    for (int b = 0; b < n_blocks; ++b) {
        const float* xb = x + (b << 5);
        const __m512 x0 = _mm512_loadu_ps(xb + 0);
        const __m512 x1 = _mm512_loadu_ps(xb + 16);
        auto do_row = [&](const uint8_t* pr, uint8_t e, __m512& acc) {
            if (e == 0 || e == 255) return;
            const __m512 vs = _mm512_set1_ps(0.5f * e8m0_to_f32_avx512(e));
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pr + (b << 4)));
            const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
            const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
            const __m128i q0 = _mm_unpacklo_epi8(lo, hi);
            const __m128i q1 = _mm_unpackhi_epi8(lo, hi);
            __m512 ba = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)), x0);
            ba = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)), x1, ba);
            acc = _mm512_fmadd_ps(ba, vs, acc);
        };
        do_row(p0, s0[b], acc0); do_row(p1, s1[b], acc1);
        do_row(p2, s2[b], acc2); do_row(p3, s3[b], acc3);
    }
    out4[0] = _mm512_reduce_add_ps(acc0);
    out4[1] = _mm512_reduce_add_ps(acc1);
    out4[2] = _mm512_reduce_add_ps(acc2);
    out4[3] = _mm512_reduce_add_ps(acc3);
}

void nc_mxfp4_row_multi_tok_avx512_impl(const uint8_t* packed_row, const uint8_t* scale_row,
                                        const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept {
    const int n_blocks = K >> 5;
    const __m128i lut_2x = _mm_setr_epi8(
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    __m512 acc[8];
    for (int m = 0; m < cnt; ++m) acc[m] = _mm512_setzero_ps();

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0 || e == 255) continue;
        const __m512 vs = _mm512_set1_ps(0.5f * e8m0_to_f32_avx512(e));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_row + (b << 4)));
        const __m128i lo = _mm_shuffle_epi8(lut_2x, _mm_and_si128(raw, mask_lo));
        const __m128i hi = _mm_shuffle_epi8(lut_2x, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo));
        const __m128i q0 = _mm_unpacklo_epi8(lo, hi);
        const __m128i q1 = _mm_unpackhi_epi8(lo, hi);

        const __m512 w0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)), vs);
        const __m512 w1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)), vs);

        const int off = b << 5;
        for (int m = 0; m < cnt; ++m) {
            const float* xb = x_ptrs[m] + off;
            __m512 a = acc[m];
            a = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xb + 0),  a);
            a = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xb + 16), a);
            acc[m] = a;
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = _mm512_reduce_add_ps(acc[m]);
}

}  // namespace strata::nemochonk
#else
namespace strata::nemochonk {
void nc_mxfp4blk_row_multi_tok_avx512_impl(const uint8_t*, const NcCpuActQ8_1* const*, int cnt, int, float* out_m) noexcept { for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f; }
void nc_q4k_row_multi_tok_avx512_impl(const uint8_t*, const NcCpuActQ8_1* const*, int cnt, int, float* out_m) noexcept { for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f; }
void nc_q6k_row_multi_tok_avx512_impl(const uint8_t*, const NcCpuActQ8_1* const*, int cnt, int, float* out_m) noexcept { for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f; }
void nc_q5k_row_multi_tok_avx512_impl(const uint8_t*, const NcCpuActQ8_1* const*, int cnt, int, float* out_m) noexcept { for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f; }
void nc_q3k_row_multi_tok_avx512_impl(const uint8_t*, const NcCpuActQ8_1* const*, int cnt, int, float* out_m) noexcept { for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f; }
void nc_q8_0_row_multi_tok_avx512_impl(const uint8_t*, const NcCpuActQ8_1* const*, int cnt, int, float* out_m) noexcept { for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f; }
float nc_mxfp4_dot_f32_avx512_impl(const uint8_t*, const uint8_t*, const float*, int) noexcept { return 0.0f; }
void nc_mxfp4_gemv_4rows_avx512_impl(const uint8_t*, size_t, const uint8_t*, size_t, const float*, int, float out4[4]) noexcept { out4[0] = out4[1] = out4[2] = out4[3] = 0.0f; }
void nc_mxfp4_row_multi_tok_avx512_impl(const uint8_t*, const uint8_t*, const float* const*, int cnt, int, float* out_m) noexcept { for (int m = 0; m < cnt; ++m) out_m[m] = 0.0f; }
}  // namespace strata::nemochonk
#endif
