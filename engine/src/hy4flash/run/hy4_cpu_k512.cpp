// hy4_cpu_k512.cpp - AVX-512 BW + VL + VNNI + VBMI + F16C S_K CPU expert kernels for Hy4-Flash.
// Kept in a separate translation unit from hy4_cpu_experts.cpp so MSVC compiles THIS TU with /arch:AVX512
// while hy4_cpu_experts.cpp compiles with /arch:AVX2 (zero EVEX 0x62 instructions in AVX2/AVX-VNNI/dispatch).
// All constant tables are constexpr (pure .rdata, zero dynamic initializers executed before CPUID dispatch).
// MIT License - Copyright (c) 2026 Niko1221 and the Strata contributors.
#include "hy4_cpu_k512.h"
#include "hy4_cpu_gguf.h"

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(HY4_NO_FAST)

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#if defined(__clang__)
#define HY4_K512_PUSH _Pragma("clang attribute push (__attribute__((target(\"avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,f16c,fma,avx2\"))), apply_to=function)")
#define HY4_K512_POP  _Pragma("clang attribute pop")
#elif defined(__GNUC__)
#define HY4_K512_PUSH _Pragma("GCC push_options") _Pragma("GCC target(\"avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,f16c,fma,avx2\")")
#define HY4_K512_POP  _Pragma("GCC pop_options")
#else
#define HY4_K512_PUSH
#define HY4_K512_POP
#endif

namespace hy4 {
namespace k512 {
namespace {

using strata::quant::sk::BlockQ8_1_G64;

struct FastConsts {
    alignas(64) uint8_t idx4[4][64]{};     // vpermi2b index: plane j of the 128-byte nibble array (S4/S5/S6)
    alignas(64) uint8_t ctrl3[4][64]{};    // vpmultishiftqb control: bit n -> bit 2 of the byte (S3 high plane)
    alignas(64) uint8_t ctrl5[4][64]{};    // ... -> bit 4 (S5 high plane)
    alignas(64) uint8_t tr[64]{};          // store_block: dst[16*j+k] = src[4*k+j]
    alignas(64) int32_t effidx[16]{};
    alignas(64) int64_t qidx[8]{};
    alignas(64) uint8_t cb125[4][64]{};    // S1.25: codebook column c (+2 bias -> unsigned 0..4), 32 entries, vpermb table
    alignas(64) uint8_t ctrl125[64]{};     // S1.25: multishift control, byte b -> 5*(b&7)
    alignas(64) uint8_t perm125[64]{};     // S1.25: dest byte 8g+i <- payload byte 5g+i (i < 5)

    constexpr FastConsts() {
        constexpr int8_t cbk[32][4] = {
            {-1, -1, -1, -1}, {-1, -1, -1, 1}, {-1, -1, 1, -1}, {-1, -1, 1, 1}, {-1, 1, -1, -1}, {-1, 1, -1, 1}, {-1, 1, 1, -1}, {-1, 1, 1, 1},
            {1, -1, -1, -1},  {1, -1, -1, 1},  {1, -1, 1, -1},  {1, -1, 1, 1},  {1, 1, -1, -1},  {1, 1, -1, 1},  {1, 1, 1, -1},  {1, 1, 1, 1},
            {2, 0, 0, 0},     {-2, 0, 0, 0},   {0, 2, 0, 0},    {0, -2, 0, 0},   {0, 0, 2, 0},    {0, 0, -2, 0},   {0, 0, 0, 2},    {0, 0, 0, -2},
            {0, 0, 0, 0},     {2, 2, 0, 0},    {-2, -2, 0, 0},  {0, 0, 2, 2},    {0, 0, -2, -2},  {2, -2, 0, 0},   {0, 0, 2, -2},   {2, 0, 2, 0}};
        for (int c = 0; c < 4; ++c) {
            for (int e = 0; e < 32; ++e) cb125[c][e] = static_cast<uint8_t>(cbk[e][c] + 2);
            for (int e = 32; e < 64; ++e) cb125[c][e] = 0;
        }
        for (int b = 0; b < 64; ++b) {
            ctrl125[b] = static_cast<uint8_t>(5 * (b & 7));
            perm125[b] = static_cast<uint8_t>((b >> 3) * 5 + (b & 7) < 40 ? (b >> 3) * 5 + (b & 7) : 0);
        }
        for (int j = 0; j < 4; ++j)
            for (int b = 0; b < 64; ++b) {
                const int L = b >> 4, k = b & 15, q = k >> 3, kk = k & 7;
                idx4[j][b] = static_cast<uint8_t>(32 * L + 2 * k + (j >> 1));
                ctrl3[j][b] = static_cast<uint8_t>((32 * q + 4 * kk + j - 2) & 63);
                ctrl5[j][b] = static_cast<uint8_t>((32 * q + 4 * kk + j - 4) & 63);
            }
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 16; ++k) tr[16 * j + k] = static_cast<uint8_t>(4 * k + j);
        for (int i = 0; i < 16; ++i) effidx[i] = i >> 2;
        for (int i = 0; i < 8; ++i) qidx[i] = i >> 1;
    }
};
static constexpr FastConsts kc{};

HY4_K512_PUSH

#define HY4_HI3(J) _mm512_and_si512(_mm512_multishift_epi64_epi8(_mm512_load_si512((const void*)kc.ctrl3[J]), src), m4)
#define HY4_HI5(J) _mm512_and_si512(_mm512_multishift_epi64_epi8(_mm512_load_si512((const void*)kc.ctrl5[J]), src), m16)
#define HY4_NIB(J) _mm512_permutex2var_epi8(n0, _mm512_load_si512((const void*)kc.idx4[J]), n1)

template <int FMT>
static inline void unpack_planes(const uint8_t* pl, __m512i (&P)[4]) {
    const __m512i m3 = _mm512_set1_epi8(3), m4 = _mm512_set1_epi8(4), m15 = _mm512_set1_epi8(15), m16 = _mm512_set1_epi8(16),
                  m30 = _mm512_set1_epi8(0x30);
    (void)m3; (void)m4; (void)m16; (void)m30;
    if constexpr (FMT == 0) {
        const __m512i raw = _mm512_maskz_loadu_epi8((__mmask64)0xFFFFFFFFFFull, (const void*)pl);
        const __m512i q40 = _mm512_maskz_permutexvar_epi8((__mmask64)0x1F1F1F1F1F1F1F1Full, _mm512_load_si512((const void*)kc.perm125), raw);
        const __m512i idx = _mm512_and_si512(_mm512_multishift_epi64_epi8(_mm512_load_si512((const void*)kc.ctrl125), q40), _mm512_set1_epi8(31));
        P[0] = _mm512_permutexvar_epi8(idx, _mm512_load_si512((const void*)kc.cb125[0]));
        P[1] = _mm512_permutexvar_epi8(idx, _mm512_load_si512((const void*)kc.cb125[1]));
        P[2] = _mm512_permutexvar_epi8(idx, _mm512_load_si512((const void*)kc.cb125[2]));
        P[3] = _mm512_permutexvar_epi8(idx, _mm512_load_si512((const void*)kc.cb125[3]));
    } else if constexpr (FMT == 2 || FMT == 3) {
        const __m512i w = _mm512_loadu_si512((const void*)pl);
        if constexpr (FMT == 2) {
            P[0] = _mm512_and_si512(w, m3);
            P[1] = _mm512_and_si512(_mm512_srli_epi16(w, 2), m3);
            P[2] = _mm512_and_si512(_mm512_srli_epi16(w, 4), m3);
            P[3] = _mm512_and_si512(_mm512_srli_epi16(w, 6), m3);
        } else {
            const __m512i src = _mm512_permutexvar_epi64(_mm512_load_si512((const void*)kc.qidx), _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(pl + 64))));
            P[0] = _mm512_ternarylogic_epi32(w, HY4_HI3(0), m3, 0xEC);
            P[1] = _mm512_ternarylogic_epi32(_mm512_srli_epi16(w, 2), HY4_HI3(1), m3, 0xEC);
            P[2] = _mm512_ternarylogic_epi32(_mm512_srli_epi16(w, 4), HY4_HI3(2), m3, 0xEC);
            P[3] = _mm512_ternarylogic_epi32(_mm512_srli_epi16(w, 6), HY4_HI3(3), m3, 0xEC);
        }
    } else {
        const __m512i n0 = _mm512_loadu_si512((const void*)pl), n1 = _mm512_loadu_si512((const void*)(pl + 64));
        const __m512i v0 = HY4_NIB(0), v1 = _mm512_srli_epi16(HY4_NIB(1), 4), v2 = HY4_NIB(2), v3 = _mm512_srli_epi16(HY4_NIB(3), 4);
        if constexpr (FMT == 4) {
            P[0] = _mm512_and_si512(v0, m15);
            P[1] = _mm512_and_si512(v1, m15);
            P[2] = _mm512_and_si512(v2, m15);
            P[3] = _mm512_and_si512(v3, m15);
        } else if constexpr (FMT == 5) {
            const __m512i src = _mm512_permutexvar_epi64(_mm512_load_si512((const void*)kc.qidx), _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(pl + 128))));
            P[0] = _mm512_ternarylogic_epi32(v0, HY4_HI5(0), m15, 0xEC);
            P[1] = _mm512_ternarylogic_epi32(v1, HY4_HI5(1), m15, 0xEC);
            P[2] = _mm512_ternarylogic_epi32(v2, HY4_HI5(2), m15, 0xEC);
            P[3] = _mm512_ternarylogic_epi32(v3, HY4_HI5(3), m15, 0xEC);
        } else {
            const __m512i w6 = _mm512_loadu_si512((const void*)(pl + 128));
            P[0] = _mm512_ternarylogic_epi32(v0, _mm512_and_si512(_mm512_slli_epi16(w6, 4), m30), m15, 0xEC);
            P[1] = _mm512_ternarylogic_epi32(v1, _mm512_and_si512(_mm512_slli_epi16(w6, 2), m30), m15, 0xEC);
            P[2] = _mm512_ternarylogic_epi32(v2, _mm512_and_si512(w6, m30), m15, 0xEC);
            P[3] = _mm512_ternarylogic_epi32(v3, _mm512_and_si512(_mm512_srli_epi16(w6, 2), m30), m15, 0xEC);
        }
    }
}

template <>
inline void unpack_planes<8>(const uint8_t* pl, __m512i (&P)[4]) {
    const __m512i tr = _mm512_load_si512((const void*)kc.tr);
    const __m512i x80 = _mm512_set1_epi8((char)0x80);
    const __m512i q0 = _mm512_permutexvar_epi8(tr, _mm512_loadu_si512((const void*)(pl)));
    const __m512i q1 = _mm512_permutexvar_epi8(tr, _mm512_loadu_si512((const void*)(pl + 64)));
    const __m512i q2 = _mm512_permutexvar_epi8(tr, _mm512_loadu_si512((const void*)(pl + 128)));
    const __m512i q3 = _mm512_permutexvar_epi8(tr, _mm512_loadu_si512((const void*)(pl + 192)));
    const __m512i t0 = _mm512_shuffle_i32x4(q0, q1, 0x44);
    const __m512i t1 = _mm512_shuffle_i32x4(q0, q1, 0xEE);
    const __m512i t2 = _mm512_shuffle_i32x4(q2, q3, 0x44);
    const __m512i t3 = _mm512_shuffle_i32x4(q2, q3, 0xEE);
    P[0] = _mm512_xor_si512(_mm512_shuffle_i32x4(t0, t2, 0x88), x80);
    P[1] = _mm512_xor_si512(_mm512_shuffle_i32x4(t0, t2, 0xDD), x80);
    P[2] = _mm512_xor_si512(_mm512_shuffle_i32x4(t1, t3, 0x88), x80);
    P[3] = _mm512_xor_si512(_mm512_shuffle_i32x4(t1, t3, 0xDD), x80);
}

template <int FMT>
struct FmtInfo;
template <> struct FmtInfo<0> { static constexpr int SB = 48;  static constexpr float HALF = 2.0f; };
template <> struct FmtInfo<2> { static constexpr int SB = 70;  static constexpr float HALF = 1.5f; };
template <> struct FmtInfo<3> { static constexpr int SB = 102; static constexpr float HALF = 3.5f; };
template <> struct FmtInfo<4> { static constexpr int SB = 134; static constexpr float HALF = 7.5f; };
template <> struct FmtInfo<5> { static constexpr int SB = 166; static constexpr float HALF = 15.5f; };
template <> struct FmtInfo<6> { static constexpr int SB = 198; static constexpr float HALF = 31.5f; };
template <> struct FmtInfo<8> { static constexpr int SB = 262; static constexpr float HALF = 128.0f; };

static inline float cvt_f16_f32(uint16_t h) {
#ifdef _MSC_VER
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
#else
    return _cvtsh_ss(h);
#endif
}

template <int FMT, int M, bool HI>
static inline void row_dot(const uint8_t* row, const ActRow* const* X, float* out) {
    constexpr int SB = FmtInfo<FMT>::SB;
    __m512 facc[M];
    for (int t = 0; t < M; ++t) facc[t] = _mm512_setzero_ps();
    const __m128 inv255 = _mm_set1_ps(255.0f);
    const __m512 halfv = _mm512_set1_ps(FmtInfo<FMT>::HALF);
    const __m512i effidx = _mm512_load_si512((const void*)kc.effidx);
    for (int s = 0; s < 6; ++s) {
        const uint8_t* blk = row + (size_t)s * SB;
        uint16_t dh;
        uint32_t u32;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&u32, blk + 2, 4);
        __m128 u4 = _mm_div_ps(_mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)u32))), inv255);
        u4 = _mm_mul_ps(u4, _mm_set1_ps(cvt_f16_f32(dh)));
        if constexpr (FMT == 0) {
            uint16_t fn;
            std::memcpy(&fn, blk + 46, 2);
            __m128i fv = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int)fn), _mm_setr_epi32(0, 4, 8, 12)), _mm_set1_epi32(15));
            u4 = _mm_mul_ps(u4, _mm_add_ps(_mm_div_ps(_mm_cvtepi32_ps(fv), _mm_set1_ps(15.0f)), _mm_set1_ps(0.5f)));
        }
        const __m512 effv = _mm512_permutexvar_ps(effidx, _mm512_castps128_ps512(u4));
        const __m512 effh = _mm512_mul_ps(effv, halfv);
        __m512i P[4];
        unpack_planes<FMT>(blk + 6, P);
        for (int t = 0; t < M; ++t) {
            const ActRow* a = X[t];
            __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), P[0], _mm512_load_si512((const void*)a->xj[s][0]));
            acc = _mm512_dpbusd_epi32(acc, P[1], _mm512_load_si512((const void*)a->xj[s][1]));
            acc = _mm512_dpbusd_epi32(acc, P[2], _mm512_load_si512((const void*)a->xj[s][2]));
            acc = _mm512_dpbusd_epi32(acc, P[3], _mm512_load_si512((const void*)a->xj[s][3]));
            const __m512 sc = _mm512_mul_ps(effv, _mm512_load_ps(a->xd[s]));
            facc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), sc, facc[t]);
            if constexpr (HI) {
                __m512i accb = _mm512_dpbusd_epi32(_mm512_setzero_si512(), P[0], _mm512_load_si512((const void*)a->xjb[s][0]));
                accb = _mm512_dpbusd_epi32(accb, P[1], _mm512_load_si512((const void*)a->xjb[s][1]));
                accb = _mm512_dpbusd_epi32(accb, P[2], _mm512_load_si512((const void*)a->xjb[s][2]));
                accb = _mm512_dpbusd_epi32(accb, P[3], _mm512_load_si512((const void*)a->xjb[s][3]));
                facc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(accb), _mm512_mul_ps(effv, _mm512_load_ps(a->xdb[s])), facc[t]);
            }
            facc[t] = _mm512_fnmadd_ps(effh, _mm512_load_ps(a->xs4[s]), facc[t]);
        }
    }
    for (int t = 0; t < M; ++t) out[t] = _mm512_reduce_add_ps(facc[t]);
}

template <int FMT, int M, bool HI>
static void rows_m(const uint8_t* W, int nrows, const ActRow* const* X, float* out, int pf) {
    constexpr size_t RBYTES = 6 * (size_t)FmtInfo<FMT>::SB;
    for (int r = 0; r < nrows; ++r) {
        if (pf && r + pf < nrows) {
            const char* pp = (const char*)(W + (size_t)(r + pf) * RBYTES);
            for (size_t o = 0; o < RBYTES; o += 64) _mm_prefetch(pp + o, _MM_HINT_T0);
        }
        float o[M];
        row_dot<FMT, M, HI>(W + r * RBYTES, X, o);
        for (int i = 0; i < M; ++i) out[(size_t)i * nrows + r] = o[i];
    }
}

template <int FMT, bool HI>
static void rows_fmt(const uint8_t* W, int nrows, const ActRow* const* X, int m, float* out, int pf) {
    for (int g0 = 0; g0 < m; g0 += 8) {
        const int mg = std::min(8, m - g0);
        const ActRow* const* x = X + g0;
        float* o = out + (size_t)g0 * nrows;
        switch (mg) {
            case 1: rows_m<FMT, 1, HI>(W, nrows, x, o, pf); break;
            case 2: rows_m<FMT, 2, HI>(W, nrows, x, o, pf); break;
            case 3: rows_m<FMT, 3, HI>(W, nrows, x, o, pf); break;
            case 4: rows_m<FMT, 4, HI>(W, nrows, x, o, pf); break;
            case 5: rows_m<FMT, 5, HI>(W, nrows, x, o, pf); break;
            case 6: rows_m<FMT, 6, HI>(W, nrows, x, o, pf); break;
            case 7: rows_m<FMT, 7, HI>(W, nrows, x, o, pf); break;
            default: rows_m<FMT, 8, HI>(W, nrows, x, o, pf); break;
        }
    }
}

HY4_K512_POP

}  // namespace

HY4_K512_PUSH

void store_block(ActRow* a, int b, const BlockQ8_1_G64& blk) {
    const int sb = b >> 2, L = b & 3;
    const __m512i R = _mm512_permutexvar_epi8(_mm512_load_si512((const void*)kc.tr), _mm512_load_si512((const void*)blk.qs));
    _mm_store_si128((__m128i*)&a->xj[sb][0][L * 16], _mm512_castsi512_si128(R));
    _mm_store_si128((__m128i*)&a->xj[sb][1][L * 16], _mm512_extracti32x4_epi32(R, 1));
    _mm_store_si128((__m128i*)&a->xj[sb][2][L * 16], _mm512_extracti32x4_epi32(R, 2));
    _mm_store_si128((__m128i*)&a->xj[sb][3][L * 16], _mm512_extracti32x4_epi32(R, 3));
    _mm_store_ps(&a->xd[sb][L * 4], _mm_set1_ps(blk.d));
    _mm_store_ps(&a->xs4[sb][L * 4], _mm_set1_ps(0.25f * blk.s));
}

void store_block_hi(ActRow* a, int b, const BlockQ8_1_G64& blk, const BlockQ8_1_G64& blk2) {
    const int sb = b >> 2, L = b & 3;
    const __m512i idx = _mm512_load_si512((const void*)kc.tr);
    const __m512i R = _mm512_permutexvar_epi8(idx, _mm512_load_si512((const void*)blk.qs));
    const __m512i R2 = _mm512_permutexvar_epi8(idx, _mm512_load_si512((const void*)blk2.qs));
    _mm_store_si128((__m128i*)&a->xj[sb][0][L * 16], _mm512_castsi512_si128(R));
    _mm_store_si128((__m128i*)&a->xj[sb][1][L * 16], _mm512_extracti32x4_epi32(R, 1));
    _mm_store_si128((__m128i*)&a->xj[sb][2][L * 16], _mm512_extracti32x4_epi32(R, 2));
    _mm_store_si128((__m128i*)&a->xj[sb][3][L * 16], _mm512_extracti32x4_epi32(R, 3));
    _mm_store_si128((__m128i*)&a->xjb[sb][0][L * 16], _mm512_castsi512_si128(R2));
    _mm_store_si128((__m128i*)&a->xjb[sb][1][L * 16], _mm512_extracti32x4_epi32(R2, 1));
    _mm_store_si128((__m128i*)&a->xjb[sb][2][L * 16], _mm512_extracti32x4_epi32(R2, 2));
    _mm_store_si128((__m128i*)&a->xjb[sb][3][L * 16], _mm512_extracti32x4_epi32(R2, 3));
    _mm_store_ps(&a->xd[sb][L * 4], _mm_set1_ps(blk.d));
    _mm_store_ps(&a->xdb[sb][L * 4], _mm_set1_ps(blk2.d));
    _mm_store_ps(&a->xs4[sb][L * 4], _mm_set1_ps(0.25f * (blk.s + blk2.s)));
}

void rows_gemm(int code, const uint8_t* W, int nrows, const ActRow* const* X, int m, float* out, bool hi, int pf_rows) {
    if (hi) {
        switch (code) {
            case 0: rows_fmt<0, true>(W, nrows, X, m, out, pf_rows); break;
            case 2: rows_fmt<2, true>(W, nrows, X, m, out, pf_rows); break;
            case 3: rows_fmt<3, true>(W, nrows, X, m, out, pf_rows); break;
            case 4: rows_fmt<4, true>(W, nrows, X, m, out, pf_rows); break;
            case 5: rows_fmt<5, true>(W, nrows, X, m, out, pf_rows); break;
            case 8: rows_fmt<8, true>(W, nrows, X, m, out, pf_rows); break;
            default: rows_fmt<6, true>(W, nrows, X, m, out, pf_rows); break;
        }
        return;
    }
    switch (code) {
        case 0: rows_fmt<0, false>(W, nrows, X, m, out, pf_rows); break;
        case 2: rows_fmt<2, false>(W, nrows, X, m, out, pf_rows); break;
        case 3: rows_fmt<3, false>(W, nrows, X, m, out, pf_rows); break;
        case 4: rows_fmt<4, false>(W, nrows, X, m, out, pf_rows); break;
        case 5: rows_fmt<5, false>(W, nrows, X, m, out, pf_rows); break;
        case 8: rows_fmt<8, false>(W, nrows, X, m, out, pf_rows); break;
        default: rows_fmt<6, false>(W, nrows, X, m, out, pf_rows); break;
    }
}

namespace {

// ---- AVX-512 VNNI GGUF Kernels (Q4_K, Q6_K, Q3_K, IQ2_XXS, IQ3_XXS, Q8_0, BF16, F16 at K=1536) ----
static inline int32_t hsum_epi32_256_k512(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

static inline int32_t hsum_epi32_128_k512(__m128i s) {
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

template <int M>
static inline void row_dot_q4k_k512(const uint8_t* row, const GgufActRow* const* X, float* out) {
    float acc[M] = {};
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 144;
        const float wd = cvt_f16_f32(gcpu::ld16(b));
        const float wm = cvt_f16_f32(gcpu::ld16(b + 2));
        const uint8_t* sc12 = b + 4;
        const uint8_t* qs = b + 16;
        uint8_t sc[8], mn[8];
        for (int ib = 0; ib < 8; ++ib) gcpu::q4k_sc_min(ib, sc12, sc[ib], mn[ib]);
        int32_t sum_pos[M] = {}, sum_min[M] = {};
        for (int g = 0; g < 4; ++g) {
            // Pair low nibble (sub-block 2g, 32 elems) and high nibble (sub-block 2g+1, 32 elems) into one 64-byte ZMM!
            const __m256i qraw = _mm256_loadu_si256((const __m256i*)(qs + g * 32));
            const __m512i q64 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_and_si256(qraw, _mm256_set1_epi8(0x0F))),
                _mm256_and_si256(_mm256_srli_epi16(qraw, 4), _mm256_set1_epi8(0x0F)), 1);
            (void)m0f;
            const int32_t s0 = sc[2 * g], s1 = sc[2 * g + 1];
            const int32_t m0 = mn[2 * g], m1 = mn[2 * g + 1];
            for (int t = 0; t < M; ++t) {
                const Q8KBlk& xb = X[t]->blk[s];
                const __m512i x64 = _mm512_loadu_si512((const void*)(xb.qs + g * 64));
                const __m512i d512 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q64, x64);
                const int32_t d0 = hsum_epi32_256_k512(_mm512_castsi512_si256(d512));
                const int32_t d1 = hsum_epi32_256_k512(_mm512_extracti64x4_epi64(d512, 1));
                sum_pos[t] += s0 * d0 + s1 * d1;
                sum_min[t] += m0 * ((int32_t)xb.bsums[4 * g] + (int32_t)xb.bsums[4 * g + 1])
                            + m1 * ((int32_t)xb.bsums[4 * g + 2] + (int32_t)xb.bsums[4 * g + 3]);
            }
        }
        for (int t = 0; t < M; ++t) acc[t] += (wd * (float)sum_pos[t] - wm * (float)sum_min[t]) * X[t]->blk[s].d;
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

template <int M>
static inline void row_dot_q6k_k512(const uint8_t* row, const GgufActRow* const* X, float* out) {
    float acc[M] = {};
    const __m256i m0f = _mm256_set1_epi8(0x0F), m03 = _mm256_set1_epi8(0x03);
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 210;
        const float wd = cvt_f16_f32(gcpu::ld16(b + 208));
        int32_t isum[M] = {};
        for (int h128 = 0; h128 < 2; ++h128) {
            const uint8_t* ql = b + h128 * 64;
            const uint8_t* qh = b + 128 + h128 * 32;
            const int8_t* sc = (const int8_t*)(b + 192 + h128 * 8);
            const __m256i ql0 = _mm256_loadu_si256((const __m256i*)ql);
            const __m256i ql1 = _mm256_loadu_si256((const __m256i*)(ql + 32));
            const __m256i qhv = _mm256_loadu_si256((const __m256i*)qh);
            const __m256i q0 = _mm256_or_si256(_mm256_and_si256(ql0, m0f), _mm256_slli_epi16(_mm256_and_si256(qhv, m03), 4));
            const __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql1, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m03), 4));
            const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m03), 4));
            const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m03), 4));
            const __m512i q01 = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
            const __m512i q23 = _mm512_inserti64x4(_mm512_castsi256_si512(q2), q3, 1);
            for (int pair = 0; pair < 2; ++pair) {
                const __m512i qp = pair == 0 ? q01 : q23;
                const int bidx = h128 * 8 + pair * 4;
                const int32_t s0 = sc[pair * 4 + 0], s1 = sc[pair * 4 + 1], s2 = sc[pair * 4 + 2], s3 = sc[pair * 4 + 3];
                for (int t = 0; t < M; ++t) {
                    const Q8KBlk& xb = X[t]->blk[s];
                    const __m512i x64 = _mm512_loadu_si512((const void*)(xb.qs + h128 * 128 + pair * 64));
                    const __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), qp, x64);
                    const int32_t d0 = hsum_epi32_128_k512(_mm512_castsi512_si128(p));
                    const int32_t d1 = hsum_epi32_128_k512(_mm512_extracti32x4_epi32(p, 1));
                    const int32_t d2 = hsum_epi32_128_k512(_mm512_extracti32x4_epi32(p, 2));
                    const int32_t d3 = hsum_epi32_128_k512(_mm512_extracti32x4_epi32(p, 3));
                    isum[t] += s0 * (d0 - 32 * (int32_t)xb.bsums[bidx + 0])
                             + s1 * (d1 - 32 * (int32_t)xb.bsums[bidx + 1])
                             + s2 * (d2 - 32 * (int32_t)xb.bsums[bidx + 2])
                             + s3 * (d3 - 32 * (int32_t)xb.bsums[bidx + 3]);
                }
            }
        }
        for (int t = 0; t < M; ++t) acc[t] += wd * X[t]->blk[s].d * (float)isum[t];
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

template <int M>
static inline void row_dot_q3k_k512(const uint8_t* row, const GgufActRow* const* X, float* out) {
    float acc[M] = {};
    const __m256i m03 = _mm256_set1_epi8(0x03), m04 = _mm256_set1_epi8(0x04);
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 110;
        const float wd = cvt_f16_f32(gcpu::ld16(b + 108));
        const __m256i hmv = _mm256_loadu_si256((const __m256i*)b);
        const uint8_t* sc12 = b + 96;
        int32_t isum[M] = {};
        for (int n128 = 0; n128 < 2; ++n128) {
            const __m256i qsv = _mm256_loadu_si256((const __m256i*)(b + 32 + n128 * 32));
            for (int pair = 0; pair < 2; ++pair) {
                const int j0 = pair * 2, j1 = pair * 2 + 1;
                const __m256i qu0 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(qsv, 2 * j0), m03),
                    _mm256_and_si256(_mm256_slli_epi16(_mm256_srli_epi16(hmv, 4 * n128 + j0), 2), m04));
                const __m256i qu1 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(qsv, 2 * j1), m03),
                    _mm256_and_si256(_mm256_slli_epi16(_mm256_srli_epi16(hmv, 4 * n128 + j1), 2), m04));
                const __m512i q64 = _mm512_inserti64x4(_mm512_castsi256_si512(qu0), qu1, 1);
                const int is0 = n128 * 8 + pair * 4;
                const int32_t s0 = gcpu::q3k_scale_at(sc12, is0 + 0), s1 = gcpu::q3k_scale_at(sc12, is0 + 1);
                const int32_t s2 = gcpu::q3k_scale_at(sc12, is0 + 2), s3 = gcpu::q3k_scale_at(sc12, is0 + 3);
                for (int t = 0; t < M; ++t) {
                    const Q8KBlk& xb = X[t]->blk[s];
                    const __m512i x64 = _mm512_loadu_si512((const void*)(xb.qs + n128 * 128 + pair * 64));
                    const __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q64, x64);
                    const int32_t d0 = hsum_epi32_128_k512(_mm512_castsi512_si128(p));
                    const int32_t d1 = hsum_epi32_128_k512(_mm512_extracti32x4_epi32(p, 1));
                    const int32_t d2 = hsum_epi32_128_k512(_mm512_extracti32x4_epi32(p, 2));
                    const int32_t d3 = hsum_epi32_128_k512(_mm512_extracti32x4_epi32(p, 3));
                    isum[t] += s0 * (d0 - 4 * (int32_t)xb.bsums[is0 + 0])
                             + s1 * (d1 - 4 * (int32_t)xb.bsums[is0 + 1])
                             + s2 * (d2 - 4 * (int32_t)xb.bsums[is0 + 2])
                             + s3 * (d3 - 4 * (int32_t)xb.bsums[is0 + 3]);
                }
            }
        }
        for (int t = 0; t < M; ++t) acc[t] += wd * X[t]->blk[s].d * (float)isum[t];
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

struct KSignsEven8Lut {
    alignas(64) uint8_t t[128]{};
    constexpr KSignsEven8Lut() {
        for (uint32_t v = 0; v < 128u; ++v) {
            uint32_t p = v;
            p ^= p >> 4; p ^= p >> 2; p ^= p >> 1;
            t[v] = (uint8_t)(v | ((p & 1u) << 7));
        }
    }
};
static constexpr KSignsEven8Lut kSignsEven8Lut{};

template <int M, bool IS_IQ3>
static inline void row_dot_iqxxs_k512(const uint8_t* row, const GgufActRow* const* X, float* out) {
    float acc[M] = {};
    const __m512i zero = _mm512_setzero_si512();
    constexpr size_t SB = IS_IQ3 ? 98u : 66u;
    constexpr float KSCALE = IS_IQ3 ? 0.5f : 0.25f;
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * SB;
        const float wd = cvt_f16_f32(gcpu::ld16(b)) * KSCALE;
        float sb_sum[M] = {};
        for (int ib = 0; ib < 8; ib += 2) {
            uint32_t aux0, aux1;
            __m512i mag;
            if constexpr (!IS_IQ3) {
                const uint8_t* g0 = b + 2 + ib * 8;
                const uint8_t* g1 = g0 + 8;
                aux0 = gcpu::ld32(g0 + 4);
                aux1 = gcpu::ld32(g1 + 4);
                // Assemble ZMM directly in registers to avoid 8-store -> 512-bit-load STLF stall.
                mag = _mm512_set_epi64(
                    (long long)gcpu_tab::iq2xxs_grid[g1[3]], (long long)gcpu_tab::iq2xxs_grid[g1[2]],
                    (long long)gcpu_tab::iq2xxs_grid[g1[1]], (long long)gcpu_tab::iq2xxs_grid[g1[0]],
                    (long long)gcpu_tab::iq2xxs_grid[g0[3]], (long long)gcpu_tab::iq2xxs_grid[g0[2]],
                    (long long)gcpu_tab::iq2xxs_grid[g0[1]], (long long)gcpu_tab::iq2xxs_grid[g0[0]]);
            } else {
                aux0 = gcpu::ld32(b + 66 + ib * 4);
                aux1 = gcpu::ld32(b + 66 + (ib + 1) * 4);
                const uint8_t* qp = b + 2 + ib * 8;
                mag = _mm512_set_epi32(
                    (int)gcpu_tab::iq3xxs_grid[qp[15]], (int)gcpu_tab::iq3xxs_grid[qp[14]],
                    (int)gcpu_tab::iq3xxs_grid[qp[13]], (int)gcpu_tab::iq3xxs_grid[qp[12]],
                    (int)gcpu_tab::iq3xxs_grid[qp[11]], (int)gcpu_tab::iq3xxs_grid[qp[10]],
                    (int)gcpu_tab::iq3xxs_grid[qp[9]],  (int)gcpu_tab::iq3xxs_grid[qp[8]],
                    (int)gcpu_tab::iq3xxs_grid[qp[7]],  (int)gcpu_tab::iq3xxs_grid[qp[6]],
                    (int)gcpu_tab::iq3xxs_grid[qp[5]],  (int)gcpu_tab::iq3xxs_grid[qp[4]],
                    (int)gcpu_tab::iq3xxs_grid[qp[3]],  (int)gcpu_tab::iq3xxs_grid[qp[2]],
                    (int)gcpu_tab::iq3xxs_grid[qp[1]],  (int)gcpu_tab::iq3xxs_grid[qp[0]]);
            }
            const uint32_t sm0 = (uint32_t)kSignsEven8Lut.t[aux0 & 127u]
                               | ((uint32_t)kSignsEven8Lut.t[(aux0 >> 7) & 127u] << 8)
                               | ((uint32_t)kSignsEven8Lut.t[(aux0 >> 14) & 127u] << 16)
                               | ((uint32_t)kSignsEven8Lut.t[(aux0 >> 21) & 127u] << 24);
            const uint32_t sm1 = (uint32_t)kSignsEven8Lut.t[aux1 & 127u]
                               | ((uint32_t)kSignsEven8Lut.t[(aux1 >> 7) & 127u] << 8)
                               | ((uint32_t)kSignsEven8Lut.t[(aux1 >> 14) & 127u] << 16)
                               | ((uint32_t)kSignsEven8Lut.t[(aux1 >> 21) & 127u] << 24);
            const __mmask64 km = (uint64_t)sm0 | ((uint64_t)sm1 << 32);
            const float sc0 = 0.5f + (float)(aux0 >> 28);
            const float sc1 = 0.5f + (float)(aux1 >> 28);
            for (int t = 0; t < M; ++t) {
                const __m512i x64 = _mm512_loadu_si512((const void*)(X[t]->blk[s].qs + ib * 32));
                const __m512i xs = _mm512_mask_sub_epi8(x64, km, zero, x64);
                const __m512i p = _mm512_dpbusd_epi32(zero, mag, xs);
                const int32_t d0 = hsum_epi32_256_k512(_mm512_castsi512_si256(p));
                const int32_t d1 = hsum_epi32_256_k512(_mm512_extracti64x4_epi64(p, 1));
                sb_sum[t] += sc0 * (float)d0 + sc1 * (float)d1;
            }
        }
        for (int t = 0; t < M; ++t) acc[t] += wd * X[t]->blk[s].d * sb_sum[t];
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

// Pure in-register AVX-512 VBMI kernels for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S:
// Compresses each codebook into packed 2-bit (IQ2) or 3-bit (IQ3) lo/hi tables + level LUT,
// decoding 64 codes per superblock (2 rows for IQ2, 1 row for IQ3) via vpermi2b + vpmultishiftqb
// with ZERO scalar table lookups, ZERO GFNI/BMI2, and ZERO horizontal reductions inside the K loop.
struct alignas(64) IqVbmiConst {
    uint16_t word[4][32]{};
    uint32_t pair[4][16]{};
    uint32_t group[8][16]{};
    uint32_t quarter[4][16]{};
    uint8_t shift2[64]{};
    uint8_t shift3[64]{};
    uint8_t sign_ctrl[64]{};
    uint8_t even[64]{};
    uint8_t odd[64]{};
    uint8_t qh_spread[64]{};
    uint8_t qh_m8[64]{};
    uint8_t qh_m9[64]{};
    constexpr IqVbmiConst() {
        for (int q = 0; q < 4; ++q) {
            for (int i = 0; i < 32; ++i) word[q][i] = (uint16_t)(8 * q + i / 4);
            for (int i = 0; i < 16; ++i) {
                pair[q][i] = (uint32_t)(4 * q + (i / 2) % 4 + (i >= 8 ? 16 : 0));
                quarter[q][i] = (uint32_t)(4 * q + i / 4);
            }
        }
        for (int g = 0; g < 8; ++g)
            for (int i = 0; i < 16; ++i) group[g][i] = (uint32_t)(2 * g + i / 8);
        for (int i = 0; i < 64; ++i) {
            const int j = i & 7;
            shift2[i] = (uint8_t)(2 * j);
            shift3[i] = (uint8_t)(j < 4 ? 3 * j : 16 + 3 * (j - 4));
            sign_ctrl[i] = (uint8_t)(j < 4 ? 7 * j : 32 + 7 * (j - 4));
            even[i] = (uint8_t)(2 * i);
            odd[i] = (uint8_t)(2 * i + 1);
            qh_spread[i] = (uint8_t)(i >> 2);
            qh_m8[i] = (uint8_t)(1u << (2 * (i & 3)));
            qh_m9[i] = (uint8_t)(2u << (2 * (i & 3)));
        }
    }
};
static constexpr IqVbmiConst kIqVbmi{};

template <int N, int Bits, typename GridT>
struct alignas(64) IqVbmiBook {
    alignas(64) uint8_t lo[N]{};
    alignas(64) uint8_t hi[N]{};
    alignas(64) uint8_t level[64]{};
    explicit IqVbmiBook(const GridT* grid) {
        constexpr int max_lv = 1 << Bits;
        constexpr int per = (Bits == 2) ? 8 : 4;
        uint8_t lv[max_lv] = {};
        int nlv = 0;
        for (int c = 0; c < N; ++c) {
            const uint64_t g = (uint64_t)grid[c];
            unsigned packed = 0;
            for (int j = 0; j < per; ++j) {
                const uint8_t v = (uint8_t)((g >> (8 * j)) & 0xFFu);
                int l = 0;
                while (l < nlv && lv[l] != v) ++l;
                if (l == nlv && nlv < max_lv) lv[nlv++] = v;
                packed |= (unsigned)l << (Bits * j);
            }
            lo[c] = (uint8_t)(packed & 0xFFu);
            hi[c] = (uint8_t)(packed >> 8);
        }
        for (int i = 0; i < 64; ++i) level[i] = lv[i & (max_lv - 1)];
    }
};

static const IqVbmiBook<256, 2, uint64_t>& iq2xxs_vbmi_book() {
    static const IqVbmiBook<256, 2, uint64_t> b(gcpu_tab::iq2xxs_grid);
    return b;
}
static const IqVbmiBook<512, 2, uint64_t>& iq2xs_vbmi_book() {
    static const IqVbmiBook<512, 2, uint64_t> b(gcpu_tab::iq2xs_grid);
    return b;
}
static const IqVbmiBook<1024, 2, uint64_t>& iq2s_vbmi_book() {
    static const IqVbmiBook<1024, 2, uint64_t> b(gcpu_tab::iq2s_grid);
    return b;
}
static const IqVbmiBook<256, 3, uint32_t>& iq3xxs_vbmi_book() {
    static const IqVbmiBook<256, 3, uint32_t> b(gcpu_tab::iq3xxs_grid);
    return b;
}
static const IqVbmiBook<512, 3, uint32_t>& iq3s_vbmi_book() {
    static const IqVbmiBook<512, 3, uint32_t> b(gcpu_tab::iq3s_grid);
    return b;
}

static inline __m512i vbmi_look256(const uint8_t* t, __m512i c, __mmask64 b7) {
    const __m512i a0 = _mm512_permutex2var_epi8(_mm512_load_si512(t),       c, _mm512_load_si512(t + 64));
    const __m512i a1 = _mm512_permutex2var_epi8(_mm512_load_si512(t + 128), c, _mm512_load_si512(t + 192));
    return _mm512_mask_blend_epi8(b7, a0, a1);
}

static inline __m512i vbmi_look512(const uint8_t* t, __m512i c, __mmask64 b7, __mmask64 b8) {
    return _mm512_mask_blend_epi8(b8, vbmi_look256(t, c, b7), vbmi_look256(t + 256, c, b7));
}

template <int M>
static inline void row_dot_iq2xxs_2rows_k512(const uint8_t* row0, const uint8_t* row1,
                                             const GgufActRow* const* X, float* out0, float* out1) {
    const auto& book = iq2xxs_vbmi_book();
    const __m512i level     = _mm512_load_si512(book.level);
    const __m512i shift2    = _mm512_load_si512(kIqVbmi.shift2);
    const __m512i sign_ctrl = _mm512_load_si512(kIqVbmi.sign_ctrl);
    const __m512i plut0     = _mm512_load_si512(kSignsEven8Lut.t);
    const __m512i plut1     = _mm512_load_si512(kSignsEven8Lut.t + 64);
    const __m512i mask7f    = _mm512_set1_epi8(0x7F);
    const __m512i zero      = _mm512_setzero_si512();
    const __m512i one32     = _mm512_set1_epi32(1);

    __m512 acc[2][M];
    for (int t = 0; t < M; ++t) acc[0][t] = acc[1][t] = _mm512_setzero_ps();

    for (int s = 0; s < 6; ++s) {
        const uint8_t* b0 = row0 + (size_t)s * 66u;
        const uint8_t* b1 = row1 + (size_t)s * 66u;
        const float d0 = cvt_f16_f32(gcpu::ld16(b0)) * 0.125f;
        const float d1 = cvt_f16_f32(gcpu::ld16(b1)) * 0.125f;

        const __m512 a = _mm512_loadu_ps(b0 + 2);
        const __m512 c = _mm512_loadu_ps(b1 + 2);
        const __m512i code = _mm512_castps_si512(_mm512_shuffle_ps(a, c, 0x88));
        const __m512i v    = _mm512_castps_si512(_mm512_shuffle_ps(a, c, 0xDD));
        const __mmask64 b7 = _mm512_movepi8_mask(code);
        const __m512i lo   = vbmi_look256(book.lo, code, b7);
        const __m512i hi   = vbmi_look256(book.hi, code, b7);

        const __m512i s7   = _mm512_and_si512(_mm512_multishift_epi64_epi8(sign_ctrl, v), mask7f);
        alignas(64) uint64_t neg[8];
        _mm512_store_si512(neg, _mm512_permutex2var_epi8(plut0, s7, plut1));

        const __m512i sc_i = _mm512_srli_epi32(v, 28);
        const __m512 sc_f  = _mm512_cvtepi32_ps(_mm512_or_si512(_mm512_add_epi32(sc_i, sc_i), one32));
        const __m512 d_vec = _mm512_castpd_ps(_mm512_mask_blend_pd(
            0xAA, _mm512_castps_pd(_mm512_set1_ps(d0)), _mm512_castps_pd(_mm512_set1_ps(d1))));
        const __m512 s_vec = _mm512_mul_ps(sc_f, d_vec);

        __m512 f[M];
        for (int t = 0; t < M; ++t) f[t] = _mm512_mul_ps(s_vec, _mm512_set1_ps(X[t]->blk[s].d));

        const __m512i u[2] = {_mm512_unpacklo_epi8(lo, hi), _mm512_unpackhi_epi8(lo, hi)};
        for (int q = 0; q < 4; ++q) {
            const __m512i wq  = _mm512_load_si512(kIqVbmi.word[q]);
            const __m512i t0  = _mm512_permutexvar_epi16(wq, u[0]);
            const __m512i t1  = _mm512_permutexvar_epi16(wq, u[1]);
            const __m512i m0  = _mm512_permutexvar_epi8(_mm512_multishift_epi64_epi8(shift2, t0), level);
            const __m512i m1  = _mm512_permutexvar_epi8(_mm512_multishift_epi64_epi8(shift2, t1), level);
            const __mmask64 km0 = (__mmask64)neg[2 * q + 0];
            const __mmask64 km1 = (__mmask64)neg[2 * q + 1];
            const __m512i p0  = _mm512_load_si512(kIqVbmi.group[2 * q + 0]);
            const __m512i p1  = _mm512_load_si512(kIqVbmi.group[2 * q + 1]);
            for (int t = 0; t < M; ++t) {
                const __m512i x64 = _mm512_loadu_si512((const void*)(X[t]->blk[s].qs + q * 64));
                const __m512i xs0 = _mm512_mask_sub_epi8(x64, km0, zero, x64);
                const __m512i xs1 = _mm512_mask_sub_epi8(x64, km1, zero, x64);
                const __m512 d0p  = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, m0, xs0));
                const __m512 d1p  = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, m1, xs1));
                acc[0][t] = _mm512_fmadd_ps(d0p, _mm512_permutexvar_ps(p0, f[t]), acc[0][t]);
                acc[1][t] = _mm512_fmadd_ps(d1p, _mm512_permutexvar_ps(p1, f[t]), acc[1][t]);
            }
        }
    }
    for (int t = 0; t < M; ++t) {
        out0[t] = _mm512_reduce_add_ps(acc[0][t]);
        out1[t] = _mm512_reduce_add_ps(acc[1][t]);
    }
}

template <int M, bool IS_2S>
static inline void row_dot_iq2_xs_s_2rows_k512(const uint8_t* row0, const uint8_t* row1,
                                               const GgufActRow* const* X, float* out0, float* out1) {
    const __m512i level  = _mm512_load_si512(IS_2S ? iq2s_vbmi_book().level : iq2xs_vbmi_book().level);
    const __m512i shift2 = _mm512_load_si512(kIqVbmi.shift2);
    const __m512i zero   = _mm512_setzero_si512();
    const __m512i one32  = _mm512_set1_epi32(1);
    const __m128i m0f128 = _mm_set1_epi8(15);

    __m512 acc[2][M];
    for (int t = 0; t < M; ++t) acc[0][t] = acc[1][t] = _mm512_setzero_ps();

    constexpr size_t BBYTES = IS_2S ? 82u : 74u;
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b0 = row0 + (size_t)s * BBYTES;
        const uint8_t* b1 = row1 + (size_t)s * BBYTES;
        const float d0 = cvt_f16_f32(gcpu::ld16(b0)) * 0.125f;
        const float d1 = cvt_f16_f32(gcpu::ld16(b1)) * 0.125f;

        alignas(64) uint64_t neg[8];
        __m512i lo, hi;
        const uint8_t *sc0, *sc1;
        if constexpr (IS_2S) {
            const auto& book = iq2s_vbmi_book();
            const __m512i code = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(b0 + 2))),
                _mm256_loadu_si256((const __m256i*)(b1 + 2)), 1);
            std::memcpy(neg, b0 + 34, 32);
            std::memcpy(neg + 4, b1 + 34, 32);
            const __m128i qh = _mm_unpacklo_epi64(
                _mm_loadl_epi64((const __m128i*)(b0 + 66)),
                _mm_loadl_epi64((const __m128i*)(b1 + 66)));
            const __m512i qh4 = _mm512_permutexvar_epi8(_mm512_load_si512(kIqVbmi.qh_spread), _mm512_castsi128_si512(qh));
            const __mmask64 b8 = _mm512_test_epi8_mask(qh4, _mm512_load_si512(kIqVbmi.qh_m8));
            const __mmask64 b9 = _mm512_test_epi8_mask(qh4, _mm512_load_si512(kIqVbmi.qh_m9));
            const __mmask64 b7 = _mm512_movepi8_mask(code);
            lo = _mm512_mask_blend_epi8(b9, vbmi_look512(book.lo, code, b7, b8), vbmi_look512(book.lo + 512, code, b7, b8));
            hi = _mm512_mask_blend_epi8(b9, vbmi_look512(book.hi, code, b7, b8), vbmi_look512(book.hi + 512, code, b7, b8));
            sc0 = b0 + 74;
            sc1 = b1 + 74;
        } else {
            const auto& book = iq2xs_vbmi_book();
            const __m512i a = _mm512_loadu_si512((const void*)(b0 + 2));
            const __m512i c = _mm512_loadu_si512((const void*)(b1 + 2));
            const __m512i code = _mm512_permutex2var_epi8(a, _mm512_load_si512(kIqVbmi.even), c);
            const __m512i odd  = _mm512_permutex2var_epi8(a, _mm512_load_si512(kIqVbmi.odd), c);
            const __mmask64 b8 = _mm512_test_epi8_mask(odd, _mm512_set1_epi8(1));
            const __mmask64 b7 = _mm512_movepi8_mask(code);
            lo = vbmi_look512(book.lo, code, b7, b8);
            hi = vbmi_look512(book.hi, code, b7, b8);
            const __m512i s7 = _mm512_and_si512(_mm512_srli_epi16(odd, 1), _mm512_set1_epi8(0x7F));
            _mm512_store_si512(neg, _mm512_permutex2var_epi8(
                _mm512_load_si512(kSignsEven8Lut.t), s7, _mm512_load_si512(kSignsEven8Lut.t + 64)));
            sc0 = b0 + 66;
            sc1 = b1 + 66;
        }

        const __m512i u[2] = {_mm512_unpacklo_epi8(lo, hi), _mm512_unpackhi_epi8(lo, hi)};
        for (int r = 0; r < 2; ++r) {
            const __m128i nb = _mm_loadl_epi64((const __m128i*)(r ? sc1 : sc0));
            const __m128i nibs = _mm_and_si128(_mm_unpacklo_epi8(nb, _mm_srli_epi16(nb, 4)), m0f128);
            const __m512i sc_i = _mm512_cvtepu8_epi32(nibs);
            const __m512 s_vec = _mm512_mul_ps(
                _mm512_cvtepi32_ps(_mm512_or_si512(_mm512_add_epi32(sc_i, sc_i), one32)),
                _mm512_set1_ps(r ? d1 : d0));
            __m512 f[M];
            for (int t = 0; t < M; ++t) f[t] = _mm512_mul_ps(s_vec, _mm512_set1_ps(X[t]->blk[s].d));
            for (int q = 0; q < 4; ++q) {
                const __m512i tv = _mm512_permutexvar_epi16(_mm512_load_si512(kIqVbmi.word[2 * r + q / 2]), u[q & 1]);
                const __m512i mag = _mm512_permutexvar_epi8(_mm512_multishift_epi64_epi8(shift2, tv), level);
                const __mmask64 km = (__mmask64)neg[4 * r + q];
                const __m512i pq = _mm512_load_si512(kIqVbmi.quarter[q]);
                for (int t = 0; t < M; ++t) {
                    const __m512i x64 = _mm512_loadu_si512((const void*)(X[t]->blk[s].qs + q * 64));
                    const __m512i xs  = _mm512_mask_sub_epi8(x64, km, zero, x64);
                    const __m512 dp   = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, mag, xs));
                    acc[r][t] = _mm512_fmadd_ps(dp, _mm512_permutexvar_ps(pq, f[t]), acc[r][t]);
                }
            }
        }
    }
    for (int t = 0; t < M; ++t) {
        out0[t] = _mm512_reduce_add_ps(acc[0][t]);
        out1[t] = _mm512_reduce_add_ps(acc[1][t]);
    }
}

template <int M, bool IS_3S>
static inline void row_dot_iq3_vbmi_k512(const uint8_t* row, const GgufActRow* const* X, float* out) {
    const __m512i level  = _mm512_load_si512(IS_3S ? iq3s_vbmi_book().level : iq3xxs_vbmi_book().level);
    const __m512i shift3 = _mm512_load_si512(kIqVbmi.shift3);
    const __m512i zero   = _mm512_setzero_si512();
    const __m256i one256 = _mm256_set1_epi32(1);

    __m512 acc[M];
    for (int t = 0; t < M; ++t) acc[t] = _mm512_setzero_ps();

    constexpr size_t BBYTES = IS_3S ? 110u : 98u;
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * BBYTES;
        const float wd = cvt_f16_f32(gcpu::ld16(b)) * (IS_3S ? 1.0f : 0.25f);
        const __m512i code = _mm512_loadu_si512((const void*)(b + 2));
        const __mmask64 b7 = _mm512_movepi8_mask(code);

        alignas(32) uint64_t neg[4];
        __m512i lo, hi;
        __m256i sc_i;
        if constexpr (IS_3S) {
            const auto& book = iq3s_vbmi_book();
            uint64_t b8 = 0;
            std::memcpy(&b8, b + 66, 8);
            lo = vbmi_look512(book.lo, code, b7, (__mmask64)b8);
            hi = vbmi_look512(book.hi, code, b7, (__mmask64)b8);
            std::memcpy(neg, b + 74, 32);
            const __m128i nb = _mm_cvtsi32_si128((int)gcpu::ld32(b + 106));
            sc_i = _mm256_cvtepu8_epi32(_mm_and_si128(_mm_unpacklo_epi8(nb, _mm_srli_epi16(nb, 4)), _mm_set1_epi8(15)));
        } else {
            const auto& book = iq3xxs_vbmi_book();
            lo = vbmi_look256(book.lo, code, b7);
            hi = vbmi_look256(book.hi, code, b7);
            const __m256i v = _mm256_loadu_si256((const __m256i*)(b + 66));
            const __m256i s7 = _mm256_and_si256(
                _mm256_multishift_epi64_epi8(_mm256_load_si256((const __m256i*)kIqVbmi.sign_ctrl), v),
                _mm256_set1_epi8(0x7F));
            const __m512i p512 = _mm512_permutex2var_epi8(
                _mm512_load_si512(kSignsEven8Lut.t), _mm512_castsi256_si512(s7), _mm512_load_si512(kSignsEven8Lut.t + 64));
            _mm256_store_si256((__m256i*)neg, _mm512_castsi512_si256(p512));
            sc_i = _mm256_srli_epi32(v, 28);
        }

        const __m256 sf = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_add_epi32(sc_i, sc_i), one256)),
            _mm256_set1_ps(wd));
        __m512 f[M];
        for (int t = 0; t < M; ++t) f[t] = _mm512_castps256_ps512(_mm256_mul_ps(sf, _mm256_set1_ps(X[t]->blk[s].d)));

        const __m512i u0 = _mm512_unpacklo_epi8(lo, hi);
        const __m512i u1 = _mm512_unpackhi_epi8(lo, hi);
        for (int q = 0; q < 4; ++q) {
            const __m512i tv  = _mm512_permutex2var_epi32(u0, _mm512_load_si512(kIqVbmi.pair[q]), u1);
            const __m512i mag = _mm512_permutexvar_epi8(_mm512_multishift_epi64_epi8(shift3, tv), level);
            const __mmask64 km = (__mmask64)neg[q];
            const __m512i pg  = _mm512_load_si512(kIqVbmi.group[q]);
            for (int t = 0; t < M; ++t) {
                const __m512i x64 = _mm512_loadu_si512((const void*)(X[t]->blk[s].qs + q * 64));
                const __m512i xs  = _mm512_mask_sub_epi8(x64, km, zero, x64);
                const __m512 dp   = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, mag, xs));
                acc[t] = _mm512_fmadd_ps(dp, _mm512_permutexvar_ps(pg, f[t]), acc[t]);
            }
        }
    }
    for (int t = 0; t < M; ++t) out[t] = _mm512_reduce_add_ps(acc[t]);
}

template <int M>
static inline void row_dot_q80_k512(const uint8_t* row, const GgufActRow* const* X, float* out) {
    float acc[M] = {};
    const __m512i x80 = _mm512_set1_epi8((char)0x80);
    for (int s = 0; s < 6; ++s) {
        for (int ib = 0; ib < 8; ib += 2) {
            const uint8_t* b0 = row + (size_t)(s * 8 + ib) * 34;
            const uint8_t* b1 = b0 + 34;
            const float d0 = cvt_f16_f32(gcpu::ld16(b0));
            const float d1 = cvt_f16_f32(gcpu::ld16(b1));
            const __m512i q64 = _mm512_xor_si512(
                _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(b0 + 2))),
                                   _mm256_loadu_si256((const __m256i*)(b1 + 2)), 1),
                x80);
            for (int t = 0; t < M; ++t) {
                const Q8KBlk& xb = X[t]->blk[s];
                const __m512i x64 = _mm512_loadu_si512((const void*)(xb.qs + ib * 32));
                const __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q64, x64);
                const int32_t v0 = hsum_epi32_256_k512(_mm512_castsi512_si256(p))
                                 - 128 * ((int32_t)xb.bsums[2 * ib] + (int32_t)xb.bsums[2 * ib + 1]);
                const int32_t v1 = hsum_epi32_256_k512(_mm512_extracti64x4_epi64(p, 1))
                                 - 128 * ((int32_t)xb.bsums[2 * ib + 2] + (int32_t)xb.bsums[2 * ib + 3]);
                acc[t] += xb.d * (d0 * (float)v0 + d1 * (float)v1);
            }
        }
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

template <int M, bool IS_BF16>
static inline void row_dot_fp16bf16_k512(const uint8_t* row, const GgufActRow* const* X, float* out) {
    __m512 acc[M];
    for (int t = 0; t < M; ++t) acc[t] = _mm512_setzero_ps();
    for (int k = 0; k < 1536; k += 16) {
        const __m256i u = _mm256_loadu_si256((const __m256i*)(row + (size_t)k * 2));
        __m512 w;
        if constexpr (IS_BF16) {
            w = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(u), 16));
        } else {
            w = _mm512_cvtph_ps(u);
        }
        for (int t = 0; t < M; ++t) {
            acc[t] = _mm512_fmadd_ps(w, _mm512_loadu_ps(X[t]->f32 + k), acc[t]);
        }
    }
    for (int t = 0; t < M; ++t) out[t] = _mm512_reduce_add_ps(acc[t]);
}

template <int M>
static inline void row_dot_q10_k512(const uint8_t* row, const GgufActRow* const* X, float* out) {
    __m512 acc[M];
    for (int t = 0; t < M; ++t) acc[t] = _mm512_setzero_ps();
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ones8 = _mm512_set1_epi8(1);
    for (int s = 0; s < 6; ++s) {
        for (int h = 0; h < 2; ++h) {
            const uint8_t* blk = row + (size_t)(s * 2 + h) * 18;
            const float wd = cvt_f16_f32(gcpu::ld16(blk));
            uint64_t b0 = 0, b1 = 0;
            std::memcpy(&b0, blk + 2, 8);
            std::memcpy(&b1, blk + 10, 8);
            const __mmask64 km0 = ~b0, km1 = ~b1;
            for (int t = 0; t < M; ++t) {
                const Q8KBlk& xb = X[t]->blk[s];
                const __m512i x0 = _mm512_loadu_si512((const void*)(xb.qs + h * 128));
                const __m512i x1 = _mm512_loadu_si512((const void*)(xb.qs + h * 128 + 64));
                const __m512i xs0 = _mm512_mask_sub_epi8(x0, km0, zero, x0);
                const __m512i xs1 = _mm512_mask_sub_epi8(x1, km1, zero, x1);
                __m512i p = _mm512_dpbusd_epi32(zero, ones8, xs0);
                p = _mm512_dpbusd_epi32(p, ones8, xs1);
                acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), _mm512_set1_ps(wd * xb.d), acc[t]);
            }
        }
    }
    for (int t = 0; t < M; ++t) out[t] = _mm512_reduce_add_ps(acc[t]);
}

template <int M>
static inline void row_dot_q10_2rows_k512(const uint8_t* row0, const uint8_t* row1,
                                          const GgufActRow* const* X, float* out0, float* out1) {
    __m512 acc0[M], acc1[M];
    for (int t = 0; t < M; ++t) acc0[t] = acc1[t] = _mm512_setzero_ps();
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ones8 = _mm512_set1_epi8(1);
    for (int s = 0; s < 6; ++s) {
        for (int h = 0; h < 2; ++h) {
            const uint8_t* blk0 = row0 + (size_t)(s * 2 + h) * 18;
            const uint8_t* blk1 = row1 + (size_t)(s * 2 + h) * 18;
            const float wd0 = cvt_f16_f32(gcpu::ld16(blk0));
            const float wd1 = cvt_f16_f32(gcpu::ld16(blk1));
            uint64_t a0 = 0, a1 = 0, c0 = 0, c1 = 0;
            std::memcpy(&a0, blk0 + 2, 8);
            std::memcpy(&a1, blk0 + 10, 8);
            std::memcpy(&c0, blk1 + 2, 8);
            std::memcpy(&c1, blk1 + 10, 8);
            const __mmask64 km00 = ~a0, km01 = ~a1, km10 = ~c0, km11 = ~c1;
            for (int t = 0; t < M; ++t) {
                const Q8KBlk& xb = X[t]->blk[s];
                const __m512i x0 = _mm512_loadu_si512((const void*)(xb.qs + h * 128));
                const __m512i x1 = _mm512_loadu_si512((const void*)(xb.qs + h * 128 + 64));
                __m512i p0 = _mm512_dpbusd_epi32(zero, ones8, _mm512_mask_sub_epi8(x0, km00, zero, x0));
                p0 = _mm512_dpbusd_epi32(p0, ones8, _mm512_mask_sub_epi8(x1, km01, zero, x1));
                __m512i p1 = _mm512_dpbusd_epi32(zero, ones8, _mm512_mask_sub_epi8(x0, km10, zero, x0));
                p1 = _mm512_dpbusd_epi32(p1, ones8, _mm512_mask_sub_epi8(x1, km11, zero, x1));
                acc0[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), _mm512_set1_ps(wd0 * xb.d), acc0[t]);
                acc1[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), _mm512_set1_ps(wd1 * xb.d), acc1[t]);
            }
        }
    }
    for (int t = 0; t < M; ++t) {
        out0[t] = _mm512_reduce_add_ps(acc0[t]);
        out1[t] = _mm512_reduce_add_ps(acc1[t]);
    }
}

template <int M>
static inline void row_dot_q2k_k512(const uint8_t* row, const GgufActRow* const* X, float* out) {
    float acc[M] = {};
    const __m256i m03 = _mm256_set1_epi8(0x03);
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 84;
        const float wd = cvt_f16_f32(gcpu::ld16(b + 80));
        const float wm = cvt_f16_f32(gcpu::ld16(b + 82));
        int32_t sum_pos[M] = {}, sum_min[M] = {};
        for (int n = 0; n < 2; ++n) {
            const __m256i qsv = _mm256_loadu_si256((const __m256i*)(b + 16 + n * 32));
            for (int pair = 0; pair < 2; ++pair) {
                const int j0 = pair * 2, j1 = pair * 2 + 1;
                const __m256i q0 = _mm256_and_si256(_mm256_srli_epi16(qsv, 2 * j0), m03);
                const __m256i q1 = _mm256_and_si256(_mm256_srli_epi16(qsv, 2 * j1), m03);
                const __m512i q64 = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
                const int is0 = 8 * n + pair * 4;
                const int32_t s0 = b[is0 + 0] & 0x0F, m0 = b[is0 + 0] >> 4;
                const int32_t s1 = b[is0 + 1] & 0x0F, m1 = b[is0 + 1] >> 4;
                const int32_t s2 = b[is0 + 2] & 0x0F, m2 = b[is0 + 2] >> 4;
                const int32_t s3 = b[is0 + 3] & 0x0F, m3 = b[is0 + 3] >> 4;
                for (int t = 0; t < M; ++t) {
                    const Q8KBlk& xb = X[t]->blk[s];
                    const __m512i x64 = _mm512_loadu_si512((const void*)(xb.qs + n * 128 + pair * 64));
                    const __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q64, x64);
                    const int32_t d0 = hsum_epi32_128_k512(_mm512_castsi512_si128(p));
                    const int32_t d1 = hsum_epi32_128_k512(_mm512_extracti32x4_epi32(p, 1));
                    const int32_t d2 = hsum_epi32_128_k512(_mm512_extracti32x4_epi32(p, 2));
                    const int32_t d3 = hsum_epi32_128_k512(_mm512_extracti32x4_epi32(p, 3));
                    sum_pos[t] += s0 * d0 + s1 * d1 + s2 * d2 + s3 * d3;
                    sum_min[t] += m0 * (int32_t)xb.bsums[is0 + 0] + m1 * (int32_t)xb.bsums[is0 + 1]
                                + m2 * (int32_t)xb.bsums[is0 + 2] + m3 * (int32_t)xb.bsums[is0 + 3];
                }
            }
        }
        for (int t = 0; t < M; ++t) acc[t] += (wd * (float)sum_pos[t] - wm * (float)sum_min[t]) * X[t]->blk[s].d;
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

template <int M>
static inline void row_dot_q5k_k512(const uint8_t* row, const GgufActRow* const* X, float* out) {
    float acc[M] = {};
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m10 = _mm256_set1_epi8(0x10);
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 176;
        const float wd = cvt_f16_f32(gcpu::ld16(b));
        const float wm = cvt_f16_f32(gcpu::ld16(b + 2));
        const uint8_t* sc12 = b + 4;
        const __m256i qhv = _mm256_loadu_si256((const __m256i*)(b + 16));
        const uint8_t* qs = b + 48;
        uint8_t sc[8], mn[8];
        for (int ib = 0; ib < 8; ++ib) gcpu::q4k_sc_min(ib, sc12, sc[ib], mn[ib]);
        int32_t sum_pos[M] = {}, sum_min[M] = {};
        for (int g = 0; g < 4; ++g) {
            const __m256i qraw = _mm256_loadu_si256((const __m256i*)(qs + g * 32));
            const __m256i hb0 = _mm256_and_si256(_mm256_slli_epi16(_mm256_srli_epi16(qhv, 2 * g), 4), m10);
            const __m256i hb1 = _mm256_and_si256(_mm256_slli_epi16(_mm256_srli_epi16(qhv, 2 * g + 1), 4), m10);
            const __m256i qlo = _mm256_or_si256(_mm256_and_si256(qraw, m0f), hb0);
            const __m256i qhi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qraw, 4), m0f), hb1);
            const __m512i q64 = _mm512_inserti64x4(_mm512_castsi256_si512(qlo), qhi, 1);
            const int32_t s0 = sc[2 * g], s1 = sc[2 * g + 1];
            const int32_t m0 = mn[2 * g], m1 = mn[2 * g + 1];
            for (int t = 0; t < M; ++t) {
                const Q8KBlk& xb = X[t]->blk[s];
                const __m512i x64 = _mm512_loadu_si512((const void*)(xb.qs + g * 64));
                const __m512i d512 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q64, x64);
                const int32_t d0 = hsum_epi32_256_k512(_mm512_castsi512_si256(d512));
                const int32_t d1 = hsum_epi32_256_k512(_mm512_extracti64x4_epi64(d512, 1));
                sum_pos[t] += s0 * d0 + s1 * d1;
                sum_min[t] += m0 * ((int32_t)xb.bsums[4 * g] + (int32_t)xb.bsums[4 * g + 1])
                            + m1 * ((int32_t)xb.bsums[4 * g + 2] + (int32_t)xb.bsums[4 * g + 3]);
            }
        }
        for (int t = 0; t < M; ++t) acc[t] += (wd * (float)sum_pos[t] - wm * (float)sum_min[t]) * X[t]->blk[s].d;
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

template <int M>
static inline void row_dot_iq2xs_k512(const uint8_t* row, const GgufActRow* const* X, float* out) {
    float acc[M] = {};
    const __m512i zero = _mm512_setzero_si512();
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 74;
        const float wd = cvt_f16_f32(gcpu::ld16(b)) * 0.25f;
        float sb_sum[M] = {};
        for (int ib = 0; ib < 8; ib += 2) {
            alignas(64) uint64_t mag8[8];
            uint32_t sm0 = 0, sm1 = 0;
            for (int l = 0; l < 4; ++l) {
                const uint16_t va = gcpu::ld16(b + 2 + (ib * 4 + l) * 2);
                const uint16_t vb = gcpu::ld16(b + 2 + ((ib + 1) * 4 + l) * 2);
                mag8[l] = gcpu_tab::iq2xs_grid[va & 511u];
                mag8[4 + l] = gcpu_tab::iq2xs_grid[vb & 511u];
                sm0 |= gcpu::ksigns_even8(va >> 9) << (8 * l);
                sm1 |= gcpu::ksigns_even8(vb >> 9) << (8 * l);
            }
            const __m512i mag = _mm512_load_si512((const void*)mag8);
            const __mmask64 km = (uint64_t)sm0 | ((uint64_t)sm1 << 32);
            const float sc0 = 0.5f + (float)(b[66 + ib] & 0xFu);
            const float sc1 = 0.5f + (float)(b[66 + ib] >> 4);
            const float sc2 = 0.5f + (float)(b[66 + ib + 1] & 0xFu);
            const float sc3 = 0.5f + (float)(b[66 + ib + 1] >> 4);
            for (int t = 0; t < M; ++t) {
                const __m512i x64 = _mm512_loadu_si512((const void*)(X[t]->blk[s].qs + ib * 32));
                const __m512i xs = _mm512_mask_sub_epi8(x64, km, zero, x64);
                const __m512i p = _mm512_dpbusd_epi32(zero, mag, xs);
                const int32_t d0 = hsum_epi32_128_k512(_mm512_castsi512_si128(p));
                const int32_t d1 = hsum_epi32_128_k512(_mm512_extracti32x4_epi32(p, 1));
                const int32_t d2 = hsum_epi32_128_k512(_mm512_extracti32x4_epi32(p, 2));
                const int32_t d3 = hsum_epi32_128_k512(_mm512_extracti32x4_epi32(p, 3));
                sb_sum[t] += sc0 * (float)d0 + sc1 * (float)d1 + sc2 * (float)d2 + sc3 * (float)d3;
            }
        }
        for (int t = 0; t < M; ++t) acc[t] += wd * X[t]->blk[s].d * sb_sum[t];
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

template <int M>
static inline void row_dot_iq2s_k512(const uint8_t* row, const GgufActRow* const* X, float* out) {
    float acc[M] = {};
    const __m512i zero = _mm512_setzero_si512();
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 82;
        const float wd = cvt_f16_f32(gcpu::ld16(b)) * 0.25f;
        float sb_sum[M] = {};
        for (int ib = 0; ib < 8; ib += 2) {
            const uint32_t qh0 = (uint32_t)b[66 + ib], qh1 = (uint32_t)b[66 + ib + 1];
            const uint8_t* qp0 = b + 2 + ib * 4;
            const uint8_t* qp1 = qp0 + 4;
            alignas(64) uint64_t mag8[8] = {
                gcpu_tab::iq2s_grid[(uint32_t)qp0[0] | ((qh0 << 8) & 0x300u)],
                gcpu_tab::iq2s_grid[(uint32_t)qp0[1] | ((qh0 << 6) & 0x300u)],
                gcpu_tab::iq2s_grid[(uint32_t)qp0[2] | ((qh0 << 4) & 0x300u)],
                gcpu_tab::iq2s_grid[(uint32_t)qp0[3] | ((qh0 << 2) & 0x300u)],
                gcpu_tab::iq2s_grid[(uint32_t)qp1[0] | ((qh1 << 8) & 0x300u)],
                gcpu_tab::iq2s_grid[(uint32_t)qp1[1] | ((qh1 << 6) & 0x300u)],
                gcpu_tab::iq2s_grid[(uint32_t)qp1[2] | ((qh1 << 4) & 0x300u)],
                gcpu_tab::iq2s_grid[(uint32_t)qp1[3] | ((qh1 << 2) & 0x300u)]};
            const __m512i mag = _mm512_load_si512((const void*)mag8);
            const uint32_t sm0 = gcpu::ld32(b + 34 + ib * 4);
            const uint32_t sm1 = gcpu::ld32(b + 34 + (ib + 1) * 4);
            const __mmask64 km = (uint64_t)sm0 | ((uint64_t)sm1 << 32);
            const float sc0 = 0.5f + (float)(b[74 + ib] & 0xFu);
            const float sc1 = 0.5f + (float)(b[74 + ib] >> 4);
            const float sc2 = 0.5f + (float)(b[74 + ib + 1] & 0xFu);
            const float sc3 = 0.5f + (float)(b[74 + ib + 1] >> 4);
            for (int t = 0; t < M; ++t) {
                const __m512i x64 = _mm512_loadu_si512((const void*)(X[t]->blk[s].qs + ib * 32));
                const __m512i xs = _mm512_mask_sub_epi8(x64, km, zero, x64);
                const __m512i p = _mm512_dpbusd_epi32(zero, mag, xs);
                const int32_t d0 = hsum_epi32_128_k512(_mm512_castsi512_si128(p));
                const int32_t d1 = hsum_epi32_128_k512(_mm512_extracti32x4_epi32(p, 1));
                const int32_t d2 = hsum_epi32_128_k512(_mm512_extracti32x4_epi32(p, 2));
                const int32_t d3 = hsum_epi32_128_k512(_mm512_extracti32x4_epi32(p, 3));
                sb_sum[t] += sc0 * (float)d0 + sc1 * (float)d1 + sc2 * (float)d2 + sc3 * (float)d3;
            }
        }
        for (int t = 0; t < M; ++t) acc[t] += wd * X[t]->blk[s].d * sb_sum[t];
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

template <int M>
static inline void row_dot_iq3s_k512(const uint8_t* row, const GgufActRow* const* X, float* out) {
    float acc[M] = {};
    const __m512i zero = _mm512_setzero_si512();
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 110;
        const float wd = cvt_f16_f32(gcpu::ld16(b));
        int32_t isum[M] = {};
        for (int ib = 0; ib < 8; ib += 2) {
            const uint32_t qh0 = (uint32_t)b[66 + ib], qh1 = (uint32_t)b[66 + ib + 1];
            const uint8_t* qp0 = b + 2 + ib * 8;
            const uint8_t* qp1 = qp0 + 8;
            alignas(64) uint32_t mag16[16];
            for (int l = 0; l < 4; ++l) {
                mag16[2 * l + 0]     = gcpu_tab::iq3s_grid[(uint32_t)qp0[2 * l + 0] | ((qh0 << (8 - 2 * l)) & 256u)];
                mag16[2 * l + 1]     = gcpu_tab::iq3s_grid[(uint32_t)qp0[2 * l + 1] | ((qh0 << (7 - 2 * l)) & 256u)];
                mag16[8 + 2 * l + 0] = gcpu_tab::iq3s_grid[(uint32_t)qp1[2 * l + 0] | ((qh1 << (8 - 2 * l)) & 256u)];
                mag16[8 + 2 * l + 1] = gcpu_tab::iq3s_grid[(uint32_t)qp1[2 * l + 1] | ((qh1 << (7 - 2 * l)) & 256u)];
            }
            const __m512i mag = _mm512_load_si512((const void*)mag16);
            const uint32_t sm0 = gcpu::ld32(b + 74 + ib * 4);
            const uint32_t sm1 = gcpu::ld32(b + 74 + (ib + 1) * 4);
            const __mmask64 km = (uint64_t)sm0 | ((uint64_t)sm1 << 32);
            const uint8_t scb = b[106 + (ib >> 1)];
            const int32_t sc0 = 1 + 2 * (int)(scb & 0xFu);
            const int32_t sc1 = 1 + 2 * (int)(scb >> 4);
            for (int t = 0; t < M; ++t) {
                const __m512i x64 = _mm512_loadu_si512((const void*)(X[t]->blk[s].qs + ib * 32));
                const __m512i xs = _mm512_mask_sub_epi8(x64, km, zero, x64);
                const __m512i p = _mm512_dpbusd_epi32(zero, mag, xs);
                const int32_t d0 = hsum_epi32_256_k512(_mm512_castsi512_si256(p));
                const int32_t d1 = hsum_epi32_256_k512(_mm512_extracti64x4_epi64(p, 1));
                isum[t] += sc0 * d0 + sc1 * d1;
            }
        }
        for (int t = 0; t < M; ++t) acc[t] += wd * X[t]->blk[s].d * (float)isum[t];
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

template <int M>
static inline void row_dot_iq4xs_k512(const uint8_t* row, const GgufActRow* const* X, float* out) {
    float acc[M] = {};
    const __m128i lut = _mm_xor_si128(_mm_loadu_si128((const __m128i*)gcpu_tab::kvalues_iq4nl), _mm_set1_epi8((char)0x80));
    const __m128i m0f = _mm_set1_epi8(0x0F);
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 136;
        const float wd = cvt_f16_f32(gcpu::ld16(b));
        const uint16_t sh = gcpu::ld16(b + 2);
        int32_t isum[M] = {};
        for (int ib = 0; ib < 8; ib += 2) {
            const uint8_t sl = b[4 + (ib >> 1)];
            const int32_t ls0 = ((int)(sl & 0xFu) | (int)(((sh >> (2 * ib)) & 3u) << 4)) - 32;
            const int32_t ls1 = ((int)(sl >> 4)   | (int)(((sh >> (2 * (ib + 1))) & 3u) << 4)) - 32;
            const __m128i raw0 = _mm_loadu_si128((const __m128i*)(b + 8 + ib * 16));
            const __m128i raw1 = _mm_loadu_si128((const __m128i*)(b + 8 + (ib + 1) * 16));
            const __m256i w0 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_shuffle_epi8(lut, _mm_and_si128(raw0, m0f))),
                _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw0, 4), m0f)), 1);
            const __m256i w1 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_shuffle_epi8(lut, _mm_and_si128(raw1, m0f))),
                _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw1, 4), m0f)), 1);
            const __m512i q64 = _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1);
            for (int t = 0; t < M; ++t) {
                const Q8KBlk& xb = X[t]->blk[s];
                const __m512i x64 = _mm512_loadu_si512((const void*)(xb.qs + ib * 32));
                const __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q64, x64);
                const int32_t v0 = hsum_epi32_256_k512(_mm512_castsi512_si256(p))
                                 - 128 * ((int32_t)xb.bsums[2 * ib] + (int32_t)xb.bsums[2 * ib + 1]);
                const int32_t v1 = hsum_epi32_256_k512(_mm512_extracti64x4_epi64(p, 1))
                                 - 128 * ((int32_t)xb.bsums[2 * ib + 2] + (int32_t)xb.bsums[2 * ib + 3]);
                isum[t] += ls0 * v0 + ls1 * v1;
            }
        }
        for (int t = 0; t < M; ++t) acc[t] += wd * X[t]->blk[s].d * (float)isum[t];
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

template <int M>
static inline void row_dot_iq4nl_k512(const uint8_t* row, const GgufActRow* const* X, float* out) {
    float acc[M] = {};
    const __m128i lut = _mm_xor_si128(_mm_loadu_si128((const __m128i*)gcpu_tab::kvalues_iq4nl), _mm_set1_epi8((char)0x80));
    const __m128i m0f = _mm_set1_epi8(0x0F);
    for (int s = 0; s < 6; ++s) {
        for (int ib = 0; ib < 8; ib += 2) {
            const uint8_t* b0 = row + (size_t)(s * 8 + ib) * 18;
            const uint8_t* b1 = b0 + 18;
            const float d0 = cvt_f16_f32(gcpu::ld16(b0));
            const float d1 = cvt_f16_f32(gcpu::ld16(b1));
            const __m128i raw0 = _mm_loadu_si128((const __m128i*)(b0 + 2));
            const __m128i raw1 = _mm_loadu_si128((const __m128i*)(b1 + 2));
            const __m256i w0 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_shuffle_epi8(lut, _mm_and_si128(raw0, m0f))),
                _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw0, 4), m0f)), 1);
            const __m256i w1 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_shuffle_epi8(lut, _mm_and_si128(raw1, m0f))),
                _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw1, 4), m0f)), 1);
            const __m512i q64 = _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1);
            for (int t = 0; t < M; ++t) {
                const Q8KBlk& xb = X[t]->blk[s];
                const __m512i x64 = _mm512_loadu_si512((const void*)(xb.qs + ib * 32));
                const __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q64, x64);
                const int32_t v0 = hsum_epi32_256_k512(_mm512_castsi512_si256(p))
                                 - 128 * ((int32_t)xb.bsums[2 * ib] + (int32_t)xb.bsums[2 * ib + 1]);
                const int32_t v1 = hsum_epi32_256_k512(_mm512_extracti64x4_epi64(p, 1))
                                 - 128 * ((int32_t)xb.bsums[2 * ib + 2] + (int32_t)xb.bsums[2 * ib + 3]);
                acc[t] += xb.d * (d0 * (float)v0 + d1 * (float)v1);
            }
        }
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

template <int CODE, int M>
static void rows_m_gguf_k512(const uint8_t* W, int nrows, const GgufActRow* const* X, float* out, int pf) {
    const size_t rb = gguf_cpu_row_bytes(CODE, 1536);
    int r = 0;
    if constexpr (CODE == GCPU_Q1_0 || CODE == GCPU_IQ2_XXS || CODE == GCPU_IQ2_XS || CODE == GCPU_IQ2_S) {
        for (; r + 1 < nrows; r += 2) {
            if (pf && r + pf + 1 < nrows) {
                const char* pp = (const char*)(W + (size_t)(r + pf) * rb);
                for (size_t o = 0; o < 2 * rb; o += 64) _mm_prefetch(pp + o, _MM_HINT_T0);
            }
            float o0[M], o1[M];
            const uint8_t* r0 = W + (size_t)r * rb;
            const uint8_t* r1 = r0 + rb;
            if constexpr (CODE == GCPU_Q1_0)         row_dot_q10_2rows_k512<M>(r0, r1, X, o0, o1);
            else if constexpr (CODE == GCPU_IQ2_XXS) row_dot_iq2xxs_2rows_k512<M>(r0, r1, X, o0, o1);
            else if constexpr (CODE == GCPU_IQ2_XS)  row_dot_iq2_xs_s_2rows_k512<M, false>(r0, r1, X, o0, o1);
            else                                     row_dot_iq2_xs_s_2rows_k512<M, true>(r0, r1, X, o0, o1);
            for (int i = 0; i < M; ++i) {
                out[(size_t)i * nrows + r]     = o0[i];
                out[(size_t)i * nrows + r + 1] = o1[i];
            }
        }
    }
    for (; r < nrows; ++r) {
        if (pf && r + pf < nrows) {
            const char* pp = (const char*)(W + (size_t)(r + pf) * rb);
            for (size_t o = 0; o < rb; o += 64) _mm_prefetch(pp + o, _MM_HINT_T0);
        }
        float o[M];
        const uint8_t* rp = W + (size_t)r * rb;
        if constexpr (CODE == GCPU_Q1_0)         row_dot_q10_k512<M>(rp, X, o);
        else if constexpr (CODE == GCPU_Q2_K)    row_dot_q2k_k512<M>(rp, X, o);
        else if constexpr (CODE == GCPU_Q3_K)    row_dot_q3k_k512<M>(rp, X, o);
        else if constexpr (CODE == GCPU_Q4_K)    row_dot_q4k_k512<M>(rp, X, o);
        else if constexpr (CODE == GCPU_Q5_K)    row_dot_q5k_k512<M>(rp, X, o);
        else if constexpr (CODE == GCPU_Q6_K)    row_dot_q6k_k512<M>(rp, X, o);
        else if constexpr (CODE == GCPU_IQ2_XXS) row_dot_iqxxs_k512<M, false>(rp, X, o);
        else if constexpr (CODE == GCPU_IQ2_XS)  row_dot_iq2xs_k512<M>(rp, X, o);
        else if constexpr (CODE == GCPU_IQ2_S)   row_dot_iq2s_k512<M>(rp, X, o);
        else if constexpr (CODE == GCPU_IQ3_XXS) row_dot_iq3_vbmi_k512<M, false>(rp, X, o);
        else if constexpr (CODE == GCPU_IQ3_S)   row_dot_iq3_vbmi_k512<M, true>(rp, X, o);
        else if constexpr (CODE == GCPU_IQ4_NL)  row_dot_iq4nl_k512<M>(rp, X, o);
        else if constexpr (CODE == GCPU_IQ4_XS)  row_dot_iq4xs_k512<M>(rp, X, o);
        else if constexpr (CODE == GCPU_Q8_0)    row_dot_q80_k512<M>(rp, X, o);
        else if constexpr (CODE == GCPU_BF16)    row_dot_fp16bf16_k512<M, true>(rp, X, o);
        else if constexpr (CODE == GCPU_F16)     row_dot_fp16bf16_k512<M, false>(rp, X, o);
        for (int i = 0; i < M; ++i) out[(size_t)i * nrows + r] = o[i];
    }
}

template <int CODE>
static void rows_fmt_gguf_k512(const uint8_t* W, int nrows, const GgufActRow* const* X, int m, float* out, int pf) {
    for (int g0 = 0; g0 < m; g0 += 8) {
        const int mg = std::min(8, m - g0);
        const GgufActRow* const* x = X + g0;
        float* o = out + (size_t)g0 * nrows;
        switch (mg) {
            case 1: rows_m_gguf_k512<CODE, 1>(W, nrows, x, o, pf); break;
            case 2: rows_m_gguf_k512<CODE, 2>(W, nrows, x, o, pf); break;
            case 3: rows_m_gguf_k512<CODE, 3>(W, nrows, x, o, pf); break;
            case 4: rows_m_gguf_k512<CODE, 4>(W, nrows, x, o, pf); break;
            case 5: rows_m_gguf_k512<CODE, 5>(W, nrows, x, o, pf); break;
            case 6: rows_m_gguf_k512<CODE, 6>(W, nrows, x, o, pf); break;
            case 7: rows_m_gguf_k512<CODE, 7>(W, nrows, x, o, pf); break;
            default: rows_m_gguf_k512<CODE, 8>(W, nrows, x, o, pf); break;
        }
    }
}

}  // namespace

void rows_gemm_gguf(int code, const uint8_t* W, int nrows, const GgufActRow* const* X, int m, float* out, int pf_rows) {
    switch (code) {
        case GCPU_Q1_0:    rows_fmt_gguf_k512<GCPU_Q1_0>(W, nrows, X, m, out, pf_rows); break;
        case GCPU_Q2_K:    rows_fmt_gguf_k512<GCPU_Q2_K>(W, nrows, X, m, out, pf_rows); break;
        case GCPU_Q3_K:    rows_fmt_gguf_k512<GCPU_Q3_K>(W, nrows, X, m, out, pf_rows); break;
        case GCPU_Q4_K:    rows_fmt_gguf_k512<GCPU_Q4_K>(W, nrows, X, m, out, pf_rows); break;
        case GCPU_Q5_K:    rows_fmt_gguf_k512<GCPU_Q5_K>(W, nrows, X, m, out, pf_rows); break;
        case GCPU_Q6_K:    rows_fmt_gguf_k512<GCPU_Q6_K>(W, nrows, X, m, out, pf_rows); break;
        case GCPU_IQ2_XXS: rows_fmt_gguf_k512<GCPU_IQ2_XXS>(W, nrows, X, m, out, pf_rows); break;
        case GCPU_IQ2_XS:  rows_fmt_gguf_k512<GCPU_IQ2_XS>(W, nrows, X, m, out, pf_rows); break;
        case GCPU_IQ2_S:   rows_fmt_gguf_k512<GCPU_IQ2_S>(W, nrows, X, m, out, pf_rows); break;
        case GCPU_IQ3_XXS: rows_fmt_gguf_k512<GCPU_IQ3_XXS>(W, nrows, X, m, out, pf_rows); break;
        case GCPU_IQ3_S:   rows_fmt_gguf_k512<GCPU_IQ3_S>(W, nrows, X, m, out, pf_rows); break;
        case GCPU_IQ4_NL:  rows_fmt_gguf_k512<GCPU_IQ4_NL>(W, nrows, X, m, out, pf_rows); break;
        case GCPU_IQ4_XS:  rows_fmt_gguf_k512<GCPU_IQ4_XS>(W, nrows, X, m, out, pf_rows); break;
        case GCPU_Q8_0:    rows_fmt_gguf_k512<GCPU_Q8_0>(W, nrows, X, m, out, pf_rows); break;
        case GCPU_BF16:    rows_fmt_gguf_k512<GCPU_BF16>(W, nrows, X, m, out, pf_rows); break;
        case GCPU_F16:     rows_fmt_gguf_k512<GCPU_F16>(W, nrows, X, m, out, pf_rows); break;
        default: break;
    }
}

HY4_K512_POP

}  // namespace k512
}  // namespace hy4

#endif  // x86_64 && !HY4_NO_FAST
