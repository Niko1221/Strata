// src/ling32/ling32_cpu_expert.cpp - see ling32_cpu_expert.hpp
#include "ling32_cpu_expert.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define LING32_CPU_AVX2 1
#endif

namespace strata::ling32 {

namespace {

float half_to_float(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, bits;
    if (exp == 0) {
        if (man == 0) bits = sign;
        else {   // subnormal
            exp = 1;
            while (!(man & 0x400u)) { man <<= 1; --exp; }
            man &= 0x3FFu;
            bits = sign | ((exp + 112u) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// the 256 weights of one superblock payload as floats q[lane * 8 + j] -> qT[j * 32 + lane]
template <int CODE>
inline void unpack_q(const uint8_t* pl, float* qT) {
    constexpr float kHalf = CODE == 4 ? 7.5f : CODE == 5 ? 15.5f : CODE == 6 ? 31.5f : 0.0f;
    for (int idx = 0; idx < 256; ++idx) {
        const int lane = idx >> 3, j = idx & 7;
        float q;
        if (CODE == 8) {
            q = static_cast<float>(static_cast<int8_t>(pl[idx]));
        } else {
            const uint32_t byte = pl[idx >> 1];
            uint32_t v = (idx & 1) ? (byte >> 4) : (byte & 0xFu);
            if (CODE == 5) v |= ((pl[128 + (idx >> 3)] >> (idx & 7)) & 1u) << 4;
            else if (CODE == 6) v |= ((pl[128 + (idx >> 2)] >> (2 * (idx & 3))) & 3u) << 4;
            q = static_cast<float>(v) - kHalf;
        }
        qT[j * 32 + lane] = q;
    }
}

template <int CODE>
void rows_exact(const uint8_t* W, int nsb, int r0, int r1, const float* xT, float* out) {
    constexpr int kBytes = cpu_sk_bytes(CODE);
    alignas(32) float qT[256];
    for (int r = r0; r < r1; ++r) {
        const uint8_t* rowp = W + static_cast<size_t>(r) * nsb * kBytes;
#if LING32_CPU_AVX2
        __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = rowp + static_cast<size_t>(sb) * kBytes;
            const float D = half_to_float(static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
            unpack_q<CODE>(blk + 6, qT);
            const float* x = xT + static_cast<size_t>(sb) * 256;
            __m256 s[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
            for (int j = 0; j < 8; ++j)
                for (int v = 0; v < 4; ++v) s[v] = _mm256_fmadd_ps(_mm256_load_ps(qT + j * 32 + v * 8), _mm256_loadu_ps(x + j * 32 + v * 8), s[v]);
            for (int v = 0; v < 4; ++v) {
                const float eff = D * (static_cast<float>(blk[2 + v]) / 255.0f);
                acc[v] = _mm256_fmadd_ps(_mm256_set1_ps(eff), s[v], acc[v]);
            }
        }
        alignas(32) float lane[32];
        for (int v = 0; v < 4; ++v) _mm256_store_ps(lane + v * 8, acc[v]);
#else
        float lane[32] = {};
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = rowp + static_cast<size_t>(sb) * kBytes;
            const float D = half_to_float(static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
            unpack_q<CODE>(blk + 6, qT);
            const float* x = xT + static_cast<size_t>(sb) * 256;
            for (int l = 0; l < 32; ++l) {
                float s = 0.0f;
                for (int j = 0; j < 8; ++j) s = std::fmaf(qT[j * 32 + l], x[j * 32 + l], s);
                const float eff = D * (static_cast<float>(blk[2 + (l >> 3)]) / 255.0f);
                lane[l] = std::fmaf(eff, s, lane[l]);
            }
        }
#endif
        for (int o = 16; o >= 1; o >>= 1)
            for (int l = 0; l < o; ++l) lane[l] = lane[l] + lane[l + o];
        out[r] = lane[0];
    }
}

#if LING32_CPU_AVX2
// The same arithmetic as rows_exact (same q values, same fma order, same accumulation), but the 256 weights of a superblock are unpacked with vector shifts instead of 256 scalar
// steps: lane l of a superblock owns 8 consecutive weights, which sit in one 32-bit word (code 4: nibble j of dword l; code 5: the same plus bit j of byte l of the second plane;
// code 6: the same plus 2 bits j of word16 l), so q_j for 8 lanes is (word >> 4j) & 15 [| (hi >> j) & 1 << 4].  Integer -> float conversion and the - kHalf are exact, so the result is bit-identical.
template <int CODE>
void rows_fast(const uint8_t* W, int nsb, int r0, int r1, const float* xT, float* out) {
    constexpr int kBytes = cpu_sk_bytes(CODE);
    constexpr float kHalf = CODE == 4 ? 7.5f : CODE == 5 ? 15.5f : 31.5f;
    const __m256 vhalf = _mm256_set1_ps(kHalf);
    const __m256i m15 = _mm256_set1_epi32(15);
    const __m256i m1 = _mm256_set1_epi32(1);
    const __m256i m3 = _mm256_set1_epi32(3);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* rowp = W + static_cast<size_t>(r) * nsb * kBytes;
        __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = rowp + static_cast<size_t>(sb) * kBytes;
            if (sb + 2 < nsb) _mm_prefetch(reinterpret_cast<const char*>(blk + 2 * kBytes), _MM_HINT_T0);
            const float D = _cvtsh_ss(static_cast<unsigned short>(blk[0] | (blk[1] << 8)));
            const uint8_t* pl = blk + 6;
            const float* x = xT + static_cast<size_t>(sb) * 256;
            __m256i d[4], h[4];
            for (int v = 0; v < 4; ++v) {
                d[v] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + v * 32));
                if (CODE == 5) h[v] = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(pl + 128 + v * 8)));
                if (CODE == 6) h[v] = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pl + 128 + v * 16)));
            }
            __m256 s[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
#define L32_STEP(J)                                                                                              \
    for (int v = 0; v < 4; ++v) {                                                                                \
        __m256i qi = _mm256_and_si256(_mm256_srli_epi32(d[v], 4 * (J)), m15);                                   \
        if (CODE == 5) qi = _mm256_or_si256(qi, _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h[v], (J)), m1), 4));          \
        if (CODE == 6) qi = _mm256_or_si256(qi, _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(h[v], 2 * (J)), m3), 4));      \
        const __m256 q = _mm256_sub_ps(_mm256_cvtepi32_ps(qi), vhalf);                                           \
        s[v] = _mm256_fmadd_ps(q, _mm256_loadu_ps(x + (J) * 32 + v * 8), s[v]);                                  \
    }
            L32_STEP(0) L32_STEP(1) L32_STEP(2) L32_STEP(3) L32_STEP(4) L32_STEP(5) L32_STEP(6) L32_STEP(7)
#undef L32_STEP
            for (int v = 0; v < 4; ++v) {
                const float eff = D * (static_cast<float>(blk[2 + v]) / 255.0f);
                acc[v] = _mm256_fmadd_ps(_mm256_set1_ps(eff), s[v], acc[v]);
            }
        }
        alignas(32) float lane[32];
        for (int v = 0; v < 4; ++v) _mm256_store_ps(lane + v * 8, acc[v]);
        for (int o = 16; o >= 1; o >>= 1)
            for (int l = 0; l < o; ++l) lane[l] = lane[l] + lane[l + o];
        out[r] = lane[0];
    }
}

// S8_K (code 8): same arithmetic and FMA order as rows_exact<8>, unpacking 8 lanes x 8 int8 weights in registers
// without the 256-step scalar unpack_q<8> + stack qT[256] round-trip. Integer -> float is exact, so bit-identical.
void rows_fast_s8(const uint8_t* W, int nsb, int r0, int r1, const float* xT, float* out) {
    constexpr int kBytes = cpu_sk_bytes(8);
    const __m256i perm = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* rowp = W + static_cast<size_t>(r) * nsb * kBytes;
        __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = rowp + static_cast<size_t>(sb) * kBytes;
            if (sb + 2 < nsb) _mm_prefetch(reinterpret_cast<const char*>(blk + 2 * kBytes), _MM_HINT_T0);
            const float D = _cvtsh_ss(static_cast<unsigned short>(blk[0] | (blk[1] << 8)));
            const uint8_t* pl = blk + 6;
            const float* x = xT + static_cast<size_t>(sb) * 256;
            __m256i dlo[4], dhi[4];
            for (int v = 0; v < 4; ++v) {
                const __m256 r0 = _mm256_loadu_ps(reinterpret_cast<const float*>(pl + v * 64));
                const __m256 r1 = _mm256_loadu_ps(reinterpret_cast<const float*>(pl + v * 64 + 32));
                const __m256i tlo = _mm256_castps_si256(_mm256_shuffle_ps(r0, r1, _MM_SHUFFLE(2, 0, 2, 0)));
                const __m256i thi = _mm256_castps_si256(_mm256_shuffle_ps(r0, r1, _MM_SHUFFLE(3, 1, 3, 1)));
                dlo[v] = _mm256_permutevar8x32_epi32(tlo, perm);
                dhi[v] = _mm256_permutevar8x32_epi32(thi, perm);
            }
            __m256 s[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
#define L32_S8_STEP(DREG, J, SH)                                                                                  \
    for (int v = 0; v < 4; ++v) {                                                                                 \
        const __m256i qi = _mm256_srai_epi32(_mm256_slli_epi32(DREG[v], (SH)), 24);                               \
        s[v] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(qi), _mm256_loadu_ps(x + (J) * 32 + v * 8), s[v]);              \
    }
            L32_S8_STEP(dlo, 0, 24)
            L32_S8_STEP(dlo, 1, 16)
            L32_S8_STEP(dlo, 2, 8)
            L32_S8_STEP(dlo, 3, 0)
            L32_S8_STEP(dhi, 4, 24)
            L32_S8_STEP(dhi, 5, 16)
            L32_S8_STEP(dhi, 6, 8)
            L32_S8_STEP(dhi, 7, 0)
#undef L32_S8_STEP
            for (int v = 0; v < 4; ++v) {
                const float eff = D * (static_cast<float>(blk[2 + v]) / 255.0f);
                acc[v] = _mm256_fmadd_ps(_mm256_set1_ps(eff), s[v], acc[v]);
            }
        }
        alignas(32) float lane[32];
        for (int v = 0; v < 4; ++v) _mm256_store_ps(lane + v * 8, acc[v]);
        for (int o = 16; o >= 1; o >>= 1)
            for (int l = 0; l < o; ++l) lane[l] = lane[l] + lane[l + o];
        out[r] = lane[0];
    }
}
#endif

}  // namespace

void sk_transpose_x(const float* x, int K, float* xT) {
    for (int sb = 0; sb < K / 256; ++sb)
        for (int lane = 0; lane < 32; ++lane)
            for (int j = 0; j < 8; ++j) xT[sb * 256 + j * 32 + lane] = x[sb * 256 + lane * 8 + j];
}

void sk_rows_exact(const uint8_t* W, int code, int nsb, int r0, int r1, const float* xT, float* out) {
#if LING32_CPU_AVX2
    static const bool ref_kernel = [] { const char* e = std::getenv("STRATA_L32_CPU_KERNEL"); return e && std::strcmp(e, "ref") == 0; }();   // =ref: the first (scalar unpack) kernel, for A/B runs
    if (!ref_kernel) {
        switch (code) {
        case 4: rows_fast<4>(W, nsb, r0, r1, xT, out); return;
        case 5: rows_fast<5>(W, nsb, r0, r1, xT, out); return;
        case 6: rows_fast<6>(W, nsb, r0, r1, xT, out); return;
        case 8: rows_fast_s8(W, nsb, r0, r1, xT, out); return;
        default: break;
        }
    }
#endif
    switch (code) {
    case 4: rows_exact<4>(W, nsb, r0, r1, xT, out); break;
    case 5: rows_exact<5>(W, nsb, r0, r1, xT, out); break;
    case 6: rows_exact<6>(W, nsb, r0, r1, xT, out); break;
    default: rows_exact<8>(W, nsb, r0, r1, xT, out); break;
    }
}

}  // namespace strata::ling32
