// src/ling32/ling32_cpu_expert.cpp - see ling32_cpu_expert.hpp
#include "ling32_cpu_expert.hpp"

#include <cmath>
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

}  // namespace

void sk_transpose_x(const float* x, int K, float* xT) {
    for (int sb = 0; sb < K / 256; ++sb)
        for (int lane = 0; lane < 32; ++lane)
            for (int j = 0; j < 8; ++j) xT[sb * 256 + j * 32 + lane] = x[sb * 256 + lane * 8 + j];
}

void sk_rows_exact(const uint8_t* W, int code, int nsb, int r0, int r1, const float* xT, float* out) {
    switch (code) {
    case 4: rows_exact<4>(W, nsb, r0, r1, xT, out); break;
    case 5: rows_exact<5>(W, nsb, r0, r1, xT, out); break;
    case 6: rows_exact<6>(W, nsb, r0, r1, xT, out); break;
    default: rows_exact<8>(W, nsb, r0, r1, xT, out); break;
    }
}

}  // namespace strata::ling32
