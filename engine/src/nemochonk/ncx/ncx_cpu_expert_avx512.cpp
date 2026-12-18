// ncx_cpu_expert_avx512.cpp - AVX-512 (F/BW/VL/DQ + BMI2) row kernels for the CPU expert path, called only after a
// runtime CPU check. Float activations, 16 weights per register:
//   S2_E8P: two (idx, sign) pairs -> two 8-float magnitude rows (table) in one zmm, the 16 sign bits (pext of the
//           pair word) negate via a masked subtract
//   S3_K:   16 weights = one u32 of 2-bit fields + one u16 of high bits -> shifted per lane, merged with one
//           ternlog into a 4-bit index of a 16-float (q-3.5) LUT (vpermps)
//   MXFP4:  16 nibble bytes -> u8->u32 -> vpermps of the 16 E2M1 floats for the low and the high nibbles, against a
//           per-call even/odd de-interleaved copy of x (no nibble interleave in the weight path)
#include "ncx_cpu_expert_impl.hpp"

#include <immintrin.h>

namespace ncx::cpux {

namespace {

inline float sb_scale(const uint8_t* sb, int j) {
    const float D = _cvtsh_ss((unsigned short)(sb[0] | (sb[1] << 8)));
    return D * ((float)sb[2 + j] * (1.0f / 255.0f));
}

inline uint32_t ld32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint32_t ld16(const uint8_t* p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8); }

inline float row_e8p(const Tables& T, const uint8_t* rowp, int nsb, const float* x) {
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    const __m512 zero = _mm512_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* sb = rowp + (size_t)s * 70;
        const uint8_t* q = sb + 6;
        const float* xs = x + s * 256;
        for (int j = 0; j < 4; ++j) {
            __m512 b[4];
            for (int u = 0; u < 4; ++u) {
                const int h = 4 * j + u;
                const uint32_t v = ld32(q + 4 * h);
                const __m512 m = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_load_ps(T.e8p_mag[v & 0xFFu])),
                                                    _mm256_load_ps(T.e8p_mag[(v >> 16) & 0xFFu]), 1);
                const __mmask16 k = (__mmask16)_pext_u32(v, 0xFF00FF00u);
                const __m512 w = _mm512_mask_sub_ps(m, k, zero, m);
                b[u] = _mm512_mul_ps(w, _mm512_loadu_ps(xs + 16 * h));
            }
            const __m512 blk = _mm512_add_ps(_mm512_add_ps(b[0], b[1]), _mm512_add_ps(b[2], b[3]));
            if (j & 1) acc1 = _mm512_fmadd_ps(blk, _mm512_set1_ps(sb_scale(sb, j)), acc1);
            else acc0 = _mm512_fmadd_ps(blk, _mm512_set1_ps(sb_scale(sb, j)), acc0);
        }
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

inline float row_s3(const uint8_t* rowp, int nsb, const float* x) {
    const __m512i sh2 = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i sh1 = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m512i three = _mm512_set1_epi32(3);
    const __m512 lut = _mm512_setr_ps(-3.5f, -2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f, 3.5f,
                                      -3.5f, -2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f, 3.5f);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    for (int s = 0; s < nsb; ++s) {
        const uint8_t* sb = rowp + (size_t)s * 102;
        const uint8_t* lo = sb + 6;
        const uint8_t* hi = sb + 70;
        const float* xs = x + s * 256;
        for (int j = 0; j < 4; ++j) {
            __m512 b[4];
            for (int u = 0; u < 4; ++u) {
                const int h = 4 * j + u;
                const __m512i A = _mm512_srlv_epi32(_mm512_set1_epi32((int)ld32(lo + 4 * h)), sh2);
                const __m512i B = _mm512_srlv_epi32(_mm512_set1_epi32((int)(ld16(hi + 2 * h) << 2)), sh1);
                const __m512i idx = _mm512_ternarylogic_epi32(A, B, three, 0xE4);  // (A & 3) | (B & ~3)
                const __m512 w = _mm512_permutexvar_ps(idx, lut);
                b[u] = _mm512_mul_ps(w, _mm512_loadu_ps(xs + 16 * h));
            }
            const __m512 blk = _mm512_add_ps(_mm512_add_ps(b[0], b[1]), _mm512_add_ps(b[2], b[3]));
            if (j & 1) acc1 = _mm512_fmadd_ps(blk, _mm512_set1_ps(sb_scale(sb, j)), acc1);
            else acc0 = _mm512_fmadd_ps(blk, _mm512_set1_ps(sb_scale(sb, j)), acc0);
        }
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

inline __m512 mx_blk(const uint8_t* wp, const float* xp, __m512 lut) {
    const __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)wp));
    const __m512 wl = _mm512_permutexvar_ps(v, lut);                          // vpermps uses index bits 3:0
    const __m512 wh = _mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), lut);
    return _mm512_fmadd_ps(wl, _mm512_load_ps(xp), _mm512_mul_ps(wh, _mm512_load_ps(xp + 16)));
}

inline float row_mx(const Tables& T, const uint8_t* w, const uint8_t* sc, int K, const float* xp) {
    const __m512 lut = _mm512_setr_ps(0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    const int nb = K >> 5;
    for (int b = 0; b < nb; b += 2) {
        acc0 = _mm512_fmadd_ps(mx_blk(w + 16 * b, xp + 32 * b, lut), _mm512_set1_ps(T.mx_one[sc[b]]), acc0);
        acc1 = _mm512_fmadd_ps(mx_blk(w + 16 * (b + 1), xp + 32 * (b + 1), lut), _mm512_set1_ps(T.mx_one[sc[b + 1]]), acc1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

}  // namespace

void rows_dot_avx512(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows, const float* x,
                     float* out) {
    if (code == DC_MX && (K & 63) == 0 && K <= 8192) {
        // even/odd de-interleave of x per 32-block: xp[32b + i] = x[32b + 2i], xp[32b + 16 + i] = x[32b + 2i + 1]
        alignas(64) float xp[8192];
        const __m512i ie = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        const __m512i io = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
        for (int b = 0; b < K; b += 32) {
            const __m512 a = _mm512_loadu_ps(x + b), c = _mm512_loadu_ps(x + b + 16);
            _mm512_store_ps(xp + b, _mm512_permutex2var_ps(a, ie, c));
            _mm512_store_ps(xp + b + 16, _mm512_permutex2var_ps(a, io, c));
        }
        const size_t rb = (size_t)(K >> 1), sb = (size_t)(K >> 5);
        const uint8_t* scb = base + (size_t)rows * rb;
        for (int i = 0; i < nrows; ++i) {
            const int r = r0 + i;
            out[i] = row_mx(T, base + (size_t)r * rb, scb + (size_t)r * sb, K, xp);
        }
        return;
    }
    if ((code == DC_E8P || code == DC_S3) && (K & 255) == 0) {
        const int nsb = K >> 8;
        const size_t rowb = (size_t)nsb * (size_t)sb_bytes(code);
        for (int i = 0; i < nrows; ++i) {
            const uint8_t* rowp = base + (size_t)(r0 + i) * rowb;
            out[i] = code == DC_E8P ? row_e8p(T, rowp, nsb, x) : row_s3(rowp, nsb, x);
        }
        return;
    }
    rows_dot_avx2(T, code, base, rows, K, r0, nrows, x, out);
}

}  // namespace ncx::cpux
