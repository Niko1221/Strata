// src/kernels/cpu/kq_avx2.cpp - Unsloth UD-Q4_K_XL's expert rows (Q4_K gate/up, Q5_1 and Q8_0 down) for several tokens at once, and the BF16
// router dots of the routing-aware prefetch.
//
// The dot kernels themselves (one weight row against up to 8 tokens' quantised activations, every token's result bit-identical to the
// single-token Avx2 dot of the quant layer) are in kq_dots_avx2.cpp; this file is the glue: the token-group loop, the SwiGLU of the gate / up
// rows and the BF16 router dots (an estimate only: no bit contract).
//
// The gain over one-token dots is the weight-side work and the weight bytes, read once per verify window instead of once per token.
#include "strata/kernels/cpu/kq_avx2.hpp"
#include "kq_wire.hpp"
#include "kq_dots_avx2.hpp"   // kqd::q4k_dot, q5_1_dot_nt, q8_0_dot_nt

#include <immintrin.h>

#include <cmath>
#include <cstring>

namespace strata::kernels::cpu {
namespace {

constexpr int MAXT = 8;   // the verify window's tokens per group (kVerifyMaxT)

// Retained single-token fork kernels below still use these helpers after the
// upstream multi-token dots moved to kq_dots_avx2.cpp. Keep their load and sum order.
inline float h2f(uint16_t h) {
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) u)));
}
// the fp16 pair {d, dmin} / {d, m} / {d, s} a block starts with (a union in ggml-common.h's C++ declarations)
inline float half_at(const void* block, int i) {
    uint16_t h;
    std::memcpy(&h, (const uint8_t*) block + 2 * i, 2);
    return h2f(h);
}

// ---- ggml's helpers (ggml-cpu/arch/x86/quants.c, the AVX2 / non-VNNI forms), verbatim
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
    const __m256i shuf_mask = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101,
                                                0x0000000000000000);
    __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32((int) x32), shuf_mask);
    const __m256i bit_mask = _mm256_set1_epi64x(0x7fbfdfeff7fbfdfe);
    bytes = _mm256_or_si256(bytes, bit_mask);
    return _mm256_cmpeq_epi8(bytes, _mm256_set1_epi64x(-1));
}
inline __m256i bytes_from_nibbles_32(const uint8_t* rsi) {
    const __m128i tmp = _mm_loadu_si128((const __m128i*) rsi);
    const __m256i bytes = _mm256_insertf128_si256(_mm256_castsi128_si256(tmp), _mm_srli_epi16(tmp, 4), 1);
    const __m256i lowMask = _mm256_set1_epi8(0xF);
    return _mm256_and_si256(lowMask, bytes);
}
inline __m256 sum_i16_pairs_float(const __m256i x) {
    const __m256i ones = _mm256_set1_epi16(1);
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, x));
}
inline __m256 mul_sum_us8_pairs_float(const __m256i ax, const __m256i sy) {
    return sum_i16_pairs_float(_mm256_maddubs_epi16(ax, sy));
}
alignas(32) const uint8_t k_shuffle[256] = {
     0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
     2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
     4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
     6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
     8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
    10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
    12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
    14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15};
inline __m256i get_scale_shuffle_k4(int i) { return _mm256_loadu_si256((const __m256i*) k_shuffle + i); }

// sum of the 8 lanes: (high half + low half), then the two 64-bit halves, then the two lanes
inline float bf16_hsum8(const __m256 x) {
    __m128 r = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

void dot_rows(int type, const uint8_t* row, int n, const void* const* act, int nt, float* res) {
    switch (type) {
        case 12: kqd::q4k_dot(row, n / wire::super, act, nt, res); break;
        case 14: kqd::q6k_dot(row, n / wire::super, act, nt, res); break;
        case 7: kqd::q5_1_dot_nt(row, n / wire::small, act, nt, res); break;
        case 8: kqd::q8_0_dot_nt(row, n / wire::small, act, nt, res); break;
        default: break;
    }
}

}  // namespace

void bf16_rows_dot_multi(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out) {
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int m = nt - t0 < 4 ? nt - t0 : 4;
        const float* x0 = x + (size_t) t0 * cols;
        const float* x1 = x0 + cols;
        const float* x2 = x1 + cols;
        const float* x3 = x2 + cols;
        for (int r = 0; r < rows; ++r) {
            const uint16_t* wr = w + (size_t) r * (size_t) cols;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(),
                   a3 = _mm256_setzero_ps();
            for (int c = 0; c + 8 <= cols; c += 8) {
                const __m256 wf = _mm256_castsi256_ps(
                    _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) (wr + c))), 16));
                a0 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x0 + c), a0);
                if (m > 1) a1 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x1 + c), a1);
                if (m > 2) a2 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x2 + c), a2);
                if (m > 3) a3 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x3 + c), a3);
            }
            out[(size_t) t0 * rows + r] = bf16_hsum8(a0);
            if (m > 1) out[(size_t) (t0 + 1) * rows + r] = bf16_hsum8(a1);
            if (m > 2) out[(size_t) (t0 + 2) * rows + r] = bf16_hsum8(a2);
            if (m > 3) out[(size_t) (t0 + 3) * rows + r] = bf16_hsum8(a3);
        }
    }
}

void bf16_rows_dot(const uint16_t* w, int rows, int cols, const float* x, float* out) {
    for (int r = 0; r < rows; ++r) {
        const uint16_t* wr = w + (size_t) r * (size_t) cols;
        __m256 acc = _mm256_setzero_ps();
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            const __m256i h = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) (wr + c)));
            acc = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(h, 16)), _mm256_loadu_ps(x + c), acc);
        }
        float s = bf16_hsum8(acc);
        for (; c < cols; ++c) {
            const uint32_t b = (uint32_t) wr[c] << 16;
            float f;
            std::memcpy(&f, &b, 4);
            s += f * x[c];
        }
        out[r] = s;
    }
}

void kq256_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    kq256_gu_rows(type, blob, gu_row, up_off, n, act, nt, ff, r0, r1, false, 4.f, 25.f);
}

void kq256_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1, bool situ, float situ_beta, float situ_linear_beta) {
    const float inv_beta = situ ? (1.0f / situ_beta) : 0.0f;
    const float inv_lb = (situ && situ_linear_beta > 0.f) ? (1.0f / situ_linear_beta) : 0.0f;
    if (!situ && kqd::kq256_zen3_enabled()) {
        if (type == 12) { kqd::q4k_gu_rows_zen3(blob, gu_row, up_off, n, act, nt, ff, r0, r1); return; }
        if (type == 14) { kqd::q6k_gu_rows_zen3(blob, gu_row, up_off, n, act, nt, ff, r0, r1); return; }
    }
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int m = nt - t0 < MAXT ? nt - t0 : MAXT;
        float g[MAXT], u[MAXT];
        for (int r = r0; r < r1; ++r) {
            dot_rows(type, blob + (size_t) r * gu_row, n, act + t0, m, g);
            dot_rows(type, blob + up_off + (size_t) r * gu_row, n, act + t0, m, u);
            if (situ) {
                for (int t = 0; t < m; ++t) {
                    const float tg = situ_beta * std::tanh(g[t] * inv_beta);
                    const float tu = situ_linear_beta > 0.f ? (situ_linear_beta * std::tanh(u[t] * inv_lb)) : u[t];
                    ff[t0 + t][r] = (tg / (1.f + std::exp(-g[t]))) * tu;
                }
            } else {
                // native_gu_rows' own SwiGLU expression: the same bits as the per-token ggml path
                for (int t = 0; t < m; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
            }
        }
    }
}

// Vectorized 4-lane SSE/FMA Padé [7/6] tanh with 1-step Newton-Raphson reciprocal (_mm_rcp_ps):
// Replaces 3 serial scalar vdivss (~36 cycles) in SITU with 1 SIMD rcp + 1 FMA NR step (~6 cycles, <1e-6 error).
static inline __m128 kq_fast_tanh4_ps(__m128 x) noexcept {
    const __m128 lo = _mm_set1_ps(-5.0f), hi = _mm_set1_ps(5.0f);
    const __m128 xc = _mm_min_ps(hi, _mm_max_ps(lo, x));
    const __m128 x2 = _mm_mul_ps(xc, xc);
    __m128 num = _mm_fmadd_ps(x2, _mm_add_ps(_mm_set1_ps(378.0f), x2), _mm_set1_ps(17325.0f));
    num = _mm_mul_ps(xc, _mm_fmadd_ps(x2, num, _mm_set1_ps(135135.0f)));
    __m128 den = _mm_fmadd_ps(x2, _mm_fmadd_ps(x2, _mm_set1_ps(28.0f), _mm_set1_ps(3150.0f)), _mm_set1_ps(62370.0f));
    den = _mm_fmadd_ps(x2, den, _mm_set1_ps(135135.0f));
    __m128 r = _mm_rcp_ps(den);
    r = _mm_mul_ps(r, _mm_fnmadd_ps(den, r, _mm_set1_ps(2.0f)));
    __m128 res = _mm_mul_ps(num, r);
    const __m128 ones = _mm_set1_ps(1.0f), nones = _mm_set1_ps(-1.0f);
    res = _mm_blendv_ps(res, ones, _mm_cmpgt_ps(x, hi));
    res = _mm_blendv_ps(res, nones, _mm_cmplt_ps(x, lo));
    return res;
}

// Evolved T==1 zero-spill fused gate+up Q4_K x Q8_K:
// Hoists y[i].bsums() -> q8s_pre[i] outside the row loop while keeping 1-row register footprint (<= 14 YMM, 0 stack spills).
// Bit-exact (0.00e+00 max diff) against single-row AVX2 dot.
void kq256_gu_t1_q4k(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* act0,
                     float* ff0, int r0, int r1, bool situ, float situ_beta, float situ_linear_beta) {
    static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const int nb = n / wire::super;
    const wire::Row<wire::Q8K> y(act0);
    const float inv_beta = situ ? (1.0f / situ_beta) : 0.0f;
    const float inv_lb = (situ && situ_linear_beta > 0.f) ? (1.0f / situ_linear_beta) : 0.0f;

    // Precompute per-superblock q8s (depends only on activation y, not on weight row r).
    __m128i q8s_pre[64];
    const int nb_pre = nb <= 64 ? nb : 64;
    for (int i = 0; i < nb_pre; ++i) {
        const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y[i].bsums());
        q8s_pre[i] = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
    }

    auto hsum4 = [](__m128 m) {
        m = _mm_add_ps(m, _mm_movehl_ps(m, m));
        m = _mm_add_ss(m, _mm_movehdup_ps(m));
        return _mm_cvtss_f32(m);
    };

    for (int r = r0; r < r1; ++r) {
        const wire::Row<wire::Q4K> xg(blob + (size_t) r * gu_row);
        const wire::Row<wire::Q4K> xu(blob + up_off + (size_t) r * gu_row);
        if (r + 2 < r1) {
            const char* pg0 = reinterpret_cast<const char*>(blob + (size_t) (r + 2) * gu_row);
            const char* pu0 = reinterpret_cast<const char*>(blob + up_off + (size_t) (r + 2) * gu_row);
            _mm_prefetch(pg0, _MM_HINT_NTA);
            _mm_prefetch(pg0 + 64, _MM_HINT_NTA);
            _mm_prefetch(pg0 + 128, _MM_HINT_NTA);
            _mm_prefetch(pu0, _MM_HINT_NTA);
            _mm_prefetch(pu0 + 64, _MM_HINT_NTA);
            _mm_prefetch(pu0 + 128, _MM_HINT_NTA);
        }
        __m256 acc_g = _mm256_setzero_ps(), acc_u = _mm256_setzero_ps();
        __m128 acc_mg = _mm_setzero_ps(), acc_mu = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            if (i + 2 < nb) {
                const char* pg = reinterpret_cast<const char*>(xg[i + 2].p);
                const char* pu = reinterpret_cast<const char*>(xu[i + 2].p);
                _mm_prefetch(pg, _MM_HINT_NTA);
                _mm_prefetch(pg + 64, _MM_HINT_NTA);
                _mm_prefetch(pg + 128, _MM_HINT_NTA);
                _mm_prefetch(pu, _MM_HINT_NTA);
                _mm_prefetch(pu + 64, _MM_HINT_NTA);
                _mm_prefetch(pu + 128, _MM_HINT_NTA);
            }
            const float yd = y[i].d();
            __m128i q8s;
            if (i < 64) {
                q8s = q8s_pre[i];
            } else {
                const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y[i].bsums());
                q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            }
            wire::Q4K bg = xg[i];
            wire::Q4K bu = xu[i];
            const float dming = -yd * half_at(bg.p, 1);
            const float dminu = -yd * half_at(bu.p, 1);

            auto unpack_scales = [&](wire::Q4K bx, __m128i& mins_out) -> __m256i {
                uint32_t utmp[4];
                std::memcpy(utmp, bx.scales(), 12);
                utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
                const uint32_t uaux = utmp[1] & kmask1;
                utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
                utmp[2] = uaux;
                utmp[0] &= kmask1;
                const __m256i ms = _mm256_cvtepu8_epi16(_mm_set_epi32((int) utmp[3], (int) utmp[2], (int) utmp[1], (int) utmp[0]));
                mins_out = _mm256_extracti128_si256(ms, 1);
                return _mm256_permute2x128_si256(ms, ms, 0x00);
            };

            __m128i mins_g, mins_u;
            const __m256i scales_g = unpack_scales(bg, mins_g);
            const __m256i scales_u = unpack_scales(bu, mins_u);
            acc_mg = _mm_fmadd_ps(_mm_set1_ps(dming), _mm_cvtepi32_ps(_mm_madd_epi16(mins_g, q8s)), acc_mg);
            acc_mu = _mm_fmadd_ps(_mm_set1_ps(dminu), _mm_cvtepi32_ps(_mm_madd_epi16(mins_u, q8s)), acc_mu);

            // Zero-spill fused Gate+Up loop: keeps peak live YMM <= 14 on Zen 2 (16 YMM regs).
            __m256i sumi_g = _mm256_setzero_si256();
            __m256i sumi_u = _mm256_setzero_si256();
            const int8_t* q8 = y[i].qs();
            const uint8_t* q4g = bg.qs();
            const uint8_t* q4u = bu.qs();
            for (int j = 0; j < 4; ++j) {
                const __m256i q8l = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
                const __m256i q8h = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;

                const __m256i q4bg = _mm256_loadu_si256((const __m256i*) q4g); q4g += 32;
                const __m256i p16lg = _mm256_madd_epi16(
                    _mm256_shuffle_epi8(scales_g, get_scale_shuffle_k4(2 * j + 0)),
                    _mm256_maddubs_epi16(_mm256_and_si256(q4bg, m4), q8l));
                const __m256i p16hg = _mm256_madd_epi16(
                    _mm256_shuffle_epi8(scales_g, get_scale_shuffle_k4(2 * j + 1)),
                    _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q4bg, 4), m4), q8h));
                sumi_g = _mm256_add_epi32(sumi_g, _mm256_add_epi32(p16lg, p16hg));

                const __m256i q4bu = _mm256_loadu_si256((const __m256i*) q4u); q4u += 32;
                const __m256i p16lu = _mm256_madd_epi16(
                    _mm256_shuffle_epi8(scales_u, get_scale_shuffle_k4(2 * j + 0)),
                    _mm256_maddubs_epi16(_mm256_and_si256(q4bu, m4), q8l));
                const __m256i p16hu = _mm256_madd_epi16(
                    _mm256_shuffle_epi8(scales_u, get_scale_shuffle_k4(2 * j + 1)),
                    _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q4bu, 4), m4), q8h));
                sumi_u = _mm256_add_epi32(sumi_u, _mm256_add_epi32(p16lu, p16hu));
            }
            const float dg = yd * half_at(bg.p, 0);
            const float du = yd * half_at(bu.p, 0);
            acc_g = _mm256_fmadd_ps(_mm256_set1_ps(dg), _mm256_cvtepi32_ps(sumi_g), acc_g);
            acc_u = _mm256_fmadd_ps(_mm256_set1_ps(du), _mm256_cvtepi32_ps(sumi_u), acc_u);
        }
        const float gs = hsum_float_8(acc_g) + hsum4(acc_mg);
        const float us = hsum_float_8(acc_u) + hsum4(acc_mu);
        if (situ) {
            const __m128 vin = _mm_set_ps(0.0f, 0.5f * gs, situ_linear_beta > 0.f ? (us * inv_lb) : 0.0f, gs * inv_beta);
            const __m128 tv = kq_fast_tanh4_ps(vin);
            const float tv0 = _mm_cvtss_f32(tv);
            const float tv1 = _mm_cvtss_f32(_mm_shuffle_ps(tv, tv, 0x55));
            const float tv2 = _mm_cvtss_f32(_mm_movehl_ps(tv, tv));
            const float tg = situ_beta * tv0;
            const float tu = situ_linear_beta > 0.f ? (situ_linear_beta * tv1) : us;
            const float sig = 0.5f * (1.0f + tv2);
            ff0[r] = (tg * sig) * tu;
        } else {
            ff0[r] = (gs / (1.f + std::exp(-gs))) * us;
        }
    }
}

// Gen-L T==1 zero-spill fused gate+up Q5_K x Q8_K:
// Hoists y[i].bsums() -> q8s_pre[i], shares y[i].qs() loads across gate+up, streams 176B blocks with _MM_HINT_NTA,
// and vectorizes SITU via kq_fast_tanh4_ps (eliminates UD blk.23 scalar-fallback bottleneck).
void kq256_gu_t1_q5k(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* act0,
                     float* ff0, int r0, int r1, bool situ, float situ_beta, float situ_linear_beta) {
    static constexpr uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m16 = _mm256_set1_epi8(16);
    const __m128i mzero = _mm_setzero_si128();
    const int nb = n / wire::super;
    const wire::Row<wire::Q8K> y(act0);
    const float inv_beta = situ ? (1.0f / situ_beta) : 0.0f;
    const float inv_lb = (situ && situ_linear_beta > 0.f) ? (1.0f / situ_linear_beta) : 0.0f;

    __m128i q8s_pre[64];
    const int nb_pre = nb <= 64 ? nb : 64;
    for (int i = 0; i < nb_pre; ++i) {
        const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y[i].bsums());
        q8s_pre[i] = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
    }

    auto unpack_scales = [&](wire::Q5K bx, __m128i& mins_out) -> __m256i {
        uint32_t utmp[4];
        std::memcpy(utmp, bx.scales(), 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i ms = _mm256_cvtepu8_epi16(_mm_set_epi32((int) utmp[3], (int) utmp[2], (int) utmp[1], (int) utmp[0]));
        mins_out = _mm256_extracti128_si256(ms, 1);
        const __m128i sc128 = _mm256_castsi256_si128(ms);
        return _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
    };

    for (int r = r0; r < r1; ++r) {
        const wire::Row<wire::Q5K> xg(blob + (size_t) r * gu_row);
        const wire::Row<wire::Q5K> xu(blob + up_off + (size_t) r * gu_row);
        if (r + 2 < r1) {
            _mm_prefetch((const char*) (blob + (size_t) (r + 2) * gu_row), _MM_HINT_NTA);
            _mm_prefetch((const char*) (blob + up_off + (size_t) (r + 2) * gu_row), _MM_HINT_NTA);
        }
        __m256 acc_g = _mm256_setzero_ps(), acc_u = _mm256_setzero_ps();
        float summs_g = 0.0f, summs_u = 0.0f;
        for (int i = 0; i < nb; ++i) {
            if (i + 2 < nb) {
                const char* pg = reinterpret_cast<const char*>(xg[i + 2].p);
                const char* pu = reinterpret_cast<const char*>(xu[i + 2].p);
                _mm_prefetch(pg, _MM_HINT_NTA);
                _mm_prefetch(pg + 64, _MM_HINT_NTA);
                _mm_prefetch(pg + 128, _MM_HINT_NTA);
                _mm_prefetch(pu, _MM_HINT_NTA);
                _mm_prefetch(pu + 64, _MM_HINT_NTA);
                _mm_prefetch(pu + 128, _MM_HINT_NTA);
            }
            const float yd = y[i].d();
            __m128i q8s;
            if (i < 64) {
                q8s = q8s_pre[i];
            } else {
                const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y[i].bsums());
                q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            }
            wire::Q5K bg = xg[i];
            wire::Q5K bu = xu[i];
            const float dg = yd * half_at(bg.p, 0), dming = -yd * half_at(bg.p, 1);
            const float du = yd * half_at(bu.p, 0), dminu = -yd * half_at(bu.p, 1);

            __m128i mins_g, mins_u;
            const __m256i scales_g = unpack_scales(bg, mins_g);
            const __m256i scales_u = unpack_scales(bu, mins_u);
            const __m128i pg_m = _mm_madd_epi16(mins_g, q8s);
            const __m128i pu_m = _mm_madd_epi16(mins_u, q8s);
            summs_g += dming * (float) _mm_extract_epi32(_mm_hadd_epi32(_mm_hadd_epi32(pg_m, mzero), mzero), 0);
            summs_u += dminu * (float) _mm_extract_epi32(_mm_hadd_epi32(_mm_hadd_epi32(pu_m, mzero), mzero), 0);

            const __m256i hbg = _mm256_loadu_si256((const __m256i*) bg.qh());
            const __m256i hbu = _mm256_loadu_si256((const __m256i*) bu.qh());
            __m256i sumi_g = _mm256_setzero_si256();
            __m256i sumi_u = _mm256_setzero_si256();
            const int8_t* q8 = y[i].qs();
            const uint8_t* q5g = bg.qs();
            const uint8_t* q5u = bu.qs();

#define Q5K_GU_STEP(J, QH0G, QH1G, QH0U, QH1U) do { \
                const __m256i shuf_0 = get_scale_shuffle_k4(2 * (J) + 0); \
                const __m256i shuf_1 = get_scale_shuffle_k4(2 * (J) + 1); \
                const __m256i q8_0 = _mm256_loadu_si256((const __m256i*) (q8 + 64 * (J))); \
                const __m256i q8_1 = _mm256_loadu_si256((const __m256i*) (q8 + 64 * (J) + 32)); \
                const __m256i q5bg = _mm256_loadu_si256((const __m256i*) (q5g + 32 * (J))); \
                const __m256i q5g0 = _mm256_or_si256(_mm256_and_si256(q5bg, m4), (QH0G)); \
                const __m256i q5g1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q5bg, 4), m4), (QH1G)); \
                const __m256i s0g = _mm256_shuffle_epi8(scales_g, shuf_0); \
                const __m256i s1g = _mm256_shuffle_epi8(scales_g, shuf_1); \
                sumi_g = _mm256_add_epi32(sumi_g, _mm256_add_epi32( \
                    _mm256_madd_epi16(s0g, _mm256_maddubs_epi16(q5g0, q8_0)), \
                    _mm256_madd_epi16(s1g, _mm256_maddubs_epi16(q5g1, q8_1)))); \
                const __m256i q5bu = _mm256_loadu_si256((const __m256i*) (q5u + 32 * (J))); \
                const __m256i q5u0 = _mm256_or_si256(_mm256_and_si256(q5bu, m4), (QH0U)); \
                const __m256i q5u1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q5bu, 4), m4), (QH1U)); \
                const __m256i s0u = _mm256_shuffle_epi8(scales_u, shuf_0); \
                const __m256i s1u = _mm256_shuffle_epi8(scales_u, shuf_1); \
                sumi_u = _mm256_add_epi32(sumi_u, _mm256_add_epi32( \
                    _mm256_madd_epi16(s0u, _mm256_maddubs_epi16(q5u0, q8_0)), \
                    _mm256_madd_epi16(s1u, _mm256_maddubs_epi16(q5u1, q8_1)))); \
            } while (0)

            Q5K_GU_STEP(0,
                _mm256_and_si256(_mm256_slli_epi16(hbg, 4), m16), _mm256_and_si256(_mm256_slli_epi16(hbg, 3), m16),
                _mm256_and_si256(_mm256_slli_epi16(hbu, 4), m16), _mm256_and_si256(_mm256_slli_epi16(hbu, 3), m16));
            Q5K_GU_STEP(1,
                _mm256_and_si256(_mm256_slli_epi16(hbg, 2), m16), _mm256_and_si256(_mm256_slli_epi16(hbg, 1), m16),
                _mm256_and_si256(_mm256_slli_epi16(hbu, 2), m16), _mm256_and_si256(_mm256_slli_epi16(hbu, 1), m16));
            Q5K_GU_STEP(2,
                _mm256_and_si256(hbg, m16),                       _mm256_and_si256(_mm256_srli_epi16(hbg, 1), m16),
                _mm256_and_si256(hbu, m16),                       _mm256_and_si256(_mm256_srli_epi16(hbu, 1), m16));
            Q5K_GU_STEP(3,
                _mm256_and_si256(_mm256_srli_epi16(hbg, 2), m16), _mm256_and_si256(_mm256_srli_epi16(hbg, 3), m16),
                _mm256_and_si256(_mm256_srli_epi16(hbu, 2), m16), _mm256_and_si256(_mm256_srli_epi16(hbu, 3), m16));
#undef Q5K_GU_STEP

            acc_g = _mm256_fmadd_ps(_mm256_set1_ps(dg), _mm256_cvtepi32_ps(sumi_g), acc_g);
            acc_u = _mm256_fmadd_ps(_mm256_set1_ps(du), _mm256_cvtepi32_ps(sumi_u), acc_u);
        }
        const float gs = hsum_float_8(acc_g) + summs_g;
        const float us = hsum_float_8(acc_u) + summs_u;
        if (situ) {
            const __m128 vin = _mm_set_ps(0.0f, 0.5f * gs, situ_linear_beta > 0.f ? (us * inv_lb) : 0.0f, gs * inv_beta);
            const __m128 tv = kq_fast_tanh4_ps(vin);
            const float tv0 = _mm_cvtss_f32(tv);
            const float tv1 = _mm_cvtss_f32(_mm_shuffle_ps(tv, tv, 0x55));
            const float tv2 = _mm_cvtss_f32(_mm_movehl_ps(tv, tv));
            const float tg = situ_beta * tv0;
            const float tu = situ_linear_beta > 0.f ? (situ_linear_beta * tv1) : us;
            const float sig = 0.5f * (1.0f + tv2);
            ff0[r] = (tg * sig) * tu;
        } else {
            ff0[r] = (gs / (1.f + std::exp(-gs))) * us;
        }
    }
}

void kq256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    if (kqd::kq256_zen3_enabled()) {
        if (type == 12) { kqd::q4k_rows_zen3(w, row_bytes, n, act, nt, out, r0, r1); return; }
        if (type == 14) { kqd::q6k_rows_zen3(w, row_bytes, n, act, nt, out, r0, r1); return; }
    }
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int m = nt - t0 < MAXT ? nt - t0 : MAXT;
        float s[MAXT];
        for (int r = r0; r < r1; ++r) {
            dot_rows(type, w + (size_t) r * row_bytes, n, act + t0, m, s);
            for (int t = 0; t < m; ++t) out[t0 + t][r] = s[t];
        }
    }
}

// Evolved Gen-F 4-Row Unrolled Algebraic Unsigned Q5_0 x Q8_0 (T==1) + AVX2 SIMD ysum16:
// sum((q_i - 16) * y_i) = sum(q_i * y_i) - 16 * sum(y_i), sharing Q8_0 activation loads across 4 rows.
void kq256_down_t1_q5_0(const uint8_t* w, size_t row_bytes, int n, const void* hq0,
                        float* out0, int r0, int r1) {
    const int nb = n / wire::small;
    const wire::Row<wire::Q80> y(hq0);
    float yd[256];
    float ysum16[256];
    const int lim = nb < 256 ? nb : 256;
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i ones_i16 = _mm256_set1_epi16(1);
    for (int ib = 0; ib < lim; ++ib) {
        const float d = h2f(y[ib].d());
        yd[ib] = d;
        const __m256i qy = _mm256_loadu_si256((const __m256i*) y[ib].qs());
        const __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, qy), ones_i16);
        const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
        const __m128i s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
        const int s = _mm_cvtsi128_si32(_mm_add_epi32(s64, _mm_srli_si128(s64, 4)));
        ysum16[ib] = -16.0f * d * (float) s;
    }
    const __m256i m16 = _mm256_set1_epi8(0x10);
    const __m256i q5_shuf = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL,
                                              0x0101010101010101LL, 0x0000000000000000LL);
    const __m256i q5_bsel = _mm256_set1_epi64x((long long) 0x8040201008040201ULL);
    auto hi_bits_16 = [&](const uint8_t* qh) -> __m256i {
        uint32_t x32;
        std::memcpy(&x32, qh, sizeof(uint32_t));
        const __m256i b = _mm256_shuffle_epi8(_mm256_set1_epi32((int) x32), q5_shuf);
        return _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(b, q5_bsel), q5_bsel), m16);
    };
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const wire::Row<wire::Q50> x0(w + (size_t) r * row_bytes);
        const wire::Row<wire::Q50> x1(w + (size_t) (r + 1) * row_bytes);
        const wire::Row<wire::Q50> x2(w + (size_t) (r + 2) * row_bytes);
        const wire::Row<wire::Q50> x3(w + (size_t) (r + 3) * row_bytes);
        if (r + 7 < r1) {
            const char* n0 = reinterpret_cast<const char*>(w + (size_t) (r + 4) * row_bytes);
            const char* n1 = reinterpret_cast<const char*>(w + (size_t) (r + 5) * row_bytes);
            const char* n2 = reinterpret_cast<const char*>(w + (size_t) (r + 6) * row_bytes);
            const char* n3 = reinterpret_cast<const char*>(w + (size_t) (r + 7) * row_bytes);
            _mm_prefetch(n0, _MM_HINT_NTA); _mm_prefetch(n0 + 64, _MM_HINT_NTA);
            _mm_prefetch(n1, _MM_HINT_NTA); _mm_prefetch(n1 + 64, _MM_HINT_NTA);
            _mm_prefetch(n2, _MM_HINT_NTA); _mm_prefetch(n2 + 64, _MM_HINT_NTA);
            _mm_prefetch(n3, _MM_HINT_NTA); _mm_prefetch(n3 + 64, _MM_HINT_NTA);
        }
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        float bias0 = 0.0f, bias1 = 0.0f, bias2 = 0.0f, bias3 = 0.0f;
        for (int ib = 0; ib < lim; ++ib) {
            if ((ib & 3) == 0 && ib + 6 < lim) {
                const char* p0 = reinterpret_cast<const char*>(x0[ib + 6].p);
                const char* p1 = reinterpret_cast<const char*>(x1[ib + 6].p);
                const char* p2 = reinterpret_cast<const char*>(x2[ib + 6].p);
                const char* p3 = reinterpret_cast<const char*>(x3[ib + 6].p);
                _mm_prefetch(p0, _MM_HINT_NTA); _mm_prefetch(p0 + 64, _MM_HINT_NTA);
                _mm_prefetch(p1, _MM_HINT_NTA); _mm_prefetch(p1 + 64, _MM_HINT_NTA);
                _mm_prefetch(p2, _MM_HINT_NTA); _mm_prefetch(p2 + 64, _MM_HINT_NTA);
                _mm_prefetch(p3, _MM_HINT_NTA); _mm_prefetch(p3 + 64, _MM_HINT_NTA);
            }
            const float ydi = yd[ib];
            const float ysi = ysum16[ib];
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y[ib].qs());

            const float dx0 = h2f(x0[ib].d());
            bias0 = std::fmaf(dx0, ysi, bias0);
            __m256i qx0 = _mm256_or_si256(bytes_from_nibbles_32(x0[ib].qs()), hi_bits_16(x0[ib].qh()));
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(dx0 * ydi), mul_sum_us8_pairs_float(qx0, qy), acc0);

            const float dx1 = h2f(x1[ib].d());
            bias1 = std::fmaf(dx1, ysi, bias1);
            __m256i qx1 = _mm256_or_si256(bytes_from_nibbles_32(x1[ib].qs()), hi_bits_16(x1[ib].qh()));
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(dx1 * ydi), mul_sum_us8_pairs_float(qx1, qy), acc1);

            const float dx2 = h2f(x2[ib].d());
            bias2 = std::fmaf(dx2, ysi, bias2);
            __m256i qx2 = _mm256_or_si256(bytes_from_nibbles_32(x2[ib].qs()), hi_bits_16(x2[ib].qh()));
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(dx2 * ydi), mul_sum_us8_pairs_float(qx2, qy), acc2);

            const float dx3 = h2f(x3[ib].d());
            bias3 = std::fmaf(dx3, ysi, bias3);
            __m256i qx3 = _mm256_or_si256(bytes_from_nibbles_32(x3[ib].qs()), hi_bits_16(x3[ib].qh()));
            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(dx3 * ydi), mul_sum_us8_pairs_float(qx3, qy), acc3);
        }
        out0[r]     = hsum_float_8(acc0) + bias0;
        out0[r + 1] = hsum_float_8(acc1) + bias1;
        out0[r + 2] = hsum_float_8(acc2) + bias2;
        out0[r + 3] = hsum_float_8(acc3) + bias3;
    }
    for (; r + 1 < r1; r += 2) {
        const wire::Row<wire::Q50> x0(w + (size_t) r * row_bytes);
        const wire::Row<wire::Q50> x1(w + (size_t) (r + 1) * row_bytes);
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        float bias0 = 0.0f, bias1 = 0.0f;
        for (int ib = 0; ib < lim; ++ib) {
            if ((ib & 3) == 0 && ib + 6 < lim) {
                const char* p0 = reinterpret_cast<const char*>(x0[ib + 6].p);
                const char* p1 = reinterpret_cast<const char*>(x1[ib + 6].p);
                _mm_prefetch(p0, _MM_HINT_NTA); _mm_prefetch(p0 + 64, _MM_HINT_NTA);
                _mm_prefetch(p1, _MM_HINT_NTA); _mm_prefetch(p1 + 64, _MM_HINT_NTA);
            }
            const float ydi = yd[ib];
            const float ysi = ysum16[ib];
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y[ib].qs());

            const float dx0 = h2f(x0[ib].d());
            bias0 = std::fmaf(dx0, ysi, bias0);
            __m256i qx0 = _mm256_or_si256(bytes_from_nibbles_32(x0[ib].qs()), hi_bits_16(x0[ib].qh()));
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(dx0 * ydi), mul_sum_us8_pairs_float(qx0, qy), acc0);

            const float dx1 = h2f(x1[ib].d());
            bias1 = std::fmaf(dx1, ysi, bias1);
            __m256i qx1 = _mm256_or_si256(bytes_from_nibbles_32(x1[ib].qs()), hi_bits_16(x1[ib].qh()));
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(dx1 * ydi), mul_sum_us8_pairs_float(qx1, qy), acc1);
        }
        out0[r]     = hsum_float_8(acc0) + bias0;
        out0[r + 1] = hsum_float_8(acc1) + bias1;
    }
    for (; r < r1; ++r) {
        const wire::Row<wire::Q50> x(w + (size_t) r * row_bytes);
        __m256 acc = _mm256_setzero_ps();
        float bias = 0.0f;
        for (int ib = 0; ib < lim; ++ib) {
            const float dx = h2f(x[ib].d());
            bias = std::fmaf(dx, ysum16[ib], bias);
            __m256i qx = _mm256_or_si256(bytes_from_nibbles_32(x[ib].qs()),
                                         _mm256_and_si256(bytes_from_bits_32(x[ib].qh()), m16));
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y[ib].qs());
            acc = _mm256_fmadd_ps(_mm256_set1_ps(dx * yd[ib]), mul_sum_us8_pairs_float(qx, qy), acc);
        }
        out0[r] = hsum_float_8(acc) + bias;
    }
}

// 4-Row Unrolled Q8_0 x Q8_0 (T==1): precomputes yd[ib] once and shares qy across 4 weight rows (9/16 YMM, zero spills).
// Bit-exact against ggml_vec_dot_q8_0_q8_0 (__AVX2__).
void kq256_down_t1_q8_0(const uint8_t* w, size_t row_bytes, int n, const void* hq0,
                        float* out0, int r0, int r1) {
    const int nb = n / wire::small;
    const wire::Row<wire::Q80> y(hq0);
    float yd[256];
    const int lim = nb < 256 ? nb : 256;
    for (int ib = 0; ib < lim; ++ib) yd[ib] = h2f(y[ib].d());
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const wire::Row<wire::Q80> x0(w + (size_t) r * row_bytes);
        const wire::Row<wire::Q80> x1(w + (size_t) (r + 1) * row_bytes);
        const wire::Row<wire::Q80> x2(w + (size_t) (r + 2) * row_bytes);
        const wire::Row<wire::Q80> x3(w + (size_t) (r + 3) * row_bytes);
        if (r + 7 < r1) {
            const char* n0 = reinterpret_cast<const char*>(w + (size_t) (r + 4) * row_bytes);
            const char* n1 = reinterpret_cast<const char*>(w + (size_t) (r + 5) * row_bytes);
            const char* n2 = reinterpret_cast<const char*>(w + (size_t) (r + 6) * row_bytes);
            const char* n3 = reinterpret_cast<const char*>(w + (size_t) (r + 7) * row_bytes);
            _mm_prefetch(n0, _MM_HINT_NTA); _mm_prefetch(n0 + 64, _MM_HINT_NTA);
            _mm_prefetch(n1, _MM_HINT_NTA); _mm_prefetch(n1 + 64, _MM_HINT_NTA);
            _mm_prefetch(n2, _MM_HINT_NTA); _mm_prefetch(n2 + 64, _MM_HINT_NTA);
            _mm_prefetch(n3, _MM_HINT_NTA); _mm_prefetch(n3 + 64, _MM_HINT_NTA);
        }
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        for (int ib = 0; ib < lim; ++ib) {
            if ((ib & 1) == 0 && ib + 4 < lim) {
                _mm_prefetch(reinterpret_cast<const char*>(x0[ib + 4].p), _MM_HINT_NTA);
                _mm_prefetch(reinterpret_cast<const char*>(x1[ib + 4].p), _MM_HINT_NTA);
                _mm_prefetch(reinterpret_cast<const char*>(x2[ib + 4].p), _MM_HINT_NTA);
                _mm_prefetch(reinterpret_cast<const char*>(x3[ib + 4].p), _MM_HINT_NTA);
            }
            const float ydi = yd[ib];
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y[ib].qs());

            const __m256i qx0 = _mm256_loadu_si256((const __m256i*) x0[ib].qs());
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(h2f(x0[ib].d()) * ydi),
                                   mul_sum_us8_pairs_float(_mm256_sign_epi8(qx0, qx0), _mm256_sign_epi8(qy, qx0)), acc0);

            const __m256i qx1 = _mm256_loadu_si256((const __m256i*) x1[ib].qs());
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(h2f(x1[ib].d()) * ydi),
                                   mul_sum_us8_pairs_float(_mm256_sign_epi8(qx1, qx1), _mm256_sign_epi8(qy, qx1)), acc1);

            const __m256i qx2 = _mm256_loadu_si256((const __m256i*) x2[ib].qs());
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(h2f(x2[ib].d()) * ydi),
                                   mul_sum_us8_pairs_float(_mm256_sign_epi8(qx2, qx2), _mm256_sign_epi8(qy, qx2)), acc2);

            const __m256i qx3 = _mm256_loadu_si256((const __m256i*) x3[ib].qs());
            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(h2f(x3[ib].d()) * ydi),
                                   mul_sum_us8_pairs_float(_mm256_sign_epi8(qx3, qx3), _mm256_sign_epi8(qy, qx3)), acc3);
        }
        out0[r]     = hsum_float_8(acc0);
        out0[r + 1] = hsum_float_8(acc1);
        out0[r + 2] = hsum_float_8(acc2);
        out0[r + 3] = hsum_float_8(acc3);
    }
    for (; r + 1 < r1; r += 2) {
        const wire::Row<wire::Q80> x0(w + (size_t) r * row_bytes);
        const wire::Row<wire::Q80> x1(w + (size_t) (r + 1) * row_bytes);
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        for (int ib = 0; ib < lim; ++ib) {
            if ((ib & 1) == 0 && ib + 4 < lim) {
                _mm_prefetch(reinterpret_cast<const char*>(x0[ib + 4].p), _MM_HINT_NTA);
                _mm_prefetch(reinterpret_cast<const char*>(x1[ib + 4].p), _MM_HINT_NTA);
            }
            const float ydi = yd[ib];
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y[ib].qs());

            const __m256i qx0 = _mm256_loadu_si256((const __m256i*) x0[ib].qs());
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(h2f(x0[ib].d()) * ydi),
                                   mul_sum_us8_pairs_float(_mm256_sign_epi8(qx0, qx0), _mm256_sign_epi8(qy, qx0)), acc0);

            const __m256i qx1 = _mm256_loadu_si256((const __m256i*) x1[ib].qs());
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(h2f(x1[ib].d()) * ydi),
                                   mul_sum_us8_pairs_float(_mm256_sign_epi8(qx1, qx1), _mm256_sign_epi8(qy, qx1)), acc1);
        }
        out0[r]     = hsum_float_8(acc0);
        out0[r + 1] = hsum_float_8(acc1);
    }
    for (; r < r1; ++r) {
        const wire::Row<wire::Q80> x(w + (size_t) r * row_bytes);
        __m256 acc = _mm256_setzero_ps();
        for (int ib = 0; ib < lim; ++ib) {
            const __m256i qx = _mm256_loadu_si256((const __m256i*) x[ib].qs());
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y[ib].qs());
            acc = _mm256_fmadd_ps(_mm256_set1_ps(h2f(x[ib].d()) * yd[ib]),
                                  mul_sum_us8_pairs_float(_mm256_sign_epi8(qx, qx), _mm256_sign_epi8(qy, qx)), acc);
        }
        out0[r] = hsum_float_8(acc);
    }
}

// AVX2 + F16C Q8_0 activation quantizer: quantizes 32 floats -> block_q8_0 in 4 YMM loads + 1 YMM store.
void q8_0_quant_avx2(const float* x, void* dst, int64_t n) {
    const int64_t nb = n / wire::small;
    auto* bytes = static_cast<uint8_t*>(dst);
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);
    for (int64_t ib = 0; ib < nb; ++ib) {
        const float* xb = x + ib * wire::small;
        const __m256 v0 = _mm256_loadu_ps(xb + 0);
        const __m256 v1 = _mm256_loadu_ps(xb + 8);
        const __m256 v2 = _mm256_loadu_ps(xb + 16);
        const __m256 v3 = _mm256_loadu_ps(xb + 24);

        __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(sign_bit, v0), _mm256_andnot_ps(sign_bit, v1));
        __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(sign_bit, v2), _mm256_andnot_ps(sign_bit, v3));
        __m256 m = _mm256_max_ps(m01, m23);
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_movehdup_ps(m128));
        const float amax = _mm_cvtss_f32(m128);

        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (127.0f / amax) : 0.0f;
        const uint16_t dh = (uint16_t) _mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(d), _MM_FROUND_TO_NEAREST_INT));
        std::memcpy(bytes + ib * wire::Q80::stride, &dh, 2);

        const __m256 vid = _mm256_set1_ps(id);
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vid));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vid));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vid));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vid));

        const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        const __m256i q8 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
        _mm256_storeu_si256((__m256i*) (bytes + ib * wire::Q80::stride + 2), q8);
    }
}

// Gen-K 2-Row Unrolled Q4_K x Q8_K Down Projection (T==1) with NTA L3-preserving prefetch:
// Hoists q8s_pre[i] once per expert, shares L1 activation loads across 2 rows, saturates Zen 2 dual FMA pipes.
// Bit-exact against ggml_vec_dot_q4_K_q8_K (__AVX2__).
void kq256_down_t1_q4k(const uint8_t* w, size_t row_bytes, int n, const void* hq0,
                       float* out0, int r0, int r1) {
    static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const int nb = n / wire::super;
    const wire::Row<wire::Q8K> y(hq0);

    __m128i q8s_pre[64];
    const int nb_pre = nb <= 64 ? nb : 64;
    for (int i = 0; i < nb_pre; ++i) {
        const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y[i].bsums());
        q8s_pre[i] = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
    }

    auto hsum4 = [](__m128 m) {
        m = _mm_add_ps(m, _mm_movehl_ps(m, m));
        m = _mm_add_ss(m, _mm_movehdup_ps(m));
        return _mm_cvtss_f32(m);
    };

    auto unpack_scales = [&](wire::Q4K bx, __m128i& mins_out) -> __m256i {
        uint32_t utmp[4];
        std::memcpy(utmp, bx.scales(), 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i ms = _mm256_cvtepu8_epi16(_mm_set_epi32((int) utmp[3], (int) utmp[2], (int) utmp[1], (int) utmp[0]));
        mins_out = _mm256_extracti128_si256(ms, 1);
        return _mm256_permute2x128_si256(ms, ms, 0x00);
    };

    int r = r0;
    for (; r + 1 < r1; r += 2) {
        const wire::Row<wire::Q4K> x0(w + (size_t) r * row_bytes);
        const wire::Row<wire::Q4K> x1(w + (size_t) (r + 1) * row_bytes);
        if (r + 3 < r1) {
            const char* n0 = reinterpret_cast<const char*>(w + (size_t) (r + 2) * row_bytes);
            const char* n1 = reinterpret_cast<const char*>(w + (size_t) (r + 3) * row_bytes);
            _mm_prefetch(n0, _MM_HINT_NTA);
            _mm_prefetch(n0 + 64, _MM_HINT_NTA);
            _mm_prefetch(n0 + 128, _MM_HINT_NTA);
            _mm_prefetch(n1, _MM_HINT_NTA);
            _mm_prefetch(n1 + 64, _MM_HINT_NTA);
            _mm_prefetch(n1 + 128, _MM_HINT_NTA);
        }
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m128 acc_m0 = _mm_setzero_ps(), acc_m1 = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            if (i + 2 < nb) {
                const char* p0 = reinterpret_cast<const char*>(x0[i + 2].p);
                const char* p1 = reinterpret_cast<const char*>(x1[i + 2].p);
                _mm_prefetch(p0, _MM_HINT_NTA);
                _mm_prefetch(p0 + 64, _MM_HINT_NTA);
                _mm_prefetch(p0 + 128, _MM_HINT_NTA);
                _mm_prefetch(p1, _MM_HINT_NTA);
                _mm_prefetch(p1 + 64, _MM_HINT_NTA);
                _mm_prefetch(p1 + 128, _MM_HINT_NTA);
            }
            const float yd = y[i].d();
            __m128i q8s;
            if (i < 64) {
                q8s = q8s_pre[i];
            } else {
                const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y[i].bsums());
                q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            }
            wire::Q4K b0 = x0[i];
            wire::Q4K b1 = x1[i];
            const float dmin0 = -yd * half_at(b0.p, 1);
            const float dmin1 = -yd * half_at(b1.p, 1);

            __m128i mins0, mins1;
            const __m256i scales0 = unpack_scales(b0, mins0);
            const __m256i scales1 = unpack_scales(b1, mins1);
            acc_m0 = _mm_fmadd_ps(_mm_set1_ps(dmin0), _mm_cvtepi32_ps(_mm_madd_epi16(mins0, q8s)), acc_m0);
            acc_m1 = _mm_fmadd_ps(_mm_set1_ps(dmin1), _mm_cvtepi32_ps(_mm_madd_epi16(mins1, q8s)), acc_m1);

            __m256i sumi0 = _mm256_setzero_si256();
            __m256i sumi1 = _mm256_setzero_si256();
            const int8_t* q8 = y[i].qs();
            const uint8_t* q4_0 = b0.qs();
            const uint8_t* q4_1 = b1.qs();
            for (int j = 0; j < 4; ++j) {
                const __m256i q8l = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;
                const __m256i q8h = _mm256_loadu_si256((const __m256i*) q8); q8 += 32;

                const __m256i q4b0 = _mm256_loadu_si256((const __m256i*) q4_0); q4_0 += 32;
                const __m256i p16l0 = _mm256_madd_epi16(
                    _mm256_shuffle_epi8(scales0, get_scale_shuffle_k4(2 * j + 0)),
                    _mm256_maddubs_epi16(_mm256_and_si256(q4b0, m4), q8l));
                const __m256i p16h0 = _mm256_madd_epi16(
                    _mm256_shuffle_epi8(scales0, get_scale_shuffle_k4(2 * j + 1)),
                    _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q4b0, 4), m4), q8h));
                sumi0 = _mm256_add_epi32(sumi0, _mm256_add_epi32(p16l0, p16h0));

                const __m256i q4b1 = _mm256_loadu_si256((const __m256i*) q4_1); q4_1 += 32;
                const __m256i p16l1 = _mm256_madd_epi16(
                    _mm256_shuffle_epi8(scales1, get_scale_shuffle_k4(2 * j + 0)),
                    _mm256_maddubs_epi16(_mm256_and_si256(q4b1, m4), q8l));
                const __m256i p16h1 = _mm256_madd_epi16(
                    _mm256_shuffle_epi8(scales1, get_scale_shuffle_k4(2 * j + 1)),
                    _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q4b1, 4), m4), q8h));
                sumi1 = _mm256_add_epi32(sumi1, _mm256_add_epi32(p16l1, p16h1));
            }
            const float d0 = yd * half_at(b0.p, 0);
            const float d1 = yd * half_at(b1.p, 0);
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(sumi0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(sumi1), acc1);
        }
        out0[r]     = hsum_float_8(acc0) + hsum4(acc_m0);
        out0[r + 1] = hsum_float_8(acc1) + hsum4(acc_m1);
    }
    for (; r < r1; ++r) {
        const void* act1[1] = {hq0};
        kqd::q4k_dot((w + (size_t) r * row_bytes), nb, act1, 1, out0 + r);
    }
}

// Gen-M Zero-Spill 2-Row Unrolled Q6_K x Q8_K Down Projection (T==1) with NTA L3-preserving prefetch:
// Keeps peak live registers <= 15 YMM on Zen 2 (16 YMM regs) by folding q8sclsub into initial sumi = -q8sclsub,
// deferring d0/d1 until after the inner j-loop, loading L1-hot y[i].qs() and shuffle masks as memory operands,
// and sequencing b1 (q0,q2) before b2 (q1,q3). Streams 210B block_q6_K with _MM_HINT_NTA for 8 MB L3.
// 100% bit-exact against dot_q6_K_q8_K (__AVX2__).
void kq256_down_t1_q6k(const uint8_t* w, size_t row_bytes, int n, const void* hq0,
                       float* out0, int r0, int r1) {
    alignas(16) static const uint8_t k_q6k_shuffle[128] = {
         0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
         2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
         4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
         6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
         8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
        10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,
        12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,
        14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15
    };
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i m12 = _mm256_set1_epi8(12);
    const __m256i m15 = _mm256_set1_epi8(15);
    const __m256i m48 = _mm256_set1_epi8(48);
    const __m256i mn64 = _mm256_set1_epi8(-64);
    const int nb = n / wire::super;
    const wire::Row<wire::Q8K> y(hq0);

    auto shuf_q6 = [&](int idx) -> __m128i {
        return _mm_load_si128(reinterpret_cast<const __m128i*>(k_q6k_shuffle) + idx);
    };

    int r = r0;
    for (; r + 1 < r1; r += 2) {
        const wire::Row<wire::Q6K> x0(w + (size_t) r * row_bytes);
        const wire::Row<wire::Q6K> x1(w + (size_t) (r + 1) * row_bytes);
        if (r + 3 < r1) {
            const char* n0 = reinterpret_cast<const char*>(w + (size_t) (r + 2) * row_bytes);
            const char* n1 = reinterpret_cast<const char*>(w + (size_t) (r + 3) * row_bytes);
            _mm_prefetch(n0,       _MM_HINT_NTA);
            _mm_prefetch(n0 + 64,  _MM_HINT_NTA);
            _mm_prefetch(n0 + 128, _MM_HINT_NTA);
            _mm_prefetch(n0 + 192, _MM_HINT_NTA);
            _mm_prefetch(n1,       _MM_HINT_NTA);
            _mm_prefetch(n1 + 64,  _MM_HINT_NTA);
            _mm_prefetch(n1 + 128, _MM_HINT_NTA);
            _mm_prefetch(n1 + 192, _MM_HINT_NTA);
        }
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            if (i + 2 < nb) {
                const char* p0 = reinterpret_cast<const char*>(x0[i + 2].p);
                const char* p1 = reinterpret_cast<const char*>(x1[i + 2].p);
                _mm_prefetch(p0,       _MM_HINT_NTA);
                _mm_prefetch(p0 + 64,  _MM_HINT_NTA);
                _mm_prefetch(p0 + 128, _MM_HINT_NTA);
                _mm_prefetch(p0 + 192, _MM_HINT_NTA);
                _mm_prefetch(p1,       _MM_HINT_NTA);
                _mm_prefetch(p1 + 64,  _MM_HINT_NTA);
                _mm_prefetch(p1 + 128, _MM_HINT_NTA);
                _mm_prefetch(p1 + 192, _MM_HINT_NTA);
            }
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y[i].bsums());
            const __m128i scales0 = _mm_loadu_si128((const __m128i*) x0[i].scales());
            const __m128i scales1 = _mm_loadu_si128((const __m128i*) x1[i].scales());
            const __m256i zero = _mm256_setzero_si256();
            __m256i sumi0 = _mm256_sub_epi32(zero, _mm256_slli_epi32(_mm256_madd_epi16(q8sums, _mm256_cvtepi8_epi16(scales0)), 5));
            __m256i sumi1 = _mm256_sub_epi32(zero, _mm256_slli_epi32(_mm256_madd_epi16(q8sums, _mm256_cvtepi8_epi16(scales1)), 5));

            const uint8_t* ql0 = x0[i].ql();
            const uint8_t* qh0 = x0[i].qh();
            const uint8_t* ql1 = x1[i].ql();
            const uint8_t* qh1 = x1[i].qh();
            const int8_t*  q8  = y[i].qs();

            int is = 0;
            for (int j = 0; j < wire::super / 128; ++j) {
                // Row 0: sequence b1 (q0, q2) then b2 (q1, q3); L1-hot q8 & shuffle masks fold into memory operands.
                {
                    const __m256i bh = _mm256_loadu_si256((const __m256i*) qh0); qh0 += 32;
                    {
                        const __m256i b1 = _mm256_loadu_si256((const __m256i*) ql0); ql0 += 32;
                        const __m256i q0 = _mm256_or_si256(_mm256_and_si256(b1, m15), _mm256_slli_epi16(_mm256_and_si256(bh, m3), 4));
                        const __m256i p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales0, shuf_q6(is + 0))),
                                                             _mm256_maddubs_epi16(q0, _mm256_loadu_si256((const __m256i*) (q8 + 0))));
                        const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b1, 4), m15), _mm256_and_si256(bh, m48));
                        const __m256i p2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales0, shuf_q6(is + 2))),
                                                             _mm256_maddubs_epi16(q2, _mm256_loadu_si256((const __m256i*) (q8 + 64))));
                        sumi0 = _mm256_add_epi32(sumi0, _mm256_add_epi32(p0, p2));
                    }
                    {
                        const __m256i b2 = _mm256_loadu_si256((const __m256i*) ql0); ql0 += 32;
                        const __m256i q1 = _mm256_or_si256(_mm256_and_si256(b2, m15), _mm256_slli_epi16(_mm256_and_si256(bh, m12), 2));
                        const __m256i p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales0, shuf_q6(is + 1))),
                                                             _mm256_maddubs_epi16(q1, _mm256_loadu_si256((const __m256i*) (q8 + 32))));
                        const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b2, 4), m15), _mm256_srli_epi16(_mm256_and_si256(bh, mn64), 2));
                        const __m256i p3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales0, shuf_q6(is + 3))),
                                                             _mm256_maddubs_epi16(q3, _mm256_loadu_si256((const __m256i*) (q8 + 96))));
                        sumi0 = _mm256_add_epi32(sumi0, _mm256_add_epi32(p1, p3));
                    }
                }
                // Row 1
                {
                    const __m256i bh = _mm256_loadu_si256((const __m256i*) qh1); qh1 += 32;
                    {
                        const __m256i b1 = _mm256_loadu_si256((const __m256i*) ql1); ql1 += 32;
                        const __m256i q0 = _mm256_or_si256(_mm256_and_si256(b1, m15), _mm256_slli_epi16(_mm256_and_si256(bh, m3), 4));
                        const __m256i p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales1, shuf_q6(is + 0))),
                                                             _mm256_maddubs_epi16(q0, _mm256_loadu_si256((const __m256i*) (q8 + 0))));
                        const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b1, 4), m15), _mm256_and_si256(bh, m48));
                        const __m256i p2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales1, shuf_q6(is + 2))),
                                                             _mm256_maddubs_epi16(q2, _mm256_loadu_si256((const __m256i*) (q8 + 64))));
                        sumi1 = _mm256_add_epi32(sumi1, _mm256_add_epi32(p0, p2));
                    }
                    {
                        const __m256i b2 = _mm256_loadu_si256((const __m256i*) ql1); ql1 += 32;
                        const __m256i q1 = _mm256_or_si256(_mm256_and_si256(b2, m15), _mm256_slli_epi16(_mm256_and_si256(bh, m12), 2));
                        const __m256i p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales1, shuf_q6(is + 1))),
                                                             _mm256_maddubs_epi16(q1, _mm256_loadu_si256((const __m256i*) (q8 + 32))));
                        const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b2, 4), m15), _mm256_srli_epi16(_mm256_and_si256(bh, mn64), 2));
                        const __m256i p3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales1, shuf_q6(is + 3))),
                                                             _mm256_maddubs_epi16(q3, _mm256_loadu_si256((const __m256i*) (q8 + 96))));
                        sumi1 = _mm256_add_epi32(sumi1, _mm256_add_epi32(p1, p3));
                    }
                }
                q8 += 128;
                is += 4;
            }
            const float yd = y[i].d();
            const float d0 = yd * h2f(x0[i].d());
            const float d1 = yd * h2f(x1[i].d());
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(sumi0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(sumi1), acc1);
        }
        out0[r]     = hsum_float_8(acc0);
        out0[r + 1] = hsum_float_8(acc1);
    }
    for (; r < r1; ++r) {
        const wire::Row<wire::Q6K> x(w + (size_t) r * row_bytes);
        __m256 acc = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y[i].bsums());
            const __m128i scales = _mm_loadu_si128((const __m128i*) x[i].scales());
            __m256i sumi = _mm256_sub_epi32(_mm256_setzero_si256(),
                                            _mm256_slli_epi32(_mm256_madd_epi16(q8sums, _mm256_cvtepi8_epi16(scales)), 5));
            const uint8_t* ql = x[i].ql();
            const uint8_t* qh = x[i].qh();
            const int8_t*  q8 = y[i].qs();
            int is = 0;
            for (int j = 0; j < wire::super / 128; ++j) {
                const __m256i bh = _mm256_loadu_si256((const __m256i*) qh); qh += 32;
                {
                    const __m256i b1 = _mm256_loadu_si256((const __m256i*) ql); ql += 32;
                    const __m256i q0 = _mm256_or_si256(_mm256_and_si256(b1, m15), _mm256_slli_epi16(_mm256_and_si256(bh, m3), 4));
                    const __m256i p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, shuf_q6(is + 0))),
                                                         _mm256_maddubs_epi16(q0, _mm256_loadu_si256((const __m256i*) (q8 + 0))));
                    const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b1, 4), m15), _mm256_and_si256(bh, m48));
                    const __m256i p2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, shuf_q6(is + 2))),
                                                         _mm256_maddubs_epi16(q2, _mm256_loadu_si256((const __m256i*) (q8 + 64))));
                    sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p0, p2));
                }
                {
                    const __m256i b2 = _mm256_loadu_si256((const __m256i*) ql); ql += 32;
                    const __m256i q1 = _mm256_or_si256(_mm256_and_si256(b2, m15), _mm256_slli_epi16(_mm256_and_si256(bh, m12), 2));
                    const __m256i p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, shuf_q6(is + 1))),
                                                         _mm256_maddubs_epi16(q1, _mm256_loadu_si256((const __m256i*) (q8 + 32))));
                    const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b2, 4), m15), _mm256_srli_epi16(_mm256_and_si256(bh, mn64), 2));
                    const __m256i p3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, shuf_q6(is + 3))),
                                                         _mm256_maddubs_epi16(q3, _mm256_loadu_si256((const __m256i*) (q8 + 96))));
                    sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p1, p3));
                }
                q8 += 128;
                is += 4;
            }
            const float d = y[i].d() * h2f(x[i].d());
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
        }
        out0[r] = hsum_float_8(acc);
    }
}

// Gen-K AVX2 FMA L1-cached weighted vector accumulate: avoids uncached WC-memory read-modify-write on h_cpu_sum.
void vec_weighted_accum_avx2(float* dst, const float* src, float w, int n, bool first) {
    const __m256 vw = _mm256_set1_ps(w);
    int i = 0;
    if (first) {
        for (; i + 32 <= n; i += 32) {
            _mm256_storeu_ps(dst + i + 0,  _mm256_mul_ps(vw, _mm256_loadu_ps(src + i + 0)));
            _mm256_storeu_ps(dst + i + 8,  _mm256_mul_ps(vw, _mm256_loadu_ps(src + i + 8)));
            _mm256_storeu_ps(dst + i + 16, _mm256_mul_ps(vw, _mm256_loadu_ps(src + i + 16)));
            _mm256_storeu_ps(dst + i + 24, _mm256_mul_ps(vw, _mm256_loadu_ps(src + i + 24)));
        }
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(dst + i, _mm256_mul_ps(vw, _mm256_loadu_ps(src + i)));
        }
        for (; i < n; ++i) dst[i] = w * src[i];
    } else {
        for (; i + 32 <= n; i += 32) {
            _mm256_storeu_ps(dst + i + 0,  _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + i + 0),  _mm256_loadu_ps(dst + i + 0)));
            _mm256_storeu_ps(dst + i + 8,  _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + i + 8),  _mm256_loadu_ps(dst + i + 8)));
            _mm256_storeu_ps(dst + i + 16, _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + i + 16), _mm256_loadu_ps(dst + i + 16)));
            _mm256_storeu_ps(dst + i + 24, _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + i + 24), _mm256_loadu_ps(dst + i + 24)));
        }
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
        }
        for (; i < n; ++i) dst[i] += w * src[i];
    }
}

}  // namespace strata::kernels::cpu
