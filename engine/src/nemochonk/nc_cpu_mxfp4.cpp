// engine/src/nemochonk/nc_cpu_mxfp4.cpp - Baseline-ISA CPU expert coordinator with runtime AVX2 / ARM64 NEON / scalar dispatch + Strata S_K gemm_sk_q8_1.
#include "nc_cpu_mxfp4.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__linux__)
#include <sched.h>
#include <unistd.h>

#include <cerrno>
#include <set>
#include <string>
#endif

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace strata::nemochonk {

static inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

bool nc_cpu_has_avx2() noexcept {
#if defined(NC_HAVE_AVX2_TU)
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuid(regs, 1);
    bool osxsave = (regs[2] & (1 << 27)) != 0;
    bool avx     = (regs[2] & (1 << 28)) != 0;
    bool f16c    = (regs[2] & (1 << 29)) != 0;
    bool fma     = (regs[2] & (1 << 12)) != 0;
    if (!osxsave || !avx || !f16c || !fma) return false;
    unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ULL) != 0x6ULL) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#else
    return false;
#endif
#else
    return false;
#endif
}

bool nc_cpu_has_avx512() noexcept {
#if defined(NC_HAVE_AVX512_TU)
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuid(regs, 1);
    const bool osxsave = (regs[2] & (1 << 27)) != 0;
    const bool avx     = (regs[2] & (1 << 28)) != 0;
    const bool f16c    = (regs[2] & (1 << 29)) != 0;
    const bool fma     = (regs[2] & (1 << 12)) != 0;
    if (!osxsave || !avx || !f16c || !fma) return false;
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0xE6ULL) != 0xE6ULL) return false;   // SSE + AVX + opmask + ZMM_Hi256 + Hi16_ZMM
    __cpuidex(regs, 7, 0);
    const bool f512  = (regs[1] & (1 << 16)) != 0;  // AVX512F
    const bool dq512 = (regs[1] & (1 << 17)) != 0;  // AVX512DQ
    const bool bw512 = (regs[1] & (1 << 30)) != 0;  // AVX512BW
    const bool vl512 = (regs[1] & (1U << 31)) != 0; // AVX512VL
    const bool vnni  = (regs[2] & (1 << 11)) != 0;  // AVX512VNNI
    return f512 && dq512 && bw512 && vl512 && vnni;
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512vnni");
#else
    return false;
#endif
#else
    return false;
#endif
}

const char* active_mxfp4_cpu_isa() noexcept {
    if (nc_cpu_has_avx512()) return "avx512-vnni";
    if (nc_cpu_has_avx2()) return "avx2-fma";
#if defined(__aarch64__) || defined(_M_ARM64)
    return "neon";
#else
    return "scalar";
#endif
}

static inline float e8m0_to_f32(uint8_t e) noexcept {
    if (e == 0 || e == 255) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float v;
    std::memcpy(&v, &bits, sizeof(float));
    return v;
}

static inline float bf16_round_f32(float x) noexcept {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(float));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    std::memcpy(&x, &u, sizeof(float));
    return x;
}

static inline float clamped_relu2_scalar(float x, float clamp_scale) noexcept {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * std::tanh(x / clamp_scale);
    c = bf16_round_f32(c);
    return c > 0.0f ? bf16_round_f32(c * c) : 0.0f;
}

static inline strata::quant::sk::SkCode fmt_to_sk(ExpertFmt f) noexcept {
    using strata::quant::sk::SkCode;
    if (f == ExpertFmt::S4_K) return SkCode::S4_K;
    if (f == ExpertFmt::S3_K) return SkCode::S3_K;
    return SkCode::S2_K;
}

static void fwht128_f32_baseline(const float* src, float* dst, size_t n) noexcept {
    constexpr float kNorm = 0.08838834764831845f; // 1 / sqrt(128)
    if (src != dst) std::memcpy(dst, src, n * sizeof(float));
    for (size_t base = 0; base + 128 <= n; base += 128) {
        float* b = dst + base;
        for (size_t step = 1; step < 128; step <<= 1) {
            for (size_t i = 0; i < 128; i += (step << 1)) {
                for (size_t j = 0; j < step; ++j) {
                    const float u = b[i + j];
                    const float v = b[i + j + step];
                    b[i + j]        = u + v;
                    b[i + j + step] = u - v;
                }
            }
        }
        for (size_t i = 0; i < 128; ++i) b[i] *= kNorm;
    }
}

static float dot_s2_e8p_q8_1_row_cpu(bool use_avx2, const uint8_t* raw, const uint8_t* e8p_tab,
                                     const strata::quant::sk::BlockQ8_1_G64* x, size_t n) noexcept {
#if defined(NC_HAVE_AVX2_TU)
    if (use_avx2) return nc_s2_e8p_dot_q8_1_avx2_impl(raw, e8p_tab, x, n);
#else
    (void)use_avx2;
#endif
    const size_t n_sb = n >> 8;
    float total = 0.0f;
    for (size_t s = 0; s < n_sb; ++s) {
        const uint8_t* blk = raw + s * 70u;
        const float D = nc_dq::fp16_to_f32(nc_dq::rd_u16(blk));
        const uint8_t* u = blk + 2;
        const uint8_t* pl = blk + 6;
        for (int g = 0; g < 4; ++g) {
            const float eff = D * (static_cast<float>(u[g]) * (1.0f / 255.0f));
            const auto& xb = x[s * 4 + static_cast<size_t>(g)];
            int32_t isum = 0;
            for (int l = 0; l < 8; ++l) {
                const uint8_t idx = pl[(g * 8 + l) * 2 + 0];
                const uint8_t sgn = pl[(g * 8 + l) * 2 + 1];
                const uint8_t* cb = e8p_tab + static_cast<size_t>(idx) * 8u;
                const int8_t* qs = xb.qs + l * 8;
                for (int j = 0; j < 8; ++j) {
                    const int w = ((sgn >> j) & 1u) ? -static_cast<int>(cb[j]) : static_cast<int>(cb[j]);
                    isum += w * static_cast<int>(qs[j]);
                }
            }
            total += eff * xb.d * static_cast<float>(isum);
        }
    }
    return total;
}

static void gemm_s2_e8p_q8_1_cpu(bool use_avx2, const uint8_t* weights, const uint8_t* e8p_tab,
                                 const strata::quant::sk::BlockQ8_1_G64* xs,
                                 float* out, size_t nrows, size_t ncols, size_t cnt) noexcept {
#if defined(NC_HAVE_AVX2_TU)
    if (use_avx2) {
        nc_s2_e8p_gemm_q8_1_avx2_impl(weights, e8p_tab, xs, out, nrows, ncols, cnt);
        return;
    }
#else
    (void)use_avx2;
#endif
    const size_t n_sb = ncols >> 8;
    const size_t row_bytes = n_sb * 70u;
    const size_t x_stride = ncols >> 6;
    for (size_t r = 0; r < nrows; ++r) {
        const uint8_t* row = weights + r * row_bytes;
        float acc[NC_KQUANT_MAX_GROUP] = {};
        for (size_t s = 0; s < n_sb; ++s) {
            const uint8_t* blk = row + s * 70u;
            const float D = nc_dq::fp16_to_f32(nc_dq::rd_u16(blk));
            const uint8_t* u = blk + 2;
            const uint8_t* pl = blk + 6;
            for (int g = 0; g < 4; ++g) {
                const float eff = D * (static_cast<float>(u[g]) * (1.0f / 255.0f));
                int w64[64];
                for (int l = 0; l < 8; ++l) {
                    const uint8_t idx = pl[(g * 8 + l) * 2 + 0];
                    const uint8_t sgn = pl[(g * 8 + l) * 2 + 1];
                    const uint8_t* cb = e8p_tab + static_cast<size_t>(idx) * 8u;
                    for (int j = 0; j < 8; ++j) {
                        w64[l * 8 + j] = ((sgn >> j) & 1u) ? -static_cast<int>(cb[j]) : static_cast<int>(cb[j]);
                    }
                }
                for (size_t m = 0; m < cnt; ++m) {
                    const auto& xb = xs[m * x_stride + s * 4 + static_cast<size_t>(g)];
                    int32_t isum = 0;
                    for (int k = 0; k < 64; ++k) isum += w64[k] * static_cast<int>(xb.qs[k]);
                    acc[m] += eff * xb.d * static_cast<float>(isum);
                }
            }
        }
        for (size_t m = 0; m < cnt; ++m) out[m * nrows + r] = acc[m];
    }
}

static constexpr float kE2M1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

#if defined(__aarch64__) || defined(_M_ARM64)
static float mxfp4_dot_f32_neon(const uint8_t* packed_row, const uint8_t* scale_row,
                                const float* x, int K) noexcept {
    static constexpr int8_t kLut2x[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12
    };
    const int8x16_t lut = vld1q_s8(kLut2x);
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    const int n_blocks = K >> 5;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t e = scale_row[b];
        if (e == 0 || e == 255) continue;
        const float32x4_t vs = vdupq_n_f32(0.5f * e8m0_to_f32(e));
        const uint8x16_t raw = vld1q_u8(packed_row + (b << 4));
        const int8x16_t lo = vqtbl1q_s8(lut, vandq_u8(raw, mask_lo));
        const int8x16_t hi = vqtbl1q_s8(lut, vshrq_n_u8(raw, 4));
        const int8x16x2_t zipped = vzipq_s8(lo, hi);
        const float* xb = x + (b << 5);
        auto accum16 = [&](int8x16_t q16, const float* xp) {
            int16x8_t s0 = vmovl_s8(vget_low_s8(q16));
            int16x8_t s1 = vmovl_s8(vget_high_s8(q16));
            float32x4_t b0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))), vld1q_f32(xp + 0));
            b0 = vmlaq_f32(b0, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vld1q_f32(xp + 4));
            float32x4_t b1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))), vld1q_f32(xp + 8));
            b1 = vmlaq_f32(b1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vld1q_f32(xp + 12));
            acc0 = vmlaq_f32(acc0, b0, vs);
            acc1 = vmlaq_f32(acc1, b1, vs);
        };
        accum16(zipped.val[0], xb + 0);
        accum16(zipped.val[1], xb + 16);
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
}
#endif

static float mxfp4_dot_f32_scalar(const uint8_t* packed_row, const uint8_t* scale_row,
                                  const float* x, int K) noexcept {
    const int n_blocks = K >> 5;
    float total = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const float sc = e8m0_to_f32(scale_row[b]);
        if (sc == 0.0f) continue;
        float bacc = 0.0f;
        const uint8_t* pb = packed_row + (b << 4);
        const float* xb = x + (b << 5);
        for (int j = 0; j < 16; ++j) {
            uint8_t byte = pb[j];
            bacc += kE2M1Lut[byte & 0x0F] * xb[2 * j] + kE2M1Lut[byte >> 4] * xb[2 * j + 1];
        }
        total += bacc * sc;
    }
    return total;
}

float mxfp4_dot_f32_avx2(const uint8_t* packed_row, const uint8_t* scale_row,
                         const float* x, int K) noexcept {
#if defined(NC_HAVE_AVX512_TU)
    if (nc_cpu_has_avx512()) {
        return nc_mxfp4_dot_f32_avx512_impl(packed_row, scale_row, x, K);
    }
#endif
#if defined(NC_HAVE_AVX2_TU)
    if (nc_cpu_has_avx2()) {
        return nc_mxfp4_dot_f32_avx2_impl(packed_row, scale_row, x, K);
    }
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
    return mxfp4_dot_f32_neon(packed_row, scale_row, x, K);
#else
    return mxfp4_dot_f32_scalar(packed_row, scale_row, x, K);
#endif
}

static inline void mxfp4_gemv_4rows(
    bool use_avx512,
    bool use_avx2,
    const uint8_t* packed_base, size_t packed_stride,
    const uint8_t* scale_base,  size_t scale_stride,
    const float* x, int K, float out4[4]) noexcept {
#if defined(NC_HAVE_AVX512_TU)
    if (use_avx512) {
        nc_mxfp4_gemv_4rows_avx512_impl(packed_base, packed_stride, scale_base, scale_stride, x, K, out4);
        return;
    }
#else
    (void)use_avx512;
#endif
#if defined(NC_HAVE_AVX2_TU)
    if (use_avx2) {
        nc_mxfp4_gemv_4rows_avx2_impl(packed_base, packed_stride, scale_base, scale_stride, x, K, out4);
        return;
    }
#else
    (void)use_avx2;
#endif
    for (int r = 0; r < 4; ++r) {
        out4[r] = mxfp4_dot_f32_avx2(packed_base + (size_t)r * packed_stride,
                                     scale_base + (size_t)r * scale_stride, x, K);
    }
}

static inline void mxfp4_row_multi_tok(
    bool use_avx512,
    bool use_avx2,
    const uint8_t* packed_row, const uint8_t* scale_row,
    const float* const* x_ptrs, int cnt, int K, float* out_m) noexcept {
#if defined(NC_HAVE_AVX512_TU)
    if (use_avx512) {
        nc_mxfp4_row_multi_tok_avx512_impl(packed_row, scale_row, x_ptrs, cnt, K, out_m);
        return;
    }
#else
    (void)use_avx512;
#endif
#if defined(NC_HAVE_AVX2_TU)
    if (use_avx2) {
        nc_mxfp4_row_multi_tok_avx2_impl(packed_row, scale_row, x_ptrs, cnt, K, out_m);
        return;
    }
#else
    (void)use_avx2;
#endif
    for (int m = 0; m < cnt; ++m) {
        out_m[m] = mxfp4_dot_f32_avx2(packed_row, scale_row, x_ptrs[m], K);
    }
}


// ---- Portable scalar K-quant activation quantizer & dot fallbacks (used on non-AVX2 / ARM64) ----
namespace {

inline void quant_f32_to_q8_1_scalar(const float* x, NcCpuActQ8_1* out, int K) noexcept {
    const int nb = K >> 5;
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (b << 5);
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float a = std::fabs(xb[i]);
            if (a > amax) amax = a;
        }
        if (amax < 1e-30f) {
            out[b].d = 0.0f;
            out[b].s = 0.0f;
            std::memset(out[b].qs, 0, 32);
            continue;
        }
        const float d = amax / 127.0f;
        const float id = 127.0f / amax;
        int sum_q = 0;
        for (int i = 0; i < 32; ++i) {
            float r = xb[i] * id;
            if (r > 127.0f) r = 127.0f;
            if (r < -127.0f) r = -127.0f;
            int q = (int)std::nearbyintf(r);
            out[b].qs[i] = (int8_t)q;
            sum_q += q;
        }
        out[b].d = d;
        out[b].s = d * (float)sum_q;
    }
}

inline void kquant_row_multi_tok_scalar(NcQuantType qt, const uint8_t* row,
                                        const NcCpuActQ8_1* const* act_ptrs, int cnt, int K,
                                        float* out_m) noexcept {
    float acc[NC_KQUANT_MAX_GROUP] = {};
    if (qt == NcQuantType::Q4_K) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 144u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const float dmin = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 2));
            const uint8_t* sc = p + 4;
            const uint8_t* qs = p + 16;
            for (int g = 0; g < 4; ++g) {
                uint8_t sc0, m0, sc1, m1;
                nc_dq::get_scale_min_k4(2 * g,     sc, sc0, m0);
                nc_dq::get_scale_min_k4(2 * g + 1, sc, sc1, m1);
                const float d0 = d * (float)sc0, n0 = dmin * (float)m0;
                const float d1 = d * (float)sc1, n1 = dmin * (float)m1;
                for (int m = 0; m < cnt; ++m) {
                    const NcCpuActQ8_1& a0 = act_ptrs[m][(sb << 3) + 2 * g];
                    const NcCpuActQ8_1& a1 = act_ptrs[m][(sb << 3) + 2 * g + 1];
                    int i0 = 0, i1 = 0;
                    for (int l = 0; l < 32; ++l) {
                        uint8_t v = qs[32 * g + l];
                        i0 += (int)(v & 15u) * (int)a0.qs[l];
                        i1 += (int)(v >> 4)  * (int)a1.qs[l];
                    }
                    acc[m] += (d0 * a0.d) * (float)i0 - n0 * a0.s + (d1 * a1.d) * (float)i1 - n1 * a1.s;
                }
            }
        }
    } else if (qt == NcQuantType::Q5_K) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 176u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const float dmin = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 2));
            const uint8_t* sc = p + 4;
            const uint8_t* qh = p + 16;
            const uint8_t* qs = p + 48;
            for (int g = 0; g < 4; ++g) {
                uint8_t sc0, m0, sc1, m1;
                nc_dq::get_scale_min_k4(2 * g,     sc, sc0, m0);
                nc_dq::get_scale_min_k4(2 * g + 1, sc, sc1, m1);
                const float d0 = d * (float)sc0, n0 = dmin * (float)m0;
                const float d1 = d * (float)sc1, n1 = dmin * (float)m1;
                for (int m = 0; m < cnt; ++m) {
                    const NcCpuActQ8_1& a0 = act_ptrs[m][(sb << 3) + 2 * g];
                    const NcCpuActQ8_1& a1 = act_ptrs[m][(sb << 3) + 2 * g + 1];
                    int i0 = 0, i1 = 0;
                    for (int l = 0; l < 32; ++l) {
                        uint8_t v = qs[32 * g + l];
                        int q0 = (int)(v & 15u) | (int)(((qh[l] >> (2 * g)) & 1u) << 4);
                        int q1 = (int)(v >> 4)  | (int)(((qh[l] >> (2 * g + 1)) & 1u) << 4);
                        i0 += q0 * (int)a0.qs[l];
                        i1 += q1 * (int)a1.qs[l];
                    }
                    acc[m] += (d0 * a0.d) * (float)i0 - n0 * a0.s + (d1 * a1.d) * (float)i1 - n1 * a1.s;
                }
            }
        }
    } else if (qt == NcQuantType::Q6_K) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 210u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 208));
            const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192);
            int8_t q[256];
            for (int n = 0; n < 2; ++n) {
                const uint8_t* ql = p + 64 * n;
                const uint8_t* qh = p + 128 + 32 * n;
                for (int l = 0; l < 32; ++l) {
                    q[128 * n + l +  0] = (int8_t)(((ql[l] & 15u)      | (((qh[l] >> 0) & 3u) << 4)) - 32);
                    q[128 * n + l + 32] = (int8_t)(((ql[l + 32] & 15u) | (((qh[l] >> 2) & 3u) << 4)) - 32);
                    q[128 * n + l + 64] = (int8_t)(((ql[l] >> 4)       | (((qh[l] >> 4) & 3u) << 4)) - 32);
                    q[128 * n + l + 96] = (int8_t)(((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3u) << 4)) - 32);
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int lo16 = 0, hi16 = 0;
                    for (int l = 0; l < 16; ++l) {
                        lo16 += (int)q[32 * b + l]      * (int)a[b].qs[l];
                        hi16 += (int)q[32 * b + 16 + l] * (int)a[b].qs[16 + l];
                    }
                    acc[m] += (d * a[b].d) * (float)((int)sc[2 * b] * lo16 + (int)sc[2 * b + 1] * hi16);
                }
            }
        }
    } else if (qt == NcQuantType::Q3_K) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 110u;
            const uint8_t* hm = p;
            const uint8_t* qs = p + 32;
            const uint8_t* sc_raw = p + 96;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 108));
            int sc[16];
            for (int t = 0; t < 16; ++t) {
                int lo4 = (t < 8) ? (sc_raw[t] & 15) : (sc_raw[t - 8] >> 4);
                int hi2 = (sc_raw[8 + (t & 3)] >> (2 * (t >> 2))) & 3;
                sc[t] = (lo4 | (hi2 << 4)) - 32;
            }
            int8_t q[256];
            for (int n = 0; n < 2; ++n) {
                for (int k = 0; k < 4; ++k) {
                    for (int l = 0; l < 32; ++l) {
                        int lo = (qs[32 * n + l] >> (2 * k)) & 3;
                        int hb = (hm[l] >> (4 * n + k)) & 1;
                        q[128 * n + 32 * k + l] = (int8_t)(hb ? lo : (lo - 4));
                    }
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int lo16 = 0, hi16 = 0;
                    for (int l = 0; l < 16; ++l) {
                        lo16 += (int)q[32 * b + l]      * (int)a[b].qs[l];
                        hi16 += (int)q[32 * b + 16 + l] * (int)a[b].qs[16 + l];
                    }
                    acc[m] += (d * a[b].d) * (float)(sc[2 * b] * lo16 + sc[2 * b + 1] * hi16);
                }
            }
        }
    } else if (qt == NcQuantType::Q8_0) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * 34u;
            const float dw = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1& a = act_ptrs[m][b];
                int dot = 0;
                for (int l = 0; l < 32; ++l) dot += (int)(int8_t)p[2 + l] * (int)a.qs[l];
                acc[m] += (dw * a.d) * (float)dot;
            }
        }
    } else if (qt == NcQuantType::IQ2_XXS) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 66u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint8_t* qs = p + 2;
            int8_t q[256];
            float db[8];
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint32_t aux0 = nc_dq::rd_u32(qs + ib32 * 8);
                const uint32_t aux1 = nc_dq::rd_u32(qs + ib32 * 8 + 4);
                db[ib32] = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint64_t grid = iq::iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu];
                    const uint8_t signs = iq::ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
                    for (int j = 0; j < 8; ++j) {
                        const int gv = (int)((uint8_t)((grid >> (8 * j)) & 0xFFu));
                        q[ib32 * 32 + l * 8 + j] = (int8_t)((signs & iq::kmask_iq2xs[j]) ? -gv : gv);
                    }
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int dot = 0;
                    for (int l = 0; l < 32; ++l) dot += (int)q[32 * b + l] * (int)a[b].qs[l];
                    acc[m] += (db[b] * a[b].d) * (float)dot;
                }
            }
        }
    } else if (qt == NcQuantType::IQ2_XS) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 74u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint8_t* qs = p + 2;
            const uint8_t* sc = p + 66;
            int8_t q[256];
            float db[16];
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                db[2 * ib32]     = d * (0.5f + (float)(sc[ib32] & 0xFu)) * 0.25f;
                db[2 * ib32 + 1] = d * (0.5f + (float)(sc[ib32] >> 4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint16_t q16 = nc_dq::rd_u16(qs + (ib32 * 4 + l) * 2);
                    const uint64_t grid = iq::iq2xs_grid[q16 & 511u];
                    const uint8_t signs = iq::ksigns_iq2xs[q16 >> 9];
                    for (int j = 0; j < 8; ++j) {
                        const int gv = (int)((uint8_t)((grid >> (8 * j)) & 0xFFu));
                        q[ib32 * 32 + l * 8 + j] = (int8_t)((signs & iq::kmask_iq2xs[j]) ? -gv : gv);
                    }
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int lo16 = 0, hi16 = 0;
                    for (int l = 0; l < 16; ++l) {
                        lo16 += (int)q[32 * b + l]      * (int)a[b].qs[l];
                        hi16 += (int)q[32 * b + 16 + l] * (int)a[b].qs[16 + l];
                    }
                    acc[m] += a[b].d * (db[2 * b] * (float)lo16 + db[2 * b + 1] * (float)hi16);
                }
            }
        }
    } else if (qt == NcQuantType::IQ3_XXS) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 98u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint8_t* qs = p + 2;
            const uint8_t* sc = p + 66;
            int8_t q[256];
            float db[8];
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint32_t aux1 = nc_dq::rd_u32(sc + ib32 * 4);
                db[ib32] = d * (0.5f + (float)(aux1 >> 28)) * 0.5f;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t g0 = iq::iq3xxs_grid[qs[ib32 * 8 + 2 * l]];
                    const uint32_t g1 = iq::iq3xxs_grid[qs[ib32 * 8 + 2 * l + 1]];
                    const uint8_t signs = iq::ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
                    for (int j = 0; j < 4; ++j) {
                        const int v0 = (int)((uint8_t)((g0 >> (8 * j)) & 0xFFu));
                        const int v1 = (int)((uint8_t)((g1 >> (8 * j)) & 0xFFu));
                        q[ib32 * 32 + l * 8 + j]     = (int8_t)((signs & iq::kmask_iq2xs[j]) ? -v0 : v0);
                        q[ib32 * 32 + l * 8 + 4 + j] = (int8_t)((signs & iq::kmask_iq2xs[j + 4]) ? -v1 : v1);
                    }
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int dot = 0;
                    for (int l = 0; l < 32; ++l) dot += (int)q[32 * b + l] * (int)a[b].qs[l];
                    acc[m] += (db[b] * a[b].d) * (float)dot;
                }
            }
        }
    } else if (qt == NcQuantType::Q2_K) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 84u;
            const uint8_t* sc = p;
            const uint8_t* qs = p + 16;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 80));
            const float dmin = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 82));
            int8_t q[256];
            int is = 0;
            for (int n = 0; n < 2; ++n) {
                const uint8_t* qptr = qs + 32 * n;
                for (int shift = 0; shift < 8; shift += 2) {
                    for (int l = 0; l < 16; ++l) {
                        q[128 * n + 16 * shift + l]      = (int8_t)((qptr[l] >> shift) & 3u);
                        q[128 * n + 16 * shift + 16 + l] = (int8_t)((qptr[l + 16] >> shift) & 3u);
                    }
                    is += 2;
                }
            }
            (void)is;
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    const uint8_t s0 = sc[2 * b], s1 = sc[2 * b + 1];
                    int lo16 = 0, hi16 = 0, sum_a_lo = 0, sum_a_hi = 0;
                    for (int l = 0; l < 16; ++l) {
                        lo16 += (int)q[32 * b + l]      * (int)a[b].qs[l];
                        hi16 += (int)q[32 * b + 16 + l] * (int)a[b].qs[16 + l];
                        sum_a_lo += (int)a[b].qs[l];
                        sum_a_hi += (int)a[b].qs[16 + l];
                    }
                    acc[m] += a[b].d * (d * ((float)(s0 & 15u) * (float)lo16 + (float)(s1 & 15u) * (float)hi16)
                                        - dmin * ((float)(s0 >> 4) * (float)sum_a_lo + (float)(s1 >> 4) * (float)sum_a_hi));
                }
            }
        }
    } else if (qt == NcQuantType::IQ2_S) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 82u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint8_t* qs = p + 2;
            const uint8_t* signs = qs + 32;
            const uint8_t* qh = p + 66;
            const uint8_t* sc = p + 74;
            int8_t q[256];
            float db[16];
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                db[2 * ib32]     = d * (0.5f + (float)(sc[ib32] & 0xFu)) * 0.25f;
                db[2 * ib32 + 1] = d * (0.5f + (float)(sc[ib32] >> 4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t gidx = (uint32_t)qs[ib32 * 4 + l] | (((uint32_t)(qh[ib32] >> (2 * l)) & 3u) << 8);
                    const uint64_t grid = iq::iq2s_grid[gidx];
                    const uint8_t sbyte = signs[ib32 * 4 + l];
                    for (int j = 0; j < 8; ++j) {
                        const int gv = (int)((uint8_t)((grid >> (8 * j)) & 0xFFu));
                        q[ib32 * 32 + l * 8 + j] = (int8_t)((sbyte & iq::kmask_iq2xs[j]) ? -gv : gv);
                    }
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int lo16 = 0, hi16 = 0;
                    for (int l = 0; l < 16; ++l) {
                        lo16 += (int)q[32 * b + l]      * (int)a[b].qs[l];
                        hi16 += (int)q[32 * b + 16 + l] * (int)a[b].qs[16 + l];
                    }
                    acc[m] += a[b].d * (db[2 * b] * (float)lo16 + db[2 * b + 1] * (float)hi16);
                }
            }
        }
    } else if (qt == NcQuantType::IQ3_S) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 110u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint8_t* qs = p + 2;
            const uint8_t* qh = p + 66;
            const uint8_t* signs = p + 74;
            const uint8_t* sc = p + 106;
            int8_t q[256];
            float db[8];
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const uint8_t sc4 = (ib32 & 1) ? (sc[ib32 >> 1] >> 4) : (sc[ib32 >> 1] & 0xFu);
                db[ib32] = d * (1.0f + 2.0f * (float)sc4);
                for (int l = 0; l < 4; ++l) {
                    const uint32_t i0 = (uint32_t)qs[ib32 * 8 + 2 * l]     | (((uint32_t)(qh[ib32] >> (2 * l))     & 1u) << 8);
                    const uint32_t i1 = (uint32_t)qs[ib32 * 8 + 2 * l + 1] | (((uint32_t)(qh[ib32] >> (2 * l + 1)) & 1u) << 8);
                    const uint32_t g0 = iq::iq3s_grid[i0];
                    const uint32_t g1 = iq::iq3s_grid[i1];
                    const uint8_t sbyte = signs[ib32 * 4 + l];
                    for (int j = 0; j < 4; ++j) {
                        const int v0 = (int)((uint8_t)((g0 >> (8 * j)) & 0xFFu));
                        const int v1 = (int)((uint8_t)((g1 >> (8 * j)) & 0xFFu));
                        q[ib32 * 32 + l * 8 + j]     = (int8_t)((sbyte & iq::kmask_iq2xs[j])     ? -v0 : v0);
                        q[ib32 * 32 + l * 8 + 4 + j] = (int8_t)((sbyte & iq::kmask_iq2xs[j + 4]) ? -v1 : v1);
                    }
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int dot = 0;
                    for (int l = 0; l < 32; ++l) dot += (int)q[32 * b + l] * (int)a[b].qs[l];
                    acc[m] += (db[b] * a[b].d) * (float)dot;
                }
            }
        }
    } else if (qt == NcQuantType::MXFP4_BLK) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * 17u;
            const float d = e8m0_half_to_f32(p[0]);
            const uint8_t* qs = p + 1;
            int8_t q[32];
            for (int j = 0; j < 16; ++j) {
                q[j]      = iq::kvalues_mxfp4x2[qs[j] & 15u];
                q[j + 16] = iq::kvalues_mxfp4x2[qs[j] >> 4];
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1& a = act_ptrs[m][b];
                int dot = 0;
                for (int l = 0; l < 32; ++l) dot += (int)q[l] * (int)a.qs[l];
                acc[m] += (d * a.d) * (float)dot;
            }
        }
    } else if (qt == NcQuantType::IQ4_NL) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * 18u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint8_t* qs = p + 2;
            int8_t q[32];
            for (int j = 0; j < 16; ++j) {
                q[j]      = iq::kvalues_iq4nl[qs[j] & 15u];
                q[j + 16] = iq::kvalues_iq4nl[qs[j] >> 4];
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1& a = act_ptrs[m][b];
                int dot = 0;
                for (int l = 0; l < 32; ++l) dot += (int)q[l] * (int)a.qs[l];
                acc[m] += (d * a.d) * (float)dot;
            }
        }
    } else if (qt == NcQuantType::IQ4_XS) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 136u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint16_t sh = nc_dq::rd_u16(p + 2);
            const uint8_t* sl = p + 4;
            const uint8_t* qs = p + 8;
            int8_t q[256];
            float dl[8];
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
                dl[ib] = d * (float)(ls - 32);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t qv = qs[16 * ib + j];
                    q[32 * ib + j]      = iq::kvalues_iq4nl[qv & 15u];
                    q[32 * ib + 16 + j] = iq::kvalues_iq4nl[qv >> 4];
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int dot = 0;
                    for (int l = 0; l < 32; ++l) dot += (int)q[32 * b + l] * (int)a[b].qs[l];
                    acc[m] += (dl[b] * a[b].d) * (float)dot;
                }
            }
        }
    } else if (qt == NcQuantType::IQ1_S) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 50u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint8_t* qs = p + 2;
            const uint8_t* qh = p + 34;
            int8_t q[256];
            float dl[8], delta[8];
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t qhv = nc_dq::rd_u16(qh + ib * 2);
                dl[ib] = d * (float)(2 * ((qhv >> 12) & 7u) + 1);
                delta[ib] = (qhv & 0x8000u) ? -0.125f : 0.125f;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t gidx = (uint32_t)qs[4 * ib + l] | (((uint32_t)(qhv >> (3 * l)) & 7u) << 8);
                    const uint64_t grid = iq::iq1s_grid[gidx];
                    for (int j = 0; j < 8; ++j) {
                        q[ib * 32 + l * 8 + j] = (int8_t)((grid >> (8 * j)) & 0xFFu);
                    }
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    int dot = 0;
                    for (int l = 0; l < 32; ++l) dot += (int)q[32 * b + l] * (int)a[b].qs[l];
                    acc[m] += dl[b] * (a[b].d * (float)dot + delta[b] * a[b].s);
                }
            }
        }
    } else if (qt == NcQuantType::IQ1_M) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* p = row + (size_t)sb * 56u;
            const uint8_t* qs = p;
            const uint8_t* qh = p + 32;
            const uint16_t sc[4] = { nc_dq::rd_u16(p + 48), nc_dq::rd_u16(p + 50), nc_dq::rd_u16(p + 52), nc_dq::rd_u16(p + 54) };
            const uint16_t scale_u16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                                  ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
            const float d = nc_dq::fp16_to_f32(scale_u16);
            int8_t q[256];
            float dl[16], delta[32];
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t sc_ib = (uint16_t)(sc[ib >> 1] >> (6 * (ib & 1)));
                dl[2 * ib]     = d * (float)(2 * (sc_ib & 7u) + 1);
                dl[2 * ib + 1] = d * (float)(2 * ((sc_ib >> 3) & 7u) + 1);
                const uint8_t qh0 = qh[2 * ib], qh1 = qh[2 * ib + 1];
                const uint32_t idx[4] = {
                    (uint32_t)qs[4 * ib + 0] | (((uint32_t)qh0 << 8) & 0x700u),
                    (uint32_t)qs[4 * ib + 1] | (((uint32_t)qh0 << 4) & 0x700u),
                    (uint32_t)qs[4 * ib + 2] | (((uint32_t)qh1 << 8) & 0x700u),
                    (uint32_t)qs[4 * ib + 3] | (((uint32_t)qh1 << 4) & 0x700u)
                };
                delta[4 * ib + 0] = (qh0 & 0x08u) ? -0.125f : 0.125f;
                delta[4 * ib + 1] = (qh0 & 0x80u) ? -0.125f : 0.125f;
                delta[4 * ib + 2] = (qh1 & 0x08u) ? -0.125f : 0.125f;
                delta[4 * ib + 3] = (qh1 & 0x80u) ? -0.125f : 0.125f;
                for (int l = 0; l < 4; ++l) {
                    const uint64_t grid = iq::iq1s_grid[idx[l]];
                    for (int j = 0; j < 8; ++j) q[ib * 32 + l * 8 + j] = (int8_t)((grid >> (8 * j)) & 0xFFu);
                }
            }
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1* a = act_ptrs[m] + (sb << 3);
                for (int b = 0; b < 8; ++b) {
                    for (int hf = 0; hf < 2; ++hf) {
                        int d0 = 0, d1 = 0, sa0 = 0, sa1 = 0;
                        const int off0 = 32 * b + hf * 16;
                        for (int j = 0; j < 8; ++j) {
                            d0 += (int)q[off0 + j]     * (int)a[b].qs[hf * 16 + j];
                            d1 += (int)q[off0 + 8 + j] * (int)a[b].qs[hf * 16 + 8 + j];
                            sa0 += (int)a[b].qs[hf * 16 + j];
                            sa1 += (int)a[b].qs[hf * 16 + 8 + j];
                        }
                        const float dlt = dl[2 * b + hf] * a[b].d;
                        acc[m] += dlt * ((float)(d0 + d1) + delta[4 * b + 2 * hf] * (float)sa0 + delta[4 * b + 2 * hf + 1] * (float)sa1);
                    }
                }
            }
        }
    } else if (qt == NcQuantType::Q4_0) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * 18u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint8_t* qs = p + 2;
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1& a = act_ptrs[m][b];
                int dot = 0;
                for (int j = 0; j < 16; ++j) {
                    dot += ((int)(qs[j] & 15u) - 8) * (int)a.qs[j] + ((int)(qs[j] >> 4) - 8) * (int)a.qs[j + 16];
                }
                acc[m] += (d * a.d) * (float)dot;
            }
        }
    } else if (qt == NcQuantType::Q4_1) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * 20u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const float mn = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 2));
            const uint8_t* qs = p + 4;
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1& a = act_ptrs[m][b];
                int dot = 0;
                for (int j = 0; j < 16; ++j) {
                    dot += (int)(qs[j] & 15u) * (int)a.qs[j] + (int)(qs[j] >> 4) * (int)a.qs[j + 16];
                }
                acc[m] += (d * a.d) * (float)dot + mn * a.s;
            }
        }
    } else if (qt == NcQuantType::Q5_0) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * 22u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const uint32_t qh = nc_dq::rd_u32(p + 2);
            const uint8_t* qs = p + 6;
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1& a = act_ptrs[m][b];
                int dot = 0;
                for (int j = 0; j < 16; ++j) {
                    const int x0 = (int)((qs[j] & 15u) | (((qh >> j) << 4) & 0x10u)) - 16;
                    const int x1 = (int)((qs[j] >> 4)  | ((qh >> (j + 12)) & 0x10u)) - 16;
                    dot += x0 * (int)a.qs[j] + x1 * (int)a.qs[j + 16];
                }
                acc[m] += (d * a.d) * (float)dot;
            }
        }
    } else if (qt == NcQuantType::Q5_1) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * 24u;
            const float d = nc_dq::fp16_to_f32(nc_dq::rd_u16(p));
            const float mn = nc_dq::fp16_to_f32(nc_dq::rd_u16(p + 2));
            const uint32_t qh = nc_dq::rd_u32(p + 4);
            const uint8_t* qs = p + 8;
            for (int m = 0; m < cnt; ++m) {
                const NcCpuActQ8_1& a = act_ptrs[m][b];
                int dot = 0;
                for (int j = 0; j < 16; ++j) {
                    const int x0 = (int)((qs[j] & 15u) | (((qh >> j) << 4) & 0x10u));
                    const int x1 = (int)((qs[j] >> 4)  | ((qh >> (j + 12)) & 0x10u));
                    dot += x0 * (int)a.qs[j] + x1 * (int)a.qs[j + 16];
                }
                acc[m] += (d * a.d) * (float)dot + mn * a.s;
            }
        }
    }
    for (int m = 0; m < cnt; ++m) out_m[m] = acc[m];
}

}  // namespace

void nc_quant_f32_to_q8_1_cpu(const float* x, NcCpuActQ8_1* out, int K) noexcept {
#if defined(NC_HAVE_AVX2_TU)
    if (nc_cpu_has_avx2()) {
        nc_quant_f32_to_q8_1_avx2_impl(x, out, K);
        return;
    }
#endif
    quant_f32_to_q8_1_scalar(x, out, K);
}

void nc_f32_to_bf16_cpu(const float* src, uint16_t* dst, size_t n) noexcept {
#if defined(NC_HAVE_AVX2_TU)
    if (nc_cpu_has_avx2() && n >= 8) {
        nc_f32_to_bf16_avx2_impl(src, dst, n);
        return;
    }
#endif
    for (size_t i = 0; i < n; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, src + i, 4);
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
            dst[i] = static_cast<uint16_t>((u >> 16) | 0x0040u);
        } else {
            u += 0x7FFFu + ((u >> 16) & 1u);
            dst[i] = static_cast<uint16_t>(u >> 16);
        }
    }
}

void nc_kquant_row_multi_tok_cpu_isa(int isa, NcQuantType qt, const uint8_t* row,
                                     const NcCpuActQ8_1* const* act_ptrs, int cnt, int K, float* out_m) noexcept {
    if (isa == 3 && nc_cpu_has_avx512()) {
#if defined(NC_HAVE_AVX512_TU)
        // Force the AVX-512 kernels for the parity tests (production dispatch picks the fastest tier per type).
        switch (qt) {
            case NcQuantType::Q4_K: nc_q4k_row_multi_tok_avx512_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::Q6_K: nc_q6k_row_multi_tok_avx512_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::Q5_K: nc_q5k_row_multi_tok_avx512_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::Q3_K: nc_q3k_row_multi_tok_avx512_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::Q8_0: nc_q8_0_row_multi_tok_avx512_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::MXFP4_BLK: nc_mxfp4blk_row_multi_tok_avx512_impl(row, act_ptrs, cnt, K, out_m); return;
            default: break;
        }
#endif
    }
    if (isa >= 2 && nc_cpu_has_avx512()) {
#if defined(NC_HAVE_AVX512_TU)
        // Microbenchmarks on the 9950X3D: the 512-bit Q4_K/Q5_K/Q3_K/Q8_0 kernels are slower than the 256-bit
        // AVX2 kernels (extra unpack + dual-half horizontal sums; +4..23% for AVX2); only Q6_K wins (~+4%).
        if (qt == NcQuantType::Q6_K) { nc_q6k_row_multi_tok_avx512_impl(row, act_ptrs, cnt, K, out_m); return; }
        // GGUF MXFP4: 15.0 vs 11.4 Gweights/s per core against AVX2 (Xeon W-3223, one token).
        if (qt == NcQuantType::MXFP4_BLK) { nc_mxfp4blk_row_multi_tok_avx512_impl(row, act_ptrs, cnt, K, out_m); return; }
#endif
    }
    if (isa >= 1 && nc_cpu_has_avx2()) {
#if defined(NC_HAVE_AVX2_TU)
        switch (qt) {
            case NcQuantType::Q4_K: nc_q4k_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::Q6_K: nc_q6k_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::Q5_K: nc_q5k_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::Q3_K: nc_q3k_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::Q8_0: nc_q8_0_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::IQ2_XXS: nc_iq2xxs_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::IQ2_XS:  nc_iq2xs_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::IQ3_XXS: nc_iq3xxs_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m); return;
            case NcQuantType::MXFP4_BLK: nc_mxfp4blk_row_multi_tok_avx2_impl(row, act_ptrs, cnt, K, out_m); return;
            default: break;
        }
#endif
    }
    kquant_row_multi_tok_scalar(qt, row, act_ptrs, cnt, K, out_m);
}

void nc_kquant_row_multi_tok_cpu(NcQuantType qt, const uint8_t* row,
                                 const NcCpuActQ8_1* const* act_ptrs, int cnt, int K, float* out_m) noexcept {
    nc_kquant_row_multi_tok_cpu_isa(2, qt, row, act_ptrs, cnt, K, out_m);
}

float nc_kquant_dot_q8_1_cpu(NcQuantType qt, const uint8_t* row, const NcCpuActQ8_1* act, int K) noexcept {
    const NcCpuActQ8_1* ptrs[1] = { act };
    float out = 0.0f;
    nc_kquant_row_multi_tok_cpu(qt, row, ptrs, 1, K, &out);
    return out;
}

#if defined(__linux__)
namespace {

// The logical CPUs in this process's affinity mask, or an empty list if it cannot be read.
std::vector<int> affinity_cpus() {
    std::vector<int> cpus;
    long n = std::max<long>(sysconf(_SC_NPROCESSORS_CONF), CPU_SETSIZE);
    for (int attempt = 0; attempt < 6; ++attempt, n *= 2) {   // EINVAL: the kernel's mask is wider, grow the set
        cpu_set_t* set = CPU_ALLOC(n);
        if (set == nullptr) break;
        const size_t bytes = CPU_ALLOC_SIZE(n);
        CPU_ZERO_S(bytes, set);
        const int rc = sched_getaffinity(0, bytes, set);
        const int err = errno;
        if (rc == 0) {
            for (long c = 0; c < n; ++c)
                if (CPU_ISSET_S(c, bytes, set)) cpus.push_back(static_cast<int>(c));
        }
        CPU_FREE(set);
        if (rc == 0 || err != EINVAL) break;
    }
    return cpus;
}

}  // namespace
#endif

int nc_usable_cpu_count() {
#if defined(__linux__)
    const std::vector<int> cpus = affinity_cpus();
    if (!cpus.empty()) return static_cast<int>(cpus.size());
#endif
    return std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
}

// hardware_concurrency() counts every online CPU, including those a container cpuset or taskset forbids. The
// pool's workers spin while they wait, so more workers than allowed CPUs is very costly (a 15-CPU cpuset on a
// 32-thread host: 30 threads, decode at ~34 instead of ~80 tok/s). On Linux, size the pool from the affinity mask:
// keep three logical CPUs free for the engine thread, async coordinator, and OS while preserving SMT memory-latency
// hiding on multi-channel DDR4/DDR5 workstations (measured +10.5% to +13.6% faster prefill on 12c/24t Threadripper
// vs capping to physical cores - 1).
int nc_auto_cpu_threads() {
#if defined(__linux__)
    const std::vector<int> cpus = affinity_cpus();
    if (!cpus.empty()) {
        const int n = static_cast<int>(cpus.size());
        return std::max(1, n - 3);
    }
#endif
    const int hc = static_cast<int>(std::thread::hardware_concurrency());
    return std::max(1, hc > 4 ? hc - 2 : hc);   // previous default (non-Linux, or the mask could not be read)
}

CpuMxfp4Pool::CpuMxfp4Pool(int num_threads) {
    use_avx512_ = nc_cpu_has_avx512();
    use_avx2_ = nc_cpu_has_avx2();
    if (num_threads <= 0) {
        num_threads_ = nc_auto_cpu_threads();
    } else {
        num_threads_ = std::max(1, num_threads);
    }
    prof_thr_ = std::getenv("NC_PROF_THREADS") != nullptr;
    thr_in_us_.assign((size_t)num_threads_, 0.0); thr_out_us_.assign((size_t)num_threads_, 0.0);
    workers_.reserve(static_cast<size_t>(num_threads_ - 1));
    for (int t = 1; t < num_threads_; ++t) {
        workers_.emplace_back([this, t]() { worker_loop(t); });
    }
    async_thread_ = std::thread([this]() { async_loop(); });
}

CpuMxfp4Pool::CpuMxfp4Pool(const std::vector<int>& cpus) : pin_cpus_(cpus) {
    use_avx512_ = nc_cpu_has_avx512();
    use_avx2_ = nc_cpu_has_avx2();
    num_threads_ = std::max(1, (int)cpus.size());
    prof_thr_ = std::getenv("NC_PROF_THREADS") != nullptr;
    thr_in_us_.assign((size_t)num_threads_, 0.0); thr_out_us_.assign((size_t)num_threads_, 0.0);
    workers_.reserve(static_cast<size_t>(num_threads_ - 1));
    for (int t = 1; t < num_threads_; ++t) {
        workers_.emplace_back([this, t]() { pin_self(t); worker_loop(t); });
    }
    async_thread_ = std::thread([this]() { pin_self(0); async_loop(); });
}

void CpuMxfp4Pool::pin_self(int tid) {
#if defined(__linux__)
    if (pin_cpus_.empty()) return;
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(pin_cpus_[(size_t)tid % pin_cpus_.size()], &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) std::fprintf(stderr, "[nc] pool thread %d: pin to CPU %d failed\n", tid, pin_cpus_[(size_t)tid % pin_cpus_.size()]);
#else
    (void)tid;
#endif
}

CpuMxfp4Pool::~CpuMxfp4Pool() {
    wait_groups_async();
    stop_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(worker_mu_);
        epoch_.fetch_add(1, std::memory_order_release);
    }
    worker_cv_.notify_all();
    {
        std::lock_guard<std::mutex> lk(async_mu_);
        async_epoch_.fetch_add(1, std::memory_order_release);
    }
    async_cv_.notify_all();
    if (async_thread_.joinable()) async_thread_.join();
    for (auto& w : workers_) if (w.joinable()) w.join();
}

void CpuMxfp4Pool::async_loop() {
    uint64_t seen = 0;
    while (true) {
        uint64_t cur = async_epoch_.load(std::memory_order_acquire);
        if (cur == seen) {
            bool woke = false;
            for (int spin = 0; spin < 2000; ++spin) {
                cur = async_epoch_.load(std::memory_order_acquire);
                if (cur != seen) { woke = true; break; }
                cpu_relax();
            }
            if (!woke && !stop_.load(std::memory_order_acquire)) {
                const auto yield_start = std::chrono::steady_clock::now();
                for (int y = 0; ; ++y) {
                    std::this_thread::yield();
                    cur = async_epoch_.load(std::memory_order_acquire);
                    if (cur != seen) { woke = true; break; }
                    if (stop_.load(std::memory_order_acquire)) break;
                    if ((y & 63) == 63 &&
                        std::chrono::steady_clock::now() - yield_start >= std::chrono::milliseconds(5)) {
                        break;
                    }
                }
            }
            if (!woke) {
                if (stop_.load(std::memory_order_acquire)) break;
                std::unique_lock<std::mutex> lk(async_mu_);
                async_sleeping_.fetch_add(1, std::memory_order_seq_cst);
                async_cv_.wait(lk, [&]() {
                    return async_epoch_.load(std::memory_order_seq_cst) != seen ||
                           stop_.load(std::memory_order_seq_cst);
                });
                async_sleeping_.fetch_sub(1, std::memory_order_relaxed);
                cur = async_epoch_.load(std::memory_order_acquire);
                if (cur == seen && stop_.load(std::memory_order_acquire)) break;
            }
        }
        seen = cur;
        if (stop_.load(std::memory_order_acquire)) break;
        // NC_PROF_HOST: handoff latency (start_groups_async -> here) and run_groups time, averaged per job.
        static const bool prof = std::getenv("NC_PROF_HOST") != nullptr;
        const auto t_run = std::chrono::steady_clock::now();
        cur_rows_req_ = async_rows_;
        if (async_n_groups_ > 0)
            run_groups(async_groups_, async_n_groups_, async_latent_all_, async_out_,
                       async_n_tokens_, async_latent_dim_, async_inter_dim_, async_clamp_);
        cur_rows_req_ = false;
        if (async_partner_) {   // STRATA_NC_NUMA_SPLIT: merge the other node's experts (row jobs wrote in place)
            async_partner_->wait_groups_async();
            if (!async_rows_) {
                const size_t n = (size_t)async_n_tokens_ * (size_t)async_latent_dim_;
                for (size_t i = 0; i < n; ++i) async_out_[i] += async_partner_out_[i];
            }
        }
        if (prof) {
            static double hand_us = 0, run_us = 0, grp = 0, tok = 0; static long n = 0;
            const auto t_end = std::chrono::steady_clock::now();
            hand_us += std::chrono::duration<double, std::micro>(t_run - async_t_start_).count();
            run_us += std::chrono::duration<double, std::micro>(t_end - t_run).count();
            grp += async_n_groups_; tok += async_n_tokens_;
            if (++n % 7168 == 0) {
                std::fprintf(stderr, "[nc] cpu pool /job: handoff %.1f us | run_groups %.1f us | groups %.2f | tokens %.2f\n",
                             hand_us / 7168, run_us / 7168, grp / 7168, tok / 7168);
                hand_us = run_us = grp = tok = 0;
            }
        }
        if (async_signal_) {
            std::atomic_thread_fence(std::memory_order_seq_cst);   // out_accum stores before the flag (TSO + fence)
            *async_signal_ = async_signal_val_;
        }
        async_done_.store(true, std::memory_order_release);
    }
}

void CpuMxfp4Pool::start_groups_async(const CpuExpertGroup* groups, int n_groups,
                                      const float* latent_in_all, float* out_accum, int n_tokens,
                                      int latent_dim, int inter_dim, float clamp_scale,
                                      volatile uint32_t* signal, uint32_t signal_val,
                                      CpuMxfp4Pool* partner, const float* partner_out, bool rows) {
    if (signal || async_signal_ || async_partner_) wait_groups_async();   // a signalled / merging job may still be finishing
    async_partner_ = partner;
    async_partner_out_ = partner_out;
    async_rows_ = rows && rs_ != nullptr;
    if (n_groups <= 0 && !partner) {
        if (signal) { std::atomic_thread_fence(std::memory_order_seq_cst); *signal = signal_val; }
        async_done_.store(true, std::memory_order_release);
        return;
    }
    async_signal_ = signal;
    async_signal_val_ = signal_val;
    if (signal && n_groups > 0) {
        async_groups_copy_.assign(groups, groups + n_groups);
        groups = async_groups_copy_.data();
    }
    async_groups_ = groups;
    async_n_groups_ = n_groups;
    async_latent_all_ = latent_in_all;
    async_out_ = out_accum;
    async_n_tokens_ = n_tokens;
    async_latent_dim_ = latent_dim;
    async_inter_dim_ = inter_dim;
    async_clamp_ = clamp_scale;
    async_done_.store(false, std::memory_order_release);
    async_t_start_ = std::chrono::steady_clock::now();
    async_epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (async_sleeping_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(async_mu_);
        async_cv_.notify_one();
    }
}

void CpuMxfp4Pool::wait_groups_async() {
    while (!async_done_.load(std::memory_order_acquire)) {
        for (int spin = 0; spin < 1000; ++spin) {
            if (async_done_.load(std::memory_order_acquire)) return;
            cpu_relax();
        }
        std::this_thread::yield();
    }
}

void CpuMxfp4Pool::worker_loop(int tid) {
    uint64_t seen = 0;
    while (true) {
        uint64_t cur = epoch_.load(std::memory_order_acquire);
        if (cur == seen) {
            bool woke = false;
            for (int spin = 0; spin < 2000; ++spin) {
                cur = epoch_.load(std::memory_order_acquire);
                if (cur != seen) { woke = true; break; }
                cpu_relax();
            }
            if (!woke && !stop_.load(std::memory_order_acquire)) {
                const auto yield_start = std::chrono::steady_clock::now();
                for (int y = 0; ; ++y) {
                    std::this_thread::yield();
                    cur = epoch_.load(std::memory_order_acquire);
                    if (cur != seen) { woke = true; break; }
                    if (stop_.load(std::memory_order_acquire)) break;
                    if ((y & 63) == 63 &&
                        std::chrono::steady_clock::now() - yield_start >= std::chrono::milliseconds(5)) {
                        break;
                    }
                }
            }
            if (!woke) {
                if (stop_.load(std::memory_order_acquire)) break;
                std::unique_lock<std::mutex> lk(worker_mu_);
                sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
                worker_cv_.wait(lk, [&]() {
                    return epoch_.load(std::memory_order_seq_cst) != seen ||
                           stop_.load(std::memory_order_seq_cst);
                });
                sleeping_workers_.fetch_sub(1, std::memory_order_relaxed);
                cur = epoch_.load(std::memory_order_acquire);
                if (cur == seen && stop_.load(std::memory_order_acquire)) break;
            }
        }
        seen = cur;
        if (stop_.load(std::memory_order_acquire)) break;
        if (prof_thr_) {
            const auto ti = std::chrono::steady_clock::now();
            run_single_range(tid);
            const auto to = std::chrono::steady_clock::now();
            thr_in_us_[(size_t)tid] = std::chrono::duration<double, std::micro>(ti - phase_t0_).count();
            thr_out_us_[(size_t)tid] = std::chrono::duration<double, std::micro>(to - phase_t0_).count();
        } else {
            run_single_range(tid);
        }
        done_count_.fetch_add(1, std::memory_order_release);
    }
}

// STRATA_NC_POOL_TILE0 / _TILE1: rows per work item in the w1 / w2 phase (multiple of 4, default 64 / 32).
static int pool_tile_env(const char* name, int def) {
    const char* v = std::getenv(name);
    const int t = v ? std::atoi(v) : def;
    return (t >= 4 && (t % 4) == 0) ? t : def;
}

void CpuMxfp4Pool::run_single_range(int tid) {
    const int p = phase_.load(std::memory_order_relaxed);
    const int n_groups = cur_n_groups_;
    const int H = cur_latent_dim_;
    const int I = cur_inter_dim_;
    const size_t w1_pstride = static_cast<size_t>(H >> 1);
    const size_t w1_sstride = static_cast<size_t>(H >> 5);
    const size_t w2_pstride = static_cast<size_t>(I >> 1);
    const size_t w2_sstride = static_cast<size_t>(I >> 5);
    const size_t q8_per_H = static_cast<size_t>(H >> 6);
    const size_t q8_per_I = static_cast<size_t>(I >> 6);

    if (p == 0) {
        static const int TILE = pool_tile_env("STRATA_NC_POOL_TILE0", 64);   // rows of w1 per work item
        const int tiles_per_grp = (cur_w1_hi_ - cur_w1_lo_ + TILE - 1) / TILE;   // STRATA_NC_NUMA_ROWS: this pool's rows
        const int total_work = n_groups * tiles_per_grp;
        std::vector<strata::quant::sk::BlockQ8_1_G64> qx_grp;
        std::vector<float> sk_tile_out;
        while (true) {
            int w = next_work_.fetch_add(1, std::memory_order_relaxed);
            if (w >= total_work) break;
            int g_i = w / tiles_per_grp;
            int r0  = cur_w1_lo_ + (w % tiles_per_grp) * TILE;
            int r1  = std::min(r0 + TILE, cur_w1_hi_);
            const auto& grp = cur_groups_[g_i];
            const int cnt = grp.count;
            const int ioff = grp_inter_off_[g_i];

            if (grp.fmt == ExpertFmt::MXFP4) {
                if (cnt == 1) {
                    const float* x = cur_latent_all_ + static_cast<size_t>(grp.token_idx[0]) * H;
                    float* dst = cur_inter_ + static_cast<size_t>(ioff) * I;
                    int r = r0;
                    for (; r + 3 < r1; r += 4) {
                        float o4[4];
                        mxfp4_gemv_4rows(
                            use_avx512_,
                            use_avx2_,
                            grp.w1_packed + static_cast<size_t>(r) * w1_pstride, w1_pstride,
                            grp.w1_scale  + static_cast<size_t>(r) * w1_sstride, w1_sstride,
                            x, H, o4);
                        dst[r + 0] = clamped_relu2_scalar(o4[0], cur_clamp_);
                        dst[r + 1] = clamped_relu2_scalar(o4[1], cur_clamp_);
                        dst[r + 2] = clamped_relu2_scalar(o4[2], cur_clamp_);
                        dst[r + 3] = clamped_relu2_scalar(o4[3], cur_clamp_);
                    }
                    for (; r < r1; ++r) {
                        dst[r] = clamped_relu2_scalar(
                            mxfp4_dot_f32_avx2(grp.w1_packed + static_cast<size_t>(r) * w1_pstride,
                                               grp.w1_scale  + static_cast<size_t>(r) * w1_sstride, x, H),
                            cur_clamp_);
                    }
                } else {
                    const float* x_ptrs[8];
                    for (int m = 0; m < cnt; ++m) x_ptrs[m] = cur_latent_all_ + static_cast<size_t>(grp.token_idx[m]) * H;
                    float om[8];
                    for (int r = r0; r < r1; ++r) {
                        mxfp4_row_multi_tok(
                            use_avx512_,
                            use_avx2_,
                            grp.w1_packed + static_cast<size_t>(r) * w1_pstride,
                            grp.w1_scale  + static_cast<size_t>(r) * w1_sstride,
                            x_ptrs, cnt, H, om);
                        for (int m = 0; m < cnt; ++m) {
                            cur_inter_[static_cast<size_t>(ioff + m) * I + r] = clamped_relu2_scalar(om[m], cur_clamp_);
                        }
                    }
                }
            } else if (grp.fmt == ExpertFmt::KQUANT) {
                const size_t rb = nc_qtype_row_bytes(grp.w1_qtype, H);
                const size_t kq_per_H = static_cast<size_t>(H >> 5);
                const NcCpuActQ8_1* act_ptrs[NC_KQUANT_MAX_GROUP];
                for (int m = 0; m < cnt; ++m) {
                    act_ptrs[m] = kq_x_q8_.data() + static_cast<size_t>(grp.token_idx[m]) * kq_per_H;
                }
                float om[NC_KQUANT_MAX_GROUP];
                for (int r = r0; r < r1; ++r) {
                    nc_kquant_row_multi_tok_cpu(grp.w1_qtype, grp.w1_packed + static_cast<size_t>(r) * rb, act_ptrs, cnt, H, om);
                    for (int m = 0; m < cnt; ++m) {
                        cur_inter_[static_cast<size_t>(ioff + m) * I + r] = clamped_relu2_scalar(om[m], cur_clamp_);
                    }
                }
            } else if (grp.fmt == ExpertFmt::STRATA_MIXED) {
                const int nrows = r1 - r0;
                if (grp.w1_code == 9) {
                    const uint8_t* s1 = grp.w1_scale ? grp.w1_scale : (grp.w1_packed + static_cast<size_t>(I) * w1_pstride);
                    if (cnt == 1) {
                        const float* x = cur_latent_all_ + static_cast<size_t>(grp.token_idx[0]) * H;
                        float* dst = cur_inter_ + static_cast<size_t>(ioff) * I;
                        int r = r0;
                        for (; r + 3 < r1; r += 4) {
                            float o4[4];
                            mxfp4_gemv_4rows(
                                use_avx512_,
                                use_avx2_,
                                grp.w1_packed + static_cast<size_t>(r) * w1_pstride, w1_pstride,
                                s1            + static_cast<size_t>(r) * w1_sstride, w1_sstride,
                                x, H, o4);
                            dst[r + 0] = clamped_relu2_scalar(o4[0], cur_clamp_);
                            dst[r + 1] = clamped_relu2_scalar(o4[1], cur_clamp_);
                            dst[r + 2] = clamped_relu2_scalar(o4[2], cur_clamp_);
                            dst[r + 3] = clamped_relu2_scalar(o4[3], cur_clamp_);
                        }
                        for (; r < r1; ++r) {
                            dst[r] = clamped_relu2_scalar(
                                mxfp4_dot_f32_avx2(grp.w1_packed + static_cast<size_t>(r) * w1_pstride,
                                                   s1            + static_cast<size_t>(r) * w1_sstride, x, H),
                                cur_clamp_);
                        }
                    } else {
                        const float* x_ptrs[8];
                        for (int m = 0; m < cnt; ++m) x_ptrs[m] = cur_latent_all_ + static_cast<size_t>(grp.token_idx[m]) * H;
                        float om[8];
                        for (int r = r0; r < r1; ++r) {
                            mxfp4_row_multi_tok(
                                use_avx512_,
                                use_avx2_,
                                grp.w1_packed + static_cast<size_t>(r) * w1_pstride,
                                s1            + static_cast<size_t>(r) * w1_sstride,
                                x_ptrs, cnt, H, om);
                            for (int m = 0; m < cnt; ++m) {
                                cur_inter_[static_cast<size_t>(ioff + m) * I + r] = clamped_relu2_scalar(om[m], cur_clamp_);
                            }
                        }
                    }
                } else if (grp.w1_code == 3) {
                    const size_t row_bytes = static_cast<size_t>(H >> 8) * 102u;
                    if (cnt == 1) {
                        const auto* qx = strata_x_q8_.data() + static_cast<size_t>(grp.token_idx[0]) * q8_per_H;
                        float* dst = cur_inter_ + static_cast<size_t>(ioff) * I;
                        for (int r = r0; r < r1; ++r) {
                            float v = strata::quant::sk::dot_sk_q8_1_row(
                                grp.w1_packed + static_cast<size_t>(r) * row_bytes,
                                strata::quant::sk::SkCode::S3_K, qx, static_cast<size_t>(H));
                            dst[r] = clamped_relu2_scalar(v, cur_clamp_);
                        }
                    } else {
                        qx_grp.resize(static_cast<size_t>(cnt) * q8_per_H);
                        for (int m = 0; m < cnt; ++m) {
                            std::memcpy(qx_grp.data() + static_cast<size_t>(m) * q8_per_H,
                                        strata_x_q8_.data() + static_cast<size_t>(grp.token_idx[m]) * q8_per_H,
                                        q8_per_H * sizeof(strata::quant::sk::BlockQ8_1_G64));
                        }
                        sk_tile_out.resize(static_cast<size_t>(cnt) * static_cast<size_t>(nrows));
                        strata::quant::sk::gemm_sk_q8_1(
                            grp.w1_packed + static_cast<size_t>(r0) * row_bytes,
                            strata::quant::sk::SkCode::S3_K, qx_grp.data(), sk_tile_out.data(),
                            static_cast<size_t>(nrows), static_cast<size_t>(H), static_cast<size_t>(cnt));
                        for (int m = 0; m < cnt; ++m) {
                            float* dst = cur_inter_ + static_cast<size_t>(ioff + m) * I + r0;
                            const float* src = sk_tile_out.data() + static_cast<size_t>(m) * nrows;
                            for (int j = 0; j < nrows; ++j) dst[j] = clamped_relu2_scalar(src[j], cur_clamp_);
                        }
                    }
                } else {
                    const size_t row_bytes = static_cast<size_t>(H >> 8) * 70u;
                    if (cnt == 1) {
                        const auto* qx = strata_x_q8_.data() + static_cast<size_t>(grp.token_idx[0]) * q8_per_H;
                        float* dst = cur_inter_ + static_cast<size_t>(ioff) * I;
                        for (int r = r0; r < r1; ++r) {
                            float v = dot_s2_e8p_q8_1_row_cpu(
                                use_avx2_,
                                grp.w1_packed + static_cast<size_t>(r) * row_bytes,
                                grp.e8p_table, qx, static_cast<size_t>(H));
                            dst[r] = clamped_relu2_scalar(v, cur_clamp_);
                        }
                    } else {
                        qx_grp.resize(static_cast<size_t>(cnt) * q8_per_H);
                        for (int m = 0; m < cnt; ++m) {
                            std::memcpy(qx_grp.data() + static_cast<size_t>(m) * q8_per_H,
                                        strata_x_q8_.data() + static_cast<size_t>(grp.token_idx[m]) * q8_per_H,
                                        q8_per_H * sizeof(strata::quant::sk::BlockQ8_1_G64));
                        }
                        sk_tile_out.resize(static_cast<size_t>(cnt) * static_cast<size_t>(nrows));
                        gemm_s2_e8p_q8_1_cpu(
                            use_avx2_,
                            grp.w1_packed + static_cast<size_t>(r0) * row_bytes,
                            grp.e8p_table, qx_grp.data(), sk_tile_out.data(),
                            static_cast<size_t>(nrows), static_cast<size_t>(H), static_cast<size_t>(cnt));
                        for (int m = 0; m < cnt; ++m) {
                            float* dst = cur_inter_ + static_cast<size_t>(ioff + m) * I + r0;
                            const float* src = sk_tile_out.data() + static_cast<size_t>(m) * nrows;
                            for (int j = 0; j < nrows; ++j) dst[j] = clamped_relu2_scalar(src[j], cur_clamp_);
                        }
                    }
                }
            } else {
                // Strata native S4_K / S3_K / S2_K with fwht64 + Q8_1_G64 (uses multi-token gemm_sk_q8_1 for cnt>1!)
                auto code = fmt_to_sk(grp.fmt);
                const size_t row_bytes = static_cast<size_t>(H / strata::quant::sk::QK_S) * strata::quant::sk::superblock_bytes(code);
                const int nrows = r1 - r0;
                if (cnt == 1) {
                    const auto* qx = sk_x_q8_.data() + static_cast<size_t>(grp.token_idx[0]) * q8_per_H;
                    float* dst = cur_inter_ + static_cast<size_t>(ioff) * I;
                    for (int r = r0; r < r1; ++r) {
                        float v = strata::quant::sk::dot_sk_q8_1_row(
                            grp.w1_packed + static_cast<size_t>(r) * row_bytes, code, qx, static_cast<size_t>(H));
                        dst[r] = clamped_relu2_scalar(v, cur_clamp_);
                    }
                } else {
                    qx_grp.resize(static_cast<size_t>(cnt) * q8_per_H);
                    for (int m = 0; m < cnt; ++m) {
                        std::memcpy(qx_grp.data() + static_cast<size_t>(m) * q8_per_H,
                                    sk_x_q8_.data() + static_cast<size_t>(grp.token_idx[m]) * q8_per_H,
                                    q8_per_H * sizeof(strata::quant::sk::BlockQ8_1_G64));
                    }
                    sk_tile_out.resize(static_cast<size_t>(cnt) * static_cast<size_t>(nrows));
                    strata::quant::sk::gemm_sk_q8_1(
                        grp.w1_packed + static_cast<size_t>(r0) * row_bytes,
                        code, qx_grp.data(), sk_tile_out.data(),
                        static_cast<size_t>(nrows), static_cast<size_t>(H), static_cast<size_t>(cnt));
                    for (int m = 0; m < cnt; ++m) {
                        float* dst = cur_inter_ + static_cast<size_t>(ioff + m) * I + r0;
                        const float* src = sk_tile_out.data() + static_cast<size_t>(m) * nrows;
                        for (int j = 0; j < nrows; ++j) dst[j] = clamped_relu2_scalar(src[j], cur_clamp_);
                    }
                }
            }
        }
    } else if (p == 2) {
        const size_t kq_per_I = static_cast<size_t>(I >> 5);
        while (true) {
            int idx = next_work_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= cur_total_group_toks_) break;
            nc_quant_f32_to_q8_1_cpu(
                cur_inter_ + static_cast<size_t>(idx) * I,
                kq_inter_q8_.data() + static_cast<size_t>(idx) * kq_per_I, I);
        }
    } else if (p == 3) {
        const size_t out_elems = static_cast<size_t>(cur_n_tokens_) * static_cast<size_t>(H);
        const size_t span = (out_elems + static_cast<size_t>(num_threads_) - 1) / static_cast<size_t>(num_threads_);
        const size_t i0 = std::min(static_cast<size_t>(tid) * span, out_elems);
        const size_t i1 = std::min(i0 + span, out_elems);
        const bool all_rows = (cur_w2_lo_ == 0 && cur_w2_hi_ == H);
        for (size_t b = i0; b < i1; b += 256) {
            const size_t e = std::min(b + 256, i1);
            for (int t = 0; t < num_threads_; ++t) {
                const float* src = tls_out_.data() + static_cast<size_t>(t) * out_elems;
                if (all_rows) {
                    for (size_t i = b; i < e; ++i) cur_out_[i] += src[i];
                } else {   // STRATA_NC_NUMA_ROWS: the other pool owns the other rows of cur_out_
                    for (size_t i = b; i < e; ++i) {
                        const int r = static_cast<int>(i % static_cast<size_t>(H));
                        if (r >= cur_w2_lo_ && r < cur_w2_hi_) cur_out_[i] += src[i];
                    }
                }
            }
        }
    } else {
        static const int TILE = pool_tile_env("STRATA_NC_POOL_TILE1", 32);   // rows of w2 per work item
        const int tiles_per_grp = (cur_w2_hi_ - cur_w2_lo_ + TILE - 1) / TILE;
        const int total_work = n_groups * tiles_per_grp;
        float* my_out = tls_out_.data() + static_cast<size_t>(tid) * static_cast<size_t>(cur_n_tokens_) * static_cast<size_t>(H);
        std::memset(my_out, 0, static_cast<size_t>(cur_n_tokens_) * static_cast<size_t>(H) * sizeof(float));

        std::vector<float> rot_tmp;
        std::vector<strata::quant::sk::BlockQ8_1_G64> qi_tmp;
        std::vector<float> sk_tile_out;
        int cached_sk_grp = -1;

        while (true) {
            int w = next_work_.fetch_add(1, std::memory_order_relaxed);
            if (w >= total_work) break;
            int g_i = w / tiles_per_grp;
            int r0  = cur_w2_lo_ + (w % tiles_per_grp) * TILE;
            int r1  = std::min(r0 + TILE, cur_w2_hi_);
            const auto& grp = cur_groups_[g_i];
            const int cnt = grp.count;
            const int ioff = grp_inter_off_[g_i];

            if (grp.fmt == ExpertFmt::MXFP4) {
                if (cnt == 1) {
                    const float* x = cur_inter_ + static_cast<size_t>(ioff) * I;
                    float* dst = my_out + static_cast<size_t>(grp.token_idx[0]) * H;
                    const float wt = grp.weight[0];
                    int r = r0;
                    for (; r + 3 < r1; r += 4) {
                        float o4[4];
                        mxfp4_gemv_4rows(
                            use_avx512_,
                            use_avx2_,
                            grp.w2_packed + static_cast<size_t>(r) * w2_pstride, w2_pstride,
                            grp.w2_scale  + static_cast<size_t>(r) * w2_sstride, w2_sstride,
                            x, I, o4);
                        dst[r + 0] += o4[0] * wt;
                        dst[r + 1] += o4[1] * wt;
                        dst[r + 2] += o4[2] * wt;
                        dst[r + 3] += o4[3] * wt;
                    }
                    for (; r < r1; ++r) {
                        dst[r] += mxfp4_dot_f32_avx2(
                            grp.w2_packed + static_cast<size_t>(r) * w2_pstride,
                            grp.w2_scale  + static_cast<size_t>(r) * w2_sstride, x, I) * wt;
                    }
                } else {
                    const float* x_ptrs[8];
                    for (int m = 0; m < cnt; ++m) x_ptrs[m] = cur_inter_ + static_cast<size_t>(ioff + m) * I;
                    float om[8];
                    for (int r = r0; r < r1; ++r) {
                        mxfp4_row_multi_tok(
                            use_avx512_,
                            use_avx2_,
                            grp.w2_packed + static_cast<size_t>(r) * w2_pstride,
                            grp.w2_scale  + static_cast<size_t>(r) * w2_sstride,
                            x_ptrs, cnt, I, om);
                        for (int m = 0; m < cnt; ++m) {
                            my_out[static_cast<size_t>(grp.token_idx[m]) * H + r] += om[m] * grp.weight[m];
                        }
                    }
                }
            } else if (grp.fmt == ExpertFmt::KQUANT) {
                const size_t rb = nc_qtype_row_bytes(grp.w2_qtype, I);
                const size_t kq_per_I = static_cast<size_t>(I >> 5);
                const NcCpuActQ8_1* act_ptrs[NC_KQUANT_MAX_GROUP];
                for (int m = 0; m < cnt; ++m) {
                    act_ptrs[m] = kq_inter_q8_.data() + static_cast<size_t>(ioff + m) * kq_per_I;
                }
                float om[NC_KQUANT_MAX_GROUP];
                for (int r = r0; r < r1; ++r) {
                    nc_kquant_row_multi_tok_cpu(grp.w2_qtype, grp.w2_packed + static_cast<size_t>(r) * rb, act_ptrs, cnt, I, om);
                    for (int m = 0; m < cnt; ++m) {
                        my_out[static_cast<size_t>(grp.token_idx[m]) * H + r] += om[m] * grp.weight[m];
                    }
                }
            } else if (grp.fmt == ExpertFmt::STRATA_MIXED) {
                const int nrows = r1 - r0;
                if (grp.w2_code == 9) {
                    const uint8_t* s2 = grp.w2_scale ? grp.w2_scale : (grp.w2_packed + static_cast<size_t>(H) * w2_pstride);
                    if (cnt == 1) {
                        const float* x = cur_inter_ + static_cast<size_t>(ioff) * I;
                        float* dst = my_out + static_cast<size_t>(grp.token_idx[0]) * H;
                        const float wt = grp.weight[0];
                        int r = r0;
                        for (; r + 3 < r1; r += 4) {
                            float o4[4];
                            mxfp4_gemv_4rows(
                                use_avx512_,
                                use_avx2_,
                                grp.w2_packed + static_cast<size_t>(r) * w2_pstride, w2_pstride,
                                s2            + static_cast<size_t>(r) * w2_sstride, w2_sstride,
                                x, I, o4);
                            dst[r + 0] += o4[0] * wt;
                            dst[r + 1] += o4[1] * wt;
                            dst[r + 2] += o4[2] * wt;
                            dst[r + 3] += o4[3] * wt;
                        }
                        for (; r < r1; ++r) {
                            dst[r] += mxfp4_dot_f32_avx2(
                                grp.w2_packed + static_cast<size_t>(r) * w2_pstride,
                                s2            + static_cast<size_t>(r) * w2_sstride, x, I) * wt;
                        }
                    } else {
                        const float* x_ptrs[8];
                        for (int m = 0; m < cnt; ++m) x_ptrs[m] = cur_inter_ + static_cast<size_t>(ioff + m) * I;
                        float om[8];
                        for (int r = r0; r < r1; ++r) {
                            mxfp4_row_multi_tok(
                                use_avx512_,
                                use_avx2_,
                                grp.w2_packed + static_cast<size_t>(r) * w2_pstride,
                                s2            + static_cast<size_t>(r) * w2_sstride,
                                x_ptrs, cnt, I, om);
                            for (int m = 0; m < cnt; ++m) {
                                my_out[static_cast<size_t>(grp.token_idx[m]) * H + r] += om[m] * grp.weight[m];
                            }
                        }
                    }
                } else {
                    if (cached_sk_grp != g_i) {
                        rot_tmp.resize(static_cast<size_t>(I));
                        qi_tmp.resize(static_cast<size_t>(cnt) * q8_per_I);
                        for (int m = 0; m < cnt; ++m) {
                            const float* xm = cur_inter_ + static_cast<size_t>(ioff + m) * I;
                            fwht128_f32_baseline(xm, rot_tmp.data(), static_cast<size_t>(I));
                            strata::quant::sk::quantize_q8_1_g64(rot_tmp.data(), qi_tmp.data() + static_cast<size_t>(m) * q8_per_I, static_cast<size_t>(I));
                        }
                        cached_sk_grp = g_i;
                    }
                    if (grp.w2_code == 3) {
                        const size_t row_bytes = static_cast<size_t>(I >> 8) * 102u;
                        if (cnt == 1) {
                            float* dst = my_out + static_cast<size_t>(grp.token_idx[0]) * H;
                            const float wt = grp.weight[0];
                            for (int r = r0; r < r1; ++r) {
                                float v = strata::quant::sk::dot_sk_q8_1_row(
                                    grp.w2_packed + static_cast<size_t>(r) * row_bytes,
                                    strata::quant::sk::SkCode::S3_K, qi_tmp.data(), static_cast<size_t>(I));
                                dst[r] += v * wt;
                            }
                        } else {
                            sk_tile_out.resize(static_cast<size_t>(cnt) * static_cast<size_t>(nrows));
                            strata::quant::sk::gemm_sk_q8_1(
                                grp.w2_packed + static_cast<size_t>(r0) * row_bytes,
                                strata::quant::sk::SkCode::S3_K, qi_tmp.data(), sk_tile_out.data(),
                                static_cast<size_t>(nrows), static_cast<size_t>(I), static_cast<size_t>(cnt));
                            for (int m = 0; m < cnt; ++m) {
                                float* dst = my_out + static_cast<size_t>(grp.token_idx[m]) * H + r0;
                                const float* src = sk_tile_out.data() + static_cast<size_t>(m) * nrows;
                                const float wt = grp.weight[m];
                                for (int j = 0; j < nrows; ++j) dst[j] += src[j] * wt;
                            }
                        }
                    } else {
                        const size_t row_bytes = static_cast<size_t>(I >> 8) * 70u;
                        if (cnt == 1) {
                            float* dst = my_out + static_cast<size_t>(grp.token_idx[0]) * H;
                            const float wt = grp.weight[0];
                            for (int r = r0; r < r1; ++r) {
                                float v = dot_s2_e8p_q8_1_row_cpu(
                                    use_avx2_,
                                    grp.w2_packed + static_cast<size_t>(r) * row_bytes,
                                    grp.e8p_table, qi_tmp.data(), static_cast<size_t>(I));
                                dst[r] += v * wt;
                            }
                        } else {
                            sk_tile_out.resize(static_cast<size_t>(cnt) * static_cast<size_t>(nrows));
                            gemm_s2_e8p_q8_1_cpu(
                                use_avx2_,
                                grp.w2_packed + static_cast<size_t>(r0) * row_bytes,
                                grp.e8p_table, qi_tmp.data(), sk_tile_out.data(),
                                static_cast<size_t>(nrows), static_cast<size_t>(I), static_cast<size_t>(cnt));
                            for (int m = 0; m < cnt; ++m) {
                                float* dst = my_out + static_cast<size_t>(grp.token_idx[m]) * H + r0;
                                const float* src = sk_tile_out.data() + static_cast<size_t>(m) * nrows;
                                const float wt = grp.weight[m];
                                for (int j = 0; j < nrows; ++j) dst[j] += src[j] * wt;
                            }
                        }
                    }
                }
            } else {
                auto code = fmt_to_sk(grp.fmt);
                const size_t row_bytes = static_cast<size_t>(I / strata::quant::sk::QK_S) * strata::quant::sk::superblock_bytes(code);
                if (cached_sk_grp != g_i) {
                    rot_tmp.resize(static_cast<size_t>(I));
                    qi_tmp.resize(static_cast<size_t>(cnt) * q8_per_I);
                    for (int m = 0; m < cnt; ++m) {
                        const float* xm = cur_inter_ + static_cast<size_t>(ioff + m) * I;
                        strata::quant::sk::fwht64_f32(xm, rot_tmp.data(), static_cast<size_t>(I));
                        strata::quant::sk::quantize_q8_1_g64(rot_tmp.data(), qi_tmp.data() + static_cast<size_t>(m) * q8_per_I, static_cast<size_t>(I));
                    }
                    cached_sk_grp = g_i;
                }
                const int nrows = r1 - r0;
                if (cnt == 1) {
                    float* dst = my_out + static_cast<size_t>(grp.token_idx[0]) * H;
                    const float wt = grp.weight[0];
                    for (int r = r0; r < r1; ++r) {
                        float v = strata::quant::sk::dot_sk_q8_1_row(
                            grp.w2_packed + static_cast<size_t>(r) * row_bytes, code, qi_tmp.data(), static_cast<size_t>(I));
                        dst[r] += v * wt;
                    }
                } else {
                    sk_tile_out.resize(static_cast<size_t>(cnt) * static_cast<size_t>(nrows));
                    strata::quant::sk::gemm_sk_q8_1(
                        grp.w2_packed + static_cast<size_t>(r0) * row_bytes,
                        code, qi_tmp.data(), sk_tile_out.data(),
                        static_cast<size_t>(nrows), static_cast<size_t>(I), static_cast<size_t>(cnt));
                    for (int m = 0; m < cnt; ++m) {
                        float* dst = my_out + static_cast<size_t>(grp.token_idx[m]) * H + r0;
                        const float* src = sk_tile_out.data() + static_cast<size_t>(m) * nrows;
                        const float wt = grp.weight[m];
                        for (int j = 0; j < nrows; ++j) dst[j] += src[j] * wt;
                    }
                }
            }
        }
    }
}

void CpuMxfp4Pool::run_groups(const CpuExpertGroup* groups, int n_groups,
                              const float* latent_in_all, float* out_accum, int n_tokens,
                              int latent_dim, int inter_dim, float clamp_scale) {
    if (n_groups <= 0) return;
    cur_groups_ = groups;
    cur_n_groups_ = n_groups;
    cur_latent_all_ = latent_in_all;
    cur_out_ = out_accum;
    cur_n_tokens_ = n_tokens;
    cur_latent_dim_ = latent_dim;
    cur_inter_dim_ = inter_dim;
    cur_clamp_ = clamp_scale;

    grp_inter_off_.resize(static_cast<size_t>(n_groups));
    int total_toks = 0;
    has_sk_groups_ = false;
    has_kq_groups_ = false;
    has_strata_groups_ = false;
    for (int g = 0; g < n_groups; ++g) {
        grp_inter_off_[static_cast<size_t>(g)] = total_toks;
        total_toks += groups[g].count;
        if (groups[g].fmt == ExpertFmt::KQUANT) has_kq_groups_ = true;
        else if (groups[g].fmt == ExpertFmt::STRATA_MIXED) has_strata_groups_ = true;
        else if (groups[g].fmt != ExpertFmt::MXFP4) has_sk_groups_ = true;
    }
    cur_total_group_toks_ = total_toks;

    // STRATA_NC_NUMA_ROWS: row job only for plain MXFP4 groups that fit the shared intermediate; otherwise part 0
    // computes the whole job and part 1 nothing (both pools see the same groups, so they decide the same way).
    cur_w1_lo_ = 0; cur_w1_hi_ = inter_dim; cur_w2_lo_ = 0; cur_w2_hi_ = latent_dim;
    bool rows = false;
    if (cur_rows_req_) {
        const bool ok = !has_sk_groups_ && !has_kq_groups_ && !has_strata_groups_ &&
                        (size_t)total_toks * (size_t)inter_dim <= rs_->inter.size() &&
                        (inter_dim % 8) == 0 && (latent_dim % 8) == 0;
        if (!ok) {
            if (rs_part_ == 1) return;
        } else {
            rows = true;
            ++rs_count_;
            const int ih = inter_dim / 2, lh = latent_dim / 2;
            cur_w1_lo_ = rs_part_ == 0 ? 0 : ih;  cur_w1_hi_ = rs_part_ == 0 ? ih : inter_dim;
            cur_w2_lo_ = rs_part_ == 0 ? lh : 0;  cur_w2_hi_ = rs_part_ == 0 ? latent_dim : lh;   // w2 halves crossed: see the engine's binding
        }
    }

    if (has_sk_groups_) {
        const size_t q8_per_H = static_cast<size_t>(latent_dim >> 6);
        sk_x_q8_.resize(static_cast<size_t>(n_tokens) * q8_per_H);
        std::vector<float> rot(static_cast<size_t>(latent_dim));
        for (int t = 0; t < n_tokens; ++t) {
            strata::quant::sk::fwht64_f32(latent_in_all + static_cast<size_t>(t) * latent_dim, rot.data(), static_cast<size_t>(latent_dim));
            strata::quant::sk::quantize_q8_1_g64(rot.data(), sk_x_q8_.data() + static_cast<size_t>(t) * q8_per_H, static_cast<size_t>(latent_dim));
        }
    }
    if (has_strata_groups_) {
        const size_t q8_per_H = static_cast<size_t>(latent_dim >> 6);
        strata_x_q8_.resize(static_cast<size_t>(n_tokens) * q8_per_H);
        std::vector<float> rot(static_cast<size_t>(latent_dim));
        for (int t = 0; t < n_tokens; ++t) {
            fwht128_f32_baseline(latent_in_all + static_cast<size_t>(t) * latent_dim, rot.data(), static_cast<size_t>(latent_dim));
            strata::quant::sk::quantize_q8_1_g64(rot.data(), strata_x_q8_.data() + static_cast<size_t>(t) * q8_per_H, static_cast<size_t>(latent_dim));
        }
    }
    if (has_kq_groups_) {
        const size_t kq_per_H = static_cast<size_t>(latent_dim >> 5);
        kq_x_q8_.resize(static_cast<size_t>(n_tokens) * kq_per_H);
        for (int t = 0; t < n_tokens; ++t) {
            nc_quant_f32_to_q8_1_cpu(latent_in_all + static_cast<size_t>(t) * latent_dim,
                                     kq_x_q8_.data() + static_cast<size_t>(t) * kq_per_H, latent_dim);
        }
        const size_t kq_per_I = static_cast<size_t>(inter_dim >> 5);
        const size_t need_ki = static_cast<size_t>(total_toks) * kq_per_I;
        if (kq_inter_q8_.size() < need_ki) kq_inter_q8_.resize(need_ki);
    }

    const size_t need_inter = static_cast<size_t>(total_toks) * static_cast<size_t>(inter_dim);
    if (inter_buf_.size() < need_inter) inter_buf_.resize(need_inter);
    cur_inter_ = rows ? rs_->inter.data() : inter_buf_.data();
    const size_t need_tls = static_cast<size_t>(num_threads_) * static_cast<size_t>(n_tokens) * static_cast<size_t>(latent_dim);
    if (tls_out_.size() < need_tls) tls_out_.resize(need_tls);

    auto run_phase = [&](int ph) {
        phase_.store(ph, std::memory_order_relaxed);
        next_work_.store(0, std::memory_order_relaxed);
        if (prof_thr_) phase_t0_ = std::chrono::steady_clock::now();
        done_count_.store(0, std::memory_order_release);
        if (num_threads_ > 1) {
            epoch_.fetch_add(1, std::memory_order_seq_cst);
            if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
                std::lock_guard<std::mutex> lk(worker_mu_);
                worker_cv_.notify_all();
            }
        }
        const auto ti0 = prof_thr_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        run_single_range(0);
        if (prof_thr_) {
            thr_in_us_[0] = std::chrono::duration<double, std::micro>(ti0 - phase_t0_).count();
            thr_out_us_[0] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - phase_t0_).count();
        }
        while (done_count_.load(std::memory_order_acquire) < num_threads_ - 1) {
            cpu_relax();
        }
        if (prof_thr_ && n_tokens == 1 && ph < 2) {
            double si = 0, mi = 0, so = 0, no = 1e30, mo = 0;
            for (int t = 0; t < num_threads_; ++t) {
                si += thr_in_us_[(size_t)t]; mi = std::max(mi, thr_in_us_[(size_t)t]);
                so += thr_out_us_[(size_t)t]; no = std::min(no, thr_out_us_[(size_t)t]); mo = std::max(mo, thr_out_us_[(size_t)t]);
            }
            double* a = thr_acc_[ph];
            a[0] += si / num_threads_; a[1] += mi; a[2] += so / num_threads_; a[3] += no; a[4] += mo;
            if (ph == 1 && ++thr_jobs_ % 7168 == 0) {
                for (int q = 0; q < 2; ++q) {
                    double* b = thr_acc_[q];
                    std::fprintf(stderr, "[nc] pool threads phase %d /job: start mean %.1f max %.1f | end mean %.1f min %.1f max %.1f us (%d threads)\n",
                                 q, b[0] / 7168, b[1] / 7168, b[2] / 7168, b[3] / 7168, b[4] / 7168, num_threads_);
                    for (int k = 0; k < 5; ++k) b[k] = 0;
                }
            }
        }
    };

    static const bool pprof = std::getenv("NC_PROF_HOST") != nullptr;
    static double ph_us[4] = {0, 0, 0, 0}; static long ph_n = 0;
    auto pnow = []() { return std::chrono::steady_clock::now(); };
    auto pdur = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<double, std::micro>(b - a).count(); };
    const auto pt0 = pnow();
    run_phase(0);
    const auto pt1 = pnow();
    // NC_PROF_WARM=1: every 64th decode job, phase 0 runs a second time straight away (weights now in cache):
    // cold vs warm separates the weight fetch from the compute and fork/join cost. Phase 0 assigns, so it is idempotent.
    static const bool pwarm = std::getenv("NC_PROF_WARM") != nullptr;
    static double warm_us = 0, cold_us = 0; static long warm_n = 0, warm_tick = 0;
    if (pwarm && n_tokens == 1 && (++warm_tick & 63) == 0) {
        const auto pw0 = pnow();
        run_phase(0);
        warm_us += pdur(pw0, pnow()); cold_us += pdur(pt0, pt1);
        if (++warm_n % 128 == 0) {
            std::fprintf(stderr, "[nc] cpu pool w1 cold %.1f us | warm %.1f us (n=%ld)\n", cold_us / 128, warm_us / 128, warm_n);
            warm_us = cold_us = 0;
        }
    }
    if (rows) {   // barrier with the other pool: the whole intermediate is needed by both w2 halves
        rs_->p0_done[rs_part_].v.store(rs_count_, std::memory_order_release);
        while (rs_->p0_done[1 - rs_part_].v.load(std::memory_order_acquire) < rs_count_) cpu_relax();
    }
    if (has_kq_groups_) {
        if (total_toks >= 4 && num_threads_ > 1) {
            run_phase(2);
        } else {
            const size_t kq_per_I = static_cast<size_t>(inter_dim >> 5);
            for (int i = 0; i < total_toks; ++i) {
                nc_quant_f32_to_q8_1_cpu(inter_buf_.data() + static_cast<size_t>(i) * inter_dim,
                                         kq_inter_q8_.data() + static_cast<size_t>(i) * kq_per_I, inter_dim);
            }
        }
    }
    const auto pt2 = pnow();
    run_phase(1);
    const auto pt3 = pnow();

    const size_t out_elems = static_cast<size_t>(n_tokens) * static_cast<size_t>(latent_dim);
    if (out_elems >= 4096 && num_threads_ > 1) {
        run_phase(3);
    } else {
        for (int t = 0; t < num_threads_; ++t) {
            const float* src = tls_out_.data() + static_cast<size_t>(t) * out_elems;
            if (!rows) {
                for (size_t i = 0; i < out_elems; ++i) out_accum[i] += src[i];
            } else {   // only this pool's rows: the other pool writes the rest concurrently
                for (int tk = 0; tk < n_tokens; ++tk)
                    for (int r = cur_w2_lo_; r < cur_w2_hi_; ++r) out_accum[(size_t)tk * latent_dim + r] += src[(size_t)tk * latent_dim + r];
            }
        }
    }
    if (pprof && n_tokens == 1) {
        const auto pt4 = pnow();
        ph_us[0] += pdur(pt0, pt1); ph_us[1] += pdur(pt1, pt2); ph_us[2] += pdur(pt2, pt3); ph_us[3] += pdur(pt3, pt4);
        if (++ph_n % 7168 == 0) {
            std::fprintf(stderr, "[nc] cpu pool phases /job: w1 %.1f | between %.1f | w2 %.1f | reduce %.1f us (%d threads)\n",
                         ph_us[0] / 7168, ph_us[1] / 7168, ph_us[2] / 7168, ph_us[3] / 7168, num_threads_);
            ph_us[0] = ph_us[1] = ph_us[2] = ph_us[3] = 0;
        }
    }
}

void CpuMxfp4Pool::run_tasks(const CpuExpertTask* tasks, int n_tasks,
                             float* out_accum, int n_tokens,
                             int latent_dim, int inter_dim, float clamp_scale) {
    if (n_tasks <= 0) return;
    std::vector<CpuExpertGroup> grps(static_cast<size_t>(n_tasks));
    std::vector<float> lat(static_cast<size_t>(n_tokens) * static_cast<size_t>(latent_dim), 0.0f);
    for (int i = 0; i < n_tasks; ++i) {
        std::memcpy(lat.data() + static_cast<size_t>(tasks[i].token_idx) * latent_dim, tasks[i].latent_in, static_cast<size_t>(latent_dim) * 4);
        grps[static_cast<size_t>(i)].fmt = ExpertFmt::MXFP4;
        grps[static_cast<size_t>(i)].w1_packed = tasks[i].w1_packed;
        grps[static_cast<size_t>(i)].w1_scale  = tasks[i].w1_scale;
        grps[static_cast<size_t>(i)].w2_packed = tasks[i].w2_packed;
        grps[static_cast<size_t>(i)].w2_scale  = tasks[i].w2_scale;
        grps[static_cast<size_t>(i)].count = 1;
        grps[static_cast<size_t>(i)].token_idx[0] = tasks[i].token_idx;
        grps[static_cast<size_t>(i)].weight[0] = tasks[i].weight;
    }
    run_groups(grps.data(), n_tasks, lat.data(), out_accum, n_tokens, latent_dim, inter_dim, clamp_scale);
}

}  // namespace strata::nemochonk
