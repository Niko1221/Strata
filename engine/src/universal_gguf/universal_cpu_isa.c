// engine/src/universal_gguf/universal_cpu_isa.c
// Pure C11 CPU ISA detection, runtime dispatch, NEON/scalar kernels, and neural-net primitives.
#include "universal_cpu_isa.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <cpuid.h>
#endif

#if defined(__ARM_NEON) || defined(_M_ARM64)
#include <arm_neon.h>
#define STRATA_HAVE_NEON_CC 1
#else
#define STRATA_HAVE_NEON_CC 0
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ---- Exact scalar IEEE-754 half & bfloat16 conversion (portable across all CPUs) ----

float strata_fp16_to_f32_c(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t frac = (uint32_t)(h & 0x03FFu);
    uint32_t bits;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((frac & 0x0400u) == 0u) {
                frac <<= 1;
                exp--;
            }
            frac &= 0x03FFu;
            bits = sign | ((exp + (127u - 15u)) << 23) | (frac << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (frac << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

float strata_bf16_to_f32_c(uint16_t b) {
    uint32_t bits = ((uint32_t)b) << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

// ---- Scalar fallback kernels (100% portable C11 for any CPU architecture) ----

static float dot_f32_scalar(const float* a, const float* b, int64_t n) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    int64_t i = 0;
    for (; i + 3 < n; i += 4) {
        s0 += (double)a[i + 0] * (double)b[i + 0];
        s1 += (double)a[i + 1] * (double)b[i + 1];
        s2 += (double)a[i + 2] * (double)b[i + 2];
        s3 += (double)a[i + 3] * (double)b[i + 3];
    }
    double sum = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) sum += (double)a[i] * (double)b[i];
    return (float)sum;
}

static void axpy_f32_scalar(float* y, const float* x, float alpha, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

static float vec_dot_f16_scalar(const void* w_row, const float* x, int64_t n) {
    const uint16_t* w = (const uint16_t*)w_row;
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        sum += (double)strata_fp16_to_f32_c(w[i]) * (double)x[i];
    }
    return (float)sum;
}

static float vec_dot_bf16_scalar(const void* w_row, const float* x, int64_t n) {
    const uint16_t* w = (const uint16_t*)w_row;
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        sum += (double)strata_bf16_to_f32_c(w[i]) * (double)x[i];
    }
    return (float)sum;
}

static float vec_dot_q8_0_scalar(const void* w_row, const float* x, int64_t n) {
    const uint8_t* p = (const uint8_t*)w_row;
    const int64_t nb = n / 32;
    double total = 0.0;
    for (int64_t b = 0; b < nb; ++b) {
        uint16_t dh;
        memcpy(&dh, p + b * 34, 2);
        const float d = strata_fp16_to_f32_c(dh);
        const int8_t* qs = (const int8_t*)(p + b * 34 + 2);
        const float* xb = x + b * 32;
        float acc = 0.0f;
        for (int j = 0; j < 32; ++j) acc += (float)qs[j] * xb[j];
        total += (double)d * (double)acc;
    }
    return (float)total;
}

static float vec_dot_q4_0_scalar(const void* w_row, const float* x, int64_t n) {
    const uint8_t* p = (const uint8_t*)w_row;
    const int64_t nb = n / 32;
    double total = 0.0;
    for (int64_t b = 0; b < nb; ++b) {
        uint16_t dh;
        memcpy(&dh, p + b * 18, 2);
        const float d = strata_fp16_to_f32_c(dh);
        const uint8_t* qs = p + b * 18 + 2;
        const float* xb = x + b * 32;
        float acc = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const int q0 = (int)(qs[j] & 0x0Fu) - 8;
            const int q1 = (int)(qs[j] >> 4) - 8;
            acc += (float)q0 * xb[j] + (float)q1 * xb[j + 16];
        }
        total += (double)d * (double)acc;
    }
    return (float)total;
}

#if STRATA_HAVE_NEON_CC
static float dot_f32_neon(const float* a, const float* b, int64_t n) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int64_t i = 0;
    for (; i + 7 < n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i),     vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float32x4_t acc = vaddq_f32(acc0, acc1);
    float sum = vaddvq_f32(acc);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

static void axpy_f32_neon(float* y, const float* x, float alpha, int64_t n) {
    float32x4_t va = vdupq_n_f32(alpha);
    int64_t i = 0;
    for (; i + 3 < n; i += 4) {
        float32x4_t vy = vld1q_f32(y + i);
        float32x4_t vx = vld1q_f32(x + i);
        vst1q_f32(y + i, vfmaq_f32(vy, vx, va));
    }
    for (; i < n; ++i) y[i] += alpha * x[i];
}
#endif

// ---- Runtime dispatch table ----

typedef float (*dot_f32_fn)(const float*, const float*, int64_t);
typedef void  (*axpy_f32_fn)(float*, const float*, float, int64_t);
typedef float (*vec_dot_raw_fn)(const void*, const float*, int64_t);

static volatile int g_isa_ready = 0;
static uint32_t g_isa_flags = STRATA_ISA_SCALAR;
static const char* g_isa_name = "generic-scalar";

static dot_f32_fn     g_dot_f32     = dot_f32_scalar;
static axpy_f32_fn    g_axpy_f32    = axpy_f32_scalar;
static vec_dot_raw_fn g_dot_f16     = vec_dot_f16_scalar;
static vec_dot_raw_fn g_dot_bf16    = vec_dot_bf16_scalar;
static vec_dot_raw_fn g_dot_q8_0    = vec_dot_q8_0_scalar;
static vec_dot_raw_fn g_dot_q4_0    = vec_dot_q4_0_scalar;

#if defined(__x86_64__) || defined(_M_X64)
static void cpuid_query(int leaf, int subleaf, uint32_t regs[4]) {
#if defined(_MSC_VER)
    int info[4];
    __cpuidex(info, leaf, subleaf);
    regs[0] = (uint32_t)info[0];
    regs[1] = (uint32_t)info[1];
    regs[2] = (uint32_t)info[2];
    regs[3] = (uint32_t)info[3];
#else
    __cpuid_count(leaf, subleaf, regs[0], regs[1], regs[2], regs[3]);
#endif
}

static uint64_t read_xcr0(void) {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
#endif
}
#endif

void strata_cpu_isa_init(void) {
    if (g_isa_ready) return;

    uint32_t flags = STRATA_ISA_SCALAR;
    const char* name = "generic-scalar";

    dot_f32_fn     fn_dot  = dot_f32_scalar;
    axpy_f32_fn    fn_axpy = axpy_f32_scalar;
    vec_dot_raw_fn fn_f16  = vec_dot_f16_scalar;
    vec_dot_raw_fn fn_bf16 = vec_dot_bf16_scalar;
    vec_dot_raw_fn fn_q8_0 = vec_dot_q8_0_scalar;
    vec_dot_raw_fn fn_q4_0 = vec_dot_q4_0_scalar;

    const char* force_isa = getenv("STRATA_CPU_ISA");
    int force_scalar = (force_isa && strcmp(force_isa, "scalar") == 0);
    int force_avx2   = (force_isa && strcmp(force_isa, "avx2") == 0);

#if defined(__x86_64__) || defined(_M_X64)
    uint32_t r0[4] = {0}, r1[4] = {0}, r7[4] = {0};
    cpuid_query(0, 0, r0);
    uint32_t max_leaf = r0[0];
    if (max_leaf >= 1u) {
        cpuid_query(1, 0, r1);
        if (r1[3] & (1u << 26)) flags |= STRATA_ISA_SSE2;
        if (r1[2] & (1u << 19)) flags |= STRATA_ISA_SSE41;
        if (r1[2] & (1u << 29)) flags |= STRATA_ISA_F16C;
        if (r1[2] & (1u << 12)) flags |= STRATA_ISA_FMA;
        int osxsave = (r1[2] & (1u << 27)) != 0u;
        int avx     = (r1[2] & (1u << 28)) != 0u;
        uint64_t xcr0 = osxsave ? read_xcr0() : 0ull;
        int ymm_os = (xcr0 & 0x6ull) == 0x6ull;
        int zmm_os = (xcr0 & 0xE6ull) == 0xE6ull;
        if (max_leaf >= 7u && avx && ymm_os) {
            cpuid_query(7, 0, r7);
            if (r7[1] & (1u << 5)) flags |= STRATA_ISA_AVX2;
            if (zmm_os) {
                if (r7[1] & (1u << 16)) flags |= STRATA_ISA_AVX512F;
                if (r7[1] & (1u << 30)) flags |= STRATA_ISA_AVX512BW;
                if (r7[1] & (1u << 31)) flags |= STRATA_ISA_AVX512VL;
            }
        }
    }
    if (!force_scalar) {
        if (!force_avx2 &&
            (flags & STRATA_ISA_AVX512F) &&
            (flags & STRATA_ISA_AVX512BW) &&
            (flags & STRATA_ISA_AVX512VL) &&
            (flags & STRATA_ISA_F16C)) {
            name    = "x86_64-avx512";
            fn_dot  = strata_dot_f32_avx512;
            fn_axpy = strata_axpy_f32_avx512;
            fn_f16  = strata_vec_dot_f16_avx512;
            fn_bf16 = strata_vec_dot_bf16_avx512;
            fn_q8_0 = strata_vec_dot_q8_0_avx512;
            fn_q4_0 = strata_vec_dot_q4_0_avx512;
        } else if ((flags & STRATA_ISA_AVX2) && (flags & STRATA_ISA_FMA) && (flags & STRATA_ISA_F16C)) {
            name    = "x86_64-avx2+fma+f16c";
            fn_dot  = strata_dot_f32_avx2;
            fn_axpy = strata_axpy_f32_avx2;
            fn_f16  = strata_vec_dot_f16_avx2;
            fn_bf16 = strata_vec_dot_bf16_avx2;
            fn_q8_0 = strata_vec_dot_q8_0_avx2;
            fn_q4_0 = strata_vec_dot_q4_0_avx2;
        } else if (flags & STRATA_ISA_SSE41) {
            name = "x86_64-sse4.1-scalar";
        } else {
            name = "x86_64-scalar";
        }
    } else {
        name = "x86_64-scalar(forced)";
    }
#elif STRATA_HAVE_NEON_CC
    flags |= STRATA_ISA_NEON;
#if defined(__ARM_FEATURE_DOTPROD)
    flags |= STRATA_ISA_NEON_DOT;
#endif
    if (!force_scalar) {
        name    = "arm64-neon";
        fn_dot  = dot_f32_neon;
        fn_axpy = axpy_f32_neon;
    } else {
        name = "arm64-scalar(forced)";
    }
#elif defined(__riscv)
#if defined(__riscv_vector)
    flags |= STRATA_ISA_RVV;
    name = "riscv64-rvv-portable";
#else
    name = "riscv64-scalar";
#endif
#else
    name = "generic-scalar";
#endif

    g_isa_flags = flags;
    g_isa_name  = name;
    g_dot_f32   = fn_dot;
    g_axpy_f32  = fn_axpy;
    g_dot_f16   = fn_f16;
    g_dot_bf16  = fn_bf16;
    g_dot_q8_0  = fn_q8_0;
    g_dot_q4_0  = fn_q4_0;
    g_isa_ready = 1;
}

uint32_t strata_cpu_isa_flags(void) {
    if (!g_isa_ready) strata_cpu_isa_init();
    return g_isa_flags;
}

const char* strata_cpu_isa_name(void) {
    if (!g_isa_ready) strata_cpu_isa_init();
    return g_isa_name;
}

float strata_cpu_dot_f32(const float* a, const float* b, int64_t n) {
    if (!g_isa_ready) strata_cpu_isa_init();
    return g_dot_f32(a, b, n);
}

void strata_cpu_axpy_f32(float* y, const float* x, float alpha, int64_t n) {
    if (!g_isa_ready) strata_cpu_isa_init();
    g_axpy_f32(y, x, alpha, n);
}

float strata_vec_dot_f16_dispatch(const void* w_row, const float* x, int64_t n) {
    if (!g_isa_ready) strata_cpu_isa_init();
    return g_dot_f16(w_row, x, n);
}

float strata_vec_dot_bf16_dispatch(const void* w_row, const float* x, int64_t n) {
    if (!g_isa_ready) strata_cpu_isa_init();
    return g_dot_bf16(w_row, x, n);
}

float strata_vec_dot_q8_0_dispatch(const void* w_row, const float* x, int64_t n) {
    if (!g_isa_ready) strata_cpu_isa_init();
    return g_dot_q8_0(w_row, x, n);
}

float strata_vec_dot_q4_0_dispatch(const void* w_row, const float* x, int64_t n) {
    if (!g_isa_ready) strata_cpu_isa_init();
    return g_dot_q4_0(w_row, x, n);
}

// ---- Neural network primitives ----

void strata_cpu_rmsnorm_f32(const float* x, const float* w, float* y, int64_t n, float eps, int add_one) {
    const float ss = strata_cpu_dot_f32(x, x, n);
    const float inv = 1.0f / sqrtf(ss / (float)n + eps);
    if (w) {
        if (add_one) {
            for (int64_t i = 0; i < n; ++i) y[i] = x[i] * inv * (1.0f + w[i]);
        } else {
            for (int64_t i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
        }
    } else {
        for (int64_t i = 0; i < n; ++i) y[i] = x[i] * inv;
    }
}

void strata_cpu_layernorm_f32(const float* x, const float* w, const float* b, float* y, int64_t n, float eps) {
    double mean = 0.0;
    for (int64_t i = 0; i < n; ++i) mean += (double)x[i];
    mean /= (double)n;
    double var = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        double d = (double)x[i] - mean;
        var += d * d;
    }
    const float inv = (float)(1.0 / sqrt(var / (double)n + (double)eps));
    const float mf = (float)mean;
    for (int64_t i = 0; i < n; ++i) {
        float v = (x[i] - mf) * inv;
        if (w) v *= w[i];
        if (b) v += b[i];
        y[i] = v;
    }
}

void strata_cpu_silu_mul_f32(const float* gate, const float* up, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        const float g = gate[i];
        const float s = g / (1.0f + expf(-g));
        out[i] = s * up[i];
    }
}

void strata_cpu_gelu_mul_f32(const float* gate, const float* up, float* out, int64_t n) {
    // Tanh approximation of GeLU (exact match to Gemma / Gemma2 / Gemma3 / PyTorch gelu(approximate='tanh')).
    const float kSqrt2OverPi = 0.7978845608028654f;
    const float kCoeff = 0.044715f;
    for (int64_t i = 0; i < n; ++i) {
        const float x = gate[i];
        const float g = 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * (x + kCoeff * x * x * x)));
        out[i] = g * up[i];
    }
}

void strata_cpu_softmax_f32(float* x, int64_t n) {
    if (n <= 0) return;
    float mx = x[0];
    for (int64_t i = 1; i < n; ++i) {
        if (x[i] > mx) mx = x[i];
    }
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        float e = expf(x[i] - mx);
        x[i] = e;
        sum += (double)e;
    }
    const float inv = (sum > 0.0) ? (float)(1.0 / sum) : 0.0f;
    for (int64_t i = 0; i < n; ++i) x[i] *= inv;
}

static float yarn_corr_dim(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return (float)n_dims * logf((float)n_ctx_orig / (n_rot * 2.0f * (float)M_PI)) / (2.0f * logf(base));
}

void strata_cpu_rope_f32(float* vec, int n_heads, int head_dim, int rope_dim,
                         int pos, float freq_base, float freq_scale, int neox,
                         const float* freq_factors,
                         float yarn_attn_factor, float yarn_beta_fast,
                         float yarn_beta_slow, int yarn_orig_ctx) {
    const int half = rope_dim / 2;
    const int use_yarn = (yarn_orig_ctx > 0 && freq_scale > 0.0f && freq_scale < 1.0f);
    float corr_low = 0.0f, corr_high = 0.0f;
    if (use_yarn) {
        corr_low  = fmaxf(floorf(yarn_corr_dim(rope_dim, yarn_orig_ctx, yarn_beta_fast, freq_base)), 0.0f);
        corr_high = fminf(ceilf (yarn_corr_dim(rope_dim, yarn_orig_ctx, yarn_beta_slow, freq_base)), (float)(rope_dim - 1));
    }
    const float mscale = (yarn_attn_factor > 0.0f) ? yarn_attn_factor : 1.0f;

    for (int h = 0; h < n_heads; ++h) {
        float* v = vec + (size_t)h * (size_t)head_dim;
        for (int i = 0; i < half; ++i) {
            const float exp_val = -2.0f * (float)i / (float)rope_dim;
            float inv_freq = powf(freq_base, exp_val);
            if (freq_factors) inv_freq /= freq_factors[i];
            if (use_yarn) {
                float ramp = 0.0f;
                if (corr_high > corr_low) {
                    ramp = ((float)i - corr_low) / (corr_high - corr_low);
                    if (ramp < 0.0f) ramp = 0.0f;
                    if (ramp > 1.0f) ramp = 1.0f;
                }
                inv_freq = inv_freq * (1.0f - ramp) + (inv_freq * freq_scale) * ramp;
            } else {
                inv_freq *= freq_scale;
            }
            const float angle = (float)pos * inv_freq;
            const float c = cosf(angle) * mscale;
            const float s = sinf(angle) * mscale;
            if (neox) {
                const float x0 = v[i];
                const float x1 = v[i + half];
                v[i]        = x0 * c - x1 * s;
                v[i + half] = x0 * s + x1 * c;
            } else {
                const float x0 = v[2 * i];
                const float x1 = v[2 * i + 1];
                v[2 * i]     = x0 * c - x1 * s;
                v[2 * i + 1] = x0 * s + x1 * c;
            }
        }
    }
}
