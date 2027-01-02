// hy4_cpu_gguf.h - Cleanroom CPU GGUF expert quantization codecs (AVX2 / AVX-VNNI / scalar) for Hy4.1-Flash.
// Supports Q1_0(41), Q2_K(10), Q3_K(11), Q4_K(12), Q5_K(13), Q6_K(14), IQ2_XXS(16), IQ2_XS(17), IQ3_XXS(18),
// IQ4_NL(20), IQ3_S(21), IQ2_S(22), IQ4_XS(23), Q8_0(28), BF16(30), F16(31) at K=1536.
// AVX-512 VNNI kernels live in hy4_cpu_k512.cpp so MSVC builds only that TU with /arch:AVX512.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#if defined(HY4_GCPU_VNNI_PASS) || !defined(STRATA_HY4_CPU_GGUF_H)
#ifndef HY4_GCPU_VNNI_PASS
#define STRATA_HY4_CPU_GGUF_H
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace hy4 {

// Shared GGUF format constants (identical to hy4_gguf_quant.hip.h, plain C++ header with no HIP/CUDA dependency).
enum GgufCpuFmt : int {
    GCPU_Q2_K    = 10,
    GCPU_Q3_K    = 11,
    GCPU_Q4_K    = 12,
    GCPU_Q5_K    = 13,
    GCPU_Q6_K    = 14,
    GCPU_IQ2_XXS = 16,
    GCPU_IQ2_XS  = 17,
    GCPU_IQ3_XXS = 18,
    GCPU_IQ4_NL  = 20,
    GCPU_IQ3_S   = 21,
    GCPU_IQ2_S   = 22,
    GCPU_IQ4_XS  = 23,
    GCPU_Q8_0    = 28,
    GCPU_BF16    = 30,
    GCPU_F16     = 31,
    GCPU_Q1_0    = 41,
};

inline bool is_gguf_cpu_code(int code) {
    return code == GCPU_Q2_K || code == GCPU_Q3_K || code == GCPU_Q4_K || code == GCPU_Q5_K || code == GCPU_Q6_K ||
           code == GCPU_IQ2_XXS || code == GCPU_IQ2_XS || code == GCPU_IQ3_XXS ||
           code == GCPU_IQ4_NL || code == GCPU_IQ3_S || code == GCPU_IQ2_S || code == GCPU_IQ4_XS ||
           code == GCPU_Q8_0 || code == GCPU_BF16 || code == GCPU_F16 || code == GCPU_Q1_0;
}

inline size_t gguf_cpu_row_bytes(int code, int K = 1536) {
    switch (code) {
        case GCPU_Q2_K:    return (size_t)(K / 256) * 84u;
        case GCPU_Q3_K:    return (size_t)(K / 256) * 110u;
        case GCPU_Q4_K:    return (size_t)(K / 256) * 144u;
        case GCPU_Q5_K:    return (size_t)(K / 256) * 176u;
        case GCPU_Q6_K:    return (size_t)(K / 256) * 210u;
        case GCPU_IQ2_XXS: return (size_t)(K / 256) * 66u;
        case GCPU_IQ2_XS:  return (size_t)(K / 256) * 74u;
        case GCPU_IQ3_XXS: return (size_t)(K / 256) * 98u;
        case GCPU_IQ4_NL:  return (size_t)(K / 32)  * 18u;
        case GCPU_IQ3_S:   return (size_t)(K / 256) * 110u;
        case GCPU_IQ2_S:   return (size_t)(K / 256) * 82u;
        case GCPU_IQ4_XS:  return (size_t)(K / 256) * 136u;
        case GCPU_Q8_0:    return (size_t)(K / 32)  * 34u;
        case GCPU_BF16:    return (size_t)K * 2u;
        case GCPU_F16:     return (size_t)K * 2u;
        case GCPU_Q1_0:    return (size_t)(K / 128) * 18u;
        default:           return 0u;
    }
}

// 256-element symmetric Q8_K activation block (values clamped to [-127, 127] so signed negation never overflows).
struct alignas(32) Q8KBlk {
    float d;
    int8_t qs[256];
    int16_t bsums[16];  // sum of each 16-element sub-group
};

// Full K=1536 activation row for GGUF CPU experts (6 Q8_K blocks + raw FP32 for BF16/F16 experts).
struct alignas(64) GgufActRow {
    Q8KBlk blk[6];
    float f32[1536];
};

// File location of one GGUF expert across the 3 stacked 3D tensors in Shard 1:
//   blk.{L}.ffn_gate_exps.weight, blk.{L}.ffn_up_exps.weight, blk.{L}.ffn_down_exps.weight.
struct GgufExpertLoc {
    uint64_t gate_off = 0;  // absolute file offset of [1536, 1536] gate matrix
    uint64_t up_off   = 0;  // absolute file offset of [1536, 1536] up matrix
    uint64_t down_off = 0;  // absolute file offset of [1536, 1536] down matrix
    uint32_t gate_bytes = 0;
    uint32_t up_bytes   = 0;
    uint32_t down_bytes = 0;
    uint8_t gu_code = 0;  // gate quant code (also up code when up_code == 0)
    uint8_t dn_code = 0;
    uint8_t up_code = 0;  // 0 = same as gu_code; else independent up quant code
};

namespace gcpu_tab {
#ifndef GGML_COMMON_DECL_CPP
#define GGML_COMMON_DECL_CPP
#endif
#ifndef GGML_COMMON_IMPL_CPP
#define GGML_COMMON_IMPL_CPP
#endif
#include "strata/quant/strata-quant-common.h"
}  // namespace gcpu_tab

namespace gcpu {

inline uint16_t ld16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline uint32_t ld32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16, ex = (h >> 10) & 0x1Fu, mn = h & 0x03FFu;
    uint32_t f;
    if (ex == 0) {
        if (mn == 0) f = sign;
        else {
            uint32_t e2 = 127 - 14, m2 = mn;
            while ((m2 & 0x0400u) == 0) { m2 <<= 1; --e2; }
            m2 &= 0x03FFu;
            f = sign | (e2 << 23) | (m2 << 13);
        }
    } else if (ex == 31) f = sign | 0x7F800000u | (mn << 13);
    else f = sign | ((ex + 112) << 23) | (mn << 13);
    float o;
    std::memcpy(&o, &f, 4);
    return o;
}

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float o;
    std::memcpy(&o, &u, 4);
    return o;
}

inline uint16_t f32_to_fp16(float v) {
    uint32_t x;
    std::memcpy(&x, &v, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        const uint32_t shift = (uint32_t)(14 - exp);
        return (uint16_t)(sign | ((mant + (1u << (shift - 1))) >> shift));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

// Cleanroom host BF16 -> Q8_0 (32 weights -> 2B fp16 scale + 32B int8 = 34 B) quantizer.
inline void quantize_bf16_to_q8_0(const uint16_t* src, size_t n_elems, uint8_t* dst) {
    const size_t nblk = n_elems / 32u;
    for (size_t b = 0; b < nblk; ++b) {
        const uint16_t* s = src + b * 32u;
        float vals[32];
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            vals[i] = bf16_to_f32(s[i]);
            const float a = std::fabs(vals[i]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        uint8_t* out = dst + b * 34u;
        const uint16_t d16 = f32_to_fp16(d);
        std::memcpy(out, &d16, 2);
        int8_t* q = reinterpret_cast<int8_t*>(out + 2);
        for (int i = 0; i < 32; ++i) {
            int qi = (int)std::lrintf(vals[i] * inv);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            q[i] = (int8_t)qi;
        }
    }
}

inline uint32_t ksigns_even8(uint32_t v7) {
    v7 &= 127u;
    uint32_t p = v7;
    p ^= p >> 4;
    p ^= p >> 2;
    p ^= p >> 1;
    return v7 | ((p & 1u) << 7);
}

inline void q4k_sc_min(int ib, const uint8_t* sc12, uint8_t& sc, uint8_t& mn) {
    if (ib < 4) {
        sc = (uint8_t)(sc12[ib] & 63u);
        mn = (uint8_t)(sc12[ib + 4] & 63u);
    } else {
        sc = (uint8_t)((sc12[ib + 4] & 0x0Fu) | ((sc12[ib - 4] >> 6) << 4));
        mn = (uint8_t)((sc12[ib + 4] >> 4) | ((sc12[ib] >> 6) << 4));
    }
}

inline int q3k_scale_at(const uint8_t* sc12, int is) {
    const int lo = is < 8 ? (sc12[is] & 15) : (sc12[is - 8] >> 4);
    const int hi = (sc12[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}

// Quantize one 256-element slice x[0..255] into Q8KBlk (symmetric [-127, 127]).
inline void quantize_q8k_block(const float* x, Q8KBlk* dst) {
    float amax = 0.0f;
    for (int i = 0; i < 256; ++i) {
        const float a = std::fabs(x[i]);
        if (a > amax) amax = a;
    }
    if (amax == 0.0f) {
        dst->d = 0.0f;
        std::memset(dst->qs, 0, 256);
        std::memset(dst->bsums, 0, sizeof(dst->bsums));
        return;
    }
    const float iscale = 127.0f / amax;
    dst->d = amax / 127.0f;
    for (int g = 0; g < 16; ++g) {
        int sum = 0;
        for (int i = 0; i < 16; ++i) {
            const int v = std::max(-127, std::min(127, (int)std::lrintf(x[g * 16 + i] * iscale)));
            dst->qs[g * 16 + i] = (int8_t)v;
            sum += v;
        }
        dst->bsums[g] = (int16_t)sum;
    }
}

inline void quantize_gguf_row_slice(const float* x, GgufActRow* dst, int blk_idx) {
    std::memcpy(dst->f32 + blk_idx * 256, x, 256 * sizeof(float));
    quantize_q8k_block(x, &dst->blk[blk_idx]);
}

inline void quantize_gguf_row_64(const float* h64, GgufActRow* dst, int unit_b) {
    // unit_b in 0..23 (each unit is 64 elements; every 4th unit finishes a 256-element block).
    std::memcpy(dst->f32 + unit_b * 64, h64, 64 * sizeof(float));
}

inline void finalize_gguf_row_q8k(GgufActRow* dst) {
    for (int s = 0; s < 6; ++s) quantize_q8k_block(dst->f32 + s * 256, &dst->blk[s]);
}

// ==================================================================================================== Scalar Reference Kernels
inline float dot_q4k_scalar(const uint8_t* row, const GgufActRow* x) {
    float acc = 0.0f;
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 144;
        const Q8KBlk& xb = x->blk[s];
        const float d = fp16_to_f32(ld16(b)) * xb.d;
        const float dm = fp16_to_f32(ld16(b + 2)) * xb.d;
        const uint8_t* sc12 = b + 4;
        const uint8_t* qs = b + 16;
        int32_t sum_pos = 0, sum_min = 0;
        for (int ib = 0; ib < 8; ++ib) {
            uint8_t sc, mn;
            q4k_sc_min(ib, sc12, sc, mn);
            const uint8_t* qp = qs + (ib >> 1) * 32;
            const int8_t* xp = xb.qs + ib * 32;
            int32_t dot = 0;
            if (ib & 1) {
                for (int l = 0; l < 32; ++l) dot += (int)(qp[l] >> 4) * (int)xp[l];
            } else {
                for (int l = 0; l < 32; ++l) dot += (int)(qp[l] & 0xFu) * (int)xp[l];
            }
            sum_pos += (int32_t)sc * dot;
            sum_min += (int32_t)mn * ((int32_t)xb.bsums[2 * ib] + (int32_t)xb.bsums[2 * ib + 1]);
        }
        acc += d * (float)sum_pos - dm * (float)sum_min;
    }
    return acc;
}

inline float dot_q6k_scalar(const uint8_t* row, const GgufActRow* x) {
    float acc = 0.0f;
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 210;
        const Q8KBlk& xb = x->blk[s];
        const float d = fp16_to_f32(ld16(b + 208)) * xb.d;
        int32_t isum = 0;
        for (int h128 = 0; h128 < 2; ++h128) {
            const uint8_t* ql = b + h128 * 64;
            const uint8_t* qh = b + 128 + h128 * 32;
            const int8_t* sc = (const int8_t*)(b + 192 + h128 * 8);
            const int8_t* xp = xb.qs + h128 * 128;
            for (int qgrp = 0; qgrp < 4; ++qgrp) {
                const uint8_t* qlp = (qgrp & 1) ? (ql + 32) : ql;
                const int sh = 2 * qgrp;
                const bool hi4 = qgrp >= 2;
                int32_t d0 = 0, d1 = 0;
                for (int l = 0; l < 16; ++l) {
                    const int q = ((hi4 ? (qlp[l] >> 4) : (qlp[l] & 0xF)) | (((qh[l] >> sh) & 3) << 4)) - 32;
                    d0 += q * (int)xp[qgrp * 32 + l];
                }
                for (int l = 16; l < 32; ++l) {
                    const int q = ((hi4 ? (qlp[l] >> 4) : (qlp[l] & 0xF)) | (((qh[l] >> sh) & 3) << 4)) - 32;
                    d1 += q * (int)xp[qgrp * 32 + l];
                }
                isum += (int)sc[2 * qgrp] * d0 + (int)sc[2 * qgrp + 1] * d1;
            }
        }
        acc += d * (float)isum;
    }
    return acc;
}

inline float dot_q3k_scalar(const uint8_t* row, const GgufActRow* x) {
    float acc = 0.0f;
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 110;
        const Q8KBlk& xb = x->blk[s];
        const float d = fp16_to_f32(ld16(b + 108)) * xb.d;
        const uint8_t* hm = b;
        const uint8_t* qs = b + 32;
        const uint8_t* sc12 = b + 96;
        int32_t isum = 0;
        for (int n128 = 0; n128 < 2; ++n128) {
            for (int j32 = 0; j32 < 4; ++j32) {
                const int qsh = 2 * j32, hsh = 4 * n128 + j32;
                const int8_t* xp = xb.qs + n128 * 128 + j32 * 32;
                int32_t d0 = 0, d1 = 0;
                for (int l = 0; l < 16; ++l) {
                    const int q = ((qs[n128 * 32 + l] >> qsh) & 3) - (((hm[l] >> hsh) & 1) ? 0 : 4);
                    d0 += q * (int)xp[l];
                }
                for (int l = 16; l < 32; ++l) {
                    const int q = ((qs[n128 * 32 + l] >> qsh) & 3) - (((hm[l] >> hsh) & 1) ? 0 : 4);
                    d1 += q * (int)xp[l];
                }
                const int is0 = n128 * 8 + j32 * 2;
                isum += q3k_scale_at(sc12, is0) * d0 + q3k_scale_at(sc12, is0 + 1) * d1;
            }
        }
        acc += d * (float)isum;
    }
    return acc;
}

inline float dot_iq2xxs_scalar(const uint8_t* row, const GgufActRow* x) {
    float acc = 0.0f;
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 66;
        const Q8KBlk& xb = x->blk[s];
        const float d = fp16_to_f32(ld16(b)) * xb.d * 0.25f;
        float sb_sum = 0.0f;
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t* gidx = b + 2 + ib * 8;
            const uint32_t aux = ld32(gidx + 4);
            const float sc = 0.5f + (float)(aux >> 28);
            int32_t dot = 0;
            for (int l = 0; l < 4; ++l) {
                const uint64_t gval = gcpu_tab::iq2xxs_grid[gidx[l]];
                const uint32_t sgn = ksigns_even8(aux >> (7 * l));
                const int8_t* xp = xb.qs + ib * 32 + l * 8;
                for (int j = 0; j < 8; ++j) {
                    const int mag = (int)((gval >> (8 * j)) & 0xFFu);
                    dot += ((sgn >> j) & 1u) ? -mag * (int)xp[j] : mag * (int)xp[j];
                }
            }
            sb_sum += sc * (float)dot;
        }
        acc += d * sb_sum;
    }
    return acc;
}

inline float dot_iq3xxs_scalar(const uint8_t* row, const GgufActRow* x) {
    float acc = 0.0f;
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 98;
        const Q8KBlk& xb = x->blk[s];
        const float d = fp16_to_f32(ld16(b)) * xb.d * 0.5f;
        float sb_sum = 0.0f;
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t aux = ld32(b + 66 + ib * 4);
            const float sc = 0.5f + (float)(aux >> 28);
            int32_t dot = 0;
            for (int l = 0; l < 4; ++l) {
                const uint32_t sgn = ksigns_even8(aux >> (7 * l));
                const uint32_t g0 = gcpu_tab::iq3xxs_grid[b[2 + ib * 8 + l * 2 + 0]];
                const uint32_t g1 = gcpu_tab::iq3xxs_grid[b[2 + ib * 8 + l * 2 + 1]];
                const int8_t* xp = xb.qs + ib * 32 + l * 8;
                for (int j = 0; j < 4; ++j) {
                    const int m0 = (int)((g0 >> (8 * j)) & 0xFFu);
                    const int m1 = (int)((g1 >> (8 * j)) & 0xFFu);
                    dot += ((sgn >> j) & 1u)       ? -m0 * (int)xp[j]     : m0 * (int)xp[j];
                    dot += ((sgn >> (j + 4)) & 1u) ? -m1 * (int)xp[j + 4] : m1 * (int)xp[j + 4];
                }
            }
            sb_sum += sc * (float)dot;
        }
        acc += d * sb_sum;
    }
    return acc;
}

inline float dot_q80_scalar(const uint8_t* row, const GgufActRow* x) {
    float acc = 0.0f;
    for (int s = 0; s < 6; ++s) {
        const Q8KBlk& xb = x->blk[s];
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t* blk = row + (size_t)(s * 8 + ib) * 34;
            const float d = fp16_to_f32(ld16(blk)) * xb.d;
            const int8_t* qp = (const int8_t*)(blk + 2);
            const int8_t* xp = xb.qs + ib * 32;
            int32_t dot = 0;
            for (int j = 0; j < 32; ++j) dot += (int)qp[j] * (int)xp[j];
            acc += d * (float)dot;
        }
    }
    return acc;
}

inline float dot_bf16_scalar(const uint8_t* row, const GgufActRow* x) {
    float acc = 0.0f;
    for (int k = 0; k < 1536; ++k) acc += bf16_to_f32(ld16(row + (size_t)k * 2)) * x->f32[k];
    return acc;
}

inline float dot_f16_scalar(const uint8_t* row, const GgufActRow* x) {
    float acc = 0.0f;
    for (int k = 0; k < 1536; ++k) acc += fp16_to_f32(ld16(row + (size_t)k * 2)) * x->f32[k];
    return acc;
}

inline float dot_q10_scalar(const uint8_t* row, const GgufActRow* x) {
    float acc = 0.0f;
    for (int s = 0; s < 6; ++s) {
        const Q8KBlk& xb = x->blk[s];
        for (int h = 0; h < 2; ++h) {
            const uint8_t* blk = row + (size_t)(s * 2 + h) * 18;
            const float d = fp16_to_f32(ld16(blk)) * xb.d;
            const int8_t* xp = xb.qs + h * 128;
            int32_t dot = 0;
            for (int by = 0; by < 16; ++by) {
                const uint8_t bits = blk[2 + by];
                for (int bi = 0; bi < 8; ++bi) {
                    const int xv = (int)xp[by * 8 + bi];
                    dot += ((bits >> bi) & 1u) ? xv : -xv;
                }
            }
            acc += d * (float)dot;
        }
    }
    return acc;
}

inline float dot_q2k_scalar(const uint8_t* row, const GgufActRow* x) {
    float acc = 0.0f;
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 84;
        const Q8KBlk& xb = x->blk[s];
        const float d = fp16_to_f32(ld16(b + 80)) * xb.d;
        const float dm = fp16_to_f32(ld16(b + 82)) * xb.d;
        int32_t sum_pos = 0, sum_min = 0;
        for (int n = 0; n < 2; ++n) {
            const uint8_t* qp = b + 16 + n * 32;
            for (int j = 0; j < 4; ++j) {
                const int sh = 2 * j;
                const int is0 = 8 * n + 2 * j;
                const int8_t* xp = xb.qs + n * 128 + j * 32;
                int32_t d0 = 0, d1 = 0;
                for (int l = 0; l < 16; ++l) d0 += (int)((qp[l] >> sh) & 3u) * (int)xp[l];
                for (int l = 0; l < 16; ++l) d1 += (int)((qp[l + 16] >> sh) & 3u) * (int)xp[l + 16];
                sum_pos += (int)(b[is0] & 0xFu) * d0 + (int)(b[is0 + 1] & 0xFu) * d1;
                sum_min += (int)(b[is0] >> 4) * (int)xb.bsums[is0] + (int)(b[is0 + 1] >> 4) * (int)xb.bsums[is0 + 1];
            }
        }
        acc += d * (float)sum_pos - dm * (float)sum_min;
    }
    return acc;
}

inline float dot_q5k_scalar(const uint8_t* row, const GgufActRow* x) {
    float acc = 0.0f;
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 176;
        const Q8KBlk& xb = x->blk[s];
        const float d = fp16_to_f32(ld16(b)) * xb.d;
        const float dm = fp16_to_f32(ld16(b + 2)) * xb.d;
        const uint8_t* sc12 = b + 4;
        const uint8_t* qh = b + 16;
        const uint8_t* qs = b + 48;
        int32_t sum_pos = 0, sum_min = 0;
        for (int ib = 0; ib < 8; ++ib) {
            uint8_t sc, mn;
            q4k_sc_min(ib, sc12, sc, mn);
            const uint8_t* qp = qs + (ib >> 1) * 32;
            const int8_t* xp = xb.qs + ib * 32;
            const int sh = (ib & 1) ? 4 : 0;
            int32_t dot = 0;
            for (int l = 0; l < 32; ++l) {
                const int q = (int)((qp[l] >> sh) & 0xFu) | (int)(((qh[l] >> ib) & 1u) << 4);
                dot += q * (int)xp[l];
            }
            sum_pos += (int32_t)sc * dot;
            sum_min += (int32_t)mn * ((int32_t)xb.bsums[2 * ib] + (int32_t)xb.bsums[2 * ib + 1]);
        }
        acc += d * (float)sum_pos - dm * (float)sum_min;
    }
    return acc;
}

inline float dot_iq2xs_scalar(const uint8_t* row, const GgufActRow* x) {
    float acc = 0.0f;
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 74;
        const Q8KBlk& xb = x->blk[s];
        const float d = fp16_to_f32(ld16(b)) * xb.d * 0.25f;
        float sb_sum = 0.0f;
        for (int ib = 0; ib < 8; ++ib) {
            const float sc0 = 0.5f + (float)(b[66 + ib] & 0xFu);
            const float sc1 = 0.5f + (float)(b[66 + ib] >> 4);
            int32_t d0 = 0, d1 = 0;
            for (int l = 0; l < 4; ++l) {
                const uint16_t v = ld16(b + 2 + (ib * 4 + l) * 2);
                const uint64_t gval = gcpu_tab::iq2xs_grid[v & 511u];
                const uint32_t sgn = ksigns_even8(v >> 9);
                const int8_t* xp = xb.qs + ib * 32 + l * 8;
                int32_t dl = 0;
                for (int j = 0; j < 8; ++j) {
                    const int mag = (int)((gval >> (8 * j)) & 0xFFu);
                    dl += ((sgn >> j) & 1u) ? -mag * (int)xp[j] : mag * (int)xp[j];
                }
                if (l < 2) d0 += dl;
                else d1 += dl;
            }
            sb_sum += sc0 * (float)d0 + sc1 * (float)d1;
        }
        acc += d * sb_sum;
    }
    return acc;
}

inline float dot_iq2s_scalar(const uint8_t* row, const GgufActRow* x) {
    float acc = 0.0f;
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 82;
        const Q8KBlk& xb = x->blk[s];
        const float d = fp16_to_f32(ld16(b)) * xb.d * 0.25f;
        float sb_sum = 0.0f;
        for (int ib = 0; ib < 8; ++ib) {
            const float sc0 = 0.5f + (float)(b[74 + ib] & 0xFu);
            const float sc1 = 0.5f + (float)(b[74 + ib] >> 4);
            const uint32_t qh = (uint32_t)b[66 + ib];
            int32_t d0 = 0, d1 = 0;
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = (uint32_t)b[2 + ib * 4 + l] | ((qh << (8 - 2 * l)) & 0x300u);
                const uint64_t gval = gcpu_tab::iq2s_grid[idx];
                const uint32_t sgn = (uint32_t)b[34 + ib * 4 + l];
                const int8_t* xp = xb.qs + ib * 32 + l * 8;
                int32_t dl = 0;
                for (int j = 0; j < 8; ++j) {
                    const int mag = (int)((gval >> (8 * j)) & 0xFFu);
                    dl += ((sgn >> j) & 1u) ? -mag * (int)xp[j] : mag * (int)xp[j];
                }
                if (l < 2) d0 += dl;
                else d1 += dl;
            }
            sb_sum += sc0 * (float)d0 + sc1 * (float)d1;
        }
        acc += d * sb_sum;
    }
    return acc;
}

inline float dot_iq3s_scalar(const uint8_t* row, const GgufActRow* x) {
    float acc = 0.0f;
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 110;
        const Q8KBlk& xb = x->blk[s];
        const float d = fp16_to_f32(ld16(b)) * xb.d;
        int32_t isum = 0;
        for (int ib = 0; ib < 8; ++ib) {
            const int sc = 1 + 2 * (int)((b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0xFu);
            const uint32_t qh = (uint32_t)b[66 + ib];
            int32_t dot = 0;
            for (int l = 0; l < 4; ++l) {
                const uint32_t i1 = (uint32_t)b[2 + ib * 8 + l * 2 + 0] | ((qh << (8 - 2 * l)) & 256u);
                const uint32_t i2 = (uint32_t)b[2 + ib * 8 + l * 2 + 1] | ((qh << (7 - 2 * l)) & 256u);
                const uint32_t g0 = gcpu_tab::iq3s_grid[i1];
                const uint32_t g1 = gcpu_tab::iq3s_grid[i2];
                const uint32_t sgn = (uint32_t)b[74 + ib * 4 + l];
                const int8_t* xp = xb.qs + ib * 32 + l * 8;
                for (int j = 0; j < 4; ++j) {
                    const int m0 = (int)((g0 >> (8 * j)) & 0xFFu);
                    const int m1 = (int)((g1 >> (8 * j)) & 0xFFu);
                    dot += ((sgn >> j) & 1u)       ? -m0 * (int)xp[j]     : m0 * (int)xp[j];
                    dot += ((sgn >> (j + 4)) & 1u) ? -m1 * (int)xp[j + 4] : m1 * (int)xp[j + 4];
                }
            }
            isum += sc * dot;
        }
        acc += d * (float)isum;
    }
    return acc;
}

inline float dot_iq4xs_scalar(const uint8_t* row, const GgufActRow* x) {
    float acc = 0.0f;
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 136;
        const Q8KBlk& xb = x->blk[s];
        const float d = fp16_to_f32(ld16(b)) * xb.d;
        const uint16_t sh = ld16(b + 2);
        int32_t isum = 0;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = (int)((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xFu) | (int)(((sh >> (2 * ib)) & 3u) << 4);
            const uint8_t* qp = b + 8 + ib * 16;
            const int8_t* xp = xb.qs + ib * 32;
            int32_t dot = 0;
            for (int j = 0; j < 16; ++j) {
                dot += (int)gcpu_tab::kvalues_iq4nl[qp[j] & 0xFu] * (int)xp[j]
                     + (int)gcpu_tab::kvalues_iq4nl[qp[j] >> 4] * (int)xp[j + 16];
            }
            isum += (ls - 32) * dot;
        }
        acc += d * (float)isum;
    }
    return acc;
}

inline float dot_iq4nl_scalar(const uint8_t* row, const GgufActRow* x) {
    float acc = 0.0f;
    for (int s = 0; s < 6; ++s) {
        const Q8KBlk& xb = x->blk[s];
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t* blk = row + (size_t)(s * 8 + ib) * 18;
            const float d = fp16_to_f32(ld16(blk)) * xb.d;
            const uint8_t* qp = blk + 2;
            const int8_t* xp = xb.qs + ib * 32;
            int32_t dot = 0;
            for (int j = 0; j < 16; ++j) {
                dot += (int)gcpu_tab::kvalues_iq4nl[qp[j] & 0xFu] * (int)xp[j]
                     + (int)gcpu_tab::kvalues_iq4nl[qp[j] >> 4] * (int)xp[j + 16];
            }
            acc += d * (float)dot;
        }
    }
    return acc;
}

inline void rows_gemm_scalar(int code, const uint8_t* W, int nrows, const GgufActRow* const* X, int m, float* out) {
    const size_t rb = gguf_cpu_row_bytes(code, 1536);
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* rp = W + (size_t)r * rb;
        for (int i = 0; i < m; ++i) {
            float v = 0.0f;
            switch (code) {
                case GCPU_Q1_0:    v = dot_q10_scalar(rp, X[i]); break;
                case GCPU_Q2_K:    v = dot_q2k_scalar(rp, X[i]); break;
                case GCPU_Q3_K:    v = dot_q3k_scalar(rp, X[i]); break;
                case GCPU_Q4_K:    v = dot_q4k_scalar(rp, X[i]); break;
                case GCPU_Q5_K:    v = dot_q5k_scalar(rp, X[i]); break;
                case GCPU_Q6_K:    v = dot_q6k_scalar(rp, X[i]); break;
                case GCPU_IQ2_XXS: v = dot_iq2xxs_scalar(rp, X[i]); break;
                case GCPU_IQ2_XS:  v = dot_iq2xs_scalar(rp, X[i]); break;
                case GCPU_IQ2_S:   v = dot_iq2s_scalar(rp, X[i]); break;
                case GCPU_IQ3_XXS: v = dot_iq3xxs_scalar(rp, X[i]); break;
                case GCPU_IQ3_S:   v = dot_iq3s_scalar(rp, X[i]); break;
                case GCPU_IQ4_NL:  v = dot_iq4nl_scalar(rp, X[i]); break;
                case GCPU_IQ4_XS:  v = dot_iq4xs_scalar(rp, X[i]); break;
                case GCPU_Q8_0:    v = dot_q80_scalar(rp, X[i]); break;
                case GCPU_BF16:    v = dot_bf16_scalar(rp, X[i]); break;
                case GCPU_F16:     v = dot_f16_scalar(rp, X[i]); break;
                default: break;
            }
            out[(size_t)i * nrows + r] = v;
        }
    }
}

// ==================================================================================================== AVX2 (+ AVX-VNNI) Fast Kernels
#if defined(__clang__)
#define HY4_GCPU_PUSH_AVX2      _Pragma("clang attribute push (__attribute__((target(\"avx2,fma,f16c\"))), apply_to=function)")
#define HY4_GCPU_PUSH_AVX2_VNNI _Pragma("clang attribute push (__attribute__((target(\"avx2,fma,f16c,avxvnni\"))), apply_to=function)")
#define HY4_GCPU_POP            _Pragma("clang attribute pop")
#elif defined(__GNUC__)
#define HY4_GCPU_PUSH_AVX2      _Pragma("GCC push_options") _Pragma("GCC target(\"avx2,fma,f16c\")")
#define HY4_GCPU_PUSH_AVX2_VNNI _Pragma("GCC push_options") _Pragma("GCC target(\"avx2,fma,f16c,avxvnni\")")
#define HY4_GCPU_POP            _Pragma("GCC pop_options")
#else
#define HY4_GCPU_PUSH_AVX2
#define HY4_GCPU_PUSH_AVX2_VNNI
#define HY4_GCPU_POP
#endif
#endif  // !HY4_GCPU_VNNI_PASS

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(HY4_NO_FAST)
#if defined(HY4_GCPU_VNNI_PASS)
namespace hy4 {
namespace gcpu {
namespace {
namespace vnni {
#undef HY4_GCPU_VNNI
#define HY4_GCPU_VNNI 1
HY4_GCPU_PUSH_AVX2_VNNI
#else
#define HY4_GCPU_VNNI 0
HY4_GCPU_PUSH_AVX2
#endif

static inline int32_t hsum_epi32_256(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

static inline float hsum_ps_256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline float cvt_f16_avx2(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
}

static inline __m256i dot_u8_s8_32_avx2(__m256i u8, __m256i s8, __m256i ones16) {
#if HY4_GCPU_VNNI
    (void)ones16;
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u8, s8);
#else
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u8, s8), ones16);
#endif
}

static inline __m256i dot_i16_pair_add_avx2(__m256i qlo, __m256i xlo, __m256i qhi, __m256i xhi) {
#if HY4_GCPU_VNNI
    return _mm256_dpwssd_avx_epi32(_mm256_madd_epi16(qlo, xlo), qhi, xhi);
#else
    return _mm256_add_epi32(_mm256_madd_epi16(qlo, xlo), _mm256_madd_epi16(qhi, xhi));
#endif
}

// Convert 32-bit sign mask (bit j = 1 -> negate lane j) into 32 bytes of (+1 / -1) for _mm256_sign_epi8.
static inline __m256i mask32_to_sign8_avx2(uint32_t mask) {
    const __m256i v = _mm256_set1_epi32((int)mask);
    const __m256i shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bitm = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, (char)0x80, 1, 2, 4, 8, 16, 32, 64, (char)0x80,
        1, 2, 4, 8, 16, 32, 64, (char)0x80, 1, 2, 4, 8, 16, 32, 64, (char)0x80);
    const __m256i b = _mm256_shuffle_epi8(v, shuf);
    const __m256i is_neg = _mm256_cmpeq_epi8(_mm256_and_si256(b, bitm), bitm);  // 0xFF if neg, 0x00 if pos
    // If is_neg == 0xFF -> -1; if 0x00 -> +1. Notice (is_neg | 1) is 0xFF (-1) when neg and 0x01 (+1) when pos!
    return _mm256_or_si256(is_neg, _mm256_set1_epi8(1));
}

template <int M>
static inline void row_dot_q4k_avx2(const uint8_t* row, const GgufActRow* const* X, float* out) {
    float acc[M] = {};
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 144;
        const float wd = cvt_f16_avx2(ld16(b));
        const float wm = cvt_f16_avx2(ld16(b + 2));
        const uint8_t* sc12 = b + 4;
        const uint8_t* qs = b + 16;
        uint8_t sc[8], mn[8];
        for (int ib = 0; ib < 8; ++ib) q4k_sc_min(ib, sc12, sc[ib], mn[ib]);
        int32_t sum_pos[M] = {}, sum_min[M] = {};
        for (int g = 0; g < 4; ++g) {
            const __m256i qraw = _mm256_loadu_si256((const __m256i*)(qs + g * 32));
            const __m256i qlo = _mm256_and_si256(qraw, m0f);
            const __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(qraw, 4), m0f);
            const int32_t s0 = sc[2 * g], s1 = sc[2 * g + 1];
            const int32_t m0 = mn[2 * g], m1 = mn[2 * g + 1];
            for (int t = 0; t < M; ++t) {
                const Q8KBlk& xb = X[t]->blk[s];
                const __m256i x0 = _mm256_loadu_si256((const __m256i*)(xb.qs + (2 * g) * 32));
                const __m256i x1 = _mm256_loadu_si256((const __m256i*)(xb.qs + (2 * g + 1) * 32));
                sum_pos[t] += s0 * hsum_epi32_256(dot_u8_s8_32_avx2(qlo, x0, ones))
                            + s1 * hsum_epi32_256(dot_u8_s8_32_avx2(qhi, x1, ones));
                sum_min[t] += m0 * ((int32_t)xb.bsums[4 * g] + (int32_t)xb.bsums[4 * g + 1])
                            + m1 * ((int32_t)xb.bsums[4 * g + 2] + (int32_t)xb.bsums[4 * g + 3]);
            }
        }
        for (int t = 0; t < M; ++t) {
            const float xd = X[t]->blk[s].d;
            acc[t] += (wd * (float)sum_pos[t] - wm * (float)sum_min[t]) * xd;
        }
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

template <int M>
static inline void row_dot_q6k_avx2(const uint8_t* row, const GgufActRow* const* X, float* out) {
    float acc[M] = {};
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 210;
        const float wd = cvt_f16_avx2(ld16(b + 208));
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
            const __m256i qs[4] = {q0, q1, q2, q3};
            for (int qgrp = 0; qgrp < 4; ++qgrp) {
                const int32_t s0 = sc[2 * qgrp], s1 = sc[2 * qgrp + 1];
                for (int t = 0; t < M; ++t) {
                    const Q8KBlk& xb = X[t]->blk[s];
                    const __m256i xv = _mm256_loadu_si256((const __m256i*)(xb.qs + h128 * 128 + qgrp * 32));
                    const __m256i p32 = dot_u8_s8_32_avx2(qs[qgrp], xv, ones);
                    // Lower 128 bits = elements 0..15 (scale s0), upper 128 bits = elements 16..31 (scale s1)
                    const __m128i lo = _mm256_castsi256_si128(p32);
                    const __m128i hi = _mm256_extracti128_si256(p32, 1);
                    const __m128i slo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(1, 0, 3, 2)));
                    const int32_t d0 = _mm_cvtsi128_si32(_mm_add_epi32(slo, _mm_shuffle_epi32(slo, _MM_SHUFFLE(2, 3, 0, 1))));
                    const __m128i shi = _mm_add_epi32(hi, _mm_shuffle_epi32(hi, _MM_SHUFFLE(1, 0, 3, 2)));
                    const int32_t d1 = _mm_cvtsi128_si32(_mm_add_epi32(shi, _mm_shuffle_epi32(shi, _MM_SHUFFLE(2, 3, 0, 1))));
                    const int bidx = h128 * 8 + 2 * qgrp;
                    isum[t] += s0 * (d0 - 32 * (int32_t)xb.bsums[bidx]) + s1 * (d1 - 32 * (int32_t)xb.bsums[bidx + 1]);
                }
            }
        }
        for (int t = 0; t < M; ++t) acc[t] = std::fmaf(wd * X[t]->blk[s].d, (float)isum[t], acc[t]);
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

template <int M>
static inline void row_dot_q3k_avx2(const uint8_t* row, const GgufActRow* const* X, float* out) {
    float acc[M] = {};
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i m04 = _mm256_set1_epi8(0x04);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 110;
        const float wd = cvt_f16_avx2(ld16(b + 108));
        const __m256i hmv = _mm256_loadu_si256((const __m256i*)b);
        const uint8_t* sc12 = b + 96;
        int32_t isum[M] = {};
        for (int n128 = 0; n128 < 2; ++n128) {
            const __m256i qsv = _mm256_loadu_si256((const __m256i*)(b + 32 + n128 * 32));
            for (int j32 = 0; j32 < 4; ++j32) {
                const int qsh = 2 * j32, hsh = 4 * n128 + j32;
                const __m256i q2 = _mm256_and_si256(_mm256_srli_epi16(qsv, qsh), m03);
                const __m256i hb = _mm256_and_si256(_mm256_slli_epi16(_mm256_srli_epi16(hmv, hsh), 2), m04);
                const __m256i qu = _mm256_or_si256(q2, hb);  // unsigned 0..7 (= signed q + 4)
                const int is0 = n128 * 8 + j32 * 2;
                const int32_t s0 = q3k_scale_at(sc12, is0), s1 = q3k_scale_at(sc12, is0 + 1);
                for (int t = 0; t < M; ++t) {
                    const Q8KBlk& xb = X[t]->blk[s];
                    const __m256i xv = _mm256_loadu_si256((const __m256i*)(xb.qs + n128 * 128 + j32 * 32));
                    const __m256i p32 = dot_u8_s8_32_avx2(qu, xv, ones);
                    const __m128i lo = _mm256_castsi256_si128(p32);
                    const __m128i hi = _mm256_extracti128_si256(p32, 1);
                    const __m128i slo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(1, 0, 3, 2)));
                    const int32_t d0 = _mm_cvtsi128_si32(_mm_add_epi32(slo, _mm_shuffle_epi32(slo, _MM_SHUFFLE(2, 3, 0, 1))));
                    const __m128i shi = _mm_add_epi32(hi, _mm_shuffle_epi32(hi, _MM_SHUFFLE(1, 0, 3, 2)));
                    const int32_t d1 = _mm_cvtsi128_si32(_mm_add_epi32(shi, _mm_shuffle_epi32(shi, _MM_SHUFFLE(2, 3, 0, 1))));
                    isum[t] += s0 * (d0 - 4 * (int32_t)xb.bsums[is0]) + s1 * (d1 - 4 * (int32_t)xb.bsums[is0 + 1]);
                }
            }
        }
        for (int t = 0; t < M; ++t) acc[t] = std::fmaf(wd * X[t]->blk[s].d, (float)isum[t], acc[t]);
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

template <int M>
static inline void row_dot_iq2xxs_avx2(const uint8_t* row, const GgufActRow* const* X, float* out) {
    float acc[M] = {};
    const __m256i ones = _mm256_set1_epi16(1);
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 66;
        const float wd = cvt_f16_avx2(ld16(b)) * 0.25f;
        float sb_sum[M] = {};
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t* gidx = b + 2 + ib * 8;
            const uint32_t aux = ld32(gidx + 4);
            const float sc = 0.5f + (float)(aux >> 28);
            alignas(32) uint64_t g4[4] = {
                gcpu_tab::iq2xxs_grid[gidx[0]], gcpu_tab::iq2xxs_grid[gidx[1]],
                gcpu_tab::iq2xxs_grid[gidx[2]], gcpu_tab::iq2xxs_grid[gidx[3]]};
            const __m256i mag = _mm256_load_si256((const __m256i*)g4);
            const uint32_t smask = ksigns_even8(aux) | (ksigns_even8(aux >> 7) << 8)
                                 | (ksigns_even8(aux >> 14) << 16) | (ksigns_even8(aux >> 21) << 24);
            const __m256i sgnv = mask32_to_sign8_avx2(smask);
            for (int t = 0; t < M; ++t) {
                const __m256i xv = _mm256_loadu_si256((const __m256i*)(X[t]->blk[s].qs + ib * 32));
                const __m256i xs = _mm256_sign_epi8(xv, sgnv);
                sb_sum[t] += sc * (float)hsum_epi32_256(dot_u8_s8_32_avx2(mag, xs, ones));
            }
        }
        for (int t = 0; t < M; ++t) acc[t] += wd * X[t]->blk[s].d * sb_sum[t];
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

template <int M>
static inline void row_dot_iq3xxs_avx2(const uint8_t* row, const GgufActRow* const* X, float* out) {
    float acc[M] = {};
    const __m256i ones = _mm256_set1_epi16(1);
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 98;
        const float wd = cvt_f16_avx2(ld16(b)) * 0.5f;
        float sb_sum[M] = {};
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t aux = ld32(b + 66 + ib * 4);
            const float sc = 0.5f + (float)(aux >> 28);
            const uint8_t* qp = b + 2 + ib * 8;
            alignas(32) uint32_t g8[8] = {
                gcpu_tab::iq3xxs_grid[qp[0]], gcpu_tab::iq3xxs_grid[qp[1]],
                gcpu_tab::iq3xxs_grid[qp[2]], gcpu_tab::iq3xxs_grid[qp[3]],
                gcpu_tab::iq3xxs_grid[qp[4]], gcpu_tab::iq3xxs_grid[qp[5]],
                gcpu_tab::iq3xxs_grid[qp[6]], gcpu_tab::iq3xxs_grid[qp[7]]};
            const __m256i mag = _mm256_load_si256((const __m256i*)g8);
            const uint32_t smask = ksigns_even8(aux) | (ksigns_even8(aux >> 7) << 8)
                                 | (ksigns_even8(aux >> 14) << 16) | (ksigns_even8(aux >> 21) << 24);
            const __m256i sgnv = mask32_to_sign8_avx2(smask);
            for (int t = 0; t < M; ++t) {
                const __m256i xv = _mm256_loadu_si256((const __m256i*)(X[t]->blk[s].qs + ib * 32));
                const __m256i xs = _mm256_sign_epi8(xv, sgnv);
                sb_sum[t] += sc * (float)hsum_epi32_256(dot_u8_s8_32_avx2(mag, xs, ones));
            }
        }
        for (int t = 0; t < M; ++t) acc[t] += wd * X[t]->blk[s].d * sb_sum[t];
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

template <int M>
static inline void row_dot_q80_avx2(const uint8_t* row, const GgufActRow* const* X, float* out) {
    float acc[M] = {};
    for (int s = 0; s < 6; ++s) {
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t* blk = row + (size_t)(s * 8 + ib) * 34;
            const float wd = cvt_f16_avx2(ld16(blk));
            const __m256i qv = _mm256_loadu_si256((const __m256i*)(blk + 2));
            const __m256i qlo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(qv));
            const __m256i qhi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(qv, 1));
            for (int t = 0; t < M; ++t) {
                const __m256i xv = _mm256_loadu_si256((const __m256i*)(X[t]->blk[s].qs + ib * 32));
                const __m256i p = dot_i16_pair_add_avx2(
                    qlo, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(xv)),
                    qhi, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(xv, 1)));
                acc[t] += wd * X[t]->blk[s].d * (float)hsum_epi32_256(p);
            }
        }
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

template <int M, bool IS_BF16>
static inline void row_dot_fp16bf16_avx2(const uint8_t* row, const GgufActRow* const* X, float* out) {
    __m256 acc[M];
    for (int t = 0; t < M; ++t) acc[t] = _mm256_setzero_ps();
    for (int k = 0; k < 1536; k += 8) {
        const __m128i u = _mm_loadu_si128((const __m128i*)(row + (size_t)k * 2));
        __m256 w;
        if constexpr (IS_BF16) {
            w = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(u), 16));
        } else {
            w = _mm256_cvtph_ps(u);
        }
        for (int t = 0; t < M; ++t) {
            acc[t] = _mm256_fmadd_ps(w, _mm256_loadu_ps(X[t]->f32 + k), acc[t]);
        }
    }
    for (int t = 0; t < M; ++t) out[t] = hsum_ps_256(acc[t]);
}

static inline int32_t hsum_epi32_128_avx2(__m128i s) {
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

template <int M>
static inline void row_dot_q10_avx2(const uint8_t* row, const GgufActRow* const* X, float* out) {
    float acc[M] = {};
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int s = 0; s < 6; ++s) {
        for (int h = 0; h < 2; ++h) {
            const uint8_t* blk = row + (size_t)(s * 2 + h) * 18;
            const float wd = cvt_f16_avx2(ld16(blk));
            int32_t dot[M] = {};
            for (int q = 0; q < 4; ++q) {
                const uint32_t bits32 = ld32(blk + 2 + q * 4);
                const __m256i sgnv = mask32_to_sign8_avx2(~bits32);
                for (int t = 0; t < M; ++t) {
                    const __m256i xv = _mm256_loadu_si256((const __m256i*)(X[t]->blk[s].qs + h * 128 + q * 32));
                    const __m256i xs = _mm256_sign_epi8(xv, sgnv);
                    dot[t] += hsum_epi32_256(dot_u8_s8_32_avx2(ones8, xs, ones16));
                }
            }
            for (int t = 0; t < M; ++t) acc[t] += wd * X[t]->blk[s].d * (float)dot[t];
        }
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

template <int M>
static inline void row_dot_q2k_avx2(const uint8_t* row, const GgufActRow* const* X, float* out) {
    float acc[M] = {};
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 84;
        const float wd = cvt_f16_avx2(ld16(b + 80));
        const float wm = cvt_f16_avx2(ld16(b + 82));
        int32_t sum_pos[M] = {}, sum_min[M] = {};
        for (int n = 0; n < 2; ++n) {
            const __m256i qsv = _mm256_loadu_si256((const __m256i*)(b + 16 + n * 32));
            for (int j = 0; j < 4; ++j) {
                const __m256i qu = _mm256_and_si256(_mm256_srli_epi16(qsv, 2 * j), m03);
                const int is0 = 8 * n + 2 * j;
                const int32_t s0 = b[is0] & 0x0F, m0 = b[is0] >> 4;
                const int32_t s1 = b[is0 + 1] & 0x0F, m1 = b[is0 + 1] >> 4;
                for (int t = 0; t < M; ++t) {
                    const Q8KBlk& xb = X[t]->blk[s];
                    const __m256i xv = _mm256_loadu_si256((const __m256i*)(xb.qs + n * 128 + j * 32));
                    const __m256i p32 = dot_u8_s8_32_avx2(qu, xv, ones);
                    const int32_t d0 = hsum_epi32_128_avx2(_mm256_castsi256_si128(p32));
                    const int32_t d1 = hsum_epi32_128_avx2(_mm256_extracti128_si256(p32, 1));
                    sum_pos[t] += s0 * d0 + s1 * d1;
                    sum_min[t] += m0 * (int32_t)xb.bsums[is0] + m1 * (int32_t)xb.bsums[is0 + 1];
                }
            }
        }
        for (int t = 0; t < M; ++t) acc[t] += (wd * (float)sum_pos[t] - wm * (float)sum_min[t]) * X[t]->blk[s].d;
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

template <int M>
static inline void row_dot_q5k_avx2(const uint8_t* row, const GgufActRow* const* X, float* out) {
    float acc[M] = {};
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m10 = _mm256_set1_epi8(0x10);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 176;
        const float wd = cvt_f16_avx2(ld16(b));
        const float wm = cvt_f16_avx2(ld16(b + 2));
        const uint8_t* sc12 = b + 4;
        const __m256i qhv = _mm256_loadu_si256((const __m256i*)(b + 16));
        const uint8_t* qs = b + 48;
        uint8_t sc[8], mn[8];
        for (int ib = 0; ib < 8; ++ib) q4k_sc_min(ib, sc12, sc[ib], mn[ib]);
        int32_t sum_pos[M] = {}, sum_min[M] = {};
        for (int g = 0; g < 4; ++g) {
            const __m256i qraw = _mm256_loadu_si256((const __m256i*)(qs + g * 32));
            const __m256i hb0 = _mm256_and_si256(_mm256_slli_epi16(_mm256_srli_epi16(qhv, 2 * g), 4), m10);
            const __m256i hb1 = _mm256_and_si256(_mm256_slli_epi16(_mm256_srli_epi16(qhv, 2 * g + 1), 4), m10);
            const __m256i qlo = _mm256_or_si256(_mm256_and_si256(qraw, m0f), hb0);
            const __m256i qhi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(qraw, 4), m0f), hb1);
            const int32_t s0 = sc[2 * g], s1 = sc[2 * g + 1];
            const int32_t m0 = mn[2 * g], m1 = mn[2 * g + 1];
            for (int t = 0; t < M; ++t) {
                const Q8KBlk& xb = X[t]->blk[s];
                const __m256i x0 = _mm256_loadu_si256((const __m256i*)(xb.qs + (2 * g) * 32));
                const __m256i x1 = _mm256_loadu_si256((const __m256i*)(xb.qs + (2 * g + 1) * 32));
                sum_pos[t] += s0 * hsum_epi32_256(dot_u8_s8_32_avx2(qlo, x0, ones))
                            + s1 * hsum_epi32_256(dot_u8_s8_32_avx2(qhi, x1, ones));
                sum_min[t] += m0 * ((int32_t)xb.bsums[4 * g] + (int32_t)xb.bsums[4 * g + 1])
                            + m1 * ((int32_t)xb.bsums[4 * g + 2] + (int32_t)xb.bsums[4 * g + 3]);
            }
        }
        for (int t = 0; t < M; ++t) acc[t] += (wd * (float)sum_pos[t] - wm * (float)sum_min[t]) * X[t]->blk[s].d;
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

template <int M>
static inline void row_dot_iq2xs_avx2(const uint8_t* row, const GgufActRow* const* X, float* out) {
    float acc[M] = {};
    const __m256i ones = _mm256_set1_epi16(1);
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 74;
        const float wd = cvt_f16_avx2(ld16(b)) * 0.25f;
        float sb_sum[M] = {};
        for (int ib = 0; ib < 8; ++ib) {
            const float sc0 = 0.5f + (float)(b[66 + ib] & 0xFu);
            const float sc1 = 0.5f + (float)(b[66 + ib] >> 4);
            const uint16_t v0 = ld16(b + 2 + (ib * 4 + 0) * 2);
            const uint16_t v1 = ld16(b + 2 + (ib * 4 + 1) * 2);
            const uint16_t v2 = ld16(b + 2 + (ib * 4 + 2) * 2);
            const uint16_t v3 = ld16(b + 2 + (ib * 4 + 3) * 2);
            alignas(32) uint64_t g4[4] = {
                gcpu_tab::iq2xs_grid[v0 & 511u], gcpu_tab::iq2xs_grid[v1 & 511u],
                gcpu_tab::iq2xs_grid[v2 & 511u], gcpu_tab::iq2xs_grid[v3 & 511u]};
            const __m256i mag = _mm256_load_si256((const __m256i*)g4);
            const uint32_t smask = ksigns_even8(v0 >> 9) | (ksigns_even8(v1 >> 9) << 8)
                                 | (ksigns_even8(v2 >> 9) << 16) | (ksigns_even8(v3 >> 9) << 24);
            const __m256i sgnv = mask32_to_sign8_avx2(smask);
            for (int t = 0; t < M; ++t) {
                const __m256i xv = _mm256_loadu_si256((const __m256i*)(X[t]->blk[s].qs + ib * 32));
                const __m256i xs = _mm256_sign_epi8(xv, sgnv);
                const __m256i p32 = dot_u8_s8_32_avx2(mag, xs, ones);
                const int32_t d0 = hsum_epi32_128_avx2(_mm256_castsi256_si128(p32));
                const int32_t d1 = hsum_epi32_128_avx2(_mm256_extracti128_si256(p32, 1));
                sb_sum[t] += sc0 * (float)d0 + sc1 * (float)d1;
            }
        }
        for (int t = 0; t < M; ++t) acc[t] += wd * X[t]->blk[s].d * sb_sum[t];
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

template <int M>
static inline void row_dot_iq2s_avx2(const uint8_t* row, const GgufActRow* const* X, float* out) {
    float acc[M] = {};
    const __m256i ones = _mm256_set1_epi16(1);
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 82;
        const float wd = cvt_f16_avx2(ld16(b)) * 0.25f;
        float sb_sum[M] = {};
        for (int ib = 0; ib < 8; ++ib) {
            const float sc0 = 0.5f + (float)(b[74 + ib] & 0xFu);
            const float sc1 = 0.5f + (float)(b[74 + ib] >> 4);
            const uint32_t qh = (uint32_t)b[66 + ib];
            const uint8_t* qp = b + 2 + ib * 4;
            alignas(32) uint64_t g4[4] = {
                gcpu_tab::iq2s_grid[(uint32_t)qp[0] | ((qh << 8) & 0x300u)],
                gcpu_tab::iq2s_grid[(uint32_t)qp[1] | ((qh << 6) & 0x300u)],
                gcpu_tab::iq2s_grid[(uint32_t)qp[2] | ((qh << 4) & 0x300u)],
                gcpu_tab::iq2s_grid[(uint32_t)qp[3] | ((qh << 2) & 0x300u)]};
            const __m256i mag = _mm256_load_si256((const __m256i*)g4);
            const uint32_t smask = ld32(b + 34 + ib * 4);
            const __m256i sgnv = mask32_to_sign8_avx2(smask);
            for (int t = 0; t < M; ++t) {
                const __m256i xv = _mm256_loadu_si256((const __m256i*)(X[t]->blk[s].qs + ib * 32));
                const __m256i xs = _mm256_sign_epi8(xv, sgnv);
                const __m256i p32 = dot_u8_s8_32_avx2(mag, xs, ones);
                const int32_t d0 = hsum_epi32_128_avx2(_mm256_castsi256_si128(p32));
                const int32_t d1 = hsum_epi32_128_avx2(_mm256_extracti128_si256(p32, 1));
                sb_sum[t] += sc0 * (float)d0 + sc1 * (float)d1;
            }
        }
        for (int t = 0; t < M; ++t) acc[t] += wd * X[t]->blk[s].d * sb_sum[t];
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

template <int M>
static inline void row_dot_iq3s_avx2(const uint8_t* row, const GgufActRow* const* X, float* out) {
    float acc[M] = {};
    const __m256i ones = _mm256_set1_epi16(1);
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 110;
        const float wd = cvt_f16_avx2(ld16(b));
        int32_t isum[M] = {};
        for (int ib = 0; ib < 8; ++ib) {
            const int32_t sc = 1 + 2 * (int)((b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0xFu);
            const uint32_t qh = (uint32_t)b[66 + ib];
            const uint8_t* qp = b + 2 + ib * 8;
            alignas(32) uint32_t g8[8] = {
                gcpu_tab::iq3s_grid[(uint32_t)qp[0] | ((qh << 8) & 256u)],
                gcpu_tab::iq3s_grid[(uint32_t)qp[1] | ((qh << 7) & 256u)],
                gcpu_tab::iq3s_grid[(uint32_t)qp[2] | ((qh << 6) & 256u)],
                gcpu_tab::iq3s_grid[(uint32_t)qp[3] | ((qh << 5) & 256u)],
                gcpu_tab::iq3s_grid[(uint32_t)qp[4] | ((qh << 4) & 256u)],
                gcpu_tab::iq3s_grid[(uint32_t)qp[5] | ((qh << 3) & 256u)],
                gcpu_tab::iq3s_grid[(uint32_t)qp[6] | ((qh << 2) & 256u)],
                gcpu_tab::iq3s_grid[(uint32_t)qp[7] | ((qh << 1) & 256u)]};
            const __m256i mag = _mm256_load_si256((const __m256i*)g8);
            const uint32_t smask = ld32(b + 74 + ib * 4);
            const __m256i sgnv = mask32_to_sign8_avx2(smask);
            for (int t = 0; t < M; ++t) {
                const __m256i xv = _mm256_loadu_si256((const __m256i*)(X[t]->blk[s].qs + ib * 32));
                const __m256i xs = _mm256_sign_epi8(xv, sgnv);
                isum[t] += sc * hsum_epi32_256(dot_u8_s8_32_avx2(mag, xs, ones));
            }
        }
        for (int t = 0; t < M; ++t) acc[t] = std::fmaf(wd * X[t]->blk[s].d, (float)isum[t], acc[t]);
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

template <int M>
static inline void row_dot_iq4xs_avx2(const uint8_t* row, const GgufActRow* const* X, float* out) {
    float acc[M] = {};
    const __m128i lut = _mm_loadu_si128((const __m128i*)gcpu_tab::kvalues_iq4nl);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    for (int s = 0; s < 6; ++s) {
        const uint8_t* b = row + (size_t)s * 136;
        const float wd = cvt_f16_avx2(ld16(b));
        const uint16_t sh = ld16(b + 2);
        int32_t isum[M] = {};
        for (int ib = 0; ib < 8; ++ib) {
            const int32_t ls = ((int)((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xFu) | (int)(((sh >> (2 * ib)) & 3u) << 4)) - 32;
            const __m128i q16 = _mm_loadu_si128((const __m128i*)(b + 8 + ib * 16));
            const __m256i qlo = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(q16, m0f)));
            const __m256i qhi = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q16, 4), m0f)));
            for (int t = 0; t < M; ++t) {
                const __m256i xv = _mm256_loadu_si256((const __m256i*)(X[t]->blk[s].qs + ib * 32));
                const __m256i p = dot_i16_pair_add_avx2(
                    qlo, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(xv)),
                    qhi, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(xv, 1)));
                isum[t] += ls * hsum_epi32_256(p);
            }
        }
        for (int t = 0; t < M; ++t) acc[t] = std::fmaf(wd * X[t]->blk[s].d, (float)isum[t], acc[t]);
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

template <int M>
static inline void row_dot_iq4nl_avx2(const uint8_t* row, const GgufActRow* const* X, float* out) {
    float acc[M] = {};
    const __m128i lut = _mm_loadu_si128((const __m128i*)gcpu_tab::kvalues_iq4nl);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    for (int s = 0; s < 6; ++s) {
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t* blk = row + (size_t)(s * 8 + ib) * 18;
            const float wd = cvt_f16_avx2(ld16(blk));
            const __m128i q16 = _mm_loadu_si128((const __m128i*)(blk + 2));
            const __m256i qlo = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(q16, m0f)));
            const __m256i qhi = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q16, 4), m0f)));
            for (int t = 0; t < M; ++t) {
                const __m256i xv = _mm256_loadu_si256((const __m256i*)(X[t]->blk[s].qs + ib * 32));
                const __m256i p = dot_i16_pair_add_avx2(
                    qlo, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(xv)),
                    qhi, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(xv, 1)));
                acc[t] += wd * X[t]->blk[s].d * (float)hsum_epi32_256(p);
            }
        }
    }
    for (int t = 0; t < M; ++t) out[t] = acc[t];
}

template <int CODE, int M>
static void rows_m_avx2(const uint8_t* W, int nrows, const GgufActRow* const* X, float* out, int pf) {
    const size_t rb = gguf_cpu_row_bytes(CODE, 1536);
    for (int r = 0; r < nrows; ++r) {
        if (pf && r + pf < nrows) {
            const char* pp = (const char*)(W + (size_t)(r + pf) * rb);
            for (size_t o = 0; o < rb; o += 64) _mm_prefetch(pp + o, _MM_HINT_T0);
        }
        float o[M];
        const uint8_t* rp = W + (size_t)r * rb;
        if constexpr (CODE == GCPU_Q1_0)         row_dot_q10_avx2<M>(rp, X, o);
        else if constexpr (CODE == GCPU_Q2_K)    row_dot_q2k_avx2<M>(rp, X, o);
        else if constexpr (CODE == GCPU_Q3_K)    row_dot_q3k_avx2<M>(rp, X, o);
        else if constexpr (CODE == GCPU_Q4_K)    row_dot_q4k_avx2<M>(rp, X, o);
        else if constexpr (CODE == GCPU_Q5_K)    row_dot_q5k_avx2<M>(rp, X, o);
        else if constexpr (CODE == GCPU_Q6_K)    row_dot_q6k_avx2<M>(rp, X, o);
        else if constexpr (CODE == GCPU_IQ2_XXS) row_dot_iq2xxs_avx2<M>(rp, X, o);
        else if constexpr (CODE == GCPU_IQ2_XS)  row_dot_iq2xs_avx2<M>(rp, X, o);
        else if constexpr (CODE == GCPU_IQ2_S)   row_dot_iq2s_avx2<M>(rp, X, o);
        else if constexpr (CODE == GCPU_IQ3_XXS) row_dot_iq3xxs_avx2<M>(rp, X, o);
        else if constexpr (CODE == GCPU_IQ3_S)   row_dot_iq3s_avx2<M>(rp, X, o);
        else if constexpr (CODE == GCPU_IQ4_NL)  row_dot_iq4nl_avx2<M>(rp, X, o);
        else if constexpr (CODE == GCPU_IQ4_XS)  row_dot_iq4xs_avx2<M>(rp, X, o);
        else if constexpr (CODE == GCPU_Q8_0)    row_dot_q80_avx2<M>(rp, X, o);
        else if constexpr (CODE == GCPU_BF16)    row_dot_fp16bf16_avx2<M, true>(rp, X, o);
        else if constexpr (CODE == GCPU_F16)     row_dot_fp16bf16_avx2<M, false>(rp, X, o);
        for (int i = 0; i < M; ++i) out[(size_t)i * nrows + r] = o[i];
    }
}

template <int CODE>
static void rows_fmt_avx2(const uint8_t* W, int nrows, const GgufActRow* const* X, int m, float* out, int pf) {
    for (int g0 = 0; g0 < m; g0 += 8) {
        const int mg = std::min(8, m - g0);
        const GgufActRow* const* x = X + g0;
        float* o = out + (size_t)g0 * nrows;
        switch (mg) {
            case 1: rows_m_avx2<CODE, 1>(W, nrows, x, o, pf); break;
            case 2: rows_m_avx2<CODE, 2>(W, nrows, x, o, pf); break;
            case 3: rows_m_avx2<CODE, 3>(W, nrows, x, o, pf); break;
            case 4: rows_m_avx2<CODE, 4>(W, nrows, x, o, pf); break;
            case 5: rows_m_avx2<CODE, 5>(W, nrows, x, o, pf); break;
            case 6: rows_m_avx2<CODE, 6>(W, nrows, x, o, pf); break;
            case 7: rows_m_avx2<CODE, 7>(W, nrows, x, o, pf); break;
            default: rows_m_avx2<CODE, 8>(W, nrows, x, o, pf); break;
        }
    }
}

static inline void rows_gemm_avx2(int code, const uint8_t* W, int nrows, const GgufActRow* const* X, int m, float* out, int pf) {
    switch (code) {
        case GCPU_Q1_0:    rows_fmt_avx2<GCPU_Q1_0>(W, nrows, X, m, out, pf); break;
        case GCPU_Q2_K:    rows_fmt_avx2<GCPU_Q2_K>(W, nrows, X, m, out, pf); break;
        case GCPU_Q3_K:    rows_fmt_avx2<GCPU_Q3_K>(W, nrows, X, m, out, pf); break;
        case GCPU_Q4_K:    rows_fmt_avx2<GCPU_Q4_K>(W, nrows, X, m, out, pf); break;
        case GCPU_Q5_K:    rows_fmt_avx2<GCPU_Q5_K>(W, nrows, X, m, out, pf); break;
        case GCPU_Q6_K:    rows_fmt_avx2<GCPU_Q6_K>(W, nrows, X, m, out, pf); break;
        case GCPU_IQ2_XXS: rows_fmt_avx2<GCPU_IQ2_XXS>(W, nrows, X, m, out, pf); break;
        case GCPU_IQ2_XS:  rows_fmt_avx2<GCPU_IQ2_XS>(W, nrows, X, m, out, pf); break;
        case GCPU_IQ2_S:   rows_fmt_avx2<GCPU_IQ2_S>(W, nrows, X, m, out, pf); break;
        case GCPU_IQ3_XXS: rows_fmt_avx2<GCPU_IQ3_XXS>(W, nrows, X, m, out, pf); break;
        case GCPU_IQ3_S:   rows_fmt_avx2<GCPU_IQ3_S>(W, nrows, X, m, out, pf); break;
        case GCPU_IQ4_NL:  rows_fmt_avx2<GCPU_IQ4_NL>(W, nrows, X, m, out, pf); break;
        case GCPU_IQ4_XS:  rows_fmt_avx2<GCPU_IQ4_XS>(W, nrows, X, m, out, pf); break;
        case GCPU_Q8_0:    rows_fmt_avx2<GCPU_Q8_0>(W, nrows, X, m, out, pf); break;
        case GCPU_BF16:    rows_fmt_avx2<GCPU_BF16>(W, nrows, X, m, out, pf); break;
        case GCPU_F16:     rows_fmt_avx2<GCPU_F16>(W, nrows, X, m, out, pf); break;
        default: break;
    }
}

HY4_GCPU_POP
#if defined(HY4_GCPU_VNNI_PASS)
}  // namespace vnni
}  // namespace
}  // namespace gcpu
}  // namespace hy4
#endif
#endif  // x86_64 && !HY4_NO_FAST

#ifndef HY4_GCPU_VNNI_PASS
}  // namespace gcpu
}  // namespace hy4

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(HY4_NO_FAST) && defined(HY4_GCPU_ENABLE_AVXVNNI) && HY4_GCPU_ENABLE_AVXVNNI
#define HY4_GCPU_VNNI_PASS 1
#include "hy4_cpu_gguf.h"
#undef HY4_GCPU_VNNI_PASS
namespace hy4 {
namespace gcpu {
static inline void rows_gemm_avxvnni(int code, const uint8_t* W, int nrows, const GgufActRow* const* X, int m, float* out, int pf) {
    vnni::rows_gemm_avx2(code, W, nrows, X, m, out, pf);
}
}  // namespace gcpu
}  // namespace hy4
#endif
#endif  // !HY4_GCPU_VNNI_PASS
#endif  // HY4_GCPU_VNNI_PASS || !STRATA_HY4_CPU_GGUF_H
