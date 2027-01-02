// test_hy4_hip_v2.hip.cpp - Standalone unit, numerical accuracy, and microbenchmark harness for Hy4.1-Flash AMD HIP v2 kernels:
//   Suite 1: Pipelined BM=128xBN=128xBK=64 FP16 WMMA + RDNA4 INT8 WMMA (383 TOPS 1-term & 2-term exact) Dense GEMM
//   Suite 2: Grouped MoE BM=128xBN=128xBK=64 WMMA (uniform + mixed gate!=up!=dn) vs BM=32 baseline
//   Suite 3: sdot4 Q8_1 Decode GEMV + Small-N K-Split + LinMulti + GPU-Sorted Deduplicated W=8 Verify MoE + Zipf Planner
//   Suite 4: WMMA Sparse Indexer Scorer (128K G=32768) + Tiled Single-Read Split-K Q8_0 Flash-MLA (Causal/Window/List/Tree-8)
//   Suite 5: Cleanroom GPU Suffix-SAM (128K ingest + multi-order + HIP Graph) + 0-Sync Device DFly2.1 Tree-8 Chain
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.

#include "hy4_cpu_gguf.h"
#include "hy4_gguf_quant.hip.h"
#include "skmoe.hip.h"
#include "hy4_wmma128_gguf.hip.h"
#include "hy4_sdot4_verify.hip.h"
#include "hy4_wmma_indexer.hip.h"
#include "hy4_suffix_sam.hip.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

using namespace hy4;
namespace w128 = hy4::hipv2::wmma128;
namespace sd4  = hy4::hipv2::sdot4;
namespace idv2 = hy4::hipv2::idx;
namespace sam2 = hy4::hipv2::sam;

#define HCK(call) do { \
    hipError_t _e = (call); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "HIP error %d (%s) at %s:%d: %s\n", (int)_e, hipGetErrorString(_e), __FILE__, __LINE__, #call); \
        std::exit(2); \
    } \
} while (0)

namespace {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    uint8_t u8() { return (uint8_t)(next() & 0xFFu); }
    uint32_t u32() { return (uint32_t)(next() & 0xFFFFFFFFu); }
    float f32(float lo = -1.0f, float hi = 1.0f) {
        return lo + (hi - lo) * ((float)(next() & 0xFFFFFFu) / 16777216.0f);
    }
    uint16_t nice_fp16(float lo = 0.002f, float hi = 0.025f) {
        float v = f32(lo, hi) * ((next() & 1u) ? 1.0f : -1.0f);
        return gcpu::f32_to_fp16(v);
    }
    uint16_t nice_pos_fp16(float lo = 0.002f, float hi = 0.020f) {
        return gcpu::f32_to_fp16(f32(lo, hi));
    }
    uint16_t nice_bf16(float lo = -0.35f, float hi = 0.35f) {
        float v = f32(lo, hi);
        uint32_t u;
        std::memcpy(&u, &v, 4);
        return (uint16_t)(u >> 16);
    }
};

struct ErrStats {
    double max_abs = 0.0;
    double cos_sim = 1.0;
    double rel_l2  = 0.0;
    int    nan_cnt = 0;
};

ErrStats compute_err(const float* got, const float* ref, size_t n) {
    ErrStats st;
    double dot = 0.0, ng = 0.0, nr = 0.0, nd = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = (double)got[i], r = (double)ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            ++st.nan_cnt;
            continue;
        }
        const double d = std::fabs(g - r);
        if (d > st.max_abs) st.max_abs = d;
        dot += g * r;
        ng += g * g;
        nr += r * r;
        nd += d * d;
    }
    st.cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / std::sqrt(ng * nr)) : 1.0;
    st.rel_l2  = (nr > 0.0) ? std::sqrt(nd / nr) : 0.0;
    return st;
}

const char* fmt_name(int fmt) {
    switch (fmt) {
        case FMT_G_IQ2_XXS: return "IQ2_XXS";
        case FMT_G_IQ2_S:   return "IQ2_S";
        case FMT_G_Q2_K:    return "Q2_K";
        case FMT_G_Q3_K:    return "Q3_K";
        case FMT_G_Q4_K:    return "Q4_K";
        case FMT_G_Q5_K:    return "Q5_K";
        case FMT_G_Q6_K:    return "Q6_K";
        case FMT_G_IQ3_XXS: return "IQ3_XXS";
        case FMT_G_IQ3_S:   return "IQ3_S";
        case FMT_G_IQ4_NL:  return "IQ4_NL";
        case FMT_G_IQ4_XS:  return "IQ4_XS";
        case FMT_G_Q8_0:    return "Q8_0";
        case FMT_G_BF16:    return "BF16";
        case FMT_G_F16:     return "F16";
        default:            return "UNK";
    }
}

// Independent scalar host GGUF element decoder (mirrors strata-quant-common.h exact math).
float host_decode_elem(int fmt, const uint8_t* rp, int k) {
    switch (fmt) {
        case FMT_G_BF16: return gcpu::bf16_to_f32(gcpu::ld16(rp + (size_t)k * 2));
        case FMT_G_F16:  return gcpu::fp16_to_f32(gcpu::ld16(rp + (size_t)k * 2));
        case FMT_G_Q8_0: {
            const uint8_t* blk = rp + (size_t)(k >> 5) * 34;
            return gcpu::fp16_to_f32(gcpu::ld16(blk)) * (float)(int8_t)blk[2 + (k & 31)];
        }
        case FMT_G_Q2_K: {
            const uint8_t* b = rp + (size_t)(k >> 8) * 84;
            const int t = k & 255, n = t >> 7, rem = t & 127, j = rem >> 5, l = rem & 31;
            const int is = 8 * n + 2 * j + (l >> 4);
            const uint8_t scb = b[is];
            const int q = (b[16 + 32 * n + l] >> (2 * j)) & 3;
            return std::fmaf(gcpu::fp16_to_f32(gcpu::ld16(b + 80)) * (float)(scb & 0xFu), (float)q,
                             -(gcpu::fp16_to_f32(gcpu::ld16(b + 82)) * (float)(scb >> 4)));
        }
        case FMT_G_Q3_K: {
            const uint8_t* b = rp + (size_t)(k >> 8) * 110;
            const int t = k & 255, n128 = t >> 7, rem = t & 127, j32 = rem >> 5, l = rem & 31;
            const int q2 = (b[32 + n128 * 32 + l] >> (2 * j32)) & 3;
            const int mb = (b[l] >> (4 * n128 + j32)) & 1;
            const int q = q2 - (mb ? 0 : 4);
            const int sc = gcpu::q3k_scale_at(b + 96, t >> 4);
            return gcpu::fp16_to_f32(gcpu::ld16(b + 108)) * (float)sc * (float)q;
        }
        case FMT_G_Q4_K: {
            const uint8_t* b = rp + (size_t)(k >> 8) * 144;
            const int t = k & 255, ib = t >> 5, r = t & 31;
            uint8_t sc, mn;
            gcpu::q4k_sc_min(ib, b + 4, sc, mn);
            const uint8_t qb = b[16 + ((ib >> 1) << 5) + r];
            const int q = (ib & 1) ? (qb >> 4) : (qb & 0xF);
            return std::fmaf(gcpu::fp16_to_f32(gcpu::ld16(b)) * (float)sc, (float)q,
                             -(gcpu::fp16_to_f32(gcpu::ld16(b + 2)) * (float)mn));
        }
        case FMT_G_Q5_K: {
            const uint8_t* b = rp + (size_t)(k >> 8) * 176;
            const int t = k & 255, ib = t >> 5, r = t & 31;
            uint8_t sc, mn;
            gcpu::q4k_sc_min(ib, b + 4, sc, mn);
            const uint8_t qb = b[48 + ((ib >> 1) << 5) + r];
            const int q = ((ib & 1) ? (qb >> 4) : (qb & 0xF)) | (((b[16 + r] >> ib) & 1) << 4);
            return std::fmaf(gcpu::fp16_to_f32(gcpu::ld16(b)) * (float)sc, (float)q,
                             -(gcpu::fp16_to_f32(gcpu::ld16(b + 2)) * (float)mn));
        }
        case FMT_G_Q6_K: {
            const uint8_t* b = rp + (size_t)(k >> 8) * 210;
            const int t = k & 255, h128 = t >> 7, rem = t & 127, qgrp = rem >> 5, l = rem & 31, is = l >> 4;
            const uint8_t* ql = b + h128 * 64;
            const uint8_t* qh = b + 128 + h128 * 32;
            const int8_t* sc = (const int8_t*)(b + 192 + h128 * 8);
            const uint8_t qlv = (qgrp & 1) ? ql[l + 32] : ql[l];
            const int lo4 = (qgrp >= 2) ? (qlv >> 4) : (qlv & 0xF);
            const int hi2 = (qh[l] >> (2 * qgrp)) & 3;
            return gcpu::fp16_to_f32(gcpu::ld16(b + 208)) * (float)sc[is + 2 * qgrp] * (float)((lo4 | (hi2 << 4)) - 32);
        }
        case FMT_G_IQ2_XXS: {
            const uint8_t* b = rp + (size_t)(k >> 8) * 66;
            const int t = k & 255, ib = t >> 5, l = (t >> 3) & 3, j = t & 7;
            const uint8_t* gidx = b + 2 + ib * 8;
            const uint32_t aux = gcpu::ld32(gidx + 4);
            const float db = gcpu::fp16_to_f32(gcpu::ld16(b)) * (0.5f + (float)(aux >> 28)) * 0.25f;
            const uint64_t gval = gcpu_tab::iq2xxs_grid[gidx[l]];
            const uint32_t sgn = gcpu::ksigns_even8(aux >> (7 * l));
            const float mag = (float)((gval >> (8 * j)) & 0xFFu);
            return (((sgn >> j) & 1u) ? -db : db) * mag;
        }
        case FMT_G_IQ2_S: {
            const uint8_t* b = rp + (size_t)(k >> 8) * 82;
            const int t = k & 255, ib = t >> 5, l = (t >> 3) & 3, j = t & 7;
            const uint8_t sc_n = (l < 2) ? (b[74 + ib] & 0xFu) : (b[74 + ib] >> 4);
            const float db = gcpu::fp16_to_f32(gcpu::ld16(b)) * (0.5f + (float)sc_n) * 0.25f;
            const uint32_t idx = (uint32_t)b[2 + ib * 4 + l] | (((uint32_t)b[66 + ib] << (8 - 2 * l)) & 0x300u);
            const uint64_t gval = gcpu_tab::iq2s_grid[idx];
            const uint32_t sgn = (uint32_t)b[34 + ib * 4 + l];
            const float mag = (float)((gval >> (8 * j)) & 0xFFu);
            return (((sgn >> j) & 1u) ? -db : db) * mag;
        }
        case FMT_G_IQ3_XXS: {
            const uint8_t* b = rp + (size_t)(k >> 8) * 98;
            const int t = k & 255, ib = t >> 5, l = (t >> 3) & 3, j = t & 7;
            const uint32_t aux = gcpu::ld32(b + 66 + ib * 4);
            const float db = gcpu::fp16_to_f32(gcpu::ld16(b)) * (0.5f + (float)(aux >> 28)) * 0.5f;
            const uint32_t sgn = gcpu::ksigns_even8(aux >> (7 * l));
            const uint32_t g32 = gcpu_tab::iq3xxs_grid[b[2 + ib * 8 + l * 2 + (j >> 2)]];
            const float mag = (float)((g32 >> (8 * (j & 3))) & 0xFFu);
            return (((sgn >> j) & 1u) ? -db : db) * mag;
        }
        case FMT_G_IQ3_S: {
            const uint8_t* b = rp + (size_t)(k >> 8) * 110;
            const int t = k & 255, ib = t >> 5, l = (t >> 3) & 3, j = t & 7;
            const int sc_n = (int)((b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0xFu);
            const float db = gcpu::fp16_to_f32(gcpu::ld16(b)) * (float)(1 + 2 * sc_n);
            const uint32_t qh = (uint32_t)b[66 + ib];
            const uint32_t idx = (uint32_t)b[2 + ib * 8 + l * 2 + (j >> 2)] | ((qh << (8 - 2 * l - (j >> 2))) & 256u);
            const uint32_t g32 = gcpu_tab::iq3s_grid[idx];
            const uint32_t sgn = (uint32_t)b[74 + ib * 4 + l];
            const float mag = (float)((g32 >> (8 * (j & 3))) & 0xFFu);
            return (((sgn >> j) & 1u) ? -db : db) * mag;
        }
        case FMT_G_IQ4_NL: {
            const uint8_t* blk = rp + (size_t)(k >> 5) * 18;
            const int r = k & 31;
            const uint8_t qb = (r < 16) ? (blk[2 + r] & 0xFu) : (blk[2 + r - 16] >> 4);
            return gcpu::fp16_to_f32(gcpu::ld16(blk)) * (float)gcpu_tab::kvalues_iq4nl[qb];
        }
        case FMT_G_IQ4_XS: {
            const uint8_t* b = rp + (size_t)(k >> 8) * 136;
            const int t = k & 255, ib = t >> 5, r = t & 31;
            const int ls = (int)((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xFu) | (int)(((gcpu::ld16(b + 2) >> (2 * ib)) & 3u) << 4);
            const float dl = gcpu::fp16_to_f32(gcpu::ld16(b)) * (float)(ls - 32);
            const uint8_t* qp = b + 8 + ib * 16;
            const uint8_t qb = (r < 16) ? (qp[r] & 0xFu) : (qp[r - 16] >> 4);
            return dl * (float)gcpu_tab::kvalues_iq4nl[qb];
        }
        default: return 0.0f;
    }
}

void fill_random_matrix(int fmt, std::vector<uint8_t>& W, int N, int K, uint64_t seed) {
    Rng rng(seed);
    const size_t rb = gguf_row_bytes(fmt, K);
    W.resize((size_t)N * rb);
    for (int r = 0; r < N; ++r) {
        uint8_t* row = W.data() + (size_t)r * rb;
        for (size_t i = 0; i < rb; ++i) row[i] = rng.u8();
        if (fmt == FMT_G_BF16) {
            for (int k = 0; k < K; ++k) {
                uint16_t v = rng.nice_bf16(-0.20f, 0.20f);
                std::memcpy(row + (size_t)k * 2, &v, 2);
            }
        } else if (fmt == FMT_G_F16) {
            for (int k = 0; k < K; ++k) {
                uint16_t v = rng.nice_fp16(0.01f, 0.20f);
                std::memcpy(row + (size_t)k * 2, &v, 2);
            }
        } else if (fmt == FMT_G_Q8_0) {
            for (int b = 0; b < K / 32; ++b) {
                uint16_t d = rng.nice_pos_fp16(0.0005f, 0.0025f);
                std::memcpy(row + (size_t)b * 34, &d, 2);
            }
        } else if (fmt == FMT_G_IQ4_NL) {
            for (int b = 0; b < K / 32; ++b) {
                uint16_t d = rng.nice_pos_fp16(0.0005f, 0.0025f);
                std::memcpy(row + (size_t)b * 18, &d, 2);
            }
        } else if (fmt == FMT_G_Q2_K) {
            for (int b = 0; b < K / 256; ++b) {
                uint16_t d = rng.nice_pos_fp16(0.001f, 0.005f);
                uint16_t dm = rng.nice_pos_fp16(0.0005f, 0.003f);
                std::memcpy(row + (size_t)b * 84 + 80, &d, 2);
                std::memcpy(row + (size_t)b * 84 + 82, &dm, 2);
            }
        } else if (fmt == FMT_G_Q3_K) {
            for (int b = 0; b < K / 256; ++b) {
                uint16_t d = rng.nice_pos_fp16(0.0004f, 0.0020f);
                std::memcpy(row + (size_t)b * 110 + 108, &d, 2);
            }
        } else if (fmt == FMT_G_Q4_K) {
            for (int b = 0; b < K / 256; ++b) {
                uint16_t d = rng.nice_pos_fp16(0.0003f, 0.0015f);
                uint16_t dm = rng.nice_pos_fp16(0.0003f, 0.0015f);
                std::memcpy(row + (size_t)b * 144, &d, 2);
                std::memcpy(row + (size_t)b * 144 + 2, &dm, 2);
            }
        } else if (fmt == FMT_G_Q5_K) {
            for (int b = 0; b < K / 256; ++b) {
                uint16_t d = rng.nice_pos_fp16(0.0002f, 0.0010f);
                uint16_t dm = rng.nice_pos_fp16(0.0002f, 0.0010f);
                std::memcpy(row + (size_t)b * 176, &d, 2);
                std::memcpy(row + (size_t)b * 176 + 2, &dm, 2);
            }
        } else if (fmt == FMT_G_Q6_K) {
            for (int b = 0; b < K / 256; ++b) {
                uint16_t d = rng.nice_pos_fp16(0.00005f, 0.00020f);
                std::memcpy(row + (size_t)b * 210 + 208, &d, 2);
            }
        } else if (fmt == FMT_G_IQ2_XXS) {
            for (int b = 0; b < K / 256; ++b) {
                uint16_t d = rng.nice_pos_fp16(0.0008f, 0.0035f);
                std::memcpy(row + (size_t)b * 66, &d, 2);
            }
        } else if (fmt == FMT_G_IQ2_S) {
            for (int b = 0; b < K / 256; ++b) {
                uint16_t d = rng.nice_pos_fp16(0.0008f, 0.0035f);
                std::memcpy(row + (size_t)b * 82, &d, 2);
            }
        } else if (fmt == FMT_G_IQ3_XXS) {
            for (int b = 0; b < K / 256; ++b) {
                uint16_t d = rng.nice_pos_fp16(0.0004f, 0.0020f);
                std::memcpy(row + (size_t)b * 98, &d, 2);
            }
        } else if (fmt == FMT_G_IQ3_S) {
            for (int b = 0; b < K / 256; ++b) {
                uint16_t d = rng.nice_pos_fp16(0.0004f, 0.0018f);
                std::memcpy(row + (size_t)b * 110, &d, 2);
            }
        } else if (fmt == FMT_G_IQ4_XS) {
            for (int b = 0; b < K / 256; ++b) {
                uint16_t d = rng.nice_pos_fp16(0.00005f, 0.00025f);
                std::memcpy(row + (size_t)b * 136, &d, 2);
            }
        }
    }
}

void fill_random_x(std::vector<uint16_t>& xh, std::vector<float>& xf, int M, int K, uint64_t seed, float scale = 0.25f) {
    Rng rng(seed);
    xh.resize((size_t)M * K);
    xf.resize((size_t)M * K);
    for (size_t i = 0; i < (size_t)M * K; ++i) {
        const uint16_t h = gcpu::f32_to_fp16(rng.f32(-scale, scale));
        xh[i] = h;
        xf[i] = gcpu::fp16_to_f32(h);
    }
}

// Host FP64 reference GEMM: Y[M, N] = X[M, K] @ W[N, K]^T
void host_gemm_ref(int fmt, const uint8_t* W, const float* X, float* Y, int M, int N, int K) {
    const size_t rb = gguf_row_bytes(fmt, K);
    std::vector<float> wrow((size_t)K);
    for (int n = 0; n < N; ++n) {
        const uint8_t* rp = W + (size_t)n * rb;
        for (int k = 0; k < K; ++k) wrow[k] = host_decode_elem(fmt, rp, k);
        for (int m = 0; m < M; ++m) {
            double acc = 0.0;
            const float* xp = X + (size_t)m * K;
            for (int k = 0; k < K; ++k) acc += (double)xp[k] * (double)wrow[k];
            Y[(size_t)m * N + n] = (float)acc;
        }
    }
}

// Host Q8_1 quantized X reference (mirrors Hy4Q81 exact rounding so sdot4 integer path is verified to < 1e-4!).
void host_quantize_q8_1(const float* X, std::vector<float>& Xq_deq, int M, int K) {
    Xq_deq.resize((size_t)M * K);
    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < K / 32; ++b) {
            const float* xp = X + (size_t)m * K + b * 32;
            float amax = 0.f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(xp[i]));
            const float d = amax * (1.0f / 127.0f);
            const float d_h = gcpu::fp16_to_f32(gcpu::f32_to_fp16(d));
            const float inv = amax > 0.f ? (127.0f / amax) : 0.f;
            for (int i = 0; i < 32; ++i) {
                int q = (int)std::lrintf(xp[i] * inv);
                q = std::max(-127, std::min(127, q));
                Xq_deq[(size_t)m * K + b * 32 + i] = d_h * (float)q;
            }
        }
    }
}

template <typename Fn>
float bench_ms(hipStream_t s, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    HCK(hipStreamSynchronize(s));
    hipEvent_t e0, e1;
    HCK(hipEventCreate(&e0));
    HCK(hipEventCreate(&e1));
    HCK(hipEventRecord(e0, s));
    for (int i = 0; i < iters; ++i) fn();
    HCK(hipEventRecord(e1, s));
    HCK(hipEventSynchronize(e1));
    float ms = 0.f;
    HCK(hipEventElapsedTime(&ms, e0, e1));
    HCK(hipEventDestroy(e0));
    HCK(hipEventDestroy(e1));
    return ms / (float)iters;
}

// =================================================================================================
// Suite 1: Dense Pipelined BM=128xBN=128xBK=64 FP16 WMMA & RDNA4 INT8 WMMA
// =================================================================================================
bool run_suite1_dense_wmma128(hipStream_t s, gq::HipArch arch) {
    printf("\n=== Suite 1: Dense BM=128xBN=128xBK=64 WMMA + RDNA4 INT8 WMMA ===\n");
    bool ok = true;
    const int acc_fmts[] = {
        FMT_G_IQ2_XXS, FMT_G_IQ2_S, FMT_G_Q2_K, FMT_G_Q3_K, FMT_G_Q8_0, FMT_G_BF16,
        FMT_G_Q4_K, FMT_G_Q6_K, FMT_G_IQ3_XXS, FMT_G_IQ4_XS
    };

    // 1A. Accuracy check at standard + non-multiple edge shapes (M=137, N=300, K=1536)
    const int shapes[2][3] = { {256, 512, 1536}, {137, 300, 1536} };
    for (int sh = 0; sh < 2; ++sh) {
        const int M = shapes[sh][0], N = shapes[sh][1], K = shapes[sh][2];
        std::vector<uint16_t> hXh;
        std::vector<float> hXf, hRef((size_t)M * N), hGot((size_t)M * N);
        fill_random_x(hXh, hXf, M, K, 1001u + sh, 0.05f);

        __half* dX = nullptr;
        float* dY = nullptr;
        HCK(hipMalloc(&dX, (size_t)M * K * 2));
        HCK(hipMalloc(&dY, (size_t)M * N * 4));
        HCK(hipMemcpy(dX, hXh.data(), (size_t)M * K * 2, hipMemcpyHostToDevice));

        for (int fmt : acc_fmts) {
            if (sh == 1 && fmt != FMT_G_IQ2_XXS && fmt != FMT_G_IQ2_S && fmt != FMT_G_Q2_K && fmt != FMT_G_Q3_K && fmt != FMT_G_BF16)
                continue;
            std::vector<uint8_t> hW;
            fill_random_matrix(fmt, hW, N, K, 2000u + fmt * 31u + sh);
            host_gemm_ref(fmt, hW.data(), hXf.data(), hRef.data(), M, N, K);

            uint8_t* dW = nullptr;
            HCK(hipMalloc(&dW, hW.size()));
            HCK(hipMemcpy(dW, hW.data(), hW.size(), hipMemcpyHostToDevice));

            // FP16 WMMA (or RDNA2 sdot4)
            HCK(hipMemsetAsync(dY, 0, (size_t)M * N * 4, s));
            bool ran = w128::linear_wmma128_gguf(s, fmt, dW, N, K, dX, dY, M, 0);
            if (!ran && fmt == FMT_G_BF16 && arch == gq::HipArch::Rdna2) {
                HCK(hipFree(dW));
                continue;
            }
            HCK(hipMemcpyAsync(hGot.data(), dY, (size_t)M * N * 4, hipMemcpyDeviceToHost, s));
            HCK(hipStreamSynchronize(s));
            ErrStats e0 = compute_err(hGot.data(), hRef.data(), (size_t)M * N);
            const bool pass0 = (e0.nan_cnt == 0) && (e0.cos_sim >= 0.9999) &&
                               ((arch == gq::HipArch::Rdna2) ? (e0.cos_sim >= 0.9999) : (e0.max_abs < 1e-3));
            printf("  [Acc %3dx%3dx%4d] %-7s FP16-WMMA128: max_err=%.2e cos=%.7f rel=%.2e %s\n",
                   M, N, K, fmt_name(fmt), e0.max_abs, e0.cos_sim, e0.rel_l2, pass0 ? "PASS" : "FAIL");
            if (!pass0) ok = false;

            // RDNA4 INT8 WMMA (mode 1 = 1-term 383 TOPS, mode 2 = 2-term exact residual)
            if (arch == gq::HipArch::Rdna4 && w128::fmt_supports_i8_wmma128(fmt)) {
                HCK(hipMemsetAsync(dY, 0, (size_t)M * N * 4, s));
                w128::linear_wmma128_gguf(s, fmt, dW, N, K, dX, dY, M, 1);
                HCK(hipMemcpyAsync(hGot.data(), dY, (size_t)M * N * 4, hipMemcpyDeviceToHost, s));
                HCK(hipStreamSynchronize(s));
                ErrStats e1 = compute_err(hGot.data(), hRef.data(), (size_t)M * N);
                const bool pass1 = (e1.nan_cnt == 0) && (e1.cos_sim >= 0.9999);
                printf("  [Acc %3dx%3dx%4d] %-7s INT8-1T(383T): max_err=%.2e cos=%.7f rel=%.2e %s\n",
                       M, N, K, fmt_name(fmt), e1.max_abs, e1.cos_sim, e1.rel_l2, pass1 ? "PASS" : "FAIL");
                if (!pass1) ok = false;

                HCK(hipMemsetAsync(dY, 0, (size_t)M * N * 4, s));
                w128::linear_wmma128_gguf(s, fmt, dW, N, K, dX, dY, M, 2);
                HCK(hipMemcpyAsync(hGot.data(), dY, (size_t)M * N * 4, hipMemcpyDeviceToHost, s));
                HCK(hipStreamSynchronize(s));
                ErrStats e2 = compute_err(hGot.data(), hRef.data(), (size_t)M * N);
                const bool pass2 = (e2.nan_cnt == 0) && (e2.cos_sim >= 0.99999) && (e2.max_abs < 1e-3);
                printf("  [Acc %3dx%3dx%4d] %-7s INT8-2T(Exct): max_err=%.2e cos=%.7f rel=%.2e %s\n",
                       M, N, K, fmt_name(fmt), e2.max_abs, e2.cos_sim, e2.rel_l2, pass2 ? "PASS" : "FAIL");
                if (!pass2) ok = false;
            }
            HCK(hipFree(dW));
        }
        HCK(hipFree(dX));
        HCK(hipFree(dY));
    }

    // 1B. Benchmark at Hy4.1 prefill shape M=512, N=3072, K=3072 (and N=8192, K=3072)
    const int b_shapes[2][3] = { {512, 3072, 3072}, {512, 8192, 3072} };
    const int b_fmts[] = { FMT_G_IQ2_XXS, FMT_G_IQ2_S, FMT_G_Q2_K, FMT_G_Q3_K, FMT_G_Q8_0, FMT_G_BF16 };
    for (int sh = 0; sh < 2; ++sh) {
        const int M = b_shapes[sh][0], N = b_shapes[sh][1], K = b_shapes[sh][2];
        const double flops = 2.0 * (double)M * (double)N * (double)K;
        printf("  --- Dense Bench M=%d N=%d K=%d (%.2f GFLOPs) ---\n", M, N, K, flops * 1e-9);
        std::vector<uint16_t> hXh;
        std::vector<float> hXf;
        fill_random_x(hXh, hXf, M, K, 3333u + sh);
        __half* dX = nullptr;
        float* dY = nullptr;
        HCK(hipMalloc(&dX, (size_t)M * K * 2));
        HCK(hipMalloc(&dY, (size_t)M * N * 4));
        HCK(hipMemcpy(dX, hXh.data(), (size_t)M * K * 2, hipMemcpyHostToDevice));

        for (int fmt : b_fmts) {
            std::vector<uint8_t> hW;
            fill_random_matrix(fmt, hW, N, K, 4444u + fmt);
            uint8_t* dW = nullptr;
            HCK(hipMalloc(&dW, hW.size()));
            HCK(hipMemcpy(dW, hW.data(), hW.size(), hipMemcpyHostToDevice));

            const float ms_base = bench_ms(s, 3, 15, [&]() { gq::linear_h_gguf(s, fmt, dW, N, K, dX, dY, M); });
            const float ms_v2   = bench_ms(s, 3, 15, [&]() { w128::linear_wmma128_gguf(s, fmt, dW, N, K, dX, dY, M, 0); });
            if (arch == gq::HipArch::Rdna4 && w128::fmt_supports_i8_wmma128(fmt)) {
                const float ms_i8_1 = bench_ms(s, 3, 15, [&]() { w128::linear_wmma128_gguf(s, fmt, dW, N, K, dX, dY, M, 1); });
                const float ms_i8_2 = bench_ms(s, 3, 15, [&]() { w128::linear_wmma128_gguf(s, fmt, dW, N, K, dX, dY, M, 2); });
                printf("    %-7s: base(BM64)=%6.3f ms (%5.1f TF) | WMMA128-FP16=%6.3f ms (%5.1f TF, %.2fx) | INT8-1T=%6.3f ms (%5.1f TF, %.2fx) | INT8-2T=%6.3f ms (%5.1f TF, %.2fx)\n",
                       fmt_name(fmt),
                       ms_base, flops / (ms_base * 1e9),
                       ms_v2,   flops / (ms_v2   * 1e9), ms_base / ms_v2,
                       ms_i8_1, flops / (ms_i8_1 * 1e9), ms_base / ms_i8_1,
                       ms_i8_2, flops / (ms_i8_2 * 1e9), ms_base / ms_i8_2);
            } else {
                printf("    %-7s: base(BM64)=%6.3f ms (%5.1f TF) | WMMA128-FP16=%6.3f ms (%5.1f TF, %.2fx)\n",
                       fmt_name(fmt), ms_base, flops / (ms_base * 1e9), ms_v2, flops / (ms_v2 * 1e9), ms_base / ms_v2);
            }
            HCK(hipFree(dW));
        }
        HCK(hipFree(dX));
        HCK(hipFree(dY));
    }
    return ok;
}

// Helper: build a packed sec4 arena of n_exp experts with given (gate_fmt, up_fmt, dn_fmt) per expert.
struct MockMoeArena {
    std::vector<uint8_t> h_sec4;
    std::vector<ExpertDev> h_ex;
    uint8_t* d_sec4 = nullptr;
    ExpertDev* d_ex = nullptr;

    void build(int n_exp, const std::vector<int>& g_fmts, const std::vector<int>& u_fmts, const std::vector<int>& d_fmts, uint64_t seed) {
        destroy();
        h_ex.resize(MOE_E);
        std::memset(h_ex.data(), 0, sizeof(ExpertDev) * MOE_E);
        size_t total = 0;
        for (int e = 0; e < n_exp; ++e) {
            const size_t gb = (size_t)MOE_D * gguf_row_bytes(g_fmts[e], MOE_D);
            const size_t ub = (size_t)MOE_D * gguf_row_bytes(u_fmts[e], MOE_D);
            const size_t db = (size_t)MOE_D * gguf_row_bytes(d_fmts[e], MOE_D);
            total = (total + 63u) & ~63u;
            h_ex[e].body_off = total;
            h_ex[e].dn_off   = (uint32_t)(gb + ub);
            h_ex[e].gu_code  = (uint8_t)g_fmts[e];
            h_ex[e].dn_code  = (uint8_t)d_fmts[e];
            h_ex[e].pad      = 0;
            h_ex[e].up_code  = (u_fmts[e] == g_fmts[e]) ? 0 : (uint8_t)u_fmts[e];
            total += gb + ub + db;
        }
        for (int e = n_exp; e < MOE_E; ++e) h_ex[e].pad = 1;
        h_sec4.assign(total, 0);
        for (int e = 0; e < n_exp; ++e) {
            std::vector<uint8_t> wg, wu, wd;
            fill_random_matrix(g_fmts[e], wg, MOE_D, MOE_D, seed + (uint64_t)e * 97u + 1u);
            fill_random_matrix(u_fmts[e], wu, MOE_D, MOE_D, seed + (uint64_t)e * 97u + 2u);
            fill_random_matrix(d_fmts[e], wd, MOE_D, MOE_D, seed + (uint64_t)e * 97u + 3u);
            uint8_t* dst = h_sec4.data() + h_ex[e].body_off;
            std::memcpy(dst, wg.data(), wg.size());
            std::memcpy(dst + wg.size(), wu.data(), wu.size());
            std::memcpy(dst + h_ex[e].dn_off, wd.data(), wd.size());
        }
        HCK(hipMalloc(&d_sec4, h_sec4.size()));
        HCK(hipMalloc(&d_ex, sizeof(ExpertDev) * MOE_E));
        HCK(hipMemcpy(d_sec4, h_sec4.data(), h_sec4.size(), hipMemcpyHostToDevice));
        HCK(hipMemcpy(d_ex, h_ex.data(), sizeof(ExpertDev) * MOE_E, hipMemcpyHostToDevice));
    }

    void destroy() {
        if (d_sec4) { (void)hipFree(d_sec4); d_sec4 = nullptr; }
        if (d_ex)   { (void)hipFree(d_ex);   d_ex = nullptr; }
    }
    ~MockMoeArena() { destroy(); }
};

// =================================================================================================
// Suite 2: Grouped MoE BM=128xBN=128xBK=64 WMMA (Accuracy + Benchmark vs BM=32 Baseline)
// =================================================================================================
bool run_suite2_moe_wmma128(hipStream_t s, gq::HipArch arch) {
    printf("\n=== Suite 2: Grouped MoE BM=128xBN=128xBK=64 WMMA ===\n");
    bool ok = true;

    // 2A. Accuracy: 8 active experts (including mixed gate!=up!=dn), M=160 tokens x topk=16 -> ~320 pairs/expert!
    const int n_exp_acc = 8;
    const int M_acc = 160;
    const int P_acc = M_acc * MOE_TOPK;
    std::vector<int> gf = {FMT_G_IQ2_XXS, FMT_G_IQ2_S, FMT_G_Q2_K, FMT_G_Q3_K, FMT_G_Q8_0, FMT_G_Q2_K, FMT_G_IQ2_S, FMT_G_Q3_K};
    std::vector<int> uf = {FMT_G_IQ2_XXS, FMT_G_IQ2_S, FMT_G_Q2_K, FMT_G_Q3_K, FMT_G_Q8_0, FMT_G_IQ2_S, FMT_G_Q3_K, FMT_G_IQ2_XXS};
    std::vector<int> df = {FMT_G_IQ2_XXS, FMT_G_IQ2_S, FMT_G_Q2_K, FMT_G_Q3_K, FMT_G_Q8_0, FMT_G_IQ2_XXS, FMT_G_Q2_K, FMT_G_Q8_0};
    MockMoeArena arena;
    arena.build(n_exp_acc, gf, uf, df, 5555u);

    std::vector<uint16_t> hZh;
    std::vector<float> hZf;
    fill_random_x(hZh, hZf, M_acc, MOE_D, 5556u, 0.20f);
    std::vector<int32_t> hIdx(P_acc);
    std::vector<float> hW(P_acc);
    Rng rng(5557u);
    for (int t = 0; t < M_acc; ++t) {
        for (int k = 0; k < MOE_TOPK; ++k) {
            // Map all 16 slots across 8 experts (2 slots per expert -> 320 pairs/expert, exercising multi-tile wl128!)
            hIdx[t * MOE_TOPK + k] = (t + k) % n_exp_acc;
            hW[t * MOE_TOPK + k] = rng.f32(0.03f, 0.12f);
        }
    }

    __half *dZ = nullptr, *dH2_ref = nullptr, *dH2_v2 = nullptr;
    float *dTopW = nullptr, *dY_ref = nullptr, *dY_v2 = nullptr;
    int32_t* dIdx = nullptr;
    int *dCnt = nullptr, *dOff = nullptr, *dPairs = nullptr, *dAct = nullptr, *dNact = nullptr;
    int *dWl16 = nullptr, *dWl32 = nullptr, *dWl64 = nullptr, *dWl128e = nullptr, *dWl128t = nullptr, *dWcnt = nullptr;
    HCK(hipMalloc(&dZ, (size_t)M_acc * MOE_D * 2));
    HCK(hipMalloc(&dH2_ref, (size_t)P_acc * MOE_D * 2));
    HCK(hipMalloc(&dH2_v2,  (size_t)P_acc * MOE_D * 2));
    HCK(hipMalloc(&dY_ref,  (size_t)P_acc * MOE_D * 4));
    HCK(hipMalloc(&dY_v2,   (size_t)P_acc * MOE_D * 4));
    HCK(hipMalloc(&dTopW,   (size_t)P_acc * 4));
    HCK(hipMalloc(&dIdx,    (size_t)P_acc * 4));
    HCK(hipMalloc(&dCnt, MOE_E * 4)); HCK(hipMalloc(&dOff, (MOE_E + 1) * 4));
    HCK(hipMalloc(&dPairs, (size_t)P_acc * 4));
    HCK(hipMalloc(&dAct, MOE_E * 4)); HCK(hipMalloc(&dNact, 4));
    HCK(hipMalloc(&dWl16, MOE_E * 4)); HCK(hipMalloc(&dWl32, MOE_E * 4)); HCK(hipMalloc(&dWl64, MOE_E * 4));
    HCK(hipMalloc(&dWl128e, (size_t)(P_acc + MOE_E) * 4)); HCK(hipMalloc(&dWl128t, (size_t)(P_acc + MOE_E) * 4));
    HCK(hipMalloc(&dWcnt, 4 * 4));
    HCK(hipMemcpy(dZ, hZh.data(), (size_t)M_acc * MOE_D * 2, hipMemcpyHostToDevice));
    HCK(hipMemcpy(dTopW, hW.data(), (size_t)P_acc * 4, hipMemcpyHostToDevice));
    HCK(hipMemcpy(dIdx, hIdx.data(), (size_t)P_acc * 4, hipMemcpyHostToDevice));

    hipLaunchKernelGGL(skd::k_moe_route, dim3(1), dim3(512), 0, s,
                       arena.d_ex, dIdx, P_acc, dCnt, dOff, dPairs, dAct, dNact, dWcnt, dWl16, dWl32, dWl64, dWl128e, dWl128t);
    int hWcnt[4] = {}, hNact = 0;
    HCK(hipMemcpyAsync(hWcnt, dWcnt, 16, hipMemcpyDeviceToHost, s));
    HCK(hipMemcpyAsync(&hNact, dNact, 4, hipMemcpyDeviceToHost, s));
    HCK(hipStreamSynchronize(s));

    // Baseline BM=32 WMMA (or fdot2 on RDNA2) across all active experts
    HCK(hipMemsetAsync(dY_ref, 0, (size_t)P_acc * MOE_D * 4, s));
    HCK(hipMemsetAsync(dY_v2,  0, (size_t)P_acc * MOE_D * 4, s));
    // Both BM=32 baselines use one entry per active expert. No 128-row tile offsets (wl_ty).
    const int max_m32 = (320 + 31) / 32;
    auto launch_base_moe = [&](hipStream_t st) {
        dim3 g_base(MOE_D / 64, hNact, max_m32);
        if (arch == gq::HipArch::Rdna4) {
            hipLaunchKernelGGL((gq::k_moe_gguf_pf_wmma_g12<true>),  g_base, dim3(256), 0, st, arena.d_sec4, (const uint8_t*)arena.d_ex, dZ,      dTopW, dCnt, dOff, dPairs, dAct, nullptr, dNact, dH2_ref, dY_ref);
            hipLaunchKernelGGL((gq::k_moe_gguf_pf_wmma_g12<false>), g_base, dim3(256), 0, st, arena.d_sec4, (const uint8_t*)arena.d_ex, dH2_ref, dTopW, dCnt, dOff, dPairs, dAct, nullptr, dNact, dH2_ref, dY_ref);
        } else if (arch == gq::HipArch::Rdna3) {
            hipLaunchKernelGGL((gq::k_moe_gguf_pf_wmma_g11_rdna3<true>),  g_base, dim3(256), 0, st, arena.d_sec4, (const uint8_t*)arena.d_ex, dZ,      dTopW, dCnt, dOff, dPairs, dAct, nullptr, dNact, dH2_ref, dY_ref);
            hipLaunchKernelGGL((gq::k_moe_gguf_pf_wmma_g11_rdna3<false>), g_base, dim3(256), 0, st, arena.d_sec4, (const uint8_t*)arena.d_ex, dH2_ref, dTopW, dCnt, dOff, dPairs, dAct, nullptr, dNact, dH2_ref, dY_ref);
        } else if (arch == gq::HipArch::Rdna35) {
            hipLaunchKernelGGL((gq::k_moe_gguf_pf_wmma_g11_rdna35<true>),  g_base, dim3(256), 0, st, arena.d_sec4, (const uint8_t*)arena.d_ex, dZ,      dTopW, dCnt, dOff, dPairs, dAct, nullptr, dNact, dH2_ref, dY_ref);
            hipLaunchKernelGGL((gq::k_moe_gguf_pf_wmma_g11_rdna35<false>), g_base, dim3(256), 0, st, arena.d_sec4, (const uint8_t*)arena.d_ex, dH2_ref, dTopW, dCnt, dOff, dPairs, dAct, nullptr, dNact, dH2_ref, dY_ref);
        } else {
            hipLaunchKernelGGL((gq::k_moe_gguf_pf_fdot2<true>),  g_base, dim3(256), 0, st, arena.d_sec4, (const uint8_t*)arena.d_ex, dZ,      dTopW, dCnt, dOff, dPairs, dAct, nullptr, dNact, dH2_ref, dY_ref);
            hipLaunchKernelGGL((gq::k_moe_gguf_pf_fdot2<false>), g_base, dim3(256), 0, st, arena.d_sec4, (const uint8_t*)arena.d_ex, dH2_ref, dTopW, dCnt, dOff, dPairs, dAct, nullptr, dNact, dH2_ref, dY_ref);
        }
    };
    launch_base_moe(s);

    // New v2 BM=128 MoE across wl128 bucket
    w128::moe_pf_wmma128_bucket(s, arena.d_sec4, arena.d_ex, dZ, dTopW, dCnt, dOff, dPairs, dWl128e, dWl128t, dWcnt + 3, hWcnt[3], dH2_v2, dY_v2);

    std::vector<float> hYref((size_t)P_acc * MOE_D), hYv2((size_t)P_acc * MOE_D);
    HCK(hipMemcpyAsync(hYref.data(), dY_ref, (size_t)P_acc * MOE_D * 4, hipMemcpyDeviceToHost, s));
    HCK(hipMemcpyAsync(hYv2.data(),  dY_v2,  (size_t)P_acc * MOE_D * 4, hipMemcpyDeviceToHost, s));
    HCK(hipStreamSynchronize(s));
    ErrStats em = compute_err(hYv2.data(), hYref.data(), (size_t)P_acc * MOE_D);
    const bool pass_moe = (em.nan_cnt == 0) && (em.cos_sim >= 0.9999) &&
                          ((arch == gq::HipArch::Rdna2) ? (em.cos_sim >= 0.9999) : (em.max_abs < 1e-3));
    printf("  [Acc Grouped MoE 8-exp (incl. mixed G!=U!=D), wl128=%d tiles] max_err=%.2e cos=%.7f rel=%.2e %s\n",
           hWcnt[3], em.max_abs, em.cos_sim, em.rel_l2, pass_moe ? "PASS" : "FAIL");
    if (!pass_moe) ok = false;

    HCK(hipFree(dZ)); HCK(hipFree(dH2_ref)); HCK(hipFree(dH2_v2));
    HCK(hipFree(dY_ref)); HCK(hipFree(dY_v2)); HCK(hipFree(dTopW)); HCK(hipFree(dIdx));
    HCK(hipFree(dCnt)); HCK(hipFree(dOff)); HCK(hipFree(dPairs)); HCK(hipFree(dAct)); HCK(hipFree(dNact));
    HCK(hipFree(dWl16)); HCK(hipFree(dWl32)); HCK(hipFree(dWl64)); HCK(hipFree(dWl128e)); HCK(hipFree(dWl128t)); HCK(hipFree(dWcnt));

    // 2B. Benchmark across all 4 GSQ-RCO quants (realistic heavy prefill: 128 active experts x 128 tokens/expert = 16,384 pairs = M=1024 tokens!)
    printf("  --- Grouped MoE Prefill Bench (M=1024 tok -> 16,384 pairs across 128 hot experts, 128 tok/exp) ---\n");
    const int n_exp_b = 128, M_b = 1024, P_b = M_b * MOE_TOPK;  // 16,384 pairs -> 128 pairs per expert
    const int b_fmts[] = { FMT_G_IQ2_XXS, FMT_G_IQ2_S, FMT_G_Q2_K, FMT_G_Q3_K };
    std::vector<uint16_t> hZb; std::vector<float> hZbf;
    fill_random_x(hZb, hZbf, M_b, MOE_D, 6001u, 0.2f);
    std::vector<int32_t> hIdxB(P_b);
    std::vector<float> hWB(P_b, 0.0625f);
    for (int t = 0; t < M_b; ++t)
        for (int k = 0; k < MOE_TOPK; ++k) hIdxB[t * MOE_TOPK + k] = (t * MOE_TOPK + k) % n_exp_b;

    HCK(hipMalloc(&dZ, (size_t)M_b * MOE_D * 2));
    HCK(hipMalloc(&dH2_ref, (size_t)P_b * MOE_D * 2));
    HCK(hipMalloc(&dY_ref,  (size_t)P_b * MOE_D * 4));
    HCK(hipMalloc(&dTopW,   (size_t)P_b * 4));
    HCK(hipMalloc(&dIdx,    (size_t)P_b * 4));
    HCK(hipMalloc(&dCnt, MOE_E * 4)); HCK(hipMalloc(&dOff, (MOE_E + 1) * 4));
    HCK(hipMalloc(&dPairs, (size_t)P_b * 4));
    HCK(hipMalloc(&dAct, MOE_E * 4)); HCK(hipMalloc(&dNact, 4));
    HCK(hipMalloc(&dWl16, MOE_E * 4)); HCK(hipMalloc(&dWl32, MOE_E * 4)); HCK(hipMalloc(&dWl64, MOE_E * 4));
    HCK(hipMalloc(&dWl128e, (size_t)(P_b + MOE_E) * 4)); HCK(hipMalloc(&dWl128t, (size_t)(P_b + MOE_E) * 4));
    HCK(hipMalloc(&dWcnt, 16));
    HCK(hipMemcpy(dZ, hZb.data(), (size_t)M_b * MOE_D * 2, hipMemcpyHostToDevice));
    HCK(hipMemcpy(dTopW, hWB.data(), (size_t)P_b * 4, hipMemcpyHostToDevice));
    HCK(hipMemcpy(dIdx, hIdxB.data(), (size_t)P_b * 4, hipMemcpyHostToDevice));

    // 3 GEMMs per pair (gate + up + down), each 2*1536*1536 FLOPs
    const double moe_flops = 3.0 * 2.0 * (double)P_b * (double)MOE_D * (double)MOE_D;
    for (int fmt : b_fmts) {
        std::vector<int> vf(n_exp_b, fmt);
        MockMoeArena ba;
        ba.build(n_exp_b, vf, vf, vf, 6100u + fmt);
        hipLaunchKernelGGL(skd::k_moe_route, dim3(1), dim3(512), 0, s,
                           ba.d_ex, dIdx, P_b, dCnt, dOff, dPairs, dAct, dNact, dWcnt, dWl16, dWl32, dWl64, dWl128e, dWl128t);
        HCK(hipMemcpyAsync(hWcnt, dWcnt, 16, hipMemcpyDeviceToHost, s));
        HCK(hipMemcpyAsync(&hNact, dNact, 4, hipMemcpyDeviceToHost, s));
        HCK(hipStreamSynchronize(s));

        const dim3 g32(MOE_D / 64, hNact, 4);  // 128/32 = 4 M-tiles
        const float ms_base = bench_ms(s, 2, 10, [&]() {
            if (arch == gq::HipArch::Rdna4) {
                hipLaunchKernelGGL((gq::k_moe_gguf_pf_wmma_g12<true>),  g32, dim3(256), 0, s, ba.d_sec4, (const uint8_t*)ba.d_ex, dZ,      dTopW, dCnt, dOff, dPairs, dAct, nullptr, dNact, dH2_ref, dY_ref);
                hipLaunchKernelGGL((gq::k_moe_gguf_pf_wmma_g12<false>), g32, dim3(256), 0, s, ba.d_sec4, (const uint8_t*)ba.d_ex, dH2_ref, dTopW, dCnt, dOff, dPairs, dAct, nullptr, dNact, dH2_ref, dY_ref);
            } else if (arch == gq::HipArch::Rdna3) {
                hipLaunchKernelGGL((gq::k_moe_gguf_pf_wmma_g11_rdna3<true>),  g32, dim3(256), 0, s, ba.d_sec4, (const uint8_t*)ba.d_ex, dZ,      dTopW, dCnt, dOff, dPairs, dAct, nullptr, dNact, dH2_ref, dY_ref);
                hipLaunchKernelGGL((gq::k_moe_gguf_pf_wmma_g11_rdna3<false>), g32, dim3(256), 0, s, ba.d_sec4, (const uint8_t*)ba.d_ex, dH2_ref, dTopW, dCnt, dOff, dPairs, dAct, nullptr, dNact, dH2_ref, dY_ref);
            } else if (arch == gq::HipArch::Rdna35) {
                hipLaunchKernelGGL((gq::k_moe_gguf_pf_wmma_g11_rdna35<true>),  g32, dim3(256), 0, s, ba.d_sec4, (const uint8_t*)ba.d_ex, dZ,      dTopW, dCnt, dOff, dPairs, dAct, nullptr, dNact, dH2_ref, dY_ref);
                hipLaunchKernelGGL((gq::k_moe_gguf_pf_wmma_g11_rdna35<false>), g32, dim3(256), 0, s, ba.d_sec4, (const uint8_t*)ba.d_ex, dH2_ref, dTopW, dCnt, dOff, dPairs, dAct, nullptr, dNact, dH2_ref, dY_ref);
            } else {
                hipLaunchKernelGGL((gq::k_moe_gguf_pf_fdot2<true>),  g32, dim3(256), 0, s, ba.d_sec4, (const uint8_t*)ba.d_ex, dZ,      dTopW, dCnt, dOff, dPairs, dAct, nullptr, dNact, dH2_ref, dY_ref);
                hipLaunchKernelGGL((gq::k_moe_gguf_pf_fdot2<false>), g32, dim3(256), 0, s, ba.d_sec4, (const uint8_t*)ba.d_ex, dH2_ref, dTopW, dCnt, dOff, dPairs, dAct, nullptr, dNact, dH2_ref, dY_ref);
            }
        });
        const float ms_v2 = bench_ms(s, 2, 10, [&]() {
            w128::moe_pf_wmma128_bucket(s, ba.d_sec4, ba.d_ex, dZ, dTopW, dCnt, dOff, dPairs, dWl128e, dWl128t, dWcnt + 3, hWcnt[3], dH2_ref, dY_ref);
        });
        printf("    %-7s: base(BM32)=%6.3f ms (%5.1f TF) | WMMA128-MoE=%6.3f ms (%5.1f TF, %.2fx)\n",
               fmt_name(fmt), ms_base, moe_flops / (ms_base * 1e9), ms_v2, moe_flops / (ms_v2 * 1e9), ms_base / ms_v2);
    }

    HCK(hipFree(dZ)); HCK(hipFree(dH2_ref)); HCK(hipFree(dY_ref)); HCK(hipFree(dTopW)); HCK(hipFree(dIdx));
    HCK(hipFree(dCnt)); HCK(hipFree(dOff)); HCK(hipFree(dPairs)); HCK(hipFree(dAct)); HCK(hipFree(dNact));
    HCK(hipFree(dWl16)); HCK(hipFree(dWl32)); HCK(hipFree(dWl64)); HCK(hipFree(dWl128e)); HCK(hipFree(dWl128t)); HCK(hipFree(dWcnt));
    return ok;
}

// =================================================================================================
// Suite 3: sdot4 Q8_1 Decode + K-Split + LinMulti + GPU-Sorted Deduplicated W=8 Verify MoE + Zipf
// =================================================================================================
bool run_suite3_sdot4_verify(hipStream_t s) {
    printf("\n=== Suite 3: sdot4 Q8_1 Decode + K-Split + LinMulti + Dedup W=8 Verify MoE ===\n");
    bool ok = true;

    // 3A. Dense sdot4 GEMV (M=1, M=4, M=8) across IQ2_XXS, IQ2_S, Q2_K, Q3_K, Q8_0, BF16
    const int fmts[] = { FMT_G_IQ2_XXS, FMT_G_IQ2_S, FMT_G_Q2_K, FMT_G_Q3_K, FMT_G_Q8_0, FMT_G_BF16 };
    const int N = 3072, K = 3072;
    const int Ms[] = { 1, 8 };
    for (int M : Ms) {
        std::vector<uint16_t> hXh;
        std::vector<float> hXf, hXqDeq, hRef((size_t)M * N), hRefQ((size_t)M * N), hGot((size_t)M * N);
        fill_random_x(hXh, hXf, M, K, 7000u + M, 0.25f);
        host_quantize_q8_1(hXf.data(), hXqDeq, M, K);

        __half* dX = nullptr;
        sd4::Hy4Q81* dXq = nullptr;
        float* dY = nullptr;
        HCK(hipMalloc(&dX, (size_t)M * K * 2));
        HCK(hipMalloc(&dXq, (size_t)M * (K / 32) * sizeof(sd4::Hy4Q81)));
        HCK(hipMalloc(&dY, (size_t)M * N * 4));
        HCK(hipMemcpy(dX, hXh.data(), (size_t)M * K * 2, hipMemcpyHostToDevice));
        sd4::quantize_q8_1(s, dX, dXq, K, M);

        printf("  --- Dense GEMV M=%d N=%d K=%d ---\n", M, N, K);
        for (int fmt : fmts) {
            std::vector<uint8_t> hW;
            fill_random_matrix(fmt, hW, N, K, 7100u + fmt + M * 13);
            host_gemm_ref(fmt, hW.data(), hXf.data(), hRef.data(), M, N, K);
            if (fmt != FMT_G_BF16) host_gemm_ref(fmt, hW.data(), hXqDeq.data(), hRefQ.data(), M, N, K);
            else hRefQ = hRef;

            uint8_t* dW = nullptr;
            HCK(hipMalloc(&dW, hW.size()));
            HCK(hipMemcpy(dW, hW.data(), hW.size(), hipMemcpyHostToDevice));

            HCK(hipMemsetAsync(dY, 0, (size_t)M * N * 4, s));
            sd4::linear_sdot4_gguf(s, fmt, dW, N, K, dXq, dX, dY, M);
            HCK(hipMemcpyAsync(hGot.data(), dY, (size_t)M * N * 4, hipMemcpyDeviceToHost, s));
            HCK(hipStreamSynchronize(s));
            ErrStats eq = compute_err(hGot.data(), hRefQ.data(), (size_t)M * N);
            ErrStats ef = compute_err(hGot.data(), hRef.data(),  (size_t)M * N);
            const bool pass = (eq.nan_cnt == 0) && (eq.max_abs < 1e-3) && (ef.cos_sim >= 0.9999);
            if (!pass) ok = false;

            const float ms_base = bench_ms(s, 3, 25, [&]() { gq::linear_h_gguf(s, fmt, dW, N, K, dX, dY, M); });
            const float ms_s4   = bench_ms(s, 3, 25, [&]() {
                sd4::linear_sdot4_gguf(s, fmt, dW, N, K, dXq, dX, dY, M);
            });
            const double bw_gb = ((double)hW.size() + (double)M * K * 2.0) / (ms_s4 * 1e6);
            printf("    %-7s: max_q8=%.2e cos_fp64=%.6f %s | base=%.3f ms | sdot4(reuse-Xq)=%.3f ms (%.0f GB/s, %.2fx)\n",
                   fmt_name(fmt), eq.max_abs, ef.cos_sim, pass ? "PASS" : "FAIL", ms_base, ms_s4, bw_gb, ms_base / ms_s4);
            HCK(hipFree(dW));
        }
        HCK(hipFree(dX)); HCK(hipFree(dXq)); HCK(hipFree(dY));
    }

    // 3B. Small-N K-Split (N=16, K=3072, M=1 & M=8)
    {
        const int Ns = 16, Ks = 3072, Ms_k = 8;
        std::vector<uint16_t> hXh; std::vector<float> hXf, hXqDeq, hRefQ(Ms_k * Ns), hRef(Ms_k * Ns), hGot(Ms_k * Ns);
        fill_random_x(hXh, hXf, Ms_k, Ks, 7401u, 0.25f);
        host_quantize_q8_1(hXf.data(), hXqDeq, Ms_k, Ks);
        std::vector<uint8_t> hW;
        fill_random_matrix(FMT_G_Q8_0, hW, Ns, Ks, 7402u);
        host_gemm_ref(FMT_G_Q8_0, hW.data(), hXf.data(), hRef.data(), Ms_k, Ns, Ks);
        host_gemm_ref(FMT_G_Q8_0, hW.data(), hXqDeq.data(), hRefQ.data(), Ms_k, Ns, Ks);

        __half* dX = nullptr; sd4::Hy4Q81* dXq = nullptr; uint8_t* dW = nullptr; float* dY = nullptr;
        HCK(hipMalloc(&dX, Ms_k * Ks * 2)); HCK(hipMalloc(&dXq, Ms_k * (Ks / 32) * sizeof(sd4::Hy4Q81)));
        HCK(hipMalloc(&dW, hW.size())); HCK(hipMalloc(&dY, Ms_k * Ns * 4));
        HCK(hipMemcpy(dX, hXh.data(), Ms_k * Ks * 2, hipMemcpyHostToDevice));
        HCK(hipMemcpy(dW, hW.data(), hW.size(), hipMemcpyHostToDevice));
        sd4::quantize_q8_1(s, dX, dXq, Ks, Ms_k);
        sd4::linear_sdot4_gguf(s, FMT_G_Q8_0, dW, Ns, Ks, dXq, dX, dY, Ms_k);
        HCK(hipMemcpyAsync(hGot.data(), dY, Ms_k * Ns * 4, hipMemcpyDeviceToHost, s));
        HCK(hipStreamSynchronize(s));
        ErrStats eq = compute_err(hGot.data(), hRefQ.data(), Ms_k * Ns);
        ErrStats ef = compute_err(hGot.data(), hRef.data(),  Ms_k * Ns);
        const bool pass = (eq.nan_cnt == 0) && (eq.max_abs < 1e-3) && (ef.cos_sim >= 0.9999);
        if (!pass) ok = false;
        const float ms_base = bench_ms(s, 5, 50, [&]() { gq::linear_h_gguf(s, FMT_G_Q8_0, dW, Ns, Ks, dX, dY, Ms_k); });
        const float ms_ks   = bench_ms(s, 5, 50, [&]() { sd4::linear_sdot4_gguf(s, FMT_G_Q8_0, dW, Ns, Ks, dXq, dX, dY, Ms_k); });
        printf("  [Small-N K-Split M=8 N=16 K=3072 Q8_0] max_q8=%.2e cos=%.6f %s | base=%.4f ms | ksplit=%.4f ms (%.2fx)\n",
               eq.max_abs, ef.cos_sim, pass ? "PASS" : "FAIL", ms_base, ms_ks, ms_base / ms_ks);
        HCK(hipFree(dX)); HCK(hipFree(dXq)); HCK(hipFree(dW)); HCK(hipFree(dY));
    }

    // 3C. LinMultiGgufPlan (3 fused projections: q_a 1024 Q3_K + kv_a 576 Q8_0 + gate 1024 IQ2_S, K=3072, M=8)
    {
        const int M = 8, Km = 3072;
        const int jN[3]   = { 1024, 576, 1024 };
        const int jFmt[3] = { FMT_G_Q3_K, FMT_G_Q8_0, FMT_G_IQ2_S };
        std::vector<uint16_t> hXh; std::vector<float> hXf, hXqDeq;
        fill_random_x(hXh, hXf, M, Km, 7501u, 0.25f);
        host_quantize_q8_1(hXf.data(), hXqDeq, M, Km);
        __half* dX = nullptr; sd4::Hy4Q81* dXq = nullptr;
        HCK(hipMalloc(&dX, M * Km * 2)); HCK(hipMalloc(&dXq, M * (Km / 32) * sizeof(sd4::Hy4Q81)));
        HCK(hipMemcpy(dX, hXh.data(), M * Km * 2, hipMemcpyHostToDevice));
        sd4::quantize_q8_1(s, dX, dXq, Km, M);

        uint8_t* dW[3] = {}; float* dY[3] = {};
        std::vector<float> hRefQ[3], hRef[3], hGot[3];
        sd4::LinMultiGgufPlan plan{};
        plan.K = Km;
        plan.n_jobs = 3;
        int cur_blk = 0;
        for (int j = 0; j < 3; ++j) {
            std::vector<uint8_t> hw;
            fill_random_matrix(jFmt[j], hw, jN[j], Km, 7510u + j);
            hRefQ[j].resize(M * jN[j]); hRef[j].resize(M * jN[j]); hGot[j].resize(M * jN[j]);
            host_gemm_ref(jFmt[j], hw.data(), hXf.data(), hRef[j].data(), M, jN[j], Km);
            host_gemm_ref(jFmt[j], hw.data(), hXqDeq.data(), hRefQ[j].data(), M, jN[j], Km);
            HCK(hipMalloc(&dW[j], hw.size())); HCK(hipMalloc(&dY[j], M * jN[j] * 4));
            HCK(hipMemcpy(dW[j], hw.data(), hw.size(), hipMemcpyHostToDevice));
            plan.jobs[j] = { dW[j], dY[j], jN[j], jFmt[j], cur_blk };
            cur_blk += (jN[j] + 7) / 8;
        }
        plan.total_blocks = cur_blk;

        sd4::launch_linmulti_sdot4(s, plan, dXq, M);
        bool pass_lm = true;
        double max_q8 = 0.0, min_cos = 1.0;
        for (int j = 0; j < 3; ++j) {
            HCK(hipMemcpyAsync(hGot[j].data(), dY[j], M * jN[j] * 4, hipMemcpyDeviceToHost, s));
            HCK(hipStreamSynchronize(s));
            ErrStats eq = compute_err(hGot[j].data(), hRefQ[j].data(), M * jN[j]);
            ErrStats ef = compute_err(hGot[j].data(), hRef[j].data(),  M * jN[j]);
            max_q8 = std::max(max_q8, eq.max_abs);
            min_cos = std::min(min_cos, ef.cos_sim);
            if (eq.nan_cnt != 0 || eq.max_abs >= 1e-3 || ef.cos_sim < 0.9999) pass_lm = false;
        }
        if (!pass_lm) ok = false;
        const float ms_sep = bench_ms(s, 3, 25, [&]() {
            for (int j = 0; j < 3; ++j) sd4::linear_sdot4_gguf(s, jFmt[j], dW[j], jN[j], Km, dXq, dX, dY[j], M);
        });
        const float ms_lm  = bench_ms(s, 3, 25, [&]() { sd4::launch_linmulti_sdot4(s, plan, dXq, M); });
        printf("  [LinMulti 3-proj fused M=8 K=3072] max_q8=%.2e min_cos=%.6f %s | 3-sep=%.4f ms | fused=%.4f ms (%.2fx)\n",
               max_q8, min_cos, pass_lm ? "PASS" : "FAIL", ms_sep, ms_lm, ms_sep / ms_lm);
        for (int j = 0; j < 3; ++j) { HCK(hipFree(dW[j])); HCK(hipFree(dY[j])); }
        HCK(hipFree(dX)); HCK(hipFree(dXq));
    }

    // 3D. Deduplicated W=8 Verify MoE (including mixed gate!=up!=dn AND pad!=0 CPU-miss filtering!)
    {
        const int M = 8, P = M * MOE_TOPK;  // 128 pairs
        const int n_res_exp = 96;           // resident experts 0..95; experts 96..103 marked pad=1 (CPU misses!)
        std::vector<int> gf(n_res_exp), uf(n_res_exp), df(n_res_exp);
        const int cycle[4] = { FMT_G_IQ2_XXS, FMT_G_IQ2_S, FMT_G_Q2_K, FMT_G_Q3_K };
        for (int e = 0; e < n_res_exp; ++e) {
            gf[e] = cycle[e & 3];
            uf[e] = (e % 7 == 0) ? cycle[(e + 1) & 3] : gf[e];
            df[e] = (e % 5 == 0) ? cycle[(e + 2) & 3] : gf[e];
        }
        MockMoeArena arena;
        arena.build(n_res_exp, gf, uf, df, 8000u);

        std::vector<uint16_t> hZh; std::vector<float> hZf;
        fill_random_x(hZh, hZf, M, MOE_D, 8001u, 0.22f);

        // Realistic Zipf W=8 verify routing: ~40 solo experts + ~24 colliding multi experts + 6 CPU-miss pairs!
        std::vector<int32_t> hIdx(P);
        std::vector<float> hTopW(P);
        Rng rng(8002u);
        int expected_misses = 0;
        for (int t = 0; t < M; ++t) {
            for (int k = 0; k < MOE_TOPK; ++k) {
                int e;
                if (k < 6)       e = k * 2 + (t & 1);                 // hot colliding experts 0..11
                else if (k < 10) e = 12 + ((t + k) % 12);             // warm colliding experts 12..23
                else if (k == 15 && t < 6) { e = n_res_exp + t; ++expected_misses; }  // CPU miss (pad==1)!
                else             e = 24 + ((t * 7 + k * 3) % (n_res_exp - 24));       // mostly solo tail
                hIdx[t * MOE_TOPK + k] = e;
                hTopW[t * MOE_TOPK + k] = rng.f32(0.03f, 0.12f);
            }
        }

        __half *dZ = nullptr, *dH2_b = nullptr;
        float *dTopW = nullptr, *dY_b = nullptr, *dZout_b = nullptr, *dZout_v2 = nullptr;
        int32_t* dIdx = nullptr;
        int *dCnt = nullptr, *dOff = nullptr, *dPairs = nullptr, *dAct = nullptr, *dNact = nullptr;
        int *dWl16 = nullptr, *dWl32 = nullptr, *dWl64 = nullptr, *dWl128e = nullptr, *dWl128t = nullptr, *dWcnt = nullptr;
        HCK(hipMalloc(&dZ, M * MOE_D * 2)); HCK(hipMalloc(&dH2_b, P * MOE_D * 2));
        HCK(hipMalloc(&dY_b, P * MOE_D * 4)); HCK(hipMalloc(&dZout_b, M * MOE_D * 4)); HCK(hipMalloc(&dZout_v2, M * MOE_D * 4));
        HCK(hipMalloc(&dTopW, P * 4)); HCK(hipMalloc(&dIdx, P * 4));
        HCK(hipMalloc(&dCnt, MOE_E * 4)); HCK(hipMalloc(&dOff, (MOE_E + 1) * 4)); HCK(hipMalloc(&dPairs, P * 4));
        HCK(hipMalloc(&dAct, MOE_E * 4)); HCK(hipMalloc(&dNact, 4));
        HCK(hipMalloc(&dWl16, MOE_E * 4)); HCK(hipMalloc(&dWl32, MOE_E * 4)); HCK(hipMalloc(&dWl64, MOE_E * 4));
        HCK(hipMalloc(&dWl128e, (P + MOE_E) * 4)); HCK(hipMalloc(&dWl128t, (P + MOE_E) * 4)); HCK(hipMalloc(&dWcnt, 16));
        HCK(hipMemcpy(dZ, hZh.data(), M * MOE_D * 2, hipMemcpyHostToDevice));
        HCK(hipMemcpy(dTopW, hTopW.data(), P * 4, hipMemcpyHostToDevice));
        HCK(hipMemcpy(dIdx, hIdx.data(), P * 4, hipMemcpyHostToDevice));

        // Baseline: k_moe_route + k_moe_gu_gguf_dec<8> + k_moe_dn_gguf_dec<8> + k_moe_reduce_dedup
        hipLaunchKernelGGL(skd::k_moe_route, dim3(1), dim3(512), 0, s,
                           arena.d_ex, dIdx, P, dCnt, dOff, dPairs, dAct, dNact, dWcnt, dWl16, dWl32, dWl64, dWl128e, dWl128t);
        int hNact = 0;
        HCK(hipMemcpyAsync(&hNact, dNact, 4, hipMemcpyDeviceToHost, s));
        HCK(hipStreamSynchronize(s));

        auto run_base_verify = [&]() {
            hipLaunchKernelGGL(skd::k_moe_route, dim3(1), dim3(512), 0, s,
                               arena.d_ex, dIdx, P, dCnt, dOff, dPairs, dAct, dNact, dWcnt, dWl16, dWl32, dWl64, dWl128e, dWl128t);
            hipLaunchKernelGGL((gq::k_moe_gu_gguf_dec<8>), dim3(MOE_D / 8, P), dim3(256), 0, s,
                               arena.d_sec4, (const uint8_t*)arena.d_ex, dZ, dCnt, dOff, dPairs, dAct, dNact, dH2_b, (const float*)nullptr);
            hipLaunchKernelGGL((gq::k_moe_dn_gguf_dec<8>), dim3(MOE_D / 16, P), dim3(256), 0, s,
                               arena.d_sec4, (const uint8_t*)arena.d_ex, dTopW, dCnt, dOff, dPairs, dAct, dNact, dH2_b, dY_b);
            hipLaunchKernelGGL(sd4::k_moe_reduce_dedup, dim3(M), dim3(256), 0, s, dY_b, dZout_b, arena.d_ex, dIdx, M);
        };
        run_base_verify();

        // New v2: GPU-sorted deduplicated sdot4 verify MoE
        sd4::VerifyDedupWs ws;
        if (!ws.init()) { fprintf(stderr, "VerifyDedupWs init failed\n"); std::exit(2); }
        sd4::moe_verify_sdot4_dedup(s, arena.d_sec4, arena.d_ex, dZ, dIdx, dTopW, dZout_v2, M, ws);

        int h_nsolo = 0, h_nmulti = 0, h_nmiss = 0;
        HCK(hipMemcpyAsync(&h_nsolo,  ws.n_solo,   4, hipMemcpyDeviceToHost, s));
        HCK(hipMemcpyAsync(&h_nmulti, ws.n_multi,  4, hipMemcpyDeviceToHost, s));
        HCK(hipMemcpyAsync(&h_nmiss,  ws.miss_cnt, 4, hipMemcpyDeviceToHost, s));
        std::vector<float> hZb_out(M * MOE_D), hZv2_out(M * MOE_D);
        HCK(hipMemcpyAsync(hZb_out.data(),  dZout_b,  M * MOE_D * 4, hipMemcpyDeviceToHost, s));
        HCK(hipMemcpyAsync(hZv2_out.data(), dZout_v2, M * MOE_D * 4, hipMemcpyDeviceToHost, s));
        HCK(hipStreamSynchronize(s));

        ErrStats em = compute_err(hZv2_out.data(), hZb_out.data(), M * MOE_D);
        const bool pass_dedup = (em.nan_cnt == 0) && (em.cos_sim >= 0.9995) && (h_nmiss == expected_misses) && (h_nsolo + h_nmulti == hNact);
        if (!pass_dedup) ok = false;

        const float ms_base = bench_ms(s, 3, 20, run_base_verify);
        const float ms_v2   = bench_ms(s, 3, 20, [&]() {
            sd4::moe_verify_sdot4_dedup(s, arena.d_sec4, arena.d_ex, dZ, dIdx, dTopW, dZout_v2, M, ws);
        });
        printf("  [Dedup W=8 Verify MoE (P=128 -> solo=%d multi=%d miss=%d/%d, uniq=%d)] max=%.2e cos=%.6f %s | base=%.3f ms | sdot4-dedup=%.3f ms (%.2fx)\n",
               h_nsolo, h_nmulti, h_nmiss, expected_misses, hNact, em.max_abs, em.cos_sim, pass_dedup ? "PASS" : "FAIL",
               ms_base, ms_v2, ms_base / ms_v2);

        // Also benchmark pure single-format W=8 across each of the 4 GSQ-RCO quants!
        for (int fmt : { FMT_G_IQ2_XXS, FMT_G_IQ2_S, FMT_G_Q2_K, FMT_G_Q3_K }) {
            std::vector<int> vf(n_res_exp, fmt);
            MockMoeArena fa;
            fa.build(n_res_exp, vf, vf, vf, 8100u + fmt);
            const float mb = bench_ms(s, 2, 15, [&]() {
                hipLaunchKernelGGL(skd::k_moe_route, dim3(1), dim3(512), 0, s,
                                   fa.d_ex, dIdx, P, dCnt, dOff, dPairs, dAct, dNact, dWcnt, dWl16, dWl32, dWl64, dWl128e, dWl128t);
                hipLaunchKernelGGL((gq::k_moe_gu_gguf_dec<8>), dim3(MOE_D / 8, P), dim3(256), 0, s,
                                   fa.d_sec4, (const uint8_t*)fa.d_ex, dZ, dCnt, dOff, dPairs, dAct, dNact, dH2_b, (const float*)nullptr);
                hipLaunchKernelGGL((gq::k_moe_dn_gguf_dec<8>), dim3(MOE_D / 16, P), dim3(256), 0, s,
                                   fa.d_sec4, (const uint8_t*)fa.d_ex, dTopW, dCnt, dOff, dPairs, dAct, dNact, dH2_b, dY_b);
                hipLaunchKernelGGL(sd4::k_moe_reduce_dedup, dim3(M), dim3(256), 0, s, dY_b, dZout_b, fa.d_ex, dIdx, M);
            });
            const float mv = bench_ms(s, 2, 15, [&]() {
                sd4::moe_verify_sdot4_dedup(s, fa.d_sec4, fa.d_ex, dZ, dIdx, dTopW, dZout_v2, M, ws);
            });
            printf("    W=8 Verify %-7s: base=%.3f ms | sdot4-dedup=%.3f ms (%.2fx)\n", fmt_name(fmt), mb, mv, mb / mv);
        }

        ws.destroy();
        HCK(hipFree(dZ)); HCK(hipFree(dH2_b)); HCK(hipFree(dY_b)); HCK(hipFree(dZout_b)); HCK(hipFree(dZout_v2));
        HCK(hipFree(dTopW)); HCK(hipFree(dIdx));
        HCK(hipFree(dCnt)); HCK(hipFree(dOff)); HCK(hipFree(dPairs)); HCK(hipFree(dAct)); HCK(hipFree(dNact));
        HCK(hipFree(dWl16)); HCK(hipFree(dWl32)); HCK(hipFree(dWl64)); HCK(hipFree(dWl128e)); HCK(hipFree(dWl128t)); HCK(hipFree(dWcnt));
    }

    // 3E. Zipf Hybrid Planner unit test
    {
        std::vector<float> ema(MOE_E, 0.f);
        std::vector<int32_t> batch = { 42, 42, 42, 7, 7, 199, 0 };
        sd4::ZipfHybridPlanner::update_ema_freq(ema, batch.data(), (int)batch.size(), 0.99f);
        auto ord = sd4::ZipfHybridPlanner::rank_experts_zipf(ema.data(), MOE_E);
        const bool pass_zipf = (ord[0] == 42 && ord[1] == 7 && ord[2] == 0 && ord[3] == 199);
        printf("  [ZipfHybridPlanner] top4={%d,%d,%d,%d} %s\n", ord[0], ord[1], ord[2], ord[3], pass_zipf ? "PASS" : "FAIL");
        if (!pass_zipf) ok = false;
    }
    return ok;
}

// =================================================================================================
// Suite 4: WMMA Sparse Indexer (128K G=32768) + Tiled Single-Read Split-K Q8_0 Flash-MLA
// =================================================================================================
static void host_pack_mla_q8_row(const float* kv576, uint8_t* dst656, float* deq576) {
    // [0..511] int8 kv_cmpr[512] (8 groups of 64), [512..527] __half sc[8], [528..655] __half k_pe[64]
    int8_t* q = reinterpret_cast<int8_t*>(dst656);
    uint16_t* sc16 = reinterpret_cast<uint16_t*>(dst656 + 512);
    uint16_t* pe16 = reinterpret_cast<uint16_t*>(dst656 + 528);
    for (int g = 0; g < 8; ++g) {
        float amax = 0.f;
        for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(kv576[g * 64 + i]));
        const float d = amax * (1.0f / 127.0f);
        const uint16_t dh = gcpu::f32_to_fp16(d);
        sc16[g] = dh;
        const float df = gcpu::fp16_to_f32(dh);
        const float inv = amax > 0.f ? (127.0f / amax) : 0.f;
        for (int i = 0; i < 64; ++i) {
            int v = (int)std::lrintf(kv576[g * 64 + i] * inv);
            v = std::max(-127, std::min(127, v));
            q[g * 64 + i] = (int8_t)v;
            if (deq576) deq576[g * 64 + i] = df * (float)v;
        }
    }
    for (int i = 0; i < 64; ++i) {
        const uint16_t ph = gcpu::f32_to_fp16(kv576[512 + i]);
        pe16[i] = ph;
        if (deq576) deq576[512 + i] = gcpu::fp16_to_f32(ph);
    }
}

// Reference scalar double-read Q8_0 MLA kernel (represents old untiled scalar fallback for apples-to-apples bench!).
__global__ void __launch_bounds__(128) k_mla_q8_scalar_ref(
    const __half* __restrict__ qa, const __half* __restrict__ cache,
    const float* __restrict__ sinks, __half* __restrict__ out, MlaAttnArgs a) {
    const int h = (int)blockIdx.x, t = (int)blockIdx.y, tid = (int)threadIdx.x;
    const __half* qp = qa + ((size_t)t * a.NH + h) * MLA_ROW;
    const int pos = a.p0 + t;
    const int nk = (a.mode == MLA_CAUSAL) ? (pos + 1) : ((a.mode == MLA_WINDOW) ? min(pos + 1, a.window) : a.nkeys[t]);
    const int lo = (a.mode == MLA_WINDOW) ? max(0, pos - a.window + 1) : 0;
    const int32_t* klist = a.keys + (size_t)t * a.kmax;
    __shared__ float sQ[MLA_ROW];
    for (int d = tid; d < MLA_ROW; d += 128) sQ[d] = __half2float(qp[d]);
    __syncthreads();
    // 1 thread per 4 output dims; loops over keys reading Q8_0 cache twice (score + V)
    float mrun = sinks[h], lrun = 1.0f;
    float o[4] = {0.f, 0.f, 0.f, 0.f};
    const int c0 = tid * 4;
    __shared__ float red[4];
    for (int i = 0; i < nk; ++i) {
        const int lp = (a.mode == MLA_CAUSAL) ? i : ((a.mode == MLA_WINDOW) ? (lo + i) : klist[i]);
        const int sl = (a.ring > 0) ? (lp % a.ring) : lp;
        const uint8_t* row = reinterpret_cast<const uint8_t*>(cache) + (size_t)sl * MLA_ROW_Q8_BYTES;
        const int8_t* qv = reinterpret_cast<const int8_t*>(row);
        const __half* sc = reinterpret_cast<const __half*>(row + 512);
        const __half* pe = reinterpret_cast<const __half*>(row + 528);
        float part = 0.f;
        const float sg = __half2float(sc[c0 >> 6]);
        part += sQ[c0 + 0] * ((float)qv[c0 + 0] * sg);
        part += sQ[c0 + 1] * ((float)qv[c0 + 1] * sg);
        part += sQ[c0 + 2] * ((float)qv[c0 + 2] * sg);
        part += sQ[c0 + 3] * ((float)qv[c0 + 3] * sg);
        if (tid < 64) part += sQ[512 + tid] * __half2float(pe[tid]);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) part += __shfl_xor(part, off, 32);
        if ((tid & 31) == 0) red[tid >> 5] = part;
        __syncthreads();
        const float s_val = (red[0] + red[1] + red[2] + red[3]) * a.scale;
        const float nm = fmaxf(mrun, s_val);
        const float corr = expf(mrun - nm);
        const float p = expf(s_val - nm);
        mrun = nm;
        lrun = lrun * corr + p;
        o[0] = fmaf(p, (float)qv[c0 + 0] * sg, o[0] * corr);
        o[1] = fmaf(p, (float)qv[c0 + 1] * sg, o[1] * corr);
        o[2] = fmaf(p, (float)qv[c0 + 2] * sg, o[2] * corr);
        o[3] = fmaf(p, (float)qv[c0 + 3] * sg, o[3] * corr);
        __syncthreads();
    }
    const float il = 1.0f / lrun;
    __half* dst = out + ((size_t)t * a.NH + h) * MLA_KV_LORA + c0;
    for (int j = 0; j < 4; ++j) dst[j] = __float2half(o[j] * il);
}

static void host_mla_ref(const std::vector<float>& qa, const std::vector<float>& kv_deq,
                         const std::vector<float>& sinks, const MlaAttnArgs& a,
                         const int32_t* h_keys, const int32_t* h_nkeys,
                         std::vector<float>& out) {
    out.assign((size_t)a.M * a.NH * MLA_KV_LORA, 0.f);
    for (int t = 0; t < a.M; ++t) {
        const int pos = (a.tree_nodes > 0) ? (a.p0 + (int)a.tree_depth[t]) : (a.p0 + t);
        std::vector<int> slots;
        if (a.mode == MLA_CAUSAL) {
            for (int lp = 0; lp <= pos; ++lp) {
                int sl = (a.tree_nodes > 0 && lp >= a.p0) ? (a.p0 + (int)a.tree_anc[t][lp - a.p0]) : lp;
                if (a.ring > 0) sl %= a.ring;
                slots.push_back(sl);
            }
        } else if (a.mode == MLA_WINDOW) {
            const int lo = std::max(0, pos - a.window + 1);
            for (int lp = lo; lp <= pos; ++lp) {
                int sl = (a.tree_nodes > 0 && lp >= a.p0) ? (a.p0 + (int)a.tree_anc[t][lp - a.p0]) : lp;
                if (a.ring > 0) sl %= a.ring;
                slots.push_back(sl);
            }
        } else {
            const int nk = h_nkeys[t];
            for (int i = 0; i < nk; ++i) {
                int lp = h_keys[(size_t)t * a.kmax + i];
                int sl = (a.tree_nodes > 0 && lp >= a.p0) ? (a.p0 + (int)a.tree_anc[t][lp - a.p0]) : lp;
                if (a.ring > 0) sl %= a.ring;
                slots.push_back(sl);
            }
        }
        for (int h = 0; h < a.NH; ++h) {
            const float* qp = qa.data() + ((size_t)t * a.NH + h) * MLA_ROW;
            std::vector<double> sc(slots.size());
            double mx = (double)sinks[h];
            for (size_t i = 0; i < slots.size(); ++i) {
                const float* kp = kv_deq.data() + (size_t)slots[i] * MLA_ROW;
                double d = 0.0;
                for (int c = 0; c < MLA_ROW; ++c) d += (double)qp[c] * (double)kp[c];
                sc[i] = d * (double)a.scale;
                if (sc[i] > mx) mx = sc[i];
            }
            double den = std::exp((double)sinks[h] - mx);
            std::vector<double> acc(MLA_KV_LORA, 0.0);
            for (size_t i = 0; i < slots.size(); ++i) {
                const double w = std::exp(sc[i] - mx);
                den += w;
                const float* vp = kv_deq.data() + (size_t)slots[i] * MLA_ROW;
                for (int c = 0; c < MLA_KV_LORA; ++c) acc[c] += w * (double)vp[c];
            }
            float* op = out.data() + ((size_t)t * a.NH + h) * MLA_KV_LORA;
            for (int c = 0; c < MLA_KV_LORA; ++c) op[c] = (float)(acc[c] / den);
        }
    }
}

bool run_suite4_indexer_and_mla(hipStream_t s) {
    printf("\n=== Suite 4: WMMA Sparse Indexer (128K) + Tiled Split-K Q8_0 Flash-MLA ===\n");
    bool ok = true;

    // 4A. WMMA Indexer Scorer accuracy (edge causal mask + 128K G=32768) & benchmark vs SIMT k_idx_score
    {
        // Edge test: p0=20, T=37, G=64 (verifies partial causal upper-triangle + exact -inf!)
        const int p0 = 20, T = 37, G = 64, ldS = 64;
        const float hscale = 1.0f / std::sqrt(128.0f);
        std::vector<uint16_t> hIq, hPool; std::vector<float> hIqf, hPoolf;
        fill_random_x(hIq, hIqf, T * 16, 128, 9001u, 0.35f);
        fill_random_x(hPool, hPoolf, G, 128, 9002u, 0.35f);
        std::vector<float> hHw(T * 16);
        Rng rng(9003u);
        for (float& v : hHw) v = rng.f32(-0.5f, 1.5f);

        __half *dIq = nullptr, *dPool = nullptr;
        float *dHw = nullptr, *dSc_ref = nullptr, *dSc_v2 = nullptr;
        HCK(hipMalloc(&dIq, hIq.size() * 2)); HCK(hipMalloc(&dPool, hPool.size() * 2));
        HCK(hipMalloc(&dHw, hHw.size() * 4));
        HCK(hipMalloc(&dSc_ref, (size_t)T * ldS * 4)); HCK(hipMalloc(&dSc_v2, (size_t)T * ldS * 4));
        HCK(hipMemcpy(dIq, hIq.data(), hIq.size() * 2, hipMemcpyHostToDevice));
        HCK(hipMemcpy(dPool, hPool.data(), hPool.size() * 2, hipMemcpyHostToDevice));
        HCK(hipMemcpy(dHw, hHw.data(), hHw.size() * 4, hipMemcpyHostToDevice));

        hipLaunchKernelGGL(hy4::idx::k_idx_score, dim3((G + 63) / 64, T), dim3(64), 0, s,
                           dIq, dHw, dPool, dSc_ref, p0, G, ldS, hscale);
        idv2::idx_score_wmma(s, dIq, dHw, dPool, dSc_v2, p0, T, G, ldS, hscale);

        std::vector<float> hRef(T * ldS), hV2(T * ldS);
        HCK(hipMemcpyAsync(hRef.data(), dSc_ref, T * ldS * 4, hipMemcpyDeviceToHost, s));
        HCK(hipMemcpyAsync(hV2.data(),  dSc_v2,  T * ldS * 4, hipMemcpyDeviceToHost, s));
        HCK(hipStreamSynchronize(s));

        int inf_mismatch = 0;
        std::vector<float> fin_ref, fin_v2;
        for (int i = 0; i < T * ldS; ++i) {
            const bool r_inf = std::isinf(hRef[i]) && hRef[i] < 0;
            const bool v_inf = std::isinf(hV2[i])  && hV2[i]  < 0;
            if (r_inf != v_inf) ++inf_mismatch;
            else if (!r_inf) { fin_ref.push_back(hRef[i]); fin_v2.push_back(hV2[i]); }
        }
        ErrStats ei = compute_err(fin_v2.data(), fin_ref.data(), fin_ref.size());
        const bool pass_edge = (inf_mismatch == 0) && (ei.nan_cnt == 0) && (ei.max_abs < 1e-3) && (ei.cos_sim >= 0.99999);
        printf("  [Acc Indexer Edge p0=20 T=37 G=64] inf_err=%d max_err=%.2e cos=%.7f %s\n",
               inf_mismatch, ei.max_abs, ei.cos_sim, pass_edge ? "PASS" : "FAIL");
        if (!pass_edge) ok = false;
        HCK(hipFree(dIq)); HCK(hipFree(dPool)); HCK(hipFree(dHw)); HCK(hipFree(dSc_ref)); HCK(hipFree(dSc_v2));

        // 128K benchmark: G=32768 (128K/4), T=256 (prefill chunk) & T=8 (verify window) at p0=130000
        const int G128 = 32768;
        fill_random_x(hPool, hPoolf, G128, 128, 9010u, 0.30f);
        HCK(hipMalloc(&dPool, hPool.size() * 2));
        HCK(hipMemcpy(dPool, hPool.data(), hPool.size() * 2, hipMemcpyHostToDevice));
        for (int Tb : { 256, 8 }) {
            const int p0_b = 130000;
            fill_random_x(hIq, hIqf, Tb * 16, 128, 9011u + Tb, 0.30f);
            hHw.assign(Tb * 16, 0.25f);
            HCK(hipMalloc(&dIq, hIq.size() * 2)); HCK(hipMalloc(&dHw, hHw.size() * 4));
            HCK(hipMalloc(&dSc_ref, (size_t)Tb * G128 * 4)); HCK(hipMalloc(&dSc_v2, (size_t)Tb * G128 * 4));
            HCK(hipMemcpy(dIq, hIq.data(), hIq.size() * 2, hipMemcpyHostToDevice));
            HCK(hipMemcpy(dHw, hHw.data(), hHw.size() * 4, hipMemcpyHostToDevice));

            // Accuracy spot-check on 128K
            hipLaunchKernelGGL(hy4::idx::k_idx_score, dim3((G128 + 63) / 64, Tb), dim3(64), 0, s,
                               dIq, dHw, dPool, dSc_ref, p0_b, G128, G128, hscale);
            idv2::idx_score_wmma(s, dIq, dHw, dPool, dSc_v2, p0_b, Tb, G128, G128, hscale);
            std::vector<float> r0(G128), v0(G128);
            HCK(hipMemcpyAsync(r0.data(), dSc_ref, G128 * 4, hipMemcpyDeviceToHost, s));
            HCK(hipMemcpyAsync(v0.data(), dSc_v2,  G128 * 4, hipMemcpyDeviceToHost, s));
            HCK(hipStreamSynchronize(s));
            std::vector<float> fr, fv;
            int im = 0;
            for (int g = 0; g < G128; ++g) {
                bool ri = std::isinf(r0[g]) && r0[g] < 0, vi = std::isinf(v0[g]) && v0[g] < 0;
                if (ri != vi) ++im;
                else if (!ri) { fr.push_back(r0[g]); fv.push_back(v0[g]); }
            }
            ErrStats e128 = compute_err(fv.data(), fr.data(), fr.size());
            const bool p128 = (im == 0) && (e128.nan_cnt == 0) && (e128.max_abs < 1e-3) && (e128.cos_sim >= 0.99999);
            if (!p128) ok = false;

            const float ms_base = bench_ms(s, 2, 15, [&]() {
                hipLaunchKernelGGL(hy4::idx::k_idx_score, dim3((G128 + 63) / 64, Tb), dim3(64), 0, s,
                                   dIq, dHw, dPool, dSc_ref, p0_b, G128, G128, hscale);
            });
            const float ms_wmma = bench_ms(s, 2, 15, [&]() {
                idv2::idx_score_wmma(s, dIq, dHw, dPool, dSc_v2, p0_b, Tb, G128, G128, hscale);
            });
            printf("  [128K Indexer G=32768 T=%3d] max_err=%.2e cos=%.7f %s | SIMT=%.3f ms | WMMA=%.3f ms (%.2fx)\n",
                   Tb, e128.max_abs, e128.cos_sim, p128 ? "PASS" : "FAIL", ms_base, ms_wmma, ms_base / ms_wmma);
            HCK(hipFree(dIq)); HCK(hipFree(dHw)); HCK(hipFree(dSc_ref)); HCK(hipFree(dSc_v2));
        }
        HCK(hipFree(dPool));
    }

    // 4B. Tiled Single-Read Split-K Q8_0 Flash-MLA (Causal, Window, List-2048, and Tree-8 w/ device pointers!)
    {
        const int slots = 2560;
        std::vector<uint8_t> hCacheQ8((size_t)slots * MLA_ROW_Q8_BYTES);
        std::vector<uint16_t> hCacheF16((size_t)slots * MLA_ROW);
        std::vector<float> hKvDeq((size_t)slots * MLA_ROW), hKvF16((size_t)slots * MLA_ROW);
        Rng rng(9100u);
        for (int sl = 0; sl < slots; ++sl) {
            std::vector<float> raw(MLA_ROW);
            for (int c = 0; c < MLA_ROW; ++c) raw[c] = rng.f32(-0.45f, 0.45f);
            host_pack_mla_q8_row(raw.data(), hCacheQ8.data() + (size_t)sl * MLA_ROW_Q8_BYTES, hKvDeq.data() + (size_t)sl * MLA_ROW);
            for (int c = 0; c < MLA_ROW; ++c) {
                uint16_t h = gcpu::f32_to_fp16(raw[c]);
                hCacheF16[(size_t)sl * MLA_ROW + c] = h;
                hKvF16[(size_t)sl * MLA_ROW + c] = gcpu::fp16_to_f32(h);
            }
        }
        __half *dCacheQ8 = nullptr, *dCacheF16 = nullptr;
        HCK(hipMalloc(&dCacheQ8, hCacheQ8.size()));
        HCK(hipMalloc(&dCacheF16, hCacheF16.size() * 2));
        HCK(hipMemcpy(dCacheQ8, hCacheQ8.data(), hCacheQ8.size(), hipMemcpyHostToDevice));
        HCK(hipMemcpy(dCacheF16, hCacheF16.data(), hCacheF16.size() * 2, hipMemcpyHostToDevice));

        auto test_mla_case = [&](const char* label, MlaAttnArgs a, bool use_dev_ptrs, bool do_bench) {
            std::vector<uint16_t> hQah; std::vector<float> hQaf;
            fill_random_x(hQah, hQaf, a.M * a.NH, MLA_ROW, 9200u + a.mode * 17 + a.M, 0.35f);
            std::vector<float> hSinks(a.NH);
            for (int h = 0; h < a.NH; ++h) hSinks[h] = rng.f32(-1.5f, 0.5f);

            std::vector<int32_t> hKeys, hNkeys;
            int32_t *dKeys = nullptr, *dNkeys = nullptr;
            if (a.mode == MLA_LIST) {
                hKeys.resize((size_t)a.M * a.kmax);
                hNkeys.resize(a.M);
                for (int t = 0; t < a.M; ++t) {
                    const int nk = a.kmax - (t & 3);
                    hNkeys[t] = nk;
                    for (int i = 0; i < nk; ++i) hKeys[(size_t)t * a.kmax + i] = (i * 1 + t * 4) % (slots - 16);
                }
                HCK(hipMalloc(&dKeys, hKeys.size() * 4));
                HCK(hipMalloc(&dNkeys, hNkeys.size() * 4));
                HCK(hipMemcpy(dKeys, hKeys.data(), hKeys.size() * 4, hipMemcpyHostToDevice));
                HCK(hipMemcpy(dNkeys, hNkeys.data(), hNkeys.size() * 4, hipMemcpyHostToDevice));
                a.keys = dKeys; a.nkeys = dNkeys;
            }

            int* dP0 = nullptr;
            MlaAttnArgs::TreeDev* dTree = nullptr;
            MlaAttnArgs a_host = a;
            if (use_dev_ptrs) {
                HCK(hipMalloc(&dP0, 4));
                HCK(hipMemcpy(dP0, &a.p0, 4, hipMemcpyHostToDevice));
                a.p0_dev = dP0;
                if (a.tree_nodes > 0) {
                    MlaAttnArgs::TreeDev td{};
                    td.tree_nodes = a.tree_nodes;
                    std::memcpy(td.tree_depth, a.tree_depth, 8);
                    std::memcpy(td.tree_anc, a.tree_anc, 64);
                    HCK(hipMalloc(&dTree, sizeof(td)));
                    HCK(hipMemcpy(dTree, &td, sizeof(td), hipMemcpyHostToDevice));
                    a.tree_dev = dTree;
                }
            }

            __half *dQa = nullptr, *dOut = nullptr, *dOutSc = nullptr;
            float* dSinks = nullptr;
            void* dWs = nullptr;
            const size_t ws_b = idv2::mla_q8_v2_workspace_bytes(a);
            HCK(hipMalloc(&dQa, hQah.size() * 2));
            HCK(hipMalloc(&dSinks, hSinks.size() * 4));
            HCK(hipMalloc(&dOut, (size_t)a.M * a.NH * MLA_KV_LORA * 2));
            HCK(hipMalloc(&dOutSc, (size_t)a.M * a.NH * MLA_KV_LORA * 2));
            if (ws_b > 0) HCK(hipMalloc(&dWs, ws_b));
            HCK(hipMemcpy(dQa, hQah.data(), hQah.size() * 2, hipMemcpyHostToDevice));
            HCK(hipMemcpy(dSinks, hSinks.data(), hSinks.size() * 4, hipMemcpyHostToDevice));

            idv2::mla_attend_q8_v2(s, dQa, a.kv_q8 ? dCacheQ8 : dCacheF16, dSinks, dOut, a, dWs, ws_b);
            std::vector<uint16_t> hOutH((size_t)a.M * a.NH * MLA_KV_LORA);
            HCK(hipMemcpyAsync(hOutH.data(), dOut, hOutH.size() * 2, hipMemcpyDeviceToHost, s));
            HCK(hipStreamSynchronize(s));
            std::vector<float> hGot(hOutH.size()), hRef;
            for (size_t i = 0; i < hOutH.size(); ++i) hGot[i] = gcpu::fp16_to_f32(hOutH[i]);
            host_mla_ref(hQaf, a.kv_q8 ? hKvDeq : hKvF16, hSinks, a_host, hKeys.data(), hNkeys.data(), hRef);
            ErrStats em = compute_err(hGot.data(), hRef.data(), hGot.size());
            const bool pass = (em.nan_cnt == 0) && (em.max_abs < 1e-3) && (em.cos_sim >= 0.9999);
            if (!pass) ok = false;

            if (do_bench && a.kv_q8 && !use_dev_ptrs) {
                const float ms_sc = bench_ms(s, 2, 15, [&]() {
                    hipLaunchKernelGGL(k_mla_q8_scalar_ref, dim3(a.NH, a.M), dim3(128), 0, s, dQa, dCacheQ8, dSinks, dOutSc, a);
                });
                const float ms_v2 = bench_ms(s, 2, 15, [&]() {
                    idv2::mla_attend_q8_v2(s, dQa, dCacheQ8, dSinks, dOut, a, dWs, ws_b);
                });
                MlaAttnArgs a_f16 = a; a_f16.kv_q8 = false;
                const float ms_f16 = bench_ms(s, 2, 15, [&]() {
                    idv2::mla_attend_q8_v2(s, dQa, dCacheF16, dSinks, dOut, a_f16, dWs, ws_b);
                });
                printf("  [MLA %-22s S=%2d] max=%.2e cos=%.6f %s | scalarQ8=%.3f ms | v2-Q8=%.3f ms (%.2fx) | v2-FP16=%.3f ms\n",
                       label, idv2::mla_q8_v2_choose_splits(a), em.max_abs, em.cos_sim, pass ? "PASS" : "FAIL",
                       ms_sc, ms_v2, ms_sc / ms_v2, ms_f16);
            } else {
                printf("  [MLA %-22s S=%2d] max=%.2e cos=%.6f %s\n",
                       label, idv2::mla_q8_v2_choose_splits(a), em.max_abs, em.cos_sim, pass ? "PASS" : "FAIL");
            }

            if (dKeys) HCK(hipFree(dKeys));
            if (dNkeys) HCK(hipFree(dNkeys));
            if (dP0) HCK(hipFree(dP0));
            if (dTree) HCK(hipFree(dTree));
            if (dWs) HCK(hipFree(dWs));
            HCK(hipFree(dQa)); HCK(hipFree(dSinks)); HCK(hipFree(dOut)); HCK(hipFree(dOutSc));
        };

        // 1) Causal decode Q8_0 (NH=32, M=1, pos=2047)
        { MlaAttnArgs a; a.M = 1; a.NH = 32; a.p0 = 2047; a.mode = MLA_CAUSAL; a.kv_q8 = true; test_mla_case("Causal-Q8 M=1 K=2048", a, false, true); }
        // 2) Sparse MLA_LIST verify Q8_0 (NH=32, M=8, kmax=2048)
        { MlaAttnArgs a; a.M = 8; a.NH = 32; a.p0 = 2048; a.mode = MLA_LIST; a.kmax = 2048; a.kv_q8 = true; test_mla_case("List-Q8 M=8 K=2048", a, false, true); }
        // 3) SWA Window verify Q8_0 (NH=64, window=512, ring=528, M=8)
        { MlaAttnArgs a; a.M = 8; a.NH = 64; a.p0 = 2000; a.mode = MLA_WINDOW; a.window = 512; a.ring = 528; a.kv_q8 = true; test_mla_case("SWA-Q8 M=8 W=512", a, false, true); }
        // 4) Tree-8 branching verify Q8_0 w/ device pointers (p0_dev + tree_dev)
        {
            MlaAttnArgs a; a.M = 8; a.NH = 32; a.p0 = 1024; a.mode = MLA_CAUSAL; a.kv_q8 = true;
            a.tree_nodes = 8;
            // Branching tree: 0 -> 1 -> 2 -> 3, 1 -> 4 -> 5, 0 -> 6 -> 7
            const int8_t par[8] = { -1, 0, 1, 2, 1, 4, 0, 6 };
            const uint8_t dep[8] = { 0, 1, 2, 3, 2, 3, 1, 2 };
            for (int i = 0; i < 8; ++i) {
                a.tree_depth[i] = dep[i];
                int cur = i;
                for (int d = dep[i]; d >= 0; --d) { a.tree_anc[i][d] = (uint8_t)cur; cur = (cur > 0) ? par[cur] : 0; }
            }
            test_mla_case("Tree8-DevPtr-Q8", a, true, false);
        }
        // 5) FP16 KV path sanity check (NH=32, M=8, Causal)
        { MlaAttnArgs a; a.M = 8; a.NH = 32; a.p0 = 512; a.mode = MLA_CAUSAL; a.kv_q8 = false; test_mla_case("Causal-FP16 M=8", a, false, false); }

        HCK(hipFree(dCacheQ8)); HCK(hipFree(dCacheF16));
    }
    return ok;
}

// =================================================================================================
// Suite 5: Cleanroom GPU Suffix-SAM (128K) + Device-Side DFly2.1 Tree-8 Chain (Zero Sync!)
// =================================================================================================
// Tiny device kernel mocking DFly2.1 emit_slot(cur_slot, cur_prev_tok) reading directly from DevTreeState
__global__ void __launch_bounds__(256) k_mock_dfly_emit_slot(
    const sam2::DevTreeState* __restrict__ st,
    const float* __restrict__ slot_scores,  // [K][N] deterministic score table indexed by (slot-1, prev_tok hash)
    const float* __restrict__ slot_confs,   // [K]
    int N, int K,
    float* __restrict__ d_cscore, float* __restrict__ d_conf_out) {
    if (st->done != 0) return;
    const int j = st->cur_slot;
    if (j < 1 || j > K) return;
    const int prev = st->cur_prev_tok;
    const int tid = (int)threadIdx.x;
    const float bias = (float)(prev & 7) * 0.03f;
    for (int i = tid; i < N; i += 256) {
        d_cscore[i] = slot_scores[(j - 1) * N + i] + ((i == (prev & (N - 1))) ? bias : 0.f);
    }
    if (tid == 0) *d_conf_out = slot_confs[j - 1];
}

// Host exact reference mirror of DFly2::draft_tree (greedy mode)
static void host_draft_tree_ref(
    int32_t xa, int K, int N, int max_nodes,
    const std::vector<int32_t>& h_cand, const std::vector<float>& slot_scores, const std::vector<float>& slot_confs,
    const sam2::DevPcalTable& pcal, float early_cut, bool enable_tree,
    sam2::DevTreeState& out) {
    std::memset(&out, 0, sizeof(out));
    out.M = 1; out.tok[0] = xa; out.parent[0] = -1; out.depth[0] = 0;
    out.node_conf[0] = 1.0f; out.node_reach[0] = 1.0f;
    struct C { int parent, depth; int32_t tok; float conf, reach; };
    std::vector<C> frontier;
    auto pcal_lookup = [&](float cf) -> float {
        int b = 0;
        if (cf > 0.2f) ++b; if (cf > 0.4f) ++b; if (cf > 0.6f) ++b; if (cf > 0.8f) ++b; if (cf > 0.9f) ++b;
        return std::min(std::max(pcal.pcal[b], 0.02f), 0.995f);
    };
    auto expand = [&](int u) {
        const int d_next = (int)out.depth[u] + 1;
        if (d_next > K) return;
        const int prev = out.tok[u];
        const float cf = slot_confs[d_next - 1];
        const float p_acc = pcal_lookup(cf);
        const float r_u = out.node_reach[u];
        const float bias = (float)(prev & 7) * 0.03f;
        int32_t id1 = 0x7fffffff, id2 = -1;
        float s1 = -3e38f, s2 = -3e38f;
        const int32_t* cids = h_cand.data() + (size_t)(d_next - 1) * N;
        for (int i = 0; i < N; ++i) {
            const float sc = slot_scores[(d_next - 1) * N + i] + ((i == (prev & (N - 1))) ? bias : 0.f);
            const int32_t id = cids[i];
            if (sc > s1 || (sc == s1 && id < id1)) {
                if (id1 != id) { s2 = s1; id2 = id1; }
                s1 = sc; id1 = id;
            } else if (id != id1 && (sc > s2 || (sc == s2 && (id2 < 0 || id < id2)))) {
                s2 = sc; id2 = id;
            }
        }
        frontier.push_back({u, d_next, id1, cf, r_u * p_acc});
        if (enable_tree && id2 >= 0 && id2 != 0x7fffffff && id2 != id1) {
            const float gap = std::max(0.0f, s1 - s2);
            const float p2 = std::min(1.0f - p_acc, p_acc * std::exp(-gap) * 0.85f);
            if (p2 > 0.05f) frontier.push_back({u, d_next, id2, std::min(std::max(p2, 0.01f), 0.95f), r_u * p2});
        }
    };
    expand(0);
    while (out.M < max_nodes && !frontier.empty()) {
        int best = 0;
        for (int i = 1; i < (int)frontier.size(); ++i)
            if (frontier[i].reach > frontier[best].reach) best = i;
        if (early_cut > 0.f && out.M > 1 && frontier[best].reach < early_cut) break;
        C chosen = frontier[best];
        frontier.erase(frontier.begin() + best);
        const int idx = out.M++;
        out.tok[idx] = chosen.tok; out.parent[idx] = (int8_t)chosen.parent; out.depth[idx] = (uint8_t)chosen.depth;
        out.node_conf[idx] = chosen.conf; out.node_reach[idx] = chosen.reach;
        if (out.M < max_nodes && chosen.depth < K && (early_cut <= 0.f || chosen.reach >= early_cut)) expand(idx);
    }
    for (int i = 0; i < out.M; ++i) {
        int cur = i;
        for (int d = out.depth[i]; d >= 0; --d) { out.anc[i][d] = (uint8_t)cur; cur = (cur > 0) ? out.parent[cur] : 0; }
    }
}

bool run_suite5_suffix_sam_and_dfly(hipStream_t s) {
    printf("\n=== Suite 5: Cleanroom GPU Suffix-SAM (128K) + 0-Sync Device DFly2.1 Tree Chain ===\n");
    bool ok = true;

    // 5A. Suffix-SAM: 128K prompt ingest latency + exact multi-order match + multi-branch + periodic + HIP Graph ingest_dev_keep
    {
        sam2::Hy4GpuSuffixSam sam;
        if (!sam.init(131072, s)) { fprintf(stderr, "SuffixSam init failed\n"); return false; }

        // Build 128K prompt with planted exact 10-token phrase at pos 40000 (followed by A: 901..908)
        // and again at pos 90000 (followed by B: 951..958), and query suffix ending with that phrase!
        const int N128 = 128000;
        std::vector<int32_t> prompt(N128);
        Rng rng(9500u);
        for (int i = 0; i < N128; ++i) prompt[i] = 1000 + (int32_t)(rng.u32() % 50000u);
        const int32_t phrase[10] = { 11, 22, 33, 44, 55, 66, 77, 88, 99, 101 };
        for (int k = 0; k < 10; ++k) {
            prompt[40000 + k] = phrase[k];
            prompt[90000 + k] = phrase[k];
            prompt[N128 - 10 + k] = phrase[k];
        }
        for (int k = 0; k < 8; ++k) {
            prompt[40010 + k] = 901 + k;
            prompt[90010 + k] = 951 + k;
        }

        const float ms_ingest = bench_ms(s, 1, 5, [&]() {
            sam.reset(s);
            sam.ingest_host(prompt.data(), N128, s);
        });
        sam2::Hy4SamResult res{};
        const bool found = sam.query_root_host(3, 8, res, s);
        const float ms_query = bench_ms(s, 5, 50, [&]() { sam.query_root_dev(3, 8, sam.d_res, s); });

        bool pass_sam = found && res.match_len >= 8 && res.n_branches >= 2;
        if (pass_sam) {
            // Most recent match (pos 90000) should produce 951..958 as branch 0, older match (40000) produces 901..908!
            for (int k = 0; k < 8; ++k) {
                if (res.branches[0].cont_toks[k] != 951 + k) pass_sam = false;
                if (res.branches[1].cont_toks[k] != 901 + k) pass_sam = false;
            }
        }
        printf("  [Suffix-SAM 128K] ingest=%.3f ms query=%.4f ms match_len=%d branches=%d br0[0]=%d br1[0]=%d %s\n",
               ms_ingest, ms_query, res.match_len, res.n_branches,
               res.n_branches > 0 ? res.branches[0].cont_toks[0] : -1,
               res.n_branches > 1 ? res.branches[1].cont_toks[0] : -1,
               pass_sam ? "PASS" : "FAIL");
        if (!pass_sam) ok = false;

        // Test HIP-Graph-safe ingest_dev_keep + periodic self-extension
        sam.reset(s);
        std::vector<int32_t> per = { 5, 6, 7, 5, 6, 7, 5, 6, 7 };  // periodic period 3
        sam.ingest_host(per.data(), (int)per.size(), s);
        int32_t* dToks = nullptr; int32_t* dKeep = nullptr;
        const int32_t hToks[4] = { 5, 6, 7, 999 };
        const int32_t hKeep = 3;
        HCK(hipMalloc(&dToks, 16)); HCK(hipMalloc(&dKeep, 4));
        HCK(hipMemcpy(dToks, hToks, 16, hipMemcpyHostToDevice));
        HCK(hipMemcpy(dKeep, &hKeep, 4, hipMemcpyHostToDevice));
        hipGraph_t gr = nullptr; hipGraphExec_t exec = nullptr;
        HCK(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
        sam.ingest_dev_keep(dToks, dKeep, 4, s);
        sam.query_root_dev(3, 6, sam.d_res, s);
        HCK(hipStreamEndCapture(s, &gr));
        HCK(hipGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
        HCK(hipGraphDestroy(gr));
        HCK(hipGraphLaunch(exec, s));
        HCK(hipMemcpyAsync(&res, sam.d_res, sizeof(res), hipMemcpyDeviceToHost, s));
        HCK(hipStreamSynchronize(s));
        HCK(hipGraphExecDestroy(exec));
        HCK(hipFree(dToks)); HCK(hipFree(dKeep));

        const bool pass_per = (res.n_branches >= 1 && res.branches[0].cont_len == 6 &&
                               res.branches[0].cont_toks[0] == 5 && res.branches[0].cont_toks[1] == 6 &&
                               res.branches[0].cont_toks[2] == 7 && res.branches[0].cont_toks[3] == 5);
        printf("  [Suffix-SAM Graph+Periodic] match=%d cont[0..3]={%d,%d,%d,%d} %s\n",
               res.match_len, res.branches[0].cont_toks[0], res.branches[0].cont_toks[1],
               res.branches[0].cont_toks[2], res.branches[0].cont_toks[3], pass_per ? "PASS" : "FAIL");
        if (!pass_per) ok = false;
        sam.destroy();
    }

    // 5B. Device-Side DFly2.1 Tree-8 Chain: 100% bit-exact parity vs host draft_tree + 0-sync vs 7x sync bench!
    {
        const int K = 7, N = 256, max_nodes = 8;
        const sam2::DevPcalTable pcal = {{ 0.15f, 0.35f, 0.55f, 0.72f, 0.86f, 0.94f }};
        Rng rng(9600u);
        std::vector<int32_t> hCand(K * N);
        std::vector<float> hScores(K * N);
        for (int j = 0; j < K; ++j) {
            for (int i = 0; i < N; ++i) {
                hCand[j * N + i] = j * 1000 + i * 3 + 1;
                hScores[j * N + i] = rng.f32(-4.0f, 4.0f);
            }
            // Plant tight top-2 margin on slots 1 & 2 so tree branching fires & reaches depth K + sibling!
            hScores[j * N + 17] = 6.0f;
            hScores[j * N + 43] = (j <= 2) ? 5.85f : 2.0f;
        }
        const std::vector<float> confs_tree = { 0.85f, 0.75f, 0.68f, 0.55f, 0.48f, 0.40f, 0.35f };
        const std::vector<float> confs_cut  = { 0.85f, 0.30f, 0.15f, 0.10f, 0.10f, 0.10f, 0.10f };

        int32_t* dCand = nullptr;
        float *dSlotScores = nullptr, *dSlotConfs = nullptr, *dCscore = nullptr;
        HCK(hipMalloc(&dCand, hCand.size() * 4));
        HCK(hipMalloc(&dSlotScores, hScores.size() * 4));
        HCK(hipMalloc(&dSlotConfs, K * 4));
        HCK(hipMalloc(&dCscore, N * 4));
        HCK(hipMemcpy(dCand, hCand.data(), hCand.size() * 4, hipMemcpyHostToDevice));
        HCK(hipMemcpy(dSlotScores, hScores.data(), hScores.size() * 4, hipMemcpyHostToDevice));

        sam2::Hy4DflyDevChain chain;
        if (!chain.init()) { fprintf(stderr, "Hy4DflyDevChain init failed\n"); return false; }

        auto check_case = [&](const char* name, const std::vector<float>& cf, float early_cut, bool enable_tree) {
            HCK(hipMemcpy(dSlotConfs, cf.data(), K * 4, hipMemcpyHostToDevice));
            sam2::DevTreeState ref{};
            host_draft_tree_ref(42, K, N, max_nodes, hCand, hScores, cf, pcal, early_cut, enable_tree, ref);

            chain.begin_tree(s, 42);
            for (int step = 0; step < max_nodes - 1; ++step) {
                hipLaunchKernelGGL(k_mock_dfly_emit_slot, dim3(1), dim3(256), 0, s,
                                   chain.d_state, dSlotScores, dSlotConfs, N, K, dCscore, chain.dev_conf_ptr());
                chain.step_tree(s, dCand, dCscore, N, K, max_nodes, pcal, early_cut, enable_tree);
            }
            chain.finalize_tree(s, nullptr, 4, max_nodes);
            chain.fetch_host(s);

            const auto& got = *chain.h_state;
            bool match = (got.M == ref.M && got.mla_tree.tree_nodes == ref.M && got.idx_tree.n == ref.M);
            for (int i = 0; i < ref.M && match; ++i) {
                if (got.tok[i] != ref.tok[i] || got.parent[i] != ref.parent[i] || got.depth[i] != ref.depth[i]) match = false;
                if (got.mla_tree.tree_depth[i] != ref.depth[i] || got.idx_tree.depth[i] != ref.depth[i]) match = false;
                for (int d = 0; d <= ref.depth[i]; ++d) {
                    if (got.anc[i][d] != ref.anc[i][d] || got.mla_tree.tree_anc[i][d] != ref.anc[i][d] ||
                        got.idx_tree.anc[i][d] != ref.anc[i][d]) match = false;
                }
            }
            printf("  [DFly2.1 DevChain %-16s] M=%d (ref=%d) bit_exact=%s\n", name, got.M, ref.M, match ? "PASS" : "FAIL");
            if (!match) ok = false;
        };

        check_case("Linear K=7",       confs_tree, 0.0f,  false);
        check_case("Tree-8 Branching", confs_tree, 0.0f,  true);
        check_case("EarlyCut=0.25",    confs_cut,  0.25f, true);

        // Benchmark: 0-sync HIP-Graph DevChain vs 7x hipStreamSynchronize host round-trip loop!
        HCK(hipMemcpy(dSlotConfs, confs_tree.data(), K * 4, hipMemcpyHostToDevice));
        hipGraph_t gr = nullptr; hipGraphExec_t exec = nullptr;
        HCK(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
        chain.begin_tree(s, 42);
        for (int step = 0; step < K; ++step) {
            hipLaunchKernelGGL(k_mock_dfly_emit_slot, dim3(1), dim3(256), 0, s,
                               chain.d_state, dSlotScores, dSlotConfs, N, K, dCscore, chain.dev_conf_ptr());
            chain.step_tree(s, dCand, dCscore, N, K, max_nodes, pcal, 0.0f, true);
        }
        chain.finalize_tree(s, nullptr, 4, max_nodes);
        HCK(hipStreamEndCapture(s, &gr));
        HCK(hipGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
        HCK(hipGraphDestroy(gr));

        float* hCscorePin = nullptr;
        HCK(hipHostMalloc((void**)&hCscorePin, N * 4, hipHostMallocDefault));
        auto t0 = std::chrono::steady_clock::now();
        constexpr int iters = 200;
        for (int it = 0; it < iters; ++it) {
            chain.begin_tree(s, 42);
            for (int step = 0; step < K; ++step) {
                hipLaunchKernelGGL(k_mock_dfly_emit_slot, dim3(1), dim3(256), 0, s,
                                   chain.d_state, dSlotScores, dSlotConfs, N, K, dCscore, chain.dev_conf_ptr());
                HCK(hipMemcpyAsync(hCscorePin, dCscore, N * 4, hipMemcpyDeviceToHost, s));
                HCK(hipStreamSynchronize(s));  // simulates old per-slot host D2H + sync!
                chain.step_tree(s, dCand, dCscore, N, K, max_nodes, pcal, 0.0f, true);
            }
            chain.finalize_tree(s, nullptr, 4, max_nodes);
            HCK(hipStreamSynchronize(s));
        }
        auto t1 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            HCK(hipGraphLaunch(exec, s));
            HCK(hipMemcpyAsync(chain.h_state, chain.d_state, sizeof(sam2::DevTreeState), hipMemcpyDeviceToHost, s));
            HCK(hipStreamSynchronize(s));  // 1 sync per entire 7-slot round!
        }
        auto t2 = std::chrono::steady_clock::now();
        const double us_old = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        const double us_new = std::chrono::duration<double, std::micro>(t2 - t1).count() / iters;
        printf("  [DFly2.1 Chain Overhead] 7x-HostSync=%.1f us/round | 0-Sync-Graph=%.1f us/round (%.2fx faster, saves %.1f us/round)\n",
               us_old, us_new, us_old / us_new, us_old - us_new);

        HCK(hipHostFree(hCscorePin));
        HCK(hipGraphExecDestroy(exec));
        chain.destroy();
        HCK(hipFree(dCand)); HCK(hipFree(dSlotScores)); HCK(hipFree(dSlotConfs)); HCK(hipFree(dCscore));
    }
    return ok;
}

}  // namespace

int main() {
    int dev = 0;
    HCK(hipGetDevice(&dev));
    hipDeviceProp_t prop{};
    HCK(hipGetDeviceProperties(&prop, dev));
    const gq::HipArch arch = gq::hip_device_arch(dev);
    printf("Hy4.1-Flash AMD HIP v2 Standalone Verification & Benchmark Harness\n");
    printf("Device: %s (%s) | Arch: %s | CUs=%d | Wave=%d | VRAM=%.1f GB\n",
           prop.name, prop.gcnArchName, gq::hip_arch_label(arch),
           prop.multiProcessorCount, prop.warpSize, (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    hipStream_t s = nullptr;
    HCK(hipStreamCreate(&s));

    bool all_ok = true;
    all_ok &= run_suite1_dense_wmma128(s, arch);
    all_ok &= run_suite2_moe_wmma128(s, arch);
    all_ok &= run_suite3_sdot4_verify(s);
    all_ok &= run_suite4_indexer_and_mla(s);
    all_ok &= run_suite5_suffix_sam_and_dfly(s);

    const auto& st = hy4::hipv2::hip_v2_stats();
    printf("\n=== Rule-2 Zero-Env Kernel Dispatch Telemetry ===\n");
    printf("  wmma128_dense_fp16   = %llu\n", (unsigned long long)st.wmma128_dense_fp16.load());
    printf("  wmma128_dense_int8   = %llu\n", (unsigned long long)st.wmma128_dense_int8.load());
    printf("  wmma128_moe_fp16     = %llu\n", (unsigned long long)st.wmma128_moe_fp16.load());
    printf("  rdna2_sdot4_prefill  = %llu\n", (unsigned long long)st.rdna2_sdot4_prefill.load());
    printf("  sdot4_dense_gemv     = %llu\n", (unsigned long long)st.sdot4_dense_gemv.load());
    printf("  sdot4_ksplit_gemv    = %llu\n", (unsigned long long)st.sdot4_ksplit_gemv.load());
    printf("  sdot4_linmulti       = %llu\n", (unsigned long long)st.sdot4_linmulti.load());
    printf("  sdot4_moe_dedup_solo = %llu\n", (unsigned long long)st.sdot4_moe_dedup_solo.load());
    printf("  sdot4_moe_dedup_multi= %llu\n", (unsigned long long)st.sdot4_moe_dedup_multi.load());
    printf("  wmma_indexer_score   = %llu\n", (unsigned long long)st.wmma_indexer_score.load());
    printf("  mla_q8_v2_attend     = %llu\n", (unsigned long long)st.mla_q8_v2_attend.load());
    printf("  suffix_sam_queries   = %llu\n", (unsigned long long)st.suffix_sam_queries.load());
    printf("  dfly_dev_chain_steps = %llu\n", (unsigned long long)st.dfly_dev_chain_steps.load());

    // Assert zero dead paths for this architecture!
    bool tel_ok = (st.sdot4_dense_gemv.load() > 0) && (st.sdot4_ksplit_gemv.load() > 0) &&
                  (st.sdot4_linmulti.load() > 0) && (st.sdot4_moe_dedup_solo.load() > 0) &&
                  (st.sdot4_moe_dedup_multi.load() > 0) && (st.wmma_indexer_score.load() > 0) &&
                  (st.mla_q8_v2_attend.load() > 0) && (st.suffix_sam_queries.load() > 0) &&
                  (st.dfly_dev_chain_steps.load() > 0);
    if (arch == gq::HipArch::Rdna4) {
        tel_ok &= (st.wmma128_dense_fp16.load() > 0) && (st.wmma128_dense_int8.load() > 0) && (st.wmma128_moe_fp16.load() > 0);
    } else if (arch == gq::HipArch::Rdna3 || arch == gq::HipArch::Rdna35) {
        tel_ok &= (st.wmma128_dense_fp16.load() > 0) && (st.wmma128_moe_fp16.load() > 0);
    } else if (arch == gq::HipArch::Rdna2) {
        tel_ok &= (st.rdna2_sdot4_prefill.load() > 0);
    }
    if (!tel_ok) {
        printf("ERROR: Rule-2 Telemetry Check FAILED (0 hits on expected arch kernel!)\n");
        all_ok = false;
    }

    HCK(hipStreamDestroy(s));
    printf("\nOVERALL RESULT: %s\n", all_ok ? "ALL PASS" : "FAILED");
    return all_ok ? 0 : 1;
}
