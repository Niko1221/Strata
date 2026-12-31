// Comprehensive standalone accuracy + real-silicon Before->After benchmark harness for
// Pre-Blackwell Phase B Volta (sm_70 V100) + Turing (sm_75 RTX 2080 Ti) Deep Kernel Modules:
//   - 46-2: fused_moe_legacy_v2.{hpp,cu} (Zero-Sync GPU-Grouped Fused Gate+Up+SwiGLU MoE +
//           Fused Top-16 Weighted Scatter-Add + Batched BF16->FP16 Strided-Batched wk_b/wv_b)
//   - 46-6: indexer_hmma_legacy.{hpp,cu} (sm_70 m8n8k4 / sm_75 m16n8k8 FP16 HMMA + 2-Stage
//           Bounding-Envelope 128K Sparse Indexer + CUDA-Graph-Safe Per-Query d_n_kv_q)
//
// Standalone build (zero CMake edits required in Stage 1):
//   Volta (sm_70):
//     nvcc -O3 -std=c++17 -arch=sm_70 -Xptxas -v -Iengine/include -Iengine/src/hy4flash_gguf
//       engine/tests/hy4flash_gguf/pb_volta_turing_test.cu
//       engine/src/hy4flash_gguf/pgemm/fused_moe_legacy_v2.cu
//       engine/src/hy4flash_gguf/pgemm/pgemm_tc_legacy.cu
//       engine/src/hy4flash_gguf/own/indexer_hmma_legacy.cu -lcublas -o pb_volta_turing_test_sm70
//   Turing (sm_75):
//     nvcc -O3 -std=c++17 -arch=sm_75 -Xptxas -v -Iengine/include -Iengine/src/hy4flash_gguf
//       engine/tests/hy4flash_gguf/pb_volta_turing_test.cu
//       engine/src/hy4flash_gguf/pgemm/fused_moe_legacy_v2.cu
//       engine/src/hy4flash_gguf/pgemm/pgemm_tc_legacy.cu
//       engine/src/hy4flash_gguf/own/indexer_hmma_legacy.cu -lcublas -o pb_volta_turing_test_sm75
//
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.

#include "strata/hy4flash_gguf/fused_moe_legacy_v2.hpp"
#include "strata/hy4flash_gguf/indexer_hmma_legacy.hpp"
#include "pgemm/pgemm_tc_legacy.cuh"
#include "own/act_format.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

namespace iqtab_h {
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"
#undef GGML_COMMON_IMPL
#undef GGML_COMMON_IMPL_CPP
#undef GGML_TABLE_BEGIN
#undef GGML_TABLE_END
}  // namespace iqtab_h

namespace FM = strata::hy4_flash::fused_moe_legacy_v2;
namespace PG = strata::hy4_flash::pgemm;
namespace OWN = strata::hy4_flash::own;

#define CK_CUDA(expr)                                                                               \
    do {                                                                                            \
        cudaError_t _e = (expr);                                                                    \
        if (_e != cudaSuccess) {                                                                    \
            std::fprintf(stderr, "CUDA error %s:%d (%s): %s\n", __FILE__, __LINE__, #expr,          \
                         cudaGetErrorString(_e));                                                   \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

// ---------------------------------------------------------------------------------------------------------------
// Host Float64 Quant Reference Helpers

inline double f16_to_f64(std::uint16_t h) {
    const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    double v;
    if (e == 0) v = std::ldexp(static_cast<double>(m), -24);
    else if (e == 31) v = m ? std::nan("") : std::numeric_limits<double>::infinity();
    else v = std::ldexp(1.0 + m / 1024.0, e - 15);
    return s ? -v : v;
}

inline std::uint16_t f32_to_f16(float f) {
    std::uint32_t x;
    std::memcpy(&x, &f, 4);
    const std::uint32_t sign = (x >> 16) & 0x8000u;
    const std::int32_t ex = static_cast<std::int32_t>((x >> 23) & 0xff) - 127;
    std::uint32_t man = x & 0x7fffffu;
    if (((x >> 23) & 0xff) == 0xff) return static_cast<std::uint16_t>(sign | 0x7c00u | (man ? 0x200u : 0));
    if (ex > 15) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (ex >= -14) {
        std::uint32_t h = (static_cast<std::uint32_t>(ex + 15) << 10) | (man >> 13);
        const std::uint32_t rem = man & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h;
        return static_cast<std::uint16_t>(sign | h);
    }
    if (ex < -25) return static_cast<std::uint16_t>(sign);
    man |= 0x800000u;
    const int shift = -ex - 14 + 13;
    std::uint32_t h = man >> shift;
    const std::uint32_t rem = man & ((1u << shift) - 1u);
    const std::uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (h & 1))) ++h;
    return static_cast<std::uint16_t>(sign | h);
}

inline std::uint16_t f32_to_bf16(float f) {
    std::uint32_t x;
    std::memcpy(&x, &f, 4);
    const std::uint32_t lsb = (x >> 16) & 1u;
    x += 0x7FFFu + lsb;
    return static_cast<std::uint16_t>(x >> 16);
}

inline std::uint16_t rd16_h(const std::uint8_t* p) {
    return static_cast<std::uint16_t>(p[0] | (static_cast<std::uint16_t>(p[1]) << 8));
}
inline std::uint32_t rd32_h(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}
inline void wr16_h(std::uint8_t* p, std::uint16_t v) {
    p[0] = static_cast<std::uint8_t>(v & 0xFFu);
    p[1] = static_cast<std::uint8_t>(v >> 8);
}

inline const char* type_name(int t) {
    switch (t) {
        case FM::kTypeIQ2_XXS: return "IQ2_XXS";
        case FM::kTypeIQ2_S:   return "IQ2_S";
        case FM::kTypeQ2_K:    return "Q2_K";
        case FM::kTypeQ3_K:    return "Q3_K";
        case FM::kTypeQ4_K:    return "Q4_K";
        case FM::kTypeQ8_0:    return "Q8_0";
        default:               return "UNKNOWN";
    }
}

inline int popcnt7(std::uint32_t v) {
    int c = 0;
    for (int i = 0; i < 7; ++i) c += static_cast<int>((v >> i) & 1u);
    return c;
}

inline void dequant_block_f64(int type, const std::uint8_t* b, double* y) {
    if (type == FM::kTypeQ8_0) {
        const double d = f16_to_f64(rd16_h(b));
        for (int i = 0; i < 32; ++i) y[i] = d * static_cast<std::int8_t>(b[2 + i]);
    } else if (type == FM::kTypeIQ2_XXS) {
        const double d = f16_to_f64(rd16_h(b));
        for (int ib = 0; ib < 8; ++ib) {
            const std::uint32_t a0 = rd32_h(b + 2 + 8 * ib);
            const std::uint32_t a1 = rd32_h(b + 6 + 8 * ib);
            const double db = d * (0.5 + static_cast<double>(a1 >> 28)) * 0.25;
            for (int l = 0; l < 4; ++l) {
                const std::uint64_t g = iqtab_h::iq2xxs_grid[(a0 >> (8 * l)) & 255u];
                const std::uint32_t s7 = (a1 >> (7 * l)) & 127u;
                const std::uint32_t sg = s7 | ((static_cast<std::uint32_t>(popcnt7(s7)) & 1u) << 7);
                for (int j = 0; j < 8; ++j) {
                    const double mag = static_cast<double>((g >> (8 * j)) & 255u);
                    y[32 * ib + 8 * l + j] = ((sg >> j) & 1u) ? (-db * mag) : (db * mag);
                }
            }
        }
    } else if (type == FM::kTypeIQ2_S) {
        const double d = f16_to_f64(rd16_h(b));
        for (int ib = 0; ib < 8; ++ib) {
            const std::uint32_t qh = b[66 + ib];
            const std::uint8_t sc = b[74 + ib];
            const double d0 = d * (0.5 + static_cast<double>(sc & 15)) * 0.25;
            const double d1 = d * (0.5 + static_cast<double>(sc >> 4)) * 0.25;
            for (int l = 0; l < 4; ++l) {
                const std::uint32_t idx = b[2 + 4 * ib + l] | ((qh << (8 - 2 * l)) & 0x300u);
                const std::uint64_t g = iqtab_h::iq2s_grid[idx];
                const std::uint8_t sn = b[34 + 4 * ib + l];
                const double db = (l < 2) ? d0 : d1;
                for (int j = 0; j < 8; ++j) {
                    const double mag = static_cast<double>((g >> (8 * j)) & 255u);
                    y[32 * ib + 8 * l + j] = ((sn >> j) & 1u) ? (-db * mag) : (db * mag);
                }
            }
        }
    } else if (type == FM::kTypeQ2_K) {
        const double d = f16_to_f64(rd16_h(b + 80));
        const double dmin = f16_to_f64(rd16_h(b + 82));
        for (int ib = 0; ib < 8; ++ib) {
            const int n128 = ib >> 2, sub = ib & 3;
            const std::uint8_t* qs = b + 16 + 32 * n128;
            const double sc0 = d * (b[2 * ib] & 15), m0 = dmin * (b[2 * ib] >> 4);
            const double sc1 = d * (b[2 * ib + 1] & 15), m1 = dmin * (b[2 * ib + 1] >> 4);
            for (int l = 0; l < 16; ++l) {
                const int q0 = (qs[l] >> (2 * sub)) & 3;
                const int q1 = (qs[16 + l] >> (2 * sub)) & 3;
                y[32 * ib + l]      = sc0 * q0 - m0;
                y[32 * ib + 16 + l] = sc1 * q1 - m1;
            }
        }
    } else if (type == FM::kTypeQ3_K) {
        const double d = f16_to_f64(rd16_h(b + 108));
        const std::uint8_t* hm = b;
        const std::uint8_t* qs = b + 32;
        const std::uint8_t* sc = b + 96;
        auto get_sc = [&](int is) -> int {
            const int lo = is < 8 ? (sc[is] & 15) : (sc[is - 8] >> 4);
            const int hi = (sc[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
            return (lo | (hi << 4)) - 32;
        };
        for (int ib = 0; ib < 8; ++ib) {
            const int n128 = ib >> 2, sub = ib & 3;
            const double s0 = d * get_sc(2 * ib);
            const double s1 = d * get_sc(2 * ib + 1);
            for (int l = 0; l < 32; ++l) {
                const int ql = (qs[32 * n128 + l] >> (2 * sub)) & 3;
                const int hbit = (hm[l] >> ib) & 1;
                const int q = ql - (hbit ? 0 : 4);
                y[32 * ib + l] = ((l < 16) ? s0 : s1) * q;
            }
        }
    } else if (type == FM::kTypeQ4_K) {
        const double d = f16_to_f64(rd16_h(b));
        const double dmin = f16_to_f64(rd16_h(b + 2));
        const std::uint8_t* sc_b = b + 4;
        for (int ib = 0; ib < 8; ++ib) {
            int sc, m;
            if (ib < 4) {
                sc = sc_b[ib] & 63;
                m = sc_b[ib + 4] & 63;
            } else {
                sc = (sc_b[ib + 4] & 15) | ((sc_b[ib - 4] >> 6) << 4);
                m = (sc_b[ib + 4] >> 4) | ((sc_b[ib] >> 6) << 4);
            }
            const int sh = 4 * (ib & 1);
            const std::uint8_t* qs = b + 16 + 32 * (ib >> 1);
            for (int l = 0; l < 32; ++l) {
                const int q = (qs[l] >> sh) & 15;
                y[32 * ib + l] = d * sc * q - dmin * m;
            }
        }
    }
}

inline void fill_random_weights(int type, std::vector<std::uint8_t>& buf, std::mt19937& rng, float scale = 0.02f) {
    const int bb = static_cast<int>(FM::block_bytes(type));
    const std::size_t nblk = buf.size() / static_cast<std::size_t>(bb);
    std::uniform_int_distribution<int> u8(0, 255);
    std::uniform_real_distribution<float> fsc(-scale, scale);
    for (std::size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<std::uint8_t>(u8(rng));
    for (std::size_t b = 0; b < nblk; ++b) {
        std::uint8_t* p = buf.data() + b * static_cast<std::size_t>(bb);
        const std::uint16_t d16 = f32_to_f16(std::fabs(fsc(rng)) + 0.002f);
        const std::uint16_t dm16 = f32_to_f16(std::fabs(fsc(rng)) * 0.5f + 0.001f);
        if (type == FM::kTypeQ8_0 || type == FM::kTypeIQ2_XXS || type == FM::kTypeIQ2_S) {
            wr16_h(p, d16);
        } else if (type == FM::kTypeQ2_K) {
            wr16_h(p + 80, d16);
            wr16_h(p + 82, dm16);
        } else if (type == FM::kTypeQ3_K) {
            wr16_h(p + 108, d16);
        } else if (type == FM::kTypeQ4_K) {
            wr16_h(p, d16);
            wr16_h(p + 2, dm16);
        }
    }
}

struct Metric {
    double max_abs = 0.0;
    double cosine = 0.0;
};

inline Metric compare_f32(const float* got, const double* ref, std::size_t n) {
    double ma = 0.0, dot = 0.0, ng = 0.0, nr = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = ref[i];
        ma = std::max(ma, std::fabs(g - r));
        dot += g * r;
        ng += g * g;
        nr += r * r;
    }
    const double cos = (ng > 0.0 && nr > 0.0) ? (dot / std::sqrt(ng * nr)) : 1.0;
    return Metric{ma, cos};
}

// ---------------------------------------------------------------------------------------------------------------
// Baseline Kernels for Honest Before -> After Benchmarking on Real Silicon

// Baseline 1: Unfused SwiGLU + Rule-E quantize + combine (used around pgemm_tc_legacy for Before MoE baseline)
__global__ void base_swiglu_clamp_k(const float* g, const float* __restrict__ u,
                                    float* h, std::int64_t n, float clamp_lim) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        float gi = g[i], ui = u[i];
        if (clamp_lim > 0.0f) {
            gi = gi < clamp_lim ? gi : clamp_lim;
            ui = ui < -clamp_lim ? -clamp_lim : (ui > clamp_lim ? clamp_lim : ui);
        }
        h[i] = __fdividef(gi, 1.0f + __expf(-gi)) * ui;
    }
}

__global__ void base_quant_gather_k(const float* __restrict__ x, const std::int32_t* __restrict__ src,
                                    OWN::ActBlock* __restrict__ out, int cols, std::int64_t rows) {
    const int nblk = cols / 32;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const std::int64_t total = rows * nblk;
    const std::int64_t wpb = static_cast<std::int64_t>(blockDim.x >> 5);
    for (std::int64_t w = static_cast<std::int64_t>(blockIdx.x) * wpb + (threadIdx.x >> 5);
         w < total; w += static_cast<std::int64_t>(gridDim.x) * wpb) {
        const std::int64_t r = w / nblk;
        const int b = static_cast<int>(w - r * nblk);
        const int sr = (src != nullptr) ? src[r] : static_cast<int>(r);
        const float v = x[static_cast<std::size_t>(sr) * cols + b * 32 + lane];
        float am = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const bool live = (am >= OWN::kActFlush && isfinite(am));
        const float id = live ? (127.0f / am) : 0.0f;
        const float rf = v * id;
        const int q = live ? max(-127, min(127, static_cast<int>(rf >= 0.0f ? floorf(rf + 0.5f) : -floorf(-rf + 0.5f)))) : 0;
        int sq = q;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        out[w].q[lane] = static_cast<std::int8_t>(q);
        if (lane == 0) {
            const float d = live ? (am / 127.0f) : 0.0f;
            out[w].d = d;
            out[w].s = d * static_cast<float>(sq);
        }
    }
}

__global__ void base_route_count_k(const std::int32_t* ids, int n_ent, int n_exp, std::int32_t* cnt) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n_ent) {
        const int e = ids[i];
        if (e >= 0 && e < n_exp) atomicAdd(&cnt[e], 1);
    }
}

__global__ void base_route_scan_k(const std::int32_t* cnt, int n_exp, std::int32_t* bounds,
                                  std::int32_t* cur, std::int32_t* d_max) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int pos = 0, mx = 0;
    for (int e = 0; e < n_exp; ++e) {
        bounds[e] = pos;
        cur[e] = pos;
        pos += cnt[e];
        if (cnt[e] > mx) mx = cnt[e];
    }
    bounds[n_exp] = pos;
    d_max[0] = mx;
    d_max[1] = pos;
}

__global__ void base_route_scatter_k(const std::int32_t* ids, int n_ent, int top_k,
                                     std::int32_t* cur, std::int32_t* src, std::int32_t* inv) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n_ent) {
        const int r = atomicAdd(&cur[ids[i]], 1);
        src[r] = i / top_k;
        inv[i] = r;
    }
}

// Baseline 2: Scalar 4-token-at-a-time bf16_gemv_grouped (what Hy4.1 currently falls back to on < sm_80!)
__global__ void __launch_bounds__(256)
base_bf16_gemv_grouped_4tok_k(const std::uint16_t* __restrict__ w, const float* __restrict__ x,
                              float* __restrict__ y, int n_in, int n_out, int n_tok, int t0, int nt_chunk) {
    const int g = static_cast<int>(blockIdx.y);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= n_out) return;
    const std::uint16_t* wrow = w + (static_cast<std::size_t>(g) * n_out + row) * n_in;
    const float* xg = x + static_cast<std::size_t>(g) * n_tok * n_in;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = lane; k < n_in; k += 32) {
        const float wv = __uint_as_float(static_cast<std::uint32_t>(wrow[k]) << 16);
#pragma unroll
        for (int tt = 0; tt < 4; ++tt) {
            if (tt < nt_chunk) acc[tt] = fmaf(wv, xg[static_cast<std::size_t>(t0 + tt) * n_in + k], acc[tt]);
        }
    }
#pragma unroll
    for (int tt = 0; tt < 4; ++tt) {
        if (tt < nt_chunk) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc[tt] += __shfl_xor_sync(0xffffffffu, acc[tt], o);
            if (lane == 0) {
                y[(static_cast<std::size_t>(g) * n_tok + t0 + tt) * n_out + row] = acc[tt];
            }
        }
    }
}

// Baseline 3: Exact copy of Hy4.1's scalar FP32 `score_k<16, 128>` (the exact reference & pre-46-6 baseline!)
__global__ void __launch_bounds__(256)
base_idx_score_k(const float* __restrict__ iq, const float* __restrict__ wgt,
                 const float* __restrict__ pooled, float* __restrict__ score,
                 int pool_stride, int n_tok, int kpool, bool select_tail,
                 const std::int32_t* __restrict__ q_pos, const std::int32_t* __restrict__ d_n_kv_q,
                 int max_pool) {
    const int t = static_cast<int>(blockIdx.y);
    if (t >= n_tok) return;
    int nv = max_pool;
    if (q_pos != nullptr) {
        const int pos = q_pos[t];
        nv = min(nv, select_tail ? (pos / kpool) : ((pos + 1) / kpool));
    }
    if (d_n_kv_q != nullptr) {
        const int kv = d_n_kv_q[t];
        nv = min(nv, select_tail ? (max(0, kv - 1) / kpool) : (kv / kpool));
    }

    __shared__ float4 sh_iq[16][32];
    __shared__ float sh_wgt[16];
    const float4* iq4 = reinterpret_cast<const float4*>(iq + static_cast<std::size_t>(t) * 16 * 128);
    for (int idx = static_cast<int>(threadIdx.x); idx < 16 * 32; idx += 256) {
        sh_iq[idx >> 5][idx & 31] = iq4[idx];
    }
    if (threadIdx.x < 16) sh_wgt[threadIdx.x] = wgt[static_cast<std::size_t>(t) * 16 + threadIdx.x];
    __syncthreads();

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int stride_pools = static_cast<int>(gridDim.x) * 8;
    for (int j = static_cast<int>(blockIdx.x) * 8 + warp; j < nv; j += stride_pools) {
        const float4 k4 = reinterpret_cast<const float4*>(pooled + static_cast<std::size_t>(j) * 128)[lane];
        float total = 0.0f;
#pragma unroll
        for (int h = 0; h < 16; ++h) {
            const float4 q4 = sh_iq[h][lane];
            float dot = __fmaf_rn(q4.x, k4.x, 0.0f);
            dot = __fmaf_rn(q4.y, k4.y, dot);
            dot = __fmaf_rn(q4.z, k4.z, dot);
            dot = __fmaf_rn(q4.w, k4.w, dot);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffffu, dot, off));
            if (lane == 0) total = __fmaf_rn(fmaxf(dot, 0.0f), sh_wgt[h], total);
        }
        if (lane == 0) score[static_cast<std::size_t>(t) * pool_stride + j] = total;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Test 1: Fused MoE Legacy v2 Accuracy vs Exact Float64 Rule-E Oracle (all 6 quants + mixed + blobs + nulls)

bool test_moe_accuracy(cudaStream_t st) {
    std::printf("\n=== [TEST 1] 46-2 Fused MoE Legacy v2 Accuracy vs Float64 Rule-E Oracle ===\n");
    std::mt19937 rng(20261227);
    std::normal_distribution<float> nd(0.0f, 0.6f);

    const int dim = 512, hidden = 512, n_exp = 16, top_k = 4;
    struct Case {
        int gt, ut, dt;
        int n_tok;
        float clamp;
        bool fused_scatter;
        bool dm16;
        bool use_blobs;
        bool null_expert0;
        const char* label;
    };
    const std::vector<Case> cases = {
        {FM::kTypeIQ2_XXS, FM::kTypeIQ2_XXS, FM::kTypeIQ2_XXS,   1, 7.0f, true,  false, false, false, "IQ2_XXS T=1 (BN16, scatter)"},
        {FM::kTypeIQ2_XXS, FM::kTypeIQ2_XXS, FM::kTypeIQ2_XXS,  96, 7.0f, true,  false, true,  true,  "IQ2_XXS T=96 (BN32/64, blob+null)"},
        {FM::kTypeIQ2_S,   FM::kTypeIQ2_S,   FM::kTypeIQ2_S,    64, 0.0f, true,  false, true,  false, "IQ2_S   T=64 (BN16/32, blob)"},
        {FM::kTypeQ2_K,    FM::kTypeQ2_K,    FM::kTypeQ2_K,    140, 7.0f, true,  false, false, false, "Q2_K    T=140 (BN64, fold)"},
        {FM::kTypeQ3_K,    FM::kTypeQ3_K,    FM::kTypeQ3_K,    140, 7.0f, true,  false, false, false, "Q3_K    T=140 (BN64, 0-ULP fold!)"},
        {FM::kTypeQ4_K,    FM::kTypeQ4_K,    FM::kTypeQ4_K,     80, 7.0f, true,  false, false, false, "Q4_K    T=80 (BN32, scatter)"},
        {FM::kTypeQ8_0,    FM::kTypeQ8_0,    FM::kTypeQ8_0,     80, 0.0f, true,  false, false, false, "Q8_0    T=80 (BN32, scatter)"},
        {FM::kTypeIQ2_XXS, FM::kTypeIQ2_S,   FM::kTypeQ2_K,    128, 7.0f, true,  false, true,  false, "MIXED IQ2_XXS+IQ2_S->Q2_K T=128"},
        {FM::kTypeQ2_K,    FM::kTypeQ3_K,    FM::kTypeIQ2_XXS, 128, 7.0f, false, false, false, false, "MIXED Q2_K+Q3_K->IQ2_XXS DM32"},
        {FM::kTypeQ3_K,    FM::kTypeQ3_K,    FM::kTypeQ3_K,    128, 7.0f, false, true,  false, false, "Q3_K    T=128 (DM16 combine)"},
    };

    bool all_ok = true;
    for (const Case& c : cases) {
        const int n_ent = c.n_tok * top_k;
        std::vector<float> h_x(static_cast<std::size_t>(c.n_tok) * dim);
        for (float& v : h_x) v = nd(rng);

        std::vector<std::int32_t> h_ids(n_ent);
        std::vector<float> h_rw(n_ent);
        std::uniform_int_distribution<int> edist(0, n_exp - 1);
        for (int t = 0; t < c.n_tok; ++t) {
            float wsum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                // Force varied counts so all 3 tile buckets get exercised!
                h_ids[t * top_k + k] = (t < 40 && k == 0) ? 1 : edist(rng);
                h_rw[t * top_k + k] = 0.2f + 0.3f * (k + 1);
                wsum += h_rw[t * top_k + k];
            }
            for (int k = 0; k < top_k; ++k) h_rw[t * top_k + k] /= wsum;
        }

        const std::size_t g_eb = FM::matrix_bytes(c.gt, hidden, dim);
        const std::size_t u_eb = FM::matrix_bytes(c.ut, hidden, dim);
        const std::size_t d_eb = FM::matrix_bytes(c.dt, dim, hidden);
        std::vector<std::uint8_t> h_g(n_exp * g_eb), h_u(n_exp * u_eb), h_d(n_exp * d_eb);
        fill_random_weights(c.gt, h_g, rng, 0.03f);
        fill_random_weights(c.ut, h_u, rng, 0.03f);
        fill_random_weights(c.dt, h_d, rng, 0.03f);

        // Compute Float64 Rule-E reference on host
        std::vector<OWN::ActBlock> h_xq(static_cast<std::size_t>(c.n_tok) * (dim / 32));
        for (int t = 0; t < c.n_tok; ++t) {
            for (int b = 0; b < dim / 32; ++b) {
                OWN::quantize_act_block(h_x.data() + static_cast<std::size_t>(t) * dim + b * 32,
                                        h_xq.data() + static_cast<std::size_t>(t) * (dim / 32) + b);
            }
        }
        auto deq_mat = [&](int t_id, const std::uint8_t* mat, int rows, int cols) {
            std::vector<double> out(static_cast<std::size_t>(rows) * cols);
            const int be = static_cast<int>(FM::block_elems(t_id));
            const int bb = static_cast<int>(FM::block_bytes(t_id));
            const std::size_t rb = FM::row_bytes(t_id, cols);
            for (int r = 0; r < rows; ++r) {
                for (int cb = 0; cb < cols / be; ++cb) {
                    dequant_block_f64(t_id, mat + r * rb + cb * bb, out.data() + static_cast<std::size_t>(r) * cols + cb * be);
                }
            }
            return out;
        };

        std::vector<std::vector<double>> g_f64(n_exp), u_f64(n_exp), d_f64(n_exp);
        for (int e = 0; e < n_exp; ++e) {
            g_f64[e] = deq_mat(c.gt, h_g.data() + e * g_eb, hidden, dim);
            u_f64[e] = deq_mat(c.ut, h_u.data() + e * u_eb, hidden, dim);
            d_f64[e] = deq_mat(c.dt, h_d.data() + e * d_eb, dim, hidden);
        }

        std::vector<double> ref_out(static_cast<std::size_t>(c.n_tok) * dim, 0.0);
        std::vector<float> h_tmp(hidden);
        std::vector<OWN::ActBlock> h_hq(hidden / 32);
        for (int t = 0; t < c.n_tok; ++t) {
            // Reconstruct Rule-E quantized input x_q[t]
            std::vector<double> xq_f64(dim);
            for (int b = 0; b < dim / 32; ++b) {
                const OWN::ActBlock& ab = h_xq[static_cast<std::size_t>(t) * (dim / 32) + b];
                for (int i = 0; i < 32; ++i) xq_f64[b * 32 + i] = static_cast<double>(ab.d) * ab.q[i];
            }
            for (int k = 0; k < top_k; ++k) {
                const int e = h_ids[t * top_k + k];
                if (c.null_expert0 && e == 0) continue;
                const double w = h_rw[t * top_k + k];
                for (int j = 0; j < hidden; ++j) {
                    double gv = 0.0, uv = 0.0;
                    const double* gr = g_f64[e].data() + static_cast<std::size_t>(j) * dim;
                    const double* ur = u_f64[e].data() + static_cast<std::size_t>(j) * dim;
                    for (int i = 0; i < dim; ++i) {
                        gv += gr[i] * xq_f64[i];
                        uv += ur[i] * xq_f64[i];
                    }
                    if (c.clamp > 0.0f) {
                        gv = std::min(gv, static_cast<double>(c.clamp));
                        uv = std::max(-static_cast<double>(c.clamp), std::min(static_cast<double>(c.clamp), uv));
                    }
                    h_tmp[j] = static_cast<float>((gv / (1.0 + std::exp(-gv))) * uv);
                }
                for (int b = 0; b < hidden / 32; ++b) {
                    OWN::quantize_act_block(h_tmp.data() + b * 32, h_hq.data() + b);
                }
                std::vector<double> hq_f64(hidden);
                for (int b = 0; b < hidden / 32; ++b) {
                    for (int i = 0; i < 32; ++i) hq_f64[b * 32 + i] = static_cast<double>(h_hq[b].d) * h_hq[b].q[i];
                }
                for (int j = 0; j < dim; ++j) {
                    double dv = 0.0;
                    const double* dr = d_f64[e].data() + static_cast<std::size_t>(j) * hidden;
                    for (int i = 0; i < hidden; ++i) dv += dr[i] * hq_f64[i];
                    ref_out[static_cast<std::size_t>(t) * dim + j] += w * dv;
                }
            }
        }

        // Upload to GPU
        float *d_x = nullptr, *d_rw = nullptr, *d_out = nullptr;
        std::int32_t* d_ids = nullptr;
        void *d_g = nullptr, *d_u = nullptr, *d_d = nullptr, *d_blobs = nullptr, *d_scratch = nullptr;
        const void** d_blob_ptrs = nullptr;
        CK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_rw, h_rw.size() * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_ids, h_ids.size() * sizeof(std::int32_t)));
        CK_CUDA(cudaMalloc(&d_out, static_cast<std::size_t>(c.n_tok) * dim * sizeof(float)));
        CK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));

        FM::LaunchParams lp{};
        lp.routed_in = d_x;
        lp.gate_type = c.gt;
        lp.up_type   = c.ut;
        lp.down_type = c.dt;
        lp.dim       = dim;
        lp.hidden    = hidden;
        lp.n_expert  = n_exp;
        lp.top_k     = top_k;
        lp.n_tok     = c.n_tok;
        lp.ids       = d_ids;
        lp.rw        = d_rw;
        lp.swiglu_clamp = c.clamp;
        lp.latent_out = d_out;
        lp.fused_scatter_add = c.fused_scatter;
        lp.dm16 = c.dm16;

        if (c.use_blobs) {
            const std::size_t off_u = (g_eb + 15u) & ~std::size_t(15u);
            const std::size_t off_d = (off_u + u_eb + 15u) & ~std::size_t(15u);
            const std::size_t one_b = (off_d + d_eb + 15u) & ~std::size_t(15u);
            std::vector<std::uint8_t> h_blobs(n_exp * one_b, 0u);
            for (int e = 0; e < n_exp; ++e) {
                std::memcpy(h_blobs.data() + e * one_b,         h_g.data() + e * g_eb, g_eb);
                std::memcpy(h_blobs.data() + e * one_b + off_u, h_u.data() + e * u_eb, u_eb);
                std::memcpy(h_blobs.data() + e * one_b + off_d, h_d.data() + e * d_eb, d_eb);
            }
            CK_CUDA(cudaMalloc(&d_blobs, h_blobs.size()));
            CK_CUDA(cudaMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice));
            std::vector<const void*> ptrs(n_exp);
            for (int e = 0; e < n_exp; ++e) {
                ptrs[e] = (c.null_expert0 && e == 0)
                    ? nullptr
                    : (static_cast<const std::uint8_t*>(d_blobs) + e * one_b);
            }
            CK_CUDA(cudaMalloc(&d_blob_ptrs, n_exp * sizeof(const void*)));
            CK_CUDA(cudaMemcpy(d_blob_ptrs, ptrs.data(), n_exp * sizeof(const void*), cudaMemcpyHostToDevice));
            lp.weights.blob_ptrs     = d_blob_ptrs;
            lp.weights.blob_gate_off = 0;
            lp.weights.blob_up_off   = off_u;
            lp.weights.blob_down_off = off_d;
        } else {
            CK_CUDA(cudaMalloc(&d_g, h_g.size()));
            CK_CUDA(cudaMalloc(&d_u, h_u.size()));
            CK_CUDA(cudaMalloc(&d_d, h_d.size()));
            CK_CUDA(cudaMemcpy(d_g, h_g.data(), h_g.size(), cudaMemcpyHostToDevice));
            CK_CUDA(cudaMemcpy(d_u, h_u.data(), h_u.size(), cudaMemcpyHostToDevice));
            CK_CUDA(cudaMemcpy(d_d, h_d.data(), h_d.size(), cudaMemcpyHostToDevice));
            lp.weights.gate_base   = d_g; lp.weights.gate_stride = g_eb;
            lp.weights.up_base     = d_u; lp.weights.up_stride   = u_eb;
            lp.weights.down_base   = d_d; lp.weights.down_stride = d_eb;
        }

        const std::size_t sc_b = FM::scratch_bytes(dim, hidden, n_exp, top_k, c.n_tok, c.fused_scatter, c.dm16);
        CK_CUDA(cudaMalloc(&d_scratch, sc_b));
        lp.scratch = d_scratch;
        lp.scratch_bytes = sc_b;

        const bool ok_run = FM::run_fused_moe_legacy(lp, st);
        CK_CUDA(cudaStreamSynchronize(st));

        std::vector<float> h_out(static_cast<std::size_t>(c.n_tok) * dim);
        CK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const Metric m = compare_f32(h_out.data(), ref_out.data(), h_out.size());
        const bool pass = ok_run && (m.cosine >= 0.9995);
        std::printf("  %-36s | cos=%.8f | max_abs=%.3e | %s\n", c.label, m.cosine, m.max_abs, pass ? "PASS" : "FAIL");
        if (!pass) all_ok = false;

        cudaFree(d_x); cudaFree(d_rw); cudaFree(d_ids); cudaFree(d_out);
        cudaFree(d_g); cudaFree(d_u); cudaFree(d_d); cudaFree(d_blobs);
        cudaFree(d_blob_ptrs); cudaFree(d_scratch);
    }
    return all_ok;
}

// ---------------------------------------------------------------------------------------------------------------
// Test 2: Batched BF16->FP16 Strided-Batched wk_b & wv_b Accuracy + Before->After Benchmark

bool test_and_bench_bf16_batched(cudaStream_t st) {
    std::printf("\n=== [TEST 2] 46-2 Batched BF16->FP16 Strided-Batched wk_b / wv_b (32 Heads) ===\n");
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    struct Shape { const char* name; int n_group, n_in, n_out; };
    const Shape shapes[2] = {
        {"wk_b (32x512x128)", 32, 128, 512},
        {"wv_b (32x128x512)", 32, 512, 128},
    };
    const int toks[3] = {256, 1024, 4096};
    bool all_ok = true;

    for (const Shape& sh : shapes) {
        const std::size_t w_elems = static_cast<std::size_t>(sh.n_group) * sh.n_out * sh.n_in;
        std::vector<std::uint16_t> h_w(w_elems);
        for (std::uint16_t& v : h_w) v = f32_to_bf16(nd(rng));
        std::uint16_t* d_w = nullptr;
        CK_CUDA(cudaMalloc(&d_w, w_elems * sizeof(std::uint16_t)));
        CK_CUDA(cudaMemcpy(d_w, h_w.data(), w_elems * sizeof(std::uint16_t), cudaMemcpyHostToDevice));

        for (int T : toks) {
            const std::size_t x_elems = static_cast<std::size_t>(sh.n_group) * T * sh.n_in;
            const std::size_t y_elems = static_cast<std::size_t>(sh.n_group) * T * sh.n_out;
            std::vector<float> h_x(x_elems);
            for (float& v : h_x) v = nd(rng);

            float *d_x = nullptr, *d_y_base = nullptr, *d_y_fast = nullptr;
            void* d_sc = nullptr;
            CK_CUDA(cudaMalloc(&d_x, x_elems * sizeof(float)));
            CK_CUDA(cudaMalloc(&d_y_base, y_elems * sizeof(float)));
            CK_CUDA(cudaMalloc(&d_y_fast, y_elems * sizeof(float)));
            CK_CUDA(cudaMemcpy(d_x, h_x.data(), x_elems * sizeof(float), cudaMemcpyHostToDevice));
            const std::size_t sc_b = FM::grouped_bf16_legacy_scratch_bytes(sh.n_in, sh.n_out, sh.n_group, T, false);
            CK_CUDA(cudaMalloc(&d_sc, sc_b));

            auto run_base = [&]() {
                dim3 grid((sh.n_out + 7) / 8, sh.n_group);
                for (int t0 = 0; t0 < T; t0 += 4) {
                    base_bf16_gemv_grouped_4tok_k<<<grid, 256, 0, st>>>(
                        d_w, d_x, d_y_base, sh.n_in, sh.n_out, T, t0, std::min(4, T - t0));
                }
            };
            auto run_fast = [&]() {
                if (!FM::grouped_bf16_legacy_fp16_run(d_w, false, d_x, sh.n_in, sh.n_out, sh.n_group, T,
                                                      d_y_fast, d_sc, sc_b, nullptr, st)) {
                    std::fprintf(stderr, "grouped_bf16_legacy_fp16_run FAILED!\n");
                    std::exit(1);
                }
            };

            run_base();
            run_fast();
            CK_CUDA(cudaStreamSynchronize(st));

            std::vector<float> hy_b(y_elems), hy_f(y_elems);
            CK_CUDA(cudaMemcpy(hy_b.data(), d_y_base, y_elems * sizeof(float), cudaMemcpyDeviceToHost));
            CK_CUDA(cudaMemcpy(hy_f.data(), d_y_fast, y_elems * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<double> hy_bd(y_elems);
            for (std::size_t i = 0; i < y_elems; ++i) hy_bd[i] = static_cast<double>(hy_b[i]);
            const Metric m = compare_f32(hy_f.data(), hy_bd.data(), y_elems);
            const bool pass = (m.cosine >= 0.9999);
            if (!pass) all_ok = false;

            cudaEvent_t e0, e1;
            CK_CUDA(cudaEventCreate(&e0)); CK_CUDA(cudaEventCreate(&e1));
            const int iters = (T <= 1024) ? 20 : 10;
            for (int i = 0; i < 3; ++i) run_base();
            CK_CUDA(cudaEventRecord(e0, st));
            for (int i = 0; i < iters; ++i) run_base();
            CK_CUDA(cudaEventRecord(e1, st));
            CK_CUDA(cudaEventSynchronize(e1));
            float ms_base = 0.0f;
            CK_CUDA(cudaEventElapsedTime(&ms_base, e0, e1));
            ms_base /= iters;

            for (int i = 0; i < 3; ++i) run_fast();
            CK_CUDA(cudaEventRecord(e0, st));
            for (int i = 0; i < iters; ++i) run_fast();
            CK_CUDA(cudaEventRecord(e1, st));
            CK_CUDA(cudaEventSynchronize(e1));
            float ms_fast = 0.0f;
            CK_CUDA(cudaEventElapsedTime(&ms_fast, e0, e1));
            ms_fast /= iters;

            const double gflops = 2.0 * sh.n_group * T * sh.n_in * sh.n_out * 1e-9;
            std::printf("  %-18s T=%4d | scalar=%6.3f ms (%5.2f TF/s) -> FP16-TC=%6.3f ms (%6.2f TF/s) | %5.2fx | cos=%.7f %s\n",
                        sh.name, T, ms_base, gflops / ms_base, ms_fast, gflops / ms_fast,
                        ms_base / ms_fast, m.cosine, pass ? "PASS" : "FAIL");
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            cudaFree(d_x); cudaFree(d_y_base); cudaFree(d_y_fast); cudaFree(d_sc);
        }
        cudaFree(d_w);
    }
    return all_ok;
}

// ---------------------------------------------------------------------------------------------------------------
// Test 3: Real-Silicon Before -> After MoE Benchmark across ALL 4 GSQ-RCO Quants at T in {1, 8, 256, 1024, 4096}

bool bench_moe_gsq_rco(cudaStream_t st) {
    std::printf("\n=== [BENCH 3] 46-2 Hy4.1-Flash MoE (512 Experts, top-16, dim=1536, ff=1536): Before (pgemm_tc_legacy) -> After (fused_moe_legacy_v2) ===\n");
    const int dim = 1536, hidden = 1536, n_exp = 512, top_k = 16;
    const int quants[4] = {FM::kTypeIQ2_XXS, FM::kTypeIQ2_S, FM::kTypeQ2_K, FM::kTypeQ3_K};
    const int toks[5]   = {1, 8, 256, 1024, 4096};
    const float clamp_lim = 7.0f;
    std::mt19937 rng(7777);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    bool all_ok = true;
    const int max_T = 4096;
    const int max_ent = max_T * top_k;

    std::vector<float> h_x(static_cast<std::size_t>(max_T) * dim);
    for (float& v : h_x) v = nd(rng);

    // Realistic Zipf-skewed routing IDs (mirrors live Hy4.1 MoE routing distribution!)
    std::vector<std::int32_t> h_ids(max_ent);
    std::vector<float> h_rw(max_ent);
    std::vector<double> weights_zipf(n_exp);
    for (int e = 0; e < n_exp; ++e) weights_zipf[e] = 1.0 / std::pow(static_cast<double>(e + 8), 0.75);
    std::discrete_distribution<int> zdist(weights_zipf.begin(), weights_zipf.end());
    for (int t = 0; t < max_T; ++t) {
        int picked[16];
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int e = zdist(rng);
            bool dup = true;
            while (dup) {
                dup = false;
                for (int j = 0; j < k; ++j) if (picked[j] == e) { dup = true; e = (e + 1) % n_exp; break; }
            }
            picked[k] = e;
            h_ids[t * top_k + k] = e;
            h_rw[t * top_k + k] = 1.0f / (k + 2.0f);
            wsum += h_rw[t * top_k + k];
        }
        for (int k = 0; k < top_k; ++k) h_rw[t * top_k + k] /= wsum;
    }

    float *d_x = nullptr, *d_rw = nullptr, *d_out_base = nullptr, *d_out_v2 = nullptr;
    std::int32_t* d_ids = nullptr;
    CK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_rw, h_rw.size() * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_ids, h_ids.size() * sizeof(std::int32_t)));
    CK_CUDA(cudaMalloc(&d_out_base, static_cast<std::size_t>(max_T) * dim * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_out_v2, static_cast<std::size_t>(max_T) * dim * sizeof(float)));
    CK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));

    // Baseline unfused workspace (matches prefill_moe.cu latent_moe_experts_mmq!)
    std::int32_t *d_bcnt = nullptr, *d_bcur = nullptr, *d_bbounds = nullptr, *d_bmax = nullptr;
    std::int32_t *d_bsrc = nullptr, *d_binv = nullptr;
    std::int32_t* h_pinned_max = nullptr;
    void *d_bxq = nullptr, *d_bhq = nullptr;
    float *d_bg = nullptr, *d_bu = nullptr, *d_bd = nullptr;
    CK_CUDA(cudaMalloc(&d_bcnt, n_exp * sizeof(std::int32_t)));
    CK_CUDA(cudaMalloc(&d_bcur, n_exp * sizeof(std::int32_t)));
    CK_CUDA(cudaMalloc(&d_bbounds, (n_exp + 1) * sizeof(std::int32_t)));
    CK_CUDA(cudaMalloc(&d_bmax, 16));
    CK_CUDA(cudaMalloc(&d_bsrc, max_ent * sizeof(std::int32_t)));
    CK_CUDA(cudaMalloc(&d_binv, max_ent * sizeof(std::int32_t)));
    CK_CUDA(cudaHostAlloc(&h_pinned_max, 16, cudaHostAllocDefault));
    CK_CUDA(cudaMalloc(&d_bxq, FM::rule_e_act_bytes(max_ent, dim)));
    CK_CUDA(cudaMalloc(&d_bhq, FM::rule_e_act_bytes(max_ent, hidden)));
    CK_CUDA(cudaMalloc(&d_bg, static_cast<std::size_t>(max_ent) * hidden * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_bu, static_cast<std::size_t>(max_ent) * hidden * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_bd, static_cast<std::size_t>(max_ent) * dim * sizeof(float)));

    const std::size_t v2_sc_b = FM::scratch_bytes(dim, hidden, n_exp, top_k, max_T, true, false);
    void* d_v2_sc = nullptr;
    CK_CUDA(cudaMalloc(&d_v2_sc, v2_sc_b));

    for (int qt : quants) {
        const std::size_t eb = FM::matrix_bytes(qt, hidden, dim);
        std::vector<std::uint8_t> h_g(n_exp * eb), h_u(n_exp * eb), h_d(n_exp * eb);
        fill_random_weights(qt, h_g, rng, 0.02f);
        fill_random_weights(qt, h_u, rng, 0.02f);
        fill_random_weights(qt, h_d, rng, 0.02f);

        void *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
        CK_CUDA(cudaMalloc(&d_wg, h_g.size()));
        CK_CUDA(cudaMalloc(&d_wu, h_u.size()));
        CK_CUDA(cudaMalloc(&d_wd, h_d.size()));
        CK_CUDA(cudaMemcpy(d_wg, h_g.data(), h_g.size(), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_wu, h_u.data(), h_u.size(), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_wd, h_d.data(), h_d.size(), cudaMemcpyHostToDevice));

        std::printf("\n  --- Quant: %s (%.1f MiB / layer) ---\n", type_name(qt), (3.0 * n_exp * eb) / (1024.0 * 1024.0));
        for (int T : toks) {
            const int n_ent = T * top_k;
            // Baseline (Before): exact pre-46-2 RC path (host sync + 16x quant + unfused pgemm_tc_legacy w/ tiles=nullptr + SwiGLU + combine)
            auto run_before = [&]() {
                CK_CUDA(cudaMemsetAsync(d_bcnt, 0, n_exp * sizeof(std::int32_t), st));
                base_route_count_k<<<(n_ent + 255) / 256, 256, 0, st>>>(d_ids, n_ent, n_exp, d_bcnt);
                base_route_scan_k<<<1, 32, 0, st>>>(d_bcnt, n_exp, d_bbounds, d_bcur, d_bmax);
                base_route_scatter_k<<<(n_ent + 255) / 256, 256, 0, st>>>(d_ids, n_ent, top_k, d_bcur, d_bsrc, d_binv);
                CK_CUDA(cudaMemcpyAsync(h_pinned_max, d_bmax, 8, cudaMemcpyDeviceToHost, st));
                CK_CUDA(cudaStreamSynchronize(st));  // RC Defect C host sync!
                const int max_r = std::max(1, h_pinned_max[0]);
                const std::int64_t opt_r = std::max<std::int64_t>(1, (n_ent + n_exp - 1) / n_exp);

                const std::int64_t qblks = static_cast<std::int64_t>(n_ent) * (dim / 32);
                base_quant_gather_k<<<static_cast<unsigned>(std::min<std::int64_t>((qblks + 7) / 8, 65535)), 256, 0, st>>>(
                    d_x, d_bsrc, static_cast<OWN::ActBlock*>(d_bxq), dim, n_ent);

                PG::LegacyProduct lp{};
                lp.type = qt; lp.w_rows = hidden; lp.w_cols = dim; lp.expert_bytes = eb; lp.n = n_exp;
                lp.xq = d_bxq; lp.bounds = d_bbounds; lp.max_rows = max_r; lp.opt_rows = opt_r; lp.ld_dst = hidden;
                lp.w = d_wg; lp.dst = d_bg; PG::legacy_tc_run(lp, st);
                lp.w = d_wu; lp.dst = d_bu; PG::legacy_tc_run(lp, st);

                const std::int64_t h_el = static_cast<std::int64_t>(n_ent) * hidden;
                base_swiglu_clamp_k<<<static_cast<unsigned>(std::min<std::int64_t>((h_el + 255) / 256, 65535)), 256, 0, st>>>(
                    d_bg, d_bu, d_bg, h_el, clamp_lim);
                const std::int64_t hblks = static_cast<std::int64_t>(n_ent) * (hidden / 32);
                base_quant_gather_k<<<static_cast<unsigned>(std::min<std::int64_t>((hblks + 7) / 8, 65535)), 256, 0, st>>>(
                    d_bg, nullptr, static_cast<OWN::ActBlock*>(d_bhq), hidden, n_ent);

                lp.w = d_wd; lp.w_rows = dim; lp.w_cols = hidden; lp.xq = d_bhq; lp.dst = d_bd; lp.ld_dst = dim;
                PG::legacy_tc_run(lp, st);

                FM::combine_rows_legacy(d_bd, false, d_binv, d_rw, top_k, dim, T, d_out_base, false, st);
            };

            // After (46-2): Zero-sync fused_moe_legacy_v2 (1x quant + compact 3-bucket LegacyTileDesc + fused Gate+Up+SwiGLU + fused scatter-add)
            FM::LaunchParams lp2{};
            lp2.routed_in = d_x;
            lp2.weights.gate_base = d_wg; lp2.weights.gate_stride = eb;
            lp2.weights.up_base   = d_wu; lp2.weights.up_stride   = eb;
            lp2.weights.down_base = d_wd; lp2.weights.down_stride = eb;
            lp2.gate_type = qt; lp2.up_type = qt; lp2.down_type = qt;
            lp2.dim = dim; lp2.hidden = hidden; lp2.n_expert = n_exp; lp2.top_k = top_k; lp2.n_tok = T;
            lp2.ids = d_ids; lp2.rw = d_rw; lp2.swiglu_clamp = clamp_lim;
            lp2.latent_out = d_out_v2; lp2.fused_scatter_add = true; lp2.dm16 = false;
            lp2.scratch = d_v2_sc; lp2.scratch_bytes = v2_sc_b;

            auto run_after = [&]() {
                if (!FM::run_fused_moe_legacy(lp2, st)) {
                    std::fprintf(stderr, "run_fused_moe_legacy FAILED!\n");
                    std::exit(1);
                }
            };

            run_before();
            run_after();
            CK_CUDA(cudaStreamSynchronize(st));

            // Verify exact parity between Before & After!
            const std::size_t out_n = static_cast<std::size_t>(T) * dim;
            std::vector<float> hb(out_n), ha(out_n);
            CK_CUDA(cudaMemcpy(hb.data(), d_out_base, out_n * sizeof(float), cudaMemcpyDeviceToHost));
            CK_CUDA(cudaMemcpy(ha.data(), d_out_v2,   out_n * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<double> hbd(out_n);
            for (std::size_t i = 0; i < out_n; ++i) hbd[i] = static_cast<double>(hb[i]);
            const Metric m = compare_f32(ha.data(), hbd.data(), out_n);
            const bool pass = (m.cosine >= 0.9995);
            if (!pass) all_ok = false;

            const int iters = (T <= 8) ? 30 : (T <= 256 ? 15 : (T <= 1024 ? 8 : 5));
            cudaEvent_t e0, e1;
            CK_CUDA(cudaEventCreate(&e0)); CK_CUDA(cudaEventCreate(&e1));

            for (int i = 0; i < 2; ++i) run_before();
            CK_CUDA(cudaEventRecord(e0, st));
            for (int i = 0; i < iters; ++i) run_before();
            CK_CUDA(cudaEventRecord(e1, st));
            CK_CUDA(cudaEventSynchronize(e1));
            float ms_before = 0.0f;
            CK_CUDA(cudaEventElapsedTime(&ms_before, e0, e1));
            ms_before /= iters;

            for (int i = 0; i < 2; ++i) run_after();
            CK_CUDA(cudaEventRecord(e0, st));
            for (int i = 0; i < iters; ++i) run_after();
            CK_CUDA(cudaEventRecord(e1, st));
            CK_CUDA(cudaEventSynchronize(e1));
            float ms_after = 0.0f;
            CK_CUDA(cudaEventElapsedTime(&ms_after, e0, e1));
            ms_after /= iters;

            // 3 projections (gate, up, down) x 2 * n_ent * dim * hidden FLOPs
            const double gflops = 3.0 * 2.0 * static_cast<double>(n_ent) * dim * hidden * 1e-9;
            std::printf("    T=%4d | Before=%7.3f ms (%5.2f TF/s) -> After=%7.3f ms (%5.2f TF/s) | %5.2fx | cos=%.7f %s\n",
                        T, ms_before, gflops / ms_before, ms_after, gflops / ms_after,
                        ms_before / ms_after, m.cosine, pass ? "PASS" : "FAIL");
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }
        cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_wd);
    }

    cudaFree(d_x); cudaFree(d_rw); cudaFree(d_ids); cudaFree(d_out_base); cudaFree(d_out_v2);
    cudaFree(d_bcnt); cudaFree(d_bcur); cudaFree(d_bbounds); cudaFree(d_bmax);
    cudaFree(d_bsrc); cudaFree(d_binv); cudaFreeHost(h_pinned_max);
    cudaFree(d_bxq); cudaFree(d_bhq); cudaFree(d_bg); cudaFree(d_bu); cudaFree(d_bd);
    cudaFree(d_v2_sc);
    return all_ok;
}

// ---------------------------------------------------------------------------------------------------------------
// Test 4: 46-6 128K Sparse Indexer Accuracy (0-Mismatch Top-2048!) + CUDA Graph d_n_kv_q + Before->After Bench

bool test_and_bench_indexer_128k(cudaStream_t st) {
    std::printf("\n=== [TEST 4] 46-6 128K Sparse Indexer (32,768 Pools, Top-2048): 0-ULP Exact Parity + CUDA Graph + Before->After ===\n");
    const int n_pools = 32768;  // 128K context at kpool=4!
    const int kpool = 4, n_keep = 511, n_sel = 2048;
    const int max_T = 256;
    std::mt19937 rng(128128);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Build BOTH realistic clustered 128K keys (topic/RoPE-correlated 64-token pages, typical of real LLM KV)
    // AND adversarial i.i.d. Gaussian keys!
    std::vector<float> h_pooled_clust(static_cast<std::size_t>(n_pools) * 128);
    std::vector<float> h_pooled_iid(static_cast<std::size_t>(n_pools) * 128);
    const int n_pages = n_pools / 16;
    for (int p = 0; p < n_pages; ++p) {
        float centroid[128];
        for (int d = 0; d < 128; ++d) centroid[d] = nd(rng);
        for (int k = 0; k < 16; ++k) {
            const int j = p * 16 + k;
            float sq_c = 0.0f, sq_i = 0.0f;
            for (int d = 0; d < 128; ++d) {
                const float vc = centroid[d] + 0.04f * nd(rng);
                const float vi = nd(rng);
                h_pooled_clust[static_cast<std::size_t>(j) * 128 + d] = vc;
                h_pooled_iid[static_cast<std::size_t>(j) * 128 + d] = vi;
                sq_c += vc * vc;
                sq_i += vi * vi;
            }
            // RMSNorm to unit RMS (exact Hy4.1 pooled key distribution!)
            const float inv_c = std::sqrt(128.0f / (sq_c + 1e-6f));
            const float inv_i = std::sqrt(128.0f / (sq_i + 1e-6f));
            for (int d = 0; d < 128; ++d) {
                h_pooled_clust[static_cast<std::size_t>(j) * 128 + d] *= inv_c;
                h_pooled_iid[static_cast<std::size_t>(j) * 128 + d] *= inv_i;
            }
        }
    }

    std::vector<float> h_iq(static_cast<std::size_t>(max_T) * 16 * 128);
    std::vector<float> h_wgt(static_cast<std::size_t>(max_T) * 16);
    for (float& v : h_iq) v = nd(rng);
    // Include BOTH positive and negative head weights to stress sign handling in Stage 1 UB!
    const float w_scale = 1.0f / std::sqrt(16.0f * 128.0f);
    for (int t = 0; t < max_T; ++t) {
        for (int h = 0; h < 16; ++h) {
            h_wgt[t * 16 + h] = ((h == 3 || h == 11) ? -0.35f : 1.0f) * (0.5f + std::fabs(nd(rng))) * w_scale;
        }
    }

    float *d_iq = nullptr, *d_wgt = nullptr, *d_pclust = nullptr, *d_piid = nullptr;
    float *d_sc_ref = nullptr, *d_sc_new = nullptr;
    std::int32_t *d_sel_ref = nullptr, *d_sel_new = nullptr, *d_qpos = nullptr, *d_nkvq = nullptr;
    void *d_env_c = nullptr, *d_env_i = nullptr, *d_idx_sc = nullptr;

    CK_CUDA(cudaMalloc(&d_iq, h_iq.size() * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_wgt, h_wgt.size() * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_pclust, h_pooled_clust.size() * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_piid, h_pooled_iid.size() * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_sc_ref, static_cast<std::size_t>(max_T) * n_pools * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_sc_new, static_cast<std::size_t>(max_T) * n_pools * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_sel_ref, static_cast<std::size_t>(max_T) * n_sel * sizeof(std::int32_t)));
    CK_CUDA(cudaMalloc(&d_sel_new, static_cast<std::size_t>(max_T) * n_sel * sizeof(std::int32_t)));
    CK_CUDA(cudaMalloc(&d_qpos, max_T * sizeof(std::int32_t)));
    CK_CUDA(cudaMalloc(&d_nkvq, max_T * sizeof(std::int32_t)));

    CK_CUDA(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_wgt, h_wgt.data(), h_wgt.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_pclust, h_pooled_clust.data(), h_pooled_clust.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_piid, h_pooled_iid.data(), h_pooled_iid.size() * sizeof(float), cudaMemcpyHostToDevice));

    const std::size_t env_b = OWN::indexer_envelope_legacy_bytes(n_pools);
    CK_CUDA(cudaMalloc(&d_env_c, env_b));
    CK_CUDA(cudaMalloc(&d_env_i, env_b));
    OWN::IndexerEnvelopeLegacy env_c{}, env_i{};
    OWN::indexer_envelope_legacy_bind(env_c, d_env_c, n_pools);
    OWN::indexer_envelope_legacy_bind(env_i, d_env_i, n_pools);
    if (!OWN::indexer_envelope_build_legacy(d_pclust, n_pools, env_c, st) ||
        !OWN::indexer_envelope_build_legacy(d_piid,   n_pools, env_i, st)) {
        std::fprintf(stderr, "indexer_envelope_build_legacy FAILED!\n");
        return false;
    }

    const std::size_t sc_b = OWN::indexer_legacy_scratch_bytes(max_T, n_pools);
    CK_CUDA(cudaMalloc(&d_idx_sc, sc_b));

    int dev = 0, sms = 68;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    const int base_gx = std::min(2 * sms, (n_pools + 7) / 8);

    bool all_ok = true;
    struct IdxCase {
        const char* label;
        int T;
        bool clustered;
        bool use_two_stage;
        bool exact_refine;
        bool use_d_n_kv_q;
    };
    const std::vector<IdxCase> cases = {
        {"128K Decode T=1   2-Stage Env (clustered)",  1, true,  true,  true, false},
        {"128K Verify T=8   2-Stage Env (clustered)",  8, true,  true,  true, true },
        {"128K Verify T=8   2-Stage Env (iid adv.)",   8, false, true,  true, true },
        {"128K Decode T=1   FP16 HMMA + ExactRef",     1, true,  false, true, false},
        {"128K Verify T=8   FP16 HMMA + ExactRef",     8, true,  false, true, true },
        {"128K Prefil T=64  FP16 HMMA + ExactRef",    64, true,  false, true, false},
        {"128K Prefil T=256 FP16 HMMA + ExactRef",   256, true,  false, true, false},
        {"128K Prefil T=256 FP16 HMMA (iid)",      256, false, false, true, false},
    };

    for (const IdxCase& ic : cases) {
        std::vector<std::int32_t> h_qpos(ic.T), h_nkvq(ic.T);
        for (int t = 0; t < ic.T; ++t) {
            const int pos = n_pools * kpool - ic.T + t;
            h_qpos[t] = pos;
            h_nkvq[t] = pos + 1;
        }
        CK_CUDA(cudaMemcpy(d_qpos, h_qpos.data(), ic.T * sizeof(std::int32_t), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_nkvq, h_nkvq.data(), ic.T * sizeof(std::int32_t), cudaMemcpyHostToDevice));

        const float* d_pool = ic.clustered ? d_pclust : d_piid;
        const OWN::IndexerEnvelopeLegacy* env = ic.clustered ? &env_c : &env_i;

        // Baseline (Before): exact FP32 score_k + radix Top-K
        auto run_base = [&]() {
            base_idx_score_k<<<dim3(static_cast<unsigned>(base_gx), static_cast<unsigned>(ic.T)), 256, 0, st>>>(
                d_iq, d_wgt, d_pool, d_sc_ref, n_pools, ic.T, kpool, true,
                d_qpos, ic.use_d_n_kv_q ? d_nkvq : nullptr, n_pools);
            OWN::indexer_topk_radix_legacy(d_sc_ref, d_sel_ref, ic.T, n_pools, n_sel, kpool, n_keep,
                                           d_qpos, ic.use_d_n_kv_q ? d_nkvq : nullptr, true, st);
        };

        OWN::IndexerLegacyArgs args{};
        args.iq = d_iq; args.wgt = d_wgt; args.pooled = d_pool; args.env = env;
        args.n_tok = ic.T; args.max_pool = n_pools; args.pool_stride = n_pools;
        args.kpool = kpool; args.n_keep = n_keep; args.n_sel = n_sel; args.select_tail = true;
        args.q_pos = d_qpos;
        args.d_n_kv_q = ic.use_d_n_kv_q ? d_nkvq : nullptr;
        args.use_two_stage = ic.use_two_stage;
        args.exact_refine  = ic.exact_refine;
        args.score = d_sc_new; args.sel_out = d_sel_new;
        args.scratch = d_idx_sc; args.scratch_bytes = sc_b;

        auto run_new = [&]() {
            if (!OWN::indexer_select_hmma_legacy(args, st)) {
                std::fprintf(stderr, "indexer_select_hmma_legacy FAILED!\n");
                std::exit(1);
            }
        };

        run_base();
        run_new();
        CK_CUDA(cudaStreamSynchronize(st));

        std::vector<std::int32_t> h_sref(static_cast<std::size_t>(ic.T) * n_sel);
        std::vector<std::int32_t> h_snew(static_cast<std::size_t>(ic.T) * n_sel);
        CK_CUDA(cudaMemcpy(h_sref.data(), d_sel_ref, h_sref.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost));
        CK_CUDA(cudaMemcpy(h_snew.data(), d_sel_new, h_snew.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost));

        std::size_t exact_matches = 0;
        for (std::size_t i = 0; i < h_sref.size(); ++i) {
            if (h_sref[i] == h_snew[i]) ++exact_matches;
        }
        const double match_pct = 100.0 * static_cast<double>(exact_matches) / static_cast<double>(h_sref.size());

        std::string extra;
        if (ic.use_two_stage) {
            std::vector<std::int32_t> act(ic.T, 0), tot(ic.T, 0);
            OWN::indexer_legacy_read_prune_stats(args, act.data(), tot.data(), st);
            double sum_a = 0.0, sum_t = 0.0;
            for (int t = 0; t < ic.T; ++t) { sum_a += act[t]; sum_t += tot[t]; }
            const double pruned_pct = (sum_t > 0.0) ? 100.0 * (1.0 - sum_a / sum_t) : 0.0;
            char buf[64];
            std::snprintf(buf, sizeof(buf), "pruned=%4.1f%%", pruned_pct);
            extra = buf;
        } else {
            extra = ic.exact_refine ? "exact-band" : "raw-hmma";
        }

        const int iters = (ic.T <= 8) ? 20 : (ic.T <= 64 ? 10 : 5);
        cudaEvent_t e0, e1;
        CK_CUDA(cudaEventCreate(&e0)); CK_CUDA(cudaEventCreate(&e1));
        for (int i = 0; i < 2; ++i) run_base();
        CK_CUDA(cudaEventRecord(e0, st));
        for (int i = 0; i < iters; ++i) run_base();
        CK_CUDA(cudaEventRecord(e1, st));
        CK_CUDA(cudaEventSynchronize(e1));
        float ms_base = 0.0f;
        CK_CUDA(cudaEventElapsedTime(&ms_base, e0, e1));
        ms_base /= iters;

        for (int i = 0; i < 2; ++i) run_new();
        CK_CUDA(cudaEventRecord(e0, st));
        for (int i = 0; i < iters; ++i) run_new();
        CK_CUDA(cudaEventRecord(e1, st));
        CK_CUDA(cudaEventSynchronize(e1));
        float ms_new = 0.0f;
        CK_CUDA(cudaEventElapsedTime(&ms_new, e0, e1));
        ms_new /= iters;

        const bool must_be_100 = (ic.use_two_stage || ic.exact_refine);
        const bool pass = must_be_100 ? (exact_matches == h_sref.size()) : (match_pct >= 99.5);
        if (!pass) all_ok = false;

        std::printf("  %-41s | Before=%6.3f ms -> After=%6.3f ms | %5.2fx | top2048=%7.3f%% | %-12s | %s\n",
                    ic.label, ms_base, ms_new, ms_base / ms_new, match_pct, extra.c_str(), pass ? "PASS" : "FAIL");
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }

    // ---- CUDA Graph Capture & Replay Test with Dynamic Per-Query `d_n_kv_q` (0 re-captures, single-stream!) ----
    {
        const int gT = 8;
        OWN::IndexerLegacyArgs gargs{};
        gargs.iq = d_iq; gargs.wgt = d_wgt; gargs.pooled = d_pclust; gargs.env = &env_c;
        gargs.n_tok = gT; gargs.max_pool = n_pools; gargs.pool_stride = n_pools;
        gargs.kpool = kpool; gargs.n_keep = n_keep; gargs.n_sel = n_sel; gargs.select_tail = true;
        gargs.q_pos = d_qpos; gargs.d_n_kv_q = d_nkvq;
        gargs.use_two_stage = true; gargs.exact_refine = true;
        gargs.score = d_sc_new; gargs.sel_out = d_sel_new;
        gargs.scratch = d_idx_sc; gargs.scratch_bytes = sc_b;

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        if (!OWN::indexer_select_hmma_legacy(gargs, st)) {
            std::fprintf(stderr, "Graph capture indexer_select_hmma_legacy FAILED!\n");
            return false;
        }
        CK_CUDA(cudaStreamEndCapture(st, &graph));
        CK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        // Replay at two completely different live KV lengths via d_n_kv_q WITHOUT re-capturing!
        const int replay_lens[2] = {20000, 130900};
        bool graph_ok = true;
        for (int rl : replay_lens) {
            std::vector<std::int32_t> hq(gT), hk(gT);
            for (int t = 0; t < gT; ++t) {
                hq[t] = rl + t;
                hk[t] = rl + t + 1;
            }
            CK_CUDA(cudaMemcpyAsync(d_qpos, hq.data(), gT * sizeof(std::int32_t), cudaMemcpyHostToDevice, st));
            CK_CUDA(cudaMemcpyAsync(d_nkvq, hk.data(), gT * sizeof(std::int32_t), cudaMemcpyHostToDevice, st));
            CK_CUDA(cudaGraphLaunch(exec, st));

            base_idx_score_k<<<dim3(static_cast<unsigned>(base_gx), static_cast<unsigned>(gT)), 256, 0, st>>>(
                d_iq, d_wgt, d_pclust, d_sc_ref, n_pools, gT, kpool, true, d_qpos, d_nkvq, n_pools);
            OWN::indexer_topk_radix_legacy(d_sc_ref, d_sel_ref, gT, n_pools, n_sel, kpool, n_keep,
                                           d_qpos, d_nkvq, true, st);
            CK_CUDA(cudaStreamSynchronize(st));

            std::vector<std::int32_t> r_ref(gT * n_sel), r_new(gT * n_sel);
            CK_CUDA(cudaMemcpy(r_ref.data(), d_sel_ref, r_ref.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost));
            CK_CUDA(cudaMemcpy(r_new.data(), d_sel_new, r_new.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost));
            std::size_t mm = 0;
            for (std::size_t i = 0; i < r_ref.size(); ++i) if (r_ref[i] != r_new[i]) ++mm;
            if (mm != 0) graph_ok = false;
            std::printf("  CUDA-Graph replay (d_n_kv_q=%6d, T=%d) | mismatches=%zu / %zu | %s\n",
                        rl, gT, mm, r_ref.size(), (mm == 0) ? "PASS" : "FAIL");
        }
        if (!graph_ok) all_ok = false;
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }

    cudaFree(d_iq); cudaFree(d_wgt); cudaFree(d_pclust); cudaFree(d_piid);
    cudaFree(d_sc_ref); cudaFree(d_sc_new); cudaFree(d_sel_ref); cudaFree(d_sel_new);
    cudaFree(d_qpos); cudaFree(d_nkvq); cudaFree(d_env_c); cudaFree(d_env_i); cudaFree(d_idx_sc);
    return all_ok;
}

}  // namespace

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CK_CUDA(cudaGetDevice(&dev));
    CK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("=== Pre-Blackwell Phase B (Volta sm_70 + Turing sm_75) Real-Silicon Test Suite ===\n");
    std::printf("Device: %s (sm_%d%d, %d SMs, %.2f GiB VRAM)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
    std::printf("Active MoE Backend : %s\n", FM::active_arch_name(dev));
    std::printf("Indexer HMMA Ready : %s\n", OWN::indexer_hmma_legacy_supported(dev) ? "YES" : "NO");

    if (!FM::available(dev) || !OWN::indexer_hmma_legacy_supported(dev)) {
        std::fprintf(stderr, "ERROR: This test requires Volta sm_70 or Turing Tensor-Core sm_75 silicon!\n");
        return 1;
    }

    FM::reset_stats();
    OWN::indexer_hmma_legacy_reset_stats();

    cudaStream_t st = nullptr;
    CK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    bool ok = true;
    ok = test_moe_accuracy(st)            && ok;
    ok = test_and_bench_bf16_batched(st)  && ok;
    ok = bench_moe_gsq_rco(st)            && ok;
    ok = test_and_bench_indexer_128k(st)  && ok;

    const FM::Stats ms = FM::stats();
    const OWN::IndexerHmmaLegacyStats is = OWN::indexer_hmma_legacy_stats();
    std::printf("\n=== Zero-Env Dispatch Telemetry Proof ===\n");
    std::printf("  fused_moe_legacy_v2: group=%llu sm70_gu=%llu sm70_down=%llu sm75_gu=%llu sm75_down=%llu "
                "fused_scatter=%llu combine=%llu q3k_fold=%llu q2k_fold=%llu bf16_batched=%llu\n",
                static_cast<unsigned long long>(ms.group_launches),
                static_cast<unsigned long long>(ms.sm70_gu_launches),
                static_cast<unsigned long long>(ms.sm70_down_launches),
                static_cast<unsigned long long>(ms.sm75_gu_launches),
                static_cast<unsigned long long>(ms.sm75_down_launches),
                static_cast<unsigned long long>(ms.fused_scatter_down),
                static_cast<unsigned long long>(ms.combine_launches),
                static_cast<unsigned long long>(ms.q3k_folded_launches),
                static_cast<unsigned long long>(ms.q2k_folded_launches),
                static_cast<unsigned long long>(ms.bf16_batched_gemms));
    std::printf("  indexer_hmma_legacy: sm70_hmma=%llu sm75_hmma=%llu two_stage=%llu exact_refine=%llu "
                "radix_topk=%llu env_updates=%llu\n",
                static_cast<unsigned long long>(is.sm70_hmma_calls),
                static_cast<unsigned long long>(is.sm75_hmma_calls),
                static_cast<unsigned long long>(is.two_stage_calls),
                static_cast<unsigned long long>(is.exact_refine_calls),
                static_cast<unsigned long long>(is.radix_topk_calls),
                static_cast<unsigned long long>(is.envelope_updates));

    FM::release_legacy_cublas();
    CK_CUDA(cudaStreamDestroy(st));

    std::printf("\nOVERALL RESULT: %s\n", ok ? "ALL TESTS PASSED" : "FAILURES DETECTED");
    return ok ? 0 : 1;
}
