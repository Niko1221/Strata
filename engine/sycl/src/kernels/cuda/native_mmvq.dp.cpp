#include "b60_mtp_q8_cache.hpp"
#include "b60_weight_cache.hpp"
#include "b60_layout_state.hpp"
// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{quantize.cu,vecdotq.cuh,mmvq.cu,common.cuh}
// and ggml/src/ggml-common.h. See docs/native-mmvq.md for exact scope.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include "strata/kprof.hpp"
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/matrix/matrix-intel.hpp>
#include <dpct/dpct.hpp>
#include "strata/sycl_math.hpp"
#include "strata/sycl_queue.hpp"
#include "strata/kqp_b70.hpp"
#ifdef STRATA_Q4_LITE
#include "strata/kernels/bf16_gemv.hpp"
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#endif
#include "../../qwen4_bmg.hpp"
#include "strata/workload_trace.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/iq4_lut.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/iq4_lut.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/core/geometry.hpp"
#include "s26_tsum.dp.hpp"
#include "../qwen4_moe_down.hpp"
#ifdef STRATA_Q4_LITE
#include "../qwen4_greedy_head.hpp"
#include <cfloat>
#include <climits>
#include <sycl/ext/oneapi/experimental/prefetch.hpp>
#include "qwen4_route_device.hpp"
#include "qwen4_bf16_project.hpp"
#include "../qwen4_gdn_q5.hpp"
#endif

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <cstdio>
#include <vector>
#include <cmath>

namespace strata::kernels {
namespace {

#ifndef STRATA_MMVQ_UNROLL
#define STRATA_MMVQ_UNROLL 2
#endif
constexpr int QK = 256;
constexpr int Q8K = 32;
constexpr int QI = 32;
constexpr int VDR = 2;
constexpr int WARPS = 4;
constexpr int WARP = 32;
constexpr int QUANT_THREADS = 256;

struct Q5KBlock {
    sycl::half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct Q81Block {
    sycl::half2 ds;
    int8_t qs[32];
};
struct Q20Block {
    sycl::half d;
    uint8_t qs[16];
};
struct Q3KBlock {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    sycl::half d;
};
struct IQ4XSBlock {
    sycl::half d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
struct Q4KBlock {
    sycl::half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    sycl::half d;
};
struct Q40Block {
    sycl::half d;
    uint8_t qs[16];
};
struct Q50Block {
    sycl::half d;
    uint8_t qh[4];
    uint8_t qs[16];
};
struct Q80Block {
    sycl::half d;
    int8_t qs[32];
};
struct IQ4NLBlock {
    sycl::half d;
    uint8_t qs[16];
};
static_assert(sizeof(Q5KBlock) == 176 && alignof(Q5KBlock) == 4);
static_assert(sizeof(Q81Block) == 36 && alignof(Q81Block) == 4);
static_assert(sizeof(Q20Block) == 18 && alignof(Q20Block) == 2 && offsetof(Q20Block, qs) == 2);
static_assert(sizeof(Q3KBlock) == 110 && alignof(Q3KBlock) == 2 && offsetof(Q3KBlock, qs) == 32 &&
              offsetof(Q3KBlock, scales) == 96 && offsetof(Q3KBlock, d) == 108);
static_assert(sizeof(IQ4XSBlock) == 136 && alignof(IQ4XSBlock) == 2 &&
              offsetof(IQ4XSBlock, scales_h) == 2 && offsetof(IQ4XSBlock, scales_l) == 4 &&
              offsetof(IQ4XSBlock, qs) == 8);
static_assert(offsetof(Q5KBlock, scales) == 4 && offsetof(Q5KBlock, qh) == 16 &&
              offsetof(Q5KBlock, qs) == 48 && offsetof(Q81Block, qs) == 4);
static_assert(sizeof(Q4KBlock) == 144 && alignof(Q4KBlock) == 4 &&
              offsetof(Q4KBlock, scales) == 4 && offsetof(Q4KBlock, qs) == 16);
static_assert(sizeof(Q6KBlock) == 210 && alignof(Q6KBlock) == 2 &&
              offsetof(Q6KBlock, qh) == 128 && offsetof(Q6KBlock, scales) == 192 &&
              offsetof(Q6KBlock, d) == 208);
static_assert(sizeof(Q40Block) == 18 && alignof(Q40Block) == 2 && offsetof(Q40Block, qs) == 2);
static_assert(sizeof(Q50Block) == 22 && alignof(Q50Block) == 2 &&
              offsetof(Q50Block, qh) == 2 && offsetof(Q50Block, qs) == 6);
static_assert(sizeof(Q80Block) == 34 && alignof(Q80Block) == 2 && offsetof(Q80Block, qs) == 2);
static_assert(sizeof(IQ4NLBlock) == 18 && alignof(IQ4NLBlock) == 2 && offsetof(IQ4NLBlock, qs) == 2);

__dpct_inline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        /*
        DPCT1108: '__shfl_xor_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        x += dpct::experimental::permute_sub_group_by_xor(
            0xffffffff, sycl::ext::oneapi::this_work_item::get_sub_group(), x,
            offset);
    }
    return x;
}

template <int SG> __dpct_inline__ float sg_sum(float x) {   // SYCL port: warp_sum for a SG-wide sub-group
#pragma unroll
    for (int offset = SG / 2; offset > 0; offset >>= 1)
        x += sycl::permute_group_by_xor(sycl::ext::oneapi::this_work_item::get_sub_group(), x, offset);
    return x;
}
__dpct_inline__ float warp_max(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        /*
        DPCT1108: '__shfl_xor_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        x = sycl::fmax(x,
                       dpct::experimental::permute_sub_group_by_xor(
                           0xffffffff,
                           sycl::ext::oneapi::this_work_item::get_sub_group(),
                           x, offset));
    }
    return x;
}

template <bool Gate = false>
__dpct_inline__ void native_quantize_q8_1_kernel(const float *__restrict__ x,
                                                 Q81Block *__restrict__ y,
                                                 int n_in, const float* query_gate = nullptr, int head_dim = 0) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i = int(item_ct1.get_group(2)) * QUANT_THREADS +
                  int(item_ct1.get_local_id(2));
    if (i >= n_in) return; // n_in is a multiple of 32: only whole warps return.
    float xi = x[i];
    if constexpr (Gate) {
        const float raw = query_gate[(i / head_dim * 2 + 1) * head_dim + i % head_dim];
        xi *= 1.f / (1.f + sycl::native::exp(-raw));
    }
    const float amax = warp_max(sycl::fabs(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);   // #606: q8_1_finite.hpp - the same bits for every finite block
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = q8_1_ds(d, sum);
}

#ifdef STRATA_Q4_LITE
__dpct_inline__ void swiglu_quantize_q8_1_at(const float* gate, const float* up, Q81Block* y, int i) {
#else
__dpct_inline__ void
native_swiglu_quantize_q8_1_kernel(const float *__restrict__ gate,
                                   const float *__restrict__ up,
                                   Q81Block *__restrict__ y, int n_in) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i = int(item_ct1.get_group(2)) * QUANT_THREADS +
                  int(item_ct1.get_local_id(2));
    if (i >= n_in) return; // n_in is a multiple of 32: only whole warps return.
#endif
    const float gi = gate[i];
    /*
    DPCT1013: The rounding mode could not be specified and the generated
    code may have different accuracy than the original code. Verify the
    correctness. SYCL math built-in function rounding mode is aligned with
    OpenCL C 1.2 standard.
    */
    const float xi = gi / (1.0f + sycl::native::exp(-gi)) * up[i];
    const float amax = warp_max(sycl::fabs(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);   // #606, as native_quantize_q8_1_kernel: finite blocks bit for bit
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = q8_1_ds(d, sum);
#ifdef STRATA_Q4_LITE
}

__dpct_inline__ void
native_swiglu_quantize_q8_1_kernel(const float *__restrict__ gate,
                                   const float *__restrict__ up,
                                   Q81Block *__restrict__ y, int n_in) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i = int(item_ct1.get_group(2)) * QUANT_THREADS +
                  int(item_ct1.get_local_id(2));
    if (i >= n_in) return; // n_in is a multiple of 32: only whole warps return.
    swiglu_quantize_q8_1_at(gate, up, y, i);
#endif
}

// Exact pinned vec_dot_q5_K_q8_1_impl_vmmq expression and integer dot order.
__dpct_inline__ float
q5_q8_dot_impl(const int *__restrict__ vl, const int *__restrict__ vh,
               const int *__restrict__ u, const uint8_t *__restrict__ sc,
               const uint8_t *__restrict__ m, const sycl::half2 &dm5,
               const float *__restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0f0f0f0f;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0f0f0f0f;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = STRATA_DP4A(v0i, u[2 * i], STRATA_DP4A(v1i, u[2 * i + 1], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i], STRATA_DP4A(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const sycl::float2 dm5f =
        dm5.template convert<float, sycl::rounding_mode::automatic>();
    return dm5f.x() * sumf_d - dm5f.y() * sumf_m;
}

/*
DPCT1110: The total declared local variable size in device function
q5_q8_dot exceeds 128 bytes and may cause high register pressure. Consult with
your hardware vendor to find the total register size available and adjust the
code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ float q5_q8_dot(const Q5KBlock *__restrict__ bq5,
                                const Q81Block *__restrict__ bq8, int iqs) {
    int vl[2];
    int vh[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) |
                     ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) |
                     ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Q81Block* bq8i = bq8 + bq8_offset + i;
        d8[i] = bq8i->ds[0];
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return q5_q8_dot_impl(vl, vh, u, sc, m, bq5->dm, d8);
}

// The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K),
// eight weight blocks per K iteration, warp-ascending shared sum, then XOR tree.
template <bool SmallK>
__dpct_inline__ void native_q5_k_mmvq_kernel(const Q5KBlock *__restrict__ w,
                                             const Q81Block *__restrict__ x,
                                             float *__restrict__ y, int n_in,
                                             int n_out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * WARP / QI;
    const int tid =
        WARP * int(item_ct1.get_local_id(1)) + int(item_ct1.get_local_id(2));
    const int row0 = ROWS * int(item_ct1.get_group(2));
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            // The source assumes allocator padding for partial row groups. This
            // guard preserves every valid row's math without an out-of-bounds read.
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q5_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    auto &partial = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[WARPS - 1][ROWS][WARP]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (item_ct1.get_local_id(1) > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
            partial[item_ct1.get_local_id(1) - 1][i][item_ct1.get_local_id(2)] =
                tmp[i];
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (item_ct1.get_local_id(1) > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] +=
            partial[l][i][item_ct1.get_local_id(2)];
        tmp[i] = warp_sum(tmp[i]);
        if (item_ct1.get_local_id(2) == i && row0 + i < n_out) y[row0 + i] =
            tmp[i];
    }
}

// Exact pinned vec_dot_q2_0_q8_1: each thread handles one 32-element chunk.
// The weight block is only 2-byte aligned, so qs is intentionally loaded as
// int16_t, unlike the naturally 4-byte aligned activation codes.
__dpct_inline__ float q2_q8_dot(const Q20Block *__restrict__ w,
                                const Q81Block *__restrict__ x, int iqs) {
    const float d2 = w->d;
    const int16_t* qs = reinterpret_cast<const int16_t*>(w->qs) + iqs * 4;
    const Q81Block* chunk = x + iqs;
    const int* q8 = reinterpret_cast<const int*>(chunk->qs);
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = qs[j];
        const int u = q8[j * 2];
        const int v = q8[j * 2 + 1];
        const int qe = dpct::byte_level_permute(0x020100ff, 0x020100ff, q >> 0);
        const int qo = dpct::byte_level_permute(0x020100ff, 0x020100ff, q >> 2);
        const int qx = dpct::byte_level_permute(qe, qo, 0x5140);
        const int qy = dpct::byte_level_permute(qe, qo, 0x7362);
        sumi = STRATA_DP4A(u, qx, sumi);
        sumi = STRATA_DP4A(v, qy, sumi);
    }
    const float d8 = chunk->ds[0];
    return d2 * d8 * sumi;
}

// Q2_0 generic MMVQ: QK=64, QI=2, VDR=1, 64 blocks per iteration.
// Preserve the same outer accumulation and cross-warp reduction as the oracle.
template <bool SmallK>
__dpct_inline__ void native_q2_0_mmvq_kernel(const Q20Block *__restrict__ w,
                                             const Q81Block *__restrict__ x,
                                             float *__restrict__ y, int n_in,
                                             int n_out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 2;
    const int tid =
        WARP * int(item_ct1.get_local_id(1)) + int(item_ct1.get_local_id(2));
    const int row0 = ROWS * int(item_ct1.get_group(2));
    const int blocks_per_row = n_in / 64;
    float tmp[ROWS] = {};
    for (int kbx = tid / 2; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 2;
        const int kqs = tid % 2;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q2_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    auto &partial = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[WARPS - 1][ROWS][WARP]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (item_ct1.get_local_id(1) > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
            partial[item_ct1.get_local_id(1) - 1][i][item_ct1.get_local_id(2)] =
                tmp[i];
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (item_ct1.get_local_id(1) > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] +=
            partial[l][i][item_ct1.get_local_id(2)];
        tmp[i] = warp_sum(tmp[i]);
        if (item_ct1.get_local_id(2) == i && row0 + i < n_out) y[row0 + i] =
            tmp[i];
    }
}

// Q3_K's 110-byte stride gives alternate blocks only two-byte alignment.
// Preserve the pinned helper's pair of 16-bit loads and little-endian combine.
__dpct_inline__ int load_int_b2(const void *ptr, int i32) {
    const auto* x = static_cast<const uint16_t*>(ptr);
    int value = x[2 * i32] << 0;
    value |= x[2 * i32 + 1] << 16;
    return value;
}

__dpct_inline__ float q3_q8_dot_impl(int vl, int vh, const int *__restrict__ u,
                                     const uint8_t *__restrict__ scales,
                                     int scale_offset, float d3,
                                     const float *__restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int isc = scale_offset + 2 * i;
        const int isc_low = isc % 8;
        const int sc_shift_low = 4 * (isc / 8);
        const int sc_low = (scales[isc_low] >> sc_shift_low) & 0xf;
        const int isc_high = isc % 4;
        const int sc_shift_high = 2 * (isc / 4);
        const int sc_high = ((scales[8 + isc_high] >> sc_shift_high) & 3) << 4;
        const int sc = (sc_low | sc_high) - 32;
        const int vil = (vl >> (2 * i)) & 0x03030303;
        const int vih = ((vh >> i) << 2) & 0x04040404;
        const int vi =
            dpct::vectorized_binary<sycl::char4>(vil, vih, dpct::sub_sat());
        sumf += d8[i] * (STRATA_DP4A(vi, u[i], 0) * sc);
    }
    return d3 * sumf;
}

__dpct_inline__ float q3_q8_dot(const Q3KBlock *__restrict__ w,
                                const Q81Block *__restrict__ x, int iqs) {
    const int bq8_offset = 4 * (iqs / 8);
    const int scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
    const float d = w->d;
    const int vl = load_int_b2(w->qs, iqs);
    const int vh = ~load_int_b2(w->hmask, iqs % 8) >> bq8_offset;
    int u[4];
    float d8[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        u[i] = reinterpret_cast<const int*>(x[bq8_offset + i].qs)[iqs % 8];
        d8[i] = x[bq8_offset + i].ds[0];
    }
    return q3_q8_dot_impl(vl, vh, u, w->scales, scale_offset, d, d8);
}

// Q3_K generic MMVQ: QK=256, QI=16, VDR=1, eight blocks per iteration.
template <bool SmallK>
__dpct_inline__ void native_q3_k_mmvq_kernel(const Q3KBlock *__restrict__ w,
                                             const Q81Block *__restrict__ x,
                                             float *__restrict__ y, int n_in,
                                             int n_out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 16;
    const int tid =
        WARP * int(item_ct1.get_local_id(1)) + int(item_ct1.get_local_id(2));
    const int row0 = ROWS * int(item_ct1.get_group(2));
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 16; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 16;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q3_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    auto &partial = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[WARPS - 1][ROWS][WARP]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (item_ct1.get_local_id(1) > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
            partial[item_ct1.get_local_id(1) - 1][i][item_ct1.get_local_id(2)] =
                tmp[i];
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (item_ct1.get_local_id(1) > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] +=
            partial[l][i][item_ct1.get_local_id(2)];
        tmp[i] = warp_sum(tmp[i]);
        if (item_ct1.get_local_id(2) == i && row0 + i < n_out) y[row0 + i] =
            tmp[i];
    }
}

// The pinned nonlinear IQ4 codebook and its CUDA two-stage byte lookup. The
// explicit alignment satisfies the four 32-bit table loads; values are unchanged.
inline dpct::global_memory<int8_t, 1>& iq4nl_values = *new dpct::global_memory<int8_t, 1>(sycl::range(16), {-127, -104, -83, -65, -49, -35, -22, -10, 1,
                                   13, 25, 38, 53, 69, 89, 113});

static constexpr int8_t kIq4nlTable[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
__dpct_inline__ sycl::int2 iq4_table_lookup(int q4, int8_t *iq4nl_values) {
#if defined(STRATA_HIP_GFX906)
    // AMD: llama.cpp's HIP lookup (see iq_kernels.cu get_int_from_table_16): 4 v_perm_b32 per 8 values
    const uint32_t* v32 = reinterpret_cast<const uint32_t*>(iq4nl_values);
    const uint32_t q_even = (uint32_t) q4, q_odd = (uint32_t) q4 >> 4;
    const uint32_t el = __builtin_amdgcn_perm(v32[1], v32[0], q_even & 0x07070707u);
    const uint32_t ol = __builtin_amdgcn_perm(v32[1], v32[0], q_odd & 0x07070707u);
    const uint32_t eh = __builtin_amdgcn_perm(v32[3], v32[2], q_even & 0x07070707u);
    const uint32_t oh = __builtin_amdgcn_perm(v32[3], v32[2], q_odd & 0x07070707u);
    return make_int2((int) __builtin_amdgcn_perm(eh, el, 0x03020100u | ((q_even & 0x08080808u) >> 1)),
                     (int) __builtin_amdgcn_perm(oh, ol, 0x03020100u | ((q_odd & 0x08080808u) >> 1)));
#else
    const uint32_t* table32 = reinterpret_cast<const uint32_t*>(iq4nl_values);
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = 0x32103210 | ((q4 & 0x88888888) >> 1);
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low =
            dpct::byte_level_permute(table32[0], table32[1], q4 >> shift);
        const uint32_t high =
            dpct::byte_level_permute(table32[2], table32[3], q4 >> shift);
        tmp[i] = dpct::byte_level_permute(low, high,
                                          low_high_selection_indices >> shift);
    }
    return sycl::int2(dpct::byte_level_permute(tmp[0], tmp[1], 0x6420),
                      dpct::byte_level_permute(tmp[0], tmp[1], 0x7531));
#endif
}

// Exact pinned vec_dot_iq4_xs_q8_1: a lane consumes one 32-element subblock,
// computes integer dot products, applies signed scale in the integer domain,
// then multiplies the two half scales and integer sum in the original order.
__dpct_inline__ float iq4_xs_q8_dot(const IQ4XSBlock *__restrict__ w,
                                    const Q81Block *__restrict__ x, int iqs,
                                    int8_t *iq4nl_values) {
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = reinterpret_cast<const int*>(w->qs)[iqs + j];
        const sycl::int2 v = iq4_table_lookup(aux_q4, iq4nl_values);
        const int u0 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
        const int u1 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
        sumi = STRATA_DP4A(v.x(), u0, sumi);
        sumi = STRATA_DP4A(v.y(), u1, sumi);
    }
    const int ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) |
                   (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    const float d = sycl::vec<sycl::half, 1>(w->d)
                        .convert<float, sycl::rounding_mode::automatic>()[0] *
                    x[iqs / 4].ds[0];
    return d * sumi;
}

// IQ4_XS generic MMVQ: QK=256, QI=32, VDR=4,16 blocks per iteration.
template <bool SmallK>
__dpct_inline__ void
native_iq4_xs_mmvq_kernel(const IQ4XSBlock *__restrict__ w,
                          const Q81Block *__restrict__ x, float *__restrict__ y,
                          int n_in, int n_out, int8_t *iq4nl_values) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 4 * WARPS * WARP / 32;
    const int tid =
        WARP * int(item_ct1.get_local_id(1)) + int(item_ct1.get_local_id(2));
    const int row0 = ROWS * int(item_ct1.get_group(2));
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 8; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = 4 * (tid % 8);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += iq4_xs_q8_dot(w + block, x + kby, kqs, iq4nl_values);
            }
        }
    }
    auto &partial = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[WARPS - 1][ROWS][WARP]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (item_ct1.get_local_id(1) > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
            partial[item_ct1.get_local_id(1) - 1][i][item_ct1.get_local_id(2)] =
                tmp[i];
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (item_ct1.get_local_id(1) > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] +=
            partial[l][i][item_ct1.get_local_id(2)];
        tmp[i] = warp_sum(tmp[i]);
        if (item_ct1.get_local_id(2) == i && row0 + i < n_out) y[row0 + i] =
            tmp[i];
    }
}

// Exact pinned vec_dot_q4_K_q8_1_impl_vmmq expression and integer dot order.
__dpct_inline__ float
q4_q8_dot_impl(const int *__restrict__ v, const int *__restrict__ u,
               const uint8_t *__restrict__ sc, const uint8_t *__restrict__ m,
               const sycl::half2 &dm4, const float *__restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0f0f0f0f;
        const int v1i = (v[1] >> (4 * i)) & 0x0f0f0f0f;
        const int dot1 = STRATA_DP4A(v1i, u[2 * i + 1], STRATA_DP4A(v0i, u[2 * i], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i + 1], STRATA_DP4A(0x01010101, u[2 * i], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const sycl::float2 dm4f =
        dm4.template convert<float, sycl::rounding_mode::automatic>();
    return dm4f.x() * sumf_d - dm4f.y() * sumf_m;
}

__dpct_inline__ float q4_q8_dot(const Q4KBlock *__restrict__ bq4,
                                const Q81Block *__restrict__ bq8, int iqs) {
    int v[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = ql[0];
    v[1] = ql[4];

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) |
                     ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) |
                     ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Q81Block* bq8i = bq8 + bq8_offset + i;
        d8[i] = bq8i->ds[0];
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return q4_q8_dot_impl(v, u, sc, m, bq4->dm, d8);
}

// The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K),
// eight weight blocks per K iteration, warp-ascending shared sum, then XOR tree.
template <bool SmallK>
__dpct_inline__ void native_q4_k_mmvq_kernel(const Q4KBlock *__restrict__ w,
                                             const Q81Block *__restrict__ x,
                                             float *__restrict__ y, int n_in,
                                             int n_out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * WARP / QI;
    const int tid =
        WARP * int(item_ct1.get_local_id(1)) + int(item_ct1.get_local_id(2));
    const int row0 = ROWS * int(item_ct1.get_group(2));
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            // The source assumes allocator padding for partial row groups. This
            // guard preserves every valid row's math without an out-of-bounds read.
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q4_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    auto &partial = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[WARPS - 1][ROWS][WARP]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (item_ct1.get_local_id(1) > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
            partial[item_ct1.get_local_id(1) - 1][i][item_ct1.get_local_id(2)] =
                tmp[i];
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (item_ct1.get_local_id(1) > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] +=
            partial[l][i][item_ct1.get_local_id(2)];
        tmp[i] = warp_sum(tmp[i]);
        if (item_ct1.get_local_id(2) == i && row0 + i < n_out) y[row0 + i] =
            tmp[i];
    }
}

// Exact pinned vec_dot_q6_K_q8_1: keep signed per-16-element scales,
// signed-byte subtraction, DP4A order, and the float accumulation sequence.
__dpct_inline__ float q6_q8_dot_impl(int vl, int vh, const int *__restrict__ u,
                                     const int8_t *__restrict__ scales, float d,
                                     const float *__restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = dpct::vectorized_binary<sycl::char4>(
            vil | vih, 0x20202020, dpct::sub_sat());
        sumf += d8[i] * (STRATA_DP4A(vi, u[i], 0) * sc);
    }
    return d * sumf;
}

__dpct_inline__ float q6_q8_dot(const Q6KBlock *__restrict__ w,
                                const Q81Block *__restrict__ x, int iqs) {
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int vl = load_int_b2(w->ql, iqs);
    const int vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
    int u[2];
    float d8[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        u[i] = reinterpret_cast<const int*>(x[bq8_offset + 2 * i].qs)[iqs % 8];
        d8[i] = x[bq8_offset + 2 * i].ds[0];
    }
    return q6_q8_dot_impl(vl, vh, u, w->scales + scale_offset, w->d, d8);
}

// Q6_K generic MMVQ: QK=256, QI=32, VDR=1, four blocks per iteration.
template <bool SmallK>
__dpct_inline__ void native_q6_k_mmvq_kernel(const Q6KBlock *__restrict__ w,
                                             const Q81Block *__restrict__ x,
                                             float *__restrict__ y, int n_in,
                                             int n_out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 32;
    const int tid =
        WARP * int(item_ct1.get_local_id(1)) + int(item_ct1.get_local_id(2));
    const int row0 = ROWS * int(item_ct1.get_group(2));
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 32; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 32;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q6_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    auto &partial = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[WARPS - 1][ROWS][WARP]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (item_ct1.get_local_id(1) > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
            partial[item_ct1.get_local_id(1) - 1][i][item_ct1.get_local_id(2)] =
                tmp[i];
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (item_ct1.get_local_id(1) > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] +=
            partial[l][i][item_ct1.get_local_id(2)];
        tmp[i] = warp_sum(tmp[i]);
        if (item_ct1.get_local_id(2) == i && row0 + i < n_out) y[row0 + i] =
            tmp[i];
    }
}

// The four 32-element formats use native two-byte loads and VDR=2. The affine
// Q4_0/Q5_0 correction consumes the original-input sum stored in Q8_1, exactly
// as the pinned CUDA dot does; a signed-integer code substitution would differ.
__dpct_inline__ float small_q8_dot(const Q40Block *__restrict__ w,
                                   const Q81Block *__restrict__ x, int iqs,
                                   int8_t *iq4nl_values) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2(w->qs, iqs + i);
        const int vi0 = (v >> 0) & 0x0f0f0f0f;
        const int vi1 = (v >> 4) & 0x0f0f0f0f;
        sumi = STRATA_DP4A(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        sumi = STRATA_DP4A(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const sycl::float2 ds =
        (x->ds).template convert<float, sycl::rounding_mode::automatic>();
    const float d = w->d;
    return d * (sumi * ds.x() - 4 * ds.y());
}

__dpct_inline__ float small_q8_dot(const Q50Block *__restrict__ w,
                                   const Q81Block *__restrict__ x, int iqs,
                                   int8_t *iq4nl_values) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl = load_int_b2(w->qs, iqs + i);
        const int vh = load_int_b2(w->qh, 0) >> (4 * (iqs + i));
        int vi0 = (vl >> 0) & 0x0f0f0f0f;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = STRATA_DP4A(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        int vi1 = (vl >> 4) & 0x0f0f0f0f;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = STRATA_DP4A(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const sycl::float2 ds =
        (x->ds).template convert<float, sycl::rounding_mode::automatic>();
    const float d = w->d;
    return d * (sumi * ds.x() - 8 * ds.y());
}

__dpct_inline__ float small_q8_dot(const Q80Block *__restrict__ w,
                                   const Q81Block *__restrict__ x, int iqs,
                                   int8_t *iq4nl_values) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2(w->qs, iqs + i);
        const int u = reinterpret_cast<const int*>(x->qs)[iqs + i];
        sumi = STRATA_DP4A(v, u, sumi);
    }
    const float d0 = w->d;
    const float d1 = x->ds[0];
    return d0 * d1 * float(sumi);
}

__dpct_inline__ float small_q8_dot(const IQ4NLBlock *__restrict__ w,
                                   const Q81Block *__restrict__ x, int iqs,
                                   int8_t *iq4nl_values) {
    const int* q8 = reinterpret_cast<const int*>(x->qs) + iqs;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const sycl::int2 v =
            iq4_table_lookup(load_int_b2(w->qs, iqs + i), iq4nl_values);
        sumi = STRATA_DP4A(v.x(), q8[i], sumi);
        sumi = STRATA_DP4A(v.y(), q8[i + 4], sumi);
    }
    const float d = sycl::vec<sycl::half, 1>(w->d)
                        .convert<float, sycl::rounding_mode::automatic>()[0] *
                    x->ds[0];
    return d * sumi;
}

// QI=4 for Q4_0/Q5_0/IQ4_NL and QI=8 for Q8_0. With VDR=2 this preserves
// the pinned 64/32-block iteration and 2048/1024-element small-K thresholds.
template <typename Weight, int Qi, bool SmallK>
__dpct_inline__ void native_small_mmvq_kernel(const Weight *__restrict__ w,
                                              const Q81Block *__restrict__ x,
                                              float *__restrict__ y, int n_in,
                                              int n_out, int8_t *iq4nl_values) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * WARP / Qi;
    const int tid =
        WARP * int(item_ct1.get_local_id(1)) + int(item_ct1.get_local_id(2));
    const int row0 = ROWS * int(item_ct1.get_group(2));
    const int blocks_per_row = n_in / 32;
    float tmp[ROWS] = {};
    for (int kbx = tid / (Qi / 2); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kqs = 2 * (tid % (Qi / 2));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += small_q8_dot(w + block, x + kbx, kqs, iq4nl_values);
            }
        }
    }
    auto &partial = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[WARPS - 1][ROWS][WARP]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (item_ct1.get_local_id(1) > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
            partial[item_ct1.get_local_id(1) - 1][i][item_ct1.get_local_id(2)] =
                tmp[i];
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (item_ct1.get_local_id(1) > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] +=
            partial[l][i][item_ct1.get_local_id(2)];
        tmp[i] = warp_sum(tmp[i]);
        if (item_ct1.get_local_id(2) == i && row0 + i < n_out) y[row0 + i] =
            tmp[i];
    }
}

// ============================ plan v0.3 P3: ncols = 2..8 (speculative verify, small batches) ============================
//
// One generic kernel for every format, parameterized by the format's iteration traits below, which are
// transcribed from the ncols = 1 kernels above (same thread-to-block mapping, same blocks per iteration, same
// small-K rule). Column j reads activation blocks x + j * (n_in / 32) and writes y + j * n_out. Each (column,
// row) value is accumulated over kbx in the same order, summed across warps in the same order and reduced with
// the same warp tree as the ncols = 1 kernel, so every column is BITWISE equal to a single-column call on that
// column (checked by bench/micro/native_mmvq_multi.cpp). The ncols = 1 kernels are untouched.
constexpr int MAX_NCOLS = 8;

// Each format splits its dot product into `load` (everything that depends only on the weight block: codes,
// unpacked scales, block scale) and `apply` (the activation loads and the original *_impl expression). `load` runs
// once per (row, block) and `apply` once per column, so adding columns adds only activation work. `apply` calls
// the same impl functions, in the same order, with the same values as the ncols = 1 dot, which is what keeps
// every column bitwise equal to it.
struct Q5KTraits {
    using Block = Q5KBlock;
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W {
        int vl[2], vh[2]; uint16_t aux[2]; sycl::half2 dm; int bq8_offset;
    };
    static W load(const Block* __restrict__ bq5, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
        r.vl[0] = ql[0];
        r.vl[1] = ql[4];
        r.vh[0] = qh[0] >> r.bq8_offset;
        r.vh[1] = qh[4] >> r.bq8_offset;
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq5->dm;
        return r;
    }
    static float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = bq8i->ds[0];
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        return q5_q8_dot_impl(r.vl, r.vh, u, sc, sc + 2, r.dm, d8);
    }
};
struct Q4KTraits {
    using Block = Q4KBlock;
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W { int v[2]; uint16_t aux[2]; sycl::half2 dm; int bq8_offset; };
    static W load(const Block* __restrict__ bq4, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        r.v[0] = ql[0];
        r.v[1] = ql[4];
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq4->dm;
        return r;
    }
    static float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = bq8i->ds[0];
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        return q4_q8_dot_impl(r.v, u, sc, sc + 2, r.dm, d8);
    }
};
struct Q20Traits {
    using Block = Q20Block;
    static constexpr int DIV = 64, T = 2, KBY = 2, BPI = WARPS * WARP / 2;
    static int kqs(int tid) { return tid % 2; }
    struct W { int qx[4], qy[4]; float d2; };
    static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.d2 = w->d;
        const int16_t* qs = reinterpret_cast<const int16_t*>(w->qs) + iqs * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = qs[j];
            const int qe =
                dpct::byte_level_permute(0x020100ff, 0x020100ff, q >> 0);
            const int qo =
                dpct::byte_level_permute(0x020100ff, 0x020100ff, q >> 2);
            r.qx[j] = dpct::byte_level_permute(qe, qo, 0x5140);
            r.qy[j] = dpct::byte_level_permute(qe, qo, 0x7362);
        }
        return r;
    }
    static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        const Q81Block* chunk = x + iqs;
        const int* q8 = reinterpret_cast<const int*>(chunk->qs);
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = STRATA_DP4A(q8[j * 2], r.qx[j], sumi);
            sumi = STRATA_DP4A(q8[j * 2 + 1], r.qy[j], sumi);
        }
        const float d8 = chunk->ds[0];
        return r.d2 * d8 * sumi;
    }
};
struct Q3KTraits {
    using Block = Q3KBlock;
    static constexpr int DIV = 256, T = 16, KBY = 8, BPI = WARPS * WARP / 16;
    static int kqs(int tid) { return tid % 16; }
    struct W { int vl, vh; float d; const uint8_t* scales; int scale_offset, bq8_offset; };
    static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 8);
        r.scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
        r.d = w->d;
        r.vl = load_int_b2(w->qs, iqs);
        r.vh = ~load_int_b2(w->hmask, iqs % 8) >> r.bq8_offset;
        r.scales = w->scales;
        return r;
    }
    static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int u[4];
        float d8[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + i].qs)[iqs % 8];
            d8[i] = x[r.bq8_offset + i].ds[0];
        }
        return q3_q8_dot_impl(r.vl, r.vh, u, r.scales, r.scale_offset, r.d, d8);
    }
};
struct Q6KTraits {
    using Block = Q6KBlock;
    static constexpr int DIV = 256, T = 32, KBY = 8, BPI = WARPS * WARP / 32;
    static int kqs(int tid) { return tid % 32; }
    // SYCL port: the weight unpack (shifts, masks, the saturating byte subtract) is column-independent, so it is
    // done once in load(); apply() is two dp4a and two fmas per column.
    struct W { int vi[2]; float dsc[2]; int bq8_offset; };
    static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        const int vl = load_int_b2(w->ql, iqs);
        const int vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
        const float d = w->d;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
            const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
            r.vi[i] = dpct::vectorized_binary<sycl::char4>(vil | vih, 0x20202020, dpct::sub_sat());
            r.dsc[i] = d * (float) w->scales[scale_offset + 4 * i];
        }
        return r;
    }
    static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int u = reinterpret_cast<const int*>(x[r.bq8_offset + 2 * i].qs)[iqs % 8];
            sumf += x[r.bq8_offset + 2 * i].ds[0] * r.dsc[i] * (float) strata::dp4a(r.vi[i], u, 0);
        }
        return sumf;
    }
    // SYCL port, row-blocked kernel: the activation's part for this (block, lane), loaded once per column and
    // reused across the warp's rows.
    struct A { int u[2]; float ds[2]; };
    static A acts(const Q81Block* __restrict__ x, int iqs) {
        A a;
        const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            a.u[i] = reinterpret_cast<const int*>(x[bq8_offset + 2 * i].qs)[iqs % 8];
            a.ds[i] = x[bq8_offset + 2 * i].ds[0];
        }
        return a;
    }
    static float dot(const W& r, const A& a) {
        return a.ds[0] * r.dsc[0] * (float) strata::dp4a(r.vi[0], a.u[0], 0) +
               a.ds[1] * r.dsc[1] * (float) strata::dp4a(r.vi[1], a.u[1], 0);
    }
};
struct IQ4XSTraits {
    using Block = IQ4XSBlock;
    static constexpr int DIV = 256, T = 8, KBY = 8, BPI = 4 * WARPS * WARP / 32;
    static int kqs(int tid) { return 4 * (tid % 8); }
    struct W { sycl::int2 v[4]; int ls; float dw; };
    static W load(const Block* __restrict__ w, int iqs) { return load(w, iqs, const_cast<int8_t*>(kIq4nlTable)); }
    static W load(const Block* __restrict__ w, int iqs, int8_t *iq4nl_values) {
        W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = iq4_table_lookup(
            reinterpret_cast<const int *>(w->qs)[iqs + j], iq4nl_values);
        r.ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) | (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
        r.dw = sycl::vec<sycl::half, 1>(w->d)
                   .convert<float, sycl::rounding_mode::automatic>()[0];
        return r;
    }
    static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u0 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
            const int u1 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
            sumi = STRATA_DP4A(r.v[j].x(), u0, sumi);
            sumi = STRATA_DP4A(r.v[j].y(), u1, sumi);
        }
        sumi *= r.ls - 32;
        const float d = r.dw * x[iqs / 4].ds[0];
        return d * sumi;
    }
};
// The four 32-element formats: `load` decodes the two 32-bit weight chunks and block scale once per (row, block),
// and `apply` runs the exact same STRATA_DP4A and scale arithmetic per activation column as `small_q8_dot`.
template<typename Weight, int Qi>
struct SmallTraits;

template<>
struct SmallTraits<Q40Block, 4> {
    using Block = Q40Block;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 4;
    static int kqs(int tid) { return 2 * (tid % 2); }
    struct W { int vi0[2], vi1[2]; float d; };
    static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int v = load_int_b2(w->qs, iqs + i);
            r.vi0[i] = (v >> 0) & 0x0f0f0f0f;
            r.vi1[i] = (v >> 4) & 0x0f0f0f0f;
        }
        r.d = w->d;
        return r;
    }
    static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sumi = STRATA_DP4A(r.vi0[i], reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
            sumi = STRATA_DP4A(r.vi1[i], reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
        }
        const sycl::float2 ds =
            (x->ds).template convert<float, sycl::rounding_mode::automatic>();
        return r.d * (sumi * ds.x() - 4 * ds.y());
    }
};

template<>
struct SmallTraits<Q50Block, 4> {
    using Block = Q50Block;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 4;
    static int kqs(int tid) { return 2 * (tid % 2); }
    struct W { int vi0[2], vi1[2]; float d; };
    static W load(const Block* __restrict__ w, int iqs) {
        W r;
        const int qh = load_int_b2(w->qh, 0);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vl = load_int_b2(w->qs, iqs + i);
            const int vh = qh >> (4 * (iqs + i));
            int vi0 = (vl >> 0) & 0x0f0f0f0f;
            vi0 |= (vh << 4) & 0x00000010;
            vi0 |= (vh << 11) & 0x00001000;
            vi0 |= (vh << 18) & 0x00100000;
            vi0 |= (vh << 25) & 0x10000000;
            r.vi0[i] = vi0;
            int vi1 = (vl >> 4) & 0x0f0f0f0f;
            vi1 |= (vh >> 12) & 0x00000010;
            vi1 |= (vh >> 5) & 0x00001000;
            vi1 |= (vh << 2) & 0x00100000;
            vi1 |= (vh << 9) & 0x10000000;
            r.vi1[i] = vi1;
        }
        r.d = w->d;
        return r;
    }
    static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sumi = STRATA_DP4A(r.vi0[i], reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
            sumi = STRATA_DP4A(r.vi1[i], reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
        }
        const sycl::float2 ds =
            (x->ds).template convert<float, sycl::rounding_mode::automatic>();
        return r.d * (sumi * ds.x() - 8 * ds.y());
    }
};

template<>
struct SmallTraits<Q80Block, 8> {
    using Block = Q80Block;
    static constexpr int DIV = 32, T = 4, KBY = 1, BPI = 2 * WARPS * WARP / 8;
    static int kqs(int tid) { return 2 * (tid % 4); }
    struct W { int v[2]; float d0; };
    static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) r.v[i] = load_int_b2(w->qs, iqs + i);
        r.d0 = w->d;
        return r;
    }
    static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int u = reinterpret_cast<const int*>(x->qs)[iqs + i];
            sumi = STRATA_DP4A(r.v[i], u, sumi);
        }
        const float d1 = x->ds[0];
        return r.d0 * d1 * float(sumi);
    }
};

template<>
struct SmallTraits<IQ4NLBlock, 4> {
    using Block = IQ4NLBlock;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 4;
    static int kqs(int tid) { return 2 * (tid % 2); }
    struct W { sycl::int2 v[2]; float dw; };
    static W load(const Block* __restrict__ w, int iqs) { return load(w, iqs, const_cast<int8_t*>(kIq4nlTable)); }
    static W load(const Block* __restrict__ w, int iqs, int8_t *iq4nl_values) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) r.v[i] =
            iq4_table_lookup(load_int_b2(w->qs, iqs + i), iq4nl_values);
        r.dw = sycl::vec<sycl::half, 1>(w->d)
                   .convert<float, sycl::rounding_mode::automatic>()[0];
        return r;
    }
    static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        const int* q8 = reinterpret_cast<const int*>(x->qs) + iqs;
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sumi = STRATA_DP4A(r.v[i].x(), q8[i], sumi);
            sumi = STRATA_DP4A(r.v[i].y(), q8[i + 4], sumi);
        }
        const float d = r.dw * x->ds[0];
        return d * sumi;
    }
};

// NW warps per block and ROWS rows per block. The EXACT layout (NW = 4, ROWS = 1, or 4 for small K) is the
// ncols = 1 layout and keeps every column bitwise equal to a single-column call. The UPSTREAM layout is
// llama.cpp's generic multi-column table (ncols 2-4: 4 warps; 5-8: 2 warps; always 2 rows per block): faster,
// equal to ncols = 1 only to float rounding (the cross-warp reduction groups partial sums differently).
bool g_multi_exact = true;   // until the upstream layout is timed on an idle GPU (plan rule: default only what is measured)

// S26 STRATA_TSUM=1 (TS): warp 0's NCOLS x ROWS sums as one transposed butterfly (s26_tsum.cuh), bitwise the same
static bool s26_tsum_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_TSUM"); return v && v[0] == '1'; }();
    return on;
}

// S26 STRATA_LFUSE (PAIR): blocks n_out.. compute the same rows of w2 into y2 (two matrices of one shape on one
// input in one launch; each output's code is the single matrix's)
template <typename F, int NCOLS, int NW, int ROWS, bool TS = false,
          bool PAIR = false, int SG = WARP>
/*
DPCT1110: The total declared local variable size in device function
native_mmvq_multi_kernel exceeds 128 bytes and may cause high register pressure.
Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void
native_mmvq_multi_kernel(const typename F::Block *__restrict__ w,
                         const Q81Block *__restrict__ x, float *__restrict__ y,
                         int n_in, int n_out,
                         const typename F::Block *__restrict__ w2 = nullptr,
                         float *__restrict__ y2 = nullptr) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int BPI =
        F::BPI * NW * SG / (WARPS * WARP); // blocks per iteration scale with the thread count
    const int tid =
        SG * int(item_ct1.get_local_id(1)) + int(item_ct1.get_local_id(2));
    int bxi = int(item_ct1.get_group(2));
    if constexpr (PAIR) {
        if (bxi >= n_out / ROWS) { bxi -= n_out / ROWS; w = w2; y = y2; }
    }
    const int row0 = ROWS * bxi;
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[NCOLS][ROWS] = {};
#pragma unroll STRATA_MMVQ_UNROLL   // SYCL port: several 256-blocks' loads in flight per warp (bytes in flight, not ALU)
    for (int kbx = tid / F::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * F::KBY;
        const int kqs = F::kqs(tid);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                /*
                DPCT1084: The function call "Q5KTraits::load" has multiple
                migration results in different template instantiations that
                could not be unified. You may need to adjust the code.
                */
                const typename F::W wv =
                    F::load(w + block, kqs); // once per (row, block)
#pragma unroll
                for (int j = 0; j < NCOLS; ++j)                         // then per column
                    tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    auto &partial = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[NW - 1 > 0 ? NW - 1 : 1][NCOLS][ROWS][SG]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (item_ct1.get_local_id(1) > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i)
                partial[item_ct1.get_local_id(1) - 1][j][i]
                       [item_ct1.get_local_id(2)] = tmp[j][i];
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (item_ct1.get_local_id(1) > 0) return;
    if constexpr (TS) {
        constexpr int V = NCOLS * ROWS, P = s26ts::pow2_ceil(V);
        float v[P];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
#pragma unroll
                for (int l = 0; l < NW - 1; ++l) tmp[j][i] +=
                    partial[l][j][i][item_ct1.get_local_id(2)];
                v[j * ROWS + i] = tmp[j][i];
            }
#pragma unroll
        for (int k = V; k < P; ++k) v[k] = 0.0f;
        const float sum = s26ts::tsum<P>(v, int(item_ct1.get_local_id(2)));
        const int k = s26ts::tsum_token<P>(int(item_ct1.get_local_id(2)));
        const int j = k / ROWS, i = k % ROWS;
        if (int(item_ct1.get_local_id(2)) == s26ts::tsum_lane<P>(k) && k < V &&
            row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = sum;
        return;
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < NW - 1; ++l) tmp[j][i] +=
                partial[l][j][i][item_ct1.get_local_id(2)];
            tmp[j][i] = sg_sum<SG>(tmp[j][i]);
            if (item_ct1.get_local_id(2) == i && row0 + i < n_out)
                y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

// ---------------------------------------------------------------- SYCL port: row-blocked mmvq
//
// Measured on the B70 (mmvq_bench): the shared kernel above spends its time re-reading the activation - every
// row's work-group loads all NCOLS columns of it again, and a 4-warp work-group per row ends in a barrier and an
// SLM reduction for ten blocks of work. Here each warp owns RPW rows outright: per 256-block it loads the
// activation parts once for all columns and the RPW weight parts once, does RPW x NCOLS dots, and reduces its
// own lanes at the end. No barrier, no SLM. Only for traits with acts()/dot() (Q6_K so far).
template <typename F, int NCOLS, int RPW>
void native_mmvq_rowwarp_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                float* __restrict__ y, int n_in, int n_out) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int lane = int(item.get_local_id(2)), warp = int(item.get_local_id(1));
    const int row0 = (int(item.get_group(2)) * WARPS + warp) * RPW;
    const int blocks_per_row = n_in / F::DIV, x_stride = n_in / Q8K;
    const int kqs = F::kqs(lane);
    float tmp[RPW][NCOLS] = {};
    for (int kbx = lane / F::T; kbx < blocks_per_row; kbx += WARP / F::T) {
        const int kby = kbx * F::KBY;
        typename F::A a[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) a[j] = F::acts(x + std::size_t(j) * x_stride + kby, kqs);
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (row0 + r >= n_out) break;
            const typename F::W wv = F::load(w + std::size_t(row0 + r) * blocks_per_row + kbx, kqs);
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) tmp[r][j] += F::dot(wv, a[j]);
        }
    }
    auto sg = item.get_sub_group();
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            float v = tmp[r][j];
#pragma unroll
            for (int o = WARP / 2; o > 0; o >>= 1) v += dpct::experimental::permute_sub_group_by_xor(0xffffffffu, sg, v, o);
            if (lane == 0 && row0 + r < n_out) y[std::size_t(j) * n_out + row0 + r] = v;
        }
}

// ---------------------------------------------------------------- SYCL port: Q6_K with 16-byte loads
//
// bw probe on the B70: 4-byte loads per lane stream at 395 GB/s, 16-byte at 596; the shared kernel above does
// 4-byte loads and measures 130-140 GB/s on the 8192-wide Q6_K projections. Here 8 lanes share a 256-block:
// lane g takes positions iqs = 4g..4g+3, so its ql (16 B), qh (16 B) and each column's q8 ints (16 B) are one
// vector load each; a 32-lane sub-group has four blocks in flight. One row per warp, WARPS rows per group.
// SYCL port: a 16-byte load from a 2-byte aligned address as two aligned 16-byte loads and a shift. A Q6_K block
// is 210 bytes, so its ql/qh runs start 2-byte aligned, and the B70 splits a misaligned vector load into pieces:
// the wide kernel streamed 145 GB/s that way against 640 GB/s for the same blocks repacked at a 16-byte stride.
// Both aligned loads stay inside the 210-byte block for the ql and qh runs (last byte read <= block + 207).
// SYCL port: a 4-int vector load from a 4-byte aligned address (a Q8_1 block is 36 bytes, its qs sit at offset 4): one dword-vector
// message instead of four scalar loads - the decode kernels issue 8 of these per column and 4-byte step.
__dpct_inline__ sycl::int4 ld_i4_a4(const int* p) {
    sycl::int4 v;
    v.load(0, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p));
    return v;
}
// Q6_K: per-byte (v - 32) of four 6-bit values (bytes 0..63): no byte can saturate, so this is the saturating char4 subtract's
// result exactly, in four integer ops (SWAR: no borrow crosses a byte) instead of the per-byte vector builtin.
__dpct_inline__ int q6_sub32(int x) {
    const uint32_t u = (uint32_t) x;
    return (int) (((u | 0x80808080u) - 0x20202020u) ^ (~u & 0x80808080u));
}
__dpct_inline__ sycl::int4 load16_a2(const void* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const sycl::int4* q = reinterpret_cast<const sycl::int4*>(a & ~uintptr_t(15));
    const int k = int(a >> 2) & 3;          // dword offset within the first aligned chunk
    const bool half = (a & 2) != 0;          // and a 2-byte shift (the address is always 2-byte aligned)
    // the second chunk only when the address is unaligned: then it holds needed bytes, so (16-byte chunks never
    // straddle a page) it cannot fault even at the very end of an allocation
    const sycl::int4 lo = q[0], hi = (a & 15) ? q[1] : lo;
    const uint32_t d[8] = {(uint32_t) lo.x(), (uint32_t) lo.y(), (uint32_t) lo.z(), (uint32_t) lo.w(),
                           (uint32_t) hi.x(), (uint32_t) hi.y(), (uint32_t) hi.z(), (uint32_t) hi.w()};
    uint32_t w[5];
#pragma unroll
    for (int i = 0; i < 5; ++i)              // w = d[k .. k+4] by selects (no indexed register access)
        w[i] = k == 0 ? d[i] : k == 1 ? d[i + 1] : k == 2 ? d[i + 2] : d[(i + 3) & 7];
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = half ? (w[i] >> 16) | (w[i + 1] << 16) : w[i];
    return sycl::int4((int) o[0], (int) o[1], (int) o[2], (int) o[3]);
}
inline bool q6k_a2() {   // STRATA_MMVQ_A2=0 turns the aligned-load path off
    static const bool v = std::getenv("STRATA_MMVQ_A2") == nullptr || std::atoi(std::getenv("STRATA_MMVQ_A2")) != 0;
    return v;
}

template <int NCOLS, int RPW, int SG = WARP, int BS = (int) sizeof(Q6KBlock), bool A2 = false>   // BS: block stride
void native_mmvq_q6k_wide_kernel(const Q6KBlock* __restrict__ w, const Q81Block* __restrict__ x,
                                 float* __restrict__ y, int n_in, int n_out) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int lane = int(item.get_local_id(2)), warp = int(item.get_local_id(1));
    constexpr int NWG = WARPS * WARP / SG;              // sub-groups per work-group
    const int row0 = (int(item.get_group(2)) * NWG + warp) * RPW;
    if (row0 >= n_out) return;
    const int blocks_per_row = n_in / QK, x_stride = n_in / Q8K;
    const int g = lane & 7, sub = lane >> 3;            // position group within the block, block within the iteration
    const int vh_shift = 2 * ((g & 3) >> 1);
    const int qh4_idx = 2 * (g >> 2) + (g & 1);
    const int scale_offset = 8 * (g >> 2) + (g & 3);
    const int bq8_offset = 4 * (g >> 2) + ((g & 3) >> 1);
    const int u_int4 = g & 1;                           // ints 4(g%2)..+3 of the q8 block = one int4
    float acc[RPW][NCOLS] = {};
    for (int kbx = sub; kbx < blocks_per_row; kbx += SG / 8) {
        const int kby = kbx * (QK / Q8K);
        sycl::int4 ql4[RPW], qh4[RPW]; float dsc0[RPW], dsc1[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const Q6KBlock* b = reinterpret_cast<const Q6KBlock*>(reinterpret_cast<const uint8_t*>(w) +
                (std::size_t(row0 + (row0 + r < n_out ? r : 0)) * blocks_per_row + kbx) * BS);
            if constexpr (A2) {
                ql4[r] = load16_a2(b->ql + 16 * g);
                qh4[r] = load16_a2(b->qh + 16 * qh4_idx);
            } else {
                ql4[r] = reinterpret_cast<const sycl::int4*>(b->ql)[g];
                qh4[r] = reinterpret_cast<const sycl::int4*>(b->qh)[qh4_idx];
            }
            const float d = b->d;
            dsc0[r] = d * (float) b->scales[scale_offset]; dsc1[r] = d * (float) b->scales[scale_offset + 4];
        }
        // the activations once per column, shared by the RPW rows
        sycl::int4 u0[NCOLS], u1[NCOLS];
        float ds0[NCOLS], ds1[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const Q81Block* xb = x + std::size_t(j) * x_stride + kby + bq8_offset;
            if constexpr (A2) {   // Q8_1 qs sits at offset 4 of a 36-byte block: 4-byte aligned, so four int loads
                u0[j] = ld_i4_a4(reinterpret_cast<const int*>(xb[0].qs) + 4 * u_int4);
                u1[j] = ld_i4_a4(reinterpret_cast<const int*>(xb[2].qs) + 4 * u_int4);
            } else {
                u0[j] = reinterpret_cast<const sycl::int4*>(xb[0].qs)[u_int4];
                u1[j] = reinterpret_cast<const sycl::int4*>(xb[2].qs)[u_int4];
            }
            ds0[j] = xb[0].ds[0]; ds1[j] = xb[2].ds[0];
        }
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const int vl[4] = {ql4[r].x(), ql4[r].y(), ql4[r].z(), ql4[r].w()};
            const int vh[4] = {qh4[r].x() >> vh_shift, qh4[r].y() >> vh_shift, qh4[r].z() >> vh_shift, qh4[r].w() >> vh_shift};
            int vi0[4], vi1[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                vi0[p] = q6_sub32((vl[p] & 0x0f0f0f0f) | ((vh[p] << 4) & 0x30303030));
                vi1[p] = q6_sub32(((vl[p] >> 4) & 0x0f0f0f0f) | (((vh[p] >> 4) << 4) & 0x30303030));
            }
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                int s0 = 0, s1 = 0;
                s0 = strata::dp4a(vi0[0], u0[j].x(), s0); s0 = strata::dp4a(vi0[1], u0[j].y(), s0);
                s0 = strata::dp4a(vi0[2], u0[j].z(), s0); s0 = strata::dp4a(vi0[3], u0[j].w(), s0);
                s1 = strata::dp4a(vi1[0], u1[j].x(), s1); s1 = strata::dp4a(vi1[1], u1[j].y(), s1);
                s1 = strata::dp4a(vi1[2], u1[j].z(), s1); s1 = strata::dp4a(vi1[3], u1[j].w(), s1);
                acc[r][j] += ds0[j] * dsc0[r] * (float) s0 + ds1[j] * dsc1[r] * (float) s1;
            }
        }
    }
    auto sg = item.get_sub_group();
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            float v = acc[r][j];
#pragma unroll
            for (int o = SG / 2; o > 0; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
            if (lane == 0 && row0 + r < n_out) y[std::size_t(j) * n_out + row0 + r] = v;
        }
}
// (STRATA_MMVQ_PF, a prefetching wide Q6_K kernel, and STRATA_MMVQ_SG, SIMD16 sub-group variants of the decode mmvq, were removed in 0.2.13: no gain in the engine.)
inline int q6k_wide_rpw() {
    static const int v = std::getenv("STRATA_MMVQ_WIDE_RPW") ? std::atoi(std::getenv("STRATA_MMVQ_WIDE_RPW")) : 1;
    return v;
}
// Large-GRF mode (256 registers per thread instead of 128) for the wide kernels (Q6_K a2 and the generic one) at 2-8
// columns: on the A770 they spill at 128, and mmvq_bench Q6_K 4 columns goes 70-80 -> 150-237 GB/s with the same
// checksum. Large GRF halves the threads an Xe core keeps resident, so it is the default on Arc A-series (Alchemist)
// only, where it was measured; Battlemage and anything else, and 1 column everywhere, launch the same kernels as before.
// STRATA_MMVQ_LARGE_GRF=1 forces it on, =0 off.
inline bool mmvq_large_grf(dpct::queue_ptr s) {
    static const bool v = [s] {
        const char* e = std::getenv("STRATA_MMVQ_LARGE_GRF");
        if (e != nullptr) return std::atoi(e) != 0;
        return strata::intel_gpu_gen(s->get_device()) == strata::IntelGpuGen::Alchemist;
    }();
    return v;
}
template <int NCOLS>
void launch_q6k_wide(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, dpct::queue_ptr s) {
    const auto* w = static_cast<const Q6KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const int rpw = q6k_wide_rpw();
    if (rpw == 1 && q6k_a2()) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        if constexpr (NCOLS > 1) {
            static const bool shape_grf = strata::bm_default_on("STRATA_Q6_SHAPE_GRF", s->get_device(), false);
            const bool eligible = strata::core::kCompiledGeometry.n_embd == 2560
                ? ((n_in == 6144 && n_out == 2560) ||
                   (n_in == 2560 && (n_out == 512 || n_out == 640)) ||
                   (NCOLS >= 3 && n_in == 2560 && n_out == 6144) ||
                   (NCOLS >= 4 && n_in == 2560 && (n_out == 10240 || n_out == 12288)))
                : ((n_in == 4096 && n_out == 2048) ||
                   (n_in == 2048 && n_out == 512) ||
                   (NCOLS >= 3 && n_in == 2048 && (n_out == 4096 || n_out == 8192)));
            const bool bounded_grf = shape_grf && eligible &&
                std::getenv("STRATA_MMVQ_LARGE_GRF") == nullptr &&
                strata::intel_gpu_gen(s->get_device()) == strata::IntelGpuGen::Battlemage;
            if (bounded_grf) {
                static const bool note = [] {
                    std::fprintf(stderr, "strata: shape-guarded Q6_K large-GRF dispatch enabled\n");
                    return true;
                }();
                (void) note;
            }
            if (mmvq_large_grf(s) || bounded_grf) {
                strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class native_mmvq_q6k_wide_a2_grf256, dpct_kernel_scalar<NCOLS>>>(
                    sycl::nd_range<3>(sycl::range(1, 1, blocks) * sycl::range(1, WARPS, WARP), sycl::range(1, WARPS, WARP)),
                    sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                    [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
                        native_mmvq_q6k_wide_kernel<NCOLS, 1, WARP, (int) sizeof(Q6KBlock), true>(w, x, y, n_in, n_out);
                    });
                return;
            }
        }
        strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class native_mmvq_q6k_wide_a2, dpct_kernel_scalar<NCOLS>>>(
            sycl::nd_range<3>(sycl::range(1, 1, blocks) * sycl::range(1, WARPS, WARP), sycl::range(1, WARPS, WARP)),
            [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
                native_mmvq_q6k_wide_kernel<NCOLS, 1, WARP, (int) sizeof(Q6KBlock), true>(w, x, y, n_in, n_out);
            });
        return;
    }
    // RP rows per sub-group share each column's activation loads (the rows' own lanes, k order and butterfly: every
    // output the same bits); with the aligned loads (A2) unless STRATA_MMVQ_A2=0
#define STRATA_Q6W(RP) if (rpw == RP) { \
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS * RP - 1) / (WARPS * RP)); \
        if (q6k_a2()) { \
            strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class native_mmvq_q6k_wide_a2r, dpct_kernel_scalar<NCOLS>, dpct_kernel_scalar<RP>>>( \
                sycl::nd_range<3>(sycl::range(1, 1, blocks) * sycl::range(1, WARPS, WARP), sycl::range(1, WARPS, WARP)), \
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { \
                    native_mmvq_q6k_wide_kernel<NCOLS, RP, WARP, (int) sizeof(Q6KBlock), true>(w, x, y, n_in, n_out); }); \
            return; } \
        strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class native_mmvq_q6k_wide, dpct_kernel_scalar<NCOLS>, dpct_kernel_scalar<RP>>>( \
            sycl::nd_range<3>(sycl::range(1, 1, blocks) * sycl::range(1, WARPS, WARP), sycl::range(1, WARPS, WARP)), \
            [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { native_mmvq_q6k_wide_kernel<NCOLS, RP>(w, x, y, n_in, n_out); }); \
        return; }
    STRATA_Q6W(1) STRATA_Q6W(2) STRATA_Q6W(4)
#undef STRATA_Q6W
    const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
    strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class native_mmvq_q6k_wide1, dpct_kernel_scalar<NCOLS>>>(
        sycl::nd_range<3>(sycl::range(1, 1, blocks) * sycl::range(1, WARPS, WARP), sycl::range(1, WARPS, WARP)),
        [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { native_mmvq_q6k_wide_kernel<NCOLS, 1>(w, x, y, n_in, n_out); });
}
// ---------------------------------------------------------------- SYCL port: wide kernels for Q4_K, Q5_K, IQ4_XS
//
// The Q6_K wide kernel's shape for the other 256-element formats: 8 lanes share a block, each lane's weights are one
// or two 16-byte loads, a 32-lane sub-group has four blocks in flight, one row per sub-group. The multi kernel these
// replace does 4-byte loads (Q4_K/Q5_K, 230-280 GB/s) or global-memory codebook lookups (IQ4_XS, ~100 GB/s).
// Lane g of a block: Q4_K/Q5_K take qs bytes [16g, 16g+16) = sub-blocks 2(g/2) (low nibbles) and 2(g/2)+1 (high
// nibbles) at positions 16(g%2)..+15; IQ4_XS takes sub-block g (16 bytes, low nibbles = positions 0-15).
__dpct_inline__ sycl::int4 ld_q8_16(const Q81Block* b, int half) {   // Q8_1 qs is 4-byte aligned: one dword-vector load
    return ld_i4_a4(reinterpret_cast<const int*>(b->qs) + 4 * half);
}
__dpct_inline__ int dp4a4(const sycl::int4 a, const sycl::int4 b, int acc) {
    acc = strata::dp4a(a.x(), b.x(), acc); acc = strata::dp4a(a.y(), b.y(), acc);
    acc = strata::dp4a(a.z(), b.z(), acc); return strata::dp4a(a.w(), b.w(), acc);
}
__dpct_inline__ void k4_scale_min(const uint8_t* sc, int j, float& s, float& m) {   // ggml get_scale_min_k4
    if (j < 4) { s = (float) (sc[j] & 63); m = (float) (sc[j + 4] & 63); }
    else { s = (float) ((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4)); m = (float) ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)); }
}
struct WideQ4K {
    using Block = Q4KBlock;
    struct W { sycl::int4 lo, hi; float dl, dh, ml, mh; int sb, half; };
    static W load(const Block* b, int g) {
        W r; r.sb = 2 * (g >> 1); r.half = g & 1;
        const sycl::int4 q = reinterpret_cast<const sycl::int4*>(b->qs)[g];          // 16-byte aligned (144 = 9 x 16)
        r.lo = sycl::int4(q.x() & 0x0f0f0f0f, q.y() & 0x0f0f0f0f, q.z() & 0x0f0f0f0f, q.w() & 0x0f0f0f0f);
        r.hi = sycl::int4((q.x() >> 4) & 0x0f0f0f0f, (q.y() >> 4) & 0x0f0f0f0f, (q.z() >> 4) & 0x0f0f0f0f, (q.w() >> 4) & 0x0f0f0f0f);
        const sycl::float2 dm = b->dm.convert<float, sycl::rounding_mode::automatic>();
        float s0, m0, s1, m1; k4_scale_min(b->scales, r.sb, s0, m0); k4_scale_min(b->scales, r.sb + 1, s1, m1);
        r.dl = dm.x() * s0; r.ml = dm.y() * m0; r.dh = dm.x() * s1; r.mh = dm.y() * m1;
        return r;
    }
    static float apply(const W& r, const Q81Block* xb) {   // xb = this column's Q8_1 blocks of the 256-block
        const Q81Block* a = xb + r.sb; const Q81Block* c = xb + r.sb + 1;
        const sycl::int4 ua = ld_q8_16(a, r.half), uc = ld_q8_16(c, r.half);
        const sycl::int4 ones(0x01010101, 0x01010101, 0x01010101, 0x01010101);
        const float da = (float) a->ds[0], dc = (float) c->ds[0];
        return da * (r.dl * (float) dp4a4(r.lo, ua, 0) - r.ml * (float) dp4a4(ones, ua, 0)) +
               dc * (r.dh * (float) dp4a4(r.hi, uc, 0) - r.mh * (float) dp4a4(ones, uc, 0));
    }
    // apply() in two parts for several rows of one sub-group: the activations depend on the lane alone (sb, half from g)
    struct A { sycl::int4 ua, uc; float da, dc; };
    static A act(const Q81Block* xb, int g) {
        const int sb = 2 * (g >> 1), half = g & 1;
        const Q81Block* a = xb + sb; const Q81Block* c = xb + sb + 1;
        A v; v.ua = ld_q8_16(a, half); v.uc = ld_q8_16(c, half); v.da = (float) a->ds[0]; v.dc = (float) c->ds[0];
        return v;
    }
    static float dot(const W& r, const A& v) {   // apply's expression, the same operations in the same order
        const sycl::int4 ones(0x01010101, 0x01010101, 0x01010101, 0x01010101);
        return v.da * (r.dl * (float) dp4a4(r.lo, v.ua, 0) - r.ml * (float) dp4a4(ones, v.ua, 0)) +
               v.dc * (r.dh * (float) dp4a4(r.hi, v.uc, 0) - r.mh * (float) dp4a4(ones, v.uc, 0));
    }
};
struct WideQ5K {
    using Block = Q5KBlock;
    using W = WideQ4K::W;
    static W load(const Block* b, int g) {
        W r; r.sb = 2 * (g >> 1); r.half = g & 1;
        const sycl::int4 q = reinterpret_cast<const sycl::int4*>(b->qs)[g];          // qs at 48, 176 = 11 x 16
        const sycl::int4 h = reinterpret_cast<const sycl::int4*>(b->qh)[r.half];     // qh bytes of positions 16h..+15
        const int sl = r.sb, sh = r.sb + 1;
        auto hb = [](int v, int bit) { return ((v >> bit) & 0x01010101) << 4; };
        r.lo = sycl::int4((q.x() & 0x0f0f0f0f) | hb(h.x(), sl), (q.y() & 0x0f0f0f0f) | hb(h.y(), sl),
                          (q.z() & 0x0f0f0f0f) | hb(h.z(), sl), (q.w() & 0x0f0f0f0f) | hb(h.w(), sl));
        r.hi = sycl::int4(((q.x() >> 4) & 0x0f0f0f0f) | hb(h.x(), sh), ((q.y() >> 4) & 0x0f0f0f0f) | hb(h.y(), sh),
                          ((q.z() >> 4) & 0x0f0f0f0f) | hb(h.z(), sh), ((q.w() >> 4) & 0x0f0f0f0f) | hb(h.w(), sh));
        const sycl::float2 dm = b->dm.convert<float, sycl::rounding_mode::automatic>();
        float s0, m0, s1, m1; k4_scale_min(b->scales, r.sb, s0, m0); k4_scale_min(b->scales, r.sb + 1, s1, m1);
        r.dl = dm.x() * s0; r.ml = dm.y() * m0; r.dh = dm.x() * s1; r.mh = dm.y() * m1;
        return r;
    }
    static float apply(const W& r, const Q81Block* xb) { return WideQ4K::apply(r, xb); }
    using A = WideQ4K::A;
    static A act(const Q81Block* xb, int g) { return WideQ4K::act(xb, g); }
    static float dot(const W& r, const A& v) { return WideQ4K::dot(r, v); }
};
#ifndef STRATA_IQ4_LUT_SWAR
#define STRATA_IQ4_LUT_SWAR 0
#endif
__dpct_inline__ uint32_t iq4_lut4(uint32_t q4) {   // four nibbles -> four codebook bytes, codebook in registers
#if STRATA_IQ4_LUT_SWAR
    return iq4_lut4_swar(q4);
#else
    constexpr uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    uint32_t r = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t n = (q4 >> (8 * i)) & 0xF;
        const uint32_t t = n < 4 ? t0 : n < 8 ? t1 : n < 12 ? t2 : t3;
        r |= ((t >> (8 * (n & 3))) & 0xFF) << (8 * i);
    }
    return r;
#endif
}
struct WideIQ4XS {
    using Block = IQ4XSBlock;
    struct W { sycl::int4 lo, hi; float d; int sb; };
    static W load(const Block* b, int g) {
        W r; r.sb = g;
        const sycl::int2* q2 = reinterpret_cast<const sycl::int2*>(b->qs + 16 * g);   // 8-byte aligned (136 = 17 x 8)
        const sycl::int2 qa = q2[0], qb = q2[1];
        const uint32_t v[4] = {(uint32_t) qa.x(), (uint32_t) qa.y(), (uint32_t) qb.x(), (uint32_t) qb.y()};
        int lo[4], hi[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { lo[i] = (int) iq4_lut4(v[i] & 0x0f0f0f0f); hi[i] = (int) iq4_lut4((v[i] >> 4) & 0x0f0f0f0f); }
        r.lo = sycl::int4(lo[0], lo[1], lo[2], lo[3]); r.hi = sycl::int4(hi[0], hi[1], hi[2], hi[3]);
        const int ls = ((b->scales_l[g / 2] >> (4 * (g & 1))) & 0x0f) | (((b->scales_h >> (2 * g)) & 0x03) << 4);
        r.d = (float) b->d * (float) (ls - 32);
        return r;
    }
    static float apply(const W& r, const Q81Block* xb) {
        const Q81Block* a = xb + r.sb;
        return r.d * (float) a->ds[0] * (float) dp4a4(r.hi, ld_q8_16(a, 1), dp4a4(r.lo, ld_q8_16(a, 0), 0));
    }
    struct A { sycl::int4 u0, u1; float ds; };
    static A act(const Q81Block* xb, int g) {
        const Q81Block* a = xb + g;
        A v; v.u0 = ld_q8_16(a, 0); v.u1 = ld_q8_16(a, 1); v.ds = (float) a->ds[0];
        return v;
    }
    static float dot(const W& r, const A& v) { return r.d * v.ds * (float) dp4a4(r.hi, v.u1, dp4a4(r.lo, v.u0, 0)); }
};
template<bool NoCodebook, bool AddXorMask = false> struct WideIQ4LookupProbe : WideIQ4XS {
    static W load(const Block* b, int g) {
        W r; r.sb = g;
        const auto* q2 = reinterpret_cast<const sycl::int2*>(b->qs + 16 * g);
        const sycl::int2 qa = q2[0], qb = q2[1];
        const uint32_t v[4] = {(uint32_t)qa.x(), (uint32_t)qa.y(), (uint32_t)qb.x(), (uint32_t)qb.y()};
        int lo[4], hi[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t lower = v[i] & 0x0f0f0f0f, upper = (v[i] >> 4) & 0x0f0f0f0f;
            if constexpr (NoCodebook) { lo[i] = (int)lower; hi[i] = (int)upper; }
            else { lo[i] = (int)iq4_decode::bit_select_impl<AddXorMask>(lower); hi[i] = (int)iq4_decode::bit_select_impl<AddXorMask>(upper); }
        }
        r.lo = {lo[0], lo[1], lo[2], lo[3]}; r.hi = {hi[0], hi[1], hi[2], hi[3]};
        const int ls = ((b->scales_l[g / 2] >> (4 * (g & 1))) & 15) | (((b->scales_h >> (2 * g)) & 3) << 4);
        r.d = (float)b->d * (float)(ls - 32);
        return r;
    }
    // apply is inherited verbatim, retaining the original float expression.
};
struct WideIQ4GroupLookup : WideIQ4XS {
    __dpct_inline__ static uint32_t lookup(uint32_t word, uint32_t lane_value) {
        const auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
        uint32_t result = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t index = (word >> (8 * b)) & 15;
            result |= sycl::select_from_group(sg, lane_value, index) << (8 * b);
        }
        return result;
    }
    static W load(const Block* b, int g, uint32_t lane_value) {
        W r; r.sb = g;
        const auto* q = reinterpret_cast<const sycl::int2*>(b->qs + 16 * g);
        const auto a = q[0], c = q[1];
        const uint32_t v[] = {(uint32_t)a.x(), (uint32_t)a.y(), (uint32_t)c.x(), (uint32_t)c.y()};
        int lo[4], hi[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            lo[i] = (int)lookup(v[i] & 0x0f0f0f0f, lane_value);
            hi[i] = (int)lookup((v[i] >> 4) & 0x0f0f0f0f, lane_value);
        }
        r.lo = {lo[0],lo[1],lo[2],lo[3]}; r.hi = {hi[0],hi[1],hi[2],hi[3]};
        const int ls = ((b->scales_l[g / 2] >> (4 * (g & 1))) & 15) | (((b->scales_h >> (2 * g)) & 3) << 4);
        r.d = (float)b->d * (float)(ls - 32); return r;
    }
};
using WideIQ4Lookup = WideIQ4LookupProbe<false>;
// SYCL port: native_mmvq_wide_kernel with RPW rows per sub-group (STRATA_MMVQ_WIDE_K_RPW): each column's activations
// are loaded once (act) and used by the RPW rows (dot); a row's lanes, its k order and its butterfly are the
// one-row kernel's, so every output is the same bits. At 2-4 columns the one-row kernel reads ~5x its weight bytes
// in activations (each row re-reads the whole vector per column).
template <typename F, int NCOLS, int RPW>
void native_mmvq_wide_rpw_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                 float* __restrict__ y, int n_in, int n_out) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int lane = int(item.get_local_id(2)), warp = int(item.get_local_id(1));
    const int row0 = (int(item.get_group(2)) * WARPS + warp) * RPW;
    if (row0 >= n_out) return;
    const int blocks_per_row = n_in / QK, x_stride = n_in / Q8K;
    const int g = lane & 7, sub = lane >> 3;
    const typename F::Block* wr[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) wr[r] = w + std::size_t(row0 + (row0 + r < n_out ? r : 0)) * blocks_per_row;
    float acc[RPW][NCOLS] = {};
    for (int kbx = sub; kbx < blocks_per_row; kbx += 4) {
        typename F::W wv[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) wv[r] = F::load(wr[r] + kbx, g);
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const typename F::A a = F::act(x + std::size_t(j) * x_stride + kbx * (QK / Q8K), g);
#pragma unroll
            for (int r = 0; r < RPW; ++r) acc[r][j] += F::dot(wv[r], a);
        }
    }
    auto sg = item.get_sub_group();
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            float v = acc[r][j];
#pragma unroll
            for (int o = WARP / 2; o > 0; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
            if (lane == 0 && row0 + r < n_out) y[std::size_t(j) * n_out + row0 + r] = v;
        }
}
inline int wide_k_rpw() {   // STRATA_MMVQ_WIDE_K_RPW: rows per sub-group of the Q4_K / Q5_K / IQ4_XS wide kernel (1, 2, 4)
    static const int v = std::getenv("STRATA_MMVQ_WIDE_K_RPW") ? std::atoi(std::getenv("STRATA_MMVQ_WIDE_K_RPW")) : 1;
    return v;
}
template <typename F, int NCOLS>
void native_mmvq_wide_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                             float* __restrict__ y, int n_in, int n_out) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int lane = int(item.get_local_id(2)), warp = int(item.get_local_id(1));
    const int row = int(item.get_group(2)) * WARPS + warp;
    if (row >= n_out) return;
    const int blocks_per_row = n_in / QK, x_stride = n_in / Q8K;
    const int g = lane & 7, sub = lane >> 3;
    const typename F::Block* wr = w + std::size_t(row) * blocks_per_row;
    float acc[NCOLS] = {};
    if constexpr (std::is_same_v<F, WideIQ4GroupLookup>) {
        const uint32_t lane_value = iq4_lut4((uint32_t)(lane & 15)) & 255;
        // All subgroup members execute every integer shuffle, including the
        // incomplete final group. Invalid virtual lanes skip the FP update.
        for (int k0 = 0; k0 < blocks_per_row; k0 += 4) {
            const int kbx = k0 + sub;
            const typename F::W wv = F::load(wr + (kbx < blocks_per_row ? kbx : 0), g, lane_value);
            if (kbx < blocks_per_row) {
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) acc[j] += F::apply(wv, x + std::size_t(j) * x_stride + kbx * (QK / Q8K));
            }
        }
    } else {
        for (int kbx = sub; kbx < blocks_per_row; kbx += 4) {
            const typename F::W wv = F::load(wr + kbx, g);
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) acc[j] += F::apply(wv, x + std::size_t(j) * x_stride + kbx * (QK / Q8K));
        }
    }
    auto sg = item.get_sub_group();
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        float v = acc[j];
#pragma unroll
        for (int o = WARP / 2; o > 0; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
        if (lane == 0) y[std::size_t(j) * n_out + row] = v;
    }
}
#ifndef STRATA_Q4_LITE
// A Qwen4 GDN layer feeds its QKV and gate projections the same 64 Q8_1 blocks
// per token. Keep the two signed 16-element sums and both FP32 scales once;
// adjacent lanes read adjacent entries when processing a Q5_K weight block.
struct Qwen4GdnQ5Input {
    sycl::int4 low[64], high[64];
    float low_scale[64], high_scale[64];
    int low_sum[64], high_sum[64];
};

#endif
inline WideQ5K::W qwen4_gdn_q5_weight(const Q5KBlock* block, int lane) {
    using U = sycl::uint4;
    const int pair = lane / 2;
    // Fetch the half scales and the 12 packed scale/min bytes together.
    // Each lane needs two adjacent entries from the same scale pair.
    const auto header = *reinterpret_cast<const U*>(block);
    const int shift = (pair & 1) * 16;
    const uint32_t base_scale = header[1] >> shift;
    const uint32_t base_min = header[2] >> shift;
    const uint32_t packed = header[3] >> shift;
    const uint32_t scales = pair < 2 ? base_scale & 0x3f3fu
                                    : (packed & 0x0f0fu) | ((base_scale >> 2) & 0x3030u);
    const uint32_t mins = pair < 2 ? base_min & 0x3f3fu
                                  : ((packed >> 4) & 0x0f0fu) | ((base_min >> 2) & 0x3030u);
    const auto dm = sycl::bit_cast<sycl::half2>(header[0]).convert<float, sycl::rounding_mode::automatic>();

    const auto qs = reinterpret_cast<const U*>(block->qs)[lane];
    const auto qh = reinterpret_cast<const U*>(block->qh)[lane & 1] >> unsigned(2 * pair);
    WideQ5K::W w{};
    w.lo = sycl::bit_cast<sycl::int4>((qs & U(0x0f0f0f0f)) | ((qh & U(0x01010101)) << 4u));
    w.hi = sycl::bit_cast<sycl::int4>(((qs >> 4u) & U(0x0f0f0f0f)) | ((qh & U(0x02020202)) << 3u));
    w.dl = dm.x() * float(scales & 0xff);
    w.dh = dm.x() * float((scales >> 8) & 0xff);
    w.ml = dm.y() * float(mins & 0xff);
    w.mh = dm.y() * float((mins >> 8) & 0xff);
    return w;
}

constexpr int kQwen4GdnQkvRows = 8192;
constexpr int kQwen4GdnGateRows = 4096;

struct Qwen4GdnQ5Projection {
    const Q5KBlock* weights;
    float* output;
    int rows;
};

#ifdef STRATA_Q4_LITE
// The original 32-lane GDN reduction accumulates eight consecutive
// products per lane and block. Keep both halves independent in SIMD16
// until the first butterfly, including the original order of every FMA.
inline void qwen4_gdn_ab_row(sycl::sub_group sg, const Qwen4GdnAB& ab, int id) {
    constexpr int heads = 32, width = 2048;
    const int lane = sg.get_local_linear_id(), token = id / (2 * heads);
    const int row = id % heads;
    const bool beta = id % (2 * heads) >= heads;
    const auto* weights = reinterpret_cast<const sycl::uint4*>((beta ? ab.beta : ab.alpha) + row * width);
    const auto* input = reinterpret_cast<const sycl::float8*>(ab.input + token * width);
    float sum[2]{};
#pragma unroll 1
    for (int k = 0; k < width / (32 * 8); ++k) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int j = k * 32 + half * 16 + lane;
            const auto bits = weights[j].as<sycl::ushort8>();
            const auto x = input[j];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                sum[half] = sycl::fma(sycl::bit_cast<float>(uint32_t(bits[i]) << 16), x[i], sum[half]);
        }
    }
    float dot = sum[0] + sum[1];
#pragma unroll
    for (int offset = 8; offset; offset >>= 1)
        dot += sycl::permute_group_by_xor(sg, dot, offset);
    if (!lane) {
        if (beta) {
            ab.update[token * heads + row] = 1.f / (1.f + sycl::native::exp(-dot));
        } else {
            const float v = dot + ab.dt[row];
            const float sp = v > 20.f ? v : sycl::log1p(sycl::native::exp(v));
            ab.decay[token * heads + row] = sp * ab.a[row];
        }
    }
}

template<int Cols, bool Paired, bool Distributed = false>
#else
template<int Cols, bool Paired>
#endif
void qwen4_gdn_q5_project(sycl::queue* q, const Qwen4GdnQ5Input* x,
#ifdef STRATA_Q4_LITE
                          Qwen4GdnQ5Projection first, Qwen4GdnQ5Projection second, Qwen4GdnAB ab) {
    // A single output row bounds live accumulators on wide paired projections.
    constexpr bool wide_pair = Distributed && Cols >= 6;
    constexpr bool interleave = Paired && (Distributed || (Cols >= 2 && Cols <= 5));
#else
                          Qwen4GdnQ5Projection first, Qwen4GdnQ5Projection second) {
    // Short paired projections use a SIMD16 subgroup per output row.
    constexpr bool interleave = Paired && Cols >= 2 && Cols <= 5;
#endif
    constexpr int rows_per_subgroup = interleave || Cols < 3 ? 1 : 2;
    constexpr int width = !interleave && Cols < 3 ? WARP : 16;
    constexpr int halves = WARP / width;
#ifdef STRATA_Q4_LITE
    static_assert(!Distributed || (width == 16 && rows_per_subgroup == 1 && interleave));
    constexpr int local = (Distributed || wide_pair) ? 16 : 4 * WARP;
    const int extra = Distributed && ab.input ? Cols * 64 : 0;
#else
    constexpr int local = 4 * WARP;
#endif
    const int total_rows = Paired ? kQwen4GdnQkvRows + kQwen4GdnGateRows : first.rows;
    strata::kprof::kp(q, __FILE__, __func__, __LINE__)->parallel_for(
#ifdef STRATA_Q4_LITE
        sycl::nd_range<1>{size_t(total_rows / rows_per_subgroup + extra) * width, local},
#else
        sycl::nd_range<1>{size_t(total_rows / rows_per_subgroup) * width, local},
#endif
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(width)]] {
            const auto sg = it.get_sub_group();
            const int lane = sg.get_local_linear_id();
#ifdef STRATA_Q4_LITE
            const int id = it.get_global_linear_id() / width;
            if constexpr (Distributed) {
                if (id < extra) {
                    qwen4_gdn_ab_row(sg, ab, id);
                    return;
                }
            }
            const size_t global_row = size_t(id - extra) * rows_per_subgroup;
#else
            const size_t global_row = (it.get_global_linear_id() / width) * rows_per_subgroup;
#endif
            // The QKV/gate boundary is aligned to whole work-groups.
            const bool gate = Paired && global_row >= kQwen4GdnQkvRows;
            const auto* weights = gate ? second.weights : first.weights;
            auto* output = gate ? second.output : first.output;
            const int rows = Paired ? (gate ? kQwen4GdnGateRows : kQwen4GdnQkvRows) : first.rows;
            const size_t row = global_row - (gate ? kQwen4GdnQkvRows : 0);
            float acc[halves][rows_per_subgroup][Cols]{};
#ifdef STRATA_Q4_LITE
#pragma unroll (wide_pair ? 1 : 2)
#else
#pragma unroll
#endif
            for (int outer = 0; outer < (interleave ? 2 : halves); ++outer) {
#pragma unroll
                for (int inner = 0; inner < (interleave ? halves : 2); ++inner) {
                    const int half = interleave ? inner : outer;
                    const int block_half = interleave ? outer : inner;
                    const int old_lane = lane + half * width;
                    // Interleave the two virtual halves while keeping each half's block order.
                    const int kb = old_lane / 8 + 4 * block_half;
                    const int slot = kb * 8 + old_lane % 8;
                    WideQ5K::W w[rows_per_subgroup];
#pragma unroll
                    for (int r = 0; r < rows_per_subgroup; ++r)
                        w[r] = qwen4_gdn_q5_weight(weights + (row + r) * 8 + kb, old_lane % 8);
#pragma unroll
                    for (int j = 0; j < Cols; ++j) {
                        const auto lo = x[j].low[slot], hi = x[j].high[slot];
                        const float dl = x[j].low_scale[slot], dh = x[j].high_scale[slot];
                        const int sl = x[j].low_sum[slot], sh = x[j].high_sum[slot];
#pragma unroll
                        for (int r = 0; r < rows_per_subgroup; ++r)
                            acc[half][r][j] += dl * (w[r].dl * float(dp4a4(w[r].lo, lo, 0)) - w[r].ml * float(sl)) +
                                         dh * (w[r].dh * float(dp4a4(w[r].hi, hi, 0)) - w[r].mh * float(sh));
                    }
                }
            }
#ifdef STRATA_Q4_LITE
            if constexpr (Distributed) {
                // One SIMD16 subgroup owns this row. Combine the two virtual
                // halves first, then distribute the remaining column sums.
                float partial[Cols];
#endif
#pragma unroll
#ifdef STRATA_Q4_LITE
                for (int j = 0; j < Cols; ++j) partial[j] = acc[0][0][j] + acc[1][0][j];
                const float value = qwen4_column_sum(sg, partial);
                if (lane < Cols) output[size_t(lane) * rows + row] = value;
            } else {
#else
            for (int r = 0; r < rows_per_subgroup; ++r) {
#endif
#pragma unroll
#ifdef STRATA_Q4_LITE
                for (int r = 0; r < rows_per_subgroup; ++r) {
#else
                for (int j = 0; j < Cols; ++j) {
                    float val = acc[0][r][j];
                    // Keep the original 32-lane first butterfly in registers.
                    if constexpr (halves == 2) val += acc[1][r][j];
#endif
#pragma unroll
#ifdef STRATA_Q4_LITE
                    for (int j = 0; j < Cols; ++j) {
                        float val = acc[0][r][j];
                        // Keep the original 32-lane first butterfly in registers.
                        if constexpr (halves == 2) val += acc[1][r][j];
#pragma unroll
                        for (int offset = width / 2; offset; offset >>= 1)
                            val += sycl::permute_group_by_xor(sg, val, offset);
                        if (lane == 0) output[size_t(j) * rows + row + r] = val;
                    }
#else
                    for (int offset = width / 2; offset; offset >>= 1)
                        val += sycl::permute_group_by_xor(sg, val, offset);
                    if (lane == 0) output[size_t(j) * rows + row + r] = val;
#endif
                }
            }
        });
}

// All output rows reuse the same Q8_1 activations. Each workgroup prepares the
// two exact 16-element integer sums once, then uses them for 16 Q5_K rows.
template<int NCOLS>
void launch_qwen4_q5(sycl::queue* queue, const Q5KBlock* weights, const Q81Block* x, float* y, int rows) {
    constexpr int groups = 16, blocks = 8, lanes_per_block = 8;
    constexpr int activations = blocks * lanes_per_block;
    struct Activation {
        WideQ4K::A values;
        int low_sum, high_sum;
    };
    strata::kprof::kp(queue, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<Activation, 1> tile(NCOLS * activations, h);
        h.parallel_for(sycl::nd_range<1>{size_t((rows + groups - 1) / groups) * groups * WARP, groups * WARP},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int tid = it.get_local_linear_id(), lane = tid % WARP;
                const sycl::int4 ones(0x01010101);
                for (int i = tid; i < NCOLS * activations; i += groups * WARP) {
                    const int kb = i % activations / lanes_per_block, g = i % lanes_per_block;
                    const auto values = WideQ4K::act(x + (i / activations) * 64 + kb * 8, g);
                    tile[i] = {values, dp4a4(ones, values.ua, 0), dp4a4(ones, values.uc, 0)};
                }
                it.barrier(sycl::access::fence_space::local_space);
                const int row = it.get_group_linear_id() * groups + tid / WARP;
                if (row >= rows) return;
                float acc[NCOLS]{};
#pragma unroll
                for (int kb = lane / lanes_per_block; kb < blocks; kb += WARP / lanes_per_block) {
                    const auto w = WideQ5K::load(weights + size_t(row) * blocks + kb, lane % lanes_per_block);
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) {
                        const auto v = tile[j * activations + kb * lanes_per_block + lane % lanes_per_block];
                        acc[j] += v.values.da * (w.dl * float(dp4a4(w.lo, v.values.ua, 0)) - w.ml * float(v.low_sum)) +
                                  v.values.dc * (w.dh * float(dp4a4(w.hi, v.values.uc, 0)) - w.mh * float(v.high_sum));
                    }
                }
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    float val = acc[j];
#pragma unroll
                    for (int offset = WARP / 2; offset; offset >>= 1)
                        val += sycl::permute_group_by_xor(it.get_sub_group(), val, offset);
                    if (lane == 0) y[size_t(j) * rows + row] = val;
                }
            });
    });
}
template <typename F, int NCOLS>
void launch_wide(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, dpct::queue_ptr s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    int rpw = wide_k_rpw();
    static const bool shape_reuse = strata::bm_default_on("STRATA_MMVQ_SHAPE_RPW", s->get_device());
    if (shape_reuse && std::getenv("STRATA_MMVQ_WIDE_K_RPW") == nullptr &&
        strata::intel_gpu_gen(s->get_device()) == strata::IntelGpuGen::Battlemage) {
        bool eligible = false;
        if constexpr (std::is_same_v<F, WideQ4K>)
            eligible = strata::core::kCompiledGeometry.n_embd == 2560
                ? ((n_in == 2560 && (n_out == 6144 || n_out == 10240 || n_out == 12288)) || (n_in == 6144 && n_out == 2560))
                : (n_in >= 512 && n_out >= 512);
        if constexpr (std::is_same_v<F, WideQ5K>)
            eligible = strata::core::kCompiledGeometry.n_embd == 2560
                ? ((n_in == 2560 && n_out == 12288) || (n_in == 6144 && n_out == 2560))
                : (n_in >= 512 && n_out >= 512);
        const int max_rpw_cols = strata::core::kCompiledGeometry.n_embd == 2560 ? 4 : 8;
        if (eligible && NCOLS <= max_rpw_cols) {
            rpw = 2;
            static const bool note = [] {
                std::fprintf(stderr, "strata: shape-guarded Q4_K/Q5_K dense row reuse enabled\n");
                return true;
            }();
            (void) note;
        }
    }
    const bool wide_bmg_grf256 = (NCOLS >= 4) &&
        (mmvq_large_grf(s) || strata::intel_gpu_gen(s->get_device()) == strata::IntelGpuGen::Battlemage);
#define STRATA_WKR(RP) if (rpw == RP) { \
        const unsigned b = unsigned((std::size_t(n_out) + WARPS * RP - 1) / (WARPS * RP)); \
        if (wide_bmg_grf256) { \
            strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class native_mmvq_wide_rpw_grf256, F, dpct_kernel_scalar<NCOLS>, dpct_kernel_scalar<RP>>>( \
                sycl::nd_range<3>(sycl::range(1, 1, b) * sycl::range(1, WARPS, WARP), sycl::range(1, WARPS, WARP)), \
                sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>}, \
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { native_mmvq_wide_rpw_kernel<F, NCOLS, RP>(w, x, y, n_in, n_out); }); \
        } else { \
            strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class native_mmvq_wide_rpw, F, dpct_kernel_scalar<NCOLS>, dpct_kernel_scalar<RP>>>( \
                sycl::nd_range<3>(sycl::range(1, 1, b) * sycl::range(1, WARPS, WARP), sycl::range(1, WARPS, WARP)), \
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { native_mmvq_wide_rpw_kernel<F, NCOLS, RP>(w, x, y, n_in, n_out); }); \
        } \
        return; }
    STRATA_WKR(2) STRATA_WKR(4)
#undef STRATA_WKR
    const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
    if constexpr (std::is_same_v<F, WideQ5K> && NCOLS > 1) {
        if (n_in == 2048 && (n_out == 8192 || n_out == 4096) && !std::getenv("STRATA_MMVQ_WIDE_K_RPW") &&
            strata::qwen4_bmg::dense_gdn() && strata::qwen4_bmg::verify(s->get_device())) {
            launch_qwen4_q5<NCOLS>(s, w, x, y, n_out);
            return;
        }
    }
    if constexpr (std::is_same_v<F, WideQ5K> && NCOLS == 1) {
        if (n_in == 2048 && (n_out == 8192 || n_out == 4096) && rpw == 1 &&
            strata::qwen4_bmg::dense_gdn() && strata::qwen4_bmg::verify(s->get_device())) {
            strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<
                dpct_kernel_name<class Qwen4DenseQ5, dpct_kernel_scalar<NCOLS>>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) * sycl::range(1, WARPS, WARP), sycl::range(1, WARPS, WARP)),
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
                    native_mmvq_wide_kernel<WideQ5K, NCOLS>(w, x, y, 2048, n_out);
                });
            return;
        }
    }
    if constexpr (NCOLS > 1) {
        if (mmvq_large_grf(s)) {
            strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class native_mmvq_wide_grf256, F, dpct_kernel_scalar<NCOLS>>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) * sycl::range(1, WARPS, WARP), sycl::range(1, WARPS, WARP)),
                sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { native_mmvq_wide_kernel<F, NCOLS>(w, x, y, n_in, n_out); });
            return;
        }
    }
    strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class native_mmvq_wide, F, dpct_kernel_scalar<NCOLS>>>(
        sycl::nd_range<3>(sycl::range(1, 1, blocks) * sycl::range(1, WARPS, WARP), sycl::range(1, WARPS, WARP)),
        [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { native_mmvq_wide_kernel<F, NCOLS>(w, x, y, n_in, n_out); });
}
namespace iq4jm=sycl::ext::oneapi::experimental::matrix;
inline float iq4_xmx_float_finish(const WideIQ4XS::W& pw,const Q81Block* activation,int sumi){
    return pw.d*(float)activation->ds[0]*(float)sumi;
}
template<int NT,int KB>class IQ4XmxVirtualKernel;
template<int NT,int KB>
void iq4_xmx_virtual_launch(const uint8_t* w,const Q81Block* x,float* y,int N,sycl::queue* q){
    using F=WideIQ4LookupProbe<false>;constexpr int NR=16,NS=16,XB=KB*8,RB=KB*sizeof(F::Block);
    q->parallel_for<IQ4XmxVirtualKernel<NT,KB>>(sycl::nd_range<1>((N+NR-1)/NR*256,256),
      [=](sycl::nd_item<1> it)[[sycl::reqd_sub_group_size(16)]]{
        auto group=it.get_group();auto sg=it.get_sub_group();int lid=it.get_local_linear_id(),sid=lid/16,lane=lid%16,base=it.get_group_linear_id()*NR,row=base+lane;
        auto& partial=*sycl::ext::oneapi::group_local_memory_for_overwrite<float[32*NT*NR]>(group);
        for(int virtual_id=sid;virtual_id<32;virtual_id+=NS){
        float acc[NT]={};
        for(int seg=virtual_id;seg<XB;seg+=32){
            F::W pw{};if(row<N)pw=F::load(reinterpret_cast<const F::Block*>(w+uint32_t(row)*uint32_t(RB))+seg/8,seg%8);
            iq4jm::joint_matrix<sycl::sub_group,int8_t,iq4jm::use::a,NT,32,iq4jm::layout::row_major> A;
            iq4jm::joint_matrix<sycl::sub_group,int8_t,iq4jm::use::b,32,NR,iq4jm::layout::ext_intel_packed> B;
            iq4jm::joint_matrix<sycl::sub_group,int32_t,iq4jm::use::accumulator,NT,NR> C;

                auto pa=sycl::address_space_cast<sycl::access::address_space::global_space,sycl::access::decorated::no>(x[seg].qs);
                iq4jm::joint_matrix_load(sg,A,pa,XB*sizeof(Q81Block));
                iq4jm::joint_matrix_fill(sg,B,0);

                    int kr=0;
                    iq4jm::joint_matrix_apply(sg,B,[&](auto& element){
                        const int word=kr<4?pw.lo[0]:kr<8?pw.lo[1]:kr<12?pw.lo[2]:kr<16?pw.lo[3]:kr<20?pw.hi[0]:kr<24?pw.hi[1]:kr<28?pw.hi[2]:pw.hi[3];
                        element=int8_t(uint32_t(word)>>(8*(kr%4)));++kr;
                    });


            iq4jm::joint_matrix_fill(sg,C,0);iq4jm::joint_matrix_mad(sg,C,A,B,C);

                int mr=0;
                iq4jm::joint_matrix_apply(sg,C,[&](auto& element){
                    acc[mr]+=iq4_xmx_float_finish(pw,x+mr*XB+seg,int(element));++mr;
                });


        }
#pragma unroll
        for(int j=0;j<NT;++j)partial[virtual_id*NT*NR+j*NR+lane]=acc[j];
        }
        it.barrier(sycl::access::fence_space::local_space);
        const int vl=lid%32;
        for(int rr=lid/32;rr<NR;rr+=8){
#pragma unroll
        for(int j=0;j<NT;++j){float v=partial[vl*NT*NR+j*NR+rr];v+=partial[(vl^16)*NT*NR+j*NR+rr];
#pragma unroll
            for(int off=8;off;off>>=1)v+=sycl::permute_group_by_xor(sg,v,off);
            if(vl==0&&base+rr<N)y[uint32_t(j)*uint32_t(N)+uint32_t(base+rr)]=v;
        }
        }
    });
}
template<int KB>void iq4_xmx_virtual_T(int T,const uint8_t* w,const Q81Block* x,float* y,int N,sycl::queue* q){
#define IQ4_XMX_T(t) case t:iq4_xmx_virtual_launch<t,KB>(w,x,y,N,q);break
    switch(T){IQ4_XMX_T(1);IQ4_XMX_T(2);IQ4_XMX_T(3);IQ4_XMX_T(4);IQ4_XMX_T(5);IQ4_XMX_T(6);IQ4_XMX_T(7);IQ4_XMX_T(8);}
#undef IQ4_XMX_T
}
inline bool wide_k() {   // STRATA_MMVQ_WIDE_K=0: Q4_K/Q5_K/IQ4_XS through the multi kernel (the old path)
    static const bool v = std::getenv("STRATA_MMVQ_WIDE_K") == nullptr || std::atoi(std::getenv("STRATA_MMVQ_WIDE_K")) != 0;
    return v;
}
template <typename F>
bool try_wide(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!wide_k() || ncols < 1 || ncols > 8 || n_in % QK != 0) return false;
    const auto s = strata::q_of(stream);
    switch (ncols) {
        case 1: launch_wide<F, 1>(weights, x_q8_1, y, n_in, n_out, s); return true;
        case 2: launch_wide<F, 2>(weights, x_q8_1, y, n_in, n_out, s); return true;
        case 3: launch_wide<F, 3>(weights, x_q8_1, y, n_in, n_out, s); return true;
        case 4: launch_wide<F, 4>(weights, x_q8_1, y, n_in, n_out, s); return true;
        case 5: launch_wide<F, 5>(weights, x_q8_1, y, n_in, n_out, s); return true;
        case 6: launch_wide<F, 6>(weights, x_q8_1, y, n_in, n_out, s); return true;
        case 7: launch_wide<F, 7>(weights, x_q8_1, y, n_in, n_out, s); return true;
        default: launch_wide<F, 8>(weights, x_q8_1, y, n_in, n_out, s); return true;
    }
}

// SYCL port: KREG small-batch kernels for Q4_K, Q5_K, Q6_K and IQ4_XS (STRATA_MMVQ_KREG=1, default off)
//
// K split across the work-group, activations in registers. Lane l of a group owns 32 weights of every row (8 lanes per
// 256-block, block l / 8, position group g = l % 8: the wide kernels' per-lane split) and loads its NCOLS activation
// pieces ONCE (plus, for Q4_K/Q5_K, the min term's activation sums). The group then streams tiles of R rows: R
// independent weight loads per lane, R x NCOLS dots, a transposed sub-group butterfly (each SIMD16 lane ends with
// R*NCOLS/16 finished sums) and a double-buffered SLM sum across the sub-groups (one SLM-only barrier per tile).
// The wide kernels re-read every column's activations per row (6 columns: ~10x the weight bytes in L1 loads, issued
// one at a time through one register block) and are issue-bound at 4-6 columns. Summation order differs from the
// wide kernels (FP32 rounding-level differences, not bitwise). A column's sum does not depend on the column count or
// the tile: the transposed butterfly adds the same pairs as a plain one and the SLM sum runs sub-group 0 first, so a
// T-column call is bitwise T one-column calls (the multi_exact contract; mmvq_kreg_parity checks it). To keep that,
// whether a call takes KREG never depends on ncols (IQ4_XS below 2048 rows at one column measured 0.91-0.97x of
// WideIQ4XS and takes KREG anyway). Q4_K/Q5_K need a 16-byte aligned matrix (as WideQ4K), IQ4_XS an 8-byte aligned
// one; any other matrix, n_in > 32768 (one work-group spans a row) or the flag unset keeps the existing kernels.
constexpr int KREG_SG = 16;
inline bool kreg_env() {   // latched before graph capture
    static const bool v = [] {
        const char* e = std::getenv("STRATA_MMVQ_KREG");
#ifdef STRATA_Q4_LITE
        bool on = e && e[0] == '1';
        if (e == nullptr || e[0] == '\0') {   // unset: on for the Xe2 GPU built into Lunar Lake (Arc 140V: 7% less decode time)
            try {
                const sycl::device d = dpct::get_in_order_queue().get_device();
                on = d.has(sycl::aspect::ext_oneapi_is_integrated_gpu) && intel_gpu_gen(d) == IntelGpuGen::Battlemage && !intel_gpu_xe3(d);
            } catch (...) {
            }
        }
        if (on) std::fprintf(stderr, "strata q4-dispatch: sycl_mmvq_kreg=1 (Q4_K/Q5_K/Q6_K/IQ4_XS mmvq at 1-8 columns; STRATA_MMVQ_KREG=0 turns off)\n");
#else
        const bool on = e && e[0] == '1';
        if (on) std::fprintf(stderr, "strata: STRATA_MMVQ_KREG=1: Q4_K/Q5_K/Q6_K/IQ4_XS mmvq at 1-8 columns runs the KREG kernels\n");
#endif
        return on;
    }();
    return v;
}
int g_kreg_override = -1;   // native_mmvq_set_kreg (tests): -1 = the STRATA_MMVQ_KREG latch
inline bool kreg_on() { return g_kreg_override >= 0 ? g_kreg_override != 0 : kreg_env(); }

template <int O, int N, int P>
__dpct_inline__ void kreg_tsum(float (&v)[P], const sycl::sub_group& sg, int lane) {
    if constexpr (O > 0) {
        constexpr int H = N / 2;
        const bool up = (lane & O) != 0;
#pragma unroll
        for (int i = 0; i < H; ++i) {
            const float lo = v[i], hi = v[i + H];   // values: a ?: of two array lvalues selects ADDRESSES and
            const float send = up ? lo : hi;        // sends v[] to private (global) memory
            const float keep = up ? hi : lo;
            v[i] = keep + sycl::permute_group_by_xor(sg, send, O);
        }
        kreg_tsum<O / 2, H, P>(v, sg, lane);
    }
}
struct KregActK { sycl::int4 ua, uc; float da, dc, sa, sc; };
__dpct_inline__ KregActK kreg_act_k(const Q81Block* xb, int g) {
    const int sb = 2 * (g >> 1), half = g & 1;
    const sycl::int4 ones(0x01010101, 0x01010101, 0x01010101, 0x01010101);
    KregActK v;
    v.ua = ld_q8_16(xb + sb, half); v.uc = ld_q8_16(xb + sb + 1, half);
    v.da = (float) xb[sb].ds[0]; v.dc = (float) xb[sb + 1].ds[0];
    v.sa = v.da * (float) dp4a4(ones, v.ua, 0);
    v.sc = v.dc * (float) dp4a4(ones, v.uc, 0);
    return v;
}
struct KregWK { sycl::int4 lo, hi; float dl, dh, ml, mh; };
// dm + the 12 scale bytes = the block's first 16 bytes; ggml get_scale_min_k4 for j = sb, sb + 1, branchless
__dpct_inline__ void kreg_scales_k(const sycl::int4 hdr, int g, KregWK& r) {
    const int sb = 2 * (g >> 1), sh = 8 * (sb & 3);
    const uint32_t A = ((uint32_t) hdr.y() >> sh) & 0xFFFF, B = ((uint32_t) hdr.z() >> sh) & 0xFFFF,
                   C = ((uint32_t) hdr.w() >> sh) & 0xFFFF;
    const uint32_t ls0 = A & 63, ls1 = (A >> 8) & 63, lm0 = B & 63, lm1 = (B >> 8) & 63;
    const uint32_t hs0 = (C & 0xF) | (((A >> 6) & 3) << 4), hs1 = ((C >> 8) & 0xF) | (((A >> 14) & 3) << 4);
    const uint32_t hm0 = ((C >> 4) & 0xF) | (((B >> 6) & 3) << 4), hm1 = ((C >> 12) & 0xF) | (((B >> 14) & 3) << 4);
    const bool lo4 = sb < 4;
    const uint32_t s0 = lo4 ? ls0 : hs0, s1 = lo4 ? ls1 : hs1, m0 = lo4 ? lm0 : hm0, m1 = lo4 ? lm1 : hm1;
    const sycl::half2 dmh = sycl::bit_cast<sycl::half2>(hdr.x());
    const float d = (float) dmh.x(), dmin = (float) dmh.y();
    r.dl = d * (float) s0; r.ml = dmin * (float) m0; r.dh = d * (float) s1; r.mh = dmin * (float) m1;
}
__dpct_inline__ float kreg_dot_k(const KregWK& r, const KregActK& v) {
    return r.dl * (v.da * (float) dp4a4(r.lo, v.ua, 0)) - r.ml * v.sa +
           r.dh * (v.dc * (float) dp4a4(r.hi, v.uc, 0)) - r.mh * v.sc;
}
struct KregQ4K {
    static constexpr int kTableWords = 0;
    static uint32_t table_entry(int) { return 0; }
    using Block = Q4KBlock; using A = KregActK; using W = KregWK;
    static A act(const Q81Block* xb, int g) { return kreg_act_k(xb, g); }
    static W load(const Block* b, int g) {
        W r;
        const sycl::int4 hdr = *reinterpret_cast<const sycl::int4*>(b);
        const sycl::int4 q = reinterpret_cast<const sycl::int4*>(b->qs)[g];
        r.lo = sycl::int4(q.x() & 0x0f0f0f0f, q.y() & 0x0f0f0f0f, q.z() & 0x0f0f0f0f, q.w() & 0x0f0f0f0f);
        r.hi = sycl::int4((q.x() >> 4) & 0x0f0f0f0f, (q.y() >> 4) & 0x0f0f0f0f, (q.z() >> 4) & 0x0f0f0f0f, (q.w() >> 4) & 0x0f0f0f0f);
        kreg_scales_k(hdr, g, r);
        return r;
    }
    static float dot(const W& r, const A& v) { return kreg_dot_k(r, v); }
};
struct KregQ5K {
    static constexpr int kTableWords = 0;
    static uint32_t table_entry(int) { return 0; }
    using Block = Q5KBlock; using A = KregActK; using W = KregWK;
    static A act(const Q81Block* xb, int g) { return kreg_act_k(xb, g); }
    static W load(const Block* b, int g) {
        W r;
        const int sb = 2 * (g >> 1), half = g & 1;
        const sycl::int4 hdr = *reinterpret_cast<const sycl::int4*>(b);
        const sycl::int4 q = reinterpret_cast<const sycl::int4*>(b->qs)[g];
        const sycl::int4 h = reinterpret_cast<const sycl::int4*>(b->qh)[half];
        auto hb = [](int v, int bit) { return ((v >> bit) & 0x01010101) << 4; };
        r.lo = sycl::int4((q.x() & 0x0f0f0f0f) | hb(h.x(), sb), (q.y() & 0x0f0f0f0f) | hb(h.y(), sb),
                          (q.z() & 0x0f0f0f0f) | hb(h.z(), sb), (q.w() & 0x0f0f0f0f) | hb(h.w(), sb));
        r.hi = sycl::int4(((q.x() >> 4) & 0x0f0f0f0f) | hb(h.x(), sb + 1), ((q.y() >> 4) & 0x0f0f0f0f) | hb(h.y(), sb + 1),
                          ((q.z() >> 4) & 0x0f0f0f0f) | hb(h.z(), sb + 1), ((q.w() >> 4) & 0x0f0f0f0f) | hb(h.w(), sb + 1));
        kreg_scales_k(hdr, g, r);
        return r;
    }
    static float dot(const W& r, const A& v) { return kreg_dot_k(r, v); }
};
struct KregQ6K {   // the wide Q6_K kernel's lane mapping and dot expression; (q - 32) per byte by (q + 0x60) ^ 0x80
    static constexpr int kTableWords = 0;
    static uint32_t table_entry(int) { return 0; }
    using Block = Q6KBlock;
    struct A { sycl::int4 u0, u1; float ds0, ds1; };
    struct W { int vi0[4], vi1[4]; float dsc0, dsc1; };
    static A act(const Q81Block* xb, int g) {
        const int bq8_offset = 4 * (g >> 2) + ((g & 3) >> 1);
        A a;
        a.u0 = ld_q8_16(xb + bq8_offset, g & 1); a.u1 = ld_q8_16(xb + bq8_offset + 2, g & 1);
        a.ds0 = (float) xb[bq8_offset].ds[0]; a.ds1 = (float) xb[bq8_offset + 2].ds[0];
        return a;
    }
    static W load(const Block* b, int g) {
        W r;
        const int vh_shift = 2 * ((g & 3) >> 1);
        const int qh4_idx = 2 * (g >> 2) + (g & 1);
        const int scale_offset = 8 * (g >> 2) + (g & 3);
        const sycl::int4 ql4 = load16_a2(b->ql + 16 * g), qh4 = load16_a2(b->qh + 16 * qh4_idx);
        const float d = b->d;
        r.dsc0 = d * (float) b->scales[scale_offset]; r.dsc1 = d * (float) b->scales[scale_offset + 4];
        const int vl[4] = {ql4.x(), ql4.y(), ql4.z(), ql4.w()};
        const int vh[4] = {qh4.x() >> vh_shift, qh4.y() >> vh_shift, qh4.z() >> vh_shift, qh4.w() >> vh_shift};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            r.vi0[p] = (int) ((uint32_t((vl[p] & 0x0f0f0f0f) | ((vh[p] << 4) & 0x30303030)) + 0x60606060u) ^ 0x80808080u);
            r.vi1[p] = (int) ((uint32_t(((vl[p] >> 4) & 0x0f0f0f0f) | (((vh[p] >> 4) << 4) & 0x30303030)) + 0x60606060u) ^ 0x80808080u);
        }
        return r;
    }
    static float dot(const W& r, const A& a) {
        int s0 = 0, s1 = 0;
        s0 = strata::dp4a(r.vi0[0], a.u0.x(), s0); s0 = strata::dp4a(r.vi0[1], a.u0.y(), s0);
        s0 = strata::dp4a(r.vi0[2], a.u0.z(), s0); s0 = strata::dp4a(r.vi0[3], a.u0.w(), s0);
        s1 = strata::dp4a(r.vi1[0], a.u1.x(), s1); s1 = strata::dp4a(r.vi1[1], a.u1.y(), s1);
        s1 = strata::dp4a(r.vi1[2], a.u1.z(), s1); s1 = strata::dp4a(r.vi1[3], a.u1.w(), s1);
        return a.ds0 * r.dsc0 * (float) s0 + a.ds1 * r.dsc1 * (float) s1;
    }
};
// IQ4_XS (lane g = sub-block g, as WideIQ4XS): the codebook through a 256-entry SLM table indexed by a qs byte,
// TL[b] = code(b & 15) | code(b >> 4) << 16, so two lookups and two shifts give four low and four high codes.
// The select-chain lookup (iq4_lut4) costs ~10 instructions per nibble and made a K-split kernel slower than WideIQ4XS.
struct KregIQ4XS {
    using Block = IQ4XSBlock;
    static constexpr int kTableWords = 256;
    static uint32_t table_entry(int i) {
        return (uint32_t) (uint8_t) kIq4nlTable[i & 15] | ((uint32_t) (uint8_t) kIq4nlTable[i >> 4] << 16);
    }
    struct A { sycl::int4 u0, u1; float ds; };
    struct W { sycl::int4 lo, hi; float d; };
    static A act(const Q81Block* xb, int g) {
        A a; a.u0 = ld_q8_16(xb + g, 0); a.u1 = ld_q8_16(xb + g, 1); a.ds = (float) xb[g].ds[0]; return a;
    }
    static W load(const Block* b, int g, const uint32_t* tl) {
        W r;
        const sycl::int2 hdr = *reinterpret_cast<const sycl::int2*>(b);              // 136 = 17 x 8: 8-byte aligned
        const sycl::int2* q2 = reinterpret_cast<const sycl::int2*>(b->qs + 16 * g);
        const sycl::int2 qa = q2[0], qb = q2[1];
        const uint32_t v[4] = {(uint32_t) qa.x(), (uint32_t) qa.y(), (uint32_t) qb.x(), (uint32_t) qb.y()};
        int lo[4], hi[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t P = tl[v[i] & 0xFF] | (tl[(v[i] >> 8) & 0xFF] << 8);
            const uint32_t Q = tl[(v[i] >> 16) & 0xFF] | (tl[v[i] >> 24] << 8);
            lo[i] = (int) ((P & 0xFFFFu) | (Q << 16));
            hi[i] = (int) ((P >> 16) | (Q & 0xFFFF0000u));
        }
        r.lo = sycl::int4(lo[0], lo[1], lo[2], lo[3]); r.hi = sycl::int4(hi[0], hi[1], hi[2], hi[3]);
        const uint32_t h0 = (uint32_t) hdr.x(), sl = (uint32_t) hdr.y();
        const int ls = (int) (((sl >> (8 * (g >> 1) + 4 * (g & 1))) & 0x0f) | (((h0 >> (16 + 2 * g)) & 0x03) << 4));
        r.d = (float) sycl::bit_cast<sycl::half>((uint16_t) (h0 & 0xFFFF)) * (float) (ls - 32);
        return r;
    }
    static float dot(const W& r, const A& v) { return r.d * v.ds * (float) dp4a4(r.hi, v.u1, dp4a4(r.lo, v.u0, 0)); }
};
template <int R, int NCOLS> constexpr int kreg_p() { return (R * NCOLS + KREG_SG - 1) / KREG_SG * KREG_SG; }
template <typename F, int NCOLS, int R>
void native_mmvq_kreg_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                             float* __restrict__ y, int n_in, int n_out, float* __restrict__ slm) {
    auto it = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
    const sycl::sub_group sg = it.get_sub_group();
    constexpr int P0 = R * NCOLS, P = kreg_p<R, NCOLS>(), PL = P / KREG_SG;
    const int lid = int(it.get_local_id(0)), lane = int(sg.get_local_linear_id()), sgi = lid / KREG_SG;
    const int nsg = int(it.get_local_range(0)) / KREG_SG;
    const int bpr = n_in / QK, x_stride = n_in / Q8K;
    const bool live = (lid >> 3) < bpr;
    const int kb = live ? (lid >> 3) : 0, g = lid & 7;
    typename F::A a[NCOLS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        a[j] = F::act(x + std::size_t(j) * x_stride + kb * (QK / Q8K), g);
        if (!live) a[j] = typename F::A{};
    }
    const uint32_t* tbl = nullptr;
    if constexpr (F::kTableWords > 0) {   // per-group codebook table after the two reduction buffers
        uint32_t* tw = reinterpret_cast<uint32_t*>(slm + 2 * nsg * P);
        for (int i = lid; i < F::kTableWords; i += int(it.get_local_range(0))) tw[i] = F::table_entry(i);
        it.barrier(sycl::access::fence_space::local_space);
        tbl = tw;
    }
    const int ntiles = (n_out + R - 1) / R;
    int buf = 0;
    for (int t = int(it.get_group(0)); t < ntiles; t += int(it.get_group_range(0))) {
        const int row0 = t * R;
        const typename F::Block* wt = w + std::size_t(row0) * bpr + kb;
        const int rlast = n_out - 1 - row0;
        typename F::W wv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if constexpr (F::kTableWords > 0) wv[r] = F::load(wt + (r < rlast ? r : rlast) * bpr, g, tbl);
            else wv[r] = F::load(wt + (r < rlast ? r : rlast) * bpr, g);
        }
        float v[P];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) v[r * NCOLS + j] = F::dot(wv[r], a[j]);
#pragma unroll
        for (int k = P0; k < P; ++k) v[k] = 0.0f;
        kreg_tsum<KREG_SG / 2, P, P>(v, sg, lane);
        float* b = slm + buf * nsg * P;
#pragma unroll
        for (int i = 0; i < PL; ++i) b[sgi * P + lane * PL + i] = v[i];
        it.barrier(sycl::access::fence_space::local_space);   // SLM-only fence (group_barrier also fences global)
        for (int k = lid; k < P0; k += int(it.get_local_range(0))) {
            float s = 0.0f;
            for (int q = 0; q < nsg; ++q) s += b[q * P + k];
            const int r = k / NCOLS, j = k % NCOLS;
            if (row0 + r < n_out) y[std::size_t(j) * n_out + row0 + r] = s;
        }
        buf ^= 1;   // the next tile writes the other buffer; this one is rewritten only after the next barrier
    }
}
template <typename F, int NCOLS, int R, int GRF>
void launch_kreg(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, dpct::queue_ptr s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const int L = ((n_in / QK) * 8 + KREG_SG - 1) / KREG_SG * KREG_SG;
    const int nsg = L / KREG_SG;
    constexpr int P = kreg_p<R, NCOLS>();
    const int tiles = (n_out + R - 1) / R;
    s->submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(2 * nsg * P + F::kTableWords), h);
        auto k = [=](sycl::nd_item<1>) [[sycl::reqd_sub_group_size(16)]] {
            native_mmvq_kreg_kernel<F, NCOLS, R>(w, x, y, n_in, n_out, slm.get_multi_ptr<sycl::access::decorated::no>().get());
        };
        const sycl::nd_range<1> nr(std::size_t(tiles) * L, L);
        if constexpr (GRF == 256)
            h.parallel_for<dpct_kernel_name<class native_mmvq_kreg_grf256, F, dpct_kernel_scalar<NCOLS>, dpct_kernel_scalar<R>>>(
                nr, sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>}, k);
        else
            h.parallel_for<dpct_kernel_name<class native_mmvq_kreg, F, dpct_kernel_scalar<NCOLS>, dpct_kernel_scalar<R>>>(nr, k);
    });
}
// Per-(format, columns) tile shape from a sweep on an Arc Pro B70 (2026-10-16): R rows per tile, GRF mode.
template <typename F, int NCOLS>
void kreg_dispatch(const void* w, const void* x, float* y, int n_in, int n_out, dpct::queue_ptr s) {
    if constexpr (std::is_same_v<F, KregIQ4XS>) {
        if constexpr (NCOLS == 1) launch_kreg<F, 1, 8, 128>(w, x, y, n_in, n_out, s);
        else launch_kreg<F, NCOLS, 4, 128>(w, x, y, n_in, n_out, s);
    } else if constexpr (std::is_same_v<F, KregQ6K>) {
        if constexpr (NCOLS <= 3) launch_kreg<F, NCOLS, 4, 128>(w, x, y, n_in, n_out, s);
        else launch_kreg<F, NCOLS, 2, 128>(w, x, y, n_in, n_out, s);
    } else {
        if constexpr (NCOLS == 1) launch_kreg<F, 1, 4, 128>(w, x, y, n_in, n_out, s);
        else if constexpr (NCOLS == 2) {
            if (n_in <= 4096) launch_kreg<F, 2, 8, 256>(w, x, y, n_in, n_out, s);
            else launch_kreg<F, 2, 4, 128>(w, x, y, n_in, n_out, s);
        } else if constexpr (NCOLS <= 4) launch_kreg<F, NCOLS, 4, 128>(w, x, y, n_in, n_out, s);
        else if constexpr (std::is_same_v<F, KregQ5K>) {
            if (n_in <= 4096) launch_kreg<F, NCOLS, 8, 256>(w, x, y, n_in, n_out, s);
            else launch_kreg<F, NCOLS, 2, 128>(w, x, y, n_in, n_out, s);
        } else launch_kreg<F, NCOLS, 8, 256>(w, x, y, n_in, n_out, s);
    }
}
template <typename F>
bool try_kreg(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!kreg_on()) return false;   // STRATA_MMVQ_KREG unset: nothing below runs
    if (ncols < 1 || ncols > 8 || n_out <= 0 || n_in <= 0 || n_in % QK != 0 || n_in > 32768) return false;
    if (!weights || !x_q8_1 || !y) return false;   // the caller's checks report it
    const uintptr_t wa = reinterpret_cast<uintptr_t>(weights);
    if ((std::is_same_v<F, KregQ4K> || std::is_same_v<F, KregQ5K>) && (wa & 15u) != 0) return false;
    if (std::is_same_v<F, KregIQ4XS> && (wa & 7u) != 0) return false;
    if ((wa & 1u) != 0 || (reinterpret_cast<uintptr_t>(x_q8_1) & 3u) != 0) return false;
    const auto s = strata::q_of(stream);
    switch (ncols) {
        case 1: kreg_dispatch<F, 1>(weights, x_q8_1, y, n_in, n_out, s); return true;
        case 2: kreg_dispatch<F, 2>(weights, x_q8_1, y, n_in, n_out, s); return true;
        case 3: kreg_dispatch<F, 3>(weights, x_q8_1, y, n_in, n_out, s); return true;
        case 4: kreg_dispatch<F, 4>(weights, x_q8_1, y, n_in, n_out, s); return true;
        case 5: kreg_dispatch<F, 5>(weights, x_q8_1, y, n_in, n_out, s); return true;
        case 6: kreg_dispatch<F, 6>(weights, x_q8_1, y, n_in, n_out, s); return true;
        case 7: kreg_dispatch<F, 7>(weights, x_q8_1, y, n_in, n_out, s); return true;
        default: kreg_dispatch<F, 8>(weights, x_q8_1, y, n_in, n_out, s); return true;
    }
}

// SYCL port: wide kernels for the 32-element formats Q8_0 (34-byte blocks) and IQ4_NL (18). Both are only 2-byte
// aligned, so the weights come through load16_a2 (page-safe). Q8_0: 2 lanes per block (16 quants each), 16 blocks
// per sub-group step; IQ4_NL: 1 lane per block (its 16 bytes = 32 nibbles), 32 blocks per step. One row per
// sub-group. The multi/small kernels these replace measured 26 GB/s (IQ4_NL 640 -> 2560) to ~300 GB/s.
struct Wide32Q8 {
    using Block = Q80Block;
    static constexpr int LPB = 2;
    struct W { sycl::int4 q; float d; int half; };
    struct A { sycl::int4 q; float d; };
    static W load(const Block* b, int l) {
        W r; r.half = l; r.q = load16_a2(b->qs + 16 * l); r.d = (float) b->d; return r;
    }
    static A act(const Q81Block* xb, int l) {
        return {ld_q8_16(xb, l), (float) xb->ds[0]};
    }
    static float dot(const W& r, const A& a) {
        return r.d * a.d * (float) dp4a4(r.q, a.q, 0);
    }
    static float apply(const W& r, const Q81Block* xb) {
        return dot(r, act(xb, r.half));
    }
};
// The packed view keeps scales separate. Its lane mapping and dot product are
// identical to Wide32Q8, including the FP32 reductions across multiple columns.
struct PackedWide32Q8 : Wide32Q8 {
    using Block = sycl::int4;
};
struct Wide32IQ4NL {
    using Block = IQ4NLBlock;
    static constexpr int LPB = 1;
    struct W { sycl::int4 lo, hi; float d; };
    struct A { sycl::int4 q0, q1; float d; };
    static W load(const Block* b, int) {
        W r;
        const sycl::int4 q = load16_a2(b->qs);
        const uint32_t v[4] = {(uint32_t) q.x(), (uint32_t) q.y(), (uint32_t) q.z(), (uint32_t) q.w()};
        int lo[4], hi[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { lo[i] = (int) iq4_lut4(v[i] & 0x0f0f0f0f); hi[i] = (int) iq4_lut4((v[i] >> 4) & 0x0f0f0f0f); }
        r.lo = sycl::int4(lo[0], lo[1], lo[2], lo[3]); r.hi = sycl::int4(hi[0], hi[1], hi[2], hi[3]);
        r.d = (float) b->d;
        return r;
    }
    static A act(const Q81Block* xb, int) {
        return {ld_q8_16(xb, 0), ld_q8_16(xb, 1), (float) xb->ds[0]};
    }
    static float dot(const W& r, const A& a) {
        return r.d * a.d * (float) dp4a4(r.hi, a.q1, dp4a4(r.lo, a.q0, 0));
    }
    static float apply(const W& r, const Q81Block* xb) {
        return dot(r, act(xb, 0));
    }
};
template <typename F, int NCOLS, int RPW>
void native_mmvq_wide32_rpw_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                   float* __restrict__ y, int n_in, int n_out) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int lane = int(item.get_local_id(2)), warp = int(item.get_local_id(1));
    const int row0 = (int(item.get_group(2)) * WARPS + warp) * RPW;
    if (row0 >= n_out) return;
    constexpr int BPS = WARP / F::LPB;
    const int blocks_per_row = n_in / 32;
    const int l = lane % F::LPB, sub = lane / F::LPB;
    const typename F::Block* wr[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) wr[r] = w + std::size_t(row0 + (row0 + r < n_out ? r : 0)) * blocks_per_row;
    float acc[RPW][NCOLS] = {};
    for (int kb = sub; kb < blocks_per_row; kb += BPS) {
        typename F::W wv[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) wv[r] = F::load(wr[r] + kb, l);
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const typename F::A a = F::act(x + std::size_t(j) * blocks_per_row + kb, l);
#pragma unroll
            for (int r = 0; r < RPW; ++r) acc[r][j] += F::dot(wv[r], a);
        }
    }
    auto sg = item.get_sub_group();
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            float v = acc[r][j];
#pragma unroll
            for (int o = WARP / 2; o > 0; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
            if (lane == 0 && row0 + r < n_out) y[std::size_t(j) * n_out + row0 + r] = v;
        }
}
template <typename F, int NCOLS, bool GateOutput = false>
void native_mmvq_wide32_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                               float* __restrict__ y, int n_in, int n_out, const sycl::half* packed_scales = nullptr,
                               const float* gate = nullptr) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int lane = int(item.get_local_id(2)), warp = int(item.get_local_id(1));
    const int row = int(item.get_group(2)) * WARPS + warp;
    if (row >= n_out) return;
    constexpr int BPS = WARP / F::LPB;                  // blocks per sub-group step
    const int blocks_per_row = n_in / 32;
    const int l = lane % F::LPB, sub = lane / F::LPB;
    const size_t first = std::size_t(row) * blocks_per_row;
    float acc[NCOLS] = {};
    for (int kb = sub; kb < blocks_per_row; kb += BPS) {
        typename F::W wv;
        if constexpr (std::is_same_v<F, PackedWide32Q8>) {
            const size_t i = first + kb;
            wv = {w[2 * i + l], float(packed_scales[i]), l};
        } else {
            wv = F::load(w + first + kb, l);
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) acc[j] += F::apply(wv, x + std::size_t(j) * blocks_per_row + kb);
    }
    auto sg = item.get_sub_group();
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        float v = acc[j];
#pragma unroll
        for (int o = WARP / 2; o > 0; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
        if (lane == 0) {
            if constexpr (GateOutput) v *= 1.0f / (1.0f + sycl::native::exp(-gate[j]));
            y[std::size_t(j) * n_out + row] = v;
        }
    }
}
template <typename F, int NCOLS>
void launch_wide32(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, dpct::queue_ptr s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    if constexpr (strata::core::kCompiledGeometry.n_embd != 2560) {
        int rpw = std::getenv("STRATA_MMVQ_WIDE_K_RPW") != nullptr ? wide_k_rpw() : 1;
        static const bool shape_reuse = strata::bm_default_on("STRATA_MMVQ_SHAPE_RPW", s->get_device());
        if (shape_reuse && std::getenv("STRATA_MMVQ_WIDE_K_RPW") == nullptr &&
            strata::intel_gpu_gen(s->get_device()) == strata::IntelGpuGen::Battlemage &&
            NCOLS >= 2 && NCOLS <= 8 && n_out >= 512) {
            rpw = 2;
        }
#define STRATA_W32R(RP) if (rpw == RP) { \
            const unsigned b = unsigned((std::size_t(n_out) + WARPS * RP - 1) / (WARPS * RP)); \
            if (mmvq_large_grf(s)) { \
                strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class native_mmvq_wide32_rpw_grf256, F, dpct_kernel_scalar<NCOLS>, dpct_kernel_scalar<RP>>>( \
                    sycl::nd_range<3>(sycl::range(1, 1, b) * sycl::range(1, WARPS, WARP), sycl::range(1, WARPS, WARP)), \
                    sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>}, \
                    [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { native_mmvq_wide32_rpw_kernel<F, NCOLS, RP>(w, x, y, n_in, n_out); }); \
            } else { \
                strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class native_mmvq_wide32_rpw, F, dpct_kernel_scalar<NCOLS>, dpct_kernel_scalar<RP>>>( \
                    sycl::nd_range<3>(sycl::range(1, 1, b) * sycl::range(1, WARPS, WARP), sycl::range(1, WARPS, WARP)), \
                    [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { native_mmvq_wide32_rpw_kernel<F, NCOLS, RP>(w, x, y, n_in, n_out); }); \
            } \
            return; }
        STRATA_W32R(2) STRATA_W32R(4)
#undef STRATA_W32R
    }
    const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
    strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class native_mmvq_wide32, F, dpct_kernel_scalar<NCOLS>>>(
        sycl::nd_range<3>(sycl::range(1, 1, blocks) * sycl::range(1, WARPS, WARP), sycl::range(1, WARPS, WARP)),
        [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { native_mmvq_wide32_kernel<F, NCOLS>(w, x, y, n_in, n_out); });
}
inline bool wide_32() {   // STRATA_MMVQ_WIDE_32=0: Q8_0/IQ4_NL through the small/multi kernels (the old path)
    static const bool v = std::getenv("STRATA_MMVQ_WIDE_32") == nullptr || std::atoi(std::getenv("STRATA_MMVQ_WIDE_32")) != 0;
    return v;
}
template <typename F>
bool try_wide32(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!wide_32() || ncols < 1 || ncols > 8 || n_in % 32 != 0) return false;
    const auto s = strata::q_of(stream);
    switch (ncols) {
        case 1: launch_wide32<F, 1>(weights, x_q8_1, y, n_in, n_out, s); return true;
        case 2: launch_wide32<F, 2>(weights, x_q8_1, y, n_in, n_out, s); return true;
        case 3: launch_wide32<F, 3>(weights, x_q8_1, y, n_in, n_out, s); return true;
        case 4: launch_wide32<F, 4>(weights, x_q8_1, y, n_in, n_out, s); return true;
        case 5: launch_wide32<F, 5>(weights, x_q8_1, y, n_in, n_out, s); return true;
        case 6: launch_wide32<F, 6>(weights, x_q8_1, y, n_in, n_out, s); return true;
        case 7: launch_wide32<F, 7>(weights, x_q8_1, y, n_in, n_out, s); return true;
        default: launch_wide32<F, 8>(weights, x_q8_1, y, n_in, n_out, s); return true;
    }
}

// SYCL port: alignment experiment - Q6_K blocks repacked at a 224-byte stride (every block 16-byte aligned).
template <int NCOLS>
void launch_q6k_wide224(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, dpct::queue_ptr s) {
    const auto* w = static_cast<const Q6KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
    strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class native_mmvq_q6k_wide224, dpct_kernel_scalar<NCOLS>>>(
        sycl::nd_range<3>(sycl::range(1, 1, blocks) * sycl::range(1, WARPS, WARP), sycl::range(1, WARPS, WARP)),
        [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { native_mmvq_q6k_wide_kernel<NCOLS, 1, WARP, 224>(w, x, y, n_in, n_out); });
}
bool g_q6k_wide = std::getenv("STRATA_MMVQ_WIDE") == nullptr || std::atoi(std::getenv("STRATA_MMVQ_WIDE")) != 0;

template <typename F, int NCOLS, int RPW>
void launch_rowwarp(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, dpct::queue_ptr s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const unsigned blocks = unsigned((std::size_t(n_out) + WARPS * RPW - 1) / (WARPS * RPW));
    strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class native_mmvq_rowwarp, F, dpct_kernel_scalar<NCOLS>, dpct_kernel_scalar<RPW>>>(
        sycl::nd_range<3>(sycl::range(1, 1, blocks) * sycl::range(1, WARPS, WARP), sycl::range(1, WARPS, WARP)),
        [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { native_mmvq_rowwarp_kernel<F, NCOLS, RPW>(w, x, y, n_in, n_out); });
}
inline int rowwarp_rpw() {   // STRATA_MMVQ_RPW: 0 = the shared kernel, 1/2/4 = rows per warp (bench knob)
    static const int v = std::getenv("STRATA_MMVQ_RPW") ? std::atoi(std::getenv("STRATA_MMVQ_RPW")) : 0;   // default: the shared kernel (measured equal at warm clocks)
    return v;
}

template <typename F, int NCOLS>
void launch_multi_n(const void *weights, const void *x_q8_1, float *y, int n_in,
                    int n_out, dpct::queue_ptr s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};
    dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});
    if (!g_multi_exact) {
        constexpr int NW = NCOLS <= 4 ? 4 : 2;
        constexpr int ROWS = 1;   // SYCL port: one row per work-group (more groups: the kernel is latency-bound here)
        const unsigned blocks = unsigned((std::size_t(n_out) + ROWS - 1) / ROWS);
        strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<
            class native_mmvq_multi_kernel_646c3d, F,
            dpct_kernel_scalar<NCOLS>, dpct_kernel_scalar<NW>,
            dpct_kernel_scalar<2>>>(
            sycl::nd_range<3>(sycl::range(1, 1, blocks) * sycl::range(1, NW, WARP),
                              sycl::range(1, NW, WARP)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                native_mmvq_multi_kernel<F, NCOLS, NW, ROWS>(w, x, y, n_in, n_out);
            });
        return;
    }
    const dpct::dim3 threads(WARP, WARPS);
    // #783 PR-h (stuchapin909): two rows per block for every K, not only small K - each row keeps its own partial sums and
    // reduction, so a row's result does not depend on its neighbour; STRATA_NO_MMVQ_ROWS2=1 keeps one row for large K
    static const bool rows1 = [] {
        const char* v = std::getenv("STRATA_NO_MMVQ_ROWS2");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    if (rows1 && n_in / F::DIV >= F::BPI) {
        if (s26_tsum_on()) {
            strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<
                class native_mmvq_multi_kernel_2a7dda, F,
                dpct_kernel_scalar<NCOLS>, dpct_kernel_scalar<WARPS>,
                dpct_kernel_scalar<1>, dpct_kernel_scalar<true>>>(
                sycl::nd_range<3>(sycl::range(1, 1, unsigned(n_out)) * threads, threads),
                exp_props,
                [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                    native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, true>(w, x, y, n_in, n_out);
                });
        } else {
            strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<
                class native_mmvq_multi_kernel_23124e, F,
                dpct_kernel_scalar<NCOLS>, dpct_kernel_scalar<WARPS>,
                dpct_kernel_scalar<1>, dpct_kernel_scalar<false>>>(
                sycl::nd_range<3>(sycl::range(1, 1, unsigned(n_out)) * threads, threads),
                exp_props,
                [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                    native_mmvq_multi_kernel<F, NCOLS, WARPS, 1>(w, x, y, n_in, n_out);
                });
        }
        return;
    }
    constexpr int ROWS = 2;
    const unsigned blocks = unsigned((std::size_t(n_out) + ROWS - 1) / ROWS);
    if (s26_tsum_on()) {
        strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<
            class native_mmvq_multi_kernel_279861, F,
            dpct_kernel_scalar<NCOLS>, dpct_kernel_scalar<WARPS>,
            dpct_kernel_scalar<ROWS>, dpct_kernel_scalar<true>>>(
            sycl::nd_range<3>(sycl::range(1, 1, blocks) * threads, threads),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                native_mmvq_multi_kernel<F, NCOLS, WARPS, ROWS, true>(w, x, y, n_in, n_out);
            });
    } else {
        strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<
            class native_mmvq_multi_kernel_75e8ad, F, dpct_kernel_scalar<NCOLS>,
            dpct_kernel_scalar<WARPS>, dpct_kernel_scalar<ROWS>,
            dpct_kernel_scalar<false>>>(
            sycl::nd_range<3>(sycl::range(1, 1, blocks) * threads, threads),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                native_mmvq_multi_kernel<F, NCOLS, WARPS, ROWS>(w, x, y, n_in, n_out);
            });
    }
}

template<typename F>
void launch_multi(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                  void* stream) {
    const auto s = strata::q_of(stream);
    switch (ncols) {
        case 2: launch_multi_n<F, 2>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 3: launch_multi_n<F, 3>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 4: launch_multi_n<F, 4>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 5: launch_multi_n<F, 5>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 6: launch_multi_n<F, 6>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 7: launch_multi_n<F, 7>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 8: launch_multi_n<F, 8>(weights, x_q8_1, y, n_in, n_out, s); break;
        default: throw std::invalid_argument("native MMVQ multi-column launch requires 2 <= ncols <= 8");
    }
}

void validate_shape(int n_in, int ncols, int block_elems = Q8K) {
    if (n_in <= 0 || n_in % block_elems != 0) {
        throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by its block element count");
    }
    if (ncols < 1 || ncols > MAX_NCOLS) throw std::invalid_argument("native MMVQ requires 1 <= ncols <= 8");
}
void validate_shape_quant(int n_in, int ncols, int block_elems = Q8K) {
    if (n_in <= 0 || n_in % block_elems != 0) {
        throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by its block element count");
    }
    if (ncols < 1) throw std::invalid_argument("native MMVQ quantize requires ncols >= 1");
}
void validate_pointer(const void* p) {
    if (!p || reinterpret_cast<std::uintptr_t>(p) % 4 != 0) {
        throw std::invalid_argument("native MMVQ requires non-null 4-byte aligned device pointers");
    }
}
void validate_stream(void* stream) {
    if (!stream) throw std::invalid_argument("native MMVQ requires an explicit non-null CUDA stream");
}
void launch_check() {
    /*
    DPCT1010: SYCL uses exceptions to report errors and does not use the
    error codes. The cudaGetLastError function call was replaced with 0. You
    need to rewrite this code.
    */
    const auto error = 0;
    /*
    DPCT1000: Error handling if-stmt was detected but could not be
    rewritten.
    */
    if (error != 0) {
        /*
        DPCT1009: SYCL reports errors using exceptions and does not use
        error codes. Please replace the "get_error_string_dummy(...)" with a
        real error-handling function.
        */
        /*
        DPCT1001: The statement could not be removed.
        */
        throw std::runtime_error(std::string("native MMVQ launch: ") +
                                 dpct::get_error_string_dummy(error));
    }
}


#if defined(STRATA_HIP_GFX906)
// ---- AMD (wave64) layout: one wavefront per R rows, four wavefronts per block, the row's blocks strided over the
// 64 lanes exactly as the CUDA kernels stride them over a block (kbx = lane / T, stride 64 / T), and a 64-lane
// butterfly instead of the LDS partials and __syncthreads of the one-block-per-row layout: on gfx906 a block per
// 2 KB row spent most of its time being launched and joined.  The SAME kernel serves every column count 1..8, so a
// column's sums do not depend on how many columns (verify tokens) ride along.  STRATA_MMVQ_WAVE=0: the CUDA layout.
bool g_wave_off = std::getenv("STRATA_MMVQ_WAVE") && std::string(std::getenv("STRATA_MMVQ_WAVE")) == "0";
template<typename F, int NCOLS, int R>
__launch_bounds__(256)
__global__ void native_mmvq_wave_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPIW = 64 / F::T;
    static_assert(64 % F::T == 0, "a block's threads must tile the wavefront");
    const int lane = int(threadIdx.x) & 63;
    const int row0 = (int(blockIdx.x) * 4 + (int(threadIdx.x) >> 6)) * R;
    if (row0 >= n_out) return;
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    const int kqs = F::kqs(lane);
    float tmp[NCOLS][R] = {};
    for (int kbx = lane / F::T; kbx < blocks_per_row; kbx += BPIW) {
        const int kby = kbx * F::KBY;
#pragma unroll
        for (int i = 0; i < R; ++i) {
            if (row0 + i < n_out) {
                const typename F::W wv = F::load(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j)
#pragma unroll
        for (int i = 0; i < R; ++i) {
            float v = tmp[j][i];
#pragma unroll
            for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off, 64);
            if (lane == 0 && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = v;
        }
}
template<typename F, int NCOLS>
void wave_launch_n(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    constexpr int R = 1;
    const unsigned blocks = unsigned((std::size_t(n_out) + 4 * R - 1) / (4 * R));
    native_mmvq_wave_kernel<F, NCOLS, R><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out);
}
template<typename F>
void wave_launch(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 1: wave_launch_n<F, 1>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 2: wave_launch_n<F, 2>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 3: wave_launch_n<F, 3>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 4: wave_launch_n<F, 4>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 5: wave_launch_n<F, 5>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 6: wave_launch_n<F, 6>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 7: wave_launch_n<F, 7>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 8: wave_launch_n<F, 8>(weights, x_q8_1, y, n_in, n_out, s); break;
        default: throw std::invalid_argument("native MMVQ (wave) requires 1 <= ncols <= 8");
    }
}
#define STRATA_WAVE_MMVQ(...) \
    if (!g_wave_off) { wave_launch<__VA_ARGS__>(weights, x_q8_1, y, n_in, n_out, ncols, stream); launch_check(); return; }
#else
#define STRATA_WAVE_MMVQ(...)
#endif

template<typename Weight, int Qi>
void small_mmvq(const void* weights, const void* x_q8_1, float* y,
                int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    STRATA_WAVE_MMVQ(SmallTraits<Weight, Qi>)
    if (ncols > 1) {
        launch_multi<SmallTraits<Weight, Qi>>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Weight*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = strata::q_of(stream);
    const dpct::dim3 threads(WARP, WARPS);
    if (n_in / 32 < 2 * WARPS * WARP / Qi) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        /*
        DPCT1049: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */
        {
            iq4nl_values.init(*s);

            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            strata::kprof::kp(s, __FILE__, __func__, __LINE__)->submit([&](sycl::handler &cgh) {
                auto iq4nl_values_ptr_ct1 = iq4nl_values.get_ptr();

                cgh.parallel_for<dpct_kernel_name<
                    class native_small_mmvq_kernel_95f41f, Weight,
                    dpct_kernel_scalar<Qi>, dpct_kernel_scalar<true>>>(
                    sycl::nd_range<3>(sycl::range(1, 1, blocks) * threads,
                                      threads),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            native_small_mmvq_kernel<Weight, Qi, true>(
                                w, x, y, n_in, n_out, iq4nl_values_ptr_ct1);
                        });
            });
        }
    } else {
        /*
        DPCT1049: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */
        iq4nl_values.init(*s);

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::kprof::kp(s, __FILE__, __func__, __LINE__)->submit([&](sycl::handler &cgh) {
            auto iq4nl_values_ptr_ct1 = iq4nl_values.get_ptr();

            cgh.parallel_for<dpct_kernel_name<
                class native_small_mmvq_kernel_d00fb9, Weight,
                dpct_kernel_scalar<Qi>, dpct_kernel_scalar<false>>>(
                sycl::nd_range<3>(sycl::range(1, 1, unsigned(n_out)) * threads,
                                  threads),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        native_small_mmvq_kernel<Weight, Qi, false>(
                            w, x, y, n_in, n_out, iq4nl_values_ptr_ct1);
                    });
        });
    }
    launch_check();
}

template<typename Weight, int Qi>
void small_f32(const void* weights, const float* x, void* scratch_q8_1,
               float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    small_mmvq<Weight, Qi>(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

// ============================ STRATA_Q8_PACKED=1: the packed Q8_0 decode layout (opt-in) ============================
//
// A lossless load-time repack of a Q8_0 matrix: the SAME int8 values in a qs plane (row-major, n_in bytes per row)
// followed by the SAME fp16 scales in a d plane (row-major, n_in / 32 per row) - no requantization, same bytes.
// The GGUF's 34-byte blocks leave every int 2-byte aligned (load_int_b2 = two 16-bit loads); the planes give each
// thread one aligned 8-byte run, read with streaming (non-temporal) loads. Every thread owns exactly the bytes of
// the ncols = 1 / multi-column EXACT layout (block kbx = tid / 4 + 32 i, ints 2 (tid % 4) and +1), accumulates them
// in the same order with the same expression, and the cross-warp sum and XOR tree are the same: every output is
// BITWISE equal to native_small_mmvq_kernel / native_mmvq_multi_kernel<SmallTraits<Q80Block, 8>, NC, 4, 1>.
// Eligible: 1024 <= n_in <= 4096 and n_out >= 2048, run as 640 persistent workgroups (a grid-stride over rows, two
// partial buffers). Measured on gfx1151 (S26, 8 real UD-IQ4_XS layers per shape, paired, 1-5 columns): 2560 ->
// 6144/10240/12288 +10-12% per call (engine trace: -10.7% on those calls). 6144 -> 2560 (one workgroup per row)
// was +2-4% standalone but -3% in the engine, and rows < 2048 lose: neither is packed.
#if defined(__HIPCC__)
#define STRATA_Q8P_LOAD(p) __builtin_nontemporal_load(p)
#else
/*
DPCT1098: The '*' expression is used instead of the __ldcs call. These two
expressions do not provide the exact same functionality. Check the generated
code for potential precision and/or performance issues.
*/
/*
DPCT1064: Migrated __ldcs call is used in a macro/template definition and
may not be valid for all macro/template uses. Adjust the code.
*/
#define STRATA_Q8P_LOAD(p) (*(p))
#endif
constexpr int Q8P_PERSIST_GRID = 640;
constexpr int Q8P_PERSIST_MAX_IN = 4096;

template <int NCOLS, bool TS = false>
/*
DPCT1110: The total declared local variable size in device function
native_q8_0_packed_kernel exceeds 128 bytes and may cause high register
pressure. Consult with your hardware vendor to find the total register size
available and adjust the code, or use smaller sub-group size to avoid high
register pressure.
*/
__dpct_inline__ void
native_q8_0_packed_kernel(const int8_t *__restrict__ qs,
                          const sycl::half *__restrict__ dpl,
                          const Q81Block *__restrict__ x, float *__restrict__ y,
                          int n_in, int n_out, int row_step) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int tid =
        WARP * int(item_ct1.get_local_id(1)) + int(item_ct1.get_local_id(2));
    const int nb = n_in / 32;
    const int kqs = 2 * (tid % 4);
    auto &partial = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[2][WARPS - 1][NCOLS][WARP]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    int buf = 0;
    for (int row = int(item_ct1.get_group(2)); row < n_out;
         row += row_step, buf ^= 1) {
        float tmp[NCOLS] = {};
        for (int kbx = tid / 4; kbx < nb; kbx += 2 * WARPS * WARP / 8) {
            const std::size_t block = std::size_t(row) * nb + kbx;
            const int* p = reinterpret_cast<const int*>(qs + block * 32) + kqs;
            const int v0 = STRATA_Q8P_LOAD(p);
            const int v1 = STRATA_Q8P_LOAD(p + 1);
            const float d0 = dpl[block];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const Q81Block* xb = x + std::size_t(j) * nb + kbx;
                const int* u = reinterpret_cast<const int*>(xb->qs);
                int sumi = 0;
                sumi = STRATA_DP4A(v0, u[kqs], sumi);
                sumi = STRATA_DP4A(v1, u[kqs + 1], sumi);
                const float d1 = xb->ds[0];
                tmp[j] += d0 * d1 * float(sumi);
            }
        }
        if (item_ct1.get_local_id(1) > 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j)
                partial[buf][item_ct1.get_local_id(1) - 1][j]
                       [item_ct1.get_local_id(2)] = tmp[j];
        }
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        if (TS && item_ct1.get_local_id(1) ==
                      0) { // S26 STRATA_TSUM=1: one transposed butterfly,
                           // bitwise the same sums
            constexpr int P = s26ts::pow2_ceil(NCOLS);
            float v[P];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] +=
                    partial[buf][l][j][item_ct1.get_local_id(2)];
                v[j] = tmp[j];
            }
#pragma unroll
            for (int j = NCOLS; j < P; ++j) v[j] = 0.0f;
            const float sum = s26ts::tsum<P>(v, int(item_ct1.get_local_id(2)));
            const int j = s26ts::tsum_token<P>(int(item_ct1.get_local_id(2)));
            if (int(item_ct1.get_local_id(2)) == s26ts::tsum_lane<P>(j) &&
                j < NCOLS) y[std::size_t(j) * n_out + row] = sum;
        } else if (item_ct1.get_local_id(1) == 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] +=
                    partial[buf][l][j][item_ct1.get_local_id(2)];
                tmp[j] = warp_sum(tmp[j]);
                if (item_ct1.get_local_id(2) == 0)
                    y[std::size_t(j) * n_out + row] = tmp[j];
            }
        }
    }
}

struct Q8Packed { const int8_t *qs; const sycl::half * d; int n_in, n_out; };
std::unordered_map<const void*, Q8Packed>& q8_packed_registry() {
    static std::unordered_map<const void*, Q8Packed> registry;
    return registry;
}

#ifdef STRATA_Q4_LITE
template <int Input, int Columns, bool Distributed = false>
inline void qwen4_packed_row(sycl::sub_group sg, const Q8Packed& matrix, size_t row, const Q81Block* x, float* y) {
    constexpr int Width = 16, Blocks = Input / 32;
    const auto* codes = reinterpret_cast<const sycl::int4*>(matrix.qs);
    const int lane = sg.get_local_linear_id(), half = lane % 2;
    float sum[2][Columns]{};
    // Keep the original SIMD32 accumulation chains independent. Fold
    // them together at the first step of the existing FP32 reduction.
#pragma unroll
    for (int group = 0; group < 2; ++group) {
#pragma unroll
        for (int block = lane / 2 + group * (Width / 2); block < Blocks; block += Width) {
            const size_t i = row * Blocks + block;
            const Wide32Q8::W weight{codes[2 * i + half], float(matrix.d[i]), half};
#pragma unroll
            for (int c = 0; c < Columns; ++c)
                sum[group][c] += Wide32Q8::apply(weight, x + c * Blocks + block);
        }
    }
    if constexpr (Distributed) {
        float partial[Columns];
#pragma unroll
        for (int c = 0; c < Columns; ++c) partial[c] = sum[0][c] + sum[1][c];
        const float value = qwen4_column_sum(sg, partial);
        if (lane < Columns) y[size_t(lane) * matrix.n_out + row] = value;
    } else {
#pragma unroll
        for (int c = 0; c < Columns; ++c) {
            float value = sum[0][c] + sum[1][c];
#pragma unroll
            for (int offset = Width / 2; offset > 0; offset /= 2)
                value += sycl::permute_group_by_xor(sg, value, offset);
            if (lane == 0) {
                y[size_t(c) * matrix.n_out + row] = value;
            }
        }
    }
}

#endif
template <int Input, int Columns, int Threads, bool Pair, bool Mixed = false>
void qwen4_packed_simd16(const Q8Packed& w, const Q81Block* x, float* y, sycl::queue* s,
                         Q8Packed second, float* y2) {
#ifdef STRATA_Q4_LITE
    constexpr int Width = 16;
#else
    constexpr int Width = 16, Blocks = Input / 32;
#endif
    const sycl::range<2> local(1, Threads);
    const size_t rows = size_t(w.n_out) + (Mixed ? second.n_out : 0);
    strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<
        dpct_kernel_name<class Qwen4PackedProjection16, dpct_kernel_scalar<Input>, dpct_kernel_scalar<Columns>,
                         dpct_kernel_scalar<Threads>, dpct_kernel_scalar<Pair>, dpct_kernel_scalar<Mixed>>>(
        sycl::nd_range<2>{{Pair && !Mixed ? 2u : 1u, rows * Width}, local},
        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(Width)]] {
            const size_t global_row = item.get_global_id(1) / Width;
            const bool use_second = Mixed ? global_row >= size_t(w.n_out) : Pair && item.get_group(0) != 0;
            const auto& matrix = use_second ? second : w;
#ifndef STRATA_Q4_LITE
            const auto* codes = reinterpret_cast<const sycl::int4*>(matrix.qs);
            const auto sg = item.get_sub_group();
            const int lane = sg.get_local_linear_id(), half = lane % 2;
#endif
            const size_t row = Mixed && use_second ? global_row - size_t(w.n_out) : global_row;
#ifdef STRATA_Q4_LITE
            qwen4_packed_row<Input, Columns>(item.get_sub_group(), matrix, row, x, use_second ? y2 : y);
#else
            float sum[2][Columns]{};
            // Keep the original SIMD32 accumulation chains independent. Fold
            // them together at the first step of the existing FP32 reduction.
#pragma unroll
            for (int group = 0; group < 2; ++group) {
#pragma unroll
                for (int block = lane / 2 + group * (Width / 2); block < Blocks; block += Width) {
                    const size_t i = row * Blocks + block;
                    const Wide32Q8::W weight{codes[2 * i + half], float(matrix.d[i]), half};
#pragma unroll
                    for (int c = 0; c < Columns; ++c)
                        sum[group][c] += Wide32Q8::apply(weight, x + c * Blocks + block);
                }
            }
#pragma unroll
            for (int c = 0; c < Columns; ++c) {
                float value = sum[0][c] + sum[1][c];
#pragma unroll
                for (int offset = Width / 2; offset > 0; offset /= 2)
                    value += sycl::permute_group_by_xor(sg, value, offset);
                if (lane == 0) {
                    (use_second ? y2 : y)[size_t(c) * matrix.n_out + row] = value;
                }
            }
#endif
        });
}

// The K/V and shared gate/up GEMVs have only 512 output rows. One workgroup
// computes a complete row, with a subgroup for each original set of sixteen
// Q8 blocks. Keep the four FP32 terms of every lane in their reference order.
template <int NCOLS, bool Pair = false, bool GateOutput = false>
void qwen4_packed_launch(const Q8Packed& w, const Q81Block* x, float* y, sycl::queue* s,
                         Q8Packed second = {}, float* y2 = nullptr, const float* gate = nullptr) {
    if constexpr (!GateOutput && NCOLS >= 2) {
        if (w.n_in == 2048 && w.n_out == 512) {
            qwen4_packed_simd16<2048, NCOLS, 256, Pair>(w, x, y, s, second, y2);
            return;
        }
        if constexpr (!Pair) {
            if (w.n_in == 4096 && w.n_out == 2048) {
                qwen4_packed_simd16<4096, NCOLS, 256, Pair>(w, x, y, s, second, y2);
                return;
            }
            if (NCOLS >= 3 && w.n_in == 2048 && w.n_out == 8192) {
                qwen4_packed_simd16<2048, NCOLS, 128, Pair>(w, x, y, s, second, y2);
                return;
            }
        }
    }
    const unsigned groups = (unsigned(w.n_out) + WARPS - 1) / WARPS;
    const sycl::range<3> local(1, WARPS, WARP);
    strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<
        dpct_kernel_name<class Qwen4PackedProjection, dpct_kernel_scalar<NCOLS>, dpct_kernel_scalar<Pair>, dpct_kernel_scalar<GateOutput>>>(
        sycl::nd_range<3>(sycl::range<3>(Pair ? 2 : 1, 1, groups) * local, local),
        [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(32)]] {
            const bool use_second = Pair && item.get_group(0) != 0;
            const auto& matrix = use_second ? second : w;
            native_mmvq_wide32_kernel<PackedWide32Q8, NCOLS, GateOutput>(
                reinterpret_cast<const sycl::int4*>(matrix.qs), x, use_second ? y2 : y, w.n_in, w.n_out, matrix.d, gate);
        });
}

template <int NCOLS>
void q8_packed_launch(const Q8Packed &w, const Q81Block *x, float *y,
                      dpct::queue_ptr s) {
    if ((strata::qwen4_bmg::moe() || strata::qwen4_bmg::qsa() || strata::qwen4_bmg::dense_gdn()) && strata::qwen4_bmg::verify(s->get_device())) {
        qwen4_packed_launch<NCOLS>(w, x, y, s);
        return;
    }
    const bool persist = w.n_in <= Q8P_PERSIST_MAX_IN;
    const int grid = persist ? (std::min)(w.n_out, Q8P_PERSIST_GRID) : w.n_out;
    if (s26_tsum_on())
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class native_q8_0_packed_kernel_851f07,
                                         dpct_kernel_scalar<NCOLS>,
                                         dpct_kernel_scalar<true>>>(
            sycl::nd_range<3>(sycl::range(1, 1, unsigned(grid)) *
                                  sycl::range(1, WARPS, WARP),
                              sycl::range(1, WARPS, WARP)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                native_q8_0_packed_kernel<NCOLS, true>(
                    w.qs, w.d, x, y, w.n_in, w.n_out, persist ? grid : w.n_out);
            });
    } else {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->/*
DPCT1050: The template argument of the dpct_kernel_name could not be
deduced. You need to update this code.
*/
            parallel_for<
                dpct_kernel_name<class native_q8_0_packed_kernel_56c826,
                                 dpct_kernel_scalar<NCOLS>,
                                 dpct_kernel_scalar<false>>>(
                sycl::nd_range<3>(sycl::range(1, 1, unsigned(grid)) *
                                      sycl::range(1, WARPS, WARP),
                                  sycl::range(1, WARPS, WARP)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        native_q8_0_packed_kernel<NCOLS>(
                            w.qs, w.d, x, y, w.n_in, w.n_out,
                            persist ? grid : w.n_out);
                    });
    }
}

bool q8_packed_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    auto& registry = q8_packed_registry();
    if (registry.empty() || (ncols > 1 && !g_multi_exact)) return false;   // packed = the EXACT layout only
    const auto found = registry.find(weights);
    if (found == registry.end() || found->second.n_in != n_in || found->second.n_out != n_out) return false;
    validate_shape(n_in, ncols, 32);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = strata::q_of(stream);
    switch (ncols) {
        case 1: q8_packed_launch<1>(found->second, x, y, s); break;
        case 2: q8_packed_launch<2>(found->second, x, y, s); break;
        case 3: q8_packed_launch<3>(found->second, x, y, s); break;
        case 4: q8_packed_launch<4>(found->second, x, y, s); break;
        case 5: q8_packed_launch<5>(found->second, x, y, s); break;
        case 6: q8_packed_launch<6>(found->second, x, y, s); break;
        case 7: q8_packed_launch<7>(found->second, x, y, s); break;
        case 8: q8_packed_launch<8>(found->second, x, y, s); break;
        default: throw std::invalid_argument("native MMVQ requires 1 <= ncols <= 8");
    }
    launch_check();
    return true;
}


// ============================ STRATA_Q6_PACKED=1: the packed Q6_K head layout (opt-in) ============================
//
// The output heads (the main head, 248320 rows, and the MTP draft head's row subset) are Q6_K matrices of 2560-wide
// rows: 10 blocks of 210 bytes each, so every int load is 2-byte aligned and a row is 2100 bytes. The packed copy
// holds the SAME bytes as four planes - ql (128 B per block), qh (64 B), scales (16 B), d (2 B) - so a thread's
// two words are aligned dword loads (non-temporal). Thread ownership (block tid / 32 + 4 i, word tid % 32), the
// q6_q8_dot_impl expression, the per-thread order and the reduction are those of native_q6_k_mmvq_kernel<false> /
// native_mmvq_multi_kernel<Q6KTraits, NC, 4, 1>: every output is bitwise equal. Persistent workgroups.
int g_q6p_grid_override = 0;   // the self-test's grid sweep (STRATA_Q6P_SELFTEST=2)
int q6p_grid() {
    if (g_q6p_grid_override > 0) return g_q6p_grid_override;
    static const int grid = [] {
        const char* v = std::getenv("STRATA_Q6P_GRID");
        const int g = v ? std::atoi(v) : 0;
        return g > 0 ? g : 640;
    }();
    return grid;
}

template <int NCOLS, bool TS = false>
/*
DPCT1110: The total declared local variable size in device function
native_q6_k_packed_kernel exceeds 128 bytes and may cause high register
pressure. Consult with your hardware vendor to find the total register size
available and adjust the code, or use smaller sub-group size to avoid high
register pressure.
*/
__dpct_inline__ void native_q6_k_packed_kernel(
    const int *__restrict__ ql, const int *__restrict__ qh,
    const int8_t *__restrict__ sc, const sycl::half *__restrict__ dpl,
    const Q81Block *__restrict__ x, float *__restrict__ y, int n_in, int n_out,
    int row_step) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int tid =
        WARP * int(item_ct1.get_local_id(1)) + int(item_ct1.get_local_id(2));
    const int nb = n_in / 256;
    const int x_stride = n_in / Q8K;
    const int iqs = tid % 32;
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int qh_word = 8 * (iqs / 16) + iqs % 8;
    auto &partial = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[2][WARPS - 1][NCOLS][WARP]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    int buf = 0;
    for (int row = int(item_ct1.get_group(2)); row < n_out;
         row += row_step, buf ^= 1) {
        float tmp[NCOLS] = {};
        for (int kbx = tid / 32; kbx < nb; kbx += WARPS * WARP / 32) {
            const std::size_t block = std::size_t(row) * nb + kbx;
            const int vl = STRATA_Q8P_LOAD(ql + block * 32 + iqs);
            const int vh = STRATA_Q8P_LOAD(qh + block * 16 + qh_word) >> vh_shift;
            const int8_t* scales = sc + block * 16 + scale_offset;
            const float d = dpl[block];
            const int kby = kbx * 8;
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const Q81Block* xb = x + std::size_t(j) * x_stride + kby;
                int u[2];
                float d8[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    u[i] = reinterpret_cast<const int*>(xb[bq8_offset + 2 * i].qs)[iqs % 8];
                    d8[i] = xb[bq8_offset + 2 * i].ds[0];
                }
                tmp[j] += q6_q8_dot_impl(vl, vh, u, scales, d, d8);
            }
        }
        if (item_ct1.get_local_id(1) > 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j)
                partial[buf][item_ct1.get_local_id(1) - 1][j]
                       [item_ct1.get_local_id(2)] = tmp[j];
        }
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        if (TS && item_ct1.get_local_id(1) ==
                      0) { // S26 STRATA_TSUM=1: one transposed butterfly,
                           // bitwise the same sums
            constexpr int P = s26ts::pow2_ceil(NCOLS);
            float v[P];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] +=
                    partial[buf][l][j][item_ct1.get_local_id(2)];
                v[j] = tmp[j];
            }
#pragma unroll
            for (int j = NCOLS; j < P; ++j) v[j] = 0.0f;
            const float sum = s26ts::tsum<P>(v, int(item_ct1.get_local_id(2)));
            const int j = s26ts::tsum_token<P>(int(item_ct1.get_local_id(2)));
            if (int(item_ct1.get_local_id(2)) == s26ts::tsum_lane<P>(j) &&
                j < NCOLS) y[std::size_t(j) * n_out + row] = sum;
        } else if (item_ct1.get_local_id(1) == 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] +=
                    partial[buf][l][j][item_ct1.get_local_id(2)];
                tmp[j] = warp_sum(tmp[j]);
                if (item_ct1.get_local_id(2) == 0)
                    y[std::size_t(j) * n_out + row] = tmp[j];
            }
        }
    }
}

bool g_q6_bypass = false;   // the load-time self-test times the GGUF-layout kernels with the copy registered

// the packed planes of one Q6_K matrix (owned: allocated by native_q6_k_pack, freed by native_q6_k_unpack)
struct Q6Packed {
    void *base; const int * ql; const int * qh; const int8_t * sc;
    const sycl::half * d;
    int n_in, n_out;
};
std::unordered_map<const void*, Q6Packed>& q6_packed_registry() {
    static std::unordered_map<const void*, Q6Packed> registry;
    return registry;
}

template <int NCOLS>
void q6_packed_launch(const Q6Packed &w, const Q81Block *x, float *y,
                      dpct::queue_ptr s) {
    const int grid = (std::min)(w.n_out, q6p_grid());
    if (s26_tsum_on())
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class native_q6_k_packed_kernel_ee650b,
                                         dpct_kernel_scalar<NCOLS>,
                                         dpct_kernel_scalar<true>>>(
            sycl::nd_range<3>(sycl::range(1, 1, unsigned(grid)) *
                                  sycl::range(1, WARPS, WARP),
                              sycl::range(1, WARPS, WARP)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                native_q6_k_packed_kernel<NCOLS, true>(
                    w.ql, w.qh, w.sc, w.d, x, y, w.n_in, w.n_out, grid);
            });
    } else {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->/*
DPCT1050: The template argument of the dpct_kernel_name could not be
deduced. You need to update this code.
*/
            parallel_for<
                dpct_kernel_name<class native_q6_k_packed_kernel_ca2554,
                                 dpct_kernel_scalar<NCOLS>,
                                 dpct_kernel_scalar<false>>>(
                sycl::nd_range<3>(sycl::range(1, 1, unsigned(grid)) *
                                      sycl::range(1, WARPS, WARP),
                                  sycl::range(1, WARPS, WARP)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        native_q6_k_packed_kernel<NCOLS>(
                            w.ql, w.qh, w.sc, w.d, x, y, w.n_in, w.n_out, grid);
                    });
    }
}

bool q6_packed_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    auto& registry = q6_packed_registry();
    if (registry.empty() || g_q6_bypass || (ncols > 1 && !g_multi_exact)) return false;
    const auto found = registry.find(weights);
    if (found == registry.end() || found->second.n_in != n_in || found->second.n_out != n_out) return false;
    validate_shape(n_in, ncols, 256);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = strata::q_of(stream);
    switch (ncols) {
        case 1: q6_packed_launch<1>(found->second, x, y, s); break;
        case 2: q6_packed_launch<2>(found->second, x, y, s); break;
        case 3: q6_packed_launch<3>(found->second, x, y, s); break;
        case 4: q6_packed_launch<4>(found->second, x, y, s); break;
        case 5: q6_packed_launch<5>(found->second, x, y, s); break;
        case 6: q6_packed_launch<6>(found->second, x, y, s); break;
        case 7: q6_packed_launch<7>(found->second, x, y, s); break;
        case 8: q6_packed_launch<8>(found->second, x, y, s); break;
        default: throw std::invalid_argument("native MMVQ requires 1 <= ncols <= 8");
    }
    launch_check();
    return true;
}

// ============================ STRATA_Q6_PLANAR: the Q6_K heads as 16-byte-aligned planes (SYCL port) ============================
//
// native_mmvq_q6k_wide_kernel<..., A2 = true> reads each lane's ql / qh run as two aligned 16-byte loads and a funnel shift
// because a 210-byte block is only 2-byte aligned. The planar layout holds the same bytes as four planes (ql 128 B, qh 64 B,
// scales 16 B, d 2 B per block): a lane's runs are single aligned int4 loads, its two scales one 16-bit load (the pair
// scales[so], scales[so + 4] stored adjacent, at byte 2g). The kernel is the A2 kernel's, line for line, from the loads on:
// every output is bitwise equal, ~14% faster on the 521 MB LM head and the draft head. Same bytes, so a matrix is CONVERTED
// (planar allocation made, GGUF-layout one freed): no VRAM is spent. Only the output heads are converted - the prompt path
// reads the other projections in the GGUF layout.
struct Q6Planar {
    void* base;
    const uint8_t* ql; const uint8_t* qh; const uint8_t* sc; const sycl::half* d;
    int n_in, n_out;
};
std::unordered_map<const void*, Q6Planar>& q6_planar_registry() {
    static std::unordered_map<const void*, Q6Planar> registry;
    return registry;
}

#ifdef STRATA_Q4_LITE
template <int NCOLS, bool ShortK = false, bool Indexed = false>
#else
template <int NCOLS>
#endif
void native_mmvq_q6k_planar_kernel(const uint8_t* __restrict__ qlp, const uint8_t* __restrict__ qhp,
                                   const uint8_t* __restrict__ scp, const sycl::half* __restrict__ dp,
#ifdef STRATA_Q4_LITE
                                   const Q81Block* __restrict__ x, float* __restrict__ y, int n_in, int n_out,
                                   int indexed_row = 0) {
#else
                                   const Q81Block* __restrict__ x, float* __restrict__ y, int n_in, int n_out) {
#endif
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
#ifdef STRATA_Q4_LITE
    const int lane = Indexed ? int(item.get_local_id(2)) % WARP : int(item.get_local_id(2));
    const int warp = int(item.get_local_id(1));
    const int row = Indexed ? indexed_row : int(item.get_group(2)) * WARPS + warp;
#else
    const int lane = int(item.get_local_id(2)), warp = int(item.get_local_id(1));
    const int row = int(item.get_group(2)) * WARPS + warp;
#endif
    if (row >= n_out) return;
#ifdef STRATA_Q4_LITE
    const int blocks_per_row = ShortK ? 2048 / QK : n_in / QK;
    const int x_stride = ShortK ? 2048 / Q8K : n_in / Q8K;
#else
    const int blocks_per_row = n_in / QK, x_stride = n_in / Q8K;
#endif
    const int g = lane & 7, sub = lane >> 3;
    const int vh_shift = 2 * ((g & 3) >> 1);
    const int qh4_idx = 2 * (g >> 2) + (g & 1);
    const int bq8_offset = 4 * (g >> 2) + ((g & 3) >> 1);
    const int u_int4 = g & 1;
    float acc[NCOLS] = {};
#ifdef STRATA_Q4_LITE
    auto accumulate = [&](int kbx) {
#else
    for (int kbx = sub; kbx < blocks_per_row; kbx += WARP / 8) {
#endif
        const int kby = kbx * (QK / Q8K);
        const std::size_t bi = std::size_t(row) * blocks_per_row + kbx;
        const sycl::int4 ql4 = reinterpret_cast<const sycl::int4*>(qlp + bi * 128)[g];
        const sycl::int4 qh4 = reinterpret_cast<const sycl::int4*>(qhp + bi * 64)[qh4_idx];
        const uint16_t s2 = reinterpret_cast<const uint16_t*>(scp + bi * 16)[g];
        const float d = dp[bi];
        const float dsc0 = d * (float) (int8_t) (s2 & 0xff), dsc1 = d * (float) (int8_t) (s2 >> 8);
#ifdef STRATA_Q4_LITE
        // Keep only the current column's activation live in the short
        // projection. Other shapes still prefetch all columns together.
        struct Input {
            sycl::int4 lo, hi;
            float d0, d1;
        };
        auto load = [&](int j) {
            const Q81Block* xb = x + std::size_t(j) * x_stride + kby + bq8_offset;
            return Input{ld_i4_a4(reinterpret_cast<const int*>(xb[0].qs) + 4 * u_int4),
                         ld_i4_a4(reinterpret_cast<const int*>(xb[2].qs) + 4 * u_int4),
                         float(xb[0].ds[0]), float(xb[2].ds[0])};
        };
        Input inputs[NCOLS];
        if constexpr (!ShortK) {
#else
        sycl::int4 u0[NCOLS], u1[NCOLS];
        float ds0[NCOLS], ds1[NCOLS];
#endif
#pragma unroll
#ifdef STRATA_Q4_LITE
            for (int j = 0; j < NCOLS; ++j) inputs[j] = load(j);
#else
        for (int j = 0; j < NCOLS; ++j) {
            const Q81Block* xb = x + std::size_t(j) * x_stride + kby + bq8_offset;
            u0[j] = ld_i4_a4(reinterpret_cast<const int*>(xb[0].qs) + 4 * u_int4);
            u1[j] = ld_i4_a4(reinterpret_cast<const int*>(xb[2].qs) + 4 * u_int4);
            ds0[j] = xb[0].ds[0]; ds1[j] = xb[2].ds[0];
#endif
        }
        const int vl[4] = {ql4.x(), ql4.y(), ql4.z(), ql4.w()};
        const int vh[4] = {qh4.x() >> vh_shift, qh4.y() >> vh_shift, qh4.z() >> vh_shift, qh4.w() >> vh_shift};
        int vi0[4], vi1[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            vi0[p] = q6_sub32((vl[p] & 0x0f0f0f0f) | ((vh[p] << 4) & 0x30303030));
            vi1[p] = q6_sub32(((vl[p] >> 4) & 0x0f0f0f0f) | (((vh[p] >> 4) << 4) & 0x30303030));
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
#ifdef STRATA_Q4_LITE
            const auto a = ShortK ? load(j) : inputs[j];
#endif
            int s0 = 0, s1 = 0;
#ifdef STRATA_Q4_LITE
            s0 = strata::dp4a(vi0[0], a.lo.x(), s0); s0 = strata::dp4a(vi0[1], a.lo.y(), s0);
            s0 = strata::dp4a(vi0[2], a.lo.z(), s0); s0 = strata::dp4a(vi0[3], a.lo.w(), s0);
            s1 = strata::dp4a(vi1[0], a.hi.x(), s1); s1 = strata::dp4a(vi1[1], a.hi.y(), s1);
            s1 = strata::dp4a(vi1[2], a.hi.z(), s1); s1 = strata::dp4a(vi1[3], a.hi.w(), s1);
            acc[j] += a.d0 * dsc0 * (float) s0 + a.d1 * dsc1 * (float) s1;
#else
            s0 = strata::dp4a(vi0[0], u0[j].x(), s0); s0 = strata::dp4a(vi0[1], u0[j].y(), s0);
            s0 = strata::dp4a(vi0[2], u0[j].z(), s0); s0 = strata::dp4a(vi0[3], u0[j].w(), s0);
            s1 = strata::dp4a(vi1[0], u1[j].x(), s1); s1 = strata::dp4a(vi1[1], u1[j].y(), s1);
            s1 = strata::dp4a(vi1[2], u1[j].z(), s1); s1 = strata::dp4a(vi1[3], u1[j].w(), s1);
            acc[j] += ds0[j] * dsc0 * (float) s0 + ds1[j] * dsc1 * (float) s1;
#endif
        }
#ifdef STRATA_Q4_LITE
    };
    if constexpr (ShortK) {
#pragma unroll 1
        for (int kbx = sub; kbx < blocks_per_row; kbx += WARP / 8) accumulate(kbx);
    } else {
        for (int kbx = sub; kbx < blocks_per_row; kbx += WARP / 8) accumulate(kbx);
#endif
    }
    auto sg = item.get_sub_group();
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        float v = acc[j];
#pragma unroll
#ifdef STRATA_Q4_LITE
        for (int o = WARP / 2; o > 0; o >>= 1) {
            if constexpr (ShortK) v += sycl::shift_group_left(sg, v, o);
            else v += sycl::permute_group_by_xor(sg, v, o);
        }
        if constexpr (Indexed) {
            static_assert(NCOLS == 1);
            *y = v;
        } else if (lane == 0) y[std::size_t(j) * n_out + row] = v;
#else
        for (int o = WARP / 2; o > 0; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
        if (lane == 0) y[std::size_t(j) * n_out + row] = v;
#endif
    }
}
#ifdef STRATA_Q4_LITE

namespace q6_bounds {
// Read each activation vector once. The subgroup will reuse two 16-byte
// vectors and their four scalar parameters for every vocabulary row.
struct alignas(64) Input {
    sycl::int4 x[2][32];
    sycl::uint4 meta[32];
    sycl::uint2 limits[32];
};
static_assert(sizeof(Input) == 448 * sizeof(uint32_t));
struct VHead {
    const uint8_t *ql, *qh, *sc;
    const sycl::half* d;
    const uint8_t* high;
    int rows;
};
struct VWork {
    const Q81Block* x;
    Input* mixed;
    float *slack, *out, *anchor;
};
inline uint32_t correction(sycl::int4 codes, uint32_t& limits) {
    const auto values = codes.as<sycl::vec<int8_t, 16>>();
    int positive = 0, negative = 0;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        const int v = values[j];
        positive += sycl::max(v, 0);
        negative += sycl::min(v, 0);
    }
    // q = 8h - 32 + r, with 0 <= r <= 7. Encode 2h and round the
    // extremal residual outwards to units of four. The additional bit
    // in the second pass can then tighten the bound by whole units.
    limits = uint32_t(uint16_t(positive)) | (uint32_t(uint16_t(negative)) << 16);
    const int offset = 8 * (positive + negative);
    const auto high = uint16_t((7 * positive + 3) / 4 - offset);
    const auto low = uint16_t((7 * negative - 3) / 4 - offset);
    return uint32_t(high) | (uint32_t(low) << 16);
}
void prep(sycl::queue& q, VWork b, int T, float peak) {
    q.parallel_for(sycl::nd_range<1>{size_t(T) * 64, 64}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int row = it.get_group(0), i = it.get_local_id(0), g = i % 8;
        const int k = row * 64 + (i / 8) * 8 + (g / 4) * 4 + (g % 4) / 2;
        const int lane = i % 32;
        auto& dst = b.mixed[row * 2 + i / 32];
        const auto a = ld_i4_a4(reinterpret_cast<const int*>(b.x[k].qs) + 4 * (g % 2));
        const auto c = ld_i4_a4(reinterpret_cast<const int*>(b.x[k + 2].qs) + 4 * (g % 2));
        dst.x[0][lane] = a;
        dst.x[1][lane] = c;
        const float sx = b.x[k].ds[0], sy = b.x[k + 2].ds[0];
        uint32_t p, r;
        dst.meta[lane] = sycl::uint4(sycl::bit_cast<uint32_t>(sx), sycl::bit_cast<uint32_t>(sy),
                                     correction(a, p), correction(c, r));
        dst.limits[lane] = sycl::uint2{p, r};
        // Product magnitudes sum to at most 2^17 * peak * sum(d8).
        // At most 48 FP32 rounding steps per path, even with a serial
        // reduction over 32 lanes. Allow 2*peak*sum(d8) for both sides
        // including the final comparison. Each d8 appears twice here.
        const float pair = sx >= 0.f && sy >= 0.f ? sx + sy : std::numeric_limits<float>::infinity();
        const float slack = sycl::reduce_over_group(it.get_group(), pair, sycl::plus<float>()) * peak;
        if (!i) b.slack[row] = sycl::isfinite(slack) ? slack : std::numeric_limits<float>::infinity();
    });
}
inline int bias(uint32_t c, float scale) { return int(int16_t(c >> (scale < 0.f ? 16 : 0))); }
template <int Columns> void score(sycl::queue& q, VHead w, VWork b) {
    constexpr int tile = 4;
    q.parallel_for(sycl::nd_range<1>{size_t(w.rows / tile) * tile * 32, tile * 32},
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                       const int id = it.get_global_linear_id(), row = id / 32, lane = id % 32;
                       auto sg = it.get_sub_group();
                       const int g = lane % 8, sub = lane / 8;
                       float sums[Columns]{};
#pragma unroll
                       for (int bx = sub; bx < 8; bx += 4) {
                           const int bi = row * 8 + bx;
                           const auto* head = reinterpret_cast<const uint32_t*>(w.high) + bi / 4 * 96 + lane;
                           const uint32_t a = head[0], c = head[32], e = head[64];
                           const uint32_t last = ((a << 1) & 0x22222222u) | ((c << 2) & 0x44444444u) |
                                                 ((e << 3) & 0x88888888u);
                           const auto codes = sycl::uint4{a, c, e, last} & 0xeeeeeeeeu;
                           const uint16_t s = reinterpret_cast<const uint16_t*>(w.sc)[bi * 8 + g];
                           const float d = w.d[bi];
                           const float d0 = d * float(int8_t(s & 255)), d1 = d * float(int8_t(s >> 8));
                           const auto lo = (codes & 0x0f0f0f0fu).as<sycl::int4>();
                           const auto hi = ((codes >> 4) & 0x0f0f0f0fu).as<sycl::int4>();
#pragma unroll
                           for (int j = 0; j < Columns; j++) {
                               const auto& x = b.mixed[j * 2 + bx / 4];
                               const auto xm = x.meta[lane];
                               const float dx = sycl::bit_cast<float>(xm.x()), dy = sycl::bit_cast<float>(xm.y());
                               const int s0 = dp4a4(lo, x.x[0][lane], bias(xm.z(), d0));
                               const int s1 = dp4a4(hi, x.x[1][lane], bias(xm.w(), d1));
                               sums[j] += dx * d0 * float(s0) + dy * d1 * float(s1);
                           }
                       }
#pragma unroll
                       for (int j = 0; j < Columns; j++) {
                           const float upper = sycl::reduce_over_group(sg, sums[j], sycl::plus<float>());
                           if (!lane) b.out[j * w.rows + row] = 4.f * upper;
                       }
                   });
}
template <bool ShortK> inline float exact_row(const VHead& w, const Q81Block* x, int row, sycl::sub_group sg) {
    float v = 0.f;
    native_mmvq_q6k_planar_kernel<1, ShortK, true>(w.ql, w.qh, w.sc, w.d, x, &v, 2048, w.rows, row);
    return sycl::group_broadcast(sg, v, 0);
}
// For each of Blocks stripes, evaluate one real row selected solely from the
// upper scores. Its exact score supplies a lower bound for the overall winner.
template <bool ShortK, int Blocks> sycl::event anchor_score(sycl::queue& q, VHead w, VWork b, int T) {
    constexpr int Group = 128;
    int M = w.rows;
    return q.parallel_for(sycl::nd_range<3>({1, 1, size_t(T) * Blocks * Group}, {1, 1, Group}),
                          [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
                              const int row = it.get_group(2) / Blocks, block = it.get_group(2) % Blocks;
                              int t = it.get_local_id(2), lane = t % 32;
                              sycl::sub_group sg = it.get_sub_group();
                              float best = -FLT_MAX;
                              int id = INT_MAX;
                              for (int v = block * Group + t; v < M; v += Blocks * Group) {
                                  float u = b.out[row * M + v];
                                  if (u > best) {
                                      best = u;
                                      id = v;
                                  }
                              }
                              float max = sycl::reduce_over_group(it.get_group(), best, sycl::maximum<float>());
                              int bestid =
                                  sycl::reduce_over_group(it.get_group(), best == max ? id : INT_MAX, sycl::minimum<int>());
                              if (t >= 32) return;
                              float exact = -FLT_MAX;
                              if (bestid != INT_MAX) exact = exact_row<ShortK>(w, b.x + 64 * row, bestid, sg);
                              if (!lane) b.anchor[row * Blocks + block] = exact;
                          });
}
// One more bit per coefficient tightens an upper bound without
// reloading both planes of the original Q6_K matrix. If the digit is b,
// the remaining interval is [4*b, 4*b+3] instead of [0, 7]. Subtract
// the former extremum of that bit using the sign of the block scale.
// This correction is always nonpositive before floating-point rounding.
inline float tighten(const VHead& w, const VWork& b, int row, int t, sycl::sub_group sg) {
    const int lane = sg.get_local_linear_id(), g = lane % 8, sub = lane / 8;
    const auto* bits = reinterpret_cast<const uint32_t*>(w.high + size_t(w.rows) * 768);
    float delta = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int bi = row * 8 + sub + 4 * i;
        const uint32_t r = bits[bi * 8 + g];
        const auto& x = b.mixed[2 * t + i];
        const auto xm = x.meta[lane];
        const auto limits = x.limits[lane];
        const uint16_t s = reinterpret_cast<const uint16_t*>(w.sc)[bi * 8 + g];
        const float d = w.d[bi];
        const float d0 = d * float(int8_t(s & 255)), d1 = d * float(int8_t(s >> 8));
        const float dx = sycl::bit_cast<float>(xm.x()), dy = sycl::bit_cast<float>(xm.y());
        const sycl::uint4 codes{r, r >> 1, r >> 2, r >> 3};
        const auto lo = (codes & 0x01010101u).as<sycl::int4>();
        const auto hi = ((codes >> 4) & 0x01010101u).as<sycl::int4>();
        const int s0 = dp4a4(lo, x.x[0][lane], -bias(limits.x(), d0));
        const int s1 = dp4a4(hi, x.x[1][lane], -bias(limits.y(), d1));
        delta += dx * d0 * float(s0) + dy * d1 * float(s1);
    }
    return 4.f * sycl::reduce_over_group(sg, delta, sycl::plus<float>());
}

// The only approximation is an upper score. Every row that can equal or
// exceed the threshold is evaluated in full, including ties.
template <bool ShortK, int Blocks> sycl::event refine(sycl::queue& q, VHead w, VWork b, int T) {
    constexpr int Group = 128;
    int M = w.rows, cols = (M + Group - 1) / Group;
    return q.parallel_for(sycl::nd_range<3>({1, 1, size_t(T) * cols * Group}, {1, 1, Group}),
                          [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
                              const int row = it.get_group(2) / cols, block = it.get_group(2) % cols, t = it.get_local_id(2);
                              // Interleave four eight-row spans per subgroup. This
                              // distributes adjacent candidates across the four
                              // subgroups without scattering each lane's loads.
                              const int lane = t % 32;
                              auto index = [=](int i) {
                                  return block * Group + i / 8 * 32 + t / 32 * 8 + i % 8;
                              };
                              const int v = index(lane);
                              auto sg = it.get_sub_group();
                              float max = -FLT_MAX;
#pragma unroll
                              for (int j = 0; j < Blocks; j += 32)
                                  if (j + lane < Blocks) max = sycl::fmax(max, b.anchor[row * Blocks + j + lane]);
                              max = sycl::reduce_over_group(sg, max, sycl::maximum<float>());
                              float guard = b.slack[row];
                              float threshold = max - guard;
                              const float upper = v < M ? b.out[row * M + v] : -FLT_MAX;
                              const bool maybe = v < M && !(upper < threshold);
                              uint32_t bits = sycl::reduce_over_group(sg, maybe ? (1u << lane) : 0u, sycl::bit_or<uint32_t>());
                              // Finish the fourth-bit checks before any full Q6_K
                              // dot products. Keep all survivors in the same mask.
                              uint32_t live = 0;
                              while (bits) {
                                  int chosen = sycl::ctz(bits);
                                  const int candidate = index(chosen);
                                  const float coarse = sycl::select_from_group(sg, upper, chosen);
                                  const float bound = coarse + tighten(w, b, candidate, row, sg);
                                  // The correction is bounded by 4*128*32*peak*sum(d8).
                                  // Reserve a second rounding allowance for its reduction
                                  // and the addition. Keep every possible tie.
                                  if (!(bound < max - 2.f * guard)) live |= 1u << chosen;
                                  bits &= bits - 1;
                              }
                              float answer = -std::numeric_limits<float>::infinity();
                              while (live) {
                                  const int chosen = sycl::ctz(live);
                                  const float exact = exact_row<ShortK>(w, b.x + 64 * row, index(chosen), sg);
                                  if (lane == chosen) answer = exact;
                                  live &= live - 1;
                              }
                              if (v < M) b.out[row * M + v] = answer;
                          });
}
} // namespace q6_bounds
#endif

template <int NCOLS>
void q6_planar_launch(const Q6Planar& w, const Q81Block* x, float* y, dpct::queue_ptr s) {
    const unsigned blocks = unsigned((std::size_t(w.n_out) + WARPS - 1) / WARPS);
    const uint8_t *ql = w.ql, *qh = w.qh, *sc = w.sc;
    const sycl::half* d = w.d;
    const int n_in = w.n_in, n_out = w.n_out;
#ifdef STRATA_Q4_LITE
    // The resident Qwen4 target and draft heads share the same 2048-wide
    // planar layout. Two blocks per lane fit the default register file
    // when the column loads are consumed immediately.
    if constexpr (NCOLS >= 4) {
        if (n_in == 2048 && qwen4_bmg::resident() && !mmvq_large_grf(s) && qwen4_bmg::verify(s->get_device())) {
            strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<
                dpct_kernel_name<class qwen4_planar_head, dpct_kernel_scalar<NCOLS>>>(
                    sycl::nd_range<3>({1, WARPS, blocks * WARP}, {1, WARPS, WARP}),
                    [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
                        native_mmvq_q6k_planar_kernel<NCOLS, true>(ql, qh, sc, d, x, y, n_in, n_out);
                    });
            return;
        }
    }
#endif
    // #11331: Alchemist spills at 128 GRF on Q6_K planar at 1 column too (2235 us -> 986 us at 256 GRF, bit-identical).
    if (mmvq_large_grf(s) || (NCOLS >= 4 && strata::intel_gpu_gen(s->get_device()) == strata::IntelGpuGen::Battlemage)) {
        strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class native_mmvq_q6k_planar_grf256, dpct_kernel_scalar<NCOLS>>>(
            sycl::nd_range<3>(sycl::range(1, 1, blocks) * sycl::range(1, WARPS, WARP), sycl::range(1, WARPS, WARP)),
            sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
            [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
                native_mmvq_q6k_planar_kernel<NCOLS>(ql, qh, sc, d, x, y, n_in, n_out);
            });
        return;
    }
    strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class native_mmvq_q6k_planar, dpct_kernel_scalar<NCOLS>>>(
        sycl::nd_range<3>(sycl::range(1, 1, blocks) * sycl::range(1, WARPS, WARP), sycl::range(1, WARPS, WARP)),
        [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
            native_mmvq_q6k_planar_kernel<NCOLS>(ql, qh, sc, d, x, y, n_in, n_out);
        });
}

template <int MAX_NC>
void native_mmvq_q6k_planar_wide_kernel(const uint8_t* __restrict__ qlp, const uint8_t* __restrict__ qhp,
                                        const uint8_t* __restrict__ scp, const sycl::half* __restrict__ dp,
                                        const Q81Block* __restrict__ x, float* __restrict__ y,
                                        int n_in, int n_out, int nc) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int lane = int(item.get_local_id(2)), warp = int(item.get_local_id(1));
    const int row = int(item.get_group(2)) * WARPS + warp;
    if (row >= n_out) return;
    const int blocks_per_row = n_in / QK, x_stride = n_in / Q8K;
    const int g = lane & 7, sub = lane >> 3;
    const int vh_shift = 2 * ((g & 3) >> 1);
    const int qh4_idx = 2 * (g >> 2) + (g & 1);
    const int bq8_offset = 4 * (g >> 2) + ((g & 3) >> 1);
    const int u_int4 = g & 1;
    float acc[MAX_NC];
#pragma unroll
    for (int j = 0; j < MAX_NC; ++j) acc[j] = 0.0f;
    for (int kbx = sub; kbx < blocks_per_row; kbx += WARP / 8) {
        const int kby = kbx * (QK / Q8K);
        const std::size_t bi = std::size_t(row) * blocks_per_row + kbx;
        const sycl::int4 ql4 = reinterpret_cast<const sycl::int4*>(qlp + bi * 128)[g];
        const sycl::int4 qh4 = reinterpret_cast<const sycl::int4*>(qhp + bi * 64)[qh4_idx];
        const uint16_t s2 = reinterpret_cast<const uint16_t*>(scp + bi * 16)[g];
        const float d = dp[bi];
        const float dsc0 = d * (float) (int8_t) (s2 & 0xff), dsc1 = d * (float) (int8_t) (s2 >> 8);
        const int vl[4] = {ql4.x(), ql4.y(), ql4.z(), ql4.w()};
        const int vh[4] = {qh4.x() >> vh_shift, qh4.y() >> vh_shift, qh4.z() >> vh_shift, qh4.w() >> vh_shift};
        int vi0[4], vi1[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            vi0[p] = q6_sub32((vl[p] & 0x0f0f0f0f) | ((vh[p] << 4) & 0x30303030));
            vi1[p] = q6_sub32(((vl[p] >> 4) & 0x0f0f0f0f) | (((vh[p] >> 4) << 4) & 0x30303030));
        }
#pragma unroll
        for (int j = 0; j < MAX_NC; ++j) {
            if (j < nc) {
                const Q81Block* xb = x + std::size_t(j) * x_stride + kby + bq8_offset;
                const sycl::int4 u0 = ld_i4_a4(reinterpret_cast<const int*>(xb[0].qs) + 4 * u_int4);
                const sycl::int4 u1 = ld_i4_a4(reinterpret_cast<const int*>(xb[2].qs) + 4 * u_int4);
                const float ds0 = xb[0].ds[0], ds1 = xb[2].ds[0];
                int s0 = 0, s1 = 0;
                s0 = strata::dp4a(vi0[0], u0.x(), s0); s0 = strata::dp4a(vi0[1], u0.y(), s0);
                s0 = strata::dp4a(vi0[2], u0.z(), s0); s0 = strata::dp4a(vi0[3], u0.w(), s0);
                s1 = strata::dp4a(vi1[0], u1.x(), s1); s1 = strata::dp4a(vi1[1], u1.y(), s1);
                s1 = strata::dp4a(vi1[2], u1.z(), s1); s1 = strata::dp4a(vi1[3], u1.w(), s1);
                acc[j] += ds0 * dsc0 * (float) s0 + ds1 * dsc1 * (float) s1;
            }
        }
    }
    auto sg = item.get_sub_group();
#pragma unroll
    for (int j = 0; j < MAX_NC; ++j) {
        if (j < nc) {
            float v = acc[j];
#pragma unroll
            for (int o = WARP / 2; o > 0; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
            if (lane == 0) y[std::size_t(j) * n_out + row] = v;
        }
    }
}

template <int MAX_NC>
void q6_planar_wide_launch(const Q6Planar& w, const Q81Block* x, float* y, int nc, dpct::queue_ptr s) {
    const unsigned blocks = unsigned((std::size_t(w.n_out) + WARPS - 1) / WARPS);
    const uint8_t *ql = w.ql, *qh = w.qh, *sc = w.sc;
    const sycl::half* d = w.d;
    const int n_in = w.n_in, n_out = w.n_out;
    strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class native_mmvq_q6k_planar_wide_grf256, dpct_kernel_scalar<MAX_NC>>>(
        sycl::nd_range<3>(sycl::range(1, 1, blocks) * sycl::range(1, WARPS, WARP), sycl::range(1, WARPS, WARP)),
        sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
        [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
            native_mmvq_q6k_planar_wide_kernel<MAX_NC>(ql, qh, sc, d, x, y, n_in, n_out, nc);
        });
}

// every registered matrix is served here whatever the column count (more than 8: in chunks of 8), so a converted matrix is
// never read through a GGUF-layout kernel
bool q6_planar_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    auto& registry = q6_planar_registry();
    if (registry.empty() || ncols < 1) return false;
    const auto found = registry.find(weights);
    if (found == registry.end() || found->second.n_in != n_in || found->second.n_out != n_out) return false;
    validate_shape(n_in, std::min(ncols, 8), 256);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto s = strata::q_of(stream);
    const std::size_t x_col = std::size_t(n_in / Q8K);   // Q8_1 blocks per column
    if (ncols > 8 && strata::kqp_b70::enabled(s->get_device())) {
        for (int c0 = 0; c0 < ncols; c0 += 32) {
            const int nc = std::min(32, ncols - c0);
            const auto* x = static_cast<const Q81Block*>(x_q8_1) + std::size_t(c0) * x_col;
            float* yy = y + std::size_t(c0) * n_out;
            q6_planar_wide_launch<32>(found->second, x, yy, nc, s);
        }
        launch_check();
        return true;
    }
    const bool alchemist_wide_q6 = strata::intel_gpu_gen(s->get_device()) == strata::IntelGpuGen::Alchemist;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = std::min(8, ncols - c0);
        const auto* x = static_cast<const Q81Block*>(x_q8_1) + std::size_t(c0) * x_col;
        float* yy = y + std::size_t(c0) * n_out;
        // #11331: on Alchemist, 6..8 columns spill registers in native_mmvq_q6k_planar_kernel (10-14 ms vs 1.6-2.0 ms
        // in native_mmvq_q6k_planar_wide_kernel, bit-identical output).
        if (alchemist_wide_q6 && nc >= 6) {
            q6_planar_wide_launch<8>(found->second, x, yy, nc, s);
            continue;
        }
        switch (nc) {
            case 1: q6_planar_launch<1>(found->second, x, yy, s); break;
            case 2: q6_planar_launch<2>(found->second, x, yy, s); break;
            case 3: q6_planar_launch<3>(found->second, x, yy, s); break;
            case 4: q6_planar_launch<4>(found->second, x, yy, s); break;
            case 5: q6_planar_launch<5>(found->second, x, yy, s); break;
            case 6: q6_planar_launch<6>(found->second, x, yy, s); break;
            case 7: q6_planar_launch<7>(found->second, x, yy, s); break;
            default: q6_planar_launch<8>(found->second, x, yy, s); break;
        }
    }
    launch_check();
    return true;
}

// plane offsets of a matrix of nb blocks in one allocation: ql | qh | scales | d, each 256-byte aligned
struct Q6PlanarLayout { std::size_t o_qh, o_sc, o_d, total; };
Q6PlanarLayout q6_planar_layout(std::size_t nb) {
    Q6PlanarLayout l;
    l.o_qh = (nb * 128 + 255) & ~std::size_t(255);
    l.o_sc = (l.o_qh + nb * 64 + 255) & ~std::size_t(255);
    l.o_d = (l.o_sc + nb * 16 + 255) & ~std::size_t(255);
    l.total = l.o_d + nb * 2;
    return l;
}
Q6Planar q6_planar_make(void* dev, std::size_t nb, int n_in, int n_out) {
    const Q6PlanarLayout l = q6_planar_layout(nb);
    auto* base = static_cast<uint8_t*>(dev);
    return Q6Planar{dev, base, base + l.o_qh, base + l.o_sc, reinterpret_cast<const sycl::half*>(base + l.o_d), n_in, n_out};
}
} // namespace
#ifdef STRATA_Q4_LITE

namespace qwen4_greedy {
using namespace q6_bounds;
bool prepare(const void* weights, uint8_t* scratch, float& peak, sycl::queue& q) {
    const auto found = q6_planar_registry().find(weights);
    // The indexed reduction mirrors the short-K path at four or more
    // columns. A large-GRF override requests a different reduction.
    if (!scratch || found == q6_planar_registry().end() || !q.is_in_order() || mmvq_large_grf(&q) ||
        reinterpret_cast<uintptr_t>(scratch) % alignof(Input)) return false;
    const auto& w = found->second;
    if (w.n_in != 2048 || w.n_out != vocab) return false;
    const auto* l = reinterpret_cast<const uint32_t*>(w.ql);
    const auto* h = reinterpret_cast<const uint32_t*>(w.qh);
    const auto* d = w.d;
    auto* dst = reinterpret_cast<uint32_t*>(scratch);
    auto* scales = reinterpret_cast<float*>(scratch + high_bytes);
    constexpr int blocks = vocab * 8, threads = 128;
    static_assert(blocks % threads == 0 && (blocks / threads) * sizeof(float) <= bytes - high_bytes);
    q.parallel_for(sycl::nd_range<1>(blocks, threads), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const int b = it.get_global_linear_id();
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint32_t codes[4], fourth = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int p = g * 4 + j;
                const uint32_t lo = l[b * 32 + p];
                const uint32_t high = h[b * 16 + (p / 16) * 8 + p % 8] >> (2 * ((p / 8) % 2));
                codes[j] = ((lo >> 3) & 0x11111111u) | ((high << 1) & 0x66666666u);
                fourth |= ((lo >> 2) & 0x11111111u) << j;
            }
            // Pack a subgroup's 32 quartets into three contiguous
            // 128-byte planes. Each nibble holds three bits of one code and a bit
            // of the final code. Keep the fourth bit in a separate plane.
            const int idx = b / 4 * 96 + (b % 4) * 8 + g;
            dst[idx] = (codes[0] << 1) | (codes[3] & 0x11111111u);
            dst[idx + 32] = (codes[1] << 1) | ((codes[3] >> 1) & 0x11111111u);
            dst[idx + 64] = (codes[2] << 1) | ((codes[3] >> 2) & 0x11111111u);
            dst[vocab * 192 + b * 8 + g] = fourth;
        }
        float v = sycl::fabs(float(d[b]));
        float max = sycl::reduce_over_group(it.get_group(), sycl::isfinite(v) ? v : std::numeric_limits<float>::infinity(),
                                            sycl::maximum<float>());
        if (it.get_local_id(0) == 0) scales[b / threads] = max;
    });
    std::vector<float> peaks(blocks / threads);
    q.memcpy(peaks.data(), scales, sizeof(float) * peaks.size()).wait_and_throw();
    peak = 128.f * *std::max_element(peaks.begin(), peaks.end());
    return std::isfinite(peak);
}
bool select(const void* weights, uint8_t* scratch, float peak, int rows, const void* xq, float* scores, sycl::queue& q) {
    const auto found = q6_planar_registry().find(weights);
    if (!scratch || !scores || !xq || rows < 1 || rows > 8 || found == q6_planar_registry().end() ||
        !q.is_in_order() || !std::isfinite(peak) || peak < 0.f || reinterpret_cast<uintptr_t>(scratch) % alignof(Input))
        return false;
    const auto& packed = found->second;
    if (packed.n_in != 2048 || packed.n_out != vocab) return false;
    auto* tmp = reinterpret_cast<Input*>(scratch + high_bytes);
    auto* guard = reinterpret_cast<float*>(tmp + 8 * 2);
    auto* lower = guard + 8;
    auto* saved = reinterpret_cast<Q81Block*>(scratch + saved_offset);
    constexpr int stripes = 64;
    static_assert(sizeof(Input) * 8 * 2 + sizeof(float) * (8 + 8 * stripes) <= saved_offset - high_bytes);
    static_assert(saved_offset + 8 * 64 * sizeof(Q81Block) <= bytes);
    // Preserve the exact input for a later copy_logits/window_logprobs call.
    const Q81Block* x = static_cast<const Q81Block*>(xq);
    q.memcpy(saved, x, size_t(rows) * 64 * sizeof(Q81Block));
    VHead head{packed.ql, packed.qh, packed.sc, packed.d, scratch, vocab};
    VWork b{x, tmp, guard, scores, lower};
    prep(q, b, rows, peak);
    auto run = [&]<int T>() {
        score<T>(q, head, b);
        anchor_score<(T >= 4), stripes>(q, head, b, T);
        refine<(T >= 4), stripes>(q, head, b, T);
    };
    switch (rows) {
    case 1:
        run.template operator()<1>();
        break;
    case 2:
        run.template operator()<2>();
        break;
    case 3:
        run.template operator()<3>();
        break;
    case 4:
        run.template operator()<4>();
        break;
    case 5:
        run.template operator()<5>();
        break;
    case 6:
        run.template operator()<6>();
        break;
    case 7:
        run.template operator()<7>();
        break;
    case 8:
        run.template operator()<8>();
        break;
    default:
        return false;
    }
    return true;
}
} // namespace qwen4_greedy
#endif

bool native_q8_0_packed_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_Q8_PACKED");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return enabled;
}

bool native_q8_0_packed_eligible(int n_in, int n_out) {
    if (((n_in == 2048 && n_out == 512) || (n_in == 512 && n_out == 2048)) &&
        strata::qwen4_bmg::moe() && strata::qwen4_bmg::verify(dpct::get_in_order_queue().get_device())) return true;
    return n_in > 0 && n_in % 32 == 0 && n_in / 32 >= 2 * WARPS * WARP / 8 && n_in <= Q8P_PERSIST_MAX_IN &&
           n_out >= 2048;
}

void native_q8_0_pack_host(const void* gguf_blocks, void* out, int n_in, int n_out) {
    const auto* blocks = static_cast<const Q80Block*>(gguf_blocks);
    auto* qs = static_cast<int8_t*>(out);
    auto *d = reinterpret_cast<sycl::half *>(qs + std::size_t(n_in) * n_out);
    const std::size_t count = std::size_t(n_in / 32) * n_out;
    for (std::size_t b = 0; b < count; ++b) {
        std::memcpy(qs + b * 32, blocks[b].qs, 32);
        std::memcpy(d + b, &blocks[b].d, sizeof(sycl::half));
    }
}

void native_q8_0_packed_register(const void* gguf_weights, const void* packed, int n_in, int n_out) {
    validate_pointer(gguf_weights);
    validate_pointer(packed);
    if (!native_q8_0_packed_eligible(n_in, n_out)) throw std::invalid_argument("Q8_0 packed: ineligible shape");
    const auto* qs = static_cast<const int8_t*>(packed);
    q8_packed_registry()[gguf_weights] = Q8Packed{
        qs,
        reinterpret_cast<const sycl::half *>(qs + std::size_t(n_in) * n_out),
        n_in, n_out};
}

void native_q8_0_packed_unregister(const void* gguf_weights) { q8_packed_registry().erase(gguf_weights); }

bool native_q8_0_packed_registered(const void* gguf_weights) {
    return q8_packed_registry().count(gguf_weights) != 0;
}

bool native_q6_k_packed_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_Q6_PACKED");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return enabled;
}

bool native_q6_k_planar_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_Q6_PLANAR");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return enabled;
}

bool native_q6_k_is_planar(const void* weights) { return q6_planar_registry().count(weights) != 0; }

// Converts a GGUF-layout Q6_K matrix (a device allocation of the caller's) to the planar layout: a new allocation holds the
// planes, the old one is freed, the returned pointer (the new allocation's, to be freed with sycl::free as the old one would
// have been, after native_q6_k_unpack) is the key native_q6_k_mmvq serves it under. Not eligible or no room: `weights` back.
void* native_q6_k_planar_adopt(void* weights, int n_in, int n_out, const char* what) try {
    if (!weights || n_in <= 0 || n_in % 256 || n_out <= 0 || !native_q6_k_planar_enabled()) return weights;
    if (q6_planar_registry().count(weights)) return weights;
    auto& q = dpct::get_in_order_queue();
    const std::size_t nb = std::size_t(n_in / 256) * std::size_t(n_out);
    const Q6PlanarLayout l = q6_planar_layout(nb);
    void* dev = nullptr;
    try { dev = strata::malloc_device_guarded(l.total, q, what); } catch (...) { dev = nullptr; }
    if (dev == nullptr) {
        std::fprintf(stderr, "strata: STRATA_Q6_PLANAR: no VRAM for the %s's planar copy (+%.1f MiB), keeping the GGUF layout\n", what,
                     l.total / 1048576.0);
        return weights;
    }
    const uint8_t* src = static_cast<const uint8_t*>(weights);
    uint8_t* base = static_cast<uint8_t*>(dev);
    const std::size_t o_qh = l.o_qh, o_sc = l.o_sc, o_d = l.o_d;
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->parallel_for(sycl::range<1>(nb), [=](sycl::id<1> id) {
        const std::size_t b = id[0];
        const uint16_t* s16 = reinterpret_cast<const uint16_t*>(src + b * 210);
        uint16_t* qlo = reinterpret_cast<uint16_t*>(base + b * 128);
        for (int i = 0; i < 64; ++i) qlo[i] = s16[i];
        uint16_t* qho = reinterpret_cast<uint16_t*>(base + o_qh + b * 64);
        for (int i = 0; i < 32; ++i) qho[i] = s16[64 + i];
        const int8_t* sc = reinterpret_cast<const int8_t*>(src + b * 210 + 192);
        uint8_t* sco = base + o_sc + b * 16;
        for (int g = 0; g < 8; ++g) {
            const int so = 8 * (g >> 2) + (g & 3);
            sco[2 * g] = (uint8_t) sc[so]; sco[2 * g + 1] = (uint8_t) sc[so + 4];
        }
        reinterpret_cast<uint16_t*>(base + o_d)[b] = s16[104];
    });
    q.wait();
    sycl::free(weights, q);
    q6_planar_registry()[dev] = q6_planar_make(dev, nb, n_in, n_out);
    std::fprintf(stderr, "strata: STRATA_Q6_PLANAR: the %s (%d x %d) is stored as 16-byte-aligned planes (same bytes)\n", what, n_out, n_in);
    return dev;
}
catch (sycl::exception const& exc) {
    std::fprintf(stderr, "strata: STRATA_Q6_PLANAR conversion failed: %s\n", exc.what());
    return weights;
}

// A planar matrix's rows `rows_dev[0 .. n_sel)` as a new planar matrix (the draft head's token subset of the LM head).
void* native_q6_k_planar_gather(const void* planar, int n_in, const int32_t* rows_dev, int64_t n_sel, const char* what) try {
    const auto found = q6_planar_registry().find(planar);
    if (found == q6_planar_registry().end() || found->second.n_in != n_in || n_sel <= 0) return nullptr;
    auto& q = dpct::get_in_order_queue();
    const int nbr = n_in / 256;
    const std::size_t nb = std::size_t(nbr) * std::size_t(n_sel);
    const Q6PlanarLayout l = q6_planar_layout(nb);
    void* dev = nullptr;
    try { dev = strata::malloc_device_guarded(l.total, q, what); } catch (...) { dev = nullptr; }
    if (dev == nullptr) return nullptr;
    const Q6Planar src = found->second;
    uint8_t* base = static_cast<uint8_t*>(dev);
    const std::size_t o_qh = l.o_qh, o_sc = l.o_sc, o_d = l.o_d;
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->parallel_for(sycl::range<1>(nb), [=](sycl::id<1> id) {
        const std::size_t b = id[0];
        const std::size_t i = b / nbr, j = b - i * nbr;
        const std::size_t sb = std::size_t(rows_dev[i]) * nbr + j;
        const sycl::int4* sq = reinterpret_cast<const sycl::int4*>(src.ql + sb * 128);
        sycl::int4* dq = reinterpret_cast<sycl::int4*>(base + b * 128);
        for (int k = 0; k < 8; ++k) dq[k] = sq[k];
        const sycl::int4* sh = reinterpret_cast<const sycl::int4*>(src.qh + sb * 64);
        sycl::int4* dh = reinterpret_cast<sycl::int4*>(base + o_qh + b * 64);
        for (int k = 0; k < 4; ++k) dh[k] = sh[k];
        *reinterpret_cast<sycl::int4*>(base + o_sc + b * 16) = *reinterpret_cast<const sycl::int4*>(src.sc + sb * 16);
        reinterpret_cast<uint16_t*>(base + o_d)[b] = reinterpret_cast<const uint16_t*>(src.d)[sb];
    });
    q.wait();
    q6_planar_registry()[dev] = q6_planar_make(dev, nb, n_in, (int) n_sel);
    std::fprintf(stderr, "strata: STRATA_Q6_PLANAR: the %s (%lld x %d) is gathered from the planar head\n", what, (long long) n_sel, n_in);
    return dev;
}
catch (sycl::exception const& exc) {
    std::fprintf(stderr, "strata: STRATA_Q6_PLANAR gather failed: %s\n", exc.what());
    return nullptr;
}

bool native_q6_k_pack(const void *weights, int n_in, int n_out,
                      const char *what) try {
    if (!weights || n_in <= 0 || n_in % 256 || n_in / 256 < WARPS * WARP / 32 || n_out < 2048) return false;
    if (q6_packed_registry().count(weights)) return true;
    const std::size_t nb = std::size_t(n_in / 256) * std::size_t(n_out);
    const std::size_t bytes = nb * sizeof(Q6KBlock);
    std::vector<Q6KBlock> host(nb);
    /*
    DPCT1026: The call to cudaGetLastError was removed because this
    functionality is redundant in SYCL.
    */
    if (DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                             .memcpy(host.data(), weights, bytes)
                             .wait()) != 0) {
        ; return false;
    }
    // planes: ql | qh | scales | d, each 256-byte aligned
    const std::size_t o_qh = (nb * 128 + 255) & ~std::size_t(255);
    const std::size_t o_sc = (o_qh + nb * 64 + 255) & ~std::size_t(255);
    const std::size_t o_d = (o_sc + nb * 16 + 255) & ~std::size_t(255);
    const std::size_t total = o_d + nb * 2;
    std::vector<uint8_t> packed(total, 0);
    for (std::size_t b = 0; b < nb; ++b) {
        std::memcpy(packed.data() + b * 128, host[b].ql, 128);
        std::memcpy(packed.data() + o_qh + b * 64, host[b].qh, 64);
        std::memcpy(packed.data() + o_sc + b * 16, host[b].scales, 16);
        std::memcpy(packed.data() + o_d + b * 2, &host[b].d, 2);
    }
    void* dev = nullptr;
    /*
    DPCT1026: The call to cudaGetLastError was removed because this
    functionality is redundant in SYCL.
    */
    if (DPCT_CHECK_ERROR(dev = (void *)sycl::malloc_device(
                             total, dpct::get_in_order_queue())) != 0) {
        ; return false;
    }
    /*
    DPCT1114: cudaMemcpy is migrated to asynchronization memcpy, assuming in
    the original code the source host memory is pageable memory. If the memory
    is not pageable, call wait() on event return by memcpy API to ensure
    synchronization behavior.
    */
    if (DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(dev, packed.data(),
                                                           total).wait()) != 0) {
        /*
        DPCT1026: The call to cudaGetLastError was removed because this
        functionality is redundant in SYCL.
        */
        sycl::free(dev, dpct::get_in_order_queue());; return false;
    }
    auto* base = static_cast<uint8_t*>(dev);
    q6_packed_registry()[weights] =
        Q6Packed{dev,
                 reinterpret_cast<const int *>(base),
                 reinterpret_cast<const int *>(base + o_qh),
                 reinterpret_cast<const int8_t *>(base + o_sc),
                 reinterpret_cast<const sycl::half *>(base + o_d),
                 n_in,
                 n_out};
    std::fprintf(stderr, "strata: STRATA_Q6_PACKED=1 packed the %s (%d x %d, +%.1f MiB)\n", what, n_out, n_in,
                 total / 1048576.0);
    // STRATA_Q6P_SELFTEST=1: bitwise check against the GGUF-layout kernels (1..4 columns) and paired timings
    if (const char* v = std::getenv("STRATA_Q6P_SELFTEST"); v && (v[0] == '1' || v[0] == '2')) {
        dpct::queue_ptr s = &dpct::get_in_order_queue();
        /*
        DPCT1025: The SYCL queue is created ignoring the flag and priority
        options.
        */
        s = dpct::get_current_device().create_queue(true);
        const int nq = n_in / Q8K;
        std::vector<Q81Block> hx(std::size_t(4) * nq);
        uint32_t r = 12345u;
        for (auto& blk : hx) {
            for (auto& q : blk.qs) { r = r * 1664525u + 1013904223u; q = int8_t(int((r >> 24) & 255u) - 128); }
            r = r * 1664525u + 1013904223u;
            blk.ds = sycl::float2(0.001f + float(r >> 8) * 1e-9f, 0.0f)
                         .convert<sycl::half, sycl::rounding_mode::rte>();
        }
        void *dx = nullptr, *ya = nullptr, *yb = nullptr;
        dx = (void *)sycl::malloc_device(hx.size() * sizeof(Q81Block),
                                         dpct::get_in_order_queue());
        ya = (void *)sycl::malloc_device(std::size_t(4) * n_out * 4,
                                         dpct::get_in_order_queue());
        yb = (void *)sycl::malloc_device(std::size_t(4) * n_out * 4,
                                         dpct::get_in_order_queue());
        dpct::get_in_order_queue()
            .memcpy(dx, hx.data(), hx.size() * sizeof(Q81Block))
            .wait();
        std::vector<float> a(std::size_t(4) * n_out), c(std::size_t(4) * n_out);
        bool same = true;
        for (int nc = 1; nc <= 4; ++nc) {
            g_q6_bypass = true;
            native_q6_k_mmvq(weights, dx, (float*) ya, n_in, n_out, nc, s);
            g_q6_bypass = false;
            native_q6_k_mmvq(weights, dx, (float*) yb, n_in, n_out, nc, s);
            s->wait();
            dpct::get_in_order_queue()
                .memcpy(a.data(), ya, std::size_t(nc) * n_out * 4)
                .wait();
            dpct::get_in_order_queue()
                .memcpy(c.data(), yb, std::size_t(nc) * n_out * 4)
                .wait();
            same = same && std::memcmp(a.data(), c.data(), std::size_t(nc) * n_out * 4) == 0;
        }
        dpct::event_ptr e0, e1;
        e0 = new sycl::event(); e1 = new sycl::event();
        for (int nc : {1, 2, 4}) {
            std::vector<float> tb, tc;
            for (int k = 0; k < 11; ++k) {
                for (int pass = 0; pass < 2; ++pass) {
                    const bool cand = (pass == 0) == (k % 2 == 1);
                    g_q6_bypass = !cand;
                    dpct::sync_barrier(e0, s);
                    for (int it = 0; it < 5; ++it) native_q6_k_mmvq(weights, dx, (float*) (cand ? yb : ya), n_in, n_out, nc, s);
                    dpct::sync_barrier(e1, s);
                    e1->wait_and_throw();
                    float ms = 0;
                        ms = (e1->get_profiling_info<
                                  sycl::info::event_profiling::command_end>() -
                              e0->get_profiling_info<
                                  sycl::info::event_profiling::
                                      command_start>()) /
                             1000000.0f;
                    (cand ? tc : tb).push_back(ms * 1000.0f / 5);
                }
            }
            g_q6_bypass = false;
            std::sort(tb.begin(), tb.end()); std::sort(tc.begin(), tc.end());
            std::fprintf(stderr, "strata: Q6_K packed self-test %s ncols %d: GGUF %.1f us (%.1f-%.1f), packed %.1f us "
                         "(%.1f-%.1f), 11 paired samples\n", what, nc, tb[5], tb[0], tb[10], tc[5], tc[0], tc[10]);
        }
        std::fprintf(stderr, "strata: Q6_K packed self-test %s: outputs %s (1-4 columns)\n", what,
                     same ? "BITWISE EQUAL" : "DIFFER");
        if (v[0] == '2') {   // grid sweep of the packed kernel
            for (int grid : {160, 320, 640, 1280, 2560, 5120, 20480}) {
                g_q6p_grid_override = grid;
                for (int nc : {1, 2, 4}) {
                    std::vector<float> tc;
                    for (int k = 0; k < 7; ++k) {
                        dpct::sync_barrier(e0, s);
                        for (int it = 0; it < 5; ++it) native_q6_k_mmvq(weights, dx, (float*) yb, n_in, n_out, nc, s);
                        dpct::sync_barrier(e1, s);
                        e1->wait_and_throw();
                        float ms = 0; ms = (e1->get_profiling_info<
                                                sycl::info::event_profiling::
                                                    command_end>() -
                                            e0->get_profiling_info<
                                                sycl::info::event_profiling::
                                                    command_start>()) /
                                           1000000.0f;
                        tc.push_back(ms * 1000.0f / 5);
                    }
                    std::sort(tc.begin(), tc.end());
                    std::fprintf(stderr, "strata: Q6_K packed grid sweep %s grid %d ncols %d: %.1f us (%.1f-%.1f)\n",
                                 what, grid, nc, tc[3], tc[0], tc[6]);
                }
            }
            g_q6p_grid_override = 0;
        }
        dpct::destroy_event(e0); dpct::destroy_event(e1);
        sycl::free(dx, dpct::get_in_order_queue());
            sycl::free(ya, dpct::get_in_order_queue());
            sycl::free(yb, dpct::get_in_order_queue());
        dpct::get_current_device().destroy_queue(s);
        if (!same) { native_q6_k_unpack(weights); return false; }
    }
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void native_q6_k_unpack(const void* weights) {
    q6_planar_registry().erase(weights);   // planar matrices are the caller's allocation (native_q6_k_planar_adopt): the caller frees it
    auto& registry = q6_packed_registry();
    const auto found = registry.find(weights);
    if (found == registry.end()) return;
    sycl::free(found->second.base, dpct::get_in_order_queue());
    registry.erase(found);
}

void native_mmvq_set_multi_exact(bool exact) { g_multi_exact = exact; }
void native_mmvq_set_q6k_wide(bool on) { g_q6k_wide = on; }
void native_mmvq_set_kreg(int on) { g_kreg_override = on; }
void native_q6_k_mmvq_stride224(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                                void* stream) {
    const auto s = strata::q_of(stream);
    switch (ncols) {
        case 1: launch_q6k_wide224<1>(weights, x_q8_1, y, n_in, n_out, s); return;
        case 2: launch_q6k_wide224<2>(weights, x_q8_1, y, n_in, n_out, s); return;
        case 3: launch_q6k_wide224<3>(weights, x_q8_1, y, n_in, n_out, s); return;
        case 4: launch_q6k_wide224<4>(weights, x_q8_1, y, n_in, n_out, s); return;
        default: launch_q6k_wide224<6>(weights, x_q8_1, y, n_in, n_out, s); return;
    }
}
bool native_mmvq_multi_exact() { return g_multi_exact; }

std::size_t native_q8_1_bytes(int n_in, int ncols) {
    validate_shape_quant(n_in, ncols);
    return std::size_t(ncols) * std::size_t(n_in / Q8K) * sizeof(Q81Block);
}

void native_qsa_gate_quantize_q8_1(const float* attn, const float* query_gate, void* image,
                                   int heads, int head_dim, int tokens, void* stream) {
    const int count = heads * head_dim * tokens;
    if (heads <= 0 || head_dim <= 0 || tokens <= 0 || (heads * head_dim) % Q8K != 0)
        throw std::invalid_argument("native_qsa_gate_quantize_q8_1: expected complete Q8_1 rows");
    auto* queue = strata::q_of(stream);
    const sycl::range<3> local{1, 1, QUANT_THREADS};
    strata::kprof::kp(queue, __FILE__, __func__, __LINE__)->parallel_for(
        sycl::nd_range<3>{sycl::range<3>{1, 1, (size_t(count) + QUANT_THREADS - 1) / QUANT_THREADS} * local, local},
        [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] {
            native_quantize_q8_1_kernel<true>(attn, static_cast<Q81Block*>(image), count, query_gate, head_dim);
        });
}

bool b70_esimd_quantize_q8_1(const float* x, void* x_q8_1, int n_total, void* stream);
bool b70_esimd_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1, int n_total, void* stream);

void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream) {
    validate_shape_quant(n_in, ncols);
    validate_pointer(x);
    validate_pointer(x_q8_1);
#ifdef STRATA_Q4_LITE
    validate_stream(stream);
    // Columns are contiguous and n_in is a multiple of 32, so ncols columns quantize as one vector of
    // ncols * n_in elements: every 32-element block stays inside one column.
    const int n_total = n_in * ncols;
    // A resident Qwen4 head uses the subgroup quantizer for one
    // 2,048-wide row. Use it for the same rows in a verify window and
    // to match the fused QSA gate. GDN selects its quantizer separately.
    if (!qwen4_bmg::resident() && n_total >= 4096 && strata::kqp_b70::enabled(strata::q_of(stream)->get_device()) &&
#else
    validate_stream(stream);
    // Columns are contiguous and n_in is a multiple of 32, so ncols columns quantize as one vector of
    // ncols * n_in elements: every 32-element block stays inside one column.
    const int n_total = n_in * ncols;
#ifdef STRATA_Q4_LITE
    // A resident Qwen4 head uses the subgroup quantizer for one
    // 2,048-wide row. Use it for the same rows in a verify window and
    // to match the fused QSA gate. GDN selects its quantizer separately.
    if (!qwen4_bmg::resident() && n_total >= 4096 && strata::kqp_b70::enabled(strata::q_of(stream)->get_device()) &&
#else
    if (n_total >= 4096 && strata::kqp_b70::enabled(strata::q_of(stream)->get_device()) &&
#endif
#endif
        b70_esimd_quantize_q8_1(x, x_q8_1, n_total, stream)) {
        launch_check();
        return;
    }
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    {
        strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
            ->template parallel_for<
                dpct_kernel_name<class native_quantize_q8_1_kernel_b480d2>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                      sycl::range(1, 1, QUANT_THREADS),
                                  sycl::range(1, 1, QUANT_THREADS)),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        native_quantize_q8_1_kernel(
                            x, static_cast<Q81Block *>(x_q8_1), n_total);
                    });
    }
    launch_check();
}

void native_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1,
                                 int n_in, int ncols, void* stream) {
    validate_shape_quant(n_in, ncols);
    validate_pointer(gate);
    validate_pointer(up);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    const int n_total = n_in * ncols;
    if (n_total >= 4096 && strata::kqp_b70::enabled(strata::q_of(stream)->get_device()) &&
        b70_esimd_swiglu_quantize_q8_1(gate, up, x_q8_1, n_total, stream)) {
        launch_check();
        return;
    }
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    {
        dpct::has_capability_or_fail(
            ((sycl::queue *)(strata::q_of(stream)))
                ->get_device(),
            {sycl::aspect::fp16});

        strata::kprof::kp(strata::q_of(stream), __FILE__, __func__, __LINE__)
            ->template parallel_for<dpct_kernel_name<
                class native_swiglu_quantize_q8_1_kernel_85e13e>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                      sycl::range(1, 1, QUANT_THREADS),
                                  sycl::range(1, 1, QUANT_THREADS)),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        native_swiglu_quantize_q8_1_kernel(
                            gate, up, static_cast<Q81Block *>(x_q8_1), n_total);
                    });
    }
    launch_check();
}

#ifdef STRATA_Q4_LITE
Qwen4GdnQ5Input* qwen4_gdn_q5_buffer(const void* x_q8_1, void* scratch, size_t scratch_bytes,
                                     int n_in, int qkv_rows, int gate_rows, int ncols, void* stream) {
#else
bool native_qwen4_prepare_gdn_q5(const void* x_q8_1, void* scratch, size_t scratch_bytes,
                                 int n_in, int qkv_rows, int gate_rows, int ncols, void* stream) {
#endif
    if (n_in != 2048 || qkv_rows != kQwen4GdnQkvRows || gate_rows != kQwen4GdnGateRows || ncols < 1 || ncols > 8 ||
        !x_q8_1 || !scratch || !stream || scratch_bytes < size_t(ncols) * sizeof(Qwen4GdnQ5Input) ||
        reinterpret_cast<uintptr_t>(scratch) % alignof(Qwen4GdnQ5Input) != 0 ||
#ifdef STRATA_Q4_LITE
        !wide_k() || std::getenv("STRATA_MMVQ_WIDE_K_RPW")) return nullptr;
#else
        !wide_k() || std::getenv("STRATA_MMVQ_WIDE_K_RPW")) return false;
#endif
    auto* q = strata::q_of(stream);
#ifdef STRATA_Q4_LITE
    if (!strata::qwen4_bmg::dense_gdn() || !strata::qwen4_bmg::verify(q->get_device())) return nullptr;
    return static_cast<Qwen4GdnQ5Input*>(scratch);
}

bool native_qwen4_prepare_gdn_q5(const void* x_q8_1, void* scratch, size_t scratch_bytes,
                                 int n_in, int qkv_rows, int gate_rows, int ncols, void* stream) {
    auto* out = qwen4_gdn_q5_buffer(x_q8_1, scratch, scratch_bytes, n_in, qkv_rows, gate_rows, ncols, stream);
    if (!out) return false;
    auto* q = strata::q_of(stream);
#else
    if (!strata::qwen4_bmg::dense_gdn() || !strata::qwen4_bmg::verify(q->get_device())) return false;
    auto* out = static_cast<Qwen4GdnQ5Input*>(scratch);
#endif
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    strata::kprof::kp(q, __FILE__, __func__, __LINE__)->parallel_for(
        sycl::range<1>(ncols * 64), [=](sycl::id<1> id) {
            const int j = id[0] / 64, slot = id[0] % 64;
            const auto v = WideQ4K::act(x + j * 64 + (slot / 8) * 8, slot % 8);
            out[j].low[slot] = v.ua; out[j].high[slot] = v.uc;
            out[j].low_scale[slot] = v.da; out[j].high_scale[slot] = v.dc;
            const sycl::int4 ones(0x01010101);
            out[j].low_sum[slot] = dp4a4(ones, v.ua, 0);
            out[j].high_sum[slot] = dp4a4(ones, v.uc, 0);
        });
    return true;
}

template<bool Paired>
static void dispatch_qwen4_gdn_q5(const void* prepared, Qwen4GdnQ5Projection first, Qwen4GdnQ5Projection second,
#ifdef STRATA_Q4_LITE
                                 int ncols, void* stream, const Qwen4GdnAB& ab = {}) {
#else
                                 int ncols, void* stream) {
#endif
    auto* q = strata::q_of(stream);
    const auto* x = static_cast<const Qwen4GdnQ5Input*>(prepared);
#ifdef STRATA_Q4_LITE
    auto launch = [&]<int Cols>() {
        if constexpr (Paired) {
            if (ab.input || (Cols >= 2 && strata::kqp_b70::enabled(q->get_device()))) {
                qwen4_gdn_q5_project<Cols, true, true>(q, x, first, second, ab);
                return;
            }
        }
        qwen4_gdn_q5_project<Cols, Paired>(q, x, first, second, ab);
    };
#endif
    switch (ncols) {
#ifdef STRATA_Q4_LITE
        case 1: launch.template operator()<1>(); break;
        case 2: launch.template operator()<2>(); break;
        case 3: launch.template operator()<3>(); break;
        case 4: launch.template operator()<4>(); break;
        case 5: launch.template operator()<5>(); break;
        case 6: launch.template operator()<6>(); break;
        case 7: launch.template operator()<7>(); break;
        case 8: launch.template operator()<8>(); break;
#else
        case 1: qwen4_gdn_q5_project<1, Paired>(q, x, first, second); break;
        case 2: qwen4_gdn_q5_project<2, Paired>(q, x, first, second); break;
        case 3: qwen4_gdn_q5_project<3, Paired>(q, x, first, second); break;
        case 4: qwen4_gdn_q5_project<4, Paired>(q, x, first, second); break;
        case 5: qwen4_gdn_q5_project<5, Paired>(q, x, first, second); break;
        case 6: qwen4_gdn_q5_project<6, Paired>(q, x, first, second); break;
        case 7: qwen4_gdn_q5_project<7, Paired>(q, x, first, second); break;
        case 8: qwen4_gdn_q5_project<8, Paired>(q, x, first, second); break;
#endif
        default: throw std::invalid_argument("invalid Qwen4 GDN Q5_K verifier width");
    }
}

void native_qwen4_gdn_q5_mmvq(const void* weights, const void* prepared, float* y, int n_out, int ncols, void* stream) {
    dispatch_qwen4_gdn_q5<false>(prepared, {static_cast<const Q5KBlock*>(weights), y, n_out}, {}, ncols, stream);
}

void native_qwen4_gdn_q5_pair(const void* qkv_weights, const void* gate_weights, const void* prepared,
#ifdef STRATA_Q4_LITE
                             float* qkv, float* gate, int ncols, void* stream, const Qwen4GdnAB& ab) {
#else
                             float* qkv, float* gate, int ncols, void* stream) {
#endif
    dispatch_qwen4_gdn_q5<true>(prepared, {static_cast<const Q5KBlock*>(qkv_weights), qkv, kQwen4GdnQkvRows},
#ifdef STRATA_Q4_LITE
                              {static_cast<const Q5KBlock*>(gate_weights), gate, kQwen4GdnGateRows}, ncols, stream, ab);
#else
                              {static_cast<const Q5KBlock*>(gate_weights), gate, kQwen4GdnGateRows}, ncols, stream);
#endif
}

void native_q5_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, QK);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (try_kreg<KregQ5K>(weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }   // STRATA_MMVQ_KREG=1
    if (try_wide<WideQ5K>(weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    STRATA_WAVE_MMVQ(Q5KTraits)
    if (ncols > 1) {
        launch_multi<Q5KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q5KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = strata::q_of(stream);
    const dpct::dim3 threads(WARP, WARPS);
    if (n_in / QK < VDR * WARPS * WARP / QI) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        /*
        DPCT1049: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

            strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<
                dpct_kernel_name<class native_q5_k_mmvq_kernel_b1d5a2,
                                 dpct_kernel_scalar<true>>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) * threads, threads),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        native_q5_k_mmvq_kernel<true>(w, x, y, n_in, n_out);
                    });
        }
    } else {
        /*
        DPCT1049: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class native_q5_k_mmvq_kernel_938b09,
                                         dpct_kernel_scalar<false>>>(
            sycl::nd_range<3>(sycl::range(1, 1, unsigned(n_out)) * threads,
                              threads),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                native_q5_k_mmvq_kernel<false>(w, x, y, n_in, n_out);
            });
    }
    launch_check();
}

void native_q5_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    // Validate all outputs before enqueueing the first operation.
    validate_shape(n_in, ncols, QK);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q5_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q2_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 64);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    STRATA_WAVE_MMVQ(Q20Traits)
    if (ncols > 1) {
        launch_multi<Q20Traits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q20Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = strata::q_of(stream);
    const dpct::dim3 threads(WARP, WARPS);
    if (n_in / 64 < WARPS * WARP / 2) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        /*
        DPCT1049: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<
                dpct_kernel_name<class native_q2_0_mmvq_kernel_dec305,
                                 dpct_kernel_scalar<true>>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) * threads, threads),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        native_q2_0_mmvq_kernel<true>(w, x, y, n_in, n_out);
                    });
        }
    } else {
        /*
        DPCT1049: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class native_q2_0_mmvq_kernel_ef5f5c,
                                         dpct_kernel_scalar<false>>>(
            sycl::nd_range<3>(sycl::range(1, 1, unsigned(n_out)) * threads,
                              threads),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                native_q2_0_mmvq_kernel<false>(w, x, y, n_in, n_out);
            });
    }
    launch_check();
}

void native_q2_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 64);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q2_0_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q3_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    STRATA_WAVE_MMVQ(Q3KTraits)
    if (ncols > 1) {
        launch_multi<Q3KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q3KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = strata::q_of(stream);
    const dpct::dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 16) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        /*
        DPCT1049: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<
                dpct_kernel_name<class native_q3_k_mmvq_kernel_208be9,
                                 dpct_kernel_scalar<true>>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) * threads, threads),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        native_q3_k_mmvq_kernel<true>(w, x, y, n_in, n_out);
                    });
        }
    } else {
        /*
        DPCT1049: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class native_q3_k_mmvq_kernel_926817,
                                         dpct_kernel_scalar<false>>>(
            sycl::nd_range<3>(sycl::range(1, 1, unsigned(n_out)) * threads,
                              threads),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                native_q3_k_mmvq_kernel<false>(w, x, y, n_in, n_out);
            });
    }
    launch_check();
}

void native_q3_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q3_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void b60_iq4_soa_probe(bool,const void*,const void*,float*,int,int,int,void*);
void b60_iq4_int4_probe(bool,const void*,const void*,float*,int,int,int,void*);
void b60_iq4_head_soa_probe(bool,const void*,const void*,float*,int,int,int,void*);
inline bool b60_next_mmvq_pool(){static const bool on=[] {const char*p=std::getenv("STRATA_PRIVATE_B60_NEXT_POOL");return p&&p[0]=='1';}();return on;}
void b60_iq4_leaf_pairs_probe(bool,const void*,const void*,float*,int,int,int,void*);
void b60_iq4_head_leaf_pairs_probe(bool,const void*,const void*,float*,int,int,int,void*);
void b60_iq4_head_leaf_quartets_probe(bool,const void*,const void*,float*,int,int,int,void*);

void b60_iq4_ssm_soa_probe(bool,const void*,const void*,float*,int,int,int,void*);
void launch_iq4_pair_reuse(int,const void*,const void*,float*,int,int,int,void*);
void launch_iq4_q8_split(int,const void*,const void*,float*,int,int,int,void*);
static void launch_iq4_esimd_t4(int,const void*,const void*,float*,int,int,int,void*);
void native_iq4_xs_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (try_kreg<KregIQ4XS>(weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }   // STRATA_MMVQ_KREG=1

    if(b60_cache_requested(23) && b60_main_actor() && b60_weights_packed() && n_in==2560 &&
       (n_out==6144||n_out==12288) && (ncols==1||ncols==2||ncols==4) &&
       strata::intel_gpu_gen(strata::q_of(stream)->get_device())==strata::IntelGpuGen::Battlemage){
        const void* cached=b60_cached_weight(weights,23);
        if(!cached)throw std::logic_error("B60 missing SSM IQ4 decode cache");
        b60_iq4_ssm_soa_probe(true,cached,x_q8_1,y,n_in,n_out,ncols,stream);return;
    }
    if(b60_cache_requested(24) && (b60_weights_packed()||(b60_single_actor_requested()&&!b60_main_actor())) && n_in==2560 &&
       ((b60_main_actor()&&n_out==248320&&ncols==4)||(!b60_main_actor()&&n_out==106299&&ncols==1)) &&
       strata::intel_gpu_gen(strata::q_of(stream)->get_device())==strata::IntelGpuGen::Battlemage){
        const void* cached=b60_cached_weight(weights,24);
        if(!cached)throw std::logic_error("B60 missing exact head decode cache");
        if(b60_next_mmvq_pool()&&n_out==106299&&ncols==1&&(b60_single_actor_requested()||(b60_single_actor_requested()||strata::q_of(stream)->get_device()==static_cast<const sycl::device&>(dpct::get_device(1)))))b60_iq4_head_leaf_pairs_probe(true,cached,x_q8_1,y,n_in,n_out,ncols,stream);
        else         if(b60_next_mmvq_pool()&&n_out==248320&&ncols==4&&(b60_single_actor_requested()||strata::q_of(stream)->get_device()==static_cast<const sycl::device&>(dpct::get_device(1))))b60_iq4_head_leaf_quartets_probe(true,cached,x_q8_1,y,n_in,n_out,ncols,stream);
        else b60_iq4_head_soa_probe(true,cached,x_q8_1,y,n_in,n_out,ncols,stream);return;
    }
    static const bool exact_int4=[] {const char*p=std::getenv("STRATA_PRIVATE_IQ4_INT4_DPAS");return p&&p[0]=='1';}();
    if(exact_int4 && b60_weights_packed() &&
       strata::intel_gpu_gen(strata::q_of(stream)->get_device())==strata::IntelGpuGen::Battlemage){
        const bool main=b60_main_actor();
        const bool dense=main && ((n_in==2560&&n_out==10240)||(n_in==6144&&n_out==2560)) && (ncols==1||ncols==2||ncols==4);
        const bool head=main && n_in==2560 && n_out==248320 && ncols==4;
        const bool draft=!main && n_in==2560 && n_out==106299 && ncols==1;
        if(dense||head||draft){
            if(dense&&ncols==4&&b60_next_mmvq_pool()&&((n_in==6144&&n_out==2560&&(!b60_single_actor_requested()&&strata::q_of(stream)->get_device()==static_cast<const sycl::device&>(dpct::get_device(0)))) || (n_in==6144&&n_out==2560&&(b60_single_actor_requested()||strata::q_of(stream)->get_device()==static_cast<const sycl::device&>(dpct::get_device(1)))) || (n_in==2560&&n_out==10240&&(!b60_single_actor_requested()&&strata::q_of(stream)->get_device()==static_cast<const sycl::device&>(dpct::get_device(0)))) || (n_in==2560&&n_out==10240&&(b60_single_actor_requested()||strata::q_of(stream)->get_device()==static_cast<const sycl::device&>(dpct::get_device(1)))))){
                b60_iq4_leaf_pairs_probe(true,weights,x_q8_1,y,n_in,n_out,ncols,stream);return;
            }
            b60_iq4_int4_probe(true,weights,x_q8_1,y,n_in,n_out,ncols,stream);return;
        }
    }
    if(b60_main_actor() && b60_weights_packed() &&
       ((n_in==2560&&n_out==10240)||(n_in==6144&&n_out==2560))){
        if(ncols<1||ncols>6)throw std::invalid_argument("B60 packed dense token count");
        b60_iq4_soa_probe(true,weights,x_q8_1,y,n_in,n_out,ncols,stream);return;
    }
    static const bool pair_reuse = [] {
        const char* v = std::getenv("STRATA_SYCL_IQ4_PAIR_REUSE");
        return !v || v[0] == '1';
    }();
    static const bool split = [] {
        const char* v = std::getenv("STRATA_SYCL_IQ4_Q8_SPLIT");
        return !v || v[0] == '1';
    }();
    static const bool use_bit_select = [] {
        const char* v = std::getenv("STRATA_SYCL_IQ4_LOOKUP");
        return !v || std::atoi(v) != 0;
    }();
    const bool bmg = ncols >= 1 && ncols <= 6 &&
        strata::intel_gpu_gen(strata::q_of(stream)->get_device()) == strata::IntelGpuGen::Battlemage;
    if(pair_reuse&&bmg&&ncols<=4&&(n_in==2560||n_in==6144)&&
       !(ncols==1&&n_in==2560&&n_out==640)&&
       !(reinterpret_cast<uintptr_t>(weights)&63)&&!(reinterpret_cast<uintptr_t>(x_q8_1)&63)){
        const bool selected=(n_in==2560&&n_out==10240&&ncols==4)||(n_in==6144&&n_out==2560&&ncols==4)||(n_in==2560&&n_out==106299&&ncols==1);
        if(split&&selected)launch_iq4_q8_split(1,weights,x_q8_1,y,n_in,n_out,ncols,stream);
        else launch_iq4_pair_reuse(1,weights,x_q8_1,y,n_in,n_out,ncols,stream);
        return;
    }
    static const bool esimd_t4=[](){const char* e=std::getenv("STRATA_SYCL_IQ4_T4_ESIMD");return e&&e[0]=='1';}();
    if(esimd_t4&&bmg&&ncols==4&&(n_in==2560||n_in==6144)&&
       !(reinterpret_cast<uintptr_t>(weights)&63)&&!(reinterpret_cast<uintptr_t>(x_q8_1)&63)){
        launch_iq4_esimd_t4(1,weights,x_q8_1,y,n_in,n_out,ncols,stream);
        launch_check();return;
    }
    static const bool selective = [] { const char* e=std::getenv("STRATA_SYCL_IQ4_T4_XMX");return e && e[0]=='1'; }();
    const bool supported=(n_in==2560 && (n_out==6144 || n_out==10240 || n_out==12288 || n_out==248320)) || (n_in==6144 && n_out==2560);
    if(selective && bmg && ncols==4 && supported){
        auto* bytes=static_cast<const uint8_t*>(weights);auto* activation=static_cast<const Q81Block*>(x_q8_1);auto* q=strata::q_of(stream);
        if(n_in==2560)iq4_xmx_virtual_T<10>(ncols,bytes,activation,y,n_out,q);
        else iq4_xmx_virtual_T<24>(ncols,bytes,activation,y,n_out,q);
        launch_check();return;
    }
    if (use_bit_select && bmg && (n_in == 2560 || n_in == 6144) &&
        try_wide<WideIQ4Lookup>(weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
        launch_check(); return;
    }
    if (try_wide<WideIQ4XS>(weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    STRATA_WAVE_MMVQ(IQ4XSTraits)
    if (ncols > 1) {
        launch_multi<IQ4XSTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const IQ4XSBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = strata::q_of(stream);
    const dpct::dim3 threads(WARP, WARPS);
    if (n_in / 256 < 4 * WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        /*
        DPCT1049: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */
        {
            iq4nl_values.init(*s);

            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            strata::kprof::kp(s, __FILE__, __func__, __LINE__)->submit([&](sycl::handler &cgh) {
                auto iq4nl_values_ptr_ct1 = iq4nl_values.get_ptr();

                cgh.parallel_for<
                    dpct_kernel_name<class native_iq4_xs_mmvq_kernel_22a688,
                                     dpct_kernel_scalar<true>>>(
                    sycl::nd_range<3>(sycl::range(1, 1, blocks) * threads,
                                      threads),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            native_iq4_xs_mmvq_kernel<true>(
                                w, x, y, n_in, n_out, iq4nl_values_ptr_ct1);
                        });
            });
        }
    } else {
        /*
        DPCT1049: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */
        iq4nl_values.init(*s);

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::kprof::kp(s, __FILE__, __func__, __LINE__)->submit([&](sycl::handler &cgh) {
            auto iq4nl_values_ptr_ct1 = iq4nl_values.get_ptr();

            cgh.parallel_for<
                dpct_kernel_name<class native_iq4_xs_mmvq_kernel_3ba00d,
                                 dpct_kernel_scalar<false>>>(
                sycl::nd_range<3>(sycl::range(1, 1, unsigned(n_out)) * threads,
                                  threads),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        native_iq4_xs_mmvq_kernel<false>(w, x, y, n_in, n_out,
                                                         iq4nl_values_ptr_ct1);
                    });
        });
    }
    launch_check();
}

void native_iq4_xs_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_iq4_xs_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q4_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (try_kreg<KregQ4K>(weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }   // STRATA_MMVQ_KREG=1
    if (try_wide<WideQ4K>(weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    STRATA_WAVE_MMVQ(Q4KTraits)
    if (ncols > 1) {
        launch_multi<Q4KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q4KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = strata::q_of(stream);
    const dpct::dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 16) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        /*
        DPCT1049: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

            strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<
                dpct_kernel_name<class native_q4_k_mmvq_kernel_da128d,
                                 dpct_kernel_scalar<true>>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) * threads, threads),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        native_q4_k_mmvq_kernel<true>(w, x, y, n_in, n_out);
                    });
        }
    } else {
        /*
        DPCT1049: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class native_q4_k_mmvq_kernel_b29f4f,
                                         dpct_kernel_scalar<false>>>(
            sycl::nd_range<3>(sycl::range(1, 1, unsigned(n_out)) * threads,
                              threads),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                native_q4_k_mmvq_kernel<false>(w, x, y, n_in, n_out);
            });
    }
    launch_check();
}

void native_q4_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q4_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q6_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    if (q6_packed_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;   // STRATA_Q6_PACKED=1 heads
    if (q6_planar_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;   // STRATA_Q6_PLANAR copies
    if (try_kreg<KregQ6K>(weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }   // STRATA_MMVQ_KREG=1
    // SYCL port: 16-byte-load kernel for the decode shapes (ncols <= 4)
    // With the aligned loads (load16_a2) the wide kernel wins on every Q6_K shape and window width: 2.6-3.4x the
    // misaligned-load kernels in q6k_align_bench, decode 44.9 -> 54 tok/s on the Coder, output tokens identical.
    // Without them (STRATA_MMVQ_A2=0) it won only on n_out >= 4096 at 1-4 columns, the old gate.
    static const int wide_min = std::getenv("STRATA_MMVQ_WIDE_MIN") ? std::atoi(std::getenv("STRATA_MMVQ_WIDE_MIN")) : q6k_a2() ? 0 : 4096;
    static const int wide_maxc = std::getenv("STRATA_MMVQ_WIDE_MAXC") ? std::atoi(std::getenv("STRATA_MMVQ_WIDE_MAXC")) : q6k_a2() ? 8 : 4;
    if (g_q6k_wide && ncols >= 1 && ncols <= wide_maxc && n_in % 256 == 0 && n_out >= wide_min) {
        const auto s = strata::q_of(stream);
        switch (ncols) {
            case 1: launch_q6k_wide<1>(weights, x_q8_1, y, n_in, n_out, s); return;
            case 2: launch_q6k_wide<2>(weights, x_q8_1, y, n_in, n_out, s); return;
            case 3: launch_q6k_wide<3>(weights, x_q8_1, y, n_in, n_out, s); return;
            case 4: launch_q6k_wide<4>(weights, x_q8_1, y, n_in, n_out, s); return;
            case 5: launch_q6k_wide<5>(weights, x_q8_1, y, n_in, n_out, s); return;
            case 6: launch_q6k_wide<6>(weights, x_q8_1, y, n_in, n_out, s); return;
            case 7: launch_q6k_wide<7>(weights, x_q8_1, y, n_in, n_out, s); return;
            default: launch_q6k_wide<8>(weights, x_q8_1, y, n_in, n_out, s); return;
        }
    }
    // SYCL port: the row-blocked kernel for the decode shapes (ncols <= 4)
    if (ncols >= 1 && ncols <= 4 && rowwarp_rpw() > 0 && n_in % 256 == 0) {
        dpct::queue_ptr s = strata::q_of(stream);
        const int rpw = rowwarp_rpw();
#define STRATA_RW(NC, RP) if (ncols == NC && rpw == RP) { launch_rowwarp<Q6KTraits, NC, RP>(weights, x_q8_1, y, n_in, n_out, s); return; }
        STRATA_RW(1, 1) STRATA_RW(1, 2) STRATA_RW(1, 4) STRATA_RW(2, 1) STRATA_RW(2, 2) STRATA_RW(2, 4)
        STRATA_RW(3, 1) STRATA_RW(3, 2) STRATA_RW(3, 4) STRATA_RW(4, 1) STRATA_RW(4, 2) STRATA_RW(4, 4)
#undef STRATA_RW
    }

    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    STRATA_WAVE_MMVQ(Q6KTraits)
    if (ncols > 1) {
        launch_multi<Q6KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q6KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = strata::q_of(stream);
    const dpct::dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        /*
        DPCT1049: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<
                dpct_kernel_name<class native_q6_k_mmvq_kernel_4d887f,
                                 dpct_kernel_scalar<true>>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) * threads, threads),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        native_q6_k_mmvq_kernel<true>(w, x, y, n_in, n_out);
                    });
        }
    } else {
        /*
        DPCT1049: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<class native_q6_k_mmvq_kernel_19484e,
                                         dpct_kernel_scalar<false>>>(
            sycl::nd_range<3>(sycl::range(1, 1, unsigned(n_out)) * threads,
                              threads),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                native_q6_k_mmvq_kernel<false>(w, x, y, n_in, n_out);
            });
    }
    launch_check();
}

void native_q6_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q6_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q4_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q40Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q4_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<Q40Block, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q5_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q50Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q5_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<Q50Block, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

template <int NCOLS>
void q8_0_pair_launch(const Q80Block *w1, const Q80Block *w2, const Q81Block *x,
                      float *y1, float *y2, int n_in, int n_out,
                      dpct::queue_ptr s) {
    using F = SmallTraits<Q80Block, 8>;
    const dpct::dim3 threads(WARP, WARPS);
    if (s26_tsum_on())
        /*
        DPCT1049: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<
            class native_mmvq_multi_kernel_ab153b, F, dpct_kernel_scalar<NCOLS>,
            dpct_kernel_scalar<WARPS>, dpct_kernel_scalar<1>,
            dpct_kernel_scalar<true>, dpct_kernel_scalar<true>>>(
            sycl::nd_range<3>(sycl::range(1, 1, unsigned(2 * n_out)) * threads,
                              threads),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, true, true>(
                    w1, x, y1, n_in, n_out, w2, y2);
            });
    } else
    /*
    DPCT1049: The work-group size passed to the SYCL kernel may exceed
    the limit. To get the device limit, query
    info::device::max_work_group_size. Adjust the work-group size if needed.
    */
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        strata::kprof::kp(s, __FILE__, __func__, __LINE__)->template parallel_for<dpct_kernel_name<
            class native_mmvq_multi_kernel_50d9c5, F, dpct_kernel_scalar<NCOLS>,
            dpct_kernel_scalar<WARPS>, dpct_kernel_scalar<1>,
            dpct_kernel_scalar<false>, dpct_kernel_scalar<true>>>(
            sycl::nd_range<3>(sycl::range(1, 1, unsigned(2 * n_out)) * threads,
                              threads),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, false, true>(
                    w1, x, y1, n_in, n_out, w2, y2);
            });
    }
}

static bool qwen4_shared_down_impl(const void* weights, const float* x, const uint16_t* gate_weights,
                              const float* gate, const float* up, void* hidden_q8, float* gate_logits,
                              float* output, int width, int hidden, int columns, void* stream, Qwen4SharedDown* defer) {
    if (width != 2048 || hidden != 512 || columns < 1 || columns > 8 || (columns > 1 && !g_multi_exact)) return false;
    if (!x || !gate_weights || !gate || !up || !hidden_q8 || !gate_logits || (!output && !defer) ||
        (reinterpret_cast<uintptr_t>(x) & 7u) || (reinterpret_cast<uintptr_t>(gate_weights) & 3u)) return false;
    const auto& registry = q8_packed_registry();
    const auto found = registry.find(weights);
    auto* q = strata::q_of(stream);
    if (found == registry.end() || found->second.n_in != hidden || found->second.n_out != width ||
        !strata::qwen4_bmg::moe() || !strata::qwen4_bmg::verify(q->get_device())) return false;

    // The two 256-thread groups per hidden row use the ordinary SwiGLU
    // quantizer. An extra group per token computes the scalar shared gate with
    // the same 256-thread partition and ordered FP32 FMAs as the BF16 MMVF.
    const int quant_groups = columns * 2;
    auto* image = static_cast<Q81Block*>(hidden_q8);
    strata::kprof::kp(q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partials(8, h);
        h.parallel_for(sycl::nd_range<3>{{1, 1, size_t(quant_groups + columns) * 256}, {1, 1, 256}},
                [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const int group = it.get_group(2), tid = it.get_local_id(2);
            if (group < quant_groups) {
                native_swiglu_quantize_q8_1_kernel(gate, up, image, columns * 512);
                return;
            }
            const int token = group - quant_groups;
            const auto* input = x + token * 2048;
            float sum = 0.f;
#pragma unroll
            for (int i = tid * 2; i < 2048; i += 512) {
                sum = sycl::fma(sycl::bit_cast<float>(uint32_t(gate_weights[i]) << 16), input[i], sum);
                sum = sycl::fma(sycl::bit_cast<float>(uint32_t(gate_weights[i + 1]) << 16), input[i + 1], sum);
            }
            sum = warp_sum(sum);
            if (!(tid % 32)) partials[tid / 32] = sum;
            it.barrier(sycl::access::fence_space::local_space);
            if (tid < 32) {
                sum = warp_sum(tid < 8 ? float(partials[tid]) : 0.f);
                if (!tid) gate_logits[token] = sum;
            }
        });
    });
    if (defer) {
        *defer = {found->second.qs, found->second.d, hidden_q8, gate_logits};
        return true;
    }
    auto run = [&]<int C>() {
        qwen4_packed_launch<C, false, true>(found->second, image, output, q, {}, nullptr, gate_logits);
    };
    switch (columns) {
        case 1: run.template operator()<1>(); break;
        case 2: run.template operator()<2>(); break;
        case 3: run.template operator()<3>(); break;
        case 4: run.template operator()<4>(); break;
        case 5: run.template operator()<5>(); break;
        case 6: run.template operator()<6>(); break;
        case 7: run.template operator()<7>(); break;
        case 8: run.template operator()<8>(); break;
    }
    launch_check();
    return true;
}

bool native_qwen4_shared_down(const void* weights, const float* x, const uint16_t* gate_weights,
                              const float* gate, const float* up, void* hidden_q8, float* gate_logits,
                              float* output, int width, int hidden, int columns, void* stream) {
    return qwen4_shared_down_impl(weights, x, gate_weights, gate, up, hidden_q8, gate_logits, output,
                                  width, hidden, columns, stream, nullptr);
}
#ifdef STRATA_Q4_LITE
// The verifier already has both views of the HC output. Shared gate/up
// and router GEMVs are independent, as are the SwiGLU and route plan
// that consume their results. Each pair can use a single launch.
template <int T>
static void qwen4_route_project(sycl::queue* q, const Qwen4SharedRoute& route,
                                const float* x, const Q81Block* xq, const uint16_t* scalar_weight,
                                Q8Packed gate_weight, Q8Packed up_weight, float* gate, float* up, float* scalar) {
    constexpr int threads = 128, subgroups = threads / 16;
    constexpr int shared_groups = 2 * 512 / subgroups, experts = 256;
    strata::kprof::kp(q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partials(T * subgroups, h);
        h.parallel_for(sycl::nd_range<1>{(shared_groups + experts + 1) * threads, threads},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int group = it.get_group_linear_id();
                if (group < shared_groups) {
                    const auto sg = it.get_sub_group();
                    const int row = group * subgroups + sg.get_group_linear_id();
                    qwen4_packed_row<2048, T, true>(sg, row < 512 ? gate_weight : up_weight,
                                                           row % 512, xq, row < 512 ? gate : up);
                } else {
                    const int row = group - shared_groups;
                    const bool shared = row == experts;
                    qwen4_bf16_project<T, true>(it, x, 2048, shared ? scalar_weight : route.matrix + row * 2048,
                                                      shared ? scalar : route.logits + row, shared ? 1 : experts, partials);
                }
            });
    });
}

static void qwen4_route_quantize(sycl::queue* q, const Qwen4SharedRoute& route, const Qwen4RoutePlan& plan,
                                 const float* gate, const float* up, Q81Block* image, int rows) {
    strata::kprof::kp(q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<router_device::Tile, 1> tile(1, h);
        // Group zero builds the plan. Each remaining subgroup quantizes one full Q8_1 block.
        const sycl::range<3> group{1, size_t(rows), 32};
        h.parallel_for(sycl::nd_range<3>{{1 + 512 / 32, size_t(rows), 32}, group},
            [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
                if (it.get_group(0) == 0) {
                    router_device::packed_plan(it, route.logits, route.ids, route.weights, rows, plan, tile[0]);
                } else {
                    const int i = (int(it.get_group(0)) - 1) * rows * 32 + it.get_local_linear_id();
                    // Fetch the 256-slot map while group zero selects its top eight.
                    if (i < 16) {
                        namespace xp = sycl::ext::oneapi::experimental;
                        xp::prefetch(plan.residency + 16 * i, size_t(1), xp::properties{xp::prefetch_hint_L2});
                    }
                    swiglu_quantize_q8_1_at(gate, up, image, i);
                }
            });
    });
}

bool qwen4_route_shared_prepare(const Qwen4SharedRoute& route, const Qwen4RoutePlan& plan,
                               const float* x, const void* xq, const uint16_t* scalar_weight,
                               const void* gate_weight, const void* up_weight, const void* down_weight,
                               float* gate, float* up, void* hidden, float* scalar, int tokens,
                               Qwen4SharedDown& result, void* stream) {
    if (tokens < 1 || tokens > 8 || !g_multi_exact || !strata::qwen4_bmg::moe() ||
        !strata::qwen4_bmg::dense_gdn() || !route.matrix || !route.logits || !route.ids || !route.weights ||
        !x || !xq || !scalar_weight || !gate || !up || !hidden || !scalar ||
        (reinterpret_cast<uintptr_t>(x) & 7u) || (reinterpret_cast<uintptr_t>(route.matrix) & 3u) ||
        (reinterpret_cast<uintptr_t>(scalar_weight) & 3u) || std::getenv("STRATA_MMVF_ROWS")) return false;
    const auto& reg = q8_packed_registry();
    const auto g = reg.find(gate_weight), u = reg.find(up_weight), d = reg.find(down_weight);
    if (g == reg.end() || u == reg.end() || d == reg.end() ||
        g->second.n_in != 2048 || g->second.n_out != 512 || u->second.n_in != 2048 || u->second.n_out != 512 ||
        d->second.n_in != 512 || d->second.n_out != 2048) return false;
    auto* q = strata::q_of(stream);
    if (!strata::qwen4_bmg::verify(q->get_device())) return false;
    if (!strata::kqp_b70::enabled(q->get_device())) return false;
    auto project = [&]<int T>() {
        qwen4_route_project<T>(q, route, x, static_cast<const Q81Block*>(xq), scalar_weight,
                                      g->second, u->second, gate, up, scalar);
    };
    switch (tokens) {
        case 1: project.template operator()<1>(); break;
        case 2: project.template operator()<2>(); break;
        case 3: project.template operator()<3>(); break;
        case 4: project.template operator()<4>(); break;
        case 5: project.template operator()<5>(); break;
        case 6: project.template operator()<6>(); break;
        case 7: project.template operator()<7>(); break;
        case 8: project.template operator()<8>(); break;
    }
    qwen4_route_quantize(q, route, plan, gate, up, static_cast<Q81Block*>(hidden), tokens);
    result = {d->second.qs, d->second.d, hidden, scalar};
    return true;
}

#endif
bool qwen4_shared_prepare(const float* x, const void* xq, const uint16_t* scalar_weight,
                          const void* gate_weight, const void* up_weight, const void* down_weight,
                          float* gate, float* up, void* hidden, float* scalar, int tokens,
                          Qwen4SharedDown& result, void* stream) {
    const auto& reg = q8_packed_registry();
    const auto down = reg.find(down_weight);
    if (down == reg.end() || down->second.n_in != 512 || down->second.n_out != 2048 ||
        !native_q8_0_packed_pair(gate_weight, up_weight, xq, gate, up, 2048, 512, tokens, stream)) return false;
    return qwen4_shared_down_impl(down_weight, x, scalar_weight, gate, up, hidden, scalar, nullptr,
                                  2048, 512, tokens, stream, &result);
}

bool native_q8_0_packed_pair(const void* w1, const void* w2, const void* xq, float* y1, float* y2,
                             int n_in, int n_out, int ncols, void* stream) {
    if (n_in != 2048 || n_out != 512 || ncols < 1 || ncols > 8 || (ncols > 1 && !g_multi_exact)) return false;
    auto& reg = q8_packed_registry();
    auto first = reg.find(w1), second = reg.find(w2);
    if (first == reg.end() || second == reg.end() || first->second.n_in != n_in || first->second.n_out != n_out ||
        second->second.n_in != n_in || second->second.n_out != n_out) return false;
    auto* q = strata::q_of(stream);
    if (!(strata::qwen4_bmg::moe() || strata::qwen4_bmg::qsa()) || !strata::qwen4_bmg::verify(q->get_device())) return false;
    auto run = [&]<int Columns>() {
        qwen4_packed_launch<Columns, true>(first->second, static_cast<const Q81Block*>(xq), y1, q, second->second, y2);
    };
    switch (ncols) {
        case 1: run.template operator()<1>(); break;
        case 2: run.template operator()<2>(); break;
        case 3: run.template operator()<3>(); break;
        case 4: run.template operator()<4>(); break;
        case 5: run.template operator()<5>(); break;
        case 6: run.template operator()<6>(); break;
        case 7: run.template operator()<7>(); break;
        default: run.template operator()<8>(); break;
    }
    launch_check();
    return true;
}

bool native_qwen4_gdn_q8_pair(const void* wqkv, const void* wgate, const void* xq,
                              float* qkv, float* gate, int ncols, void* stream) {
    const bool enabled = strata::qwen4_bmg::dense_gdn();
    if (!enabled || ncols < 1 || ncols > 8 || (ncols > 1 && !g_multi_exact)) return false;
    const auto& registry = q8_packed_registry();
    const auto first = registry.find(wqkv), second = registry.find(wgate);
    if (first == registry.end() || second == registry.end()) return false;
    const auto& a = first->second;
    const auto& b = second->second;
    if (a.n_in != 2048 || a.n_out != 8192 || b.n_in != 2048 || b.n_out != 4096) return false;
    auto* q = strata::q_of(stream);
    if (!strata::qwen4_bmg::dense_gdn() || !strata::qwen4_bmg::verify(q->get_device())) return false;
    const auto run = [&]<int Columns>() {
        // The grid joins at a work-group boundary. Each projection retains
        // the original FP32 order and its own output stride.
        qwen4_packed_simd16<2048, Columns, 128, true, true>(
            a, static_cast<const Q81Block*>(xq), qkv, q, b, gate);
    };
    switch (ncols) {
        case 1: run.template operator()<1>(); break;
        case 2: run.template operator()<2>(); break;
        case 3: run.template operator()<3>(); break;
        case 4: run.template operator()<4>(); break;
        case 5: run.template operator()<5>(); break;
        case 6: run.template operator()<6>(); break;
        case 7: run.template operator()<7>(); break;
        default: run.template operator()<8>(); break;
    }
    launch_check();
    return true;
}

bool native_mmvq_pair(int ggml_type, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2,
                      int n_in, int n_out, int ncols, void* stream) {
    using F = SmallTraits<Q80Block, 8>;
    // only where both calls would run native_mmvq_multi_kernel<F, ncols, WARPS, 1> (exact layout, not packed)
    if (ggml_type != 8 || !g_multi_exact || ncols < 2 || ncols > 8 || n_out <= 0 || n_in <= 0 || n_in % 32 != 0 ||
        n_in / F::DIV < F::BPI || !w1 || !w2 || !x_q8_1 || !y1 || !y2 || !stream)
        return false;
    const auto& reg = q8_packed_registry();
    if (reg.count(w1) || reg.count(w2)) return false;
    if (b60_has_mtp_q8_cache(w1) || b60_has_mtp_q8_cache(w2)) return false;
    const auto* a = static_cast<const Q80Block*>(w1);
    const auto* b = static_cast<const Q80Block*>(w2);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = strata::q_of(stream);
    switch (ncols) {
        case 2: q8_0_pair_launch<2>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 3: q8_0_pair_launch<3>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 4: q8_0_pair_launch<4>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 5: q8_0_pair_launch<5>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 6: q8_0_pair_launch<6>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 7: q8_0_pair_launch<7>(a, b, x, y1, y2, n_in, n_out, s); break;
        default: q8_0_pair_launch<8>(a, b, x, y1, y2, n_in, n_out, s); break;
    }
    launch_check();
    return true;
}

void b60_mtp_q8_multi_soa_probe(const void*,const void*,float*,int,int,int,void*);
bool b60_mtp_q8_wide_soa_probe(const void*,const void*,float*,int,int,int,void*);
#ifdef STRATA_Q4_LITE
static void qwen4_planar_projection(const uint8_t*, const void*, float*, int, int, int, sycl::queue*);
#endif
void native_q8_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    if(b60_mtp_q8_cache_requested() && ncols >= 1 &&
       (strata::core::kCompiledGeometry.n_embd != 2560 || b60_weights_packed() || b60_single_actor_requested())){
        auto*q=strata::q_of(stream);
        const int device=int(dpct::get_device_id(q->get_device()));
#ifdef STRATA_Q4_LITE
        size_t scale_offset = 0;
        if (const void* cached = b60_cached_mtp_q8_weight(weights, n_out, n_in, std::min(ncols, 8), device, &scale_offset)) {
            if (!scale_offset && ncols > 8 &&
                b60_mtp_q8_wide_soa_probe(cached, x_q8_1, y, n_in, n_out, ncols, stream)) return;
            const size_t x_col_bytes = size_t(n_in / 32) * sizeof(Q81Block);
            for (int first = 0; first < ncols; first += 8) {
                const int m = std::min(8, ncols - first);
                auto* x = static_cast<const uint8_t*>(x_q8_1) + first * x_col_bytes;
                auto* out = y + size_t(first) * n_out;
                if (scale_offset)
                    qwen4_planar_projection(static_cast<const uint8_t*>(cached), x, out, n_in, n_out, m, q);
                else
                    b60_mtp_q8_multi_soa_probe(cached, x, out, n_in, n_out, m, stream);
#else
        if (ncols <= 8) {
            if(const void* cached=b60_cached_mtp_q8_weight(weights,n_out,n_in,ncols,device)){
                b60_mtp_q8_multi_soa_probe(cached,x_q8_1,y,n_in,n_out,ncols,stream);return;
            }
        } else if (const void* cached=b60_cached_mtp_q8_weight(weights,n_out,n_in,8,device)) {
            if (b60_mtp_q8_wide_soa_probe(cached, x_q8_1, y, n_in, n_out, ncols, stream)) return;
            const size_t x_col_bytes = (size_t) (n_in / 32) * sizeof(Q81Block);
            for (int c0 = 0; c0 < ncols; c0 += 8) {
                const int m = std::min(8, ncols - c0);
                b60_mtp_q8_multi_soa_probe(cached, static_cast<const uint8_t*>(x_q8_1) + (size_t) c0 * x_col_bytes,
                                           y + (size_t) c0 * (size_t) n_out, n_in, n_out, m, stream);
#endif
            }
            return;
        }
    }
    if (q8_packed_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;   // STRATA_Q8_PACKED=1 tensors
    if (try_wide32<Wide32Q8>(weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    small_mmvq<Q80Block, 8>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q8_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    if (b60_has_mtp_q8_cache(weights)) {
        native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
        native_q8_0_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
        return;
    }
    small_f32<Q80Block, 8>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_iq4_nl_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    if (try_wide32<Wide32IQ4NL>(weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    small_mmvq<IQ4NLBlock, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_iq4_nl_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<IQ4NLBlock, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

bool native_mmvq_supported(int ggml_type) noexcept {
    return ggml_type == 2 || ggml_type == 3 || ggml_type == 6 || ggml_type == 7 || ggml_type == 8 ||
           ggml_type == 10 || ggml_type == 11 || ggml_type == 12 || ggml_type == 13 || ggml_type == 14 ||
           ggml_type == 16 || ggml_type == 17 || ggml_type == 18 || ggml_type == 19 || ggml_type == 20 ||
           ggml_type == 21 || ggml_type == 22 || ggml_type == 23 || ggml_type == 29 || ggml_type == 40 ||
           ggml_type == 42 || ggml_type == 144 || ggml_type == 145 || ggml_type == 146 ||
           ggml_type == 147 || ggml_type == 148 || ggml_type == 149;
}

std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out) {
    int block_elems, block_bytes;
    switch (ggml_type) {
    case 2: block_elems = 32; block_bytes = 18; break;
    case 3: block_elems = 32; block_bytes = 20; break;
    case 6: block_elems = 32; block_bytes = 22; break;
    case 7: block_elems = 32; block_bytes = 24; break;
    case 8: block_elems = 32; block_bytes = 34; break;
    case 20: block_elems = 32; block_bytes = 18; break;
    case 10: block_elems = 256; block_bytes = 84; break;
    case 11: block_elems = 256; block_bytes = 110; break;
    case 12: block_elems = 256; block_bytes = 144; break;
    case 13: block_elems = 256; block_bytes = 176; break;
    case 14: block_elems = 256; block_bytes = 210; break;
    case 23: block_elems = 256; block_bytes = 136; break;
    case 40: block_elems = 64; block_bytes = 36; break;
    case 42: block_elems = 64; block_bytes = 18; break;
    case 144: case 145: case 146: case 147: case 148: case 149:
        block_elems = 128; block_bytes = (int) iq_row_bytes(ggml_type, 128); break;
    case 16: case 17: case 18: case 19: case 21: case 22: case 29:
        block_elems = 256; block_bytes = (int) iq_row_bytes(ggml_type, 256); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
    validate_shape(n_in, 1, block_elems);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    const std::size_t row_bytes = std::size_t(n_in / block_elems) * block_bytes;
    if (row_bytes > std::numeric_limits<std::size_t>::max() / std::size_t(n_out)) {
        throw std::length_error("native MMVQ weight byte count overflows size_t");
    }
    return row_bytes * std::size_t(n_out);
}

bool b70_q8_xmx_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);
bool b70_q6k_xmx_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);
bool b70_esimd_q4k_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);
bool b70_esimd_q5k_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);
bool b70_esimd_iq4xs_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);
static int g_b70_xmx_dense_override = -1;
void b70_set_xmx_dense_override(int mode) { g_b70_xmx_dense_override = mode; }

void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                 int n_in, int n_out, int ncols, void* stream) {
    strata::workload_trace::Scope trace("decode.mmvq", stream, ncols, n_out, n_in, n_in, n_out, ggml_type);
    const bool b70_dense_req = g_b70_xmx_dense_override >= 0
                                   ? (g_b70_xmx_dense_override != 0)
                                   : (strata::kqp_b70::enabled(strata::q_of(stream)->get_device()) && [] {
                                         static const bool xmx_dense_on = [] {
                                             const char* e = std::getenv("STRATA_KQP_B70_XMX_DENSE");
                                             return e == nullptr || std::atoi(e) != 0;
                                         }();
                                         return xmx_dense_on;
                                     }());
    if (ncols >= 2 && b70_dense_req) {
        if (ggml_type == 12 && b70_esimd_q4k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;
        if (ggml_type == 13 && b70_esimd_q5k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;
        if (ggml_type == 23 && b70_esimd_iq4xs_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;
    }
    if (ncols >= 4 && b70_dense_req) {
        if (ggml_type == 8) {
            // For B60-cached Q8_0 matrices (already repacked in 16-row SoA), use the faster contiguous block_load
            // SoA XMX path (0-ULP to stock off); for raw uncached Q8_0 matrices use direct ESIMD XMX.
            if (b60_has_mtp_q8_cache(weights)) {
                native_q8_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream);
                return;
            }
            if (b70_q8_xmx_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;
        }
        if (ggml_type == 14 && b70_q6k_xmx_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;
    }
    if (ncols > MAX_NCOLS) {
        const std::size_t x_col_bytes = std::size_t(n_in / Q8K) * sizeof(Q81Block);
        for (int c0 = 0; c0 < ncols; c0 += MAX_NCOLS) {
            const int cn = std::min(MAX_NCOLS, ncols - c0);
            native_mmvq(ggml_type, weights,
                        static_cast<const uint8_t*>(x_q8_1) + std::size_t(c0) * x_col_bytes,
                        y + std::size_t(c0) * std::size_t(n_out),
                        n_in, n_out, cn, stream);
        }
        return;
    }
    switch (ggml_type) {
    case 2: native_q4_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 6: native_q5_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 3: case 7: iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 8: native_q8_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 20: native_iq4_nl_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 11: native_q3_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 12: native_q4_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 13: native_q5_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 14: native_q6_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 23: native_iq4_xs_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 40: iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 42: native_q2_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 10: case 16: case 17: case 18: case 19: case 21: case 22: case 29:
    case 144: case 145: case 146: case 147: case 148: case 149:
        iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
}


namespace {
namespace i4e=sycl::ext::intel::esimd;
template<int L>SYCL_ESIMD_FUNCTION inline i4e::simd<uint32_t,L> iq4_e_lookup(i4e::simd<uint32_t,L> q){
    constexpr uint32_t table[]={0x81818181u,0x98989898u,0xadadadadu,0xbfbfbfbfu,
        0xcfcfcfcfu,0xddddddddu,0xeaeaeaeau,0xf6f6f6f6u,
        0x01010101u,0x0d0d0d0du,0x19191919u,0x26262626u,
        0x35353535u,0x45454545u,0x59595959u,0x71717171u};
    constexpr auto select=(i4e::bfn_t::x&~i4e::bfn_t::z)|(i4e::bfn_t::y&i4e::bfn_t::z);
    i4e::simd<uint32_t,L> mask[4],a[8],b[4],c[2];
#pragma unroll
    for(int i=0;i<4;++i){i4e::simd<uint32_t,L> bit=(q>>i)&0x01010101u;mask[i]=(bit<<8)-bit;}
#pragma unroll
    for(int i=0;i<8;++i)a[i]=i4e::bfn<select>(i4e::simd<uint32_t,L>(table[2*i]),i4e::simd<uint32_t,L>(table[2*i+1]),mask[0]);
#pragma unroll
    for(int i=0;i<4;++i)b[i]=i4e::bfn<select>(a[2*i],a[2*i+1],mask[1]);
#pragma unroll
    for(int i=0;i<2;++i)c[i]=i4e::bfn<select>(b[2*i],b[2*i+1],mask[2]);
    return i4e::bfn<select>(c[0],c[1],mask[3]);
}
template<int NT,int KB>class IQ4EsimdT4;
template<int NT,int KB>
void iq4_e_launch(const uint8_t* weights,const Q81Block* acts,float* y,int N,sycl::queue* q){
    constexpr int NR=16,XB=KB*8,RB=KB*136;
    q->parallel_for<IQ4EsimdT4<NT,KB>>(sycl::nd_range<1>(size_t((N+15)/16)*16,16),
        [=](sycl::nd_item<1> it)[[intel::sycl_explicit_simd]]{
            i4e::slm_init<32*NT*16*4>();
            const int sid=it.get_local_linear_id(),base=it.get_group_linear_id()*16;
            i4e::simd<uint32_t,16> row(base,1);auto valid=row<uint32_t(N);
            for(int virtual_id=sid;virtual_id<32;virtual_id+=16){
            i4e::simd<float,16> acc[NT];
#pragma unroll
            for(int mr=0;mr<NT;++mr)acc[mr]=0.f;
            for(int seg=virtual_id;seg<XB;seg+=32){
                const int block=seg/8,part=seg%8;
                auto packed=i4e::load_2d<uint32_t,4,16,1,true,false>(reinterpret_cast<const uint32_t*>(weights),
                    RB-1,N-1,RB-1,block*34+2+part*4,base);
                auto header=i4e::load_2d<uint32_t,2,16,1,true,false>(reinterpret_cast<const uint32_t*>(weights),
                    RB-1,N-1,RB-1,block*34,base);
                i4e::simd<uint32_t,16> dh=header.template select<16,1>(0),sl=header.template select<16,1>(16);
                i4e::simd<uint16_t,16> bits=dh&0xffffu;
                i4e::simd<float,16> d=bits.template bit_cast_view<sycl::half>().read();
                i4e::simd<uint32_t,16> ls=((sl>>(4*part))&15u)|(((dh>>(16+2*part))&3u)<<4);
                i4e::simd<int32_t,16> scale=ls;scale-=32;
                i4e::simd<float,16> fscale=scale;const i4e::simd<float,16> dw=d*fscale;
                const auto lo=iq4_e_lookup<64>(packed&0x0f0f0f0fu);
                const auto hi=iq4_e_lookup<64>((packed>>4)&0x0f0f0f0fu);
                i4e::simd<uint32_t,128> words;
                words.template select<64,1>(0)=lo;words.template select<64,1>(64)=hi;
                i4e::simd<int8_t,512> B=words.template bit_cast_view<int8_t>();
                auto a_words=i4e::load_2d<uint32_t,8,NT,1,false,false>(reinterpret_cast<const uint32_t*>(acts),
                    XB*36-1,NT-1,XB*36-1,seg*9+1,0);
                i4e::simd<int8_t,NT*32> A=a_words.template bit_cast_view<int8_t>();
                i4e::simd<int32_t,NT*16> zero=0;
                auto C=i4e::xmx::dpas<8,NT,int32_t>(zero,B,A);
#pragma unroll
                for(int mr=0;mr<NT;++mr){
                    i4e::simd<uint16_t,1> dbits=reinterpret_cast<const uint16_t*>(acts)[(mr*XB+seg)*18];
                    i4e::simd<float,1> dvalue=dbits.template bit_cast_view<sycl::half>().read();
                    const float ds=dvalue[0];
                    i4e::simd<int32_t,16> ci=C.template select<16,1>(mr*16);
                    i4e::simd<float,16> dot=ci;const i4e::simd<float,16> factor=dw*ds;
                    i4e::simd<float,16> term=factor*dot;
                    // Keep the multiply rounded before the independent chain add.
                    term.merge(0.f,!valid);
                    const i4e::simd<float,16> next=acc[mr]+term;acc[mr].merge(next,valid);
                }
            }
#pragma unroll
            for(int mr=0;mr<NT;++mr)i4e::slm_block_store<float,16>(virtual_id*NT*64+mr*64,acc[mr]);
            }
            i4e::barrier();
            if(sid<NT){
                i4e::simd<float,16> p[16];
#pragma unroll
                for(int v=0;v<16;++v)p[v]=i4e::slm_block_load<float,16>(v*NT*64+sid*64)+
                                             i4e::slm_block_load<float,16>((v+16)*NT*64+sid*64);
#pragma unroll
                for(int off=8;off;off/=2){
#pragma unroll
                    for(int v=0;v<off;++v)p[v]+=p[v+off];
                }
                i4e::simd<uint32_t,16> offsets=(row+uint32_t(sid)*uint32_t(N))*4u;
                i4e::scatter<float,16>(y,offsets,p[0],valid);
            }
        });
}
template<int KB>void iq4_e_T(int T,const uint8_t* w,const Q81Block* x,float* y,int N,sycl::queue* q){
    switch(T){
#define GO(t) case t:iq4_e_launch<t,KB>(w,x,y,N,q);break
        GO(1);GO(2);GO(3);GO(4);GO(5);GO(6);GO(7);GO(8);
#undef GO
    }
}
} // anonymous namespace
static void launch_iq4_esimd_t4(int mode,const void* w,const void* x,float* y,int K,int N,int T,void* stream){
    if(mode==0){native_mmvq(23,w,x,y,K,N,T,stream);return;}
    if(mode!=1||!w||!x||!y||!stream||N<1||T<1||T>8||(K!=2560&&K!=6144))
        throw std::invalid_argument("IQ4 ESIMD shape");
    if(T!=4){native_mmvq(23,w,x,y,K,N,T,stream);return;}
    if((reinterpret_cast<uintptr_t>(w)&63)||(reinterpret_cast<uintptr_t>(x)&63)){
        native_mmvq(23,w,x,y,K,N,T,stream);return;
    }
    if(K==2560)iq4_e_T<10>(T,static_cast<const uint8_t*>(w),static_cast<const Q81Block*>(x),y,N,strata::q_of(stream));
    else iq4_e_T<24>(T,static_cast<const uint8_t*>(w),static_cast<const Q81Block*>(x),y,N,strata::q_of(stream));
}

namespace {

// Use the raw IQ4_XS weight layout. Each of the 16 workers contributes
// two adjacent leaves to each token. A contiguous token plane lets its
// reducer read 128 floats at once, in the original 32-way sum order.
template<int NT>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void fn_iq4_reduce(
        const i4e::simd<float,16> (&acc)[2][NT], int sid, float* y, int n,
        i4e::simd<uint32_t,16> rows, i4e::simd_mask<16> valid) {
#pragma unroll
    for (int mr = 0; mr < NT; ++mr) {
        i4e::simd<float,32> pair;
        pair.select<16,1>(0) = acc[0][mr];
        pair.select<16,1>(16) = acc[1][mr];
        i4e::slm_block_store<float,32>((mr * 16 + sid) * 128, pair);
    }
    i4e::barrier();
    if (sid >= NT) return;
    const int base = sid * 512;
    i4e::simd<float,256> p;
#pragma unroll
    for (int i = 0; i < 256; i += 128) {
        auto half = i4e::slm_block_load<float,128>((base + i) * 4);
        half += i4e::slm_block_load<float,128>((base + i + 256) * 4);
        p.select<128,1>(i) = half;
    }
    i4e::simd<float,128> p8 = p.select<128,1>(0) + p.select<128,1>(128);
    i4e::simd<float,64> p4 = p8.select<64,1>(0) + p8.select<64,1>(64);
    i4e::simd<float,32> p2 = p4.select<32,1>(0) + p4.select<32,1>(32);
    i4e::simd<float,16> sum = p2.select<16,1>(0) + p2.select<16,1>(16);
    i4e::simd<uint32_t,16> offsets = (rows + uint32_t(sid) * uint32_t(n)) * 4u;
    i4e::scatter<float,16>(y, offsets, sum, valid);
}

constexpr bool fn_iq4 = std::string_view(strata::core::kGeometryName) == "flash_next";
bool fn_iq4_device(sycl::queue* q) {
    const auto dev = q->get_device();
    if (strata::intel_gpu_gen(dev) != strata::IntelGpuGen::Battlemage || strata::intel_gpu_xe3(dev)) return false;
    static const bool noted = (std::fprintf(stderr, "strata: Flash-Next IQ4_XS contiguous partial sums (K=2560)\n"), true);
    (void)noted;
    return true;
}

template<int NT,int KB>class IQ4PairAllT;
template<int NT> class FnIQ4PairAllT;
template<int NT,int KB, bool Contiguous>
void iq4_pair_all_t_launch(const uint8_t* weights,const Q81Block* acts,float* y,int N,sycl::queue* q){
    constexpr int NR=16,XB=KB*8,RB=KB*136;
    using Tag = std::conditional_t<Contiguous, FnIQ4PairAllT<NT>, IQ4PairAllT<NT,KB>>;
    q->parallel_for<Tag>(sycl::nd_range<1>(size_t((N+15)/16)*16,16),
        [=](sycl::nd_item<1> it)[[intel::sycl_explicit_simd]]{
            i4e::slm_init<32*NT*16*4>();
            const int sid=it.get_local_linear_id(),base=it.get_group_linear_id()*16;
            i4e::simd<uint32_t,16> row(base,1);auto valid=row<uint32_t(N);
            i4e::simd<float,16> acc[2][NT];
#pragma unroll
            for(int p=0;p<2;++p){
#pragma unroll
                for(int mr=0;mr<NT;++mr)acc[p][mr]=0.f;
            }
            for(int block=sid/4;block<KB;block+=4){
                auto header=i4e::load_2d<uint32_t,2,16,1,true,false>(reinterpret_cast<const uint32_t*>(weights),
                    RB-1,N-1,RB-1,block*34,base);
                i4e::simd<uint32_t,16> dh=header.template select<16,1>(0),sl=header.template select<16,1>(16);
                i4e::simd<uint16_t,16> bits=dh&0xffffu;
                i4e::simd<float,16> d=bits.template bit_cast_view<sycl::half>().read();
                {const int quarter=sid%4;
                    auto packed8=i4e::load_2d<uint32_t,8,16,1,true,false>(reinterpret_cast<const uint32_t*>(weights),
                        RB-1,N-1,RB-1,block*34+2+quarter*8,base);
#pragma unroll
                    for(int half=0;half<2;++half){
                        const int part=quarter*2+half,seg=block*8+part;
                        i4e::simd<uint32_t,64> packed=packed8.template select<64,1>(half*64);
                        i4e::simd<uint32_t,16> ls=((sl>>(4*part))&15u)|(((dh>>(16+2*part))&3u)<<4);
                        i4e::simd<int32_t,16> scale=ls;scale-=32;
                        i4e::simd<float,16> fscale=scale;const i4e::simd<float,16> dw=d*fscale;
                        const auto lo=iq4_e_lookup<64>(packed&0x0f0f0f0fu);
                        const auto hi=iq4_e_lookup<64>((packed>>4)&0x0f0f0f0fu);
                        i4e::simd<uint32_t,128> words;
                        words.template select<64,1>(0)=lo;words.template select<64,1>(64)=hi;
                        i4e::simd<int8_t,512> B=words.template bit_cast_view<int8_t>();
                        auto a_words=i4e::load_2d<uint32_t,8,NT,1,false,false>(reinterpret_cast<const uint32_t*>(acts),
                            XB*36-1,NT-1,XB*36-1,seg*9+1,0);
                        i4e::simd<int8_t,NT*32> A=a_words.template bit_cast_view<int8_t>();
                        i4e::simd<int32_t,NT*16> zero=0;
                        auto C=i4e::xmx::dpas<8,NT,int32_t>(zero,B,A);
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            i4e::simd<uint16_t,1> dbits=reinterpret_cast<const uint16_t*>(acts)[(mr*XB+seg)*18];
                            i4e::simd<float,1> dvalue=dbits.template bit_cast_view<sycl::half>().read();
                            const float ds=dvalue[0];
                            i4e::simd<int32_t,16> ci=C.template select<16,1>(mr*16);
                            i4e::simd<float,16> dot=ci;const i4e::simd<float,16> factor=dw*ds;
                            i4e::simd<float,16> term=factor*dot;
                            term.merge(0.f,!valid);
                            const i4e::simd<float,16> next=acc[half][mr]+term;acc[half][mr].merge(next,valid);
                        }
                    }
                }
            }
            if constexpr (Contiguous) {
                fn_iq4_reduce<NT>(acc, sid, y, N, row, valid);
                return;
            }
#pragma unroll
            for(int part=0;part<2;++part){
#pragma unroll
                for(int mr=0;mr<NT;++mr)i4e::slm_block_store<float,16>((sid*2+part)*NT*64+mr*64,acc[part][mr]);
            }
            i4e::barrier();
            if(sid<NT){
            i4e::simd<float,16> p[16];
#pragma unroll
            for(int v=0;v<16;++v)p[v]=i4e::slm_block_load<float,16>(v*NT*64+sid*64)+
                i4e::slm_block_load<float,16>((v+16)*NT*64+sid*64);
#pragma unroll
            for(int off=8;off;off/=2){
#pragma unroll
                for(int v=0;v<off;++v)p[v]+=p[v+off];
            }
            i4e::simd<uint32_t,16> offsets=(row+uint32_t(sid)*uint32_t(N))*4u;
            i4e::scatter<float,16>(y,offsets,p[0],valid);
            }
        });
}
template<int KB, bool Contiguous = false>
void iq4_pair_all_t_dispatch(int T,const uint8_t* w,const Q81Block* x,float* y,int N,sycl::queue* q){
    switch(T){
    case 1:iq4_pair_all_t_launch<1,KB,Contiguous>(w,x,y,N,q);break;
    case 2:iq4_pair_all_t_launch<2,KB,Contiguous>(w,x,y,N,q);break;
    case 3:iq4_pair_all_t_launch<3,KB,Contiguous>(w,x,y,N,q);break;
    case 4:iq4_pair_all_t_launch<4,KB,Contiguous>(w,x,y,N,q);break;
    }
}
}

void launch_iq4_pair_reuse(int mode,const void* w,const void* x,float* y,int K,int N,int T,void* stream){
    if(mode==0||T<1||T>4){native_mmvq(23,w,x,y,K,N,T,stream);return;}
    if(mode!=1||!w||!x||!y||!stream||N<1||(K!=2560&&K!=6144)||
       (reinterpret_cast<uintptr_t>(w)&63)||(reinterpret_cast<uintptr_t>(x)&63))
        throw std::invalid_argument("IQ4 pair reuse arguments");
    auto* q = strata::q_of(stream);
    const auto* weights = static_cast<const uint8_t*>(w);
    const auto* acts = static_cast<const Q81Block*>(x);
    if constexpr (fn_iq4) {
        if (K == 2560 && fn_iq4_device(q)) {
            iq4_pair_all_t_dispatch<10, true>(T, weights, acts, y, N, q);
            launch_check();
            return;
        }
    }
    if (K == 2560) iq4_pair_all_t_dispatch<10>(T, weights, acts, y, N, q);
    else iq4_pair_all_t_dispatch<24>(T, weights, acts, y, N, q);
    launch_check();
}
namespace {
template<int NT,int KB>class IQ4Q8Split;
template<int NT> class FnIQ4Q8Split;
template<int NT,int KB, bool Contiguous>
void iq4_q8_split_launch(const uint8_t* weights,const Q81Block* acts,float* y,int N,sycl::queue* q){
    constexpr int NR=16,XB=KB*8,RB=KB*136;
    using Tag = std::conditional_t<Contiguous, FnIQ4Q8Split<NT>, IQ4Q8Split<NT,KB>>;
    q->parallel_for<Tag>(sycl::nd_range<1>(size_t((N+15)/16)*16,16),
        [=](sycl::nd_item<1> it)[[intel::sycl_explicit_simd]]{
            i4e::slm_init<32*NT*16*4>();
            const int sid=it.get_local_linear_id(),base=it.get_group_linear_id()*16;
            i4e::simd<uint32_t,16> row(base,1);auto valid=row<uint32_t(N);
            i4e::simd<float,16> acc[2][NT];
#pragma unroll
            for(int p=0;p<2;++p){
#pragma unroll
                for(int mr=0;mr<NT;++mr)acc[p][mr]=0.f;
            }
            for(int block=sid/4;block<KB;block+=4){
                auto header=i4e::load_2d<uint32_t,2,16,1,true,false>(reinterpret_cast<const uint32_t*>(weights),
                    RB-1,N-1,RB-1,block*34,base);
                i4e::simd<uint32_t,16> dh=header.template select<16,1>(0),sl=header.template select<16,1>(16);
                i4e::simd<uint16_t,16> bits=dh&0xffffu;
                i4e::simd<float,16> d=bits.template bit_cast_view<sycl::half>().read();
                {const int quarter=sid%4;
                    const int first_segment=block*8+quarter*2;
                    auto aq=i4e::load_2d<uint32_t,16,NT,1,false,false>(reinterpret_cast<const uint32_t*>(acts),
                        XB*36-1,NT-1,XB*36-1,first_segment*9,0);
                    auto tail=i4e::load_2d<uint32_t,2,NT,1,false,false>(reinterpret_cast<const uint32_t*>(acts),
                        XB*36-1,NT-1,XB*36-1,first_segment*9+16,0);
                    constexpr int AP=decltype(aq)::length/NT,TP=decltype(tail)::length/NT;
                    static_assert(AP==16 && TP==2);
                    auto packed8=i4e::load_2d<uint32_t,8,16,1,true,false>(reinterpret_cast<const uint32_t*>(weights),
                        RB-1,N-1,RB-1,block*34+2+quarter*8,base);
#pragma unroll
                    for(int half=0;half<2;++half){
                        const int part=quarter*2+half,seg=block*8+part;
                        i4e::simd<uint32_t,64> packed=packed8.template select<64,1>(half*64);
                        i4e::simd<uint32_t,16> ls=((sl>>(4*part))&15u)|(((dh>>(16+2*part))&3u)<<4);
                        i4e::simd<int32_t,16> scale=ls;scale-=32;
                        i4e::simd<float,16> fscale=scale;const i4e::simd<float,16> dw=d*fscale;
                        const auto lo=iq4_e_lookup<64>(packed&0x0f0f0f0fu);
                        const auto hi=iq4_e_lookup<64>((packed>>4)&0x0f0f0f0fu);
                        i4e::simd<uint32_t,128> words;
                        words.template select<64,1>(0)=lo;words.template select<64,1>(64)=hi;
                        i4e::simd<int8_t,512> B=words.template bit_cast_view<int8_t>();
                        i4e::simd<uint32_t,NT*8> a_words;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            if(half==0)a_words.template select<8,1>(mr*8)=aq.template select<8,1>(mr*AP+1);
                            else{
                                a_words.template select<6,1>(mr*8)=aq.template select<6,1>(mr*AP+10);
                                a_words.template select<2,1>(mr*8+6)=tail.template select<2,1>(mr*TP);
                            }
                        }
                        i4e::simd<int8_t,NT*32> A=a_words.template bit_cast_view<int8_t>();
                        i4e::simd<int32_t,NT*16> zero=0;
                        auto C=i4e::xmx::dpas<8,NT,int32_t>(zero,B,A);
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            i4e::simd<uint32_t,1> dhdr=half==0?aq.template select<1,1>(mr*AP).read():aq.template select<1,1>(mr*AP+9).read();
                            i4e::simd<uint16_t,1> dbits=dhdr&0xffffu;
                            i4e::simd<float,1> dvalue=dbits.template bit_cast_view<sycl::half>().read();
                            const float ds=dvalue[0];
                            i4e::simd<int32_t,16> ci=C.template select<16,1>(mr*16);
                            i4e::simd<float,16> dot=ci;const i4e::simd<float,16> factor=dw*ds;
                            i4e::simd<float,16> term=factor*dot;
                            term.merge(0.f,!valid);
                            const i4e::simd<float,16> next=acc[half][mr]+term;acc[half][mr].merge(next,valid);
                        }
                    }
                }
            }
            if constexpr (Contiguous) {
                fn_iq4_reduce<NT>(acc, sid, y, N, row, valid);
                return;
            }
#pragma unroll
            for(int part=0;part<2;++part){
#pragma unroll
                for(int mr=0;mr<NT;++mr)i4e::slm_block_store<float,16>((sid*2+part)*NT*64+mr*64,acc[part][mr]);
            }
            i4e::barrier();
            if(sid<NT){
            i4e::simd<float,16> p[16];
#pragma unroll
            for(int v=0;v<16;++v)p[v]=i4e::slm_block_load<float,16>(v*NT*64+sid*64)+
                i4e::slm_block_load<float,16>((v+16)*NT*64+sid*64);
#pragma unroll
            for(int off=8;off;off/=2){
#pragma unroll
                for(int v=0;v<off;++v)p[v]+=p[v+off];
            }
            i4e::simd<uint32_t,16> offsets=(row+uint32_t(sid)*uint32_t(N))*4u;
            i4e::scatter<float,16>(y,offsets,p[0],valid);
            }
        });
}
SYCL_ESIMD_FUNCTION ESIMD_INLINE i4e::simd<uint32_t,128> iq4_soa_payload_load64(const uint8_t* p){
 auto words=i4e::block_load<uint64_t,64>(reinterpret_cast<const uint64_t*>(p));
 return words.template bit_cast_view<uint32_t>().read();
}
template<int NT,int KB>class IQ4SoASplit;
template<int NT,int KB>
void iq4_soa_split_launch(const uint8_t* weights,const Q81Block* acts,float* y,int N,sycl::queue* q){
    constexpr int NR=16,XB=KB*8,RB=KB*136;
    q->parallel_for<IQ4SoASplit<NT,KB>>(sycl::nd_range<1>(size_t((N+15)/16)*16,16),
        [=](sycl::nd_item<1> it)[[intel::sycl_explicit_simd]]{
            i4e::slm_init<32*NT*16*4>();
            const int sid=it.get_local_linear_id(),base=it.get_group_linear_id()*16;
            i4e::simd<uint32_t,16> row(base,1);auto valid=row<uint32_t(N);
            i4e::simd<float,16> acc[2][NT];
#pragma unroll
            for(int p=0;p<2;++p){
#pragma unroll
                for(int mr=0;mr<NT;++mr)acc[p][mr]=0.f;
            }
            for(int block=sid/4;block<KB;block+=4){
                const size_t packed_offset=(NT==1 && KB==10 && base+16>N)?0:size_t(base)*RB+block*16*136;
                const uint8_t* packed_block=weights+packed_offset;
                i4e::simd<uint32_t,32> header;
                if constexpr(NT==1 && KB==10){
                    if(base+16>N)header=i4e::load_2d<uint32_t,2,16,1,true,false>(reinterpret_cast<const uint32_t*>(weights),RB-1,N-1,RB-1,block*34,base);
                    else header=i4e::block_load<uint32_t,32>(reinterpret_cast<const uint32_t*>(packed_block));
                }else header=i4e::block_load<uint32_t,32>(reinterpret_cast<const uint32_t*>(packed_block));
                i4e::simd<uint32_t,16> dh=header.template select<16,1>(0),sl=header.template select<16,1>(16);
                i4e::simd<uint16_t,16> bits=dh&0xffffu;
                i4e::simd<float,16> d=bits.template bit_cast_view<sycl::half>().read();
                {const int quarter=sid%4;
                    const int first_segment=block*8+quarter*2;
                    auto aq=i4e::load_2d<uint32_t,16,NT,1,false,false>(reinterpret_cast<const uint32_t*>(acts),
                        XB*36-1,NT-1,XB*36-1,first_segment*9,0);
                    auto tail=i4e::load_2d<uint32_t,2,NT,1,false,false>(reinterpret_cast<const uint32_t*>(acts),
                        XB*36-1,NT-1,XB*36-1,first_segment*9+16,0);
                    constexpr int AP=decltype(aq)::length/NT,TP=decltype(tail)::length/NT;
                    static_assert(AP==16 && TP==2);
                    i4e::simd<uint32_t,128> packed8;
                    if constexpr(NT==1 && KB==10){
                        if(base+16>N)packed8=i4e::load_2d<uint32_t,8,16,1,true,false>(reinterpret_cast<const uint32_t*>(weights),RB-1,N-1,RB-1,block*34+2+quarter*8,base);
                        else packed8=iq4_soa_payload_load64(packed_block+128+quarter*512);
                    }else packed8=iq4_soa_payload_load64(packed_block+128+quarter*512);
#pragma unroll
                    for(int half=0;half<2;++half){
                        const int part=quarter*2+half,seg=block*8+part;
                        i4e::simd<uint32_t,64> packed=packed8.template select<64,1>(half*64);
                        i4e::simd<uint32_t,16> ls=((sl>>(4*part))&15u)|(((dh>>(16+2*part))&3u)<<4);
                        i4e::simd<int32_t,16> scale=ls;scale-=32;
                        i4e::simd<float,16> fscale=scale;const i4e::simd<float,16> dw=d*fscale;
                        const auto lo=iq4_e_lookup<64>(packed&0x0f0f0f0fu);
                        const auto hi=iq4_e_lookup<64>((packed>>4)&0x0f0f0f0fu);
                        i4e::simd<uint32_t,128> words;
                        words.template select<64,1>(0)=lo;words.template select<64,1>(64)=hi;
                        i4e::simd<int8_t,512> B=words.template bit_cast_view<int8_t>();
                        i4e::simd<uint32_t,NT*8> a_words;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            if(half==0)a_words.template select<8,1>(mr*8)=aq.template select<8,1>(mr*AP+1);
                            else{
                                a_words.template select<6,1>(mr*8)=aq.template select<6,1>(mr*AP+10);
                                a_words.template select<2,1>(mr*8+6)=tail.template select<2,1>(mr*TP);
                            }
                        }
                        i4e::simd<int8_t,NT*32> A=a_words.template bit_cast_view<int8_t>();
                        i4e::simd<int32_t,NT*16> zero=0;
                        auto C=i4e::xmx::dpas<8,NT,int32_t>(zero,B,A);
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            i4e::simd<uint32_t,1> dhdr=half==0?aq.template select<1,1>(mr*AP).read():aq.template select<1,1>(mr*AP+9).read();
                            i4e::simd<uint16_t,1> dbits=dhdr&0xffffu;
                            i4e::simd<float,1> dvalue=dbits.template bit_cast_view<sycl::half>().read();
                            const float ds=dvalue[0];
                            i4e::simd<int32_t,16> ci=C.template select<16,1>(mr*16);
                            i4e::simd<float,16> dot=ci;const i4e::simd<float,16> factor=dw*ds;
                            i4e::simd<float,16> term=factor*dot;
                            term.merge(0.f,!valid);
                            const i4e::simd<float,16> next=acc[half][mr]+term;acc[half][mr].merge(next,valid);
                        }
                    }
                }
            }
#pragma unroll
            for(int part=0;part<2;++part){
#pragma unroll
                for(int mr=0;mr<NT;++mr)i4e::slm_block_store<float,16>((sid*2+part)*NT*64+mr*64,acc[part][mr]);
            }
            i4e::barrier();
            if(sid<NT){
            i4e::simd<float,16> p[16];
#pragma unroll
            for(int v=0;v<16;++v)p[v]=i4e::slm_block_load<float,16>(v*NT*64+sid*64)+
                i4e::slm_block_load<float,16>((v+16)*NT*64+sid*64);
#pragma unroll
            for(int off=8;off;off/=2){
#pragma unroll
                for(int v=0;v<off;++v)p[v]+=p[v+off];
            }
            i4e::simd<uint32_t,16> offsets=(row+uint32_t(sid)*uint32_t(N))*4u;
            i4e::scatter<float,16>(y,offsets,p[0],valid);
            }
        });
}

template<int KB, bool Contiguous = false>
void iq4_q8_split_dispatch(int T,const uint8_t* w,const Q81Block* x,float* y,int N,sycl::queue* q){
    switch(T){
    case 1:iq4_q8_split_launch<1,KB,Contiguous>(w,x,y,N,q);break;
    case 2:iq4_q8_split_launch<2,KB,Contiguous>(w,x,y,N,q);break;
    case 3:iq4_q8_split_launch<3,KB,Contiguous>(w,x,y,N,q);break;
    case 4:iq4_q8_split_launch<4,KB,Contiguous>(w,x,y,N,q);break;
    }
}
}

void launch_iq4_q8_split(int mode,const void* w,const void* x,float* y,int K,int N,int T,void* stream){
    if(mode!=1||!w||!x||!y||!stream||N<1||T<1||T>4||(K!=2560&&K!=6144))throw std::invalid_argument("IQ4 split normal route");
    auto* q = strata::q_of(stream);
    const auto* weights = static_cast<const uint8_t*>(w);
    const auto* acts = static_cast<const Q81Block*>(x);
    if constexpr (fn_iq4) {
        if (K == 2560 && fn_iq4_device(q)) {
            iq4_q8_split_dispatch<10, true>(T, weights, acts, y, N, q);
            launch_check();
            return;
        }
    }
    if (K == 2560) iq4_q8_split_dispatch<10>(T, weights, acts, y, N, q);
    else iq4_q8_split_dispatch<24>(T, weights, acts, y, N, q);
    launch_check();
}


namespace {
template<int NT,int KB>class IQ4SoAPairAllT;
template<int NT,int KB>
void iq4_soa_pair_all_t_launch(const uint8_t* weights,const Q81Block* acts,float* y,int N,sycl::queue* q){
    constexpr int NR=16,XB=KB*8,RB=KB*136;
    q->parallel_for<IQ4SoAPairAllT<NT,KB>>(sycl::nd_range<1>(size_t((N+15)/16)*16,16),
        [=](sycl::nd_item<1> it)[[intel::sycl_explicit_simd]]{
            i4e::slm_init<32*NT*16*4>();
            const int sid=it.get_local_linear_id(),base=it.get_group_linear_id()*16;
            i4e::simd<uint32_t,16> row(base,1);auto valid=row<uint32_t(N);
            i4e::simd<float,16> acc[2][NT];
#pragma unroll
            for(int p=0;p<2;++p){
#pragma unroll
                for(int mr=0;mr<NT;++mr)acc[p][mr]=0.f;
            }
            for(int block=sid/4;block<KB;block+=4){
                const uint8_t* packed_block=weights+size_t(base)*RB+block*16*136;
                auto header=i4e::block_load<uint32_t,32>(reinterpret_cast<const uint32_t*>(packed_block));
                i4e::simd<uint32_t,16> dh=header.template select<16,1>(0),sl=header.template select<16,1>(16);
                i4e::simd<uint16_t,16> bits=dh&0xffffu;
                i4e::simd<float,16> d=bits.template bit_cast_view<sycl::half>().read();
                {const int quarter=sid%4;
                    auto packed8=iq4_soa_payload_load64(packed_block+128+quarter*512);
#pragma unroll
                    for(int half=0;half<2;++half){
                        const int part=quarter*2+half,seg=block*8+part;
                        i4e::simd<uint32_t,64> packed=packed8.template select<64,1>(half*64);
                        i4e::simd<uint32_t,16> ls=((sl>>(4*part))&15u)|(((dh>>(16+2*part))&3u)<<4);
                        i4e::simd<int32_t,16> scale=ls;scale-=32;
                        i4e::simd<float,16> fscale=scale;const i4e::simd<float,16> dw=d*fscale;
                        const auto lo=iq4_e_lookup<64>(packed&0x0f0f0f0fu);
                        const auto hi=iq4_e_lookup<64>((packed>>4)&0x0f0f0f0fu);
                        i4e::simd<uint32_t,128> words;
                        words.template select<64,1>(0)=lo;words.template select<64,1>(64)=hi;
                        i4e::simd<int8_t,512> B=words.template bit_cast_view<int8_t>();
                        auto a_words=i4e::load_2d<uint32_t,8,NT,1,false,false>(reinterpret_cast<const uint32_t*>(acts),
                            XB*36-1,NT-1,XB*36-1,seg*9+1,0);
                        i4e::simd<int8_t,NT*32> A=a_words.template bit_cast_view<int8_t>();
                        i4e::simd<int32_t,NT*16> zero=0;
                        auto C=i4e::xmx::dpas<8,NT,int32_t>(zero,B,A);
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            i4e::simd<uint16_t,1> dbits=reinterpret_cast<const uint16_t*>(acts)[(mr*XB+seg)*18];
                            i4e::simd<float,1> dvalue=dbits.template bit_cast_view<sycl::half>().read();
                            const float ds=dvalue[0];
                            i4e::simd<int32_t,16> ci=C.template select<16,1>(mr*16);
                            i4e::simd<float,16> dot=ci;const i4e::simd<float,16> factor=dw*ds;
                            i4e::simd<float,16> term=factor*dot;
                            term.merge(0.f,!valid);
                            const i4e::simd<float,16> next=acc[half][mr]+term;acc[half][mr].merge(next,valid);
                        }
                    }
                }
            }
#pragma unroll
            for(int part=0;part<2;++part){
#pragma unroll
                for(int mr=0;mr<NT;++mr)i4e::slm_block_store<float,16>((sid*2+part)*NT*64+mr*64,acc[part][mr]);
            }
            i4e::barrier();
            if(sid<NT){
            i4e::simd<float,16> p[16];
#pragma unroll
            for(int v=0;v<16;++v)p[v]=i4e::slm_block_load<float,16>(v*NT*64+sid*64)+
                i4e::slm_block_load<float,16>((v+16)*NT*64+sid*64);
#pragma unroll
            for(int off=8;off;off/=2){
#pragma unroll
                for(int v=0;v<off;++v)p[v]+=p[v+off];
            }
            i4e::simd<uint32_t,16> offsets=(row+uint32_t(sid)*uint32_t(N))*4u;
            i4e::scatter<float,16>(y,offsets,p[0],valid);
            }
        });
}

template<int KB>void iq4_soa_pair_dispatch(int T,const uint8_t*w,const Q81Block*x,float*y,int N,sycl::queue*q){
 switch(T){case 1:iq4_soa_pair_all_t_launch<1,KB>(w,x,y,N,q);break;case 2:iq4_soa_pair_all_t_launch<2,KB>(w,x,y,N,q);break;case 3:iq4_soa_pair_all_t_launch<3,KB>(w,x,y,N,q);break;default:throw std::invalid_argument("SoA PairAllT range");}
}

}
namespace {
// T5/T6 retain the normal WideIQ4Lookup FP expression and subgroup tree.
inline WideIQ4Lookup::W b60_iq4_packed_wide_load(const IQ4XSBlock* weights,int row,int kb,int g,int KB){
 const auto* p=reinterpret_cast<const uint32_t*>(weights)+((size_t(row/16)*KB+kb)*34*16);
 const int lane=row&15;const uint32_t dh=p[lane],sl=p[16+lane];
 const uint32_t v[4]={p[(2+4*g)*16+lane],p[(3+4*g)*16+lane],p[(4+4*g)*16+lane],p[(5+4*g)*16+lane]};
 WideIQ4Lookup::W r;r.sb=g;int lo[4],hi[4];
#pragma unroll
 for(int i=0;i<4;++i){lo[i]=(int)iq4_decode::bit_select(v[i]&0x0f0f0f0f);hi[i]=(int)iq4_decode::bit_select((v[i]>>4)&0x0f0f0f0f);}
 r.lo={lo[0],lo[1],lo[2],lo[3]};r.hi={hi[0],hi[1],hi[2],hi[3]};
 const int ls=((sl>>(4*g))&15)|(((dh>>(16+2*g))&3)<<4);
 const sycl::half d=sycl::bit_cast<sycl::half>(uint16_t(dh));
 r.d=(float)d*(float)(ls-32);return r;
}
template <typename F, int NCOLS>
void b60_iq4_packed_wide_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                             float* __restrict__ y, int n_in, int n_out) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int lane = int(item.get_local_id(2)), warp = int(item.get_local_id(1));
    const int row = int(item.get_group(2)) * WARPS + warp;
    if (row >= n_out) return;
    const int blocks_per_row = n_in / QK, x_stride = n_in / Q8K;
    const int g = lane & 7, sub = lane >> 3;
    const typename F::Block* wr = w + std::size_t(row) * blocks_per_row;
    float acc[NCOLS] = {};
    for (int kbx = sub; kbx < blocks_per_row; kbx += 4) {
        const typename F::W wv = b60_iq4_packed_wide_load(w,row,kbx,g,blocks_per_row);
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) acc[j] += F::apply(wv, x + std::size_t(j) * x_stride + kbx * (QK / Q8K));
    }
    auto sg = item.get_sub_group();
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        float v = acc[j];
#pragma unroll
        for (int o = WARP / 2; o > 0; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
        if (lane == 0) y[std::size_t(j) * n_out + row] = v;
    }
}

template<int T>class B60Iq4PackedWide;
template<int T>void b60_iq4_packed_wide_launch(const void*w,const void*x,float*y,int K,int N,sycl::queue*q){
 const size_t blocks=(N+WARPS-1)/WARPS;
 q->parallel_for<B60Iq4PackedWide<T>>(
  sycl::nd_range<3>(sycl::range(1,1,blocks)*sycl::range(1,WARPS,WARP),sycl::range(1,WARPS,WARP)),
  [=](sycl::nd_item<3>)[[sycl::reqd_sub_group_size(32)]]{b60_iq4_packed_wide_kernel<WideIQ4Lookup,T>((const IQ4XSBlock*)w,(const Q81Block*)x,y,K,N);});
}

}
void b60_iq4_soa_probe(bool candidate,const void* w,const void* x,float* y,int K,int N,int T,void* stream){
 if(!candidate){native_mmvq(23,w,x,y,K,N,T,stream);return;}
 auto*q=strata::q_of(stream);
 if(T==5){b60_iq4_packed_wide_launch<5>(w,x,y,K,N,q);return;}
 if(T==6){b60_iq4_packed_wide_launch<6>(w,x,y,K,N,q);return;}
 if(T>=1&&T<=3&&((K==2560&&N==10240)||(K==6144&&N==2560))){
  if(K==2560)iq4_soa_pair_dispatch<10>(T,(const uint8_t*)w,(const Q81Block*)x,y,N,q);
  else iq4_soa_pair_dispatch<24>(T,(const uint8_t*)w,(const Q81Block*)x,y,N,q);
  return;
 }
 if(K==2560&&N==10240&&T==4)iq4_soa_split_launch<4,10>((const uint8_t*)w,(const Q81Block*)x,y,N,q);
 else if(K==6144&&N==2560&&T==4)iq4_soa_split_launch<4,24>((const uint8_t*)w,(const Q81Block*)x,y,N,q);
 else if(K==2560&&N==106299&&T==1)iq4_soa_split_launch<1,10>((const uint8_t*)w,(const Q81Block*)x,y,N,q);
 else throw std::invalid_argument("IQ4 SoA component shape");
}

namespace {
template<int L> SYCL_ESIMD_FUNCTION inline i4e::simd<uint32_t,L> iq4_int4_coarse(i4e::simd<uint32_t,L> q){
 auto q1=q>>1,q2=q>>2,q3=q>>3;
 auto plus=i4e::bfn<static_cast<i4e::bfn_t>(0x7e)>(q,q1,q2)&~q3&0x11111111u;
 auto minus=i4e::bfn<static_cast<i4e::bfn_t>(0x38)>(q,q1,q2)&q3&0x11111111u;
 return (q+plus-minus)^0x88888888u;
}
template<int L> SYCL_ESIMD_FUNCTION inline i4e::simd<uint32_t,L> iq4_int4_residual(i4e::simd<uint32_t,L> q){
 auto q1=q>>1,q2=q>>2,q3=q>>3;
 i4e::simd<uint32_t,L> result=0;
 {auto lo=i4e::bfn<static_cast<i4e::bfn_t>(61)>(q,q1,q2);
   auto hi=i4e::bfn<static_cast<i4e::bfn_t>(247)>(q,q1,q2);
   result|=(i4e::bfn<static_cast<i4e::bfn_t>(0xca)>(lo,hi,q3)&0x11111111u)<<0;}
 {auto lo=i4e::bfn<static_cast<i4e::bfn_t>(216)>(q,q1,q2);
   auto hi=i4e::bfn<static_cast<i4e::bfn_t>(8)>(q,q1,q2);
   result|=(i4e::bfn<static_cast<i4e::bfn_t>(0xca)>(lo,hi,q3)&0x11111111u)<<1;}
 {auto lo=i4e::bfn<static_cast<i4e::bfn_t>(188)>(q,q1,q2);
   auto hi=i4e::bfn<static_cast<i4e::bfn_t>(58)>(q,q1,q2);
   result|=(i4e::bfn<static_cast<i4e::bfn_t>(0xca)>(lo,hi,q3)&0x11111111u)<<2;}
 {auto lo=i4e::bfn<static_cast<i4e::bfn_t>(126)>(q,q1,q2);
   auto hi=i4e::bfn<static_cast<i4e::bfn_t>(70)>(q,q1,q2);
   result|=(i4e::bfn<static_cast<i4e::bfn_t>(0xca)>(lo,hi,q3)&0x11111111u)<<3;}
 return result;
}
template<int L> SYCL_ESIMD_FUNCTION inline i4e::simd<uint16_t,L*2> iq4_int4_vnni(i4e::simd<uint32_t,L> q){
 // INT4 Src1 packs eight K elements per dword; keep the 16-row dword order.
 // Repacking as four-element halfwords mixed adjacent output rows in source01.
 return q.template bit_cast_view<uint16_t>().read();
}
template<int NT,int KB>class IQ4PairAllTInt4;
template<int NT,int KB>
void iq4_pair_all_t_launch_int4(const uint8_t* weights,const Q81Block* acts,float* y,int N,sycl::queue* q){
    constexpr int NR=16,XB=KB*8,RB=KB*136;
    q->parallel_for<IQ4PairAllTInt4<NT,KB>>(sycl::nd_range<1>(size_t((N+15)/16)*16,16),
        [=](sycl::nd_item<1> it)[[intel::sycl_explicit_simd]]{
            i4e::slm_init<32*NT*16*4>();
            const int sid=it.get_local_linear_id(),base=it.get_group_linear_id()*16;
            i4e::simd<uint32_t,16> row(base,1);auto valid=row<uint32_t(N);
            i4e::simd<float,16> acc[2][NT];
#pragma unroll
            for(int p=0;p<2;++p){
#pragma unroll
                for(int mr=0;mr<NT;++mr)acc[p][mr]=0.f;
            }
            for(int block=sid/4;block<KB;block+=4){
                auto header=i4e::load_2d<uint32_t,2,16,1,true,false>(reinterpret_cast<const uint32_t*>(weights),
                    RB-1,N-1,RB-1,block*34,base);
                i4e::simd<uint32_t,16> dh=header.template select<16,1>(0),sl=header.template select<16,1>(16);
                i4e::simd<uint16_t,16> bits=dh&0xffffu;
                i4e::simd<float,16> d=bits.template bit_cast_view<sycl::half>().read();
                {const int quarter=sid%4;
                    auto packed8=i4e::load_2d<uint32_t,8,16,1,true,false>(reinterpret_cast<const uint32_t*>(weights),
                        RB-1,N-1,RB-1,block*34+2+quarter*8,base);
#pragma unroll
                    for(int half=0;half<2;++half){
                        const int part=quarter*2+half,seg=block*8+part;
                        i4e::simd<uint32_t,64> packed=packed8.template select<64,1>(half*64);
                        i4e::simd<uint32_t,16> ls=((sl>>(4*part))&15u)|(((dh>>(16+2*part))&3u)<<4);
                        i4e::simd<int32_t,16> scale=ls;scale-=32;
                        i4e::simd<float,16> fscale=scale;const i4e::simd<float,16> dw=d*fscale;
                        auto Bc=iq4_int4_vnni<64>(iq4_int4_coarse<64>(packed));
                        auto Br=iq4_int4_vnni<64>(iq4_int4_residual<64>(packed));
                        auto a_words=i4e::load_2d<uint32_t,8,NT,1,false,false>(reinterpret_cast<const uint32_t*>(acts),
                            XB*36-1,NT-1,XB*36-1,seg*9+1,0);
                        i4e::simd<int8_t,NT*32> A=a_words.template bit_cast_view<int8_t>();
                        i4e::simd<int32_t,NT*16> zero=0;
                        i4e::simd<int8_t,NT*32> interleaved;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            interleaved.template select<16,2>(mr*32)=A.template select<16,1>(mr*32);
                            interleaved.template select<16,2>(mr*32+1)=A.template select<16,1>(mr*32+16);
                        }
                        using P=i4e::xmx::dpas_argument_type;
                        auto Cc=i4e::xmx::dpas<8,NT,int32_t,int32_t,uint16_t,int8_t,P::s4,P::s8>(zero,Bc,interleaved);
                        auto Cr=i4e::xmx::dpas<8,NT,int32_t,int32_t,uint16_t,int8_t,P::s4,P::s8>(zero,Br,interleaved);
                        auto C=Cc*16+Cr;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            i4e::simd<uint16_t,1> dbits=reinterpret_cast<const uint16_t*>(acts)[(mr*XB+seg)*18];
                            i4e::simd<float,1> dvalue=dbits.template bit_cast_view<sycl::half>().read();
                            const float ds=dvalue[0];
                            i4e::simd<int32_t,16> ci=C.template select<16,1>(mr*16);
                            i4e::simd<float,16> dot=ci;const i4e::simd<float,16> factor=dw*ds;
                            i4e::simd<float,16> term=factor*dot;
                            term.merge(0.f,!valid);
                            const i4e::simd<float,16> next=acc[half][mr]+term;acc[half][mr].merge(next,valid);
                        }
                    }
                }
            }
#pragma unroll
            for(int part=0;part<2;++part){
#pragma unroll
                for(int mr=0;mr<NT;++mr)i4e::slm_block_store<float,16>((sid*2+part)*NT*64+mr*64,acc[part][mr]);
            }
            i4e::barrier();
            if(sid<NT){
            i4e::simd<float,16> p[16];
#pragma unroll
            for(int v=0;v<16;++v)p[v]=i4e::slm_block_load<float,16>(v*NT*64+sid*64)+
                i4e::slm_block_load<float,16>((v+16)*NT*64+sid*64);
#pragma unroll
            for(int off=8;off;off/=2){
#pragma unroll
                for(int v=0;v<off;++v)p[v]+=p[v+off];
            }
            i4e::simd<uint32_t,16> offsets=(row+uint32_t(sid)*uint32_t(N))*4u;
            i4e::scatter<float,16>(y,offsets,p[0],valid);
            }
        });
}

template<int NT,int KB>class IQ4Q8SplitInt4;
template<int NT,int KB>
void iq4_q8_split_launch_int4(const uint8_t* weights,const Q81Block* acts,float* y,int N,sycl::queue* q){
    constexpr int NR=16,XB=KB*8,RB=KB*136;
    q->parallel_for<IQ4Q8SplitInt4<NT,KB>>(sycl::nd_range<1>(size_t((N+15)/16)*16,16),
        [=](sycl::nd_item<1> it)[[intel::sycl_explicit_simd]]{
            i4e::slm_init<32*NT*16*4>();
            const int sid=it.get_local_linear_id(),base=it.get_group_linear_id()*16;
            i4e::simd<uint32_t,16> row(base,1);auto valid=row<uint32_t(N);
            i4e::simd<float,16> acc[2][NT];
#pragma unroll
            for(int p=0;p<2;++p){
#pragma unroll
                for(int mr=0;mr<NT;++mr)acc[p][mr]=0.f;
            }
            for(int block=sid/4;block<KB;block+=4){
                auto header=i4e::load_2d<uint32_t,2,16,1,true,false>(reinterpret_cast<const uint32_t*>(weights),
                    RB-1,N-1,RB-1,block*34,base);
                i4e::simd<uint32_t,16> dh=header.template select<16,1>(0),sl=header.template select<16,1>(16);
                i4e::simd<uint16_t,16> bits=dh&0xffffu;
                i4e::simd<float,16> d=bits.template bit_cast_view<sycl::half>().read();
                {const int quarter=sid%4;
                    const int first_segment=block*8+quarter*2;
                    auto aq=i4e::load_2d<uint32_t,16,NT,1,false,false>(reinterpret_cast<const uint32_t*>(acts),
                        XB*36-1,NT-1,XB*36-1,first_segment*9,0);
                    auto tail=i4e::load_2d<uint32_t,2,NT,1,false,false>(reinterpret_cast<const uint32_t*>(acts),
                        XB*36-1,NT-1,XB*36-1,first_segment*9+16,0);
                    constexpr int AP=decltype(aq)::length/NT,TP=decltype(tail)::length/NT;
                    static_assert(AP==16 && TP==2);
                    auto packed8=i4e::load_2d<uint32_t,8,16,1,true,false>(reinterpret_cast<const uint32_t*>(weights),
                        RB-1,N-1,RB-1,block*34+2+quarter*8,base);
#pragma unroll
                    for(int half=0;half<2;++half){
                        const int part=quarter*2+half,seg=block*8+part;
                        i4e::simd<uint32_t,64> packed=packed8.template select<64,1>(half*64);
                        i4e::simd<uint32_t,16> ls=((sl>>(4*part))&15u)|(((dh>>(16+2*part))&3u)<<4);
                        i4e::simd<int32_t,16> scale=ls;scale-=32;
                        i4e::simd<float,16> fscale=scale;const i4e::simd<float,16> dw=d*fscale;
                        auto Bc=iq4_int4_vnni<64>(iq4_int4_coarse<64>(packed));
                        auto Br=iq4_int4_vnni<64>(iq4_int4_residual<64>(packed));
                        i4e::simd<uint32_t,NT*8> a_words;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            if(half==0)a_words.template select<8,1>(mr*8)=aq.template select<8,1>(mr*AP+1);
                            else{
                                a_words.template select<6,1>(mr*8)=aq.template select<6,1>(mr*AP+10);
                                a_words.template select<2,1>(mr*8+6)=tail.template select<2,1>(mr*TP);
                            }
                        }
                        i4e::simd<int8_t,NT*32> A=a_words.template bit_cast_view<int8_t>();
                        i4e::simd<int32_t,NT*16> zero=0;
                        i4e::simd<int8_t,NT*32> interleaved;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            interleaved.template select<16,2>(mr*32)=A.template select<16,1>(mr*32);
                            interleaved.template select<16,2>(mr*32+1)=A.template select<16,1>(mr*32+16);
                        }
                        using P=i4e::xmx::dpas_argument_type;
                        auto Cc=i4e::xmx::dpas<8,NT,int32_t,int32_t,uint16_t,int8_t,P::s4,P::s8>(zero,Bc,interleaved);
                        auto Cr=i4e::xmx::dpas<8,NT,int32_t,int32_t,uint16_t,int8_t,P::s4,P::s8>(zero,Br,interleaved);
                        auto C=Cc*16+Cr;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            i4e::simd<uint32_t,1> dhdr=half==0?aq.template select<1,1>(mr*AP).read():aq.template select<1,1>(mr*AP+9).read();
                            i4e::simd<uint16_t,1> dbits=dhdr&0xffffu;
                            i4e::simd<float,1> dvalue=dbits.template bit_cast_view<sycl::half>().read();
                            const float ds=dvalue[0];
                            i4e::simd<int32_t,16> ci=C.template select<16,1>(mr*16);
                            i4e::simd<float,16> dot=ci;const i4e::simd<float,16> factor=dw*ds;
                            i4e::simd<float,16> term=factor*dot;
                            term.merge(0.f,!valid);
                            const i4e::simd<float,16> next=acc[half][mr]+term;acc[half][mr].merge(next,valid);
                        }
                    }
                }
            }
#pragma unroll
            for(int part=0;part<2;++part){
#pragma unroll
                for(int mr=0;mr<NT;++mr)i4e::slm_block_store<float,16>((sid*2+part)*NT*64+mr*64,acc[part][mr]);
            }
            i4e::barrier();
            if(sid<NT){
            i4e::simd<float,16> p[16];
#pragma unroll
            for(int v=0;v<16;++v)p[v]=i4e::slm_block_load<float,16>(v*NT*64+sid*64)+
                i4e::slm_block_load<float,16>((v+16)*NT*64+sid*64);
#pragma unroll
            for(int off=8;off;off/=2){
#pragma unroll
                for(int v=0;v<off;++v)p[v]+=p[v+off];
            }
            i4e::simd<uint32_t,16> offsets=(row+uint32_t(sid)*uint32_t(N))*4u;
            i4e::scatter<float,16>(y,offsets,p[0],valid);
            }
        });
}

template<int NT,int KB>class IQ4SoASplitInt4;
template<int NT,int KB>
void iq4_soa_split_launch_int4(const uint8_t* weights,const Q81Block* acts,float* y,int N,sycl::queue* q){
    constexpr int NR=16,XB=KB*8,RB=KB*136;
    q->parallel_for<IQ4SoASplitInt4<NT,KB>>(sycl::nd_range<1>(size_t((N+15)/16)*16,16),
        [=](sycl::nd_item<1> it)[[intel::sycl_explicit_simd]]{
            i4e::slm_init<32*NT*16*4>();
            const int sid=it.get_local_linear_id(),base=it.get_group_linear_id()*16;
            i4e::simd<uint32_t,16> row(base,1);auto valid=row<uint32_t(N);
            i4e::simd<float,16> acc[2][NT];
#pragma unroll
            for(int p=0;p<2;++p){
#pragma unroll
                for(int mr=0;mr<NT;++mr)acc[p][mr]=0.f;
            }
            for(int block=sid/4;block<KB;block+=4){
                const size_t packed_offset=(NT==1 && KB==10 && base+16>N)?0:size_t(base)*RB+block*16*136;
                const uint8_t* packed_block=weights+packed_offset;
                i4e::simd<uint32_t,32> header;
                if constexpr(NT==1 && KB==10){
                    if(base+16>N)header=i4e::load_2d<uint32_t,2,16,1,true,false>(reinterpret_cast<const uint32_t*>(weights),RB-1,N-1,RB-1,block*34,base);
                    else header=i4e::block_load<uint32_t,32>(reinterpret_cast<const uint32_t*>(packed_block));
                }else header=i4e::block_load<uint32_t,32>(reinterpret_cast<const uint32_t*>(packed_block));
                i4e::simd<uint32_t,16> dh=header.template select<16,1>(0),sl=header.template select<16,1>(16);
                i4e::simd<uint16_t,16> bits=dh&0xffffu;
                i4e::simd<float,16> d=bits.template bit_cast_view<sycl::half>().read();
                {const int quarter=sid%4;
                    const int first_segment=block*8+quarter*2;
                    auto aq=i4e::load_2d<uint32_t,16,NT,1,false,false>(reinterpret_cast<const uint32_t*>(acts),
                        XB*36-1,NT-1,XB*36-1,first_segment*9,0);
                    auto tail=i4e::load_2d<uint32_t,2,NT,1,false,false>(reinterpret_cast<const uint32_t*>(acts),
                        XB*36-1,NT-1,XB*36-1,first_segment*9+16,0);
                    constexpr int AP=decltype(aq)::length/NT,TP=decltype(tail)::length/NT;
                    static_assert(AP==16 && TP==2);
                    i4e::simd<uint32_t,128> packed8;
                    if constexpr(NT==1 && KB==10){
                        if(base+16>N)packed8=i4e::load_2d<uint32_t,8,16,1,true,false>(reinterpret_cast<const uint32_t*>(weights),RB-1,N-1,RB-1,block*34+2+quarter*8,base);
                        else packed8=iq4_soa_payload_load64(packed_block+128+quarter*512);
                    }else packed8=iq4_soa_payload_load64(packed_block+128+quarter*512);
#pragma unroll
                    for(int half=0;half<2;++half){
                        const int part=quarter*2+half,seg=block*8+part;
                        i4e::simd<uint32_t,64> packed=packed8.template select<64,1>(half*64);
                        i4e::simd<uint32_t,16> ls=((sl>>(4*part))&15u)|(((dh>>(16+2*part))&3u)<<4);
                        i4e::simd<int32_t,16> scale=ls;scale-=32;
                        i4e::simd<float,16> fscale=scale;const i4e::simd<float,16> dw=d*fscale;
                        auto Bc=iq4_int4_vnni<64>(iq4_int4_coarse<64>(packed));
                        auto Br=iq4_int4_vnni<64>(iq4_int4_residual<64>(packed));
                        i4e::simd<uint32_t,NT*8> a_words;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            if(half==0)a_words.template select<8,1>(mr*8)=aq.template select<8,1>(mr*AP+1);
                            else{
                                a_words.template select<6,1>(mr*8)=aq.template select<6,1>(mr*AP+10);
                                a_words.template select<2,1>(mr*8+6)=tail.template select<2,1>(mr*TP);
                            }
                        }
                        i4e::simd<int8_t,NT*32> A=a_words.template bit_cast_view<int8_t>();
                        i4e::simd<int32_t,NT*16> zero=0;
                        i4e::simd<int8_t,NT*32> interleaved;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            interleaved.template select<16,2>(mr*32)=A.template select<16,1>(mr*32);
                            interleaved.template select<16,2>(mr*32+1)=A.template select<16,1>(mr*32+16);
                        }
                        using P=i4e::xmx::dpas_argument_type;
                        auto Cc=i4e::xmx::dpas<8,NT,int32_t,int32_t,uint16_t,int8_t,P::s4,P::s8>(zero,Bc,interleaved);
                        auto Cr=i4e::xmx::dpas<8,NT,int32_t,int32_t,uint16_t,int8_t,P::s4,P::s8>(zero,Br,interleaved);
                        auto C=Cc*16+Cr;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            i4e::simd<uint32_t,1> dhdr=half==0?aq.template select<1,1>(mr*AP).read():aq.template select<1,1>(mr*AP+9).read();
                            i4e::simd<uint16_t,1> dbits=dhdr&0xffffu;
                            i4e::simd<float,1> dvalue=dbits.template bit_cast_view<sycl::half>().read();
                            const float ds=dvalue[0];
                            i4e::simd<int32_t,16> ci=C.template select<16,1>(mr*16);
                            i4e::simd<float,16> dot=ci;const i4e::simd<float,16> factor=dw*ds;
                            i4e::simd<float,16> term=factor*dot;
                            term.merge(0.f,!valid);
                            const i4e::simd<float,16> next=acc[half][mr]+term;acc[half][mr].merge(next,valid);
                        }
                    }
                }
            }
#pragma unroll
            for(int part=0;part<2;++part){
#pragma unroll
                for(int mr=0;mr<NT;++mr)i4e::slm_block_store<float,16>((sid*2+part)*NT*64+mr*64,acc[part][mr]);
            }
            i4e::barrier();
            if(sid<NT){
            i4e::simd<float,16> p[16];
#pragma unroll
            for(int v=0;v<16;++v)p[v]=i4e::slm_block_load<float,16>(v*NT*64+sid*64)+
                i4e::slm_block_load<float,16>((v+16)*NT*64+sid*64);
#pragma unroll
            for(int off=8;off;off/=2){
#pragma unroll
                for(int v=0;v<off;++v)p[v]+=p[v+off];
            }
            i4e::simd<uint32_t,16> offsets=(row+uint32_t(sid)*uint32_t(N))*4u;
            i4e::scatter<float,16>(y,offsets,p[0],valid);
            }
        });
}

template<int NT,int KB>class IQ4SoAPairAllTInt4;
template<int NT,int KB>
void iq4_soa_pair_all_t_launch_int4(const uint8_t* weights,const Q81Block* acts,float* y,int N,sycl::queue* q){
    constexpr int NR=16,XB=KB*8,RB=KB*136;
    q->parallel_for<IQ4SoAPairAllTInt4<NT,KB>>(sycl::nd_range<1>(size_t((N+15)/16)*16,16),
        [=](sycl::nd_item<1> it)[[intel::sycl_explicit_simd]]{
            i4e::slm_init<32*NT*16*4>();
            const int sid=it.get_local_linear_id(),base=it.get_group_linear_id()*16;
            i4e::simd<uint32_t,16> row(base,1);auto valid=row<uint32_t(N);
            i4e::simd<float,16> acc[2][NT];
#pragma unroll
            for(int p=0;p<2;++p){
#pragma unroll
                for(int mr=0;mr<NT;++mr)acc[p][mr]=0.f;
            }
            for(int block=sid/4;block<KB;block+=4){
                const uint8_t* packed_block=weights+size_t(base)*RB+block*16*136;
                auto header=i4e::block_load<uint32_t,32>(reinterpret_cast<const uint32_t*>(packed_block));
                i4e::simd<uint32_t,16> dh=header.template select<16,1>(0),sl=header.template select<16,1>(16);
                i4e::simd<uint16_t,16> bits=dh&0xffffu;
                i4e::simd<float,16> d=bits.template bit_cast_view<sycl::half>().read();
                {const int quarter=sid%4;
                    auto packed8=iq4_soa_payload_load64(packed_block+128+quarter*512);
#pragma unroll
                    for(int half=0;half<2;++half){
                        const int part=quarter*2+half,seg=block*8+part;
                        i4e::simd<uint32_t,64> packed=packed8.template select<64,1>(half*64);
                        i4e::simd<uint32_t,16> ls=((sl>>(4*part))&15u)|(((dh>>(16+2*part))&3u)<<4);
                        i4e::simd<int32_t,16> scale=ls;scale-=32;
                        i4e::simd<float,16> fscale=scale;const i4e::simd<float,16> dw=d*fscale;
                        auto Bc=iq4_int4_vnni<64>(iq4_int4_coarse<64>(packed));
                        auto Br=iq4_int4_vnni<64>(iq4_int4_residual<64>(packed));
                        auto a_words=i4e::load_2d<uint32_t,8,NT,1,false,false>(reinterpret_cast<const uint32_t*>(acts),
                            XB*36-1,NT-1,XB*36-1,seg*9+1,0);
                        i4e::simd<int8_t,NT*32> A=a_words.template bit_cast_view<int8_t>();
                        i4e::simd<int32_t,NT*16> zero=0;
                        i4e::simd<int8_t,NT*32> interleaved;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            interleaved.template select<16,2>(mr*32)=A.template select<16,1>(mr*32);
                            interleaved.template select<16,2>(mr*32+1)=A.template select<16,1>(mr*32+16);
                        }
                        using P=i4e::xmx::dpas_argument_type;
                        auto Cc=i4e::xmx::dpas<8,NT,int32_t,int32_t,uint16_t,int8_t,P::s4,P::s8>(zero,Bc,interleaved);
                        auto Cr=i4e::xmx::dpas<8,NT,int32_t,int32_t,uint16_t,int8_t,P::s4,P::s8>(zero,Br,interleaved);
                        auto C=Cc*16+Cr;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            i4e::simd<uint16_t,1> dbits=reinterpret_cast<const uint16_t*>(acts)[(mr*XB+seg)*18];
                            i4e::simd<float,1> dvalue=dbits.template bit_cast_view<sycl::half>().read();
                            const float ds=dvalue[0];
                            i4e::simd<int32_t,16> ci=C.template select<16,1>(mr*16);
                            i4e::simd<float,16> dot=ci;const i4e::simd<float,16> factor=dw*ds;
                            i4e::simd<float,16> term=factor*dot;
                            term.merge(0.f,!valid);
                            const i4e::simd<float,16> next=acc[half][mr]+term;acc[half][mr].merge(next,valid);
                        }
                    }
                }
            }
#pragma unroll
            for(int part=0;part<2;++part){
#pragma unroll
                for(int mr=0;mr<NT;++mr)i4e::slm_block_store<float,16>((sid*2+part)*NT*64+mr*64,acc[part][mr]);
            }
            i4e::barrier();
            if(sid<NT){
            i4e::simd<float,16> p[16];
#pragma unroll
            for(int v=0;v<16;++v)p[v]=i4e::slm_block_load<float,16>(v*NT*64+sid*64)+
                i4e::slm_block_load<float,16>((v+16)*NT*64+sid*64);
#pragma unroll
            for(int off=8;off;off/=2){
#pragma unroll
                for(int v=0;v<off;++v)p[v]+=p[v+off];
            }
            i4e::simd<uint32_t,16> offsets=(row+uint32_t(sid)*uint32_t(N))*4u;
            i4e::scatter<float,16>(y,offsets,p[0],valid);
            }
        });
}

}

void b60_iq4_int4_probe(bool candidate,const void*w,const void*x,float*y,int K,int N,int T,void*stream){
 const bool soa=(K==2560&&N==10240)||(K==6144&&N==2560);
 if(!candidate){
  if(soa)b60_iq4_soa_probe(true,w,x,y,K,N,T,stream);
  else native_mmvq(23,w,x,y,K,N,T,stream);
  return;
 }
 auto*q=strata::q_of(stream);const auto*weights=(const uint8_t*)w;const auto*acts=(const Q81Block*)x;
 if(soa&&T==4){
  if(K==2560)iq4_soa_split_launch_int4<4,10>(weights,acts,y,N,q);
  else iq4_soa_split_launch_int4<4,24>(weights,acts,y,N,q);
 }else if(soa){
#define CALL(TOK) case TOK: if(K==2560)iq4_soa_pair_all_t_launch_int4<TOK,10>(weights,acts,y,N,q);else iq4_soa_pair_all_t_launch_int4<TOK,24>(weights,acts,y,N,q);break;
  switch(T){CALL(1) CALL(2) CALL(3) default:throw std::invalid_argument("IQ4 Int4 T");}
#undef CALL
 }else if(K==2560&&N==106299&&T==1){
  iq4_q8_split_launch_int4<1,10>(weights,acts,y,N,q);
 }else if(K==2560&&N==248320&&T==4){
  iq4_pair_all_t_launch_int4<4,10>(weights,acts,y,N,q);
 }else throw std::invalid_argument("IQ4 Int4 shape");
}


void b60_iq4_ssm_soa_probe(bool candidate,const void*w,const void*x,float*y,int K,int N,int T,void*stream){
 if(K!=2560||(N!=6144&&N!=12288)||(T!=1&&T!=2&&T!=4))throw std::invalid_argument("IQ4 SSM SoA shape");
 if(!candidate){native_mmvq(23,w,x,y,K,N,T,stream);return;}
 auto*q=strata::q_of(stream);const auto*weights=(const uint8_t*)w;const auto*acts=(const Q81Block*)x;
 switch(T){
  case 1:iq4_soa_pair_all_t_launch_int4<1,10>(weights,acts,y,N,q);break;
  case 2:iq4_soa_pair_all_t_launch_int4<2,10>(weights,acts,y,N,q);break;
  case 4:iq4_soa_pair_all_t_launch_int4<4,10>(weights,acts,y,N,q);break;
 }
}

namespace {
template<int NT,int KB>class IQ4Q8SoASplitInt4;
template<int NT,int KB>
void iq4_q8_soa_split_launch_int4(const uint8_t* weights,const Q81Block* acts,float* y,int N,sycl::queue* q){
    constexpr int NR=16,XB=KB*8,RB=KB*136;
    q->parallel_for<IQ4Q8SoASplitInt4<NT,KB>>(sycl::nd_range<1>(size_t((N+15)/16)*16,16),
        [=](sycl::nd_item<1> it)[[intel::sycl_explicit_simd]]{
            i4e::slm_init<32*NT*16*4>();
            const int sid=it.get_local_linear_id(),base=it.get_group_linear_id()*16;
            i4e::simd<uint32_t,16> row(base,1);auto valid=row<uint32_t(N);
            i4e::simd<float,16> acc[2][NT];
#pragma unroll
            for(int p=0;p<2;++p){
#pragma unroll
                for(int mr=0;mr<NT;++mr)acc[p][mr]=0.f;
            }
            for(int block=sid/4;block<KB;block+=4){
                const uint8_t* packed_block=weights+size_t(base)*RB+block*16*136;
                auto header=i4e::block_load<uint32_t,32>(reinterpret_cast<const uint32_t*>(packed_block));
                i4e::simd<uint32_t,16> dh=header.template select<16,1>(0),sl=header.template select<16,1>(16);
                i4e::simd<uint16_t,16> bits=dh&0xffffu;
                i4e::simd<float,16> d=bits.template bit_cast_view<sycl::half>().read();
                {const int quarter=sid%4;
                    const int first_segment=block*8+quarter*2;
                    auto aq=i4e::load_2d<uint32_t,16,NT,1,false,false>(reinterpret_cast<const uint32_t*>(acts),
                        XB*36-1,NT-1,XB*36-1,first_segment*9,0);
                    auto tail=i4e::load_2d<uint32_t,2,NT,1,false,false>(reinterpret_cast<const uint32_t*>(acts),
                        XB*36-1,NT-1,XB*36-1,first_segment*9+16,0);
                    constexpr int AP=decltype(aq)::length/NT,TP=decltype(tail)::length/NT;
                    static_assert(AP==16 && TP==2);
                    auto packed8=iq4_soa_payload_load64(packed_block+128+quarter*512);
#pragma unroll
                    for(int half=0;half<2;++half){
                        const int part=quarter*2+half,seg=block*8+part;
                        i4e::simd<uint32_t,64> packed=packed8.template select<64,1>(half*64);
                        i4e::simd<uint32_t,16> ls=((sl>>(4*part))&15u)|(((dh>>(16+2*part))&3u)<<4);
                        i4e::simd<int32_t,16> scale=ls;scale-=32;
                        i4e::simd<float,16> fscale=scale;const i4e::simd<float,16> dw=d*fscale;
                        auto Bc=iq4_int4_vnni<64>(iq4_int4_coarse<64>(packed));
                        auto Br=iq4_int4_vnni<64>(iq4_int4_residual<64>(packed));
                        i4e::simd<uint32_t,NT*8> a_words;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            if(half==0)a_words.template select<8,1>(mr*8)=aq.template select<8,1>(mr*AP+1);
                            else{
                                a_words.template select<6,1>(mr*8)=aq.template select<6,1>(mr*AP+10);
                                a_words.template select<2,1>(mr*8+6)=tail.template select<2,1>(mr*TP);
                            }
                        }
                        i4e::simd<int8_t,NT*32> A=a_words.template bit_cast_view<int8_t>();
                        i4e::simd<int32_t,NT*16> zero=0;
                        i4e::simd<int8_t,NT*32> interleaved;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            interleaved.template select<16,2>(mr*32)=A.template select<16,1>(mr*32);
                            interleaved.template select<16,2>(mr*32+1)=A.template select<16,1>(mr*32+16);
                        }
                        using P=i4e::xmx::dpas_argument_type;
                        auto Cc=i4e::xmx::dpas<8,NT,int32_t,int32_t,uint16_t,int8_t,P::s4,P::s8>(zero,Bc,interleaved);
                        auto Cr=i4e::xmx::dpas<8,NT,int32_t,int32_t,uint16_t,int8_t,P::s4,P::s8>(zero,Br,interleaved);
                        auto C=Cc*16+Cr;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            i4e::simd<uint32_t,1> dhdr=half==0?aq.template select<1,1>(mr*AP).read():aq.template select<1,1>(mr*AP+9).read();
                            i4e::simd<uint16_t,1> dbits=dhdr&0xffffu;
                            i4e::simd<float,1> dvalue=dbits.template bit_cast_view<sycl::half>().read();
                            const float ds=dvalue[0];
                            i4e::simd<int32_t,16> ci=C.template select<16,1>(mr*16);
                            i4e::simd<float,16> dot=ci;const i4e::simd<float,16> factor=dw*ds;
                            i4e::simd<float,16> term=factor*dot;
                            term.merge(0.f,!valid);
                            const i4e::simd<float,16> next=acc[half][mr]+term;acc[half][mr].merge(next,valid);
                        }
                    }
                }
            }
#pragma unroll
            for(int part=0;part<2;++part){
#pragma unroll
                for(int mr=0;mr<NT;++mr)i4e::slm_block_store<float,16>((sid*2+part)*NT*64+mr*64,acc[part][mr]);
            }
            i4e::barrier();
            if(sid<NT){
            i4e::simd<float,16> p[16];
#pragma unroll
            for(int v=0;v<16;++v)p[v]=i4e::slm_block_load<float,16>(v*NT*64+sid*64)+
                i4e::slm_block_load<float,16>((v+16)*NT*64+sid*64);
#pragma unroll
            for(int off=8;off;off/=2){
#pragma unroll
                for(int v=0;v<off;++v)p[v]+=p[v+off];
            }
            i4e::simd<uint32_t,16> offsets=(row+uint32_t(sid)*uint32_t(N))*4u;
            i4e::scatter<float,16>(y,offsets,p[0],valid);
            }
        });
}
}

void b60_iq4_head_soa_probe(bool candidate,const void*w,const void*x,float*y,int K,int N,int T,void*stream){
 if(K!=2560||!((N==106299&&T==1)||(N==248320&&T==4)))throw std::invalid_argument("IQ4 head SoA shape");
 if(!candidate){b60_iq4_int4_probe(true,w,x,y,K,N,T,stream);return;}
 auto*q=strata::q_of(stream);const auto*weights=(const uint8_t*)w;const auto*acts=(const Q81Block*)x;
 if(N==106299)iq4_q8_soa_split_launch_int4<1,10>(weights,acts,y,N,q);
 else iq4_soa_pair_all_t_launch_int4<4,10>(weights,acts,y,N,q);
}

namespace {
template<int NT,int KB>class IQ4LeafPairsInt4;
template<int NT,int KB>
void iq4_leaf_pairs_launch_int4(const uint8_t* weights,const Q81Block* acts,float* y,int N,sycl::queue* q){
    constexpr int NR=16,WG=8,XB=KB*8,RB=KB*136;
    q->parallel_for<IQ4LeafPairsInt4<NT,KB>>(sycl::nd_range<1>(size_t((N+15)/16)*WG,WG),
        [=](sycl::nd_item<1> it)[[intel::sycl_explicit_simd]]{
            i4e::slm_init<16*NT*16*4>();
            const int sid=it.get_local_linear_id(),base=it.get_group_linear_id()*16;
            i4e::simd<uint32_t,16> row(base,1);auto valid=row<uint32_t(N);
            i4e::simd<float,16> acc[2][2][NT];
#pragma unroll
            for(int branch=0;branch<2;++branch){
#pragma unroll
             for(int p=0;p<2;++p){
#pragma unroll
                for(int mr=0;mr<NT;++mr)acc[branch][p][mr]=0.f;
             }
            }
#pragma unroll
            for(int branch=0;branch<2;++branch){
            const int virtual_sid=sid+branch*8;
            for(int block=virtual_sid/4;block<KB;block+=4){
                const size_t packed_offset=(NT==1 && KB==10 && base+16>N)?0:size_t(base)*RB+block*16*136;
                const uint8_t* packed_block=weights+packed_offset;
                i4e::simd<uint32_t,32> header;
                if constexpr(NT==1 && KB==10){
                    if(base+16>N)header=i4e::load_2d<uint32_t,2,16,1,true,false>(reinterpret_cast<const uint32_t*>(weights),RB-1,N-1,RB-1,block*34,base);
                    else header=i4e::block_load<uint32_t,32>(reinterpret_cast<const uint32_t*>(packed_block));
                }else header=i4e::block_load<uint32_t,32>(reinterpret_cast<const uint32_t*>(packed_block));
                i4e::simd<uint32_t,16> dh=header.template select<16,1>(0),sl=header.template select<16,1>(16);
                i4e::simd<uint16_t,16> bits=dh&0xffffu;
                i4e::simd<float,16> d=bits.template bit_cast_view<sycl::half>().read();
                {const int quarter=virtual_sid%4;
                    const int first_segment=block*8+quarter*2;
                    auto aq=i4e::load_2d<uint32_t,16,NT,1,false,false>(reinterpret_cast<const uint32_t*>(acts),
                        XB*36-1,NT-1,XB*36-1,first_segment*9,0);
                    auto tail=i4e::load_2d<uint32_t,2,NT,1,false,false>(reinterpret_cast<const uint32_t*>(acts),
                        XB*36-1,NT-1,XB*36-1,first_segment*9+16,0);
                    constexpr int AP=decltype(aq)::length/NT,TP=decltype(tail)::length/NT;
                    static_assert(AP==16 && TP==2);
                    i4e::simd<uint32_t,128> packed8;
                    if constexpr(NT==1 && KB==10){
                        if(base+16>N)packed8=i4e::load_2d<uint32_t,8,16,1,true,false>(reinterpret_cast<const uint32_t*>(weights),RB-1,N-1,RB-1,block*34+2+quarter*8,base);
                        else packed8=iq4_soa_payload_load64(packed_block+128+quarter*512);
                    }else packed8=iq4_soa_payload_load64(packed_block+128+quarter*512);
#pragma unroll
                    for(int half=0;half<2;++half){
                        const int part=quarter*2+half,seg=block*8+part;
                        i4e::simd<uint32_t,64> packed=packed8.template select<64,1>(half*64);
                        i4e::simd<uint32_t,16> ls=((sl>>(4*part))&15u)|(((dh>>(16+2*part))&3u)<<4);
                        i4e::simd<int32_t,16> scale=ls;scale-=32;
                        i4e::simd<float,16> fscale=scale;const i4e::simd<float,16> dw=d*fscale;
                        auto Bc=iq4_int4_vnni<64>(iq4_int4_coarse<64>(packed));
                        auto Br=iq4_int4_vnni<64>(iq4_int4_residual<64>(packed));
                        i4e::simd<uint32_t,NT*8> a_words;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            if(half==0)a_words.template select<8,1>(mr*8)=aq.template select<8,1>(mr*AP+1);
                            else{
                                a_words.template select<6,1>(mr*8)=aq.template select<6,1>(mr*AP+10);
                                a_words.template select<2,1>(mr*8+6)=tail.template select<2,1>(mr*TP);
                            }
                        }
                        i4e::simd<int8_t,NT*32> A=a_words.template bit_cast_view<int8_t>();
                        i4e::simd<int32_t,NT*16> zero=0;
                        i4e::simd<int8_t,NT*32> interleaved;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            interleaved.template select<16,2>(mr*32)=A.template select<16,1>(mr*32);
                            interleaved.template select<16,2>(mr*32+1)=A.template select<16,1>(mr*32+16);
                        }
                        using P=i4e::xmx::dpas_argument_type;
                        auto Cc=i4e::xmx::dpas<8,NT,int32_t,int32_t,uint16_t,int8_t,P::s4,P::s8>(zero,Bc,interleaved);
                        auto Cr=i4e::xmx::dpas<8,NT,int32_t,int32_t,uint16_t,int8_t,P::s4,P::s8>(zero,Br,interleaved);
                        auto C=Cc*16+Cr;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            i4e::simd<uint32_t,1> dhdr=half==0?aq.template select<1,1>(mr*AP).read():aq.template select<1,1>(mr*AP+9).read();
                            i4e::simd<uint16_t,1> dbits=dhdr&0xffffu;
                            i4e::simd<float,1> dvalue=dbits.template bit_cast_view<sycl::half>().read();
                            const float ds=dvalue[0];
                            i4e::simd<int32_t,16> ci=C.template select<16,1>(mr*16);
                            i4e::simd<float,16> dot=ci;const i4e::simd<float,16> factor=dw*ds;
                            i4e::simd<float,16> term=factor*dot;
                            term.merge(0.f,!valid);
                            const i4e::simd<float,16> next=acc[branch][half][mr]+term;acc[branch][half][mr].merge(next,valid);
                        }
                    }
                }
            }
            }
#pragma unroll
            for(int part=0;part<2;++part){
#pragma unroll
                for(int mr=0;mr<NT;++mr)i4e::slm_block_store<float,16>((sid*2+part)*NT*64+mr*64,acc[0][part][mr]+acc[1][part][mr]);
            }
            i4e::barrier();
            if(sid<NT){
            i4e::simd<float,16> p[16];
#pragma unroll
            for(int v=0;v<16;++v)p[v]=i4e::slm_block_load<float,16>(v*NT*64+sid*64);
#pragma unroll
            for(int off=8;off;off/=2){
#pragma unroll
                for(int v=0;v<off;++v)p[v]+=p[v+off];
            }
            i4e::simd<uint32_t,16> offsets=(row+uint32_t(sid)*uint32_t(N))*4u;
            i4e::scatter<float,16>(y,offsets,p[0],valid);
            }
        });
}
}

void b60_iq4_leaf_pairs_probe(bool candidate,const void*w,const void*x,float*y,int K,int N,int T,void*stream){
 if(T!=4||!((K==2560&&N==10240)||(K==6144&&N==2560)))throw std::invalid_argument("IQ4 leaf-pair screen shape");
 if(!candidate){b60_iq4_int4_probe(true,w,x,y,K,N,T,stream);return;}
 auto*q=strata::q_of(stream);const auto*weights=static_cast<const uint8_t*>(w);const auto*acts=static_cast<const Q81Block*>(x);
 if(K==2560)iq4_leaf_pairs_launch_int4<4,10>(weights,acts,y,N,q);
 else iq4_leaf_pairs_launch_int4<4,24>(weights,acts,y,N,q);
}

namespace {
template<int NT,int KB>class IQ4MTPLeafPairsInt4;
template<int NT,int KB>
void iq4_mtp_leaf_pairs_launch_int4(const uint8_t* weights,const Q81Block* acts,float* y,int N,sycl::queue* q){
    constexpr int NR=16,WG=8,XB=KB*8,RB=KB*136;
    q->parallel_for<IQ4MTPLeafPairsInt4<NT,KB>>(sycl::nd_range<1>(size_t((N+15)/16)*WG,WG),
        [=](sycl::nd_item<1> it)[[intel::sycl_explicit_simd]]{
            i4e::slm_init<16*NT*16*4>();
            const int sid=it.get_local_linear_id(),base=it.get_group_linear_id()*16;
            i4e::simd<uint32_t,16> row(base,1);auto valid=row<uint32_t(N);
            i4e::simd<float,16> acc[2][2][NT];
#pragma unroll
            for(int branch=0;branch<2;++branch){
#pragma unroll
             for(int p=0;p<2;++p){
#pragma unroll
                for(int mr=0;mr<NT;++mr)acc[branch][p][mr]=0.f;
             }
            }
#pragma unroll
            for(int branch=0;branch<2;++branch){
            const int virtual_sid=sid+branch*8;
            for(int block=virtual_sid/4;block<KB;block+=4){
                const uint8_t* packed_block=weights+size_t(base)*RB+block*16*136;
                auto header=i4e::block_load<uint32_t,32>(reinterpret_cast<const uint32_t*>(packed_block));
                i4e::simd<uint32_t,16> dh=header.template select<16,1>(0),sl=header.template select<16,1>(16);
                i4e::simd<uint16_t,16> bits=dh&0xffffu;
                i4e::simd<float,16> d=bits.template bit_cast_view<sycl::half>().read();
                {const int quarter=virtual_sid%4;
                    const int first_segment=block*8+quarter*2;
                    auto aq=i4e::load_2d<uint32_t,16,NT,1,false,false>(reinterpret_cast<const uint32_t*>(acts),
                        XB*36-1,NT-1,XB*36-1,first_segment*9,0);
                    auto tail=i4e::load_2d<uint32_t,2,NT,1,false,false>(reinterpret_cast<const uint32_t*>(acts),
                        XB*36-1,NT-1,XB*36-1,first_segment*9+16,0);
                    constexpr int AP=decltype(aq)::length/NT,TP=decltype(tail)::length/NT;
                    static_assert(AP==16 && TP==2);
                    auto packed8=iq4_soa_payload_load64(packed_block+128+quarter*512);
#pragma unroll
                    for(int half=0;half<2;++half){
                        const int part=quarter*2+half,seg=block*8+part;
                        i4e::simd<uint32_t,64> packed=packed8.template select<64,1>(half*64);
                        i4e::simd<uint32_t,16> ls=((sl>>(4*part))&15u)|(((dh>>(16+2*part))&3u)<<4);
                        i4e::simd<int32_t,16> scale=ls;scale-=32;
                        i4e::simd<float,16> fscale=scale;const i4e::simd<float,16> dw=d*fscale;
                        auto Bc=iq4_int4_vnni<64>(iq4_int4_coarse<64>(packed));
                        auto Br=iq4_int4_vnni<64>(iq4_int4_residual<64>(packed));
                        i4e::simd<uint32_t,NT*8> a_words;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            if(half==0)a_words.template select<8,1>(mr*8)=aq.template select<8,1>(mr*AP+1);
                            else{
                                a_words.template select<6,1>(mr*8)=aq.template select<6,1>(mr*AP+10);
                                a_words.template select<2,1>(mr*8+6)=tail.template select<2,1>(mr*TP);
                            }
                        }
                        i4e::simd<int8_t,NT*32> A=a_words.template bit_cast_view<int8_t>();
                        i4e::simd<int32_t,NT*16> zero=0;
                        i4e::simd<int8_t,NT*32> interleaved;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            interleaved.template select<16,2>(mr*32)=A.template select<16,1>(mr*32);
                            interleaved.template select<16,2>(mr*32+1)=A.template select<16,1>(mr*32+16);
                        }
                        using P=i4e::xmx::dpas_argument_type;
                        auto Cc=i4e::xmx::dpas<8,NT,int32_t,int32_t,uint16_t,int8_t,P::s4,P::s8>(zero,Bc,interleaved);
                        auto Cr=i4e::xmx::dpas<8,NT,int32_t,int32_t,uint16_t,int8_t,P::s4,P::s8>(zero,Br,interleaved);
                        auto C=Cc*16+Cr;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            i4e::simd<uint32_t,1> dhdr=half==0?aq.template select<1,1>(mr*AP).read():aq.template select<1,1>(mr*AP+9).read();
                            i4e::simd<uint16_t,1> dbits=dhdr&0xffffu;
                            i4e::simd<float,1> dvalue=dbits.template bit_cast_view<sycl::half>().read();
                            const float ds=dvalue[0];
                            i4e::simd<int32_t,16> ci=C.template select<16,1>(mr*16);
                            i4e::simd<float,16> dot=ci;const i4e::simd<float,16> factor=dw*ds;
                            i4e::simd<float,16> term=factor*dot;
                            term.merge(0.f,!valid);
                            const i4e::simd<float,16> next=acc[branch][half][mr]+term;acc[branch][half][mr].merge(next,valid);
                        }
                    }
                }
            }
            }
#pragma unroll
            for(int part=0;part<2;++part){
#pragma unroll
                for(int mr=0;mr<NT;++mr)i4e::slm_block_store<float,16>((sid*2+part)*NT*64+mr*64,acc[0][part][mr]+acc[1][part][mr]);
            }
            i4e::barrier();
            if(sid<NT){
            i4e::simd<float,16> p[16];
#pragma unroll
            for(int v=0;v<16;++v)p[v]=i4e::slm_block_load<float,16>(v*NT*64+sid*64);
#pragma unroll
            for(int off=8;off;off/=2){
#pragma unroll
                for(int v=0;v<off;++v)p[v]+=p[v+off];
            }
            i4e::simd<uint32_t,16> offsets=(row+uint32_t(sid)*uint32_t(N))*4u;
            i4e::scatter<float,16>(y,offsets,p[0],valid);
            }
        });
}

template<int NT,int KB>class IQ4MainHeadLeafPairsInt4;
template<int NT,int KB>
void iq4_mainhead_leaf_pairs_launch_int4(const uint8_t* weights,const Q81Block* acts,float* y,int N,sycl::queue* q){
    constexpr int NR=16,WG=8,XB=KB*8,RB=KB*136;
    q->parallel_for<IQ4MainHeadLeafPairsInt4<NT,KB>>(sycl::nd_range<1>(size_t((N+15)/16)*WG,WG),
        [=](sycl::nd_item<1> it)[[intel::sycl_explicit_simd]]{
            i4e::slm_init<16*NT*16*4>();
            const int sid=it.get_local_linear_id(),base=it.get_group_linear_id()*16;
            i4e::simd<uint32_t,16> row(base,1);auto valid=row<uint32_t(N);
            i4e::simd<float,16> acc[2][2][NT];
#pragma unroll
            for(int branch=0;branch<2;++branch){
#pragma unroll
             for(int p=0;p<2;++p){
#pragma unroll
                for(int mr=0;mr<NT;++mr)acc[branch][p][mr]=0.f;
             }
            }
#pragma unroll
            for(int branch=0;branch<2;++branch){
            const int virtual_sid=sid+branch*8;
            for(int block=virtual_sid/4;block<KB;block+=4){
                const uint8_t* packed_block=weights+size_t(base)*RB+block*16*136;
                auto header=i4e::block_load<uint32_t,32>(reinterpret_cast<const uint32_t*>(packed_block));
                i4e::simd<uint32_t,16> dh=header.template select<16,1>(0),sl=header.template select<16,1>(16);
                i4e::simd<uint16_t,16> bits=dh&0xffffu;
                i4e::simd<float,16> d=bits.template bit_cast_view<sycl::half>().read();
                {const int quarter=virtual_sid%4;
                    auto packed8=iq4_soa_payload_load64(packed_block+128+quarter*512);
#pragma unroll
                    for(int half=0;half<2;++half){
                        const int part=quarter*2+half,seg=block*8+part;
                        i4e::simd<uint32_t,64> packed=packed8.template select<64,1>(half*64);
                        i4e::simd<uint32_t,16> ls=((sl>>(4*part))&15u)|(((dh>>(16+2*part))&3u)<<4);
                        i4e::simd<int32_t,16> scale=ls;scale-=32;
                        i4e::simd<float,16> fscale=scale;const i4e::simd<float,16> dw=d*fscale;
                        auto Bc=iq4_int4_vnni<64>(iq4_int4_coarse<64>(packed));
                        auto Br=iq4_int4_vnni<64>(iq4_int4_residual<64>(packed));
                        auto a_words=i4e::load_2d<uint32_t,8,NT,1,false,false>(reinterpret_cast<const uint32_t*>(acts),
                            XB*36-1,NT-1,XB*36-1,seg*9+1,0);
                        i4e::simd<int8_t,NT*32> A=a_words.template bit_cast_view<int8_t>();
                        i4e::simd<int32_t,NT*16> zero=0;
                        i4e::simd<int8_t,NT*32> interleaved;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            interleaved.template select<16,2>(mr*32)=A.template select<16,1>(mr*32);
                            interleaved.template select<16,2>(mr*32+1)=A.template select<16,1>(mr*32+16);
                        }
                        using P=i4e::xmx::dpas_argument_type;
                        auto Cc=i4e::xmx::dpas<8,NT,int32_t,int32_t,uint16_t,int8_t,P::s4,P::s8>(zero,Bc,interleaved);
                        auto Cr=i4e::xmx::dpas<8,NT,int32_t,int32_t,uint16_t,int8_t,P::s4,P::s8>(zero,Br,interleaved);
                        auto C=Cc*16+Cr;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            i4e::simd<uint16_t,1> dbits=reinterpret_cast<const uint16_t*>(acts)[(mr*XB+seg)*18];
                            i4e::simd<float,1> dvalue=dbits.template bit_cast_view<sycl::half>().read();
                            const float ds=dvalue[0];
                            i4e::simd<int32_t,16> ci=C.template select<16,1>(mr*16);
                            i4e::simd<float,16> dot=ci;const i4e::simd<float,16> factor=dw*ds;
                            i4e::simd<float,16> term=factor*dot;
                            term.merge(0.f,!valid);
                            const i4e::simd<float,16> next=acc[branch][half][mr]+term;acc[branch][half][mr].merge(next,valid);
                        }
                    }
                }
            }
            }
#pragma unroll
            for(int part=0;part<2;++part){
#pragma unroll
                for(int mr=0;mr<NT;++mr)i4e::slm_block_store<float,16>((sid*2+part)*NT*64+mr*64,acc[0][part][mr]+acc[1][part][mr]);
            }
            i4e::barrier();
            if(sid<NT){
            i4e::simd<float,16> p[16];
#pragma unroll
            for(int v=0;v<16;++v)p[v]=i4e::slm_block_load<float,16>(v*NT*64+sid*64);
#pragma unroll
            for(int off=8;off;off/=2){
#pragma unroll
                for(int v=0;v<off;++v)p[v]+=p[v+off];
            }
            i4e::simd<uint32_t,16> offsets=(row+uint32_t(sid)*uint32_t(N))*4u;
            i4e::scatter<float,16>(y,offsets,p[0],valid);
            }
        });
}
}

void b60_iq4_head_leaf_pairs_probe(bool candidate,const void*w,const void*x,float*y,int K,int N,int T,void*stream){
 if(K!=2560||!((N==106299&&T==1)||(N==248320&&T==4)))throw std::invalid_argument("IQ4 head leaf-pair shape");
 if(!candidate){b60_iq4_head_soa_probe(true,w,x,y,K,N,T,stream);return;}
 auto*q=strata::q_of(stream);const auto*weights=static_cast<const uint8_t*>(w);const auto*acts=static_cast<const Q81Block*>(x);
 if(N==106299)iq4_mtp_leaf_pairs_launch_int4<1,10>(weights,acts,y,N,q);
 else iq4_mainhead_leaf_pairs_launch_int4<4,10>(weights,acts,y,N,q);
}

namespace {
template<int NT,int KB>class IQ4MTPLeafQuartetsInt4;
template<int NT,int KB>
void iq4_mtp_leaf_quartets_launch_int4(const uint8_t* weights,const Q81Block* acts,float* y,int N,sycl::queue* q){
    constexpr int NR=16,WG=4,XB=KB*8,RB=KB*136;
    q->parallel_for<IQ4MTPLeafQuartetsInt4<NT,KB>>(sycl::nd_range<1>(size_t((N+15)/16)*WG,WG),
        [=](sycl::nd_item<1> it)[[intel::sycl_explicit_simd]]{
            i4e::slm_init<8*NT*16*4>();
            const int sid=it.get_local_linear_id(),base=it.get_group_linear_id()*16;
            i4e::simd<uint32_t,16> row(base,1);auto valid=row<uint32_t(N);
            i4e::simd<float,16> acc[4][2][NT];
#pragma unroll
            for(int branch=0;branch<4;++branch){
#pragma unroll
             for(int p=0;p<2;++p){
#pragma unroll
                for(int mr=0;mr<NT;++mr)acc[branch][p][mr]=0.f;
             }
            }
#pragma unroll
            for(int branch=0;branch<4;++branch){
            const int virtual_sid=sid+branch*4;
            for(int block=virtual_sid/4;block<KB;block+=4){
                const uint8_t* packed_block=weights+size_t(base)*RB+block*16*136;
                auto header=i4e::block_load<uint32_t,32>(reinterpret_cast<const uint32_t*>(packed_block));
                i4e::simd<uint32_t,16> dh=header.template select<16,1>(0),sl=header.template select<16,1>(16);
                i4e::simd<uint16_t,16> bits=dh&0xffffu;
                i4e::simd<float,16> d=bits.template bit_cast_view<sycl::half>().read();
                {const int quarter=virtual_sid%4;
                    const int first_segment=block*8+quarter*2;
                    auto aq=i4e::load_2d<uint32_t,16,NT,1,false,false>(reinterpret_cast<const uint32_t*>(acts),
                        XB*36-1,NT-1,XB*36-1,first_segment*9,0);
                    auto tail=i4e::load_2d<uint32_t,2,NT,1,false,false>(reinterpret_cast<const uint32_t*>(acts),
                        XB*36-1,NT-1,XB*36-1,first_segment*9+16,0);
                    constexpr int AP=decltype(aq)::length/NT,TP=decltype(tail)::length/NT;
                    static_assert(AP==16 && TP==2);
                    auto packed8=iq4_soa_payload_load64(packed_block+128+quarter*512);
#pragma unroll
                    for(int half=0;half<2;++half){
                        const int part=quarter*2+half,seg=block*8+part;
                        i4e::simd<uint32_t,64> packed=packed8.template select<64,1>(half*64);
                        i4e::simd<uint32_t,16> ls=((sl>>(4*part))&15u)|(((dh>>(16+2*part))&3u)<<4);
                        i4e::simd<int32_t,16> scale=ls;scale-=32;
                        i4e::simd<float,16> fscale=scale;const i4e::simd<float,16> dw=d*fscale;
                        auto Bc=iq4_int4_vnni<64>(iq4_int4_coarse<64>(packed));
                        auto Br=iq4_int4_vnni<64>(iq4_int4_residual<64>(packed));
                        i4e::simd<uint32_t,NT*8> a_words;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            if(half==0)a_words.template select<8,1>(mr*8)=aq.template select<8,1>(mr*AP+1);
                            else{
                                a_words.template select<6,1>(mr*8)=aq.template select<6,1>(mr*AP+10);
                                a_words.template select<2,1>(mr*8+6)=tail.template select<2,1>(mr*TP);
                            }
                        }
                        i4e::simd<int8_t,NT*32> A=a_words.template bit_cast_view<int8_t>();
                        i4e::simd<int32_t,NT*16> zero=0;
                        i4e::simd<int8_t,NT*32> interleaved;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            interleaved.template select<16,2>(mr*32)=A.template select<16,1>(mr*32);
                            interleaved.template select<16,2>(mr*32+1)=A.template select<16,1>(mr*32+16);
                        }
                        using P=i4e::xmx::dpas_argument_type;
                        auto Cc=i4e::xmx::dpas<8,NT,int32_t,int32_t,uint16_t,int8_t,P::s4,P::s8>(zero,Bc,interleaved);
                        auto Cr=i4e::xmx::dpas<8,NT,int32_t,int32_t,uint16_t,int8_t,P::s4,P::s8>(zero,Br,interleaved);
                        auto C=Cc*16+Cr;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            i4e::simd<uint32_t,1> dhdr=half==0?aq.template select<1,1>(mr*AP).read():aq.template select<1,1>(mr*AP+9).read();
                            i4e::simd<uint16_t,1> dbits=dhdr&0xffffu;
                            i4e::simd<float,1> dvalue=dbits.template bit_cast_view<sycl::half>().read();
                            const float ds=dvalue[0];
                            i4e::simd<int32_t,16> ci=C.template select<16,1>(mr*16);
                            i4e::simd<float,16> dot=ci;const i4e::simd<float,16> factor=dw*ds;
                            i4e::simd<float,16> term=factor*dot;
                            term.merge(0.f,!valid);
                            const i4e::simd<float,16> next=acc[branch][half][mr]+term;acc[branch][half][mr].merge(next,valid);
                        }
                    }
                }
            }
            }
#pragma unroll
            for(int part=0;part<2;++part){
#pragma unroll
                for(int mr=0;mr<NT;++mr)i4e::slm_block_store<float,16>((sid*2+part)*NT*64+mr*64,(acc[0][part][mr]+acc[2][part][mr])+(acc[1][part][mr]+acc[3][part][mr]));
            }
            i4e::barrier();
            if(sid<NT){
            i4e::simd<float,16> p[8];
#pragma unroll
            for(int v=0;v<8;++v)p[v]=i4e::slm_block_load<float,16>(v*NT*64+sid*64);
#pragma unroll
            for(int off=4;off;off/=2){
#pragma unroll
                for(int v=0;v<off;++v)p[v]+=p[v+off];
            }
            i4e::simd<uint32_t,16> offsets=(row+uint32_t(sid)*uint32_t(N))*4u;
            i4e::scatter<float,16>(y,offsets,p[0],valid);
            }
        });
}

template<int NT,int KB>class IQ4MainHeadLeafQuartetsInt4;
template<int NT,int KB>
void iq4_mainhead_leaf_quartets_launch_int4(const uint8_t* weights,const Q81Block* acts,float* y,int N,sycl::queue* q){
    constexpr int NR=16,WG=4,XB=KB*8,RB=KB*136;
    q->parallel_for<IQ4MainHeadLeafQuartetsInt4<NT,KB>>(sycl::nd_range<1>(size_t((N+15)/16)*WG,WG),
        [=](sycl::nd_item<1> it)[[intel::sycl_explicit_simd]]{
            i4e::slm_init<8*NT*16*4>();
            const int sid=it.get_local_linear_id(),base=it.get_group_linear_id()*16;
            i4e::simd<uint32_t,16> row(base,1);auto valid=row<uint32_t(N);
            i4e::simd<float,16> acc[4][2][NT];
#pragma unroll
            for(int branch=0;branch<4;++branch){
#pragma unroll
             for(int p=0;p<2;++p){
#pragma unroll
                for(int mr=0;mr<NT;++mr)acc[branch][p][mr]=0.f;
             }
            }
#pragma unroll
            for(int branch=0;branch<4;++branch){
            const int virtual_sid=sid+branch*4;
            for(int block=virtual_sid/4;block<KB;block+=4){
                const uint8_t* packed_block=weights+size_t(base)*RB+block*16*136;
                auto header=i4e::block_load<uint32_t,32>(reinterpret_cast<const uint32_t*>(packed_block));
                i4e::simd<uint32_t,16> dh=header.template select<16,1>(0),sl=header.template select<16,1>(16);
                i4e::simd<uint16_t,16> bits=dh&0xffffu;
                i4e::simd<float,16> d=bits.template bit_cast_view<sycl::half>().read();
                {const int quarter=virtual_sid%4;
                    auto packed8=iq4_soa_payload_load64(packed_block+128+quarter*512);
#pragma unroll
                    for(int half=0;half<2;++half){
                        const int part=quarter*2+half,seg=block*8+part;
                        i4e::simd<uint32_t,64> packed=packed8.template select<64,1>(half*64);
                        i4e::simd<uint32_t,16> ls=((sl>>(4*part))&15u)|(((dh>>(16+2*part))&3u)<<4);
                        i4e::simd<int32_t,16> scale=ls;scale-=32;
                        i4e::simd<float,16> fscale=scale;const i4e::simd<float,16> dw=d*fscale;
                        auto Bc=iq4_int4_vnni<64>(iq4_int4_coarse<64>(packed));
                        auto Br=iq4_int4_vnni<64>(iq4_int4_residual<64>(packed));
                        auto a_words=i4e::load_2d<uint32_t,8,NT,1,false,false>(reinterpret_cast<const uint32_t*>(acts),
                            XB*36-1,NT-1,XB*36-1,seg*9+1,0);
                        i4e::simd<int8_t,NT*32> A=a_words.template bit_cast_view<int8_t>();
                        i4e::simd<int32_t,NT*16> zero=0;
                        i4e::simd<int8_t,NT*32> interleaved;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            interleaved.template select<16,2>(mr*32)=A.template select<16,1>(mr*32);
                            interleaved.template select<16,2>(mr*32+1)=A.template select<16,1>(mr*32+16);
                        }
                        using P=i4e::xmx::dpas_argument_type;
                        auto Cc=i4e::xmx::dpas<8,NT,int32_t,int32_t,uint16_t,int8_t,P::s4,P::s8>(zero,Bc,interleaved);
                        auto Cr=i4e::xmx::dpas<8,NT,int32_t,int32_t,uint16_t,int8_t,P::s4,P::s8>(zero,Br,interleaved);
                        auto C=Cc*16+Cr;
#pragma unroll
                        for(int mr=0;mr<NT;++mr){
                            i4e::simd<uint16_t,1> dbits=reinterpret_cast<const uint16_t*>(acts)[(mr*XB+seg)*18];
                            i4e::simd<float,1> dvalue=dbits.template bit_cast_view<sycl::half>().read();
                            const float ds=dvalue[0];
                            i4e::simd<int32_t,16> ci=C.template select<16,1>(mr*16);
                            i4e::simd<float,16> dot=ci;const i4e::simd<float,16> factor=dw*ds;
                            i4e::simd<float,16> term=factor*dot;
                            term.merge(0.f,!valid);
                            const i4e::simd<float,16> next=acc[branch][half][mr]+term;acc[branch][half][mr].merge(next,valid);
                        }
                    }
                }
            }
            }
#pragma unroll
            for(int part=0;part<2;++part){
#pragma unroll
                for(int mr=0;mr<NT;++mr)i4e::slm_block_store<float,16>((sid*2+part)*NT*64+mr*64,(acc[0][part][mr]+acc[2][part][mr])+(acc[1][part][mr]+acc[3][part][mr]));
            }
            i4e::barrier();
            if(sid<NT){
            i4e::simd<float,16> p[8];
#pragma unroll
            for(int v=0;v<8;++v)p[v]=i4e::slm_block_load<float,16>(v*NT*64+sid*64);
#pragma unroll
            for(int off=4;off;off/=2){
#pragma unroll
                for(int v=0;v<off;++v)p[v]+=p[v+off];
            }
            i4e::simd<uint32_t,16> offsets=(row+uint32_t(sid)*uint32_t(N))*4u;
            i4e::scatter<float,16>(y,offsets,p[0],valid);
            }
        });
}
}

void b60_iq4_head_leaf_quartets_probe(bool candidate,const void*w,const void*x,float*y,int K,int N,int T,void*stream){
 if(K!=2560||!((N==106299&&T==1)||(N==248320&&T==4)))throw std::invalid_argument("IQ4 head leaf-quartet shape");
 if(!candidate){b60_iq4_head_leaf_pairs_probe(true,w,x,y,K,N,T,stream);return;}
 auto*q=strata::q_of(stream);const auto*weights=static_cast<const uint8_t*>(w);const auto*acts=static_cast<const Q81Block*>(x);
 if(N==106299)iq4_mtp_leaf_quartets_launch_int4<1,10>(weights,acts,y,N,q);
 else iq4_mainhead_leaf_quartets_launch_int4<4,10>(weights,acts,y,N,q);
}

namespace {
#ifdef STRATA_Q4_LITE
template<int KB, bool Planar>class MtpQ8SoAInt8;
template<int KB, bool Planar = false>
#else
template<int KB>class MtpQ8SoAInt8;
template<int KB>
#endif
void mtp_q8_soa_launch(const uint8_t* weights,const Q81Block* acts,float* y,int N,sycl::queue* q){
#pragma clang fp contract(off)
#ifdef STRATA_Q4_LITE
    constexpr int WG=8;
    q->parallel_for<MtpQ8SoAInt8<KB, Planar>>(sycl::nd_range<1>(size_t((N+15)/16)*WG,WG),
#else
    constexpr int WG=8,RB=KB*34;
    q->parallel_for<MtpQ8SoAInt8<KB>>(sycl::nd_range<1>(size_t((N+15)/16)*WG,WG),
#endif
        [=](sycl::nd_item<1> it)[[intel::sycl_explicit_simd]]{
            i4e::slm_init<16*16*4>();
            const int sid=it.get_local_linear_id(),base=it.get_group_linear_id()*16;
            i4e::simd<uint32_t,16> row(base,1);auto valid=row<uint32_t(N);
            i4e::simd<float,16> acc[2][2];
#pragma unroll
            for(int branch=0;branch<2;++branch){
#pragma unroll
                for(int half=0;half<2;++half)acc[branch][half]=0.f;
            }
#pragma unroll
            for(int branch=0;branch<2;++branch){
                const int sub=sid+branch*8;
                for(int kb=sub;kb<KB;kb+=16){
#ifdef STRATA_Q4_LITE
                    const size_t tile_id = size_t(base / 16) * KB + kb;
                    const uint8_t* codes = weights + (Planar ? tile_id * 512 : tile_id * 544 + 32);
                    const uint8_t* scales = weights + (Planar ? size_t(N) * KB * 32 + tile_id * 32 : tile_id * 544);
                    auto dh = i4e::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(scales));
#else
                    const uint8_t* block=weights+size_t(base)*RB+kb*544;
                    auto dh=i4e::block_load<uint16_t,16>(reinterpret_cast<const uint16_t*>(block));
#endif
                    i4e::simd<float,16> d=dh.template bit_cast_view<sycl::half>().read();
#ifdef STRATA_Q4_LITE
                    auto bytes=i4e::block_load<uint64_t,64>(reinterpret_cast<const uint64_t*>(codes));
#else
                    auto bytes=i4e::block_load<uint64_t,64>(reinterpret_cast<const uint64_t*>(block+32));
#endif
                    i4e::simd<int8_t,512> B=bytes.template bit_cast_view<int8_t>();
                    const uint8_t* raw=reinterpret_cast<const uint8_t*>(acts+kb);
                    i4e::simd<uint32_t,8> q_offsets(4,4);
                    auto u=i4e::gather<int32_t,8>(reinterpret_cast<const int32_t*>(raw),q_offsets);
                    i4e::simd<int32_t,16> aw=0;
                    aw.template select<4,1>(0)=u.template select<4,1>(0);
                    aw.template select<4,1>(12)=u.template select<4,1>(4);
                    i4e::simd<int8_t,64> A=aw.template bit_cast_view<int8_t>();
                    i4e::simd<int32_t,32> zero=0;
                    auto dots=i4e::xmx::dpas<8,2,int32_t>(zero,B,A);
                    i4e::simd<uint16_t,1> dsbits=reinterpret_cast<const uint16_t*>(raw)[0];
                    i4e::simd<float,1> dsvalue=dsbits.template bit_cast_view<sycl::half>().read();
                    const float ds=dsvalue[0];
                    const i4e::simd<float,16> factor=d*ds;
#pragma unroll
                    for(int half=0;half<2;++half){
                        i4e::simd<int32_t,16> ci=dots.template select<16,1>(half*16);
                        i4e::simd<float,16> dot=ci;
                        i4e::simd<float,16> term=factor*dot;
                        term.merge(0.f,!valid);
                        const i4e::simd<float,16> next=acc[branch][half]+term;
                        acc[branch][half].merge(next,valid);
                    }
                }
            }
#pragma unroll
            for(int half=0;half<2;++half)
                i4e::slm_block_store<float,16>((sid*2+half)*64,acc[0][half]+acc[1][half]);
            i4e::barrier();
            if(sid==0){
                i4e::simd<float,16> partial[16];
#pragma unroll
                for(int v=0;v<16;++v)partial[v]=i4e::slm_block_load<float,16>(v*64);
#pragma unroll
                for(int off=8;off;off/=2){
#pragma unroll
                    for(int v=0;v<off;++v)partial[v]+=partial[v+off];
                }
                i4e::scatter<float,16>(y,row*4u,partial[0],valid);
            }
        });
}
}
void b60_mtp_q8_soa_probe(const void*w,const void*x,float*y,int K,int N,void*stream){
    if(N%16||N<=0)throw std::invalid_argument("MTP Q8 SoA rows");
    auto*q=strata::q_of(stream);const auto*weights=static_cast<const uint8_t*>(w);const auto*acts=static_cast<const Q81Block*>(x);
    if(K==2560)mtp_q8_soa_launch<80>(weights,acts,y,N,q);
    else if(K==6144)mtp_q8_soa_launch<192>(weights,acts,y,N,q);
    else if(K==640)mtp_q8_soa_launch<20>(weights,acts,y,N,q);
    else if(K==2048)mtp_q8_soa_launch<64>(weights,acts,y,N,q);
    else if(K==4096)mtp_q8_soa_launch<128>(weights,acts,y,N,q);
    else if(K==512)mtp_q8_soa_launch<16>(weights,acts,y,N,q);
    else throw std::invalid_argument("MTP Q8 SoA columns");
}

namespace {
template<int NT,int KB,bool Pair>class MtpQ8MultiSoAInt8;
#ifdef STRATA_Q4_LITE
template<int NT, int KB, bool RowTile> class Qwen4VerifyQ8;
template<int NT> class Qwen4VerifyQkv;
template<int NT> class Qwen4VerifyQkvIndex;

// The indexer and the three Q8 projections use eight ESIMD workers per
// group. Every indexer worker covers a 32-pair stripe from each of four
// input panels. The original FP32 lane and warp reductions are ordered.
template<int NT>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void qwen4_index_row(Qwen4IndexPair index, int group, int warp, int tokens) {
    namespace ex = sycl::ext::intel::experimental::esimd;
    using Stripe = i4e::simd<float, 32>;
    const bool query = group >= 128;
    const int row = group - (query ? 128 : 0);
    const auto* weights = reinterpret_cast<const uint32_t*>((query ? index.query : index.key) + row * 2048);
    Stripe acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.f;
#pragma unroll
    for (int panel = 0; panel < 4; ++panel) {
        const int pair = warp * 32 + panel * 256;
        auto bits = i4e::block_load<uint32_t, 32>(weights + pair);
        i4e::simd<uint32_t, 32> low = bits << 16, high = bits & 0xffff0000u;
        Stripe w0 = low.bit_cast_view<float>().read(), w1 = high.bit_cast_view<float>().read();
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            // The surface can contain fewer than NT rows. Reuse the first
            // row for any padding. Only active rows reach the output.
            auto x = i4e::block_load<float, 64>(index.x + (t < tokens ? t : 0) * 2048 + 2 * pair);
            acc[t] = ex::fma(w0, x.select<32, 2>(0).read(), acc[t]);
            acc[t] = ex::fma(w1, x.select<32, 2>(1).read(), acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        Stripe v = acc[t];
        auto s16 = v.select<16, 1>(0).read() + v.select<16, 1>(16).read();
        auto s8 = s16.select<8, 1>(0).read() + s16.select<8, 1>(8).read();
        auto s4 = s8.select<4, 1>(0).read() + s8.select<4, 1>(4).read();
        auto s2 = s4.select<2, 1>(0).read() + s4.select<2, 1>(2).read();
        i4e::slm_scalar_store<float>((t * 8 + warp) * sizeof(float), s2[0] + s2[1]);
    }
    i4e::barrier();
    if (warp < tokens) {
        auto s8 = i4e::slm_block_load<float, 8>(warp * 8 * sizeof(float));
        auto s4 = s8.select<4, 1>(0).read() + s8.select<4, 1>(4).read();
        auto s2 = s4.select<2, 1>(0).read() + s4.select<2, 1>(2).read();
        auto* dst = (query ? index.q : index.k) + warp * (query ? 512 : 128) + row;
        i4e::block_store<float, 1>(dst, i4e::simd<float, 1>(s2[0] + s2[1]));
    }
}

template<int NT,int KB,bool Pair=false, bool RowTile=false, bool Planar=false, bool Qkv=false, bool Indexed=false>
#else
template<int NT,int KB,bool Pair=false>
#endif
void mtp_q8_multi_soa_launch(const uint8_t* weights,const Q81Block* acts,float* y,int N,sycl::queue* q,int T_actual=NT,
#ifdef STRATA_Q4_LITE
                             const uint8_t* w2=nullptr,float* y2=nullptr,int N2=0,
                             const uint8_t* w3=nullptr, float* y3=nullptr, Qwen4IndexPair index={},
                             Qwen4HcInputs hc={}){
#else
                             const uint8_t* w2=nullptr,float* y2=nullptr,int N2=0){
#endif
#pragma clang fp contract(off)
#ifdef STRATA_Q4_LITE
    static_assert(NT==1||NT==2||NT==4||NT==8);constexpr int WG=8;
#else
    static_assert(NT==1||NT==2||NT==4||NT==8);constexpr int WG=8,RB=KB*34;
#endif
    constexpr int Tile=NT<4?NT:4;
#ifdef STRATA_Q4_LITE
    static_assert(!RowTile || (!Pair && (NT == 4 || NT == 8) && (KB == 64 || KB == 128)));
    static_assert(!Planar || !Pair);
    static_assert(!Qkv || (Planar && RowTile && KB == 64));
    using Projection = std::conditional_t<Planar, Qwen4VerifyQ8<NT, KB, RowTile>, MtpQ8MultiSoAInt8<NT,KB,Pair>>;
    static_assert(!Indexed || Qkv);
    using Attention = std::conditional_t<Indexed, Qwen4VerifyQkvIndex<NT>, Qwen4VerifyQkv<NT>>;
    using Kernel = std::conditional_t<Qkv, Attention, Projection>;
    const int width = N + (Qkv ? 2 * N2 : Pair ? N2 : 0);
    const size_t groups = (width + 15) / 16 + (Indexed ? 128 + 512 : 0);
    q->parallel_for<Kernel>(sycl::nd_range<1>(groups * WG, WG),
#else
    q->parallel_for<MtpQ8MultiSoAInt8<NT,KB,Pair>>(sycl::nd_range<1>(size_t((N+(Pair?N2:0)+15)/16)*WG,WG),
#endif
        [=](sycl::nd_item<1> it)[[intel::sycl_explicit_simd]]{
            i4e::slm_init<16*NT*16*4>();
            const int sid=it.get_local_linear_id(),first=it.get_group_linear_id()*16;
#ifdef STRATA_Q4_LITE
            if constexpr (Indexed) {
                constexpr int main_groups = (8192 + 512 + 512) / 16;
                const int group = it.get_group_linear_id();
                if (group >= main_groups) {
                    qwen4_index_row<NT>(index, group - main_groups, sid, T_actual);
                    return;
                }
            }
            if constexpr (Planar && RowTile && KB == 128) {
                // Hide the cold read for the next HC norm under this 8 MiB projection.
                // Its 128 groups supply 1024 workers. One stream bundle is 32 KiB.
                if (hc.residual) {
                    using namespace sycl::ext::intel::esimd;
                    constexpr int packet = 32, packets = 8192 * sizeof(float) / (packet * sizeof(uint64_t));
                    constexpr int last = 2048 / 16 * WG - packets;
                    const int id = it.get_global_linear_id();
                    const auto policy = properties{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>};
                    if (id >= last)
                        prefetch<uint64_t, packet>(reinterpret_cast<const uint64_t*>(hc.norm) + (id - last) * packet, policy);
                    if (id == last - 1)
                        prefetch<uint64_t, 2>(reinterpret_cast<const uint64_t*>(hc.inject), policy);
                    if (id < T_actual * packets)
                        prefetch<uint64_t, packet>(reinterpret_cast<const uint64_t*>(hc.residual) + id * packet, policy);
                }
            }
#endif
            // Split only on a complete 16-row group. The reduction order,
            // activation packing and strides match the two individual calls.
#ifdef STRATA_Q4_LITE
            const bool second = (Pair || Qkv) && first >= N;
            const bool third = Qkv && first >= N + N2;
            const int base = third ? first - N - N2 : second ? first - N : first;
            const int rows = second ? N2 : N;
            const auto* matrix = third ? w3 : second ? w2 : weights;
            auto* dst = third ? y3 : second ? y2 : y;
            const bool planar = Planar && !second;
#else
            const bool second=Pair && first>=N;
            const int base=second?first-N:first,rows=second?N2:N;
            const auto* matrix=second?w2:weights;
            auto* dst=second?y2:y;
#endif
            i4e::simd<uint32_t,16> row(base,1);auto valid=row<uint32_t(rows);
            i4e::simd<float,16> acc[2][2][NT];
#pragma unroll
            for(int branch=0;branch<2;++branch){
#pragma unroll
                for(int half=0;half<2;++half){
#pragma unroll
                    for(int e=0;e<NT;++e)acc[branch][half][e]=0.f;
                }
            }
#pragma unroll
            for(int branch=0;branch<2;++branch){
                const int sub=sid+branch*8;
#ifdef STRATA_Q4_LITE
#pragma unroll (RowTile && KB == 128 ? 2 : 1)
#endif
                for(int kb=sub;kb<KB;kb+=16){
#ifdef STRATA_Q4_LITE
                    const size_t tile_id = size_t(base / 16) * KB + kb;
                    const uint8_t* codes = matrix + (planar ? tile_id * 512 : tile_id * 544 + 32);
                    const uint8_t* scales = matrix + (planar ? size_t(rows) * KB * 32 + tile_id * 32 : tile_id * 544);
                    auto dh = i4e::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(scales));
#else
                    const uint8_t* block=matrix+size_t(base)*RB+kb*544;
                    auto dh=i4e::block_load<uint16_t,16>(reinterpret_cast<const uint16_t*>(block));
#endif
                    i4e::simd<float,16> d=dh.template bit_cast_view<sycl::half>().read();
#ifdef STRATA_Q4_LITE
                    // Q8_1 has nine dwords per block. Read one block from all
                    // the active tokens in a single bounded 2D message. The
                    // surface height clips the final tile to the live rows.
                    i4e::simd<int32_t, 9 * NT> tile;
                    if constexpr (RowTile) {
                        constexpr int pitch = KB * sizeof(Q81Block) - 1;
                        tile = i4e::load_2d<int32_t, 9, NT>(reinterpret_cast<const int32_t*>(acts),
                                                          pitch, T_actual - 1, pitch, kb * 9, 0);
                    }
                    auto bytes=i4e::block_load<uint64_t,64>(reinterpret_cast<const uint64_t*>(codes));
#else
                    auto bytes=i4e::block_load<uint64_t,64>(reinterpret_cast<const uint64_t*>(block+32));
#endif
                    i4e::simd<int8_t,512> B=bytes.template bit_cast_view<int8_t>();
#pragma unroll
                    for(int e0=0;e0<NT;e0+=Tile){
                        i4e::simd<int32_t,16*Tile> aw=0;i4e::simd<float,Tile> activation_scale=0.f;
#ifdef STRATA_Q4_LITE
                        if constexpr (RowTile) {
#endif
#pragma unroll
#ifdef STRATA_Q4_LITE
                            for (int e = 0; e < 4; ++e) {
                                const int start = (e0 + e) * 9;
                                aw.template select<4, 1>(e * 16) = tile.template select<4, 1>(start + 1);
                                aw.template select<4, 1>(e * 16 + 12) = tile.template select<4, 1>(start + 5);
                            }
                            i4e::simd<uint32_t, 4> header = tile.template select<4, 9>(e0 * 9);
                            i4e::simd<uint16_t, 4> scales = header;
                            activation_scale = scales.template bit_cast_view<sycl::half>().read();
                        } else {
#pragma unroll
                            for(int e=0;e<Tile;++e){
                                if(e0+e<T_actual){
                                    const uint8_t* raw=reinterpret_cast<const uint8_t*>(acts+(e0+e)*KB+kb);
                                    i4e::simd<uint32_t,8> offsets(4,4);
                                    auto u=i4e::gather<int32_t,8>(reinterpret_cast<const int32_t*>(raw),offsets);
                                    aw.template select<4,1>(e*16)=u.template select<4,1>(0);
                                    aw.template select<4,1>(e*16+12)=u.template select<4,1>(4);
                                    i4e::simd<uint16_t,1> dsbits=reinterpret_cast<const uint16_t*>(raw)[0];
                                    i4e::simd<float,1> dsvalue=dsbits.template bit_cast_view<sycl::half>().read();activation_scale[e]=dsvalue[0];
                                }
#else
                        for(int e=0;e<Tile;++e){
                            if(e0+e<T_actual){
                                const uint8_t* raw=reinterpret_cast<const uint8_t*>(acts+(e0+e)*KB+kb);
                                i4e::simd<uint32_t,8> offsets(4,4);
                                auto u=i4e::gather<int32_t,8>(reinterpret_cast<const int32_t*>(raw),offsets);
                                aw.template select<4,1>(e*16)=u.template select<4,1>(0);
                                aw.template select<4,1>(e*16+12)=u.template select<4,1>(4);
                                i4e::simd<uint16_t,1> dsbits=reinterpret_cast<const uint16_t*>(raw)[0];
                                i4e::simd<float,1> dsvalue=dsbits.template bit_cast_view<sycl::half>().read();activation_scale[e]=dsvalue[0];
#endif
                            }
                        }
                        i4e::simd<int8_t,64*Tile> A=aw.template bit_cast_view<int8_t>();
                        i4e::simd<int32_t,32*Tile> zero=0;
                        auto dots=i4e::xmx::dpas<8,2*Tile,int32_t>(zero,B,A);
#pragma unroll
                        for(int e=0;e<Tile;++e){
                            const float ds=activation_scale[e];const i4e::simd<float,16> factor=d*ds;
#pragma unroll
                            for(int half=0;half<2;++half){
                                i4e::simd<int32_t,16> ci=dots.template select<16,1>(e*32+half*16);
                                i4e::simd<float,16> dot=ci;i4e::simd<float,16> term=factor*dot;
                                term.merge(0.f,!valid);
                                const i4e::simd<float,16> next=acc[branch][half][e0+e]+term;
                                acc[branch][half][e0+e].merge(next,valid);
                            }
                        }
                    }
                }
            }
#ifdef STRATA_Q4_LITE
            if constexpr (RowTile) {
                // Keep both halves of a 16-column panel together in SLM.
                // Each output token reads eight adjacent pairs in four
                // loads, with the same 8, 4, 2, 1 butterfly as below.
#endif
#pragma unroll
#ifdef STRATA_Q4_LITE
                for (int t = 0; t < NT; ++t) {
                    i4e::simd<float, 32> pair;
                    pair.template select<16, 1>(0) = acc[0][0][t] + acc[1][0][t];
                    pair.template select<16, 1>(16) = acc[0][1][t] + acc[1][1][t];
                    i4e::slm_block_store<float, 32>((t * WG + sid) * 32 * sizeof(float), pair);
                }
                i4e::barrier();
                if (sid < T_actual) {
                    i4e::simd<float, 64> parts[4];
#else
            for(int half=0;half<2;++half){
#endif
#pragma unroll
#ifdef STRATA_Q4_LITE
                    for (int i = 0; i < 4; ++i)
                        parts[i] = i4e::slm_block_load<float, 64>((sid * WG + 2 * i) * 32 * sizeof(float));
                    i4e::simd<float, 64> mix = (parts[0] + parts[2]) + (parts[1] + parts[3]);
                    i4e::simd<float, 32> pair = mix.template select<32, 1>(0) + mix.template select<32, 1>(32);
                    i4e::simd<float, 16> total = pair.template select<16, 1>(0) + pair.template select<16, 1>(16);
                    i4e::scatter<float, 16>(dst, (row + uint32_t(sid) * uint32_t(rows)) * 4u, total, valid);
                }
            } else {
#else
                for(int e=0;e<NT;++e)i4e::slm_block_store<float,16>(((sid*2+half)*NT+e)*64,acc[0][half][e]+acc[1][half][e]);
            }
            i4e::barrier();
            if(sid<T_actual){
                i4e::simd<float,16> partial[16];
#endif
#pragma unroll
#ifdef STRATA_Q4_LITE
                for(int half=0;half<2;++half){
#else
                for(int v=0;v<16;++v)partial[v]=i4e::slm_block_load<float,16>((v*NT+sid)*64);
#endif
#pragma unroll
#ifdef STRATA_Q4_LITE
                    for(int e=0;e<NT;++e)i4e::slm_block_store<float,16>(((sid*2+half)*NT+e)*64,acc[0][half][e]+acc[1][half][e]);
                }
                i4e::barrier();
                if(sid<T_actual){
                    i4e::simd<float,16> partial[16];
#else
                for(int off=8;off;off/=2){
#endif
#pragma unroll
#ifdef STRATA_Q4_LITE
                    for(int v=0;v<16;++v)partial[v]=i4e::slm_block_load<float,16>((v*NT+sid)*64);
#pragma unroll
                    for(int off=8;off;off/=2){
#pragma unroll
                        for(int v=0;v<off;++v)partial[v]+=partial[v+off];
                    }
                    i4e::scatter<float,16>(dst,(row+uint32_t(sid)*uint32_t(rows))*4u,partial[0],valid);
#else
                    for(int v=0;v<off;++v)partial[v]+=partial[v+off];
#endif
                }
#ifndef STRATA_Q4_LITE
                i4e::scatter<float,16>(dst,(row+uint32_t(sid)*uint32_t(rows))*4u,partial[0],valid);
#endif
            }
        });
}
// STRATA_KQP_B70=1: Single-launch 2D-grid NT=16 WG=16 SoA INT8 XMX (block_load<uint64_t,64>, 0-ULP to mtp_q8_multi_soa_launch!)
template<int KB> class MtpQ8WideSoaInt8;
template<int KB>
void mtp_q8_wide_soa_launch(const uint8_t* weights, const Q81Block* acts, float* y, int N, int ncols, sycl::queue* q) {
#pragma clang fp contract(off)
    constexpr int NT = 16, WG = 16, RB = KB * 34;
    const size_t t_tiles = (size_t) ((ncols + NT - 1) / NT);
    const size_t n_tiles = (size_t) ((N + 15) / 16);
    q->parallel_for<MtpQ8WideSoaInt8<KB>>(
        sycl::nd_range<2>({t_tiles, n_tiles * WG}, {1, WG}),
        [=](sycl::nd_item<2> it) [[intel::sycl_explicit_simd]] {
            i4e::slm_init<32 * NT * 16 * 4>();
            const int t0 = (int) it.get_group(0) * NT;
            const int T_actual = (t0 + NT <= ncols) ? NT : (ncols - t0);
            const int sid = (int) it.get_local_id(1);
            const int base = (int) it.get_group(1) * 16;
            i4e::simd<uint32_t, 16> row(base, 1);
            auto valid = row < uint32_t(N);
            i4e::simd<float, 16> acc[2][NT];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
#pragma unroll
                for (int e = 0; e < NT; ++e) acc[half][e] = 0.f;
            }
            for (int kb = sid; kb < KB; kb += 16) {
                const uint8_t* block = weights + size_t(base) * RB + kb * 544;
                auto dh = i4e::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(block));
                i4e::simd<float, 16> d = dh.template bit_cast_view<sycl::half>().read();
                auto bytes = i4e::block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(block + 32));
                i4e::simd<int8_t, 512> B = bytes.template bit_cast_view<int8_t>();
#pragma unroll
                for (int e0 = 0; e0 < NT; e0 += 4) {
                    i4e::simd<int32_t, 64> aw = 0;
                    i4e::simd<float, 4> activation_scale = 0.f;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        if (e0 + e < T_actual) {
                            const uint8_t* raw = reinterpret_cast<const uint8_t*>(acts + (size_t) (t0 + e0 + e) * KB + kb);
                            i4e::simd<uint32_t, 8> offsets(4, 4);
                            auto u = i4e::gather<int32_t, 8>(reinterpret_cast<const int32_t*>(raw), offsets);
                            aw.template select<4, 1>(e * 16) = u.template select<4, 1>(0);
                            aw.template select<4, 1>(e * 16 + 12) = u.template select<4, 1>(4);
                            i4e::simd<uint16_t, 1> dsbits = reinterpret_cast<const uint16_t*>(raw)[0];
                            i4e::simd<float, 1> dsvalue = dsbits.template bit_cast_view<sycl::half>().read();
                            activation_scale[e] = dsvalue[0];
                        }
                    }
                    i4e::simd<int8_t, 256> A = aw.template bit_cast_view<int8_t>();
                    i4e::simd<int32_t, 128> zero = 0;
                    auto dots = i4e::xmx::dpas<8, 8, int32_t>(zero, B, A);
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float ds = activation_scale[e];
                        const i4e::simd<float, 16> factor = d * ds;
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            i4e::simd<int32_t, 16> ci = dots.template select<16, 1>(e * 32 + half * 16);
                            i4e::simd<float, 16> dot = ci;
                            i4e::simd<float, 16> term = factor * dot;
                            term.merge(0.f, !valid);
                            const i4e::simd<float, 16> next = acc[half][e0 + e] + term;
                            acc[half][e0 + e].merge(next, valid);
                        }
                    }
                }
            }
#pragma unroll
            for (int half = 0; half < 2; ++half) {
#pragma unroll
                for (int e = 0; e < NT; ++e)
                    i4e::slm_block_store<float, 16>(((sid * 2 + half) * NT + e) * 64, acc[half][e]);
            }
            i4e::barrier();
            if (sid < T_actual) {
                i4e::simd<float, 16> partial[16];
#pragma unroll
                for (int v = 0; v < 16; ++v)
                    partial[v] = i4e::slm_block_load<float, 16>((v * NT + sid) * 64) +
                                 i4e::slm_block_load<float, 16>(((v + 16) * NT + sid) * 64);
#pragma unroll
                for (int off = 8; off; off /= 2) {
#pragma unroll
                    for (int v = 0; v < off; ++v) partial[v] += partial[v + off];
                }
                float* yt = y + (size_t) (t0 + sid) * (size_t) N;
                i4e::scatter<float, 16>(yt, row * 4u, partial[0], valid);
            }
        });
}
}

bool b60_mtp_q8_wide_soa_probe(const void* w, const void* x, float* y, int K, int N, int T, void* stream) {
    if (T <= 8 || N % 16 != 0 || N <= 0) return false;
    auto* q = strata::q_of(stream);
    const auto* weights = static_cast<const uint8_t*>(w);
    const auto* acts = static_cast<const Q81Block*>(x);
    if (K == 2560) { mtp_q8_wide_soa_launch<80>(weights, acts, y, N, T, q); return true; }
    if (K == 6144) { mtp_q8_wide_soa_launch<192>(weights, acts, y, N, T, q); return true; }
    if (K == 640)  { mtp_q8_wide_soa_launch<20>(weights, acts, y, N, T, q); return true; }
    if (K == 2048) { mtp_q8_wide_soa_launch<64>(weights, acts, y, N, T, q); return true; }
    if (K == 4096) { mtp_q8_wide_soa_launch<128>(weights, acts, y, N, T, q); return true; }
    if (K == 512)  { mtp_q8_wide_soa_launch<16>(weights, acts, y, N, T, q); return true; }
    return false;
}

#ifdef STRATA_Q4S_BMG_AOT
bool q4s_prompt_q8(const void* weight, int rows, int cols, uint16_t* out, void* stream) {
    if (rows <= 0 || rows % 16 || cols <= 0 || cols % 256 || !out ||
        reinterpret_cast<uintptr_t>(out) % alignof(sycl::half4)) return false;
    auto* q = strata::q_of(stream);
#ifdef STRATA_Q4_LITE
    size_t scale_offset = 0;
#endif
    const auto* packed = static_cast<const uint8_t*>(
#ifdef STRATA_Q4_LITE
        b60_cached_mtp_q8_weight(weight, rows, cols, 1, int(dpct::get_device_id(q->get_device())), &scale_offset));
#else
        b60_cached_mtp_q8_weight(weight, rows, cols, 1, int(dpct::get_device_id(q->get_device()))));
#endif
    if (!packed) return false;
    // The verifier reads 16 rows of four codes each. Keep those reads
    // contiguous, then transpose 16 x 8 blocks in SLM for contiguous FP16
    // writes. One work-group covers 16 rows and 256 columns.
    constexpr int width = 8, threads = 16 * width;
    const int blocks = cols / 32;
    strata::kprof::kp(q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half4, 1> tile(threads * 9, h);
        h.parallel_for(sycl::nd_range<1>(size_t(rows) * blocks, threads),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int tid = int(it.get_local_linear_id()), lane = tid & 15;
            const int first = int(it.get_group_linear_id()) * width;
#ifdef STRATA_Q4_LITE
            const size_t index = first + tid / 16;
            const auto* src = packed + (scale_offset ? index * 512 : index * 544 + 32);
            const auto* scales = packed + (scale_offset ? scale_offset + index * 32 : index * 544);
            const auto* codes = reinterpret_cast<const sycl::vec<int8_t, 4>*>(src);
            const float d = float(reinterpret_cast<const sycl::half*>(scales)[lane]);
#else
            const auto* src = packed + size_t(first + tid / 16) * 544;
            const auto* codes = reinterpret_cast<const sycl::vec<int8_t, 4>*>(src + 32);
            const float d = float(reinterpret_cast<const sycl::half*>(src)[lane]);
#endif
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const auto v = codes[16 * p + lane].convert<float>() * d;
                tile[(lane * width + tid / 16) * 9 + p] = v.convert<sycl::half, sycl::rounding_mode::rte>();
            }
            sycl::group_barrier(it.get_group());
            const int r = tid / 64, c = tid % 64;
            auto* dst = out + size_t(16 * (first / blocks) + r) * cols + (first % blocks) * 32;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                reinterpret_cast<sycl::half4*>(dst + size_t(i * 2) * cols)[c] =
                    tile[((r + i * 2) * width + c / 8) * 9 + c % 8];
        });
    });
    return true;
}

#ifdef STRATA_Q4_LITE
void qwen4_project_to_hc(const uint8_t* panel, const void* x, float* out, int tokens,
                          Qwen4HcInputs inputs, void* stream) {
    auto project = [&]<int NT>() {
        mtp_q8_multi_soa_launch<NT, 128, false, true, true>(
            panel, static_cast<const Q81Block*>(x), out, 2048, strata::q_of(stream), tokens,
            nullptr, nullptr, 0, nullptr, nullptr, {}, inputs);
    };
    if (tokens <= 4) project.template operator()<4>();
    else project.template operator()<8>();
}

bool qwen4_q8_qkv(const void* wq, const void* wk, const void* wv, const void* x,
                  float* query, float* key, float* value, int tokens, void* stream,
                  const Qwen4IndexPair* index) {
    if (!x || !query || !key || !value || !stream || tokens < 1 || tokens > 8 ||
        reinterpret_cast<uintptr_t>(x) % 64 || !qwen4_bmg::qsa() || !b60_mtp_q8_cache_requested()) return false;
    auto* q = strata::q_of(stream);
    if (!qwen4_bmg::verify(q->get_device()) || !q->is_in_order()) return false;
    const int device = int(dpct::get_device_id(q->get_device()));
    auto cache = [&](const void* w, int rows, size_t expected) -> const uint8_t* {
        size_t offset = 0;
        const auto* p = b60_cached_mtp_q8_weight(w, rows, 2048, tokens, device, &offset);
        return offset == expected ? static_cast<const uint8_t*>(p) : nullptr;
    };
    const auto* a = cache(wq, 8192, 8192 * 2048);
    const auto* b = cache(wk, 512, 0);
    const auto* c = cache(wv, 512, 0);
    if (!a || !b || !c) return false;
    if (index && (!qwen4_bmg::resident() || !strata::kqp_b70::enabled(q->get_device()) ||
                  !qwen4_indexer_supported(*index, tokens, stream))) return false;
    const auto launch = [&]<int NT>() {
        if (index) {
            mtp_q8_multi_soa_launch<NT, 64, false, true, true, true, true>(
                a, static_cast<const Q81Block*>(x), query, 8192, q, tokens, b, key, 512, c, value, *index);
            return;
        }
        mtp_q8_multi_soa_launch<NT, 64, false, true, true, true>(
            a, static_cast<const Q81Block*>(x), query, 8192, q, tokens, b, key, 512, c, value);
    };
    if (tokens <= 4) launch.template operator()<4>();
    else launch.template operator()<8>();
    return true;
}

#endif
bool q4s_q8_pair(const void* w0, const void* w1, const void* x, float* y0, float* y1,
                 int cols, int rows0, int rows1, int tokens, void* stream) {
    if (cols != 2048 || rows0 <= 0 || rows1 <= 0 || (rows0 | rows1) % 16 ||
        tokens < 1 || tokens > 8 || !b60_mtp_q8_cache_requested()) return false;
    auto* q = strata::q_of(stream);
    const int device = int(dpct::get_device_id(q->get_device()));
#ifdef STRATA_Q4_LITE
    size_t oa = 0, ob = 0;
    const auto* a = static_cast<const uint8_t*>(b60_cached_mtp_q8_weight(w0, rows0, cols, tokens, device, &oa));
    const auto* b = static_cast<const uint8_t*>(b60_cached_mtp_q8_weight(w1, rows1, cols, tokens, device, &ob));
    if (!a || !b || oa || ob) return false;
#else
    const auto* a = static_cast<const uint8_t*>(b60_cached_mtp_q8_weight(w0, rows0, cols, tokens, device));
    const auto* b = static_cast<const uint8_t*>(b60_cached_mtp_q8_weight(w1, rows1, cols, tokens, device));
    if (!a || !b) return false;
#endif
    static const bool trace = std::getenv("STRATA_TRACE") != nullptr;
    if (trace)
        std::fprintf(stderr, "strata trace: Q4S paired Q8_0 projections %d + %d, %d tokens\n", rows0, rows1, tokens);
    const auto* acts = static_cast<const Q81Block*>(x);
    if (tokens == 1)
        mtp_q8_multi_soa_launch<1,64,true>(a, acts, y0, rows0, q, tokens, b, y1, rows1);
    else if (tokens == 2)
        mtp_q8_multi_soa_launch<2,64,true>(a, acts, y0, rows0, q, tokens, b, y1, rows1);
    else if (tokens <= 4)
        mtp_q8_multi_soa_launch<4,64,true>(a, acts, y0, rows0, q, tokens, b, y1, rows1);
    else
        mtp_q8_multi_soa_launch<8,64,true>(a, acts, y0, rows0, q, tokens, b, y1, rows1);
    return true;
}
#endif
#ifdef STRATA_Q4_LITE

// The in-place output and query panels keep the 512-byte code tiles
// contiguous. The ordinary 544-byte cache stays the fallback for all
// other projections and for the portable build.
static void qwen4_planar_projection(const uint8_t* weights, const void* image, float* y,
                                     int K, int N, int tokens, sycl::queue* q) {
    const auto* x = static_cast<const Q81Block*>(image);
    auto project = [&]<int Blocks>() {
#ifdef STRATA_Q4S_BMG_AOT
        // The bounded 2D read clips the inactive rows. Use this same projection
        // when the drafter returns no tokens, keeping the single-row reduction.
        if (reinterpret_cast<uintptr_t>(x) % 64 == 0 &&
            (tokens > 1 || (qwen4_bmg::resident() && qwen4_bmg::verify(q->get_device()) &&
                            strata::kqp_b70::enabled(q->get_device())))) {
            if (tokens <= 4) mtp_q8_multi_soa_launch<4, Blocks, false, true, true>(weights, x, y, N, q, tokens);
            else mtp_q8_multi_soa_launch<8, Blocks, false, true, true>(weights, x, y, N, q, tokens);
            return;
        }
#endif
        if (tokens == 1) {
            mtp_q8_soa_launch<Blocks, true>(weights, x, y, N, q);
        } else {
            if (tokens <= 4) mtp_q8_multi_soa_launch<4, Blocks, false, false, true>(weights, x, y, N, q, tokens);
            else mtp_q8_multi_soa_launch<8, Blocks, false, false, true>(weights, x, y, N, q, tokens);
        }
    };
    if (K == 4096) project.template operator()<128>();
    else project.template operator()<64>();
}
#endif

void b60_mtp_q8_multi_soa_probe(const void*w,const void*x,float*y,int K,int N,int T,void*stream){
 if(T==1){b60_mtp_q8_soa_probe(w,x,y,K,N,stream);return;}
 if(T<2||T>8||N%16||N<=0)throw std::invalid_argument("MTP multi Q8 SoA shape");
 auto*q=strata::q_of(stream);const auto*weights=static_cast<const uint8_t*>(w);const auto*acts=static_cast<const Q81Block*>(x);
 if(K==2560){if(T<=4)mtp_q8_multi_soa_launch<4,80>(weights,acts,y,N,q,T);else mtp_q8_multi_soa_launch<8,80>(weights,acts,y,N,q,T);}
 else if(K==6144){if(T<=4)mtp_q8_multi_soa_launch<4,192>(weights,acts,y,N,q,T);else mtp_q8_multi_soa_launch<8,192>(weights,acts,y,N,q,T);}
 else if(K==640){if(T<=4)mtp_q8_multi_soa_launch<4,20>(weights,acts,y,N,q,T);else mtp_q8_multi_soa_launch<8,20>(weights,acts,y,N,q,T);}
 else if(K==2048){if(T<=4)mtp_q8_multi_soa_launch<4,64>(weights,acts,y,N,q,T);else mtp_q8_multi_soa_launch<8,64>(weights,acts,y,N,q,T);}
 else if(K==4096){if(T<=4)mtp_q8_multi_soa_launch<4,128>(weights,acts,y,N,q,T);else mtp_q8_multi_soa_launch<8,128>(weights,acts,y,N,q,T);}
 else if(K==512){if(T<=4)mtp_q8_multi_soa_launch<4,16>(weights,acts,y,N,q,T);else mtp_q8_multi_soa_launch<8,16>(weights,acts,y,N,q,T);}
 else throw std::invalid_argument("MTP multi Q8 SoA columns");
}

// ================================ STRATA_KQP_B70=1: 0-ULP Direct Raw-Weight ESIMD INT8 XMX ================================
// Implemented in pure-ESIMD TU src/kernels/cuda/b70_xmx_esimd.dp.cpp for clean Xe2 AOT SPIR-V splitting.
bool b70_esimd_q8_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);
bool b70_esimd_q6k_raw_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);
bool b70_esimd_q6k_planar_mmvq(const uint8_t* ql, const uint8_t* qh, const uint8_t* sc, const void* d_half,
                               int n_in, int n_out, const void* x_q8_1, float* y, int ncols, void* stream);

bool b70_q8_xmx_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    return b70_esimd_q8_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

bool b70_q6k_xmx_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (ncols <= 8 || n_out <= 0 || n_in <= 0 || (n_in % 512) != 0) return false;
    const auto& preg = q6_planar_registry();
    if (!preg.empty()) {
        const auto found = preg.find(weights);
        if (found != preg.end()) {
            if (found->second.n_in != n_in || found->second.n_out != n_out) return false;
            const auto s = strata::q_of(stream);
            const std::size_t x_col = std::size_t(n_in / Q8K);
            for (int c0 = 0; c0 < ncols; c0 += 32) {
                const int nc = std::min(32, ncols - c0);
                const auto* x = static_cast<const Q81Block*>(x_q8_1) + std::size_t(c0) * x_col;
                float* yy = y + std::size_t(c0) * n_out;
                q6_planar_wide_launch<32>(found->second, x, yy, nc, s);
            }
            launch_check();
            return true;
        }
    }
    return b70_esimd_q6k_raw_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

} // namespace strata::kernels
#ifdef STRATA_Q4_LITE

#include "../qwen4_draft_head.hpp"

namespace strata::kernels::qwen4_draft_head {

bool lookup(const void* weights, int n, sycl::queue& q, Planes& view) {
    if (!supported(n) || !q.is_in_order() || mmvq_large_grf(&q)) return false;
    const auto found = q6_planar_registry().find(weights);
    if (found == q6_planar_registry().end()) return false;
    const auto& w = found->second;
    if (w.n_in != width || w.n_out != n) return false;
    view = {w.ql, w.qh, w.sc, w.d, n};
    return true;
}

void refine(sycl::queue& q, Planes view, const void* xq, const int32_t* indices, float* values) {
    const auto* x = static_cast<const Q81Block*>(xq);
    q.parallel_for(sycl::nd_range<3>({rows, 1, finalists * WARP}, {1, 1, 4 * WARP}),
        [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const int row = it.get_group(0), slot = it.get_global_id(2) / WARP + row * finalists;
            float v = 0.f;
            native_mmvq_q6k_planar_kernel<1, true, true>(view.low, view.high, view.scales, view.d, x + row * blocks,
                                                         &v, width, view.n, indices[slot]);
            if (it.get_local_id(2) % WARP == 0) values[slot] = v;
        });
}

} // namespace strata::kernels::qwen4_draft_head
#endif
