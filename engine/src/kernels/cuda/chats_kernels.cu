// src/kernels/cuda/chats_kernels.cu - see include/strata/kernels/chats_kernels.hpp.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Compiled without --use_fast_math, like verify_kernels.cu, whose arithmetic gdn_step_groups_split8 repeats.
#include "strata/kernels/chats_kernels.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
namespace {

constexpr int S = 128;      // the state's size (rows and columns)
constexpr int COLS = 8;     // state columns a block
constexpr int RG = 4;       // row groups: a lane holds the 32 state rows of its group for its column
constexpr int RPG = S / RG;
static_assert(S == strata::core::kCompiledGeometry.ssm_state_size, "chats_kernels is compiled for core/geometry.hpp");

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

// One head's 8 columns of one chat (blockIdx.z).  Lane = row group * 8 + column.  Sums run as in gdn_step_norm_multi_kernel: fmaf over the 32 rows of a
// group, then group 0 + 1 + 2 + 3.
__global__ void __launch_bounds__(COLS * RG) gdn_step_groups_split8_kernel(GdnGroups groups, const float* hbuf_, int C, const float* gate_, const float* beta_,
                                                                          float* y_, int h_k, int h_v) {
    __shared__ __align__(16) float sk[S], sq[S];
    const int g = blockIdx.z, first = groups.first[g], n = groups.ntok[g];
    const int head = blockIdx.x, lane = threadIdx.x, lc = lane & 7, rg = lane >> 3, col = blockIdx.y * COLS + lc;
    const int qh = STRATA_GDN_QH(head, h_k, h_v), qk = S * h_k, value_dim = S * h_v;
    const size_t row_stride = (size_t) h_v * S;

    float s[RPG];
    {   // a step never writes the state: it may be loaded while the kernel before this one ends
        const float* base = groups.state[g] + ((size_t) (rg * RPG) * h_v + head) * S + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    }
    pdl_wait();
    const float* hbuf = hbuf_ + (size_t) first * C;
    const float* gate = gate_ + (size_t) first * h_v;
    const float* beta = beta_ + (size_t) first * h_v;
    float* y = y_ + (size_t) first * value_dim;

    const float inv_sqrt_s = rsqrtf((float) S);
    for (int t = 0; t < n; ++t) {
        const float* ht = hbuf + (size_t) t * C;
        *reinterpret_cast<float4*>(&sk[lane * 4]) = *reinterpret_cast<const float4*>(ht + qk + qh * S + lane * 4);
        *reinterpret_cast<float4*>(&sq[lane * 4]) = *reinterpret_cast<const float4*>(ht + qh * S + lane * 4);
        __syncwarp();
        const float gt = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        const float k0 = __shfl_sync(0xffffffffu, kv, lc + 0);
        const float k1 = __shfl_sync(0xffffffffu, kv, lc + 8);
        const float k2 = __shfl_sync(0xffffffffu, kv, lc + 16);
        const float k3 = __shfl_sync(0xffffffffu, kv, lc + 24);
        const float kv_col = k0 + k1 + k2 + k3;
        const float delta = (ht[2 * qk + head * S + col] - gt * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(gt, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        const float o0 = __shfl_sync(0xffffffffu, o, lc + 0);
        const float o1 = __shfl_sync(0xffffffffu, o, lc + 8);
        const float o2 = __shfl_sync(0xffffffffu, o, lc + 16);
        const float o3 = __shfl_sync(0xffffffffu, o, lc + 24);
        if (rg == 0) y[(size_t) t * value_dim + head * S + col] = (o0 + o1 + o2 + o3) * inv_sqrt_s;
    }
    // no early trigger: the next kernel starts when this grid is done
}

// One cell and head per block row; K in the lower half of the threads, V in the upper.
__global__ void kv_copy_cells_q8_kernel(KvQ8Pools from, KvQ8Pools to, long long cell0, int kv_heads, int head_dim, int page_size, int groups) {
    const long long cell = cell0 + blockIdx.x;
    const int h = blockIdx.y;
    const long long a = ((long long) from.page_table[cell / page_size] * kv_heads + h) * page_size + cell % page_size;
    const long long b = ((long long) to.page_table[cell / page_size] * kv_heads + h) * page_size + cell % page_size;
    const int words = head_dim / 4;
    for (int i = threadIdx.x; i < words; i += blockDim.x) {
        reinterpret_cast<uint32_t*>(to.k_q + b * head_dim)[i] = reinterpret_cast<const uint32_t*>(from.k_q + a * head_dim)[i];
        reinterpret_cast<uint32_t*>(to.v_q + b * head_dim)[i] = reinterpret_cast<const uint32_t*>(from.v_q + a * head_dim)[i];
    }
    for (int i = threadIdx.x; i < groups; i += blockDim.x) {
        to.k_scale[b * groups + i] = from.k_scale[a * groups + i];
        to.v_scale[b * groups + i] = from.v_scale[a * groups + i];
    }
}

}  // namespace

bool gdn_step_groups_split8_ok() {
    static std::atomic<int> cache[64]{};   // 0: unknown, 1: no, 2: yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int c = cache[dev].load(std::memory_order_relaxed);
    if (c == 0) {
        cudaFuncAttributes fa{};
        const bool ok = cudaFuncGetAttributes(&fa, gdn_step_groups_split8_kernel) == cudaSuccess && fa.binaryVersion >= 75;
        if (!ok) (void) cudaGetLastError();
        cache[dev].store(c = ok ? 2 : 1, std::memory_order_relaxed);
    }
    return c == 2;
}

void gdn_step_groups_split8(const GdnGroups& groups, const float* h, int conv_channels, const float* gate, const float* beta, float* y, int h_k, int h_v,
                            void* stream) {
    if (groups.n < 1 || groups.n > kGdnGroupsMax || !h || !gate || !beta || !y || h_k <= 0 || h_v <= 0 || h_v % h_k || (((uintptr_t) h | (uintptr_t) conv_channels * 4) & 15u) != 0) {
        std::fprintf(stderr, "gdn_step_groups_split8: invalid arguments\n");
        std::exit(1);
    }
    launch_pdl(gdn_step_groups_split8_kernel, dim3((unsigned) h_v, S / COLS, (unsigned) groups.n), dim3(COLS * RG), 0, (cudaStream_t) stream, groups, h, conv_channels, gate,
               beta, y, h_k, h_v);
    check("gdn_step_groups_split8");
}

void kv_copy_cells_q8(const KvQ8Pools& from, const KvQ8Pools& to, int64_t cell0, int64_t n, int kv_heads, int head_dim, int page_size, void* stream) {
    if (n <= 0) return;
    if (cell0 < 0 || !from.k_q || !from.v_q || !from.k_scale || !from.v_scale || !from.page_table || !to.k_q || !to.v_q || !to.k_scale || !to.v_scale || !to.page_table ||
        kv_heads <= 0 || head_dim <= 0 || head_dim % KV_Q8_GROUP || page_size <= 0) {
        std::fprintf(stderr, "kv_copy_cells_q8: invalid arguments\n");
        std::exit(1);
    }
    for (int64_t at = 0; at < n; at += 32768)
        kv_copy_cells_q8_kernel<<<dim3((unsigned) (n - at < 32768 ? n - at : 32768), (unsigned) kv_heads), 64, 0, (cudaStream_t) stream>>>(
            from, to, (long long) (cell0 + at), kv_heads, head_dim, page_size, head_dim / KV_Q8_GROUP);
    check("kv_copy_cells_q8");
}
#endif

}  // namespace strata::kernels
