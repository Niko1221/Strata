// ncx_iq_experts.cuh - Cleanroom GSQ-RCO IQ* / R4 MoE expert kernels for CUDA:
//   1. Single-token / per-pair Q8_1 dp4a W1 (fused relu^2 + Q8_1 epilogue) & W2 (with ReLU^2 zero-block skip)
//   2. Zero-sync, CUDA-Graph-capturable deduplicated T=2..8 speculative verify W1/W2 (100% bit-exact with T=1!)
//   3. Grouped INT8 Tensor Core (mma.sync m16n8k32 / m16n8k16, sm_80+) + grouped dp4a (sm_70/sm_75) prefill (T>=32)
// Included by ncx_kernels.cu inside namespace ncx (after ncx_iq_repack.cuh and ncx_expert_grouped.inc).
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

namespace iqexp {

constexpr int MAX_VP = 80;  // max T=8 * TOPK=10

struct VerifyBuf {
    int* it_exp = nullptr;
    int* it_cnt = nullptr;
    int* it_p   = nullptr;
    int* n_it   = nullptr;
    bool ready  = false;
};
static VerifyBuf g_vb[16];

inline VerifyBuf* ensure_vbuf(cudaStream_t st = nullptr) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
    dev &= 15;
    VerifyBuf& v = g_vb[dev];
    if (v.ready) return &v;
    if (st != nullptr) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
            return nullptr;
        }
    }
    if (cudaMalloc(&v.it_exp, MAX_VP * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&v.it_cnt, MAX_VP * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&v.it_p,   MAX_VP * 4 * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&v.n_it,   sizeof(int)) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    v.ready = true;
    return &v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ============================================================================
// 1. Per-Pair Q8_1 dp4a W1 (fused relu^2 + Q8_1 epilogue -> sc.aq[p*8192]) & W2
//    sc.aq layout per pair (8192 B): [0..4095] int8 xq, [4096..5119] float2 xd[128]
// ============================================================================
template <int CODE>
__device__ __forceinline__ void w1_chunk_1(const uint8_t* __restrict__ base, int chunk, int warp, int lane,
                                           const int8_t* __restrict__ xq, const float2* __restrict__ xd,
                                           float* __restrict__ hs) {
    constexpr int SBB = (CODE == DC_IQ1_S) ? 50 : (CODE == DC_IQ1_M) ? 56 : (CODE == DC_IQ2_XXS) ? 66 : (CODE == DC_IQ2_XS) ? 74 :
                        (CODE == DC_IQ2_S) ? 82 : (CODE == DC_IQ3_XXS) ? 98 : (CODE == DC_IQ3_S) ? 110 :
                        (CODE == DC_IQ4_XS) ? 136 : (CODE == DC_Q4_K) ? 144 : (CODE == DC_Q8_0) ? 272 : 144;
    const int r0 = chunk * 64 + warp * 8;
    #pragma unroll 1
    for (int r = 0; r < 8; r += 2) {
        const uint8_t* row0 = base + (size_t)(r0 + r + 0) * (size_t)(3 * SBB);
        const uint8_t* row1 = row0 + (size_t)(3 * SBB);
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (int sbi = 0; sbi < 3; ++sbi) {
            IqLaneW w0, w1;
            iq_decode_lane<CODE>(row0 + (size_t)sbi * SBB, lane, w0);
            iq_decode_lane<CODE>(row1 + (size_t)sbi * SBB, lane, w1);
            a0 += iq_lane_dot_q8<CODE>(w0, xq + sbi * 256, xd + sbi * 8, lane);
            a1 += iq_lane_dot_q8<CODE>(w1, xq + sbi * 256, xd + sbi * 8, lane);
        }
        a0 = warp_sum_f32(a0);
        a1 = warp_sum_f32(a1);
        if (lane == 0) {
            hs[warp * 8 + r + 0] = a0;
            hs[warp * 8 + r + 1] = a1;
        }
    }
}

__global__ void __launch_bounds__(256) k_iq_w1_single(
    const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
    const __nv_bfloat16* __restrict__ zb, int K10, float clamp_scale, int8_t* __restrict__ aq) {
    constexpr int COLS = 768;
    __shared__ __align__(16) int8_t xq[COLS];
    __shared__ __align__(16) float2 xd[COLS / 32];
    __shared__ __align__(16) float hs[64];

    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;
    const int t = p / K10;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int chunk = blockIdx.x;

    if (warp < COLS / 128) {
        const __nv_bfloat16* zr = zb + (size_t)t * COLS + warp * 128 + lane * 4;
        float v[4] = {__bfloat162float(zr[0]), __bfloat162float(zr[1]),
                      __bfloat162float(zr[2]), __bfloat162float(zr[3])};
        uint32_t qw;
        float2 ds;
        iq_quant32_warp(v, lane, qw, ds);
        *reinterpret_cast<uint32_t*>(xq + warp * 128 + lane * 4) = qw;
        if ((lane & 7) == 0) xd[warp * 4 + (lane >> 3)] = ds;
    }
    __syncthreads();

    switch (d.c1) {
        case DC_IQ1_S:        w1_chunk_1<DC_IQ1_S>(d.base, chunk, warp, lane, xq, xd, hs); break;
        case DC_IQ1_M:        w1_chunk_1<DC_IQ1_M>(d.base, chunk, warp, lane, xq, xd, hs); break;
        case DC_IQ2_XXS:      w1_chunk_1<DC_IQ2_XXS>(d.base, chunk, warp, lane, xq, xd, hs); break;
        case DC_IQ2_XS:       w1_chunk_1<DC_IQ2_XS>(d.base, chunk, warp, lane, xq, xd, hs); break;
        case DC_IQ2_S:        w1_chunk_1<DC_IQ2_S>(d.base, chunk, warp, lane, xq, xd, hs); break;
        case DC_IQ3_XXS:      w1_chunk_1<DC_IQ3_XXS>(d.base, chunk, warp, lane, xq, xd, hs); break;
        case DC_IQ3_S:        w1_chunk_1<DC_IQ3_S>(d.base, chunk, warp, lane, xq, xd, hs); break;
        case DC_IQ4_XS:       w1_chunk_1<DC_IQ4_XS>(d.base, chunk, warp, lane, xq, xd, hs); break;
        case DC_Q4_K:         w1_chunk_1<DC_Q4_K>(d.base, chunk, warp, lane, xq, xd, hs); break;
        case DC_Q8_0:         w1_chunk_1<DC_Q8_0>(d.base, chunk, warp, lane, xq, xd, hs); break;
        case DC_R4_IQ3S_32:   w1_chunk_1<DC_R4_IQ3S_32>(d.base, chunk, warp, lane, xq, xd, hs); break;
        case DC_R4_IQ3XXS_32: w1_chunk_1<DC_R4_IQ3XXS_32>(d.base, chunk, warp, lane, xq, xd, hs); break;
        case DC_R4_IQ2_32:    w1_chunk_1<DC_R4_IQ2_32>(d.base, chunk, warp, lane, xq, xd, hs); break;
        case DC_R4_IQ1_32:    w1_chunk_1<DC_R4_IQ1_32>(d.base, chunk, warp, lane, xq, xd, hs); break;
        case DC_R4_IQ2_16:    w1_chunk_1<DC_R4_IQ2_16>(d.base, chunk, warp, lane, xq, xd, hs); break;
        case DC_R4_IQ1_16:    w1_chunk_1<DC_R4_IQ1_16>(d.base, chunk, warp, lane, xq, xd, hs); break;
        default: break;
    }
    __syncthreads();

    if (warp == 0) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        if (lane < 16) {
            const float4 hv = *reinterpret_cast<const float4*>(hs + lane * 4);
            v[0] = act_relu2(hv.x, clamp_scale);
            v[1] = act_relu2(hv.y, clamp_scale);
            v[2] = act_relu2(hv.z, clamp_scale);
            v[3] = act_relu2(hv.w, clamp_scale);
        }
        uint32_t qw;
        float2 ds;
        iq_quant32_warp(v, lane, qw, ds);
        if (lane < 16) {
            int8_t* ap = aq + (size_t)p * 8192;
            *reinterpret_cast<uint32_t*>(ap + chunk * 64 + lane * 4) = qw;
            if ((lane & 7) == 0) reinterpret_cast<float2*>(ap + 4096)[chunk * 2 + (lane >> 3)] = ds;
        }
    }
}

template <int CODE>
__device__ __forceinline__ bool iq_lane_x_nonzero(const int8_t* __restrict__ xq_sb,
                                                  const float2* __restrict__ xd_sb, int lane) {
    const int ib = lane >> 2;
    if (xd_sb[ib].x == 0.0f) return false;
    if constexpr (CODE == DC_Q4_K) {
        return true;  // Q4_K subtracts w.s1 * xd.y (32-elem sub-block sum)
    } else if constexpr (CODE >= DC_R4_IQ3S_32 && CODE <= DC_R4_IQ1_16) {
        const int sub = lane & 3;
        const int x0 = *reinterpret_cast<const int*>(xq_sb + ib * 32 + sub * 4);
        const int x1 = *reinterpret_cast<const int*>(xq_sb + ib * 32 + 16 + sub * 4);
        return (x0 | x1) != 0;
    } else {
        const int2 x01 = *reinterpret_cast<const int2*>(xq_sb + lane * 8);
        return (x01.x | x01.y) != 0;
    }
}

template <int CODE, int RW>
__device__ __forceinline__ void w2_rows_1(const uint8_t* __restrict__ base, int r0, int lane,
                                          const int8_t* __restrict__ xq, const float2* __restrict__ xd,
                                          float (&acc)[RW]) {
    constexpr int SBB = (CODE == DC_IQ1_S) ? 50 : (CODE == DC_IQ1_M) ? 56 : (CODE == DC_IQ2_XXS) ? 66 : (CODE == DC_IQ2_XS) ? 74 :
                        (CODE == DC_IQ2_S) ? 82 : (CODE == DC_IQ3_XXS) ? 98 : (CODE == DC_IQ3_S) ? 110 :
                        (CODE == DC_IQ4_XS) ? 136 : (CODE == DC_Q4_K) ? 144 : (CODE == DC_Q8_0) ? 272 : 144;
    #pragma unroll 1
    for (int sbi = 0; sbi < 16; ++sbi) {
        const bool nz = iq_lane_x_nonzero<CODE>(xq + sbi * 256, xd + sbi * 8, lane);
        if (!__any_sync(0xffffffffu, nz)) continue;
        if (nz) {
            #pragma unroll
            for (int j = 0; j < RW; ++j) {
                const uint8_t* sb = base + ((size_t)(r0 + j) * 16 + (size_t)sbi) * (size_t)SBB;
                IqLaneW w;
                iq_decode_lane<CODE>(sb, lane, w);
                acc[j] += iq_lane_dot_q8<CODE>(w, xq + sbi * 256, xd + sbi * 8, lane);
            }
        }
    }
}

template <int RW>
__global__ void __launch_bounds__(256) k_iq_w2_single(
    const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
    const int8_t* __restrict__ aq, float* __restrict__ y) {
    constexpr int ROWS = 768, COLS = 4096;
    __shared__ __align__(16) int8_t xq[COLS];
    __shared__ __align__(16) float2 xd[COLS / 32];

    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r0 = blockIdx.x * (8 * RW) + warp * RW;

    const int8_t* ap = aq + (size_t)p * 8192;
    *reinterpret_cast<uint4*>(xq + tid * 16) = *reinterpret_cast<const uint4*>(ap + tid * 16);
    if (tid < 128) xd[tid] = reinterpret_cast<const float2*>(ap + 4096)[tid];
    __syncthreads();

    float acc[RW];
    #pragma unroll
    for (int j = 0; j < RW; ++j) acc[j] = 0.0f;

    const uint8_t* base = d.base + d.w2off;
    switch (d.c2) {
        case DC_IQ1_S:        w2_rows_1<DC_IQ1_S, RW>(base, r0, lane, xq, xd, acc); break;
        case DC_IQ1_M:        w2_rows_1<DC_IQ1_M, RW>(base, r0, lane, xq, xd, acc); break;
        case DC_IQ2_XXS:      w2_rows_1<DC_IQ2_XXS, RW>(base, r0, lane, xq, xd, acc); break;
        case DC_IQ2_XS:       w2_rows_1<DC_IQ2_XS, RW>(base, r0, lane, xq, xd, acc); break;
        case DC_IQ2_S:        w2_rows_1<DC_IQ2_S, RW>(base, r0, lane, xq, xd, acc); break;
        case DC_IQ3_XXS:      w2_rows_1<DC_IQ3_XXS, RW>(base, r0, lane, xq, xd, acc); break;
        case DC_IQ3_S:        w2_rows_1<DC_IQ3_S, RW>(base, r0, lane, xq, xd, acc); break;
        case DC_IQ4_XS:       w2_rows_1<DC_IQ4_XS, RW>(base, r0, lane, xq, xd, acc); break;
        case DC_Q4_K:         w2_rows_1<DC_Q4_K, RW>(base, r0, lane, xq, xd, acc); break;
        case DC_Q8_0:         w2_rows_1<DC_Q8_0, RW>(base, r0, lane, xq, xd, acc); break;
        case DC_R4_IQ3S_32:   w2_rows_1<DC_R4_IQ3S_32, RW>(base, r0, lane, xq, xd, acc); break;
        case DC_R4_IQ3XXS_32: w2_rows_1<DC_R4_IQ3XXS_32, RW>(base, r0, lane, xq, xd, acc); break;
        case DC_R4_IQ2_32:    w2_rows_1<DC_R4_IQ2_32, RW>(base, r0, lane, xq, xd, acc); break;
        case DC_R4_IQ1_32:    w2_rows_1<DC_R4_IQ1_32, RW>(base, r0, lane, xq, xd, acc); break;
        case DC_R4_IQ2_16:    w2_rows_1<DC_R4_IQ2_16, RW>(base, r0, lane, xq, xd, acc); break;
        case DC_R4_IQ1_16:    w2_rows_1<DC_R4_IQ1_16, RW>(base, r0, lane, xq, xd, acc); break;
        default: break;
    }

    #pragma unroll
    for (int j = 0; j < RW; ++j) {
        const float v = warp_sum_f32(acc[j]);
        if (lane == 0) y[(size_t)p * ROWS + r0 + j] = v;
    }
}

static int g_iq_dedup_default = 0;  // P10/P20: default OFF on fast-link CUDA; enabled selectively on slow-link IQ3_S or via NCX_IQ_DEDUP=1

// ============================================================================
// 2. Deduplicated T=2..8 Speculative Verify W1/W2 (100% bit-exact with T=1!)
// ============================================================================
// Parallel warp-cooperative grouping (up to MAX_VP=80 pairs -> groups of <=4 pairs per expert).
__global__ void __launch_bounds__(128) k_group_verify_iq(
    const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl, int np,
    int* __restrict__ it_exp, int* __restrict__ it_cnt, int* __restrict__ it_p, int* __restrict__ n_it) {
    __shared__ int s_e[MAX_VP], s_p[MAX_VP], s_rank[MAX_VP], s_grp[MAX_VP];
    __shared__ int s_n;
    const int tid = threadIdx.x;
    if (tid < np) {
        const int p = pl ? pl[tid] : tid;
        const int e = ids[p];
        s_p[tid] = p;
        s_e[tid] = (tab[e].base != nullptr) ? e : -1;
    }
    if (tid == 0) s_n = 0;
    __syncthreads();
    // Each valid pair finds its occurrence index `occ` among earlier identical experts in parallel!
    if (tid < np) {
        const int e = s_e[tid];
        if (e >= 0) {
            int occ = 0;
            for (int j = 0; j < tid; ++j) if (s_e[j] == e) ++occ;
            s_rank[tid] = occ;
            if ((occ & 3) == 0) s_grp[tid] = atomicAdd(&s_n, 1);
            else s_grp[tid] = -1;
        } else {
            s_rank[tid] = -1;
            s_grp[tid] = -1;
        }
    }
    __syncthreads();
    const int n = s_n;
    if (tid == 0) *n_it = n;
    if (tid < n) it_cnt[tid] = 0;
    __syncthreads();
    if (tid < np && s_e[tid] >= 0) {
        const int e = s_e[tid];
        const int occ = s_rank[tid];
        const int lead_occ = occ & ~3;
        int g = s_grp[tid];
        if (g < 0) {
            for (int j = 0; j < tid; ++j) {
                if (s_e[j] == e && s_rank[j] == lead_occ) { g = s_grp[j]; break; }
            }
        }
        const int slot = occ & 3;
        if (slot == 0) it_exp[g] = e;
        it_p[g * 4 + slot] = s_p[tid];
        atomicMax(&it_cnt[g], slot + 1);
    }
}

template <int CODE>
__device__ __forceinline__ void w1_chunk_dedup(
    const uint8_t* __restrict__ base, int chunk, int warp, int lane, int cnt,
    const int8_t (&xq)[4][768], const float2 (&xd)[4][24], float (&hs)[4][64]) {
    constexpr int SBB = (CODE == DC_IQ1_S) ? 50 : (CODE == DC_IQ1_M) ? 56 : (CODE == DC_IQ2_XXS) ? 66 : (CODE == DC_IQ2_XS) ? 74 :
                        (CODE == DC_IQ2_S) ? 82 : (CODE == DC_IQ3_XXS) ? 98 : (CODE == DC_IQ3_S) ? 110 :
                        (CODE == DC_IQ4_XS) ? 136 : (CODE == DC_Q4_K) ? 144 : (CODE == DC_Q8_0) ? 272 : 144;
    const int r0 = chunk * 64 + warp * 8;
    #pragma unroll 1
    for (int r = 0; r < 8; ++r) {
        const uint8_t* rowp = base + (size_t)(r0 + r) * (size_t)(3 * SBB);
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int sbi = 0; sbi < 3; ++sbi) {
            IqLaneW w;
            iq_decode_lane<CODE>(rowp + (size_t)sbi * SBB, lane, w);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (q < cnt) acc[q] += iq_lane_dot_q8<CODE>(w, xq[q] + sbi * 256, xd[q] + sbi * 8, lane);
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (q < cnt) {
                const float v = warp_sum_f32(acc[q]);
                if (lane == 0) hs[q][warp * 8 + r] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_iq_w1_dedup(
    const ExpDesc* __restrict__ tab, const int* __restrict__ it_exp, const int* __restrict__ it_cnt,
    const int* __restrict__ it_p, const int* __restrict__ n_it,
    const __nv_bfloat16* __restrict__ zb, int K10, float clamp_scale, int8_t* __restrict__ aq) {
    const int it = (int)blockIdx.y;
    if (it >= *n_it) return;
    const ExpDesc d = tab[it_exp[it]];
    if (d.base == nullptr) return;
    const int cnt = it_cnt[it];

    constexpr int COLS = 768;
    __shared__ __align__(16) int8_t xq[4][COLS];
    __shared__ __align__(16) float2 xd[4][COLS / 32];
    __shared__ __align__(16) float hs[4][64];

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int chunk = (int)blockIdx.x;

    if (warp < COLS / 128) {
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const int tok = it_p[it * 4 + q] / K10;
            const __nv_bfloat16* zr = zb + (size_t)tok * COLS + warp * 128 + lane * 4;
            float v[4] = {__bfloat162float(zr[0]), __bfloat162float(zr[1]),
                          __bfloat162float(zr[2]), __bfloat162float(zr[3])};
            uint32_t qw;
            float2 ds;
            iq_quant32_warp(v, lane, qw, ds);
            *reinterpret_cast<uint32_t*>(&xq[q][warp * 128 + lane * 4]) = qw;
            if ((lane & 7) == 0) xd[q][warp * 4 + (lane >> 3)] = ds;
        }
    }
    __syncthreads();

    switch (d.c1) {
        case DC_IQ1_S:        w1_chunk_dedup<DC_IQ1_S>(d.base, chunk, warp, lane, cnt, xq, xd, hs); break;
        case DC_IQ1_M:        w1_chunk_dedup<DC_IQ1_M>(d.base, chunk, warp, lane, cnt, xq, xd, hs); break;
        case DC_IQ2_XXS:      w1_chunk_dedup<DC_IQ2_XXS>(d.base, chunk, warp, lane, cnt, xq, xd, hs); break;
        case DC_IQ2_XS:       w1_chunk_dedup<DC_IQ2_XS>(d.base, chunk, warp, lane, cnt, xq, xd, hs); break;
        case DC_IQ2_S:        w1_chunk_dedup<DC_IQ2_S>(d.base, chunk, warp, lane, cnt, xq, xd, hs); break;
        case DC_IQ3_XXS:      w1_chunk_dedup<DC_IQ3_XXS>(d.base, chunk, warp, lane, cnt, xq, xd, hs); break;
        case DC_IQ3_S:        w1_chunk_dedup<DC_IQ3_S>(d.base, chunk, warp, lane, cnt, xq, xd, hs); break;
        case DC_IQ4_XS:       w1_chunk_dedup<DC_IQ4_XS>(d.base, chunk, warp, lane, cnt, xq, xd, hs); break;
        case DC_Q4_K:         w1_chunk_dedup<DC_Q4_K>(d.base, chunk, warp, lane, cnt, xq, xd, hs); break;
        case DC_Q8_0:         w1_chunk_dedup<DC_Q8_0>(d.base, chunk, warp, lane, cnt, xq, xd, hs); break;
        case DC_R4_IQ3S_32:   w1_chunk_dedup<DC_R4_IQ3S_32>(d.base, chunk, warp, lane, cnt, xq, xd, hs); break;
        case DC_R4_IQ3XXS_32: w1_chunk_dedup<DC_R4_IQ3XXS_32>(d.base, chunk, warp, lane, cnt, xq, xd, hs); break;
        case DC_R4_IQ2_32:    w1_chunk_dedup<DC_R4_IQ2_32>(d.base, chunk, warp, lane, cnt, xq, xd, hs); break;
        case DC_R4_IQ1_32:    w1_chunk_dedup<DC_R4_IQ1_32>(d.base, chunk, warp, lane, cnt, xq, xd, hs); break;
        case DC_R4_IQ2_16:    w1_chunk_dedup<DC_R4_IQ2_16>(d.base, chunk, warp, lane, cnt, xq, xd, hs); break;
        case DC_R4_IQ1_16:    w1_chunk_dedup<DC_R4_IQ1_16>(d.base, chunk, warp, lane, cnt, xq, xd, hs); break;
        default: break;
    }
    __syncthreads();

    if (warp < cnt) {
        const int p = it_p[it * 4 + warp];
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        if (lane < 16) {
            const float4 hv = *reinterpret_cast<const float4*>(&hs[warp][lane * 4]);
            v[0] = act_relu2(hv.x, clamp_scale);
            v[1] = act_relu2(hv.y, clamp_scale);
            v[2] = act_relu2(hv.z, clamp_scale);
            v[3] = act_relu2(hv.w, clamp_scale);
        }
        uint32_t qw;
        float2 ds;
        iq_quant32_warp(v, lane, qw, ds);
        if (lane < 16) {
            int8_t* ap = aq + (size_t)p * 8192;
            *reinterpret_cast<uint32_t*>(ap + chunk * 64 + lane * 4) = qw;
            if ((lane & 7) == 0) reinterpret_cast<float2*>(ap + 4096)[chunk * 2 + (lane >> 3)] = ds;
        }
    }
}

template <int CODE, int RW>
__device__ __forceinline__ void w2_stage_dedup(
    const uint8_t* __restrict__ base, int r0, int sb0, int lane, int cnt,
    const int8_t (&xq)[4][1024], const float2 (&xd)[4][32], float (&acc)[RW][4]) {
    constexpr int SBB = (CODE == DC_IQ1_S) ? 50 : (CODE == DC_IQ1_M) ? 56 : (CODE == DC_IQ2_XXS) ? 66 : (CODE == DC_IQ2_XS) ? 74 :
                        (CODE == DC_IQ2_S) ? 82 : (CODE == DC_IQ3_XXS) ? 98 : (CODE == DC_IQ3_S) ? 110 :
                        (CODE == DC_IQ4_XS) ? 136 : (CODE == DC_Q4_K) ? 144 : (CODE == DC_Q8_0) ? 272 : 144;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        unsigned qmask = 0u;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (q < cnt && iq_lane_x_nonzero<CODE>(xq[q] + u * 256, xd[q] + u * 8, lane)) qmask |= (1u << q);
        }
        if (!__any_sync(0xffffffffu, qmask != 0u)) continue;
        if (qmask != 0u) {
            #pragma unroll
            for (int j = 0; j < RW; ++j) {
                const uint8_t* sb = base + ((size_t)(r0 + j) * 16 + (size_t)(sb0 + u)) * (size_t)SBB;
                IqLaneW w;
                iq_decode_lane<CODE>(sb, lane, w);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if (qmask & (1u << q)) {
                        acc[j][q] += iq_lane_dot_q8<CODE>(w, xq[q] + u * 256, xd[q] + u * 8, lane);
                    }
                }
            }
        }
    }
}

template <int RW>
__global__ void __launch_bounds__(256) k_iq_w2_dedup(
    const ExpDesc* __restrict__ tab, const int* __restrict__ it_exp, const int* __restrict__ it_cnt,
    const int* __restrict__ it_p, const int* __restrict__ n_it,
    const int8_t* __restrict__ aq, float* __restrict__ y) {
    const int it = (int)blockIdx.y;
    if (it >= *n_it) return;
    const ExpDesc d = tab[it_exp[it]];
    if (d.base == nullptr) return;
    const int cnt = it_cnt[it];

    constexpr int ROWS = 768, COLS = 4096, KT = 1024;
    __shared__ __align__(16) int8_t xq[4][KT];
    __shared__ __align__(16) float2 xd[4][KT / 32];
    __shared__ int s_ps[4];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r0 = (int)blockIdx.x * (8 * RW) + warp * RW;
    const uint8_t* base = d.base + d.w2off;

    if (tid < 4) s_ps[tid] = (tid < cnt) ? it_p[it * 4 + tid] : 0;
    __syncthreads();

    float acc[RW][4];
    #pragma unroll
    for (int j = 0; j < RW; ++j)
        #pragma unroll
        for (int q = 0; q < 4; ++q) acc[j][q] = 0.0f;

    #pragma unroll 1
    for (int st4 = 0; st4 < COLS / KT; ++st4) {
        const int k0 = st4 * KT;
        const int sb0 = st4 * 4;
        if (tid < cnt * 64) {
            const int q = tid >> 6, c16 = tid & 63;
            const int8_t* ap = aq + (size_t)s_ps[q] * 8192;
            *reinterpret_cast<uint4*>(&xq[q][c16 * 16]) = *reinterpret_cast<const uint4*>(ap + k0 + c16 * 16);
        }
        if (tid < cnt * 32) {
            const int q = tid >> 5, sub = tid & 31;
            const float2* adp = reinterpret_cast<const float2*>(aq + (size_t)s_ps[q] * 8192 + 4096);
            xd[q][sub] = adp[st4 * 32 + sub];
        }
        __syncthreads();

        switch (d.c2) {
            case DC_IQ1_S:        w2_stage_dedup<DC_IQ1_S, RW>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_IQ1_M:        w2_stage_dedup<DC_IQ1_M, RW>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_IQ2_XXS:      w2_stage_dedup<DC_IQ2_XXS, RW>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_IQ2_XS:       w2_stage_dedup<DC_IQ2_XS, RW>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_IQ2_S:        w2_stage_dedup<DC_IQ2_S, RW>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_IQ3_XXS:      w2_stage_dedup<DC_IQ3_XXS, RW>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_IQ3_S:        w2_stage_dedup<DC_IQ3_S, RW>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_IQ4_XS:       w2_stage_dedup<DC_IQ4_XS, RW>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_Q4_K:         w2_stage_dedup<DC_Q4_K, RW>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_Q8_0:         w2_stage_dedup<DC_Q8_0, RW>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_R4_IQ3S_32:   w2_stage_dedup<DC_R4_IQ3S_32, RW>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_R4_IQ3XXS_32: w2_stage_dedup<DC_R4_IQ3XXS_32, RW>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_R4_IQ2_32:    w2_stage_dedup<DC_R4_IQ2_32, RW>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_R4_IQ1_32:    w2_stage_dedup<DC_R4_IQ1_32, RW>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_R4_IQ2_16:    w2_stage_dedup<DC_R4_IQ2_16, RW>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_R4_IQ1_16:    w2_stage_dedup<DC_R4_IQ1_16, RW>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            default: break;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < RW; ++j) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (q < cnt) {
                const float v = warp_sum_f32(acc[j][q]);
                if (lane == 0) y[(size_t)s_ps[q] * ROWS + r0 + j] = v;
            }
        }
    }
}

// ============================================================================
// 3. Grouped INT8 Tensor Core Prefill (T>=32, sm_80+) & Grouped dp4a Fallback (sm_70/sm_75)
// ============================================================================
__device__ __forceinline__ void iq_mma_s8_m16n8k32(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)c; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void iq_mma_s8_m16n8k16(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
#else
    (void)c; (void)a0; (void)a1; (void)b0;
#endif
}

// Decode 16-subblock raw IQ* row for mma.m16n8k16: tig in 0..3 -> a_lo = elems [4*tig..+3] (scale s_lo), a_hi = elems [16+4*tig..+3] (scale s_hi)
template <int CODE>
__device__ __forceinline__ void iq_tc16_row(const uint8_t* __restrict__ sb, int ib, int tig,
                                            uint32_t& a_lo, uint32_t& a_hi, float& d_sup, int& is_lo, int& is_hi) {
    const int sub_lo = tig >> 1;      // 0 or 1
    const int sub_hi = 2 + (tig >> 1); // 2 or 3
    const int h4 = tig & 1;           // 0 = low 4 bytes, 1 = high 4 bytes
    if constexpr (CODE == DC_R4_IQ2_16 || CODE == DC_R4_IQ1_16) {
        d_sup = *reinterpret_cast<const float*>(sb);
        const uint8_t scb = sb[4 + ib];
        is_lo = 1 + 2 * static_cast<int>(scb & 0x0Fu);
        is_hi = 1 + 2 * static_cast<int>(scb >> 4);
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(sb + 16 + ib * 16 + tig * 4);
        a_lo = iq_decode_r4_nib4<CODE>(raw);
        a_hi = iq_decode_r4_nib4<CODE>(raw >> 16);
    } else if constexpr (CODE == DC_IQ1_M) {
        const uint16_t s0 = iq_rd16(sb + 48), s1 = iq_rd16(sb + 50), s2 = iq_rd16(sb + 52), s3 = iq_rd16(sb + 54);
        const uint16_t d_bits = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
        d_sup = iq_fp16(d_bits) * 0.125f;
        const uint16_t sw = (ib < 2) ? s0 : (ib < 4) ? s1 : (ib < 6) ? s2 : s3;
        const int sh = 6 * (ib & 1);
        is_lo = 1 + 2 * static_cast<int>((sw >> sh) & 7u);
        is_hi = 1 + 2 * static_cast<int>((sw >> (sh + 3)) & 7u);
        const uint8_t hb0 = sb[32 + ib * 2 + 0], hb1 = sb[32 + ib * 2 + 1];
        const uint32_t idx0 = static_cast<uint32_t>(sb[ib * 4 + sub_lo]) |
                              ((sub_lo & 1) ? ((static_cast<uint32_t>(hb0) << 4) & 0x700u) : ((static_cast<uint32_t>(hb0) << 8) & 0x700u));
        const uint32_t idx1 = static_cast<uint32_t>(sb[ib * 4 + sub_hi]) |
                              ((sub_hi & 1) ? ((static_cast<uint32_t>(hb1) << 4) & 0x700u) : ((static_cast<uint32_t>(hb1) << 8) & 0x700u));
        const uint32_t b0 = (hb0 & ((sub_lo & 1) ? 0x80u : 0x08u)) ? 0x09090909u : 0x07070707u;
        const uint32_t b1 = (hb1 & ((sub_hi & 1) ? 0x80u : 0x08u)) ? 0x09090909u : 0x07070707u;
        const uint32_t g0 = __ldg(&iqtab::iq1s_grid_gpu[idx0]);
        const uint32_t g1 = __ldg(&iqtab::iq1s_grid_gpu[idx1]);
#if defined(__CUDA_ARCH__)
        a_lo = __vsub4(((h4 ? (g0 >> 4) : g0) & 0x0F0F0F0Fu) << 3, b0);
        a_hi = __vsub4(((h4 ? (g1 >> 4) : g1) & 0x0F0F0F0Fu) << 3, b1);
#else
        a_lo = 0; a_hi = 0;
#endif
    } else if constexpr (CODE == DC_IQ2_XS) {
        d_sup = iq_fp16(iq_rd16(sb)) * 0.125f;
        const uint8_t scb = sb[66 + ib];
        is_lo = 1 + 2 * static_cast<int>(scb & 0x0Fu);
        is_hi = 1 + 2 * static_cast<int>(scb >> 4);
        const uint16_t qw0 = iq_rd16(sb + 2 + (ib * 4 + sub_lo) * 2);
        const uint16_t qw1 = iq_rd16(sb + 2 + (ib * 4 + sub_hi) * 2);
        const uint64_t g0 = __ldg(&iqtab::iq2xs_grid[qw0 & 511u]);
        const uint64_t g1 = __ldg(&iqtab::iq2xs_grid[qw1 & 511u]);
        const uint8_t sg0 = __ldg(&iqtab::ksigns_iq2xs[qw0 >> 9]);
        const uint8_t sg1 = __ldg(&iqtab::ksigns_iq2xs[qw1 >> 9]);
        a_lo = iq_neg_bytes(static_cast<uint32_t>(h4 ? (g0 >> 32) : g0), iq_sign_mask4(h4 ? (sg0 >> 4) : (sg0 & 0xFu)));
        a_hi = iq_neg_bytes(static_cast<uint32_t>(h4 ? (g1 >> 32) : g1), iq_sign_mask4(h4 ? (sg1 >> 4) : (sg1 & 0xFu)));
    } else if constexpr (CODE == DC_IQ2_S) {
        d_sup = iq_fp16(iq_rd16(sb)) * 0.125f;
        const uint8_t scb = sb[74 + ib];
        is_lo = 1 + 2 * static_cast<int>(scb & 0x0Fu);
        is_hi = 1 + 2 * static_cast<int>(scb >> 4);
        const uint8_t qhb = sb[66 + ib];
        const uint32_t idx0 = static_cast<uint32_t>(sb[2 + ib * 4 + sub_lo]) | ((static_cast<uint32_t>(qhb) << (8 - 2 * sub_lo)) & 0x300u);
        const uint32_t idx1 = static_cast<uint32_t>(sb[2 + ib * 4 + sub_hi]) | ((static_cast<uint32_t>(qhb) << (8 - 2 * sub_hi)) & 0x300u);
        const uint64_t g0 = __ldg(&iqtab::iq2s_grid[idx0]);
        const uint64_t g1 = __ldg(&iqtab::iq2s_grid[idx1]);
        const uint8_t sg0 = sb[34 + ib * 4 + sub_lo];
        const uint8_t sg1 = sb[34 + ib * 4 + sub_hi];
        a_lo = iq_neg_bytes(static_cast<uint32_t>(h4 ? (g0 >> 32) : g0), iq_sign_mask4(h4 ? (sg0 >> 4) : (sg0 & 0xFu)));
        a_hi = iq_neg_bytes(static_cast<uint32_t>(h4 ? (g1 >> 32) : g1), iq_sign_mask4(h4 ? (sg1 >> 4) : (sg1 & 0xFu)));
    }
}

template <int CODE, int NT>
__device__ __forceinline__ void iq_tc_sb(
    const uint8_t* __restrict__ base, int nsb_row, int row0, int sbi, int g, int tig,
    const int8_t* __restrict__ xq, int xs, int kloc, const float2* __restrict__ xd, int d_stride, int dloc, int ntl,
    float (&acc)[NT][4]) {
    constexpr int SBB = (CODE == DC_IQ1_S) ? 50 : (CODE == DC_IQ1_M) ? 56 : (CODE == DC_IQ2_XXS) ? 66 : (CODE == DC_IQ2_XS) ? 74 :
                        (CODE == DC_IQ2_S) ? 82 : (CODE == DC_IQ3_XXS) ? 98 : (CODE == DC_IQ3_S) ? 110 :
                        (CODE == DC_IQ4_XS) ? 136 : (CODE == DC_Q4_K) ? 144 : (CODE == DC_Q8_0) ? 272 : 144;
    const uint8_t* sbA = base + ((size_t)row0 * (size_t)nsb_row + (size_t)sbi) * (size_t)SBB;
    const uint8_t* sbB = sbA + (size_t)8 * (size_t)nsb_row * (size_t)SBB;

    constexpr bool IS_16 = (CODE == DC_IQ1_M || CODE == DC_IQ2_XS || CODE == DC_IQ2_S || CODE == DC_R4_IQ2_16 || CODE == DC_R4_IQ1_16);
    constexpr bool IS_R4_32 = (CODE == DC_R4_IQ3S_32 || CODE == DC_R4_IQ3XXS_32 || CODE == DC_R4_IQ2_32 || CODE == DC_R4_IQ1_32);

    #pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        if constexpr (IS_16) {
            uint32_t a0, a2, a1, a3;
            float dA, dB;
            int sAlo, sAhi, sBlo, sBhi;
            iq_tc16_row<CODE>(sbA, ib, tig, a0, a2, dA, sAlo, sAhi);
            iq_tc16_row<CODE>(sbB, ib, tig, a1, a3, dB, sBlo, sBhi);
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                if (n < ntl) {
                    const int off = (n * 8 + g) * xs + kloc + ib * 32 + tig * 4;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xq + off);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xq + off + 16);
                    int cl[4] = {0, 0, 0, 0}, ch[4] = {0, 0, 0, 0};
                    iq_mma_s8_m16n8k16(cl, a0, a1, b0);
                    iq_mma_s8_m16n8k16(ch, a2, a3, b1);
                    const float dx0 = xd[(n * 8 + 2 * tig + 0) * d_stride + dloc + ib].x;
                    const float dx1 = xd[(n * 8 + 2 * tig + 1) * d_stride + dloc + ib].x;
                    acc[n][0] = fmaf(dA * dx0, iq_i2f_fast(sAlo * cl[0] + sAhi * ch[0]), acc[n][0]);
                    acc[n][1] = fmaf(dA * dx1, iq_i2f_fast(sAlo * cl[1] + sAhi * ch[1]), acc[n][1]);
                    acc[n][2] = fmaf(dB * dx0, iq_i2f_fast(sBlo * cl[2] + sBhi * ch[2]), acc[n][2]);
                    acc[n][3] = fmaf(dB * dx1, iq_i2f_fast(sBlo * cl[3] + sBhi * ch[3]), acc[n][3]);
                }
            }
        } else if constexpr (IS_R4_32) {
            const float dsA = (*reinterpret_cast<const float*>(sbA)) * static_cast<float>(static_cast<int>(sbA[4 + ib]));
            const float dsB = (*reinterpret_cast<const float*>(sbB)) * static_cast<float>(static_cast<int>(sbB[4 + ib]));
            const uint32_t rawA = *reinterpret_cast<const uint32_t*>(sbA + 16 + ib * 16 + tig * 4);
            const uint32_t rawB = *reinterpret_cast<const uint32_t*>(sbB + 16 + ib * 16 + tig * 4);
            const uint32_t a0 = iq_decode_r4_nib4<CODE>(rawA);
            const uint32_t a2 = iq_decode_r4_nib4<CODE>(rawA >> 16);
            const uint32_t a1 = iq_decode_r4_nib4<CODE>(rawB);
            const uint32_t a3 = iq_decode_r4_nib4<CODE>(rawB >> 16);
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                if (n < ntl) {
                    const int off = (n * 8 + g) * xs + kloc + ib * 32 + tig * 4;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xq + off);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xq + off + 16);
                    int c[4] = {0, 0, 0, 0};
                    iq_mma_s8_m16n8k32(c, a0, a1, a2, a3, b0, b1);
                    const float dx0 = xd[(n * 8 + 2 * tig + 0) * d_stride + dloc + ib].x;
                    const float dx1 = xd[(n * 8 + 2 * tig + 1) * d_stride + dloc + ib].x;
                    acc[n][0] = fmaf(dsA * dx0, iq_i2f_fast(c[0]), acc[n][0]);
                    acc[n][1] = fmaf(dsA * dx1, iq_i2f_fast(c[1]), acc[n][1]);
                    acc[n][2] = fmaf(dsB * dx0, iq_i2f_fast(c[2]), acc[n][2]);
                    acc[n][3] = fmaf(dsB * dx1, iq_i2f_fast(c[3]), acc[n][3]);
                }
            }
        } else {
            // Raw 32-val modes (DC_IQ2_XXS, DC_IQ3_XXS, DC_IQ3_S, DC_IQ4_XS, DC_Q4_K, DC_Q8_0)
            // Lane (g, tig) decodes contiguous 8 weights [32*ib + 8*tig .. +7] -> w0, w1; B loads matching int2!
            const int l_k = ib * 4 + tig;
            IqLaneW wA, wB;
            iq_decode_lane<CODE>(sbA, l_k, wA);
            iq_decode_lane<CODE>(sbB, l_k, wB);
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                if (n < ntl) {
                    const int off = (n * 8 + g) * xs + kloc + ib * 32 + tig * 8;
                    const int2 bh = *reinterpret_cast<const int2*>(xq + off);
                    int c[4] = {0, 0, 0, 0};
                    iq_mma_s8_m16n8k32(c, (uint32_t)wA.w0, (uint32_t)wB.w0, (uint32_t)wA.w1, (uint32_t)wB.w1, (uint32_t)bh.x, (uint32_t)bh.y);
                    const float2 xd0 = xd[(n * 8 + 2 * tig + 0) * d_stride + dloc + ib];
                    const float2 xd1 = xd[(n * 8 + 2 * tig + 1) * d_stride + dloc + ib];
                    acc[n][0] = fmaf(wA.s0 * xd0.x, iq_i2f_fast(c[0]), acc[n][0]);
                    acc[n][1] = fmaf(wA.s0 * xd1.x, iq_i2f_fast(c[1]), acc[n][1]);
                    acc[n][2] = fmaf(wB.s0 * xd0.x, iq_i2f_fast(c[2]), acc[n][2]);
                    acc[n][3] = fmaf(wB.s0 * xd1.x, iq_i2f_fast(c[3]), acc[n][3]);
                    if constexpr (CODE == DC_Q4_K) {
                        // Broadcast sub==0 min scale across the warp? For Q4_K, compute ml directly without sub==0 gate:
                        const float dminA = iq_fp16(iq_rd16(sbA + 2));
                        const float dminB = iq_fp16(iq_rd16(sbB + 2));
                        uint8_t scTmp, mnA, mnB;
                        iq_k4_sc_min(ib, sbA + 4, scTmp, mnA);
                        iq_k4_sc_min(ib, sbB + 4, scTmp, mnB);
                        const float mlA = dminA * static_cast<float>(mnA);
                        const float mlB = dminB * static_cast<float>(mnB);
                        acc[n][0] = fmaf(-mlA, xd0.y, acc[n][0]);
                        acc[n][1] = fmaf(-mlA, xd1.y, acc[n][1]);
                        acc[n][2] = fmaf(-mlB, xd0.y, acc[n][2]);
                        acc[n][3] = fmaf(-mlB, xd1.y, acc[n][3]);
                    }
                }
            }
        }
    }
}

template <int NT>
__device__ __forceinline__ void iq_tc_sb_dispatch(
    int code, const uint8_t* __restrict__ base, int nsb_row, int row0, int sbi, int g, int tig,
    const int8_t* __restrict__ xq, int xs, int kloc, const float2* __restrict__ xd, int d_stride, int dloc, int ntl,
    float (&acc)[NT][4]) {
    switch (code) {
        case DC_IQ1_S:        iq_tc_sb<DC_IQ1_S, NT>(base, nsb_row, row0, sbi, g, tig, xq, xs, kloc, xd, d_stride, dloc, ntl, acc); break;
        case DC_IQ1_M:        iq_tc_sb<DC_IQ1_M, NT>(base, nsb_row, row0, sbi, g, tig, xq, xs, kloc, xd, d_stride, dloc, ntl, acc); break;
        case DC_IQ2_XXS:      iq_tc_sb<DC_IQ2_XXS, NT>(base, nsb_row, row0, sbi, g, tig, xq, xs, kloc, xd, d_stride, dloc, ntl, acc); break;
        case DC_IQ2_XS:       iq_tc_sb<DC_IQ2_XS, NT>(base, nsb_row, row0, sbi, g, tig, xq, xs, kloc, xd, d_stride, dloc, ntl, acc); break;
        case DC_IQ2_S:        iq_tc_sb<DC_IQ2_S, NT>(base, nsb_row, row0, sbi, g, tig, xq, xs, kloc, xd, d_stride, dloc, ntl, acc); break;
        case DC_IQ3_XXS:      iq_tc_sb<DC_IQ3_XXS, NT>(base, nsb_row, row0, sbi, g, tig, xq, xs, kloc, xd, d_stride, dloc, ntl, acc); break;
        case DC_IQ3_S:        iq_tc_sb<DC_IQ3_S, NT>(base, nsb_row, row0, sbi, g, tig, xq, xs, kloc, xd, d_stride, dloc, ntl, acc); break;
        case DC_IQ4_XS:       iq_tc_sb<DC_IQ4_XS, NT>(base, nsb_row, row0, sbi, g, tig, xq, xs, kloc, xd, d_stride, dloc, ntl, acc); break;
        case DC_Q4_K:         iq_tc_sb<DC_Q4_K, NT>(base, nsb_row, row0, sbi, g, tig, xq, xs, kloc, xd, d_stride, dloc, ntl, acc); break;
        case DC_Q8_0:         iq_tc_sb<DC_Q8_0, NT>(base, nsb_row, row0, sbi, g, tig, xq, xs, kloc, xd, d_stride, dloc, ntl, acc); break;
        case DC_R4_IQ3S_32:   iq_tc_sb<DC_R4_IQ3S_32, NT>(base, nsb_row, row0, sbi, g, tig, xq, xs, kloc, xd, d_stride, dloc, ntl, acc); break;
        case DC_R4_IQ3XXS_32: iq_tc_sb<DC_R4_IQ3XXS_32, NT>(base, nsb_row, row0, sbi, g, tig, xq, xs, kloc, xd, d_stride, dloc, ntl, acc); break;
        case DC_R4_IQ2_32:    iq_tc_sb<DC_R4_IQ2_32, NT>(base, nsb_row, row0, sbi, g, tig, xq, xs, kloc, xd, d_stride, dloc, ntl, acc); break;
        case DC_R4_IQ1_32:    iq_tc_sb<DC_R4_IQ1_32, NT>(base, nsb_row, row0, sbi, g, tig, xq, xs, kloc, xd, d_stride, dloc, ntl, acc); break;
        case DC_R4_IQ2_16:    iq_tc_sb<DC_R4_IQ2_16, NT>(base, nsb_row, row0, sbi, g, tig, xq, xs, kloc, xd, d_stride, dloc, ntl, acc); break;
        case DC_R4_IQ1_16:    iq_tc_sb<DC_R4_IQ1_16, NT>(base, nsb_row, row0, sbi, g, tig, xq, xs, kloc, xd, d_stride, dloc, ntl, acc); break;
        default: break;
    }
}

// Latent Q8_1 quantization once per token for grouped prefill: zq[tok][768] + zd[tok][24]
__global__ void __launch_bounds__(192) k_iq_zq(const __nv_bfloat16* __restrict__ zb, int8_t* __restrict__ zq, float2* __restrict__ zd) {
    const int tok = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const __nv_bfloat16* zr = zb + (size_t)tok * 768 + warp * 128 + lane * 4;
    float v[4] = {__bfloat162float(zr[0]), __bfloat162float(zr[1]),
                  __bfloat162float(zr[2]), __bfloat162float(zr[3])};
    uint32_t qw;
    float2 ds;
    iq_quant32_warp(v, lane, qw, ds);
    *reinterpret_cast<uint32_t*>(zq + (size_t)tok * 768 + warp * 128 + lane * 4) = qw;
    if ((lane & 7) == 0) zd[(size_t)tok * 24 + warp * 4 + (lane >> 3)] = ds;
}

constexpr int IQ_TC_XS1 = 768 + 32;
constexpr int IQ_TC_XS2 = 1024 + 32;

// Grouped INT8 TC W1 with fused relu^2 + Q8_1 epilogue -> aq[p*8192] (sm_80+, zero FP32 h DRAM!)
template <int NT>
__global__ void __launch_bounds__(256) k_iq_tc_w1(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ zq, const float2* __restrict__ zd, int K10, float clamp_scale, int8_t* __restrict__ aq) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    constexpr int PLANE = (8 * NT) * IQ_TC_XS1;
    const int rtile = blockIdx.x & 31;
    const int it = blockIdx.x >> 5;
    if (it >= *ng) return;
    extern __shared__ __align__(16) int8_t sm1[];
    int8_t* xq = sm1;
    float2* xd = reinterpret_cast<float2*>(sm1 + PLANE);
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;

    for (int i = threadIdx.x; i < (8 * NT) * 48; i += 256) {
        const int q = i / 48, c16 = i - q * 48;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (q < cnt) {
            const int tok = order[s0 + q] / K10;
            v = *reinterpret_cast<const uint4*>(zq + (size_t)tok * 768 + c16 * 16);
        }
        *reinterpret_cast<uint4*>(xq + q * IQ_TC_XS1 + c16 * 16) = v;
    }
    for (int i = threadIdx.x; i < (8 * NT) * 24; i += 256) {
        const int q = i / 24, j = i - q * 24;
        xd[q * 24 + j] = (q < cnt) ? zd[(size_t)(order[s0 + q] / K10) * 24 + j] : make_float2(0.0f, 0.0f);
    }
    __syncthreads();

    const int row0 = rtile * 128 + warp * 16 + g;
    const int ntl = (cnt + 7) >> 3;
    float acc[NT][4];
    #pragma unroll
    for (int n = 0; n < NT; ++n)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[n][j] = 0.0f;

    #pragma unroll 1
    for (int sbi = 0; sbi < 3; ++sbi) {
        iq_tc_sb_dispatch<NT>(d.c1, d.base, 3, row0, sbi, g, tig, xq, IQ_TC_XS1, sbi * 256, xd, 24, sbi * 8, ntl, acc);
    }

    float* sh = reinterpret_cast<float*>(sm1);  // [8][128] = 4096 B
    const int rA = warp * 16 + g, rB = rA + 8;
    // Unrolled: a run-time n would index acc[n] dynamically, which keeps all of acc in local memory (STACK) for the MMA loop above as well.
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        if (n * 8 >= cnt) break;
        __syncthreads();
        sh[(2 * tig + 0) * 128 + rA] = acc[n][0];
        sh[(2 * tig + 1) * 128 + rA] = acc[n][1];
        sh[(2 * tig + 0) * 128 + rB] = acc[n][2];
        sh[(2 * tig + 1) * 128 + rB] = acc[n][3];
        __syncthreads();
        const int q = n * 8 + warp;
        if (q < cnt) {
            const int p = order[s0 + q];
            const float4 hv = *reinterpret_cast<const float4*>(sh + warp * 128 + lane * 4);
            float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale),
                          act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
            uint32_t qw;
            float2 ds;
            iq_quant32_warp(v, lane, qw, ds);
            int8_t* ap = aq + (size_t)p * 8192;
            *reinterpret_cast<uint32_t*>(ap + rtile * 128 + lane * 4) = qw;
            if ((lane & 7) == 0) reinterpret_cast<float2*>(ap + 4096)[rtile * 4 + (lane >> 3)] = ds;
        }
    }
#else
    (void)tab; (void)order; (void)wl_e; (void)wl_s; (void)wl_c; (void)ng; (void)zq; (void)zd; (void)K10; (void)clamp_scale; (void)aq;
#endif
}

// Grouped INT8 TC W2 (sm_80+)
template <int NT>
__global__ void __launch_bounds__(256) k_iq_tc_w2(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ aq, float* __restrict__ y) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    constexpr int ROWS = 768, COLS = 4096, PLANE = (8 * NT) * IQ_TC_XS2;
    const int it = blockIdx.x / 6;
    const int rtile = blockIdx.x - it * 6;
    if (it >= *ng) return;
    extern __shared__ __align__(16) int8_t sm2[];
    int8_t* xq = sm2;
    float2* xd = reinterpret_cast<float2*>(sm2 + PLANE);
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const uint8_t* base = d.base + d.w2off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const int row0 = rtile * 128 + warp * 16 + g;
    const int ntl = (cnt + 7) >> 3;

    float acc[NT][4];
    #pragma unroll
    for (int n = 0; n < NT; ++n)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[n][j] = 0.0f;

    #pragma unroll 1
    for (int kt = 0; kt < COLS / 1024; ++kt) {
        __syncthreads();
        for (int i = threadIdx.x; i < (8 * NT) * 64; i += 256) {
            const int q = i >> 6, c16 = i & 63;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (q < cnt) {
                const int8_t* ap = aq + (size_t)order[s0 + q] * 8192 + kt * 1024 + c16 * 16;
                v = *reinterpret_cast<const uint4*>(ap);
            }
            *reinterpret_cast<uint4*>(xq + q * IQ_TC_XS2 + c16 * 16) = v;
        }
        for (int i = threadIdx.x; i < (8 * NT) * 32; i += 256) {
            const int q = i >> 5, j = i & 31;
            if (q < cnt) {
                const float2* adp = reinterpret_cast<const float2*>(aq + (size_t)order[s0 + q] * 8192 + 4096);
                xd[q * 32 + j] = adp[kt * 32 + j];
            } else {
                xd[q * 32 + j] = make_float2(0.0f, 0.0f);
            }
        }
        __syncthreads();
        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            iq_tc_sb_dispatch<NT>(d.c2, base, 16, row0, kt * 4 + s, g, tig, xq, IQ_TC_XS2, s * 256, xd, 32, s * 8, ntl, acc);
        }
    }

    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = n * 8 + 2 * tig + (j & 1);
            if (q < cnt) y[(size_t)order[s0 + q] * ROWS + row0 + (j >> 1) * 8] = acc[n][j];
        }
    }
#else
    (void)tab; (void)order; (void)wl_e; (void)wl_s; (void)wl_c; (void)ng; (void)aq; (void)y;
#endif
}

// Grouped dp4a prefill fallback for pre-Ampere GPUs (Turing sm_75, Volta sm_70, Pascal sm_61):
// Up to 8 tokens per expert work item, decoding each weight ONCE and dotting all cnt tokens via __dp4a.
template <int CODE>
__device__ __forceinline__ void w1_dp4a_g8(
    const uint8_t* __restrict__ base, int chunk, int warp, int lane, int cnt,
    const int8_t (&xq)[8][768], const float2 (&xd)[8][24], float (&hs)[8][128]) {
    constexpr int SBB = (CODE == DC_IQ1_S) ? 50 : (CODE == DC_IQ1_M) ? 56 : (CODE == DC_IQ2_XXS) ? 66 : (CODE == DC_IQ2_XS) ? 74 :
                        (CODE == DC_IQ2_S) ? 82 : (CODE == DC_IQ3_XXS) ? 98 : (CODE == DC_IQ3_S) ? 110 :
                        (CODE == DC_IQ4_XS) ? 136 : (CODE == DC_Q4_K) ? 144 : (CODE == DC_Q8_0) ? 272 : 144;
    const int r0 = chunk * 128 + warp * 16;
    #pragma unroll 1
    for (int r = 0; r < 16; ++r) {
        const uint8_t* rowp = base + (size_t)(r0 + r) * (size_t)(3 * SBB);
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int sbi = 0; sbi < 3; ++sbi) {
            IqLaneW w;
            iq_decode_lane<CODE>(rowp + (size_t)sbi * SBB, lane, w);
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                if (q < cnt) acc[q] += iq_lane_dot_q8<CODE>(w, xq[q] + sbi * 256, xd[q] + sbi * 8, lane);
            }
        }
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            if (q < cnt) {
                const float v = warp_sum_f32(acc[q]);
                if (lane == 0) hs[q][warp * 16 + r] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_iq_dp4a_w1_g8(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ zq, const float2* __restrict__ zd, int K10, float clamp_scale, int8_t* __restrict__ aq) {
    const int rtile = blockIdx.x & 31;
    const int it = blockIdx.x >> 5;
    if (it >= *ng) return;
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const int cnt = wl_c[it], s0 = wl_s[it];
    __shared__ __align__(16) int8_t xq[8][768];
    __shared__ __align__(16) float2 xd[8][24];
    __shared__ __align__(16) float hs[8][128];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int i = tid; i < cnt * 48; i += 256) {
        const int q = i / 48, c16 = i - q * 48;
        const int tok = order[s0 + q] / K10;
        *reinterpret_cast<uint4*>(&xq[q][c16 * 16]) = *reinterpret_cast<const uint4*>(zq + (size_t)tok * 768 + c16 * 16);
    }
    for (int i = tid; i < cnt * 24; i += 256) {
        const int q = i / 24, j = i - q * 24;
        xd[q][j] = zd[(size_t)(order[s0 + q] / K10) * 24 + j];
    }
    __syncthreads();

    switch (d.c1) {
        case DC_IQ1_S:        w1_dp4a_g8<DC_IQ1_S>(d.base, rtile, warp, lane, cnt, xq, xd, hs); break;
        case DC_IQ1_M:        w1_dp4a_g8<DC_IQ1_M>(d.base, rtile, warp, lane, cnt, xq, xd, hs); break;
        case DC_IQ2_XXS:      w1_dp4a_g8<DC_IQ2_XXS>(d.base, rtile, warp, lane, cnt, xq, xd, hs); break;
        case DC_IQ2_XS:       w1_dp4a_g8<DC_IQ2_XS>(d.base, rtile, warp, lane, cnt, xq, xd, hs); break;
        case DC_IQ2_S:        w1_dp4a_g8<DC_IQ2_S>(d.base, rtile, warp, lane, cnt, xq, xd, hs); break;
        case DC_IQ3_XXS:      w1_dp4a_g8<DC_IQ3_XXS>(d.base, rtile, warp, lane, cnt, xq, xd, hs); break;
        case DC_IQ3_S:        w1_dp4a_g8<DC_IQ3_S>(d.base, rtile, warp, lane, cnt, xq, xd, hs); break;
        case DC_IQ4_XS:       w1_dp4a_g8<DC_IQ4_XS>(d.base, rtile, warp, lane, cnt, xq, xd, hs); break;
        case DC_Q4_K:         w1_dp4a_g8<DC_Q4_K>(d.base, rtile, warp, lane, cnt, xq, xd, hs); break;
        case DC_Q8_0:         w1_dp4a_g8<DC_Q8_0>(d.base, rtile, warp, lane, cnt, xq, xd, hs); break;
        case DC_R4_IQ3S_32:   w1_dp4a_g8<DC_R4_IQ3S_32>(d.base, rtile, warp, lane, cnt, xq, xd, hs); break;
        case DC_R4_IQ3XXS_32: w1_dp4a_g8<DC_R4_IQ3XXS_32>(d.base, rtile, warp, lane, cnt, xq, xd, hs); break;
        case DC_R4_IQ2_32:    w1_dp4a_g8<DC_R4_IQ2_32>(d.base, rtile, warp, lane, cnt, xq, xd, hs); break;
        case DC_R4_IQ1_32:    w1_dp4a_g8<DC_R4_IQ1_32>(d.base, rtile, warp, lane, cnt, xq, xd, hs); break;
        case DC_R4_IQ2_16:    w1_dp4a_g8<DC_R4_IQ2_16>(d.base, rtile, warp, lane, cnt, xq, xd, hs); break;
        case DC_R4_IQ1_16:    w1_dp4a_g8<DC_R4_IQ1_16>(d.base, rtile, warp, lane, cnt, xq, xd, hs); break;
        default: break;
    }
    __syncthreads();

    if (warp < cnt) {
        const int p = order[s0 + warp];
        const float4 hv = *reinterpret_cast<const float4*>(&hs[warp][lane * 4]);
        float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale),
                      act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
        uint32_t qw;
        float2 ds;
        iq_quant32_warp(v, lane, qw, ds);
        int8_t* ap = aq + (size_t)p * 8192;
        *reinterpret_cast<uint32_t*>(ap + rtile * 128 + lane * 4) = qw;
        if ((lane & 7) == 0) reinterpret_cast<float2*>(ap + 4096)[rtile * 4 + (lane >> 3)] = ds;
    }
}

template <int CODE>
__device__ __forceinline__ void w2_dp4a_g8(
    const uint8_t* __restrict__ base, int r0, int sb0, int lane, int cnt,
    const int8_t (&xq)[8][1024], const float2 (&xd)[8][32], float (&acc)[2][8]) {
    constexpr int SBB = (CODE == DC_IQ1_S) ? 50 : (CODE == DC_IQ1_M) ? 56 : (CODE == DC_IQ2_XXS) ? 66 : (CODE == DC_IQ2_XS) ? 74 :
                        (CODE == DC_IQ2_S) ? 82 : (CODE == DC_IQ3_XXS) ? 98 : (CODE == DC_IQ3_S) ? 110 :
                        (CODE == DC_IQ4_XS) ? 136 : (CODE == DC_Q4_K) ? 144 : (CODE == DC_Q8_0) ? 272 : 144;
    const int ib = lane >> 2;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        bool any_lane = false;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            if (q < cnt && xd[q][u * 8 + ib].x != 0.0f) any_lane = true;
        }
        if (!__any_sync(0xffffffffu, any_lane)) continue;
        if (any_lane) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                IqLaneW w;
                iq_decode_lane<CODE>(base + ((size_t)(r0 + j) * 16 + (size_t)(sb0 + u)) * (size_t)SBB, lane, w);
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    if (q < cnt && xd[q][u * 8 + ib].x != 0.0f) {
                        acc[j][q] += iq_lane_dot_q8<CODE>(w, xq[q] + u * 256, xd[q] + u * 8, lane);
                    }
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_iq_dp4a_w2_g8(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ aq, float* __restrict__ y) {
    const int it = blockIdx.x / 48;
    const int rtile = blockIdx.x - it * 48;
    if (it >= *ng) return;
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const int cnt = wl_c[it], s0 = wl_s[it];
    __shared__ __align__(16) int8_t xq[8][1024];
    __shared__ __align__(16) float2 xd[8][32];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r0 = rtile * 16 + warp * 2;
    const uint8_t* base = d.base + d.w2off;

    int ps[8];
    #pragma unroll
    for (int q = 0; q < 8; ++q) ps[q] = (q < cnt) ? order[s0 + q] : 0;

    float acc[2][8];
    #pragma unroll
    for (int j = 0; j < 2; ++j)
        #pragma unroll
        for (int q = 0; q < 8; ++q) acc[j][q] = 0.0f;

    #pragma unroll 1
    for (int st4 = 0; st4 < 4; ++st4) {
        const int k0 = st4 * 1024, sb0 = st4 * 4;
        for (int i = tid; i < cnt * 64; i += 256) {
            const int q = i >> 6, c16 = i & 63;
            *reinterpret_cast<uint4*>(&xq[q][c16 * 16]) = *reinterpret_cast<const uint4*>(aq + (size_t)ps[q] * 8192 + k0 + c16 * 16);
        }
        for (int i = tid; i < cnt * 32; i += 256) {
            const int q = i >> 5, sub = i & 31;
            xd[q][sub] = reinterpret_cast<const float2*>(aq + (size_t)ps[q] * 8192 + 4096)[st4 * 32 + sub];
        }
        __syncthreads();
        switch (d.c2) {
            case DC_IQ1_S:        w2_dp4a_g8<DC_IQ1_S>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_IQ1_M:        w2_dp4a_g8<DC_IQ1_M>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_IQ2_XXS:      w2_dp4a_g8<DC_IQ2_XXS>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_IQ2_XS:       w2_dp4a_g8<DC_IQ2_XS>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_IQ2_S:        w2_dp4a_g8<DC_IQ2_S>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_IQ3_XXS:      w2_dp4a_g8<DC_IQ3_XXS>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_IQ3_S:        w2_dp4a_g8<DC_IQ3_S>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_IQ4_XS:       w2_dp4a_g8<DC_IQ4_XS>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_Q4_K:         w2_dp4a_g8<DC_Q4_K>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_Q8_0:         w2_dp4a_g8<DC_Q8_0>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_R4_IQ3S_32:   w2_dp4a_g8<DC_R4_IQ3S_32>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_R4_IQ3XXS_32: w2_dp4a_g8<DC_R4_IQ3XXS_32>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_R4_IQ2_32:    w2_dp4a_g8<DC_R4_IQ2_32>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_R4_IQ1_32:    w2_dp4a_g8<DC_R4_IQ1_32>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_R4_IQ2_16:    w2_dp4a_g8<DC_R4_IQ2_16>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            case DC_R4_IQ1_16:    w2_dp4a_g8<DC_R4_IQ1_16>(base, r0, sb0, lane, cnt, xq, xd, acc); break;
            default: break;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            if (q < cnt) {
                const float v = warp_sum_f32(acc[j][q]);
                if (lane == 0) y[(size_t)ps[q] * 768 + r0 + j] = v;
            }
        }
    }
}

static int8_t* g_iq_zq[16] = {};
static float2* g_iq_zd[16] = {};
static int g_iq_zq_cap[16] = {};

inline bool device_has_sm80(int dev) {
    static int sm_cache[16] = {};
    if (sm_cache[dev] == 0) {
        int maj = 0, min = 0;
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
        sm_cache[dev] = maj * 10 + min;
    }
    return sm_cache[dev] >= 80;
}

template <int NT>
inline void launch_iq_tc_chain(
    const ExpDesc* tab, const int* d_ids, const int* d_pairs, int np, int K10, float clamp_scale,
    ExpertScratch& sc, GroupedScratch& gs, int dev, cudaStream_t st) {
    const int gpc = 8 * NT;
    const int need2 = 512 + (np + gpc - 1) / gpc;
    if (np > gs.cap || need2 > gs.cap2) {
        if (gs.order) { cudaFree(gs.order); cudaFree(gs.wl); cudaFree(gs.ng); }
        const int cap = std::max(np, 1 << 15);
        const int cap2 = 512 + (cap + 7) / 8;
        if (cudaMalloc(&gs.order, (size_t)cap * 4) != cudaSuccess ||
            cudaMalloc(&gs.wl, (size_t)cap2 * 12) != cudaSuccess ||
            cudaMalloc(&gs.ng, 4) != cudaSuccess) {
            std::fprintf(stderr, "ncx: iq grouped scratch alloc failed\n");
            std::abort();
        }
        gs.cap = cap;
        gs.cap2 = cap2;
    }
    if (g_cur_T > g_iq_zq_cap[dev]) {
        if (g_iq_zq[dev]) { cudaFree(g_iq_zq[dev]); cudaFree(g_iq_zd[dev]); }
        g_iq_zq_cap[dev] = std::max(g_cur_T, 1024);
        if (cudaMalloc(&g_iq_zq[dev], (size_t)g_iq_zq_cap[dev] * 768) != cudaSuccess ||
            cudaMalloc(&g_iq_zd[dev], (size_t)g_iq_zq_cap[dev] * 24 * sizeof(float2)) != cudaSuccess) {
            std::fprintf(stderr, "ncx: iq latent scratch alloc failed\n");
            std::abort();
        }
    }
    const size_t smem1 = std::max<size_t>((size_t)(8 * NT) * IQ_TC_XS1 + (size_t)(8 * NT) * 24 * sizeof(float2), 4096u);
    const size_t smem2 = (size_t)(8 * NT) * IQ_TC_XS2 + (size_t)(8 * NT) * 32 * sizeof(float2);
    static bool attr_set[16][5] = {};
    if (!attr_set[dev][NT]) {
        attr_set[dev][NT] = true;
        cudaFuncSetAttribute(k_iq_tc_w1<NT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem1);
        cudaFuncSetAttribute(k_iq_tc_w2<NT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem2);
    }
    int* wl_e = gs.wl;
    int* wl_s = gs.wl + gs.cap2;
    int* wl_c = gs.wl + 2 * gs.cap2;
    k_group_pairs_t<8 * NT><<<1, 1024, 0, st>>>(tab, d_ids, d_pairs, np, gs.order, wl_e, wl_s, wl_c, gs.ng);
    k_iq_zq<<<g_cur_T, 192, 0, st>>>(sc.z, g_iq_zq[dev], g_iq_zd[dev]);
    if (g_expert_mode != 2) {
        k_iq_tc_w1<NT><<<32 * need2, 256, smem1, st>>>(tab, gs.order, wl_e, wl_s, wl_c, gs.ng, g_iq_zq[dev], g_iq_zd[dev], K10, clamp_scale, sc.aq);
    }
    if (g_probe) g_probe("x_w1");
    if (g_expert_mode != 1) {
        k_iq_tc_w2<NT><<<6 * need2, 256, smem2, st>>>(tab, gs.order, wl_e, wl_s, wl_c, gs.ng, sc.aq, sc.y);
    }
    if (g_probe) g_probe("x_w2");
}

inline void launch_iq_dp4a_grouped(
    const ExpDesc* tab, const int* d_ids, const int* d_pairs, int np, int K10, float clamp_scale,
    ExpertScratch& sc, GroupedScratch& gs, int dev, cudaStream_t st) {
    const int need2 = 512 + (np + 7) / 8;
    if (np > gs.cap || need2 > gs.cap2) {
        if (gs.order) { cudaFree(gs.order); cudaFree(gs.wl); cudaFree(gs.ng); }
        const int cap = std::max(np, 1 << 15);
        const int cap2 = 512 + (cap + 7) / 8;
        if (cudaMalloc(&gs.order, (size_t)cap * 4) != cudaSuccess ||
            cudaMalloc(&gs.wl, (size_t)cap2 * 12) != cudaSuccess ||
            cudaMalloc(&gs.ng, 4) != cudaSuccess) {
            std::fprintf(stderr, "ncx: iq dp4a grouped scratch alloc failed\n");
            std::abort();
        }
        gs.cap = cap;
        gs.cap2 = cap2;
    }
    if (g_cur_T > g_iq_zq_cap[dev]) {
        if (g_iq_zq[dev]) { cudaFree(g_iq_zq[dev]); cudaFree(g_iq_zd[dev]); }
        g_iq_zq_cap[dev] = std::max(g_cur_T, 1024);
        if (cudaMalloc(&g_iq_zq[dev], (size_t)g_iq_zq_cap[dev] * 768) != cudaSuccess ||
            cudaMalloc(&g_iq_zd[dev], (size_t)g_iq_zq_cap[dev] * 24 * sizeof(float2)) != cudaSuccess) {
            std::fprintf(stderr, "ncx: iq latent scratch alloc failed\n");
            std::abort();
        }
    }
    int* wl_e = gs.wl;
    int* wl_s = gs.wl + gs.cap2;
    int* wl_c = gs.wl + 2 * gs.cap2;
    k_group_pairs_t<8><<<1, 1024, 0, st>>>(tab, d_ids, d_pairs, np, gs.order, wl_e, wl_s, wl_c, gs.ng);
    k_iq_zq<<<g_cur_T, 192, 0, st>>>(sc.z, g_iq_zq[dev], g_iq_zd[dev]);
    if (g_expert_mode != 2) {
        k_iq_dp4a_w1_g8<<<32 * need2, 256, 0, st>>>(tab, gs.order, wl_e, wl_s, wl_c, gs.ng, g_iq_zq[dev], g_iq_zd[dev], K10, clamp_scale, sc.aq);
    }
    if (g_probe) g_probe("x_w1");
    if (g_expert_mode != 1) {
        k_iq_dp4a_w2_g8<<<48 * need2, 256, 0, st>>>(tab, gs.order, wl_e, wl_s, wl_c, gs.ng, sc.aq, sc.y);
    }
    if (g_probe) g_probe("x_w2");
}

// ============================================================================
// 4. Turing (sm_75) grouped INT8 Tensor Core prefill: mma.sync.aligned.m8n8k16 s8
//    (m16n8k32 / m16n8k16 s8 are sm_80+ only; m8n8k16 s8 is the sm_75 IMMA shape).
//    Same int8 latent (zq) / Q8_1 activation (aq) planes and per-32-block float scale folding as the
//    sm_80 TC path; up to 32 pairs per expert work item (vs 8 in the dp4a fallback): the weights of an
//    expert are decoded once per 32 token-expert pairs instead of 8, and each decoded 8-weight lane
//    group feeds two K=16 mma steps (A bytes tig*8+h*4 -> hardware slot h*16+tig*4 with the same
//    permutation on B), so every weight is decoded exactly once.
// ============================================================================
#if !defined(STRATA_USE_HIP)
__device__ __forceinline__ void iq_mma_s8_m8n8k16_out(int& c0, int& c1, uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n"
                 : "=r"(c0), "=r"(c1)
                 : "r"(a), "r"(b), "r"(0), "r"(0));
#else
    (void)a; (void)b; c0 = 0; c1 = 0;
#endif
}
__device__ __forceinline__ void iq_mma_s8_m8n8k16_acc(int& c0, int& c1, uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(c0), "+r"(c1)
                 : "r"(a), "r"(b));
#else
    (void)a; (void)b;
#endif
}
__device__ __forceinline__ void iq_mma_s8_m8n8k16(int (&c)[2], uint32_t a, uint32_t b, int c0, int c1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n"
                 : "=r"(c[0]), "=r"(c[1])
                 : "r"(a), "r"(b), "r"(c0), "r"(c1));
#else
    (void)a; (void)b; c[0] = c0; c[1] = c1;
#endif
}

constexpr int TC75_GPC = 64;  // pairs per expert work item (4 tiles of 8 tokens)
constexpr int TC75_XS = 304;  // smem row stride (bytes) of one 256-weight superblock of activations
constexpr int TC75_NT = 8;

inline bool device_is_sm75(int dev) {
    static int sm_cache[16] = {};
    if (sm_cache[dev] == 0) {
        int maj = 0, min = 0;
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
        sm_cache[dev] = maj * 10 + min;
    }
    return sm_cache[dev] == 75;
}

inline bool iq_tc75_supported(int code) {
    return code == DC_IQ1_S || code == DC_IQ1_M || code == DC_IQ2_XXS || code == DC_IQ2_XS || code == DC_IQ2_S ||
           code == DC_IQ3_XXS || code == DC_IQ3_S || code == DC_IQ4_XS;
}

template <int CODE>
__device__ __forceinline__ void tc75_row_accum(float (&acc)[TC75_NT][2], int ntl, const IqLaneW& w, const int8_t (&xs)[TC75_GPC][TC75_XS],
                                               const float2 (&xd)[TC75_GPC][8], int ib, int g, int tig, int lane) {
    constexpr bool SPLIT = (CODE == DC_IQ2_S || CODE == DC_IQ2_XS || CODE == DC_IQ1_M);  // scale granularity 16 inside the 32-block
    #pragma unroll
    for (int n = 0; n < TC75_NT; ++n) {
        if (n < ntl) {
            const int2 bh = *reinterpret_cast<const int2*>(&xs[n * 8 + g][ib * 32 + tig * 8]);
            const float dx0 = xd[n * 8 + 2 * tig][ib].x;
            const float dx1 = xd[n * 8 + 2 * tig + 1][ib].x;
            if constexpr (!SPLIT) {
                int c[2] = {0, 0};
                iq_mma_s8_m8n8k16(c, static_cast<uint32_t>(w.w0), static_cast<uint32_t>(bh.x), 0, 0);
                iq_mma_s8_m8n8k16(c, static_cast<uint32_t>(w.w1), static_cast<uint32_t>(bh.y), c[0], c[1]);
                acc[n][0] = fmaf(w.s0 * dx0, iq_i2f_fast(c[0]), acc[n][0]);
                acc[n][1] = fmaf(w.s0 * dx1, iq_i2f_fast(c[1]), acc[n][1]);
            } else {
                const bool lo = (tig < 2);
                const float sl = __shfl_sync(0xffffffffu, w.s0, lane & ~3);
                const float sh = __shfl_sync(0xffffffffu, w.s0, (lane & ~3) + 2);
                int cl[2] = {0, 0}, ch[2] = {0, 0};
                iq_mma_s8_m8n8k16(cl, lo ? static_cast<uint32_t>(w.w0) : 0u, static_cast<uint32_t>(bh.x), 0, 0);
                iq_mma_s8_m8n8k16(cl, lo ? static_cast<uint32_t>(w.w1) : 0u, static_cast<uint32_t>(bh.y), cl[0], cl[1]);
                iq_mma_s8_m8n8k16(ch, lo ? 0u : static_cast<uint32_t>(w.w0), static_cast<uint32_t>(bh.x), 0, 0);
                iq_mma_s8_m8n8k16(ch, lo ? 0u : static_cast<uint32_t>(w.w1), static_cast<uint32_t>(bh.y), ch[0], ch[1]);
                acc[n][0] = fmaf(sl * dx0, iq_i2f_fast(cl[0]), acc[n][0]);
                acc[n][0] = fmaf(sh * dx0, iq_i2f_fast(ch[0]), acc[n][0]);
                acc[n][1] = fmaf(sl * dx1, iq_i2f_fast(cl[1]), acc[n][1]);
                acc[n][1] = fmaf(sh * dx1, iq_i2f_fast(ch[1]), acc[n][1]);
            }
        }
    }
}

// Pipelined accumulator for both output rows of one warp (row A, row B) sharing
// the same activation fragment.  Instead of one serial (branch-guarded) chain
// per token tile, all TC75_NT first-step IMMA are issued back to back followed
// by the second step, then the scaled accumulation; bh/dx are loaded once for
// both rows.  Same arithmetic and fp order as tc75_row_accum per (row, n).
template <int CODE>
__device__ __forceinline__ void tc75_row_accum_ab(float (&accA)[TC75_NT][2], float (&accB)[TC75_NT][2],
                                                  const IqLaneW& wA, const IqLaneW& wB,
                                                  const int8_t (&xs)[TC75_GPC][TC75_XS], const float (&xdf)[8][TC75_GPC],
                                                  int ib, int g, int tig, int lane) {
    constexpr bool SPLIT = (CODE == DC_IQ2_S || CODE == DC_IQ2_XS || CODE == DC_IQ1_M);
    int2 bh[TC75_NT];
    float dx0[TC75_NT], dx1[TC75_NT];
    #pragma unroll
    for (int n = 0; n < TC75_NT; ++n) {
        bh[n] = *reinterpret_cast<const int2*>(&xs[n * 8 + g][ib * 32 + tig * 8]);
        const float2 dxv = *reinterpret_cast<const float2*>(&xdf[ib][n * 8 + 2 * tig]);
        dx0[n] = dxv.x;
        dx1[n] = dxv.y;
    }
    if constexpr (!SPLIT) {
        int a0[TC75_NT], a1[TC75_NT], b0[TC75_NT], b1[TC75_NT];
        #pragma unroll
        for (int n = 0; n < TC75_NT; ++n) {
            iq_mma_s8_m8n8k16_out(a0[n], a1[n], static_cast<uint32_t>(wA.w0), static_cast<uint32_t>(bh[n].x));
            iq_mma_s8_m8n8k16_out(b0[n], b1[n], static_cast<uint32_t>(wB.w0), static_cast<uint32_t>(bh[n].x));
        }
        #pragma unroll
        for (int n = 0; n < TC75_NT; ++n) {
            iq_mma_s8_m8n8k16_acc(a0[n], a1[n], static_cast<uint32_t>(wA.w1), static_cast<uint32_t>(bh[n].y));
            iq_mma_s8_m8n8k16_acc(b0[n], b1[n], static_cast<uint32_t>(wB.w1), static_cast<uint32_t>(bh[n].y));
        }
        #pragma unroll
        for (int n = 0; n < TC75_NT; ++n) {
            const float sa0 = wA.s0 * dx0[n], sa1 = wA.s0 * dx1[n];
            const float sb0 = wB.s0 * dx0[n], sb1 = wB.s0 * dx1[n];
            accA[n][0] = fmaf(sa0, iq_i2f_fast(a0[n]), accA[n][0]);
            accA[n][1] = fmaf(sa1, iq_i2f_fast(a1[n]), accA[n][1]);
            accB[n][0] = fmaf(sb0, iq_i2f_fast(b0[n]), accB[n][0]);
            accB[n][1] = fmaf(sb1, iq_i2f_fast(b1[n]), accB[n][1]);
        }
    } else {
        const float slA = __shfl_sync(0xffffffffu, wA.s0, lane & ~3);
        const float shA = __shfl_sync(0xffffffffu, wA.s0, (lane & ~3) + 2);
        const float slB = __shfl_sync(0xffffffffu, wB.s0, lane & ~3);
        const float shB = __shfl_sync(0xffffffffu, wB.s0, (lane & ~3) + 2);
        const bool lo = (tig < 2);
        const uint32_t aLo0 = lo ? static_cast<uint32_t>(wA.w0) : 0u, aLo1 = lo ? static_cast<uint32_t>(wA.w1) : 0u;
        const uint32_t aHi0 = lo ? 0u : static_cast<uint32_t>(wA.w0), aHi1 = lo ? 0u : static_cast<uint32_t>(wA.w1);
        const uint32_t bLo0 = lo ? static_cast<uint32_t>(wB.w0) : 0u, bLo1 = lo ? static_cast<uint32_t>(wB.w1) : 0u;
        const uint32_t bHi0 = lo ? 0u : static_cast<uint32_t>(wB.w0), bHi1 = lo ? 0u : static_cast<uint32_t>(wB.w1);
        {
            int t0[TC75_NT], t1[TC75_NT];
            #pragma unroll
            for (int n = 0; n < TC75_NT; ++n) iq_mma_s8_m8n8k16_out(t0[n], t1[n], aLo0, static_cast<uint32_t>(bh[n].x));
            #pragma unroll
            for (int n = 0; n < TC75_NT; ++n) iq_mma_s8_m8n8k16_acc(t0[n], t1[n], aLo1, static_cast<uint32_t>(bh[n].y));
            #pragma unroll
            for (int n = 0; n < TC75_NT; ++n) {
                accA[n][0] = fmaf(slA * dx0[n], iq_i2f_fast(t0[n]), accA[n][0]);
                accA[n][1] = fmaf(slA * dx1[n], iq_i2f_fast(t1[n]), accA[n][1]);
            }
        }
        {
            int t0[TC75_NT], t1[TC75_NT];
            #pragma unroll
            for (int n = 0; n < TC75_NT; ++n) iq_mma_s8_m8n8k16_out(t0[n], t1[n], aHi0, static_cast<uint32_t>(bh[n].x));
            #pragma unroll
            for (int n = 0; n < TC75_NT; ++n) iq_mma_s8_m8n8k16_acc(t0[n], t1[n], aHi1, static_cast<uint32_t>(bh[n].y));
            #pragma unroll
            for (int n = 0; n < TC75_NT; ++n) {
                accA[n][0] = fmaf(shA * dx0[n], iq_i2f_fast(t0[n]), accA[n][0]);
                accA[n][1] = fmaf(shA * dx1[n], iq_i2f_fast(t1[n]), accA[n][1]);
            }
        }
        {
            int t0[TC75_NT], t1[TC75_NT];
            #pragma unroll
            for (int n = 0; n < TC75_NT; ++n) iq_mma_s8_m8n8k16_out(t0[n], t1[n], bLo0, static_cast<uint32_t>(bh[n].x));
            #pragma unroll
            for (int n = 0; n < TC75_NT; ++n) iq_mma_s8_m8n8k16_acc(t0[n], t1[n], bLo1, static_cast<uint32_t>(bh[n].y));
            #pragma unroll
            for (int n = 0; n < TC75_NT; ++n) {
                accB[n][0] = fmaf(slB * dx0[n], iq_i2f_fast(t0[n]), accB[n][0]);
                accB[n][1] = fmaf(slB * dx1[n], iq_i2f_fast(t1[n]), accB[n][1]);
            }
        }
        {
            int t0[TC75_NT], t1[TC75_NT];
            #pragma unroll
            for (int n = 0; n < TC75_NT; ++n) iq_mma_s8_m8n8k16_out(t0[n], t1[n], bHi0, static_cast<uint32_t>(bh[n].x));
            #pragma unroll
            for (int n = 0; n < TC75_NT; ++n) iq_mma_s8_m8n8k16_acc(t0[n], t1[n], bHi1, static_cast<uint32_t>(bh[n].y));
            #pragma unroll
            for (int n = 0; n < TC75_NT; ++n) {
                accB[n][0] = fmaf(shB * dx0[n], iq_i2f_fast(t0[n]), accB[n][0]);
                accB[n][1] = fmaf(shB * dx1[n], iq_i2f_fast(t1[n]), accB[n][1]);
            }
        }
    }
}

template <int CODE>
__global__ void __launch_bounds__(256) k_iq_tc75_w1(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ zq, const float2* __restrict__ zd, int K10, float clamp_scale, int8_t* __restrict__ aq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800
    constexpr int SBB = (CODE == DC_IQ1_S) ? 50 : (CODE == DC_IQ1_M) ? 56 : (CODE == DC_IQ2_XXS) ? 66 : (CODE == DC_IQ2_XS) ? 74 :
                        (CODE == DC_IQ2_S) ? 82 : (CODE == DC_IQ3_XXS) ? 98 : (CODE == DC_IQ3_S) ? 110 : 136;
    const int rtile = (int)blockIdx.x, it = (int)blockIdx.y;
    if (it >= *ng) return;
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr || d.c1 != CODE) return;
    __shared__ __align__(16) int8_t xs[TC75_GPC][TC75_XS];
    __shared__ __align__(16) float xdf[8][TC75_GPC];
    __shared__ __align__(16) float sh[8][128];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int ntl = (cnt + 7) >> 3;
    const int rA = rtile * 128 + warp * 16 + g, rB = rA + 8;
    float accA[TC75_NT][2], accB[TC75_NT][2];
    #pragma unroll
    for (int n = 0; n < TC75_NT; ++n) { accA[n][0] = accA[n][1] = accB[n][0] = accB[n][1] = 0.0f; }

    #pragma unroll 1
    for (int sbi = 0; sbi < 3; ++sbi) {
        __syncthreads();
        for (int i = tid; i < cnt * 16; i += 256) {
            const int q = i >> 4, c16 = i & 15;
            const int tok = order[s0 + q] / K10;
            *reinterpret_cast<uint4*>(&xs[q][c16 * 16]) = *reinterpret_cast<const uint4*>(zq + (size_t)tok * 768 + sbi * 256 + c16 * 16);
        }
        for (int i = tid; i < TC75_GPC * 8; i += 256) {
            const int q = i >> 3, j = i & 7;
            xdf[j][q] = (q < cnt) ? zd[(size_t)(order[s0 + q] / K10) * 24 + sbi * 8 + j].x : 0.0f;
        }
        __syncthreads();
        const uint8_t* rowA = d.base + ((size_t)rA * 3 + sbi) * SBB;
        const uint8_t* rowB = rowA + (size_t)8 * 3 * SBB;
        #pragma unroll 1
        for (int ib = 0; ib < 8; ++ib) {
            IqLaneW wA, wB;
            iq_decode_lane<CODE>(rowA, ib * 4 + tig, wA);
            iq_decode_lane<CODE>(rowB, ib * 4 + tig, wB);
            tc75_row_accum_ab<CODE>(accA, accB, wA, wB, xs, xdf, ib, g, tig, lane);
        }
    }
    for (int n = 0; n < ntl; ++n) {
        __syncthreads();
        const int rr = warp * 16 + g;
        sh[2 * tig + 0][rr] = accA[n][0];
        sh[2 * tig + 1][rr] = accA[n][1];
        sh[2 * tig + 0][rr + 8] = accB[n][0];
        sh[2 * tig + 1][rr + 8] = accB[n][1];
        __syncthreads();
        const int q = n * 8 + warp;
        if (q < cnt) {
            const int p = order[s0 + q];
            const float4 hv = *reinterpret_cast<const float4*>(&sh[warp][lane * 4]);
            float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale), act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
            uint32_t qw;
            float2 ds;
            iq_quant32_warp(v, lane, qw, ds);
            int8_t* ap = aq + (size_t)p * 8192;
            *reinterpret_cast<uint32_t*>(ap + rtile * 128 + lane * 4) = qw;
            if ((lane & 7) == 0) reinterpret_cast<float2*>(ap + 4096)[rtile * 4 + (lane >> 3)] = ds;
        }
    }
#else
    (void)tab; (void)order; (void)wl_e; (void)wl_s; (void)wl_c; (void)ng; (void)zq; (void)zd; (void)K10; (void)clamp_scale; (void)aq;
#endif
}

template <int CODE>
__global__ void __launch_bounds__(256) k_iq_tc75_w2(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ aq, float* __restrict__ y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800
    constexpr int SBB = (CODE == DC_IQ1_S) ? 50 : (CODE == DC_IQ1_M) ? 56 : (CODE == DC_IQ2_XXS) ? 66 : (CODE == DC_IQ2_XS) ? 74 :
                        (CODE == DC_IQ2_S) ? 82 : (CODE == DC_IQ3_XXS) ? 98 : (CODE == DC_IQ3_S) ? 110 : 136;
    const int rtile = (int)blockIdx.x, it = (int)blockIdx.y;
    if (it >= *ng) return;
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr || d.c2 != CODE) return;
    __shared__ __align__(16) int8_t xs[TC75_GPC][TC75_XS];
    __shared__ __align__(16) float xdf[8][TC75_GPC];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int ntl = (cnt + 7) >> 3;
    const int rA = rtile * 128 + warp * 16 + g, rB = rA + 8;
    const uint8_t* base = d.base + d.w2off;
    float accA[TC75_NT][2], accB[TC75_NT][2];
    #pragma unroll
    for (int n = 0; n < TC75_NT; ++n) { accA[n][0] = accA[n][1] = accB[n][0] = accB[n][1] = 0.0f; }

    #pragma unroll 1
    for (int sb = 0; sb < 16; ++sb) {
        __syncthreads();
        for (int i = tid; i < cnt * 16; i += 256) {
            const int q = i >> 4, c16 = i & 15;
            const int p = order[s0 + q];
            *reinterpret_cast<uint4*>(&xs[q][c16 * 16]) = *reinterpret_cast<const uint4*>(aq + (size_t)p * 8192 + sb * 256 + c16 * 16);
        }
        for (int i = tid; i < TC75_GPC * 8; i += 256) {
            const int q = i >> 3, j = i & 7;
            xdf[j][q] = (q < cnt) ? reinterpret_cast<const float2*>(aq + (size_t)order[s0 + q] * 8192 + 4096)[sb * 8 + j].x : 0.0f;
        }
        __syncthreads();
        const uint8_t* rowA = base + ((size_t)rA * 16 + sb) * SBB;
        const uint8_t* rowB = rowA + (size_t)8 * 16 * SBB;
        #pragma unroll 1
        for (int ib = 0; ib < 8; ++ib) {
            IqLaneW wA, wB;
            iq_decode_lane<CODE>(rowA, ib * 4 + tig, wA);
            iq_decode_lane<CODE>(rowB, ib * 4 + tig, wB);
            tc75_row_accum_ab<CODE>(accA, accB, wA, wB, xs, xdf, ib, g, tig, lane);
        }
    }
    #pragma unroll
    for (int n = 0; n < TC75_NT; ++n) {
        const int q0 = n * 8 + 2 * tig, q1 = q0 + 1;
        if (q0 < cnt) {
            const int p = order[s0 + q0];
            y[(size_t)p * 768 + rA] = accA[n][0];
            y[(size_t)p * 768 + rB] = accB[n][0];
        }
        if (q1 < cnt) {
            const int p = order[s0 + q1];
            y[(size_t)p * 768 + rA] = accA[n][1];
            y[(size_t)p * 768 + rB] = accB[n][1];
        }
    }
#else
    (void)tab; (void)order; (void)wl_e; (void)wl_s; (void)wl_c; (void)ng; (void)aq; (void)y;
#endif
}

inline void launch_iq_tc75_w1(int code, const ExpDesc* tab, const int* order, const int* wl_e, const int* wl_s, const int* wl_c,
                              const int* ng, const int8_t* zq, const float2* zd, int K10, float clamp_scale, int8_t* aq, int need2, cudaStream_t st) {
#define NCX_TC75_W1(CODE) k_iq_tc75_w1<CODE><<<dim3(32, need2), 256, 0, st>>>(tab, order, wl_e, wl_s, wl_c, ng, zq, zd, K10, clamp_scale, aq)
    switch (code) {
        case DC_IQ1_S:   NCX_TC75_W1(DC_IQ1_S); break;
        case DC_IQ1_M:   NCX_TC75_W1(DC_IQ1_M); break;
        case DC_IQ2_XXS: NCX_TC75_W1(DC_IQ2_XXS); break;
        case DC_IQ2_XS:  NCX_TC75_W1(DC_IQ2_XS); break;
        case DC_IQ2_S:   NCX_TC75_W1(DC_IQ2_S); break;
        case DC_IQ3_XXS: NCX_TC75_W1(DC_IQ3_XXS); break;
        case DC_IQ3_S:   NCX_TC75_W1(DC_IQ3_S); break;
        case DC_IQ4_XS:  NCX_TC75_W1(DC_IQ4_XS); break;
        default: break;
    }
#undef NCX_TC75_W1
}

inline void launch_iq_tc75_w2(int code, const ExpDesc* tab, const int* order, const int* wl_e, const int* wl_s, const int* wl_c,
                              const int* ng, const int8_t* aq, float* y, int need2, cudaStream_t st) {
#define NCX_TC75_W2(CODE) k_iq_tc75_w2<CODE><<<dim3(6, need2), 256, 0, st>>>(tab, order, wl_e, wl_s, wl_c, ng, aq, y)
    switch (code) {
        case DC_IQ1_S:   NCX_TC75_W2(DC_IQ1_S); break;
        case DC_IQ1_M:   NCX_TC75_W2(DC_IQ1_M); break;
        case DC_IQ2_XXS: NCX_TC75_W2(DC_IQ2_XXS); break;
        case DC_IQ2_XS:  NCX_TC75_W2(DC_IQ2_XS); break;
        case DC_IQ2_S:   NCX_TC75_W2(DC_IQ2_S); break;
        case DC_IQ3_XXS: NCX_TC75_W2(DC_IQ3_XXS); break;
        case DC_IQ3_S:   NCX_TC75_W2(DC_IQ3_S); break;
        case DC_IQ4_XS:  NCX_TC75_W2(DC_IQ4_XS); break;
        default: break;
    }
#undef NCX_TC75_W2
}

inline bool launch_iq_tc75_chain(const ExpDesc* tab, const int* d_ids, const int* d_pairs, int np, int K10, float clamp_scale,
                                 ExpertScratch& sc, GroupedScratch& gs, int dev, cudaStream_t st) {
    static const int tc75_env = std::getenv("NCX_IQ_TC75") ? std::atoi(std::getenv("NCX_IQ_TC75")) : 1;
    if (!tc75_env || !device_is_sm75(dev)) return false;
    if (!iq_tc75_supported(g_iq_host_c1) || !iq_tc75_supported(g_iq_host_c2)) return false;
    int need2 = 512 + (np + TC75_GPC - 1) / TC75_GPC;
    if (need2 > np) need2 = np;
    if (need2 < 1) need2 = 1;
    if (need2 > 65535) return false;
    if (np > gs.cap || need2 > gs.cap2) {
        if (gs.order) { cudaFree(gs.order); cudaFree(gs.wl); cudaFree(gs.ng); }
        const int cap = std::max(np, 1 << 15);
        const int cap2 = 512 + (cap + TC75_GPC - 1) / TC75_GPC;
        if (cudaMalloc(&gs.order, (size_t)cap * 4) != cudaSuccess ||
            cudaMalloc(&gs.wl, (size_t)cap2 * 12) != cudaSuccess ||
            cudaMalloc(&gs.ng, 4) != cudaSuccess) {
            std::fprintf(stderr, "ncx: iq tc75 grouped scratch alloc failed\n");
            std::abort();
        }
        gs.cap = cap;
        gs.cap2 = cap2;
    }
    if (g_cur_T > g_iq_zq_cap[dev]) {
        if (g_iq_zq[dev]) { cudaFree(g_iq_zq[dev]); cudaFree(g_iq_zd[dev]); }
        g_iq_zq_cap[dev] = std::max(g_cur_T, 1024);
        if (cudaMalloc(&g_iq_zq[dev], (size_t)g_iq_zq_cap[dev] * 768) != cudaSuccess ||
            cudaMalloc(&g_iq_zd[dev], (size_t)g_iq_zq_cap[dev] * 24 * sizeof(float2)) != cudaSuccess) {
            std::fprintf(stderr, "ncx: iq tc75 latent scratch alloc failed\n");
            std::abort();
        }
    }
    int* wl_e = gs.wl;
    int* wl_s = gs.wl + gs.cap2;
    int* wl_c = gs.wl + 2 * gs.cap2;
    k_group_pairs_t<TC75_GPC><<<1, 1024, 0, st>>>(tab, d_ids, d_pairs, np, gs.order, wl_e, wl_s, wl_c, gs.ng);
    k_iq_zq<<<g_cur_T, 192, 0, st>>>(sc.z, g_iq_zq[dev], g_iq_zd[dev]);
    if (g_expert_mode != 2) {
        launch_iq_tc75_w1(g_iq_host_c1, tab, gs.order, wl_e, wl_s, wl_c, gs.ng, g_iq_zq[dev], g_iq_zd[dev], K10, clamp_scale, sc.aq, need2, st);
    }
    if (g_probe) g_probe("x_w1");
    if (g_expert_mode != 1) {
        launch_iq_tc75_w2(g_iq_host_c2, tab, gs.order, wl_e, wl_s, wl_c, gs.ng, sc.aq, sc.y, need2, st);
    }
    if (g_probe) g_probe("x_w2");
    return true;
}
#endif  // !STRATA_USE_HIP

// Unified launcher for all GSQ-RCO IQ* / R4 MoE expert calls
inline void launch_iq_experts(
    const ExpDesc* tab, const int* d_ids, const int* d_pairs, int np, int K10, float clamp_scale,
    ExpertScratch& sc, cudaStream_t st) {
    if (np <= 0 || !sc.aq) return;
    int dev = 0;
    cudaGetDevice(&dev);
    dev &= 15;

    // 0. Optional sm_75 IMMA path for decode windows: NCX_IQ_TC75_DEC=1 (T=2..8), 2 (T=1..8)
    static const int tc75_dec = std::getenv("NCX_IQ_TC75_DEC") ? std::atoi(std::getenv("NCX_IQ_TC75_DEC")) : 0;
#if !defined(STRATA_USE_HIP)
    if (tc75_dec && g_cur_T < 16 && g_cur_T >= (tc75_dec >= 2 ? 1 : 2) && device_is_sm75(dev) &&
        iq_tc75_supported(g_iq_host_c1) && iq_tc75_supported(g_iq_host_c2)) {
        if (launch_iq_tc75_chain(tab, d_ids, d_pairs, np, K10, clamp_scale, sc, g_gs[dev], dev, st)) return;
    }
#endif

    // 1. Prefill (T >= 16): grouped INT8 Tensor Core (sm_80+) or grouped dp4a (sm_70/sm_75)
    static const int grp_env = std::getenv("NCX_IQ_GROUPED") ? std::atoi(std::getenv("NCX_IQ_GROUPED")) : 1;
    if (grp_env != 0 && g_cur_T >= 16) {
        if (device_has_sm80(dev)) {
            if (g_cur_T >= 512) launch_iq_tc_chain<4>(tab, d_ids, d_pairs, np, K10, clamp_scale, sc, g_gs[dev], dev, st);
            else                launch_iq_tc_chain<2>(tab, d_ids, d_pairs, np, K10, clamp_scale, sc, g_gs[dev], dev, st);
        } else {
#if !defined(STRATA_USE_HIP)
            if (launch_iq_tc75_chain(tab, d_ids, d_pairs, np, K10, clamp_scale, sc, g_gs[dev], dev, st)) return;
#endif
            launch_iq_dp4a_grouped(tab, d_ids, d_pairs, np, K10, clamp_scale, sc, g_gs[dev], dev, st);
        }
        return;
    }

    // 2. Speculative verify (T = 2..8): zero-sync on-device expert deduplication (100% bit-exact with T=1!)
    static const int dedup_env = std::getenv("NCX_IQ_DEDUP") ? std::atoi(std::getenv("NCX_IQ_DEDUP")) : -1;
    const bool dedup_on = (dedup_env >= 0) ? (dedup_env != 0) : (g_iq_dedup_default != 0);
    if (dedup_on && g_cur_T >= 2 && g_cur_T <= 8 && np >= 2 && np <= MAX_VP) {
        if (VerifyBuf* vb = ensure_vbuf(st)) {
            k_group_verify_iq<<<1, 128, 0, st>>>(tab, d_ids, d_pairs, np, vb->it_exp, vb->it_cnt, vb->it_p, vb->n_it);
            if (g_expert_mode != 2) {
                k_iq_w1_dedup<<<dim3(4096 / 64, np), 256, 0, st>>>(tab, vb->it_exp, vb->it_cnt, vb->it_p, vb->n_it, sc.z, K10, clamp_scale, sc.aq);
            }
            if (g_probe) g_probe("x_w1");
            if (g_expert_mode != 1) {
                if (g_w2p == 1)      k_iq_w2_dedup<1><<<dim3(768 / 8, np), 256, 0, st>>>(tab, vb->it_exp, vb->it_cnt, vb->it_p, vb->n_it, sc.aq, sc.y);
                else if (g_w2p >= 4) k_iq_w2_dedup<4><<<dim3(768 / 32, np), 256, 0, st>>>(tab, vb->it_exp, vb->it_cnt, vb->it_p, vb->n_it, sc.aq, sc.y);
                else                 k_iq_w2_dedup<2><<<dim3(768 / 16, np), 256, 0, st>>>(tab, vb->it_exp, vb->it_cnt, vb->it_p, vb->n_it, sc.aq, sc.y);
            }
            if (g_probe) g_probe("x_w2");
            return;
        }
    }

    // 3. Single-token decode (T = 1) or fallback
    if (g_expert_mode != 2) {
        k_iq_w1_single<<<dim3(4096 / 64, np), 256, 0, st>>>(tab, d_ids, d_pairs, sc.z, K10, clamp_scale, sc.aq);
    }
    if (g_probe) g_probe("x_w1");
    if (g_expert_mode != 1) {
        if (g_w2p == 1)      k_iq_w2_single<1><<<dim3(768 / 8, np), 256, 0, st>>>(tab, d_ids, d_pairs, sc.aq, sc.y);
        else if (g_w2p >= 4) k_iq_w2_single<4><<<dim3(768 / 32, np), 256, 0, st>>>(tab, d_ids, d_pairs, sc.aq, sc.y);
        else                 k_iq_w2_single<2><<<dim3(768 / 16, np), 256, 0, st>>>(tab, d_ids, d_pairs, sc.aq, sc.y);
    }
    if (g_probe) g_probe("x_w2");
}

}  // namespace iqexp
