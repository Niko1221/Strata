// ncx_iq_trunk.cuh - Cleanroom Q8_1 dp4a trunk GEMV (M=1..8) + fused 6-way GDP input + fast R4/IQ decode.
// Included by ncx_kernels.cu inside namespace ncx (after ncx_iq_repack.cuh and ncx_sm86_trunk.cuh).
//
// Design invariants:
// - Quantizes activation x[M, K] ONCE per projection (or ONCE across all 6 GDP input parts) into per-32 Q8_1 blocks.
// - Stages Q8_1 activations in shared memory (1024-elem tiles, 1.25 KB/token) so all 8 warps/CTA share 1 load.
// - Fuses all 4 R4 GDP w_in projections (Q, K, V, Gate = 18,432 rows) into ONE launch with 0 warp divergence.
// - Strictly row-invariant across M=1..8 for 100% bit-exact DMTP-5 speculative parity.
// - 0 register spills across sm_70..sm_120a.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

namespace iqtrunk {

struct TrunkSlot {
    int8_t* xq = nullptr;   // [16][12288] quantized int8 activations (supports E9 wide verify M <= 16)
    float2* xd = nullptr;   // [16][384]   per-32 (d, d * sum_q)
};
static TrunkSlot g_slot[16][2];
static cudaStream_t g_stream1[16] = {};

inline int cur_dev() {
    int dev = 0;
    cudaGetDevice(&dev);
    return dev & 15;
}

inline bool is_sm75_cur() {
#if defined(STRATA_USE_HIP)
    return false;
#else
    const int dev = cur_dev();
    static int sm_cache[16] = {};
    if (sm_cache[dev] == 0) {
        int maj = 0, min = 0;
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
        sm_cache[dev] = maj * 10 + min;
    }
    return sm_cache[dev] == 75;
#endif
}

inline void ensure_slots(cudaStream_t second_st) {
    const int dev = cur_dev();
    if (second_st) g_stream1[dev] = second_st;
    for (int i = 0; i < 2; ++i) {
        if (!g_slot[dev][i].xq) {
            cudaMalloc(&g_slot[dev][i].xq, (size_t)16 * 12288);
            cudaMalloc(&g_slot[dev][i].xd, (size_t)16 * 384 * sizeof(float2));
        }
    }
}

inline TrunkSlot& slot_for(cudaStream_t st) {
    const int dev = cur_dev();
    if (!g_slot[dev][0].xq) ensure_slots(nullptr);
    return (st == g_stream1[dev] && g_stream1[dev]) ? g_slot[dev][1] : g_slot[dev][0];
}

// Quantize x[M, K] (bf16, optional clamped relu^2) -> xq[M, K] + xd[M, K/32]. Grid: (K/128, M), Block: 32.
template <bool ACT>
__global__ void __launch_bounds__(32) k_iq_quant_act(
    const __nv_bfloat16* __restrict__ x, int K, float cs,
    int8_t* __restrict__ xq, float2* __restrict__ xd) {
    ncpdl::trigger();
    ncpdl::wait();
    const int ch = blockIdx.x;
    const int m  = blockIdx.y;
    const int lane = threadIdx.x;
    const __nv_bfloat16* xr = x + (size_t)m * K + ch * 128 + lane * 4;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float f = __bfloat162float(xr[i]);
        v[i] = ACT ? act_relu2(f, cs) : f;
    }
    uint32_t qw;
    float2 ds;
    iq_quant32_warp(v, lane, qw, ds);
    *reinterpret_cast<uint32_t*>(xq + (size_t)m * K + ch * 128 + lane * 4) = qw;
    if ((lane & 7) == 0) xd[(size_t)m * (K >> 5) + ch * 4 + (lane >> 3)] = ds;
}

// Template-specialized dp4a GEMV with 1024-elem shared-memory activation tiling (8 warps share 1 global load).
template <int CODE, int MT, typename OutT>
__global__ void __launch_bounds__(256) k_gemv_iq_q8(
    const uint8_t* __restrict__ raw, const int8_t* __restrict__ xq, const float2* __restrict__ xd,
    int M, int N, int K, int ld_y, int col_off, OutT* __restrict__ y) {
    ncpdl::trigger();
    ncpdl::wait();
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + warp;
    const int nsb  = K >> 8;
    const int nb32 = K >> 5;
    constexpr int SBB = (CODE == DC_IQ1_S) ? 50 : (CODE == DC_IQ1_M) ? 56 : (CODE == DC_IQ2_XXS) ? 66 : (CODE == DC_IQ2_XS) ? 74 :
                        (CODE == DC_IQ2_S) ? 82 : (CODE == DC_IQ3_XXS) ? 98 : (CODE == DC_IQ3_S) ? 110 :
                        (CODE == DC_IQ4_XS) ? 136 : (CODE == DC_Q4_K) ? 144 : (CODE == DC_Q8_0) ? 272 : 144;

    __shared__ __align__(16) int8_t s_xq[MT][1024];
    __shared__ __align__(16) float2 s_xd[MT][32];

    const uint8_t* rowp = (row < N) ? (raw + (size_t)row * (size_t)nsb * (size_t)SBB) : nullptr;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 4) {
        const int n_tile = (nsb - sb0 < 4) ? (nsb - sb0) : 4;
        const int k0 = sb0 * 256;
        const int d0 = sb0 * 8;
        const int n_u32 = n_tile * 64;
        const int n_d   = n_tile * 8;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                if (tid < n_u32) {
                    *reinterpret_cast<uint32_t*>(&s_xq[m][tid * 4]) =
                        *reinterpret_cast<const uint32_t*>(xq + (size_t)m * K + k0 + tid * 4);
                }
                if (tid < n_d) {
                    s_xd[m][tid] = xd[(size_t)m * nb32 + d0 + tid];
                }
            }
        }
        __syncthreads();

        if (rowp != nullptr) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (u < n_tile) {
                    IqLaneW w;
                    iq_decode_lane<CODE>(rowp + (size_t)(sb0 + u) * (size_t)SBB, lane, w);
                    #pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        if (m < M) {
                            acc[m] += iq_lane_dot_q8<CODE>(w, s_xq[m] + u * 256, s_xd[m] + u * 8, lane);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row < N) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                float v = acc[m];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0) y[(size_t)m * ld_y + col_off + row] = cvt_out<OutT>(v);
            }
        }
    }
}

// Decode fast path (M<=2, K<=4096): stage the whole quantized activation in shared once (single barrier)
// and stream all weight superblocks with no further barriers, so several weight loads stay in flight per
// warp. Bit-identical to k_gemv_iq_q8 (same lane mapping and per-superblock accumulation order).
template <int CODE, int MT, typename OutT>
__global__ void __launch_bounds__(256) k_gemv_iq_full(
    const uint8_t* __restrict__ raw, const int8_t* __restrict__ xq, const float2* __restrict__ xd,
    const __nv_bfloat16* __restrict__ xbf, int act, float cs,
    int M, int N, int K, int ld_y, int col_off, OutT* __restrict__ y) {
    ncpdl::trigger();
    ncpdl::wait();
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + warp;
    const int nsb  = K >> 8;
    const int nb32 = K >> 5;
    constexpr int SBB = (CODE == DC_IQ1_S) ? 50 : (CODE == DC_IQ1_M) ? 56 : (CODE == DC_IQ2_XXS) ? 66 : (CODE == DC_IQ2_XS) ? 74 :
                        (CODE == DC_IQ2_S) ? 82 : (CODE == DC_IQ3_XXS) ? 98 : (CODE == DC_IQ3_S) ? 110 :
                        (CODE == DC_IQ4_XS) ? 136 : (CODE == DC_Q4_K) ? 144 : (CODE == DC_Q8_0) ? 272 : 144;

    __shared__ __align__(16) int8_t s_xq[MT][4096];
    __shared__ __align__(16) float2 s_xd[MT][128];

    if (xbf != nullptr) {
        // In-kernel activation quantization (bit-identical to k_iq_quant_act) -> no separate launch.
        const int nch = K >> 7;
        for (int ch = warp; ch < nch; ch += 8) {
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const __nv_bfloat16* xr = xbf + (size_t)m * K + ch * 128 + lane * 4;
                    float v[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float f = __bfloat162float(xr[i]);
                        v[i] = act ? act_relu2(f, cs) : f;
                    }
                    uint32_t qw; float2 ds;
                    iq_quant32_warp(v, lane, qw, ds);
                    *reinterpret_cast<uint32_t*>(&s_xq[m][ch * 128 + lane * 4]) = qw;
                    if ((lane & 7) == 0) s_xd[m][ch * 4 + (lane >> 3)] = ds;
                }
            }
        }
    } else {
        const int v4 = K >> 4;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                const int4* src = reinterpret_cast<const int4*>(xq + (size_t)m * K);
                int4* dst = reinterpret_cast<int4*>(&s_xq[m][0]);
                for (int i = tid; i < v4; i += 256) dst[i] = src[i];
                for (int i = tid; i < nb32; i += 256) s_xd[m][i] = xd[(size_t)m * nb32 + i];
            }
        }
    }
    __syncthreads();

    const uint8_t* rowp = (row < N) ? (raw + (size_t)row * (size_t)nsb * (size_t)SBB) : nullptr;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    if (rowp != nullptr) {
        #pragma unroll 4
        for (int sb = 0; sb < nsb; ++sb) {
            IqLaneW w;
            iq_decode_lane<CODE>(rowp + (size_t)sb * (size_t)SBB, lane, w);
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) acc[m] += iq_lane_dot_q8<CODE>(w, s_xq[m] + sb * 256, s_xd[m] + sb * 8, lane);
            }
        }
    }
    if (row < N) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                float v = acc[m];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0) y[(size_t)m * ld_y + col_off + row] = cvt_out<OutT>(v);
            }
        }
    }
}

template <int CODE, typename OutT>
inline void dispatch_mt(const uint8_t* raw, const int8_t* xq, const float2* xd,
                        int M, int N, int K, int ld_y, int col_off, OutT* y, cudaStream_t st,
                        const __nv_bfloat16* xbf = nullptr, int act = 0, float cs = 0.0f) {
    const dim3 grid((N + 7) / 8);
    static const int full_env = std::getenv("NCX_IQ_FULL") ? std::atoi(std::getenv("NCX_IQ_FULL")) : -1;
    const bool full_on = (full_env >= 0) ? (full_env != 0) : is_sm75_cur();
    if (full_on && M <= 4 && K <= 4096 && (K & 255) == 0) {
        if (M == 1)      ncpdl::launch(k_gemv_iq_full<CODE, 1, OutT>, grid, dim3(256), 0, st, raw, xq, xd, xbf, act, cs, M, N, K, ld_y, col_off, y);
        else if (M == 2) ncpdl::launch(k_gemv_iq_full<CODE, 2, OutT>, grid, dim3(256), 0, st, raw, xq, xd, xbf, act, cs, M, N, K, ld_y, col_off, y);
        else if (M == 3) ncpdl::launch(k_gemv_iq_full<CODE, 3, OutT>, grid, dim3(256), 0, st, raw, xq, xd, xbf, act, cs, M, N, K, ld_y, col_off, y);
        else             ncpdl::launch(k_gemv_iq_full<CODE, 4, OutT>, grid, dim3(256), 0, st, raw, xq, xd, xbf, act, cs, M, N, K, ld_y, col_off, y);
        return;
    }
    if (M == 1)      ncpdl::launch(k_gemv_iq_q8<CODE, 1, OutT>, grid, dim3(256), 0, st, raw, xq, xd, M, N, K, ld_y, col_off, y);
    else if (M == 2) ncpdl::launch(k_gemv_iq_q8<CODE, 2, OutT>, grid, dim3(256), 0, st, raw, xq, xd, M, N, K, ld_y, col_off, y);
    else if (M == 3) ncpdl::launch(k_gemv_iq_q8<CODE, 3, OutT>, grid, dim3(256), 0, st, raw, xq, xd, M, N, K, ld_y, col_off, y);
    else if (M == 4) ncpdl::launch(k_gemv_iq_q8<CODE, 4, OutT>, grid, dim3(256), 0, st, raw, xq, xd, M, N, K, ld_y, col_off, y);
    else if (M <= 8) ncpdl::launch(k_gemv_iq_q8<CODE, 8, OutT>, grid, dim3(256), 0, st, raw, xq, xd, M, N, K, ld_y, col_off, y);
    else             ncpdl::launch(k_gemv_iq_q8<CODE, 16, OutT>, grid, dim3(256), 0, st, raw, xq, xd, M, N, K, ld_y, col_off, y);
}

template <typename OutT>
inline void dispatch_code(int code, const uint8_t* raw, const int8_t* xq, const float2* xd,
                          int M, int N, int K, int ld_y, int col_off, OutT* y, cudaStream_t st,
                          const __nv_bfloat16* xbf = nullptr, int act = 0, float cs = 0.0f) {
    if constexpr (sizeof(OutT) == 4) {
        // Float output is only used by lm_head (IQ4_XS / Q4_K / Q8_0, plus fallback to R4/IQ if ever needed)
        switch (code) {
            case DC_IQ4_XS:       dispatch_mt<DC_IQ4_XS, float>(raw, xq, xd, M, N, K, ld_y, col_off, y, st, xbf, act, cs); break;
            case DC_Q4_K:         dispatch_mt<DC_Q4_K, float>(raw, xq, xd, M, N, K, ld_y, col_off, y, st, xbf, act, cs); break;
            case DC_Q8_0:         dispatch_mt<DC_Q8_0, float>(raw, xq, xd, M, N, K, ld_y, col_off, y, st, xbf, act, cs); break;
            case DC_R4_IQ3S_32:   dispatch_mt<DC_R4_IQ3S_32, float>(raw, xq, xd, M, N, K, ld_y, col_off, y, st, xbf, act, cs); break;
            case DC_IQ3_S:        dispatch_mt<DC_IQ3_S, float>(raw, xq, xd, M, N, K, ld_y, col_off, y, st, xbf, act, cs); break;
            default: break;
        }
        return;
    } else {
        switch (code) {
            case DC_IQ1_S:        dispatch_mt<DC_IQ1_S, OutT>(raw, xq, xd, M, N, K, ld_y, col_off, y, st, xbf, act, cs); break;
            case DC_IQ1_M:        dispatch_mt<DC_IQ1_M, OutT>(raw, xq, xd, M, N, K, ld_y, col_off, y, st, xbf, act, cs); break;
            case DC_IQ2_XXS:      dispatch_mt<DC_IQ2_XXS, OutT>(raw, xq, xd, M, N, K, ld_y, col_off, y, st, xbf, act, cs); break;
            case DC_IQ2_XS:       dispatch_mt<DC_IQ2_XS, OutT>(raw, xq, xd, M, N, K, ld_y, col_off, y, st, xbf, act, cs); break;
            case DC_IQ2_S:        dispatch_mt<DC_IQ2_S, OutT>(raw, xq, xd, M, N, K, ld_y, col_off, y, st, xbf, act, cs); break;
            case DC_IQ3_XXS:      dispatch_mt<DC_IQ3_XXS, OutT>(raw, xq, xd, M, N, K, ld_y, col_off, y, st, xbf, act, cs); break;
            case DC_IQ3_S:        dispatch_mt<DC_IQ3_S, OutT>(raw, xq, xd, M, N, K, ld_y, col_off, y, st, xbf, act, cs); break;
            case DC_IQ4_XS:       dispatch_mt<DC_IQ4_XS, OutT>(raw, xq, xd, M, N, K, ld_y, col_off, y, st, xbf, act, cs); break;
            case DC_Q4_K:         dispatch_mt<DC_Q4_K, OutT>(raw, xq, xd, M, N, K, ld_y, col_off, y, st, xbf, act, cs); break;
            case DC_Q8_0:         dispatch_mt<DC_Q8_0, OutT>(raw, xq, xd, M, N, K, ld_y, col_off, y, st, xbf, act, cs); break;
            case DC_R4_IQ3S_32:   dispatch_mt<DC_R4_IQ3S_32, OutT>(raw, xq, xd, M, N, K, ld_y, col_off, y, st, xbf, act, cs); break;
            case DC_R4_IQ3XXS_32: dispatch_mt<DC_R4_IQ3XXS_32, OutT>(raw, xq, xd, M, N, K, ld_y, col_off, y, st, xbf, act, cs); break;
            case DC_R4_IQ2_32:    dispatch_mt<DC_R4_IQ2_32, OutT>(raw, xq, xd, M, N, K, ld_y, col_off, y, st, xbf, act, cs); break;
            case DC_R4_IQ1_32:    dispatch_mt<DC_R4_IQ1_32, OutT>(raw, xq, xd, M, N, K, ld_y, col_off, y, st, xbf, act, cs); break;
            case DC_R4_IQ2_16:    dispatch_mt<DC_R4_IQ2_16, OutT>(raw, xq, xd, M, N, K, ld_y, col_off, y, st, xbf, act, cs); break;
            case DC_R4_IQ1_16:    dispatch_mt<DC_R4_IQ1_16, OutT>(raw, xq, xd, M, N, K, ld_y, col_off, y, st, xbf, act, cs); break;
            default: break;
        }
    }
}

template <typename OutT>
inline void launch_gemv_iq_q8_impl(int code, const uint8_t* raw, const __nv_bfloat16* x,
                                   int M, int N, int K, bool act, float cs, OutT* y, cudaStream_t st) {
    TrunkSlot& s = slot_for(st);
    if (act) ncpdl::launch(k_iq_quant_act<true>, dim3(K / 128, M), dim3(32), 0, st, x, K, cs, s.xq, s.xd);
    else     ncpdl::launch(k_iq_quant_act<false>, dim3(K / 128, M), dim3(32), 0, st, x, K, cs, s.xq, s.xd);
    dispatch_code<OutT>(code, raw, s.xq, s.xd, M, N, K, N, 0, y, st);
}

// Single-launch fused 6-way GDP w_in for ANY GGUF IQ/Q4_K/Q8_0/R4 codecs (Q, K, V, Gate) + BF16 (Decay, Beta) with K%1024==0 and M=1..4/8!
// Eliminates 4 separate GEMV launches + tail waves across ALL 32 GDP layers (including mixed Q4_K/Q8_0/IQ4_XS/R4 & raw IQ2_XXS).
template <int CODE, int MT>
__device__ __forceinline__ void gdp_iq_tile(const uint8_t* __restrict__ base, int lrow, int nsb, int sb0, int lane, int M,
                                            const int8_t (&s_xq)[MT][1024], const float2 (&s_xd)[MT][32],
                                            float (&acc)[MT]) {
    constexpr int SBB = (CODE == DC_IQ1_S) ? 50 : (CODE == DC_IQ1_M) ? 56 : (CODE == DC_IQ2_XXS) ? 66 : (CODE == DC_IQ2_XS) ? 74 :
                        (CODE == DC_IQ2_S) ? 82 : (CODE == DC_IQ3_XXS) ? 98 : (CODE == DC_IQ3_S) ? 110 :
                        (CODE == DC_IQ4_XS) ? 136 : (CODE == DC_Q4_K) ? 144 : (CODE == DC_Q8_0) ? 272 : 144;
    const uint8_t* rowp = base + (size_t)lrow * (size_t)nsb * (size_t)SBB;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        IqLaneW w;
        iq_decode_lane<CODE>(rowp + (size_t)(sb0 + u) * (size_t)SBB, lane, w);
        #pragma unroll 4
        for (int m = 0; m < MT; ++m) {
            if (m < M) acc[m] += iq_lane_dot_q8<CODE>(w, s_xq[m] + u * 256, s_xd[m] + u * 8, lane);
        }
    }
}

template <int MT>
__global__ void __launch_bounds__(256) k_gdp_in_iq6_fused(
    int c0, const uint8_t* __restrict__ r0, int n0,
    int c1, const uint8_t* __restrict__ r1, int n1,
    int c2, const uint8_t* __restrict__ r2, int n2,
    int c3, const uint8_t* __restrict__ r3, int n3,
    const __nv_bfloat16* __restrict__ wd, int nd,
    const __nv_bfloat16* __restrict__ wb, int nb,
    const __nv_bfloat16* __restrict__ x, const int8_t* __restrict__ xq, const float2* __restrict__ xd,
    int M, int K, __nv_bfloat16* __restrict__ dst) {
    ncpdl::trigger();
    ncpdl::wait();
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n01   = n0 + n1;
    const int n012  = n01 + n2;
    const int n0123 = n012 + n3;
    const int ld_y  = n0123 + nd + nb;
    const int g_row = blockIdx.x * 8 + warp;

    // Last few blocks handle BF16 decay + beta directly (uniform across whole CTA since n0..n3 are multiples of 8)
    if (blockIdx.x * 8 >= n0123) {
        const int idx = g_row - n0123;
        if (idx >= nd + nb) return;
        const bool is_b = (idx >= nd);
        const int r = is_b ? (idx - nd) : idx;
        const __nv_bfloat16* wr = (is_b ? wb : wd) + (size_t)r * K;
        float acc[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
        for (int c = lane * 4; c < K; c += 128) {
            const uint2 wb4 = *reinterpret_cast<const uint2*>(wr + c);
            const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(&wb4);
            const float wv0 = __bfloat162float(wp[0]), wv1 = __bfloat162float(wp[1]);
            const float wv2 = __bfloat162float(wp[2]), wv3 = __bfloat162float(wp[3]);
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const uint2 xb = *reinterpret_cast<const uint2*>(x + (size_t)m * K + c);
                    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(&xb);
                    acc[m] = fmaf(wv0, __bfloat162float(xp[0]), acc[m]);
                    acc[m] = fmaf(wv1, __bfloat162float(xp[1]), acc[m]);
                    acc[m] = fmaf(wv2, __bfloat162float(xp[2]), acc[m]);
                    acc[m] = fmaf(wv3, __bfloat162float(xp[3]), acc[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                float v = acc[m];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0) dst[(size_t)m * ld_y + g_row] = __float2bfloat16_rn(v);
            }
        }
        return;
    }

    int code;
    const uint8_t* base;
    int lrow;
    if (g_row < n0)        { code = c0; base = r0; lrow = g_row; }
    else if (g_row < n01)  { code = c1; base = r1; lrow = g_row - n0; }
    else if (g_row < n012) { code = c2; base = r2; lrow = g_row - n01; }
    else                   { code = c3; base = r3; lrow = g_row - n012; }

    const int nsb  = K >> 8;
    const int nb32 = K >> 5;

    __shared__ __align__(16) int8_t s_xq[MT][1024];
    __shared__ __align__(16) float2 s_xd[MT][32];

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 4) {
        const int k0 = sb0 * 256;
        const int d0 = sb0 * 8;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                *reinterpret_cast<uint32_t*>(&s_xq[m][tid * 4]) =
                    *reinterpret_cast<const uint32_t*>(xq + (size_t)m * K + k0 + tid * 4);
                if (tid < 32) s_xd[m][tid] = xd[(size_t)m * nb32 + d0 + tid];
            }
        }
        __syncthreads();

        switch (code) {
            case DC_IQ1_S:        gdp_iq_tile<DC_IQ1_S, MT>(base, lrow, nsb, sb0, lane, M, s_xq, s_xd, acc); break;
            case DC_IQ1_M:        gdp_iq_tile<DC_IQ1_M, MT>(base, lrow, nsb, sb0, lane, M, s_xq, s_xd, acc); break;
            case DC_IQ2_XXS:      gdp_iq_tile<DC_IQ2_XXS, MT>(base, lrow, nsb, sb0, lane, M, s_xq, s_xd, acc); break;
            case DC_IQ2_XS:       gdp_iq_tile<DC_IQ2_XS, MT>(base, lrow, nsb, sb0, lane, M, s_xq, s_xd, acc); break;
            case DC_IQ2_S:        gdp_iq_tile<DC_IQ2_S, MT>(base, lrow, nsb, sb0, lane, M, s_xq, s_xd, acc); break;
            case DC_IQ3_XXS:      gdp_iq_tile<DC_IQ3_XXS, MT>(base, lrow, nsb, sb0, lane, M, s_xq, s_xd, acc); break;
            case DC_IQ3_S:        gdp_iq_tile<DC_IQ3_S, MT>(base, lrow, nsb, sb0, lane, M, s_xq, s_xd, acc); break;
            case DC_IQ4_XS:       gdp_iq_tile<DC_IQ4_XS, MT>(base, lrow, nsb, sb0, lane, M, s_xq, s_xd, acc); break;
            case DC_Q4_K:         gdp_iq_tile<DC_Q4_K, MT>(base, lrow, nsb, sb0, lane, M, s_xq, s_xd, acc); break;
            case DC_Q8_0:         gdp_iq_tile<DC_Q8_0, MT>(base, lrow, nsb, sb0, lane, M, s_xq, s_xd, acc); break;
            case DC_R4_IQ3S_32:   gdp_iq_tile<DC_R4_IQ3S_32, MT>(base, lrow, nsb, sb0, lane, M, s_xq, s_xd, acc); break;
            case DC_R4_IQ3XXS_32: gdp_iq_tile<DC_R4_IQ3XXS_32, MT>(base, lrow, nsb, sb0, lane, M, s_xq, s_xd, acc); break;
            case DC_R4_IQ2_32:    gdp_iq_tile<DC_R4_IQ2_32, MT>(base, lrow, nsb, sb0, lane, M, s_xq, s_xd, acc); break;
            case DC_R4_IQ1_32:    gdp_iq_tile<DC_R4_IQ1_32, MT>(base, lrow, nsb, sb0, lane, M, s_xq, s_xd, acc); break;
            case DC_R4_IQ2_16:    gdp_iq_tile<DC_R4_IQ2_16, MT>(base, lrow, nsb, sb0, lane, M, s_xq, s_xd, acc); break;
            case DC_R4_IQ1_16:    gdp_iq_tile<DC_R4_IQ1_16, MT>(base, lrow, nsb, sb0, lane, M, s_xq, s_xd, acc); break;
            default: break;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m < M) {
            float v = acc[m];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) dst[(size_t)m * ld_y + g_row] = __float2bfloat16_rn(v);
        }
    }
}

// Decode fast path (M<=2, K<=3072): single shared-memory copy of the whole quantized activation, one
// barrier, then all superblocks stream with no further barriers (same math/order as k_gdp_in_iq6_fused).
template <int CODE> __host__ __device__ constexpr int iq_sbb_bytes() {
    return (CODE == DC_IQ1_S) ? 50 : (CODE == DC_IQ1_M) ? 56 : (CODE == DC_IQ2_XXS) ? 66 : (CODE == DC_IQ2_XS) ? 74 :
           (CODE == DC_IQ2_S) ? 82 : (CODE == DC_IQ3_XXS) ? 98 : (CODE == DC_IQ3_S) ? 110 :
           (CODE == DC_IQ4_XS) ? 136 : (CODE == DC_Q4_K) ? 144 : (CODE == DC_Q8_0) ? 272 : 144;
}

// Wide-load decoder: identical result to iq_decode_lane, but reads the 8-byte qs chunk with one 64-bit load
// (IQ4_XS) and the d/min header with one 32-bit load (Q4_K). Superblock bases are 8-byte aligned for both
// codecs (SBB 136/144, row stride nsb*SBB), so these widenings are always safe.
template <int CODE>
__device__ __forceinline__ void iq_decode_lane_wide(const uint8_t* __restrict__ sb, int lane, IqLaneW& out) {
    if constexpr (CODE == DC_IQ4_XS) {
        const int ib  = lane >> 2;
        const int sub = lane & 3;
        out.s1 = 0.0f; out.is0 = 0; out.is1 = 0;
        const uint32_t hdr = *reinterpret_cast<const uint32_t*>(sb);
        const float d = iq_fp16(static_cast<uint16_t>(hdr));
        const uint16_t sch = static_cast<uint16_t>(hdr >> 16);
        const uint8_t scl = sb[4 + (ib >> 1)];
        const int ls = static_cast<int>(((scl >> (4 * (ib & 1))) & 0x0Fu) | (((sch >> (2 * ib)) & 3u) << 4));
        out.s0 = d * static_cast<float>(ls - 32);
        const uint2 q = *reinterpret_cast<const uint2*>(sb + 8 + ib * 16 + (sub & 1) * 8);
        const uint32_t u0 = q.x, u1 = q.y;
        const uint32_t t0 = (sub < 2) ? (u0 & 0x0F0F0F0Fu) : ((u0 >> 4) & 0x0F0F0F0Fu);
        const uint32_t t1 = (sub < 2) ? (u1 & 0x0F0F0F0Fu) : ((u1 >> 4) & 0x0F0F0F0Fu);
        const uint32_t p0 = (t0 | (t0 >> 4)) & 0x00FF00FFu;
        const uint32_t p1 = (t1 | (t1 >> 4)) & 0x00FF00FFu;
        out.w0 = static_cast<int>(iq4nl_decode_nib4((p0 & 0xFFu) | (p0 >> 8)));
        out.w1 = static_cast<int>(iq4nl_decode_nib4((p1 & 0xFFu) | (p1 >> 8)));
    } else if constexpr (CODE == DC_Q4_K) {
        const int ib  = lane >> 2;
        const int sub = lane & 3;
        out.is0 = 0; out.is1 = 0;
        const uint32_t hdr = *reinterpret_cast<const uint32_t*>(sb);
        const float d = iq_fp16(static_cast<uint16_t>(hdr));
        const float dmin = iq_fp16(static_cast<uint16_t>(hdr >> 16));
        uint8_t sc = 0, mn = 0;
        iq_k4_sc_min(ib, sb + 4, sc, mn);
        out.s0 = d * static_cast<float>(sc);
        out.s1 = (sub == 0) ? (dmin * static_cast<float>(mn)) : 0.0f;
        const uint2 q = *reinterpret_cast<const uint2*>(sb + 16 + ((ib >> 1) << 5) + sub * 8);
        const uint32_t u0 = q.x, u1 = q.y;
        out.w0 = static_cast<int>((ib & 1) ? ((u0 >> 4) & 0x0F0F0F0Fu) : (u0 & 0x0F0F0F0Fu));
        out.w1 = static_cast<int>((ib & 1) ? ((u1 >> 4) & 0x0F0F0F0Fu) : (u1 & 0x0F0F0F0Fu));
    } else {
        iq_decode_lane<CODE>(sb, lane, out);
    }
}

// Two-row dot: same arithmetic as two calls of iq_lane_dot_q8, sharing the activation loads (x int2 + xd float2)
// and the int8 weight multiplies stay independent so both rows' dp4a chains interleave.
template <int CODE>
__device__ __forceinline__ void iq_lane_dot_q8_pair(const IqLaneW& wA, const IqLaneW& wB,
                                                    const int8_t* __restrict__ xq_sb, const float2* __restrict__ xd_sb,
                                                    int lane, float& oA, float& oB) {
    const int ib  = lane >> 2;
    const int sub = lane & 3;
    const float2 xd = xd_sb[ib];
    if constexpr (CODE >= DC_R4_IQ3S_32 && CODE <= DC_R4_IQ1_16) {
        const int x0 = *reinterpret_cast<const int*>(xq_sb + ib * 32 + sub * 4);
        const int x1 = *reinterpret_cast<const int*>(xq_sb + ib * 32 + 16 + sub * 4);
        if constexpr (CODE == DC_R4_IQ2_16 || CODE == DC_R4_IQ1_16) {
            const int dA0 = __dp4a(wA.w0, x0, 0), dA1 = __dp4a(wA.w1, x1, 0);
            const int dB0 = __dp4a(wB.w0, x0, 0), dB1 = __dp4a(wB.w1, x1, 0);
            oA = iq_i2f_fast(wA.is0 * dA0 + wA.is1 * dA1) * (wA.s0 * xd.x);
            oB = iq_i2f_fast(wB.is0 * dB0 + wB.is1 * dB1) * (wB.s0 * xd.x);
        } else {
            int sA = __dp4a(wA.w0, x0, 0x4B400000);
            int sB = __dp4a(wB.w0, x0, 0x4B400000);
            sA = __dp4a(wA.w1, x1, sA);
            sB = __dp4a(wB.w1, x1, sB);
            oA = (__uint_as_float(static_cast<uint32_t>(sA)) - 12582912.0f) * (wA.s0 * xd.x);
            oB = (__uint_as_float(static_cast<uint32_t>(sB)) - 12582912.0f) * (wB.s0 * xd.x);
        }
    } else {
        const int2 x01 = *reinterpret_cast<const int2*>(xq_sb + lane * 8);
        int sA = __dp4a(wA.w0, x01.x, 0x4B400000);
        int sB = __dp4a(wB.w0, x01.x, 0x4B400000);
        sA = __dp4a(wA.w1, x01.y, sA);
        sB = __dp4a(wB.w1, x01.y, sB);
        float dotA = (__uint_as_float(static_cast<uint32_t>(sA)) - 12582912.0f) * (wA.s0 * xd.x);
        float dotB = (__uint_as_float(static_cast<uint32_t>(sB)) - 12582912.0f) * (wB.s0 * xd.x);
        if constexpr (CODE == DC_Q4_K) {
            dotA = fmaf(-wA.s1, xd.y, dotA);
            dotB = fmaf(-wB.s1, xd.y, dotB);
        }
        oA = dotA;
        oB = dotB;
    }
}

// Two adjacent rows per warp, one shared activation tile per block: each row keeps its own superblock-order
// accumulation (bit-identical to the single-row kernel); MT == M at every call site.
template <int CODE, int MT>
__device__ __forceinline__ void gdp_in_stream2(const uint8_t* __restrict__ base, int lrow, int nsb, int lane,
                                               const int8_t* __restrict__ sx, const float2* __restrict__ sd,
                                               float (&accA)[MT], float (&accB)[MT]) {
    constexpr int SBB = iq_sbb_bytes<CODE>();
    const size_t rstride = (size_t)nsb * (size_t)SBB;
    const uint8_t* rowA = base + (size_t)lrow * rstride;
    const uint8_t* rowB = rowA + rstride;
    #pragma unroll 4
    for (int sb = 0; sb < nsb; ++sb) {
        IqLaneW wA, wB;
        iq_decode_lane_wide<CODE>(rowA + (size_t)sb * (size_t)SBB, lane, wA);
        iq_decode_lane_wide<CODE>(rowB + (size_t)sb * (size_t)SBB, lane, wB);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float dA, dB;
            iq_lane_dot_q8_pair<CODE>(wA, wB, sx + (size_t)m * 3072 + sb * 256, sd + (size_t)m * 96 + sb * 8, lane, dA, dB);
            accA[m] += dA;
            accB[m] += dB;
        }
    }
}

#define GDP_IN_STREAM_CASE(CC)                                                                                       \
    case CC: {                                                                                                       \
        gdp_in_stream2<CC, MT>(base, lrow, nsb, lane, &s_xq[0][0], &s_xd[0][0], accA, accB);                         \
    } break;

template <int MT>
__global__ void __launch_bounds__(256) k_gdp_in_iq6_fused_full(
    int c0, const uint8_t* __restrict__ r0, int n0,
    int c1, const uint8_t* __restrict__ r1, int n1,
    int c2, const uint8_t* __restrict__ r2, int n2,
    int c3, const uint8_t* __restrict__ r3, int n3,
    const __nv_bfloat16* __restrict__ wd, int nd,
    const __nv_bfloat16* __restrict__ wb, int nb,
    const __nv_bfloat16* __restrict__ x, const int8_t* __restrict__ xq, const float2* __restrict__ xd,
    int M, int K, __nv_bfloat16* __restrict__ dst) {
    ncpdl::trigger();
    ncpdl::wait();
    (void)M;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n01   = n0 + n1;
    const int n012  = n01 + n2;
    const int n0123 = n012 + n3;
    const int ld_y  = n0123 + nd + nb;
    const int gA = (blockIdx.x * 8 + warp) * 2;
    const int gB = gA + 1;

    __shared__ __align__(16) int8_t s_xq[MT][3072];
    __shared__ __align__(16) float2 s_xd[MT][96];
    {
        const int v4 = K >> 4;
        const int nb32 = K >> 5;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int4* src = reinterpret_cast<const int4*>(xq + (size_t)m * K);
            int4* dstq = reinterpret_cast<int4*>(&s_xq[m][0]);
            for (int i = tid; i < v4; i += 256) dstq[i] = src[i];
            for (int i = tid; i < nb32; i += 256) s_xd[m][i] = xd[(size_t)m * nb32 + i];
        }
    }
    __syncthreads();
    if (gA >= ld_y) return;

    if (gA >= n0123) {
        // BF16 decay + beta rows: two independent GEMV rows per warp, activations shared.
        const int idxA = gA - n0123, idxB = gB - n0123;
        const bool isA_b = (idxA >= nd);
        const int rA = isA_b ? (idxA - nd) : idxA;
        const __nv_bfloat16* wrA = (isA_b ? wb : wd) + (size_t)rA * K;
        const bool isB_b = (idxB >= nd);
        const int rB = isB_b ? (idxB - nd) : idxB;
        const __nv_bfloat16* wrB = (isB_b ? wb : wd) + (size_t)rB * K;
        float accA[MT], accB[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) { accA[m] = 0.0f; accB[m] = 0.0f; }
        for (int c = lane * 4; c < K; c += 128) {
            const uint2 wbA = *reinterpret_cast<const uint2*>(wrA + c);
            const __nv_bfloat16* wpA = reinterpret_cast<const __nv_bfloat16*>(&wbA);
            const float wA0 = __bfloat162float(wpA[0]), wA1 = __bfloat162float(wpA[1]);
            const float wA2 = __bfloat162float(wpA[2]), wA3 = __bfloat162float(wpA[3]);
            const uint2 wbB = *reinterpret_cast<const uint2*>(wrB + c);
            const __nv_bfloat16* wpB = reinterpret_cast<const __nv_bfloat16*>(&wbB);
            const float wB0 = __bfloat162float(wpB[0]), wB1 = __bfloat162float(wpB[1]);
            const float wB2 = __bfloat162float(wpB[2]), wB3 = __bfloat162float(wpB[3]);
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const uint2 xb = *reinterpret_cast<const uint2*>(x + (size_t)m * K + c);
                const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(&xb);
                const float xv0 = __bfloat162float(xp[0]), xv1 = __bfloat162float(xp[1]);
                const float xv2 = __bfloat162float(xp[2]), xv3 = __bfloat162float(xp[3]);
                accA[m] = fmaf(wA0, xv0, accA[m]); accA[m] = fmaf(wA1, xv1, accA[m]);
                accA[m] = fmaf(wA2, xv2, accA[m]); accA[m] = fmaf(wA3, xv3, accA[m]);
                accB[m] = fmaf(wB0, xv0, accB[m]); accB[m] = fmaf(wB1, xv1, accB[m]);
                accB[m] = fmaf(wB2, xv2, accB[m]); accB[m] = fmaf(wB3, xv3, accB[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float vA = accA[m], vB = accB[m];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                vA += __shfl_xor_sync(0xffffffffu, vA, o);
                vB += __shfl_xor_sync(0xffffffffu, vB, o);
            }
            if (lane == 0) {
                dst[(size_t)m * ld_y + gA] = __float2bfloat16_rn(vA);
                if (gB < ld_y) dst[(size_t)m * ld_y + gB] = __float2bfloat16_rn(vB);
            }
        }
        return;
    }

    int code;
    const uint8_t* base;
    int lrow;
    if (gA < n0)        { code = c0; base = r0; lrow = gA; }
    else if (gA < n01)  { code = c1; base = r1; lrow = gA - n0; }
    else if (gA < n012) { code = c2; base = r2; lrow = gA - n01; }
    else                { code = c3; base = r3; lrow = gA - n012; }

    const int nsb = K >> 8;
    float accA[MT], accB[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) { accA[m] = 0.0f; accB[m] = 0.0f; }

    switch (code) {
        GDP_IN_STREAM_CASE(DC_IQ1_S)
        GDP_IN_STREAM_CASE(DC_IQ1_M)
        GDP_IN_STREAM_CASE(DC_IQ2_XXS)
        GDP_IN_STREAM_CASE(DC_IQ2_XS)
        GDP_IN_STREAM_CASE(DC_IQ2_S)
        GDP_IN_STREAM_CASE(DC_IQ3_XXS)
        GDP_IN_STREAM_CASE(DC_IQ3_S)
        GDP_IN_STREAM_CASE(DC_IQ4_XS)
        GDP_IN_STREAM_CASE(DC_Q4_K)
        GDP_IN_STREAM_CASE(DC_Q8_0)
        GDP_IN_STREAM_CASE(DC_R4_IQ3S_32)
        GDP_IN_STREAM_CASE(DC_R4_IQ3XXS_32)
        GDP_IN_STREAM_CASE(DC_R4_IQ2_32)
        GDP_IN_STREAM_CASE(DC_R4_IQ1_32)
        GDP_IN_STREAM_CASE(DC_R4_IQ2_16)
        GDP_IN_STREAM_CASE(DC_R4_IQ1_16)
        default: break;
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float vA = accA[m], vB = accB[m];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            vA += __shfl_xor_sync(0xffffffffu, vA, o);
            vB += __shfl_xor_sync(0xffffffffu, vB, o);
        }
        if (lane == 0) {
            dst[(size_t)m * ld_y + gA] = __float2bfloat16_rn(vA);
            if (gB < ld_y) dst[(size_t)m * ld_y + gB] = __float2bfloat16_rn(vB);
        }
    }
}
#undef GDP_IN_STREAM_CASE

// Tiny strided BF16 GEMV fallback for GDP decay + beta when Q/K/V/Gate are not all R4
template <int MT>
__global__ void __launch_bounds__(256) k_gemv_bf16_pair_strided(
    const __nv_bfloat16* __restrict__ w0, int n0, int off0,
    const __nv_bfloat16* __restrict__ w1, int n1, int off1,
    const __nv_bfloat16* __restrict__ x, int M, int K, int ld_y, __nv_bfloat16* __restrict__ y) {
    ncpdl::trigger();
    ncpdl::wait();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int idx = blockIdx.x * 8 + warp;
    if (idx >= n0 + n1) return;
    const bool is1 = (idx >= n0);
    const int r = is1 ? (idx - n0) : idx;
    const int dst_col = is1 ? (off1 + r) : (off0 + r);
    const __nv_bfloat16* wr = (is1 ? w1 : w0) + (size_t)r * K;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int c = lane * 4; c < K; c += 128) {
        const uint2 wb = *reinterpret_cast<const uint2*>(wr + c);
        const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(&wb);
        const float wv0 = __bfloat162float(wp[0]), wv1 = __bfloat162float(wp[1]);
        const float wv2 = __bfloat162float(wp[2]), wv3 = __bfloat162float(wp[3]);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                const uint2 xb = *reinterpret_cast<const uint2*>(x + (size_t)m * K + c);
                const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(&xb);
                acc[m] = fmaf(wv0, __bfloat162float(xp[0]), acc[m]);
                acc[m] = fmaf(wv1, __bfloat162float(xp[1]), acc[m]);
                acc[m] = fmaf(wv2, __bfloat162float(xp[2]), acc[m]);
                acc[m] = fmaf(wv3, __bfloat162float(xp[3]), acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m < M) {
            float v = acc[m];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) y[(size_t)m * ld_y + dst_col] = __float2bfloat16_rn(v);
        }
    }
}

// Fused 6-way GDP input for M=1..8: quantizes x[M, K] ONCE, then launches ALL 6 projections in ONE kernel across ALL IQ/Q4_K/Q8_0/R4 codecs!
inline void launch_gdp_in_iq6_impl(
    const int codes[4], const uint8_t* const raws[4], const int ns[4],
    const __nv_bfloat16* w_decay, int n_decay, const __nv_bfloat16* w_beta, int n_beta,
    const __nv_bfloat16* x, int M, int K, __nv_bfloat16* dst, cudaStream_t st) {
    const int ld_y = ns[0] + ns[1] + ns[2] + ns[3] + n_decay + n_beta;
    TrunkSlot& s = slot_for(st);
    (void)s;
    static const bool mix_fuse = !std::getenv("NCX_IQ_GDP6_MIX") || std::atoi(std::getenv("NCX_IQ_GDP6_MIX")) != 0;
    const bool all_r4 = is_r4_iq_code(codes[0]) && is_r4_iq_code(codes[1]) &&
                        is_r4_iq_code(codes[2]) && is_r4_iq_code(codes[3]);
    const bool all_iq = is_gguf_iq_code(codes[0]) && is_gguf_iq_code(codes[1]) &&
                        is_gguf_iq_code(codes[2]) && is_gguf_iq_code(codes[3]);
    const bool can_fuse = (all_r4 || (mix_fuse && all_iq)) &&
                          ((ns[0] | ns[1] | ns[2] | ns[3]) & 7) == 0 && (K & 1023) == 0;
    if (can_fuse) {
        const dim3 grid((ld_y + 7) / 8);
        static const int full_env = std::getenv("NCX_IQ_FULL") ? std::atoi(std::getenv("NCX_IQ_FULL")) : -1;
        const bool full_on = (full_env >= 0) ? (full_env != 0) : is_sm75_cur();
        if (full_on && M <= 4 && K <= 3072 && (ld_y & 1) == 0) {
            const dim3 grid2((ld_y + 15) / 16);  // 8 warps/CTA, 2 adjacent rows per warp
            ncpdl::launch(k_iq_quant_act<false>, dim3(K / 128, M), dim3(32), 0, st, x, K, 0.0f, s.xq, s.xd);
            if (M == 1)      ncpdl::launch(k_gdp_in_iq6_fused_full<1>, grid2, dim3(256), 0, st, codes[0], raws[0], ns[0], codes[1], raws[1], ns[1], codes[2], raws[2], ns[2], codes[3], raws[3], ns[3], w_decay, n_decay, w_beta, n_beta, x, s.xq, s.xd, M, K, dst);
            else if (M == 2) ncpdl::launch(k_gdp_in_iq6_fused_full<2>, grid2, dim3(256), 0, st, codes[0], raws[0], ns[0], codes[1], raws[1], ns[1], codes[2], raws[2], ns[2], codes[3], raws[3], ns[3], w_decay, n_decay, w_beta, n_beta, x, s.xq, s.xd, M, K, dst);
            else if (M == 3) ncpdl::launch(k_gdp_in_iq6_fused_full<3>, grid2, dim3(256), 0, st, codes[0], raws[0], ns[0], codes[1], raws[1], ns[1], codes[2], raws[2], ns[2], codes[3], raws[3], ns[3], w_decay, n_decay, w_beta, n_beta, x, s.xq, s.xd, M, K, dst);
            else             ncpdl::launch(k_gdp_in_iq6_fused_full<4>, grid2, dim3(256), 0, st, codes[0], raws[0], ns[0], codes[1], raws[1], ns[1], codes[2], raws[2], ns[2], codes[3], raws[3], ns[3], w_decay, n_decay, w_beta, n_beta, x, s.xq, s.xd, M, K, dst);
            return;
        }
        ncpdl::launch(k_iq_quant_act<false>, dim3(K / 128, M), dim3(32), 0, st, x, K, 0.0f, s.xq, s.xd);
        if (M == 1)      ncpdl::launch(k_gdp_in_iq6_fused<1>, grid, dim3(256), 0, st, codes[0], raws[0], ns[0], codes[1], raws[1], ns[1], codes[2], raws[2], ns[2], codes[3], raws[3], ns[3], w_decay, n_decay, w_beta, n_beta, x, s.xq, s.xd, M, K, dst);
        else if (M == 2) ncpdl::launch(k_gdp_in_iq6_fused<2>, grid, dim3(256), 0, st, codes[0], raws[0], ns[0], codes[1], raws[1], ns[1], codes[2], raws[2], ns[2], codes[3], raws[3], ns[3], w_decay, n_decay, w_beta, n_beta, x, s.xq, s.xd, M, K, dst);
        else if (M == 3) ncpdl::launch(k_gdp_in_iq6_fused<3>, grid, dim3(256), 0, st, codes[0], raws[0], ns[0], codes[1], raws[1], ns[1], codes[2], raws[2], ns[2], codes[3], raws[3], ns[3], w_decay, n_decay, w_beta, n_beta, x, s.xq, s.xd, M, K, dst);
        else if (M == 4) ncpdl::launch(k_gdp_in_iq6_fused<4>, grid, dim3(256), 0, st, codes[0], raws[0], ns[0], codes[1], raws[1], ns[1], codes[2], raws[2], ns[2], codes[3], raws[3], ns[3], w_decay, n_decay, w_beta, n_beta, x, s.xq, s.xd, M, K, dst);
        else if (M <= 8) ncpdl::launch(k_gdp_in_iq6_fused<8>, grid, dim3(256), 0, st, codes[0], raws[0], ns[0], codes[1], raws[1], ns[1], codes[2], raws[2], ns[2], codes[3], raws[3], ns[3], w_decay, n_decay, w_beta, n_beta, x, s.xq, s.xd, M, K, dst);
        else             ncpdl::launch(k_gdp_in_iq6_fused<16>, grid, dim3(256), 0, st, codes[0], raws[0], ns[0], codes[1], raws[1], ns[1], codes[2], raws[2], ns[2], codes[3], raws[3], ns[3], w_decay, n_decay, w_beta, n_beta, x, s.xq, s.xd, M, K, dst);
        return;
    }
    ncpdl::launch(k_iq_quant_act<false>, dim3(K / 128, M), dim3(32), 0, st, x, K, 0.0f, s.xq, s.xd);
    int off = 0;
    for (int p = 0; p < 4; ++p) {
        dispatch_code<__nv_bfloat16>(codes[p], raws[p], s.xq, s.xd, M, ns[p], K, ld_y, off, dst, st);
        off += ns[p];
    }
    const dim3 g_db((n_decay + n_beta + 7) / 8);
    if (M == 1)      ncpdl::launch(k_gemv_bf16_pair_strided<1>, g_db, dim3(256), 0, st, w_decay, n_decay, off, w_beta, n_beta, off + n_decay, x, M, K, ld_y, dst);
    else if (M == 2) ncpdl::launch(k_gemv_bf16_pair_strided<2>, g_db, dim3(256), 0, st, w_decay, n_decay, off, w_beta, n_beta, off + n_decay, x, M, K, ld_y, dst);
    else if (M == 3) ncpdl::launch(k_gemv_bf16_pair_strided<3>, g_db, dim3(256), 0, st, w_decay, n_decay, off, w_beta, n_beta, off + n_decay, x, M, K, ld_y, dst);
    else if (M == 4) ncpdl::launch(k_gemv_bf16_pair_strided<4>, g_db, dim3(256), 0, st, w_decay, n_decay, off, w_beta, n_beta, off + n_decay, x, M, K, ld_y, dst);
    else if (M <= 8) ncpdl::launch(k_gemv_bf16_pair_strided<8>, g_db, dim3(256), 0, st, w_decay, n_decay, off, w_beta, n_beta, off + n_decay, x, M, K, ld_y, dst);
    else             ncpdl::launch(k_gemv_bf16_pair_strided<16>, g_db, dim3(256), 0, st, w_decay, n_decay, off, w_beta, n_beta, off + n_decay, x, M, K, ld_y, dst);
}

// Fast R4 -> OutT (bf16 / fp16 / f32) superblock-parallel decoder (for prefill cuBLAS / FP16 TC trunk)
template <int CODE, typename OutT>
__global__ void __launch_bounds__(256) k_decode_r4_mat(const uint8_t* __restrict__ src, int n_sb, OutT* __restrict__ out) {
    const int sb_idx = (blockIdx.x * 8) + (threadIdx.x >> 5);
    if (sb_idx >= n_sb) return;
    const int lane = threadIdx.x & 31;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const uint8_t* sb = src + (size_t)sb_idx * 144u;
    const float d_sup = *reinterpret_cast<const float*>(sb);
    const uint8_t scb = sb[4 + ib];
    const uint32_t raw = *reinterpret_cast<const uint32_t*>(sb + 16 + ib * 16 + sub * 4);
    const uint32_t w0 = iq_decode_r4_nib4<CODE>(raw);
    const uint32_t w1 = iq_decode_r4_nib4<CODE>(raw >> 16);
    float s0, s1;
    if constexpr (CODE == DC_R4_IQ2_16 || CODE == DC_R4_IQ1_16) {
        s0 = d_sup * static_cast<float>(1 + 2 * static_cast<int>(scb & 0x0Fu));
        s1 = d_sup * static_cast<float>(1 + 2 * static_cast<int>(scb >> 4));
    } else {
        s0 = d_sup * static_cast<float>(static_cast<int>(scb));
        s1 = s0;
    }
    OutT* dst0 = out + (size_t)sb_idx * 256 + ib * 32 + sub * 4;
    OutT* dst1 = dst0 + 16;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float v0 = s0 * static_cast<float>(static_cast<int8_t>((w0 >> (8 * k)) & 0xFFu));
        const float v1 = s1 * static_cast<float>(static_cast<int8_t>((w1 >> (8 * k)) & 0xFFu));
        if constexpr (sizeof(OutT) == 4) {
            dst0[k] = v0;
            dst1[k] = v1;
        } else {
            dst0[k] = cvt_out<OutT>(v0);
            dst1[k] = cvt_out<OutT>(v1);
        }
    }
}

template <typename OutT>
inline bool try_launch_decode_r4(int code, const uint8_t* src, int n_sb, OutT* out, cudaStream_t st) {
    const unsigned grid = static_cast<unsigned>((n_sb + 7) / 8);
    switch (code) {
        case DC_R4_IQ3S_32:   k_decode_r4_mat<DC_R4_IQ3S_32, OutT><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_R4_IQ3XXS_32: k_decode_r4_mat<DC_R4_IQ3XXS_32, OutT><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_R4_IQ2_32:    k_decode_r4_mat<DC_R4_IQ2_32, OutT><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_R4_IQ1_32:    k_decode_r4_mat<DC_R4_IQ1_32, OutT><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_R4_IQ2_16:    k_decode_r4_mat<DC_R4_IQ2_16, OutT><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_R4_IQ1_16:    k_decode_r4_mat<DC_R4_IQ1_16, OutT><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        default: return false;
    }
}

// P18: Single-pass R4 -> (int8_t wq[N, K], float wsc[N, K/64]) decoder for direct INT8 Tensor Core prompt GEMM.
// 1 warp = 1 superblock (256 weights = 4 x 64-weight blocks); 8 consecutive lanes cover 64 contiguous weights.
template <int CODE>
__global__ void __launch_bounds__(256) k_decode_r4_to_q8_64(
    const uint8_t* __restrict__ src, int n_sb, int8_t* __restrict__ wq, float* __restrict__ wsc) {
    const int sb_idx = (blockIdx.x * 8) + (threadIdx.x >> 5);
    if (sb_idx >= n_sb) return;
    const int lane = threadIdx.x & 31;
    const int ib = lane >> 2;
    const int sub = lane & 3;
    const uint8_t* sb = src + (size_t)sb_idx * 144u;
    const float d_sup = *reinterpret_cast<const float*>(sb);
    const uint8_t scb = sb[4 + ib];
    const uint32_t raw = *reinterpret_cast<const uint32_t*>(sb + 16 + ib * 16 + sub * 4);
    const uint32_t w0 = iq_decode_r4_nib4<CODE>(raw);
    const uint32_t w1 = iq_decode_r4_nib4<CODE>(raw >> 16);
    float s0, s1;
    if constexpr (CODE == DC_R4_IQ2_16 || CODE == DC_R4_IQ1_16) {
        s0 = d_sup * static_cast<float>(1 + 2 * static_cast<int>(scb & 0x0Fu));
        s1 = d_sup * static_cast<float>(1 + 2 * static_cast<int>(scb >> 4));
    } else {
        s0 = d_sup * static_cast<float>(static_cast<int>(scb));
        s1 = s0;
    }
    float v0[4], v1[4];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        v0[k] = s0 * static_cast<float>(static_cast<int8_t>((w0 >> (8 * k)) & 0xFFu));
        v1[k] = s1 * static_cast<float>(static_cast<int8_t>((w1 >> (8 * k)) & 0xFFu));
        amax = fmaxf(amax, fmaxf(fabsf(v0[k]), fabsf(v1[k])));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    const float sc64 = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t p0 = 0u, p1 = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int q0 = max(-127, min(127, __float2int_rn(v0[k] * inv)));
        int q1 = max(-127, min(127, __float2int_rn(v1[k] * inv)));
        p0 |= (static_cast<uint32_t>(q0 & 0xFF) << (8 * k));
        p1 |= (static_cast<uint32_t>(q1 & 0xFF) << (8 * k));
    }
    int8_t* dst0 = wq + (size_t)sb_idx * 256 + ib * 32 + sub * 4;
    *reinterpret_cast<uint32_t*>(dst0) = p0;
    *reinterpret_cast<uint32_t*>(dst0 + 16) = p1;
    if ((lane & 7) == 0) wsc[(size_t)sb_idx * 4 + (lane >> 3)] = sc64;
}

inline bool try_launch_decode_r4_q8_64(int code, const uint8_t* src, int n_sb, int8_t* wq, float* wsc, cudaStream_t st) {
    const unsigned grid = static_cast<unsigned>((n_sb + 7) / 8);
    switch (code) {
        case DC_R4_IQ3S_32:   k_decode_r4_to_q8_64<DC_R4_IQ3S_32><<<grid, 256, 0, st>>>(src, n_sb, wq, wsc); return true;
        case DC_R4_IQ3XXS_32: k_decode_r4_to_q8_64<DC_R4_IQ3XXS_32><<<grid, 256, 0, st>>>(src, n_sb, wq, wsc); return true;
        case DC_R4_IQ2_32:    k_decode_r4_to_q8_64<DC_R4_IQ2_32><<<grid, 256, 0, st>>>(src, n_sb, wq, wsc); return true;
        case DC_R4_IQ1_32:    k_decode_r4_to_q8_64<DC_R4_IQ1_32><<<grid, 256, 0, st>>>(src, n_sb, wq, wsc); return true;
        case DC_R4_IQ2_16:    k_decode_r4_to_q8_64<DC_R4_IQ2_16><<<grid, 256, 0, st>>>(src, n_sb, wq, wsc); return true;
        case DC_R4_IQ1_16:    k_decode_r4_to_q8_64<DC_R4_IQ1_16><<<grid, 256, 0, st>>>(src, n_sb, wq, wsc); return true;
        default: return false;
    }
}

}  // namespace iqtrunk
