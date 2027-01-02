// ncx_hip_trunk.cuh - AMD (RDNA3 / RDNA3.5 / RDNA4) trunk GEMV and its microbench ("ncx gbench"). Included by ncx_kernels.cu after ncx_sm86_trunk.cuh.
//
// The trunk matrices are int8 [N][K] with one float scale per 64 weights and are stored FWHT-rotated, so the activation gets the
// 128-block Walsh-Hadamard transform first (optionally the clamped relu^2 before it). Single-token decode reads every byte once: the
// kernel is a streaming read and must reach the card's memory bandwidth. Design points:
//   * every weight load of the warp's rows is issued before the activation prologue (the loads hide its latency);
//   * RW rows per warp: more bytes in flight per wave and the activation prologue is paid once for 8 * RW rows;
//   * the activation is quantised in the prologue to 16-bit (two int8 planes) or int8 and the dot runs on v_dot4 (sudot4 on gfx11 / gfx12,
//     sdot4 on gfx103x through hip_compat __dp4a): 4 MACs per instruction instead of a convert + FMA per weight.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

namespace hipq {

template <int KT, int RW, bool X16, bool ACT, typename OutT>
__global__ void __launch_bounds__(256) k_gemv_q8h(const int8_t* __restrict__ q, const float* __restrict__ sc, const __nv_bfloat16* __restrict__ x, int N,
                                                  int fwht, float clamp_scale, OutT* __restrict__ y) {
    constexpr int K = KT, NC = K / 512, NCH = K / 128;
    __shared__ __align__(16) int8_t xh[K];
    __shared__ __align__(16) int8_t xl[X16 ? K : 16];
    __shared__ float xsc[NCH];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * RW;
    uint4 qq[RW][NC];
    float e[RW][NC];
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = min(row0 + r, N - 1);
        const int8_t* qr = q + (size_t)row * K;
        const float* sr = sc + (size_t)row * (K >> 6);
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int base = c * 512 + lane * 16;
            qq[r][c] = ncx_ldcs_u4(reinterpret_cast<const uint4*>(qr + base));
            e[r][c] = sr[base >> 6];
        }
    }
    for (int ch = warp; ch < NCH; ch += 8) {
        float v[4];
        const __nv_bfloat16* xr = x + ch * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float f = __bfloat162float(xr[i]);
            v[i] = ACT ? act_relu2(f, clamp_scale) : f;
        }
        if (fwht) warp_fwht128(v, lane);
        float s;
        uint32_t wh, wl;
        sm86q::quant128<X16>(v, s, wh, wl);
        *reinterpret_cast<uint32_t*>(xh + ch * 128 + lane * 4) = wh;
        if constexpr (X16) *reinterpret_cast<uint32_t*>(xl + ch * 128 + lane * 4) = wl;
        if (lane == 0) xsc[ch] = s;
    }
    __syncthreads();
    float acc[RW];
    #pragma unroll
    for (int r = 0; r < RW; ++r) acc[r] = 0.f;
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int base = c * 512 + lane * 16;
        const uint4 h4 = *reinterpret_cast<const uint4*>(xh + base);
        uint4 l4 = make_uint4(0, 0, 0, 0);
        if constexpr (X16) l4 = *reinterpret_cast<const uint4*>(xl + base);
        const float s = xsc[base >> 7];
        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            int sh = __dp4a((int)qq[r][c].x, (int)h4.x, 0);
            sh = __dp4a((int)qq[r][c].y, (int)h4.y, sh);
            sh = __dp4a((int)qq[r][c].z, (int)h4.z, sh);
            sh = __dp4a((int)qq[r][c].w, (int)h4.w, sh);
            if constexpr (X16) {
                int sl = __dp4a((int)qq[r][c].x, (int)l4.x, 0);
                sl = __dp4a((int)qq[r][c].y, (int)l4.y, sl);
                sl = __dp4a((int)qq[r][c].z, (int)l4.z, sl);
                sl = __dp4a((int)qq[r][c].w, (int)l4.w, sl);
                acc[r] = fmaf(e[r][c] * s, (float)(sh * 256 + sl), acc[r]);
            } else {
                acc[r] = fmaf(e[r][c] * s, (float)sh, acc[r]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        float a = acc[r];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0 && row0 + r < N) y[row0 + r] = cvt_out<OutT>(a);
    }
}

template <int KT, int RW, bool X16, bool ACT, typename OutT>
static void launch_h_inst(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, bool fwht, float cs, OutT* y, cudaStream_t st) {
    k_gemv_q8h<KT, RW, X16, ACT, OutT><<<dim3((N + 8 * RW - 1) / (8 * RW)), 256, 0, st>>>(q, sc, x, N, fwht ? 1 : 0, cs, y);
}
template <int RW, bool X16, bool ACT, typename OutT>
static void launch_h_k(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, float cs, OutT* y, cudaStream_t st) {
    switch (K) {
        case 1536: launch_h_inst<1536, RW, X16, ACT, OutT>(q, sc, x, N, fwht, cs, y, st); break;
        case 2048: launch_h_inst<2048, RW, X16, ACT, OutT>(q, sc, x, N, fwht, cs, y, st); break;
        case 3072: launch_h_inst<3072, RW, X16, ACT, OutT>(q, sc, x, N, fwht, cs, y, st); break;
        case 4096: launch_h_inst<4096, RW, X16, ACT, OutT>(q, sc, x, N, fwht, cs, y, st); break;
        case 6144: launch_h_inst<6144, (RW > 2 ? 2 : RW), X16, ACT, OutT>(q, sc, x, N, fwht, cs, y, st); break;
        default: break;
    }
}
// rw: rows per warp (1, 2, 4); x16: 16-bit activation planes
template <bool ACT, typename OutT>
static void launch_h(int rw, bool x16, const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, float cs, OutT* y, cudaStream_t st) {
    if (x16) {
        if (rw >= 4) launch_h_k<4, true, ACT, OutT>(q, sc, x, N, K, fwht, cs, y, st);
        else if (rw >= 2) launch_h_k<2, true, ACT, OutT>(q, sc, x, N, K, fwht, cs, y, st);
        else launch_h_k<1, true, ACT, OutT>(q, sc, x, N, K, fwht, cs, y, st);
    } else {
        if (rw >= 4) launch_h_k<4, false, ACT, OutT>(q, sc, x, N, K, fwht, cs, y, st);
        else if (rw >= 2) launch_h_k<2, false, ACT, OutT>(q, sc, x, N, K, fwht, cs, y, st);
        else launch_h_k<1, false, ACT, OutT>(q, sc, x, N, K, fwht, cs, y, st);
    }
}

// ------------------------------------------------------------------------------------------------
// TB=8 LDS-staged multi-token decode trunk GEMV (S8_K and S4_K, M = 1..8, any K % 512 == 0).
// Supports both 2-plane (X16=true, bit-exact to k_gemv_q8dg) and 1-plane INT8 (X16=false, halves
// LDS & dp4a ops), and RW in {1, 2} rows per warp (RW=2 amortizes LDS activation reads 2x).
// ------------------------------------------------------------------------------------------------
template <int CODE, int MT, bool X16, int RW, typename OutT>
__global__ void __launch_bounds__(256) k_gemv_lds_tb(
    const void* __restrict__ w_raw, const float* __restrict__ w_sc,
    const uint16_t* __restrict__ w_sd, const uint32_t* __restrict__ w_su,
    const int8_t* __restrict__ xh, const int8_t* __restrict__ xl, const float* __restrict__ xsc,
    int M, int N, int K, OutT* __restrict__ y) {
    alignas(16) __shared__ int8_t s_xh[MT][512];
    alignas(16) __shared__ int8_t s_xl[X16 ? MT : 1][X16 ? 512 : 16];
    __shared__ float s_xsc[MT][4];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int row0 = ((int)blockIdx.x * 8 + warp) * RW;
    const int NCH = K >> 7;

    float acc[RW][MT];
    #pragma unroll
    for (int r = 0; r < RW; ++r)
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[r][m] = 0.f;

    #pragma unroll 1
    for (int c = 0; c < K; c += 512) {
        const int n_u4 = MT * 32;  // 32 uint4 (512 B) per token -> <= 256 uint4 total
        if (tid < n_u4) {
            const int tm = tid >> 5, c16 = tid & 31;
            if (tm < M) {
                const size_t goff = (size_t)tm * K + c + c16 * 16;
                *reinterpret_cast<uint4*>(&s_xh[tm][c16 * 16]) = *reinterpret_cast<const uint4*>(xh + goff);
                if constexpr (X16) *reinterpret_cast<uint4*>(&s_xl[tm][c16 * 16]) = *reinterpret_cast<const uint4*>(xl + goff);
            }
        }
        if (tid < MT * 4) {
            const int tm = tid >> 2, sub = tid & 3;
            s_xsc[tm][sub] = (tm < M) ? xsc[tm * NCH + (c >> 7) + sub] : 0.f;
        }
        __syncthreads();

        if (row0 < N) {
            const int base = c + lane * 16;
            const int lbase = lane * 16;
            const int lsub = lane >> 3;
            int w0[RW], w1[RW], w2[RW], w3[RW];
            float ec[RW];
            #pragma unroll
            for (int r = 0; r < RW; ++r) {
                const int row = min(row0 + r, N - 1);
                if constexpr (CODE == DC_S8) {
                    const auto* q = static_cast<const int8_t*>(w_raw);
                    const uint4 qv = ncx_ldcs_u4(reinterpret_cast<const uint4*>(q + (size_t)row * K + base));
                    ec[r] = w_sc[(size_t)row * (K >> 6) + (base >> 6)];
                    w0[r] = (int)qv.x; w1[r] = (int)qv.y; w2[r] = (int)qv.z; w3[r] = (int)qv.w;
                } else {  // DC_S4
                    const auto* q4 = static_cast<const uint8_t*>(w_raw);
                    const uint2 qv = qsub::ldcs_u2(reinterpret_cast<const uint2*>(q4 + (size_t)row * (K >> 1) + (base >> 1)));
                    const size_t sb = (size_t)row * (K >> 8) + (base >> 8);
                    ec[r] = qsub::sk_half_eff(w_sd[sb], w_su[sb], (base >> 6) & 3);
                    w0[r] = qsub::s4_unpack4_lo(qv.x);
                    w1[r] = qsub::s4_unpack4_hi(qv.x);
                    w2[r] = qsub::s4_unpack4_lo(qv.y);
                    w3[r] = qsub::s4_unpack4_hi(qv.y);
                }
            }
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const uint4 h4 = *reinterpret_cast<const uint4*>(&s_xh[m][lbase]);
                    uint4 l4 = make_uint4(0, 0, 0, 0);
                    if constexpr (X16) l4 = *reinterpret_cast<const uint4*>(&s_xl[m][lbase]);
                    const float xs = s_xsc[m][lsub];
                    #pragma unroll
                    for (int r = 0; r < RW; ++r) {
                        int sh = __dp4a(w0[r], (int)h4.x, 0);
                        sh = __dp4a(w1[r], (int)h4.y, sh);
                        sh = __dp4a(w2[r], (int)h4.z, sh);
                        sh = __dp4a(w3[r], (int)h4.w, sh);
                        if constexpr (X16) {
                            int sl = __dp4a(w0[r], (int)l4.x, 0);
                            sl = __dp4a(w1[r], (int)l4.y, sl);
                            sl = __dp4a(w2[r], (int)l4.z, sl);
                            sl = __dp4a(w3[r], (int)l4.w, sl);
                            acc[r][m] = fmaf(ec[r] * xs, (float)(sh * 256 + sl), acc[r][m]);
                        } else {
                            acc[r][m] = fmaf(ec[r] * xs, (float)sh, acc[r][m]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        if (row0 + r < N) {
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                float a = acc[r][m];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                if (lane == 0 && m < M) y[(size_t)m * N + row0 + r] = cvt_out<OutT>(a);
            }
        }
    }
}

static int g_hip_lds_tb = 0;

static int lds_tb_mode() {
    if (const char* v = std::getenv("NCX_HIP_LDS_TB")) return std::atoi(v);
    return g_hip_lds_tb;  // 0 = off, 1 = M >= 2 (gfx12 default via arch_table), 2 = M >= 1
}

template <int CODE, bool X16, int RW, typename OutT>
static void dispatch_lds_tb(
    const void* w_raw, const float* w_sc, const uint16_t* w_sd, const uint32_t* w_su,
    const int8_t* xh, const int8_t* xl, const float* xsc, int M, int N, int K, OutT* y, cudaStream_t st) {
    const dim3 grid((N + 8 * RW - 1) / (8 * RW));
    if (M == 1) k_gemv_lds_tb<CODE, 1, X16, RW, OutT><<<grid, 256, 0, st>>>(w_raw, w_sc, w_sd, w_su, xh, xl, xsc, M, N, K, y);
    else if (M == 2) k_gemv_lds_tb<CODE, 2, X16, RW, OutT><<<grid, 256, 0, st>>>(w_raw, w_sc, w_sd, w_su, xh, xl, xsc, M, N, K, y);
    else if (M <= 4) k_gemv_lds_tb<CODE, 4, X16, RW, OutT><<<grid, 256, 0, st>>>(w_raw, w_sc, w_sd, w_su, xh, xl, xsc, M, N, K, y);
    else k_gemv_lds_tb<CODE, 8, X16, RW, OutT><<<grid, 256, 0, st>>>(w_raw, w_sc, w_sd, w_su, xh, xl, xsc, M, N, K, y);
}

template <bool ACT>
__global__ void __launch_bounds__(32) k_dm_prep_i8(
    const __nv_bfloat16* __restrict__ x, int K, int fwht, float clamp_scale,
    int8_t* __restrict__ xh, float* __restrict__ xsc) {
    const int ch = blockIdx.x, m = blockIdx.y, lane = threadIdx.x;
    float v[4];
    const __nv_bfloat16* xr = x + (size_t)m * K + ch * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float f = __bfloat162float(xr[i]);
        v[i] = ACT ? act_relu2(f, clamp_scale) : f;
    }
    if (fwht) warp_fwht128(v, lane);
    float s;
    uint32_t wh, wl;
    sm86q::quant128<false>(v, s, wh, wl);
    *reinterpret_cast<uint32_t*>(xh + (size_t)m * K + ch * 128 + lane * 4) = wh;
    if (lane == 0) xsc[(size_t)m * (K >> 7) + ch] = s;
}

template <int CODE, bool ACT, typename OutT>
static bool try_launch_lds_tb(
    const void* w_raw, const float* w_sc, const uint16_t* w_sd, const uint32_t* w_su,
    const __nv_bfloat16* x, int M, int N, int K, bool fwht, float cs, OutT* y, cudaStream_t st) {
    const int mode = lds_tb_mode();
    if (mode <= 0 || M < 1 || M > 8 || (K % 512) != 0) return false;
    static const int x16_env = std::getenv("NCX_HIP_LDS_X16") ? std::atoi(std::getenv("NCX_HIP_LDS_X16")) : 1;
    static const int rw_env = std::getenv("NCX_HIP_LDS_RW") ? std::atoi(std::getenv("NCX_HIP_LDS_RW")) : 1;
    const bool use_x16 = (x16_env != 0);
    // When X16=false (1-plane INT8), run for M >= 1 too so T=1 plain and T=2..8 verify stay 100% bit-identical!
    if (use_x16 && mode == 1 && M < 2) return false;
    const bool use_rw2 = (rw_env >= 2) && (N >= 16);
    if (!sm86q::dm_slots_ready()) dm_init_slots(nullptr);
    sm86q::DmSlot& s = sm86q::dm_slot_for(st);
    if (use_x16) {
        if (ACT) sm86q::k_dm_prep<true><<<dim3(K / 128, M), 32, 0, st>>>(x, K, fwht ? 1 : 0, cs, s.xh, s.xl, s.xsc);
        else sm86q::k_dm_prep<false><<<dim3(K / 128, M), 32, 0, st>>>(x, K, fwht ? 1 : 0, cs, s.xh, s.xl, s.xsc);
        if (use_rw2) dispatch_lds_tb<CODE, true, 2, OutT>(w_raw, w_sc, w_sd, w_su, s.xh, s.xl, s.xsc, M, N, K, y, st);
        else dispatch_lds_tb<CODE, true, 1, OutT>(w_raw, w_sc, w_sd, w_su, s.xh, s.xl, s.xsc, M, N, K, y, st);
    } else {
        if (ACT) k_dm_prep_i8<true><<<dim3(K / 128, M), 32, 0, st>>>(x, K, fwht ? 1 : 0, cs, s.xh, s.xsc);
        else k_dm_prep_i8<false><<<dim3(K / 128, M), 32, 0, st>>>(x, K, fwht ? 1 : 0, cs, s.xh, s.xsc);
        if (use_rw2) dispatch_lds_tb<CODE, false, 2, OutT>(w_raw, w_sc, w_sd, w_su, s.xh, s.xl, s.xsc, M, N, K, y, st);
        else dispatch_lds_tb<CODE, false, 1, OutT>(w_raw, w_sc, w_sd, w_su, s.xh, s.xl, s.xsc, M, N, K, y, st);
    }
    return true;
}

#if defined(STRATA_USE_HIP)
// ------------------------------------------------------------------------------------------------
// Cleanroom Wave32 Fused GDP T=1 Kernel for AMD HIP (conv1d+SiLU + 3-HH recurrence + gated o-norm).
// Matches nc_gdp_t1_fused bit-for-bit across all 24 heads while eliminating 64 launches/token.
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ float hip_gdp_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float hip_gdp_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float hip_gdp_softplus(float x) { return (x <= 20.0f) ? log1pf(expf(x)) : x; }
__device__ __forceinline__ float hip_gdp_wsum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}
__device__ __forceinline__ void hip_gdp_reduce8(float (&v)[8]) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) v[r] += __shfl_xor_sync(0xFFFFFFFFu, v[r], off);
    }
}
__device__ __forceinline__ float2 hip_bf162_f32x2(uint32_t pair_bits) {
    float2 r;
    r.x = __uint_as_float((pair_bits & 0xFFFFu) << 16);
    r.y = __uint_as_float(pair_bits & 0xFFFF0000u);
    return r;
}
__device__ __forceinline__ uint32_t hip_f32x2_bf162(float a, float b) {
    __nv_bfloat16 ba = __float2bfloat16_rn(a);
    __nv_bfloat16 bb = __float2bfloat16_rn(b);
    uint16_t ra, rb;
    __builtin_memcpy(&ra, &ba, 2);
    __builtin_memcpy(&rb, &bb, 2);
    return (uint32_t)ra | ((uint32_t)rb << 16);
}

// Cleanroom Wave32 Fused GDP Kernel for AMD HIP (T = 1..8, optional history recording for rollback).
// Reads directly from packed d_gdp_fused [T, H*(128+384+192+64+1+3)] (no split6 launch!), loads ssm_state
// and conv1d shift-registers ONCE per block, loops t=0..T-1 in registers, writes optional rollback histories,
// and stores final state ONCE. Bit-identical to sequential T=1 execution across all 24 heads!
__global__ void __launch_bounds__(256) k_hip_gdp_fused(
    const __nv_bfloat16* __restrict__ fused_in, int T,
    __nv_bfloat16* __restrict__ q_st, const __nv_bfloat16* __restrict__ q_w,
    __nv_bfloat16* __restrict__ k_st, const __nv_bfloat16* __restrict__ k_w,
    __nv_bfloat16* __restrict__ v_st, const __nv_bfloat16* __restrict__ v_w,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias, float* __restrict__ ssm_state,
    const __nv_bfloat16* __restrict__ onw, __nv_bfloat16* __restrict__ out,
    int H, float decay_lower_bound, float eps,
    __nv_bfloat16* __restrict__ q_hist, __nv_bfloat16* __restrict__ k_hist,
    __nv_bfloat16* __restrict__ v_hist, float* __restrict__ ssm_hist,
    int8_t* __restrict__ xq_out, float* __restrict__ xsc_out) {
    constexpr int DV = 64, NHH = 3, NW = 8, RPW = DV / NW;
    constexpr int NQ = 128, NK = NHH * 128, NV = NHH * DV, NCH = NQ + NK + NV;
    __shared__ __align__(16) __nv_bfloat16 s_q[128];
    __shared__ __align__(16) __nv_bfloat16 s_k[NHH * 128];
    __shared__ __align__(16) __nv_bfloat16 s_v[NHH * DV];
    __shared__ __align__(16) __nv_bfloat16 s_o[DV];
    __shared__ float s_w[2];
    const int h = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int dq = H * NQ, dk = H * NK, dv = H * NV, dg = H * DV, dd = H, db = H * NHH;
    const int fused_stride = dq + dk + dv + dg + dd + db;

    float cw[3][4];
    float cs0[3], cs1[3], cs2[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int ch = tid + 256 * i;
        cw[i][0] = cw[i][1] = cw[i][2] = cw[i][3] = 0.f;
        cs0[i] = cs1[i] = cs2[i] = 0.f;
        if (ch < NCH) {
            const __nv_bfloat16* w;
            const __nv_bfloat16* st;
            if (ch < NQ) {
                const int c = h * NQ + ch;
                w = q_w + (int64_t)c * 4;
                st = q_st + (int64_t)c * 3;
            } else if (ch < NQ + NK) {
                const int c = h * NK + (ch - NQ);
                w = k_w + (int64_t)c * 4;
                st = k_st + (int64_t)c * 3;
            } else {
                const int c = h * NV + (ch - NQ - NK);
                w = v_w + (int64_t)c * 4;
                st = v_st + (int64_t)c * 3;
            }
            cw[i][0] = __bfloat162float(w[0]); cw[i][1] = __bfloat162float(w[1]);
            cw[i][2] = __bfloat162float(w[2]); cw[i][3] = __bfloat162float(w[3]);
            cs0[i] = __bfloat162float(st[0]); cs1[i] = __bfloat162float(st[1]); cs2[i] = __bfloat162float(st[2]);
        }
    }

    const float neg_exp_a = -expf(A_log[h]);
    const float bias_h = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);
    const int dv0 = wid * RPW;
    float4* head_state4 = reinterpret_cast<float4*>(ssm_state + (int64_t)h * DV * 128);
    float4 s[RPW];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) s[r] = head_state4[(int64_t)(dv0 + r) * 32 + lane];
    const float onw_t = tid < DV ? __bfloat162float(onw[(int64_t)h * DV + tid]) : 0.f;

    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* row = fused_in + (int64_t)t * fused_stride;
        const __nv_bfloat16* q_in = row;
        const __nv_bfloat16* k_in = row + dq;
        const __nv_bfloat16* v_in = row + dq + dk;
        const __nv_bfloat16* gate = row + dq + dk + dv;
        const __nv_bfloat16* decay_raw = row + dq + dk + dv + dg;
        const __nv_bfloat16* beta_raw = row + dq + dk + dv + dg + dd;

        const float dec_raw = __bfloat162float(decay_raw[h]);
        float beta_raw_f[NHH];
        #pragma unroll
        for (int hh = 0; hh < NHH; ++hh) beta_raw_f[hh] = __bfloat162float(beta_raw[h * NHH + hh]);
        const float gate_t = tid < DV ? __bfloat162float(gate[(int64_t)h * DV + tid]) : 0.f;

        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int ch = tid + 256 * i;
            if (ch < NCH) {
                float x;
                __nv_bfloat16 *dst, *chist = nullptr;
                int c = 0, C = 0;
                if (ch < NQ) { c = h * NQ + ch; C = dq; x = __bfloat162float(q_in[c]); dst = s_q + ch; chist = q_hist; }
                else if (ch < NQ + NK) { c = h * NK + (ch - NQ); C = dk; x = __bfloat162float(k_in[c]); dst = s_k + (ch - NQ); chist = k_hist; }
                else { c = h * NV + (ch - NQ - NK); C = dv; x = __bfloat162float(v_in[c]); dst = s_v + (ch - NQ - NK); chist = v_hist; }
                const float y = fmaf(cs0[i], cw[i][0], fmaf(cs1[i], cw[i][1], fmaf(cs2[i], cw[i][2], x * cw[i][3])));
                *dst = __float2bfloat16_rn(hip_gdp_silu(y));
                // Match BF16 round-trip of sequential T=1 state storage for bit-exact Spec2 parity!
                const __nv_bfloat16 b0 = __float2bfloat16_rn(cs1[i]);
                const __nv_bfloat16 b1 = __float2bfloat16_rn(cs2[i]);
                const __nv_bfloat16 b2 = __float2bfloat16_rn(x);
                cs0[i] = __bfloat162float(b0);
                cs1[i] = __bfloat162float(b1);
                cs2[i] = __bfloat162float(b2);
                if (chist != nullptr) {
                    __nv_bfloat16* ht = chist + ((int64_t)t * C + c) * 3;
                    ht[0] = b0; ht[1] = b1; ht[2] = b2;
                }
            }
        }
        __syncthreads();

        const float d_in = dec_raw + bias_h;
        const float decay_f = expf(fmaxf(neg_exp_a * hip_gdp_softplus(d_in), decay_lower_bound));
        #pragma unroll
        for (int r = 0; r < RPW; ++r) { s[r].x *= decay_f; s[r].y *= decay_f; s[r].z *= decay_f; s[r].w *= decay_f; }
        #pragma unroll
        for (int hh = 0; hh < NHH; ++hh) {
            const uint2 kb = reinterpret_cast<const uint2*>(s_k + hh * 128)[lane];
            const float2 k01 = hip_bf162_f32x2(kb.x);
            const float2 k23 = hip_bf162_f32x2(kb.y);
            const float ksq = hip_gdp_wsum(fmaf(k23.y, k23.y, fmaf(k23.x, k23.x, fmaf(k01.y, k01.y, k01.x * k01.x))));
            const float kinv = rsqrtf(ksq + 1e-6f);
            const float kx = k01.x * kinv, ky = k01.y * kinv, kz = k23.x * kinv, kw = k23.y * kinv;
            float kv[RPW];
            #pragma unroll
            for (int r = 0; r < RPW; ++r) kv[r] = fmaf(s[r].w, kw, fmaf(s[r].z, kz, fmaf(s[r].y, ky, s[r].x * kx)));
            hip_gdp_reduce8(kv);
            const float beta_f = hip_gdp_sigmoid(beta_raw_f[hh]);
            #pragma unroll
            for (int j = 0; j < RPW / 2; ++j) {
                const float2 vf = hip_bf162_f32x2(*reinterpret_cast<const uint32_t*>(s_v + hh * DV + dv0 + 2 * j));
                const float d0 = (vf.x - kv[2 * j]) * beta_f;
                const float d1 = (vf.y - kv[2 * j + 1]) * beta_f;
                s[2 * j].x = fmaf(d0, kx, s[2 * j].x); s[2 * j].y = fmaf(d0, ky, s[2 * j].y); s[2 * j].z = fmaf(d0, kz, s[2 * j].z); s[2 * j].w = fmaf(d0, kw, s[2 * j].w);
                s[2 * j + 1].x = fmaf(d1, kx, s[2 * j + 1].x); s[2 * j + 1].y = fmaf(d1, ky, s[2 * j + 1].y);
                s[2 * j + 1].z = fmaf(d1, kz, s[2 * j + 1].z); s[2 * j + 1].w = fmaf(d1, kw, s[2 * j + 1].w);
            }
        }
        const uint2 qb = reinterpret_cast<const uint2*>(s_q)[lane];
        const float2 q01 = hip_bf162_f32x2(qb.x);
        const float2 q23 = hip_bf162_f32x2(qb.y);
        const float qsq = hip_gdp_wsum(fmaf(q23.y, q23.y, fmaf(q23.x, q23.x, fmaf(q01.y, q01.y, q01.x * q01.x))));
        const float qinv = rsqrtf(qsq + 1e-6f) * q_scale;
        const float qx = q01.x * qinv, qy = q01.y * qinv, qz = q23.x * qinv, qw = q23.y * qinv;
        float o[RPW];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) o[r] = fmaf(s[r].w, qw, fmaf(s[r].z, qz, fmaf(s[r].y, qy, s[r].x * qx)));
        hip_gdp_reduce8(o);
        if (lane == 0) {
            #pragma unroll
            for (int j = 0; j < RPW / 2; ++j) *reinterpret_cast<uint32_t*>(s_o + dv0 + 2 * j) = hip_f32x2_bf162(o[2 * j], o[2 * j + 1]);
        }
        if (ssm_hist != nullptr) {
            float4* hist4 = reinterpret_cast<float4*>(ssm_hist + ((int64_t)t * H + h) * DV * 128);
            #pragma unroll
            for (int r = 0; r < RPW; ++r) hist4[(int64_t)(dv0 + r) * 32 + lane] = s[r];
        }
        __syncthreads();
        float g = 0.f;
        if (tid < DV) {
            g = __bfloat162float(s_o[tid]) * hip_gdp_silu(gate_t);
            const float sq = hip_gdp_wsum(g * g);
            if ((tid & 31) == 0) s_w[tid >> 5] = sq;
        }
        __syncthreads();
        if (tid < DV) {
            const float inv_rms = rsqrtf(fmaf(s_w[0] + s_w[1], 1.0f / (float)DV, eps));
            const __nv_bfloat16 bf = __float2bfloat16_rn(g * inv_rms * onw_t);
            out[(int64_t)t * dg + (int64_t)h * DV + tid] = bf;
            if (xq_out && xsc_out) {
                const float fv = __bfloat162float(bf);
                float m = fabsf(fv);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
                const float sc = (m > 0.0f) ? (m * (1.0f / 127.0f)) : 0.0f;
                const float inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
                const int q = max(-127, min(127, __float2int_rn(fv * inv)));
                xq_out[(int64_t)t * dg + (int64_t)h * DV + tid] = static_cast<int8_t>(q);
                if ((tid & 31) == 0) xsc_out[(int64_t)t * (dg >> 5) + (int64_t)h * 2 + (tid >> 5)] = sc;
            }
        }
        if (t + 1 < T) __syncthreads();
    }

    // Store final SSM + conv1d states ONCE after all T tokens
    #pragma unroll
    for (int r = 0; r < RPW; ++r) head_state4[(int64_t)(dv0 + r) * 32 + lane] = s[r];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int ch = tid + 256 * i;
        if (ch < NCH) {
            __nv_bfloat16* st;
            if (ch < NQ) st = q_st + (int64_t)(h * NQ + ch) * 3;
            else if (ch < NQ + NK) st = k_st + (int64_t)(h * NK + (ch - NQ)) * 3;
            else st = v_st + (int64_t)(h * NV + (ch - NQ - NK)) * 3;
            st[0] = __float2bfloat16_rn(cs0[i]);
            st[1] = __float2bfloat16_rn(cs1[i]);
            st[2] = __float2bfloat16_rn(cs2[i]);
        }
    }
}
#endif

}  // namespace hipq

void set_hip_lds_tb(int mode) { hipq::g_hip_lds_tb = mode; }

void launch_gdp_fused(const __nv_bfloat16* fused_in, int T,
                      __nv_bfloat16* q_st, const __nv_bfloat16* q_w,
                      __nv_bfloat16* k_st, const __nv_bfloat16* k_w,
                      __nv_bfloat16* v_st, const __nv_bfloat16* v_w,
                      const float* A_log, const float* dt_bias, float* ssm_state,
                      const __nv_bfloat16* o_norm_w, __nv_bfloat16* out,
                      int n_heads, float decay_lower_bound, float eps,
                      __nv_bfloat16* q_hist, __nv_bfloat16* k_hist,
                      __nv_bfloat16* v_hist, float* ssm_hist, cudaStream_t st,
                      int8_t* xq_out, float* xsc_out) {
#if defined(STRATA_USE_HIP)
    hipq::k_hip_gdp_fused<<<dim3(n_heads), dim3(256), 0, st>>>(
        fused_in, T, q_st, q_w, k_st, k_w, v_st, v_w, A_log, dt_bias,
        ssm_state, o_norm_w, out, n_heads, decay_lower_bound, eps,
        q_hist, k_hist, v_hist, ssm_hist, xq_out, xsc_out);
#else
    (void)fused_in; (void)T; (void)q_st; (void)q_w; (void)k_st; (void)k_w;
    (void)v_st; (void)v_w; (void)A_log; (void)dt_bias; (void)ssm_state;
    (void)o_norm_w; (void)out; (void)n_heads; (void)decay_lower_bound; (void)eps;
    (void)q_hist; (void)k_hist; (void)v_hist; (void)ssm_hist; (void)st;
    (void)xq_out; (void)xsc_out;
#endif
}
