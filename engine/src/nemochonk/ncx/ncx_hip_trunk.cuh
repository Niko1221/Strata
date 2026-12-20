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
        case 3072: launch_h_inst<3072, RW, X16, ACT, OutT>(q, sc, x, N, fwht, cs, y, st); break;
        case 4096: launch_h_inst<4096, RW, X16, ACT, OutT>(q, sc, x, N, fwht, cs, y, st); break;
        case 6144: launch_h_inst<6144, RW, X16, ACT, OutT>(q, sc, x, N, fwht, cs, y, st); break;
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
// Tiles K in 512-element chunks into <= 8.125 KiB static LDS so all M tokens in a DMTP-5 verify
// window read trunk weights ONCE (even for K=6144/12288) with full occupancy and zero L1/L2
// activation thrashing across warps. Exact same dp4a/fmaf/shuffle order as sm86q::k_gemv_q8dg
// and qsub::k_gemv_qsub_dg -> bit-exact row invariance for lossless DMTP-5.
// ------------------------------------------------------------------------------------------------
template <int CODE, int MT, typename OutT>
__global__ void __launch_bounds__(256) k_gemv_lds_tb(
    const void* __restrict__ w_raw, const float* __restrict__ w_sc,
    const uint16_t* __restrict__ w_sd, const uint32_t* __restrict__ w_su,
    const int8_t* __restrict__ xh, const int8_t* __restrict__ xl, const float* __restrict__ xsc,
    int M, int N, int K, OutT* __restrict__ y) {
    alignas(16) __shared__ int8_t s_xh[MT][512];
    alignas(16) __shared__ int8_t s_xl[MT][512];
    __shared__ float s_xsc[MT][4];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int row = (int)blockIdx.x * 8 + warp;
    const bool valid = (row < N);
    const int NCH = K >> 7;
    const size_t sb_row = (size_t)row * (K >> 8);

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.f;

    #pragma unroll 1
    for (int c = 0; c < K; c += 512) {
        // Cooperatively load [M][512] int8 activation planes + [M][4] scales into 8 KiB LDS
        const int n_u4 = MT * 32;  // 32 uint4 (512 B) per token -> <= 256 uint4 total
        if (tid < n_u4) {
            const int tm = tid >> 5, c16 = tid & 31;
            if (tm < M) {
                const size_t goff = (size_t)tm * K + c + c16 * 16;
                *reinterpret_cast<uint4*>(&s_xh[tm][c16 * 16]) = *reinterpret_cast<const uint4*>(xh + goff);
                *reinterpret_cast<uint4*>(&s_xl[tm][c16 * 16]) = *reinterpret_cast<const uint4*>(xl + goff);
            }
        }
        if (tid < MT * 4) {
            const int tm = tid >> 2, sub = tid & 3;
            s_xsc[tm][sub] = (tm < M) ? xsc[tm * NCH + (c >> 7) + sub] : 0.f;
        }
        __syncthreads();

        if (valid) {
            const int base = c + lane * 16;
            const int lbase = lane * 16;
            const int lsub = lane >> 3;  // 0..3 (which 128-elem activation scale block)
            int w0, w1, w2, w3;
            float ec;
            if constexpr (CODE == DC_S8) {
                const auto* q = static_cast<const int8_t*>(w_raw);
                const uint4 qv = ncx_ldcs_u4(reinterpret_cast<const uint4*>(q + (size_t)row * K + base));
                ec = w_sc[(size_t)row * (K >> 6) + (base >> 6)];
                w0 = (int)qv.x; w1 = (int)qv.y; w2 = (int)qv.z; w3 = (int)qv.w;
            } else {  // DC_S4
                const auto* q4 = static_cast<const uint8_t*>(w_raw);
                const uint2 qv = qsub::ldcs_u2(reinterpret_cast<const uint2*>(q4 + (size_t)row * (K >> 1) + (base >> 1)));
                const size_t sb = sb_row + (base >> 8);
                ec = qsub::sk_half_eff(w_sd[sb], w_su[sb], (base >> 6) & 3);
                w0 = qsub::s4_unpack4_lo(qv.x);
                w1 = qsub::s4_unpack4_hi(qv.x);
                w2 = qsub::s4_unpack4_lo(qv.y);
                w3 = qsub::s4_unpack4_hi(qv.y);
            }
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const uint4 h4 = *reinterpret_cast<const uint4*>(&s_xh[m][lbase]);
                    const uint4 l4 = *reinterpret_cast<const uint4*>(&s_xl[m][lbase]);
                    int sh = __dp4a(w0, (int)h4.x, 0), sl = __dp4a(w0, (int)l4.x, 0);
                    sh = __dp4a(w1, (int)h4.y, sh); sl = __dp4a(w1, (int)l4.y, sl);
                    sh = __dp4a(w2, (int)h4.z, sh); sl = __dp4a(w2, (int)l4.z, sl);
                    sh = __dp4a(w3, (int)h4.w, sh); sl = __dp4a(w3, (int)l4.w, sl);
                    acc[m] = fmaf(ec * s_xsc[m][lsub], (float)(sh * 256 + sl), acc[m]);
                }
            }
        }
        __syncthreads();
    }

    if (valid) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float a = acc[m];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0 && m < M) y[(size_t)m * N + row] = cvt_out<OutT>(a);
        }
    }
}

static int g_hip_lds_tb = 0;

static int lds_tb_mode() {
    if (const char* v = std::getenv("NCX_HIP_LDS_TB")) return std::atoi(v);
    return g_hip_lds_tb;  // 0 = off, 1 = M >= 2 (gfx12 default via arch_table), 2 = M >= 1
}

template <int CODE, bool ACT, typename OutT>
static bool try_launch_lds_tb(
    const void* w_raw, const float* w_sc, const uint16_t* w_sd, const uint32_t* w_su,
    const __nv_bfloat16* x, int M, int N, int K, bool fwht, float cs, OutT* y, cudaStream_t st) {
    const int mode = lds_tb_mode();
    if (mode <= 0 || M < 1 || M > 8 || (K % 512) != 0) return false;
    if (mode == 1 && M < 2) return false;
    if (!sm86q::dm_slots_ready()) dm_init_slots(nullptr);
    sm86q::DmSlot& s = sm86q::dm_slot_for(st);
    if (ACT) sm86q::k_dm_prep<true><<<dim3(K / 128, M), 32, 0, st>>>(x, K, fwht ? 1 : 0, cs, s.xh, s.xl, s.xsc);
    else sm86q::k_dm_prep<false><<<dim3(K / 128, M), 32, 0, st>>>(x, K, fwht ? 1 : 0, cs, s.xh, s.xl, s.xsc);
    const dim3 grid((N + 7) / 8);
    if (M == 1) k_gemv_lds_tb<CODE, 1, OutT><<<grid, 256, 0, st>>>(w_raw, w_sc, w_sd, w_su, s.xh, s.xl, s.xsc, M, N, K, y);
    else if (M == 2) k_gemv_lds_tb<CODE, 2, OutT><<<grid, 256, 0, st>>>(w_raw, w_sc, w_sd, w_su, s.xh, s.xl, s.xsc, M, N, K, y);
    else if (M <= 4) k_gemv_lds_tb<CODE, 4, OutT><<<grid, 256, 0, st>>>(w_raw, w_sc, w_sd, w_su, s.xh, s.xl, s.xsc, M, N, K, y);
    else k_gemv_lds_tb<CODE, 8, OutT><<<grid, 256, 0, st>>>(w_raw, w_sc, w_sd, w_su, s.xh, s.xl, s.xsc, M, N, K, y);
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

__global__ void __launch_bounds__(256) k_hip_gdp_t1_fused(
    const __nv_bfloat16* __restrict__ q_in, __nv_bfloat16* __restrict__ q_st, const __nv_bfloat16* __restrict__ q_w,
    const __nv_bfloat16* __restrict__ k_in, __nv_bfloat16* __restrict__ k_st, const __nv_bfloat16* __restrict__ k_w,
    const __nv_bfloat16* __restrict__ v_in, __nv_bfloat16* __restrict__ v_st, const __nv_bfloat16* __restrict__ v_w,
    const __nv_bfloat16* __restrict__ decay_raw, const __nv_bfloat16* __restrict__ beta_raw,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias, float* __restrict__ ssm_state,
    const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ onw, __nv_bfloat16* __restrict__ out,
    int H, float decay_lower_bound, float eps) {
    constexpr int DV = 64, NHH = 3, NW = 8, RPW = DV / NW;
    __shared__ __align__(16) __nv_bfloat16 s_q[128];
    __shared__ __align__(16) __nv_bfloat16 s_k[NHH * 128];
    __shared__ __align__(16) __nv_bfloat16 s_v[NHH * DV];
    __shared__ __align__(16) __nv_bfloat16 s_o[DV];
    __shared__ float s_w[2];
    const int h = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    constexpr int NQ = 128, NK = NHH * 128, NV = NHH * DV, NCH = NQ + NK + NV;
    float cw[3][4];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int ch = tid + 256 * i;
        cw[i][0] = cw[i][1] = cw[i][2] = cw[i][3] = 0.f;
        if (ch < NCH) {
            const __nv_bfloat16* w = (ch < NQ) ? q_w + (int64_t)(h * NQ + ch) * 4
                                   : (ch < NQ + NK) ? k_w + (int64_t)(h * NK + (ch - NQ)) * 4
                                                    : v_w + (int64_t)(h * NV + (ch - NQ - NK)) * 4;
            cw[i][0] = __bfloat162float(w[0]); cw[i][1] = __bfloat162float(w[1]);
            cw[i][2] = __bfloat162float(w[2]); cw[i][3] = __bfloat162float(w[3]);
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
    const float dec_raw = __bfloat162float(decay_raw[h]);
    float beta_raw_f[NHH];
    #pragma unroll
    for (int hh = 0; hh < NHH; ++hh) beta_raw_f[hh] = __bfloat162float(beta_raw[h * NHH + hh]);
    const float gate_t = tid < DV ? __bfloat162float(gate[(int64_t)h * DV + tid]) : 0.f;

    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int ch = tid + 256 * i;
        if (ch < NCH) {
            const __nv_bfloat16* in;
            __nv_bfloat16 *cst, *dst;
            int c;
            if (ch < NQ) { c = h * NQ + ch; in = q_in; cst = q_st; dst = s_q + ch; }
            else if (ch < NQ + NK) { c = h * NK + (ch - NQ); in = k_in; cst = k_st; dst = s_k + (ch - NQ); }
            else { c = h * NV + (ch - NQ - NK); in = v_in; cst = v_st; dst = s_v + (ch - NQ - NK); }
            __nv_bfloat16* st = cst + (int64_t)c * 3;
            const float s0c = __bfloat162float(st[0]), s1c = __bfloat162float(st[1]), s2c = __bfloat162float(st[2]);
            const float x = __bfloat162float(in[c]);
            const float y = fmaf(s0c, cw[i][0], fmaf(s1c, cw[i][1], fmaf(s2c, cw[i][2], x * cw[i][3])));
            *dst = __float2bfloat16_rn(hip_gdp_silu(y));
            st[0] = __float2bfloat16_rn(s1c);
            st[1] = __float2bfloat16_rn(s2c);
            st[2] = __float2bfloat16_rn(x);
        }
    }
    __syncthreads();
    {
        const float d_in = dec_raw + bias_h;
        const float decay_f = expf(fmaxf(neg_exp_a * hip_gdp_softplus(d_in), decay_lower_bound));
        #pragma unroll
        for (int r = 0; r < RPW; ++r) { s[r].x *= decay_f; s[r].y *= decay_f; s[r].z *= decay_f; s[r].w *= decay_f; }
        #pragma unroll
        for (int hh = 0; hh < NHH; ++hh) {
            const uint2 kb = reinterpret_cast<const uint2*>(s_k + hh * 128)[lane];
            const float2 k01 = hip_bf162_f32x2(kb.x);
            const float2 k23 = hip_bf162_f32x2(kb.y);
            const float ksq = hip_gdp_wsum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y);
            const float kinv = rsqrtf(ksq + 1e-6f);
            const float kx = k01.x * kinv, ky = k01.y * kinv, kz = k23.x * kinv, kw = k23.y * kinv;
            float kv[RPW];
            #pragma unroll
            for (int r = 0; r < RPW; ++r) kv[r] = s[r].x * kx + s[r].y * ky + s[r].z * kz + s[r].w * kw;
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
        const float qsq = hip_gdp_wsum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y);
        const float qinv = rsqrtf(qsq + 1e-6f) * q_scale;
        const float qx = q01.x * qinv, qy = q01.y * qinv, qz = q23.x * qinv, qw = q23.y * qinv;
        float o[RPW];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) o[r] = s[r].x * qx + s[r].y * qy + s[r].z * qz + s[r].w * qw;
        hip_gdp_reduce8(o);
        if (lane == 0) {
            #pragma unroll
            for (int j = 0; j < RPW / 2; ++j) *reinterpret_cast<uint32_t*>(s_o + dv0 + 2 * j) = hip_f32x2_bf162(o[2 * j], o[2 * j + 1]);
        }
        #pragma unroll
        for (int r = 0; r < RPW; ++r) head_state4[(int64_t)(dv0 + r) * 32 + lane] = s[r];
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
        const float inv_rms = rsqrtf((s_w[0] + s_w[1]) / (float)DV + eps);
        out[(int64_t)h * DV + tid] = __float2bfloat16_rn(g * inv_rms * onw_t);
    }
}
#endif

}  // namespace hipq

void set_hip_lds_tb(int mode) { hipq::g_hip_lds_tb = mode; }

void launch_gdp_t1_fused(const __nv_bfloat16* q_in, __nv_bfloat16* q_st, const __nv_bfloat16* q_w,
                         const __nv_bfloat16* k_in, __nv_bfloat16* k_st, const __nv_bfloat16* k_w,
                         const __nv_bfloat16* v_in, __nv_bfloat16* v_st, const __nv_bfloat16* v_w,
                         const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw, const float* A_log, const float* dt_bias,
                         float* ssm_state, const __nv_bfloat16* gate, const __nv_bfloat16* o_norm_w, __nv_bfloat16* out,
                         int n_heads, float decay_lower_bound, float eps, cudaStream_t st) {
#if defined(STRATA_USE_HIP)
    hipq::k_hip_gdp_t1_fused<<<dim3(n_heads), dim3(256), 0, st>>>(
        q_in, q_st, q_w, k_in, k_st, k_w, v_in, v_st, v_w, decay_raw, beta_raw,
        A_log, dt_bias, ssm_state, gate, o_norm_w, out, n_heads, decay_lower_bound, eps);
#else
    (void)q_in; (void)q_st; (void)q_w; (void)k_in; (void)k_st; (void)k_w;
    (void)v_in; (void)v_st; (void)v_w; (void)decay_raw; (void)beta_raw;
    (void)A_log; (void)dt_bias; (void)ssm_state; (void)gate; (void)o_norm_w;
    (void)out; (void)n_heads; (void)decay_lower_bound; (void)eps; (void)st;
#endif
}
