// src/kernels/cuda/fused_gr_sm60.cuh - sm60 Q8 GR kernels + Q8 launch dispatch, included inside
// the anonymous namespace of fused_gr.cu after the shared Q8 types/helpers.
#pragma once

#if defined(STRATA_EXPERIMENTAL_SM60) && !defined(__HIPCC__)
__device__ __forceinline__ int gr_dp4a_s8(uint32_t a, uint32_t b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(int(a), int(b), c);
#else
    const int8_t a0 = int8_t(a & 0xFFu), a1 = int8_t((a >> 8) & 0xFFu),
                 a2 = int8_t((a >> 16) & 0xFFu), a3 = int8_t(a >> 24);
    const int8_t b0 = int8_t(b & 0xFFu), b1 = int8_t((b >> 8) & 0xFFu),
                 b2 = int8_t((b >> 16) & 0xFFu), b3 = int8_t(b >> 24);
    return c + int(a0) * int(b0) + int(a1) * int(b1) + int(a2) * int(b2) + int(a3) * int(b3);
#endif
}

__device__ __forceinline__ uint32_t gr_quant4_s8(float4 v, float inv) {
    auto q1 = [inv](float x) -> uint32_t {
        int q = __float2int_rn(x * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        return uint32_t(uint8_t(int8_t(q)));
    };
    return q1(v.x) | (q1(v.y) << 8) | (q1(v.z) << 16) | (q1(v.w) << 24);
}
// Pascal GP100 (sm_60) coalesced 32-bit Q8_0 loaders + low-register HC_Q8 kernels (generalized for LR % 64 == 0,
// covering both Flash-Next LR=320/N=2560 and Qwen4-35B-A3B q4_lite LR=256/N=2048):
// - q8_warp_load4: 32 lanes read 4 contiguous Q8_0 blocks (136 B = 34 u32, 4-B aligned) via 1.06 coalesced u32 __ldg/lane
// - q8_hw_load2:   16 lanes read 2 contiguous Q8_0 blocks (68 B = 17 u32, 4-B aligned) -> 0 idle lanes for LR % 64 == 0
__device__ __forceinline__ void q8_warp_load4(const uint8_t* row4, int lane, float& d_out, uint32_t& q_out) {
#if defined(__CUDA_ARCH__)
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(row4);
    const uint32_t w0 = __ldg(p32 + lane);
    const uint32_t w1 = lane < 2 ? __ldg(p32 + 32 + lane) : 0u;
    const int bl = lane >> 3, sub = lane & 7;
    const uint32_t dw = __shfl_sync(0xffffffffu, w0, (bl * 17) >> 1);
    d_out = q8_half((bl & 1) ? (dw >> 16) : (dw & 0xFFFFu));
    const int wi = ((bl * 17 + 1) >> 1) + sub;
    const uint32_t a = __shfl_sync(0xffffffffu, w0, wi & 31);
    const uint32_t b = __shfl_sync(0xffffffffu, w0, (wi + 1) & 31);
    const uint32_t c = __shfl_sync(0xffffffffu, w1, sub & 1);
    q_out = (bl & 1) ? (wi >= 32 ? c : a) : __funnelshift_r(a, b, 16);
#else
    (void) row4; (void) lane; d_out = 0.0f; q_out = 0u;
#endif
}

__device__ __forceinline__ void q8_hw_load2(const uint8_t* row2, int lane, float& d_out, uint32_t& q_out) {
#if defined(__CUDA_ARCH__)
    const int hl = lane & 15, hw_base = lane & 16;
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(row2);
    const uint32_t w0 = __ldg(p32 + hl);
    const uint32_t w1 = (hl == 0) ? __ldg(p32 + 16) : 0u;
    const int bl = hl >> 3, sub = hl & 7;
    const uint32_t dw = __shfl_sync(0xffffffffu, w0, hw_base + (bl << 3));
    d_out = q8_half(bl ? (dw >> 16) : (dw & 0xFFFFu));
    const uint32_t a = __shfl_sync(0xffffffffu, w0, hw_base + (((bl ? 9 : 0) + sub) & 15));
    const uint32_t b = __shfl_sync(0xffffffffu, w0, hw_base + ((sub + 1) & 15));
    const uint32_t c = __shfl_sync(0xffffffffu, w1, hw_base);
    q_out = bl ? (sub == 7 ? c : a) : __funnelshift_r(a, b, 16);
#else
    (void) row2; (void) lane; d_out = 0.0f; q_out = 0u;
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 610
#define STRATA_GR_DOWN_MIN_BLKS(T) ((T) <= 7 ? 3 : 2)
#else
#define STRATA_GR_DOWN_MIN_BLKS(T) ((T) <= 5 ? 3 : ((T) <= 7 ? 2 : 1))
#endif

template <int T, int RPW = 2>
// xs[T][Q8_KC] + red = (Q8_KC + 8) * 4 * T bytes (33,024 B at q4_lite T=8): 3 blocks need <= 64 KB/SM (sm_60),
// 2 blocks fit only T<=7 there; sm_61 (96 KB/SM) fits 2 at T=8 (66 KB) and 3 at T<=7.
__global__ void __launch_bounds__(THREADS, STRATA_GR_DOWN_MIN_BLKS(T)) gr_down_q8_sm60_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
#if defined(__CUDA_ARCH__)
    static_assert(Q8_KC / 4 <= THREADS, "gr_down_q8_sm60_kernel requires Q8_KC <= 1024");
    constexpr int P = pow2_ceil(T);
    constexpr int RG_ = LR / (WARPS * RPW);
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == RG_;
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
    const int nrows = inj ? (((m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr) && warp < HC) ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * RPW;
    const uint8_t* wb = inj ? m.a[0].q8_inject : m.a[0].q8_down;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;

    float ssp[P];
#pragma unroll
    for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
    if (t < Q8_KC / 4) {
        const int col = kc * Q8_KC + 4 * t;
        const float4 gn = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
#pragma unroll
        for (int k0 = 0; k0 < T; k0 += 2) {
            constexpr int KN = 2;
            float4 rr[KN], bb[KN];
            float gwk[KN];
#pragma unroll
            for (int kk = 0; kk < KN; ++kk) {
                const int k = k0 + kk;
                if (k < T) {
                    const FusedGrArgs& a = m.a[k];
                    rr[kk] = __ldg(reinterpret_cast<const float4*>(a.R + col));
                    gwk[kk] = 0.0f;
                    if (a.apply) {
                        bb[kk] = __ldg(reinterpret_cast<const float4*>(a.bo_prev + (col - c * N)));
                        gwk[kk] = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
                    }
                }
            }
#pragma unroll
            for (int kk = 0; kk < KN; ++kk) {
                const int k = k0 + kk;
                if (k < T) {
                    float4 r = rr[kk];
                    if (m.a[k].apply) {
                        r.x = fmaf(bb[kk].x, gwk[kk], r.x); r.y = fmaf(bb[kk].y, gwk[kk], r.y);
                        r.z = fmaf(bb[kk].z, gwk[kk], r.z); r.w = fmaf(bb[kk].w, gwk[kk], r.w);
                    }
                    ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
                    *reinterpret_cast<float4*>(&xs[k][4 * t]) = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
                }
            }
        }
    }
    {
        const float v = tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) return;

    constexpr size_t ROW_STRIDE = (size_t) (D / 32) * Q8B;
    constexpr size_t KC_OFF = (size_t) (Q8_KC / 32) * Q8B;
#pragma unroll 1
    for (int rb = 0; rb < RPW; rb += 2) {
        if (rb >= nrows) break;
        const bool has1 = (rb + 1) < nrows && !inj_bf16;
        const uint8_t* rowA = wb + (size_t) (row0 + rb) * ROW_STRIDE + (size_t) kc * KC_OFF;
        const uint8_t* rowB = has1 ? (rowA + ROW_STRIDE) : rowA;
        float acc0[P], acc1[P];
#pragma unroll
        for (int k = 0; k < P; ++k) { acc0[k] = 0.0f; acc1[k] = 0.0f; }
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 wA, wB;
            if (inj_bf16) {
                const uint2 b = __ldg(reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v));
                wA = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                 __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
                wB = make_float4(0.f, 0.f, 0.f, 0.f);
            } else {
                float dA, dB = 0.f;
                uint32_t qA, qB = 0u;
                q8_warp_load4(rowA + s * 4 * Q8B, lane, dA, qA);
                if (has1) q8_warp_load4(rowB + s * 4 * Q8B, lane, dB, qB);
                wA = q8_four(qA, dA);
                if (has1) wB = q8_four(qB, dB);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc0[k] = fmaf(wA.x, x.x, acc0[k]); acc0[k] = fmaf(wA.y, x.y, acc0[k]);
                acc0[k] = fmaf(wA.z, x.z, acc0[k]); acc0[k] = fmaf(wA.w, x.w, acc0[k]);
                if (has1) {
                    acc1[k] = fmaf(wB.x, x.x, acc1[k]); acc1[k] = fmaf(wB.y, x.y, acc1[k]);
                    acc1[k] = fmaf(wB.z, x.z, acc1[k]); acc1[k] = fmaf(wB.w, x.w, acc1[k]);
                }
            }
        }
        const int prow0 = inj ? LR + warp : row0 + rb;
        const float v0 = tsum<P>(acc0, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow0] = v0;
        if (has1) {
            const float v1 = tsum<P>(acc1, lane);
            if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + (row0 + rb + 1)] = v1;
        }
    }
#endif
}
#undef STRATA_GR_DOWN_MIN_BLKS

// Shared up-projection row compute + mixed-input reduction for both sm60 Q8 GR up kernels.
// lo/rsS/g are the callers' __shared__ arrays (row-major: lo[T][LR], rsS[T][HC], g[T][HC][COLS]).
template <int T, int COLS>
__device__ __forceinline__ void gr_up_q8_sm60_body(GrMulti& m, float* __restrict__ lo, const float* __restrict__ rsS,
                                                   float* __restrict__ g, int t, int lane, int hw, int hl, int d0) {
#if defined(__CUDA_ARCH__)
    constexpr int P = pow2_ceil(T);
    constexpr int HW_PER_BLK = WARPS * 2;
    constexpr int RPHW = (HC * COLS) / HW_PER_BLK;
    constexpr int STEPS = LR / 64;
    const int tk = tsum_token<P>(hl << 1);
    const bool owner = (hl == (tsum_lane<P>(tk) >> 1)) && (tk < T);
    constexpr size_t UP_ROW_STRIDE = (size_t) (LR / 32) * Q8B;
#pragma unroll 1
    for (int rb = 0; rb < RPHW; rb += 2) {
        const int r0 = hw + rb * HW_PER_BLK;
        const int c0 = r0 / COLS, dd0 = r0 - c0 * COLS, i0 = c0 * N + d0 + dd0;
        const int r1 = hw + (rb + 1) * HW_PER_BLK;
        const int c1 = r1 / COLS, dd1 = r1 - c1 * COLS, i1 = c1 * N + d0 + dd1;
        const uint8_t* row0 = m.a[0].q8_up + (size_t) i0 * UP_ROW_STRIDE;
        const uint8_t* row1 = m.a[0].q8_up + (size_t) i1 * UP_ROW_STRIDE;

        float rv0 = 0.f, wn0 = 0.f, bo0 = 0.f, ip0 = 0.f;
        float rv1 = 0.f, wn1 = 0.f, bo1 = 0.f, ip1 = 0.f;
        bool apply = false;
        if (owner) {
            const FusedGrArgs& a = m.a[tk];
            rv0 = __ldg(a.R + i0);      wn0 = __ldg(a.w_norm + i0);
            rv1 = __ldg(a.R + i1);      wn1 = __ldg(a.w_norm + i1);
            apply = a.apply;
            if (apply) {
                bo0 = __ldg(a.bo_prev + d0 + dd0); ip0 = a.inj_prev[c0];
                bo1 = __ldg(a.bo_prev + d0 + dd1); ip1 = a.inj_prev[c1];
            }
        }
        float acc0[P], acc1[P];
#pragma unroll
        for (int k = 0; k < P; ++k) { acc0[k] = 0.0f; acc1[k] = 0.0f; }
#pragma unroll
        for (int s = 0; s < STEPS; ++s) {
            float dA, dB;
            uint32_t qA, qB;
            q8_hw_load2(row0 + s * 2 * Q8B, lane, dA, qA);
            q8_hw_load2(row1 + s * 2 * Q8B, lane, dB, qB);
            const float4 wA = q8_four(qA, dA);
            const float4 wB = q8_four(qB, dB);
            const int v = s * 64 + hl * 4;
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&lo[k * LR + v]);
                acc0[k] = fmaf(wA.x, x.x, acc0[k]); acc0[k] = fmaf(wA.y, x.y, acc0[k]);
                acc0[k] = fmaf(wA.z, x.z, acc0[k]); acc0[k] = fmaf(wA.w, x.w, acc0[k]);
                acc1[k] = fmaf(wB.x, x.x, acc1[k]); acc1[k] = fmaf(wB.y, x.y, acc1[k]);
                acc1[k] = fmaf(wB.z, x.z, acc1[k]); acc1[k] = fmaf(wB.w, x.w, acc1[k]);
            }
        }
        const float mine0 = s26ts::tsum<P, 8>(acc0, hl);
        const float mine1 = s26ts::tsum<P, 8>(acc1, hl);
        if (owner) {
            if (apply) {
                rv0 = fmaf(bo0, 2.0f * sigmoidf_(ip0 / (float) HC), rv0);
                m.a[tk].R_out[i0] = rv0;
                rv1 = fmaf(bo1, 2.0f * sigmoidf_(ip1 / (float) HC), rv1);
                m.a[tk].R_out[i1] = rv1;
            }
            g[(tk * HC + c0) * COLS + dd0] = (rv0 * wn0 * rsS[tk * HC + c0]) * sigmoidf_(mine0);
            g[(tk * HC + c1) * COLS + dd1] = (rv1 * wn1 * rsS[tk * HC + c1]) * sigmoidf_(mine1);
        }
    }
    __syncthreads();
    for (int i = t; i < T * COLS; i += THREADS) {
        const int k = i / COLS, col = i - k * COLS;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[(k * HC + c) * COLS + col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail_n<32 / COLS>(m, d0);
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 610
#define STRATA_GR_UP_MIN_BLKS(T) ((T) <= 5 ? 3 : 2)
#else
#define STRATA_GR_UP_MIN_BLKS(T) 4
#endif

template <int T, int COLS = 8>
__global__ void __launch_bounds__(THREADS, STRATA_GR_UP_MIN_BLKS(T)) gr_up_q8_sm60_kernel(GrMulti m, const float* __restrict__ part,
                                                                   const float* __restrict__ ssg) {
#if defined(__CUDA_ARCH__)
    static_assert((LR % 64) == 0 && (HC * COLS) % (WARPS * 2) == 0 && 32 % COLS == 0, "up sm60 geometry");
    constexpr int P = pow2_ceil(T);
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][COLS];
    const int t = threadIdx.x, lane = t & 31;
    const int hw = t >> 4, hl = lane & 15;
    const int d0 = blockIdx.x * COLS;

    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }
    __syncthreads();
    for (int i = t; i < T * PR; i += THREADS) {
        const int k = i / PR, r = i - k * PR;
        if (r >= LR && (blockIdx.x != 0 || m.a[k].w_inject == nullptr)) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            lo[k][r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
    __syncthreads();

    gr_up_q8_sm60_body<T, COLS>(m, &lo[0][0], &rsS[0][0], &g[0][0][0], t, lane, hw, hl, d0);
#endif
}

template <int T>
__global__ void __launch_bounds__(384) gr_lo_q8_sm60_kernel(GrMulti m, const float* __restrict__ part, const float* __restrict__ ssg) {
#if defined(__CUDA_ARCH__)
    __shared__ float rsS[HC];
    const int k = blockIdx.x, r = threadIdx.x;
    if (r < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + r * Q8_CPS + j];
        const float rv = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[r] = rv;
        m.a[k].rs[r] = rv;
    }
    __syncthreads();
    if (r >= PR) return;
    if (r >= LR && m.a[k].w_inject == nullptr) return;
    float sum = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        float p = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) p += __ldg(part + ((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r);
        sum = fmaf(rsS[c], p, sum);
    }
    if (r < LR) {
        const float x = sum / (float) HC;
        m.a[k].lo[r] = x / (1.0f + __expf(-x));
    } else {
        m.a[k].inject_out[r - LR] = sum;
    }
#endif
}

template <int T, int COLS = 16>
__global__ void __launch_bounds__(THREADS, STRATA_GR_UP_MIN_BLKS(T)) gr_up_q8_sm60_lo_kernel(GrMulti m) {
#if defined(__CUDA_ARCH__)
    static_assert((LR % 64) == 0 && (HC * COLS) % (WARPS * 2) == 0 && 32 % COLS == 0, "up sm60 lo geometry");
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][COLS];
    const int t = threadIdx.x, lane = t & 31;
    const int hw = t >> 4, hl = lane & 15;
    const int d0 = blockIdx.x * COLS;

    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        rsS[k][c] = __ldg(m.a[k].rs + c);
    }
    for (int i = t; i < T * (LR / 4); i += THREADS) {
        const int k = i / (LR / 4), j4 = i - k * (LR / 4);
        *reinterpret_cast<float4*>(&lo[k][j4 * 4]) = __ldg(reinterpret_cast<const float4*>(m.a[k].lo) + j4);
    }
    __syncthreads();

    gr_up_q8_sm60_body<T, COLS>(m, &lo[0][0], &rsS[0][0], &g[0][0][0], t, lane, hw, hl, d0);
#endif
}

// ---- sm_61 DP4A GR Q8 kernels (STRATA_GR_DP4A_SM61=1): int8x4 + per-32 scale smem (3.56x smaller), __dp4a ----
template <int T, int RPW = 2>
__global__ void __launch_bounds__(THREADS, T <= 5 ? 3 : 2)
gr_down_q8_sm61_dp4a_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
#if defined(__CUDA_ARCH__)
    static_assert(Q8_KC / 4 <= THREADS && (Q8_KC % 32) == 0, "gr_down_q8_sm61_dp4a_kernel geometry");
    constexpr int P = pow2_ceil(T);
    constexpr int RG_ = LR / (WARPS * RPW);
    __shared__ uint32_t xs_q[T][Q8_KC / 4];
    __shared__ float xs_sc[T][Q8_KC / 32];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == RG_;
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
    const int nrows = inj ? (((m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr) && warp < HC) ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * RPW;
    const uint8_t* wb = inj ? m.a[0].q8_inject : m.a[0].q8_down;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;

    float ssp[P];
#pragma unroll
    for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
    if (t < Q8_KC / 4) {
        const int col = kc * Q8_KC + 4 * t;
        const float4 gn = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            float4 r = __ldg(reinterpret_cast<const float4*>(a.R + col));
            if (a.apply) {
                const float4 bb = __ldg(reinterpret_cast<const float4*>(a.bo_prev + (col - c * N)));
                const float gwk = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
                r.x = fmaf(bb.x, gwk, r.x); r.y = fmaf(bb.y, gwk, r.y);
                r.z = fmaf(bb.z, gwk, r.z); r.w = fmaf(bb.w, gwk, r.w);
            }
            ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
            const float4 rn = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
            float am = fmaxf(fmaxf(fabsf(rn.x), fabsf(rn.y)), fmaxf(fabsf(rn.z), fabsf(rn.w)));
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o, 8));
            const float sc = am > 0.0f ? (am / 127.0f) : 0.0f;
            const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
            xs_q[k][t] = gr_quant4_s8(rn, inv);
            if ((t & 7) == 0) xs_sc[k][t >> 3] = sc;
        }
    }
    {
        const float v = tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) return;

    constexpr size_t ROW_STRIDE = (size_t) (D / 32) * Q8B;
    constexpr size_t KC_OFF = (size_t) (Q8_KC / 32) * Q8B;
#pragma unroll 1
    for (int rb = 0; rb < RPW; rb += 2) {
        if (rb >= nrows) break;
        const bool has1 = (rb + 1) < nrows && !inj_bf16;
        const uint8_t* rowA = wb + (size_t) (row0 + rb) * ROW_STRIDE + (size_t) kc * KC_OFF;
        const uint8_t* rowB = has1 ? (rowA + ROW_STRIDE) : rowA;
        float acc0[P], acc1[P];
#pragma unroll
        for (int k = 0; k < P; ++k) { acc0[k] = 0.0f; acc1[k] = 0.0f; }
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const int b32 = 4 * s + bl;
            const int v4 = b32 * 8 + sub;
            if (inj_bf16) {
                const int v = 32 * b32 + 4 * sub;
                const uint2 b = __ldg(reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v));
                const float4 wA = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                              __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float4 x = q8_four(xs_q[k][v4], xs_sc[k][b32]);
                    acc0[k] = fmaf(wA.x, x.x, acc0[k]); acc0[k] = fmaf(wA.y, x.y, acc0[k]);
                    acc0[k] = fmaf(wA.z, x.z, acc0[k]); acc0[k] = fmaf(wA.w, x.w, acc0[k]);
                }
            } else {
                float dA, dB = 0.f;
                uint32_t qA, qB = 0u;
                q8_warp_load4(rowA + s * 4 * Q8B, lane, dA, qA);
                if (has1) q8_warp_load4(rowB + s * 4 * Q8B, lane, dB, qB);
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const uint32_t xq = xs_q[k][v4];
                    const float xsc = xs_sc[k][b32];
                    acc0[k] = fmaf(dA * xsc, float(gr_dp4a_s8(qA, xq, 0)), acc0[k]);
                    if (has1) acc1[k] = fmaf(dB * xsc, float(gr_dp4a_s8(qB, xq, 0)), acc1[k]);
                }
            }
        }
        const int prow0 = inj ? LR + warp : row0 + rb;
        const float v0 = tsum<P>(acc0, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow0] = v0;
        if (has1) {
            const float v1 = tsum<P>(acc1, lane);
            if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + (row0 + rb + 1)] = v1;
        }
    }
#endif
}

template <int T, int COLS = 16>
__global__ void __launch_bounds__(THREADS, STRATA_GR_UP_MIN_BLKS(T))
gr_up_q8_sm61_lo_dp4a_kernel(GrMulti m) {
#if defined(__CUDA_ARCH__)
    static_assert((LR % 64) == 0 && (HC * COLS) % (WARPS * 2) == 0 && 32 % COLS == 0, "up sm61 dp4a lo geometry");
    constexpr int P = pow2_ceil(T);
    constexpr int HW_PER_BLK = WARPS * 2;
    constexpr int RPHW = (HC * COLS) / HW_PER_BLK;
    constexpr int STEPS = LR / 64;
    __shared__ uint32_t lo_q[T][LR / 4];
    __shared__ float lo_sc[T][LR / 32];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][COLS];
    const int t = threadIdx.x, lane = t & 31;
    const int hw = t >> 4, hl = lane & 15;
    const int d0 = blockIdx.x * COLS;

    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        rsS[k][c] = __ldg(m.a[k].rs + c);
    }
    for (int i = t; i < T * (LR / 4); i += THREADS) {
        const int k = i / (LR / 4), j4 = i - k * (LR / 4);
        const float4 lv = __ldg(reinterpret_cast<const float4*>(m.a[k].lo) + j4);
        float am = fmaxf(fmaxf(fabsf(lv.x), fabsf(lv.y)), fmaxf(fabsf(lv.z), fabsf(lv.w)));
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o, 8));
        const float sc = am > 0.0f ? (am / 127.0f) : 0.0f;
        const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
        lo_q[k][j4] = gr_quant4_s8(lv, inv);
        if ((j4 & 7) == 0) lo_sc[k][j4 >> 3] = sc;
    }
    __syncthreads();

    const int tk = tsum_token<P>(hl << 1);
    const bool owner = (hl == (tsum_lane<P>(tk) >> 1)) && (tk < T);
    constexpr size_t UP_ROW_STRIDE = (size_t) (LR / 32) * Q8B;
#pragma unroll 1
    for (int rb = 0; rb < RPHW; rb += 2) {
        const int r0 = hw + rb * HW_PER_BLK;
        const int c0 = r0 / COLS, dd0 = r0 - c0 * COLS, i0 = c0 * N + d0 + dd0;
        const int r1 = hw + (rb + 1) * HW_PER_BLK;
        const int c1 = r1 / COLS, dd1 = r1 - c1 * COLS, i1 = c1 * N + d0 + dd1;
        const uint8_t* row0 = m.a[0].q8_up + (size_t) i0 * UP_ROW_STRIDE;
        const uint8_t* row1 = m.a[0].q8_up + (size_t) i1 * UP_ROW_STRIDE;

        float rv0 = 0.f, wn0 = 0.f, bo0 = 0.f, ip0 = 0.f;
        float rv1 = 0.f, wn1 = 0.f, bo1 = 0.f, ip1 = 0.f;
        bool apply = false;
        if (owner) {
            const FusedGrArgs& a = m.a[tk];
            rv0 = __ldg(a.R + i0);      wn0 = __ldg(a.w_norm + i0);
            rv1 = __ldg(a.R + i1);      wn1 = __ldg(a.w_norm + i1);
            apply = a.apply;
            if (apply) {
                bo0 = __ldg(a.bo_prev + d0 + dd0); ip0 = a.inj_prev[c0];
                bo1 = __ldg(a.bo_prev + d0 + dd1); ip1 = a.inj_prev[c1];
            }
        }
        float acc0[P], acc1[P];
#pragma unroll
        for (int k = 0; k < P; ++k) { acc0[k] = 0.0f; acc1[k] = 0.0f; }
#pragma unroll
        for (int s = 0; s < STEPS; ++s) {
            float dA, dB;
            uint32_t qA, qB;
            q8_hw_load2(row0 + s * 2 * Q8B, lane, dA, qA);
            q8_hw_load2(row1 + s * 2 * Q8B, lane, dB, qB);
            const int v4 = s * 16 + hl;
            const int b32 = v4 >> 3;
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const uint32_t xq = lo_q[k][v4];
                const float xsc = lo_sc[k][b32];
                acc0[k] = fmaf(dA * xsc, float(gr_dp4a_s8(qA, xq, 0)), acc0[k]);
                acc1[k] = fmaf(dB * xsc, float(gr_dp4a_s8(qB, xq, 0)), acc1[k]);
            }
        }
        const float mine0 = s26ts::tsum<P, 8>(acc0, hl);
        const float mine1 = s26ts::tsum<P, 8>(acc1, hl);
        if (owner) {
            if (apply) {
                rv0 = fmaf(bo0, 2.0f * sigmoidf_(ip0 / (float) HC), rv0);
                m.a[tk].R_out[i0] = rv0;
                rv1 = fmaf(bo1, 2.0f * sigmoidf_(ip1 / (float) HC), rv1);
                m.a[tk].R_out[i1] = rv1;
            }
            g[tk][c0][dd0] = (rv0 * wn0 * rsS[tk][c0]) * sigmoidf_(mine0);
            g[tk][c1][dd1] = (rv1 * wn1 * rsS[tk][c1]) * sigmoidf_(mine1);
        }
    }
    __syncthreads();
    for (int i = t; i < T * COLS; i += THREADS) {
        const int k = i / COLS, col = i - k * COLS;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[k][c][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail_n<32 / COLS>(m, d0);
#endif
}
#undef STRATA_GR_UP_MIN_BLKS
// STRATA_GR_Q8_SM60 modes 1..9. Suffix _D4 selects down kernel RPW=4 (otherwise RPW=2);
// LO_* modes run gr_lo_q8_sm60_kernel + gr_up_q8_sm60_lo_kernel, others use fused gr_up_q8_sm60_kernel.
enum Q8Sm60Mode : int {
    Q8_SM60_OFF       = 0,
    Q8_SM60_UP8       = 1,
    Q8_SM60_UP8_D4    = 2,
    Q8_SM60_UP16      = 3,
    Q8_SM60_UP16_D4   = 4,
    Q8_SM60_LO_UP8    = 5,
    Q8_SM60_LO_UP8_D4 = 6,
    Q8_SM60_LO_UP16   = 7,
    Q8_SM60_LO_UP16_D4 = 8,
    Q8_SM60_AUTO      = 9,   // sm60 default: T<=2 -> UP16, else LO_UP16_D4
};
#endif

template <int T> bool launch_q8_t_sm61_impl(const GrMulti& m, float* part, float* ssg, cudaStream_t st, unsigned long long* stamp_buf,
                                  int stamp_i0) {
#if defined(STRATA_EXPERIMENTAL_SM60) && !defined(__HIPCC__)
    if constexpr ((LR % 64) == 0 && (Q8_KC / 4) <= THREADS && PR <= 384 && T <= 8) {
        static const int q8_sm60 = []() -> int {
            const char* v = std::getenv("STRATA_GR_Q8_SM60");
            if (v != nullptr) return std::atoi(v);
            int dev = 0, maj = 0, mnr = 0;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                maj == 6 && (mnr == 0 || mnr == 1))
                return Q8_SM60_AUTO;
            return Q8_SM60_OFF;
        }();
        if (q8_sm60 > Q8_SM60_OFF) {
            static const bool gr_dp4a_sm61 = []() -> bool {
                const char* v = std::getenv("STRATA_GR_DP4A_SM61");
                if (v == nullptr || v[0] != '1' || v[1] != '\0') return false;
                int dev = 0, maj = 0, mnr = 0;
                if (cudaGetDevice(&dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                    maj == 6 && mnr == 1) {
                    std::fprintf(stderr, "strata gr dp4a sm61: Q8 GR down/up using sm_61 int8x4 __dp4a (STRATA_GR_DP4A_SM61=1)\n");
                    return true;
                }
                return false;
            }();
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
            if (q8_sm60 == Q8_SM60_AUTO) {
                if (gr_dp4a_sm61) {
                    if constexpr (T <= 2) {
                        gr_down_q8_sm61_dp4a_kernel<T, 2><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
                    } else {
                        gr_down_q8_sm61_dp4a_kernel<T, 4><<<dim3(LR / (WARPS * 4) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
                    }
                    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
                    gr_lo_q8_sm60_kernel<T><<<T, 384, 0, st>>>(m, part, ssg);
                    gr_up_q8_sm61_lo_dp4a_kernel<T, 16><<<N / 16, THREADS, 0, st>>>(m);
                    return true;
                }
                if constexpr (T <= 2) {
                    gr_down_q8_sm60_kernel<T, 2><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
                    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
                    gr_up_q8_sm60_kernel<T, 16><<<N / 16, THREADS, 0, st>>>(m, part, ssg);
                } else {
                    gr_down_q8_sm60_kernel<T, 4><<<dim3(LR / (WARPS * 4) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
                    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
                    gr_lo_q8_sm60_kernel<T><<<T, 384, 0, st>>>(m, part, ssg);
                    gr_up_q8_sm60_lo_kernel<T, 16><<<N / 16, THREADS, 0, st>>>(m);
                }
                return true;
            }
            if (q8_sm60 == Q8_SM60_UP8_D4 || q8_sm60 == Q8_SM60_UP16_D4 ||
                q8_sm60 == Q8_SM60_LO_UP8_D4 || q8_sm60 == Q8_SM60_LO_UP16_D4)
                gr_down_q8_sm60_kernel<T, 4><<<dim3(LR / (WARPS * 4) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            else
                gr_down_q8_sm60_kernel<T, 2><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
            if (q8_sm60 >= Q8_SM60_LO_UP8) {
                gr_lo_q8_sm60_kernel<T><<<T, 384, 0, st>>>(m, part, ssg);
                if (q8_sm60 == Q8_SM60_LO_UP16 || q8_sm60 == Q8_SM60_LO_UP16_D4)
                    gr_up_q8_sm60_lo_kernel<T, 16><<<N / 16, THREADS, 0, st>>>(m);
                else
                    gr_up_q8_sm60_lo_kernel<T, 8><<<N / 8, THREADS, 0, st>>>(m);
            } else if (q8_sm60 == Q8_SM60_UP16 || q8_sm60 == Q8_SM60_UP16_D4) {
                gr_up_q8_sm60_kernel<T, 16><<<N / 16, THREADS, 0, st>>>(m, part, ssg);
            } else {
                gr_up_q8_sm60_kernel<T, 8><<<N / 8, THREADS, 0, st>>>(m, part, ssg);
            }
            return true;
        }
    }
#endif
    (void) m; (void) part; (void) ssg; (void) st; (void) stamp_buf; (void) stamp_i0;
    return false;
}
