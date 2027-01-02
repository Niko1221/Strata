// ncx_hip_gdp_scan.cuh - GDP prompt scan for RDNA2, the recurrence of k_gdp_scan_prompt with the per-chunk system kept in registers.
// Included by ncx_gdp_prefill.cuh (inside ncx::gdppp, HIP only).
//
// k_gdp_scan_prompt reduces one dot product at a time and solves the 24 x 24 triangular system with 8 lanes through LDS: a chain of dependent LDS
// loads, on a kernel of 768 waves that leaves the card waiting. Here a wave holds the chunk's 32 vectors X = [K 0..23 | Q 0..7] and
//   * 32 dot products are reduced together: 5 exchange stages halve them 32 -> 1, dot k ends in lane k (same summation tree as wsum32);
//   * lane k is row k of the system. The solve is right-looking: u_i is read from lane i, every later row subtracts its share. Each row sees the
//     same fma sequence (j ascending) as the row-by-row solve, and the query rows (lanes 24..31) come out as the outputs.
// Block: 4 waves x 2 dv rows, grid (H, 8), as k_gdp_scan_prompt. NCX_GDP_SCAN=2 selects k_gdp_scan_prompt.
#pragma once

__device__ __forceinline__ float rl_f(float v, int lane) { return __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(v), lane)); }

template <int N>
__device__ __forceinline__ void bfly_stage(float (&p)[32], int lane) {
    const bool up = (lane & N) != 0;
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        const float mine = up ? p[i + N] : p[i], send = up ? p[i] : p[i + N];
        p[i] = mine + __shfl_xor_sync(0xffffffffu, send, N);
    }
}
// p[k] = this lane's partial of dot k -> dot `lane`, summed over the wave
__device__ __forceinline__ float bfly32(float (&p)[32], int lane) {
    bfly_stage<16>(p, lane); bfly_stage<8>(p, lane); bfly_stage<4>(p, lane); bfly_stage<2>(p, lane); bfly_stage<1>(p, lane);
    return p[0];
}
// a product the compiler may not fuse into the next subtraction (the row-by-row solve cannot fuse it there either: same rounding)
__device__ __forceinline__ float mul_nc(float a, float b) {
    #pragma clang fp contract(off)
    return a * b;
}
__device__ __forceinline__ float dot4_f(const float4& a, const float4& b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

__global__ void __launch_bounds__(128) k_gdp_scan_wave(
    const __nv_bfloat16* __restrict__ fused, const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out, int T, int H, float decay_lower_bound) {
    __shared__ __align__(16) float sX[32][128];
    __shared__ __align__(16) float sG[24][32];
    const int h = blockIdx.x, wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int dv = blockIdx.y * 8 + wid * 2;
    const bool is_k = lane < 24;
    const int tk = is_k ? lane / 3 : lane - 24;    // token of this lane's row
    const int uk = is_k ? lane - tk * 3 : 0;
    const int jend = is_k ? lane : 3 * (tk + 1);   // row k depends on u_j, j < jend

    float4* head_state4 = reinterpret_cast<float4*>(ssm_state + (size_t)h * 64 * 128);
    float4 s0 = head_state4[(size_t)dv * 32 + lane];
    float4 s1 = head_state4[(size_t)(dv + 1) * 32 + lane];
    const float neg_exp_a = -expf(A_log[h]);
    const float bias_h = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);

    for (int t0 = 0; t0 < T; t0 += 8) {
        const int tc = min(8, T - t0);
        const bool live = tk < tc;
        const __nv_bfloat16* row = fused + (size_t)(t0 + (live ? tk : 0)) * FUSED_STRIDE;

        // 1. normalised K / Q rows: 8 per wave
        {
            float4 x[8];
            float p[32];
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int k = m * 4 + wid;
                const bool kk = k < 24;
                const int tl = kk ? k / 3 : k - 24;
                x[m] = make_float4(0.f, 0.f, 0.f, 0.f);
                if (tl < tc) {
                    const __nv_bfloat16* r = fused + (size_t)(t0 + tl) * FUSED_STRIDE;
                    x[m] = ld_bf16x4(r + (kk ? K_OFF + (h * 3 + k - tl * 3) * 128 : Q_OFF + h * 128) + lane * 4);
                }
                p[m] = dot4_f(x[m], x[m]);
            }
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int k = m * 4 + wid;
                float inv = rsqrtf(wsum32(p[m]) + 1e-6f);
                if (k >= 24) inv *= q_scale;
                *reinterpret_cast<float4*>(&sX[k][lane * 4]) = make_float4(x[m].x * inv, x[m].y * inv, x[m].z * inv, x[m].w * inv);
            }
        }

        // decays: gr[b] = product of the decays of tokens b + 1 .. tk, ge = through token tk
        float g_in = 1.0f;
        if (!is_k && live) {
            const float d_in = bf2f_u(row[D_OFF + h]) + bias_h;
            g_in = expf(fmaxf(neg_exp_a * softplus_f(d_in), decay_lower_bound));
        }
        float gr[8], ge = 1.0f;
        #pragma unroll
        for (int b = 7; b >= 0; --b) {
            const float gb = rl_f(g_in, 24 + b);
            gr[b] = b <= tk ? ge : 0.f;
            ge = b <= tk ? ge * gb : ge;
        }
        float beta = 0.f, v0 = 0.f, v1 = 0.f;
        if (is_k && live) {
            beta = sigmoid_f(bf2f_u(row[B_OFF + h * 3 + uk]));
            const __nv_bfloat16* vp = row + V_OFF + (h * 3 + uk) * 64 + dv;
            v0 = bf2f_u(vp[0]);
            v1 = bf2f_u(vp[1]);
        }
        __syncthreads();

        // 2. state projections and Gram columns
        float4 X[32];
        #pragma unroll
        for (int k = 0; k < 32; ++k) X[k] = *reinterpret_cast<const float4*>(&sX[k][lane * 4]);
        float a0, a1;
        {
            float p[32];
            #pragma unroll
            for (int k = 0; k < 32; ++k) p[k] = dot4_f(s0, X[k]);
            a0 = mul_nc(ge, bfly32(p, lane));
            #pragma unroll
            for (int k = 0; k < 32; ++k) p[k] = dot4_f(s1, X[k]);
            a1 = mul_nc(ge, bfly32(p, lane));
        }
        #pragma unroll 1
        for (int j = wid; j < 24; j += 4) {
            const float4 kj = *reinterpret_cast<const float4*>(&sX[j][lane * 4]);
            float p[32];
            #pragma unroll
            for (int k = 0; k < 32; ++k) p[k] = dot4_f(X[k], kj);
            const float d = bfly32(p, lane);
            float g = 0.f;
            #pragma unroll
            for (int b = 0; b < 8; ++b) g = (j / 3 == b) ? gr[b] : g;
            sG[j][lane] = (j < jend && live) ? d * g : 0.f;
        }
        __syncthreads();

        // 3. right-looking solve; u_j lives in scalar registers
        float G[24], u0[24], u1[24];
        #pragma unroll
        for (int j = 0; j < 24; ++j) G[j] = sG[j][lane];
        #pragma unroll
        for (int j = 0; j < 24; ++j) {
            u0[j] = rl_f(beta * (v0 - a0), j);
            u1[j] = rl_f(beta * (v1 - a1), j);
            a0 = fmaf(G[j], u0[j], a0);
            a1 = fmaf(G[j], u1[j], a1);
        }
        if (!is_k && live) {
            __nv_bfloat16* op = out + ((size_t)(t0 + tk) * H + h) * 64 + dv;
            op[0] = f2bf_u(a0);
            op[1] = f2bf_u(a1);
        }

        // 4. state update
        const float g_tot = rl_f(ge, 24 + tc - 1);
        s0.x *= g_tot; s0.y *= g_tot; s0.z *= g_tot; s0.w *= g_tot;
        s1.x *= g_tot; s1.y *= g_tot; s1.z *= g_tot; s1.w *= g_tot;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const float gb = rl_f(gr[b], 24 + tc - 1);
            #pragma unroll
            for (int u = 0; u < 3; ++u) {
                const int j = b * 3 + u;
                const float w0 = u0[j] * gb, w1 = u1[j] * gb;
                const float4 k4 = X[j];
                s0.x = fmaf(w0, k4.x, s0.x); s0.y = fmaf(w0, k4.y, s0.y); s0.z = fmaf(w0, k4.z, s0.z); s0.w = fmaf(w0, k4.w, s0.w);
                s1.x = fmaf(w1, k4.x, s1.x); s1.y = fmaf(w1, k4.y, s1.y); s1.z = fmaf(w1, k4.z, s1.z); s1.w = fmaf(w1, k4.w, s1.w);
            }
        }
    }
    head_state4[(size_t)dv * 32 + lane] = s0;
    head_state4[(size_t)(dv + 1) * 32 + lane] = s1;
}

// 2-Pass RDNA2/3 Exact FP32 GDP Prefill Scan (0-ULP bit-for-bit identical to k_gdp_scan_wave):
//   Pass 1 (k_gdp_gram_prep_r2): grid (sc, H) computes normalized K/Q[32][128] & 24x32 decayed Gram ONCE per (chunk, head)
//           instead of 8x redundantly across blockIdx.y = 0..7.
//   Pass 2 (k_gdp_scan_r2): grid (H, 8) streams precomputed chunks across dv blocks using the caller's existing scratch (0 extra VRAM).
struct alignas(16) GdpChunkR2 {
    float X[32][128];   // 16384 B: normalized K[0..23] and Q[24..31]
    float G[24][32];    //  3072 B: decayed strict lower-triangular Gram
    float ge[32];       //   128 B
    float beta[24];     //    96 B
    float gr_end[8];    //    32 B
    float g_tot;        //     4 B
    int   tc;           //     4 B
    float pad[6];       //    24 B -> 19,712 B per (chunk, head)
};

__global__ void __launch_bounds__(128) k_gdp_gram_prep_r2(
    const __nv_bfloat16* __restrict__ fused, const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    GdpChunkR2* __restrict__ ws, int t_base, int T, int H, float decay_lower_bound) {
    const int ch = blockIdx.x, h = blockIdx.y;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t0 = t_base + ch * 8;
    const int tc = min(8, T - t0);
    const bool is_k = lane < 24;
    const int tk = is_k ? lane / 3 : lane - 24;
    const int uk = is_k ? lane - tk * 3 : 0;
    const int jend = is_k ? lane : 3 * (tk + 1);
    const bool live = tk < tc;
    const float neg_exp_a = -expf(A_log[h]), bias_h = dt_bias[h], q_scale = rsqrtf(128.0f);

    __shared__ __align__(16) float sX[32][128];
    GdpChunkR2* dst = ws + (size_t)ch * H + h;

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int k = m * 4 + wid;
        const bool kk = k < 24;
        const int tl = kk ? k / 3 : k - 24;
        float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
        if (tl < tc) {
            const __nv_bfloat16* r = fused + (size_t)(t0 + tl) * FUSED_STRIDE;
            xv = ld_bf16x4(r + (kk ? K_OFF + (h * 3 + k - tl * 3) * 128 : Q_OFF + h * 128) + lane * 4);
        }
        float inv = rsqrtf(wsum32(dot4_f(xv, xv)) + 1e-6f);
        if (k >= 24) inv *= q_scale;
        const float4 nx = make_float4(xv.x * inv, xv.y * inv, xv.z * inv, xv.w * inv);
        *reinterpret_cast<float4*>(&sX[k][lane * 4]) = nx;
        *reinterpret_cast<float4*>(&dst->X[k][lane * 4]) = nx;
    }

    const __nv_bfloat16* row = fused + (size_t)(t0 + (live ? tk : 0)) * FUSED_STRIDE;
    float g_in = 1.0f;
    if (!is_k && live) {
        const float d_in = bf2f_u(row[D_OFF + h]) + bias_h;
        g_in = expf(fmaxf(neg_exp_a * softplus_f(d_in), decay_lower_bound));
    }
    float gr[8], ge = 1.0f;
    #pragma unroll
    for (int b = 7; b >= 0; --b) {
        const float gb = rl_f(g_in, 24 + b);
        gr[b] = b <= tk ? ge : 0.f;
        ge = b <= tk ? ge * gb : ge;
    }
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        const float gb = rl_f(gr[b], 24 + tc - 1);
        if (wid == 0 && lane == b) dst->gr_end[b] = gb;
    }
    const float g_tot_v = rl_f(ge, 24 + tc - 1);
    if (wid == 0) {
        dst->ge[lane] = ge;
        if (is_k) dst->beta[lane] = live ? sigmoid_f(bf2f_u(row[B_OFF + h * 3 + uk])) : 0.f;
        if (lane == 0) { dst->g_tot = g_tot_v; dst->tc = tc; }
    }
    __syncthreads();

    #pragma unroll 1
    for (int j = wid; j < 24; j += 4) {
        const float4 kj = *reinterpret_cast<const float4*>(&sX[j][lane * 4]);
        float p[32];
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float4 xk = *reinterpret_cast<const float4*>(&sX[k][lane * 4]);
            p[k] = dot4_f(xk, kj);
        }
        const float d = bfly32(p, lane);
        float g = 0.f;
        #pragma unroll
        for (int b = 0; b < 8; ++b) g = (j / 3 == b) ? gr[b] : g;
        dst->G[j][lane] = (j < jend && live) ? d * g : 0.f;
    }
}

__global__ void __launch_bounds__(128) k_gdp_scan_r2(
    const __nv_bfloat16* __restrict__ fused, const GdpChunkR2* __restrict__ ws,
    float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out,
    int t_base, int n_chunks, int H) {
    __shared__ __align__(16) float sX[32][128];
    __shared__ __align__(16) float sG[24][32];
    const int h = blockIdx.x, wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int dv = blockIdx.y * 8 + wid * 2;
    const bool is_k = lane < 24;
    const int tk = is_k ? lane / 3 : lane - 24;
    const int uk = is_k ? lane - tk * 3 : 0;

    float4* head_state4 = reinterpret_cast<float4*>(ssm_state + (size_t)h * 64 * 128);
    float4 s0 = head_state4[(size_t)dv * 32 + lane];
    float4 s1 = head_state4[(size_t)(dv + 1) * 32 + lane];

    #pragma unroll 1
    for (int ch = 0; ch < n_chunks; ++ch) {
        const GdpChunkR2* src = ws + (size_t)ch * H + h;
        const int t0 = t_base + ch * 8;
        const int tc = src->tc;
        const bool live = tk < tc;

        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int k = m * 4 + wid;
            *reinterpret_cast<float4*>(&sX[k][lane * 4]) = *reinterpret_cast<const float4*>(&src->X[k][lane * 4]);
        }
        #pragma unroll
        for (int m = 0; m < 6; ++m) {
            const int j = m * 4 + wid;
            sG[j][lane] = src->G[j][lane];
        }
        const float ge = src->ge[lane];
        const float beta = is_k ? src->beta[lane] : 0.f;
        float v0 = 0.f, v1 = 0.f;
        if (is_k && live) {
            const __nv_bfloat16* vp = fused + (size_t)(t0 + tk) * FUSED_STRIDE + V_OFF + (h * 3 + uk) * 64 + dv;
            v0 = bf2f_u(vp[0]); v1 = bf2f_u(vp[1]);
        }
        __syncthreads();

        float a0, a1;
        {
            float p[32];
            #pragma unroll
            for (int k = 0; k < 32; ++k) p[k] = dot4_f(s0, *reinterpret_cast<const float4*>(&sX[k][lane * 4]));
            a0 = mul_nc(ge, bfly32(p, lane));
            #pragma unroll
            for (int k = 0; k < 32; ++k) p[k] = dot4_f(s1, *reinterpret_cast<const float4*>(&sX[k][lane * 4]));
            a1 = mul_nc(ge, bfly32(p, lane));
        }

        float u0[24], u1[24];
        #pragma unroll
        for (int j = 0; j < 24; ++j) {
            u0[j] = rl_f(beta * (v0 - a0), j);
            u1[j] = rl_f(beta * (v1 - a1), j);
            const float gj = sG[j][lane];
            a0 = fmaf(gj, u0[j], a0);
            a1 = fmaf(gj, u1[j], a1);
        }
        if (!is_k && live) {
            __nv_bfloat16* op = out + ((size_t)(t0 + tk) * H + h) * 64 + dv;
            op[0] = f2bf_u(a0); op[1] = f2bf_u(a1);
        }

        const float g_tot = src->g_tot;
        s0.x *= g_tot; s0.y *= g_tot; s0.z *= g_tot; s0.w *= g_tot;
        s1.x *= g_tot; s1.y *= g_tot; s1.z *= g_tot; s1.w *= g_tot;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const float gb = src->gr_end[b];
            #pragma unroll
            for (int u = 0; u < 3; ++u) {
                const int j = b * 3 + u;
                const float w0 = u0[j] * gb, w1 = u1[j] * gb;
                const float4 k4 = *reinterpret_cast<const float4*>(&sX[j][lane * 4]);
                s0.x = fmaf(w0, k4.x, s0.x); s0.y = fmaf(w0, k4.y, s0.y); s0.z = fmaf(w0, k4.z, s0.z); s0.w = fmaf(w0, k4.w, s0.w);
                s1.x = fmaf(w1, k4.x, s1.x); s1.y = fmaf(w1, k4.y, s1.y); s1.z = fmaf(w1, k4.z, s1.z); s1.w = fmaf(w1, k4.w, s1.w);
            }
        }
        __syncthreads();
    }
    head_state4[(size_t)dv * 32 + lane] = s0;
    head_state4[(size_t)(dv + 1) * 32 + lane] = s1;
}
