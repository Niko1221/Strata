// ncx_hip_gdp_wmma.cuh - RDNA4 (gfx1200/gfx1201) native Wave32 BF16 WMMA Chunk-16 WY GDP prefill scan.
// Included from ncx_gdp_prefill.cuh (namespace ncx::gdppp, STRATA_USE_HIP).
//
// Design summary:
// - Stage 1 (k_gdp_wy_prep_c16_gfx12<Full16>): keeps per-thread sW[48] in VGPRs (0 spills) and
//   omits sQ_save, reducing LDS from 42.9 KiB to 31.5 KiB (4 blocks/WGP) with 4-way unrolled
//   forward substitution.
// - Stage 2 (k_gdp_wy_scan_c16_gfx12): aliases sU inside ubuf union, reducing LDS from 23,552 B
//   to 21,760 B (6 blocks/WGP -> 96 blocks 1-wave resident on 16-WGP gfx1200), with sKt[136][56]
//   padding + paired ds_store_b32 to eliminate 16-way bank conflicts.
// - Launcher: defaults to sub_chunks=4 (3.54 MiB < 4 MiB gfx1200 L2 for on-chip handoff,
//   overridable via NCX_WY_SUB) and allocates once per device to avoid OOM malloc/free thrashing.
#pragma once

#if defined(__GFX12__)
using gdp_bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
using gdp_f32x8_t  = float  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ gdp_bf16x8_t gdp_ld_bf16x8(const __nv_bfloat16* p) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    return __builtin_bit_cast(gdp_bf16x8_t, w);
}

__device__ __forceinline__ gdp_f32x8_t gdp_wmma_bf16(gdp_bf16x8_t a, gdp_bf16x8_t b, gdp_f32x8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}
#endif

constexpr size_t HIP_WY_W_OFF     = 0;                       // [48, 128] bf16 = 12288 B
constexpr size_t HIP_WY_KEND_OFF  = HIP_WY_W_OFF + 12288;    // [48, 128] bf16 = 12288 B
constexpr size_t HIP_WY_QEFF_OFF  = HIP_WY_KEND_OFF + 12288; // [16, 128] bf16 = 4096 B
constexpr size_t HIP_WY_U0_OFF    = HIP_WY_QEFF_OFF + 4096;  // [48,  64] bf16 = 6144 B
constexpr size_t HIP_WY_O0_OFF    = HIP_WY_U0_OFF + 6144;    // [16,  64] bf16 = 2048 B
constexpr size_t HIP_WY_GTOT_OFF  = HIP_WY_O0_OFF + 2048;    // [1] f32 (16 B padded)
constexpr size_t HIP_WY_CHUNK_BYTES = HIP_WY_GTOT_OFF + 16;  // 36880 B

// Stage 1: parallel WY preparation across all chunks (C=16, M=48), grid(sub_chunks, H), 128 threads.
// Total LDS: sG(12544) + sKQ(17408) + scalars(1536) = 31488 B (< 32 KiB -> 4 blocks/WGP).
template <bool Full16>
__global__ void __launch_bounds__(128, 2) k_gdp_wy_prep_c16_gfx12(
    const __nv_bfloat16* __restrict__ fused,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    uint8_t* __restrict__ ws_base,
    int t_base, int T, int H, float decay_lower_bound) {
#if defined(__GFX12__)
    const int ch = blockIdx.x;
    const int h = blockIdx.y;
    const int t0 = t_base + ch * 16;
    const int tc = Full16 ? 16 : min(16, T - t0);
    if (!Full16 && tc <= 0) return;
    const int mc = Full16 ? 48 : (tc * 3);
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l_row = lane & 15;
    const int hi = lane >> 4;
    const int l_hk = hi * 8;

    uint8_t* cws = ws_base + ((size_t)ch * H + h) * HIP_WY_CHUNK_BYTES;
    __nv_bfloat16* ws_W    = reinterpret_cast<__nv_bfloat16*>(cws + HIP_WY_W_OFF);
    __nv_bfloat16* ws_Kend = reinterpret_cast<__nv_bfloat16*>(cws + HIP_WY_KEND_OFF);
    __nv_bfloat16* ws_Qeff = reinterpret_cast<__nv_bfloat16*>(cws + HIP_WY_QEFF_OFF);
    __nv_bfloat16* ws_U0   = reinterpret_cast<__nv_bfloat16*>(cws + HIP_WY_U0_OFF);
    __nv_bfloat16* ws_O0   = reinterpret_cast<__nv_bfloat16*>(cws + HIP_WY_O0_OFF);
    float* ws_gtot         = reinterpret_cast<float*>(cws + HIP_WY_GTOT_OFF);

    __shared__ float sG[64][49];
    __shared__ __align__(16) __nv_bfloat16 sKQ[64][136];
    __shared__ float s_beta[48];
    __shared__ float s_kinv[48];
    __shared__ float s_gp[16];
    __shared__ float s_ge[16];
    __shared__ float s_gr[16][16];

    const float neg_exp_a = -expf(A_log[h]);
    const float bias_h = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);

    // 1a. Intra-chunk cumulative decay factors
    if (tid < 16) {
        float g_val = 1.0f;
        if (Full16 || tid < tc) {
            const float d_in = bf2f_u(fused[(size_t)(t0 + tid) * FUSED_STRIDE + D_OFF + h]) + bias_h;
            g_val = expf(fmaxf(neg_exp_a * softplus_f(d_in), decay_lower_bound));
        }
        s_gp[tid] = g_val;
    }
    __syncthreads();
    if (tid < 16) {
        float f = 1.0f;
        for (int b = tid; b >= 0; --b) {
            s_gr[tid][b] = f;
            f *= s_gp[b];
        }
        s_ge[tid] = f;
    }
    __syncthreads();
    if (tid < 16) {
        const float gp_t = s_ge[tid];
        s_gp[tid] = gp_t;
        s_ge[tid] = (Full16 || tid < tc) ? s_gr[tc - 1][tid] : 1.0f;
    }
    __syncthreads();

    // 1b. Load & L2-normalize K[0..mc-1] and Q[0..tc-1], and store decayed K_end
    for (int idx = wid; idx < 64; idx += 4) {
        if (idx < 48) {
            if (Full16 || idx < mc) {
                const int tl = idx / 3;
                const int u = idx - tl * 3;
                const __nv_bfloat16* row = fused + (size_t)(t0 + tl) * FUSED_STRIDE;
                const float4 kv = ld_bf16x4(row + K_OFF + (h * 3 + u) * 128 + lane * 4);
                const float kinv = rsqrtf(wsum32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w) + 1e-6f);
                const float k0 = kv.x * kinv, k1 = kv.y * kinv, k2 = kv.z * kinv, k3 = kv.w * kinv;
                __nv_bfloat16 kb[4] = {f2bf_u(k0), f2bf_u(k1), f2bf_u(k2), f2bf_u(k3)};
                *reinterpret_cast<uint2*>(&sKQ[idx][lane * 4]) = *reinterpret_cast<const uint2*>(kb);
                const float ge_tl = s_ge[tl];
                __nv_bfloat16 ke[4] = {f2bf_u(k0 * ge_tl), f2bf_u(k1 * ge_tl), f2bf_u(k2 * ge_tl), f2bf_u(k3 * ge_tl)};
                *reinterpret_cast<uint2*>(ws_Kend + idx * 128 + lane * 4) = *reinterpret_cast<const uint2*>(ke);
                if (lane == 0) {
                    s_beta[idx] = sigmoid_f(bf2f_u(row[B_OFF + h * 3 + u]));
                    s_kinv[idx] = kinv;
                }
            } else {
                *reinterpret_cast<uint2*>(&sKQ[idx][lane * 4]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(ws_Kend + idx * 128 + lane * 4) = make_uint2(0u, 0u);
                if (lane == 0) { s_beta[idx] = 0.f; s_kinv[idx] = 0.f; }
            }
        } else {
            const int ql = idx - 48;
            if (Full16 || ql < tc) {
                const __nv_bfloat16* row = fused + (size_t)(t0 + ql) * FUSED_STRIDE;
                const float4 qv = ld_bf16x4(row + Q_OFF + h * 128 + lane * 4);
                const float qinv = rsqrtf(wsum32(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w) + 1e-6f) * q_scale;
                __nv_bfloat16 qb[4] = {f2bf_u(qv.x * qinv), f2bf_u(qv.y * qinv), f2bf_u(qv.z * qinv), f2bf_u(qv.w * qinv)};
                *reinterpret_cast<uint2*>(&sKQ[idx][lane * 4]) = *reinterpret_cast<const uint2*>(qb);
            } else {
                *reinterpret_cast<uint2*>(&sKQ[idx][lane * 4]) = make_uint2(0u, 0u);
            }
        }
    }
    __syncthreads();

    // 2. BF16 WMMA Gram matrix: compute only the 9 lower-triangular + QxK 16x16 tiles
    static constexpr uint8_t kTiles[9][2] = {
        {0,0},
        {1,0}, {1,1},
        {2,0}, {2,1}, {2,2},
        {3,0}, {3,1}, {3,2}
    };
    for (int ti = wid; ti < 9; ti += 4) {
        const int m0 = (int)kTiles[ti][0] * 16;
        const int n0 = (int)kTiles[ti][1] * 16;
        gdp_f32x8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            const gdp_bf16x8_t a = gdp_ld_bf16x8(&sKQ[m0 + l_row][k0 + l_hk]);
            const gdp_bf16x8_t b = gdp_ld_bf16x8(&sKQ[n0 + l_row][k0 + l_hk]);
            acc = gdp_wmma_bf16(a, b, acc);
        }
        const int col = n0 + l_row;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = m0 + hi * 8 + i;
            float val = 0.f;
            if (row < 48) {
                if (col < row) val = s_beta[row] * s_gr[row / 3][col / 3] * acc[i];
            } else {
                const int q = row - 48;
                if (col < 3 * (q + 1)) val = s_gr[q][col / 3] * acc[i];
            }
            sG[row][col] = val;
        }
    }
    __syncthreads();

    // 3. Parallel FP32 forward substitution for U_0[48,64] and O_0[16,64] (48-elem VGPR array + 4 accumulators)
    float w_reg[48];
    if (tid < 64) {
        const int dv = tid;
        #pragma unroll
        for (int i = 0; i < 48; ++i) {
            if (Full16 || i < mc) {
                const int tl = i / 3;
                const int u = i - tl * 3;
                float a0 = s_beta[i] * bf2f_u(fused[(size_t)(t0 + tl) * FUSED_STRIDE + V_OFF + (h * 3 + u) * 64 + dv]);
                float a1 = 0.f, a2 = 0.f, a3 = 0.f;
                int j = 0;
                #pragma unroll
                for (; j + 3 < i; j += 4) {
                    a0 = fmaf(-sG[i][j + 0], w_reg[j + 0], a0);
                    a1 = fmaf(-sG[i][j + 1], w_reg[j + 1], a1);
                    a2 = fmaf(-sG[i][j + 2], w_reg[j + 2], a2);
                    a3 = fmaf(-sG[i][j + 3], w_reg[j + 3], a3);
                }
                #pragma unroll
                for (; j < i; ++j) a0 = fmaf(-sG[i][j], w_reg[j], a0);
                const float v = (a0 + a1) + (a2 + a3);
                w_reg[i] = v;
                ws_U0[i * 64 + dv] = f2bf_u(v);
            } else {
                w_reg[i] = 0.f;
                ws_U0[i * 64 + dv] = f2bf_u(0.f);
            }
        }
        #pragma unroll
        for (int q = 0; q < 16; ++q) {
            if (Full16 || q < tc) {
                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                const int jend = 3 * (q + 1);
                int j = 0;
                #pragma unroll
                for (; j + 3 < jend; j += 4) {
                    a0 = fmaf(sG[48 + q][j + 0], w_reg[j + 0], a0);
                    a1 = fmaf(sG[48 + q][j + 1], w_reg[j + 1], a1);
                    a2 = fmaf(sG[48 + q][j + 2], w_reg[j + 2], a2);
                    a3 = fmaf(sG[48 + q][j + 3], w_reg[j + 3], a3);
                }
                #pragma unroll
                for (; j < jend; ++j) a0 = fmaf(sG[48 + q][j], w_reg[j], a0);
                ws_O0[q * 64 + dv] = f2bf_u((a0 + a1) + (a2 + a3));
            }
        }
    }

    // 4. Parallel FP32 forward substitution for W[48,128] and Q_eff[16,128] (reusing w_reg and reading Q from sKQ)
    {
        const int dk = tid;
        #pragma unroll
        for (int i = 0; i < 48; ++i) {
            if (Full16 || i < mc) {
                const int tl = i / 3;
                const int u = i - tl * 3;
                const float kn = bf2f_u(fused[(size_t)(t0 + tl) * FUSED_STRIDE + K_OFF + (h * 3 + u) * 128 + dk]) * s_kinv[i];
                float a0 = s_beta[i] * s_gp[tl] * kn;
                float a1 = 0.f, a2 = 0.f, a3 = 0.f;
                int j = 0;
                #pragma unroll
                for (; j + 3 < i; j += 4) {
                    a0 = fmaf(-sG[i][j + 0], w_reg[j + 0], a0);
                    a1 = fmaf(-sG[i][j + 1], w_reg[j + 1], a1);
                    a2 = fmaf(-sG[i][j + 2], w_reg[j + 2], a2);
                    a3 = fmaf(-sG[i][j + 3], w_reg[j + 3], a3);
                }
                #pragma unroll
                for (; j < i; ++j) a0 = fmaf(-sG[i][j], w_reg[j], a0);
                const float w = (a0 + a1) + (a2 + a3);
                w_reg[i] = w;
                ws_W[i * 128 + dk] = f2bf_u(w);
            } else {
                w_reg[i] = 0.f;
                ws_W[i * 128 + dk] = f2bf_u(0.f);
            }
        }
        #pragma unroll
        for (int q = 0; q < 16; ++q) {
            if (Full16 || q < tc) {
                float a0 = s_gp[q] * bf2f_u(sKQ[48 + q][dk]);
                float a1 = 0.f, a2 = 0.f, a3 = 0.f;
                const int jend = 3 * (q + 1);
                int j = 0;
                #pragma unroll
                for (; j + 3 < jend; j += 4) {
                    a0 = fmaf(-sG[48 + q][j + 0], w_reg[j + 0], a0);
                    a1 = fmaf(-sG[48 + q][j + 1], w_reg[j + 1], a1);
                    a2 = fmaf(-sG[48 + q][j + 2], w_reg[j + 2], a2);
                    a3 = fmaf(-sG[48 + q][j + 3], w_reg[j + 3], a3);
                }
                #pragma unroll
                for (; j < jend; ++j) a0 = fmaf(-sG[48 + q][j], w_reg[j], a0);
                ws_Qeff[q * 128 + dk] = f2bf_u((a0 + a1) + (a2 + a3));
            } else {
                ws_Qeff[q * 128 + dk] = f2bf_u(0.f);
            }
        }
    }
    if (tid == 0) *ws_gtot = s_gp[tc - 1];
#else
    (void)fused; (void)A_log; (void)dt_bias; (void)ws_base; (void)t_base; (void)T; (void)H; (void)decay_lower_bound;
#endif
}

// Stage 2: RDNA4 BF16 WMMA inter-chunk state scan (grid(H, 4) = 96 blocks, 16 dv rows/block, 128 threads).
// Total LDS: ubuf(17408 B) + sS(4352 B) = 21760 B -> 6 blocks/WGP x 16 WGP = all 96 blocks 1-wave resident.
__global__ void __launch_bounds__(128, 3) k_gdp_wy_scan_c16_gfx12(
    const uint8_t* __restrict__ ws_base,
    float* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ out,
    int t_base, int T, int sub_chunks, int H) {
#if defined(__GFX12__)
    const int h = blockIdx.x;
    const int dv0 = blockIdx.y * 16;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l_row = lane & 15;
    const int hi = lane >> 4;
    const int l_hk = hi * 8;

    __shared__ union {
        __align__(16) __nv_bfloat16 sMat[64][136]; // W[48,128] + Qeff[16,128] (17,408 B)
        struct {
            __align__(16) __nv_bfloat16 sKt[136][56]; // K_end^T[128,48] padded +1 row per 16 rows (15,232 B)
            __align__(16) __nv_bfloat16 sU[16][56];   // U[16,48] padded to 56 (1,792 B)
        } st2;                                        // Total 17,024 B <= 17,408 B
    } ubuf;
    __shared__ __align__(16) __nv_bfloat16 sS[16][136]; // BF16 mirror of S[dv0..dv0+15][0..127] (4,352 B)

    float* head_state = ssm_state + (size_t)h * 64 * 128;
    // Register-resident state S^T[128,16]: each warp holds dk = wid*32 + t*16 + hi*8 + i, dvc = l_row
    gdp_f32x8_t st_acc[2];
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int dk_base = wid * 32 + t * 16 + hi * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = head_state[(size_t)(dv0 + l_row) * 128 + dk_base + i];
            st_acc[t][i] = v;
            sS[l_row][dk_base + i] = f2bf_u(v);
        }
    }
    __syncthreads();

    for (int ch = 0; ch < sub_chunks; ++ch) {
        const int t0 = t_base + ch * 16;
        const int tc = min(16, T - t0);
        const int mc = tc * 3;
        const uint8_t* cws = ws_base + ((size_t)ch * H + h) * HIP_WY_CHUNK_BYTES;
        const __nv_bfloat16* ws_W    = reinterpret_cast<const __nv_bfloat16*>(cws + HIP_WY_W_OFF);
        const __nv_bfloat16* ws_Kend = reinterpret_cast<const __nv_bfloat16*>(cws + HIP_WY_KEND_OFF);
        const __nv_bfloat16* ws_Qeff = reinterpret_cast<const __nv_bfloat16*>(cws + HIP_WY_QEFF_OFF);
        const __nv_bfloat16* ws_U0   = reinterpret_cast<const __nv_bfloat16*>(cws + HIP_WY_U0_OFF);
        const __nv_bfloat16* ws_O0   = reinterpret_cast<const __nv_bfloat16*>(cws + HIP_WY_O0_OFF);
        const float g_tot            = *reinterpret_cast<const float*>(cws + HIP_WY_GTOT_OFF);

        // 1. Load W[48,128] + Q_eff[16,128] into sMat[0..63]
        for (int row = wid; row < 64; row += 4) {
            const __nv_bfloat16* src = (row < 48) ? (ws_W + row * 128 + lane * 4) : (ws_Qeff + (row - 48) * 128 + lane * 4);
            *reinterpret_cast<uint2*>(&ubuf.sMat[row][lane * 4]) = *reinterpret_cast<const uint2*>(src);
        }
        __syncthreads();

        // 2. Symmetric 4-warp BF16 WMMA (8 WMMAs/warp): Warps 0..2 = W @ S^T, Warp 3 = Q_eff @ S^T
        const int m0 = wid * 16;
        gdp_f32x8_t d0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            const gdp_bf16x8_t a = gdp_ld_bf16x8(&ubuf.sMat[m0 + l_row][k0 + l_hk]);
            const gdp_bf16x8_t b = gdp_ld_bf16x8(&sS[l_row][k0 + l_hk]);
            d0 = gdp_wmma_bf16(a, b, d0);
        }
        // Wait for all warps to finish reading sMat before reusing ubuf as st2 (sU + sKt)
        __syncthreads();

        if (wid == 3) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int q = hi * 8 + i;
                if (q < tc) {
                    const size_t ob = ((size_t)(t0 + q) * H + h) * 64 + dv0 + l_row;
                    out[ob] = f2bf_u(bf2f_u(ws_O0[q * 64 + dv0 + l_row]) + d0[i]);
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = m0 + hi * 8 + i;
                ubuf.st2.sU[l_row][m] = (m < mc) ? f2bf_u(bf2f_u(ws_U0[m * 64 + dv0 + l_row]) - d0[i]) : f2bf_u(0.f);
            }
        }

        // 3. Transpose K_end[48,128] into sKt[136][56] via paired ds_store_b32 with +1 row padding per 16 rows
        const int dk_pad = lane * 4 + (lane >> 2);
        #pragma unroll 2
        for (int mp = wid; mp < 24; mp += 4) {
            const int m_even = mp * 2;
            const uint2 v0 = *reinterpret_cast<const uint2*>(ws_Kend + (m_even + 0) * 128 + lane * 4);
            const uint2 v1 = *reinterpret_cast<const uint2*>(ws_Kend + (m_even + 1) * 128 + lane * 4);
            const uint32_t p0 = (v0.x & 0xFFFFu) | ((v1.x & 0xFFFFu) << 16);
            const uint32_t p1 = (v0.x >> 16)     | (v1.x & 0xFFFF0000u);
            const uint32_t p2 = (v0.y & 0xFFFFu) | ((v1.y & 0xFFFFu) << 16);
            const uint32_t p3 = (v0.y >> 16)     | (v1.y & 0xFFFF0000u);
            *reinterpret_cast<uint32_t*>(&ubuf.st2.sKt[dk_pad + 0][m_even]) = p0;
            *reinterpret_cast<uint32_t*>(&ubuf.st2.sKt[dk_pad + 1][m_even]) = p1;
            *reinterpret_cast<uint32_t*>(&ubuf.st2.sKt[dk_pad + 2][m_even]) = p2;
            *reinterpret_cast<uint32_t*>(&ubuf.st2.sKt[dk_pad + 3][m_even]) = p3;
        }
        __syncthreads();

        // 4. Rank-48 BF16 WMMA state update: S^T = g_tot * S^T + K_end^T @ U^T (6 WMMAs/warp, conflict-free)
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) st_acc[t][i] *= g_tot;
        }
        const int dk_p0 = wid * 32 + 0  + ((wid * 32 + 0)  >> 4);
        const int dk_p1 = wid * 32 + 16 + ((wid * 32 + 16) >> 4);
        #pragma unroll
        for (int k0 = 0; k0 < 48; k0 += 16) {
            const gdp_bf16x8_t b  = gdp_ld_bf16x8(&ubuf.st2.sU[l_row][k0 + l_hk]);
            const gdp_bf16x8_t a0 = gdp_ld_bf16x8(&ubuf.st2.sKt[dk_p0 + l_row][k0 + l_hk]);
            const gdp_bf16x8_t a1 = gdp_ld_bf16x8(&ubuf.st2.sKt[dk_p1 + l_row][k0 + l_hk]);
            __builtin_amdgcn_s_setprio(1);
            st_acc[0] = gdp_wmma_bf16(a0, b, st_acc[0]);
            st_acc[1] = gdp_wmma_bf16(a1, b, st_acc[1]);
            __builtin_amdgcn_s_setprio(0);
        }
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int dk_base = wid * 32 + t * 16 + hi * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) sS[l_row][dk_base + i] = f2bf_u(st_acc[t][i]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int dk_base = wid * 32 + t * 16 + hi * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            head_state[(size_t)(dv0 + l_row) * 128 + dk_base + i] = st_acc[t][i];
        }
    }
#else
    (void)ws_base; (void)ssm_state; (void)out; (void)t_base; (void)T; (void)sub_chunks; (void)H;
#endif
}

// L2-resident WY workspace (default sub_chunks=4 -> 3.54 MiB < 4 MiB L2; overridable via NCX_WY_SUB).
// Allocated once per device to avoid repeated cudaFree/cudaMalloc thrashing after any fallback.
static uint8_t* g_hip_wy_ws[16] = {};
static size_t g_hip_wy_ws_bytes[16] = {};
static bool g_hip_wy_ws_init[16] = {};

static bool launch_gdp_wy_gfx12(
    const __nv_bfloat16* d_fused, const float* A_log, const float* dt_bias,
    float* ssm, __nv_bfloat16* d_o, int T, int H, float decay_lower_bound, cudaStream_t st) {
    if (T < 32 || H <= 0 || hip_grouped_arch_gen() != 12) return false;
    int dev = 0;
    (void)cudaGetDevice(&dev);
    dev &= 15;
    static const int cfg_sub = []() {
        const char* v = std::getenv("NCX_WY_SUB");
        if (!v) return 4;
        const int n = std::atoi(v);
        return (n >= 2 && n <= 64) ? n : 4;
    }();
    if (!g_hip_wy_ws_init[dev]) {
        g_hip_wy_ws_init[dev] = true;
        size_t alloc_b = (size_t)cfg_sub * (size_t)H * HIP_WY_CHUNK_BYTES;
        if (cudaMalloc(&g_hip_wy_ws[dev], alloc_b) != cudaSuccess) {
            (void)cudaGetLastError();
            if (cfg_sub > 4) {
                alloc_b = (size_t)4 * (size_t)H * HIP_WY_CHUNK_BYTES;
                if (cudaMalloc(&g_hip_wy_ws[dev], alloc_b) != cudaSuccess) {
                    (void)cudaGetLastError();
                    return false;
                }
            } else {
                return false;
            }
        }
        g_hip_wy_ws_bytes[dev] = alloc_b;
    }
    if (!g_hip_wy_ws[dev]) return false;
    const int max_sub_ch = (int)(g_hip_wy_ws_bytes[dev] / ((size_t)H * HIP_WY_CHUNK_BYTES));
    if (max_sub_ch < 2) return false;
    const int n_chunks = (T + 15) / 16;
    for (int ch0 = 0; ch0 < n_chunks; ch0 += max_sub_ch) {
        const int sc = std::min(max_sub_ch, n_chunks - ch0);
        const int t_base = ch0 * 16;
        if (t_base + sc * 16 <= T) {
            k_gdp_wy_prep_c16_gfx12<true><<<dim3(sc, H), 128, 0, st>>>(d_fused, A_log, dt_bias, g_hip_wy_ws[dev], t_base, T, H, decay_lower_bound);
        } else {
            k_gdp_wy_prep_c16_gfx12<false><<<dim3(sc, H), 128, 0, st>>>(d_fused, A_log, dt_bias, g_hip_wy_ws[dev], t_base, T, H, decay_lower_bound);
        }
        k_gdp_wy_scan_c16_gfx12<<<dim3(H, 4), 128, 0, st>>>(g_hip_wy_ws[dev], ssm, d_o, t_base, T, sc, H);
    }
    return true;
}
