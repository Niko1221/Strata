// ncx_hip_dsa_wmma.cuh - RDNA4 (gfx1200/gfx1201) native Wave32 BF16 WMMA DSA Indexer (Prefill + Decode) and MQA Prefill.
// Included from ncx_dsa_prefill.cuh (namespace ncx::dsapp, STRATA_USE_HIP).
//
// Design summary:
// - k_dsa_indexer_scores_gfx12: 64x64 4-warp BF16 WMMA scorer with flipped (t0, j0) grid for 16x
//   better L2 reuse of idx_k_cache at long contexts, plus sW[64][9] padding for conflict-free reads.
// - k_dsa_indexer_scores_smallt_gfx12: Decode / DMTP-5 (1 <= T < 32, H=8, D=128) WMMA scorer packing
//   2 tokens x 8 heads along M=16 (0 LDS, 0 shuffles, HIP Graph safe).
// - k_mqa_prefill_tc_w4_gfx12: whole-row 4-warp D-split BF16 WMMA MQA prefill with sm_vt[272][24]
//   padding + paired ds_store_b32 + lane rotation (eliminating 32-way bank conflicts), V prefetch into
//   VGPRs during QK^T, hardware __builtin_amdgcn_exp2f, and -1 padding tile skipping when causal_len <= top.
#pragma once

#if defined(__GFX12__)
using dsa_bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
using dsa_f32x8_t  = float  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ dsa_bf16x8_t dsa_ld_bf16x8(const __nv_bfloat16* p) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    return __builtin_bit_cast(dsa_bf16x8_t, w);
}

__device__ __forceinline__ dsa_f32x8_t dsa_gfx12_wmma_bf16(dsa_bf16x8_t a, dsa_bf16x8_t b, dsa_f32x8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}
#endif

// 1a. RDNA4 BF16 WMMA 64x64 4-warp DSA Indexer Score kernel (Prefill: T >= 32).
//     grid((T + 63) / 64, (max_kv + 63) / 64): blockIdx.x = t0, blockIdx.y = j0 shares K tiles in L2.
__global__ void __launch_bounds__(128, 2) k_dsa_indexer_scores_gfx12(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ idx_k_cache,
    float* __restrict__ scores,
    int pos_start, int T, int score_stride, int idx_heads, float w_scale) {
#if defined(__GFX12__)
    constexpr int KSTR = 136;
    const int t0 = blockIdx.x * 64;
    const int j0 = blockIdx.y * 64;
    const int tc = min(64, T - t0);
    if (tc <= 0 || j0 > pos_start + t0 + tc - 1) return;
    const int jc = min(64, (pos_start + t0 + tc) - j0);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l_row = lane & 15;
    const int hi = lane >> 4;
    const int l_hk = hi * 8;

    __shared__ __align__(16) __nv_bfloat16 sK[64][KSTR];
    __shared__ __align__(16) __nv_bfloat16 sQ[64][KSTR];
    __shared__ float sW[64][9];

    if (tid < 64) {
        for (int h = 0; h < idx_heads; ++h) {
            sW[tid][h] = (tid < tc)
                ? (__bfloat162float(w_idx[(size_t)(t0 + tid) * idx_heads + h]) * w_scale)
                : 0.0f;
        }
    }

    // Load K[j0..j0+63, 0..127] once (8 x uint4 / thread)
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * 128;
        const int jr = idx >> 4;
        const int kc = (idx & 15) << 3;
        if (jr < jc) {
            *reinterpret_cast<uint4*>(&sK[jr][kc]) = *reinterpret_cast<const uint4*>(idx_k_cache + (size_t)(j0 + jr) * 128 + kc);
        } else {
            *reinterpret_cast<uint4*>(&sK[jr][kc]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    dsa_f32x8_t tot[4];
    #pragma unroll
    for (int n = 0; n < 4; ++n) tot[n] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int m0 = wid * 16;

    for (int h = 0; h < idx_heads; ++h) {
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = tid + it * 128;
            const int qr = idx >> 4;
            const int kc = (idx & 15) << 3;
            if (qr < tc) {
                *reinterpret_cast<uint4*>(&sQ[qr][kc]) = *reinterpret_cast<const uint4*>(
                    q_idx + ((size_t)(t0 + qr) * idx_heads + h) * 128 + kc);
            } else {
                *reinterpret_cast<uint4*>(&sQ[qr][kc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        dsa_f32x8_t dot[4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) dot[n] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            const dsa_bf16x8_t a = dsa_ld_bf16x8(&sQ[m0 + l_row][k0 + l_hk]);
            const dsa_bf16x8_t b0 = dsa_ld_bf16x8(&sK[0  + l_row][k0 + l_hk]);
            const dsa_bf16x8_t b1 = dsa_ld_bf16x8(&sK[16 + l_row][k0 + l_hk]);
            const dsa_bf16x8_t b2 = dsa_ld_bf16x8(&sK[32 + l_row][k0 + l_hk]);
            const dsa_bf16x8_t b3 = dsa_ld_bf16x8(&sK[48 + l_row][k0 + l_hk]);
            __builtin_amdgcn_s_setprio(1);
            dot[0] = dsa_gfx12_wmma_bf16(a, b0, dot[0]);
            dot[1] = dsa_gfx12_wmma_bf16(a, b1, dot[1]);
            dot[2] = dsa_gfx12_wmma_bf16(a, b2, dot[2]);
            dot[3] = dsa_gfx12_wmma_bf16(a, b3, dot[3]);
            __builtin_amdgcn_s_setprio(0);
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float w = sW[m0 + hi * 8 + i][h];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                tot[n][i] = fmaf(w, fmaxf(0.0f, dot[n][i]), tot[n][i]);
            }
        }
        if (h + 1 < idx_heads) __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int qr = m0 + hi * 8 + i;
        if (qr >= tc) continue;
        const int lim = pos_start + t0 + qr;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int col = j0 + n * 16 + l_row;
            if (col <= lim) scores[(size_t)(t0 + qr) * score_stride + col] = tot[n][i];
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)scores;
    (void)pos_start; (void)T; (void)score_stride; (void)idx_heads; (void)w_scale;
#endif
}

// 1b. Decode / DMTP-5 Verify (1 <= T < 32, idx_heads == 8, idx_dim == 128) GFX12 WMMA Indexer.
//     Packs 2 tokens x 8 heads along M=16 so each thread holds all 8 head dot products for one
//     (tok, key) pair in registers — zero LDS, zero shuffles, zero barriers.
//     grid((max_kv + 127) / 128, (T + 1) / 2), block(128) (4 warps x 32 keys = 128 keys/block).
__global__ void __launch_bounds__(128, 4) k_dsa_indexer_scores_smallt_gfx12(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ idx_k_cache,
    float* __restrict__ scores,
    int pos_start, int T, int max_kv, float w_scale) {
#if defined(__GFX12__)
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l_row = lane & 15;
    const int hi = lane >> 4;
    const int l_hk = hi * 8;

    const int t_pair = blockIdx.y * 2;
    const int tok_q = t_pair + (l_row >> 3);  // A-load mapping: l_row 0..7 -> tok0, 8..15 -> tok1
    const int h_q   = l_row & 7;
    const int tok_d = t_pair + hi;            // D-out mapping:  hi=0 -> tok0, hi=1 -> tok1
    const int j_warp = blockIdx.x * 128 + wid * 32;
    if (j_warp >= max_kv) return;

    const int col0 = j_warp + l_row;
    const int col1 = j_warp + 16 + l_row;
    const bool v0 = (col0 < max_kv);
    const bool v1 = (col1 < max_kv);

    float w_reg[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        w_reg[i] = (tok_d < T) ? (__bfloat162float(w_idx[(size_t)tok_d * 8 + i]) * w_scale) : 0.0f;
    }

    const dsa_bf16x8_t zero_bf = __builtin_bit_cast(dsa_bf16x8_t, uint4{0u, 0u, 0u, 0u});
    dsa_f32x8_t dot0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    dsa_f32x8_t dot1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const __nv_bfloat16* q_ptr = (tok_q < T) ? (q_idx + ((size_t)tok_q * 8 + h_q) * 128 + l_hk) : nullptr;
    const __nv_bfloat16* k_ptr0 = v0 ? (idx_k_cache + (size_t)col0 * 128 + l_hk) : nullptr;
    const __nv_bfloat16* k_ptr1 = v1 ? (idx_k_cache + (size_t)col1 * 128 + l_hk) : nullptr;

    #pragma unroll
    for (int k0 = 0; k0 < 128; k0 += 16) {
        const dsa_bf16x8_t a  = q_ptr  ? dsa_ld_bf16x8(q_ptr  + k0) : zero_bf;
        const dsa_bf16x8_t b0 = k_ptr0 ? dsa_ld_bf16x8(k_ptr0 + k0) : zero_bf;
        const dsa_bf16x8_t b1 = k_ptr1 ? dsa_ld_bf16x8(k_ptr1 + k0) : zero_bf;
        __builtin_amdgcn_s_setprio(1);
        dot0 = dsa_gfx12_wmma_bf16(a, b0, dot0);
        dot1 = dsa_gfx12_wmma_bf16(a, b1, dot1);
        __builtin_amdgcn_s_setprio(0);
    }

    if (tok_d < T) {
        const int lim = pos_start + tok_d;
        float s0 = 0.0f, s1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s0 = fmaf(w_reg[i], fmaxf(0.0f, dot0[i]), s0);
            s1 = fmaf(w_reg[i], fmaxf(0.0f, dot1[i]), s1);
        }
        if (col0 <= lim) scores[(size_t)tok_d * max_kv + col0] = s0;
        if (col1 <= lim) scores[(size_t)tok_d * max_kv + col1] = s1;
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)scores;
    (void)pos_start; (void)T; (void)max_kv; (void)w_scale;
#endif
}

// 2. RDNA4 BF16 WMMA Whole-Row 4-Warp D-Split MQA Prefill kernel.
//    1 block (128 threads = 4 warps) = 1 query token (all 16 Q heads).
//    Each warp handles 64 of D=256 output dims (4 x 16x16 WMMA).
//    LDS: union(sm_k[16][264], sm_vt[272][24]) + sm_qk[4][16][16] + sm_p_hi/lo[16][24] = 18.88 KiB (6 blocks/WGP).
template <bool Sparse>
__global__ void __launch_bounds__(128, 3) k_mqa_prefill_tc_w4_gfx12(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const int32_t* __restrict__ idx,
    int top, __nv_bfloat16* __restrict__ o,
    int pos, int H, int T) {
#if defined(__GFX12__)
    const int tok = blockIdx.x;
    if (tok >= T) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l_row = lane & 15;
    const int hi = lane >> 4;
    const int l_hk = hi * 8;
    const int d_base = wid * 64;
    const int q_base = tok * H;

    // For the first `top` (2048) causal tokens, sp_row is 0..causal_len-1 followed by -1 padding; skip -1 tiles.
    const int causal_len = pos + tok + 1;
    const bool use_sp = Sparse && (causal_len > top);
    const int kv_len = use_sp ? top : causal_len;
    const int32_t* sp_row = use_sp ? (idx + (size_t)tok * top) : nullptr;

    if (kv_len <= 0) {
        const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = d_base + j * 16 + l_row;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                o[(size_t)(q_base + hi * 8 + i) * 256 + col] = z;
            }
        }
        return;
    }

    __shared__ union {
        __align__(16) __nv_bfloat16 sm_k[16][264];   //  8,448 B
        __align__(16) __nv_bfloat16 sm_vt[272][24];  // 13,056 B (+1 row padding per 16 rows: d_pad = d + (d >> 4))
    } kv_sh;
    __shared__ float sm_qk[4][16][16];
    __shared__ __align__(16) __nv_bfloat16 sm_p_hi[16][24];
    __shared__ __align__(16) __nv_bfloat16 sm_p_lo[16][24];
    __shared__ float sm_m[16];
    __shared__ float sm_s[16];
    __shared__ float sm_scale[16];

    if (tid < 16) {
        sm_m[tid] = -3.402823466e+38f;
        sm_s[tid] = 0.0f;
        sm_scale[tid] = 0.0f;
    }

    // Preload Q[16, d_base..d_base+63] into 4 WMMA fragment registers
    dsa_bf16x8_t qreg[4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        qreg[ks] = dsa_ld_bf16x8(q + (size_t)(q_base + l_row) * 256 + d_base + ks * 16 + l_hk);
    }

    dsa_f32x8_t acc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    constexpr float kScaleLog2E = 0.0625f * 1.4426950408889634f;

    for (int tile = 0; tile < kv_len; tile += 16) {
        // 1. Load K[tile..tile+15, 0..255] to sm_k and prefetch paired V rows into VGPRs
        uint4 v_pair0[2], v_pair1[2];
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int j = tid + it * 128;        // 0..255
            const int rp = j >> 5;               // 0..7 (2-row pair index)
            const int r0 = rp * 2;
            const int r1 = r0 + 1;
            const int col8 = (j & 31) * 8;
            const int i0 = tile + r0;
            const int i1 = tile + r1;
            const int p0 = (i0 < kv_len) ? (use_sp ? sp_row[i0] : i0) : -1;
            const int p1 = (i1 < kv_len) ? (use_sp ? sp_row[i1] : i1) : -1;
            *reinterpret_cast<uint4*>(&kv_sh.sm_k[r0][col8]) =
                (p0 >= 0) ? *reinterpret_cast<const uint4*>(k + (size_t)p0 * 256 + col8) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&kv_sh.sm_k[r1][col8]) =
                (p1 >= 0) ? *reinterpret_cast<const uint4*>(k + (size_t)p1 * 256 + col8) : make_uint4(0u, 0u, 0u, 0u);
            v_pair0[it] = (p0 >= 0) ? *reinterpret_cast<const uint4*>(v + (size_t)p0 * 256 + col8) : make_uint4(0u, 0u, 0u, 0u);
            v_pair1[it] = (p1 >= 0) ? *reinterpret_cast<const uint4*>(v + (size_t)p1 * 256 + col8) : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        // 2. QK^T (4 x 16x16x16 BF16 WMMA) — overlaps VMEM latency of v_pair0/v_pair1
        dsa_f32x8_t zp = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const dsa_bf16x8_t kb = dsa_ld_bf16x8(&kv_sh.sm_k[l_row][d_base + ks * 16 + l_hk]);
            zp = dsa_gfx12_wmma_bf16(qreg[ks], kb, zp);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) sm_qk[wid][hi * 8 + i][l_row] = zp[i];
        __syncthreads();

        // 3. Transpose prefetched V into sm_vt via paired ds_store_b32 + padding + lane rotation (conflict-free)
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int j = tid + it * 128;
            const int r0 = (j >> 5) * 2;
            const int col8 = (j & 31) * 8;
            const int d_pad_base = col8 + (col8 >> 4);
            const uint32_t* a0 = reinterpret_cast<const uint32_t*>(&v_pair0[it]);
            const uint32_t* a1 = reinterpret_cast<const uint32_t*>(&v_pair1[it]);
            uint32_t pk[8];
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                pk[2 * w + 0] = (a0[w] & 0xFFFFu) | ((a1[w] & 0xFFFFu) << 16);
                pk[2 * w + 1] = (a0[w] >> 16)     | (a1[w] & 0xFFFF0000u);
            }
            const int rot = lane & 7;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int uu = (u + rot) & 7;
                *reinterpret_cast<uint32_t*>(&kv_sh.sm_vt[d_pad_base + uu][r0]) = pk[uu];
            }
        }

        // Online softmax using single-instruction hardware v_exp_f32 (__builtin_amdgcn_exp2f)
        const int g = wid * 2 + hi;  // 0..7
        const int p_col = tile + l_row;
        const bool col_ok = use_sp ? (p_col < top && sp_row[p_col] >= 0) : (p_col < kv_len);
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int qh = g + pass * 8;
            float val = sm_qk[0][qh][l_row] + sm_qk[1][qh][l_row] + sm_qk[2][qh][l_row] + sm_qk[3][qh][l_row];
            val = col_ok ? (val * kScaleLog2E) : -3.402823466e+38f;
            float rmx = val;
            rmx = fmaxf(rmx, __shfl_xor_sync(0xffffffffu, rmx, 8));
            rmx = fmaxf(rmx, __shfl_xor_sync(0xffffffffu, rmx, 4));
            rmx = fmaxf(rmx, __shfl_xor_sync(0xffffffffu, rmx, 2));
            rmx = fmaxf(rmx, __shfl_xor_sync(0xffffffffu, rmx, 1));
            const float old_m = sm_m[qh];
            const float new_m = fmaxf(old_m, rmx);
            const float sc = (old_m <= -3.0e38f) ? 0.0f : __builtin_amdgcn_exp2f(old_m - new_m);
            const float ev = col_ok ? __builtin_amdgcn_exp2f(val - new_m) : 0.0f;
            float den = ev;
            den += __shfl_xor_sync(0xffffffffu, den, 8);
            den += __shfl_xor_sync(0xffffffffu, den, 4);
            den += __shfl_xor_sync(0xffffffffu, den, 2);
            den += __shfl_xor_sync(0xffffffffu, den, 1);
            const __nv_bfloat16 e_hi = __float2bfloat16_rn(ev);
            const __nv_bfloat16 e_lo = __float2bfloat16_rn(ev - __bfloat162float(e_hi));
            sm_p_hi[qh][l_row] = e_hi;
            sm_p_lo[qh][l_row] = e_lo;
            if (l_row == 0) {
                sm_m[qh] = new_m;
                sm_s[qh] = fmaf(sm_s[qh], sc, den);
                sm_scale[qh] = sc;
            }
        }
        __syncthreads();

        // 4. PV (hi + lo split-BF16 WMMA, conflict-free reads from padded sm_vt)
        const dsa_bf16x8_t p_hi = dsa_ld_bf16x8(&sm_p_hi[l_row][l_hk]);
        const dsa_bf16x8_t p_lo = dsa_ld_bf16x8(&sm_p_lo[l_row][l_hk]);
        float sc_loc[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) sc_loc[i] = sm_scale[hi * 8 + i];

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[j][i] *= sc_loc[i];
            const int dj = d_base + j * 16;
            const int dj_pad = dj + (dj >> 4);
            const dsa_bf16x8_t vb = dsa_ld_bf16x8(&kv_sh.sm_vt[dj_pad + l_row][l_hk]);
            __builtin_amdgcn_s_setprio(1);
            acc[j] = dsa_gfx12_wmma_bf16(p_hi, vb, acc[j]);
            acc[j] = dsa_gfx12_wmma_bf16(p_lo, vb, acc[j]);
            __builtin_amdgcn_s_setprio(0);
        }
        __syncthreads();
    }

    float inv_s[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float sv = sm_s[hi * 8 + i];
        inv_s[i] = (sv > 0.0f) ? (1.0f / sv) : 0.0f;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = d_base + j * 16 + l_row;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int th = q_base + hi * 8 + i;
            o[(size_t)th * 256 + col] = __float2bfloat16_rn(acc[j][i] * inv_s[i]);
        }
    }
#else
    (void)q; (void)k; (void)v; (void)idx; (void)top; (void)o; (void)pos; (void)H; (void)T;
#endif
}
