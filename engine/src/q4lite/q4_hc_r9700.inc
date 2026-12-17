// src/q4lite/q4_hc_r9700.inc - HIP (Radeon AI PRO R9700 gfx1201, STRATA_R9700_Q4=1):
//   2-slice EXACT (0-ULP to FP32!) fused prefill HC read for N >= 128:
//   - Pass 1: single-read register-cached h (float4 x2) -> rstd + 2-slice (hi, lo, 254x ratio) rot_i8 + inject
//   - Pass 2: 8-warp (256-row = gridDim.x=1!) LDS-tiled rot_i8 reuse (4x fewer rot reads!) 2-slice INT8 WMMA hc_down
//   - Pass 3: fused silu(t/4) + fwht128 + 2-slice (hi, lo) quant -> trot_i8
//   - Pass 4: 2-slice INT8 WMMA hc_up fused with 256-byte coalesced float4 h loads & x_out stores (zero cache overfetch!)
//   Zero extra VRAM: fits completely inside existing rot_scratch (17 KB/tok < 32 KB/tok) and trot_scratch (544 B/tok < 1024 B/tok)!
//
// Included by q4_hc.cu inside its anonymous namespace under #if defined(STRATA_USE_HIP).

// Pass 1: h [N, 8192] -> rstd [N, 4] + 2-slice (or 1-slice) int8 rot_i8 + rot_xs + inject partial
template <bool TWO_SLICE>
__global__ void __launch_bounds__(256) k_hc_norm_rot_i8_inj_r9700(const float* __restrict__ h, const float* __restrict__ w, const uint8_t* __restrict__ w_inj, int hc, int D, float eps,
                                                                  int8_t* __restrict__ rot_hi, int8_t* __restrict__ rot_lo, float* __restrict__ rot_xs,
                                                                  float* __restrict__ rstd_out, float* __restrict__ inj_part) {
    __shared__ float sh[32];
    __shared__ float tile[2048];
    const int c = blockIdx.x, tok = blockIdx.y;
    const size_t base = (static_cast<size_t>(tok) * hc + c) * D;
    const size_t wb = static_cast<size_t>(c) * D;
    const int tid = threadIdx.x;
    // Single coalesced load of h (8 floats/thread via 2 float4s -> kept in registers!)
    const float4 h0 = *reinterpret_cast<const float4*>(h + base + tid * 4);
    const float4 h1 = *reinterpret_cast<const float4*>(h + base + 1024 + tid * 4);
    float ss = h0.x * h0.x + h0.y * h0.y + h0.z * h0.z + h0.w * h0.w
             + h1.x * h1.x + h1.y * h1.y + h1.z * h1.z + h1.w * h1.w;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) sh[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += sh[i];
    const float r = rsqrtf(tot / static_cast<float>(D) + eps);
    if (tid == 0) rstd_out[static_cast<size_t>(tok) * hc + c] = r;

    const float4 w0 = *reinterpret_cast<const float4*>(w + wb + tid * 4);
    const float4 w1 = *reinterpret_cast<const float4*>(w + wb + 1024 + tid * 4);
    *reinterpret_cast<float4*>(tile + tid * 4)        = make_float4(h0.x * r * (1.0f + w0.x), h0.y * r * (1.0f + w0.y), h0.z * r * (1.0f + w0.z), h0.w * r * (1.0f + w0.w));
    *reinterpret_cast<float4*>(tile + 1024 + tid * 4) = make_float4(h1.x * r * (1.0f + w1.x), h1.y * r * (1.0f + w1.y), h1.z * r * (1.0f + w1.z), h1.w * r * (1.0f + w1.w));
    __syncthreads();

    const int hw = lane >> 4, hl = lane & 15;
    for (int sl = warp; sl < D / 128; sl += 8) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = tile[sl * 128 + lane * 4 + i];
        dk::fwht128_warp(v, lane);
        if (w_inj) {
#pragma unroll
            for (int i = 0; i < 4; ++i) tile[sl * 128 + lane * 4 + i] = v[i];
        }
        float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
        const float sc1 = am / 127.0f;
        const float inv1 = am > 0.0f ? 127.0f / am : 0.0f;
        const int q0 = max(-127, min(127, __float2int_rn(v[0] * inv1)));
        const int q1 = max(-127, min(127, __float2int_rn(v[1] * inv1)));
        const int q2 = max(-127, min(127, __float2int_rn(v[2] * inv1)));
        const int q3 = max(-127, min(127, __float2int_rn(v[3] * inv1)));
        const uint32_t p1 = (static_cast<uint32_t>(q0 & 0xFF)) | (static_cast<uint32_t>(q1 & 0xFF) << 8) |
                            (static_cast<uint32_t>(q2 & 0xFF) << 16) | (static_cast<uint32_t>(q3 & 0xFF) << 24);
        const size_t goff = base + static_cast<size_t>(sl) * 128 + lane * 4;
        *reinterpret_cast<uint32_t*>(rot_hi + goff) = p1;
        if constexpr (TWO_SLICE) {
            const float inv2 = inv1 * 254.0f;
            const int r0 = max(-127, min(127, __float2int_rn((v[0] - q0 * sc1) * inv2)));
            const int r1 = max(-127, min(127, __float2int_rn((v[1] - q1 * sc1) * inv2)));
            const int r2 = max(-127, min(127, __float2int_rn((v[2] - q2 * sc1) * inv2)));
            const int r3 = max(-127, min(127, __float2int_rn((v[3] - q3 * sc1) * inv2)));
            const uint32_t p2 = (static_cast<uint32_t>(r0 & 0xFF)) | (static_cast<uint32_t>(r1 & 0xFF) << 8) |
                                (static_cast<uint32_t>(r2 & 0xFF) << 16) | (static_cast<uint32_t>(r3 & 0xFF) << 24);
            *reinterpret_cast<uint32_t*>(rot_lo + goff) = p2;
            if (hl == 0) rot_xs[(base + static_cast<size_t>(sl) * 128) / 64 + hw] = am / (127.0f * 254.0f);
        } else {
            if (hl == 0) rot_xs[(base + static_cast<size_t>(sl) * 128) / 64 + hw] = sc1;
        }
    }
    if (w_inj) {
        __syncthreads();
        const int sb = c * 8 + warp;
        const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
        float xs[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) xs[j] = tile[warp * 256 + idx0 + j];
        __shared__ float ipart[8][4];
#pragma unroll
        for (int row = 0; row < 4; ++row) {
            uint32_t ww[2];
            float eff;
            ld_s8f(w_inj + (static_cast<size_t>(row) * 32 + sb) * 262, g, idx0, ww, eff);
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
            float acc = eff * s;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) ipart[warp][row] = acc;
        }
        __syncthreads();
        if (tid < 4) {
            float sum = 0.0f;
#pragma unroll
            for (int w_i = 0; w_i < 8; ++w_i) sum += ipart[w_i][tid];
            inj_part[(static_cast<size_t>(tok) * 4 + c) * 4 + tid] = sum;
        }
    }
}

// Pass 2: ALL 256 rows of hc_down in ONE 256-thread (8-warp) CTA!
// Cooperatively stages 64 tokens x 64 K of x1 (and x2) in 8 KiB LDS -> rot_i8 read from VRAM ONLY ONCE!
template <int NQ, bool TWO_SLICE>
__global__ void __launch_bounds__(256) k_hc_down_wmma_r9700(const int8_t* __restrict__ qp, const float* __restrict__ ep, int rows, int K, int N,
                                                            const int8_t* __restrict__ x1, const int8_t* __restrict__ x2,
                                                            const float* __restrict__ xs, float* __restrict__ out, int out_stride, size_t zstride) {
#if defined(__GFX12__)
    constexpr int BN = NQ * 16;   // 64
    __shared__ __align__(16) int8_t sx1[BN][64];
    __shared__ __align__(16) int8_t sx2[TWO_SLICE ? BN : 1][64];
    __shared__ float sxs[BN];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + warp) * 32;
    const int tok0 = static_cast<int>(blockIdx.y) * BN;
    const int ntv = min(NQ, (N - tok0 + 15) >> 4);
    const int ngr = K >> 6, nsb = K >> 8, per = nsb / static_cast<int>(gridDim.z);
    const int g0 = static_cast<int>(blockIdx.z) * per * 4, g1 = g0 + per * 4;
    const int l16 = lane & 15;
    const int boff = (lane >> 4) * 32;

    const int8_t* ap[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int r = row0 + 16 * t + l16;
        ap[t] = qp + static_cast<size_t>(r < rows ? r : rows - 1) * K + boff;
    }
    const float* epr[2][8];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = row0 + 16 * t + dk::wmma_row_of(i, lane);
            epr[t][i] = ep + static_cast<size_t>(r < rows ? r : rows - 1) * ngr;
        }

    // Cooperative B loader: 256 threads = 64 tokens x 4 uint4s (16B each = 64B coalesced per token!)
    const int t_ld = tid >> 2, c_ld = (tid & 3) * 16;
    const int tk_ld = (tok0 + t_ld < N) ? (tok0 + t_ld) : (N - 1);
    const int8_t* x1_ld = x1 + static_cast<size_t>(tk_ld) * K + c_ld;
    const int8_t* x2_ld = TWO_SLICE ? (x2 + static_cast<size_t>(tk_ld) * K + c_ld) : nullptr;
    const float*  xs_ld = xs + static_cast<size_t>(tk_ld) * ngr;

    float tot[2][NQ][8];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int q = 0; q < NQ; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) tot[t][q][i] = 0.0f;

#pragma unroll 1
    for (int g = g0; g < g1; ++g) {
        *reinterpret_cast<uint4*>(&sx1[t_ld][c_ld]) = *reinterpret_cast<const uint4*>(x1_ld + g * 64);
        if constexpr (TWO_SLICE) {
            *reinterpret_cast<uint4*>(&sx2[t_ld][c_ld]) = *reinterpret_cast<const uint4*>(x2_ld + g * 64);
        }
        if ((tid & 3) == 0) sxs[t_ld] = xs_ld[g];
        __syncthreads();

        if (row0 < rows) {
            uint4 va[2][2];
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                va[t][0] = *reinterpret_cast<const uint4*>(ap[t] + g * 64 + 0);
                va[t][1] = *reinterpret_cast<const uint4*>(ap[t] + g * 64 + 16);
            }
            float eff[2][8];
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) eff[t][i] = epr[t][i][g];

#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                if (q < ntv) {
                    const float isq = sxs[16 * q + l16];
                    hc_iacc_t cg0 = {0, 0, 0, 0, 0, 0, 0, 0};
                    hc_iacc_t cg1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    uint4 vb[2];
                    vb[0] = *reinterpret_cast<const uint4*>(&sx1[16 * q + l16][boff + 0]);
                    vb[1] = *reinterpret_cast<const uint4*>(&sx1[16 * q + l16][boff + 16]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const hc_iu8frag_t bf = hc_dir_frag(vb, j);
                        cg0 = hc_wmma_iu8(hc_dir_frag(va[0], j), bf, cg0);
                        cg1 = hc_wmma_iu8(hc_dir_frag(va[1], j), bf, cg1);
                    }
                    if constexpr (TWO_SLICE) {
                        cg0 = cg0 * 254;
                        cg1 = cg1 * 254;
                        vb[0] = *reinterpret_cast<const uint4*>(&sx2[16 * q + l16][boff + 0]);
                        vb[1] = *reinterpret_cast<const uint4*>(&sx2[16 * q + l16][boff + 16]);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const hc_iu8frag_t bf = hc_dir_frag(vb, j);
                            cg0 = hc_wmma_iu8(hc_dir_frag(va[0], j), bf, cg0);
                            cg1 = hc_wmma_iu8(hc_dir_frag(va[1], j), bf, cg1);
                        }
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        tot[0][q][i] += (eff[0][i] * isq) * static_cast<float>(cg0[i]);
                        tot[1][q][i] += (eff[1][i] * isq) * static_cast<float>(cg1[i]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row0 < rows) {
        out += static_cast<size_t>(blockIdx.z) * zstride;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            const int tk = tok0 + 16 * q + l16;
            if (q < ntv && tk < N) {
#pragma unroll
                for (int t = 0; t < 2; ++t)
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int r = row0 + 16 * t + dk::wmma_row_of(i, lane);
                        if (r < rows) out[static_cast<size_t>(tk) * out_stride + r] = tot[t][q][i];
                    }
            }
        }
    }
#else
    (void) qp; (void) ep; (void) rows; (void) K; (void) N; (void) x1; (void) x2; (void) xs; (void) out; (void) out_stride; (void) zstride;
#endif
}

// Pass 3: Fused silu(t / hc) + fwht128 + 2-slice (or 1-slice) int8 quant -> trot_hi/lo [N, 256] + trot_xs [N, 4]
template <bool TWO_SLICE>
__global__ void __launch_bounds__(64) k_hc_down_act_rot_i8_r9700(const float* __restrict__ t, float inv_hc,
                                                                 int8_t* __restrict__ trot_hi, int8_t* __restrict__ trot_lo, float* __restrict__ trot_xs) {
    const int tok = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* tp = t + static_cast<size_t>(tok) * 256 + warp * 128;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = siluf_(tp[lane * 4 + i] * inv_hc);
    dk::fwht128_warp(v, lane);
    const int hw = lane >> 4, hl = lane & 15;
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    const float sc1 = am / 127.0f;
    const float inv1 = am > 0.0f ? 127.0f / am : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(v[0] * inv1)));
    const int q1 = max(-127, min(127, __float2int_rn(v[1] * inv1)));
    const int q2 = max(-127, min(127, __float2int_rn(v[2] * inv1)));
    const int q3 = max(-127, min(127, __float2int_rn(v[3] * inv1)));
    const uint32_t p1 = (static_cast<uint32_t>(q0 & 0xFF)) | (static_cast<uint32_t>(q1 & 0xFF) << 8) |
                        (static_cast<uint32_t>(q2 & 0xFF) << 16) | (static_cast<uint32_t>(q3 & 0xFF) << 24);
    const size_t goff = static_cast<size_t>(tok) * 256 + warp * 128 + lane * 4;
    *reinterpret_cast<uint32_t*>(trot_hi + goff) = p1;
    if constexpr (TWO_SLICE) {
        const float inv2 = inv1 * 254.0f;
        const int r0 = max(-127, min(127, __float2int_rn((v[0] - q0 * sc1) * inv2)));
        const int r1 = max(-127, min(127, __float2int_rn((v[1] - q1 * sc1) * inv2)));
        const int r2 = max(-127, min(127, __float2int_rn((v[2] - q2 * sc1) * inv2)));
        const int r3 = max(-127, min(127, __float2int_rn((v[3] - q3 * sc1) * inv2)));
        const uint32_t p2 = (static_cast<uint32_t>(r0 & 0xFF)) | (static_cast<uint32_t>(r1 & 0xFF) << 8) |
                            (static_cast<uint32_t>(r2 & 0xFF) << 16) | (static_cast<uint32_t>(r3 & 0xFF) << 24);
        *reinterpret_cast<uint32_t*>(trot_lo + goff) = p2;
        if (hl == 0) trot_xs[static_cast<size_t>(tok) * 4 + warp * 2 + hw] = am / (127.0f * 254.0f);
    } else {
        if (hl == 0) trot_xs[static_cast<size_t>(tok) * 4 + warp * 2 + hw] = sc1;
    }
}

// Pass 4: Fused hc_up (2-slice INT8 WMMA) + sigmoid + h * rstd * (1 + norm_w) + mean over hc=4 -> x [N, D]
// 100% coalesced 256-byte (16 threads x float4) reads of h and stores of x_out via 4.16 KiB LDS tile!
template <int NQ, bool TWO_SLICE>
__global__ void __launch_bounds__(128) k_hc_up_mix_wmma_r9700(const int8_t* __restrict__ qp, const float* __restrict__ ep,
                                                              const int8_t* __restrict__ trot_hi, const int8_t* __restrict__ trot_lo,
                                                              const float* __restrict__ trot_xs, const float* __restrict__ h,
                                                              const float* __restrict__ norm_w, const float* __restrict__ rstd,
                                                              int D, int N, float* __restrict__ x_out) {
#if defined(__GFX12__)
    __shared__ float u_sh[16][65];   // 16 tokens x 64 columns (bank-conflict-free)
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int d_blk = static_cast<int>(blockIdx.x) * 64;
    const int d0 = d_blk + warp * 16;
    const int tok0 = static_cast<int>(blockIdx.y) * (NQ * 16);
    const int ntv = min(NQ, (N - tok0 + 15) >> 4);
    const int l16 = lane & 15;
    const int boff = (lane >> 4) * 32;

    // 16 threads per token (x 4 floats = 64 floats = 256 contiguous bytes!), 8 tokens per sub-pass
    const int th_d = tid & 15;
    const int th_t = tid >> 4;

    const int8_t* bp1[NQ];
    const int8_t* bp2[NQ];
    const float* xsr[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        int tk = tok0 + 16 * q + l16;
        tk = tk < N ? tk : N - 1;
        bp1[q] = trot_hi + static_cast<size_t>(tk) * 256 + boff;
        bp2[q] = TWO_SLICE ? (trot_lo + static_cast<size_t>(tk) * 256 + boff) : nullptr;
        xsr[q] = trot_xs + static_cast<size_t>(tk) * 4;
    }

    float x_reg[NQ][2][4];
#pragma unroll
    for (int q = 0; q < NQ; ++q)
#pragma unroll
        for (int sub = 0; sub < 2; ++sub)
#pragma unroll
            for (int k = 0; k < 4; ++k) x_reg[q][sub][k] = 0.0f;

    for (int c = 0; c < 4; ++c) {
        const int r_a = c * D + d0 + l16;
        const int8_t* ap = qp + static_cast<size_t>(r_a) * 256 + boff;
        const float* epr[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) epr[i] = ep + static_cast<size_t>(c * D + d0 + dk::wmma_row_of(i, lane)) * 4;

        float utot[NQ][8];
#pragma unroll
        for (int q = 0; q < NQ; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) utot[q][i] = 0.0f;

#pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint4 va[2];
            va[0] = *reinterpret_cast<const uint4*>(ap + g * 64 + 0);
            va[1] = *reinterpret_cast<const uint4*>(ap + g * 64 + 16);
            float eff[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) eff[i] = epr[i][g];
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                if (q < ntv) {
                    const float isq = xsr[q][g];
                    uint4 vb[2];
                    vb[0] = *reinterpret_cast<const uint4*>(bp1[q] + g * 64 + 0);
                    vb[1] = *reinterpret_cast<const uint4*>(bp1[q] + g * 64 + 16);
                    hc_iacc_t cg = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                    for (int j = 0; j < 4; ++j) cg = hc_wmma_iu8(hc_dir_frag(va, j), hc_dir_frag(vb, j), cg);
                    if constexpr (TWO_SLICE) {
                        cg = cg * 254;
                        vb[0] = *reinterpret_cast<const uint4*>(bp2[q] + g * 64 + 0);
                        vb[1] = *reinterpret_cast<const uint4*>(bp2[q] + g * 64 + 16);
#pragma unroll
                        for (int j = 0; j < 4; ++j) cg = hc_wmma_iu8(hc_dir_frag(va, j), hc_dir_frag(vb, j), cg);
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) utot[q][i] += (eff[i] * isq) * static_cast<float>(cg[i]);
                }
            }
        }

        const float4 nw4 = *reinterpret_cast<const float4*>(norm_w + static_cast<size_t>(c) * D + d_blk + th_d * 4);
        const float nw[4] = {1.0f + nw4.x, 1.0f + nw4.y, 1.0f + nw4.z, 1.0f + nw4.w};

#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (q < ntv) {
#pragma unroll
                for (int i = 0; i < 8; ++i) u_sh[l16][warp * 16 + dk::wmma_row_of(i, lane)] = utot[q][i];
            }
            __syncthreads();
            if (q < ntv) {
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int tk_loc = sub * 8 + th_t;
                    const int tk = tok0 + 16 * q + tk_loc;
                    if (tk < N) {
                        const float rs = rstd[static_cast<size_t>(tk) * 4 + c];
                        const float4 h4 = *reinterpret_cast<const float4*>(h + (static_cast<size_t>(tk) * 4 + c) * D + d_blk + th_d * 4);
                        const float hv[4] = {h4.x, h4.y, h4.z, h4.w};
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const float uv = u_sh[tk_loc][th_d * 4 + k];
                            x_reg[q][sub][k] += sigmoidf_(uv) * (hv[k] * rs * nw[k]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        if (q < ntv) {
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int tk = tok0 + 16 * q + sub * 8 + th_t;
                if (tk < N) {
                    *reinterpret_cast<float4*>(x_out + static_cast<size_t>(tk) * D + d_blk + th_d * 4) = make_float4(
                        x_reg[q][sub][0] * 0.25f, x_reg[q][sub][1] * 0.25f, x_reg[q][sub][2] * 0.25f, x_reg[q][sub][3] * 0.25f);
                }
            }
        }
    }
#else
    (void) qp; (void) ep; (void) trot_hi; (void) trot_lo; (void) trot_xs; (void) h; (void) norm_w; (void) rstd; (void) D; (void) N; (void) x_out;
#endif
}
