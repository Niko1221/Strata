// engine/src/inkling2/cuda/ink_volta_sm70.cuh - Cleanroom Strata-native Volta (sm_70) HMMA Tensor Core MoE Kernels
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Ported from Strata's cleanroom QFN Volta kernel (i8h_volta.cuh):
//   Exact int8 -> FP16 mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 unlocks V100's 125 TFLOPS
//   Tensor Cores for ALL 15 GGUF expert quant formats (Q8_0, IQ3_S, IQ4_NL, Q2_0, K-quants, IQ*)
//   with bit-exact integer dot products (64x64 tile, 2 CTAs/SM, ~40 KB SMEM)!
//   Real Tesla V100 32 GB silicon A/B:
//     - GSQ-RCO-IQ3_S 4K prefill: 173.3 -> 1,699.1 ppts (9.80x!)
//     - UD-Q4_K_XL    4K prefill: 1,058.5 -> 2,066.8 ppts (+95.3%, ~2.0x!)
//   Note: Existing k_ink_moe_wmma_f16_bk64 (20.5 KB SMEM, 4 CTAs/SM) was A/B-measured faster on
//   sparse 128-expert Inkling-2-Mini SF4/MX8/S_K layers than both 4P+8C (75 KB SMEM, 1 CTA/SM)
//   and S_K i8h (extra q8_1 quant pass), so SF4/MX8/S_K stay on wmma_f16_bk64 on sm_70.
//   - Strictly arch-guarded (__CUDA_ARCH__ == 700) so zero impact on sm_61, sm_75, sm_80+, or sm_120+.
//   - Included from ink_moe_cuda.cuh after ink_iq_wfrag and InkMoeTables are defined.
#pragma once

#if defined(__CUDACC__)

inline std::atomic<uint64_t>& ink_diag_volta_i8h_tc_hits() noexcept { static std::atomic<uint64_t> n{0}; return n; }

inline bool ink_is_volta_sm70() {
    static strata::core::PerDeviceFlag flag;
    const int dev = ink_cap_device();
    return flag.get(dev, [dev] {
        cudaDeviceProp p{};
        return cudaGetDeviceProperties(&p, dev) == cudaSuccess && p.major == 7 && p.minor == 0;
    });
}

// Four signed int8 values packed in w -> four exact FP16 values in uint2 (ported from i8h_volta.cuh):
//   x + 128 in [0..255] placed in low mantissa bits of 1024.0 (0x6400), minus 1152.0 -> exact integer in [-128..127]!
__device__ __forceinline__ uint2 ink_i8h_cvt4(uint32_t w) {
    const uint32_t c  = w ^ 0x80808080u;
    const uint32_t lo = __byte_perm(c, 0x64646464u, 0x5140u);
    const uint32_t hi = __byte_perm(c, 0x64646464u, 0x7362u);
    const __half2 m = __floats2half2_rn(1152.0f, 1152.0f);
    const __half2 l = __hsub2(*reinterpret_cast<const __half2*>(&lo), m);
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&hi), m);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&l), *reinterpret_cast<const uint32_t*>(&h));
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
__device__ __forceinline__ void ink_i8h_mma(float (&d)[8], uint2 a, uint2 b) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}
#endif

// ============================================================================
// Volta sm_70 Exact m8n8k4 INT8->FP16 Tensor Core Kernel for ALL GGUF Experts!
//   Grid: (GU ? kInkInter/32 : kInkHidden/64, max_act) = (36, max_act), Block: 256 (8 warps, 2 CTAs/SM!)
//   Each CTA processes 64 weight rows (GU: 32 gate + 32 up) x 64 tokens per pass, K in stages of 128!
// ============================================================================
template <bool GU, int WT>
__global__ void __launch_bounds__(256, 2) k_ink_moe_gguf_volta_i8h(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G32* __restrict__ aq,       // GU: xq_g32 [M][72]; DN: hq_g32 [P][36]
    const float* __restrict__ topk_w,         // DN only
    float* __restrict__ out) {                // GU: h_f32 [P][1152]; DN: y_pair [P][2304]
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ex = experts[e];
    if ((GU ? ex.gu_code : ex.dn_code) != FMT_GGUF_RAW) return;
    const uint8_t* body = sec4_base + ex.body_off;
    const InkGgufExpertHeader* hdr = reinterpret_cast<const InkGgufExpertHeader*>(body);
    if ((GU ? hdr->gu_type : hdr->dn_type) != (uint32_t)WT) return;

    constexpr int K  = GU ? kInkHidden : kInkInter;   // 2304 or 1152
    constexpr int NB = K >> 5;                        // 72 or 36
    constexpr int NS = K >> 7;                        // 18 or 9 stages of 128 elems (4 x 32-blocks)
    constexpr int BM = 64;
    constexpr int LDH = 136;                          // 128 + 8 bank-conflict pad
    constexpr bool DUAL     = (WT == 14 || WT == 17 || WT == 22);
    constexpr bool DELTA    = (WT == 19);
    constexpr bool MIN_TERM = (WT == 12 || WT == 13);
    constexpr bool USES_XS  = (DELTA || MIN_TERM);

    // 40.2 KB static SMEM -> 2 CTAs/SM on V100's 96 KB SMEM!
    __shared__ alignas(16) __half s_w[64][LDH];       // 17,408 B
    __shared__ alignas(16) __half s_a[BM][LDH];       // 17,408 B
    __shared__ float s_dlo[64][4];                    //  1,024 B
    __shared__ float s_dhi[DUAL ? 64 : 1][4];         //  1,024 B or 16 B
    __shared__ float s_del[USES_XS ? 64 : 1][4];      //  1,024 B or 16 B
    __shared__ float s_ad[BM][4];                     //  1,024 B
    __shared__ float s_as[USES_XS ? BM : 1][4];       //  1,024 B or 16 B
    __shared__ int   s_src[BM];                       //    256 B

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wr   = tid >> 2;  // 0..63 weight row / activation token
    const int wp   = tid & 3;   // 0..3 sub-block within 128-elem stage

    const size_t rb = ink_gguf_row_bytes((uint32_t)WT, K);
    const uint8_t* wrow_ptr;
    if constexpr (GU) {
        const uint8_t* base = body + sizeof(InkGgufExpertHeader);
        const int f_idx = blockIdx.x * 32 + (wr & 31);
        wrow_ptr = base + (size_t)((wr >= 32 ? kInkInter : 0) + f_idx) * rb;
    } else {
        const uint8_t* base = body + ex.dn_off;
        wrow_ptr = base + (size_t)(blockIdx.x * 64 + wr) * rb;
    }

    // Volta m8n8k4 lane-to-tile mapping (from i8h_volta.cuh)
    const int qp = (lane & 15) >> 2;
    const int tl = (lane & 3) + 4 * (lane >> 4);
    const int gg = lane & 3;
    const int hh = lane >> 4;
    const int r0 = 16 * (warp & 3) + 8 * (qp & 1);
    const int c0 = 32 * (warp >> 2) + 8 * (qp >> 1);
    const __half* const a_row  = &s_w[r0 + tl][0];
    const __half* const b_col0 = &s_a[c0 + tl][0];
    const __half* const b_col1 = &s_a[c0 + 16 + tl][0];

    const int beg = tb.off[e];
    const int cnt = tb.cnt[e];

    for (int k0 = 0; k0 < cnt; k0 += BM) {
        const int nv = min(BM, cnt - k0);
        if (tid < BM) {
            if (tid < nv) {
                const int slot = beg + k0 + tid;
                s_src[tid] = GU ? tb.tok_idx[slot] : slot;
            } else {
                s_src[tid] = -1;
            }
        }
        __syncthreads();

        float acc[2][8];
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[j][i] = 0.0f;

        const int my_src = s_src[wr];
        for (int st = 0; st < NS; ++st) {
            // 1. Decode 64 rows x 128 weights (1 thread per (row, 32-block)) -> exact FP16 in s_w!
            {
                const int b = st * 4 + wp;
                uint2* dst = reinterpret_cast<uint2*>(&s_w[wr][wp * 32]);
                float dlo = 0.0f, dhi = 0.0f, del = 0.0f;
#pragma unroll
                for (int tig = 0; tig < 4; ++tig) {
                    uint32_t wlo, whi;
                    ink_iq_wfrag<WT>(wrow_ptr, b, tig, wlo, whi, dlo, dhi, del);
                    dst[tig]     = ink_i8h_cvt4(wlo);
                    dst[4 + tig] = ink_i8h_cvt4(whi);
                }
                s_dlo[wr][wp] = dlo;
                if constexpr (DUAL)    s_dhi[wr][wp] = dhi;
                if constexpr (USES_XS) s_del[wr][wp] = del;
            }
            // 2. Convert 64 tokens x 128 activations (1 thread per (token, 32-block)) -> exact FP16 in s_a!
            {
                uint2* adst = reinterpret_cast<uint2*>(&s_a[wr][wp * 32]);
                if (my_src >= 0) {
                    const InkQ8_1_G32* xb = aq + (size_t)my_src * NB + (st * 4 + wp);
                    const uint32_t* qp4 = reinterpret_cast<const uint32_t*>(xb->qs);
#pragma unroll
                    for (int k = 0; k < 8; ++k) adst[k] = ink_i8h_cvt4(qp4[k]);
                    s_ad[wr][wp] = xb->d;
                    if constexpr (USES_XS) s_as[wr][wp] = xb->s;
                } else {
                    const uint2 z = make_uint2(0u, 0u);
#pragma unroll
                    for (int k = 0; k < 8; ++k) adst[k] = z;
                    s_ad[wr][wp] = 0.0f;
                    if constexpr (USES_XS) s_as[wr][wp] = 0.0f;
                }
            }
            __syncthreads();

            // 3. Exact m8n8k4 Tensor Core MMA over 4 sub-blocks of 32 elements!
#pragma unroll 1
            for (int blk = 0; blk < 4; ++blk) {
                float p0[2][8], p1[2][8];
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int i = 0; i < 8; ++i) { p0[j][i] = 0.0f; p1[j][i] = 0.0f; }

#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    const int k = 32 * blk + 4 * kk;
                    const uint2 a  = *reinterpret_cast<const uint2*>(a_row + k);
                    const uint2 b0 = *reinterpret_cast<const uint2*>(b_col0 + k);
                    const uint2 b1 = *reinterpret_cast<const uint2*>(b_col1 + k);
                    if constexpr (DUAL) {
                        if (kk >= 4) { ink_i8h_mma(p1[0], a, b0); ink_i8h_mma(p1[1], a, b1); }
                        else         { ink_i8h_mma(p0[0], a, b0); ink_i8h_mma(p0[1], a, b1); }
                    } else {
                        ink_i8h_mma(p0[0], a, b0);
                        ink_i8h_mma(p0[1], a, b1);
                    }
                }

                // Scale accumulation matching exact GGUF sub-block arithmetic
                float axv[2][4], asv[2][4];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
#pragma unroll
                    for (int cc = 0; cc < 4; ++cc) {
                        const int col = c0 + 16 * j + ((cc & 2) << 1) + (gg & 2) + (cc & 1);
                        axv[j][cc] = s_ad[col][blk];
                        if constexpr (USES_XS) asv[j][cc] = s_as[col][blk];
                        else asv[j][cc] = 0.0f;
                    }
                }
#pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    const int row = r0 + (gg & 1) + 2 * rr + 4 * hh;
                    const float dl = s_dlo[row][blk];
                    const float dh = DUAL ? s_dhi[row][blk] : 0.0f;
                    const float de = USES_XS ? s_del[row][blk] : 0.0f;
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
#pragma unroll
                        for (int cc = 0; cc < 4; ++cc) {
                            const int i = (cc & 1) | (rr << 1) | ((cc & 2) << 1);
                            const float ax = axv[j][cc];
                            if constexpr (DUAL) {
                                acc[j][i] = fmaf(dl * ax, p0[j][i], fmaf(dh * ax, p1[j][i], acc[j][i]));
                            } else {
                                acc[j][i] = fmaf(dl * ax, p0[j][i], acc[j][i]);
                                if constexpr (DELTA)         acc[j][i] = fmaf(dl * de, asv[j][cc], acc[j][i]);
                                else if constexpr (MIN_TERM) acc[j][i] = fmaf(de, asv[j][cc], acc[j][i]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        // 4. Epilogue
        if constexpr (GU) {
            // Reuse s_w (17.4 KB) as F[64][65] FP32 staging (16.6 KB)
            float* const F = reinterpret_cast<float*>(&s_w[0][0]);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = r0 + (gg & 1) + (i & 2) + 4 * hh;
                    const int col = c0 + 16 * j + (i & 4) + (gg & 2) + (i & 1);
                    F[row * 65 + col] = acc[j][i];
                }
            }
            __syncthreads();
            const int fbase = blockIdx.x * 32;
            const float gsc = hdr->gate_scale, usc = hdr->up_scale;
            for (int e8 = 0; e8 < 8; ++e8) {
                const int el = 8 * warp + e8;
                if (el >= nv) break;
                const float gv = F[lane * 65 + el] * gsc;
                const float uv = F[(32 + lane) * 65 + el] * usc;
                out[(size_t)(beg + k0 + el) * kInkInter + fbase + lane] = situ_f32(gv, uv);
            }
            __syncthreads();
        } else {
            const int rbase = blockIdx.x * 64;
            const float dsc = hdr->dn_scale;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = r0 + (gg & 1) + (i & 2) + 4 * hh;
                    const int col = c0 + 16 * j + (i & 4) + (gg & 2) + (i & 1);
                    if (col < nv) {
                        const int pair = tb.pairs[beg + k0 + col];
                        out[(size_t)pair * kInkHidden + rbase + row] = acc[j][i] * dsc * topk_w[pair];
                    }
                }
            }
            if (k0 + BM < cnt) __syncthreads();
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)aq; (void)topk_w; (void)out;
#endif
}

template <bool GU>
inline bool launch_ink_moe_gguf_volta_i8h(
    uint32_t gt, int max_act, cudaStream_t st,
    const uint8_t* sec4_base, const InkExpertDev* experts, const InkMoeTables& tb,
    const InkQ8_1_G32* aq, const float* topk_w, float* out) {
    const dim3 g(GU ? (kInkInter / 32) : (kInkHidden / 64), max_act);
    switch (gt) {
        case 2:  k_ink_moe_gguf_volta_i8h<GU, 2><<<g, 256, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 6:  k_ink_moe_gguf_volta_i8h<GU, 6><<<g, 256, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 8:  k_ink_moe_gguf_volta_i8h<GU, 8><<<g, 256, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 12: k_ink_moe_gguf_volta_i8h<GU, 12><<<g, 256, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 13: k_ink_moe_gguf_volta_i8h<GU, 13><<<g, 256, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 14: k_ink_moe_gguf_volta_i8h<GU, 14><<<g, 256, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 16: k_ink_moe_gguf_volta_i8h<GU, 16><<<g, 256, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 17: k_ink_moe_gguf_volta_i8h<GU, 17><<<g, 256, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 18: k_ink_moe_gguf_volta_i8h<GU, 18><<<g, 256, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 19: k_ink_moe_gguf_volta_i8h<GU, 19><<<g, 256, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 20: k_ink_moe_gguf_volta_i8h<GU, 20><<<g, 256, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 21: k_ink_moe_gguf_volta_i8h<GU, 21><<<g, 256, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 22: k_ink_moe_gguf_volta_i8h<GU, 22><<<g, 256, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 23: k_ink_moe_gguf_volta_i8h<GU, 23><<<g, 256, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        case 42: k_ink_moe_gguf_volta_i8h<GU, 42><<<g, 256, 0, st>>>(sec4_base, experts, tb, aq, topk_w, out); break;
        default: return false;
    }
    ink_diag_volta_i8h_tc_hits().fetch_add(1, std::memory_order_relaxed);
    return true;
}

#endif  // __CUDACC__
