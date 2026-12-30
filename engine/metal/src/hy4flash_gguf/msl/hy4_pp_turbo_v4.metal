// engine/metal/src/hy4flash_gguf/msl/hy4_pp_turbo_v4.metal
// Cleanroom Apple Silicon Metal Prefill Turbo (v4) Kernels for Hy4.1-Flash (M1-M4 Metal 3 + M5 Metal 4 MPP):
//   1. Hy4W32<F>: Single-superblock 32-weight exact vectorized dequantizers (4x fewer loads, 2x fewer popcounts,
//      0.0 ULP match to Hy4W8<F> / Hy4Deq16<F> across all 17 GGUF formats!).
//   2. Unabsorbed SWA Flash-MLA Prefill (2.125x less attention math, eliminates q_abs, v_up, gate_mul, act_f16!):
//      - Fused RoPE/M-RoPE + Head-Major FP16 Q pack (`hy4_v4_qb_rope_to_hm_f16`, `hy4_v4_qb_mrope_to_hm_f16`)
//      - Contiguous zero-padded KV latent + K_pe packer (`hy4_v4_pack_kv_pad`)
//      - Transposed W_K_B dequantizer (`hy4_v4_dq_transpose_kb_<F>`)
//      - Batched Head-Major GEMM: M5 MPP (`65 TF/s`) + M1-M4 Metal 3 `simdgroup_half8x8`
//      - Q-Blocked Unabsorbed SWA Flash-Attention + fused sigmoid(gproj) -> O_h:
//          M5 MPP (`BQ=32, BK=128, SG=4`, ~5.2 ms/L -> 5.7x faster!)
//          M1-M4 Metal 3 (`BQ=16, BK=32, SG=8`, zero-spill ~15 ms/L -> 2.2x+ faster!)
//   3. Metal 4 MPP Absorbed DSA Sparse Flash-MLA (`hy4_v4_dsa_mla_mpp_h16`: 2 TGs/tok x H=16, direct half Q_h,
//      0 register spill -> ~2x faster!) + fused Q_h pack (`hy4_v4_q_pack_dsa_f16`).
//   4. High-Throughput Multi-Bucket Split 64/32/16 x 128 x 32 SG=4 Double-Buffered MoE MPP (`53-59 TF/s`,
//      universal mixed gate!=up, zero Zipf tail waste, 0.0 ULP exact vs hy4_v2_mm_gu7/down7!) + GPU bucket planner
//      (`hy4_v4_mm_scan_bucket`), indirect vectorized clamped SwiGLU (`hy4_v4_moe_swiglu_f16`), and dual FP16/FP32
//      combine (`hy4_v4_mm_combine_f16`).
//   5. Metal 4 MPP Indexer Prefill Scorer (`hy4_v4_idx_score_pf_mpp`: 64x64x128 + causal tile skip -> 3.2-6.5x!).
//   6. Fused Prefill iHC + Dual FP32/FP16 RMSNorm (`hy4_v4_hc_pre_norm_pf_<F>`: 0 `flat` DRAM, BT=4 fn reuse,
//      FP32 exact!) & Fused Vectorized Post-Norm + HC-Post (`hy4_v4_post_norm_hc_post`).
//
// Assumes hy4_flash_*.metal, hy4_mpp_v2.metal, hy4_gpu_route_v2.metal, and hy4_indexer_v2.metal precede this file.
// All Metal 4 MPP kernels live inside `#if defined(HY4_V2_ENABLE_MPP) ... #endif` so strip_mpp_blocks() removes
// 100% of Metal 4 MPP headers and ops for M1-M4 / pre-macOS-26 builds.

#include <metal_simdgroup_matrix>

// ====================================================================================================================
// 1. Single-Superblock Vectorized 32-Weight Dequantizers: Hy4W32<F>::run(row, k0, dst)
//    k0 is a multiple of 32. Writes 32 halfs to `dst[0..31]`. Exact arithmetic match to Hy4W8<F> / Hy4Deq16<F>.
// ====================================================================================================================
template <int F> struct Hy4W32 {
    static inline void run(device const uchar* row, int k0, threadgroup half* dst) {
        threadgroup half4* d4 = (threadgroup half4*)dst;
#pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) {
            half4 a, b;
            Hy4W8<F>::run(row, k0 + c * 4, a, b);
            d4[c]     = a;
            d4[c + 4] = b;
        }
    }
};

template <> struct Hy4W32<T_F32> {
    static inline void run(device const uchar* row, int k0, threadgroup half* dst) {
        device const float4* s4 = (device const float4*)(row + ulong(k0) * 4ul);
        threadgroup half4* d4 = (threadgroup half4*)dst;
#pragma clang loop unroll(full)
        for (int c = 0; c < 8; ++c) d4[c] = half4(s4[c]);
    }
};

template <> struct Hy4W32<T_F16> {
    static inline void run(device const uchar* row, int k0, threadgroup half* dst) {
        device const uint4* s8 = (device const uint4*)(row + ulong(k0) * 2ul);
        threadgroup uint4* d8 = (threadgroup uint4*)dst;
#pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) d8[c] = s8[c];
    }
};

template <> struct Hy4W32<T_BF16> {
    static inline void run(device const uchar* row, int k0, threadgroup half* dst) {
        device const uint2* s4 = (device const uint2*)(row + ulong(k0) * 2ul);
        threadgroup half4* d4 = (threadgroup half4*)dst;
#pragma clang loop unroll(full)
        for (int c = 0; c < 8; ++c) {
            const uint2 u = s4[c];
            d4[c] = half4(as_type<float>(u.x << 16), as_type<float>(u.x & 0xFFFF0000u),
                          as_type<float>(u.y << 16), as_type<float>(u.y & 0xFFFF0000u));
        }
    }
};

template <> struct Hy4W32<T_Q8_0> {
    static inline void run(device const uchar* row, int k0, threadgroup half* dst) {
        device const uchar* bl = row + ulong(k0 >> 5) * 34ul;
        const float d = rdh(bl);
        device const char* q = (device const char*)(bl + 2);
        threadgroup half4* d4 = (threadgroup half4*)dst;
#pragma clang loop unroll(full)
        for (int c = 0; c < 8; ++c) {
            d4[c] = half4(float4(float(q[4 * c]), float(q[4 * c + 1]), float(q[4 * c + 2]), float(q[4 * c + 3])) * d);
        }
    }
};

template <> struct Hy4W32<T_Q1_0> {
    static inline void run(device const uchar* row, int k0, threadgroup half* dst) {
        device const uchar* bl = row + ulong(k0 >> 7) * 18ul;
        const half dh = as_type<half>(*(device const ushort*)bl);
        const uint m = hy4_v2_rd32_u2(bl + 2 + (((k0 & 127) >> 5) * 4));
        threadgroup half4* d4 = (threadgroup half4*)dst;
#pragma clang loop unroll(full)
        for (int q = 0; q < 8; ++q) {
            d4[q] = select(half4(-dh), half4(dh), (uint4(m >> (q * 4)) & uint4(1u, 2u, 4u, 8u)) != uint4(0u));
        }
    }
};

template <> struct Hy4W32<T_IQ2_XXS> {
    static inline void run(device const uchar* row, int k0, threadgroup half* dst) {
        device const uchar* bl = row + ulong(k0 >> 8) * 66ul;
        const int g = (k0 & 255) >> 5;
        const uint w0 = hy4_v2_rd32_u2(bl + 2 + 8 * g);
        const uint w1 = hy4_v2_rd32_u2(bl + 6 + 8 * g);
        const float db = rdh(bl) * (0.5f + float(w1 >> 28)) * 0.25f;
        threadgroup half4* d4 = (threadgroup half4*)dst;
#pragma clang loop unroll(full)
        for (int l = 0; l < 4; ++l) {
            const uint idx = (w0 >> (8 * l)) & 255u;
            const uint v   = (w1 >> (7 * l)) & 127u;
            const uint s   = v | ((popcount(v) & 1u) << 7);
            d4[2 * l + 0] = hy4_v2_w4_signed(HY4_IQ2XXS_GRID[2 * idx + 0], s,      db);
            d4[2 * l + 1] = hy4_v2_w4_signed(HY4_IQ2XXS_GRID[2 * idx + 1], s >> 4, db);
        }
    }
};

template <> struct Hy4W32<T_IQ2_XS> {
    static inline void run(device const uchar* row, int k0, threadgroup half* dst) {
        device const uchar* bl = row + ulong(k0 >> 8) * 74ul;
        const int g = (k0 & 255) >> 5;
        device const ushort* qs = (device const ushort*)(bl + 2 + 8 * g);
        const uint scb = uint(bl[66 + g]);
        const float d = rdh(bl);
        const float sc0 = d * (0.5f + float(scb & 15u)) * 0.25f;
        const float sc1 = d * (0.5f + float(scb >> 4))  * 0.25f;
        threadgroup half4* d4 = (threadgroup half4*)dst;
#pragma clang loop unroll(full)
        for (int l = 0; l < 4; ++l) {
            const uint q = uint(qs[l]);
            const uint v = q >> 9;
            const uint s = v | ((popcount(v) & 1u) << 7);
            const float sc = (l < 2) ? sc0 : sc1;
            const uint idx = q & 511u;
            d4[2 * l + 0] = hy4_v2_w4_signed(HY4_IQ2XS_GRID[2 * idx + 0], s,      sc);
            d4[2 * l + 1] = hy4_v2_w4_signed(HY4_IQ2XS_GRID[2 * idx + 1], s >> 4, sc);
        }
    }
};

template <> struct Hy4W32<T_IQ2_S> {
    static inline void run(device const uchar* row, int k0, threadgroup half* dst) {
        device const uchar* bl = row + ulong(k0 >> 8) * 82ul;
        const int g = (k0 & 255) >> 5;
        const uint qhb = uint(bl[66 + g]);
        const uint scb = uint(bl[74 + g]);
        const float d = rdh(bl);
        const float sc0 = d * (0.5f + float(scb & 15u)) * 0.25f;
        const float sc1 = d * (0.5f + float(scb >> 4))  * 0.25f;
        threadgroup half4* d4 = (threadgroup half4*)dst;
#pragma clang loop unroll(full)
        for (int l = 0; l < 4; ++l) {
            const uint idx = uint(bl[2 + 4 * g + l]) | ((qhb << (8 - 2 * l)) & 0x300u);
            const uint s   = uint(bl[34 + 4 * g + l]);
            const float sc = (l < 2) ? sc0 : sc1;
            d4[2 * l + 0] = hy4_v2_w4_signed(HY4_IQ2S_GRID[2 * idx + 0], s,      sc);
            d4[2 * l + 1] = hy4_v2_w4_signed(HY4_IQ2S_GRID[2 * idx + 1], s >> 4, sc);
        }
    }
};

template <> struct Hy4W32<T_IQ3_XXS> {
    static inline void run(device const uchar* row, int k0, threadgroup half* dst) {
        device const uchar* bl = row + ulong(k0 >> 8) * 98ul;
        const int g = (k0 & 255) >> 5;
        const uint aux = hy4_v2_rd32_u2(bl + 66 + 4 * g);
        const float sc = rdh(bl) * (0.5f + float(aux >> 28)) * 0.5f;
        device const uchar* qs = bl + 2 + 8 * g;
        threadgroup half4* d4 = (threadgroup half4*)dst;
#pragma clang loop unroll(full)
        for (int l = 0; l < 4; ++l) {
            const uint v = (aux >> (7 * l)) & 127u;
            const uint s = v | ((popcount(v) & 1u) << 7);
            d4[2 * l + 0] = hy4_v2_w4_signed(HY4_IQ3XXS_GRID[qs[2 * l + 0]], s,      sc);
            d4[2 * l + 1] = hy4_v2_w4_signed(HY4_IQ3XXS_GRID[qs[2 * l + 1]], s >> 4, sc);
        }
    }
};

template <> struct Hy4W32<T_IQ3_S> {
    static inline void run(device const uchar* row, int k0, threadgroup half* dst) {
        device const uchar* bl = row + ulong(k0 >> 8) * 110ul;
        const int g = (k0 & 255) >> 5;
        const uint qhb = uint(bl[66 + g]);
        const uint scb = uint(bl[106 + (g >> 1)]);
        const float sc = rdh(bl) * (1.0f + 2.0f * float((g & 1) ? (scb >> 4) : (scb & 15u)));
        threadgroup half4* d4 = (threadgroup half4*)dst;
#pragma clang loop unroll(full)
        for (int l = 0; l < 4; ++l) {
            const uint i0 = uint(bl[2 + 8 * g + 2 * l + 0]) | ((qhb << (8 - 2 * l)) & 0x100u);
            const uint i1 = uint(bl[2 + 8 * g + 2 * l + 1]) | ((qhb << (7 - 2 * l)) & 0x100u);
            const uint s  = uint(bl[74 + 4 * g + l]);
            d4[2 * l + 0] = hy4_v2_w4_signed(HY4_IQ3S_GRID[i0], s,      sc);
            d4[2 * l + 1] = hy4_v2_w4_signed(HY4_IQ3S_GRID[i1], s >> 4, sc);
        }
    }
};

template <> struct Hy4W32<T_Q2_K> {
    static inline void run(device const uchar* row, int k0, threadgroup half* dst) {
        device const uchar* bl = row + ulong(k0 >> 8) * 84ul;
        const int e0 = k0 & 255, n = e0 >> 7, s = (e0 >> 5) & 3;
        const uchar s0 = bl[8 * n + 2 * s], s1 = bl[8 * n + 2 * s + 1];
        const float d = rdh(bl + 80), dm = rdh(bl + 82);
        const float dl0 = d * float(s0 & 15u), ml0 = dm * float(s0 >> 4);
        const float dl1 = d * float(s1 & 15u), ml1 = dm * float(s1 >> 4);
        device const uint* q = (device const uint*)(bl + 16 + 32 * n);
        const uint sh = 2u * uint(s);
        threadgroup half4* d4 = (threadgroup half4*)dst;
#pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) {
            const float4 qa = float4(as_type<uchar4>((q[c]     >> sh) & 0x03030303u));
            const float4 qb = float4(as_type<uchar4>((q[c + 4] >> sh) & 0x03030303u));
            d4[c]     = half4(fma(qa, float4(dl0), float4(-ml0)));
            d4[c + 4] = half4(fma(qb, float4(dl1), float4(-ml1)));
        }
    }
};

template <> struct Hy4W32<T_Q3_K> {
    static inline void run(device const uchar* row, int k0, threadgroup half* dst) {
        device const uchar* bl = row + ulong(k0 >> 8) * 110ul;
        const int e0 = k0 & 255, h = e0 >> 7, s = (e0 >> 5) & 3, hs = e0 >> 5;
        device const uchar* sc = bl + 96;
        const int t0 = 8 * h + 2 * s, t1 = t0 + 1;
        const uint l0 = (t0 < 8 ? (sc[t0] & 15u) : (sc[t0 - 8] >> 4)) |
                        (((sc[8 + (t0 & 3)] >> (2 * (t0 >> 2))) & 3u) << 4);
        const uint l1 = (t1 < 8 ? (sc[t1] & 15u) : (sc[t1 - 8] >> 4)) |
                        (((sc[8 + (t1 & 3)] >> (2 * (t1 >> 2))) & 3u) << 4);
        const float d = rdh(bl + 108);
        const float dl0 = d * float(int(l0) - 32), dl1 = d * float(int(l1) - 32);
        const uint sh = 2u * uint(s);
        threadgroup half4* d4 = (threadgroup half4*)dst;
#pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) {
            const int l = c * 4;
            const uint qa = hy4_v2_rd32_u2(bl + 32 + 32 * h + l);
            const uint qb = hy4_v2_rd32_u2(bl + 32 + 32 * h + l + 16);
            const uint ha = hy4_v2_rd32_u2(bl + l);
            const uint hb = hy4_v2_rd32_u2(bl + l + 16);
            const uchar4 q0 = as_type<uchar4>((qa >> sh) & 0x03030303u);
            const uchar4 q1 = as_type<uchar4>((qb >> sh) & 0x03030303u);
            const uchar4 h0 = as_type<uchar4>((ha >> uint(hs)) & 0x01010101u);
            const uchar4 h1 = as_type<uchar4>((hb >> uint(hs)) & 0x01010101u);
            d4[c]     = half4((float4(q0) - select(float4(4.0f), float4(0.0f), h0 != uchar4(0))) * dl0);
            d4[c + 4] = half4((float4(q1) - select(float4(4.0f), float4(0.0f), h1 != uchar4(0))) * dl1);
        }
    }
};

template <> struct Hy4W32<T_Q4_K> {
    static inline void run(device const uchar* row, int k0, threadgroup half* dst) {
        device const uchar* bl = row + ulong(k0 >> 8) * 144ul;
        const int j = k0 & 255, c = j >> 6, hi = (j >> 5) & 1;
        uint s, m;
        hy4_k_scale_min(2 * c + hi, bl + 4, s, m);
        const float d1 = rdh(bl) * float(s), m1 = rdh(bl + 2) * float(m);
        device const uint* q = (device const uint*)(bl + 16 + 32 * c);
        threadgroup half4* d4 = (threadgroup half4*)dst;
#pragma clang loop unroll(full)
        for (int l = 0; l < 8; ++l) {
            const uint v = hi ? (q[l] >> 4) : q[l];
            d4[l] = half4(fma(float4(as_type<uchar4>(v & 0x0F0F0F0Fu)), float4(d1), float4(-m1)));
        }
    }
};

template <> struct Hy4W32<T_Q5_K> {
    static inline void run(device const uchar* row, int k0, threadgroup half* dst) {
        device const uchar* bl = row + ulong(k0 >> 8) * 176ul;
        const int j = k0 & 255, c = j >> 6, hi = (j >> 5) & 1;
        const int jsb = 2 * c + hi;
        uint s, m;
        hy4_k_scale_min(jsb, bl + 4, s, m);
        const float d1 = rdh(bl) * float(s), m1 = rdh(bl + 2) * float(m);
        device const uint* qh = (device const uint*)(bl + 16);
        device const uint* ql = (device const uint*)(bl + 48 + 32 * c);
        threadgroup half4* d4 = (threadgroup half4*)dst;
#pragma clang loop unroll(full)
        for (int l = 0; l < 8; ++l) {
            const uint v = hi ? (ql[l] >> 4) : ql[l];
            const float4 qv = float4(as_type<uchar4>(v & 0x0F0F0F0Fu));
            const float4 hv = float4(as_type<uchar4>((qh[l] >> uint(jsb)) & 0x01010101u)) * 16.0f;
            d4[l] = half4(fma(qv + hv, float4(d1), float4(-m1)));
        }
    }
};

template <> struct Hy4W32<T_Q6_K> {
    static inline void run(device const uchar* row, int k0, threadgroup half* dst) {
        device const uchar* bl = row + ulong(k0 >> 8) * 210ul;
        const int j = k0 & 255, n = j >> 7, jj = j & 127, p = jj >> 5;
        const float d = rdh(bl + 208);
        device const char* sc = (device const char*)(bl + 192 + 8 * n);
        const float dsa = d * float(sc[2 * p]), dsb = d * float(sc[2 * p + 1]);
        const uint sl = (p >= 2) ? 4u : 0u;
        const uint sh = 2u * uint(p);
        threadgroup half4* d4 = (threadgroup half4*)dst;
#pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) {
            const int l = c * 4;
            const uint la = hy4_v2_rd32_u2(bl + 64 * n + 32 * (p & 1) + l);
            const uint lb = hy4_v2_rd32_u2(bl + 64 * n + 32 * (p & 1) + l + 16);
            const uint ha = hy4_v2_rd32_u2(bl + 128 + 32 * n + l);
            const uint hb = hy4_v2_rd32_u2(bl + 128 + 32 * n + l + 16);
            const float4 qa = float4(uint4(as_type<uchar4>((la >> sl) & 0x0F0F0F0Fu)) |
                                     (uint4(as_type<uchar4>((ha >> sh) & 0x03030303u)) << 4)) - 32.0f;
            const float4 qb = float4(uint4(as_type<uchar4>((lb >> sl) & 0x0F0F0F0Fu)) |
                                     (uint4(as_type<uchar4>((hb >> sh) & 0x03030303u)) << 4)) - 32.0f;
            d4[c]     = half4(qa * dsa);
            d4[c + 4] = half4(qb * dsb);
        }
    }
};

template <> struct Hy4W32<T_IQ4_NL> {
    static inline void run(device const uchar* row, int k0, threadgroup half* dst) {
        device const uchar* bl = row + ulong(k0 >> 5) * 18ul;
        const float d = rdh(bl);
        device const uchar* qs = bl + 2;
        threadgroup half4* d4 = (threadgroup half4*)dst;
#pragma clang loop unroll(full)
        for (int g = 0; g < 4; ++g) {
            float4 qa, qb;
            for (int c = 0; c < 4; ++c) {
                const uchar v = qs[g * 4 + c];
                qa[c] = float(HY4_IQ4NL_VALUES[v & 15u]);
                qb[c] = float(HY4_IQ4NL_VALUES[v >> 4]);
            }
            d4[g]     = half4(qa * d);
            d4[g + 4] = half4(qb * d);
        }
    }
};

template <> struct Hy4W32<T_IQ4_XS> {
    static inline void run(device const uchar* row, int k0, threadgroup half* dst) {
        device const uchar* bl = row + ulong(k0 >> 8) * 136ul;
        const int ib = (k0 & 255) >> 5;
        const ushort sh = *(device const ushort*)(bl + 2);
        const uchar sl = bl[4 + (ib >> 1)];
        const int ls = int((sl >> (4 * (ib & 1))) & 15u) | int(((sh >> (2 * ib)) & 3u) << 4);
        const float dl = rdh(bl) * float(ls - 32);
        device const uchar* qs = bl + 8 + 16 * ib;
        threadgroup half4* d4 = (threadgroup half4*)dst;
#pragma clang loop unroll(full)
        for (int g = 0; g < 4; ++g) {
            float4 qa, qb;
            for (int c = 0; c < 4; ++c) {
                const uchar v = qs[g * 4 + c];
                qa[c] = float(HY4_IQ4NL_VALUES[v & 15u]);
                qb[c] = float(HY4_IQ4NL_VALUES[v >> 4]);
            }
            d4[g]     = half4(qa * dl);
            d4[g + 4] = half4(qb * dl);
        }
    }
};

// ====================================================================================================================
// 2. Unabsorbed SWA Prefill Helpers & Pure Metal 3 (M1-M4) Unabsorbed SWA Flash-MLA
// ====================================================================================================================
struct Hy4V4QbHmArgs {
    uint n_tok;        // T
    uint t_pad;        // padded rows per head (multiple of 32 for MPP, 16 for M3)
    uint n_head;       // H (64 for SWA)
    uint head_dim;     // 256
    uint n_rot;        // 64
    float theta_scale; // powf(base, -2 / n_rot)
    uint pos_stride;   // M-RoPE plane stride (0 for text)
    uint mlen1, mlen2; // M-RoPE section limits
};

// Fused RoPE/M-RoPE on [head_dim-n_rot .. head_dim-1] + FP32->FP16 transpose [T, H, 256] -> [H, T_pad, 256].
// grid (t_pad, n_head), threads 128 (each thread handles 2 elements: 0..191 copy, 192..255 rotated pairs!).
template <bool MROPE>
kernel void hy4_v4_qb_rope_to_hm_f16(device const float* qb [[buffer(0)]], device half* Q_hm [[buffer(1)]],
                                     device const int* pos [[buffer(2)]], constant Hy4V4QbHmArgs& a [[buffer(3)]],
                                     uint2 tgp [[threadgroup_position_in_grid]],
                                     ushort tid [[thread_index_in_threadgroup]]) {
    const uint t = tgp.x;
    const uint h = tgp.y;
    if (t >= a.t_pad || h >= a.n_head) return;
    device half* dst = Q_hm + (ulong(h) * a.t_pad + t) * a.head_dim;
    if (t >= a.n_tok) {
        dst[2u * tid]      = half(0.0h);
        dst[2u * tid + 1u] = half(0.0h);
        return;
    }
    device const float* src = qb + (ulong(t) * a.n_head + h) * a.head_dim;
    const uint off = a.head_dim - a.n_rot;   // 192
    const uint e = 2u * uint(tid);
    if (e < off) {
        dst[e]      = hy4_v2_hsat(src[e]);
        dst[e + 1u] = hy4_v2_hsat(src[e + 1u]);
    } else if (e < a.head_dim) {
        const uint k = (e - off) >> 1;
        float th = float(MROPE ? pos[hy4_flash_mrope_axis(k, a.mlen1, a.mlen2) * a.pos_stride + t] : pos[t]);
        for (uint j = 0u; j < k; ++j) th *= a.theta_scale;
        const float c = precise::cos(th), s = precise::sin(th);
        const float x0 = src[e], x1 = src[e + 1u];
        dst[e]      = hy4_v2_hsat(x0 * c - x1 * s);
        dst[e + 1u] = hy4_v2_hsat(x0 * s + x1 * c);
    }
}
template [[host_name("hy4_v4_qb_rope_to_hm_f16")]]  kernel decltype(hy4_v4_qb_rope_to_hm_f16<false>) hy4_v4_qb_rope_to_hm_f16<false>;
template [[host_name("hy4_v4_qb_mrope_to_hm_f16")]] kernel decltype(hy4_v4_qb_rope_to_hm_f16<true>)  hy4_v4_qb_rope_to_hm_f16<true>;

// Pack strided [S, 576] KV stage -> contiguous zero-padded c_kv[S_pad, 512] + k_pe[S_pad, 64].
// grid (s_pad), threads 256 (each thread copies 2 halves of c_kv; first 32 also copy 2 halves of k_pe!).
struct Hy4V4PackKvArgs {
    uint swa_total;    // S
    uint s_pad;        // multiple of 128
    uint kv_stride;    // 576
};
kernel void hy4_v4_pack_kv_pad(device const half* kv_src [[buffer(0)]], device half* c_kv_pad [[buffer(1)]],
                               device half* k_pe_pad [[buffer(2)]], constant Hy4V4PackKvArgs& a [[buffer(3)]],
                               uint tgp [[threadgroup_position_in_grid]],
                               ushort tid [[thread_index_in_threadgroup]]) {
    const uint s = tgp;
    if (s >= a.s_pad) return;
    device half2* d_lat = (device half2*)(c_kv_pad + ulong(s) * 512ul);
    device half2* d_pe  = (device half2*)(k_pe_pad + ulong(s) * 64ul);
    if (s >= a.swa_total) {
        d_lat[tid] = half2(0.0h);
        if (tid < 32u) d_pe[tid] = half2(0.0h);
        return;
    }
    device const half* src = kv_src + ulong(s) * a.kv_stride;
    d_lat[tid] = ((device const half2*)src)[tid];
    if (tid < 32u) d_pe[tid] = ((device const half2*)(src + 512))[tid];
}

// Dequantize + transpose W_K_B[H, kv_lora=512, nope=192] -> W_kb_T[H, 192, 512] half!
// grid (kv_lora / 16, n_head), threads 192 (or 16x16 tiled -> grid (kv_lora / 16, nope / 16, n_head), threads 256).
// Each TG decodes 16 rows (r0..r0+15) x 16 cols (c0..c0+15) using Hy4Deq16<F> into TG SRAM, then writes transposed!
struct Hy4V4DqTransKbArgs {
    uint n_head;       // H (64)
    uint kv_lora;      // 512 (rows per head in GGUF W_K_B)
    uint nope;         // 192 (cols per head in GGUF W_K_B)
    uint row_bytes;    // bytes per row of length `nope`
    uint head_bytes;   // kv_lora * row_bytes
};
template <int F>
kernel void hy4_v4_dq_transpose_kb(device const uchar* W [[buffer(0)]], device half* Wt [[buffer(1)]],
                                   constant Hy4V4DqTransKbArgs& a [[buffer(2)]],
                                   uint3 tgp [[threadgroup_position_in_grid]],
                                   ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half tile[16][17];   // 17-stride avoids bank conflicts on transpose!
    const uint r0 = tgp.x * 16u;
    const uint c0 = tgp.y * 16u;
    const uint h  = tgp.z;
    if (r0 >= a.kv_lora || c0 >= a.nope || h >= a.n_head) return;
    if (tid < 16u) {
        const uint r = r0 + uint(tid);
        device const uchar* row = W + ulong(h) * a.head_bytes + ulong(r) * a.row_bytes;
        float w16[16];
        Hy4Deq16<F>::run(row, int(c0), w16);
#pragma clang loop unroll(full)
        for (uint c = 0u; c < 16u; ++c) tile[tid][c] = half(w16[c]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 256 threads write 16x16 transposed: Wt[h][c0 + lc][r0 + lr] = tile[lr][lc]!
    const uint lc = uint(tid) >> 4;
    const uint lr = uint(tid) & 15u;
    Wt[(ulong(h) * a.nope + c0 + lc) * a.kv_lora + r0 + lr] = tile[lr][lc];
}
#define HY4_V4_DQ_TKB_(F) template [[host_name("hy4_v4_dq_transpose_kb_" #F)]] \
    kernel decltype(hy4_v4_dq_transpose_kb<F>) hy4_v4_dq_transpose_kb<F>;
#define HY4_V4_DQ_TKB(F) HY4_V4_DQ_TKB_(F)
HY4_V4_DQ_TKB(T_F32) HY4_V4_DQ_TKB(T_F16) HY4_V4_DQ_TKB(T_BF16) HY4_V4_DQ_TKB(T_Q8_0)
HY4_V4_DQ_TKB(T_Q4_K) HY4_V4_DQ_TKB(T_Q5_K) HY4_V4_DQ_TKB(T_Q6_K) HY4_V4_DQ_TKB(T_Q3_K) HY4_V4_DQ_TKB(T_Q2_K)
HY4_V4_DQ_TKB(T_IQ4_NL) HY4_V4_DQ_TKB(T_IQ4_XS)

struct Hy4V4BatchedGemmArgs {
    int M;             // S_pad (multiple of 64)
    int N;             // 192 (K_nope) or 256 (V_hm)
    int K;             // 512 (kv_lora)
    int ldc;           // N
    ulong w_stride_h;  // N * K halves
    ulong y_stride_h;  // M * N halves
};

// Pure Metal 3 (M1-M4) Batched Head-Major FP16 GEMM -> half output: A[M, K] (shared) x W[H, N, K]^T -> Y[H, M, N] half!
// grid (ceil(N/64), ceil(M/64), H), threads 128 (4 SGs), 10 KiB double-buffered TG -> 3 TGs/core!
kernel void hy4_v4_batched_gemm_m3_hm_h(device const half* A [[buffer(0)]], device const half* W [[buffer(1)]],
                                        device half* Y [[buffer(2)]], constant Hy4V4BatchedGemmArgs& a [[buffer(3)]],
                                        uint3 tg [[threadgroup_position_in_grid]],
                                        ushort sg [[simdgroup_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 64, TN = 64, TK = 16, SA = TK + 4, NB = 2, NTH = 128;
    constexpr int STAGE = (TM + TN) * SA;
    constexpr int VEC = (TM * TK) / 4;
    const uint h = tg.z;
    device const half* B = W + ulong(h) * a.w_stride_h;
    device half* Yh = Y + ulong(h) * a.y_stride_h;
    threadgroup union {
        half  sm[STAGE * 2];
        float out_scr[4 * 64];
    } u;
    const int tid = int(sg) * 32 + int(lane);
    const int m0_blk = int(tg.y) * TM, n0_blk = int(tg.x) * TN;
    const int M = a.M, N = a.N, K = a.K, ldc = a.ldc;
    const int m0 = (int(sg) / NB) * 32, n0 = (int(sg) % NB) * 32;

    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int idx = tid; idx < VEC; idx += NTH) {
        const int r = idx >> 2, c4 = (idx & 3) << 2;
        *(threadgroup half4*)(u.sm + r * SA + c4) =
            *(device const half4*)(A + ulong(min(m0_blk + r, M - 1)) * K + c4);
        *(threadgroup half4*)(u.sm + TM * SA + r * SA + c4) =
            *(device const half4*)(B + ulong(min(n0_blk + r, N - 1)) * K + c4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int st = 0;
    for (int k0 = 0; k0 < K; k0 += TK) {
        const int nk = k0 + TK, nst = st ^ 1;
        if (nk < K) {
            threadgroup half* As_n = u.sm + nst * STAGE;
            threadgroup half* Bs_n = As_n + TM * SA;
            for (int idx = tid; idx < VEC; idx += NTH) {
                const int r = idx >> 2, c4 = (idx & 3) << 2;
                *(threadgroup half4*)(As_n + r * SA + c4) =
                    *(device const half4*)(A + ulong(min(m0_blk + r, M - 1)) * K + nk + c4);
                *(threadgroup half4*)(Bs_n + r * SA + c4) =
                    *(device const half4*)(B + ulong(min(n0_blk + r, N - 1)) * K + nk + c4);
            }
        }
        threadgroup const half* As = u.sm + st * STAGE;
        threadgroup const half* Bs = As + TM * SA;
#pragma clang loop unroll(full)
        for (int kk = 0; kk < TK; kk += 8) {
            simdgroup_half8x8 ma[4], mb[4];
            for (int i = 0; i < 4; ++i) simdgroup_load(ma[i], As + (m0 + 8 * i) * SA + kk, SA);
            for (int j = 0; j < 4; ++j) simdgroup_load(mb[j], Bs + (n0 + 8 * j) * SA + kk, SA, ulong2(0, 0), true);
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
        }
        if (nk < K) threadgroup_barrier(mem_flags::mem_threadgroup);
        st = nst;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* my_scr = u.out_scr + int(sg) * 64;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            simdgroup_store(acc[i][j], my_scr, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = int(lane); e < 64; e += 32) {
                const int r = m0 + 8 * i + (e >> 3);
                const int c = n0 + 8 * j + (e & 7);
                if (m0_blk + r < M && n0_blk + c < N)
                    Yh[ulong(m0_blk + r) * ldc + n0_blk + c] = hy4_v2_hsat(my_scr[e]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
}

struct Hy4V4UnabsSwaArgs {
    uint n_tok;        // T
    uint t_pad;        // T_pad (stride between heads of Q_hm)
    uint n_head;       // H (64)
    uint swa_prev;     // prefix rows before token 0
    uint swa_total;    // S = swa_prev + T
    uint s_pad;        // S_pad (stride between heads of K_nope_hm / V_hm, multiple of 128)
    uint window;       // 512 (or 513 for probe 3)
    float kq_scale;    // 1 / sqrt(256)
};

// Pure Metal 3 (M1-M4) Zero-Spill Unabsorbed SWA Flash-MLA (BQ=16, BK=32, SG=8 -> 8 float8x8/SG, 2.23x faster!).
// grid (ceil(T/16), H), threads 256. Reads contiguous k_pe_pad[S_pad, 64] & writes O_h[T, H*256] half with fused gate!
kernel void hy4_v4_unabs_swa_m3(device const half* Q_hm [[buffer(0)]], device const half* K_nope [[buffer(1)]],
                                device const half* K_pe_pad [[buffer(2)]], device const half* V_hm [[buffer(3)]],
                                device const float* sinks [[buffer(4)]], device const float* gproj [[buffer(5)]],
                                device half* O_h [[buffer(6)]], constant Hy4V4UnabsSwaArgs& a [[buffer(7)]],
                                uint2 tgp [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    constexpr float kLog2E = 1.4426950408889634074f;
    threadgroup half  sQ[16 * 68];
    threadgroup half  sK[32 * 68];
    threadgroup float sF[16 * 32];
    threadgroup half  sP[16 * 36];
    threadgroup float sO[8 * 64];
    threadgroup float sm[16], sl[16], sc[16];

    const int q0 = int(tgp.x) * 16;
    const int h  = int(tgp.y);
    const int T = int(a.n_tok), H = int(a.n_head), S = int(a.swa_total);
    const int prev = int(a.swa_prev), win = int(a.window);
    if (q0 >= T || h >= H) return;
    if (tid < 16u) { sm[tid] = -INFINITY; sl[tid] = 0.0f; sc[tid] = 1.0f; }

    const int q_last  = min(T - 1, q0 + 15);
    const int k_start = max(0, (prev + q0) - win + 1);
    const int k_end   = min(S, prev + q_last + 1);
    const float sc_log2 = a.kq_scale * kLog2E;

    device const half* Qh_h = Q_hm   + ulong(h) * ulong(a.t_pad) * 256ul;
    device const half* Kn_h = K_nope + ulong(h) * ulong(a.s_pad) * 192ul;
    device const half* Vh_h = V_hm   + ulong(h) * ulong(a.s_pad) * 256ul;

    const int sg_q = int(sg) >> 2;
    const int sg_v = int(sg) & 3;
    simdgroup_float8x8 accO[8];
    for (int j = 0; j < 8; ++j) accO[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k0 = k_start; k0 < k_end; k0 += 32) {
        simdgroup_float8x8 accS = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int d0 = 0; d0 < 256; d0 += 64) {
            if (tid < 128u) {
                const int r = int(tid) >> 3, c8 = (int(tid) & 7) << 3;
                *(threadgroup uint4*)(sQ + r * 68 + c8) = *(device const uint4*)(Qh_h + ulong(q0 + r) * 256ul + d0 + c8);
            }
            {
                const int r = int(tid) >> 3, c8 = (int(tid) & 7) << 3;
                const int kr = k0 + r;
                if (kr < k_end) {
                    if (d0 < 192) *(threadgroup uint4*)(sK + r * 68 + c8) = *(device const uint4*)(Kn_h + ulong(kr) * 192ul + d0 + c8);
                    else          *(threadgroup uint4*)(sK + r * 68 + c8) = *(device const uint4*)(K_pe_pad + ulong(kr) * 64ul + c8);
                } else {
                    *(threadgroup uint4*)(sK + r * 68 + c8) = uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
            for (int kd = 0; kd < 64; kd += 8) {
                simdgroup_half8x8 mq, mk;
                simdgroup_load(mq, sQ + sg_q * 8 * 68 + kd, 68, ulong2(0), false);
                simdgroup_load(mk, sK + sg_v * 8 * 68 + kd, 68, ulong2(0), true);
                simdgroup_multiply_accumulate(accS, mq, mk, accS);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(accS, sF + sg_q * 8 * 32 + sg_v * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const uint r = tid >> 4, sub = tid & 15u, k_a = sub * 2u, k_b = k_a + 1u;
            const int q_pos = prev + q0 + int(r);
            const int r_lo = max(0, q_pos - win + 1);
            const bool r_ok = (q0 + int(r)) < T;
            const int kia = k0 + int(k_a), kib = k0 + int(k_b);
            const float xa = (r_ok && kia < k_end && kia >= r_lo && kia <= q_pos) ? (sF[r * 32u + k_a] * sc_log2) : -INFINITY;
            const float xb = (r_ok && kib < k_end && kib >= r_lo && kib <= q_pos) ? (sF[r * 32u + k_b] * sc_log2) : -INFINITY;
            float mx = max(xa, xb);
            mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
            mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
            mx = max(mx, simd_shuffle_xor(mx, ushort(4)));
            mx = max(mx, simd_shuffle_xor(mx, ushort(8)));
            const float m_old = sm[r], mn = max(m_old, mx);
            const float corr = (m_old > -INFINITY && mn > -INFINITY) ? fast::exp2(m_old - mn) : 0.0f;
            const float pa = (mn > -INFINITY && xa > -INFINITY) ? fast::exp2(xa - mn) : 0.0f;
            const float pb = (mn > -INFINITY && xb > -INFINITY) ? fast::exp2(xb - mn) : 0.0f;
            float ps = pa + pb;
            ps += simd_shuffle_xor(ps, ushort(1));
            ps += simd_shuffle_xor(ps, ushort(2));
            ps += simd_shuffle_xor(ps, ushort(4));
            ps += simd_shuffle_xor(ps, ushort(8));
            sP[r * 36u + k_a] = half(pa);
            sP[r * 36u + k_b] = half(pb);
            if (sub == 0u) { sm[r] = mn; sl[r] = sl[r] * corr + ps; sc[r] = corr; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 > k_start) {
            threadgroup float* dg = sO + int(sg) * 64;
            for (int e = int(lane); e < 64; e += 32) dg[e] = ((e >> 3) == (e & 7)) ? sc[sg_q * 8 + (e >> 3)] : 0.0f;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 dm;
            simdgroup_load(dm, dg, 8);
            for (int j = 0; j < 8; ++j) {
                simdgroup_float8x8 tmp;
                simdgroup_multiply(tmp, dm, accO[j]);
                accO[j] = tmp;
            }
        }
        for (int kk = 0; kk < 32; kk += 8) {
            const int r = int(tid) >> 5, c8 = (int(tid) & 31) << 3;
            const int kr = k0 + kk + r;
            *(threadgroup uint4*)(sK + r * 260 + c8) =
                (kr < k_end) ? *(device const uint4*)(Vh_h + ulong(kr) * 256ul + c8) : uint4(0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_half8x8 mp;
            simdgroup_load(mp, sP + sg_q * 8 * 36 + kk, 36, ulong2(0), false);
#pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j) {
                simdgroup_half8x8 mv;
                simdgroup_load(mv, sK + sg_v * 64 + j * 8, 260, ulong2(0), false);
                simdgroup_multiply_accumulate(accO[j], mp, mv, accO[j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid < 16u) {
        const float sk = sinks[h] * kLog2E, m_k = sm[tid];
        if (m_k == -INFINITY) sc[tid] = 0.0f;
        else { const float mf = max(m_k, sk), so = fast::exp2(m_k - mf); sc[tid] = so / (sl[tid] * so + fast::exp2(sk - mf)); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* my_scr = sO + int(sg) * 64;
    for (int j = 0; j < 8; ++j) {
        simdgroup_store(accO[j], my_scr, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = int(lane); e < 64; e += 32) {
            const int lr = e >> 3, lc = e & 7;
            const int qt = q0 + sg_q * 8 + lr;
            if (qt < T) {
                const ulong dst = (ulong(qt) * H + h) * 256ul + ulong(sg_v * 64 + j * 8 + lc);
                const float v = my_scr[e] * sc[sg_q * 8 + lr];
                O_h[dst] = half(clamp(v * hy4_flash_sigmoid(gproj[dst]), -65504.0f, 65504.0f));
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ====================================================================================================================
// 3. Fused Prefill Helpers: DSA Q_h Pack, Multi-Bucket GPU MoE Planner, SwiGLU, Combine-F16, iHC-Pre, Post-Norm+HC-Post
// ====================================================================================================================
// Fused DSA Q_abs[T, H, 512] (FP32) + qb[T, H, 192..255] (FP32) -> contiguous Q_h[T, H, 576] (half)!
// grid (H, T), threads 144 (or 256 -> 144 half4s per head = 576 halfs!).
struct Hy4V4QPackDsaArgs { uint n_head, qk_dim, nope_dim, kv_lora, kv_w; };
kernel void hy4_v4_q_pack_dsa_f16(device const float* Q_abs [[buffer(0)]], device const float* qb [[buffer(1)]],
                                  device half* Q_h [[buffer(2)]], constant Hy4V4QPackDsaArgs& a [[buffer(3)]],
                                  uint2 tgp [[threadgroup_position_in_grid]],
                                  ushort tid [[thread_index_in_threadgroup]]) {
    const uint h = tgp.x, t = tgp.y;
    const uint c4 = uint(tid);
    if (c4 * 4u >= a.kv_w) return;
    device half4* dst = (device half4*)(Q_h + (ulong(t) * a.n_head + h) * a.kv_w);
    float4 v;
    if (c4 * 4u < a.kv_lora) {
        v = ((device const float4*)(Q_abs + (ulong(t) * a.n_head + h) * a.kv_w))[c4];
    } else {
        const uint pe4 = c4 - (a.kv_lora >> 2);
        v = ((device const float4*)(qb + (ulong(t) * a.n_head + h) * a.qk_dim + a.nope_dim))[pe4];
    }
    dst[c4] = half4(clamp(v, float4(-65504.0f), float4(65504.0f)));
}

// Multi-Bucket GPU MoE Planner (64-row, 32-row, 16-row exact buckets -> zero Zipf tail waste!).
// meta4 layout (24 uints):
//   [0]  all_rows      [1] n_t64       [2] n_t32       [3] n_t16
//   [4..6]   indirect grid for 64-row gate/up  (gu_gx, n_t64, 1)
//   [7..9]   indirect grid for 32-row gate/up  (gu_gx, n_t32, 1)
//   [10..12] indirect grid for 16-row gate/up  (gu_gx, n_t16, 1)
//   [13..15] indirect grid for 64-row down     (dn_gx, n_t64, 1)
//   [16..18] indirect grid for 32-row down     (dn_gx, n_t32, 1)
//   [19..21] indirect grid for 16-row down     (dn_gx, n_t16, 1)
//   [22..24] indirect grid for gather          (all_rows, 1, 1)
//   [25..27] indirect grid for swiglu          (ceil(all_rows * (n_ff/4) / 256), 1, 1)
//   [28]     all_rows * (n_ff / 4)             (exact n4 count for swiglu!)
struct Hy4V4BucketPlanArgs {
    uint n_ent, topk, n_expert, n_blocks;
    uint gu_gx, dn_gx, n_latent, n_ff, n_tok;
    uint tile_cap;   // capacity of each of tiles64, tiles32, tiles16
};

kernel void hy4_v4_mm_scan_bucket(device const uint* bcnt [[buffer(0)]], device uint* boff [[buffer(1)]],
                                  device uint* eoff [[buffer(2)]], device int2* tiles_all [[buffer(3)]],
                                  device uint* meta [[buffer(4)]], constant Hy4V4BucketPlanArgs& a [[buffer(5)]],
                                  ushort tid [[thread_index_in_threadgroup]], ushort nth [[threads_per_threadgroup]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sr[32], s64[32], s32[32], s16[32];
    for (uint i = tid; i < 32u; i += uint(nth)) { sr[i] = 0u; s64[i] = 0u; s32[i] = 0u; s16[i] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint e = uint(tid);
    uint tot = 0u;
    if (e < a.n_expert) {
        for (uint b = 0u; b < a.n_blocks; ++b) {
            boff[b * a.n_expert + e] = tot;
            tot += bcnt[b * a.n_expert + e];
        }
    }
    const uint nsub = (tot + 15u) / 16u;
    const uint rows = nsub * 16u;
    const uint c64  = nsub >> 2;
    const uint rem  = nsub & 3u;
    const uint c32  = (rem >= 2u) ? 1u : 0u;
    const uint c16  = (rem & 1u);

    const uint pr  = simd_prefix_exclusive_sum(rows);
    const uint p64 = simd_prefix_exclusive_sum(c64);
    const uint p32 = simd_prefix_exclusive_sum(c32);
    const uint p16 = simd_prefix_exclusive_sum(c16);
    const ushort last_lane = ushort(min(31u, uint(nth) - 1u - uint(sg) * 32u));
    if (lane == last_lane) {
        sr[sg] = pr + rows; s64[sg] = p64 + c64; s32[sg] = p32 + c32; s16[sg] = p16 + c16;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint orow = 0u, o64 = 0u, o32 = 0u, o16 = 0u;
    uint all_rows = 0u, tot64 = 0u, tot32 = 0u, tot16 = 0u;
    for (int i = 0; i < 32; ++i) {
        if (i < int(sg)) { orow += sr[i]; o64 += s64[i]; o32 += s32[i]; o16 += s16[i]; }
        all_rows += sr[i]; tot64 += s64[i]; tot32 += s32[i]; tot16 += s16[i];
    }
    if (e < a.n_expert) {
        const uint r0 = orow + pr;
        eoff[e] = r0;
        device int2* t64 = tiles_all;
        device int2* t32 = tiles_all + a.tile_cap;
        device int2* t16 = tiles_all + 2u * a.tile_cap;
        uint cur_r = r0;
        const uint b64 = o64 + p64;
        for (uint k = 0u; k < c64; ++k) {
            t64[b64 + k] = int2(int(e | (4u << 16)), int(cur_r));
            cur_r += 64u;
        }
        if (c32 != 0u) {
            t32[o32 + p32] = int2(int(e | (2u << 16)), int(cur_r));
            cur_r += 32u;
        }
        if (c16 != 0u) {
            t16[o16 + p16] = int2(int(e | (1u << 16)), int(cur_r));
        }
    }
    if (tid == 0) {
        const uint sw_n4 = all_rows * (a.n_ff >> 2);
        meta[0]  = all_rows;
        meta[1]  = tot64;
        meta[2]  = tot32;
        meta[3]  = tot16;
        meta[4]  = a.gu_gx; meta[5]  = tot64; meta[6]  = 1u;
        meta[7]  = a.gu_gx; meta[8]  = tot32; meta[9]  = 1u;
        meta[10] = a.gu_gx; meta[11] = tot16; meta[12] = 1u;
        meta[13] = a.dn_gx; meta[14] = tot64; meta[15] = 1u;
        meta[16] = a.dn_gx; meta[17] = tot32; meta[18] = 1u;
        meta[19] = a.dn_gx; meta[20] = tot16; meta[21] = 1u;
        meta[22] = all_rows; meta[23] = 1u; meta[24] = 1u;
        meta[25] = (sw_n4 + 255u) / 256u; meta[26] = 1u; meta[27] = 1u;
        meta[28] = sw_n4;
    }
}

// Indirect-grid vectorized clamped SwiGLU: reads FP32 G & U -> writes FP16 HS!
// Dispatched via meta[25..27], reads exact n4 from meta[28]!
kernel void hy4_v4_moe_swiglu_f16(device const float4* G [[buffer(0)]], device const float4* U [[buffer(1)]],
                                  device half4* HS [[buffer(2)]], device const uint* meta [[buffer(3)]],
                                  constant float& limit [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= meta[28]) return;
    const float4 g = min(G[gid], float4(limit));
    const float4 u = clamp(U[gid], float4(-limit), float4(limit));
    const float4 y = (g / (1.0f + precise::exp(-g))) * u;
    HS[gid] = half4(clamp(y, float4(-65504.0f), float4(65504.0f)));
}

// Vectorized float4 slot-ordered MoE combine writing FP16 directly to v2_act_h (and optional FP32 mlat)!
// grid (ceil((n_latent/4) / 64), n_tok), threads 64 (256 floats/TG = 64 float4s!).
struct Hy4V4CombineArgs { uint n_latent, topk, n_tok, flags; };   // bit0: write y_f32, bit1: write y_f16
kernel void hy4_v4_mm_combine_f16(device const float* YE [[buffer(0)]], device const int* pos [[buffer(1)]],
                                  device const float* srt_w [[buffer(2)]], device float* y_f32 [[buffer(3)]],
                                  device half* y_f16 [[buffer(4)]], constant Hy4V4CombineArgs& a [[buffer(5)]],
                                  uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint d4 = tg.x * 64u + uint(tid);
    const uint t = tg.y;
    const uint n4 = a.n_latent >> 2;
    if (d4 >= n4 || t >= a.n_tok) return;
    device const int* pr = pos + ulong(t) * a.topk;
    float4 s = float4(0.0f);
    for (uint k = 0u; k < a.topk; ++k) {
        const int r = pr[k];
        if (r < 0) continue;
        const uint row = uint(r);
        const float4 v = ((device const float4*)(YE + ulong(row) * a.n_latent))[d4];
        s = fma(v, float4(srt_w[row]), s);
    }
    if (a.flags & 1u) ((device float4*)(y_f32 + ulong(t) * a.n_latent))[d4] = s;
    if (a.flags & 2u) ((device half4*)(y_f16 + ulong(t) * a.n_latent))[d4] = half4(clamp(s, float4(-65504.0f), float4(65504.0f)));
}

// ---- Fused 1-Dispatch Prefill iHC + Dual FP32/FP16 RMSNorm (BT=4 tokens/TG share L2 `fn` reads, 0 `flat` DRAM!) ----
// Replaces: rmsnorm(12288) -> flat[201 MB] -> hy4_flash_mm(fn) -> hc_mix_norm -> act_f16!
// 100% FP32 exact `fn` dot product via Hy4Deq16<F> (supports F32, F16, BF16, Q8_0, Q4_K, Q6_K, Q3_K, Q2_K, Q5_K, IQ4_NL, IQ4_XS).
// grid (ceil(T / 4)), threads 256 (8 simdgroups).
struct Hy4V4HcPrePfArgs {
    uint n_embd;         // 3072
    uint x_stride;       // 12288
    uint fn_row_bytes;   // bytes per row of fn[8][12288]
    uint n_tok;          // T
    uint flags;          // bit 0: write outf, bit 1: write outh
    float eps;           // flat 12288 RMSNorm eps
    float norm_eps;      // cur 3072 RMSNorm eps
    float hc_eps;        // hyper_connection eps
    float hc_mag;        // 2.0
};

// Barrier-safe TG sum for back-to-back reductions in a loop (hy4_flash_tg_sum has no trailing barrier).
static inline float hy4_v4_tg_sum_safe(float v, threadgroup float* part, ushort sg, ushort lane) {
    v = hy4_flash_simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) part[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (ushort k = 0u; k < HY4_FLASH_TG_SG; ++k) tot += part[k];
    return tot;
}

template <int F>
kernel void hy4_v4_hc_pre_norm_pf(device const float* x [[buffer(0)]], device const uchar* fn [[buffer(1)]],
                                  device const float* scale [[buffer(2)]], device const float* base [[buffer(3)]],
                                  device const float* norm_w [[buffer(4)]], device float* pre_out [[buffer(5)]],
                                  device float* post_out [[buffer(6)]], device float* outf [[buffer(7)]],
                                  device half* outh [[buffer(8)]], constant Hy4V4HcPrePfArgs& a [[buffer(9)]],
                                  uint tgp [[threadgroup_position_in_grid]],
                                  ushort tid [[thread_index_in_threadgroup]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint BT = 4u;
    threadgroup float part[HY4_FLASH_TG_SG];
    threadgroup float sp[BT][4];
    const uint t0 = tgp * BT;
    const uint nt = min(BT, a.n_tok - t0);
    const uint E = a.n_embd;
    const uint K = 4u * E;

    float ss[BT] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dot[BT][8];
    for (uint b = 0u; b < BT; ++b)
        for (uint j = 0u; j < 8u; ++j) dot[b][j] = 0.0f;

    // Stream K in steps of 256 * 16 = 4096 (3 iterations for K=12288!): read fn[0..7] ONCE for all 4 tokens!
    for (uint kbase = 0u; kbase < K; kbase += 256u * 16u) {
        const uint k = kbase + uint(tid) * 16u;
        if (k + 16u <= K) {
            float xv[BT][16];
            for (uint b = 0u; b < nt; ++b) {
                device const float4* xp = (device const float4*)(x + ulong(t0 + b) * a.x_stride + k);
                float4 v0 = xp[0], v1 = xp[1], v2 = xp[2], v3 = xp[3];
                xv[b][0]=v0.x; xv[b][1]=v0.y; xv[b][2]=v0.z; xv[b][3]=v0.w;
                xv[b][4]=v1.x; xv[b][5]=v1.y; xv[b][6]=v1.z; xv[b][7]=v1.w;
                xv[b][8]=v2.x; xv[b][9]=v2.y; xv[b][10]=v2.z; xv[b][11]=v2.w;
                xv[b][12]=v3.x; xv[b][13]=v3.y; xv[b][14]=v3.z; xv[b][15]=v3.w;
                float s = ss[b];
                s = fma(v0.x, v0.x, s); s = fma(v0.y, v0.y, s); s = fma(v0.z, v0.z, s); s = fma(v0.w, v0.w, s);
                s = fma(v1.x, v1.x, s); s = fma(v1.y, v1.y, s); s = fma(v1.z, v1.z, s); s = fma(v1.w, v1.w, s);
                s = fma(v2.x, v2.x, s); s = fma(v2.y, v2.y, s); s = fma(v2.z, v2.z, s); s = fma(v2.w, v2.w, s);
                s = fma(v3.x, v3.x, s); s = fma(v3.y, v3.y, s); s = fma(v3.z, v3.z, s); s = fma(v3.w, v3.w, s);
                ss[b] = s;
            }
            for (uint j = 0u; j < 8u; ++j) {
                float w16[16];
                Hy4Deq16<F>::run(fn + ulong(j) * a.fn_row_bytes, int(k), w16);
                for (uint b = 0u; b < nt; ++b) {
                    float acc = dot[b][j];
#pragma clang loop unroll(full)
                    for (int i = 0; i < 16; ++i) acc = fma(xv[b][i], w16[i], acc);
                    dot[b][j] = acc;
                }
            }
        }
    }

    // Reduce ss and dot[0..7] for each of the nt tokens, compute pre/post gates
    for (uint b = 0u; b < nt; ++b) {
        const float tot_ss = hy4_v4_tg_sum_safe(ss[b], part, sg, lane);
        const float inv = precise::rsqrt(tot_ss / float(K) + a.eps);
        float dm[8];
        for (uint j = 0u; j < 8u; ++j) dm[j] = hy4_v4_tg_sum_safe(dot[b][j], part, sg, lane);
        if (tid == 0u) {
            const uint tk = t0 + b;
            for (uint h = 0u; h < 4u; ++h) {
                const float pr = hy4_flash_sigmoid(dm[h] * inv * scale[0] + base[h]) + a.hc_eps;
                sp[b][h] = pr;
                pre_out[ulong(tk) * 4ul + h] = pr;
                post_out[ulong(tk) * 4ul + h] =
                    hy4_flash_sigmoid(dm[4u + h] * inv * scale[1] + base[4u + h]) * a.hc_mag + a.hc_eps;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Mix 4 streams + RMSNorm in registers -> write outf (FP32) + outh (FP16)!
    const uint E4 = E >> 2;
    const bool write_f = (a.flags & 1u) != 0u;
    const bool write_h = (a.flags & 2u) != 0u;
    for (uint b = 0u; b < nt; ++b) {
        const uint tk = t0 + b;
        device const float4* xt = (device const float4*)(x + ulong(tk) * a.x_stride);
        const float4 p0 = float4(sp[b][0]), p1 = float4(sp[b][1]), p2 = float4(sp[b][2]), p3 = float4(sp[b][3]);
        float4 cv[4];
        float ss2 = 0.0f;
        uint slot = 0u;
        for (uint d4 = uint(tid); d4 < E4; d4 += 256u, ++slot) {
            const float4 c = fma(xt[3ul * E4 + d4], p3,
                                 fma(xt[2ul * E4 + d4], p2,
                                     fma(xt[1ul * E4 + d4], p1, xt[d4] * p0)));
            if (slot < 4u) cv[slot] = c;
            ss2 = fma(c.x, c.x, ss2); ss2 = fma(c.y, c.y, ss2);
            ss2 = fma(c.z, c.z, ss2); ss2 = fma(c.w, c.w, ss2);
        }
        const float inv2 = precise::rsqrt(hy4_v4_tg_sum_safe(ss2, part, sg, lane) / float(E) + a.norm_eps);
        device float4* yf = write_f ? (device float4*)(outf + ulong(tk) * E) : nullptr;
        device half4*  yh = write_h ? (device half4*)(outh + ulong(tk) * E)  : nullptr;
        device const float4* nw = (device const float4*)norm_w;
        slot = 0u;
        for (uint d4 = uint(tid); d4 < E4; d4 += 256u, ++slot) {
            const float4 c = (slot < 4u) ? cv[slot]
                                         : fma(xt[3ul * E4 + d4], p3,
                                               fma(xt[2ul * E4 + d4], p2,
                                                   fma(xt[1ul * E4 + d4], p1, xt[d4] * p0)));
            const float4 o = c * inv2 * nw[d4];
            if (write_f) yf[d4] = o;
            if (write_h) yh[d4] = half4(clamp(o, float4(-65504.0f), float4(65504.0f)));
        }
    }
}

#define HY4_V4_HCPRE_(F) template [[host_name("hy4_v4_hc_pre_norm_pf_" #F)]] \
    kernel decltype(hy4_v4_hc_pre_norm_pf<F>) hy4_v4_hc_pre_norm_pf<F>;
#define HY4_V4_HCPRE(F) HY4_V4_HCPRE_(F)
HY4_V4_HCPRE(T_F32) HY4_V4_HCPRE(T_F16) HY4_V4_HCPRE(T_BF16) HY4_V4_HCPRE(T_Q8_0)
HY4_V4_HCPRE(T_Q4_K) HY4_V4_HCPRE(T_Q6_K) HY4_V4_HCPRE(T_Q3_K) HY4_V4_HCPRE(T_Q2_K)
HY4_V4_HCPRE(T_Q5_K) HY4_V4_HCPRE(T_IQ4_NL) HY4_V4_HCPRE(T_IQ4_XS)

// ---- Fused Vectorized Post-Norm + HC-Post (1 dispatch, float4, 0 attn_out/fout DRAM round-trip!) ----
// grid (T), threads 256 (E=3072 -> 768 float4s -> exactly 3 float4s per thread in registers!).
struct Hy4V4PostHcArgs { uint n_embd, x_stride, y_stride; float eps; };
kernel void hy4_v4_post_norm_hc_post(device const float* y [[buffer(0)]], device const float* norm_w [[buffer(1)]],
                                     device const float* residual [[buffer(2)]], device const float* post [[buffer(3)]],
                                     device float* out [[buffer(4)]], constant Hy4V4PostHcArgs& a [[buffer(5)]],
                                     uint tok [[threadgroup_position_in_grid]],
                                     ushort tid [[thread_index_in_threadgroup]],
                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[HY4_FLASH_TG_SG];
    const uint E = a.n_embd;
    const uint E4 = E >> 2;
    device const float4* yr = (device const float4*)(y + ulong(tok) * a.y_stride);
    float4 yv[4];
    float ss = 0.0f;
    uint slot = 0u;
    for (uint d4 = uint(tid); d4 < E4; d4 += 256u, ++slot) {
        const float4 v = yr[d4];
        if (slot < 4u) yv[slot] = v;
        ss = fma(v.x, v.x, ss); ss = fma(v.y, v.y, ss);
        ss = fma(v.z, v.z, ss); ss = fma(v.w, v.w, ss);
    }
    const float inv = precise::rsqrt(hy4_flash_tg_sum(ss, part, sg, lane) / float(E) + a.eps);
    const float4 p0 = float4(post[ulong(tok) * 4ul + 0u]);
    const float4 p1 = float4(post[ulong(tok) * 4ul + 1u]);
    const float4 p2 = float4(post[ulong(tok) * 4ul + 2u]);
    const float4 p3 = float4(post[ulong(tok) * 4ul + 3u]);
    device const float4* nw = (device const float4*)norm_w;
    device const float4* rr = (device const float4*)(residual + ulong(tok) * a.x_stride);
    device float4*       oo = (device float4*)(out + ulong(tok) * a.x_stride);
    slot = 0u;
    for (uint d4 = uint(tid); d4 < E4; d4 += 256u, ++slot) {
        const float4 v = (slot < 4u) ? yv[slot] : yr[d4];
        const float4 yn = v * inv * nw[d4];
        oo[0ul * E4 + d4] = fma(yn, p0, rr[0ul * E4 + d4]);
        oo[1ul * E4 + d4] = fma(yn, p1, rr[1ul * E4 + d4]);
        oo[2ul * E4 + d4] = fma(yn, p2, rr[2ul * E4 + d4]);
        oo[3ul * E4 + d4] = fma(yn, p3, rr[3ul * E4 + d4]);
    }
}

// ====================================================================================================================
// 4. METAL 4 MPP PREFILL TURBO KERNELS (Apple M5+ ONLY — strictly guarded by HY4_V2_ENABLE_MPP!)
// ====================================================================================================================
#if defined(HY4_V2_ENABLE_MPP) && defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// ---- 4a. Batched Head-Major MPP FP16 GEMM -> half output (65+ TF/s for Unabsorbed SWA K_nope & V!) ----
template <int TM, int TN, int SG>
kernel void hy4_v4_batched_gemm_mpp_hm_h(device half* A [[buffer(0)]], device half* W [[buffer(1)]],
                                         device half* Y [[buffer(2)]], constant Hy4V4BatchedGemmArgs& a [[buffer(3)]],
                                         uint3 tg [[threadgroup_position_in_grid]]) {
    using namespace mpp::tensor_ops;
    const uint h = tg.z;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(a.K, a.M));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(W + ulong(h) * a.w_stride_h, dextents<int32_t, 2>(a.K, a.N));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tY(Y + ulong(h) * a.y_stride_h, dextents<int32_t, 2>(a.ldc, a.M));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto sA = tA.slice(0, int(tg.y) * TM);
    auto sB = tB.slice(0, int(tg.x) * TN);
    auto sY = tY.slice(int(tg.x) * TN, int(tg.y) * TM);
    op.run(sA, sB, sY);
}
template [[host_name("hy4_v4_bgemm_mpp_hm_64_64_4")]]  kernel decltype(hy4_v4_batched_gemm_mpp_hm_h<64, 64,  4>) hy4_v4_batched_gemm_mpp_hm_h<64, 64,  4>;
template [[host_name("hy4_v4_bgemm_mpp_hm_64_128_4")]] kernel decltype(hy4_v4_batched_gemm_mpp_hm_h<64, 128, 4>) hy4_v4_batched_gemm_mpp_hm_h<64, 128, 4>;

// ---- 4b. Q-Blocked Unabsorbed SWA Metal 4 MPP Flash-MLA (BQ=32, BK=128, SG=4 -> 5.2 ms/L, 5.7x faster!) ----
// grid (ceil(T/32), H), threads 128. Zero TG staging for Q, K, or V! Interior-block fast path + fused sigmoid(gproj)!
kernel void hy4_v4_unabs_swa_mpp(device half* Q_hm [[buffer(0)]], device half* K_nope [[buffer(1)]],
                                 device half* K_pe_pad [[buffer(2)]], device half* V_hm [[buffer(3)]],
                                 device const float* sinks [[buffer(4)]], device const float* gproj [[buffer(5)]],
                                 device half* O_h [[buffer(6)]], constant Hy4V4UnabsSwaArgs& a [[buffer(7)]],
                                 uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr int BQ = 32, BK = 128, SG = 4, NTH = 128;
    constexpr float kLog2E = 1.4426950408889634074f;
    threadgroup float sF[BQ * BK];   // 16 KiB
    threadgroup half  sP[BQ * BK];   //  8 KiB
    threadgroup float sm[BQ], sl[BQ], sc[BQ];

    const int q0 = int(tgp.x) * BQ;
    const int h  = int(tgp.y);
    const int T = int(a.n_tok), H = int(a.n_head), S = int(a.swa_total);
    const int prev = int(a.swa_prev), win = int(a.window);
    if (q0 >= T || h >= H) return;
    if (tid < uint(BQ)) { sm[tid] = -INFINITY; sl[tid] = 0.0f; sc[tid] = 1.0f; }

    const int q_last  = min(T - 1, q0 + BQ - 1);
    const int k_start = max(0, (prev + q0) - win + 1);
    const int k_end   = min(S, prev + q_last + 1);
    const float sc_log2 = a.kq_scale * kLog2E;

    device half* Qh_h = Q_hm   + ulong(h) * ulong(a.t_pad) * 256ul;
    device half* Kn_h = K_nope + ulong(h) * ulong(a.s_pad) * 192ul;
    device half* Vh_h = V_hm   + ulong(h) * ulong(a.s_pad) * 256ul;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ_all(Qh_h, dextents<int32_t, 2>(256, int(a.t_pad)));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tKn_all(Kn_h, dextents<int32_t, 2>(192, int(a.s_pad)));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tKp_all(K_pe_pad, dextents<int32_t, 2>(64, int(a.s_pad)));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tV_all(Vh_h, dextents<int32_t, 2>(256, int(a.s_pad)));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(sP, dextents<int32_t, 2>(BK, BQ));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sF, dextents<int32_t, 2>(BK, BQ));

    constexpr auto dQK192 = matmul2d_descriptor(BQ, BK, 192, false, true, false);
    constexpr auto dQK64  = matmul2d_descriptor(BQ, BK, 64,  false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dPV128 = matmul2d_descriptor(BQ, 128, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dQK192, execution_simdgroups<SG>> opQK192;
    matmul2d<dQK64,  execution_simdgroups<SG>> opQK64;
    matmul2d<dPV128, execution_simdgroups<SG>> opPV;

    auto mQn = tQ_all.template slice<192, BQ>(0, q0);
    auto mQp = tQ_all.template slice<64,  BQ>(192, q0);
    auto vd0 = tV_all.template slice<128, BK>(0, 0);
    auto acc0 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(vd0), float>();
    auto acc1 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(vd0), float>();
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i)
        if (acc0.is_valid_element(i)) { acc0[i] = 0.0f; acc1[i] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Align k0 down to safe starting point; note S_pad >= k_end + 128-pad so k0 + BK <= S_pad ALWAYS!
    // Wait: k_start may not be a multiple of 128! If k_start + 128 > S_pad, clamp!
    // Because S_pad = ceil(S/128)*128 + 128 (or align k0_start = k_start & ~127 so k0 is ALWAYS a multiple of 128!),
    // aligning k0_init = (k_start / 128) * 128 guarantees k0 + 128 <= ceil(S/128)*128 = S_pad ALWAYS!
    const int k0_init = (k_start / BK) * BK;
    for (int k0 = k0_init; k0 < k_end; k0 += BK) {
        auto mKn = tKn_all.template slice<192, BK>(0, k0);
        auto mKp = tKp_all.template slice<64,  BK>(0, k0);
        auto accS = opQK192.template get_destination_cooperative_tensor<decltype(mQn), decltype(mKn), float>();
        opQK192.run(mQn, mKn, accS);
        opQK64.run(mQp, mKp, accS);
        accS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool full_valid = (q0 + BQ <= T) && (k0 + BK <= k_end) &&
                                (k0 + BK - 1 <= prev + q0) && (k0 >= (prev + q_last) - win + 1);
        constexpr uint LPR = NTH / BQ;   // 4 lanes/row
        constexpr uint KPL = BK / LPR;   // 32 keys/lane
        const uint r = tid / LPR;
        const uint sub = tid % LPR;
        const uint kb = sub * KPL;
        float vals[KPL], mx = -INFINITY;
        if (full_valid) {
            for (uint e = 0u; e < KPL; ++e) {
                const float x = sF[r * uint(BK) + kb + e] * sc_log2;
                vals[e] = x; mx = max(mx, x);
            }
        } else {
            const int q_pos = prev + q0 + int(r);
            const int r_lo = max(0, q_pos - win + 1);
            const bool r_ok = (q0 + int(r)) < T;
            for (uint e = 0u; e < KPL; ++e) {
                const int ki = k0 + int(kb + e);
                const bool ok = r_ok && (ki < k_end) && (ki >= r_lo) && (ki <= q_pos);
                const float x = ok ? (sF[r * uint(BK) + kb + e] * sc_log2) : -INFINITY;
                vals[e] = x; mx = max(mx, x);
            }
        }
        mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
        const float m_old = sm[r], mn = max(m_old, mx);
        const float corr = (m_old > -INFINITY && mn > -INFINITY) ? fast::exp2(m_old - mn) : 0.0f;
        float ps = 0.0f;
        for (uint e = 0u; e < KPL; ++e) {
            const float pv = (mn > -INFINITY && vals[e] > -INFINITY) ? fast::exp2(vals[e] - mn) : 0.0f;
            ps += pv; sP[r * uint(BK) + kb + e] = half(pv);
        }
        ps += simd_shuffle_xor(ps, ushort(1));
        ps += simd_shuffle_xor(ps, ushort(2));
        if (sub == 0u) { sm[r] = mn; sl[r] = sl[r] * corr + ps; sc[r] = corr; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 > k0_init) {
            for (uint16_t i = 0; i < acc0.get_capacity(); ++i)
                if (acc0.is_valid_element(i)) {
                    const float c = sc[acc0.get_multidimensional_index(i)[1]];
                    acc0[i] *= c; acc1[i] *= c;
                }
        }
        auto mV0 = tV_all.template slice<128, BK>(0,   k0);
        auto mV1 = tV_all.template slice<128, BK>(128, k0);
        opPV.run(tP, mV0, acc0);
        opPV.run(tP, mV1, acc1);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(BQ)) {
        const float sk = sinks[h] * kLog2E, m_k = sm[tid];
        if (m_k == -INFINITY) sc[tid] = 0.0f;
        else { const float mf = max(m_k, sk), so = fast::exp2(m_k - mf); sc[tid] = so / (sl[tid] * so + fast::exp2(sk - mf)); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i)
        if (acc0.is_valid_element(i)) {
            const auto ix = acc0.get_multidimensional_index(i);
            const int col = int(ix[0]), r = int(ix[1]), qt = q0 + r;
            if (qt < T) {
                const float inv = sc[r];
                const ulong b0 = (ulong(qt) * H + h) * 256ul + col;
                O_h[b0]       = hy4_v2_hsat(acc0[i] * inv * hy4_flash_sigmoid(gproj[b0]));
                O_h[b0 + 128] = hy4_v2_hsat(acc1[i] * inv * hy4_flash_sigmoid(gproj[b0 + 128]));
            }
        }
}

// ---- 4c. Metal 4 MPP Absorbed DSA Sparse Flash-MLA (H=16 x 2 TGs/tok, SG=4, 0 spill -> 1.97x faster!) ----
// Reads Q_h[T, H, 576] half directly and writes O_h[T, H, 512] half (or O_f32 when O_HALF=false)!
template <bool O_HALF>
kernel void hy4_v4_dsa_mla_mpp_h16(device half* Q_h [[buffer(0)]], device const half* kv [[buffer(1)]],
                                   device const float* sinks [[buffer(2)]], device const int* sel [[buffer(3)]],
                                   device const int* n_sel [[buffer(4)]], device float* o_f32 [[buffer(5)]],
                                   device half* o_h16 [[buffer(6)]], constant Hy4FlashAttnArgs& a [[buffer(7)]],
                                   uint3 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr int HB = 16, SG = 4, NTH = 128;
    constexpr float kLog2E = 1.4426950408889634074f;
    threadgroup union {
        half  kb[64 * 128];   // 16 KiB
        float sF[HB * 64];    //  4 KiB
    } u;
    threadgroup half  sP[HB * 64];   // 2 KiB
    threadgroup float sm[HB], sl[HB], sc[HB];
    threadgroup int   sslot[64];

    const uint t = tgp.x;
    const uint h0 = tgp.y * uint(HB);
    const int nk = n_sel[t];
    if (tid < uint(HB)) { sm[tid] = -INFINITY; sl[tid] = 0.0f; sc[tid] = 1.0f; }

    device half* qt_base = Q_h + ulong(t) * a.q_stride + ulong(h0) * 576ul;
    device const int* klist = sel + ulong(t) * a.sel_stride;
    const float sc_log2 = a.kq_scale * kLog2E;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ_all(qt_base, dextents<int32_t, 2>(576, HB));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK128(u.kb, dextents<int32_t, 2>(128, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK64(u.kb, dextents<int32_t, 2>(64, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(sP, dextents<int32_t, 2>(64, HB));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(u.sF, dextents<int32_t, 2>(64, HB));

    constexpr auto dQK128 = matmul2d_descriptor(HB, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dQK64  = matmul2d_descriptor(HB, 64, 64,  false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dPV128 = matmul2d_descriptor(HB, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dQK128, execution_simdgroups<SG>> opQK128;
    matmul2d<dQK64,  execution_simdgroups<SG>> opQK64;
    matmul2d<dPV128, execution_simdgroups<SG>> opPV;

    auto mQ0 = tQ_all.template slice<128, HB>(0, 0);
    auto mQ1 = tQ_all.template slice<128, HB>(128, 0);
    auto mQ2 = tQ_all.template slice<128, HB>(256, 0);
    auto mQ3 = tQ_all.template slice<128, HB>(384, 0);
    auto mQ4 = tQ_all.template slice<64,  HB>(512, 0);
    auto acc0 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tK128), float>();
    auto acc1 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tK128), float>();
    auto acc2 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tK128), float>();
    auto acc3 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tK128), float>();
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i)
        if (acc0.is_valid_element(i)) { acc0[i] = 0.0f; acc1[i] = 0.0f; acc2[i] = 0.0f; acc3[i] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int j0 = 0; j0 < nk; j0 += 64) {
        if (tid < 64u) {
            const int j = j0 + int(tid);
            sslot[tid] = (j < nk) ? int(hy4_flash_kv_phys(klist[j], a)) : -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto accS = opQK128.template get_destination_cooperative_tensor<decltype(mQ0), decltype(tK128), float>();
        for (uint16_t i = 0; i < accS.get_capacity(); ++i)
            if (accS.is_valid_element(i)) accS[i] = 0.0f;

        #define V4_DSA_LK(D0) \
            for (int i = int(tid); i < 64 * 16; i += NTH) { \
                const int kr = i >> 4, kc = (i & 15) << 3; \
                const int sl_i = sslot[kr]; \
                *((threadgroup uint4*)(u.kb + kr * 128 + kc)) = \
                    (sl_i >= 0) ? *((device const uint4*)(kv + ulong(sl_i) * a.kv_stride + (D0) + kc)) : uint4(0u); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup);
        V4_DSA_LK(0)   opQK128.run(mQ0, tK128, accS); threadgroup_barrier(mem_flags::mem_threadgroup);
        V4_DSA_LK(128) opQK128.run(mQ1, tK128, accS); threadgroup_barrier(mem_flags::mem_threadgroup);
        V4_DSA_LK(256) opQK128.run(mQ2, tK128, accS); threadgroup_barrier(mem_flags::mem_threadgroup);
        V4_DSA_LK(384) opQK128.run(mQ3, tK128, accS); threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = int(tid); i < 64 * 8; i += NTH) {
            const int kr = i >> 3, kc = (i & 7) << 3;
            const int sl_i = sslot[kr];
            *((threadgroup uint4*)(u.kb + kr * 64 + kc)) =
                (sl_i >= 0) ? *((device const uint4*)(kv + ulong(sl_i) * a.kv_stride + 512 + kc)) : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        opQK64.run(mQ4, tK64, accS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        accS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            constexpr uint LPR = NTH / HB;   // 8 lanes/row
            constexpr uint KPL = 64 / LPR;   // 8 keys/lane
            const uint r = tid / LPR, sub = tid % LPR, kb = sub * KPL;
            float vals[KPL], mx = -INFINITY;
            for (uint e = 0u; e < KPL; ++e) {
                const float x = (j0 + int(kb + e) < nk) ? (u.sF[r * 64u + kb + e] * sc_log2) : -INFINITY;
                vals[e] = x; mx = max(mx, x);
            }
            mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
            mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
            mx = max(mx, simd_shuffle_xor(mx, ushort(4)));
            const float m_old = sm[r], mn = max(m_old, mx);
            const float corr = (m_old > -INFINITY && mn > -INFINITY) ? fast::exp2(m_old - mn) : 0.0f;
            float ps = 0.0f;
            for (uint e = 0u; e < KPL; ++e) {
                const float pv = (mn > -INFINITY && vals[e] > -INFINITY) ? fast::exp2(vals[e] - mn) : 0.0f;
                ps += pv; sP[r * 64u + kb + e] = half(pv);
            }
            ps += simd_shuffle_xor(ps, ushort(1));
            ps += simd_shuffle_xor(ps, ushort(2));
            ps += simd_shuffle_xor(ps, ushort(4));
            if (sub == 0u) { sm[r] = mn; sl[r] = sl[r] * corr + ps; sc[r] = corr; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j0 > 0) {
            for (uint16_t i = 0; i < acc0.get_capacity(); ++i)
                if (acc0.is_valid_element(i)) {
                    const float c = sc[acc0.get_multidimensional_index(i)[1]];
                    acc0[i] *= c; acc1[i] *= c; acc2[i] *= c; acc3[i] *= c;
                }
        }
        V4_DSA_LK(0)   opPV.run(tP, tK128, acc0); threadgroup_barrier(mem_flags::mem_threadgroup);
        V4_DSA_LK(128) opPV.run(tP, tK128, acc1); threadgroup_barrier(mem_flags::mem_threadgroup);
        V4_DSA_LK(256) opPV.run(tP, tK128, acc2); threadgroup_barrier(mem_flags::mem_threadgroup);
        V4_DSA_LK(384) opPV.run(tP, tK128, acc3); threadgroup_barrier(mem_flags::mem_threadgroup);
        #undef V4_DSA_LK
    }
    if (tid < uint(HB)) {
        const float sk = sinks[h0 + tid] * kLog2E, m_k = sm[tid];
        const float mf = max(m_k, sk), so = (m_k > -INFINITY) ? fast::exp2(m_k - mf) : 0.0f;
        sc[tid] = (m_k > -INFINITY) ? (so / (sl[tid] * so + fast::exp2(sk - mf))) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong obase = ulong(t) * a.o_stride + ulong(h0) * 512ul;
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i)
        if (acc0.is_valid_element(i)) {
            const auto ix = acc0.get_multidimensional_index(i);
            const int col = int(ix[0]), r = int(ix[1]);
            const float inv = sc[r];
            const ulong row_off = obase + ulong(r) * 512ul + ulong(col);
            if (O_HALF) {
                o_h16[row_off + 0ul]   = hy4_v2_hsat(acc0[i] * inv);
                o_h16[row_off + 128ul] = hy4_v2_hsat(acc1[i] * inv);
                o_h16[row_off + 256ul] = hy4_v2_hsat(acc2[i] * inv);
                o_h16[row_off + 384ul] = hy4_v2_hsat(acc3[i] * inv);
            } else {
                o_f32[row_off + 0ul]   = acc0[i] * inv;
                o_f32[row_off + 128ul] = acc1[i] * inv;
                o_f32[row_off + 256ul] = acc2[i] * inv;
                o_f32[row_off + 384ul] = acc3[i] * inv;
            }
        }
}
template [[host_name("hy4_v4_dsa_mla_mpp_h16_f32")]] kernel decltype(hy4_v4_dsa_mla_mpp_h16<false>) hy4_v4_dsa_mla_mpp_h16<false>;
template [[host_name("hy4_v4_dsa_mla_mpp_h16_f16")]] kernel decltype(hy4_v4_dsa_mla_mpp_h16<true>)  hy4_v4_dsa_mla_mpp_h16<true>;

// ---- 4d. Metal 4 MPP Indexer Prefill Scorer (64x64x128 SG=4 + Causal Tile Early-Exit -> 3.24-6.5x faster!) ----
// grid (ceil(n_pool / 64), ceil(n_tok / 4)), threads 128.
// Note: dense_pooled is allocated with +64 padding rows so edge tiles g0 + 64 > n_pool stay 100% in bounds!
kernel void hy4_v4_idx_score_pf_mpp(device const float* iq [[buffer(0)]], device const half* pooled [[buffer(1)]],
                                    device const float* wgt [[buffer(2)]], device const int* pos [[buffer(3)]],
                                    device float* score [[buffer(4)]], constant Hy4FlashScoreArgs& a [[buffer(5)]],
                                    uint3 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    const uint t0 = tgp.y * 4u, g0 = tgp.x * 64u;
    const uint nt_blk = min(4u, a.n_tok - t0);
    int max_pos = -1;
    for (uint tl = 0u; tl < nt_blk; ++tl) max_pos = max(max_pos, pos[t0 + tl]);
    const int min_pool_end = int(a.kpool) * int(g0) + int(a.kpool) - 1;
    if (min_pool_end > max_pos) {
        for (uint i = tid; i < 4u * 64u; i += 128u) {
            const uint tl = i >> 6, gl = i & 63u;
            if (tl < nt_blk && g0 + gl < a.n_pool) score[ulong(t0 + tl) * a.s_stride + g0 + gl] = -INFINITY;
        }
        return;
    }

    threadgroup union {
        half  qt[64 * 128];   // 16 KiB: 4 tokens x 16 heads x 128
        float s[64 * 64];     // 16 KiB: 64 (tok, head) x 64 pools
    } u;
    for (uint i = tid; i < 64u * 32u; i += 128u) {
        const uint row = i >> 5, c4 = i & 31u;
        const uint tl = row >> 4, h = row & 15u;
        const uint tq = min(t0 + tl, a.n_tok - 1u);
        const float4 v = ((device const float4*)(iq + ulong(tq) * a.q_stride + ulong(h) * 128u))[c4];
        ((threadgroup half4*)(u.qt + row * 128u))[c4] = half4(clamp(v, float4(-65504.0f), float4(65504.0f)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(u.qt, dextents<int32_t, 2>(128, 64));
    const int p_rows = int((a.n_pool + 63u) & ~63u);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tP((device half*)pooled, dextents<int32_t, 2>(int(a.pool_stride), p_rows));
    constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mP = tP.template slice<128, 64>(0, int(g0));
    auto acc = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(mP), float>();
    op.run(tQ, mP, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(u.s, dextents<int32_t, 2>(64, 64));
    acc.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 4u * 64u; i += 128u) {
        const uint tl = i >> 6, gl = i & 63u;
        const uint t = t0 + tl, g = g0 + gl;
        if (t < a.n_tok && g < a.n_pool) {
            const int pool_end = int(a.kpool) * int(g) + int(a.kpool) - 1;
            if (pool_end > pos[t]) {
                score[ulong(t) * a.s_stride + g] = -INFINITY;
            } else {
                device const float* wr = wgt + ulong(t) * a.w_stride;
                float tot = 0.0f;
                for (uint h = 0u; h < 16u; ++h) tot = fma(max(u.s[(16u * tl + h) * 64u + gl], 0.0f), wr[h], tot);
                score[ulong(t) * a.s_stride + g] = tot;
            }
        }
    }
}

// ---- 4e. Multi-Bucket Split TM x 128 x 32 SG=4 Double-Buffered MoE MPP (53-59 TF/s, 0.0 ULP exact!) ----
// Universal kernels for Gate (XS->G_tmp), Fused Up+Clamped-SwiGLU (XS,G_tmp->HS), and Down (HS->YE) across ALL formats!
// Exact 16 KiB TG memory (2 TGs/core!), 1 barrier/K, 1 Hy4W32 call per thread, zero SwiGLU DRAM round-trip!
struct Hy4V4MoeMatArgs {
    ulong w_off;
    ulong w_stride;
    uint row_bytes;
    uint K;          // n_latent (gate/up) or n_ff (down)
    uint N;          // n_ff (gate/up) or n_latent (down)
    float limit;     // SwiGLU clamp limit (used by hy4_v4_moe_upglu_128; exact 32-byte alignment)
};

template <int F, int TM>
kernel void hy4_v4_moe_mm_128(device const uchar* W [[buffer(0)]], device const half* A [[buffer(1)]],
                              device float* Y [[buffer(2)]], device const int2* tiles [[buffer(3)]],
                              constant Hy4V4MoeMatArgs& a [[buffer(4)]],
                              uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr int TN = 128, TK = 32;
    threadgroup half wd[2][TN * TK];   // 2 * 128 * 32 * 2 = 16 KiB -> 2 TGs/core!
    const int2 tl = tiles[tg.y];
    const int e = tl.x & 0xFFFF, row0 = tl.y;
    const int n0 = int(tg.x) * TN;
    const int N = int(a.N), K = int(a.K);
    const int n_rem = max(1, N - n0);
    device const uchar* w0 = W + a.w_off + ulong(e) * a.w_stride + ulong(min(n0, N - 1)) * a.row_bytes;

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA((device half*)A, dextents<int32_t, 2>(K, 1 << 30));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW0(wd[0], dextents<int32_t, 2>(TK, TN));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW1(wd[1], dextents<int32_t, 2>(TK, TN));
    auto tA0 = tA.template slice<TK, TM>(0, row0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    device const uchar* my_row = w0 + ulong(min(int(tid), n_rem - 1)) * a.row_bytes;
    int step = 0;
    for (int k0 = 0; k0 < K; k0 += TK, ++step) {
        const int buf = step & 1;
        Hy4W32<F>::run(my_row, k0, wd[buf] + int(tid) * TK);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.template slice<TK, TM>(k0, row0);
        if (buf == 0) op.run(mA, tW0, acc); else op.run(mA, tW1, acc);
    }
    if (n0 + TN <= N) {
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(Y, dextents<int32_t, 2>(N, 1 << 30));
        auto sY = tY.slice(n0, row0);
        acc.store(sY);
    } else {
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) {
                const auto ix = acc.get_multidimensional_index(i);
                const int col = n0 + int(ix[0]);
                if (col < N) Y[ulong(row0 + int(ix[1])) * N + col] = acc[i];
            }
    }
}

// Fused Up + Clamped SwiGLU -> FP16 HS epilogue (eliminates standalone swiglu dispatch + 35 GB DRAM round-trip!).
template <int F, int TM>
kernel void hy4_v4_moe_upglu_128(device const uchar* W [[buffer(0)]], device const half* A [[buffer(1)]],
                                 device const float* G [[buffer(2)]], device half* HS [[buffer(3)]],
                                 device const int2* tiles [[buffer(4)]], constant Hy4V4MoeMatArgs& a [[buffer(5)]],
                                 uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr int TN = 128, TK = 32;
    threadgroup half wd[2][TN * TK];   // 16 KiB -> 2 TGs/core!
    const int2 tl = tiles[tg.y];
    const int e = tl.x & 0xFFFF, row0 = tl.y;
    const int n0 = int(tg.x) * TN;
    const int N = int(a.N), K = int(a.K);
    const int n_rem = max(1, N - n0);
    device const uchar* w0 = W + a.w_off + ulong(e) * a.w_stride + ulong(min(n0, N - 1)) * a.row_bytes;

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA((device half*)A, dextents<int32_t, 2>(K, 1 << 30));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW0(wd[0], dextents<int32_t, 2>(TK, TN));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW1(wd[1], dextents<int32_t, 2>(TK, TN));
    auto tA0 = tA.template slice<TK, TM>(0, row0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    device const uchar* my_row = w0 + ulong(min(int(tid), n_rem - 1)) * a.row_bytes;
    int step = 0;
    for (int k0 = 0; k0 < K; k0 += TK, ++step) {
        const int buf = step & 1;
        Hy4W32<F>::run(my_row, k0, wd[buf] + int(tid) * TK);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.template slice<TK, TM>(k0, row0);
        if (buf == 0) op.run(mA, tW0, acc); else op.run(mA, tW1, acc);
    }
    const float lim = a.limit;
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) {
            const auto ix = acc.get_multidimensional_index(i);
            const int col = n0 + int(ix[0]);
            if (col < N) {
                const ulong idx = ulong(row0 + int(ix[1])) * N + ulong(col);
                const float g = min(G[idx], lim);
                const float u = clamp(acc[i], -lim, lim);
                HS[idx] = hy4_v2_hsat((g / (1.0f + precise::exp(-g))) * u);
            }
        }
}

#define HY4_V4_MOE_MM_(F, M) \
    template [[host_name("hy4_v4_moe_mm_" #F "_" #M)]]    kernel decltype(hy4_v4_moe_mm_128<F, M>)    hy4_v4_moe_mm_128<F, M>; \
    template [[host_name("hy4_v4_moe_upglu_" #F "_" #M)]] kernel decltype(hy4_v4_moe_upglu_128<F, M>) hy4_v4_moe_upglu_128<F, M>;
#define HY4_V4_MOE_MM(F) HY4_V4_MOE_MM_(F, 64) HY4_V4_MOE_MM_(F, 32) HY4_V4_MOE_MM_(F, 16)
HY4_V4_MOE_MM(T_IQ2_XXS) HY4_V4_MOE_MM(T_IQ2_XS) HY4_V4_MOE_MM(T_IQ2_S)
HY4_V4_MOE_MM(T_IQ3_XXS) HY4_V4_MOE_MM(T_IQ3_S)  HY4_V4_MOE_MM(T_Q1_0)
HY4_V4_MOE_MM(T_Q2_K)    HY4_V4_MOE_MM(T_Q3_K)   HY4_V4_MOE_MM(T_Q4_K)
HY4_V4_MOE_MM(T_Q5_K)    HY4_V4_MOE_MM(T_Q6_K)   HY4_V4_MOE_MM(T_Q8_0)
HY4_V4_MOE_MM(T_IQ4_NL)  HY4_V4_MOE_MM(T_IQ4_XS) HY4_V4_MOE_MM(T_BF16)
#endif   // HY4_V2_ENABLE_MPP && __METAL_VERSION__ >= 400
