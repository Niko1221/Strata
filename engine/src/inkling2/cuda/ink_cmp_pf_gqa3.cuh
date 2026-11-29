// engine/src/inkling2/cuda/ink_cmp_pf_gqa3.cuh - opt-in sm_80 GQA-shared prefill attention (STRATA_INK_CMP)
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// STRATA_INK_CMP: GQA-shared form of rtx5090::k_ink_flash_gqa_pf_sm120 (the same per-head arithmetic, bit-identical output).
// Grid (8 KV heads, M/64), 384 threads = 3 query heads x 4 warps; each K/V tile is loaded and converted once, by warps 0..3,
// for the 3 query heads. Dynamic shared memory: 3*64*128*2 + 2*BN*128*2 bytes.
#pragma once
#include <cstdlib>
namespace strata { namespace ink { namespace rtx5090 {
template <int BN = 64, bool BF16_IO = false>
__global__ void __launch_bounds__(384) k_ink_flash_gqa_pf_g3(
    const void* __restrict__ q_in,        // [M, 24, 128] F32 (BF16_IO=false) or FP16 (BF16_IO=true)
    const void* __restrict__ r_in,        // [M, 24, 16] F32 (BF16_IO=false) or FP16 (BF16_IO=true)
    const __half2* __restrict__ rel_proj_T, // [1024, 8] __half2 (32 KB, L1/L2 resident!)
    const float* __restrict__ sinks,      // [M, 24]
    const void* __restrict__ gate_in,     // [M, 24, 128] F32 or BF16 (nullable)
    InkKvVisitDesc kv,
    int slot0,
    int p0,
    int M,
    float* __restrict__ out,              // [M, 24, 128]
    float* __restrict__ d_amax_out = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int D  = kInkHeadDim;       // 128
    constexpr int NK8  = BN / 8;          // 4 (BN=32) or 8 (BN=64)
    constexpr int NK16 = BN / 16;         // 2 (BN=32) or 4 (BN=64)
    constexpr float kScale = 0.08838834764831845f;

    const int h      = blockIdx.x * 3 + (threadIdx.x >> 7);   // the 3 query heads of one KV head per CTA
    const int q_base = blockIdx.y * BM;
    if (q_base >= M || h >= kInkHeads) return;
    const int kh     = h / 3;             // 0..7 KV head

    const int tid   = threadIdx.x;        // 0..127
    const int warp  = tid >> 5;           // 0..3 (4 Q-tiles of 16 rows)
    const int lane  = tid & 31;           // 0..31
    const int g     = lane >> 2;          // 0..7
    const int tig   = lane & 3;           // 0..3

    const int qr0 = q_base + (warp & 3) * 16 + g;
    const int qr1 = qr0 + 8;
    const bool vq0 = (qr0 < M);
    const bool vq1 = (qr1 < M);
    const int qp0 = p0 + qr0;
    const int qp1 = p0 + qr1;

    extern __shared__ __align__(16) unsigned char g3_smem[];
    uint16_t (*s_q)[D] = reinterpret_cast<uint16_t (*)[D]>(g3_smem);
    uint16_t (&s_k)[BN][D] = *reinterpret_cast<uint16_t (*)[BN][D]>(g3_smem + (size_t)3 * BM * D * 2);
    uint16_t (&s_v)[BN][D] = *reinterpret_cast<uint16_t (*)[BN][D]>(g3_smem + (size_t)3 * BM * D * 2 + (size_t)BN * D * 2);

    auto swiz = [](int r, int c8) -> int { return (c8 ^ (r & 7)) * 8; };

    // 1. Load Q[64, 128] into XOR-swizzled FP16 s_q (each warp loads its 16 rows)
    for (int r = 0; r < 16; ++r) {
        const int sr = warp * 16 + r;
        const int qr = q_base + (warp & 3) * 16 + r;
        const int c8 = lane >> 1;   // 0..15 (8-half chunks)
        const int sub4 = lane & 1;  // 0..1 (4-half subchunk)
        uint32_t* dst = reinterpret_cast<uint32_t*>(&s_q[sr][swiz(sr, c8) + sub4 * 4]);
        if (qr < M) {
            if constexpr (BF16_IO) {
                const uint2 qh = *reinterpret_cast<const uint2*>(
                    reinterpret_cast<const __half*>(q_in) + ((size_t)qr * kInkHeads + h) * D + lane * 4);
                dst[0] = qh.x;
                dst[1] = qh.y;
            } else {
                const float4 qv = *reinterpret_cast<const float4*>(
                    reinterpret_cast<const float*>(q_in) + ((size_t)qr * kInkHeads + h) * D + lane * 4);
                dst[0] = pack_fp16x2_rn(qv.x, qv.y);
                dst[1] = pack_fp16x2_rn(qv.z, qv.w);
            }
        } else {
            dst[0] = 0u; dst[1] = 0u;
        }
    }

    __half2 r0_h2[8], r1_h2[8];
    if (vq0) {
        if constexpr (BF16_IO) {
            const uint4* rp = reinterpret_cast<const uint4*>(
                reinterpret_cast<const __half2*>(r_in) + ((size_t)qr0 * kInkHeads + h) * 8);
            const uint4 v0 = rp[0], v1 = rp[1];
            r0_h2[0] = *reinterpret_cast<const __half2*>(&v0.x); r0_h2[1] = *reinterpret_cast<const __half2*>(&v0.y);
            r0_h2[2] = *reinterpret_cast<const __half2*>(&v0.z); r0_h2[3] = *reinterpret_cast<const __half2*>(&v0.w);
            r0_h2[4] = *reinterpret_cast<const __half2*>(&v1.x); r0_h2[5] = *reinterpret_cast<const __half2*>(&v1.y);
            r0_h2[6] = *reinterpret_cast<const __half2*>(&v1.z); r0_h2[7] = *reinterpret_cast<const __half2*>(&v1.w);
        } else {
            const float4* rp = reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(r_in) + ((size_t)qr0 * kInkHeads + h) * kInkDRel);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 v = rp[j];
                r0_h2[2 * j + 0] = __floats2half2_rn(v.x, v.y);
                r0_h2[2 * j + 1] = __floats2half2_rn(v.z, v.w);
            }
        }
    }
    if (vq1) {
        if constexpr (BF16_IO) {
            const uint4* rp = reinterpret_cast<const uint4*>(
                reinterpret_cast<const __half2*>(r_in) + ((size_t)qr1 * kInkHeads + h) * 8);
            const uint4 v0 = rp[0], v1 = rp[1];
            r1_h2[0] = *reinterpret_cast<const __half2*>(&v0.x); r1_h2[1] = *reinterpret_cast<const __half2*>(&v0.y);
            r1_h2[2] = *reinterpret_cast<const __half2*>(&v0.z); r1_h2[3] = *reinterpret_cast<const __half2*>(&v0.w);
            r1_h2[4] = *reinterpret_cast<const __half2*>(&v1.x); r1_h2[5] = *reinterpret_cast<const __half2*>(&v1.y);
            r1_h2[6] = *reinterpret_cast<const __half2*>(&v1.z); r1_h2[7] = *reinterpret_cast<const __half2*>(&v1.w);
        } else {
            const float4* rp = reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(r_in) + ((size_t)qr1 * kInkHeads + h) * kInkDRel);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 v = rp[j];
                r1_h2[2 * j + 0] = __floats2half2_rn(v.x, v.y);
                r1_h2[2 * j + 1] = __floats2half2_rn(v.z, v.w);
            }
        }
    }

    float m_row0 = vq0 ? sinks[(size_t)qr0 * kInkHeads + h] : -1e30f;
    float m_row1 = vq1 ? sinks[(size_t)qr1 * kInkHeads + h] : -1e30f;
    float l_row0 = 1.0f;
    float l_row1 = 1.0f;
    uint32_t acc_o[16][2];
#pragma unroll
    for (int jd = 0; jd < 16; ++jd) {
        acc_o[jd][0] = 0u;
        acc_o[jd][1] = 0u;
    }

    const int q_end = min(M, q_base + BM);
    const bool is_swa = kv.is_swa;
    const int k_beg = is_swa ? max(0, p0 + q_base - kInkSwaWin + 1) : 0;
    const int k_end = is_swa ? (p0 + q_end) : min(p0 + q_end, kv.cap_pos);
    const bool fast_fp16 = (kv.kv_fmt == 0 && kv.host_cap == 0);
    // FP8 E4M3 KV in VRAM (global and SWA visits): the K / V tile of the next step is read with 16-byte loads into registers while the scores of the
    // current one are computed, then converted the same way as the generic loader (e4m3 -> f32, x scale, round to FP16): bit-identical, 2.5x faster at 128K
#ifdef STRATA_PF_FP8_LEGACY   // test builds only: the old generic loader, to prove the new one bit-identical
    const bool fast_fp8 = false;
#else
    const bool fast_fp8 = (kv.kv_fmt == 1 && kv.host_cap == 0);
#endif
    const size_t kv_slot_base = (size_t)slot0 * kv.cap_pos;

    const int ld_r0 = tid >> 4;   // 0..7
    const int ld_c8 = tid & 15;   // 0..15

    auto load_kv_tile_async = [&](uint16_t (&s_dst)[BN][D], const __half* g_ptr, int kt, int n_k) {
        if (tid >= 128) return;
        if (fast_fp16) {
#pragma unroll
            for (int rep = 0; rep < NK8; ++rep) {
                const int ki = rep * 8 + ld_r0;
                uint16_t* dptr = &s_dst[ki][swiz(ki, ld_c8)];
                if (ki < n_k) {
                    const int kp = kt + ki;
                    const int p_idx = is_swa ? (kp % kv.cap_pos) : kp;
                    const __half* sp = g_ptr + ((kv_slot_base + p_idx) * kInkKVHeads + kh) * D + ld_c8 * 8;
                    fa_cp16_async(dptr, sp);
                } else {
                    *reinterpret_cast<uint4*>(dptr) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            fa_cp_commit();
        }
    };

    auto load_kv_tile_gen = [&](uint16_t (&s_dst)[BN][D], bool is_k, int kt, int n_k) {
        if (tid >= 128) return;
        const int d4 = lane;
        const int c8 = lane >> 1;
        const int sub4 = lane & 1;
        for (int ki = warp; ki < BN; ki += 4) {
            uint32_t* dptr = reinterpret_cast<uint32_t*>(&s_dst[ki][swiz(ki, c8) + sub4 * 4]);
            if (ki < n_k) {
                const int kp = kt + ki;
                const int p_idx = is_swa ? (kp % kv.cap_pos) : kp;
                const bool use_host = (!is_swa && kv.host_cap > 0 && p_idx >= kv.dev_cap);
                const int stride = use_host ? kv.host_cap : (kv.host_cap > 0 ? kv.dev_cap : kv.cap_pos);
                const int pos_l  = use_host ? (p_idx - kv.dev_cap) : p_idx;
                const size_t hbase = ((size_t)slot0 * stride + pos_l) * kInkKVHeads + kh;
                const size_t base  = hbase * D + (size_t)d4 * 4;
                if (kv.kv_fmt == 0) {
                    const __half* p = is_k ? (use_host ? kv.h_k_f16 : kv.k_f16) : (use_host ? kv.h_v_f16 : kv.v_f16);
                    const uint2 h2 = *reinterpret_cast<const uint2*>(p + base);
                    dptr[0] = h2.x; dptr[1] = h2.y;
                } else if (kv.kv_fmt == 1) {
                    const uint8_t* p = is_k ? (use_host ? kv.h_k_f8 : kv.k_f8) : (use_host ? kv.h_v_f8 : kv.v_f8);
                    const float sc = (is_k ? (use_host ? kv.h_k_sc : kv.k_sc) : (use_host ? kv.h_v_sc : kv.v_sc))[hbase];
                    const uint32_t u = *reinterpret_cast<const uint32_t*>(p + base);
                    const float2 f0 = e4m3x2_to_f32x2_cmp((uint16_t)(u & 0xFFFFu));
                    const float2 f1 = e4m3x2_to_f32x2_cmp((uint16_t)(u >> 16));
                    dptr[0] = pack_fp16x2_rn(f0.x * sc, f0.y * sc);
                    dptr[1] = pack_fp16x2_rn(f1.x * sc, f1.y * sc);
                } else if (kv.kv_fmt == 2 || is_k) {
                    const uint8_t* p = is_k ? (use_host ? kv.h_k_f8 : kv.k_f8) : (use_host ? kv.h_v_f8 : kv.v_f8);
                    const float sc = (is_k ? (use_host ? kv.h_k_sc : kv.k_sc) : (use_host ? kv.h_v_sc : kv.v_sc))[hbase];
                    const uint32_t u = *reinterpret_cast<const uint32_t*>(p + base);
                    dptr[0] = pack_fp16x2_rn((float)(int8_t)(u & 0xFFu) * sc, (float)(int8_t)((u >> 8) & 0xFFu) * sc);
                    dptr[1] = pack_fp16x2_rn((float)(int8_t)((u >> 16) & 0xFFu) * sc, (float)(int8_t)(u >> 24) * sc);
                } else {
                    const uint8_t* p = use_host ? kv.h_v_f8 : kv.v_f8;
                    const float sc = (use_host ? kv.h_v_sc : kv.v_sc)[hbase];
                    const uint16_t vp = *reinterpret_cast<const uint16_t*>(p + hbase * (D / 2) + (size_t)d4 * 2);
                    dptr[0] = pack_fp16x2_rn((float)((int)(vp & 0xFu) - 8) * sc, (float)((int)((vp >> 4) & 0xFu) - 8) * sc);
                    dptr[1] = pack_fp16x2_rn((float)((int)((vp >> 8) & 0xFu) - 8) * sc, (float)((int)((vp >> 12) & 0xFu) - 8) * sc);
                }
            } else {
                dptr[0] = 0u; dptr[1] = 0u;
            }
        }
    };

    constexpr int NP8 = BN / 16;   // 16-byte pieces per thread and tile: 8 threads per 128-byte row, 16 rows per pass
    uint4 raw_k8[NP8], raw_v8[NP8];
    float sc_k8[NP8], sc_v8[NP8];
    auto fp8_issue = [&](uint4 (&rr)[NP8], float (&rs)[NP8], bool is_k, int kt, int n_k) {
        if (tid >= 128) return;
        const int piece = tid & 7;
#pragma unroll
        for (int ps = 0; ps < NP8; ++ps) {
            const int ki = ps * 16 + (tid >> 3);
            rr[ps] = make_uint4(0u, 0u, 0u, 0u);
            rs[ps] = 0.0f;
            if (ki < n_k) {
                const int kp = kt + ki;
                const int p_idx = is_swa ? (kp % kv.cap_pos) : kp;
                const size_t hbase = (kv_slot_base + p_idx) * kInkKVHeads + kh;
                rr[ps] = __ldcs(reinterpret_cast<const uint4*>((is_k ? kv.k_f8 : kv.v_f8) + hbase * D) + piece);
                rs[ps] = __ldg((is_k ? kv.k_sc : kv.v_sc) + hbase);
            }
        }
    };
    auto fp8_store = [&](uint16_t (&s_dst)[BN][D], const uint4 (&rr)[NP8], const float (&rs)[NP8]) {
        if (tid >= 128) return;
        const int piece = tid & 7;
#pragma unroll
        for (int ps = 0; ps < NP8; ++ps) {
            const int ki = ps * 16 + (tid >> 3);
            const float sc = rs[ps];
            const uint32_t u[4] = {rr[ps].x, rr[ps].y, rr[ps].z, rr[ps].w};
            uint32_t w[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f0 = e4m3x2_to_f32x2_cmp((uint16_t)(u[i] & 0xFFFFu));
                const float2 f1 = e4m3x2_to_f32x2_cmp((uint16_t)(u[i] >> 16));
                w[2 * i] = pack_fp16x2_rn(f0.x * sc, f0.y * sc);
                w[2 * i + 1] = pack_fp16x2_rn(f1.x * sc, f1.y * sc);
            }
            *reinterpret_cast<uint4*>(&s_dst[ki][swiz(ki, 2 * piece)]) = make_uint4(w[0], w[1], w[2], w[3]);
            *reinterpret_cast<uint4*>(&s_dst[ki][swiz(ki, 2 * piece + 1)]) = make_uint4(w[4], w[5], w[6], w[7]);
        }
    };

    if (k_beg < k_end) {
        const int n_k0 = min(BN, k_end - k_beg);
        if (fast_fp16) load_kv_tile_async(s_k, kv.k_f16, k_beg, n_k0);
        else if (fast_fp8) { fp8_issue(raw_k8, sc_k8, true, k_beg, n_k0); fp8_store(s_k, raw_k8, sc_k8); }
        else           load_kv_tile_gen(s_k, true, k_beg, n_k0);
    }

    for (int kt = k_beg; kt < k_end; kt += BN) {
        const int n_k = min(BN, k_end - kt);
        if (fast_fp16) fa_cp_wait0();
        __syncthreads();

        if (fast_fp16) load_kv_tile_async(s_v, kv.v_f16, kt, n_k);
        else if (fast_fp8) {
            fp8_issue(raw_v8, sc_v8, false, kt, n_k);
            if (kt + BN < k_end) fp8_issue(raw_k8, sc_k8, true, kt + BN, min(BN, k_end - (kt + BN)));
        }

        // 2. S[16, BN] = Q[16, 128] @ K[BN, 128]^T via ldmatrix.x4 + 419 TFLOPS FP16-Acc TC!
        uint32_t s_h2[NK8][2];
#pragma unroll
        for (int kn = 0; kn < NK8; ++kn) { s_h2[kn][0] = 0u; s_h2[kn][1] = 0u; }
        const int q_ld_r = warp * 16 + (lane & 15);
        const int q_ld_c = (lane >> 4) & 1;
        const int k_ld_r_in = ((lane >> 4) * 8) + (lane & 7);
        const int k_ld_c_in = (lane >> 3) & 1;
#pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            uint32_t a[4];
            ldmatrix_x4(a, &s_q[q_ld_r][swiz(q_ld_r, kd * 2 + q_ld_c)]);
#pragma unroll
            for (int k2 = 0; k2 < NK16; ++k2) {
                uint32_t b[4];
                const int kr = k2 * 16 + k_ld_r_in;
                ldmatrix_x4(b, &s_k[kr][swiz(kr, kd * 2 + k_ld_c_in)]);
                mma_fp16_acc16_m16n8k16(s_h2[2 * k2 + 0], a[0], a[1], a[2], a[3], b[0], b[1]);
                mma_fp16_acc16_m16n8k16(s_h2[2 * k2 + 1], a[0], a[1], a[2], a[3], b[2], b[3]);
            }
        }
        float s_reg[NK8][4];
#pragma unroll
        for (int kn = 0; kn < NK8; ++kn) {
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[kn][0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&s_h2[kn][1]));
            s_reg[kn][0] = f0.x; s_reg[kn][1] = f0.y;
            s_reg[kn][2] = f1.x; s_reg[kn][3] = f1.y;
        }

        // 3. RelPos + Mask + Online Softmax + Pack P -> FP16 rp[NK16][4]
        const bool all_far = (!is_swa && n_k == BN && (p0 + q_base - (kt + BN - 1)) >= kInkRelExtent);
        float tm0 = -1e30f, tm1 = -1e30f;
        if (all_far) {
#pragma unroll
            for (int kn = 0; kn < NK8; ++kn) {
                if (vq0) {
                    const float va = s_reg[kn][0] * kScale;
                    const float vb = s_reg[kn][1] * kScale;
                    s_reg[kn][0] = va; s_reg[kn][1] = vb;
                    tm0 = fmaxf(tm0, fmaxf(va, vb));
                } else { s_reg[kn][0] = -1e30f; s_reg[kn][1] = -1e30f; }
                if (vq1) {
                    const float va = s_reg[kn][2] * kScale;
                    const float vb = s_reg[kn][3] * kScale;
                    s_reg[kn][2] = va; s_reg[kn][3] = vb;
                    tm1 = fmaxf(tm1, fmaxf(va, vb));
                } else { s_reg[kn][2] = -1e30f; s_reg[kn][3] = -1e30f; }
            }
        } else {
#pragma unroll
            for (int kn = 0; kn < NK8; ++kn) {
                const int ki0 = kn * 8 + 2 * tig;
                const int kp_a = kt + ki0;
                const int kp_b = kp_a + 1;
                const bool in_a = (ki0 < n_k);
                const bool in_b = (ki0 + 1 < n_k);
                if (vq0) {
                    const int da = qp0 - kp_a, db = qp0 - kp_b;
                    const bool oka = in_a && (da >= 0) && (!is_swa || da < kInkSwaWin);
                    const bool okb = in_b && (db >= 0) && (!is_swa || db < kInkSwaWin);
                    const float va = oka ? (s_reg[kn][0] * kScale + rel_dot16_h2(r0_h2, rel_proj_T, da)) : -1e30f;
                    const float vb = okb ? (s_reg[kn][1] * kScale + rel_dot16_h2(r0_h2, rel_proj_T, db)) : -1e30f;
                    s_reg[kn][0] = va; s_reg[kn][1] = vb;
                    tm0 = fmaxf(tm0, fmaxf(va, vb));
                } else { s_reg[kn][0] = -1e30f; s_reg[kn][1] = -1e30f; }
                if (vq1) {
                    const int da = qp1 - kp_a, db = qp1 - kp_b;
                    const bool oka = in_a && (da >= 0) && (!is_swa || da < kInkSwaWin);
                    const bool okb = in_b && (db >= 0) && (!is_swa || db < kInkSwaWin);
                    const float va = oka ? (s_reg[kn][2] * kScale + rel_dot16_h2(r1_h2, rel_proj_T, da)) : -1e30f;
                    const float vb = okb ? (s_reg[kn][3] * kScale + rel_dot16_h2(r1_h2, rel_proj_T, db)) : -1e30f;
                    s_reg[kn][2] = va; s_reg[kn][3] = vb;
                    tm1 = fmaxf(tm1, fmaxf(va, vb));
                } else { s_reg[kn][2] = -1e30f; s_reg[kn][3] = -1e30f; }
            }
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));

        const float mn0 = fmaxf(m_row0, tm0);
        const float mn1 = fmaxf(m_row1, tm1);
        const float al0 = (m_row0 > -1e29f) ? __expf(m_row0 - mn0) : 0.0f;
        const float al1 = (m_row1 > -1e29f) ? __expf(m_row1 - mn1) : 0.0f;
        l_row0 *= al0;
        l_row1 *= al1;
        const __half2 h_al0 = __float2half2_rn(al0);
        const __half2 h_al1 = __float2half2_rn(al1);
#pragma unroll
        for (int jd = 0; jd < 16; ++jd) {
            __half2 o0 = __hmul2(*reinterpret_cast<const __half2*>(&acc_o[jd][0]), h_al0);
            __half2 o1 = __hmul2(*reinterpret_cast<const __half2*>(&acc_o[jd][1]), h_al1);
            acc_o[jd][0] = *reinterpret_cast<const uint32_t*>(&o0);
            acc_o[jd][1] = *reinterpret_cast<const uint32_t*>(&o1);
        }
        m_row0 = mn0;
        m_row1 = mn1;

        float tl0 = 0.0f, tl1 = 0.0f;
        uint32_t rp[NK16][4];
#pragma unroll
        for (int kk = 0; kk < NK16; ++kk) {
            const float p00 = (s_reg[2 * kk + 0][0] > -1e29f) ? __expf(s_reg[2 * kk + 0][0] - mn0) : 0.0f;
            const float p01 = (s_reg[2 * kk + 0][1] > -1e29f) ? __expf(s_reg[2 * kk + 0][1] - mn0) : 0.0f;
            const float p02 = (s_reg[2 * kk + 1][0] > -1e29f) ? __expf(s_reg[2 * kk + 1][0] - mn0) : 0.0f;
            const float p03 = (s_reg[2 * kk + 1][1] > -1e29f) ? __expf(s_reg[2 * kk + 1][1] - mn0) : 0.0f;
            tl0 += (p00 + p01) + (p02 + p03);

            const float p10 = (s_reg[2 * kk + 0][2] > -1e29f) ? __expf(s_reg[2 * kk + 0][2] - mn1) : 0.0f;
            const float p11 = (s_reg[2 * kk + 0][3] > -1e29f) ? __expf(s_reg[2 * kk + 0][3] - mn1) : 0.0f;
            const float p12 = (s_reg[2 * kk + 1][2] > -1e29f) ? __expf(s_reg[2 * kk + 1][2] - mn1) : 0.0f;
            const float p13 = (s_reg[2 * kk + 1][3] > -1e29f) ? __expf(s_reg[2 * kk + 1][3] - mn1) : 0.0f;
            tl1 += (p10 + p11) + (p12 + p13);

            rp[kk][0] = pack_fp16x2_rn(p00, p01);
            rp[kk][1] = pack_fp16x2_rn(p10, p11);
            rp[kk][2] = pack_fp16x2_rn(p02, p03);
            rp[kk][3] = pack_fp16x2_rn(p12, p13);
        }
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1);
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
        l_row0 += tl0;
        l_row1 += tl1;

        if (fast_fp16) fa_cp_wait0();
        else if (fast_fp8) fp8_store(s_v, raw_v8, sc_v8);
        else           load_kv_tile_gen(s_v, false, kt, n_k);
        __syncthreads();

        if (kt + BN < k_end) {
            const int n_kn = min(BN, k_end - (kt + BN));
            if (fast_fp16) load_kv_tile_async(s_k, kv.k_f16, kt + BN, n_kn);
            else if (fast_fp8) fp8_store(s_k, raw_k8, sc_k8);
            else           load_kv_tile_gen(s_k, true, kt + BN, n_kn);
        }

        // 4. acc_o[16, 128] += P[16, BN] @ V[BN, 128] via hardware ldmatrix.x4.trans + 419 TFLOPS FP16-Acc TC!
        const int v_ld_r_in = lane & 15;
        const int v_ld_c_in = (lane >> 4) & 1;
#pragma unroll
        for (int kk = 0; kk < NK16; ++kk) {
            const uint32_t a0 = rp[kk][0], a1 = rp[kk][1], a2 = rp[kk][2], a3 = rp[kk][3];
            const int vr = kk * 16 + v_ld_r_in;
#pragma unroll
            for (int j2 = 0; j2 < 8; ++j2) {
                uint32_t v[4];
                ldmatrix_x4_trans(v, &s_v[vr][swiz(vr, j2 * 2 + v_ld_c_in)]);
                mma_fp16_acc16_m16n8k16(acc_o[2 * j2 + 0], a0, a1, a2, a3, v[0], v[1]);
                mma_fp16_acc16_m16n8k16(acc_o[2 * j2 + 1], a0, a1, a2, a3, v[2], v[3]);
            }
        }
    }

    // 5. Epilogue: divide by l_row + fused sigmoid(gate_attn) + store + optional fused d_amax_out!
    const float inv0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    const float inv1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    float mx = 0.0f;
    if (vq0) {
        const size_t ob = ((size_t)qr0 * kInkHeads + h) * D;
#pragma unroll
        for (int jd = 0; jd < 16; ++jd) {
            const int c0 = jd * 8 + 2 * tig;
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&acc_o[jd][0]));
            float v0 = f.x * inv0;
            float v1 = f.y * inv0;
            if (gate_in) {
                if constexpr (BF16_IO) {
                    const uint32_t g2 = *reinterpret_cast<const uint32_t*>(
                        reinterpret_cast<const __nv_bfloat16*>(gate_in) + ob + c0);
                    const float2 gf = bf16x2_to_f32x2(g2);
                    v0 *= 1.0f / (1.0f + __expf(-gf.x));
                    v1 *= 1.0f / (1.0f + __expf(-gf.y));
                } else {
                    const float* gf = reinterpret_cast<const float*>(gate_in) + ob + c0;
                    v0 *= 1.0f / (1.0f + __expf(-gf[0]));
                    v1 *= 1.0f / (1.0f + __expf(-gf[1]));
                }
            }
            out[ob + c0]     = v0;
            out[ob + c0 + 1] = v1;
            if (d_amax_out) mx = fmaxf(mx, fmaxf(fabsf(v0), fabsf(v1)));
        }
    }
    if (vq1) {
        const size_t ob = ((size_t)qr1 * kInkHeads + h) * D;
#pragma unroll
        for (int jd = 0; jd < 16; ++jd) {
            const int c0 = jd * 8 + 2 * tig;
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&acc_o[jd][1]));
            float v0 = f.x * inv1;
            float v1 = f.y * inv1;
            if (gate_in) {
                if constexpr (BF16_IO) {
                    const uint32_t g2 = *reinterpret_cast<const uint32_t*>(
                        reinterpret_cast<const __nv_bfloat16*>(gate_in) + ob + c0);
                    const float2 gf = bf16x2_to_f32x2(g2);
                    v0 *= 1.0f / (1.0f + __expf(-gf.x));
                    v1 *= 1.0f / (1.0f + __expf(-gf.y));
                } else {
                    const float* gf = reinterpret_cast<const float*>(gate_in) + ob + c0;
                    v0 *= 1.0f / (1.0f + __expf(-gf[0]));
                    v1 *= 1.0f / (1.0f + __expf(-gf[1]));
                }
            }
            out[ob + c0]     = v0;
            out[ob + c0 + 1] = v1;
            if (d_amax_out) mx = fmaxf(mx, fmaxf(fabsf(v0), fabsf(v1)));
        }
    }
    if (d_amax_out) {
        mx = warp_max(mx);
        if (lane == 0) atomicMax(reinterpret_cast<uint32_t*>(d_amax_out), __float_as_uint(mx));
    }
#else
    (void)q_in; (void)r_in; (void)rel_proj_T; (void)sinks; (void)gate_in; (void)kv; (void)slot0; (void)p0; (void)M; (void)out; (void)d_amax_out;
#endif
}

template <int BN> constexpr size_t pf_g3_smem() { return (size_t)3 * 64 * 128 * 2 + (size_t)2 * BN * 128 * 2; }
template <int BN, bool BF16_IO> inline void pf_g3_prepare() {
    static bool done = false;
    if (!done) { cudaFuncSetAttribute(k_ink_flash_gqa_pf_g3<BN, BF16_IO>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)pf_g3_smem<BN>()); done = true; }
}
}}}
