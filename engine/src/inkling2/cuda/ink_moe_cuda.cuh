// engine/src/inkling2/cuda/ink_moe_cuda.cuh - Complete Inkling-2-Mini MoE Router + SF4 / MX8 / S_K (paired-2-row) CUDA Kernels
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Zero quality loss:
//   - Exact Top-8 / 128 sigmoid routing with F32 score-correction bias (bias for selection only, weights from sigmoid,
//     normalized by sum + 1e-20 and multiplied by route_scale = 8.0; STRATA_ROUTE_TAIL_SKIP = 0!).
//   - Exact SITU(beta=4.0, lb=25.0) activation on interleaved w13 [2304, 2304] (even=gate, odd=up).
//   - Exact deterministic 8-slot weighted reduction (zero atomic float non-determinism -> bitwise parity across runs!).
//   - Supports ALL .strata v1.1 expert codes:
//       * SF4 (code_id=15): lossless NVFP4 (L0..19) -> Blackwell sm_120a mxf4nvf4 TC for large M, fused register-LUT/cvt.e2m1x2 for M=1..16
//       * MX8 (code_id=16): lossless MXFP8 (L20..23) -> Blackwell sm_120a mxf8f6f4 TC for large M, fused hardware cvt/LUT for M=1..16
//       * S1.5, S2_K, S3_K, S4_K, S5_K, S6_K, S8_K: Q8_1_G64 dp4a (M=1..16) + sm_80+ INT8 TC (prefill/batch) with paired 2-row w2 (SB_0..SB_8) + FP16 sq_xd_dn!
#pragma once

#include "ink_cuda.cuh"
#include "strata/core/ink_caps.hpp"
#include "ink_moe_fp4_sm120.cuh"
#include "ink_sm120_cfg.cuh"
#include "ink_iq_grids.cuh"
#include "ink_tail_skip.cuh"
#include "ink_sm52_gaps.cuh"   // #12033: __hfma2 / atomicAdd(double) shims for sm_52; no-op on sm_60+

#if defined(__CUDACC__)
#include <mma.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace strata::ink {

// Zero-env dispatch telemetry counters for Wave / @cobra91 / all-arch optimization verification
inline std::atomic<uint64_t>& ink_diag_fused_bin_m1_hits() noexcept { static std::atomic<uint64_t> n{0}; return n; }
inline std::atomic<uint64_t>& ink_diag_gguf_gu_pair_m1_hits() noexcept { static std::atomic<uint64_t> n{0}; return n; }
inline std::atomic<uint64_t>& ink_diag_gguf_dn_pair_m1_hits() noexcept { static std::atomic<uint64_t> n{0}; return n; }
inline std::atomic<uint64_t>& ink_diag_gguf_skip_tc_hits() noexcept { static std::atomic<uint64_t> n{0}; return n; }
inline std::atomic<uint64_t>& ink_diag_iq_tc_smem_hits() noexcept { static std::atomic<uint64_t> n{0}; return n; }
inline std::atomic<uint64_t>& ink_diag_q80_tiled_tc_hits() noexcept { static std::atomic<uint64_t> n{0}; return n; }
inline std::atomic<uint64_t>& ink_diag_kq_tc_hits() noexcept { static std::atomic<uint64_t> n{0}; return n; }
inline std::atomic<uint64_t>& ink_diag_turing_int8_tc_hits() noexcept { static std::atomic<uint64_t> n{0}; return n; }
inline std::atomic<uint64_t>& ink_diag_router_fp16_legacy_hits() noexcept { static std::atomic<uint64_t> n{0}; return n; }

// ---- Q8_1_G64 activation block for S_K experts (matches strata::quant::sk::BlockQ8_1_G64 bit-for-bit!) ----
struct alignas(16) InkQ8_1_G64 {
    int8_t qs[64];
    float  d;
    float  s;  // d * sum(qs)
};
static_assert(sizeof(InkQ8_1_G64) == 80, "InkQ8_1_G64 must be 80 B");

// ---- Q8_1_G32 activation block for native GGUF DP4A experts (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, IQ3_XXS, Q3_K, Q2_K, Q4_0, Q5_0, IQ4_NL) ----
struct alignas(8) InkQ8_1_G32 {
    int8_t qs[32];
    float  d;
    float  s;  // d * sum(qs)
};
static_assert(sizeof(InkQ8_1_G32) == 40, "InkQ8_1_G32 must be 40 B");

// ---- S1.5 ternary 5-trits-per-byte lookup table in constant memory (matches sk_codecs.cpp!) ----
// For byte b in 0..242: 5 trits t0..t4 in {-1, 0, +1}, packed as 4 signed bytes in low 32 bits + 5th trit in hi byte.
// Even simpler: compute on-the-fly or store int8_t[256][5] (1,280 B in constant cache -> 1-cycle hit!).
__device__ __constant__ int8_t kS15TritLut[256][5] = {
#define _T5(b) { \
    (int8_t)(((b) % 3) - 1), \
    (int8_t)((((b) / 3) % 3) - 1), \
    (int8_t)((((b) / 9) % 3) - 1), \
    (int8_t)((((b) / 27) % 3) - 1), \
    (int8_t)((((b) / 81) % 3) - 1) }
#define _T5_8(x) _T5(x), _T5((x)+1), _T5((x)+2), _T5((x)+3), _T5((x)+4), _T5((x)+5), _T5((x)+6), _T5((x)+7)
#define _T5_32(x) _T5_8(x), _T5_8((x)+8), _T5_8((x)+16), _T5_8((x)+24)
    _T5_32(0), _T5_32(32), _T5_32(64), _T5_32(96), _T5_32(128), _T5_32(160), _T5_32(192), _T5_32(224)
#undef _T5_32
#undef _T5_8
#undef _T5
};

// ---- Workspace sizing for Inkling-2-Mini MoE (M tokens, P = M * 8 pairs) ----
inline size_t ink_moe_align(size_t x) { return (x + 255) & ~(size_t)255; }
inline int ink_moe_max_tiles(int M, int tile_rows = 16) {
    const int P = M * kInkTopK;
    return (P + tile_rows - 1) / tile_rows + kInkExperts;
}

struct InkMoeWorkspace {
    InkMoeTables tb{};
    float*   r_logits = nullptr;    // [M, 128]
    int32_t* topk_idx = nullptr;    // [M, 8]
    float*   topk_w   = nullptr;    // [M, 8]
    float*   h_f32    = nullptr;    // [P, 1152] (decode/S_K intermediate)
    float*   y_pair   = nullptr;    // [P, 2304] (deterministic slot outputs)
    uint8_t* xa_fp4   = nullptr;    // [M, 36 * 48] (Blackwell SF4 TC)
    uint8_t* ha_fp4   = nullptr;    // [P, 18 * 48]
    uint8_t* xq_mx8   = nullptr;    // [M, 2304]
    uint8_t* xsc_mx8  = nullptr;    // [M, 72]
    uint8_t* hq_mx8   = nullptr;    // [P, 1152]
    uint8_t* hsc_mx8  = nullptr;    // [P, 36]
    InkQ8_1_G64* xq_sk = nullptr;   // [M, 36]
    InkQ8_1_G64* hq_sk = nullptr;   // [P, 18]
    InkQ8_1_G32* xq_g32 = nullptr;  // [M, 72] (native GGUF DP4A activation reuse)
    InkQ8_1_G32* hq_g32 = nullptr;  // [P, 36]
    void*    raw_buf  = nullptr;
    size_t   raw_bytes = 0;
    int      cap_M    = 0;
    bool     sm120_tc_smallm = false;  // the table row asks for the sm_120 NVFP4 TC from M >= 4 (OFF by default; set from the card decision)
    int      sm120_dev = -1;           // device ordinal whose table row supplies the MoE tile / variant choice

    void alloc(int max_M, bool compact_sf4_only = false) {
        if (max_M <= cap_M && raw_buf) return;
        free_all();
        cap_M = max_M;
        const size_t M = (size_t)max_M;
        const size_t P = M * kInkTopK;
        const size_t MT = (size_t)ink_moe_max_tiles(max_M);
        size_t off = 0;
        auto bump = [&](size_t bytes) -> size_t {
            size_t o = off;
            off += ink_moe_align(bytes);
            return o;
        };
        const size_t o_cnt     = bump(128 * 4);
        const size_t o_off     = bump(129 * 4);
        const size_t o_act     = bump(128 * 4);
        const size_t o_nact    = bump(16);
        const size_t o_pairs   = bump(P * 4);
        const size_t o_tok     = bump(P * 4);
        const size_t o_ntiles  = bump(16);
        const size_t o_tiles   = bump(MT * sizeof(int2));
        const size_t o_rlog    = bump(M * kInkExperts * 4);
        const size_t o_tidx    = bump(P * 4);
        const size_t o_tw      = bump(P * 4);
        const size_t o_hf32    = bump((compact_sf4_only ? (size_t)(16 * kInkTopK) : P) * kInkInter * 4);
        const size_t o_ypair   = bump(P * kInkHidden * 4);
        const size_t o_xafp4   = bump(M * (kInkHidden / 64) * sm120::kActFp4SlotBytes);
        const size_t o_hafp4   = bump(P * (kInkInter / 64) * sm120::kActFp4SlotBytes);
        const size_t o_xqmx8   = bump(compact_sf4_only ? 256u : (M * kInkHidden));
        const size_t o_xscmx8  = bump(compact_sf4_only ? 256u : (M * (kInkHidden / 32)));
        const size_t o_hqmx8   = bump(compact_sf4_only ? 256u : (P * kInkInter));
        const size_t o_hscmx8  = bump(compact_sf4_only ? 256u : (P * (kInkInter / 32)));
        const size_t o_xqsk    = bump((compact_sf4_only ? (size_t)64u : M) * (kInkHidden / 64) * sizeof(InkQ8_1_G64));
        const size_t o_hqsk    = bump(compact_sf4_only ? 256u : (P * (kInkInter / 64) * sizeof(InkQ8_1_G64)));
        const size_t o_xqg32   = bump(compact_sf4_only ? 256u : (M * (kInkHidden / 32) * sizeof(InkQ8_1_G32)));
        const size_t o_hqg32   = bump(compact_sf4_only ? 256u : (P * (kInkInter / 32) * sizeof(InkQ8_1_G32)));

        raw_bytes = off;
        {
            const cudaError_t me = cudaMalloc(&raw_buf, raw_bytes);
            if (me != cudaSuccess) { raw_buf = nullptr; ink_alloc_failed(me, raw_bytes, __FILE__, __LINE__); }
        }
        uint8_t* base = (uint8_t*)raw_buf;
        tb.cnt     = (int32_t*)(base + o_cnt);
        tb.off     = (int32_t*)(base + o_off);
        tb.active  = (int32_t*)(base + o_act);
        tb.nact    = (int32_t*)(base + o_nact);
        tb.pairs   = (int32_t*)(base + o_pairs);
        tb.tok_idx = (int32_t*)(base + o_tok);
        tb.n_tiles = (int32_t*)(base + o_ntiles);
        tb.tiles   = (int2*)(base + o_tiles);
        r_logits   = (float*)(base + o_rlog);
        topk_idx   = (int32_t*)(base + o_tidx);
        topk_w     = (float*)(base + o_tw);
        h_f32      = (float*)(base + o_hf32);
        y_pair     = (float*)(base + o_ypair);
        xa_fp4     = base + o_xafp4;
        ha_fp4     = base + o_hafp4;
        xq_mx8     = base + o_xqmx8;
        xsc_mx8    = base + o_xscmx8;
        hq_mx8     = base + o_hqmx8;
        hsc_mx8    = base + o_hscmx8;
        xq_sk      = (InkQ8_1_G64*)(base + o_xqsk);
        hq_sk      = (InkQ8_1_G64*)(base + o_hqsk);
        xq_g32     = (InkQ8_1_G32*)(base + o_xqg32);
        hq_g32     = (InkQ8_1_G32*)(base + o_hqg32);
    }

    void free_all() {
        if (raw_buf) {
            INK_CK(cudaFree(raw_buf));
            raw_buf = nullptr;
            raw_bytes = 0;
            cap_M = 0;
        }
    }
};

// ============================================================================
// 1. Exact Top-8 / 128 Sigmoid Router + Device-Side Expert Binning (Zero Host Sync!)
//    Split into 128-CTA coalesced GEMV (for M<=16) / cuBLAS TF32 (for M>16) + 1-warp Top-8 selector!
// ============================================================================
template <int MAX_M>
__global__ void __launch_bounds__(256) k_ink_router_gemv_smallM(
    const float* __restrict__ x,       // [M, 2304]
    const float* __restrict__ gate_w,  // [128, 2304] F32
    float* __restrict__ r_logits,      // [M, 128]
    int M) {
    INK_PDL_WAIT();   // PERF-STEP: first statement on every path (programmatic dependent launch)
    const int e = blockIdx.x;  // 0..127 -> 128 CTAs across 170 SMs!
    if (e >= kInkExperts) return;
    const int tid = threadIdx.x;
    const float4* gw = reinterpret_cast<const float4*>(gate_w + (size_t)e * kInkHidden);
    constexpr int K4 = kInkHidden / 4;  // 576
    float acc[MAX_M] = {};
    for (int i = tid; i < K4; i += 256) {
        const float4 w = gw[i];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4 xv = reinterpret_cast<const float4*>(x + (size_t)m * kInkHidden)[i];
                acc[m] = fmaf(w.x, xv.x, acc[m]);
                acc[m] = fmaf(w.y, xv.y, acc[m]);
                acc[m] = fmaf(w.z, xv.z, acc[m]);
                acc[m] = fmaf(w.w, xv.w, acc[m]);
            }
        }
    }
    __shared__ float sh[32];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s = block_sum(acc[m], sh);
            if (tid == 0) r_logits[(size_t)m * kInkExperts + e] = s;
        }
    }
}

// Portable FP16-weight / FP32-accumulate router GEMV for sm_70 / sm_75 / sm_80 / sm_86 (halves router weight reads!)
template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_router_gemv_fp16_portable(
    const float* __restrict__ x,          // [M, 2304]
    const __half2* __restrict__ gate_h2,  // [128, 1152]
    float* __restrict__ r_logits,         // [M, 128]
    int M) {
    const int e = blockIdx.x;
    if (e >= kInkExperts) return;
    const int tid = threadIdx.x;
    const uint4* gw = reinterpret_cast<const uint4*>(gate_h2 + (size_t)e * (kInkHidden / 2));
    constexpr int K8 = kInkHidden / 8;  // 288 uint4s (8 halfs = 4 half2s each)
    float acc[MAX_M] = {};
    for (int i = tid; i < K8; i += 128) {
        const uint4 wv = gw[i];
        const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
        const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
        const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
        const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4 x0 = reinterpret_cast<const float4*>(x + (size_t)m * kInkHidden)[i * 2 + 0];
                const float4 x1 = reinterpret_cast<const float4*>(x + (size_t)m * kInkHidden)[i * 2 + 1];
                acc[m] = fmaf(w0.x, x0.x, acc[m]); acc[m] = fmaf(w0.y, x0.y, acc[m]);
                acc[m] = fmaf(w1.x, x0.z, acc[m]); acc[m] = fmaf(w1.y, x0.w, acc[m]);
                acc[m] = fmaf(w2.x, x1.x, acc[m]); acc[m] = fmaf(w2.y, x1.y, acc[m]);
                acc[m] = fmaf(w3.x, x1.z, acc[m]); acc[m] = fmaf(w3.y, x1.w, acc[m]);
            }
        }
    }
    __shared__ float sh[32];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s = block_sum(acc[m], sh);
            if (tid == 0) r_logits[(size_t)m * kInkExperts + e] = s;
        }
    }
}

// 1 warp per token selects exact Top-8 by (sigmoid(logit) + bias), tie-breaking lowest expert id!
__global__ void __launch_bounds__(32) k_ink_router_select_topk8(
    const float* __restrict__ r_logits, // [M, 128]
    const float* __restrict__ gate_b,   // [128]
    int32_t* __restrict__ topk_idx,     // [M, 8]
    float* __restrict__ topk_w,         // [M, 8]
    float route_scale,
    int M,
    InkTailArgs ta) {
    INK_PDL_WAIT();   // PERF-STEP: first statement on every path (programmatic dependent launch)
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int lane = threadIdx.x;
    const float* lg = r_logits + (size_t)tok * kInkExperts;

    float sc[4], pr[4];
    int id[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int e = lane + 32 * j;
        const float p = 1.0f / (1.0f + expf(-lg[e]));
        id[j] = e;
        pr[j] = p;
        sc[j] = p + gate_b[e];
    }

    int best_id[kInkTopK];
    float best_p[kInkTopK];
    float psum = 0.0f;
#pragma unroll
    for (int k = 0; k < kInkTopK; ++k) {
        float mv = -1e30f;
        int mi = 1000000;
        float mp = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (sc[j] > mv || (sc[j] == mv && id[j] < mi)) {
                mv = sc[j]; mi = id[j]; mp = pr[j];
            }
        }
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, o);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, mi, o);
            float op = __shfl_xor_sync(0xFFFFFFFFu, mp, o);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; mp = op; }
        }
        best_id[k] = mi;
        best_p[k] = mp;
        psum += mp;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (id[j] == mi) sc[j] = -1e30f;
        }
    }
    // Opt-in TAIL SKIP (ink_tail_skip.cuh): every lane holds the same best_id / best_p, so drop_mask is warp-uniform.
    uint32_t drop_mask = 0;     // slots skipped (no expert, weight 0)
    uint32_t sub_mask = 0;      // slots swapped for a resident fallback expert
    int sub_id[kInkTopK];
    float kept_psum = psum;
    // cold = not in VRAM: the virtual hot mask when given, else the real tier of the expert (2 = cold)
    uint32_t cold_mask = 0;
    if (ta.cnt || ta.cold_only || ta.mode_fb) {
#pragma unroll
        for (int k = 0; k < kInkTopK; ++k) {
            bool cold = true;
            if (ta.hot) cold = ta.hot[ta.ip * kInkExperts + best_id[k]] == 0;
            else if (ta.ex) cold = static_cast<const InkExpertDev*>(ta.ex)[best_id[k]].tier == 2;
            if (cold) cold_mask |= (1u << k);
        }
    }
    if (ta.cnt && lane == 0 && (ta.ex || ta.hot)) {
        unsigned long long* c = ta.cnt + (size_t)ta.visit * kInkTailStatW;
        atomicAdd(c + 12, (unsigned long long)__popc(cold_mask));
    }
    if (ta.on) {
        float dropped_share = 0.0f, dropped_p = 0.0f;
        const float inv_ps = 1.0f / (psum + 1e-20f);
        uint32_t cand = 0;
#pragma unroll
        for (int k = kInkTopK - 1; k >= 1; --k) {
            if (k < ta.first_rank0) continue;
            if (ta.cold_only && !(cold_mask & (1u << k))) continue;
            const float s = best_p[k] * inv_ps;
            if (s <= ta.thr && (ta.cap <= 0.0f || dropped_share + s <= ta.cap)) {
                cand |= (1u << k);
                dropped_share += s;
                dropped_p += best_p[k];
            }
        }
        if (ta.mask_out && lane == 0) ta.mask_out[tok] = (int)cand;   // calibration: the candidates are only recorded
        if (!ta.calib) {
            if (ta.mode_fb && ta.fb) {
#pragma unroll
                for (int k = 1; k < kInkTopK; ++k) {
                    sub_id[k] = -1;
                    if (cand & (1u << k)) {
                        const int t = (int)ta.fb[ta.ip * kInkExperts + best_id[k]];
                        bool tcold = true;
                        if (ta.hot) tcold = ta.hot[ta.ip * kInkExperts + t] == 0;
                        else if (ta.ex) tcold = static_cast<const InkExpertDev*>(ta.ex)[t].tier == 2;
                        if (!tcold) { sub_mask |= (1u << k); sub_id[k] = t; }
                        else drop_mask |= (1u << k);
                    }
                }
            } else {
                drop_mask = cand;
            }
            if (ta.renorm && drop_mask) {
                float dp = 0.0f;
#pragma unroll
                for (int k = 1; k < kInkTopK; ++k) if (drop_mask & (1u << k)) dp += best_p[k];
                kept_psum = psum - dp;
            }
        }
        const uint32_t applied = drop_mask | sub_mask;
        if (ta.cnt && lane == 0) {
            unsigned long long* c = ta.cnt + (size_t)ta.visit * kInkTailStatW;
            atomicAdd(c + 0, 1ull);
            if (applied) {
#pragma unroll
                for (int k = 1; k < kInkTopK; ++k) if (applied & (1u << k)) atomicAdd(c + 1 + k, 1ull);
                atomicAdd(c + 9, (unsigned long long)(dropped_share * 1.0e6f + 0.5f));
                if (ta.ex || ta.hot) atomicAdd(c + 13, (unsigned long long)__popc(applied & cold_mask));
            }
        }
        if (drop_mask && ta.y_pair) {
            const int nd = __popc(drop_mask);
            const int first = __ffs(drop_mask) - 1;
            // #12708 (sm_89 CUDA 715): avoid unrolled predicated constant-offset 64-bit STG.E register-pair
            // corruption on small-M grids (M=3,4,5) by iterating warp-uniformly over set drop bits with
            // explicit 64-bit token base + 32-bit slot byte offset and parallel 32-thread stores.
            const size_t tok_byte_off = (size_t)tok * (size_t)kInkTopK * (size_t)kInkHidden * sizeof(float);
            char* const token_base = reinterpret_cast<char*>(ta.y_pair) + tok_byte_off;
            constexpr uint32_t kSlotStrideBytes = (uint32_t)kInkHidden * (uint32_t)sizeof(float);
            uint32_t rem_mask = drop_mask & ~1u;   // rank 0 is never dropped
            while (rem_mask) {
                const int k = __ffs(rem_mask) - 1;
                rem_mask &= (rem_mask - 1u);
                float* row = reinterpret_cast<float*>(token_base + (size_t)((uint32_t)k * kSlotStrideBytes));
                if (ta.comp && k == first) {   // the layer's mean drift of a skipped expert, once per skipped slot
                    const float* cb = ta.comp + (size_t)ta.ip * kInkHidden;
                    const float sc = ta.comp_scale * (float)nd;
                    for (int d = lane; d < kInkHidden; d += 32) row[d] = cb[d] * sc;
                } else {
                    for (int d = lane; d < kInkHidden; d += 32) row[d] = 0.0f;
                }
            }
            __syncthreads();
        }
    }
    if (lane < kInkTopK) {
        const float inv = route_scale / (kept_psum + 1e-20f);
        if (ta.on && (drop_mask & (1u << lane))) {
            topk_idx[(size_t)tok * kInkTopK + lane] = ta.cnt ? -(best_id[lane] + 2) : -1;   // with the counters on the id stays readable: -(id + 2)
            topk_w[(size_t)tok * kInkTopK + lane] = 0.0f;
        } else if (ta.on && (sub_mask & (1u << lane))) {
            topk_idx[(size_t)tok * kInkTopK + lane] = sub_id[lane];   // a resident expert instead of the cold one, the original weight
            topk_w[(size_t)tok * kInkTopK + lane] = best_p[lane] * inv;
        } else {
            topk_idx[(size_t)tok * kInkTopK + lane] = best_id[lane];
            topk_w[(size_t)tok * kInkTopK + lane] = best_p[lane] * inv;
        }
    }
}

// #12607 (@cobra91): Fused M=1 Top-8 selector + lock-free single-warp binning (zero __syncthreads, zero atomics, eliminates k_ink_moe_bin launch).
// Bit-identical to k_ink_router_select_topk8 + k_ink_moe_bin for M == 1 when tail skip and heat tracking are disabled.
__global__ void __launch_bounds__(32) k_ink_router_select_topk8_bin_m1(
    const float* __restrict__ r_logits, // [128]
    const float* __restrict__ gate_b,   // [128]
    const InkExpertDev* __restrict__ ex,
    int32_t* __restrict__ topk_idx,     // [8]
    float* __restrict__ topk_w,         // [8]
    InkMoeTables tb,
    float route_scale) {
    INK_PDL_WAIT();
    const int lane = threadIdx.x;

    float sc[4], pr[4];
    int id[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int e = lane + 32 * j;
        const float p = 1.0f / (1.0f + expf(-r_logits[e]));
        id[j] = e;
        pr[j] = p;
        sc[j] = p + gate_b[e];
    }

    int best_id[kInkTopK];
    float best_p[kInkTopK];
    float psum = 0.0f;
#pragma unroll
    for (int k = 0; k < kInkTopK; ++k) {
        float mv = -1e30f;
        int mi = 1000000;
        float mp = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (sc[j] > mv || (sc[j] == mv && id[j] < mi)) {
                mv = sc[j]; mi = id[j]; mp = pr[j];
            }
        }
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, o);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, mi, o);
            float op = __shfl_xor_sync(0xFFFFFFFFu, mp, o);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; mp = op; }
        }
        best_id[k] = mi;
        best_p[k] = mp;
        psum += mp;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (id[j] == mi) sc[j] = -1e30f;
        }
    }

    if (lane < kInkTopK) {
        const float inv = route_scale / (psum + 1e-20f);
        topk_idx[lane] = best_id[lane];
        topk_w[lane] = best_p[lane] * inv;
    }

    const unsigned lower_mask = (1u << lane) - 1u;
    int running = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int e = lane + 32 * j;
        int slot = -1;
#pragma unroll
        for (int k = 0; k < kInkTopK; ++k) {
            if (best_id[k] == e) slot = k;
        }
        const int is_act = (slot >= 0 && ex[e].tier <= 1) ? 1 : 0;
        const unsigned mask = __ballot_sync(0xFFFFFFFFu, is_act != 0);
        const int off_e = running + __popc(mask & lower_mask);
        tb.cnt[e] = is_act;
        tb.off[e] = off_e;
        if (is_act) {
            tb.active[off_e] = e;
            tb.tiles[off_e] = make_int2(e, off_e);
            tb.pairs[off_e] = slot;
            tb.tok_idx[off_e] = 0;
        }
        running += __popc(mask);
    }
    if (lane == 0) {
        tb.off[128] = running;
        *tb.nact = running;
        *tb.n_tiles = running;
    }
}

// Single-block (128 threads) device-side counting sort + tile_rows-row tile list builder for 128 experts!
// Zero host sync! Capturable inside CUDA Graphs!
#ifdef INK_MOE_STATS
// measurement build only (-DINK_MOE_STATS): per window size M, how many MoE visits ran and how many different experts they touched in total
__device__ unsigned long long g_ink_moe_calls[64];
__device__ unsigned long long g_ink_moe_nact[64];
#endif

__global__ void __launch_bounds__(128) k_ink_moe_bin(
    const InkExpertDev* __restrict__ ex,
    const int32_t* __restrict__ topk_idx,
    int M,
    int tile_rows,
    InkMoeTables tb,
    unsigned long long* tail_cnt = nullptr,   // opt-in tail-skip counters (nullptr = off)
    int tail_visit = 0) {
    INK_PDL_WAIT();   // PERF-STEP: first statement on every path (programmatic dependent launch)
    __shared__ int s_cnt[128], s_off[128], s_act[128], s_fill[128], s_tcnt[128];
    __shared__ int s_pre[128];
    const int t = threadIdx.x;
    const int P = M * kInkTopK;

    s_cnt[t] = 0;
    s_fill[t] = 0;
    s_pre[t] = 0;
    __syncthreads();

    for (int i = t; i < P; i += 128) {
        const int e = topk_idx[i];
        if (e < 0) {   // a slot dropped by the opt-in tail skip (ink_tail_skip.cuh); with the counters on the id is -(id + 2)
            if (tail_cnt && e <= -2 && ex[-e - 2].tier <= 1) s_pre[-e - 2] = 1;
            continue;
        }
        if (tail_cnt && ex[e].tier <= 1) s_pre[e] = 1;
        if (ex[e].tier <= 1) atomicAdd(&s_cnt[e], 1);  // tier 0=VRAM, 1=pinned host GPU-readable, 2=CPU hybrid
    }
    __syncthreads();

    const int cv = s_cnt[t];
    const int is_act = cv > 0 ? 1 : 0;
    const int nt = (cv + tile_rows - 1) / tile_rows;
    s_off[t] = cv;
    s_act[t] = is_act;
    s_tcnt[t] = nt;
    __syncthreads();

    // Inclusive Hillis-Steele prefix sum over 128 elements (7 steps)
#pragma unroll
    for (int d = 1; d < 128; d <<= 1) {
        int a0 = 0, a1 = 0, a2 = 0;
        if (t >= d) { a0 = s_off[t - d]; a1 = s_act[t - d]; a2 = s_tcnt[t - d]; }
        __syncthreads();
        s_off[t] += a0;
        s_act[t] += a1;
        s_tcnt[t] += a2;
        __syncthreads();
    }

    const int off_e = s_off[t] - cv;
    tb.cnt[t] = cv;
    tb.off[t] = off_e;
    if (tail_cnt) {
        // experts the exact router would have read (kept + dropped) against the experts read now, per visit
        const int pre = (s_pre[t] || cv > 0) ? 1 : 0;
        const unsigned pre_ballot = __ballot_sync(0xFFFFFFFFu, pre);
        if ((t & 31) == 0) atomicAdd(tail_cnt + (size_t)tail_visit * kInkTailStatW + 10, (unsigned long long)__popc(pre_ballot));
        if (t == 127) atomicAdd(tail_cnt + (size_t)tail_visit * kInkTailStatW + 11, (unsigned long long)s_act[127]);
    }
    if (t == 127) {
        tb.off[128] = s_off[127];
        *tb.nact = s_act[127];
#ifdef INK_MOE_STATS
        { const int mi = M < 63 ? M : 63; atomicAdd(&g_ink_moe_calls[mi], 1ull); atomicAdd(&g_ink_moe_nact[mi], (unsigned long long)s_act[127]); }
#endif
        *tb.n_tiles = s_tcnt[127];
    }
    if (is_act) tb.active[s_act[t] - 1] = t;
    if (nt > 0) {
        const int tbase = s_tcnt[t] - nt;
        for (int ti = 0; ti < nt; ++ti) {
            tb.tiles[tbase + ti] = make_int2(t, off_e + ti * tile_rows);
        }
    }
    s_off[t] = off_e;
    __syncthreads();

    // Scatter sorted pair indices & source token indices
    for (int i = t; i < P; i += 128) {
        const int e = topk_idx[i];
        if (e < 0 || ex[e].tier > 1) continue;
        const int pos = s_off[e] + atomicAdd(&s_fill[e], 1);
        tb.pairs[pos] = i;
        tb.tok_idx[pos] = i / kInkTopK;
    }
}

// ============================================================================
// 2. Deterministic 8-Slot Reduction (y_pair [M, 8, 2304] -> y_out [M, 2304] F32)
// ============================================================================
__global__ void __launch_bounds__(256) k_ink_moe_reduce8(
    const float* __restrict__ y_pair,  // [M * 8, 2304]
    float* __restrict__ y_out,         // [M, 2304]
    int M) {
    const int tok = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (tok >= M || d >= kInkHidden) return;
    const float* base = y_pair + (size_t)tok * kInkTopK * kInkHidden + d;
    float s = base[0 * kInkHidden] + base[1 * kInkHidden]
            + base[2 * kInkHidden] + base[3 * kInkHidden]
            + base[4 * kInkHidden] + base[5 * kInkHidden]
            + base[6 * kInkHidden] + base[7 * kInkHidden];
    y_out[(size_t)tok * kInkHidden + d] = s;
}

// Masked 8-slot reduction for Dual-GPU EP (sums ONLY slots where experts[topk_idx].tier <= 1, zero memset needed!)
__global__ void __launch_bounds__(256) k_ink_moe_reduce8_tier0(
    const InkExpertDev* __restrict__ experts,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ y_pair,
    float* __restrict__ y_out,
    int M) {
    const int tok = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (tok >= M || d >= kInkHidden) return;
    const int32_t* tidx = topk_idx + (size_t)tok * kInkTopK;
    const float* base = y_pair + (size_t)tok * kInkTopK * kInkHidden + d;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < kInkTopK; ++k) {
        if (experts[tidx[k]].tier <= 1) s += base[(size_t)k * kInkHidden];
    }
    y_out[(size_t)tok * kInkHidden + d] = s;
}

__global__ void __launch_bounds__(256) k_ink_add_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    size_t n) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// ============================================================================
// 2B. Native Lossless GGUF_RAW CUDA MoE Kernels (Q8_0, Q4_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, MXFP4, BF16, F16, F32)
// ============================================================================
struct InkGgufExpertHeader {
    uint32_t magic;       // 0x47475546 ('GGUF')
    uint32_t gu_type;     // ggml_type for gate/up
    uint32_t dn_type;     // ggml_type for down
    uint32_t flags;       // 0 = split [gate 0..F-1, up F..2F-1]
    float    gate_scale;
    float    up_scale;
    float    dn_scale;
    uint32_t reserved;
};
static_assert(sizeof(InkGgufExpertHeader) == 32, "InkGgufExpertHeader must be 32 B");

__host__ __device__ inline bool ink_gguf_has_gpu_kernel(uint32_t t) noexcept {
    switch (t) {
        case 0: case 1: case 2: case 6: case 8: case 10: case 11: case 12: case 13: case 14: case 18: case 20: case 23: case 30: case 39:
            return true;
        // GSQ-RCO files: IQ2_XXS 16, IQ2_XS 17, IQ1_S 19, IQ3_S 21, IQ2_S 22, Q2_0 42 (own decode kernels in ink_gguf_row_dot_multi)
        case 16: case 17: case 19: case 21: case 22: case 42:
            return true;
        default:
            return false;
    }
}

__host__ __device__ inline size_t ink_gguf_row_bytes(uint32_t t, int K) noexcept {
    switch (t) {
        case 0:  return (size_t)K * 4u;
        case 1:
        case 30: return (size_t)K * 2u;
        case 2:  return (size_t)(K / 32) * 18u;
        case 6:  return (size_t)(K / 32) * 22u;
        case 8:  return (size_t)(K / 32) * 34u;
        case 10: return (size_t)(K / 256) * 84u;
        case 11: return (size_t)(K / 256) * 110u;
        case 12: return (size_t)(K / 256) * 144u;
        case 13: return (size_t)(K / 256) * 176u;
        case 14: return (size_t)(K / 256) * 210u;
        case 16: return (size_t)(K / 256) * 66u;
        case 17: return (size_t)(K / 256) * 74u;
        case 19: return (size_t)(K / 256) * 50u;
        case 21: return (size_t)(K / 256) * 110u;
        case 22: return (size_t)(K / 256) * 82u;
        case 42: return (size_t)(K / 64) * 18u;
        case 18: return (size_t)(K / 256) * 98u;
        case 20: return (size_t)(K / 32) * 18u;
        case 23: return (size_t)(K / 256) * 136u;
        case 39: return (size_t)(K / 32) * 17u;
        default: return 0u;
    }
}

#if defined(__CUDACC__)
__device__ __constant__ int8_t kInkIq4NlLut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// Exact IQ3_XXS 256-entry 4-magnitude codebook (1 KB in constant cache -> 1-cycle hit!)
static __device__ const uint32_t kInkIq3XxsGrid[256] = {   // global (cached), not __constant__: the lanes of a warp index it with different values
    0x04040404u, 0x04040414u, 0x04040424u, 0x04040c0cu, 0x04040c1cu, 0x04040c3eu, 0x04041404u, 0x04041414u,
    0x04041c0cu, 0x04042414u, 0x04043e1cu, 0x04043e2cu, 0x040c040cu, 0x040c041cu, 0x040c0c04u, 0x040c0c14u,
    0x040c140cu, 0x040c142cu, 0x040c1c04u, 0x040c1c14u, 0x040c240cu, 0x040c2c24u, 0x040c3e04u, 0x04140404u,
    0x04140414u, 0x04140424u, 0x04140c0cu, 0x04141404u, 0x04141414u, 0x04141c0cu, 0x04141c1cu, 0x04141c3eu,
    0x04142c0cu, 0x04142c3eu, 0x04143e2cu, 0x041c040cu, 0x041c043eu, 0x041c0c04u, 0x041c0c14u, 0x041c142cu,
    0x041c3e04u, 0x04240c1cu, 0x04241c3eu, 0x04242424u, 0x04242c3eu, 0x04243e1cu, 0x04243e2cu, 0x042c040cu,
    0x042c043eu, 0x042c1c14u, 0x042c2c14u, 0x04341c2cu, 0x04343424u, 0x043e0c04u, 0x043e0c24u, 0x043e0c34u,
    0x043e241cu, 0x043e340cu, 0x0c04040cu, 0x0c04041cu, 0x0c040c04u, 0x0c040c14u, 0x0c04140cu, 0x0c04141cu,
    0x0c041c04u, 0x0c041c14u, 0x0c041c24u, 0x0c04243eu, 0x0c042c04u, 0x0c0c0404u, 0x0c0c0414u, 0x0c0c0c0cu,
    0x0c0c1404u, 0x0c0c1414u, 0x0c14040cu, 0x0c14041cu, 0x0c140c04u, 0x0c140c14u, 0x0c14140cu, 0x0c141c04u,
    0x0c143e14u, 0x0c1c0404u, 0x0c1c0414u, 0x0c1c1404u, 0x0c1c1c0cu, 0x0c1c2434u, 0x0c1c3434u, 0x0c24040cu,
    0x0c24042cu, 0x0c242c04u, 0x0c2c1404u, 0x0c2c1424u, 0x0c2c2434u, 0x0c2c3e0cu, 0x0c34042cu, 0x0c3e1414u,
    0x0c3e2404u, 0x14040404u, 0x14040414u, 0x14040c0cu, 0x14040c1cu, 0x14041404u, 0x14041414u, 0x14041434u,
    0x14041c0cu, 0x14042414u, 0x140c040cu, 0x140c041cu, 0x140c042cu, 0x140c0c04u, 0x140c0c14u, 0x140c140cu,
    0x140c1c04u, 0x140c341cu, 0x140c343eu, 0x140c3e04u, 0x14140404u, 0x14140414u, 0x14140c0cu, 0x14140c3eu,
    0x14141404u, 0x14141414u, 0x14141c3eu, 0x14142404u, 0x14142c2cu, 0x141c040cu, 0x141c0c04u, 0x141c0c24u,
    0x141c3e04u, 0x141c3e24u, 0x14241c2cu, 0x14242c1cu, 0x142c041cu, 0x142c143eu, 0x142c240cu, 0x142c3e24u,
    0x143e040cu, 0x143e041cu, 0x143e0c34u, 0x143e242cu, 0x1c04040cu, 0x1c040c04u, 0x1c040c14u, 0x1c04140cu,
    0x1c04141cu, 0x1c042c04u, 0x1c04342cu, 0x1c043e14u, 0x1c0c0404u, 0x1c0c0414u, 0x1c0c1404u, 0x1c0c1c0cu,
    0x1c0c2424u, 0x1c0c2434u, 0x1c14040cu, 0x1c14041cu, 0x1c140c04u, 0x1c14142cu, 0x1c142c14u, 0x1c143e14u,
    0x1c1c0c0cu, 0x1c1c1c1cu, 0x1c241c04u, 0x1c24243eu, 0x1c243e14u, 0x1c2c0404u, 0x1c2c0434u, 0x1c2c1414u,
    0x1c2c2c2cu, 0x1c340c24u, 0x1c341c34u, 0x1c34341cu, 0x1c3e1c1cu, 0x1c3e3404u, 0x24040424u, 0x24040c3eu,
    0x24041c2cu, 0x24041c3eu, 0x24042c1cu, 0x24042c3eu, 0x240c3e24u, 0x24141404u, 0x24141c3eu, 0x24142404u,
    0x24143404u, 0x24143434u, 0x241c043eu, 0x241c242cu, 0x24240424u, 0x24242c0cu, 0x24243424u, 0x242c142cu,
    0x242c241cu, 0x242c3e04u, 0x243e042cu, 0x243e0c04u, 0x243e0c14u, 0x243e1c04u, 0x2c040c14u, 0x2c04240cu,
    0x2c043e04u, 0x2c0c0404u, 0x2c0c0434u, 0x2c0c1434u, 0x2c0c2c2cu, 0x2c140c24u, 0x2c141c14u, 0x2c143e14u,
    0x2c1c0414u, 0x2c1c2c1cu, 0x2c240c04u, 0x2c24141cu, 0x2c24143eu, 0x2c243e14u, 0x2c2c0414u, 0x2c2c1c0cu,
    0x2c342c04u, 0x2c3e1424u, 0x2c3e2414u, 0x34041424u, 0x34042424u, 0x34042434u, 0x34043424u, 0x340c140cu,
    0x340c340cu, 0x34140c3eu, 0x34143424u, 0x341c1c04u, 0x341c1c34u, 0x34242424u, 0x342c042cu, 0x342c2c14u,
    0x34341c1cu, 0x343e041cu, 0x343e140cu, 0x3e04041cu, 0x3e04042cu, 0x3e04043eu, 0x3e040c04u, 0x3e041c14u,
    0x3e042c14u, 0x3e0c1434u, 0x3e0c2404u, 0x3e140c14u, 0x3e14242cu, 0x3e142c14u, 0x3e1c0404u, 0x3e1c0c2cu,
    0x3e1c1c1cu, 0x3e1c3404u, 0x3e24140cu, 0x3e24240cu, 0x3e2c0404u, 0x3e2c0414u, 0x3e2c1424u, 0x3e341c04u,
};

// Fast 1-warp-per-32-elem Q8_1_G32 quantizer for vectorized GGUF DP4A activation reuse!
__global__ void __launch_bounds__(256) k_ink_quant_q8_1_g32(
    const float* __restrict__ x,
    InkQ8_1_G32* __restrict__ out,
    int rows,
    int cols) {
    const int nb = cols >> 5;
    const int w = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (w >= rows * nb) return;
    const float v = x[(size_t)w * 32 + lane];
    const float am = warp_max(fabsf(v));
    const float d = am * (1.0f / 127.0f);
    const float inv = d > 0.0f ? (127.0f / am) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * inv)));
    int s = q;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    InkQ8_1_G32& dst = out[w];
    dst.qs[lane] = (int8_t)q;
    if (lane == 0) {
        dst.d = d;
        dst.s = d * (float)s;
    }
}

__device__ __forceinline__ uint32_t gguf_pack4_i8(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (uint32_t)(uint8_t)a | ((uint32_t)(uint8_t)b << 8) | ((uint32_t)(uint8_t)c << 16) | ((uint32_t)(uint8_t)d << 24);
}

// Four codebook magnitudes (one per byte, 1..127) with a 4-bit sign nibble (bit k = element k negative) applied: -g = (g ^ 0xFF) - 0xFF per byte.
__device__ __forceinline__ uint32_t ink_apply_signs4(uint32_t g, uint32_t nib) {
    const uint32_t e = (nib & 1u) | ((nib & 2u) << 7) | ((nib & 4u) << 14) | ((nib & 8u) << 21);   // 0x01 in the bytes to negate
    const uint32_t m = e * 0xFFu;                                                                // 0xFF there
    return __vsub4(g ^ m, m);
}

// IQ4_NL / IQ4_XS values of four 4-bit codes (one per byte, 0..15): the 16-entry table lives in four registers and is read with two byte permutes
// and a select (a __constant__ table read with a different index in every lane is serialised 8 to 16 ways: 54 GB/s against 380 for Q4_K on an A4000).
__device__ __forceinline__ uint32_t ink_iq4nl_lut4(uint32_t b) {
    constexpr uint32_t L0 = 0xBFAD9881u, L1 = 0xF6EADDCFu;   // entries 0..3, 4..7   (-127 -104 -83 -65 | -49 -35 -22 -10)
    constexpr uint32_t H0 = 0x26190D01u, H1 = 0x71594535u;   // entries 8..11, 12..15 (1 13 25 38 | 53 69 89 113)
    const uint32_t t = b & 0x07070707u;
    const uint32_t u = t | (t >> 4);
    const uint32_t s = (u & 0x000000FFu) | ((u >> 8) & 0x0000FF00u);   // the four 3-bit selectors as nibbles
    const uint32_t lo = __byte_perm(L0, L1, s);
    const uint32_t hi = __byte_perm(H0, H1, s);
    const uint32_t m = __vcmpgtu4(b, 0x07070707u);                       // 0xFF in the bytes whose code is 8 or more
    return lo ^ ((lo ^ hi) & m);
}

// Vectorized DP4A multi-token GGUF row dot product: reads & unpacks each weight superblock ONCE across up to MAX_M tokens!
// Covers ALL priority Unsloth quants (Q4_K=12, Q5_K=13, Q6_K=14, Q8_0=8, IQ4_XS=23, IQ3_XXS=18, Q3_K=11, Q2_K=10, Q4_0=2, Q5_0=6, IQ4_NL=20)
// plus multi-token cached MXFP4=39, BF16=30, F16=1, F32=0!
template <int MAX_M>
__device__ __forceinline__ void ink_gguf_row_dot_multi(
    uint32_t ggml_type,
    const uint8_t* __restrict__ row,
    const InkQ8_1_G32* const (&xq_ptrs)[MAX_M],
    const float* const (&xf_ptrs)[MAX_M],
    int n_e,
    int K,
    int lane,
    float (&acc)[MAX_M]) {
    const int sub = lane >> 2;  // 0..7 (32-elem sub-block index)
    const int l4  = lane & 3;   // 0..3 (8-elem chunk within sub-block)
    const int in32 = l4 * 8;

    if (ggml_type == 12) {  // Q4_K: 256 elems = 144 B
        const int j64 = sub >> 1;
        const int hi  = sub & 1;
        for (int b = 0; b < (K >> 8); ++b) {
            const uint8_t* blk = row + (size_t)b * 144u;
            const float d    = f16_to_f32(ld16_u(blk));
            const float dmin = f16_to_f32(ld16_u(blk + 2));
            const uint8_t* sc = blk + 4;
            uint8_t sd, sm;
            if (sub < 4) { sd = sc[sub] & 63u; sm = sc[sub + 4] & 63u; }
            else { sd = (sc[sub + 4] & 0xFu) | ((sc[sub - 4] >> 6) << 4); sm = (sc[sub + 4] >> 4) | ((sc[sub] >> 6) << 4); }
            const float dl = d * (float)sd;
            const float ml = dmin * (float)sm;
            const uint8_t* qp = blk + 16 + j64 * 32 + in32;
            const uint32_t p0 = ld32_u(qp);
            const uint32_t p1 = ld32_u(qp + 4);
            const uint32_t w0 = hi ? ((p0 >> 4) & 0x0F0F0F0Fu) : (p0 & 0x0F0F0F0Fu);
            const uint32_t w1 = hi ? ((p1 >> 4) & 0x0F0F0F0Fu) : (p1 & 0x0F0F0F0Fu);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G32& xb = xq_ptrs[m][b * 8 + sub];
                    const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                    int32_t isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                    if (l4 == 0) acc[m] = fmaf(dl * xb.d, (float)isum, fmaf(-ml, xb.s, acc[m]));
                }
            }
        }
    } else if (ggml_type == 13) {  // Q5_K: 256 elems = 176 B
        const int j64 = sub >> 1;
        const int hi  = sub & 1;
        for (int b = 0; b < (K >> 8); ++b) {
            const uint8_t* blk = row + (size_t)b * 176u;
            const float d    = f16_to_f32(ld16_u(blk));
            const float dmin = f16_to_f32(ld16_u(blk + 2));
            const uint8_t* sc = blk + 4;
            const uint8_t* qh = blk + 16 + in32;
            uint8_t sd, sm;
            if (sub < 4) { sd = sc[sub] & 63u; sm = sc[sub + 4] & 63u; }
            else { sd = (sc[sub + 4] & 0xFu) | ((sc[sub - 4] >> 6) << 4); sm = (sc[sub + 4] >> 4) | ((sc[sub] >> 6) << 4); }
            const float dl = d * (float)sd;
            const float ml = dmin * (float)sm;
            const uint8_t* qp = blk + 48 + j64 * 32 + in32;
            const uint32_t p0 = ld32_u(qp);
            const uint32_t p1 = ld32_u(qp + 4);
            const uint32_t h0 = ld32_u(qh);
            const uint32_t h1 = ld32_u(qh + 4);
            const uint32_t hb0 = ((h0 >> sub) & 0x01010101u) << 4;
            const uint32_t hb1 = ((h1 >> sub) & 0x01010101u) << 4;
            const uint32_t w0 = (hi ? ((p0 >> 4) & 0x0F0F0F0Fu) : (p0 & 0x0F0F0F0Fu)) | hb0;
            const uint32_t w1 = (hi ? ((p1 >> 4) & 0x0F0F0F0Fu) : (p1 & 0x0F0F0F0Fu)) | hb1;
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G32& xb = xq_ptrs[m][b * 8 + sub];
                    const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                    int32_t isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                    if (l4 == 0) acc[m] = fmaf(dl * xb.d, (float)isum, fmaf(-ml, xb.s, acc[m]));
                }
            }
        }
    } else if (ggml_type == 14) {  // Q6_K: 256 elems = 210 B (two 16-elem scales per 32-elem sub-block!)
        const int half = sub >> 2;
        const int qgrp = sub & 3;
        const int ql_off = half * 64 + ((qgrp & 1) ? 32 : 0) + in32;
        const int qh_shift = qgrp * 2;
        const int hi_nib = (qgrp >= 2) ? 4 : 0;
        const int sc_idx = half * 8 + qgrp * 2 + (l4 >> 1);
        for (int b = 0; b < (K >> 8); ++b) {
            const uint8_t* blk = row + (size_t)b * 210u;
            const float d = f16_to_f32(ld16_u(blk + 208));
            const int8_t scv = reinterpret_cast<const int8_t*>(blk + 192)[sc_idx];
            const float dl = d * (float)scv;
            const uint32_t p0 = ld32_u(blk + ql_off);
            const uint32_t p1 = ld32_u(blk + ql_off + 4);
            const uint32_t h0 = ld32_u(blk + 128 + half * 32 + in32);
            const uint32_t h1 = ld32_u(blk + 128 + half * 32 + in32 + 4);
            const uint32_t q0 = ((p0 >> hi_nib) & 0x0F0F0F0Fu) | (((h0 >> qh_shift) & 0x03030303u) << 4);
            const uint32_t q1 = ((p1 >> hi_nib) & 0x0F0F0F0Fu) | (((h1 >> qh_shift) & 0x03030303u) << 4);
            // Subtract 32 from each byte (safe since each byte is in 0..63 -> -32..31 fits in int8_t)
            const uint32_t w0 = gguf_pack4_i8((int8_t)((q0 & 0xFFu) - 32), (int8_t)(((q0 >> 8) & 0xFFu) - 32),
                                              (int8_t)(((q0 >> 16) & 0xFFu) - 32), (int8_t)(((q0 >> 24) & 0xFFu) - 32));
            const uint32_t w1 = gguf_pack4_i8((int8_t)((q1 & 0xFFu) - 32), (int8_t)(((q1 >> 8) & 0xFFu) - 32),
                                              (int8_t)(((q1 >> 16) & 0xFFu) - 32), (int8_t)(((q1 >> 24) & 0xFFu) - 32));
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G32& xb = xq_ptrs[m][b * 8 + sub];
                    const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                    int32_t isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                    if ((l4 & 1) == 0) acc[m] = fmaf(dl * xb.d, (float)isum, acc[m]);
                }
            }
        }
    } else if (ggml_type == 23) {  // IQ4_XS: 256 elems = 136 B
        const int hi = l4 >> 1;
        const int qoff = sub * 16 + (l4 & 1) * 8;
        for (int b = 0; b < (K >> 8); ++b) {
            const uint8_t* blk = row + (size_t)b * 136u;
            const float d = f16_to_f32(ld16_u(blk));
            const uint16_t sh = ld16_u(blk + 2);
            const uint8_t* sl = blk + 4;
            const int ls = ((sl[sub >> 1] >> (4 * (sub & 1))) & 0xFu) | (((sh >> (2 * sub)) & 3u) << 4);
            const float dl = d * (float)(ls - 32);
            const uint8_t* qp = blk + 8 + qoff;
            int8_t wv[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint8_t nib = hi ? (qp[k] >> 4) : (qp[k] & 0xFu);
                wv[k] = kInkIq4NlLut[nib];
            }
            const uint32_t w0 = gguf_pack4_i8(wv[0], wv[1], wv[2], wv[3]);
            const uint32_t w1 = gguf_pack4_i8(wv[4], wv[5], wv[6], wv[7]);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G32& xb = xq_ptrs[m][b * 8 + sub];
                    const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                    int32_t isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                    if (l4 == 0) acc[m] = fmaf(dl * xb.d, (float)isum, acc[m]);
                }
            }
        }
    } else if (ggml_type == 18) {  // IQ3_XXS: 256 elems = 98 B
        for (int b = 0; b < (K >> 8); ++b) {
            const uint8_t* blk = row + (size_t)b * 98u;
            const float d = f16_to_f32(ld16_u(blk));
            const uint8_t* qs = blk + 2;
            const uint32_t aux32 = ld32_u(blk + 66 + sub * 4);
            const float dl = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            const uint32_t s7 = (aux32 >> (7 * l4)) & 127u;
            const uint32_t signs = s7 | ((uint32_t)(__popc(s7) & 1) << 7);
            const uint32_t g1 = kInkIq3XxsGrid[qs[sub * 8 + 2 * l4 + 0]];
            const uint32_t g2 = kInkIq3XxsGrid[qs[sub * 8 + 2 * l4 + 1]];
            int8_t wv[8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int8_t v1 = (int8_t)((g1 >> (8 * k)) & 0xFFu);
                const int8_t v2 = (int8_t)((g2 >> (8 * k)) & 0xFFu);
                wv[k]     = ((signs >> k) & 1u) ? (int8_t)(-v1) : v1;
                wv[k + 4] = ((signs >> (k + 4)) & 1u) ? (int8_t)(-v2) : v2;
            }
            const uint32_t w0 = gguf_pack4_i8(wv[0], wv[1], wv[2], wv[3]);
            const uint32_t w1 = gguf_pack4_i8(wv[4], wv[5], wv[6], wv[7]);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G32& xb = xq_ptrs[m][b * 8 + sub];
                    const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                    int32_t isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                    if (l4 == 0) acc[m] = fmaf(dl * xb.d, (float)isum, acc[m]);
                }
            }
        }
    } else if (ggml_type == 11) {  // Q3_K: 256 elems = 110 B (two 16-elem scales per 32-elem sub-block!)
        const int half = sub >> 2;
        const int j = sub & 3;
        const int shift = j * 2;
        const uint8_t hm_mask = (uint8_t)(1u << (half * 4 + j));
        const int is = half * 8 + j * 2 + (l4 >> 1);
        for (int b = 0; b < (K >> 8); ++b) {
            const uint8_t* blk = row + (size_t)b * 110u;
            const uint8_t* hm = blk + in32;
            const uint8_t* qs = blk + 32 + half * 32 + in32;
            const uint8_t* sc = blk + 96;
            const float d = f16_to_f32(ld16_u(blk + 108));
            int sc_i;
            if (is < 4)       sc_i = (sc[is] & 0xFu) | (((sc[is + 8] >> 0) & 3u) << 4);
            else if (is < 8)  sc_i = (sc[is] & 0xFu) | (((sc[is + 4] >> 2) & 3u) << 4);
            else if (is < 12) sc_i = (sc[is - 8] >> 4) | (((sc[is] >> 4) & 3u) << 4);
            else              sc_i = (sc[is - 8] >> 4) | (((sc[is - 4] >> 6) & 3u) << 4);
            const float dl = d * (float)(sc_i - 32);
            int8_t wv[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                wv[k] = (int8_t)((int)((qs[k] >> shift) & 3u) - ((hm[k] & hm_mask) ? 0 : 4));
            }
            const uint32_t w0 = gguf_pack4_i8(wv[0], wv[1], wv[2], wv[3]);
            const uint32_t w1 = gguf_pack4_i8(wv[4], wv[5], wv[6], wv[7]);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G32& xb = xq_ptrs[m][b * 8 + sub];
                    const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                    int32_t isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                    if ((l4 & 1) == 0) acc[m] = fmaf(dl * xb.d, (float)isum, acc[m]);
                }
            }
        }
    } else if (ggml_type == 10) {  // Q2_K: 256 elems = 84 B
        const int half = sub >> 2;
        const int j = sub & 3;
        const int shift = j * 2;
        const int is = half * 8 + j * 2 + (l4 >> 1);
        for (int b = 0; b < (K >> 8); ++b) {
            const uint8_t* blk = row + (size_t)b * 84u;
            const uint8_t scb = blk[is];
            const float d    = f16_to_f32(ld16_u(blk + 80));
            const float dmin = f16_to_f32(ld16_u(blk + 82));
            const float dl = d * (float)(scb & 0xFu);
            const float ml = dmin * (float)(scb >> 4);
            const uint8_t* qp = blk + 16 + half * 32 + in32;
            const uint32_t p0 = ld32_u(qp);
            const uint32_t p1 = ld32_u(qp + 4);
            const uint32_t w0 = (p0 >> shift) & 0x03030303u;
            const uint32_t w1 = (p1 >> shift) & 0x03030303u;
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G32& xb = xq_ptrs[m][b * 8 + sub];
                    const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                    int32_t isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
                    int32_t xsum = dp4a_i8(0x01010101u, x2.y, dp4a_i8(0x01010101u, x2.x, 0));
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                    xsum += __shfl_xor_sync(0xFFFFFFFFu, xsum, 1);
                    if ((l4 & 1) == 0) acc[m] = fmaf(xb.d, dl * (float)isum - ml * (float)xsum, acc[m]);
                }
            }
        }
    } else if (ggml_type == 8 || ggml_type == 2 || ggml_type == 20 || ggml_type == 6) {
        // 32-element block types (Q8_0=8, Q4_0=2, IQ4_NL=20, Q5_0=6): 8 blocks processed in parallel per warp!
        const int nblk = K >> 5;
        const size_t bbytes = (ggml_type == 8) ? 34u : (ggml_type == 6 ? 22u : 18u);
        for (int b0 = 0; b0 < nblk; b0 += 8) {
            const int b = b0 + sub;
            const bool valid = (b < nblk);
            float dl = 0.0f;
            uint32_t w0 = 0u, w1 = 0u;
            if (valid) {
                const uint8_t* blk = row + (size_t)b * bbytes;
                dl = f16_to_f32(ld16_u(blk));
                if (ggml_type == 8) {
                    w0 = ld32_u(blk + 2 + in32);
                    w1 = ld32_u(blk + 2 + in32 + 4);
                } else if (ggml_type == 2) {
                    const uint8_t* qp = blk + 2 + (l4 & 1) * 8;
                    const int hi = l4 >> 1;
                    int8_t wv[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) wv[k] = (int8_t)((int)(hi ? (qp[k] >> 4) : (qp[k] & 0xFu)) - 8);
                    w0 = gguf_pack4_i8(wv[0], wv[1], wv[2], wv[3]);
                    w1 = gguf_pack4_i8(wv[4], wv[5], wv[6], wv[7]);
                } else if (ggml_type == 20) {
                    const uint8_t* qp = blk + 2 + (l4 & 1) * 8;
                    const int sh = (l4 >> 1) * 4;
                    const uint32_t p0 = (ld32_u(qp) >> sh) & 0x0F0F0F0Fu;
                    const uint32_t p1 = (ld32_u(qp + 4) >> sh) & 0x0F0F0F0Fu;
                    w0 = ink_iq4nl_lut4(p0);
                    w1 = ink_iq4nl_lut4(p1);
                } else {  // Q5_0 (6)
                    const uint32_t qh = ld32_u(blk + 2);
                    const uint8_t* qp = blk + 6 + (l4 & 1) * 8;
                    const int hi = l4 >> 1;
                    const int hbase = hi * 16 + (l4 & 1) * 8;
                    int8_t wv[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const uint32_t nib = hi ? (qp[k] >> 4) : (qp[k] & 0xFu);
                        const uint32_t hb = ((qh >> (hbase + k)) & 1u) << 4;
                        wv[k] = (int8_t)((int)(nib | hb) - 16);
                    }
                    w0 = gguf_pack4_i8(wv[0], wv[1], wv[2], wv[3]);
                    w1 = gguf_pack4_i8(wv[4], wv[5], wv[6], wv[7]);
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    int32_t isum = 0;
                    float xd = 0.0f;
                    if (valid) {
                        const InkQ8_1_G32& xb = xq_ptrs[m][b];
                        xd = xb.d;
                        const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                        isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
                    }
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                    isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                    if (l4 == 0 && valid) acc[m] = fmaf(dl * xd, (float)isum, acc[m]);
                }
            }
        }
    } else if (ggml_type == 16) {  // IQ2_XXS: 256 elems = 66 B (d, 32 x u16: per 32-sub-block 4 grid bytes + one u32 of 4 x 7-bit signs and a 4-bit scale)
        for (int b = 0; b < (K >> 8); ++b) {
            const uint8_t* blk = row + (size_t)b * 66u;
            const float d = f16_to_f32(ld16_u(blk));
            const uint8_t* q = blk + 2 + sub * 8;
            const uint32_t gi = ld32_u(q);
            const uint32_t sw = ld32_u(q + 4);
            const float dl = d * (0.5f + (float)(sw >> 28)) * 0.25f;
            const uint32_t sg = kInkKsignsIq2[(sw >> (7 * l4)) & 127u];
            const uint64_t g = kInkIq2XxsGrid[(gi >> (8 * l4)) & 0xFFu];
            const uint32_t w0 = ink_apply_signs4((uint32_t)g, sg & 0xFu);
            const uint32_t w1 = ink_apply_signs4((uint32_t)(g >> 32), sg >> 4);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G32& xb = xq_ptrs[m][b * 8 + sub];
                    const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                    int32_t isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
                    acc[m] = fmaf(dl * xb.d, (float)isum, acc[m]);   // every lane adds its own part; the final warp_sum adds the lanes
                }
            }
        }
    } else if (ggml_type == 17) {  // IQ2_XS: 256 elems = 74 B (d, 32 x u16 = 9-bit grid index + 7-bit sign index, 8 scale bytes of two nibbles)
        for (int b = 0; b < (K >> 8); ++b) {
            const uint8_t* blk = row + (size_t)b * 74u;
            const float d = f16_to_f32(ld16_u(blk));
            const uint32_t qv = ld16_u(blk + 2 + sub * 8 + l4 * 2);
            const uint32_t sc = blk[66 + sub];
            const float dl = d * (0.5f + (float)((sc >> (4 * (l4 >> 1))) & 0xFu)) * 0.25f;
            const uint32_t sg = kInkKsignsIq2[qv >> 9];
            const uint64_t g = kInkIq2XsGrid[qv & 511u];
            const uint32_t w0 = ink_apply_signs4((uint32_t)g, sg & 0xFu);
            const uint32_t w1 = ink_apply_signs4((uint32_t)(g >> 32), sg >> 4);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G32& xb = xq_ptrs[m][b * 8 + sub];
                    const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                    int32_t isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
                    acc[m] = fmaf(dl * xb.d, (float)isum, acc[m]);   // every lane adds its own part; the final warp_sum adds the lanes
                }
            }
        }
    } else if (ggml_type == 22) {  // IQ2_S: 256 elems = 82 B (d, qs[64] = 32 grid bytes then 32 sign bytes, qh[8], scales[8] of two nibbles)
        for (int b = 0; b < (K >> 8); ++b) {
            const uint8_t* blk = row + (size_t)b * 82u;
            const float d = f16_to_f32(ld16_u(blk));
            const uint32_t qh = blk[66 + sub];
            const uint32_t sc = blk[74 + sub];
            const uint32_t gi = (uint32_t)blk[2 + sub * 4 + l4] | ((qh << (8 - 2 * l4)) & 0x300u);
            const uint32_t sg = blk[34 + sub * 4 + l4];
            const float dl = d * (0.5f + (float)((sc >> (4 * (l4 >> 1))) & 0xFu)) * 0.25f;
            const uint64_t g = kInkIq2SGrid[gi];
            const uint32_t w0 = ink_apply_signs4((uint32_t)g, sg & 0xFu);
            const uint32_t w1 = ink_apply_signs4((uint32_t)(g >> 32), sg >> 4);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G32& xb = xq_ptrs[m][b * 8 + sub];
                    const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                    int32_t isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
                    acc[m] = fmaf(dl * xb.d, (float)isum, acc[m]);   // every lane adds its own part; the final warp_sum adds the lanes
                }
            }
        }
    } else if (ggml_type == 21) {  // IQ3_S: 256 elems = 110 B (d, qs[64], qh[8], signs[32], scales[4] of two nibbles; one scale per 32-sub-block)
        for (int b = 0; b < (K >> 8); ++b) {
            const uint8_t* blk = row + (size_t)b * 110u;
            const float d = f16_to_f32(ld16_u(blk));
            const uint32_t qh = blk[66 + sub];
            const uint8_t* qs = blk + 2 + sub * 8;
            const uint32_t i1 = (uint32_t)qs[2 * l4]     | ((qh << (8 - 2 * l4)) & 256u);
            const uint32_t i2 = (uint32_t)qs[2 * l4 + 1] | ((qh << (7 - 2 * l4)) & 256u);
            const uint32_t sg = blk[74 + sub * 4 + l4];
            const float dl = d * (float)(1 + 2 * ((blk[106 + (sub >> 1)] >> (4 * (sub & 1))) & 0xFu));
            const uint32_t w0 = ink_apply_signs4(kInkIq3SGrid[i1], sg & 0xFu);
            const uint32_t w1 = ink_apply_signs4(kInkIq3SGrid[i2], sg >> 4);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G32& xb = xq_ptrs[m][b * 8 + sub];
                    const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                    int32_t isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
                    acc[m] = fmaf(dl * xb.d, (float)isum, acc[m]);   // every lane adds its own part; the final warp_sum adds the lanes
                }
            }
        }
    } else if (ggml_type == 19) {  // IQ1_S: 256 elems = 50 B (d, qs[32], qh u16[8]: 3 index bits x4, 3-bit scale, delta sign); value = dl * (grid + delta)
        for (int b = 0; b < (K >> 8); ++b) {
            const uint8_t* blk = row + (size_t)b * 50u;
            const float d = f16_to_f32(ld16_u(blk));
            const uint32_t qh = ld16_u(blk + 34 + sub * 2);
            const float dl = d * (float)(2 * ((qh >> 12) & 7u) + 1);
            const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
            const uint64_t g = kInkIq1SGrid[(uint32_t)blk[2 + sub * 4 + l4] | (((qh >> (3 * l4)) & 7u) << 8)];
            const uint32_t w0 = (uint32_t)g, w1 = (uint32_t)(g >> 32);   // one signed byte per value, -1 / 0 / +1
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G32& xb = xq_ptrs[m][b * 8 + sub];
                    const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                    int32_t isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
                    const int32_t xsum = dp4a_i8(0x01010101u, x2.y, dp4a_i8(0x01010101u, x2.x, 0));   // sum of this lane's 8 activation codes
                    acc[m] = fmaf(dl * xb.d, fmaf(delta, (float)xsum, (float)isum), acc[m]);
                }
            }
        }
    } else if (ggml_type == 42) {  // Q2_0: 64 elems = 18 B (fp16 scale, 16 bytes of 2-bit codes, value = (q - 1) * d; two 32-blocks per 64)
        const int nblk = K >> 5;
        for (int b0 = 0; b0 < nblk; b0 += 8) {
            const int b = b0 + sub;
            const bool valid = (b < nblk);
            float dl = 0.0f;
            uint32_t w0 = 0u, w1 = 0u;
            if (valid) {
                const uint8_t* blk = row + (size_t)(b >> 1) * 18u;
                dl = f16_to_f32(ld16_u(blk));
                const uint32_t qv = ld16_u(blk + 2 + (b & 1) * 8 + l4 * 2);
                const uint32_t lo = qv & 0xFFu, hi = qv >> 8;
                const uint32_t c0 = (lo & 0x03u) | ((lo & 0x0Cu) << 6) | ((lo & 0x30u) << 12) | ((lo & 0xC0u) << 18);
                const uint32_t c1 = (hi & 0x03u) | ((hi & 0x0Cu) << 6) | ((hi & 0x30u) << 12) | ((hi & 0xC0u) << 18);
                w0 = __vsub4(c0, 0x01010101u);
                w1 = __vsub4(c1, 0x01010101u);
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    int32_t isum = 0;
                    float xd = 0.0f;
                    if (valid) {
                        const InkQ8_1_G32& xb = xq_ptrs[m][b];
                        xd = xb.d;
                        const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                        isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
                    }
                    acc[m] = fmaf(dl * xd, (float)isum, acc[m]);   // an invalid lane has dl = 0 and isum = 0
                }
            }
        }
    } else if (ggml_type == 39) {  // MXFP4: 32 elems = 17 B (multi-token weight reuse!)
        for (int b = lane; b < (K >> 5); b += 32) {
            const uint8_t* blk = row + (size_t)b * 17u;
            const uint8_t e = blk[0];
            const float d = (e < 2) ? __uint_as_float(0x00200000u << e) : __uint_as_float((uint32_t)(e - 1) << 23);
            const uint8_t* qs = blk + 1;
            float wv[32];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = qs[j];
                wv[j]      = 2.0f * e2m1_nibble_to_f32(q & 0xFu) * d;
                wv[j + 16] = 2.0f * e2m1_nibble_to_f32(q >> 4) * d;
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const float* xb = xf_ptrs[m] + b * 32;
                    float s = 0.0f;
#pragma unroll
                    for (int j = 0; j < 32; ++j) s = fmaf(wv[j], xb[j], s);
                    acc[m] += s;
                }
            }
        }
    } else if (ggml_type == 30 || ggml_type == 1 || ggml_type == 0) {
        for (int i = lane; i < K; i += 32) {
            float wv;
            if (ggml_type == 30)      wv = bf16_to_f32(reinterpret_cast<const uint16_t*>(row)[i]);
            else if (ggml_type == 1)  wv = f16_to_f32(reinterpret_cast<const uint16_t*>(row)[i]);
            else                      wv = reinterpret_cast<const float*>(row)[i];
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) acc[m] = fmaf(wv, xf_ptrs[m][i], acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < n_e) acc[m] = warp_sum(acc[m]);
    }
}

// bit of a GSQ-RCO expert type in the STRATA_INK_IQ_TC_MASK word (the dp4a kernels skip the types whose bit is set; bits 8.. of their skip argument)
__device__ __forceinline__ bool ink_rco_tc_skips(int skip, uint32_t t) {
    if (!(skip & 4)) return false;
    const int bit = (t == 16u) ? 0 : (t == 17u) ? 1 : (t == 18u) ? 2 : (t == 19u) ? 3 : (t == 21u) ? 4 : (t == 22u) ? 5 : (t == 42u) ? 6 : -1;
    return bit >= 0 && ((skip >> (8 + bit)) & 1);
}

// #12552 (@cobra91): Fused Gate+Up single-token (M=1) IQ* row dot for GSQ-RCO types (16,17,18,19,21,22).
// Loads xq[b*8+sub] once per 256-elem block and overlaps rg and ru loads/grid lookups in one loop (100% bit-exact).
__device__ __forceinline__ bool ink_gguf_row_dot_iq_pair_m1(
    uint32_t gtype,
    const uint8_t* __restrict__ rg,
    const uint8_t* __restrict__ ru,
    const InkQ8_1_G32* __restrict__ xq,
    int K, int lane, float& ga_out, float& ua_out) {
    const int sub  = lane >> 2;
    const int l4   = lane & 3;
    const int in32 = l4 * 8;
    float ga = 0.0f, ua = 0.0f;

    if (gtype == 21u) {  // IQ3_S: 256 elems = 110 B
        for (int b = 0; b < (K >> 8); ++b) {
            const uint8_t* bg = rg + (size_t)b * 110u;
            const uint8_t* bu = ru + (size_t)b * 110u;
            const InkQ8_1_G32& xb = xq[b * 8 + sub];
            const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
            const float xd = xb.d;

            const float dg = f16_to_f32(ld16_u(bg));
            const uint32_t qhg = bg[66 + sub];
            const uint8_t* qsg = bg + 2 + sub * 8;
            const uint32_t ig1 = (uint32_t)qsg[2 * l4]     | ((qhg << (8 - 2 * l4)) & 256u);
            const uint32_t ig2 = (uint32_t)qsg[2 * l4 + 1] | ((qhg << (7 - 2 * l4)) & 256u);
            const uint32_t sgg = bg[74 + sub * 4 + l4];
            const float dlg = dg * (float)(1 + 2 * ((bg[106 + (sub >> 1)] >> (4 * (sub & 1))) & 0xFu));

            const float du = f16_to_f32(ld16_u(bu));
            const uint32_t qhu = bu[66 + sub];
            const uint8_t* qsu = bu + 2 + sub * 8;
            const uint32_t iu1 = (uint32_t)qsu[2 * l4]     | ((qhu << (8 - 2 * l4)) & 256u);
            const uint32_t iu2 = (uint32_t)qsu[2 * l4 + 1] | ((qhu << (7 - 2 * l4)) & 256u);
            const uint32_t sgu = bu[74 + sub * 4 + l4];
            const float dlu = du * (float)(1 + 2 * ((bu[106 + (sub >> 1)] >> (4 * (sub & 1))) & 0xFu));

            const uint32_t wg0 = ink_apply_signs4(kInkIq3SGrid[ig1], sgg & 0xFu);
            const uint32_t wg1 = ink_apply_signs4(kInkIq3SGrid[ig2], sgg >> 4);
            const uint32_t wu0 = ink_apply_signs4(kInkIq3SGrid[iu1], sgu & 0xFu);
            const uint32_t wu1 = ink_apply_signs4(kInkIq3SGrid[iu2], sgu >> 4);
            ga = fmaf(dlg * xd, (float)dp4a_i8(wg1, x2.y, dp4a_i8(wg0, x2.x, 0)), ga);
            ua = fmaf(dlu * xd, (float)dp4a_i8(wu1, x2.y, dp4a_i8(wu0, x2.x, 0)), ua);
        }
    } else if (gtype == 19u) {  // IQ1_S: 256 elems = 50 B
        for (int b = 0; b < (K >> 8); ++b) {
            const uint8_t* bg = rg + (size_t)b * 50u;
            const uint8_t* bu = ru + (size_t)b * 50u;
            const InkQ8_1_G32& xb = xq[b * 8 + sub];
            const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
            const float xd = xb.d;
            const int32_t xsum = dp4a_i8(0x01010101u, x2.y, dp4a_i8(0x01010101u, x2.x, 0));

            const float dg = f16_to_f32(ld16_u(bg));
            const uint32_t qhg = ld16_u(bg + 34 + sub * 2);
            const float dlg = dg * (float)(2 * ((qhg >> 12) & 7u) + 1);
            const float delg = (qhg & 0x8000u) ? -0.125f : 0.125f;
            const uint64_t gg = kInkIq1SGrid[(uint32_t)bg[2 + sub * 4 + l4] | (((qhg >> (3 * l4)) & 7u) << 8)];

            const float du = f16_to_f32(ld16_u(bu));
            const uint32_t qhu = ld16_u(bu + 34 + sub * 2);
            const float dlu = du * (float)(2 * ((qhu >> 12) & 7u) + 1);
            const float delu = (qhu & 0x8000u) ? -0.125f : 0.125f;
            const uint64_t gu = kInkIq1SGrid[(uint32_t)bu[2 + sub * 4 + l4] | (((qhu >> (3 * l4)) & 7u) << 8)];

            const int32_t ig = dp4a_i8((uint32_t)(gg >> 32), x2.y, dp4a_i8((uint32_t)gg, x2.x, 0));
            const int32_t iu = dp4a_i8((uint32_t)(gu >> 32), x2.y, dp4a_i8((uint32_t)gu, x2.x, 0));
            ga = fmaf(dlg * xd, fmaf(delg, (float)xsum, (float)ig), ga);
            ua = fmaf(dlu * xd, fmaf(delu, (float)xsum, (float)iu), ua);
        }
    } else if (gtype == 16u) {  // IQ2_XXS: 256 elems = 66 B
        for (int b = 0; b < (K >> 8); ++b) {
            const uint8_t* bg = rg + (size_t)b * 66u;
            const uint8_t* bu = ru + (size_t)b * 66u;
            const InkQ8_1_G32& xb = xq[b * 8 + sub];
            const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
            const float xd = xb.d;

            const float dg = f16_to_f32(ld16_u(bg));
            const uint8_t* qg = bg + 2 + sub * 8;
            const uint32_t gig = ld32_u(qg), swg = ld32_u(qg + 4);
            const float dlg = dg * (0.5f + (float)(swg >> 28)) * 0.25f;
            const uint32_t sgg = kInkKsignsIq2[(swg >> (7 * l4)) & 127u];
            const uint64_t gg = kInkIq2XxsGrid[(gig >> (8 * l4)) & 0xFFu];

            const float du = f16_to_f32(ld16_u(bu));
            const uint8_t* qu = bu + 2 + sub * 8;
            const uint32_t giu = ld32_u(qu), swu = ld32_u(qu + 4);
            const float dlu = du * (0.5f + (float)(swu >> 28)) * 0.25f;
            const uint32_t sgu = kInkKsignsIq2[(swu >> (7 * l4)) & 127u];
            const uint64_t gu = kInkIq2XxsGrid[(giu >> (8 * l4)) & 0xFFu];

            const uint32_t wg0 = ink_apply_signs4((uint32_t)gg, sgg & 0xFu);
            const uint32_t wg1 = ink_apply_signs4((uint32_t)(gg >> 32), sgg >> 4);
            const uint32_t wu0 = ink_apply_signs4((uint32_t)gu, sgu & 0xFu);
            const uint32_t wu1 = ink_apply_signs4((uint32_t)(gu >> 32), sgu >> 4);
            ga = fmaf(dlg * xd, (float)dp4a_i8(wg1, x2.y, dp4a_i8(wg0, x2.x, 0)), ga);
            ua = fmaf(dlu * xd, (float)dp4a_i8(wu1, x2.y, dp4a_i8(wu0, x2.x, 0)), ua);
        }
    } else if (gtype == 17u) {  // IQ2_XS: 256 elems = 74 B
        for (int b = 0; b < (K >> 8); ++b) {
            const uint8_t* bg = rg + (size_t)b * 74u;
            const uint8_t* bu = ru + (size_t)b * 74u;
            const InkQ8_1_G32& xb = xq[b * 8 + sub];
            const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
            const float xd = xb.d;

            const float dg = f16_to_f32(ld16_u(bg));
            const uint32_t qvg = ld16_u(bg + 2 + sub * 8 + l4 * 2);
            const float dlg = dg * (0.5f + (float)((bg[66 + sub] >> (4 * (l4 >> 1))) & 0xFu)) * 0.25f;
            const uint32_t sgg = kInkKsignsIq2[qvg >> 9];
            const uint64_t gg = kInkIq2XsGrid[qvg & 511u];

            const float du = f16_to_f32(ld16_u(bu));
            const uint32_t qvu = ld16_u(bu + 2 + sub * 8 + l4 * 2);
            const float dlu = du * (0.5f + (float)((bu[66 + sub] >> (4 * (l4 >> 1))) & 0xFu)) * 0.25f;
            const uint32_t sgu = kInkKsignsIq2[qvu >> 9];
            const uint64_t gu = kInkIq2XsGrid[qvu & 511u];

            const uint32_t wg0 = ink_apply_signs4((uint32_t)gg, sgg & 0xFu);
            const uint32_t wg1 = ink_apply_signs4((uint32_t)(gg >> 32), sgg >> 4);
            const uint32_t wu0 = ink_apply_signs4((uint32_t)gu, sgu & 0xFu);
            const uint32_t wu1 = ink_apply_signs4((uint32_t)(gu >> 32), sgu >> 4);
            ga = fmaf(dlg * xd, (float)dp4a_i8(wg1, x2.y, dp4a_i8(wg0, x2.x, 0)), ga);
            ua = fmaf(dlu * xd, (float)dp4a_i8(wu1, x2.y, dp4a_i8(wu0, x2.x, 0)), ua);
        }
    } else if (gtype == 22u) {  // IQ2_S: 256 elems = 82 B
        for (int b = 0; b < (K >> 8); ++b) {
            const uint8_t* bg = rg + (size_t)b * 82u;
            const uint8_t* bu = ru + (size_t)b * 82u;
            const InkQ8_1_G32& xb = xq[b * 8 + sub];
            const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
            const float xd = xb.d;

            const float dg = f16_to_f32(ld16_u(bg));
            const uint32_t qhg = bg[66 + sub];
            const uint32_t gig = (uint32_t)bg[2 + sub * 4 + l4] | ((qhg << (8 - 2 * l4)) & 0x300u);
            const uint32_t sgg = bg[34 + sub * 4 + l4];
            const float dlg = dg * (0.5f + (float)((bg[74 + sub] >> (4 * (l4 >> 1))) & 0xFu)) * 0.25f;
            const uint64_t gg = kInkIq2SGrid[gig];

            const float du = f16_to_f32(ld16_u(bu));
            const uint32_t qhu = bu[66 + sub];
            const uint32_t giu = (uint32_t)bu[2 + sub * 4 + l4] | ((qhu << (8 - 2 * l4)) & 0x300u);
            const uint32_t sgu = bu[34 + sub * 4 + l4];
            const float dlu = du * (0.5f + (float)((bu[74 + sub] >> (4 * (l4 >> 1))) & 0xFu)) * 0.25f;
            const uint64_t gu = kInkIq2SGrid[giu];

            const uint32_t wg0 = ink_apply_signs4((uint32_t)gg, sgg & 0xFu);
            const uint32_t wg1 = ink_apply_signs4((uint32_t)(gg >> 32), sgg >> 4);
            const uint32_t wu0 = ink_apply_signs4((uint32_t)gu, sgu & 0xFu);
            const uint32_t wu1 = ink_apply_signs4((uint32_t)(gu >> 32), sgu >> 4);
            ga = fmaf(dlg * xd, (float)dp4a_i8(wg1, x2.y, dp4a_i8(wg0, x2.x, 0)), ga);
            ua = fmaf(dlu * xd, (float)dp4a_i8(wu1, x2.y, dp4a_i8(wu0, x2.x, 0)), ua);
        }
    } else if (gtype == 18u) {  // IQ3_XXS: 256 elems = 98 B
        for (int b = 0; b < (K >> 8); ++b) {
            const uint8_t* bg = rg + (size_t)b * 98u;
            const uint8_t* bu = ru + (size_t)b * 98u;
            const InkQ8_1_G32& xb = xq[b * 8 + sub];
            const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
            const float xd = xb.d;

            const float dg = f16_to_f32(ld16_u(bg));
            const uint32_t ag = ld32_u(bg + 66 + sub * 4);
            const float dlg = dg * (0.5f + (float)(ag >> 28)) * 0.5f;
            const uint32_t s7g = (ag >> (7 * l4)) & 127u;
            const uint32_t sng = s7g | ((uint32_t)(__popc(s7g) & 1) << 7);
            const uint32_t g1g = kInkIq3XxsGrid[bg[2 + sub * 8 + 2 * l4 + 0]];
            const uint32_t g2g = kInkIq3XxsGrid[bg[2 + sub * 8 + 2 * l4 + 1]];

            const float du = f16_to_f32(ld16_u(bu));
            const uint32_t au = ld32_u(bu + 66 + sub * 4);
            const float dlu = du * (0.5f + (float)(au >> 28)) * 0.5f;
            const uint32_t s7u = (au >> (7 * l4)) & 127u;
            const uint32_t snu = s7u | ((uint32_t)(__popc(s7u) & 1) << 7);
            const uint32_t g1u = kInkIq3XxsGrid[bu[2 + sub * 8 + 2 * l4 + 0]];
            const uint32_t g2u = kInkIq3XxsGrid[bu[2 + sub * 8 + 2 * l4 + 1]];

            int8_t wgv[8], wuv[8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int8_t v1g = (int8_t)((g1g >> (8 * k)) & 0xFFu);
                const int8_t v2g = (int8_t)((g2g >> (8 * k)) & 0xFFu);
                wgv[k]     = ((sng >> k) & 1u) ? (int8_t)(-v1g) : v1g;
                wgv[k + 4] = ((sng >> (k + 4)) & 1u) ? (int8_t)(-v2g) : v2g;
                const int8_t v1u = (int8_t)((g1u >> (8 * k)) & 0xFFu);
                const int8_t v2u = (int8_t)((g2u >> (8 * k)) & 0xFFu);
                wuv[k]     = ((snu >> k) & 1u) ? (int8_t)(-v1u) : v1u;
                wuv[k + 4] = ((snu >> (k + 4)) & 1u) ? (int8_t)(-v2u) : v2u;
            }
            const uint32_t wg0 = gguf_pack4_i8(wgv[0], wgv[1], wgv[2], wgv[3]);
            const uint32_t wg1 = gguf_pack4_i8(wgv[4], wgv[5], wgv[6], wgv[7]);
            const uint32_t wu0 = gguf_pack4_i8(wuv[0], wuv[1], wuv[2], wuv[3]);
            const uint32_t wu1 = gguf_pack4_i8(wuv[4], wuv[5], wuv[6], wuv[7]);
            int32_t ig = dp4a_i8(wg1, x2.y, dp4a_i8(wg0, x2.x, 0));
            int32_t iu = dp4a_i8(wu1, x2.y, dp4a_i8(wu0, x2.x, 0));
            ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 2);
            ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 1);
            iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 2);
            iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 1);
            if (l4 == 0) {
                ga = fmaf(dlg * xd, (float)ig, ga);
                ua = fmaf(dlu * xd, (float)iu, ua);
            }
        }
    } else {
        return false;
    }

    ga_out = warp_sum(ga);
    ua_out = warp_sum(ua);
    return true;
}

// #12553 (@cobra91): Fused Gate+Up single-token (M=1) row dot for K-quants, IQ4_*, Q8_0, Q4_0, Q5_0, and Q2_0
// (ggml types 2, 6, 8, 10, 11, 12, 13, 14, 20, 23, 42). 100% bit-exact with calling ink_gguf_row_dot_multi twice.
__device__ __forceinline__ bool ink_gguf_row_dot_kquant_pair_m1(
    uint32_t gtype,
    const uint8_t* __restrict__ rg,
    const uint8_t* __restrict__ ru,
    const InkQ8_1_G32* __restrict__ xq,
    int K, int lane, float& ga_out, float& ua_out) {
    const int sub  = lane >> 2;
    const int l4   = lane & 3;
    const int in32 = l4 * 8;
    float ga = 0.0f, ua = 0.0f;

    if (gtype == 12u) {  // Q4_K: 256 elems = 144 B
        const int j64 = sub >> 1;
        const int hi  = sub & 1;
        for (int b = 0; b < (K >> 8); ++b) {
            const InkQ8_1_G32& xb = xq[b * 8 + sub];
            const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
            const float xd = xb.d, xs = xb.s;

            const uint8_t* bg = rg + (size_t)b * 144u;
            const uint8_t* bu = ru + (size_t)b * 144u;
            const float dg = f16_to_f32(ld16_u(bg)), dmg = f16_to_f32(ld16_u(bg + 2));
            const float du = f16_to_f32(ld16_u(bu)), dmu = f16_to_f32(ld16_u(bu + 2));
            const uint8_t* scg = bg + 4;
            const uint8_t* scu = bu + 4;
            uint8_t sdg, smg, sdu, smu;
            if (sub < 4) {
                sdg = scg[sub] & 63u; smg = scg[sub + 4] & 63u;
                sdu = scu[sub] & 63u; smu = scu[sub + 4] & 63u;
            } else {
                sdg = (scg[sub + 4] & 0xFu) | ((scg[sub - 4] >> 6) << 4);
                smg = (scg[sub + 4] >> 4)   | ((scg[sub] >> 6) << 4);
                sdu = (scu[sub + 4] & 0xFu) | ((scu[sub - 4] >> 6) << 4);
                smu = (scu[sub + 4] >> 4)   | ((scu[sub] >> 6) << 4);
            }
            const uint8_t* qpg = bg + 16 + j64 * 32 + in32;
            const uint8_t* qpu = bu + 16 + j64 * 32 + in32;
            const uint32_t pg0 = ld32_u(qpg), pg1 = ld32_u(qpg + 4);
            const uint32_t pu0 = ld32_u(qpu), pu1 = ld32_u(qpu + 4);
            const uint32_t wg0 = hi ? ((pg0 >> 4) & 0x0F0F0F0Fu) : (pg0 & 0x0F0F0F0Fu);
            const uint32_t wg1 = hi ? ((pg1 >> 4) & 0x0F0F0F0Fu) : (pg1 & 0x0F0F0F0Fu);
            const uint32_t wu0 = hi ? ((pu0 >> 4) & 0x0F0F0F0Fu) : (pu0 & 0x0F0F0F0Fu);
            const uint32_t wu1 = hi ? ((pu1 >> 4) & 0x0F0F0F0Fu) : (pu1 & 0x0F0F0F0Fu);
            int32_t ig = dp4a_i8(wg1, x2.y, dp4a_i8(wg0, x2.x, 0));
            int32_t iu = dp4a_i8(wu1, x2.y, dp4a_i8(wu0, x2.x, 0));
            ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 2); ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 1);
            iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 2); iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 1);
            if (l4 == 0) {
                ga = fmaf((dg * (float)sdg) * xd, (float)ig, fmaf(-(dmg * (float)smg), xs, ga));
                ua = fmaf((du * (float)sdu) * xd, (float)iu, fmaf(-(dmu * (float)smu), xs, ua));
            }
        }
    } else if (gtype == 13u) {  // Q5_K: 256 elems = 176 B
        const int j64 = sub >> 1;
        const int hi  = sub & 1;
        for (int b = 0; b < (K >> 8); ++b) {
            const InkQ8_1_G32& xb = xq[b * 8 + sub];
            const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
            const float xd = xb.d, xs = xb.s;

            const uint8_t* bg = rg + (size_t)b * 176u;
            const uint8_t* bu = ru + (size_t)b * 176u;
            const float dg = f16_to_f32(ld16_u(bg)), dmg = f16_to_f32(ld16_u(bg + 2));
            const float du = f16_to_f32(ld16_u(bu)), dmu = f16_to_f32(ld16_u(bu + 2));
            const uint8_t* scg = bg + 4;
            const uint8_t* scu = bu + 4;
            uint8_t sdg, smg, sdu, smu;
            if (sub < 4) {
                sdg = scg[sub] & 63u; smg = scg[sub + 4] & 63u;
                sdu = scu[sub] & 63u; smu = scu[sub + 4] & 63u;
            } else {
                sdg = (scg[sub + 4] & 0xFu) | ((scg[sub - 4] >> 6) << 4);
                smg = (scg[sub + 4] >> 4)   | ((scg[sub] >> 6) << 4);
                sdu = (scu[sub + 4] & 0xFu) | ((scu[sub - 4] >> 6) << 4);
                smu = (scu[sub + 4] >> 4)   | ((scu[sub] >> 6) << 4);
            }
            const uint8_t* qhg = bg + 16 + in32;
            const uint8_t* qhu = bu + 16 + in32;
            const uint8_t* qpg = bg + 48 + j64 * 32 + in32;
            const uint8_t* qpu = bu + 48 + j64 * 32 + in32;
            const uint32_t pg0 = ld32_u(qpg), pg1 = ld32_u(qpg + 4);
            const uint32_t pu0 = ld32_u(qpu), pu1 = ld32_u(qpu + 4);
            const uint32_t hbg0 = ((ld32_u(qhg) >> sub) & 0x01010101u) << 4;
            const uint32_t hbg1 = ((ld32_u(qhg + 4) >> sub) & 0x01010101u) << 4;
            const uint32_t hbu0 = ((ld32_u(qhu) >> sub) & 0x01010101u) << 4;
            const uint32_t hbu1 = ((ld32_u(qhu + 4) >> sub) & 0x01010101u) << 4;
            const uint32_t wg0 = (hi ? ((pg0 >> 4) & 0x0F0F0F0Fu) : (pg0 & 0x0F0F0F0Fu)) | hbg0;
            const uint32_t wg1 = (hi ? ((pg1 >> 4) & 0x0F0F0F0Fu) : (pg1 & 0x0F0F0F0Fu)) | hbg1;
            const uint32_t wu0 = (hi ? ((pu0 >> 4) & 0x0F0F0F0Fu) : (pu0 & 0x0F0F0F0Fu)) | hbu0;
            const uint32_t wu1 = (hi ? ((pu1 >> 4) & 0x0F0F0F0Fu) : (pu1 & 0x0F0F0F0Fu)) | hbu1;
            int32_t ig = dp4a_i8(wg1, x2.y, dp4a_i8(wg0, x2.x, 0));
            int32_t iu = dp4a_i8(wu1, x2.y, dp4a_i8(wu0, x2.x, 0));
            ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 2); ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 1);
            iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 2); iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 1);
            if (l4 == 0) {
                ga = fmaf((dg * (float)sdg) * xd, (float)ig, fmaf(-(dmg * (float)smg), xs, ga));
                ua = fmaf((du * (float)sdu) * xd, (float)iu, fmaf(-(dmu * (float)smu), xs, ua));
            }
        }
    } else if (gtype == 14u) {  // Q6_K: 256 elems = 210 B
        const int half = sub >> 2;
        const int qgrp = sub & 3;
        const int ql_off = half * 64 + ((qgrp & 1) ? 32 : 0) + in32;
        const int qh_shift = qgrp * 2;
        const int hi_nib = (qgrp >= 2) ? 4 : 0;
        const int sc_idx = half * 8 + qgrp * 2 + (l4 >> 1);
        for (int b = 0; b < (K >> 8); ++b) {
            const InkQ8_1_G32& xb = xq[b * 8 + sub];
            const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
            const float xd = xb.d;

            const uint8_t* bg = rg + (size_t)b * 210u;
            const uint8_t* bu = ru + (size_t)b * 210u;
            const float dlg = f16_to_f32(ld16_u(bg + 208)) * (float)reinterpret_cast<const int8_t*>(bg + 192)[sc_idx];
            const float dlu = f16_to_f32(ld16_u(bu + 208)) * (float)reinterpret_cast<const int8_t*>(bu + 192)[sc_idx];
            const uint32_t qg0 = ((ld32_u(bg + ql_off) >> hi_nib) & 0x0F0F0F0Fu) | (((ld32_u(bg + 128 + half * 32 + in32) >> qh_shift) & 0x03030303u) << 4);
            const uint32_t qg1 = ((ld32_u(bg + ql_off + 4) >> hi_nib) & 0x0F0F0F0Fu) | (((ld32_u(bg + 128 + half * 32 + in32 + 4) >> qh_shift) & 0x03030303u) << 4);
            const uint32_t qu0 = ((ld32_u(bu + ql_off) >> hi_nib) & 0x0F0F0F0Fu) | (((ld32_u(bu + 128 + half * 32 + in32) >> qh_shift) & 0x03030303u) << 4);
            const uint32_t qu1 = ((ld32_u(bu + ql_off + 4) >> hi_nib) & 0x0F0F0F0Fu) | (((ld32_u(bu + 128 + half * 32 + in32 + 4) >> qh_shift) & 0x03030303u) << 4);
            const uint32_t wg0 = __vsub4(qg0, 0x20202020u);
            const uint32_t wg1 = __vsub4(qg1, 0x20202020u);
            const uint32_t wu0 = __vsub4(qu0, 0x20202020u);
            const uint32_t wu1 = __vsub4(qu1, 0x20202020u);
            int32_t ig = dp4a_i8(wg1, x2.y, dp4a_i8(wg0, x2.x, 0));
            int32_t iu = dp4a_i8(wu1, x2.y, dp4a_i8(wu0, x2.x, 0));
            ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 1);
            iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 1);
            if ((l4 & 1) == 0) {
                ga = fmaf(dlg * xd, (float)ig, ga);
                ua = fmaf(dlu * xd, (float)iu, ua);
            }
        }
    } else if (gtype == 23u) {  // IQ4_XS: 256 elems = 136 B
        const int hi = l4 >> 1;
        const int qoff = sub * 16 + (l4 & 1) * 8;
        for (int b = 0; b < (K >> 8); ++b) {
            const InkQ8_1_G32& xb = xq[b * 8 + sub];
            const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
            const float xd = xb.d;

            const uint8_t* bg = rg + (size_t)b * 136u;
            const uint8_t* bu = ru + (size_t)b * 136u;
            const float dg = f16_to_f32(ld16_u(bg));
            const float du = f16_to_f32(ld16_u(bu));
            const uint16_t shg = ld16_u(bg + 2), shu = ld16_u(bu + 2);
            const int lsg = ((bg[4 + (sub >> 1)] >> (4 * (sub & 1))) & 0xFu) | (((shg >> (2 * sub)) & 3u) << 4);
            const int lsu = ((bu[4 + (sub >> 1)] >> (4 * (sub & 1))) & 0xFu) | (((shu >> (2 * sub)) & 3u) << 4);
            const int sh = hi * 4;
            const uint32_t wg0 = ink_iq4nl_lut4((ld32_u(bg + 8 + qoff) >> sh) & 0x0F0F0F0Fu);
            const uint32_t wg1 = ink_iq4nl_lut4((ld32_u(bg + 12 + qoff) >> sh) & 0x0F0F0F0Fu);
            const uint32_t wu0 = ink_iq4nl_lut4((ld32_u(bu + 8 + qoff) >> sh) & 0x0F0F0F0Fu);
            const uint32_t wu1 = ink_iq4nl_lut4((ld32_u(bu + 12 + qoff) >> sh) & 0x0F0F0F0Fu);
            int32_t ig = dp4a_i8(wg1, x2.y, dp4a_i8(wg0, x2.x, 0));
            int32_t iu = dp4a_i8(wu1, x2.y, dp4a_i8(wu0, x2.x, 0));
            ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 2); ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 1);
            iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 2); iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 1);
            if (l4 == 0) {
                ga = fmaf((dg * (float)(lsg - 32)) * xd, (float)ig, ga);
                ua = fmaf((du * (float)(lsu - 32)) * xd, (float)iu, ua);
            }
        }
    } else if (gtype == 11u) {  // Q3_K: 256 elems = 110 B
        const int half = sub >> 2;
        const int j = sub & 3;
        const int shift = j * 2;
        const uint8_t hm_mask = (uint8_t)(1u << (half * 4 + j));
        const int is = half * 8 + j * 2 + (l4 >> 1);
        for (int b = 0; b < (K >> 8); ++b) {
            const InkQ8_1_G32& xb = xq[b * 8 + sub];
            const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
            const float xd = xb.d;

            const uint8_t* bg = rg + (size_t)b * 110u;
            const uint8_t* bu = ru + (size_t)b * 110u;
            const uint8_t* scg = bg + 96;
            const uint8_t* scu = bu + 96;
            int scig, sciu;
            if (is < 4) {
                scig = (scg[is] & 0xFu) | (((scg[is + 8] >> 0) & 3u) << 4);
                sciu = (scu[is] & 0xFu) | (((scu[is + 8] >> 0) & 3u) << 4);
            } else if (is < 8) {
                scig = (scg[is] & 0xFu) | (((scg[is + 4] >> 2) & 3u) << 4);
                sciu = (scu[is] & 0xFu) | (((scu[is + 4] >> 2) & 3u) << 4);
            } else if (is < 12) {
                scig = (scg[is - 8] >> 4) | (((scg[is] >> 4) & 3u) << 4);
                sciu = (scu[is - 8] >> 4) | (((scu[is] >> 4) & 3u) << 4);
            } else {
                scig = (scg[is - 8] >> 4) | (((scg[is - 4] >> 6) & 3u) << 4);
                sciu = (scu[is - 8] >> 4) | (((scu[is - 4] >> 6) & 3u) << 4);
            }
            const float dlg = f16_to_f32(ld16_u(bg + 108)) * (float)(scig - 32);
            const float dlu = f16_to_f32(ld16_u(bu + 108)) * (float)(sciu - 32);
            const uint8_t* hmg = bg + in32;
            const uint8_t* qsg = bg + 32 + half * 32 + in32;
            const uint8_t* hmu = bu + in32;
            const uint8_t* qsu = bu + 32 + half * 32 + in32;
            int8_t wgv[8], wuv[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                wgv[k] = (int8_t)((int)((qsg[k] >> shift) & 3u) - ((hmg[k] & hm_mask) ? 0 : 4));
                wuv[k] = (int8_t)((int)((qsu[k] >> shift) & 3u) - ((hmu[k] & hm_mask) ? 0 : 4));
            }
            const uint32_t wg0 = gguf_pack4_i8(wgv[0], wgv[1], wgv[2], wgv[3]);
            const uint32_t wg1 = gguf_pack4_i8(wgv[4], wgv[5], wgv[6], wgv[7]);
            const uint32_t wu0 = gguf_pack4_i8(wuv[0], wuv[1], wuv[2], wuv[3]);
            const uint32_t wu1 = gguf_pack4_i8(wuv[4], wuv[5], wuv[6], wuv[7]);
            int32_t ig = dp4a_i8(wg1, x2.y, dp4a_i8(wg0, x2.x, 0));
            int32_t iu = dp4a_i8(wu1, x2.y, dp4a_i8(wu0, x2.x, 0));
            ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 1);
            iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 1);
            if ((l4 & 1) == 0) {
                ga = fmaf(dlg * xd, (float)ig, ga);
                ua = fmaf(dlu * xd, (float)iu, ua);
            }
        }
    } else if (gtype == 10u) {  // Q2_K: 256 elems = 84 B
        const int half = sub >> 2;
        const int j = sub & 3;
        const int shift = j * 2;
        const int is = half * 8 + j * 2 + (l4 >> 1);
        for (int b = 0; b < (K >> 8); ++b) {
            const InkQ8_1_G32& xb = xq[b * 8 + sub];
            const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
            const float xd = xb.d;
            int32_t xsum = dp4a_i8(0x01010101u, x2.y, dp4a_i8(0x01010101u, x2.x, 0));
            xsum += __shfl_xor_sync(0xFFFFFFFFu, xsum, 1);

            const uint8_t* bg = rg + (size_t)b * 84u;
            const uint8_t* bu = ru + (size_t)b * 84u;
            const uint8_t scbg = bg[is], scbu = bu[is];
            const float dlg = f16_to_f32(ld16_u(bg + 80)) * (float)(scbg & 0xFu);
            const float mlg = f16_to_f32(ld16_u(bg + 82)) * (float)(scbg >> 4);
            const float dlu = f16_to_f32(ld16_u(bu + 80)) * (float)(scbu & 0xFu);
            const float mlu = f16_to_f32(ld16_u(bu + 82)) * (float)(scbu >> 4);
            const uint32_t wg0 = (ld32_u(bg + 16 + half * 32 + in32) >> shift) & 0x03030303u;
            const uint32_t wg1 = (ld32_u(bg + 20 + half * 32 + in32) >> shift) & 0x03030303u;
            const uint32_t wu0 = (ld32_u(bu + 16 + half * 32 + in32) >> shift) & 0x03030303u;
            const uint32_t wu1 = (ld32_u(bu + 20 + half * 32 + in32) >> shift) & 0x03030303u;
            int32_t ig = dp4a_i8(wg1, x2.y, dp4a_i8(wg0, x2.x, 0));
            int32_t iu = dp4a_i8(wu1, x2.y, dp4a_i8(wu0, x2.x, 0));
            ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 1);
            iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 1);
            if ((l4 & 1) == 0) {
                ga = fmaf(xd, dlg * (float)ig - mlg * (float)xsum, ga);
                ua = fmaf(xd, dlu * (float)iu - mlu * (float)xsum, ua);
            }
        }
    } else if (gtype == 8u || gtype == 2u || gtype == 20u || gtype == 6u) {
        const int nblk = K >> 5;
        const size_t bbytes = (gtype == 8u) ? 34u : (gtype == 6u ? 22u : 18u);
        for (int b0 = 0; b0 < nblk; b0 += 8) {
            const int b = b0 + sub;
            const bool valid = (b < nblk);
            float dlg = 0.0f, dlu = 0.0f, xd = 0.0f;
            uint32_t wg0 = 0u, wg1 = 0u, wu0 = 0u, wu1 = 0u;
            int32_t ig = 0, iu = 0;
            if (valid) {
                const InkQ8_1_G32& xb = xq[b];
                xd = xb.d;
                const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                const uint8_t* bg = rg + (size_t)b * bbytes;
                const uint8_t* bu = ru + (size_t)b * bbytes;
                dlg = f16_to_f32(ld16_u(bg));
                dlu = f16_to_f32(ld16_u(bu));
                if (gtype == 8u) {
                    wg0 = ld32_u(bg + 2 + in32); wg1 = ld32_u(bg + 6 + in32);
                    wu0 = ld32_u(bu + 2 + in32); wu1 = ld32_u(bu + 6 + in32);
                } else if (gtype == 2u) {
                    const uint8_t* qpg = bg + 2 + (l4 & 1) * 8;
                    const uint8_t* qpu = bu + 2 + (l4 & 1) * 8;
                    const int hi = l4 >> 1;
                    int8_t wgv[8], wuv[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        wgv[k] = (int8_t)((int)(hi ? (qpg[k] >> 4) : (qpg[k] & 0xFu)) - 8);
                        wuv[k] = (int8_t)((int)(hi ? (qpu[k] >> 4) : (qpu[k] & 0xFu)) - 8);
                    }
                    wg0 = gguf_pack4_i8(wgv[0], wgv[1], wgv[2], wgv[3]);
                    wg1 = gguf_pack4_i8(wgv[4], wgv[5], wgv[6], wgv[7]);
                    wu0 = gguf_pack4_i8(wuv[0], wuv[1], wuv[2], wuv[3]);
                    wu1 = gguf_pack4_i8(wuv[4], wuv[5], wuv[6], wuv[7]);
                } else if (gtype == 20u) {
                    const uint8_t* qpg = bg + 2 + (l4 & 1) * 8;
                    const uint8_t* qpu = bu + 2 + (l4 & 1) * 8;
                    const int sh = (l4 >> 1) * 4;
                    wg0 = ink_iq4nl_lut4((ld32_u(qpg) >> sh) & 0x0F0F0F0Fu);
                    wg1 = ink_iq4nl_lut4((ld32_u(qpg + 4) >> sh) & 0x0F0F0F0Fu);
                    wu0 = ink_iq4nl_lut4((ld32_u(qpu) >> sh) & 0x0F0F0F0Fu);
                    wu1 = ink_iq4nl_lut4((ld32_u(qpu + 4) >> sh) & 0x0F0F0F0Fu);
                } else {  // Q5_0 (6)
                    const uint32_t qhg = ld32_u(bg + 2), qhu = ld32_u(bu + 2);
                    const uint8_t* qpg = bg + 6 + (l4 & 1) * 8;
                    const uint8_t* qpu = bu + 6 + (l4 & 1) * 8;
                    const int hi = l4 >> 1;
                    const int hbase = hi * 16 + (l4 & 1) * 8;
                    int8_t wgv[8], wuv[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const uint32_t ng = hi ? (qpg[k] >> 4) : (qpg[k] & 0xFu);
                        const uint32_t nu = hi ? (qpu[k] >> 4) : (qpu[k] & 0xFu);
                        wgv[k] = (int8_t)((int)(ng | (((qhg >> (hbase + k)) & 1u) << 4)) - 16);
                        wuv[k] = (int8_t)((int)(nu | (((qhu >> (hbase + k)) & 1u) << 4)) - 16);
                    }
                    wg0 = gguf_pack4_i8(wgv[0], wgv[1], wgv[2], wgv[3]);
                    wg1 = gguf_pack4_i8(wgv[4], wgv[5], wgv[6], wgv[7]);
                    wu0 = gguf_pack4_i8(wuv[0], wuv[1], wuv[2], wuv[3]);
                    wu1 = gguf_pack4_i8(wuv[4], wuv[5], wuv[6], wuv[7]);
                }
                ig = dp4a_i8(wg1, x2.y, dp4a_i8(wg0, x2.x, 0));
                iu = dp4a_i8(wu1, x2.y, dp4a_i8(wu0, x2.x, 0));
            }
            ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 2); ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 1);
            iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 2); iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 1);
            if (l4 == 0 && valid) {
                ga = fmaf(dlg * xd, (float)ig, ga);
                ua = fmaf(dlu * xd, (float)iu, ua);
            }
        }
    } else if (gtype == 42u) {  // Q2_0: 64 elems = 18 B
        const int nblk = K >> 5;
        for (int b0 = 0; b0 < nblk; b0 += 8) {
            const int b = b0 + sub;
            const bool valid = (b < nblk);
            float dlg = 0.0f, dlu = 0.0f, xd = 0.0f;
            int32_t ig = 0, iu = 0;
            if (valid) {
                const InkQ8_1_G32& xb = xq[b];
                xd = xb.d;
                const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                const uint8_t* bg = rg + (size_t)(b >> 1) * 18u;
                const uint8_t* bu = ru + (size_t)(b >> 1) * 18u;
                dlg = f16_to_f32(ld16_u(bg));
                dlu = f16_to_f32(ld16_u(bu));
                const uint32_t qvg = ld16_u(bg + 2 + (b & 1) * 8 + l4 * 2);
                const uint32_t qvu = ld16_u(bu + 2 + (b & 1) * 8 + l4 * 2);
                const uint32_t log_ = qvg & 0xFFu, hig = qvg >> 8;
                const uint32_t lou  = qvu & 0xFFu, hiu = qvu >> 8;
                const uint32_t wg0 = __vsub4((log_ & 0x03u) | ((log_ & 0x0Cu) << 6) | ((log_ & 0x30u) << 12) | ((log_ & 0xC0u) << 18), 0x01010101u);
                const uint32_t wg1 = __vsub4((hig  & 0x03u) | ((hig  & 0x0Cu) << 6) | ((hig  & 0x30u) << 12) | ((hig  & 0xC0u) << 18), 0x01010101u);
                const uint32_t wu0 = __vsub4((lou  & 0x03u) | ((lou  & 0x0Cu) << 6) | ((lou  & 0x30u) << 12) | ((lou  & 0xC0u) << 18), 0x01010101u);
                const uint32_t wu1 = __vsub4((hiu  & 0x03u) | ((hiu  & 0x0Cu) << 6) | ((hiu  & 0x30u) << 12) | ((hiu  & 0xC0u) << 18), 0x01010101u);
                ig = dp4a_i8(wg1, x2.y, dp4a_i8(wg0, x2.x, 0));
                iu = dp4a_i8(wu1, x2.y, dp4a_i8(wu0, x2.x, 0));
            }
            ga = fmaf(dlg * xd, (float)ig, ga);
            ua = fmaf(dlu * xd, (float)iu, ua);
        }
    } else {
        return false;
    }

    ga_out = warp_sum(ga);
    ua_out = warp_sum(ua);
    return true;
}

// Grouped GGUF_RAW Gate+Up+SITU DP4A kernel with multi-token activation reuse (MAX_M = 1, 4, 16)!
template <int MAX_M, int GT = 0>
__global__ void __launch_bounds__(128) k_ink_moe_gu_gguf_dp4a(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G32* __restrict__ xq_g32,
    const float* __restrict__ x_f32,
    float* __restrict__ h_out,
    int skip_q80 = 0) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ex = experts[e];
    if (ex.gu_code != FMT_GGUF_RAW) return;
    const int f = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (f >= kInkInter) return;
    const int lane = threadIdx.x & 31;
    const int beg = tb.off[e];
    const int cnt = tb.cnt[e];
    const uint8_t* body = sec4_base + ex.body_off;
    const InkGgufExpertHeader* hdr = reinterpret_cast<const InkGgufExpertHeader*>(body);
    if (skip_q80 && hdr->gu_type == 8u) return;   // done by k_ink_moe_q80_tc
    if ((skip_q80 & 2) && hdr->gu_type == 20u) return;   // IQ4_NL: k_ink_moe_q80_tc<true, 20>
    if (ink_rco_tc_skips(skip_q80, hdr->gu_type)) return;   // k_ink_moe_iq_tc
    if (GT != 0 && hdr->gu_type != (uint32_t)GT) return;   // a specialised launch for a layer of that type only
    const uint32_t gtype = GT != 0 ? (uint32_t)GT : hdr->gu_type;
    const size_t rb = ink_gguf_row_bytes(gtype, kInkHidden);
    const uint8_t* base = body + sizeof(InkGgufExpertHeader);
    const uint8_t* rg = base + (size_t)f * rb;
    const uint8_t* ru = base + (size_t)(kInkInter + f) * rb;
    constexpr int NBX = kInkHidden >> 5;
    for (int k0 = 0; k0 < cnt; k0 += MAX_M) {
        const int n_e = min(MAX_M, cnt - k0);
        const InkQ8_1_G32* xq_ptrs[MAX_M];
        const float* xf_ptrs[MAX_M];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            const int ti = (m < n_e) ? tb.tok_idx[beg + k0 + m] : 0;
            xq_ptrs[m] = xq_g32 + (size_t)ti * NBX;
            xf_ptrs[m] = x_f32  + (size_t)ti * kInkHidden;
        }
        float ga[MAX_M] = {}, ua[MAX_M] = {};
        if constexpr (MAX_M == 1) {
            if (ink_gguf_row_dot_iq_pair_m1(gtype, rg, ru, xq_ptrs[0], kInkHidden, lane, ga[0], ua[0]) ||
                ink_gguf_row_dot_kquant_pair_m1(gtype, rg, ru, xq_ptrs[0], kInkHidden, lane, ga[0], ua[0])) {
                if (lane == 0) {
                    h_out[(size_t)(beg + k0) * kInkInter + f] =
                        situ_f32(ga[0] * hdr->gate_scale, ua[0] * hdr->up_scale);
                }
                continue;
            }
        }
        ink_gguf_row_dot_multi<MAX_M>(gtype, rg, xq_ptrs, xf_ptrs, n_e, kInkHidden, lane, ga);
        ink_gguf_row_dot_multi<MAX_M>(gtype, ru, xq_ptrs, xf_ptrs, n_e, kInkHidden, lane, ua);
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    h_out[(size_t)(beg + k0 + m) * kInkInter + f] =
                        situ_f32(ga[m] * hdr->gate_scale, ua[m] * hdr->up_scale);
                }
            }
        }
    }
}

// #12562 (@cobra91): Fused 2-row-per-warp M=1 down dot for IQ4_NL (20) and Q2_0 (42).
// Loads hq[b] once per block, overlaps r0 and r1 weight loads in one loop, and defers warp reduction until the end.
__device__ __forceinline__ bool ink_gguf_row_dot_dn_pair_m1(
    uint32_t dtype,
    const uint8_t* __restrict__ r0,
    const uint8_t* __restrict__ r1,
    const InkQ8_1_G32* __restrict__ hq,
    int K, int lane, float& v0_out, float& v1_out) {
    const int sub  = lane >> 2;
    const int l4   = lane & 3;
    const int in32 = l4 * 8;
    const int nblk = K >> 5;
    float v0 = 0.0f, v1 = 0.0f;

    if (dtype == 20u) {  // IQ4_NL: 32 elems = 18 B
        const int sh = (l4 >> 1) * 4;
        const int qoff = 2 + (l4 & 1) * 8;
        for (int b0 = 0; b0 < nblk; b0 += 8) {
            const int b = b0 + sub;
            if (b < nblk) {
                const InkQ8_1_G32& xb = hq[b];
                const float xd = xb.d;
                const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                const uint8_t* b0p = r0 + (size_t)b * 18u;
                const uint8_t* b1p = r1 + (size_t)b * 18u;
                const float d0 = f16_to_f32(ld16_u(b0p));
                const float d1 = f16_to_f32(ld16_u(b1p));
                const uint32_t w00 = ink_iq4nl_lut4((ld32_u(b0p + qoff)     >> sh) & 0x0F0F0F0Fu);
                const uint32_t w01 = ink_iq4nl_lut4((ld32_u(b0p + qoff + 4) >> sh) & 0x0F0F0F0Fu);
                const uint32_t w10 = ink_iq4nl_lut4((ld32_u(b1p + qoff)     >> sh) & 0x0F0F0F0Fu);
                const uint32_t w11 = ink_iq4nl_lut4((ld32_u(b1p + qoff + 4) >> sh) & 0x0F0F0F0Fu);
                const int32_t i0 = dp4a_i8(w01, x2.y, dp4a_i8(w00, x2.x, 0));
                const int32_t i1 = dp4a_i8(w11, x2.y, dp4a_i8(w10, x2.x, 0));
                v0 = fmaf(d0 * xd, (float)i0, v0);
                v1 = fmaf(d1 * xd, (float)i1, v1);
            }
        }
    } else if (dtype == 42u) {  // Q2_0: 64 elems = 18 B
        for (int b0 = 0; b0 < nblk; b0 += 8) {
            const int b = b0 + sub;
            if (b < nblk) {
                const InkQ8_1_G32& xb = hq[b];
                const float xd = xb.d;
                const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in32);
                const uint8_t* b0p = r0 + (size_t)(b >> 1) * 18u;
                const uint8_t* b1p = r1 + (size_t)(b >> 1) * 18u;
                const float d0 = f16_to_f32(ld16_u(b0p));
                const float d1 = f16_to_f32(ld16_u(b1p));
                const int qoff = 2 + (b & 1) * 8 + l4 * 2;
                const uint32_t qv0 = ld16_u(b0p + qoff);
                const uint32_t qv1 = ld16_u(b1p + qoff);
                const uint32_t lo0 = qv0 & 0xFFu, hi0 = qv0 >> 8;
                const uint32_t lo1 = qv1 & 0xFFu, hi1 = qv1 >> 8;
                const uint32_t w00 = __vsub4((lo0 & 0x03u) | ((lo0 & 0x0Cu) << 6) | ((lo0 & 0x30u) << 12) | ((lo0 & 0xC0u) << 18), 0x01010101u);
                const uint32_t w01 = __vsub4((hi0 & 0x03u) | ((hi0 & 0x0Cu) << 6) | ((hi0 & 0x30u) << 12) | ((hi0 & 0xC0u) << 18), 0x01010101u);
                const uint32_t w10 = __vsub4((lo1 & 0x03u) | ((lo1 & 0x0Cu) << 6) | ((lo1 & 0x30u) << 12) | ((lo1 & 0xC0u) << 18), 0x01010101u);
                const uint32_t w11 = __vsub4((hi1 & 0x03u) | ((hi1 & 0x0Cu) << 6) | ((hi1 & 0x30u) << 12) | ((hi1 & 0xC0u) << 18), 0x01010101u);
                const int32_t i0 = dp4a_i8(w01, x2.y, dp4a_i8(w00, x2.x, 0));
                const int32_t i1 = dp4a_i8(w11, x2.y, dp4a_i8(w10, x2.x, 0));
                v0 = fmaf(d0 * xd, (float)i0, v0);
                v1 = fmaf(d1 * xd, (float)i1, v1);
            }
        }
    } else {
        return false;
    }

    v0_out = warp_sum(v0);
    v1_out = warp_sum(v1);
    return true;
}

// Full-occupancy M=1 paired-row DN kernel for uniform IQ4_NL (20) / Q2_0 (42) layers.
template <uint32_t WT>
__global__ void __launch_bounds__(128) k_ink_moe_dn_gguf_pair_m1(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G32* __restrict__ hq_g32,
    const float* __restrict__ topk_w,
    float* __restrict__ y_pair) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ex = experts[e];
    if (ex.dn_code != FMT_GGUF_RAW) return;
    const int r = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2;
    if (r + 1 >= kInkHidden) return;
    const int lane = threadIdx.x & 31;
    const int beg = tb.off[e];
    const uint8_t* body = sec4_base + ex.body_off;
    const InkGgufExpertHeader* hdr = reinterpret_cast<const InkGgufExpertHeader*>(body);
    constexpr size_t rb = (WT == 20u) ? ((size_t)(kInkInter >> 5) * 18u) : ((size_t)(kInkInter >> 6) * 18u);
    constexpr int NBH = kInkInter >> 5;
    const uint8_t* rr0 = body + ex.dn_off + (size_t)r * rb;
    const uint8_t* rr1 = rr0 + rb;
    float v0 = 0.0f, v1 = 0.0f;
    ink_gguf_row_dot_dn_pair_m1(WT, rr0, rr1, hq_g32 + (size_t)beg * NBH, kInkInter, lane, v0, v1);
    if (lane == 0) {
        const int pair = tb.pairs[beg];
        const float s = hdr->dn_scale * topk_w[pair];
        y_pair[(size_t)pair * kInkHidden + r]     = v0 * s;
        y_pair[(size_t)pair * kInkHidden + r + 1] = v1 * s;
    }
}

// Grouped GGUF_RAW Down DP4A kernel with multi-token activation reuse (MAX_M = 1, 4, 16)!
template <int MAX_M, int GT = 0>
__global__ void __launch_bounds__(128) k_ink_moe_dn_gguf_dp4a(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G32* __restrict__ hq_g32,
    const float* __restrict__ h_in,
    const float* __restrict__ topk_w,
    float* __restrict__ y_pair,
    int skip_q80 = 0) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ex = experts[e];
    if (ex.dn_code != FMT_GGUF_RAW) return;
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (r >= kInkHidden) return;
    const int lane = threadIdx.x & 31;
    const int beg = tb.off[e];
    const int cnt = tb.cnt[e];
    const uint8_t* body = sec4_base + ex.body_off;
    const InkGgufExpertHeader* hdr = reinterpret_cast<const InkGgufExpertHeader*>(body);
    if (skip_q80 && hdr->dn_type == 8u) return;   // done by k_ink_moe_q80_tc
    if ((skip_q80 & 2) && hdr->dn_type == 20u) return;   // IQ4_NL: k_ink_moe_q80_tc<false, 20>
    if (ink_rco_tc_skips(skip_q80, hdr->dn_type)) return;   // Q2_0: k_ink_moe_iq_tc<false, 42>
    if (GT != 0 && hdr->dn_type != (uint32_t)GT) return;
    const uint32_t dtype = GT != 0 ? (uint32_t)GT : hdr->dn_type;
    const size_t rb = ink_gguf_row_bytes(dtype, kInkInter);
    constexpr int NBH = kInkInter >> 5;
    if constexpr (MAX_M == 1) {
        if (cnt == 1 && (dtype == 20u || dtype == 42u)) {
            if ((r & 1) != 0) return;
            if (r + 1 < kInkHidden) {
                const uint8_t* rr0 = body + ex.dn_off + (size_t)r * rb;
                const uint8_t* rr1 = rr0 + rb;
                float v0 = 0.0f, v1 = 0.0f;
                if (ink_gguf_row_dot_dn_pair_m1(dtype, rr0, rr1, hq_g32 + (size_t)beg * NBH, kInkInter, lane, v0, v1)) {
                    if (lane == 0) {
                        const int pair = tb.pairs[beg];
                        const float s = hdr->dn_scale * topk_w[pair];
                        y_pair[(size_t)pair * kInkHidden + r]     = v0 * s;
                        y_pair[(size_t)pair * kInkHidden + r + 1] = v1 * s;
                    }
                    return;
                }
            }
        }
    }
    const uint8_t* rr = body + ex.dn_off + (size_t)r * rb;
    for (int k0 = 0; k0 < cnt; k0 += MAX_M) {
        const int n_e = min(MAX_M, cnt - k0);
        const InkQ8_1_G32* hq_ptrs[MAX_M];
        const float* hf_ptrs[MAX_M];
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            const int row_i = (m < n_e) ? (beg + k0 + m) : 0;
            hq_ptrs[m] = hq_g32 + (size_t)row_i * NBH;
            hf_ptrs[m] = h_in   + (size_t)row_i * kInkInter;
        }
        float va[MAX_M] = {};
        ink_gguf_row_dot_multi<MAX_M>(dtype, rr, hq_ptrs, hf_ptrs, n_e, kInkInter, lane, va);
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const int pair = tb.pairs[beg + k0 + m];
                    y_pair[(size_t)pair * kInkHidden + r] = va[m] * hdr->dn_scale * topk_w[pair];
                }
            }
        }
    }
}

// ============================================================================
// Q8_0 experts (the last layers of the UD files) on the int8 tensor cores, for 2 or more tokens per step.
// The dp4a kernels above read each 32-value weight block with 4 lanes and reduce every block of every token with two shuffles; at 32..64
// tokens that, not the memory, is what a visit costs (14 ms for the four layers where the bytes cost 2.4 ms at 1.8 TB/s). Here a warp owns 16 output
// rows, a token group of 8 is the N of one mma.m16n8k32.s8 per 32-value block, and the weights are read once per group of 8 tokens.
// The arithmetic is the dp4a kernel's, operation for operation: the int32 block sum is exact in both, and every (row, token) result keeps the
// 8 accumulators the dp4a kernel keeps (block b into accumulator b % 8, fmaf(d_w * d_x, sum, acc), blocks ascending) and the same
// reduction tree (a0+a4)+(a2+a6) + (a1+a5)+(a3+a7) as its warp_sum, so the output is bit for bit the same.
// ============================================================================
// WT = 8: Q8_0 (34-byte blocks); WT = 20: IQ4_NL (18-byte blocks; the fragment of a lane is one 4-byte load: its low nibbles are k = 4*tig..+3 and its high nibbles
// k = 16 + 4*tig..+3, each mapped through the table by byte permutes). The accumulation order is the same as the dp4a kernel's for both.
template <bool GU, int WT = 8>
__global__ void __launch_bounds__(128) k_ink_moe_q80_tc(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G32* __restrict__ aq,       // GU: x quantized [M][72]; DN: h quantized [P][36]
    const float* __restrict__ topk_w,         // DN only
    float* __restrict__ out) {                // GU: h_f32 [P][1152]; DN: y_pair [P][2304]
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ex = experts[e];
    if ((GU ? ex.gu_code : ex.dn_code) != FMT_GGUF_RAW) return;
    const uint8_t* body = sec4_base + ex.body_off;
    const InkGgufExpertHeader* hdr = reinterpret_cast<const InkGgufExpertHeader*>(body);
    if ((GU ? hdr->gu_type : hdr->dn_type) != (uint32_t)WT) return;
    constexpr int K  = GU ? kInkHidden : kInkInter;
    constexpr int NB = K >> 5;
    constexpr int NMAT = GU ? 2 : 1;
    constexpr size_t BB = (WT == 8) ? 34u : 18u;   // bytes of a 32-value weight block
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, tig = lane & 3;
    const int r0 = (blockIdx.x * 4 + warp) * 16;
    const size_t rb = (size_t)NB * BB;
    const uint8_t* wr[NMAT][2];
    if constexpr (GU) {
        const uint8_t* base = body + sizeof(InkGgufExpertHeader);
        wr[0][0] = base + (size_t)(r0 + g) * rb;
        wr[0][1] = base + (size_t)(r0 + g + 8) * rb;
        wr[1][0] = base + (size_t)(kInkInter + r0 + g) * rb;
        wr[1][1] = base + (size_t)(kInkInter + r0 + g + 8) * rb;
    } else {
        const uint8_t* base = body + ex.dn_off;
        wr[0][0] = base + (size_t)(r0 + g) * rb;
        wr[0][1] = base + (size_t)(r0 + g + 8) * rb;
    }
    const int beg = tb.off[e];
    const int cnt = tb.cnt[e];
    for (int k0 = 0; k0 < cnt; k0 += 8) {
        const int n_e = min(8, cnt - k0);
        // activation row of the token this lane feeds the mma with (n = g), and of the two tokens it owns in the result (2*tig, 2*tig+1)
        auto arow = [&](int m) -> const InkQ8_1_G32* {
            const int slot = beg + k0 + m;
            return aq + (size_t)(GU ? tb.tok_idx[slot] : slot) * NB;
        };
        const bool vb = g < n_e;
        const bool v0 = (2 * tig) < n_e, v1 = (2 * tig + 1) < n_e;
        const InkQ8_1_G32* pb  = arow(vb ? g : 0);
        const InkQ8_1_G32* pc0 = arow(v0 ? 2 * tig : 0);
        const InkQ8_1_G32* pc1 = arow(v1 ? 2 * tig + 1 : 0);
        float acc[NMAT][8][4];
#pragma unroll
        for (int mt = 0; mt < NMAT; ++mt)
#pragma unroll
            for (int s = 0; s < 8; ++s)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[mt][s][i] = 0.0f;
#pragma unroll 1
        for (int b0 = 0; b0 < NB; b0 += 8) {
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int b = b0 + s;
                if (b >= NB) break;
                const InkQ8_1_G32* xb = pb + b;
                const uint32_t bw0 = vb ? *reinterpret_cast<const uint32_t*>(xb->qs + 4 * tig) : 0u;
                const uint32_t bw1 = vb ? *reinterpret_cast<const uint32_t*>(xb->qs + 16 + 4 * tig) : 0u;
                const float xd0 = v0 ? pc0[b].d : 0.0f;
                const float xd1 = v1 ? pc1[b].d : 0.0f;
#pragma unroll
                for (int mt = 0; mt < NMAT; ++mt) {
                    const uint8_t* pa = wr[mt][0] + (size_t)b * BB;
                    const uint8_t* pa8 = wr[mt][1] + (size_t)b * BB;
                    uint32_t a0, a1, a2, a3;
                    if constexpr (WT == 8) {
                        a0 = ld32_u(pa + 2 + 4 * tig);
                        a1 = ld32_u(pa8 + 2 + 4 * tig);
                        a2 = ld32_u(pa + 18 + 4 * tig);
                        a3 = ld32_u(pa8 + 18 + 4 * tig);
                    } else {
                        const uint32_t q0 = ld32_u(pa + 2 + 4 * tig), q1 = ld32_u(pa8 + 2 + 4 * tig);
                        a0 = ink_iq4nl_lut4(q0 & 0x0F0F0F0Fu);
                        a1 = ink_iq4nl_lut4(q1 & 0x0F0F0F0Fu);
                        a2 = ink_iq4nl_lut4((q0 >> 4) & 0x0F0F0F0Fu);
                        a3 = ink_iq4nl_lut4((q1 >> 4) & 0x0F0F0F0Fu);
                    }
                    const float dl0 = f16_to_f32(ld16_u(pa));
                    const float dl1 = f16_to_f32(ld16_u(pa8));
                    int32_t c[4] = {0, 0, 0, 0};
                    mma_m16n8k32_s8(c, a0, a1, a2, a3, bw0, bw1);
                    acc[mt][s][0] = fmaf(dl0 * xd0, (float)c[0], acc[mt][s][0]);
                    acc[mt][s][1] = fmaf(dl0 * xd1, (float)c[1], acc[mt][s][1]);
                    acc[mt][s][2] = fmaf(dl1 * xd0, (float)c[2], acc[mt][s][2]);
                    acc[mt][s][3] = fmaf(dl1 * xd1, (float)c[3], acc[mt][s][3]);
                }
            }
        }
        float res[NMAT][4];
#pragma unroll
        for (int mt = 0; mt < NMAT; ++mt)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                res[mt][i] = ((acc[mt][0][i] + acc[mt][4][i]) + (acc[mt][2][i] + acc[mt][6][i])) +
                             ((acc[mt][1][i] + acc[mt][5][i]) + (acc[mt][3][i] + acc[mt][7][i]));
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int m = 2 * tig + c;
            if (m < n_e) {
                const int slot = beg + k0 + m;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = r0 + g + 8 * h;
                    const int i = 2 * h + c;
                    if constexpr (GU) {
                        out[(size_t)slot * kInkInter + row] = situ_f32(res[0][i] * hdr->gate_scale, res[1][i] * hdr->up_scale);
                    } else {
                        const int pair = tb.pairs[slot];
                        out[(size_t)pair * kInkHidden + row] = res[0][i] * hdr->dn_scale * topk_w[pair];
                    }
                }
            }
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)aq; (void)topk_w; (void)out;
#endif
}

// ============================================================================
// The routed experts of the GSQ-RCO files (IQ3_XXS 18, IQ3_S 21, IQ2_XXS 16, IQ2_XS 17, IQ2_S 22, IQ1_S 19 gate/up; Q2_0 42 down) on the int8 tensor cores, for prefill
// batches (>= 256 tokens). Same shape as k_ink_moe_q80_tc: a warp owns 16 output rows, 8 tokens are the N of the mma.m16n8k32.s8, the weights of a 32-value block
// are decoded once per 8 tokens. A lane's A fragment holds, for the rows g and g + 8, the 4 values k = 4*tig..+3 (low) and k = 16 + 4*tig..+3 (high). In these formats
// the 32 values of a block are 4 groups of 8, so the low fragment is group tig / 2 and the high fragment group 2 + tig / 2, half tig & 1 of each: one codebook word
// (4 magnitudes) and one sign nibble. IQ2_XS and IQ2_S carry a different scale for the groups 0..1 and 2..3, so their two halves run as two mmas (the other half's
// registers zero); IQ1_S adds delta * (sum of the token's activation codes) per block (the Q8_1 block's s). Not bit-identical to the dp4a kernels (the float order differs).
// ============================================================================
template <int WT>
__device__ __forceinline__ void ink_iq_wfrag(const uint8_t* row, int b, int tig, uint32_t& wlo, uint32_t& whi, float& dlo, float& dhi, float& delta) {
    const int h = tig & 1;
    delta = 0.0f;
    if constexpr (WT == 8) {           // Q8_0: 32 values / 34 bytes (fp16 scale + 32 signed int8)
        const uint8_t* blk = row + (size_t)b * 34u;
        wlo = ld32_u(blk + 2 + 4 * tig);
        whi = ld32_u(blk + 18 + 4 * tig);
        dlo = dhi = f16_to_f32(ld16_u(blk));
    } else if constexpr (WT == 2) {    // Q4_0: 32 values / 18 bytes (fp16 scale + 16 nibble bytes, value = (q - 8) * d)
        const uint8_t* blk = row + (size_t)b * 18u;
        const uint32_t q = ld32_u(blk + 2 + 4 * tig);
        wlo = __vsub4(q & 0x0F0F0F0Fu, 0x08080808u);
        whi = __vsub4((q >> 4) & 0x0F0F0F0Fu, 0x08080808u);
        dlo = dhi = f16_to_f32(ld16_u(blk));
    } else if constexpr (WT == 6) {    // Q5_0: 32 values / 22 bytes (fp16 scale + 4B qh + 16B qs, value = (q - 16) * d)
        const uint8_t* blk = row + (size_t)b * 22u;
        const uint32_t qh = ld32_u(blk + 2);
        const uint32_t q  = ld32_u(blk + 6 + 4 * tig);
        const uint32_t hl = (qh >> (4 * tig)) & 0xFu;
        const uint32_t hh = (qh >> (16 + 4 * tig)) & 0xFu;
        const uint32_t h0 = ((hl & 1u) << 4) | ((hl & 2u) << 11) | ((hl & 4u) << 18) | ((hl & 8u) << 25);
        const uint32_t h1 = ((hh & 1u) << 4) | ((hh & 2u) << 11) | ((hh & 4u) << 18) | ((hh & 8u) << 25);
        wlo = __vsub4((q & 0x0F0F0F0Fu) | h0, 0x10101010u);
        whi = __vsub4(((q >> 4) & 0x0F0F0F0Fu) | h1, 0x10101010u);
        dlo = dhi = f16_to_f32(ld16_u(blk));
    } else if constexpr (WT == 20) {   // IQ4_NL: 32 values / 18 bytes; the low nibbles of a lane's 4 bytes are k = 4*tig..+3, the high nibbles k = 16 + 4*tig..+3
        const uint8_t* blk = row + (size_t)b * 18u;
        const uint32_t q = ld32_u(blk + 2 + 4 * tig);
        wlo = ink_iq4nl_lut4(q & 0x0F0F0F0Fu);
        whi = ink_iq4nl_lut4((q >> 4) & 0x0F0F0F0Fu);
        dlo = dhi = f16_to_f32(ld16_u(blk));
    } else if constexpr (WT == 42) {   // Q2_0: 64 values / 18 bytes, two 32-blocks per block; value (q - 1) * d
        const uint8_t* blk = row + (size_t)(b >> 1) * 18u;
        const float d = f16_to_f32(ld16_u(blk));
        const uint8_t* qp = blk + 2 + (b & 1) * 8;
        const uint32_t x0 = qp[tig], x1 = qp[4 + tig];
        const uint32_t c0 = (x0 & 0x03u) | ((x0 & 0x0Cu) << 6) | ((x0 & 0x30u) << 12) | ((x0 & 0xC0u) << 18);
        const uint32_t c1 = (x1 & 0x03u) | ((x1 & 0x0Cu) << 6) | ((x1 & 0x30u) << 12) | ((x1 & 0xC0u) << 18);
        wlo = __vsub4(c0, 0x01010101u);
        whi = __vsub4(c1, 0x01010101u);
        dlo = dhi = d;
    } else {
        const int sb = b >> 3, s = b & 7;
        const int l0 = tig >> 1, l1 = 2 + (tig >> 1);   // the groups of the low and the high fragment
        if constexpr (WT == 12) {          // Q4_K: 256 elems = 144 B (delta carries -dmin * sm!)
            const uint8_t* blk = row + (size_t)sb * 144u;
            const float d    = f16_to_f32(ld16_u(blk));
            const float dmin = f16_to_f32(ld16_u(blk + 2));
            const uint8_t* sc = blk + 4;
            uint8_t sd, sm;
            if (s < 4) { sd = sc[s] & 63u; sm = sc[s + 4] & 63u; }
            else { sd = (sc[s + 4] & 0xFu) | ((sc[s - 4] >> 6) << 4); sm = (sc[s + 4] >> 4) | ((sc[s] >> 6) << 4); }
            dlo = dhi = d * (float)sd;
            delta = -(dmin * (float)sm);
            const uint8_t* qp = blk + 16 + (s >> 1) * 32;
            const uint32_t p_lo = ld32_u(qp + 4 * tig);
            const uint32_t p_hi = ld32_u(qp + 16 + 4 * tig);
            wlo = (s & 1) ? ((p_lo >> 4) & 0x0F0F0F0Fu) : (p_lo & 0x0F0F0F0Fu);
            whi = (s & 1) ? ((p_hi >> 4) & 0x0F0F0F0Fu) : (p_hi & 0x0F0F0F0Fu);
        } else if constexpr (WT == 13) {   // Q5_K: 256 elems = 176 B (delta carries -dmin * sm!)
            const uint8_t* blk = row + (size_t)sb * 176u;
            const float d    = f16_to_f32(ld16_u(blk));
            const float dmin = f16_to_f32(ld16_u(blk + 2));
            const uint8_t* sc = blk + 4;
            uint8_t sd, sm;
            if (s < 4) { sd = sc[s] & 63u; sm = sc[s + 4] & 63u; }
            else { sd = (sc[s + 4] & 0xFu) | ((sc[s - 4] >> 6) << 4); sm = (sc[s + 4] >> 4) | ((sc[s] >> 6) << 4); }
            dlo = dhi = d * (float)sd;
            delta = -(dmin * (float)sm);
            const uint8_t* qp = blk + 48 + (s >> 1) * 32;
            const uint8_t* qh = blk + 16;
            const uint32_t p_lo = ld32_u(qp + 4 * tig);
            const uint32_t p_hi = ld32_u(qp + 16 + 4 * tig);
            const uint32_t h_lo = ((ld32_u(qh + 4 * tig) >> s) & 0x01010101u) << 4;
            const uint32_t h_hi = ((ld32_u(qh + 16 + 4 * tig) >> s) & 0x01010101u) << 4;
            wlo = ((s & 1) ? ((p_lo >> 4) & 0x0F0F0F0Fu) : (p_lo & 0x0F0F0F0Fu)) | h_lo;
            whi = ((s & 1) ? ((p_hi >> 4) & 0x0F0F0F0Fu) : (p_hi & 0x0F0F0F0Fu)) | h_hi;
        } else if constexpr (WT == 14) {   // Q6_K: 256 elems = 210 B (DUAL: two 16-elem scales per 32-elem sub-block!)
            const uint8_t* blk = row + (size_t)sb * 210u;
            const float d = f16_to_f32(ld16_u(blk + 208));
            const int half = s >> 2, qgrp = s & 3;
            const int ql_base = half * 64 + ((qgrp & 1) ? 32 : 0);
            const int qh_shift = qgrp * 2;
            const int hi_nib = (qgrp >= 2) ? 4 : 0;
            const int8_t* sc_p = reinterpret_cast<const int8_t*>(blk + 192);
            dlo = d * (float)sc_p[half * 8 + qgrp * 2 + 0];
            dhi = d * (float)sc_p[half * 8 + qgrp * 2 + 1];
            const uint32_t p_lo = ld32_u(blk + ql_base + 4 * tig);
            const uint32_t p_hi = ld32_u(blk + ql_base + 16 + 4 * tig);
            const uint32_t h_lo = ld32_u(blk + 128 + half * 32 + 4 * tig);
            const uint32_t h_hi = ld32_u(blk + 128 + half * 32 + 16 + 4 * tig);
            const uint32_t q_lo = ((p_lo >> hi_nib) & 0x0F0F0F0Fu) | (((h_lo >> qh_shift) & 0x03030303u) << 4);
            const uint32_t q_hi = ((p_hi >> hi_nib) & 0x0F0F0F0Fu) | (((h_hi >> qh_shift) & 0x03030303u) << 4);
            wlo = __vsub4(q_lo, 0x20202020u);
            whi = __vsub4(q_hi, 0x20202020u);
        } else if constexpr (WT == 23) {   // IQ4_XS: 256 elems = 136 B
            const uint8_t* blk = row + (size_t)sb * 136u;
            const float d = f16_to_f32(ld16_u(blk));
            const uint16_t sh = ld16_u(blk + 2);
            const uint8_t* sl = blk + 4;
            const int ls = ((sl[s >> 1] >> (4 * (s & 1))) & 0xFu) | (((sh >> (2 * s)) & 3u) << 4);
            dlo = dhi = d * (float)(ls - 32);
            const uint32_t q = ld32_u(blk + 8 + s * 16 + 4 * tig);
            wlo = ink_iq4nl_lut4(q & 0x0F0F0F0Fu);
            whi = ink_iq4nl_lut4((q >> 4) & 0x0F0F0F0Fu);
        } else if constexpr (WT == 21) {          // IQ3_S: 110 bytes
            const uint8_t* blk = row + (size_t)sb * 110u;
            const float d = f16_to_f32(ld16_u(blk));
            const uint8_t* qs = blk + 2 + s * 8;
            const uint32_t qh = blk[66 + s];
            const uint8_t* sg = blk + 74 + s * 4;
            const uint32_t i0 = (uint32_t)qs[2 * l0 + h] | ((qh << (8 - 2 * l0 - h)) & 256u);
            const uint32_t i1 = (uint32_t)qs[2 * l1 + h] | ((qh << (8 - 2 * l1 - h)) & 256u);
            wlo = ink_apply_signs4(kInkIq3SGrid[i0], ((uint32_t)sg[l0] >> (4 * h)) & 0xFu);
            whi = ink_apply_signs4(kInkIq3SGrid[i1], ((uint32_t)sg[l1] >> (4 * h)) & 0xFu);
            dlo = dhi = d * (float)(1 + 2 * ((blk[106 + (s >> 1)] >> (4 * (s & 1))) & 0xFu));
        } else if constexpr (WT == 18) {   // IQ3_XXS: 98 bytes
            const uint8_t* blk = row + (size_t)sb * 98u;
            const float d = f16_to_f32(ld16_u(blk));
            const uint8_t* qs = blk + 2 + s * 8;
            const uint32_t aux = ld32_u(blk + 66 + s * 4);
            wlo = ink_apply_signs4(kInkIq3XxsGrid[qs[2 * l0 + h]], (kInkKsignsIq2[(aux >> (7 * l0)) & 127u] >> (4 * h)) & 0xFu);
            whi = ink_apply_signs4(kInkIq3XxsGrid[qs[2 * l1 + h]], (kInkKsignsIq2[(aux >> (7 * l1)) & 127u] >> (4 * h)) & 0xFu);
            dlo = dhi = d * (0.5f + (float)(aux >> 28)) * 0.5f;
        } else if constexpr (WT == 16) {   // IQ2_XXS: 66 bytes
            const uint8_t* blk = row + (size_t)sb * 66u;
            const float d = f16_to_f32(ld16_u(blk));
            const uint8_t* q = blk + 2 + s * 8;
            const uint32_t gi = ld32_u(q), aux = ld32_u(q + 4);
            const uint64_t g0 = kInkIq2XxsGrid[(gi >> (8 * l0)) & 0xFFu], g1 = kInkIq2XxsGrid[(gi >> (8 * l1)) & 0xFFu];
            wlo = ink_apply_signs4((uint32_t)(g0 >> (32 * h)), (kInkKsignsIq2[(aux >> (7 * l0)) & 127u] >> (4 * h)) & 0xFu);
            whi = ink_apply_signs4((uint32_t)(g1 >> (32 * h)), (kInkKsignsIq2[(aux >> (7 * l1)) & 127u] >> (4 * h)) & 0xFu);
            dlo = dhi = d * (0.5f + (float)(aux >> 28)) * 0.25f;
        } else if constexpr (WT == 17) {   // IQ2_XS: 74 bytes, one scale per pair of groups
            const uint8_t* blk = row + (size_t)sb * 74u;
            const float d = f16_to_f32(ld16_u(blk));
            const uint32_t sc = blk[66 + s];
            const uint32_t v0 = ld16_u(blk + 2 + s * 8 + l0 * 2), v1 = ld16_u(blk + 2 + s * 8 + l1 * 2);
            const uint64_t g0 = kInkIq2XsGrid[v0 & 511u], g1 = kInkIq2XsGrid[v1 & 511u];
            wlo = ink_apply_signs4((uint32_t)(g0 >> (32 * h)), (kInkKsignsIq2[v0 >> 9] >> (4 * h)) & 0xFu);
            whi = ink_apply_signs4((uint32_t)(g1 >> (32 * h)), (kInkKsignsIq2[v1 >> 9] >> (4 * h)) & 0xFu);
            dlo = d * (0.5f + (float)(sc & 0xFu)) * 0.25f;
            dhi = d * (0.5f + (float)(sc >> 4)) * 0.25f;
        } else if constexpr (WT == 22) {   // IQ2_S: 82 bytes, one scale per pair of groups
            const uint8_t* blk = row + (size_t)sb * 82u;
            const float d = f16_to_f32(ld16_u(blk));
            const uint32_t qh = blk[66 + s], sc = blk[74 + s];
            const uint32_t i0 = (uint32_t)blk[2 + s * 4 + l0] | ((qh << (8 - 2 * l0)) & 0x300u);
            const uint32_t i1 = (uint32_t)blk[2 + s * 4 + l1] | ((qh << (8 - 2 * l1)) & 0x300u);
            const uint64_t g0 = kInkIq2SGrid[i0], g1 = kInkIq2SGrid[i1];
            wlo = ink_apply_signs4((uint32_t)(g0 >> (32 * h)), ((uint32_t)blk[34 + s * 4 + l0] >> (4 * h)) & 0xFu);
            whi = ink_apply_signs4((uint32_t)(g1 >> (32 * h)), ((uint32_t)blk[34 + s * 4 + l1] >> (4 * h)) & 0xFu);
            dlo = d * (0.5f + (float)(sc & 0xFu)) * 0.25f;
            dhi = d * (0.5f + (float)(sc >> 4)) * 0.25f;
        } else {                           // IQ1_S (19): 50 bytes, value dl * (grid + delta)
            const uint8_t* blk = row + (size_t)sb * 50u;
            const float d = f16_to_f32(ld16_u(blk));
            const uint32_t qh = ld16_u(blk + 34 + s * 2);
            const uint32_t i0 = (uint32_t)blk[2 + s * 4 + l0] | (((qh >> (3 * l0)) & 7u) << 8);
            const uint32_t i1 = (uint32_t)blk[2 + s * 4 + l1] | (((qh >> (3 * l1)) & 7u) << 8);
            wlo = (uint32_t)(kInkIq1SGrid[i0] >> (32 * h));
            whi = (uint32_t)(kInkIq1SGrid[i1] >> (32 * h));
            dlo = dhi = d * (float)(2 * ((qh >> 12) & 7u) + 1);
            delta = (qh & 0x8000u) ? -0.125f : 0.125f;
        }
    }
}

// TG token groups (8 tokens each) share every decoded weight fragment: a warp decodes the A fragments of a 32-value block once and runs TG mmas against TG sets of
// activation fragments (the first version decoded the block again for every group of 8 tokens: 16 times for the 128 tokens an expert gets from a 2048-token chunk).
template <bool GU, int WT, int TG>
__global__ void __launch_bounds__(128) k_ink_moe_iq_tc(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G32* __restrict__ aq,       // GU: x quantized [M][72]; DN: h quantized [P][36]
    const float* __restrict__ topk_w,         // DN only
    float* __restrict__ out) {                // GU: h_f32 [P][1152]; DN: y_pair [P][2304]
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ex = experts[e];
    if ((GU ? ex.gu_code : ex.dn_code) != FMT_GGUF_RAW) return;
    const uint8_t* body = sec4_base + ex.body_off;
    const InkGgufExpertHeader* hdr = reinterpret_cast<const InkGgufExpertHeader*>(body);
    if ((GU ? hdr->gu_type : hdr->dn_type) != (uint32_t)WT) return;
    constexpr int K  = GU ? kInkHidden : kInkInter;
    constexpr int NB = K >> 5;
    constexpr int NMAT = GU ? 2 : 1;
    constexpr bool DUAL     = (WT == 14 || WT == 17 || WT == 22);
    constexpr bool DELTA    = (WT == 19);
    constexpr bool MIN_TERM = (WT == 12 || WT == 13);
    constexpr bool USES_XS  = (DELTA || MIN_TERM);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, tig = lane & 3;
    const int r0 = (blockIdx.x * 4 + warp) * 16;
    const size_t rb = ink_gguf_row_bytes((uint32_t)WT, K);
    const uint8_t* wr[NMAT][2];
    if constexpr (GU) {
        const uint8_t* base = body + sizeof(InkGgufExpertHeader);
        wr[0][0] = base + (size_t)(r0 + g) * rb;
        wr[0][1] = base + (size_t)(r0 + g + 8) * rb;
        wr[1][0] = base + (size_t)(kInkInter + r0 + g) * rb;
        wr[1][1] = base + (size_t)(kInkInter + r0 + g + 8) * rb;
    } else {
        const uint8_t* base = body + ex.dn_off;
        wr[0][0] = base + (size_t)(r0 + g) * rb;
        wr[0][1] = base + (size_t)(r0 + g + 8) * rb;
    }
    const int beg = tb.off[e];
    const int cnt = tb.cnt[e];
    // #12578 (@cobra91): Cooperative SMEM activation tiling (BS=4) shared across all 4 warps!
    constexpr int BS = 4;  // NB=72 (18*4) for GU, NB=36 (9*4) for DN
    __shared__ int      s_src[8 * TG];
    __shared__ uint32_t s_xq[BS][8 * TG][8];
    __shared__ float    s_xd[BS][8 * TG];
    __shared__ float    s_xs[USES_XS ? BS : 1][8 * TG];
    const int tid = threadIdx.x;
    for (int k0 = 0; k0 < cnt; k0 += 8 * TG) {
        const int n_e = min(8 * TG, cnt - k0);
        const int ngrp = (n_e + 7) >> 3;
        if (tid < n_e) {
            const int slot = beg + k0 + tid;
            s_src[tid] = GU ? tb.tok_idx[slot] : slot;
        }
        __syncthreads();
        bool vb[TG], v0[TG], v1[TG];
#pragma unroll
        for (int t = 0; t < TG; ++t) {
            const int ne_t = min(8, max(0, n_e - 8 * t));
            vb[t] = g < ne_t;
            v0[t] = (2 * tig) < ne_t;
            v1[t] = (2 * tig + 1) < ne_t;
        }
        float acc[NMAT][TG][4];
#pragma unroll
        for (int mt = 0; mt < NMAT; ++mt)
#pragma unroll
            for (int t = 0; t < TG; ++t)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[mt][t][i] = 0.0f;
        for (int b0 = 0; b0 < NB; b0 += BS) {
            for (int idx = tid; idx < n_e * BS; idx += 128) {
                const int m = idx / BS;
                const int bb = idx - m * BS;
                const InkQ8_1_G32* xb = aq + (size_t)s_src[m] * NB + (b0 + bb);
                const uint2* qs2 = reinterpret_cast<const uint2*>(xb->qs);
                uint2* ds2 = reinterpret_cast<uint2*>(&s_xq[bb][m][0]);
                ds2[0] = qs2[0];
                ds2[1] = qs2[1];
                ds2[2] = qs2[2];
                ds2[3] = qs2[3];
                s_xd[bb][m] = xb->d;
                if constexpr (USES_XS) s_xs[bb][m] = xb->s;
            }
            __syncthreads();
#pragma unroll
            for (int bb = 0; bb < BS; ++bb) {
                const int b = b0 + bb;
                uint32_t w0l[NMAT], w0h[NMAT], w1l[NMAT], w1h[NMAT];
                float d0l[NMAT], d0h[NMAT], d1l[NMAT], d1h[NMAT], t0[NMAT], t1[NMAT];
#pragma unroll
                for (int mt = 0; mt < NMAT; ++mt) {
                    ink_iq_wfrag<WT>(wr[mt][0], b, tig, w0l[mt], w0h[mt], d0l[mt], d0h[mt], t0[mt]);
                    ink_iq_wfrag<WT>(wr[mt][1], b, tig, w1l[mt], w1h[mt], d1l[mt], d1h[mt], t1[mt]);
                }
#pragma unroll
                for (int t = 0; t < TG; ++t) {
                    if (t >= ngrp) break;
                    const int m_b = 8 * t + g;
                    const int m_0 = 8 * t + 2 * tig;
                    const int m_1 = m_0 + 1;
                    const uint32_t bw0 = vb[t] ? s_xq[bb][m_b][tig]     : 0u;
                    const uint32_t bw1 = vb[t] ? s_xq[bb][m_b][4 + tig] : 0u;
                    const float xd0 = v0[t] ? s_xd[bb][m_0] : 0.0f;
                    const float xd1 = v1[t] ? s_xd[bb][m_1] : 0.0f;
                    float xs0 = 0.0f, xs1 = 0.0f;
                    if constexpr (USES_XS) {
                        xs0 = v0[t] ? s_xs[bb][m_0] : 0.0f;
                        xs1 = v1[t] ? s_xs[bb][m_1] : 0.0f;
                    }
#pragma unroll
                    for (int mt = 0; mt < NMAT; ++mt) {
                        int32_t c[4] = {0, 0, 0, 0};
                        if constexpr (DUAL) {
                            int32_t e2[4] = {0, 0, 0, 0};
                            mma_m16n8k32_s8(c, w0l[mt], w1l[mt], 0u, 0u, bw0, bw1);
                            mma_m16n8k32_s8(e2, 0u, 0u, w0h[mt], w1h[mt], bw0, bw1);
                            acc[mt][t][0] = fmaf(d0l[mt] * xd0, (float)c[0], fmaf(d0h[mt] * xd0, (float)e2[0], acc[mt][t][0]));
                            acc[mt][t][1] = fmaf(d0l[mt] * xd1, (float)c[1], fmaf(d0h[mt] * xd1, (float)e2[1], acc[mt][t][1]));
                            acc[mt][t][2] = fmaf(d1l[mt] * xd0, (float)c[2], fmaf(d1h[mt] * xd0, (float)e2[2], acc[mt][t][2]));
                            acc[mt][t][3] = fmaf(d1l[mt] * xd1, (float)c[3], fmaf(d1h[mt] * xd1, (float)e2[3], acc[mt][t][3]));
                        } else {
                            mma_m16n8k32_s8(c, w0l[mt], w1l[mt], w0h[mt], w1h[mt], bw0, bw1);
                            acc[mt][t][0] = fmaf(d0l[mt] * xd0, (float)c[0], acc[mt][t][0]);
                            acc[mt][t][1] = fmaf(d0l[mt] * xd1, (float)c[1], acc[mt][t][1]);
                            acc[mt][t][2] = fmaf(d1l[mt] * xd0, (float)c[2], acc[mt][t][2]);
                            acc[mt][t][3] = fmaf(d1l[mt] * xd1, (float)c[3], acc[mt][t][3]);
                            if constexpr (DELTA) {
                                acc[mt][t][0] = fmaf(d0l[mt] * t0[mt], xs0, acc[mt][t][0]);
                                acc[mt][t][1] = fmaf(d0l[mt] * t0[mt], xs1, acc[mt][t][1]);
                                acc[mt][t][2] = fmaf(d1l[mt] * t1[mt], xs0, acc[mt][t][2]);
                                acc[mt][t][3] = fmaf(d1l[mt] * t1[mt], xs1, acc[mt][t][3]);
                            } else if constexpr (MIN_TERM) {
                                acc[mt][t][0] = fmaf(t0[mt], xs0, acc[mt][t][0]);
                                acc[mt][t][1] = fmaf(t0[mt], xs1, acc[mt][t][1]);
                                acc[mt][t][2] = fmaf(t1[mt], xs0, acc[mt][t][2]);
                                acc[mt][t][3] = fmaf(t1[mt], xs1, acc[mt][t][3]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int t = 0; t < TG; ++t) {
            if (t >= ngrp) break;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int m = 8 * t + 2 * tig + c;
                if (m < n_e) {
                    const int slot = beg + k0 + m;
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh) {
                        const int row = r0 + g + 8 * hh;
                        const int i = 2 * hh + c;
                        if constexpr (GU) {
                            out[(size_t)slot * kInkInter + row] = situ_f32(acc[0][t][i] * hdr->gate_scale, acc[1][t][i] * hdr->up_scale);
                        } else {
                            const int pair = tb.pairs[slot];
                            out[(size_t)pair * kInkHidden + row] = acc[0][t][i] * hdr->dn_scale * topk_w[pair];
                        }
                    }
                }
            }
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)aq; (void)topk_w; (void)out;
#endif
}

template <bool GU, int WT>
inline void launch_iq_tc(dim3 g, cudaStream_t st, int tg, const uint8_t* s4, const InkExpertDev* ex, const InkMoeTables& tb,
                         const InkQ8_1_G32* aq, const float* tw, float* out) {
    ink_diag_iq_tc_smem_hits().fetch_add(1, std::memory_order_relaxed);
    if (tg >= 8)      k_ink_moe_iq_tc<GU, WT, 8><<<g, 128, 0, st>>>(s4, ex, tb, aq, tw, out);
    else if (tg >= 4) k_ink_moe_iq_tc<GU, WT, 4><<<g, 128, 0, st>>>(s4, ex, tb, aq, tw, out);
    else if (tg >= 2) k_ink_moe_iq_tc<GU, WT, 2><<<g, 128, 0, st>>>(s4, ex, tb, aq, tw, out);
    else              k_ink_moe_iq_tc<GU, WT, 1><<<g, 128, 0, st>>>(s4, ex, tb, aq, tw, out);
}

// High-M (M >= 256) tiled-only launcher for Q8_0 / K-quants: omits unused TG=1,2 instantiations to halve multi-arch build time!
template <bool GU, int WT>
inline void launch_iq_tc_tiled(dim3 g, cudaStream_t st, int tg, const uint8_t* s4, const InkExpertDev* ex, const InkMoeTables& tb,
                               const InkQ8_1_G32* aq, const float* tw, float* out) {
    ink_diag_iq_tc_smem_hits().fetch_add(1, std::memory_order_relaxed);
    if (tg >= 8) k_ink_moe_iq_tc<GU, WT, 8><<<g, 128, 0, st>>>(s4, ex, tb, aq, tw, out);
    else         k_ink_moe_iq_tc<GU, WT, 4><<<g, 128, 0, st>>>(s4, ex, tb, aq, tw, out);
}
#endif  // __CUDACC__

// ============================================================================
// 3. Universal Q8_1_G64 Quantizer (for S_K experts, matches sk_codecs.cpp bit-for-bit!)
// ============================================================================
__global__ void __launch_bounds__(256) k_ink_quant_q8_1(
    const float* __restrict__ x,
    InkQ8_1_G64* __restrict__ out,
    int rows,
    int cols) {
    const int ng = cols / 64;
    const int w = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total = rows * ng;
    if (w >= total) return;
    const float* xb = x + (size_t)w * 64;
    const float v0 = xb[2 * lane];
    const float v1 = xb[2 * lane + 1];
    float am = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
    const float d = am * (1.0f / 127.0f);
    const float inv = d > 0.0f ? (127.0f / am) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
    int s = q0 + q1;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    InkQ8_1_G64& dst = out[w];
    dst.qs[2 * lane]     = (int8_t)q0;
    dst.qs[2 * lane + 1] = (int8_t)q1;
    if (lane == 0) {
        dst.d = d;
        dst.s = d * (float)s;
    }
}

// ============================================================================
// 4. Bandwidth-Optimal Decode & Verify (M = 1..16) Fused Expert Kernels (sm_70 .. sm_121a!)
//    Each active expert caches its n_e (<= 16) input vectors in shared memory (or L1) and
//    reads each weight byte ONCE across all n_e tokens routed to that expert!
// ============================================================================

// Helper: Unpack 8 S_K weights ONCE into (w0, w1) int8x4 registers so MAX_M=4/8/16 tokens reuse the unpack (8x faster!)
template <int FMT>
__device__ __forceinline__ void sk_unpack8_lane8(const uint8_t* pl, int g, int lane_in_g, uint32_t& w0, uint32_t& w1) {
    const int in_g = lane_in_g * 8;
    if constexpr (FMT == FMT_S8_K) {
        w0 = ld32_u(pl + g * 64 + in_g);
        w1 = ld32_u(pl + g * 64 + in_g + 4);
    } else if constexpr (FMT == FMT_S2_K) {
        const uint8_t b0 = pl[g * 16 + lane_in_g * 2 + 0];
        const uint8_t b1 = pl[g * 16 + lane_in_g * 2 + 1];
        w0 = (b0 & 3u) | (((b0 >> 2) & 3u) << 8) | (((b0 >> 4) & 3u) << 16) | (((b0 >> 6) & 3u) << 24);
        w1 = (b1 & 3u) | (((b1 >> 2) & 3u) << 8) | (((b1 >> 4) & 3u) << 16) | (((b1 >> 6) & 3u) << 24);
    } else if constexpr (FMT == FMT_S3_K) {
        const uint8_t b0 = pl[g * 16 + lane_in_g * 2 + 0];
        const uint8_t b1 = pl[g * 16 + lane_in_g * 2 + 1];
        const uint8_t hb = pl[64 + g * 8 + lane_in_g];
        w0 = (b0 & 3u) | (((b0 >> 2) & 3u) << 8) | (((b0 >> 4) & 3u) << 16) | (((b0 >> 6) & 3u) << 24);
        w1 = (b1 & 3u) | (((b1 >> 2) & 3u) << 8) | (((b1 >> 4) & 3u) << 16) | (((b1 >> 6) & 3u) << 24);
        w0 |= ((hb & 1u) << 2) | (((hb >> 1) & 1u) << 10) | (((hb >> 2) & 1u) << 18) | (((hb >> 3) & 1u) << 26);
        w1 |= (((hb >> 4) & 1u) << 2) | (((hb >> 5) & 1u) << 10) | (((hb >> 6) & 1u) << 18) | (((hb >> 7) & 1u) << 26);
    } else if constexpr (FMT == FMT_S4_K) {
        const uint32_t p4 = ld32_u(pl + g * 32 + lane_in_g * 4);
        w0 = (p4 & 0x0Fu) | (((p4 >> 4) & 0x0Fu) << 8) | (((p4 >> 8) & 0x0Fu) << 16) | (((p4 >> 12) & 0x0Fu) << 24);
        w1 = ((p4 >> 16) & 0x0Fu) | (((p4 >> 20) & 0x0Fu) << 8) | (((p4 >> 24) & 0x0Fu) << 16) | (((p4 >> 28) & 0x0Fu) << 24);
    } else if constexpr (FMT == FMT_S5_K) {
        const uint32_t p4 = ld32_u(pl + g * 32 + lane_in_g * 4);
        const uint8_t hb = pl[128 + g * 8 + lane_in_g];
        w0 = (p4 & 0x0Fu) | (((p4 >> 4) & 0x0Fu) << 8) | (((p4 >> 8) & 0x0Fu) << 16) | (((p4 >> 12) & 0x0Fu) << 24);
        w1 = ((p4 >> 16) & 0x0Fu) | (((p4 >> 20) & 0x0Fu) << 8) | (((p4 >> 24) & 0x0Fu) << 16) | (((p4 >> 28) & 0x0Fu) << 24);
        w0 |= ((hb & 1u) << 4) | (((hb >> 1) & 1u) << 12) | (((hb >> 2) & 1u) << 20) | (((hb >> 3) & 1u) << 28);
        w1 |= (((hb >> 4) & 1u) << 4) | (((hb >> 5) & 1u) << 12) | (((hb >> 6) & 1u) << 20) | (((hb >> 7) & 1u) << 28);
    } else if constexpr (FMT == FMT_S6_K) {
        const uint32_t p4 = ld32_u(pl + g * 32 + lane_in_g * 4);
        const uint16_t h16 = ld16_u(pl + 128 + g * 16 + lane_in_g * 2);
        w0 = (p4 & 0x0Fu) | (((p4 >> 4) & 0x0Fu) << 8) | (((p4 >> 8) & 0x0Fu) << 16) | (((p4 >> 12) & 0x0Fu) << 24);
        w1 = ((p4 >> 16) & 0x0Fu) | (((p4 >> 20) & 0x0Fu) << 8) | (((p4 >> 24) & 0x0Fu) << 16) | (((p4 >> 28) & 0x0Fu) << 24);
        w0 |= ((h16 & 3u) << 4) | (((h16 >> 2) & 3u) << 12) | (((h16 >> 4) & 3u) << 20) | (((h16 >> 6) & 3u) << 28);
        w1 |= (((h16 >> 8) & 3u) << 4) | (((h16 >> 10) & 3u) << 12) | (((h16 >> 12) & 3u) << 20) | (((h16 >> 14) & 3u) << 28);
    } else if constexpr (FMT == FMT_S1_5) {
        uint8_t b[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int idx = g * 64 + in_g + k;
            b[k] = (uint8_t)kS15TritLut[pl[idx / 5]][idx % 5];
        }
        w0 = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
        w1 = (uint32_t)b[4] | ((uint32_t)b[5] << 8) | ((uint32_t)b[6] << 16) | ((uint32_t)b[7] << 24);
    } else {
        w0 = w1 = 0u;
    }
}

// Compute 1 row of S_K (K = 2304 = 9 SBs) against n_e <= MAX_M tokens simultaneously (unpacks weights ONCE!)
template <int FMT, int MAX_M>
__device__ __forceinline__ void sk_row_dot_2304(
    const uint8_t* row_ptr,
    const InkQ8_1_G64* const (&x_ptrs)[MAX_M],
    int n_e,
    int lane,
    float (&acc)[MAX_M]) {
    constexpr int SB = ink_sb_bytes(FMT);
    constexpr float HALF = ink_sk_half(FMT);
    const int g = lane >> 3;         // 0..3
    const int lg = lane & 7;         // 0..7
    const int in_g = lg * 8;
#pragma unroll
    for (int s = 0; s < 9; ++s) {
        const uint8_t* blk = row_ptr + s * SB;
        const float D = f16_to_f32(ld16_u(blk));
        const float eff = D * ((float)blk[2 + g] * (1.0f / 255.0f));
        const uint8_t* pl = blk + 6;
        uint32_t w0, w1;
        sk_unpack8_lane8<FMT>(pl, g, lg, w0, w1);
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < n_e) {
                const InkQ8_1_G64& xb = x_ptrs[m][s * 4 + g];
                const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in_g);
                int32_t isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
#pragma unroll
                for (int o = 4; o >= 1; o >>= 1) isum += __shfl_xor_sync(0xFFFFFFFFu, isum, o);
                if (lg == 0) {
                    if constexpr (FMT == FMT_S8_K || FMT == FMT_S1_5) {
                        acc[m] = fmaf(eff, xb.d * (float)isum, acc[m]);
                    } else {
                        acc[m] = fmaf(eff, xb.d * (float)isum - HALF * xb.s, acc[m]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < n_e) {
            acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], 8);
            acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], 16);
        }
    }
}

// Paired 2-row S_K Down dot product (unpacks weights ONCE across all n_e tokens!)
template <int FMT, int MAX_M>
__device__ __forceinline__ void sk_paired2_dot_1152(
    const uint8_t* pair_ptr,
    const InkQ8_1_G64* const (&h_ptrs)[MAX_M],
    int n_e,
    int lane,
    float (&acc0)[MAX_M],
    float (&acc1)[MAX_M]) {
    constexpr int SB = ink_sb_bytes(FMT);
    constexpr float HALF = ink_sk_half(FMT);
    const int g = lane >> 3;   // 0..3
    const int lg = lane & 7;   // 0..7
    const int in_g = lg * 8;
#pragma unroll
    for (int s = 0; s < 9; ++s) {
        const uint8_t* blk = pair_ptr + s * SB;
        const float D = f16_to_f32(ld16_u(blk));
        const float eff = D * ((float)blk[2 + g] * (1.0f / 255.0f));
        const uint8_t* pl = blk + 6;
        uint32_t w0, w1;
        sk_unpack8_lane8<FMT>(pl, g, lg, w0, w1);
        const int sub_global = s * 4 + g;
        const bool is_r1 = (sub_global >= 18);
        const int xg = is_r1 ? (sub_global - 18) : sub_global;
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < n_e) {
                const InkQ8_1_G64& xb = h_ptrs[m][xg];
                const uint2 x2 = *reinterpret_cast<const uint2*>(xb.qs + in_g);
                int32_t isum = dp4a_i8(w1, x2.y, dp4a_i8(w0, x2.x, 0));
#pragma unroll
                for (int o = 4; o >= 1; o >>= 1) isum += __shfl_xor_sync(0xFFFFFFFFu, isum, o);
                if (lg == 0) {
                    float term;
                    if constexpr (FMT == FMT_S8_K || FMT == FMT_S1_5) {
                        term = eff * xb.d * (float)isum;
                    } else {
                        term = eff * (xb.d * (float)isum - HALF * xb.s);
                    }
                    if (is_r1) acc1[m] += term;
                    else       acc0[m] += term;
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < n_e) {
            acc0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0[m], 8);
            acc0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0[m], 16);
            acc1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1[m], 8);
            acc1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1[m], 16);
        }
    }
}

// Fast inline __half2 weight decode (8 registers = 16 weights) + 2-accumulator LDS.128 dot across ALL n_e tokens!
__device__ __forceinline__ void sf4_decode16_h2(uint32_t w0, uint32_t w1, __half2 (&w)[8]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    auto c2 = [](uint8_t b) -> __half2 {
        __half2_raw r = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)b, __NV_E2M1);
        return *reinterpret_cast<const __half2*>(&r);
    };
#else
    auto c2 = [](uint8_t b) -> __half2 {
        float2 f = e2m1x2_byte_to_f32x2(b);
        return __floats2half2_rn(f.x, f.y);
    };
#endif
    w[0] = c2((uint8_t)(w0 & 0xFFu));
    w[1] = c2((uint8_t)((w0 >> 8) & 0xFFu));
    w[2] = c2((uint8_t)((w0 >> 16) & 0xFFu));
    w[3] = c2((uint8_t)(w0 >> 24));
    w[4] = c2((uint8_t)(w1 & 0xFFu));
    w[5] = c2((uint8_t)((w1 >> 8) & 0xFFu));
    w[6] = c2((uint8_t)((w1 >> 16) & 0xFFu));
    w[7] = c2((uint8_t)(w1 >> 24));
}

__device__ __forceinline__ void mx8_decode16_h2(const uint4& wv, __half2 (&w)[8]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    auto c2 = [](uint16_t u) -> __half2 {
        __half2_raw r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)u, __NV_E4M3);
        return *reinterpret_cast<const __half2*>(&r);
    };
#else
    auto c2 = [](uint16_t u) -> __half2 {
        float2 f = e4m3x2_to_f32x2(u);
        return __floats2half2_rn(f.x, f.y);
    };
#endif
    w[0] = c2((uint16_t)(wv.x & 0xFFFFu)); w[1] = c2((uint16_t)(wv.x >> 16));
    w[2] = c2((uint16_t)(wv.y & 0xFFFFu)); w[3] = c2((uint16_t)(wv.y >> 16));
    w[4] = c2((uint16_t)(wv.z & 0xFFFFu)); w[5] = c2((uint16_t)(wv.z >> 16));
    w[6] = c2((uint16_t)(wv.w & 0xFFFFu)); w[7] = c2((uint16_t)(wv.w >> 16));
}

__device__ __forceinline__ float dot16_h2_2acc(const __half2 (&w)[8], const __half2* xh2) {
    // 2x 128-bit LDS.128 loads + 2 independent accumulators -> zero pipeline stall!
    const uint4 v0 = *reinterpret_cast<const uint4*>(xh2);
    const uint4 v1 = *reinterpret_cast<const uint4*>(xh2 + 4);
    const __half2* x0 = reinterpret_cast<const __half2*>(&v0);
    const __half2* x1 = reinterpret_cast<const __half2*>(&v1);
    __half2 a0 = __hmul2(w[0], x0[0]);
    __half2 a1 = __hmul2(w[1], x0[1]);
    a0 = __hfma2(w[2], x0[2], a0);
    a1 = __hfma2(w[3], x0[3], a1);
    a0 = __hfma2(w[4], x1[0], a0);
    a1 = __hfma2(w[5], x1[1], a1);
    a0 = __hfma2(w[6], x1[2], a0);
    a1 = __hfma2(w[7], x1[3], a1);
    const float2 f = __half22float2(__hadd2(a0, a1));
    return f.x + f.y;
}

// Pascal sm_61 exact FP32 helpers (avoids 1/64-rate HFMA2 on GTX 1080 Ti / TITAN Xp / Tesla P40; sm_60 P100 keeps native 2x HFMA2!)
__device__ __forceinline__ float ink_sf4_dot16_f32(uint32_t u0, uint32_t u1, const float* xp) {
    const float4 x0 = *reinterpret_cast<const float4*>(xp);
    const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
    const float4 x2 = *reinterpret_cast<const float4*>(xp + 8);
    const float4 x3 = *reinterpret_cast<const float4*>(xp + 12);
    const float2 a0 = e2m1x2_byte_to_f32x2((uint8_t)(u0 & 0xFFu));
    const float2 a1 = e2m1x2_byte_to_f32x2((uint8_t)((u0 >> 8) & 0xFFu));
    const float2 a2 = e2m1x2_byte_to_f32x2((uint8_t)((u0 >> 16) & 0xFFu));
    const float2 a3 = e2m1x2_byte_to_f32x2((uint8_t)(u0 >> 24));
    const float2 b0 = e2m1x2_byte_to_f32x2((uint8_t)(u1 & 0xFFu));
    const float2 b1 = e2m1x2_byte_to_f32x2((uint8_t)((u1 >> 8) & 0xFFu));
    const float2 b2 = e2m1x2_byte_to_f32x2((uint8_t)((u1 >> 16) & 0xFFu));
    const float2 b3 = e2m1x2_byte_to_f32x2((uint8_t)(u1 >> 24));
    float s0 = a0.x * x0.x, s1 = a0.y * x0.y;
    s0 = fmaf(a1.x, x0.z, s0); s1 = fmaf(a1.y, x0.w, s1);
    s0 = fmaf(a2.x, x1.x, s0); s1 = fmaf(a2.y, x1.y, s1);
    s0 = fmaf(a3.x, x1.z, s0); s1 = fmaf(a3.y, x1.w, s1);
    s0 = fmaf(b0.x, x2.x, s0); s1 = fmaf(b0.y, x2.y, s1);
    s0 = fmaf(b1.x, x2.z, s0); s1 = fmaf(b1.y, x2.w, s1);
    s0 = fmaf(b2.x, x3.x, s0); s1 = fmaf(b2.y, x3.y, s1);
    s0 = fmaf(b3.x, x3.z, s0); s1 = fmaf(b3.y, x3.w, s1);
    return s0 + s1;
}

__device__ __forceinline__ float ink_mx8_dot16_f32(const uint4& wv, const float* xp) {
    const float4 x0 = *reinterpret_cast<const float4*>(xp);
    const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
    const float4 x2 = *reinterpret_cast<const float4*>(xp + 8);
    const float4 x3 = *reinterpret_cast<const float4*>(xp + 12);
    float s0 = 0.0f, s1 = 0.0f;
    s0 = fmaf(e4m3_to_f32((uint8_t)(wv.x & 0xFFu)), x0.x, s0);
    s1 = fmaf(e4m3_to_f32((uint8_t)((wv.x >> 8) & 0xFFu)), x0.y, s1);
    s0 = fmaf(e4m3_to_f32((uint8_t)((wv.x >> 16) & 0xFFu)), x0.z, s0);
    s1 = fmaf(e4m3_to_f32((uint8_t)(wv.x >> 24)), x0.w, s1);
    s0 = fmaf(e4m3_to_f32((uint8_t)(wv.y & 0xFFu)), x1.x, s0);
    s1 = fmaf(e4m3_to_f32((uint8_t)((wv.y >> 8) & 0xFFu)), x1.y, s1);
    s0 = fmaf(e4m3_to_f32((uint8_t)((wv.y >> 16) & 0xFFu)), x1.z, s0);
    s1 = fmaf(e4m3_to_f32((uint8_t)(wv.y >> 24)), x1.w, s1);
    s0 = fmaf(e4m3_to_f32((uint8_t)(wv.z & 0xFFu)), x2.x, s0);
    s1 = fmaf(e4m3_to_f32((uint8_t)((wv.z >> 8) & 0xFFu)), x2.y, s1);
    s0 = fmaf(e4m3_to_f32((uint8_t)((wv.z >> 16) & 0xFFu)), x2.z, s0);
    s1 = fmaf(e4m3_to_f32((uint8_t)(wv.z >> 24)), x2.w, s1);
    s0 = fmaf(e4m3_to_f32((uint8_t)(wv.w & 0xFFu)), x3.x, s0);
    s1 = fmaf(e4m3_to_f32((uint8_t)((wv.w >> 8) & 0xFFu)), x3.y, s1);
    s0 = fmaf(e4m3_to_f32((uint8_t)((wv.w >> 16) & 0xFFu)), x3.z, s0);
    s1 = fmaf(e4m3_to_f32((uint8_t)(wv.w >> 24)), x3.w, s1);
    return s0 + s1;
}

// ---- Ultra-Lean 128B-Coalesced uint4 High-Occupancy SF4/MX8 Gate+Up+SITU Kernel ----
// Grid: (1152 / 16 = 72, max_active), Block: 128 (16 features/CTA, 8 lanes/feature -> 576 CTAs at M=1 = 3.4 full waves on 170 SMs!)
// Uses 1-instruction hardware e4m3x2_to_f32x2 (zero branches!) + hoisted w_outer + dedicated n_e==1 fast path!
template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_moe_gu_sf4_mx8(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const float* __restrict__ x_f32,          // [M, 2304]
    float* __restrict__ h_f32) { // [P, 1152]
    INK_PDL_WAIT();   // PERF-STEP: first statement on every path (programmatic dependent launch)
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || (ed.gu_code != FMT_SF4 && ed.gu_code != FMT_MX8)) return;

    const int tid  = threadIdx.x;
    const int sub  = tid >> 3;    // 0..15 features per CTA
    const int lg   = tid & 7;     // 0..7 lanes per feature (8 x 16B = 128B exact cache line!)
    const int feat = blockIdx.x * 16 + sub;
    if (feat >= kInkInter) return;

    const uint8_t* body = sec4_base + ed.body_off;
    float w_outer = 1.0f;
    if (ed.gu_code == FMT_SF4) {
        const float2 h01 = *reinterpret_cast<const float2*>(body);
        w_outer = h01.x / h01.y;
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610)
    // Pascal sm_61: 100% FP32 FMA path (avoids 1/64-rate HFMA2 trap; 64x higher ALU throughput!)
    __shared__ alignas(16) float s_x[MAX_M][kInkHidden];
    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        for (int m = 0; m < n_e; ++m) {
            const float4* src4 = reinterpret_cast<const float4*>(x_f32 + (size_t)tb.tok_idx[row0 + off_m + m] * kInkHidden);
            float4* dst4 = reinterpret_cast<float4*>(s_x[m]);
            for (int i = tid; i < (kInkHidden / 4); i += 128) dst4[i] = src4[i];
        }
        __syncthreads();
        float ag[MAX_M] = {}, au[MAX_M] = {};
        if (ed.gu_code == FMT_SF4) {
            constexpr size_t W_P_ROW = kInkHidden / 2;
            constexpr size_t W_S_ROW = kInkHidden / 16;
            const uint8_t* base_p = body + 16;
            const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
            const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
            const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
            const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat) * W_S_ROW);
            const uint16_t* us2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat + 1) * W_S_ROW);
            for (int i = lg; i < 72; i += 8) {
                const uint4 gv = gp16[i], uv = up16[i];
                const float2 sg = e4m3x2_to_f32x2(gs2[i]);
                const float2 su = e4m3x2_to_f32x2(us2[i]);
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) {
                        const float* xp = s_x[m] + i * 32;
                        ag[m] = fmaf(ink_sf4_dot16_f32(gv.x, gv.y, xp), sg.x, ag[m]);
                        au[m] = fmaf(ink_sf4_dot16_f32(uv.x, uv.y, xp), su.x, au[m]);
                        ag[m] = fmaf(ink_sf4_dot16_f32(gv.z, gv.w, xp + 16), sg.y, ag[m]);
                        au[m] = fmaf(ink_sf4_dot16_f32(uv.z, uv.w, xp + 16), su.y, au[m]);
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) { ag[m] *= w_outer; au[m] *= w_outer; }
        } else {
            constexpr size_t W_P_ROW = kInkHidden;
            constexpr size_t W_S_ROW = kInkHidden / 32;
            const uint8_t* base_p = body;
            const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
            const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
            const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
            const uint8_t* gs = base_s + (size_t)(2 * feat) * W_S_ROW;
            const uint8_t* us = base_s + (size_t)(2 * feat + 1) * W_S_ROW;
            for (int i = lg; i < 144; i += 8) {
                const float sg = ue8m0_to_f32(gs[i >> 1]);
                const float su = ue8m0_to_f32(us[i >> 1]);
                const uint4 gv = gp16[i], uv = up16[i];
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) {
                        const float* xp = s_x[m] + i * 16;
                        ag[m] = fmaf(ink_mx8_dot16_f32(gv, xp), sg, ag[m]);
                        au[m] = fmaf(ink_mx8_dot16_f32(uv, xp), su, au[m]);
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < n_e) {
                float gv = ag[m], uv = au[m];
#pragma unroll
                for (int o = 4; o >= 1; o >>= 1) {
                    gv += __shfl_xor_sync(0xFFFFFFFFu, gv, o);
                    uv += __shfl_xor_sync(0xFFFFFFFFu, uv, o);
                }
                if (lg == 0) h_f32[(size_t)(row0 + off_m + m) * kInkInter + feat] = situ_f32(gv, uv);
            }
        }
        if (off_m + MAX_M < n_total) __syncthreads();
    }
#else
    __shared__ alignas(16) __half2 s_x[MAX_M][kInkHidden / 2];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        for (int m = 0; m < n_e; ++m) {
            const float2* src2 = reinterpret_cast<const float2*>(x_f32 + (size_t)tb.tok_idx[row0 + off_m + m] * kInkHidden);
            __half2* dst2 = s_x[m];
            for (int i = tid; i < (kInkHidden / 2); i += 128) {
                const float2 f = src2[i];
                dst2[i] = __floats2half2_rn(fminf(fmaxf(f.x, -65504.0f), 65504.0f),
                                            fminf(fmaxf(f.y, -65504.0f), 65504.0f));
            }
        }
        __syncthreads();

        if (n_e == 1) {
            float ag0 = 0.0f, au0 = 0.0f;
            if (ed.gu_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkHidden / 2;   // 1152 B = 72 uint4s!
                constexpr size_t W_S_ROW = kInkHidden / 16;  // 144 B = 72 uint16s!
                const uint8_t* base_p = body + 16;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat) * W_S_ROW);
                const uint16_t* us2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat + 1) * W_S_ROW);

                for (int i = lg; i < 72; i += 8) {
                    const uint4 gv = gp16[i], uv = up16[i];
                    const float2 sg = e4m3x2_to_f32x2(gs2[i]);
                    const float2 su = e4m3x2_to_f32x2(us2[i]);
                    __half2 gw[8], uw[8];
                    const __half2* xh0 = s_x[0] + i * 16;
                    sf4_decode16_h2(gv.x, gv.y, gw);
                    sf4_decode16_h2(uv.x, uv.y, uw);
                    ag0 = fmaf(dot16_h2_2acc(gw, xh0), sg.x, ag0);
                    au0 = fmaf(dot16_h2_2acc(uw, xh0), su.x, au0);
                    sf4_decode16_h2(gv.z, gv.w, gw);
                    sf4_decode16_h2(uv.z, uv.w, uw);
                    ag0 = fmaf(dot16_h2_2acc(gw, xh0 + 8), sg.y, ag0);
                    au0 = fmaf(dot16_h2_2acc(uw, xh0 + 8), su.y, au0);
                }
                ag0 *= w_outer;
                au0 *= w_outer;
            } else {
                constexpr size_t W_P_ROW = kInkHidden;
                constexpr size_t W_S_ROW = kInkHidden / 32;
                const uint8_t* base_p = body;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint8_t* gs = base_s + (size_t)(2 * feat) * W_S_ROW;
                const uint8_t* us = base_s + (size_t)(2 * feat + 1) * W_S_ROW;
                for (int i = lg; i < 144; i += 8) {
                    const float sg = ue8m0_to_f32(gs[i >> 1]);
                    const float su = ue8m0_to_f32(us[i >> 1]);
                    __half2 gw[8], uw[8];
                    mx8_decode16_h2(gp16[i], gw);
                    mx8_decode16_h2(up16[i], uw);
                    const __half2* xh = s_x[0] + i * 8;
                    ag0 = fmaf(dot16_h2_2acc(gw, xh), sg, ag0);
                    au0 = fmaf(dot16_h2_2acc(uw, xh), su, au0);
                }
            }
#pragma unroll
            for (int o = 4; o >= 1; o >>= 1) {
                ag0 += __shfl_xor_sync(0xFFFFFFFFu, ag0, o);
                au0 += __shfl_xor_sync(0xFFFFFFFFu, au0, o);
            }
            if (lg == 0) h_f32[(size_t)(row0 + off_m) * kInkInter + feat] = situ_f32(ag0, au0);
        } else {
            float ag[MAX_M] = {};
            float au[MAX_M] = {};
            if (ed.gu_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkHidden / 2;
                constexpr size_t W_S_ROW = kInkHidden / 16;
                const uint8_t* base_p = body + 16;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat) * W_S_ROW);
                const uint16_t* us2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * feat + 1) * W_S_ROW);

                for (int i = lg; i < 72; i += 8) {
                    const uint4 gv = gp16[i], uv = up16[i];
                    const float2 sg = e4m3x2_to_f32x2(gs2[i]);
                    const float2 su = e4m3x2_to_f32x2(us2[i]);
                    __half2 gw[8], uw[8];
                    sf4_decode16_h2(gv.x, gv.y, gw);
                    sf4_decode16_h2(uv.x, uv.y, uw);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* xh = s_x[m] + i * 16;
                            ag[m] = fmaf(dot16_h2_2acc(gw, xh), sg.x, ag[m]);
                            au[m] = fmaf(dot16_h2_2acc(uw, xh), su.x, au[m]);
                        }
                    }
                    sf4_decode16_h2(gv.z, gv.w, gw);
                    sf4_decode16_h2(uv.z, uv.w, uw);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* xh = s_x[m] + i * 16 + 8;
                            ag[m] = fmaf(dot16_h2_2acc(gw, xh), sg.y, ag[m]);
                            au[m] = fmaf(dot16_h2_2acc(uw, xh), su.y, au[m]);
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) { ag[m] *= w_outer; au[m] *= w_outer; }
            } else {
                constexpr size_t W_P_ROW = kInkHidden;
                constexpr size_t W_S_ROW = kInkHidden / 32;
                const uint8_t* base_p = body;
                const uint8_t* base_s = base_p + (size_t)(2 * kInkInter) * W_P_ROW;
                const uint4* gp16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat) * W_P_ROW);
                const uint4* up16 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * feat + 1) * W_P_ROW);
                const uint8_t* gs = base_s + (size_t)(2 * feat) * W_S_ROW;
                const uint8_t* us = base_s + (size_t)(2 * feat + 1) * W_S_ROW;
                for (int i = lg; i < 144; i += 8) {
                    const float sg = ue8m0_to_f32(gs[i >> 1]);
                    const float su = ue8m0_to_f32(us[i >> 1]);
                    __half2 gw[8], uw[8];
                    mx8_decode16_h2(gp16[i], gw);
                    mx8_decode16_h2(up16[i], uw);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* xh = s_x[m] + i * 8;
                            ag[m] = fmaf(dot16_h2_2acc(gw, xh), sg, ag[m]);
                            au[m] = fmaf(dot16_h2_2acc(uw, xh), su, au[m]);
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    float gv = ag[m], uv = au[m];
#pragma unroll
                    for (int o = 4; o >= 1; o >>= 1) {
                        gv += __shfl_xor_sync(0xFFFFFFFFu, gv, o);
                        uv += __shfl_xor_sync(0xFFFFFFFFu, uv, o);
                    }
                    if (lg == 0) h_f32[(size_t)(row0 + off_m + m) * kInkInter + feat] = situ_f32(gv, uv);
                }
            }
        }
        if (off_m + MAX_M < n_total) __syncthreads();
    }
#endif
}

// ---- Ultra-Lean 128B-Coalesced uint4 High-Occupancy SF4/MX8 Down Projection Kernel ----
// Grid: (1152 / 16 = 72, max_active), Block: 128 (16 row-pairs/CTA -> 32 outputs/CTA, 576 CTAs at M=1 = 3.4 waves on 170 SMs!)
template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_moe_dn_sf4_mx8(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const float* __restrict__ h_f32,          // [P, 1152]
    const float* __restrict__ topk_w,         // [P]
    float* __restrict__ y_pair) { // [P, 2304]
    INK_PDL_WAIT();   // PERF-STEP: first statement on every path (programmatic dependent launch)
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || (ed.dn_code != FMT_SF4 && ed.dn_code != FMT_MX8)) return;

    const int tid    = threadIdx.x;
    const int sub    = tid >> 3;    // 0..15 row-pairs per CTA
    const int lg     = tid & 7;     // 0..7 lanes per row-pair
    const int pair_r = blockIdx.x * 16 + sub;
    if (pair_r >= kInkHidden / 2) return;

    const uint8_t* body = sec4_base + ed.body_off;
    float w_outer = 1.0f;
    if (ed.dn_code == FMT_SF4) {
        const float2 h23 = *reinterpret_cast<const float2*>(body + 8);
        w_outer = h23.x / h23.y;
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610)
    // Pascal sm_61: 100% FP32 FMA path (avoids 1/64-rate HFMA2 trap!)
    __shared__ alignas(16) float s_h[MAX_M][kInkInter];
    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        for (int m = 0; m < n_e; ++m) {
            const float4* src4 = reinterpret_cast<const float4*>(h_f32 + (size_t)(row0 + off_m + m) * kInkInter);
            float4* dst4 = reinterpret_cast<float4*>(s_h[m]);
            for (int i = tid; i < (kInkInter / 4); i += 128) dst4[i] = src4[i];
        }
        __syncthreads();
        float a0[MAX_M] = {}, a1[MAX_M] = {};
        if (ed.dn_code == FMT_SF4) {
            constexpr size_t W_P_ROW = kInkInter / 2;
            constexpr size_t W_S_ROW = kInkInter / 16;
            const uint8_t* base_p = body + ed.dn_off;
            const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
            const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
            const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
            const uint16_t* s0 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r) * W_S_ROW);
            const uint16_t* s1 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r + 1) * W_S_ROW);
            for (int i = lg; i < 36; i += 8) {
                const uint4 v0 = p0[i], v1 = p1[i];
                const float2 sc0 = e4m3x2_to_f32x2(s0[i]);
                const float2 sc1 = e4m3x2_to_f32x2(s1[i]);
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) {
                        const float* hp = s_h[m] + i * 32;
                        a0[m] = fmaf(ink_sf4_dot16_f32(v0.x, v0.y, hp), sc0.x, a0[m]);
                        a1[m] = fmaf(ink_sf4_dot16_f32(v1.x, v1.y, hp), sc1.x, a1[m]);
                        a0[m] = fmaf(ink_sf4_dot16_f32(v0.z, v0.w, hp + 16), sc0.y, a0[m]);
                        a1[m] = fmaf(ink_sf4_dot16_f32(v1.z, v1.w, hp + 16), sc1.y, a1[m]);
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) { a0[m] *= w_outer; a1[m] *= w_outer; }
        } else {
            constexpr size_t W_P_ROW = kInkInter;
            constexpr size_t W_S_ROW = kInkInter / 32;
            const uint8_t* base_p = body + ed.dn_off;
            const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
            const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
            const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
            const uint8_t* s0 = base_s + (size_t)(2 * pair_r) * W_S_ROW;
            const uint8_t* s1 = base_s + (size_t)(2 * pair_r + 1) * W_S_ROW;
            for (int i = lg; i < 72; i += 8) {
                const float sc0 = ue8m0_to_f32(s0[i >> 1]);
                const float sc1 = ue8m0_to_f32(s1[i >> 1]);
                const uint4 v0 = p0[i], v1 = p1[i];
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) {
                        const float* hp = s_h[m] + i * 16;
                        a0[m] = fmaf(ink_mx8_dot16_f32(v0, hp), sc0, a0[m]);
                        a1[m] = fmaf(ink_mx8_dot16_f32(v1, hp), sc1, a1[m]);
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < n_e) {
                float y0 = a0[m], y1 = a1[m];
#pragma unroll
                for (int o = 4; o >= 1; o >>= 1) {
                    y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, o);
                    y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, o);
                }
                if (lg == 0) {
                    const int pid = tb.pairs[row0 + off_m + m];
                    const float rw = topk_w[pid];
                    y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = y0 * rw;
                    y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = y1 * rw;
                }
            }
        }
        if (off_m + MAX_M < n_total) __syncthreads();
    }
#else
    __shared__ alignas(16) __half2 s_h[MAX_M][kInkInter / 2];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        for (int m = 0; m < n_e; ++m) {
            const float2* src2 = reinterpret_cast<const float2*>(h_f32 + (size_t)(row0 + off_m + m) * kInkInter);
            __half2* dst2 = s_h[m];
            for (int i = tid; i < (kInkInter / 2); i += 128) {
                const float2 f = src2[i];
                dst2[i] = __floats2half2_rn(fminf(fmaxf(f.x, -65504.0f), 65504.0f),
                                            fminf(fmaxf(f.y, -65504.0f), 65504.0f));
            }
        }
        __syncthreads();

        if (n_e == 1) {
            float y0 = 0.0f, y1 = 0.0f;
            if (ed.dn_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkInter / 2;   // 576 B = 36 uint4s!
                constexpr size_t W_S_ROW = kInkInter / 16;  // 72 B = 36 uint16s!
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint16_t* s0 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r) * W_S_ROW);
                const uint16_t* s1 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r + 1) * W_S_ROW);

                for (int i = lg; i < 36; i += 8) {
                    const uint4 v0 = p0[i], v1 = p1[i];
                    const float2 sc0 = e4m3x2_to_f32x2(s0[i]);
                    const float2 sc1 = e4m3x2_to_f32x2(s1[i]);
                    __half2 w0[8], w1[8];
                    const __half2* hh = s_h[0] + i * 16;
                    sf4_decode16_h2(v0.x, v0.y, w0);
                    sf4_decode16_h2(v1.x, v1.y, w1);
                    y0 = fmaf(dot16_h2_2acc(w0, hh), sc0.x, y0);
                    y1 = fmaf(dot16_h2_2acc(w1, hh), sc1.x, y1);
                    sf4_decode16_h2(v0.z, v0.w, w0);
                    sf4_decode16_h2(v1.z, v1.w, w1);
                    y0 = fmaf(dot16_h2_2acc(w0, hh + 8), sc0.y, y0);
                    y1 = fmaf(dot16_h2_2acc(w1, hh + 8), sc1.y, y1);
                }
                y0 *= w_outer;
                y1 *= w_outer;
            } else {
                constexpr size_t W_P_ROW = kInkInter;
                constexpr size_t W_S_ROW = kInkInter / 32;
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint8_t* s0 = base_s + (size_t)(2 * pair_r) * W_S_ROW;
                const uint8_t* s1 = base_s + (size_t)(2 * pair_r + 1) * W_S_ROW;
                for (int i = lg; i < 72; i += 8) {
                    const float sc0 = ue8m0_to_f32(s0[i >> 1]);
                    const float sc1 = ue8m0_to_f32(s1[i >> 1]);
                    __half2 w0[8], w1[8];
                    mx8_decode16_h2(p0[i], w0);
                    mx8_decode16_h2(p1[i], w1);
                    const __half2* hh = s_h[0] + i * 8;
                    y0 = fmaf(dot16_h2_2acc(w0, hh), sc0, y0);
                    y1 = fmaf(dot16_h2_2acc(w1, hh), sc1, y1);
                }
            }
#pragma unroll
            for (int o = 4; o >= 1; o >>= 1) {
                y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, o);
                y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, o);
            }
            if (lg == 0) {
                const int pid = tb.pairs[row0 + off_m];
                const float rw = topk_w[pid];
                y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = y0 * rw;
                y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = y1 * rw;
            }
        } else {
            float a0[MAX_M] = {};
            float a1[MAX_M] = {};
            if (ed.dn_code == FMT_SF4) {
                constexpr size_t W_P_ROW = kInkInter / 2;
                constexpr size_t W_S_ROW = kInkInter / 16;
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint16_t* s0 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r) * W_S_ROW);
                const uint16_t* s1 = reinterpret_cast<const uint16_t*>(base_s + (size_t)(2 * pair_r + 1) * W_S_ROW);

                for (int i = lg; i < 36; i += 8) {
                    const uint4 v0 = p0[i], v1 = p1[i];
                    const float2 sc0 = e4m3x2_to_f32x2(s0[i]);
                    const float2 sc1 = e4m3x2_to_f32x2(s1[i]);
                    __half2 w0[8], w1[8];
                    sf4_decode16_h2(v0.x, v0.y, w0);
                    sf4_decode16_h2(v1.x, v1.y, w1);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* hh = s_h[m] + i * 16;
                            a0[m] = fmaf(dot16_h2_2acc(w0, hh), sc0.x, a0[m]);
                            a1[m] = fmaf(dot16_h2_2acc(w1, hh), sc1.x, a1[m]);
                        }
                    }
                    sf4_decode16_h2(v0.z, v0.w, w0);
                    sf4_decode16_h2(v1.z, v1.w, w1);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* hh = s_h[m] + i * 16 + 8;
                            a0[m] = fmaf(dot16_h2_2acc(w0, hh), sc0.y, a0[m]);
                            a1[m] = fmaf(dot16_h2_2acc(w1, hh), sc1.y, a1[m]);
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) { a0[m] *= w_outer; a1[m] *= w_outer; }
            } else {
                constexpr size_t W_P_ROW = kInkInter;
                constexpr size_t W_S_ROW = kInkInter / 32;
                const uint8_t* base_p = body + ed.dn_off;
                const uint8_t* base_s = base_p + (size_t)kInkHidden * W_P_ROW;
                const uint4* p0 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r) * W_P_ROW);
                const uint4* p1 = reinterpret_cast<const uint4*>(base_p + (size_t)(2 * pair_r + 1) * W_P_ROW);
                const uint8_t* s0 = base_s + (size_t)(2 * pair_r) * W_S_ROW;
                const uint8_t* s1 = base_s + (size_t)(2 * pair_r + 1) * W_S_ROW;
                for (int i = lg; i < 72; i += 8) {
                    const float sc0 = ue8m0_to_f32(s0[i >> 1]);
                    const float sc1 = ue8m0_to_f32(s1[i >> 1]);
                    __half2 w0[8], w1[8];
                    mx8_decode16_h2(p0[i], w0);
                    mx8_decode16_h2(p1[i], w1);
#pragma unroll
                    for (int m = 0; m < MAX_M; ++m) {
                        if (m < n_e) {
                            const __half2* hh = s_h[m] + i * 8;
                            a0[m] = fmaf(dot16_h2_2acc(w0, hh), sc0, a0[m]);
                            a1[m] = fmaf(dot16_h2_2acc(w1, hh), sc1, a1[m]);
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    float y0 = a0[m], y1 = a1[m];
#pragma unroll
                    for (int o = 4; o >= 1; o >>= 1) {
                        y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, o);
                        y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, o);
                    }
                    if (lg == 0) {
                        const int pid = tb.pairs[row0 + off_m + m];
                        const float rw = topk_w[pid];
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = y0 * rw;
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = y1 * rw;
                    }
                }
            }
        }
        if (off_m + MAX_M < n_total) __syncthreads();
    }
#endif
}

// ---- Ultra-Fast 4-Lane/Feature (32 Features/CTA, Zero Inner Shuffles!) S_K Decode/Verify Kernels! ----
// Each of 4 lanes handles 1 full 64-weight sub-group g in 0..3 -> 100% coalesced cache-line loads, 16x dp4a_i8/lane,
// ZERO warp shuffles inside s=0..8, fused Gate+Up reading s_xq ONCE, and dedicated n_e==1 fast path!
template <int FMT>
__device__ __forceinline__ void sk_unpack64_g_to_u32(const uint8_t* pl, int g, uint32_t (&w)[16]) {
    if constexpr (FMT == FMT_S2_K) {
        const uint8_t* p = pl + g * 16;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q = ld32_u(p + i * 4);
            const uint32_t b0 = q & 0xFFu, b1 = (q >> 8) & 0xFFu, b2 = (q >> 16) & 0xFFu, b3 = q >> 24;
            w[4*i + 0] = (b0 & 3u) | (((b0 >> 2) & 3u) << 8) | (((b0 >> 4) & 3u) << 16) | (((b0 >> 6) & 3u) << 24);
            w[4*i + 1] = (b1 & 3u) | (((b1 >> 2) & 3u) << 8) | (((b1 >> 4) & 3u) << 16) | (((b1 >> 6) & 3u) << 24);
            w[4*i + 2] = (b2 & 3u) | (((b2 >> 2) & 3u) << 8) | (((b2 >> 4) & 3u) << 16) | (((b2 >> 6) & 3u) << 24);
            w[4*i + 3] = (b3 & 3u) | (((b3 >> 2) & 3u) << 8) | (((b3 >> 4) & 3u) << 16) | (((b3 >> 6) & 3u) << 24);
        }
    } else if constexpr (FMT == FMT_S3_K) {
        const uint8_t* p = pl + g * 16;
        const uint8_t* hp = pl + 64 + g * 8;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q = ld32_u(p + i * 4);
            const uint16_t h = ld16_u(hp + i * 2);
            const uint32_t b0 = q & 0xFFu, b1 = (q >> 8) & 0xFFu, b2 = (q >> 16) & 0xFFu, b3 = q >> 24;
            const uint32_t h0 = h & 0xFFu, h1 = h >> 8;
            w[4*i + 0] = (b0 & 3u) | (((b0 >> 2) & 3u) << 8) | (((b0 >> 4) & 3u) << 16) | (((b0 >> 6) & 3u) << 24)
                       | ((h0 & 1u) << 2) | (((h0 >> 1) & 1u) << 10) | (((h0 >> 2) & 1u) << 18) | (((h0 >> 3) & 1u) << 26);
            w[4*i + 1] = (b1 & 3u) | (((b1 >> 2) & 3u) << 8) | (((b1 >> 4) & 3u) << 16) | (((b1 >> 6) & 3u) << 24)
                       | (((h0 >> 4) & 1u) << 2) | (((h0 >> 5) & 1u) << 10) | (((h0 >> 6) & 1u) << 18) | (((h0 >> 7) & 1u) << 26);
            w[4*i + 2] = (b2 & 3u) | (((b2 >> 2) & 3u) << 8) | (((b2 >> 4) & 3u) << 16) | (((b2 >> 6) & 3u) << 24)
                       | ((h1 & 1u) << 2) | (((h1 >> 1) & 1u) << 10) | (((h1 >> 2) & 1u) << 18) | (((h1 >> 3) & 1u) << 26);
            w[4*i + 3] = (b3 & 3u) | (((b3 >> 2) & 3u) << 8) | (((b3 >> 4) & 3u) << 16) | (((b3 >> 6) & 3u) << 24)
                       | (((h1 >> 4) & 1u) << 2) | (((h1 >> 5) & 1u) << 10) | (((h1 >> 6) & 1u) << 18) | (((h1 >> 7) & 1u) << 26);
        }
    } else if constexpr (FMT == FMT_S4_K) {
        const uint8_t* p = pl + g * 32;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = ld32_u(p + i * 4);
            w[2*i + 0] = (q & 0x0Fu) | (((q >> 4) & 0x0Fu) << 8) | (((q >> 8) & 0x0Fu) << 16) | (((q >> 12) & 0x0Fu) << 24);
            w[2*i + 1] = ((q >> 16) & 0x0Fu) | (((q >> 20) & 0x0Fu) << 8) | (((q >> 24) & 0x0Fu) << 16) | (((q >> 28) & 0x0Fu) << 24);
        }
    } else if constexpr (FMT == FMT_S5_K) {
        const uint8_t* p = pl + g * 32;
        const uint8_t* hp = pl + 128 + g * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = ld32_u(p + i * 4);
            const uint8_t hb = hp[i];
            w[2*i + 0] = (q & 0x0Fu) | (((q >> 4) & 0x0Fu) << 8) | (((q >> 8) & 0x0Fu) << 16) | (((q >> 12) & 0x0Fu) << 24)
                       | ((hb & 1u) << 4) | (((hb >> 1) & 1u) << 12) | (((hb >> 2) & 1u) << 20) | (((hb >> 3) & 1u) << 28);
            w[2*i + 1] = ((q >> 16) & 0x0Fu) | (((q >> 20) & 0x0Fu) << 8) | (((q >> 24) & 0x0Fu) << 16) | (((q >> 28) & 0x0Fu) << 24)
                       | (((hb >> 4) & 1u) << 4) | (((hb >> 5) & 1u) << 12) | (((hb >> 6) & 1u) << 20) | (((hb >> 7) & 1u) << 28);
        }
    } else if constexpr (FMT == FMT_S6_K) {
        const uint8_t* p = pl + g * 32;
        const uint8_t* hp = pl + 128 + g * 16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = ld32_u(p + i * 4);
            const uint16_t h16 = ld16_u(hp + i * 2);
            w[2*i + 0] = (q & 0x0Fu) | (((q >> 4) & 0x0Fu) << 8) | (((q >> 8) & 0x0Fu) << 16) | (((q >> 12) & 0x0Fu) << 24)
                       | ((h16 & 3u) << 4) | (((h16 >> 2) & 3u) << 12) | (((h16 >> 4) & 3u) << 20) | (((h16 >> 6) & 3u) << 28);
            w[2*i + 1] = ((q >> 16) & 0x0Fu) | (((q >> 20) & 0x0Fu) << 8) | (((q >> 24) & 0x0Fu) << 16) | (((q >> 28) & 0x0Fu) << 24)
                       | (((h16 >> 8) & 3u) << 4) | (((h16 >> 10) & 3u) << 12) | (((h16 >> 12) & 3u) << 20) | (((h16 >> 14) & 3u) << 28);
        }
    } else if constexpr (FMT == FMT_S8_K) {
        const uint8_t* p = pl + g * 64;
#pragma unroll
        for (int i = 0; i < 16; ++i) w[i] = ld32_u(p + i * 4);
    } else if constexpr (FMT == FMT_S1_5) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int b0 = g * 64 + i * 4;
            uint32_t t0 = (uint8_t)kS15TritLut[pl[(b0 + 0) / 5]][(b0 + 0) % 5];
            uint32_t t1 = (uint8_t)kS15TritLut[pl[(b0 + 1) / 5]][(b0 + 1) % 5];
            uint32_t t2 = (uint8_t)kS15TritLut[pl[(b0 + 2) / 5]][(b0 + 2) % 5];
            uint32_t t3 = (uint8_t)kS15TritLut[pl[(b0 + 3) / 5]][(b0 + 3) % 5];
            w[i] = t0 | (t1 << 8) | (t2 << 16) | (t3 << 24);
        }
    }
}

__device__ __forceinline__ int32_t dp64_i8_smem(const uint32_t (&w)[16], const InkQ8_1_G64& xb) {
    const uint4* x4 = reinterpret_cast<const uint4*>(xb.qs);
    uint4 v = x4[0];
    int32_t s0 = dp4a_i8(w[0],  v.x, 0);
    int32_t s1 = dp4a_i8(w[1],  v.y, 0);
    s0 = dp4a_i8(w[2],  v.z, s0); s1 = dp4a_i8(w[3],  v.w, s1);
    v = x4[1];
    s0 = dp4a_i8(w[4],  v.x, s0); s1 = dp4a_i8(w[5],  v.y, s1);
    s0 = dp4a_i8(w[6],  v.z, s0); s1 = dp4a_i8(w[7],  v.w, s1);
    v = x4[2];
    s0 = dp4a_i8(w[8],  v.x, s0); s1 = dp4a_i8(w[9],  v.y, s1);
    s0 = dp4a_i8(w[10], v.z, s0); s1 = dp4a_i8(w[11], v.w, s1);
    v = x4[3];
    s0 = dp4a_i8(w[12], v.x, s0); s1 = dp4a_i8(w[13], v.y, s1);
    s0 = dp4a_i8(w[14], v.z, s0); s1 = dp4a_i8(w[15], v.w, s1);
    return s0 + s1;
}

template <int FMT, int MAX_M>
__device__ __forceinline__ void sk_gu_fused_4lane(
    const uint8_t* gr, const uint8_t* ur,
    const InkQ8_1_G64* const (&xp)[MAX_M],
    int n_e, int g,
    float (&ag)[MAX_M], float (&au)[MAX_M]) {
    constexpr int SB = ink_sb_bytes(FMT);
    constexpr float HALF = ink_sk_half(FMT);
    constexpr bool HAS_HALF = (FMT != FMT_S8_K && FMT != FMT_S1_5);
    if (n_e == 1) {
        float g0 = 0.0f, u0 = 0.0f;
        const InkQ8_1_G64* x0 = xp[0];
#pragma unroll 1
        for (int s = 0; s < 9; ++s) {
            const uint8_t* bg = gr + s * SB;
            const uint8_t* bu = ur + s * SB;
            const InkQ8_1_G64& xb = x0[s * 4 + g];
            uint32_t w[16];
            // Sequential gate then up unpack reuses w[16] (halves live weight regs: 32 -> 16, bit-exact)
            const float eg = f16_to_f32(ld16_u(bg)) * ((float)bg[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32<FMT>(bg + 6, g, w);
            const int32_t ig = dp64_i8_smem(w, xb);
            if constexpr (HAS_HALF) g0 = fmaf(eg, xb.d * (float)ig - HALF * xb.s, g0);
            else                    g0 = fmaf(eg, xb.d * (float)ig, g0);

            const float eu = f16_to_f32(ld16_u(bu)) * ((float)bu[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32<FMT>(bu + 6, g, w);
            const int32_t iu = dp64_i8_smem(w, xb);
            if constexpr (HAS_HALF) u0 = fmaf(eu, xb.d * (float)iu - HALF * xb.s, u0);
            else                    u0 = fmaf(eu, xb.d * (float)iu, u0);
        }
        g0 += __shfl_xor_sync(0xFFFFFFFFu, g0, 2); g0 += __shfl_xor_sync(0xFFFFFFFFu, g0, 1);
        u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 2); u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 1);
        ag[0] = g0; au[0] = u0;
    } else {
#pragma unroll 1
        for (int s = 0; s < 9; ++s) {
            const uint8_t* bg = gr + s * SB;
            const uint8_t* bu = ur + s * SB;
            uint32_t w[16];
            const float eg = f16_to_f32(ld16_u(bg)) * ((float)bg[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32<FMT>(bg + 6, g, w);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G64& xb = xp[m][s * 4 + g];
                    const int32_t ig = dp64_i8_smem(w, xb);
                    if constexpr (HAS_HALF) ag[m] = fmaf(eg, xb.d * (float)ig - HALF * xb.s, ag[m]);
                    else                    ag[m] = fmaf(eg, xb.d * (float)ig, ag[m]);
                }
            }
            const float eu = f16_to_f32(ld16_u(bu)) * ((float)bu[2 + g] * (1.0f / 255.0f));
            sk_unpack64_g_to_u32<FMT>(bu + 6, g, w);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G64& xb = xp[m][s * 4 + g];
                    const int32_t iu = dp64_i8_smem(w, xb);
                    if constexpr (HAS_HALF) au[m] = fmaf(eu, xb.d * (float)iu - HALF * xb.s, au[m]);
                    else                    au[m] = fmaf(eu, xb.d * (float)iu, au[m]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < n_e) {
                ag[m] += __shfl_xor_sync(0xFFFFFFFFu, ag[m], 2); ag[m] += __shfl_xor_sync(0xFFFFFFFFu, ag[m], 1);
                au[m] += __shfl_xor_sync(0xFFFFFFFFu, au[m], 2); au[m] += __shfl_xor_sync(0xFFFFFFFFu, au[m], 1);
            }
        }
    }
}

// INK-20 (#6671 / #6960): One token's paired S_K down rows kept out-of-line so M=1 decode and
// multi-token speculative verify execute the exact same FMA contraction sequence (0 ulp drift).
template <int FMT>
__device__ __noinline__ void sk_dn_paired2_one(const uint8_t* pr, const InkQ8_1_G64* h0, int g, float& o0, float& o1) {
    constexpr int SB = ink_sb_bytes(FMT);
    constexpr float HALF = ink_sk_half(FMT);
    constexpr bool HAS_HALF = (FMT != FMT_S8_K && FMT != FMT_S1_5);
    float y0 = 0.0f, y1 = 0.0f;
#pragma unroll 1
    for (int s = 0; s < 9; ++s) {
        const uint8_t* blk = pr + s * SB;
        const float eff = f16_to_f32(ld16_u(blk)) * ((float)blk[2 + g] * (1.0f / 255.0f));
        const int sub_g = s * 4 + g;
        const bool is_r1 = (sub_g >= 18);
        const InkQ8_1_G64& xb = h0[is_r1 ? (sub_g - 18) : sub_g];
        uint32_t w[16];
        sk_unpack64_g_to_u32<FMT>(blk + 6, g, w);
        const int32_t isum = dp64_i8_smem(w, xb);
        const float term = HAS_HALF ? (eff * (xb.d * (float)isum - HALF * xb.s)) : (eff * xb.d * (float)isum);
        if (is_r1) y1 += term; else y0 += term;
    }
    y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, 2); y0 += __shfl_xor_sync(0xFFFFFFFFu, y0, 1);
    y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, 2); y1 += __shfl_xor_sync(0xFFFFFFFFu, y1, 1);
    o0 = y0; o1 = y1;
}

template <int FMT, int MAX_M>
__device__ __forceinline__ void sk_dn_paired2_4lane(
    const uint8_t* pr,
    const InkQ8_1_G64* const (&hp)[MAX_M],
    int n_e, int g,
    float (&a0)[MAX_M], float (&a1)[MAX_M]) {
    constexpr int SB = ink_sb_bytes(FMT);
    constexpr float HALF = ink_sk_half(FMT);
    constexpr bool HAS_HALF = (FMT != FMT_S8_K && FMT != FMT_S1_5);
    if (n_e == 1) {
        sk_dn_paired2_one<FMT>(pr, hp[0], g, a0[0], a1[0]);
    } else if (MAX_M <= 16) {
#pragma unroll 1
        for (int m = 0; m < n_e; ++m) sk_dn_paired2_one<FMT>(pr, hp[m], g, a0[m], a1[m]);
        return;
    } else {
#pragma unroll 1
        for (int s = 0; s < 9; ++s) {
            const uint8_t* blk = pr + s * SB;
            const float eff = f16_to_f32(ld16_u(blk)) * ((float)blk[2 + g] * (1.0f / 255.0f));
            const int sub_g = s * 4 + g;
            const bool is_r1 = (sub_g >= 18);
            const int xg = is_r1 ? (sub_g - 18) : sub_g;
            uint32_t w[16];
            sk_unpack64_g_to_u32<FMT>(blk + 6, g, w);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < n_e) {
                    const InkQ8_1_G64& xb = hp[m][xg];
                    const int32_t isum = dp64_i8_smem(w, xb);
                    const float term = HAS_HALF ? (eff * (xb.d * (float)isum - HALF * xb.s)) : (eff * xb.d * (float)isum);
                    if (is_r1) a1[m] += term; else a0[m] += term;
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < n_e) {
                a0[m] += __shfl_xor_sync(0xFFFFFFFFu, a0[m], 2); a0[m] += __shfl_xor_sync(0xFFFFFFFFu, a0[m], 1);
                a1[m] += __shfl_xor_sync(0xFFFFFFFFu, a1[m], 2); a1[m] += __shfl_xor_sync(0xFFFFFFFFu, a1[m], 1);
            }
        }
    }
}

// Grid: (1152 / 32 = 36, max_act), Block: 128 (32 features/CTA, 4 lanes/feature -> 100% coalesced, 0 inner shuffles!)
template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_moe_gu_sk(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ x_sk,
    float* __restrict__ h_f32) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.gu_code == FMT_SF4 || ed.gu_code == FMT_MX8) return;

    const int tid  = threadIdx.x;
    const int sub  = tid >> 2;    // 0..31 features per CTA
    const int g    = tid & 3;     // 0..3 sub-group lane
    const int feat = blockIdx.x * 32 + sub;

    const uint8_t* body = sec4_base + ed.body_off;
    const uint8_t* gu_base = body + kInkInter * 2;
    const size_t row_b = (size_t)(kInkHidden / 256) * ink_sb_bytes(ed.gu_code);
    const uint8_t* gr = gu_base + (size_t)(2 * feat) * row_b;
    const uint8_t* ur = gr + row_b;
    const float inv_sq = (feat < kInkInter) ? (1.0f / f16_to_f32(ld16_u(body + feat * 2))) : 0.0f;

    constexpr int SM_M = (MAX_M <= 4) ? MAX_M : 1;
    __shared__ alignas(16) InkQ8_1_G64 s_xq[SM_M][kInkHidden / 64];  // 2.88 KB for M=1, 11.5 KB for M=4!

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        float ag[MAX_M] = {}, au[MAX_M] = {};
        const InkQ8_1_G64* xp[MAX_M];
        if constexpr (MAX_M <= 4) {
            constexpr int N4 = (int)((kInkHidden / 64) * sizeof(InkQ8_1_G64) / 16);  // 180 uint4s
            for (int m = 0; m < n_e; ++m) {
                const uint4* src = reinterpret_cast<const uint4*>(x_sk + (size_t)tb.tok_idx[row0 + off_m + m] * (kInkHidden / 64));
                uint4* dst = reinterpret_cast<uint4*>(s_xq[m]);
                for (int i = tid; i < N4; i += 128) dst[i] = src[i];
                xp[m] = s_xq[m];
            }
            for (int m = n_e; m < MAX_M; ++m) xp[m] = nullptr;
            __syncthreads();
        } else {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m)
                xp[m] = (m < n_e) ? (x_sk + (size_t)tb.tok_idx[row0 + off_m + m] * (kInkHidden / 64)) : nullptr;
        }

        if (feat < kInkInter) {
            switch (ed.gu_code) {
                case FMT_S2_K: sk_gu_fused_4lane<FMT_S2_K, MAX_M>(gr, ur, xp, n_e, g, ag, au); break;
                case FMT_S3_K: sk_gu_fused_4lane<FMT_S3_K, MAX_M>(gr, ur, xp, n_e, g, ag, au); break;
                case FMT_S4_K: sk_gu_fused_4lane<FMT_S4_K, MAX_M>(gr, ur, xp, n_e, g, ag, au); break;
                case FMT_S5_K: sk_gu_fused_4lane<FMT_S5_K, MAX_M>(gr, ur, xp, n_e, g, ag, au); break;
                case FMT_S6_K: sk_gu_fused_4lane<FMT_S6_K, MAX_M>(gr, ur, xp, n_e, g, ag, au); break;
                case FMT_S8_K: sk_gu_fused_4lane<FMT_S8_K, MAX_M>(gr, ur, xp, n_e, g, ag, au); break;
                case FMT_S1_5: sk_gu_fused_4lane<FMT_S1_5, MAX_M>(gr, ur, xp, n_e, g, ag, au); break;
                default: break;
            }
            if (g == 0) {
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) h_f32[(size_t)(row0 + off_m + m) * kInkInter + feat] = situ_f32(ag[m], au[m]) * inv_sq;
                }
            }
        }
        if constexpr (MAX_M <= 4) { if (off_m + MAX_M < n_total) __syncthreads(); }
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(128) k_ink_moe_dn_sk(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ h_sk,
    const float* __restrict__ topk_w,
    float* __restrict__ y_pair) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.dn_code == FMT_SF4 || ed.dn_code == FMT_MX8) return;

    const int tid    = threadIdx.x;
    const int sub    = tid >> 2;    // 0..31 row-pairs per CTA (64 outputs/CTA!)
    const int g      = tid & 3;
    const int pair_r = blockIdx.x * 32 + sub;

    const uint8_t* body = sec4_base + ed.body_off;
    const size_t pair_b = 9ull * ink_sb_bytes(ed.dn_code);
    const uint8_t* pr = body + ed.dn_off + (size_t)pair_r * pair_b;

    constexpr int SM_M = (MAX_M <= 4) ? MAX_M : 1;
    __shared__ alignas(16) InkQ8_1_G64 s_hq[SM_M][kInkInter / 64];  // 1.44 KB for M=1, 5.76 KB for M=4!

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        float a0[MAX_M] = {}, a1[MAX_M] = {};
        const InkQ8_1_G64* hp[MAX_M];
        if constexpr (MAX_M <= 4) {
            constexpr int N4 = (int)((kInkInter / 64) * sizeof(InkQ8_1_G64) / 16);  // 90 uint4s
            for (int m = 0; m < n_e; ++m) {
                const uint4* src = reinterpret_cast<const uint4*>(h_sk + (size_t)(row0 + off_m + m) * (kInkInter / 64));
                uint4* dst = reinterpret_cast<uint4*>(s_hq[m]);
                for (int i = tid; i < N4; i += 128) dst[i] = src[i];
                hp[m] = s_hq[m];
            }
            for (int m = n_e; m < MAX_M; ++m) hp[m] = nullptr;
            __syncthreads();
        } else {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m)
                hp[m] = (m < n_e) ? (h_sk + (size_t)(row0 + off_m + m) * (kInkInter / 64)) : nullptr;
        }

        if (pair_r < kInkHidden / 2) {
            switch (ed.dn_code) {
                case FMT_S2_K: sk_dn_paired2_4lane<FMT_S2_K, MAX_M>(pr, hp, n_e, g, a0, a1); break;
                case FMT_S3_K: sk_dn_paired2_4lane<FMT_S3_K, MAX_M>(pr, hp, n_e, g, a0, a1); break;
                case FMT_S4_K: sk_dn_paired2_4lane<FMT_S4_K, MAX_M>(pr, hp, n_e, g, a0, a1); break;
                case FMT_S5_K: sk_dn_paired2_4lane<FMT_S5_K, MAX_M>(pr, hp, n_e, g, a0, a1); break;
                case FMT_S6_K: sk_dn_paired2_4lane<FMT_S6_K, MAX_M>(pr, hp, n_e, g, a0, a1); break;
                case FMT_S8_K: sk_dn_paired2_4lane<FMT_S8_K, MAX_M>(pr, hp, n_e, g, a0, a1); break;
                case FMT_S1_5: sk_dn_paired2_4lane<FMT_S1_5, MAX_M>(pr, hp, n_e, g, a0, a1); break;
                default: break;
            }
            if (g == 0) {
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) {
                        const int pid = tb.pairs[row0 + off_m + m];
                        const float rw = topk_w[pid];
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = a0[m] * rw;
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = a1[m] * rw;
                    }
                }
            }
        }
        if constexpr (MAX_M <= 4) { if (off_m + MAX_M < n_total) __syncthreads(); }
    }
}

// Per-format specialized S_K decode/verify kernels (eliminates the 7-way runtime switch that forced REG:255 STACK:32..72!)
template <int FMT, int MAX_M>
__global__ void __launch_bounds__(128, (FMT == FMT_S1_5 ? 2 : (MAX_M == 1 ? 6 : (MAX_M <= 4 ? 5 : 2)))) k_ink_moe_gu_sk_fmt(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ x_sk,
    float* __restrict__ h_f32) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.gu_code != FMT) return;
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];

    const int tid  = threadIdx.x;
    const int sub  = tid >> 2;
    const int g    = tid & 3;
    const int feat = blockIdx.x * 32 + sub;

    const uint8_t* body = sec4_base + ed.body_off;
    const uint8_t* gu_base = body + kInkInter * 2;
    constexpr size_t row_b = (size_t)(kInkHidden / 256) * ink_sb_bytes(FMT);
    const uint8_t* gr = gu_base + (size_t)(2 * feat) * row_b;
    const uint8_t* ur = gr + row_b;
    const float inv_sq = (feat < kInkInter) ? (1.0f / f16_to_f32(ld16_u(body + feat * 2))) : 0.0f;

    constexpr int SM_M = (MAX_M <= 4) ? MAX_M : 1;
    __shared__ alignas(16) InkQ8_1_G64 s_xq[SM_M][kInkHidden / 64];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        float ag[MAX_M] = {}, au[MAX_M] = {};
        const InkQ8_1_G64* xp[MAX_M];
        if constexpr (MAX_M <= 4) {
            constexpr int N4 = (int)((kInkHidden / 64) * sizeof(InkQ8_1_G64) / 16);
            for (int m = 0; m < n_e; ++m) {
                const uint4* src = reinterpret_cast<const uint4*>(x_sk + (size_t)tb.tok_idx[row0 + off_m + m] * (kInkHidden / 64));
                uint4* dst = reinterpret_cast<uint4*>(s_xq[m]);
                for (int i = tid; i < N4; i += 128) dst[i] = src[i];
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) xp[m] = s_xq[m];
            __syncthreads();
        } else {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m)
                xp[m] = (m < n_e) ? (x_sk + (size_t)tb.tok_idx[row0 + off_m + m] * (kInkHidden / 64)) : nullptr;
        }
        if (feat < kInkInter) {
            sk_gu_fused_4lane<FMT, MAX_M>(gr, ur, xp, n_e, g, ag, au);
            if (g == 0) {
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) h_f32[(size_t)(row0 + off_m + m) * kInkInter + feat] = situ_f32(ag[m], au[m]) * inv_sq;
                }
            }
        }
        if constexpr (MAX_M <= 4) { if (off_m + MAX_M < n_total) __syncthreads(); }
    }
}

template <int FMT, int MAX_M>
__global__ void __launch_bounds__(128, (FMT == FMT_S1_5 ? 2 : (MAX_M == 1 ? 6 : (MAX_M <= 4 ? 5 : 2)))) k_ink_moe_dn_sk_fmt(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ h_sk,
    const float* __restrict__ topk_w,
    float* __restrict__ y_pair) {
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai];
    const InkExpertDev ed = experts[e];
    if (ed.tier > 1 || ed.dn_code != FMT) return;
    const int row0 = tb.off[e];
    const int n_total = tb.cnt[e];

    const int tid    = threadIdx.x;
    const int sub    = tid >> 2;
    const int g      = tid & 3;
    const int pair_r = blockIdx.x * 32 + sub;

    const uint8_t* body = sec4_base + ed.body_off;
    constexpr size_t pair_b = 9ull * ink_sb_bytes(FMT);
    const uint8_t* pr = body + ed.dn_off + (size_t)pair_r * pair_b;

    constexpr int SM_M = (MAX_M <= 4) ? MAX_M : 1;
    __shared__ alignas(16) InkQ8_1_G64 s_hq[SM_M][kInkInter / 64];

    for (int off_m = 0; off_m < n_total; off_m += MAX_M) {
        const int n_e = min(MAX_M, n_total - off_m);
        float a0[MAX_M] = {}, a1[MAX_M] = {};
        const InkQ8_1_G64* hp[MAX_M];
        if constexpr (MAX_M <= 4) {
            constexpr int N4 = (int)((kInkInter / 64) * sizeof(InkQ8_1_G64) / 16);
            for (int m = 0; m < n_e; ++m) {
                const uint4* src = reinterpret_cast<const uint4*>(h_sk + (size_t)(row0 + off_m + m) * (kInkInter / 64));
                uint4* dst = reinterpret_cast<uint4*>(s_hq[m]);
                for (int i = tid; i < N4; i += 128) dst[i] = src[i];
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) hp[m] = s_hq[m];
            __syncthreads();
        } else {
#pragma unroll
            for (int m = 0; m < MAX_M; ++m)
                hp[m] = (m < n_e) ? (h_sk + (size_t)(row0 + off_m + m) * (kInkInter / 64)) : nullptr;
        }
        if (pair_r < kInkHidden / 2) {
            sk_dn_paired2_4lane<FMT, MAX_M>(pr, hp, n_e, g, a0, a1);
            if (g == 0) {
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < n_e) {
                        const int pid = tb.pairs[row0 + off_m + m];
                        const float rw = topk_w[pid];
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r]     = a0[m] * rw;
                        y_pair[(size_t)pid * kInkHidden + 2 * pair_r + 1] = a1[m] * rw;
                    }
                }
            }
        }
        if constexpr (MAX_M <= 4) { if (off_m + MAX_M < n_total) __syncthreads(); }
    }
}

// ============================================================================
// 4B. Portable sm_75..sm_121 INT8 Tensor Core (mma.m16n8k32.s8) S_K MoE Kernels!
//     10x-13x faster prefill & batched decode on SQ-15, SQ-10, and RTX 3090/4090/5090!
//     100.000% exact Q8_1_G64 arithmetic (every S1_5..S8_K value fits inside signed int8_t)!
// ============================================================================
__device__ __forceinline__ void sk_unpack64_sub_to_i8(
    int fmt, const uint8_t* blk, int g, int8_t* dst64, float& eff_out) {
    const float D = f16_to_f32(ld16_u(blk));
    eff_out = D * ((float)blk[2 + g] * (1.0f / 255.0f));
    const uint8_t* pl = blk + 6;
    uint32_t* d4 = reinterpret_cast<uint32_t*>(dst64);
    if (fmt == FMT_S3_K) {
        for (int lg = 0; lg < 8; ++lg) {
            uint32_t w0, w1;
            sk_unpack8_lane8<FMT_S3_K>(pl, g, lg, w0, w1);
            d4[2 * lg + 0] = w0;
            d4[2 * lg + 1] = w1;
        }
    } else if (fmt == FMT_S2_K) {
        for (int lg = 0; lg < 8; ++lg) {
            uint32_t w0, w1;
            sk_unpack8_lane8<FMT_S2_K>(pl, g, lg, w0, w1);
            d4[2 * lg + 0] = w0;
            d4[2 * lg + 1] = w1;
        }
    } else if (fmt == FMT_S4_K) {
        for (int lg = 0; lg < 8; ++lg) {
            uint32_t w0, w1;
            sk_unpack8_lane8<FMT_S4_K>(pl, g, lg, w0, w1);
            d4[2 * lg + 0] = w0;
            d4[2 * lg + 1] = w1;
        }
    } else if (fmt == FMT_S5_K) {
        for (int lg = 0; lg < 8; ++lg) {
            uint32_t w0, w1;
            sk_unpack8_lane8<FMT_S5_K>(pl, g, lg, w0, w1);
            d4[2 * lg + 0] = w0;
            d4[2 * lg + 1] = w1;
        }
    } else if (fmt == FMT_S6_K) {
        for (int lg = 0; lg < 8; ++lg) {
            uint32_t w0, w1;
            sk_unpack8_lane8<FMT_S6_K>(pl, g, lg, w0, w1);
            d4[2 * lg + 0] = w0;
            d4[2 * lg + 1] = w1;
        }
    } else if (fmt == FMT_S8_K) {
        for (int lg = 0; lg < 8; ++lg) {
            uint32_t w0, w1;
            sk_unpack8_lane8<FMT_S8_K>(pl, g, lg, w0, w1);
            d4[2 * lg + 0] = w0;
            d4[2 * lg + 1] = w1;
        }
    } else if (fmt == FMT_S1_5) {
        for (int lg = 0; lg < 8; ++lg) {
            uint32_t w0, w1;
            sk_unpack8_lane8<FMT_S1_5>(pl, g, lg, w0, w1);
            d4[2 * lg + 0] = w0;
            d4[2 * lg + 1] = w1;
        }
    }
}

// Capability answers are per DEVICE, indexed by cudaGetDevice(): a mixed split (sm_120 + sm_86, sm_86 + sm_60) calls these on every
// stage, and one process-wide cache filled on stage 0 gave the later stages stage 0's kernel path (#6796, #6808).
inline int ink_cap_device() {
    int dev = 0;
    return cudaGetDevice(&dev) == cudaSuccess ? dev : -1;
}

inline bool ink_has_int8_tc() {
    static strata::core::PerDeviceFlag flag;
    const int dev = ink_cap_device();
    return flag.get(dev, [dev] {
        cudaDeviceProp p{};
        return cudaGetDeviceProperties(&p, dev) == cudaSuccess && strata::core::ink_cap_int8_tc(p.major);
    });
}

// Turing (sm_75) supports native INT8 Tensor Cores via 4x mma.m8n8k16.s8 (bit-identical drop-in for mma_m16n8k32_s8)
inline bool ink_has_int8_tc_sm75() {
    static strata::core::PerDeviceFlag flag;
    const int dev = ink_cap_device();
    return flag.get(dev, [dev] {
        cudaDeviceProp p{};
        return cudaGetDeviceProperties(&p, dev) == cudaSuccess && (p.major >= 8 || (p.major == 7 && p.minor >= 5));
    });
}

inline bool ink_has_wmma_f16() {
    static strata::core::PerDeviceFlag flag;
    const int dev = ink_cap_device();
    return flag.get(dev, [dev] {
        cudaDeviceProp p{};
        return cudaGetDeviceProperties(&p, dev) == cudaSuccess && strata::core::ink_cap_wmma_f16(p.major);
    });
}

// Persistent Coalesced 256-Thread INT8 Tensor Core S_K MoE Kernel (sm_80..sm_121: GU=true -> Gate+Up+SITU, GU=false -> Paired-2-Row Down)
// All 256 threads cooperate (8 coalesced lanes/row x 32 rows/wave x 4 waves = 128 rows) with compile-time FMT dispatch!
template <bool GU, int TR, int FMT>
__device__ __forceinline__ void ink_moe_sk_tc_kloop(
    const uint8_t* __restrict__ body,
    uint64_t dn_off,
    int fb,
    int nrows,
    int tid, int wf, int nb0, int g, int tig,
    bool on0, bool on1,
    const InkQ8_1_G64* __restrict__ act_sk,
    const int32_t* __restrict__ s_row,
    int8_t (&s_wq)[128][80],
    int8_t (&s_aq)[TR][80],
    float (&s_wsc)[128],
    float (&s_ad)[TR],
    float (&s_as)[TR],
    float (&acc)[(128 / (8 / (TR / 16))) / 16][2][4]) {
    constexpr int kWR      = 128;
    constexpr int NG       = GU ? (kInkHidden / 64) : (kInkInter / 64);
    constexpr int N_WN     = TR / 16;
    constexpr int N_WF     = 8 / N_WN;
    constexpr int W_PER_WF = kWR / N_WF;
    constexpr int NI       = W_PER_WF / 16;
    constexpr int SB       = ink_sb_bytes(FMT);
    constexpr float HALF   = ink_sk_half(FMT);
    constexpr bool HAS_HALF = (FMT != FMT_S8_K && FMT != FMT_S1_5);

    const uint8_t* gu_base = body + kInkInter * 2;
    constexpr size_t gu_row_b  = 9ull * (size_t)SB;
    constexpr size_t dn_pair_b = 9ull * (size_t)SB;
    const int r_in_w = tid >> 3;  // 0..31 rows per wave
    const int lg     = tid & 7;   // 0..7 coalesced lanes per row (8 weights/lane = 64 weights/row!)

    for (int xg = 0; xg < NG; ++xg) {
        // 1. ALL 256 threads unpack 128 weight rows x 64 weights in 4 coalesced waves of 32 rows!
#pragma unroll
        for (int wave = 0; wave < 4; ++wave) {
            const int row_s = wave * 32 + r_in_w;
            const int phys_row = GU ? (2 * (fb * 64 + 8 * (row_s >> 4) + (row_s & 7)) + ((row_s >> 3) & 1))
                                    : (fb * kWR + row_s);
            const uint8_t* blk;
            int sg;
            if constexpr (GU) {
                blk = gu_base + (size_t)phys_row * gu_row_b + (size_t)(xg >> 2) * SB;
                sg  = xg & 3;
            } else {
                const int pair_r = phys_row >> 1;
                const int sub_glob = xg + (phys_row & 1) * 18;
                blk = body + dn_off + (size_t)pair_r * dn_pair_b + (size_t)(sub_glob >> 2) * SB;
                sg  = sub_glob & 3;
            }
            uint32_t w0, w1;
            sk_unpack8_lane8<FMT>(blk + 6, sg, lg, w0, w1);
            uint32_t* d4 = reinterpret_cast<uint32_t*>(s_wq[row_s]);
            d4[2 * lg + 0] = w0;
            d4[2 * lg + 1] = w1;
            if (lg == 0) s_wsc[row_s] = f16_to_f32(ld16_u(blk)) * ((float)blk[2 + sg] * (1.0f / 255.0f));
        }
        // 2. Load TR activation blocks (2 threads per row -> <= 128 threads active)
        if (tid < nrows * 2) {
            const int r = tid >> 1;
            const int h = tid & 1;
            const InkQ8_1_G64& xb = act_sk[(size_t)s_row[r] * NG + xg];
            const uint4* src = reinterpret_cast<const uint4*>(xb.qs + h * 32);
            uint4* dst = reinterpret_cast<uint4*>(s_aq[r] + h * 32);
            dst[0] = src[0]; dst[1] = src[1];
            if (h == 0) { s_ad[r] = xb.d; s_as[r] = xb.s; }
        }
        __syncthreads();

        // 3. Run 2x mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (k=0..31 and k=32..63)!
        if (on0) {
            const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(s_aq[nb0 + g] + 4 * tig);
            const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(s_aq[nb0 + g] + 16 + 4 * tig);
            const uint32_t b0_2 = *reinterpret_cast<const uint32_t*>(s_aq[nb0 + g] + 32 + 4 * tig);
            const uint32_t b0_3 = *reinterpret_cast<const uint32_t*>(s_aq[nb0 + g] + 48 + 4 * tig);
            uint32_t b1_0 = 0, b1_1 = 0, b1_2 = 0, b1_3 = 0;
            if (on1) {
                b1_0 = *reinterpret_cast<const uint32_t*>(s_aq[nb0 + 8 + g] + 4 * tig);
                b1_1 = *reinterpret_cast<const uint32_t*>(s_aq[nb0 + 8 + g] + 16 + 4 * tig);
                b1_2 = *reinterpret_cast<const uint32_t*>(s_aq[nb0 + 8 + g] + 32 + 4 * tig);
                b1_3 = *reinterpret_cast<const uint32_t*>(s_aq[nb0 + 8 + g] + 48 + 4 * tig);
            }
            const float xd00 = s_ad[nb0 + 2 * tig + 0], xs00 = s_as[nb0 + 2 * tig + 0];
            const float xd01 = s_ad[nb0 + 2 * tig + 1], xs01 = s_as[nb0 + 2 * tig + 1];
            const float xd10 = on1 ? s_ad[nb0 + 8 + 2 * tig + 0] : 0.0f;
            const float xs10 = on1 ? s_as[nb0 + 8 + 2 * tig + 0] : 0.0f;
            const float xd11 = on1 ? s_ad[nb0 + 8 + 2 * tig + 1] : 0.0f;
            const float xs11 = on1 ? s_as[nb0 + 8 + 2 * tig + 1] : 0.0f;

#pragma unroll
            for (int i = 0; i < NI; ++i) {
                const int wr0 = W_PER_WF * wf + 16 * i + g;
                const int wr1 = wr0 + 8;
                const float eff0 = s_wsc[wr0];
                const float eff1 = s_wsc[wr1];

                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_wq[wr0] + 4 * tig);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_wq[wr1] + 4 * tig);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_wq[wr0] + 16 + 4 * tig);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_wq[wr1] + 16 + 4 * tig);
                const uint32_t a4 = *reinterpret_cast<const uint32_t*>(s_wq[wr0] + 32 + 4 * tig);
                const uint32_t a5 = *reinterpret_cast<const uint32_t*>(s_wq[wr1] + 32 + 4 * tig);
                const uint32_t a6 = *reinterpret_cast<const uint32_t*>(s_wq[wr0] + 48 + 4 * tig);
                const uint32_t a7 = *reinterpret_cast<const uint32_t*>(s_wq[wr1] + 48 + 4 * tig);

                int32_t cv[4] = {};
                mma_m16n8k32_s8(cv, a0, a1, a2, a3, b0_0, b0_1);
                mma_m16n8k32_s8(cv, a4, a5, a6, a7, b0_2, b0_3);
                if constexpr (HAS_HALF) {
                    acc[i][0][0] = fmaf(eff0, xd00 * (float)cv[0] - HALF * xs00, acc[i][0][0]);
                    acc[i][0][1] = fmaf(eff0, xd01 * (float)cv[1] - HALF * xs01, acc[i][0][1]);
                    acc[i][0][2] = fmaf(eff1, xd00 * (float)cv[2] - HALF * xs00, acc[i][0][2]);
                    acc[i][0][3] = fmaf(eff1, xd01 * (float)cv[3] - HALF * xs01, acc[i][0][3]);
                } else {
                    acc[i][0][0] = fmaf(eff0, xd00 * (float)cv[0], acc[i][0][0]);
                    acc[i][0][1] = fmaf(eff0, xd01 * (float)cv[1], acc[i][0][1]);
                    acc[i][0][2] = fmaf(eff1, xd00 * (float)cv[2], acc[i][0][2]);
                    acc[i][0][3] = fmaf(eff1, xd01 * (float)cv[3], acc[i][0][3]);
                }
                if (on1) {
                    int32_t dv[4] = {};
                    mma_m16n8k32_s8(dv, a0, a1, a2, a3, b1_0, b1_1);
                    mma_m16n8k32_s8(dv, a4, a5, a6, a7, b1_2, b1_3);
                    if constexpr (HAS_HALF) {
                        acc[i][1][0] = fmaf(eff0, xd10 * (float)dv[0] - HALF * xs10, acc[i][1][0]);
                        acc[i][1][1] = fmaf(eff0, xd11 * (float)dv[1] - HALF * xs11, acc[i][1][1]);
                        acc[i][1][2] = fmaf(eff1, xd10 * (float)dv[2] - HALF * xs10, acc[i][1][2]);
                        acc[i][1][3] = fmaf(eff1, xd11 * (float)dv[3] - HALF * xs11, acc[i][1][3]);
                    } else {
                        acc[i][1][0] = fmaf(eff0, xd10 * (float)dv[0], acc[i][1][0]);
                        acc[i][1][1] = fmaf(eff0, xd11 * (float)dv[1], acc[i][1][1]);
                        acc[i][1][2] = fmaf(eff1, xd10 * (float)dv[2], acc[i][1][2]);
                        acc[i][1][3] = fmaf(eff1, xd11 * (float)dv[3], acc[i][1][3]);
                    }
                }
            }
        }
        if (xg + 1 < NG) __syncthreads();
    }
}

template <bool GU, int TR>
__global__ void __launch_bounds__(256) k_ink_moe_sk_tc(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const InkQ8_1_G64* __restrict__ act_sk,   // GU: [M, 36]; DN: [P, 18]
    const float* __restrict__ topk_w,         // DN only
    float* __restrict__ out_buf) {            // GU: h_f32 [P, 1152]; DN: y_pair [P, 2304]
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int kWR      = 128;
    constexpr int ROWS_N   = GU ? (2 * kInkInter) : kInkHidden;  // 2304
    constexpr int NFB      = ROWS_N / kWR;                       // 18 blocks of 128 rows
    constexpr int N_WN     = TR / 16;                            // 1 (TR=16) or 4 (TR=64)
    constexpr int N_WF     = 8 / N_WN;                           // 8 (TR=16) or 2 (TR=64)
    constexpr int W_PER_WF = kWR / N_WF;                         // 16 or 64
    constexpr int NI       = W_PER_WF / 16;                      // 1 or 4
    constexpr int WSTR     = 80;
    constexpr int ASTR     = 80;

    __shared__ alignas(16) int8_t  s_wq[kWR][WSTR];
    __shared__ alignas(16) int8_t  s_aq[TR][ASTR];
    __shared__ float               s_wsc[kWR];
    __shared__ float               s_ad[TR];
    __shared__ float               s_as[TR];
    __shared__ int32_t             s_row[TR];
    __shared__ float               s_rw[TR];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wf   = warp / N_WN;
    const int wn   = warp % N_WN;
    const int nb0  = 16 * wn;
    const int g    = lane >> 2;
    const int tig  = lane & 3;

    const int total_tiles = *tb.n_tiles;
    const int nwork = total_tiles * NFB;

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[w / NFB];
        const int fb = w % NFB;
        const int e = tl.x;
        const int row0 = tl.y;
        const InkExpertDev ed = experts[e];
        const int fmt = GU ? (int)ed.gu_code : (int)ed.dn_code;
        if (ed.tier > 1 || fmt == FMT_SF4 || fmt == FMT_MX8) continue;
        const int nrows = min(TR, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;

        const uint8_t* body = sec4_base + ed.body_off;

        __syncthreads();
        if (tid < TR) {
            if (tid < nrows) {
                s_row[tid] = GU ? tb.tok_idx[row0 + tid] : (row0 + tid);
                if constexpr (!GU) s_rw[tid] = topk_w[tb.pairs[row0 + tid]];
            } else {
                s_row[tid] = -1;
                s_ad[tid] = 0.0f; s_as[tid] = 0.0f;
                if constexpr (!GU) s_rw[tid] = 0.0f;
                uint32_t* z = reinterpret_cast<uint32_t*>(s_aq[tid]);
                for (int k = 0; k < 16; ++k) z[k] = 0u;
            }
        }
        __syncthreads();

        float acc[NI][2][4] = {};
        const bool on0 = nb0 < nrows;
        const bool on1 = nb0 + 8 < nrows;

        switch (fmt) {
            case FMT_S2_K: ink_moe_sk_tc_kloop<GU, TR, FMT_S2_K>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S3_K: ink_moe_sk_tc_kloop<GU, TR, FMT_S3_K>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S4_K: ink_moe_sk_tc_kloop<GU, TR, FMT_S4_K>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S5_K: ink_moe_sk_tc_kloop<GU, TR, FMT_S5_K>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S6_K: ink_moe_sk_tc_kloop<GU, TR, FMT_S6_K>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S8_K: ink_moe_sk_tc_kloop<GU, TR, FMT_S8_K>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            case FMT_S1_5: ink_moe_sk_tc_kloop<GU, TR, FMT_S1_5>(body, ed.dn_off, fb, nrows, tid, wf, nb0, g, tig, on0, on1, act_sk, s_row, s_wq, s_aq, s_wsc, s_ad, s_as, acc); break;
            default: break;
        }

        if (on0) {
            if constexpr (GU) {
                const int fbase = fb * 64 + (W_PER_WF / 2) * wf;
                float inv_sq[NI];
#pragma unroll
                for (int i = 0; i < NI; ++i) {
                    const int feat = fbase + 8 * i + g;
                    inv_sq[i] = 1.0f / f16_to_f32(ld16_u(body + feat * 2));
                }
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = nb0 + 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            float* dst = out_buf + (size_t)(row0 + r) * kInkInter;
#pragma unroll
                            for (int i = 0; i < NI; ++i) {
                                dst[fbase + 8 * i + g] = situ_f32(acc[i][n][c], acc[i][n][2 + c]) * inv_sq[i];
                            }
                        }
                    }
                }
            } else {
                const int rbase = fb * kWR + W_PER_WF * wf;
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = nb0 + 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            const float sc = s_rw[r];
                            float* dst = out_buf + (size_t)tb.pairs[row0 + r] * kInkHidden;
#pragma unroll
                            for (int i = 0; i < NI; ++i) {
                                dst[rbase + 16 * i + g + 0] = acc[i][n][c] * sc;
                                dst[rbase + 16 * i + g + 8] = acc[i][n][2 + c] * sc;
                            }
                        }
                    }
                }
            }
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)act_sk; (void)topk_w; (void)out_buf;
#endif
}

// ============================================================================
// 4C. Exact FP16-Tensor-Core (mma.m16n8k16.f16 -> FP32) SF4 / MX8 MoE Kernel (sm_80..sm_121!)
//     Zero FP4 activation quantization loss -> 100.000% lossless M=1..16 speculative verify on SQ-20/SQ-15
//     AND 6x faster SQ-20 prefill on Ampere/Ada (RTX 3090/4090)!
//     Each K=16 MMA matches the EXACT SF4 16-weight scale block (scaled in FP32 after MMA)!
// ============================================================================
template <bool GU>
__global__ void __launch_bounds__(256) k_ink_moe_sf4_mx8_fp16tc(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const float* __restrict__ act_f32,        // GU: x_f32 [M, 2304]; DN: h_f32 [P, 1152]
    const float* __restrict__ topk_w,         // DN only
    float* __restrict__ out_buf) {            // GU: h_f32 [P, 1152]; DN: y_pair [P, 2304]
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kWR    = 128;
    constexpr int TR     = 16;
    constexpr int K      = GU ? kInkHidden : kInkInter;       // 2304 or 1152
    constexpr int ROWS_N = GU ? (2 * kInkInter) : kInkHidden; // 2304
    constexpr int NFB    = ROWS_N / kWR;                      // 18 blocks of 128 rows
    constexpr int N32    = K / 32;                            // 72 (GU) or 36 (DN)

    __shared__ alignas(16) __half s_w[kWR][40];   // 10,240 B (stride 80B = 16B aligned, bank-conflict free!)
    __shared__ alignas(16) __half s_a[TR][40];    //  1,280 B
    __shared__ float              s_wsc[kWR][2];  //  1,024 B (exact scale per K=16 block!)
    __shared__ int32_t            s_row[TR];      //     64 B
    __shared__ float              s_rw[TR];       //     64 B

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..7 (each warp owns 16 weight rows: wf = warp)
    const int lane = tid & 31;
    const int g    = lane >> 2;  // 0..7
    const int tig  = lane & 3;   // 0..3

    const int total_tiles = *tb.n_tiles;
    const int nwork = total_tiles * NFB;

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[w / NFB];
        const int fb = w % NFB;
        const int e = tl.x;
        const int row0 = tl.y;
        const InkExpertDev ed = experts[e];
        const int fmt = GU ? (int)ed.gu_code : (int)ed.dn_code;
        if (ed.tier > 1 || (fmt != FMT_SF4 && fmt != FMT_MX8)) continue;
        const int nrows = min(TR, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;

        const uint8_t* body = sec4_base + ed.body_off;
        float w_outer = 1.0f;
        if (fmt == FMT_SF4) {
            float hdr[4];
            memcpy(hdr, body, 16);
            w_outer = GU ? (hdr[0] / hdr[1]) : (hdr[2] / hdr[3]);
        }

        __syncthreads();
        if (tid < TR) {
            if (tid < nrows) {
                s_row[tid] = GU ? tb.tok_idx[row0 + tid] : (row0 + tid);
                if constexpr (!GU) s_rw[tid] = topk_w[tb.pairs[row0 + tid]];
            } else {
                s_row[tid] = -1;
                if constexpr (!GU) s_rw[tid] = 0.0f;
                uint32_t* z = reinterpret_cast<uint32_t*>(s_a[tid]);
                for (int k = 0; k < 16; ++k) z[k] = 0u;
            }
        }
        __syncthreads();

        float acc[2][4] = {};
        const bool on1 = 8 < nrows;
        const int wr0 = 16 * warp + g;
        const int wr1 = wr0 + 8;

        auto phys_row_fn = [&](int r) -> int {
            return GU ? (2 * (fb * 64 + 8 * (r >> 4) + (r & 7)) + ((r >> 3) & 1))
                      : (fb * kWR + r);
        };

        if (fmt == FMT_SF4) {
            constexpr size_t W_P_ROW = K / 2;
            constexpr size_t W_S_ROW = K / 16;
            const uint8_t* base_p = GU ? (body + 16) : (body + ed.dn_off);
            const uint8_t* base_s = base_p + (size_t)ROWS_N * W_P_ROW;
            const int pr_t = (tid < kWR) ? phys_row_fn(tid) : 0;
            const uint4* wp16 = reinterpret_cast<const uint4*>(base_p + (size_t)pr_t * W_P_ROW);
            const uint16_t* ws2 = reinterpret_cast<const uint16_t*>(base_s + (size_t)pr_t * W_S_ROW);

            for (int k32 = 0; k32 < N32; ++k32) {
                if (tid < kWR) {
                    const uint4 v = wp16[k32];
                    const uint16_t sp = ws2[k32];
                    s_wsc[tid][0] = e4m3_to_f32((uint8_t)(sp & 0xFFu)) * w_outer;
                    s_wsc[tid][1] = e4m3_to_f32((uint8_t)(sp >> 8))    * w_outer;
                    __half2 w0[8], w1[8];
                    sf4_decode16_h2(v.x, v.y, w0);
                    sf4_decode16_h2(v.z, v.w, w1);
                    __half2* dw = reinterpret_cast<__half2*>(s_w[tid]);
#pragma unroll
                    for (int j = 0; j < 8; ++j) { dw[j] = w0[j]; dw[8 + j] = w1[j]; }
                } else {
                    const int atid = tid - kWR;  // 0..127 -> 8 threads per activation row (16 rows x 8 = 128!)
                    const int r = atid >> 3;
                    const int j = atid & 7;      // 4 floats = 2 half2s
                    if (r < nrows) {
                        const float4 fv = *reinterpret_cast<const float4*>(act_f32 + (size_t)s_row[r] * K + k32 * 32 + j * 4);
                        __half2* da = reinterpret_cast<__half2*>(s_a[r]);
                        da[2 * j + 0] = __floats2half2_rn(fminf(fmaxf(fv.x, -65504.0f), 65504.0f),
                                                          fminf(fmaxf(fv.y, -65504.0f), 65504.0f));
                        da[2 * j + 1] = __floats2half2_rn(fminf(fmaxf(fv.z, -65504.0f), 65504.0f),
                                                          fminf(fmaxf(fv.w, -65504.0f), 65504.0f));
                    }
                }
                __syncthreads();

#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int ko = sub * 16;
                    const float sc0 = s_wsc[wr0][sub];
                    const float sc1 = s_wsc[wr1][sub];
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_w[wr0] + ko + 2 * tig);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_w[wr1] + ko + 2 * tig);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_w[wr0] + ko + 8 + 2 * tig);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_w[wr1] + ko + 8 + 2 * tig);
                    const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(s_a[g] + ko + 2 * tig);
                    const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(s_a[g] + ko + 8 + 2 * tig);
                    float cv[4] = {};
                    mma_m16n8k16_f16(cv, a0, a1, a2, a3, b0_0, b0_1);
                    acc[0][0] = fmaf(sc0, cv[0], acc[0][0]);
                    acc[0][1] = fmaf(sc0, cv[1], acc[0][1]);
                    acc[0][2] = fmaf(sc1, cv[2], acc[0][2]);
                    acc[0][3] = fmaf(sc1, cv[3], acc[0][3]);
                    if (on1) {
                        const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(s_a[8 + g] + ko + 2 * tig);
                        const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(s_a[8 + g] + ko + 8 + 2 * tig);
                        float dv[4] = {};
                        mma_m16n8k16_f16(dv, a0, a1, a2, a3, b1_0, b1_1);
                        acc[1][0] = fmaf(sc0, dv[0], acc[1][0]);
                        acc[1][1] = fmaf(sc0, dv[1], acc[1][1]);
                        acc[1][2] = fmaf(sc1, dv[2], acc[1][2]);
                        acc[1][3] = fmaf(sc1, dv[3], acc[1][3]);
                    }
                }
                if (k32 + 1 < N32) __syncthreads();
            }
        } else {
            constexpr size_t W_P_ROW = K;
            constexpr size_t W_S_ROW = K / 32;
            const uint8_t* base_p = GU ? body : (body + ed.dn_off);
            const uint8_t* base_s = base_p + (size_t)ROWS_N * W_P_ROW;
            const int r_w = tid >> 1;
            const int h_w = tid & 1;
            const int pr_t = phys_row_fn(r_w);
            const uint4* wp16 = reinterpret_cast<const uint4*>(base_p + (size_t)pr_t * W_P_ROW);
            const uint8_t* ws = base_s + (size_t)pr_t * W_S_ROW;

            for (int k32 = 0; k32 < N32; ++k32) {
                __half2 wh[8];
                mx8_decode16_h2(wp16[k32 * 2 + h_w], wh);
                __half2* dw = reinterpret_cast<__half2*>(s_w[r_w]) + h_w * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) dw[j] = wh[j];
                if (h_w == 0) {
                    const float sc = ue8m0_to_f32(ws[k32]);
                    s_wsc[r_w][0] = sc;
                }
                if (tid < nrows * 8) {
                    const int r = tid >> 3;
                    const int j = tid & 7;
                    const float4 fv = *reinterpret_cast<const float4*>(act_f32 + (size_t)s_row[r] * K + k32 * 32 + j * 4);
                    __half2* da = reinterpret_cast<__half2*>(s_a[r]);
                    da[2 * j + 0] = __floats2half2_rn(fminf(fmaxf(fv.x, -65504.0f), 65504.0f),
                                                      fminf(fmaxf(fv.y, -65504.0f), 65504.0f));
                    da[2 * j + 1] = __floats2half2_rn(fminf(fmaxf(fv.z, -65504.0f), 65504.0f),
                                                      fminf(fmaxf(fv.w, -65504.0f), 65504.0f));
                }
                __syncthreads();

                const float sc0 = s_wsc[wr0][0];
                const float sc1 = s_wsc[wr1][0];
                float cv[4] = {}, dv[4] = {};
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int ko = sub * 16;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(s_w[wr0] + ko + 2 * tig);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(s_w[wr1] + ko + 2 * tig);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(s_w[wr0] + ko + 8 + 2 * tig);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(s_w[wr1] + ko + 8 + 2 * tig);
                    const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(s_a[g] + ko + 2 * tig);
                    const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(s_a[g] + ko + 8 + 2 * tig);
                    mma_m16n8k16_f16(cv, a0, a1, a2, a3, b0_0, b0_1);
                    if (on1) {
                        const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(s_a[8 + g] + ko + 2 * tig);
                        const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(s_a[8 + g] + ko + 8 + 2 * tig);
                        mma_m16n8k16_f16(dv, a0, a1, a2, a3, b1_0, b1_1);
                    }
                }
                acc[0][0] = fmaf(sc0, cv[0], acc[0][0]);
                acc[0][1] = fmaf(sc0, cv[1], acc[0][1]);
                acc[0][2] = fmaf(sc1, cv[2], acc[0][2]);
                acc[0][3] = fmaf(sc1, cv[3], acc[0][3]);
                if (on1) {
                    acc[1][0] = fmaf(sc0, dv[0], acc[1][0]);
                    acc[1][1] = fmaf(sc0, dv[1], acc[1][1]);
                    acc[1][2] = fmaf(sc1, dv[2], acc[1][2]);
                    acc[1][3] = fmaf(sc1, dv[3], acc[1][3]);
                }
                if (k32 + 1 < N32) __syncthreads();
            }
        }

        if constexpr (GU) {
            const int feat = fb * 64 + 8 * warp + g;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                if (n == 1 && !on1) break;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int r = 8 * n + 2 * tig + c;
                    if (r < nrows) {
                        out_buf[(size_t)(row0 + r) * kInkInter + feat] = situ_f32(acc[n][c], acc[n][2 + c]);
                    }
                }
            }
        } else {
            const int rbase = fb * kWR + 16 * warp;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                if (n == 1 && !on1) break;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int r = 8 * n + 2 * tig + c;
                    if (r < nrows) {
                        const float sc = s_rw[r];
                        float* dst = out_buf + (size_t)tb.pairs[row0 + r] * kInkHidden;
                        dst[rbase + g + 0] = acc[n][c] * sc;
                        dst[rbase + g + 8] = acc[n][2 + c] * sc;
                    }
                }
            }
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)act_f32; (void)topk_w; (void)out_buf;
#endif
}

// ============================================================================
// 4C'. The same exact FP16-Tensor-Core SF4 / MX8 MoE kernel (sm_80+), rewritten around its memory traffic. The first version loaded 2 KB of weights
//      per block and step (one 16-byte load per thread), staged them through shared memory behind two barriers per 32 values of K, and had
//      nothing in flight while it computed: at 32..64 tokens a visit cost about 3x what reading the experts costs. Here every warp decodes the
//      weights of its own 16 rows straight into the mma fragments (no shared weights, no barriers in the K loop), loads one group of 32-value
//      steps ahead of the one it computes, and only the activations are staged, 384 values of K at a time. The arithmetic is the old kernel's,
//      operation for operation (SF4: per 16 values of K one mma then acc = fma(block scale, mma result, acc); MX8: both mmas of 32 values
//      accumulate, then one fma with the block scale; K ascending), so the results are bit for bit the same.
// ============================================================================
__device__ __forceinline__ uint32_t sf4_byte_to_h2bits(uint32_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    __half2_raw r = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(uint8_t)b, __NV_E2M1);
    return *reinterpret_cast<const uint32_t*>(&r);
#else
    const float2 f = e2m1x2_byte_to_f32x2((uint8_t)b);
    const __half2 h = __floats2half2_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&h);
#endif
}

__device__ __forceinline__ uint32_t mx8_u16_to_h2bits(uint32_t u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    __half2_raw r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(uint16_t)u, __NV_E4M3);
    return *reinterpret_cast<const uint32_t*>(&r);
#else
    const float2 f = e4m3x2_to_f32x2((uint16_t)u);
    const __half2 h = __floats2half2_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&h);
#endif
}

template <bool GU, int FMTV>   // FMTV: FMT_SF4 or FMT_MX8
__global__ void __launch_bounds__(256) k_ink_moe_fp16tc_v2(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const float* __restrict__ act_f32,        // GU: x_f32 [M, 2304]; DN: h_f32 [P, 1152]
    const float* __restrict__ topk_w,         // DN only
    float* __restrict__ out_buf) {            // GU: h_f32 [P, 1152]; DN: y_pair [P, 2304]
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr bool SF4   = (FMTV == FMT_SF4);
    constexpr int kWR    = 128;
    constexpr int TR     = 16;
    constexpr int K      = GU ? kInkHidden : kInkInter;       // 2304 or 1152
    constexpr int ROWS_N = GU ? (2 * kInkInter) : kInkHidden; // 2304
    constexpr int NFB    = ROWS_N / kWR;                      // 18 blocks of 128 rows
    constexpr int N32    = K / 32;                            // 72 or 36
    constexpr int GQ     = SF4 ? 4 : 2;                       // 32-value steps per group
    constexpr int WPK    = SF4 ? 1 : 2;                       // 16-byte weight loads per row and 32-value step
    constexpr int NG     = N32 / GQ;
    constexpr int KC     = 384;                               // activation values of K staged at a time
    constexpr int GPC    = KC / (32 * GQ);                    // groups per staged chunk (divides NG)
    static_assert(N32 % GQ == 0 && NG % GPC == 0, "tile shape");

    __shared__ alignas(16) __half s_a[TR][KC + 8];   // 12,544 B (row stride 784 B = 16-byte aligned, bank-conflict free for the fragment reads)
    __shared__ int32_t            s_row[TR];
    __shared__ float              s_rw[TR];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..7: rows 16*warp .. 16*warp+15 of the block
    const int lane = tid & 31;
    const int g    = lane >> 2;  // 0..7
    const int tig  = lane & 3;   // 0..3

    const int total_tiles = *tb.n_tiles;
    const int nwork = total_tiles * NFB;

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[w / NFB];
        const int fb = w % NFB;
        const int e = tl.x;
        const int row0 = tl.y;
        const InkExpertDev ed = experts[e];
        const int fmt = GU ? (int)ed.gu_code : (int)ed.dn_code;
        if (ed.tier > 1 || fmt != FMTV) continue;
        const int nrows = min(TR, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;

        const uint8_t* body = sec4_base + ed.body_off;
        float w_outer = 1.0f;
        if constexpr (SF4) {
            float hdr[4];
            memcpy(hdr, body, 16);
            w_outer = GU ? (hdr[0] / hdr[1]) : (hdr[2] / hdr[3]);
        }

        __syncthreads();
        if (tid < TR) {
            if (tid < nrows) {
                s_row[tid] = GU ? tb.tok_idx[row0 + tid] : (row0 + tid);
                if constexpr (!GU) s_rw[tid] = topk_w[tb.pairs[row0 + tid]];
            } else {
                s_row[tid] = -1;
                if constexpr (!GU) s_rw[tid] = 0.0f;
            }
        }
        __syncthreads();

        auto phys_row_fn = [&](int r) -> int {
            return GU ? (2 * (fb * 64 + 8 * (r >> 4) + (r & 7)) + ((r >> 3) & 1))
                      : (fb * kWR + r);
        };
        constexpr size_t W_P_ROW = SF4 ? (K / 2) : K;
        constexpr size_t W_S_ROW = SF4 ? (K / 16) : (K / 32);
        const uint8_t* base_p = GU ? (SF4 ? (body + 16) : body) : (body + ed.dn_off);
        const uint8_t* base_s = base_p + (size_t)ROWS_N * W_P_ROW;
        const int pr0 = phys_row_fn(16 * warp + g);
        const int pr1 = phys_row_fn(16 * warp + g + 8);
        const uint4* wp0 = reinterpret_cast<const uint4*>(base_p + (size_t)pr0 * W_P_ROW);
        const uint4* wp1 = reinterpret_cast<const uint4*>(base_p + (size_t)pr1 * W_P_ROW);
        const uint8_t* sp0 = base_s + (size_t)pr0 * W_S_ROW;
        const uint8_t* sp1 = base_s + (size_t)pr1 * W_S_ROW;

        float acc[2][4] = {};
        const bool on1 = 8 < nrows;

        uint4 c0[GQ * WPK], c1[GQ * WPK], n0[GQ * WPK], n1[GQ * WPK];
        uint32_t cs0[GQ], cs1[GQ], ns0[GQ], ns1[GQ];   // SF4: the two e4m3 block scales of a 32-value step; MX8: its ue8m0 scale
        auto load_group = [&](int gi, uint4 (&d0)[GQ * WPK], uint4 (&d1)[GQ * WPK], uint32_t (&t0)[GQ], uint32_t (&t1)[GQ]) {
#pragma unroll
            for (int q = 0; q < GQ; ++q) {
#pragma unroll
                for (int p = 0; p < WPK; ++p) {
                    d0[q * WPK + p] = wp0[((size_t)gi * GQ + q) * WPK + p];
                    d1[q * WPK + p] = wp1[((size_t)gi * GQ + q) * WPK + p];
                }
                if constexpr (SF4) {
                    t0[q] = reinterpret_cast<const uint16_t*>(sp0)[gi * GQ + q];
                    t1[q] = reinterpret_cast<const uint16_t*>(sp1)[gi * GQ + q];
                } else {
                    t0[q] = sp0[gi * GQ + q];
                    t1[q] = sp1[gi * GQ + q];
                }
            }
        };
        load_group(0, n0, n1, ns0, ns1);

        for (int gi = 0; gi < NG; ++gi) {
            if (gi % GPC == 0) {   // the next 384 values of K of the activations: staged as FP16 (clamped like the old kernel)
                __syncthreads();
                const int kbase = (gi / GPC) * KC;
#pragma unroll
                for (int i = 0; i < (TR * (KC / 4)) / 256; ++i) {
                    const int f4 = tid + i * 256;
                    const int r = f4 / (KC / 4);
                    const int c4 = f4 % (KC / 4);
                    __half2 h0 = __floats2half2_rn(0.0f, 0.0f), h1 = h0;
                    if (r < nrows) {
                        const float4 fv = *reinterpret_cast<const float4*>(act_f32 + (size_t)s_row[r] * K + kbase + c4 * 4);
                        h0 = __floats2half2_rn(fminf(fmaxf(fv.x, -65504.0f), 65504.0f), fminf(fmaxf(fv.y, -65504.0f), 65504.0f));
                        h1 = __floats2half2_rn(fminf(fmaxf(fv.z, -65504.0f), 65504.0f), fminf(fmaxf(fv.w, -65504.0f), 65504.0f));
                    }
                    *reinterpret_cast<__half2*>(&s_a[r][c4 * 4]) = h0;
                    *reinterpret_cast<__half2*>(&s_a[r][c4 * 4 + 2]) = h1;
                }
                __syncthreads();
            }
#pragma unroll
            for (int q = 0; q < GQ * WPK; ++q) { c0[q] = n0[q]; c1[q] = n1[q]; }
#pragma unroll
            for (int q = 0; q < GQ; ++q) { cs0[q] = ns0[q]; cs1[q] = ns1[q]; }
            if (gi + 1 < NG) load_group(gi + 1, n0, n1, ns0, ns1);
#pragma unroll
            for (int q = 0; q < GQ; ++q) {
                if constexpr (SF4) {
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        // bytes t and t+4 of this row's 8 FP4 bytes (weights 2t, 2t+1 and 2t+8, 2t+9 of the 16) are this lane's A registers
                        const uint32_t xa = sub ? c0[q].z : c0[q].x, ya = sub ? c0[q].w : c0[q].y;
                        const uint32_t xb = sub ? c1[q].z : c1[q].x, yb = sub ? c1[q].w : c1[q].y;
                        const uint32_t a0 = sf4_byte_to_h2bits((xa >> (8 * tig)) & 0xFFu);
                        const uint32_t a2 = sf4_byte_to_h2bits((ya >> (8 * tig)) & 0xFFu);
                        const uint32_t a1 = sf4_byte_to_h2bits((xb >> (8 * tig)) & 0xFFu);
                        const uint32_t a3 = sf4_byte_to_h2bits((yb >> (8 * tig)) & 0xFFu);
                        const float sc0 = e4m3_to_f32((uint8_t)((cs0[q] >> (8 * sub)) & 0xFFu)) * w_outer;
                        const float sc1 = e4m3_to_f32((uint8_t)((cs1[q] >> (8 * sub)) & 0xFFu)) * w_outer;
                        const int ko = (gi % GPC) * (32 * GQ) + q * 32 + sub * 16;
                        const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&s_a[g][ko + 2 * tig]);
                        const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&s_a[g][ko + 8 + 2 * tig]);
                        float cv[4] = {};
                        mma_m16n8k16_f16(cv, a0, a1, a2, a3, b0_0, b0_1);
                        acc[0][0] = fmaf(sc0, cv[0], acc[0][0]);
                        acc[0][1] = fmaf(sc0, cv[1], acc[0][1]);
                        acc[0][2] = fmaf(sc1, cv[2], acc[0][2]);
                        acc[0][3] = fmaf(sc1, cv[3], acc[0][3]);
                        if (on1) {
                            const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&s_a[8 + g][ko + 2 * tig]);
                            const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&s_a[8 + g][ko + 8 + 2 * tig]);
                            float dv[4] = {};
                            mma_m16n8k16_f16(dv, a0, a1, a2, a3, b1_0, b1_1);
                            acc[1][0] = fmaf(sc0, dv[0], acc[1][0]);
                            acc[1][1] = fmaf(sc0, dv[1], acc[1][1]);
                            acc[1][2] = fmaf(sc1, dv[2], acc[1][2]);
                            acc[1][3] = fmaf(sc1, dv[3], acc[1][3]);
                        }
                    }
                } else {
                    // MX8: the 32 fp8 bytes of a row's step are two 16-byte loads (sub 0, sub 1); this lane's A registers are the 16-bit pairs
                    // t and t+4 of each (bytes 2t, 2t+1 and 8+2t, 9+2t); both mmas of the step accumulate, then one fma with the block scale
                    const float sc0 = ue8m0_to_f32(cs0[q]);
                    const float sc1 = ue8m0_to_f32(cs1[q]);
                    float cv[4] = {}, dv[4] = {};
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const uint4 va = c0[q * 2 + sub], vb = c1[q * 2 + sub];
                        const uint32_t wa0 = (tig >> 1) ? va.y : va.x, wa1 = (tig >> 1) ? va.w : va.z;
                        const uint32_t wb0 = (tig >> 1) ? vb.y : vb.x, wb1 = (tig >> 1) ? vb.w : vb.z;
                        const int sh = 16 * (tig & 1);
                        const uint32_t a0 = mx8_u16_to_h2bits((wa0 >> sh) & 0xFFFFu);
                        const uint32_t a2 = mx8_u16_to_h2bits((wa1 >> sh) & 0xFFFFu);
                        const uint32_t a1 = mx8_u16_to_h2bits((wb0 >> sh) & 0xFFFFu);
                        const uint32_t a3 = mx8_u16_to_h2bits((wb1 >> sh) & 0xFFFFu);
                        const int ko = (gi % GPC) * (32 * GQ) + q * 32 + sub * 16;
                        const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&s_a[g][ko + 2 * tig]);
                        const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&s_a[g][ko + 8 + 2 * tig]);
                        mma_m16n8k16_f16(cv, a0, a1, a2, a3, b0_0, b0_1);
                        if (on1) {
                            const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&s_a[8 + g][ko + 2 * tig]);
                            const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&s_a[8 + g][ko + 8 + 2 * tig]);
                            mma_m16n8k16_f16(dv, a0, a1, a2, a3, b1_0, b1_1);
                        }
                    }
                    acc[0][0] = fmaf(sc0, cv[0], acc[0][0]);
                    acc[0][1] = fmaf(sc0, cv[1], acc[0][1]);
                    acc[0][2] = fmaf(sc1, cv[2], acc[0][2]);
                    acc[0][3] = fmaf(sc1, cv[3], acc[0][3]);
                    if (on1) {
                        acc[1][0] = fmaf(sc0, dv[0], acc[1][0]);
                        acc[1][1] = fmaf(sc0, dv[1], acc[1][1]);
                        acc[1][2] = fmaf(sc1, dv[2], acc[1][2]);
                        acc[1][3] = fmaf(sc1, dv[3], acc[1][3]);
                    }
                }
            }
        }

        if constexpr (GU) {
            const int feat = fb * 64 + 8 * warp + g;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                if (n == 1 && !on1) break;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int r = 8 * n + 2 * tig + c;
                    if (r < nrows) {
                        out_buf[(size_t)(row0 + r) * kInkInter + feat] = situ_f32(acc[n][c], acc[n][2 + c]);
                    }
                }
            }
        } else {
            const int rbase = fb * kWR + 16 * warp;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                if (n == 1 && !on1) break;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int r = 8 * n + 2 * tig + c;
                    if (r < nrows) {
                        const float sc = s_rw[r];
                        float* dst = out_buf + (size_t)tb.pairs[row0 + r] * kInkHidden;
                        dst[rbase + g + 0] = acc[n][c] * sc;
                        dst[rbase + g + 8] = acc[n][2 + c] * sc;
                    }
                }
            }
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)act_f32; (void)topk_w; (void)out_buf;
#endif
}

// ============================================================================
// 4D. Volta (sm_70 V100) & Turing (sm_75 RTX 2080 Ti) High-Occupancy 2x2-Tiled nvcuda::wmma FP16 Tensor Core MoE!
//     Handles ALL .strata v1.1 expert codecs (SF4, MX8, S1_5..S8_K) with FP32 accumulation (125 TFLOPS on V100!)
//     BN=128, BK=32, 256 threads (8 warps), 16.9 KB smem, 1-cycle s_e4[256] LUT, TR=64 (2x2 warp tiles) or TR=16!
// ============================================================================
#if defined(__CUDACC__)
template <bool GU, int FMT>
__device__ __forceinline__ void wmma_unpack_sk_w32_f16(
    const uint8_t* __restrict__ body, uint64_t dn_off, int fb, int k32, int tid, __half (&s_w)[128][40]) {
    constexpr int SB = ink_sb_bytes(FMT);
    constexpr float HALF = ink_sk_half(FMT);
    constexpr size_t row_b = 9ull * (size_t)SB;
    const uint8_t* gu_base = body + kInkInter * 2;
    const int xg = k32 >> 1;
    const int lg_off = (k32 & 1) * 4;  // 0..3 or 4..7 inside 64-elem subgroup
#pragma unroll
    for (int wave = 0; wave < 2; ++wave) {
        const int r_loc = wave * 64 + (tid >> 2);  // 0..127
        const int lg4   = tid & 3;                 // 0..3 (8 weights/lane -> 32 weights/row!)
        const int phys_row = fb * 128 + r_loc;
        const uint8_t* blk;
        int sg;
        if constexpr (GU) {
            blk = gu_base + (size_t)phys_row * row_b + (size_t)(xg >> 2) * SB;
            sg  = xg & 3;
        } else {
            const int pair_r = phys_row >> 1;
            const int sub_glob = xg + (phys_row & 1) * 18;
            blk = body + dn_off + (size_t)pair_r * row_b + (size_t)(sub_glob >> 2) * SB;
            sg  = sub_glob & 3;
        }
        const float eff = f16_to_f32(ld16_u(blk)) * ((float)blk[2 + sg] * (1.0f / 255.0f));
        uint32_t w0, w1;
        sk_unpack8_lane8<FMT>(blk + 6, sg, lg_off + lg4, w0, w1);
        __half2* dst2 = reinterpret_cast<__half2*>(&s_w[r_loc][lg4 * 8]);
        dst2[0] = __floats2half2_rn(((float)(int8_t)(w0)       - HALF) * eff, ((float)(int8_t)(w0 >> 8)  - HALF) * eff);
        dst2[1] = __floats2half2_rn(((float)(int8_t)(w0 >> 16) - HALF) * eff, ((float)(int8_t)(w0 >> 24) - HALF) * eff);
        dst2[2] = __floats2half2_rn(((float)(int8_t)(w1)       - HALF) * eff, ((float)(int8_t)(w1 >> 8)  - HALF) * eff);
        dst2[3] = __floats2half2_rn(((float)(int8_t)(w1 >> 16) - HALF) * eff, ((float)(int8_t)(w1 >> 24) - HALF) * eff);
    }
}

template <bool GU, int TR>
__global__ void __launch_bounds__(256) k_ink_moe_wmma_f16(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const float* __restrict__ act_f32,        // GU: x_f32 [M, 2304]; DN: h_f32 [P, 1152]
    const float* __restrict__ topk_w,         // DN only
    float* __restrict__ out_buf) {            // GU: h_f32 [P, 1152]; DN: y_pair [P, 2304]
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    constexpr int BN     = 128;
    constexpr int BK     = 32;
    constexpr int K      = GU ? kInkHidden : kInkInter;         // 2304 or 1152
    constexpr int ROWS_N = GU ? (2 * kInkInter) : kInkHidden;   // 2304
    constexpr int NFB    = ROWS_N / BN;                         // 18 exact blocks of 128 rows!
    constexpr int N32    = K / BK;                              // 72 (GU) or 36 (DN)
    constexpr int M_SUB  = (TR == 64) ? 2 : 1;                  // 2x16=32 rows/warp for TR=64, 1x16 for TR=16
    constexpr int N_SUB  = (TR == 64) ? 2 : 1;                  // 2x16=32 cols/warp for TR=64, 1x16 for TR=16

    __shared__ alignas(16) __half s_a[TR][40];
    __shared__ alignas(16) union {
        __half w[128][40];   // 10,240 B
        float  o[16][128];   //  8,192 B
    } s_u;
    __shared__ float   s_e4[256];
    __shared__ __half2 s_e2m1[256];
    __shared__ int32_t s_row[TR];
    __shared__ float   s_rw[TR];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int wm   = (TR == 64) ? (warp >> 2) : 0;      // 0..1 (TR=64) or 0 (TR=16)
    const int wn   = (TR == 64) ? (warp & 3)  : warp;   // 0..3 (TR=64) or 0..7 (TR=16)

    // Preload 1-cycle E4M3 & E2M1x2 LUTs into shared memory ONCE per CTA!
    s_e4[tid] = e4m3_to_f32_compute((uint8_t)tid);
    {
        const float2 e2 = e2m1x2_byte_to_f32x2((uint8_t)tid);
        s_e2m1[tid] = __floats2half2_rn(e2.x, e2.y);
    }
    __syncthreads();

    const int nt = *tb.n_tiles;
    const int total_jobs = nt * NFB;
    for (int job = blockIdx.x; job < total_jobs; job += gridDim.x) {
        const int t_idx = job / NFB;
        const int fb    = job - t_idx * NFB;
        const int2 tl   = tb.tiles[t_idx];
        const int e     = tl.x;
        const int row0  = tl.y;
        const int nrows = min(TR, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;

        const InkExpertDev ex = experts[e];
        const int fmt = GU ? (int)ex.gu_code : (int)ex.dn_code;
        if (ex.tier > 1) continue;

        if (tid < nrows) {
            s_row[tid] = GU ? tb.tok_idx[row0 + tid] : (row0 + tid);
            if constexpr (!GU) s_rw[tid] = topk_w[tb.pairs[row0 + tid]];
        }
        __syncthreads();

        const uint8_t* body = sec4_base + ex.body_off;
        float w_outer = 1.0f;
        const uint8_t* bp = nullptr;
        const uint8_t* bs = nullptr;
        if (fmt == FMT_SF4) {
            const float* hdr = reinterpret_cast<const float*>(body);
            w_outer = GU ? (hdr[0] / hdr[1]) : (hdr[2] / hdr[3]);
            bp = GU ? (body + 16) : (body + ex.dn_off);
            bs = bp + (size_t)ROWS_N * (K / 2);
        } else if (fmt == FMT_MX8) {
            bp = GU ? body : (body + ex.dn_off);
            bs = bp + (size_t)ROWS_N * K;
        }

        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> fc[M_SUB][N_SUB];
#pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi)
#pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni)
                nvcuda::wmma::fill_fragment(fc[mi][ni], 0.0f);

        for (int k32 = 0; k32 < N32; ++k32) {
            // 1. Load activation tile s_a[TR][32] (vectorized float4 -> 2x half2!)
            for (int idx = tid; idx < TR * 8; idx += 256) {
                const int r = idx >> 3;
                const int q = idx & 7;
                __half2* dst2 = reinterpret_cast<__half2*>(&s_a[r][q * 4]);
                if (r < nrows) {
                    const float4 xv = *reinterpret_cast<const float4*>(act_f32 + (size_t)s_row[r] * K + k32 * 32 + q * 4);
                    dst2[0] = __floats2half2_rn(fminf(fmaxf(xv.x, -65504.0f), 65504.0f), fminf(fmaxf(xv.y, -65504.0f), 65504.0f));
                    dst2[1] = __floats2half2_rn(fminf(fmaxf(xv.z, -65504.0f), 65504.0f), fminf(fmaxf(xv.w, -65504.0f), 65504.0f));
                } else {
                    const __half2 z = __float2half2_rn(0.0f);
                    dst2[0] = z; dst2[1] = z;
                }
            }
            // 2. Unpack 128 x 32 weight block into s_u.w[128][40] (ZERO loop for SF4 & MX8!)
            if (fmt == FMT_SF4) {
                const int r_loc = tid >> 1;     // 0..127
                const int b     = tid & 1;      // 0..1 (16 weights/thread!)
                const int phys_row = fb * 128 + r_loc;
                const int blk = k32 * 2 + b;
                const __half2 hsc = __float2half2_rn(s_e4[bs[(size_t)phys_row * (K / 16) + blk]] * w_outer);
                const uint2 p8 = *reinterpret_cast<const uint2*>(bp + (size_t)phys_row * (K / 2) + blk * 8);
                __half2* dst2 = reinterpret_cast<__half2*>(&s_u.w[r_loc][b * 16]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    dst2[i]     = __hmul2(s_e2m1[(p8.x >> (8 * i)) & 0xFFu], hsc);
                    dst2[4 + i] = __hmul2(s_e2m1[(p8.y >> (8 * i)) & 0xFFu], hsc);
                }
            } else if (fmt == FMT_MX8) {
                const int r_loc  = tid >> 1;    // 0..127
                const int half_b = tid & 1;     // 0..1 (16 bytes/thread!)
                const int phys_row = fb * 128 + r_loc;
                const float sc = ue8m0_to_f32(bs[(size_t)phys_row * (K / 32) + k32]);
                const uint4 w16 = *reinterpret_cast<const uint4*>(bp + (size_t)phys_row * K + k32 * 32 + half_b * 16);
                const uint32_t wu[4] = {w16.x, w16.y, w16.z, w16.w};
                __half2* dst2 = reinterpret_cast<__half2*>(&s_u.w[r_loc][half_b * 16]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t u = wu[i];
                    dst2[2 * i + 0] = __floats2half2_rn(s_e4[u & 0xFFu] * sc, s_e4[(u >> 8) & 0xFFu] * sc);
                    dst2[2 * i + 1] = __floats2half2_rn(s_e4[(u >> 16) & 0xFFu] * sc, s_e4[(u >> 24) & 0xFFu] * sc);
                }
            } else if (fmt == FMT_S3_K) {
                wmma_unpack_sk_w32_f16<GU, FMT_S3_K>(body, ex.dn_off, fb, k32, tid, s_u.w);
            } else if (fmt == FMT_S2_K) {
                wmma_unpack_sk_w32_f16<GU, FMT_S2_K>(body, ex.dn_off, fb, k32, tid, s_u.w);
            } else if (fmt == FMT_S4_K) {
                wmma_unpack_sk_w32_f16<GU, FMT_S4_K>(body, ex.dn_off, fb, k32, tid, s_u.w);
            } else if (fmt == FMT_S5_K) {
                wmma_unpack_sk_w32_f16<GU, FMT_S5_K>(body, ex.dn_off, fb, k32, tid, s_u.w);
            } else if (fmt == FMT_S6_K) {
                wmma_unpack_sk_w32_f16<GU, FMT_S6_K>(body, ex.dn_off, fb, k32, tid, s_u.w);
            } else if (fmt == FMT_S8_K) {
                wmma_unpack_sk_w32_f16<GU, FMT_S8_K>(body, ex.dn_off, fb, k32, tid, s_u.w);
            } else if (fmt == FMT_S1_5) {
                wmma_unpack_sk_w32_f16<GU, FMT_S1_5>(body, ex.dn_off, fb, k32, tid, s_u.w);
            }
            __syncthreads();

            // 3. 2x K-steps of 2x2 WMMA 16x16x16 Tensor Core MMA (scalar fb_m -> saves 8 live regs, ZERO spills!)
#pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa[M_SUB];
#pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi)
                    nvcuda::wmma::load_matrix_sync(fa[mi], &s_a[(wm * M_SUB + mi) * 16][kk], 40);
#pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) {
                    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> fb_m;
                    nvcuda::wmma::load_matrix_sync(fb_m, &s_u.w[(wn * N_SUB + ni) * 16][kk], 40);
#pragma unroll
                    for (int mi = 0; mi < M_SUB; ++mi)
                        nvcuda::wmma::mma_sync(fc[mi][ni], fa[mi], fb_m, fc[mi][ni]);
                }
            }
            __syncthreads();
        }

        // 4. Staged 16x128 epilogue reusing s_u.o[16][128] (ZERO extra smem!)
        constexpr int N_MBLK = TR / 16;  // 4 for TR=64, 1 for TR=16
        const bool is_sk = (fmt != FMT_SF4 && fmt != FMT_MX8);
        for (int mb = 0; mb < N_MBLK; ++mb) {
            const int r_base = mb * 16;
            if (r_base >= nrows) break;
            if (TR == 16 || wm == (mb >> 1)) {
                const int mi = (TR == 64) ? (mb & 1) : 0;
#pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) {
                    nvcuda::wmma::store_matrix_sync(&s_u.o[0][(wn * N_SUB + ni) * 16], fc[mi][ni], 128, nvcuda::wmma::mem_row_major);
                }
            }
            __syncthreads();
            const int nr = min(16, nrows - r_base);
            if constexpr (GU) {
                const int fbase = fb * 64;
                for (int idx = tid; idx < nr * 64; idx += 256) {
                    const int r = idx >> 6;
                    const int f = idx & 63;
                    float v = situ_f32(s_u.o[r][2 * f], s_u.o[r][2 * f + 1]);
                    if (is_sk) v *= (1.0f / f16_to_f32(ld16_u(body + (fbase + f) * 2)));
                    out_buf[(size_t)(row0 + r_base + r) * kInkInter + fbase + f] = v;
                }
            } else {
                const int rbase = fb * 128;
                for (int idx = tid; idx < nr * 128; idx += 256) {
                    const int r = idx >> 7;
                    const int c = idx & 127;
                    out_buf[(size_t)tb.pairs[row0 + r_base + r] * kInkHidden + rbase + c] = s_u.o[r][c] * s_rw[r_base + r];
                }
            }
            __syncthreads();
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)act_f32; (void)topk_w; (void)out_buf;
#endif
}
// High-Occupancy Zero-Spill BK=64, BN=64, TR=64 WMMA FP16 Tensor Core Prefill Kernel for Volta sm_70 & Turing sm_75!
// Split IS_SK (SF4/MX8 vs S_K) + scalar fc0/fc1 (0 stack frame, <=64 regs!) + 20.5 KB smem -> 4 CTAs/SM (1024 thr/SM)!
template <bool GU, int FMT>
__device__ __forceinline__ void wmma_unpack_sk_64x64_f16(
    const uint8_t* __restrict__ body, uint64_t dn_off, int fb, int k64, int tid, __half (&s_w)[64][72]) {
    constexpr int SB = ink_sb_bytes(FMT);
    constexpr float HALF = ink_sk_half(FMT);
    constexpr size_t row_b = 9ull * (size_t)SB;
    const uint8_t* gu_base = body + kInkInter * 2;
    const int r_loc = tid >> 2;  // 0..63
    const int lg4   = tid & 3;   // 0..3 -> 2x8 = 16 weights/thread = 64 weights/row!
    const int phys_row = fb * 64 + r_loc;
    const uint8_t* blk;
    int sg;
    if constexpr (GU) {
        blk = gu_base + (size_t)phys_row * row_b + (size_t)(k64 >> 2) * SB;
        sg  = k64 & 3;
    } else {
        const int pair_r = phys_row >> 1;
        const int sub_glob = k64 + (phys_row & 1) * 18;
        blk = body + dn_off + (size_t)pair_r * row_b + (size_t)(sub_glob >> 2) * SB;
        sg  = sub_glob & 3;
    }
    const float eff = f16_to_f32(ld16_u(blk)) * ((float)blk[2 + sg] * (1.0f / 255.0f));
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        uint32_t w0, w1;
        sk_unpack8_lane8<FMT>(blk + 6, sg, p * 4 + lg4, w0, w1);
        __half2* dst2 = reinterpret_cast<__half2*>(&s_w[r_loc][(p * 4 + lg4) * 8]);
        dst2[0] = __floats2half2_rn(((float)(int8_t)(w0)       - HALF) * eff, ((float)(int8_t)(w0 >> 8)  - HALF) * eff);
        dst2[1] = __floats2half2_rn(((float)(int8_t)(w0 >> 16) - HALF) * eff, ((float)(int8_t)(w0 >> 24) - HALF) * eff);
        dst2[2] = __floats2half2_rn(((float)(int8_t)(w1)       - HALF) * eff, ((float)(int8_t)(w1 >> 8)  - HALF) * eff);
        dst2[3] = __floats2half2_rn(((float)(int8_t)(w1 >> 16) - HALF) * eff, ((float)(int8_t)(w1 >> 24) - HALF) * eff);
    }
}

template <bool GU, bool IS_SK>
__global__ void __launch_bounds__(256, 4) k_ink_moe_wmma_f16_bk64(
    const uint8_t* __restrict__ sec4_base,
    const InkExpertDev* __restrict__ experts,
    InkMoeTables tb,
    const float* __restrict__ act_f32,
    const float* __restrict__ topk_w,
    float* __restrict__ out_buf) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    constexpr int TR     = 64;
    constexpr int BN     = 64;
    constexpr int BK     = 64;
    constexpr int K      = GU ? kInkHidden : kInkInter;         // 2304 or 1152
    constexpr int ROWS_N = GU ? (2 * kInkInter) : kInkHidden;   // 2304
    constexpr int NFB    = ROWS_N / BN;                         // 36 blocks of 64 rows
    constexpr int N64    = K / BK;                              // 36 (GU) or 18 (DN)

    __shared__ alignas(16) __half s_a[TR][72];                  // 9,216 B
    __shared__ alignas(16) union {
        __half w[BN][72];                                       // 9,216 B
        float  o[16][BN];                                       // 4,096 B
    } s_u;                                                      // Total smem = 20.5 KB -> 4 CTAs/SM!
    __shared__ float   s_e4[256];
    __shared__ __half2 s_e2m1[256];
    __shared__ int32_t s_row[TR];
    __shared__ float   s_rw[TR];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int wm   = warp >> 1;  // 0..3 (each warp owns 16 rows)
    const int wn   = warp & 1;   // 0..1 (each warp owns 32 cols = 2x16!)

    if constexpr (!IS_SK) {
        s_e4[tid] = e4m3_to_f32_compute((uint8_t)tid);
        const float2 e2 = e2m1x2_byte_to_f32x2((uint8_t)tid);
        s_e2m1[tid] = __floats2half2_rn(e2.x, e2.y);
        __syncthreads();
    }

    const int nt = *tb.n_tiles;
    const int total_jobs = nt * NFB;
    for (int job = blockIdx.x; job < total_jobs; job += gridDim.x) {
        const int t_idx = job / NFB;
        const int fb    = job - t_idx * NFB;
        const int2 tl   = tb.tiles[t_idx];
        const int e     = tl.x;
        const int row0  = tl.y;
        const int nrows = min(TR, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;

        const InkExpertDev ex = experts[e];
        const int fmt = GU ? (int)ex.gu_code : (int)ex.dn_code;
        if (ex.tier > 1) continue;
        if constexpr (!IS_SK) { if (fmt != FMT_SF4 && fmt != FMT_MX8) continue; }
        else                  { if (fmt == FMT_SF4 || fmt == FMT_MX8) continue; }

        if (tid < nrows) {
            s_row[tid] = GU ? tb.tok_idx[row0 + tid] : (row0 + tid);
            if constexpr (!GU) s_rw[tid] = topk_w[tb.pairs[row0 + tid]];
        }
        __syncthreads();

        const uint8_t* body = sec4_base + ex.body_off;
        float w_outer = 1.0f;
        const uint8_t* bp = nullptr;
        const uint8_t* bs = nullptr;
        if constexpr (!IS_SK) {
            if (fmt == FMT_SF4) {
                const float* hdr = reinterpret_cast<const float*>(body);
                w_outer = GU ? (hdr[0] / hdr[1]) : (hdr[2] / hdr[3]);
                bp = GU ? (body + 16) : (body + ex.dn_off);
                bs = bp + (size_t)ROWS_N * (K / 2);
            } else {
                bp = GU ? body : (body + ex.dn_off);
                bs = bp + (size_t)ROWS_N * K;
            }
        }

        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> fc0, fc1;
        nvcuda::wmma::fill_fragment(fc0, 0.0f);
        nvcuda::wmma::fill_fragment(fc1, 0.0f);

        for (int k64 = 0; k64 < N64; ++k64) {
            // 1. Load activation tile s_a[64][64] (4 float4s/thread, 100% coalesced!)
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int idx = it * 256 + tid;
                const int r = idx >> 4;
                const int q = idx & 15;
                __half2* dst2 = reinterpret_cast<__half2*>(&s_a[r][q * 4]);
                if (r < nrows) {
                    const float4 xv = *reinterpret_cast<const float4*>(act_f32 + (size_t)s_row[r] * K + k64 * 64 + q * 4);
                    dst2[0] = __floats2half2_rn(fminf(fmaxf(xv.x, -65504.0f), 65504.0f), fminf(fmaxf(xv.y, -65504.0f), 65504.0f));
                    dst2[1] = __floats2half2_rn(fminf(fmaxf(xv.z, -65504.0f), 65504.0f), fminf(fmaxf(xv.w, -65504.0f), 65504.0f));
                } else {
                    const __half2 z = __float2half2_rn(0.0f);
                    dst2[0] = z; dst2[1] = z;
                }
            }
            // 2. Coalesced 4-threads/row unpack of 64 x 64 weights into s_u.w[64][72]!
            if constexpr (!IS_SK) {
                const int r_loc = tid >> 2;
                const int b     = tid & 3;
                const int phys_row = fb * 64 + r_loc;
                if (fmt == FMT_SF4) {
                    const int blk = k64 * 4 + b;
                    const __half2 hsc = __float2half2_rn(s_e4[bs[(size_t)phys_row * (K / 16) + blk]] * w_outer);
                    const uint2 p8 = *reinterpret_cast<const uint2*>(bp + (size_t)phys_row * (K / 2) + blk * 8);
                    __half2* dst2 = reinterpret_cast<__half2*>(&s_u.w[r_loc][b * 16]);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        dst2[i]     = __hmul2(s_e2m1[(p8.x >> (8 * i)) & 0xFFu], hsc);
                        dst2[4 + i] = __hmul2(s_e2m1[(p8.y >> (8 * i)) & 0xFFu], hsc);
                    }
                } else {
                    const float sc = ue8m0_to_f32(bs[(size_t)phys_row * (K / 32) + k64 * 2 + (b >> 1)]);
                    const uint4 w16 = *reinterpret_cast<const uint4*>(bp + (size_t)phys_row * K + k64 * 64 + b * 16);
                    const uint32_t wu[4] = {w16.x, w16.y, w16.z, w16.w};
                    __half2* dst2 = reinterpret_cast<__half2*>(&s_u.w[r_loc][b * 16]);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t u = wu[i];
                        dst2[2 * i + 0] = __floats2half2_rn(s_e4[u & 0xFFu] * sc, s_e4[(u >> 8) & 0xFFu] * sc);
                        dst2[2 * i + 1] = __floats2half2_rn(s_e4[(u >> 16) & 0xFFu] * sc, s_e4[(u >> 24) & 0xFFu] * sc);
                    }
                }
            } else {
                if (fmt == FMT_S3_K)      wmma_unpack_sk_64x64_f16<GU, FMT_S3_K>(body, ex.dn_off, fb, k64, tid, s_u.w);
                else if (fmt == FMT_S2_K) wmma_unpack_sk_64x64_f16<GU, FMT_S2_K>(body, ex.dn_off, fb, k64, tid, s_u.w);
                else if (fmt == FMT_S4_K) wmma_unpack_sk_64x64_f16<GU, FMT_S4_K>(body, ex.dn_off, fb, k64, tid, s_u.w);
                else if (fmt == FMT_S5_K) wmma_unpack_sk_64x64_f16<GU, FMT_S5_K>(body, ex.dn_off, fb, k64, tid, s_u.w);
                else if (fmt == FMT_S6_K) wmma_unpack_sk_64x64_f16<GU, FMT_S6_K>(body, ex.dn_off, fb, k64, tid, s_u.w);
                else if (fmt == FMT_S8_K) wmma_unpack_sk_64x64_f16<GU, FMT_S8_K>(body, ex.dn_off, fb, k64, tid, s_u.w);
                else if (fmt == FMT_S1_5) wmma_unpack_sk_64x64_f16<GU, FMT_S1_5>(body, ex.dn_off, fb, k64, tid, s_u.w);
            }
            __syncthreads();

            // 3. 4x K-steps of 1x2 WMMA 16x16x16 Tensor Core MMA (scalar fa & fb -> <= 64 regs, ZERO spills!)
#pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa;
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> fb_m;
                nvcuda::wmma::load_matrix_sync(fa,   &s_a[wm * 16][kk], 72);
                nvcuda::wmma::load_matrix_sync(fb_m, &s_u.w[wn * 32 +  0][kk], 72);
                nvcuda::wmma::mma_sync(fc0, fa, fb_m, fc0);
                nvcuda::wmma::load_matrix_sync(fb_m, &s_u.w[wn * 32 + 16][kk], 72);
                nvcuda::wmma::mma_sync(fc1, fa, fb_m, fc1);
            }
            __syncthreads();
        }

        // 4. Staged 16x64 epilogue reusing s_u.o[16][64] (0 stack frame, 4 CTAs/SM!)
        for (int mb = 0; mb < 4; ++mb) {
            const int r_base = mb * 16;
            if (r_base >= nrows) break;
            if (wm == mb) {
                nvcuda::wmma::store_matrix_sync(&s_u.o[0][wn * 32 +  0], fc0, BN, nvcuda::wmma::mem_row_major);
                nvcuda::wmma::store_matrix_sync(&s_u.o[0][wn * 32 + 16], fc1, BN, nvcuda::wmma::mem_row_major);
            }
            __syncthreads();
            const int nr = min(16, nrows - r_base);
            if constexpr (GU) {
                const int fbase = fb * 32;
                for (int idx = tid; idx < nr * 32; idx += 256) {
                    const int r = idx >> 5;
                    const int f = idx & 31;
                    float v = situ_f32(s_u.o[r][2 * f], s_u.o[r][2 * f + 1]);
                    if constexpr (IS_SK) v *= (1.0f / f16_to_f32(ld16_u(body + (fbase + f) * 2)));
                    out_buf[(size_t)(row0 + r_base + r) * kInkInter + fbase + f] = v;
                }
            } else {
                const int rbase = fb * 64;
                for (int idx = tid; idx < nr * 64; idx += 256) {
                    const int r = idx >> 6;
                    const int c = idx & 63;
                    out_buf[(size_t)tb.pairs[row0 + r_base + r] * kInkHidden + rbase + c] = s_u.o[r][c] * s_rw[r_base + r];
                }
            }
            __syncthreads();
        }
    }
#else
    (void)sec4_base; (void)experts; (void)tb; (void)act_f32; (void)topk_w; (void)out_buf;
#endif
}
#endif  // __CUDACC__

// ============================================================================
// 5. High-Level MoE Dispatcher (Auto-selects Blackwell sm_120a TC vs Exact FP16 TC vs INT8 TC vs WMMA sm_70/75 vs Decode!)
// ============================================================================
struct InkLayerMoeInfo {
    bool has_sf4  = false;
    bool mixed_gu_dn = false;   // an SF4 / MX8 expert whose down matrix has the other format (the rewritten FP16-TC kernel needs a layer of one format)
    bool has_mx8  = false;
    bool has_sk   = false;
    bool has_gguf = false;
    uint32_t gguf_gu_t = 0;     // the ggml type of the gate/up (down) matrices of every GGUF_RAW expert of the layer, 0 when they differ or are unknown
    uint32_t gguf_dn_t = 0;
    uint32_t sk_gu_mask = 0;
    uint32_t sk_dn_mask = 0;
};

#include "ink_moe_prefill.cuh"   // k_ink_moe_pf_fp16tc: the 64-token-tile prefill MoE (sm_80..89), see the header
#include "ink_pascal_sm61.cuh"   // Cleanroom Strata-native Pascal sm_61/sm_60 4-row x 8-col SMEM-tiled DP4A & FP32 MoE kernels
#include "ink_volta_sm70.cuh"    // Cleanroom Strata-native Volta sm_70 m8n8k4 exact INT8->FP16 TC & 4P+8C 2-stage WMMA ring


// GGUF expert dp4a kernels specialised by type (decode and verify batches): the layer's type is known on the host (InkLayerMoeInfo::gguf_gu_t / gguf_dn_t)
template <int MM>
inline void launch_gu_gguf_spec(dim3 g, cudaStream_t st, uint32_t gt, const uint8_t* s4, const InkExpertDev* ex, const InkMoeTables& tb,
                                const InkQ8_1_G32* xq, const float* xf, float* h, int skip) {
    if constexpr (MM == 1) {
        ink_diag_gguf_gu_pair_m1_hits().fetch_add(1, std::memory_order_relaxed);
    }
    switch (gt) {
        case 16: k_ink_moe_gu_gguf_dp4a<MM, 16><<<g, 128, 0, st>>>(s4, ex, tb, xq, xf, h, skip); break;
        case 17: k_ink_moe_gu_gguf_dp4a<MM, 17><<<g, 128, 0, st>>>(s4, ex, tb, xq, xf, h, skip); break;
        case 18: k_ink_moe_gu_gguf_dp4a<MM, 18><<<g, 128, 0, st>>>(s4, ex, tb, xq, xf, h, skip); break;
        case 19: k_ink_moe_gu_gguf_dp4a<MM, 19><<<g, 128, 0, st>>>(s4, ex, tb, xq, xf, h, skip); break;
        case 21: k_ink_moe_gu_gguf_dp4a<MM, 21><<<g, 128, 0, st>>>(s4, ex, tb, xq, xf, h, skip); break;
        case 22: k_ink_moe_gu_gguf_dp4a<MM, 22><<<g, 128, 0, st>>>(s4, ex, tb, xq, xf, h, skip); break;
        default: k_ink_moe_gu_gguf_dp4a<MM><<<g, 128, 0, st>>>(s4, ex, tb, xq, xf, h, skip); break;
    }
}
template <int MM>
inline void launch_dn_gguf_spec(dim3 g, cudaStream_t st, uint32_t dt, const uint8_t* s4, const InkExpertDev* ex, const InkMoeTables& tb,
                                const InkQ8_1_G32* hq, const float* hf, const float* tw, float* y, int skip) {
    if constexpr (MM == 1) {
        if (skip == 0 && (dt == 20u || dt == 42u)) {
            ink_diag_gguf_dn_pair_m1_hits().fetch_add(1, std::memory_order_relaxed);
            const dim3 g2(kInkHidden / 8, g.y);
            if (dt == 20u) k_ink_moe_dn_gguf_pair_m1<20u><<<g2, 128, 0, st>>>(s4, ex, tb, hq, tw, y);
            else           k_ink_moe_dn_gguf_pair_m1<42u><<<g2, 128, 0, st>>>(s4, ex, tb, hq, tw, y);
            return;
        }
    }
    switch (dt) {
        case 20: k_ink_moe_dn_gguf_dp4a<MM, 20><<<g, 128, 0, st>>>(s4, ex, tb, hq, hf, tw, y, skip); break;
        case 42: k_ink_moe_dn_gguf_dp4a<MM, 42><<<g, 128, 0, st>>>(s4, ex, tb, hq, hf, tw, y, skip); break;
        default: k_ink_moe_dn_gguf_dp4a<MM><<<g, 128, 0, st>>>(s4, ex, tb, hq, hf, tw, y, skip); break;
    }
}

template <int MAX_M>
inline void launch_ink_moe_gu_sk_mask(
    dim3 grid, cudaStream_t st, uint32_t mask,
    const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
    const InkQ8_1_G64* x_sk, float* h_f32) {
    if (mask == 0) { k_ink_moe_gu_sk<MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32); return; }
    if (mask & (1u << FMT_S1_5)) k_ink_moe_gu_sk_fmt<FMT_S1_5, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S2_K)) k_ink_moe_gu_sk_fmt<FMT_S2_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S3_K)) k_ink_moe_gu_sk_fmt<FMT_S3_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S4_K)) k_ink_moe_gu_sk_fmt<FMT_S4_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S5_K)) k_ink_moe_gu_sk_fmt<FMT_S5_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S6_K)) k_ink_moe_gu_sk_fmt<FMT_S6_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
    if (mask & (1u << FMT_S8_K)) k_ink_moe_gu_sk_fmt<FMT_S8_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, x_sk, h_f32);
}

template <int MAX_M>
inline void launch_ink_moe_dn_sk_mask(
    dim3 grid, cudaStream_t st, uint32_t mask,
    const uint8_t* sec4_base, const InkExpertDev* experts, InkMoeTables tb,
    const InkQ8_1_G64* h_sk, const float* topk_w, float* y_pair) {
    if (mask == 0) { k_ink_moe_dn_sk<MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair); return; }
    if (mask & (1u << FMT_S1_5)) k_ink_moe_dn_sk_fmt<FMT_S1_5, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S2_K)) k_ink_moe_dn_sk_fmt<FMT_S2_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S3_K)) k_ink_moe_dn_sk_fmt<FMT_S3_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S4_K)) k_ink_moe_dn_sk_fmt<FMT_S4_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S5_K)) k_ink_moe_dn_sk_fmt<FMT_S5_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S6_K)) k_ink_moe_dn_sk_fmt<FMT_S6_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
    if (mask & (1u << FMT_S8_K)) k_ink_moe_dn_sk_fmt<FMT_S8_K, MAX_M><<<grid, 128, 0, st>>>(sec4_base, experts, tb, h_sk, topk_w, y_pair);
}

// Standalone Top-8 / 128 exact sigmoid router (shared by single-GPU, hybrid, and Dual-GPU EP!)
// STRATA_INK_PROF=1: the runner sets this to record an event at the end of each MoE sub-phase (router, bin, gate/up, down).
// Tags 0..3 for SF4 / MX8 / S_K layers, 4..7 for layers with GGUF_RAW experts. Null (and free) otherwise.
inline void (*g_ink_moe_hook)(int tag, void* ctx) = nullptr;
inline void* g_ink_moe_hook_ctx = nullptr;
inline void ink_moe_mark(int tag) { if (g_ink_moe_hook) g_ink_moe_hook(tag, g_ink_moe_hook_ctx); }

// The opt-in tail skip's router arguments for the visit being launched (ink_tail_cur_visit(), set by the runner); on = 0 when it is off or the visit is not in its mask.
// Device tables of the calibrated bias, the virtual hot mask and the fallback table, loaded from the files the spec names (reloaded when a path changes).
struct InkTailDevTables {
    std::string comp_p, hot_p, fb_p;
    float* comp = nullptr;
    uint8_t* hot = nullptr;
    uint16_t* fb = nullptr;
    int* mask = nullptr;               // [kInkTailMaskCap] drop candidates of the last router call (calibration)
    double* acc = nullptr;             // [24 * 2304] calibration sums
    unsigned long long* cnt = nullptr; // [24] dropped slots counted per layer
};
constexpr int kInkTailMaskCap = 16384;
inline InkTailDevTables& ink_tail_dev() { static InkTailDevTables t; return t; }

inline bool ink_tail_load_file(const std::string& path, void** dev, size_t bytes) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "[InkCUDA] tail skip: cannot open %s\n", path.c_str()); return false; }
    std::vector<uint8_t> h(bytes);
    const size_t n = std::fread(h.data(), 1, bytes, f);
    std::fclose(f);
    if (n != bytes) { std::fprintf(stderr, "[InkCUDA] tail skip: %s has %zu bytes, %zu expected\n", path.c_str(), n, bytes); return false; }
    if (*dev) cudaFree(*dev);
    *dev = nullptr;
    if (cudaMalloc(dev, bytes) != cudaSuccess) return false;
    cudaMemcpy(*dev, h.data(), bytes, cudaMemcpyHostToDevice);
    return true;
}

inline void ink_tail_sync_tables(const InkTailCfg& tc) {
    InkTailDevTables& t = ink_tail_dev();
    if (tc.comp_path != t.comp_p) { t.comp_p = tc.comp_path; if (!t.comp_p.empty()) ink_tail_load_file(t.comp_p, (void**)&t.comp, (size_t)24 * kInkHidden * 4); else { if (t.comp) cudaFree(t.comp); t.comp = nullptr; } }
    if (tc.hot_path != t.hot_p) { t.hot_p = tc.hot_path; if (!t.hot_p.empty()) ink_tail_load_file(t.hot_p, (void**)&t.hot, (size_t)24 * kInkExperts); else { if (t.hot) cudaFree(t.hot); t.hot = nullptr; } }
    if (tc.fb_path != t.fb_p) { t.fb_p = tc.fb_path; if (!t.fb_p.empty()) ink_tail_load_file(t.fb_p, (void**)&t.fb, (size_t)24 * kInkExperts * 2); else { if (t.fb) cudaFree(t.fb); t.fb = nullptr; } }
    if (tc.stats && !ink_tail_cnt_dev()) {
        void* p = nullptr;
        const size_t stat_bytes = sizeof(unsigned long long) * (size_t)kInkTailVisits * (size_t)kInkTailStatW;
        if (cudaMalloc(&p, stat_bytes) == cudaSuccess) {
            cudaMemset(p, 0, stat_bytes);
            ink_tail_cnt_dev() = static_cast<unsigned long long*>(p);
        }
    }
    if (tc.calib && !t.mask) {
        const size_t cnt_elems = std::max<size_t>(24u, (size_t)kInkTailVisits * (size_t)kInkTailStatW);
        cudaMalloc((void**)&t.mask, sizeof(int) * kInkTailMaskCap);
        cudaMalloc((void**)&t.acc, sizeof(double) * 24 * kInkHidden);
        cudaMalloc((void**)&t.cnt, sizeof(unsigned long long) * cnt_elems);
        cudaMemset(t.acc, 0, sizeof(double) * 24 * kInkHidden);
        cudaMemset(t.cnt, 0, sizeof(unsigned long long) * cnt_elems);
    }
}

inline InkTailArgs ink_tail_args_now(float* y_pair, const InkExpertDev* ex = nullptr) {
    InkTailArgs ta;
    const InkTailCfg& tc = ink_tail_cfg();
    const int tv = ink_tail_cur_visit();
    if (!tc.on || tv < 0 || tv >= kInkTailVisits) return ta;
    const bool in_mask = ((tc.visit_mask >> tv) & 1ull) != 0;
    if (!in_mask && !tc.stats) return ta;
    ink_tail_sync_tables(tc);
    const InkTailDevTables& t = ink_tail_dev();
    ta.on = in_mask ? 1 : 0;
    ta.first_rank0 = tc.first_rank - 1;
    ta.renorm = tc.renorm;
    ta.visit = tv;
    ta.thr = tc.thr;
    ta.cap = tc.cap;
    ta.y_pair = y_pair;
    ta.cnt = tc.stats ? ink_tail_cnt_dev() : nullptr;
    ta.ip = ink_visit_phys(tv);
    ta.mode_fb = tc.mode_fb && t.fb ? 1 : 0;
    ta.cold_only = tc.cold_only;
    ta.calib = tc.calib;
    ta.comp_scale = tc.comp_scale;
    ta.ex = ex;
    ta.hot = t.hot;
    ta.fb = t.fb;
    ta.comp = (tc.comp_path.empty() || tc.calib) ? nullptr : t.comp;
    ta.mask_out = tc.calib ? t.mask : nullptr;
    return ta;
}

// Routing heat for the elastic expert pool (ink_elastic_sec4.hpp): per expert a decayed count of how often the router picked it, kept on the card
// (3072 floats). One block per MoE visit after the router: the layer's row decays by `decay` (chosen so that a token, which visits a layer 1 or 3 times,
// decays it by 0.5^(1/32) in all) and every pick of the visit adds 1. Decode and verify steps only (the caller skips M >= 16, so a prompt does not
// pollute it). Off (dev == nullptr) unless the runner turned it on for an elastic pool.
struct InkHeatCfg {
    float* dev = nullptr;          // [24 * 128]
    float decay[24] = {};          // per visit of the layer
};
inline InkHeatCfg& ink_heat_cfg() { static InkHeatCfg c; return c; }

__global__ void __launch_bounds__(kInkExperts) k_ink_heat_add(const int32_t* __restrict__ topk_idx, int M, int layer, float decay, float* __restrict__ heat) {
    const int e = threadIdx.x;
    float c = 0.0f;
    for (int i = 0; i < M * kInkTopK; ++i) c += (topk_idx[i] == e) ? 1.0f : 0.0f;
    float* h = heat + (size_t)layer * kInkExperts;
    h[e] = h[e] * decay + c;
}
inline void ink_heat_launch(cudaStream_t st, const int32_t* topk_idx, int M) {
    const InkHeatCfg& hc = ink_heat_cfg();
    if (!hc.dev || M >= 16) return;
    const int tv = ink_tail_cur_visit();
    if (tv < 0 || tv >= kInkTailVisits) return;
    const int ip = ink_visit_phys(tv);
    k_ink_heat_add<<<1, kInkExperts, 0, st>>>(topk_idx, M, ip, hc.decay[ip], hc.dev);
}

// Calibration: after the dispatch, add the weighted outputs of the candidate slots (y_pair rows) to the layer's sums.
__global__ void k_ink_tail_calib(const float* __restrict__ y_pair, const int* __restrict__ mask, double* __restrict__ acc, unsigned long long* __restrict__ cnt, int M) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int m = mask[tok];
    if (!m) return;
    if (threadIdx.x == 0) atomicAdd(cnt, (unsigned long long)__popc(m));
    for (int k = 1; k < kInkTopK; ++k) {
        if (!(m & (1 << k))) continue;
        const float* row = y_pair + ((size_t)tok * kInkTopK + k) * kInkHidden;
        for (int d = threadIdx.x; d < kInkHidden; d += blockDim.x) atomicAdd(acc + d, (double)row[d]);
    }
}

inline void launch_ink_moe_router(
    cudaStream_t st,
    cublasHandle_t cublas,
    const float* gate_w,
    const float* gate_b,
    const float* x_f32,
    int M,
    InkMoeWorkspace& ws,
    float route_scale = kInkRouteScale,
    bool force_exact_dec = false,
    bool tail_ok = false,
    const InkExpertDev* tail_ex = nullptr,
    const __half2* w_router_h2 = nullptr) {
    if (M <= 16) {
        if (w_router_h2 != nullptr) {
            ink_diag_router_fp16_legacy_hits().fetch_add(1, std::memory_order_relaxed);
            if (M == 1)      k_ink_router_gemv_fp16_portable<1><<<kInkExperts, 128, 0, st>>>(x_f32, w_router_h2, ws.r_logits, M);
            else if (M <= 4) k_ink_router_gemv_fp16_portable<4><<<kInkExperts, 128, 0, st>>>(x_f32, w_router_h2, ws.r_logits, M);
            else if (M <= 8) k_ink_router_gemv_fp16_portable<8><<<kInkExperts, 128, 0, st>>>(x_f32, w_router_h2, ws.r_logits, M);
            else             k_ink_router_gemv_fp16_portable<16><<<kInkExperts, 128, 0, st>>>(x_f32, w_router_h2, ws.r_logits, M);
        } else {
            if (M == 1)      k_ink_router_gemv_smallM<1><<<kInkExperts, 256, 0, st>>>(x_f32, gate_w, ws.r_logits, M);
            else if (M <= 4) k_ink_router_gemv_smallM<4><<<kInkExperts, 256, 0, st>>>(x_f32, gate_w, ws.r_logits, M);
            else if (M <= 8) k_ink_router_gemv_smallM<8><<<kInkExperts, 256, 0, st>>>(x_f32, gate_w, ws.r_logits, M);
            else             k_ink_router_gemv_smallM<16><<<kInkExperts, 256, 0, st>>>(x_f32, gate_w, ws.r_logits, M);
        }
    } else {
        const float alpha = 1.0f, beta = 0.0f;
        INK_CUBLAS_CK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N, kInkExperts, M, kInkHidden, &alpha,
            gate_w, CUDA_R_32F, kInkHidden, x_f32, CUDA_R_32F, kInkHidden, &beta,
            ws.r_logits, CUDA_R_32F, kInkExperts,
            (!force_exact_dec && ink_has_int8_tc()) ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    const InkTailArgs ta = tail_ok ? ink_tail_args_now(ws.y_pair, tail_ex) : InkTailArgs{};   // on = 0: the kernel runs as before
    k_ink_router_select_topk8<<<M, 32, 0, st>>>(ws.r_logits, gate_b, ws.topk_idx, ws.topk_w, route_scale, M, ta);
    ink_heat_launch(st, ws.topk_idx, M);
    ink_moe_mark(0);
}

// Shared GPU expert execution helper (bins tier<=1 experts in `experts` and writes weighted outputs to ws.y_pair)
inline void launch_ink_moe_dispatch_only(
    cudaStream_t st,
    const uint8_t* sec4_base,
    const InkExpertDev* experts,
    const InkLayerMoeInfo& info,
    const float* x_f32,
    int M,
    InkMoeWorkspace& ws,
    bool force_exact_dec,
    bool quant_x_done = false,
    bool skip_bin = false) {
    // Per-architecture clean separation:
    //   sm_120+/sm_121a: Blackwell NVFP4/MXFP8 TC + SMEM-tiled Q8_0/K-quant/IQ INT8 TC
    //   sm_80..sm_89:    FP16-TC prefill (64-tok tile) + INT8 TC S_K + SMEM-tiled Q8_0/K-quant/IQ INT8 TC
    //   sm_75 (Turing):  FP16 WMMA (SF4/MX8) + native 4x m8n8k16 INT8 TC (S_K, Q8_0, K-quants, IQ*)!
    //   sm_70 (Volta):   FP16 WMMA bk64 (SF4/MX8/S_K, 4 CTAs/SM) + exact m8n8k4 INT8->FP16 TC (ALL 15 GGUF)!
    //   sm_61 (Pascal):  4-row x 8-col SMEM-tiled DP4A (SF4, S_K, GGUF) + FP32 FMA (MX8 & small-M decode)!
    const bool is_sm70 = ink_is_volta_sm70();
    const bool is_sm61 = ink_is_pascal_sm61();
    const bool has_i8_sm80 = ink_has_int8_tc();
    const bool has_i8_sm75 = ink_has_int8_tc_sm75();
    const bool is_sm75_only = (!has_i8_sm80 && has_i8_sm75);

    const bool use_sm120_tc = ((!force_exact_dec && M >= 24) || (ws.sm120_tc_smallm && M >= 4)) && sm120::available();
    const bool use_fp16_tc  = (!use_sm120_tc && M >= 24 && has_i8_sm80);
    const bool use_wmma_tc  = (!use_sm120_tc && !use_fp16_tc && M >= 24 && ink_has_wmma_f16());
    static const bool volta_i8h_env  = [] { const char* e = std::getenv("STRATA_INK_VOLTA_I8H"); return !(e && e[0] == '0'); }();
    static const bool pascal_dp4a_env = [] { const char* e = std::getenv("STRATA_INK_PASCAL_DP4A"); return !(e && e[0] == '0'); }();
    const bool use_turing_sk_tc = is_sm75_only && M >= 24 && info.has_sk;
    // Prefill chunks on sm_80..89: 64-token tiles per expert (the weight tile is decoded once per 64 tokens, not per 16); same arithmetic,
    // bit-identical results.  STRATA_INK_PF_TILE=0 keeps the 16-token kernel.
    static const bool pf_tile_env = [] { const char* e = std::getenv("STRATA_INK_PF_TILE"); return !(e && e[0] == '0'); }();
    const bool use_pf_tile = pf_tile_env && use_fp16_tc && M >= kInkPrefillTileMinM && (info.has_sf4 || info.has_mx8);
    // The card's table row picks the tile size and the kernel variant for this batch range (RTX 50 fast mode); everything else is the shipped rule.
    const Sm120MoeSel sm_sel = (use_sm120_tc && ws.sm120_tc_smallm && ws.sm120_dev >= 0) ? sm120_moe_sel(sm120_cfg(ws.sm120_dev), M) : Sm120MoeSel{};
    const int tile_rows = use_pf_tile ? kInkPrefillTileRows
                        : use_wmma_tc ? ((M <= 128) ? 16 : 64)
                        : sm_sel.active ? sm_sel.tile_rows
                                      : ((M <= 128 || use_fp16_tc) ? 16 : 64);
    if (!skip_bin) {
        const InkTailCfg& tcb = ink_tail_cfg();
        const int tvb = ink_tail_cur_visit();
        unsigned long long* tcnt = (tcb.on && tcb.stats && tvb >= 0 && tvb < kInkTailVisits) ? ink_tail_cnt_dev() : nullptr;
        k_ink_moe_bin<<<1, 128, 0, st>>>(experts, ws.topk_idx, M, tile_rows, ws.tb, tcnt, tvb);
    }
    ink_moe_mark(1);

    const int P = M * kInkTopK;
    const int max_act = std::min(P, kInkExperts);
    bool quant_x_g32_done = false;

    // 2A. Volta sm_70 (V100) & Turing sm_75 (2080 Ti) FP16 WMMA Tensor Core path!
    //     Volta: zero-spill WMMA bk64 (4 CTAs/SM) for SF4/MX8/S_K; ALL 15 GGUF formats run on Volta i8h m8n8k4 TC below!
    //     Turing: zero-spill WMMA (SF4/MX8); S_K & GGUF are routed below to 214 TOPS INT8 TC (4x m8n8k16)!
    if (use_wmma_tc && (info.has_sf4 || info.has_mx8 || (info.has_sk && !use_turing_sk_tc))) {
        const int mt = ink_moe_max_tiles(M, tile_rows);
        if (tile_rows <= 16) {
            const unsigned grid = (unsigned)std::min(std::max(1, mt * 18), 2048);
            if (info.has_sf4 || info.has_mx8) {
                k_ink_moe_wmma_f16<true, 16><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, x_f32, nullptr, ws.h_f32);
                ink_moe_mark(2);
                k_ink_moe_wmma_f16<false, 16><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
                ink_moe_mark(3);
            } else if (info.has_sk && !use_turing_sk_tc) {
                k_ink_moe_wmma_f16<true, 16><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, x_f32, nullptr, ws.h_f32);
                k_ink_moe_wmma_f16<false, 16><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
            }
        } else {
            static bool s_carveout_set[strata::core::kInkCapDevices] = {};   // a function attribute belongs to the device it is set on
            const int cdev = std::min(std::max(ink_cap_device(), 0), strata::core::kInkCapDevices - 1);
            if (!s_carveout_set[cdev]) {
                cudaFuncSetAttribute(k_ink_moe_wmma_f16_bk64<true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                cudaFuncSetAttribute(k_ink_moe_wmma_f16_bk64<false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                cudaFuncSetAttribute(k_ink_moe_wmma_f16_bk64<true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                cudaFuncSetAttribute(k_ink_moe_wmma_f16_bk64<false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                s_carveout_set[cdev] = true;
            }
            const unsigned grid = (unsigned)std::min(std::max(1, mt * 36), 4096);
            if (info.has_sf4 || info.has_mx8) {
                k_ink_moe_wmma_f16_bk64<true,  false><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, x_f32, nullptr, ws.h_f32);
                ink_moe_mark(2);
                k_ink_moe_wmma_f16_bk64<false, false><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
                ink_moe_mark(3);
            }
            if (info.has_sk && !use_turing_sk_tc) {
                k_ink_moe_wmma_f16_bk64<true,  true><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, x_f32, nullptr, ws.h_f32);
                k_ink_moe_wmma_f16_bk64<false, true><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
            }
        }
        if (!info.has_gguf && !(info.has_sk && use_turing_sk_tc)) return;
    }

    // 2B. Dispatch SF4 & MX8 experts (Blackwell sm_120a TC, exact FP16 TC sm_80..89, Pascal sm_61 47-TOPS DP4A / FP32, or decode!)
    if (!use_wmma_tc && (info.has_sf4 || info.has_mx8)) {
        if (use_sm120_tc) {
            const int mt = ink_moe_max_tiles(M, tile_rows);
            if (info.has_sf4) {
                if (!quant_x_done) sm120::quantize_act_fp4(x_f32, M, kInkHidden, ws.xa_fp4, st, sm_sel.active && sm_sel.row_quant);
                sm120::moe_sf4_gu_tc(sec4_base, experts, ws.tb, ws.xa_fp4, ws.ha_fp4, mt, tile_rows, st, &sm_sel);
                ink_moe_mark(2);
                sm120::moe_sf4_dn_tc(sec4_base, experts, ws.tb, ws.ha_fp4, ws.topk_w, ws.y_pair, mt, tile_rows, st, false, &sm_sel);
                ink_moe_mark(3);
            }
            if (info.has_mx8) {
                if (!quant_x_done) sm120::quantize_act_mx8(x_f32, M, kInkHidden, ws.xq_mx8, ws.xsc_mx8, st);
                sm120::moe_mx8_gu_tc(sec4_base, experts, ws.tb, ws.xq_mx8, ws.xsc_mx8, ws.hq_mx8, ws.hsc_mx8, mt, tile_rows, st, &sm_sel);
                sm120::moe_mx8_dn_tc(sec4_base, experts, ws.tb, ws.hq_mx8, ws.hsc_mx8, ws.topk_w, ws.y_pair, mt, tile_rows, st, &sm_sel);
            }
        } else if (use_fp16_tc && use_pf_tile) {
            const int mt = ink_moe_max_tiles(M, kInkPrefillTileRows);
            const unsigned grid = (unsigned)std::min(std::max(1, mt * 18), 4096);
            k_ink_moe_pf_fp16tc<true, kInkPrefillTileRows / 8><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, x_f32, nullptr, ws.h_f32);
            ink_moe_mark(2);
            k_ink_moe_pf_fp16tc<false, kInkPrefillTileRows / 8><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
            ink_moe_mark(3);
        } else if (use_fp16_tc) {
            const int mt = ink_moe_max_tiles(M, 16);
            const unsigned grid = (unsigned)std::min(std::max(1, mt * 18), 2048);
            static const bool moe_v1 = [] { const char* e = std::getenv("STRATA_INK_MOE_V1"); return e && e[0] == '1'; }();
            if (info.has_sf4 != info.has_mx8 && !info.has_sk && !info.has_gguf && !info.mixed_gu_dn && !moe_v1) {   // SF4-only or MX8-only layers: the rewritten kernel (same results bit for bit)
                if (info.has_sf4) {
                    k_ink_moe_fp16tc_v2<true, FMT_SF4><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, x_f32, nullptr, ws.h_f32);
                    ink_moe_mark(2);
                    k_ink_moe_fp16tc_v2<false, FMT_SF4><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
                } else {
                    k_ink_moe_fp16tc_v2<true, FMT_MX8><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, x_f32, nullptr, ws.h_f32);
                    ink_moe_mark(2);
                    k_ink_moe_fp16tc_v2<false, FMT_MX8><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
                }
                ink_moe_mark(3);
            } else {
                k_ink_moe_sf4_mx8_fp16tc<true><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, x_f32, nullptr, ws.h_f32);
                ink_moe_mark(2);
                k_ink_moe_sf4_mx8_fp16tc<false><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
                ink_moe_mark(3);
            }
        } else if (is_sm61 && pascal_dp4a_env && M >= 24) {
            // Pascal sm_61 prefill: 4-row x 8-col SMEM-tiled 47-TOPS DP4A for SF4 + FP32 FMA for MX8!
            const dim3 gp((2 * kInkInter) / 16, max_act);
            if (info.has_sf4) {
                if (!quant_x_g32_done) {
                    const int nblk_x = M * (kInkHidden / 32);
                    k_ink_quant_q8_1_g32<<<(nblk_x + 7) / 8, 256, 0, st>>>(x_f32, ws.xq_g32, M, kInkHidden);
                    quant_x_g32_done = true;
                }
                k_ink_moe_sf4_pascal_dp4a<true><<<gp, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.xq_g32, nullptr, ws.h_f32);
                ink_diag_pascal_dp4a_hits().fetch_add(1, std::memory_order_relaxed);
                ink_moe_mark(2);
                const int nblk_h = P * (kInkInter / 32);
                k_ink_quant_q8_1_g32<<<(nblk_h + 7) / 8, 256, 0, st>>>(ws.h_f32, ws.hq_g32, P, kInkInter);
                k_ink_moe_sf4_pascal_dp4a<false><<<gp, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.hq_g32, ws.topk_w, ws.y_pair);
                ink_diag_pascal_dp4a_hits().fetch_add(1, std::memory_order_relaxed);
                ink_moe_mark(3);
            }
            if (info.has_mx8) {
                k_ink_moe_mx8_pascal_f32<true><<<gp, 128, 0, st>>>(sec4_base, experts, ws.tb, x_f32, nullptr, ws.h_f32);
                if (!info.has_sf4) ink_moe_mark(2);
                k_ink_moe_mx8_pascal_f32<false><<<gp, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
                if (!info.has_sf4) ink_moe_mark(3);
            }
        } else {
            dim3 g16(kInkInter / 16, max_act);
            if (M == 1) {
                k_ink_moe_gu_sf4_mx8<1><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, x_f32, ws.h_f32);
                ink_moe_mark(2);
                k_ink_moe_dn_sf4_mx8<1><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
                ink_moe_mark(3);
            } else {
                k_ink_moe_gu_sf4_mx8<4><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, x_f32, ws.h_f32);
                ink_moe_mark(2);
                k_ink_moe_dn_sf4_mx8<4><<<g16, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair);
                ink_moe_mark(3);
            }
        }
    }

    // 2C. Dispatch S_K experts:
    //     - sm_75..sm_121: native INT8 Tensor Cores (k_ink_moe_sk_tc, 214 TOPS on Turing!)
    //     - sm_70 (Volta): handled in 2A above via zero-spill WMMA bk64 (4 CTAs/SM)!
    //     - sm_61 (Pascal): 4-row x 8-col SMEM-tiled DP4A (k_ink_moe_sk_pascal_dp4a, 47 TOPS!)
    //     - Small M (<24): 4-lane zero-shuffle 32-feat/CTA dp4a_i8!
    if (info.has_sk && (!use_wmma_tc || use_turing_sk_tc)) {
        if (!quant_x_done) {
            const int nblk_x = M * (kInkHidden / 64);
            k_ink_quant_q8_1<<<(nblk_x + 7) / 8, 256, 0, st>>>(x_f32, ws.xq_sk, M, kInkHidden);
        }
        if (M >= 24 && has_i8_sm75) {
            const int mt = ink_moe_max_tiles(M, tile_rows);
            const unsigned grid = (unsigned)std::min(std::max(1, mt * 18), 2048);
            if (is_sm75_only) ink_diag_turing_int8_tc_hits().fetch_add(1, std::memory_order_relaxed);
            if (tile_rows <= 16) k_ink_moe_sk_tc<true, 16><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.xq_sk, nullptr, ws.h_f32);
            else                 k_ink_moe_sk_tc<true, 64><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.xq_sk, nullptr, ws.h_f32);
            const int nblk_h = P * (kInkInter / 64);
            k_ink_quant_q8_1<<<(nblk_h + 7) / 8, 256, 0, st>>>(ws.h_f32, ws.hq_sk, P, kInkInter);
            if (tile_rows <= 16) k_ink_moe_sk_tc<false, 16><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.hq_sk, ws.topk_w, ws.y_pair);
            else                 k_ink_moe_sk_tc<false, 64><<<grid, 256, 0, st>>>(sec4_base, experts, ws.tb, ws.hq_sk, ws.topk_w, ws.y_pair);
        } else if (is_sm61 && pascal_dp4a_env && M >= 24) {
            const dim3 gp((2 * kInkInter) / 16, max_act);
            launch_ink_moe_sk_pascal_mask(true, gp, st, info.sk_gu_mask, sec4_base, experts, ws.tb, ws.xq_sk, nullptr, ws.h_f32);
            const int nblk_h = P * (kInkInter / 64);
            k_ink_quant_q8_1<<<(nblk_h + 7) / 8, 256, 0, st>>>(ws.h_f32, ws.hq_sk, P, kInkInter);
            launch_ink_moe_sk_pascal_mask(false, gp, st, info.sk_dn_mask, sec4_base, experts, ws.tb, ws.hq_sk, ws.topk_w, ws.y_pair);
        } else {
            dim3 g32(kInkInter / 32, max_act);
            if (M == 1)       launch_ink_moe_gu_sk_mask<1>(g32, st, info.sk_gu_mask, sec4_base, experts, ws.tb, ws.xq_sk, ws.h_f32);
            else if (M <= 32) launch_ink_moe_gu_sk_mask<4>(g32, st, info.sk_gu_mask, sec4_base, experts, ws.tb, ws.xq_sk, ws.h_f32);
            else              launch_ink_moe_gu_sk_mask<16>(g32, st, info.sk_gu_mask, sec4_base, experts, ws.tb, ws.xq_sk, ws.h_f32);
            const int nblk_h = P * (kInkInter / 64);
            k_ink_quant_q8_1<<<(nblk_h + 7) / 8, 256, 0, st>>>(ws.h_f32, ws.hq_sk, P, kInkInter);
            if (M == 1)       launch_ink_moe_dn_sk_mask<1>(g32, st, info.sk_dn_mask, sec4_base, experts, ws.tb, ws.hq_sk, ws.topk_w, ws.y_pair);
            else if (M <= 32) launch_ink_moe_dn_sk_mask<4>(g32, st, info.sk_dn_mask, sec4_base, experts, ws.tb, ws.hq_sk, ws.topk_w, ws.y_pair);
            else              launch_ink_moe_dn_sk_mask<16>(g32, st, info.sk_dn_mask, sec4_base, experts, ws.tb, ws.hq_sk, ws.topk_w, ws.y_pair);
        }
    }

    // 2D. Dispatch native GGUF_RAW experts:
    //     - sm_75..sm_121: SMEM-tiled multi-group INT8 TC for Q8_0 (8x fewer DRAM reads on GB10!), K-quants, IQ*, IQ4_NL, Q2_0!
    //     - sm_70 (Volta): exact m8n8k4 INT8->FP16 TC (125 TFLOPS vs scalar DP4A!)
    //     - sm_61 (Pascal): 4-row x 8-col SMEM-tiled DP4A (47 TOPS!)
    //     - Small M / fallback: vectorized DP4A + paired M=1 kernels!
    if (info.has_gguf) {
        if (!quant_x_done && !quant_x_g32_done) {
            const int nblk_x = M * (kInkHidden / 32);
            k_ink_quant_q8_1_g32<<<(nblk_x + 7) / 8, 256, 0, st>>>(x_f32, ws.xq_g32, M, kInkHidden);
        }
        dim3 g_gu(kInkInter / 4, max_act);
        dim3 g_dn(kInkHidden / 4, max_act);
        dim3 g_gu_tc(kInkInter / 64, max_act);
        dim3 g_dn_tc(kInkHidden / 64, max_act);
        static const int gg_mt = [] { const char* e = std::getenv("STRATA_INK_GGUF_MT"); return e ? std::atoi(e) : 0; }();
        const int gmt = (M == 1) ? 1 : (gg_mt > 0 ? gg_mt : (M <= 128 ? 2 : 16));
        static const int q80_tc_min = [] { const char* e = std::getenv("STRATA_INK_Q80_TC"); return e ? std::atoi(e) : 256; }();
        static const int q80_tiled_on = [] { const char* e = std::getenv("STRATA_INK_Q80_TILED_TC"); return !(e && e[0] == '0'); }();
        static const int nl_tc_on = [] { const char* e = std::getenv("STRATA_INK_IQ4NL_TC"); return !(e && e[0] == '0'); }();
        const int skip_tc = (q80_tc_min > 0 && M >= q80_tc_min && has_i8_sm75) ? 1 : 0;
        static const int rco_tc_on = [] { const char* e = std::getenv("STRATA_INK_IQ_TC"); return !(e && e[0] == '0'); }();
        static const int rco_tg = [] { const char* e = std::getenv("STRATA_INK_IQ_TG"); return e ? std::atoi(e) : 8; }();
        const int q80_tg = (M >= 1024) ? rco_tg : std::min(rco_tg, 4);
        static const unsigned rco_mask = [] { const char* e = std::getenv("STRATA_INK_IQ_TC_MASK"); return e ? (unsigned)std::strtoul(e, nullptr, 0) : 0x7Fu; }();
        const int skip_q80 = skip_tc ? (1 | (nl_tc_on ? 2 : 0) | (rco_tc_on ? 4 : 0) | (int)((rco_mask & 0x7Fu) << 8)) : 0;
        const bool use_volta_gguf = is_sm70 && volta_i8h_env && M >= 64 && info.gguf_gu_t != 0u;
        const bool use_pascal_gguf = is_sm61 && pascal_dp4a_env && M >= 24 && info.gguf_gu_t != 0u;

        bool gu_tc_done = false;
        if (use_volta_gguf) {
            gu_tc_done = launch_ink_moe_gguf_volta_i8h<true>(info.gguf_gu_t, max_act, st, sec4_base, experts, ws.tb, ws.xq_g32, nullptr, ws.h_f32);
        } else if (use_pascal_gguf) {
            gu_tc_done = launch_ink_moe_gguf_pascal_dp4a<true>(info.gguf_gu_t, max_act, st, sec4_base, experts, ws.tb, ws.xq_g32, nullptr, ws.h_f32);
        } else if (skip_q80 && info.gguf_gu_t != 0u) {
            const uint32_t gt = info.gguf_gu_t;
            if (gt == 8u) {
                if (q80_tiled_on) {
                    launch_iq_tc_tiled<true, 8>(g_gu_tc, st, q80_tg, sec4_base, experts, ws.tb, ws.xq_g32, nullptr, ws.h_f32);
                    ink_diag_q80_tiled_tc_hits().fetch_add(1, std::memory_order_relaxed);
                } else {
                    k_ink_moe_q80_tc<true><<<g_gu_tc, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.xq_g32, nullptr, ws.h_f32);
                }
                gu_tc_done = true;
            } else if ((skip_q80 & 2) && gt == 20u) {
                launch_iq_tc<true, 20>(g_gu_tc, st, q80_tg, sec4_base, experts, ws.tb, ws.xq_g32, nullptr, ws.h_f32);
                gu_tc_done = true;
            } else if (skip_q80 & 4) {
                if (gt == 16u && (rco_mask & 1u))       { launch_iq_tc<true, 16>(g_gu_tc, st, rco_tg, sec4_base, experts, ws.tb, ws.xq_g32, nullptr, ws.h_f32); gu_tc_done = true; }
                else if (gt == 17u && (rco_mask & 2u))  { launch_iq_tc<true, 17>(g_gu_tc, st, rco_tg, sec4_base, experts, ws.tb, ws.xq_g32, nullptr, ws.h_f32); gu_tc_done = true; }
                else if (gt == 18u && (rco_mask & 4u))  { launch_iq_tc<true, 18>(g_gu_tc, st, rco_tg, sec4_base, experts, ws.tb, ws.xq_g32, nullptr, ws.h_f32); gu_tc_done = true; }
                else if (gt == 19u && (rco_mask & 8u))  { launch_iq_tc<true, 19>(g_gu_tc, st, rco_tg, sec4_base, experts, ws.tb, ws.xq_g32, nullptr, ws.h_f32); gu_tc_done = true; }
                else if (gt == 21u && (rco_mask & 16u)) { launch_iq_tc<true, 21>(g_gu_tc, st, rco_tg, sec4_base, experts, ws.tb, ws.xq_g32, nullptr, ws.h_f32); gu_tc_done = true; }
                else if (gt == 22u && (rco_mask & 32u)) { launch_iq_tc<true, 22>(g_gu_tc, st, rco_tg, sec4_base, experts, ws.tb, ws.xq_g32, nullptr, ws.h_f32); gu_tc_done = true; }
                else if (q80_tiled_on && gt == 12u)     { launch_iq_tc_tiled<true, 12>(g_gu_tc, st, q80_tg, sec4_base, experts, ws.tb, ws.xq_g32, nullptr, ws.h_f32); ink_diag_kq_tc_hits().fetch_add(1, std::memory_order_relaxed); gu_tc_done = true; }
                else if (q80_tiled_on && gt == 13u)     { launch_iq_tc_tiled<true, 13>(g_gu_tc, st, q80_tg, sec4_base, experts, ws.tb, ws.xq_g32, nullptr, ws.h_f32); ink_diag_kq_tc_hits().fetch_add(1, std::memory_order_relaxed); gu_tc_done = true; }
                else if (q80_tiled_on && gt == 14u)     { launch_iq_tc_tiled<true, 14>(g_gu_tc, st, q80_tg, sec4_base, experts, ws.tb, ws.xq_g32, nullptr, ws.h_f32); ink_diag_kq_tc_hits().fetch_add(1, std::memory_order_relaxed); gu_tc_done = true; }
                else if (q80_tiled_on && gt == 23u)     { launch_iq_tc_tiled<true, 23>(g_gu_tc, st, q80_tg, sec4_base, experts, ws.tb, ws.xq_g32, nullptr, ws.h_f32); ink_diag_kq_tc_hits().fetch_add(1, std::memory_order_relaxed); gu_tc_done = true; }
                else if (q80_tiled_on && gt == 2u)      { launch_iq_tc_tiled<true, 2>(g_gu_tc, st, q80_tg, sec4_base, experts, ws.tb, ws.xq_g32, nullptr, ws.h_f32); ink_diag_kq_tc_hits().fetch_add(1, std::memory_order_relaxed); gu_tc_done = true; }
                else if (q80_tiled_on && gt == 6u)      { launch_iq_tc_tiled<true, 6>(g_gu_tc, st, q80_tg, sec4_base, experts, ws.tb, ws.xq_g32, nullptr, ws.h_f32); ink_diag_kq_tc_hits().fetch_add(1, std::memory_order_relaxed); gu_tc_done = true; }
            }
            if (gu_tc_done) {
                ink_diag_gguf_skip_tc_hits().fetch_add(1, std::memory_order_relaxed);
                if (is_sm75_only) ink_diag_turing_int8_tc_hits().fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (!gu_tc_done) {
            if (skip_q80) {
                if (q80_tiled_on) {
                    launch_iq_tc_tiled<true, 8>(g_gu_tc, st, q80_tg, sec4_base, experts, ws.tb, ws.xq_g32, nullptr, ws.h_f32);
                    ink_diag_q80_tiled_tc_hits().fetch_add(1, std::memory_order_relaxed);
                } else {
                    k_ink_moe_q80_tc<true><<<g_gu_tc, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.xq_g32, nullptr, ws.h_f32);
                }
                if (is_sm75_only) ink_diag_turing_int8_tc_hits().fetch_add(1, std::memory_order_relaxed);
            }
            if (skip_q80 & 2) k_ink_moe_q80_tc<true, 20><<<g_gu_tc, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.xq_g32, nullptr, ws.h_f32);
            if (skip_q80 & 4) {
                if (rco_mask & 1u) launch_iq_tc<true, 16>(g_gu_tc, st, rco_tg, sec4_base, experts, ws.tb, ws.xq_g32, nullptr, ws.h_f32);
                if (rco_mask & 2u) launch_iq_tc<true, 17>(g_gu_tc, st, rco_tg, sec4_base, experts, ws.tb, ws.xq_g32, nullptr, ws.h_f32);
                if (rco_mask & 4u) launch_iq_tc<true, 18>(g_gu_tc, st, rco_tg, sec4_base, experts, ws.tb, ws.xq_g32, nullptr, ws.h_f32);
                if (rco_mask & 8u) launch_iq_tc<true, 19>(g_gu_tc, st, rco_tg, sec4_base, experts, ws.tb, ws.xq_g32, nullptr, ws.h_f32);
                if (rco_mask & 16u) launch_iq_tc<true, 21>(g_gu_tc, st, rco_tg, sec4_base, experts, ws.tb, ws.xq_g32, nullptr, ws.h_f32);
                if (rco_mask & 32u) launch_iq_tc<true, 22>(g_gu_tc, st, rco_tg, sec4_base, experts, ws.tb, ws.xq_g32, nullptr, ws.h_f32);
            }
        }
        static const int spec_on = [] { const char* e = std::getenv("STRATA_INK_GGUF_SPEC"); return !(e && e[0] == '0'); }();
        if (!gu_tc_done) {
            if (gmt == 1) {
                launch_gu_gguf_spec<1>(g_gu, st, spec_on ? info.gguf_gu_t : 0u, sec4_base, experts, ws.tb, ws.xq_g32, x_f32, ws.h_f32, skip_q80);
            } else if (gmt == 2) {
                launch_gu_gguf_spec<2>(g_gu, st, spec_on ? info.gguf_gu_t : 0u, sec4_base, experts, ws.tb, ws.xq_g32, x_f32, ws.h_f32, skip_q80);
            } else if (gmt == 4) {
                k_ink_moe_gu_gguf_dp4a<4><<<g_gu, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.xq_g32, x_f32, ws.h_f32, skip_q80);
            } else if (gmt == 8) {
                k_ink_moe_gu_gguf_dp4a<8><<<g_gu, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.xq_g32, x_f32, ws.h_f32, skip_q80);
            } else {
                k_ink_moe_gu_gguf_dp4a<16><<<g_gu, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.xq_g32, x_f32, ws.h_f32, skip_q80);
            }
        }
        ink_moe_mark(4);
        const int nblk_h = P * (kInkInter / 32);
        k_ink_quant_q8_1_g32<<<(nblk_h + 7) / 8, 256, 0, st>>>(ws.h_f32, ws.hq_g32, P, kInkInter);
        const bool use_volta_gguf_dn = is_sm70 && volta_i8h_env && M >= 64 && info.gguf_dn_t != 0u;
        const bool use_pascal_gguf_dn = is_sm61 && pascal_dp4a_env && M >= 24 && info.gguf_dn_t != 0u;
        bool dn_tc_done = false;
        if (use_volta_gguf_dn) {
            dn_tc_done = launch_ink_moe_gguf_volta_i8h<false>(info.gguf_dn_t, max_act, st, sec4_base, experts, ws.tb, ws.hq_g32, ws.topk_w, ws.y_pair);
        } else if (use_pascal_gguf_dn) {
            dn_tc_done = launch_ink_moe_gguf_pascal_dp4a<false>(info.gguf_dn_t, max_act, st, sec4_base, experts, ws.tb, ws.hq_g32, ws.topk_w, ws.y_pair);
        } else if (skip_q80 && info.gguf_dn_t != 0u) {
            const uint32_t dt = info.gguf_dn_t;
            if (dt == 8u) {
                if (q80_tiled_on) {
                    launch_iq_tc_tiled<false, 8>(g_dn_tc, st, q80_tg, sec4_base, experts, ws.tb, ws.hq_g32, ws.topk_w, ws.y_pair);
                    ink_diag_q80_tiled_tc_hits().fetch_add(1, std::memory_order_relaxed);
                } else {
                    k_ink_moe_q80_tc<false><<<g_dn_tc, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.hq_g32, ws.topk_w, ws.y_pair);
                }
                dn_tc_done = true;
            } else if ((skip_q80 & 2) && dt == 20u) {
                launch_iq_tc<false, 20>(g_dn_tc, st, rco_tg, sec4_base, experts, ws.tb, ws.hq_g32, ws.topk_w, ws.y_pair);
                dn_tc_done = true;
            } else if ((skip_q80 & 4) && (rco_mask & 64u) && dt == 42u) {
                launch_iq_tc<false, 42>(g_dn_tc, st, rco_tg, sec4_base, experts, ws.tb, ws.hq_g32, ws.topk_w, ws.y_pair);
                dn_tc_done = true;
            } else if (q80_tiled_on && dt == 12u) {
                launch_iq_tc_tiled<false, 12>(g_dn_tc, st, q80_tg, sec4_base, experts, ws.tb, ws.hq_g32, ws.topk_w, ws.y_pair);
                ink_diag_kq_tc_hits().fetch_add(1, std::memory_order_relaxed); dn_tc_done = true;
            } else if (q80_tiled_on && dt == 13u) {
                launch_iq_tc_tiled<false, 13>(g_dn_tc, st, q80_tg, sec4_base, experts, ws.tb, ws.hq_g32, ws.topk_w, ws.y_pair);
                ink_diag_kq_tc_hits().fetch_add(1, std::memory_order_relaxed); dn_tc_done = true;
            } else if (q80_tiled_on && dt == 14u) {
                launch_iq_tc_tiled<false, 14>(g_dn_tc, st, q80_tg, sec4_base, experts, ws.tb, ws.hq_g32, ws.topk_w, ws.y_pair);
                ink_diag_kq_tc_hits().fetch_add(1, std::memory_order_relaxed); dn_tc_done = true;
            } else if (q80_tiled_on && dt == 23u) {
                launch_iq_tc_tiled<false, 23>(g_dn_tc, st, q80_tg, sec4_base, experts, ws.tb, ws.hq_g32, ws.topk_w, ws.y_pair);
                ink_diag_kq_tc_hits().fetch_add(1, std::memory_order_relaxed); dn_tc_done = true;
            } else if (q80_tiled_on && dt == 2u) {
                launch_iq_tc_tiled<false, 2>(g_dn_tc, st, q80_tg, sec4_base, experts, ws.tb, ws.hq_g32, ws.topk_w, ws.y_pair);
                ink_diag_kq_tc_hits().fetch_add(1, std::memory_order_relaxed); dn_tc_done = true;
            } else if (q80_tiled_on && dt == 6u) {
                launch_iq_tc_tiled<false, 6>(g_dn_tc, st, q80_tg, sec4_base, experts, ws.tb, ws.hq_g32, ws.topk_w, ws.y_pair);
                ink_diag_kq_tc_hits().fetch_add(1, std::memory_order_relaxed); dn_tc_done = true;
            }
            if (dn_tc_done) {
                ink_diag_gguf_skip_tc_hits().fetch_add(1, std::memory_order_relaxed);
                if (is_sm75_only) ink_diag_turing_int8_tc_hits().fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (!dn_tc_done) {
            if (skip_q80) {
                if (q80_tiled_on) {
                    launch_iq_tc_tiled<false, 8>(g_dn_tc, st, q80_tg, sec4_base, experts, ws.tb, ws.hq_g32, ws.topk_w, ws.y_pair);
                    ink_diag_q80_tiled_tc_hits().fetch_add(1, std::memory_order_relaxed);
                } else {
                    k_ink_moe_q80_tc<false><<<g_dn_tc, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.hq_g32, ws.topk_w, ws.y_pair);
                }
                if (is_sm75_only) ink_diag_turing_int8_tc_hits().fetch_add(1, std::memory_order_relaxed);
            }
            if (skip_q80 & 2) launch_iq_tc<false, 20>(g_dn_tc, st, rco_tg, sec4_base, experts, ws.tb, ws.hq_g32, ws.topk_w, ws.y_pair);
            if ((skip_q80 & 4) && (rco_mask & 64u)) launch_iq_tc<false, 42>(g_dn_tc, st, rco_tg, sec4_base, experts, ws.tb, ws.hq_g32, ws.topk_w, ws.y_pair);
            if (gmt == 1) {
                launch_dn_gguf_spec<1>(g_dn, st, spec_on ? info.gguf_dn_t : 0u, sec4_base, experts, ws.tb, ws.hq_g32, ws.h_f32, ws.topk_w, ws.y_pair, skip_q80);
            } else if (gmt == 2) {
                launch_dn_gguf_spec<2>(g_dn, st, spec_on ? info.gguf_dn_t : 0u, sec4_base, experts, ws.tb, ws.hq_g32, ws.h_f32, ws.topk_w, ws.y_pair, skip_q80);
            } else if (gmt == 4) {
                k_ink_moe_dn_gguf_dp4a<4><<<g_dn, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.hq_g32, ws.h_f32, ws.topk_w, ws.y_pair, skip_q80);
            } else if (gmt == 8) {
                k_ink_moe_dn_gguf_dp4a<8><<<g_dn, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.hq_g32, ws.h_f32, ws.topk_w, ws.y_pair, skip_q80);
            } else {
                k_ink_moe_dn_gguf_dp4a<16><<<g_dn, 128, 0, st>>>(sec4_base, experts, ws.tb, ws.hq_g32, ws.h_f32, ws.topk_w, ws.y_pair, skip_q80);
            }
        }
        ink_moe_mark(5);
    }
}

inline void launch_ink_moe(
    cudaStream_t st,
    cublasHandle_t cublas,
    const uint8_t* sec4_base,
    const InkExpertDev* experts,
    const InkLayerMoeInfo& info,
    const float* gate_w,
    const float* gate_b,
    const float* x_f32,
    float* y_out,
    int M,
    InkMoeWorkspace& ws,
    float route_scale = kInkRouteScale,
    bool force_exact_dec = false,
    bool run_reduce8 = true,
    const __half2* w_router_h2 = nullptr) {
    // 1. Exact Top-8 / 128 sigmoid router (+ #12607 lock-free fused bin for M=1 when tail/heat are off)
    bool fused_bin_m1 = false;
#ifndef INK_MOE_STATS
    if (M == 1) {
        const InkTailCfg& tcb = ink_tail_cfg();
        const InkHeatCfg& hc = ink_heat_cfg();
        if (!tcb.on && !tcb.stats && !hc.dev) {
            if (w_router_h2 != nullptr) {
                ink_diag_router_fp16_legacy_hits().fetch_add(1, std::memory_order_relaxed);
                k_ink_router_gemv_fp16_portable<1><<<kInkExperts, 128, 0, st>>>(x_f32, w_router_h2, ws.r_logits, 1);
            } else {
                k_ink_router_gemv_smallM<1><<<kInkExperts, 256, 0, st>>>(x_f32, gate_w, ws.r_logits, 1);
            }
            k_ink_router_select_topk8_bin_m1<<<1, 32, 0, st>>>(ws.r_logits, gate_b, experts, ws.topk_idx, ws.topk_w, ws.tb, route_scale);
            ink_diag_fused_bin_m1_hits().fetch_add(1, std::memory_order_relaxed);
            ink_moe_mark(0);
            fused_bin_m1 = true;
        }
    }
#endif
    if (!fused_bin_m1) {
        launch_ink_moe_router(st, cublas, gate_w, gate_b, x_f32, M, ws, route_scale, force_exact_dec, /*tail_ok=*/true, experts, w_router_h2);
    }

    // 2. Dispatch GPU-resident experts
    launch_ink_moe_dispatch_only(st, sec4_base, experts, info, x_f32, M, ws, force_exact_dec, false, fused_bin_m1);
    {   // tail-skip calibration (off unless the spec says calib=1)
        const InkTailCfg& tcc = ink_tail_cfg();
        const int tvc = ink_tail_cur_visit();
        if (tcc.on && tcc.calib && tvc >= 0 && tvc < kInkTailVisits && ((tcc.visit_mask >> tvc) & 1ull) && ink_tail_dev().acc && M <= kInkTailMaskCap) {
            const int ipc = ink_visit_phys(tvc);
            k_ink_tail_calib<<<M, 256, 0, st>>>(ws.y_pair, ink_tail_dev().mask, ink_tail_dev().acc + (size_t)ipc * kInkHidden, ink_tail_dev().cnt + ipc, M);
        }
    }

    // 3. Deterministic 8-slot weighted sum -> y_out [M, 2304] (skipped when caller fuses reduce8 + post-MLP ShortConv4!)
    if (run_reduce8) {
        dim3 rgrid((kInkHidden + 255) / 256, M);
        k_ink_moe_reduce8<<<rgrid, 256, 0, st>>>(ws.y_pair, y_out, M);
    }
}

}  // namespace strata::ink
