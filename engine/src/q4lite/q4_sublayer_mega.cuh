// src/q4lite/q4_sublayer_mega.cuh - PR 3.4: Mirage-style 2-Sublayer Static PDL Megakernels
//
// Clean-room CUDA (sm_89 / sm_90 / sm_100 / sm_120, safely guarded for older SMs, sm_121, and HIP)
// 2-sublayer persistent static megakernels for Qwen4-35B-A3B decode & small verify batches (M = 1..8):
//   1. k_q4_attn_or_gdn_sublayer<IS_QSA, BF16_STATE, M_MAX>:
//      - GDN layers: CTAs 0..31 prefetch [128, 128] recurrent state S_h (BF16 in fast mode, FP32 in
//        exact mode) into registers BEFORE polling 0xFFFFFFFF sentinel-armed inputs; immediate
//        self-rearming to 0xFFFFFFFF for zero-memset CUDA Graph replay; in-register conv1d + SiLU +
//        L2 norm + register butterfly delta scan + gated RMSNorm; signals done_cnt BEFORE S_h
//        writeback; fused hc_post_mix + next_hc_pre epilogue + Hopper/Blackwell PDL + L2 prefetch.
//      - QSA layers: sentinel-polled or direct y_sub -> fused hc_post_mix + next_hc_pre epilogue +
//        PDL trigger + L2 prefetch of upcoming MoE router & shared expert weights.
//   2. k_q4_moe_hc_sublayer<M_MAX>:
//      - PDL-waited entry -> fused moe_merge (routed + folded shared expert) + hc_post_mix +
//        next_layer_hc_pre (per-stream RMSNorm + FWHT128 ready in L2) + PDL trigger + L2 prefetch.
//
// Switch contract (AGENT-RULES-GPU.md §§1-2):
//   - Unset env: OFF (0.2.29 byte-identical).
//   - STRATA_Q4_SUBLAYER_MEGA=1 (or STRATA_Q4_ARCH=1 / STRATA_Q4_ARCH_EXACT=1): ON on sm_89/90/100/120.
//   - Exact mode (STRATA_EXACT=1 / STRATA_Q4_ARCH_EXACT=1 / STRATA_Q4_SUBLAYER_MEGA_EXACT=1):
//     keeps FP32 GDN recurrent state (BF16_STATE=false) and exact FP32 rounding.
#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cmath>

#include "ling32_dev.cuh"
#include "strata/kernels/gdn_pairing.hpp"

#if !defined(STRATA_USE_HIP) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 890)
#define STRATA_MEGA_SM89 1
#else
#define STRATA_MEGA_SM89 0
#endif

#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define STRATA_MEGA_PDL 1
#else
#define STRATA_MEGA_PDL 0
#endif

namespace strata::q4lite::gpu {

// ---- Switch & per-device guard helpers ----
inline bool mega_env_truthy(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] && v[0] != '0' && v[0] != 'f' && v[0] != 'F' && v[0] != 'n' && v[0] != 'N';
}

inline bool q4_sublayer_mega_exact() {
    return mega_env_truthy("STRATA_EXACT") || mega_env_truthy("STRATA_Q4_ARCH_EXACT") ||
           mega_env_truthy("STRATA_Q4_SUBLAYER_MEGA_EXACT");
}

inline bool q4_sublayer_mega_device_ok(int dev, int* out_sm_count = nullptr, bool* out_pdl = nullptr) {
#if defined(STRATA_USE_HIP)
    (void)dev;
    if (out_sm_count) *out_sm_count = 0;
    if (out_pdl) *out_pdl = false;
    return false;
#else
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
    }
    if (dev < 0 || dev >= 64) return false;
    static int cached_ok[64] = {};   // 0 unknown, 1 yes, 2 no
    static int cached_sm[64] = {};
    static bool cached_pdl[64] = {};
    if (cached_ok[dev] == 0) {
        cudaDeviceProp dp{};
        if (cudaGetDeviceProperties(&dp, dev) == cudaSuccess) {
            const bool sm_ok = (dp.major == 8 && dp.minor == 9) ||
                               (dp.major == 9 && dp.minor == 0) ||
                               (dp.major == 10 && dp.minor == 0) ||
                               (dp.major == 12 && dp.minor == 0);
            cached_ok[dev] = sm_ok ? 1 : 2;
            cached_sm[dev] = dp.multiProcessorCount;
            cached_pdl[dev] = (dp.major >= 9);
        } else {
            cudaGetLastError();
            cached_ok[dev] = 2;
        }
    }
    if (out_sm_count) *out_sm_count = cached_sm[dev];
    if (out_pdl) *out_pdl = cached_pdl[dev];
    return cached_ok[dev] == 1;
#endif
}

inline bool q4_sublayer_mega_enabled(int dev = -1) {
#if defined(STRATA_USE_HIP)
    (void)dev;
    return false;
#else
    const char* v = std::getenv("STRATA_Q4_SUBLAYER_MEGA");
    bool req = false;
    if (v && v[0]) req = mega_env_truthy("STRATA_Q4_SUBLAYER_MEGA");
    else req = mega_env_truthy("STRATA_Q4_ARCH") || mega_env_truthy("STRATA_Q4_ARCH_EXACT");
    if (!req) return false;
    return q4_sublayer_mega_device_ok(dev);
#endif
}

// ---- Low-level CUDA PTX primitives (guarded cleanly for non-sm89 / HIP) ----
__device__ __forceinline__ uint16_t mega_f32_to_bf16(float x) {
    const uint32_t bits = __float_as_uint(x);
    const uint32_t lsb = (bits >> 16) & 1u;
    return static_cast<uint16_t>((bits + 0x7fffu + lsb) >> 16);
}

__device__ __forceinline__ float mega_bf16_to_f32(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

__device__ __forceinline__ float mega_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float mega_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ uint32_t mega_sanitize_sentinel(uint32_t v) {
    return (v == 0xFFFFFFFFu) ? 0x7FC00000u : v;
}

__device__ __forceinline__ void mega_pdl_wait() {
#if STRATA_MEGA_PDL
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void mega_pdl_trigger() {
#if STRATA_MEGA_PDL
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void mega_prefetch_l2(const void* addr) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(addr));
#else
    (void)addr;
#endif
}

__device__ __forceinline__ uint4 mega_ld_relaxed_v4(const uint4* ptr) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 r;
    asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr)
                 : "memory");
    return r;
#else
    const volatile uint32_t* p = reinterpret_cast<const volatile uint32_t*>(ptr);
    return make_uint4(p[0], p[1], p[2], p[3]);
#endif
}

__device__ __forceinline__ void mega_st_release_v4(uint4* ptr, uint4 v) {
    v.x = mega_sanitize_sentinel(v.x);
    v.y = mega_sanitize_sentinel(v.y);
    v.z = mega_sanitize_sentinel(v.z);
    v.w = mega_sanitize_sentinel(v.w);
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.release.gpu.global.v4.u32 [%0], {%1,%2,%3,%4};\n"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
#else
    __threadfence();
    *ptr = v;
#endif
}

__device__ __forceinline__ void mega_st_relaxed_v4(uint4* ptr, uint4 v) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.relaxed.gpu.global.v4.u32 [%0], {%1,%2,%3,%4};\n"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
#else
    *ptr = v;
#endif
}

// Poll 16-byte sentinel-armed slot until producer writes non-0xFFFFFFFF values, then immediately
// self-rearm 0xFFFFFFFF so the next CUDA Graph replay needs zero cudaMemset!
__device__ __forceinline__ uint4 mega_poll_and_rearm_v4(uint4* ptr) {
    uint4 v;
    for (;;) {
        v = mega_ld_relaxed_v4(ptr);
        if (v.x != 0xFFFFFFFFu && v.y != 0xFFFFFFFFu && v.z != 0xFFFFFFFFu && v.w != 0xFFFFFFFFu) break;
    }
    mega_st_relaxed_v4(ptr, make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu));
    return v;
}

__device__ __forceinline__ float mega_block_sum_256(float v, float* sh8) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    const int w = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) sh8[w] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += sh8[i];
    __syncthreads();
    return s;
}

// ---- Sublayer Kernel A Parameters ----
struct Q4AttnGdnSublayerParams {
    // Common batch / geometry
    int M = 1;                  // batch/verify tokens (1..8)
    int D = 2048;               // hidden dim
    int hc = 4;                 // hyper-connection streams
    float eps = 1e-6f;

    // GDN recurrence inputs & state (used when IS_QSA == false && run_gdn_core == true)
    bool run_gdn_core = false;
    int hk = 16, hv = 32, S = 128;
    const float* qkv = nullptr;        // [M, conv_dim] (8192)
    const float* z = nullptr;          // [M, val_dim]  (4096)
    const float* a = nullptr;          // [M, hv]       (32)
    const float* b = nullptr;          // [M, hv]       (32)
    const float* conv_w = nullptr;     // [conv_dim, 4]
    const float* ssm_a = nullptr;      // [hv]
    const float* dt_bias = nullptr;    // [hv]
    const float* norm_w = nullptr;     // [S]
    float* hist = nullptr;             // [conv_dim, 3] input conv history (updated in-place when hist_out == nullptr)
    float* hist_out = nullptr;         // optional separate [conv_dim, 3] output conv history (zero cross-CTA race)
    float* state_f32 = nullptr;        // [S, hv, S] FP32 (exact mode)
    uint16_t* state_bf16 = nullptr;    // [S, hv, S] BF16 (fast mode)
    float* y_gdn = nullptr;            // [M, val_dim] gated RMSNorm output
    bool write_state = true;           // false during speculative verify

    // 0xFFFFFFFF self-rearming sentinel buffer (optional; when non-null, consumers poll & rearm)
    uint4* sentinel_qkv = nullptr;     // armed with 0xFFFFFFFF before first graph launch
    int* done_cnt = nullptr;           // [1] device counter signaled BEFORE S_h HBM writeback

    // Fused hc_post_mix + next_hc_pre epilogue (when run_hc_epilogue == true)
    bool run_hc_epilogue = false;
    const float* y_sub = nullptr;      // [M, D] sublayer output to inject into h
    const float* raw_prev = nullptr;   // [M, hc] inject weights from current sublayer's hc_pre
    float* h = nullptr;                // [M, hc * D] 4-stream residual state (updated in-place!)
    const float* next_hc_norm = nullptr; // [hc * D] next sublayer's hc_norm weight (optional)
    float* next_hn = nullptr;          // [M, hc * D] next sublayer's RMSNormed streams
    float* next_rot = nullptr;         // [M, hc * D] next sublayer's FWHT128(next_hn) ready in L2

    // Opportunistic L2 prefetch pointers for upcoming MoE sublayer (router / shared expert)
    const void* prefetch_ptr0 = nullptr;
    const void* prefetch_ptr1 = nullptr;
    size_t prefetch_bytes0 = 0;
    size_t prefetch_bytes1 = 0;
};

// ---- Sublayer Kernel B Parameters ----
struct Q4MoeHcSublayerParams {
    int M = 1;
    int D = 2048;
    int hc = 4;
    int top_k = 8;
    float eps = 1e-6f;

    // Fused moe_merge (routed + folded shared expert) + hc_post_mix
    const float* ye = nullptr;         // [M, top_k, D] routed expert outputs
    const float* rw = nullptr;         // [M, top_k] router weights
    const float* sh_y = nullptr;       // [M, D] shared expert output
    const float* sg = nullptr;         // [M] shared expert gate logit
    const float* raw_moe = nullptr;    // [M, hc] inject weights for MoE sublayer
    float* h = nullptr;                // [M, hc * D] 4-stream residual state (updated in-place!)
    float* y_out = nullptr;            // [M, D] optional merged MoE output

    // Fused next_layer_hc_pre (RMSNorm + FWHT128 ready in L2 for next layer's Sublayer A)
    bool run_next_hc_pre = false;
    const float* next_hc_norm = nullptr; // [hc * D]
    float* next_hn = nullptr;            // [M, hc * D]
    float* next_rot = nullptr;           // [M, hc * D]

    // Opportunistic L2 prefetch pointers for next layer's Sublayer A weights
    const void* prefetch_ptr0 = nullptr;
    const void* prefetch_ptr1 = nullptr;
    size_t prefetch_bytes0 = 0;
    size_t prefetch_bytes1 = 0;
};

// =================================================================================================
// Sublayer Kernel A: k_q4_attn_or_gdn_sublayer<IS_QSA, BF16_STATE, M_MAX>
// =================================================================================================
template <bool IS_QSA, bool BF16_STATE, int M_MAX = 8>
__global__ void __launch_bounds__(256)
k_q4_attn_or_gdn_sublayer(Q4AttnGdnSublayerParams P) {
    mega_pdl_wait();
    const int bid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // ---- Stage 1 & 2: GDN Core (CTAs 0..31 = 1 CTA per value head hv=0..31) ----
    if constexpr (!IS_QSA) {
        if (P.run_gdn_core && bid < P.hv) {
            constexpr int kS = 128;
            constexpr int kRpg = 64;   // 64 rows/thread -> 2 halves per column, 16 cols/warp, 8 warps = 128 cols!
            const int head = bid;
            const int col = warp * 16 + (lane & 15);
            const int half = lane >> 4;   // 0 = rows 0..63, 1 = rows 64..127
            const int r0 = half * kRpg;
            const int qh = STRATA_GDN_QH(head, P.hk, P.hv);
            const int qk = kS * P.hk;
            const int C = 2 * qk + kS * P.hv;
            const int val_dim = kS * P.hv;
            const float inv_sqrt_s = rsqrtf(static_cast<float>(kS));
            const size_t row_stride = static_cast<size_t>(P.hv) * kS;

            // (A) STATE PREFETCH FIRST: load entire [128, 128] head state into 64 FP32 regs/thread
            //     BEFORE polling sentinel_qkv so state load hides behind producer latency!
            float s[kRpg];
            if constexpr (BF16_STATE) {
                const uint16_t* base = P.state_bf16 + (static_cast<size_t>(r0) * P.hv + head) * kS + col;
#pragma unroll
                for (int r = 0; r < kRpg; ++r) s[r] = mega_bf16_to_f32(__ldg(base + static_cast<size_t>(r) * row_stride));
            } else {
                const float* base = P.state_f32 + (static_cast<size_t>(r0) * P.hv + head) * kS + col;
#pragma unroll
                for (int r = 0; r < kRpg; ++r) s[r] = __ldg(base + static_cast<size_t>(r) * row_stride);
            }

            // (B) 0xFFFFFFFF SENTINEL POLL + IMMEDIATE SELF-REARM (if armed producer buffer is supplied)
            if (P.sentinel_qkv != nullptr) {
                if (tid == 0) (void)mega_poll_and_rearm_v4(P.sentinel_qkv + head);
                __syncthreads();
            }

            // (C) In-register Conv1d (k=4) + SiLU + L2 Norm + Register Butterfly Delta Scan + Gated RMSNorm
            __shared__ float sq[kS];
            __shared__ float sk[kS];
            __shared__ float sh_red[8];
            __shared__ float s_g, s_beta;

            const int n_tok = P.M < M_MAX ? P.M : M_MAX;
            for (int t = 0; t < n_tok; ++t) {
                const float* qkv_t = P.qkv + static_cast<size_t>(t) * C;

                // Helper to evaluate causal conv1d + silu at channel ch for token t
                auto conv_silu = [&](int ch) -> float {
                    float x0, x1, x2, x3;
                    x3 = qkv_t[ch];
                    x2 = (t >= 1) ? P.qkv[static_cast<size_t>(t - 1) * C + ch] : P.hist[static_cast<size_t>(ch) * 3 + 2];
                    x1 = (t >= 2) ? P.qkv[static_cast<size_t>(t - 2) * C + ch]
                                  : P.hist[static_cast<size_t>(ch) * 3 + (1 + t)];
                    x0 = (t >= 3) ? P.qkv[static_cast<size_t>(t - 3) * C + ch]
                                  : P.hist[static_cast<size_t>(ch) * 3 + t];
                    const float* w = P.conv_w + static_cast<size_t>(ch) * 4;
                    const float sum = x0 * w[0] + x1 * w[1] + x2 * w[2] + x3 * w[3];
                    return mega_silu(sum);
                };

                // Threads 0..127 compute q (with L2 norm); threads 128..255 compute k (with L2 norm)
                float q_or_k = 0.0f;
                if (tid < kS) {
                    q_or_k = conv_silu(qh * kS + tid);
                } else {
                    q_or_k = conv_silu(qk + qh * kS + (tid - kS));
                }
                // L2 norm independently for q (warps 0..3) and k (warps 4..7)
                float sq_val = q_or_k * q_or_k;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) sq_val += __shfl_xor_sync(0xFFFFFFFFu, sq_val, off);
                if (lane == 0) sh_red[warp] = sq_val;
                __syncthreads();
                if (tid < kS) {
                    const float ss = (sh_red[0] + sh_red[1]) + (sh_red[2] + sh_red[3]);
                    sq[tid] = q_or_k * rsqrtf(ss + P.eps);
                } else {
                    const float ss = (sh_red[4] + sh_red[5]) + (sh_red[6] + sh_red[7]);
                    sk[tid - kS] = q_or_k * rsqrtf(ss + P.eps);
                }
                if (tid == 0) {
                    const float av = P.a[static_cast<size_t>(t) * P.hv + head] + P.dt_bias[head];
                    const float sp = av > 20.0f ? av : log1pf(expf(av));
                    s_g = expf(sp * P.ssm_a[head]);
                    s_beta = mega_sigmoid(P.b[static_cast<size_t>(t) * P.hv + head]);
                }
                __syncthreads();

                // Value channel for this thread's column
                const float v_col = conv_silu(2 * qk + head * kS + col);
                const float g = s_g;
                const float beta = s_beta;

                // Register butterfly delta scan (ZERO __syncthreads()!)
                float kv_part = 0.0f;
#pragma unroll
                for (int r = 0; r < kRpg; ++r) kv_part = fmaf(s[r], sk[r0 + r], kv_part);
                const float kv_col = kv_part + __shfl_xor_sync(0xFFFFFFFFu, kv_part, 16);
                const float delta = (v_col - g * kv_col) * beta;

                float o_part = 0.0f;
#pragma unroll
                for (int r = 0; r < kRpg; ++r) {
                    const float ns = fmaf(g, s[r], sk[r0 + r] * delta);
                    s[r] = ns;
                    o_part = fmaf(ns, sq[r0 + r], o_part);
                }
                const float o_col = (o_part + __shfl_xor_sync(0xFFFFFFFFu, o_part, 16)) * inv_sqrt_s;

                // Gated RMSNorm across the 128 columns of this value head
                float osq = (half == 0) ? (o_col * o_col) : 0.0f;
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) osq += __shfl_xor_sync(0xFFFFFFFFu, osq, off);
                if (lane == 0) sh_red[warp] = osq;
                __syncthreads();
                if (half == 0) {
                    float tot_sq = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) tot_sq += sh_red[w];
                    const float rstd = rsqrtf(tot_sq * (1.0f / static_cast<float>(kS)) + P.eps);
                    const float zv = P.z[static_cast<size_t>(t) * val_dim + head * kS + col];
                    P.y_gdn[static_cast<size_t>(t) * val_dim + head * kS + col] =
                        o_col * rstd * P.norm_w[col] * mega_sigmoid(zv);
                }
                __syncthreads();
            }

            // (D) SIGNAL done_cnt BEFORE STATE WRITEBACK so out_proj starts immediately!
            if (P.done_cnt != nullptr) {
                __threadfence();
                if (tid == 0) atomicAdd(P.done_cnt, 1);
            }
            // Trigger dependent kernel early if no HC epilogue follows in this grid
            if (!P.run_hc_epilogue) {
                __syncthreads();
                if (tid == 0) mega_pdl_trigger();
            }

            // (E) Write updated recurrent state S_h (BF16 in fast mode, FP32 in exact mode) & conv hist
            if (P.write_state) {
                if constexpr (BF16_STATE) {
                    uint16_t* base = P.state_bf16 + (static_cast<size_t>(r0) * P.hv + head) * kS + col;
#pragma unroll
                    for (int r = 0; r < kRpg; ++r) base[static_cast<size_t>(r) * row_stride] = mega_f32_to_bf16(s[r]);
                } else {
                    float* base = P.state_f32 + (static_cast<size_t>(r0) * P.hv + head) * kS + col;
#pragma unroll
                    for (int r = 0; r < kRpg; ++r) base[static_cast<size_t>(r) * row_stride] = s[r];
                }
                // Update V conv history for this head (private) and Q/K conv history by even heads (after sibling reads finish)
                float* h_dst = P.hist_out ? P.hist_out : P.hist;
                auto update_hist_ch = [&](int ch) {
                    float nh[3];
#pragma unroll
                    for (int j = 0; j < 3; ++j) {
                        const int idx = n_tok + j;
                        nh[j] = (idx < 3) ? P.hist[static_cast<size_t>(ch) * 3 + idx]
                                          : P.qkv[static_cast<size_t>(idx - 3) * C + ch];
                    }
                    h_dst[static_cast<size_t>(ch) * 3 + 0] = nh[0];
                    h_dst[static_cast<size_t>(ch) * 3 + 1] = nh[1];
                    h_dst[static_cast<size_t>(ch) * 3 + 2] = nh[2];
                };
                if (half == 0) {
                    update_hist_ch(2 * qk + head * kS + col);
                    if ((head & 1) == 0) {
                        if (P.hist_out == nullptr && P.done_cnt != nullptr) {
                            // Ensure sibling head (head + 1) has finished reading shared Q/K hist before in-place overwrite
                            const volatile int* dc = P.done_cnt;
                            while (*dc < P.hv) {}
                        }
                        update_hist_ch(qh * kS + col);
                        update_hist_ch(qk + qh * kS + col);
                    }
                }
            }
            return;
        }
    }

    // ---- Stage 3: Fused hc_post_mix + next_hc_pre Epilogue + PDL + L2 Prefetch ----
    if (P.run_hc_epilogue && P.y_sub != nullptr && P.raw_prev != nullptr && P.h != nullptr) {
        const int ep_bid = (!IS_QSA && P.run_gdn_core) ? (bid - P.hv) : bid;
        const int ep_tasks = P.M * P.hc;
        if (ep_bid >= 0 && ep_bid < ep_tasks) {
            __shared__ float sh8[8];
            const int m = ep_bid / P.hc;
            const int c = ep_bid % P.hc;
            const float wgt = 2.0f * mega_sigmoid(P.raw_prev[m * P.hc + c] / static_cast<float>(P.hc));
            const size_t h_base = (static_cast<size_t>(m) * P.hc + c) * P.D;
            const size_t y_base = static_cast<size_t>(m) * P.D;
            const size_t w_base = static_cast<size_t>(c) * P.D;

            // 1. Fuse hc_post_mix (h += wgt * y_sub) with squared-norm accumulation for next_hc_pre!
            float ss = 0.0f;
            for (int d = tid; d < P.D; d += 256) {
                const float hv = P.h[h_base + d] + P.y_sub[y_base + d] * wgt;
                P.h[h_base + d] = hv;
                ss = fmaf(hv, hv, ss);
            }

            // 2. Fused next_hc_pre: per-stream RMSNorm -> FWHT128 -> next_rot warm in L2!
            if (P.next_hc_norm != nullptr && P.next_hn != nullptr) {
                ss = mega_block_sum_256(ss, sh8);
                const float rstd = rsqrtf(ss / static_cast<float>(P.D) + P.eps);
                if (P.next_rot != nullptr && (P.D & 127) == 0) {
                    // 8 warps process 128-element FWHT blocks (1 warp = 32 lanes x 4 floats = 128!)
                    const int n_blk128 = P.D >> 7;
                    for (int blk = warp; blk < n_blk128; blk += 8) {
                        const int off = blk * 128 + lane * 4;
                        const float4 h4 = *reinterpret_cast<const float4*>(P.h + h_base + off);
                        const float4 w4 = *reinterpret_cast<const float4*>(P.next_hc_norm + w_base + off);
                        float v[4] = {
                            h4.x * rstd * (1.0f + w4.x),
                            h4.y * rstd * (1.0f + w4.y),
                            h4.z * rstd * (1.0f + w4.z),
                            h4.w * rstd * (1.0f + w4.w)
                        };
                        *reinterpret_cast<float4*>(P.next_hn + h_base + off) = make_float4(v[0], v[1], v[2], v[3]);
                        strata::ling32::gpu::dev::fwht128_warp(v, lane);
                        *reinterpret_cast<float4*>(P.next_rot + h_base + off) = make_float4(v[0], v[1], v[2], v[3]);
                    }
                } else {
                    for (int d = tid; d < P.D; d += 256) {
                        P.next_hn[h_base + d] = P.h[h_base + d] * rstd * (1.0f + P.next_hc_norm[w_base + d]);
                    }
                }
            }
            __syncthreads();
            if (tid == 0) mega_pdl_trigger();
            return;
        }
    }

    // ---- Stage 4: Early-finishing idle CTAs issue opportunistic L2 prefetch for upcoming sublayer ----
    if (tid == 0) mega_pdl_trigger();
    if (P.prefetch_ptr0 != nullptr && P.prefetch_bytes0 > 0) {
        const size_t n_lines = P.prefetch_bytes0 >> 7;   // 128-byte L2 cache lines
        const size_t stride = static_cast<size_t>(gridDim.x) * 256;
        const uint8_t* base = static_cast<const uint8_t*>(P.prefetch_ptr0);
        for (size_t i = static_cast<size_t>(bid) * 256 + tid; i < n_lines; i += stride) {
            mega_prefetch_l2(base + (i << 7));
        }
    }
    if (P.prefetch_ptr1 != nullptr && P.prefetch_bytes1 > 0) {
        const size_t n_lines = P.prefetch_bytes1 >> 7;
        const size_t stride = static_cast<size_t>(gridDim.x) * 256;
        const uint8_t* base = static_cast<const uint8_t*>(P.prefetch_ptr1);
        for (size_t i = static_cast<size_t>(bid) * 256 + tid; i < n_lines; i += stride) {
            mega_prefetch_l2(base + (i << 7));
        }
    }
}

// =================================================================================================
// Sublayer Kernel B: k_q4_moe_hc_sublayer<M_MAX>
// Fuses moe_merge (routed + folded shared expert) + hc_post_mix + next_layer_hc_pre (RMSNorm + FWHT128)
// + Hopper/Blackwell PDL trigger + L2 prefetch of Layer l+1 weights!
// =================================================================================================
template <int M_MAX = 8>
__global__ void __launch_bounds__(256)
k_q4_moe_hc_sublayer(Q4MoeHcSublayerParams P) {
    mega_pdl_wait();
    const int bid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int total_tasks = P.M * P.hc;

    if (bid < total_tasks) {
        __shared__ float sh8[8];
        const int m = bid / P.hc;
        const int c = bid % P.hc;
        const float w_inj = 2.0f * mega_sigmoid(P.raw_moe[m * P.hc + c] / static_cast<float>(P.hc));
        const float sg_w = mega_sigmoid(P.sg[m]);
        const size_t h_base = (static_cast<size_t>(m) * P.hc + c) * P.D;
        const size_t w_base = static_cast<size_t>(c) * P.D;
        const size_t sh_base = static_cast<size_t>(m) * P.D;
        const float* rw_m = P.rw + static_cast<size_t>(m) * P.top_k;

        // 1. Fuse moe_merge (routed top_k + shared expert) + hc_post_mix (h += w_inj * y_moe) + norm sq
        float ss = 0.0f;
        for (int d = tid; d < P.D; d += 256) {
            float y_moe = 0.0f;
            for (int k = 0; k < P.top_k; ++k) {
                y_moe = fmaf(rw_m[k], P.ye[(static_cast<size_t>(m) * P.top_k + k) * P.D + d], y_moe);
            }
            y_moe = fmaf(sg_w, P.sh_y[sh_base + d], y_moe);
            if (c == 0 && P.y_out != nullptr) P.y_out[sh_base + d] = y_moe;
            const float hv = P.h[h_base + d] + y_moe * w_inj;
            P.h[h_base + d] = hv;
            ss = fmaf(hv, hv, ss);
        }

        // 2. Fused next_layer_hc_pre (per-stream RMSNorm + FWHT128 ready in L2 for Layer l+1 Sublayer A)
        if (P.run_next_hc_pre && P.next_hc_norm != nullptr && P.next_hn != nullptr) {
            ss = mega_block_sum_256(ss, sh8);
            const float rstd = rsqrtf(ss / static_cast<float>(P.D) + P.eps);
            if (P.next_rot != nullptr && (P.D & 127) == 0) {
                const int n_blk128 = P.D >> 7;
                for (int blk = warp; blk < n_blk128; blk += 8) {
                    const int off = blk * 128 + lane * 4;
                    const float4 h4 = *reinterpret_cast<const float4*>(P.h + h_base + off);
                    const float4 w4 = *reinterpret_cast<const float4*>(P.next_hc_norm + w_base + off);
                    float v[4] = {
                        h4.x * rstd * (1.0f + w4.x),
                        h4.y * rstd * (1.0f + w4.y),
                        h4.z * rstd * (1.0f + w4.z),
                        h4.w * rstd * (1.0f + w4.w)
                    };
                    *reinterpret_cast<float4*>(P.next_hn + h_base + off) = make_float4(v[0], v[1], v[2], v[3]);
                    strata::ling32::gpu::dev::fwht128_warp(v, lane);
                    *reinterpret_cast<float4*>(P.next_rot + h_base + off) = make_float4(v[0], v[1], v[2], v[3]);
                }
            } else {
                for (int d = tid; d < P.D; d += 256) {
                    P.next_hn[h_base + d] = P.h[h_base + d] * rstd * (1.0f + P.next_hc_norm[w_base + d]);
                }
            }
        }
        __syncthreads();
        if (tid == 0) mega_pdl_trigger();
        return;
    }

    // Idle CTAs prefetch Layer l+1 weights into L2 while active CTAs finish
    if (tid == 0) mega_pdl_trigger();
    if (P.prefetch_ptr0 != nullptr && P.prefetch_bytes0 > 0) {
        const size_t n_lines = P.prefetch_bytes0 >> 7;
        const size_t stride = static_cast<size_t>(gridDim.x) * 256;
        const uint8_t* base = static_cast<const uint8_t*>(P.prefetch_ptr0);
        for (size_t i = static_cast<size_t>(bid) * 256 + tid; i < n_lines; i += stride) {
            mega_prefetch_l2(base + (i << 7));
        }
    }
    if (P.prefetch_ptr1 != nullptr && P.prefetch_bytes1 > 0) {
        const size_t n_lines = P.prefetch_bytes1 >> 7;
        const size_t stride = static_cast<size_t>(gridDim.x) * 256;
        const uint8_t* base = static_cast<const uint8_t*>(P.prefetch_ptr1);
        for (size_t i = static_cast<size_t>(bid) * 256 + tid; i < n_lines; i += stride) {
            mega_prefetch_l2(base + (i << 7));
        }
    }
}

// ---- Host Launch Wrappers with Hopper/Blackwell PDL Attribute Support ----
template <typename KernelFn, typename ParamT>
inline void mega_launch_pdl(KernelFn kernel, int grid_ctas, int block_threads, cudaStream_t s, bool use_pdl, const ParamT& params) {
#if !defined(STRATA_USE_HIP) && defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    if (use_pdl) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(static_cast<unsigned>(grid_ctas), 1, 1);
        cfg.blockDim = dim3(static_cast<unsigned>(block_threads), 1, 1);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = s;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        cudaLaunchKernelEx(&cfg, kernel, params);
        return;
    }
#else
    (void)use_pdl;
#endif
    kernel<<<static_cast<unsigned>(grid_ctas), static_cast<unsigned>(block_threads), 0, s>>>(params);
}

inline void launch_q4_attn_or_gdn_sublayer(const Q4AttnGdnSublayerParams& params, bool is_qsa, bool bf16_state,
                                           int dev, cudaStream_t s) {
    int sm_count = 0;
    bool has_pdl = false;
    if (!q4_sublayer_mega_device_ok(dev, &sm_count, &has_pdl)) return;
    const int min_ctas = (is_qsa ? 0 : (params.run_gdn_core ? params.hv : 0)) +
                         (params.run_hc_epilogue ? params.M * params.hc : 0);
    const int grid_ctas = (params.prefetch_ptr0 || params.prefetch_ptr1)
                              ? (sm_count > min_ctas ? sm_count : min_ctas)
                              : (min_ctas > 0 ? min_ctas : 1);
    if (is_qsa) {
        mega_launch_pdl(k_q4_attn_or_gdn_sublayer<true, false, 8>, grid_ctas, 256, s, has_pdl, params);
    } else if (bf16_state && !q4_sublayer_mega_exact()) {
        mega_launch_pdl(k_q4_attn_or_gdn_sublayer<false, true, 8>, grid_ctas, 256, s, has_pdl, params);
    } else {
        mega_launch_pdl(k_q4_attn_or_gdn_sublayer<false, false, 8>, grid_ctas, 256, s, has_pdl, params);
    }
}

inline void launch_q4_moe_hc_sublayer(const Q4MoeHcSublayerParams& params, int dev, cudaStream_t s) {
    int sm_count = 0;
    bool has_pdl = false;
    if (!q4_sublayer_mega_device_ok(dev, &sm_count, &has_pdl)) return;
    const int min_ctas = params.M * params.hc;
    const int grid_ctas = (params.prefetch_ptr0 || params.prefetch_ptr1)
                              ? (sm_count > min_ctas ? sm_count : min_ctas)
                              : (min_ctas > 0 ? min_ctas : 1);
    mega_launch_pdl(k_q4_moe_hc_sublayer<8>, grid_ctas, 256, s, has_pdl, params);
}

// Helper to pre-arm sentinel buffer with 0xFFFFFFFF once at initialization
inline cudaError_t q4_sublayer_mega_arm_sentinel(void* sentinel_buf, size_t bytes, cudaStream_t s) {
    return cudaMemsetAsync(sentinel_buf, 0xFF, bytes, s);
}

}  // namespace strata::q4lite::gpu
