#pragma once
// SPDX-License-Identifier: MIT
// engine/src/glimmer/sycl/glimmer_sycl_w3.hpp
// Cleanroom Wave-3 Intel Arc Pro B70 / B580 (Xe2 bmg-g31 / bmg-g21, GRF128, 0 B spills)
// A/B-gated bridge for Muse-Glimmer 1.5 SYCL backend:
//   - kW3KvQ4       : Rev-3 xe2_kv_q4_0_attn (0 B spill Q4_0 Split-KV Flash Attention, D=128)
//   - kW3KvPack     : xe2_fused_qkv_rope_kvpack (1-launch QK-Norm + NoPE KV Pack for Q5_0 & Q4_0)
//   - kW3RawIQ      : xe2_iq_fast_unpack_dpas (iqx/gemm2 directly on raw GGUF IQ2/IQ3, 0 shadow VRAM)
//   - kW3RawQ4K     : xe2_q4_k_u4s8_raw (gemm2 directly on raw GGUF Q4_K, 0 shadow VRAM for 12 GB B580)
//   - kW3GraphDraft : SYCL command_graph fixed replay for 5-layer DFlash-2 draft step (~85 -> 1 launch)
//   - kW3GraphT1    : SYCL command_graph fixed replay for 52-layer T=1 decode (~300 -> 1 launch)

#include <sycl/sycl.hpp>
#include <cstddef>
#include <cstdint>

namespace strata::glimmer::sycl_kernels::w3 {

enum FeatureBits : uint32_t {
    kNone         = 0u,
    kW3KvQ4       = 1u << 0,
    kW3KvPack     = 1u << 1,
    kW3RawIQ      = 1u << 2,
    kW3RawQ4K     = 1u << 3,
    kW3GraphDraft = 1u << 4,
    kW3GraphT1    = 1u << 5,
    kW3Gemm2Jobs  = 1u << 6,
};

// Default mask locked strictly to verified Arc Pro B70 real-silicon winners (549/549 kernels, 0 B spills,
// 125/125 unit tests PASS, 128/128 bit-exact greedy/drafting parity):
//   - kW3KvQ4 + kW3KvPack + kW3GraphDraft (0x13): 16K Q4_0 prefill 2.43x faster (22.75s -> 9.37s),
//     decode +23.4% (123.6 -> 152.5-154.1 tok/s), 16K Q5_0 Draft 199.84 tok/s (new record, 0 regression).
//   - kW3RawIQ + kW3RawQ4K + kW3Gemm2Jobs (0x4c): shadow-VRAM-free raw GGUF DPAS + 1-launch fused narrow GEMV
//     lists (xe2_splitk_narrow_gemv, 5-16x speedup on raw narrow projections).
//   - kW3GraphT1 (0x20): kept opt-in (70.51 vs 72.67 tok/s when skipping stage/prefetch on 4K FP16).
inline constexpr uint32_t kDefaultW3Mask =
    kW3KvQ4 | kW3KvPack | kW3RawIQ | kW3RawQ4K | kW3GraphDraft | kW3Gemm2Jobs;

uint32_t feature_mask() noexcept;
bool has_feature(uint32_t bit) noexcept;

// ---- 1. Rev-3 Q4_0 Split-KV Flash Attention (0 B spills, D=128) ----
bool kv4_active() noexcept;
size_t kv4_cache_bytes(int n_kv, int head_dim, int cap) noexcept;
void launch_kv4_append(sycl::queue& q, const float* k_buf, const float* v_buf, bool kv_stacked,
                       void* cache_k, void* cache_v, int T, int n_kv, int head_dim, int cap, int pos0);
bool launch_kv4_solo_attention(sycl::queue& q, const float* q_buf, const void* cache_k, const void* cache_v,
                               float* out, int pos0, int T, int n_head, int n_kv, int head_dim,
                               int sw_win, int cap, float scale);

// ---- 2. Fused 1-Launch QK-Norm + NoPE KV Pack (Global layers: Q5_0 & Q4_0) ----
// Writes normalized Q into q_out (must not alias q_in!) and packs normalized K + V into cache_k/cache_v.
bool launch_kvpack_global_nope(sycl::queue& q, bool is_q4_0,
                               const float* q_in, const float* k_in, const float* v_in, bool kv_stacked,
                               const float* q_norm, const float* k_norm, float eps,
                               float* q_out, void* cache_k, void* cache_v,
                               int T, int n_head, int n_kv, int head_dim, int cap, int pos0);

// ---- 3. Shadow-VRAM-Free Raw GGUF IQ2/IQ3 (iqx/gemm2) & Raw GGUF Q4_K (gemm2) ----
bool supports_raw_qtype(int qtype) noexcept;
size_t raw_act2_bytes(int M, int K) noexcept;
bool launch_raw_quantize_q8k(sycl::queue& q, const float* x_f32, void* act2_buf, size_t act2_cap_bytes,
                             int M, int K);
bool launch_raw_gemm(sycl::queue& q, int qtype, const void* W_raw, const void* act2_buf,
                     float* Y_f32, int M, int N, int K);

// ---- 4. One-Launch Split-K Narrow GEMV List (`xe2_splitk_narrow_gemv` / `gemm2_jobs`) ----
struct RawJobSpec {
    const void* w_raw = nullptr;
    float* y_f32 = nullptr;
    int N = 0;
};
bool launch_raw_gemm_jobs(sycl::queue& q, int qtype, const void* act2_buf, int M, int K,
                          const RawJobSpec* jobs, int n_jobs);

}  // namespace strata::glimmer::sycl_kernels::w3
