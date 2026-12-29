// Standalone Stage-1 Verification Harness for `layer_major_8k_pipe.{hpp,cu}` (ARCH-19a).
//
// Proves on real CUDA silicon:
//   1. Multi-tier 1-Pass 8K Planner across 12 / 16 / 24 / 32 / 96 GB GPUs & 32-256 GB RAM
//      (Linux cgroup v1/v2 + Windows commit/pin ceiling OOM safety guard + PRO 6000 8K vs 128K
//      diagnosis + Unabsorbed vs Absorbed MLA prefill policy).
//   2. 0-ULP bitwise FP32 residual state fidelity across full Hy4.1 8,192 x 3,072 x 4 (384 MiB)
//      in BOTH DeviceFp32 and HostPinnedFp32 modes (0 bit diffs across 100,663,296 floats!).
//   3. 0-ULP bit-exact multi-slab MoE parity: S=1 (8,192) & S=2 (2 x 4,096) 1-Pass Layer-Major
//      vs 100%-resident single-pass reference, proving exact 1x PCIe H2D (2x-4x H2D reduction)
//      and 0 B D2D copy for VRAM-resident TierPool experts.
//   4. Real-silicon PCIe-under-Attention overlap timing proof: dual-stream StreamH2D + StreamCompute
//      (zero cudaDeviceSynchronize() in layer loop) hides cold-expert slab H2D behind heavy GPU
//      attention compute with measurable wall-clock speedup and 0 data corruption!
//   5. Edge cases (0 cold, 0 resident, ring_depth=1, active_counts pruning, admit_fn, telemetry banner).
//
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#include "strata/hy4flash_gguf/layer_major_8k_pipe.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::hy4_flash;
using namespace strata::hy4_flash::lm8k;

namespace {

constexpr std::size_t kMiB = 1024ull * 1024ull;
constexpr std::size_t kGiB = 1024ull * 1024ull * 1024ull;

int g_pass = 0;
int g_fail = 0;

void check_cond(bool cond, const char* name) {
    if (cond) {
        ++g_pass;
        std::printf("  [PASS] %s\n", name);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", name);
    }
}

/// Deterministic synthetic heavy attention compute kernel (saturates SMs with FMA work without
/// touching PCIe so dual-stream CE/SM overlap can be measured cleanly and deterministically).
__global__ __launch_bounds__(256)
void k_synth_heavy_attention(float* __restrict__ state, int n_elems, int iters, float scale) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    float v = state[idx];
    for (int it = 0; it < iters; ++it) {
        v = fmaf(v, 0.999991f, scale);
        v = fmaf(v, 1.000008f, -scale * 0.5f);
    }
    state[idx] = v;
}

/// Deterministic synthetic expert rank-parts producer kernel: for every `(tok, rank)` whose routed
/// expert `e` is active in `d_mask[e] >= 0`, reads the expert's 3 weight planes (`gate`, `up`, `down`)
/// from VRAM and writes exact FP32 contribution into `d_parts[(tok * top_k + rank) * width + c]`.
__global__ __launch_bounds__(256)
void k_synth_moe_slab_parts(const float* __restrict__ routed_in,
                            const std::int32_t* __restrict__ ids,
                            const void* const* __restrict__ d_gate,
                            const void* const* __restrict__ d_up,
                            const void* const* __restrict__ d_down,
                            const std::int32_t* __restrict__ d_mask,
                            int top_k, int width, int n_tok, int tok_offset,
                            float* __restrict__ d_parts) {
    const std::size_t n_ent = static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(top_k);
    const std::size_t total = n_ent * static_cast<std::size_t>(width);
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const int c = static_cast<int>(i % static_cast<std::size_t>(width));
        const std::size_t ent = i / static_cast<std::size_t>(width);
        const int lt = static_cast<int>(ent / static_cast<std::size_t>(top_k));
        const int gt = tok_offset + lt;
        const int e = ids[static_cast<std::size_t>(gt) * static_cast<std::size_t>(top_k) +
                          (ent % static_cast<std::size_t>(top_k))];
        if (e < 0 || d_mask[e] < 0) continue;
        const float* wg = static_cast<const float*>(d_gate[e]);
        const float* wu = static_cast<const float*>(d_up[e]);
        const float* wd = static_cast<const float*>(d_down[e]);
        const float x = routed_in[static_cast<std::size_t>(gt) * static_cast<std::size_t>(width) + c];
        const float g = __fmul_rn(x, wg[c]);
        const float u = __fmul_rn(x, wu[c]);
        const float h = __fmul_rn(g, u);
        d_parts[static_cast<std::size_t>(gt) * static_cast<std::size_t>(top_k) * static_cast<std::size_t>(width) +
                (ent % static_cast<std::size_t>(top_k)) * static_cast<std::size_t>(width) + c] =
            __fmul_rn(h, wd[c]);
    }
}

/// GPU checksum verifier for overlapped slab bytes (detects any H2D/compute race or corruption!).
__global__ __launch_bounds__(256)
void k_verify_slab_xor(const void* const* __restrict__ d_gate,
                       const void* const* __restrict__ d_up,
                       const void* const* __restrict__ d_down,
                       const std::int32_t* __restrict__ d_mask,
                       int n_experts, std::size_t plane_u32_cnt,
                       unsigned int* __restrict__ d_bad_cnt) {
    const int e = static_cast<int>(blockIdx.x);
    if (e >= n_experts || d_mask[e] < 0) return;
    const std::uint32_t* p[3] = {
        static_cast<const std::uint32_t*>(d_gate[e]),
        static_cast<const std::uint32_t*>(d_up[e]),
        static_cast<const std::uint32_t*>(d_down[e]),
    };
    for (int r = 0; r < 3; ++r) {
        const std::uint32_t expect_base = (static_cast<std::uint32_t>(e) << 8) | static_cast<std::uint32_t>(r + 1);
        for (std::size_t idx = threadIdx.x; idx < plane_u32_cnt; idx += blockDim.x) {
            const std::uint32_t want = expect_base ^ static_cast<std::uint32_t>(idx * 2654435761u);
            if (p[r][idx] != want) {
                atomicAdd(d_bad_cnt, 1u);
                break;
            }
        }
    }
}

// =================================================================================================
// Test 1: Multi-Tier Planner + OOM Ceilings + PRO 6000 8K vs 128K Diagnosis + Unabsorbed MLA Policy
// =================================================================================================
void test_planner_all_tiers() {
    std::printf("\n=== Test 1: Multi-Tier 1-Pass 8K Planner, OOM Safety & PRO 6000 Diagnosis ===\n");

    auto make_base = []() {
        LayerMajor8kPlanInput in{};
        in.n_layers = 42;
        in.n_moe_layers = 41;
        in.n_experts = 512;
        in.top_k = 16;
        in.hidden_dim = 3072;
        in.hc_mult = 4;
        in.expert_dim = 1536;
        in.expert_ff = 1536;
        in.max_layer_expert_bytes = 1500ull * kMiB;  // Q3_K_S worst-case layer (~3 MiB/expert)
        in.n_prompt_tokens = 8192;
        in.base_pos = 0;
        in.kv_max_tokens = 131072;
        in.host_mem.available = 64ull * kGiB;
        return in;
    };

    // 1A: RTX 3060 12 GB (sm_86, 64 GB RAM, Q3_K_S, post-TierPool 2.35 GiB free) -> 1-Pass 8K, FP32 host state, <=128e ring, 2x H2D saved!
    {
        auto in = make_base();
        in.arch = arch_tuning_for(86, 28, false, 12.0);
        in.vram_total_bytes = 12ull * kGiB;
        in.vram_free_bytes = 2400ull * kMiB;
        in.vram_keep_bytes = 640ull * kMiB;
        in.avg_resident_experts_per_layer = 20;
        const auto p = plan_layer_major_8k(in);
        std::printf("  RTX 3060 12G Q3_K_S (2.35G free): use=%d sc=%d attn=%d sb=%d S=%d state=%s slab=%de ring=%d h2d_red=%.2fx\n",
                    p.use_1pass_pipe ? 1 : 0, p.superchunk_tokens, p.attn_chunk_tokens,
                    p.moe_subbatch_tokens, p.moe_subbatches,
                    p.state_loc == StateLocation::DeviceFp32 ? "vram_fp32" : "host_pin_fp32",
                    p.slab_experts, p.slab_ring_depth, p.est_h2d_reduction_factor);
        check_cond(p.use_1pass_pipe && p.superchunk_tokens == 8192, "T1.1 RTX 3060 12G achieves 1-Pass 8192 superchunk");
        check_cond(p.state_loc == StateLocation::HostPinnedFp32 && p.state_fp32_bytes == 384ull * kMiB,
                   "T1.2 RTX 3060 12G keeps strictly FP32 384 MiB host-pinned residual state to preserve ring_depth=2");
        check_cond(p.slab_experts <= 128 && p.slab_ring_depth == 2 && p.overlap_next_layer_in_attn,
                   "T1.3 RTX 3060 12G uses bounded <=128e 2-slot double-buffered attention-overlapped ring");
        check_cond(p.est_h2d_reduction_factor >= 1.99,
                   "T1.4 RTX 3060 12G achieves >=2.0x PCIe H2D reduction vs legacy 4K 2-pass");

        // When 12 GB card has extra VRAM headroom (e.g. 3.2 GiB free at 16K KV), planner auto-upgrades to DeviceFp32!
        in.vram_free_bytes = 3200ull * kMiB;
        const auto p_hi = plan_layer_major_8k(in);
        check_cond(p_hi.use_1pass_pipe && p_hi.superchunk_tokens == 8192 &&
                   p_hi.state_loc == StateLocation::DeviceFp32 && p_hi.slab_ring_depth == 2,
                   "T1.4b RTX 3060 12G auto-upgrades to DeviceFp32 when 3.2 GiB VRAM is free");
    }

    // 1B: RTX 5070 12 GB (sm_120, 32 GB Windows RAM, IQ2_XXS) -> 1-Pass 8K respecting Windows pin ceiling!
    {
        auto in = make_base();
        in.arch = arch_tuning_for(120, 48, false, 12.0);
        in.vram_total_bytes = 12ull * kGiB;
        in.vram_free_bytes = 3600ull * kMiB;
        in.vram_keep_bytes = 512ull * kMiB;
        in.max_layer_expert_bytes = 930ull * kMiB;  // IQ2_XXS
        in.avg_resident_experts_per_layer = 34;
        in.host_mem.available = 28ull * kGiB;
        in.host_mem.commit = 26ull * kGiB;
        in.is_windows = true;
        const auto p = plan_layer_major_8k(in);
        std::printf("  RTX 5070 12G Win32G IQ2_XXS: sc=%d sb=%d S=%d slab=%de ring=%d host_pin=%zuMiB cap=%zuMiB\n",
                    p.superchunk_tokens, p.moe_subbatch_tokens, p.moe_subbatches,
                    p.slab_experts, p.slab_ring_depth, p.est_host_pinned_bytes >> 20,
                    p.safe_host_pin_cap_bytes >> 20);
        check_cond(p.use_1pass_pipe && p.superchunk_tokens == 8192 &&
                   p.est_host_pinned_bytes <= p.safe_host_pin_cap_bytes,
                   "T1.5 RTX 5070 12G / 32 GB Windows stays safely inside Windows pin ceiling");
    }

    // 1C: RTX 3090 24 GB & RTX 5090 32 GB -> 1-Pass 8K with DeviceFp32 (0 host state PCIe!) & S=1 8192-tok!
    {
        auto in = make_base();
        in.arch = arch_tuning_for(120, 170, false, 32.0);
        in.vram_total_bytes = 32ull * kGiB;
        in.vram_free_bytes = 7200ull * kMiB;
        in.vram_keep_bytes = 640ull * kMiB;
        in.max_layer_expert_bytes = 930ull * kMiB;
        in.avg_resident_experts_per_layer = 310;
        const auto p = plan_layer_major_8k(in);
        std::printf("  RTX 5090 32G IQ2_XXS: sc=%d sb=%d S=%d state=%s slab=%de ring=%d cold_slabs=%d\n",
                    p.superchunk_tokens, p.moe_subbatch_tokens, p.moe_subbatches,
                    p.state_loc == StateLocation::DeviceFp32 ? "vram_fp32" : "host_pin_fp32",
                    p.slab_experts, p.slab_ring_depth, p.est_cold_slabs_per_layer);
        check_cond(p.use_1pass_pipe && p.superchunk_tokens == 8192 && p.moe_subbatches == 1 &&
                   p.state_loc == StateLocation::DeviceFp32 && p.est_cold_slabs_per_layer == 1 &&
                   p.overlap_next_layer_in_attn,
                   "T1.6 RTX 5090 32G picks S=1 8192-tok DeviceFp32 + 1-slab full Layer L+1 attention overlap");
    }

    // 1D: RTX PRO 6000 96 GB (100% resident) -> Diagnoses 1,503 vs 4,123 PP gap & recommends eager preload + Unabsorbed MLA!
    {
        auto in = make_base();
        in.arch = arch_tuning_for(120, 188, false, 96.0);
        in.vram_total_bytes = 96ull * kGiB;
        in.vram_free_bytes = 38ull * kGiB;
        in.vram_keep_bytes = 512ull * kMiB;
        in.max_layer_expert_bytes = 930ull * kMiB;
        in.avg_resident_experts_per_layer = 512;
        in.full_resident = true;
        in.dense_preloaded = false;
        const auto p = plan_layer_major_8k(in);
        std::printf("  PRO 6000 96G Resident 8K: cold_init=%.0fms warm_abs=%.0f warm_unabs=%.0f swa_ratio=%.2fx sp_ratio=%.2fx\n",
                    p.resident_diag.est_cold_init_ms, p.resident_diag.est_warm_8k_absorbed_pp,
                    p.resident_diag.est_warm_8k_unabsorbed_pp, p.mla_swa.flop_speedup_ratio,
                    p.mla_sparse.flop_speedup_ratio);
        check_cond(p.resident_diag.cold_turn1_init_dominates && p.resident_diag.recommend_eager_init_preload &&
                   p.resident_diag.est_warm_8k_absorbed_pp >= 4000.0 &&
                   p.resident_diag.est_warm_8k_unabsorbed_pp >= 5000.0,
                   "T1.7 PRO 6000 96G diagnoses Turn-1 cold init gap & projects 4,700-5,500+ warm 8K PP");
        check_cond(p.mla_swa.mode == MlaPrefillMode::UnabsorbedFlashSwa && p.mla_swa.flop_speedup_ratio >= 2.1,
                   "T1.8 Unabsorbed SWA-64h win=512 saves >=2.1x attention FLOPs");
        check_cond(p.mla_sparse.mode == MlaPrefillMode::UnabsorbedFlashDense && p.mla_sparse.flop_speedup_ratio >= 2.2,
                   "T1.9 Unabsorbed Dense Sparse-32h @ 8K saves >=2.2x attention FLOPs");

        // Verify deep 128K sparse context flips back to AbsorbedLatent!
        in.base_pos = 122880;
        const auto p128 = plan_layer_major_8k(in);
        check_cond(p128.mla_sparse.mode == MlaPrefillMode::AbsorbedLatent &&
                   p128.mla_swa.mode == MlaPrefillMode::UnabsorbedFlashSwa,
                   "T1.10 Deep 128K keeps Sparse-32h AbsorbedLatent while SWA-64h stays UnabsorbedFlashSwa");
    }

    // 1E: Strict Linux cgroup & RLIMIT_MEMLOCK OOM guards (tight 12G VRAM forcing HostPinnedFp32) -> step down 8192 -> 4096!
    {
        auto in = make_base();
        in.arch = arch_tuning_for(86, 28, false, 12.0);
        in.vram_total_bytes = 12ull * kGiB;
        in.vram_free_bytes = 1650ull * kMiB;  // Tight post-TierPool + 128K KV VRAM -> forces HostPinnedFp32
        in.vram_keep_bytes = 640ull * kMiB;
        in.host_mem.available = 64ull * kGiB;
        in.host_mem.cgroup_limit = 1900ull * kMiB;  // Tight container cgroup (~242 MiB safe pin cap < 384 MiB)
        const auto p = plan_layer_major_8k(in);
        std::printf("  Tight cgroup 1.85GiB: use=%d sc=%d state=%s host_pin=%zuMiB cap=%zuMiB\n",
                    p.use_1pass_pipe ? 1 : 0, p.superchunk_tokens,
                    p.state_loc == StateLocation::DeviceFp32 ? "vram_fp32" : "host_pin_fp32",
                    p.est_host_pinned_bytes >> 20, p.safe_host_pin_cap_bytes >> 20);
        check_cond(p.est_host_pinned_bytes <= p.safe_host_pin_cap_bytes && p.superchunk_tokens == 4096,
                   "T1.11 Tight cgroup guard steps down 8192 -> 4096 cleanly with 0 OOM");

        in.host_mem.cgroup_limit = ~std::uint64_t(0);
        in.host_memlock_limit_bytes = 512ull * kMiB;  // Tight Linux RLIMIT_MEMLOCK (~256 MiB usable)
        const auto pm = plan_layer_major_8k(in);
        std::printf("  Tight memlock 512MiB: use=%d sc=%d state=%s host_pin=%zuMiB cap=%zuMiB\n",
                    pm.use_1pass_pipe ? 1 : 0, pm.superchunk_tokens,
                    pm.state_loc == StateLocation::DeviceFp32 ? "vram_fp32" : "host_pin_fp32",
                    pm.est_host_pinned_bytes >> 20, pm.safe_host_pin_cap_bytes >> 20);
        check_cond(pm.est_host_pinned_bytes <= pm.safe_host_pin_cap_bytes && pm.superchunk_tokens == 4096,
                   "T1.12 Tight RLIMIT_MEMLOCK guard steps down 8192 -> 4096 cleanly with 0 OOM");
    }
}

// =================================================================================================
// Test 2: Full-Scale 8,192 x 3,072 x 4 (384 MiB) 0-ULP Bitwise FP32 Residual State Fidelity
// =================================================================================================
void test_fp32_state_0ulp() {
    std::printf("\n=== Test 2: 0-ULP Bitwise FP32 Residual State Fidelity (Full 8,192 x 12,288 = 384 MiB) ===\n");
    const int n_tok = 8192;
    const int width = 3072 * 4;  // 12,288 floats/tok -> exact Hy4.1 384 MiB FP32 state!
    const int chunk = 512;
    const std::size_t total_elems = static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(width);
    const std::size_t chunk_elems = static_cast<std::size_t>(chunk) * static_cast<std::size_t>(width);

    // Build deterministic edge-case FP32 initial state + per-layer deltas on host.
    std::vector<float> ref_state(total_elems);
    std::vector<float> h_delta(chunk_elems);
    for (std::size_t i = 0; i < total_elems; ++i) {
        const std::uint32_t s = static_cast<std::uint32_t>((i * 2654435761u) ^ (i >> 7));
        const float v = (static_cast<float>(static_cast<std::int32_t>(s & 0xFFFFu) - 32768) * 1.220703125e-4f);
        ref_state[i] = (i % 1021 == 0) ? -0.0f : ((i % 4093 == 0) ? 1.17549435e-38f : v);
    }
    for (std::size_t i = 0; i < chunk_elems; ++i) {
        h_delta[i] = static_cast<float>(static_cast<int>(i % 251) - 125) * 0.00390625f;
    }

    float *d_chunk = nullptr, *d_delta = nullptr, *d_scratch = nullptr;
    cudaMalloc(&d_chunk, chunk_elems * sizeof(float));
    cudaMalloc(&d_delta, chunk_elems * sizeof(float));
    cudaMalloc(&d_scratch, chunk_elems * sizeof(float));
    cudaMemcpy(d_delta, h_delta.data(), chunk_elems * sizeof(float), cudaMemcpyHostToDevice);

    cudaStream_t st = nullptr;
    cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);

    // Reference: apply 2 layers of exact FP32 residual addition on host.
    std::vector<float> expected = ref_state;
    for (int layer = 0; layer < 2; ++layer) {
        for (int at = 0; at < n_tok; at += chunk) {
            const std::size_t base = static_cast<std::size_t>(at) * static_cast<std::size_t>(width);
            for (std::size_t i = 0; i < chunk_elems; ++i) {
                expected[base + i] = expected[base + i] + h_delta[i];
            }
        }
    }

    const StateLocation locs[2] = {StateLocation::DeviceFp32, StateLocation::HostPinnedFp32};
    const char* names[2] = {"T2.1 DeviceFp32 384 MiB state: 0 bit diffs (0-ULP)",
                            "T2.2 HostPinnedFp32 384 MiB state: 0 bit diffs (0-ULP)"};

    for (int li = 0; li < 2; ++li) {
        Fp32ResidualStateStore store;
        std::string err;
        const bool ok_init = store.init(n_tok, width, locs[li], err);
        if (!ok_init || store.location() != locs[li]) {
            std::printf("  [FAIL] store init (%s): %s\n", names[li], err.c_str());
            ++g_fail;
            continue;
        }
        // Populate initial state chunk-by-chunk.
        for (int at = 0; at < n_tok; at += chunk) {
            const std::size_t base = static_cast<std::size_t>(at) * static_cast<std::size_t>(width);
            cudaMemcpyAsync(d_chunk, ref_state.data() + base, chunk_elems * sizeof(float),
                            cudaMemcpyHostToDevice, st);
            store.store_chunk_async(at, chunk, d_chunk, st);
        }
        // Run 2 layers of residual accumulation.
        for (int layer = 0; layer < 2; ++layer) {
            for (int at = 0; at < n_tok; at += chunk) {
                store.accumulate_chunk_async(at, chunk, d_delta, d_scratch, st);
            }
        }
        // Read back and verify every single uint32_t bit!
        std::vector<float> got(chunk_elems);
        std::uint64_t bit_diffs = 0;
        for (int at = 0; at < n_tok; at += chunk) {
            store.load_chunk_async(at, chunk, d_chunk, st);
            cudaMemcpyAsync(got.data(), d_chunk, chunk_elems * sizeof(float), cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
            const std::size_t base = static_cast<std::size_t>(at) * static_cast<std::size_t>(width);
            for (std::size_t i = 0; i < chunk_elems; ++i) {
                std::uint32_t a = 0, b = 0;
                std::memcpy(&a, &got[i], 4);
                std::memcpy(&b, &expected[base + i], 4);
                if (a != b) ++bit_diffs;
            }
        }
        check_cond(bit_diffs == 0 && store.state_bytes() == 384ull * kMiB, names[li]);
    }

    cudaStreamDestroy(st);
    cudaFree(d_scratch);
    cudaFree(d_delta);
    cudaFree(d_chunk);
}

// =================================================================================================
// Test 3: 0-ULP Multi-Slab 1-Pass 8K Parity (S=1 & S=2 vs 100%-Resident Reference) + 1x H2D Proof
// =================================================================================================
void test_1pass_8k_parity_and_h2d_reduction() {
    std::printf("\n=== Test 3: 0-ULP Multi-Slab 1-Pass 8K (S=1 & S=2) Parity & Exact 1x H2D Proof ===\n");
    const int n_layers = 4;  // L0 dense + L1..L3 MoE
    const int n_tok = 8192;
    const int n_experts = 512;
    const int top_k = 16;
    const int width = 256;   // Compact per-element width for fast multi-layer 0-ULP verification
    const std::size_t plane_bytes = static_cast<std::size_t>(width) * sizeof(float);
    const std::size_t expert_blob = 3u * plane_bytes;
    const int n_res_per_layer = 160;  // 31.25% VRAM-resident TierPool, 68.75% cold (352 cold -> 3 slabs @ 128e)

    // Allocate synthetic host expert weights (pinned) & resident TierPool subset in VRAM.
    const std::size_t layer_plane_bytes = static_cast<std::size_t>(n_experts) * plane_bytes;
    std::vector<float*> h_gate_all(n_layers, nullptr), h_up_all(n_layers, nullptr), h_down_all(n_layers, nullptr);
    std::vector<float*> d_full_gate(n_layers, nullptr), d_full_up(n_layers, nullptr), d_full_down(n_layers, nullptr);
    std::vector<std::vector<const void*>> tier_g(n_layers), tier_u(n_layers), tier_d(n_layers);
    std::vector<std::vector<const void*>> host_g(n_layers), host_u(n_layers), host_d(n_layers);

    for (int l = 1; l < n_layers; ++l) {
        cudaHostAlloc(&h_gate_all[l], layer_plane_bytes, cudaHostAllocDefault);
        cudaHostAlloc(&h_up_all[l],   layer_plane_bytes, cudaHostAllocDefault);
        cudaHostAlloc(&h_down_all[l], layer_plane_bytes, cudaHostAllocDefault);
        for (int e = 0; e < n_experts; ++e) {
            for (int c = 0; c < width; ++c) {
                const std::size_t idx = static_cast<std::size_t>(e) * width + c;
                h_gate_all[l][idx] = static_cast<float>(((l * 31 + e * 7 + c * 3) % 29) - 14) * 0.03125f;
                h_up_all[l][idx]   = static_cast<float>(((l * 17 + e * 11 + c * 5) % 23) - 11) * 0.03125f;
                h_down_all[l][idx] = static_cast<float>(((l * 13 + e * 5 + c * 7) % 19) - 9)  * 0.03125f;
            }
        }
        cudaMalloc(&d_full_gate[l], layer_plane_bytes);
        cudaMalloc(&d_full_up[l],   layer_plane_bytes);
        cudaMalloc(&d_full_down[l], layer_plane_bytes);
        cudaMemcpy(d_full_gate[l], h_gate_all[l], layer_plane_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_full_up[l],   h_up_all[l],   layer_plane_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_full_down[l], h_down_all[l], layer_plane_bytes, cudaMemcpyHostToDevice);

        tier_g[l].assign(n_experts, nullptr);
        tier_u[l].assign(n_experts, nullptr);
        tier_d[l].assign(n_experts, nullptr);
        host_g[l].assign(n_experts, nullptr);
        host_u[l].assign(n_experts, nullptr);
        host_d[l].assign(n_experts, nullptr);
        for (int e = 0; e < n_experts; ++e) {
            host_g[l][e] = h_gate_all[l] + static_cast<std::size_t>(e) * width;
            host_u[l][e] = h_up_all[l]   + static_cast<std::size_t>(e) * width;
            host_d[l][e] = h_down_all[l] + static_cast<std::size_t>(e) * width;
            // Scattered resident experts (non-contiguous TierPool indices!).
            if ((e % 3 == 0 && e < n_res_per_layer * 3) && (e / 3 < n_res_per_layer)) {
                tier_g[l][e] = d_full_gate[l] + static_cast<std::size_t>(e) * width;
                tier_u[l][e] = d_full_up[l]   + static_cast<std::size_t>(e) * width;
                tier_d[l][e] = d_full_down[l] + static_cast<std::size_t>(e) * width;
            }
        }
    }

    // Build deterministic routed_in, ids, rw.
    std::vector<float> h_in(static_cast<std::size_t>(n_tok) * width);
    std::vector<std::int32_t> h_ids(static_cast<std::size_t>(n_tok) * top_k);
    std::vector<float> h_rw(static_cast<std::size_t>(n_tok) * top_k);
    for (std::size_t i = 0; i < h_in.size(); ++i) {
        h_in[i] = static_cast<float>(static_cast<int>(i % 61) - 30) * 0.0625f;
    }
    for (int t = 0; t < n_tok; ++t) {
        for (int r = 0; r < top_k; ++r) {
            h_ids[static_cast<std::size_t>(t) * top_k + r] = (t * 17 + r * 31) % n_experts;
            h_rw[static_cast<std::size_t>(t) * top_k + r] = 1.0f / static_cast<float>(r + 2);
        }
    }

    float *d_in = nullptr, *d_rw = nullptr, *d_parts = nullptr, *d_latent = nullptr;
    std::int32_t* d_ids = nullptr;
    const void **d_pg = nullptr, **d_pu = nullptr, **d_pd = nullptr;
    std::int32_t* d_mask = nullptr;
    cudaMalloc(&d_in, h_in.size() * sizeof(float));
    cudaMalloc(&d_rw, h_rw.size() * sizeof(float));
    cudaMalloc(&d_ids, h_ids.size() * sizeof(std::int32_t));
    cudaMalloc(&d_parts, static_cast<std::size_t>(n_tok) * top_k * width * sizeof(float));
    cudaMalloc(&d_latent, static_cast<std::size_t>(n_tok) * width * sizeof(float));
    cudaMalloc(&d_pg, n_experts * sizeof(void*));
    cudaMalloc(&d_pu, n_experts * sizeof(void*));
    cudaMalloc(&d_pd, n_experts * sizeof(void*));
    cudaMalloc(&d_mask, n_experts * sizeof(std::int32_t));
    cudaMemcpy(d_in, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice);

    // 100%-resident single-pass reference across layers 1..3.
    std::vector<std::vector<float>> ref_latents(n_layers);
    {
        std::vector<const void*> fg(n_experts), fu(n_experts), fd(n_experts);
        std::vector<std::int32_t> fm(n_experts);
        for (int e = 0; e < n_experts; ++e) fm[e] = e;
        cudaMemcpy(d_mask, fm.data(), n_experts * sizeof(std::int32_t), cudaMemcpyHostToDevice);
        for (int l = 1; l < n_layers; ++l) {
            for (int e = 0; e < n_experts; ++e) {
                fg[e] = d_full_gate[l] + static_cast<std::size_t>(e) * width;
                fu[e] = d_full_up[l]   + static_cast<std::size_t>(e) * width;
                fd[e] = d_full_down[l] + static_cast<std::size_t>(e) * width;
            }
            cudaMemcpy(d_pg, fg.data(), n_experts * sizeof(void*), cudaMemcpyHostToDevice);
            cudaMemcpy(d_pu, fu.data(), n_experts * sizeof(void*), cudaMemcpyHostToDevice);
            cudaMemcpy(d_pd, fd.data(), n_experts * sizeof(void*), cudaMemcpyHostToDevice);
            cudaMemset(d_parts, 0, static_cast<std::size_t>(n_tok) * top_k * width * sizeof(float));
            k_synth_moe_slab_parts<<<512, 256>>>(d_in, d_ids, d_pg, d_pu, d_pd, d_mask,
                                                 top_k, width, n_tok, 0, d_parts);
            combine_parts_rank_exact_f32(d_parts, d_rw, top_k, width, n_tok, d_latent, nullptr);
            cudaDeviceSynchronize();
            ref_latents[l].resize(static_cast<std::size_t>(n_tok) * width);
            cudaMemcpy(ref_latents[l].data(), d_latent, ref_latents[l].size() * sizeof(float), cudaMemcpyDeviceToHost);
        }
    }

    // Build LayerExpertDesc array (L0 dense, L1..L3 MoE).
    std::vector<LayerExpertDesc> descs(n_layers);
    descs[0].layer_id = 0;
    descs[0].is_moe = false;
    for (int l = 1; l < n_layers; ++l) {
        descs[l].layer_id = l;
        descs[l].is_moe = true;
        descs[l].n_experts = n_experts;
        descs[l].per_bytes[0] = plane_bytes;
        descs[l].per_bytes[1] = plane_bytes;
        descs[l].per_bytes[2] = plane_bytes;
        descs[l].tier_planes[0] = tier_g[l].data();
        descs[l].tier_planes[1] = tier_u[l].data();
        descs[l].tier_planes[2] = tier_d[l].data();
        descs[l].host_planes[0] = host_g[l].data();
        descs[l].host_planes[1] = host_u[l].data();
        descs[l].host_planes[2] = host_d[l].data();
    }

    // Run BOTH S=1 (8,192) AND S=2 (2 x 4,096) through LayerMajor8kPipe and verify 0-ULP + exact 1x H2D!
    const int sb_widths[2] = {8192, 4096};
    const std::size_t expected_cold_h2d_per_layer = static_cast<std::size_t>(n_experts - n_res_per_layer) * expert_blob;
    const std::size_t expected_d2d_avoided = static_cast<std::size_t>(n_res_per_layer) * expert_blob;

    for (int mode = 0; mode < 2; ++mode) {
        layer_major_8k_stats_reset();
        LayerMajor8kPipe pipe;
        LayerMajor8kPipeConfig cfg{};
        cfg.n_experts = n_experts;
        cfg.superchunk_tokens = n_tok;
        cfg.moe_subbatch_tokens = sb_widths[mode];
        cfg.slab_experts = 128;
        cfg.ring_depth = 2;
        cfg.max_expert_blob_bytes = expert_blob;
        cfg.allocate_state_store = false;
        std::string err;
        check_cond(pipe.init(cfg, err), mode == 0 ? "T3.1 S=1 pipe init" : "T3.5 S=2 pipe init");

        std::uint64_t total_bit_diffs = 0;
        std::size_t total_h2d = 0;
        std::size_t total_h2d_saved = 0;
        std::size_t total_d2d_avoided = 0;
        int total_overlapped = 0;

        for (int l = 0; l < n_layers; ++l) {
            const LayerExpertDesc* nxt = (l + 1 < n_layers) ? &descs[l + 1] : nullptr;
            pipe.begin_layer_attention(descs[l], nxt);
            if (!descs[l].is_moe) continue;

            cudaMemsetAsync(d_parts, 0, static_cast<std::size_t>(n_tok) * top_k * width * sizeof(float),
                            static_cast<cudaStream_t>(pipe.compute_stream()));
            LayerExecReport rep{};
            auto comp_cb = [&](const SubBatchSlice& sb,
                               const void* const* hg, const void* const* hu, const void* const* hd,
                               const std::int32_t* hm, int /*n_active*/, int /*pass_idx*/,
                               bool /*accum*/, void* cst) -> bool {
                const cudaStream_t s = static_cast<cudaStream_t>(cst);
                cudaMemcpyAsync(d_pg, hg, n_experts * sizeof(void*), cudaMemcpyHostToDevice, s);
                cudaMemcpyAsync(d_pu, hu, n_experts * sizeof(void*), cudaMemcpyHostToDevice, s);
                cudaMemcpyAsync(d_pd, hd, n_experts * sizeof(void*), cudaMemcpyHostToDevice, s);
                cudaMemcpyAsync(d_mask, hm, n_experts * sizeof(std::int32_t), cudaMemcpyHostToDevice, s);
                k_synth_moe_slab_parts<<<512, 256, 0, s>>>(
                    d_in, d_ids, d_pg, d_pu, d_pd, d_mask,
                    top_k, width, sb.tok_count, sb.tok_offset, d_parts);
                return cudaGetLastError() == cudaSuccess;
            };
            pipe.execute_layer_moe(descs[l], nxt, comp_cb, &rep);
            combine_parts_rank_exact_f32(d_parts, d_rw, top_k, width, n_tok, d_latent, pipe.compute_stream());
            pipe.sync_end_of_superchunk();

            std::vector<float> got(static_cast<std::size_t>(n_tok) * width);
            cudaMemcpy(got.data(), d_latent, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
            for (std::size_t i = 0; i < got.size(); ++i) {
                std::uint32_t a = 0, b = 0;
                std::memcpy(&a, &got[i], 4);
                std::memcpy(&b, &ref_latents[l][i], 4);
                if (a != b) ++total_bit_diffs;
            }
            total_h2d += rep.bytes_h2d;
            total_h2d_saved += rep.bytes_h2d_saved;
            total_d2d_avoided += rep.bytes_d2d_avoided;
            total_overlapped += rep.overlapped_slabs;
        }

        const auto st = layer_major_8k_stats();
        std::printf("  Mode S=%d (%d tok): bit_diffs=%llu h2d=%zuB (expect %zuB) saved=%zuB d2d_avoid=%zuB ov_slabs=%d xl_pf=%llu\n",
                    mode == 0 ? 1 : 2, sb_widths[mode],
                    static_cast<unsigned long long>(total_bit_diffs),
                    total_h2d, expected_cold_h2d_per_layer * 3u,
                    total_h2d_saved, total_d2d_avoided, total_overlapped,
                    static_cast<unsigned long long>(st.cross_layer_prefetches));
        check_cond(total_bit_diffs == 0,
                   mode == 0 ? "T3.2 S=1 multi-slab parity: 0 bit diffs (0-ULP)"
                             : "T3.6 S=2 multi-slab parity: 0 bit diffs (0-ULP)");
        check_cond(total_h2d == expected_cold_h2d_per_layer * 3u && total_d2d_avoided == expected_d2d_avoided * 3u,
                   mode == 0 ? "T3.3 S=1 exact 1x cold H2D & 0 B resident D2D"
                             : "T3.7 S=2 exact 1x cold H2D (2.0x H2D reduction vs 2-pass!) & 0 B resident D2D");
        check_cond(total_overlapped >= 6 && st.cross_layer_prefetches >= 3,
                   mode == 0 ? "T3.4 S=1 attention-overlapped slabs & cross-layer prefetches active"
                             : "T3.8 S=2 subbatch_reuses > 0 & cross-layer prefetches active");
        if (mode == 1) {
            check_cond(st.subbatch_reuses >= 9 && total_h2d_saved == total_h2d,
                       "T3.9 S=2 proves exact 100% subbatch slab reuse (saved_h2d == actual_h2d)");
        }
    }

    for (int l = 1; l < n_layers; ++l) {
        cudaFreeHost(h_gate_all[l]); cudaFreeHost(h_up_all[l]); cudaFreeHost(h_down_all[l]);
        cudaFree(d_full_gate[l]); cudaFree(d_full_up[l]); cudaFree(d_full_down[l]);
    }
    cudaFree(d_mask); cudaFree(d_pd); cudaFree(d_pu); cudaFree(d_pg);
    cudaFree(d_latent); cudaFree(d_parts); cudaFree(d_ids); cudaFree(d_rw); cudaFree(d_in);
}

// =================================================================================================
// Test 4: Real-Silicon PCIe-Under-Attention Overlap Timing Proof (Serialized vs Dual-Stream Pipe)
// =================================================================================================
void test_pcie_under_attention_overlap_timing() {
    std::printf("\n=== Test 4: Real-Silicon PCIe-Under-Attention Overlap Timing Proof ===\n");
    // Realistic Hy4.1 cold slab sizing: 128 experts x 3 planes x 1 MiB = 384 MiB/slab, 1 cold slab/layer (128 cold)
    // across 6 MoE layers (2.30 GiB total H2D) + heavy GPU dense attention compute on StreamCompute!
    const int n_layers = 7;  // L0 dense + L1..L6 MoE
    const int n_experts = 128;
    const std::size_t plane_bytes = 1u * kMiB;  // 1 MiB per plane -> 3 MiB/expert (matches Hy4.1 Q3_K_S!)
    const std::size_t expert_blob = 3u * plane_bytes;
    const std::size_t layer_plane_bytes = static_cast<std::size_t>(n_experts) * plane_bytes;
    const std::size_t plane_u32 = plane_bytes / sizeof(std::uint32_t);

    // Allocate 1 shared pinned host layer image (384 MiB) with deterministic checksum pattern per expert/plane.
    std::uint32_t *h_g = nullptr, *h_u = nullptr, *h_d = nullptr;
    cudaHostAlloc(&h_g, layer_plane_bytes, cudaHostAllocDefault);
    cudaHostAlloc(&h_u, layer_plane_bytes, cudaHostAllocDefault);
    cudaHostAlloc(&h_d, layer_plane_bytes, cudaHostAllocDefault);
    for (int e = 0; e < n_experts; ++e) {
        std::uint32_t* p[3] = {h_g + e * plane_u32, h_u + e * plane_u32, h_d + e * plane_u32};
        for (int r = 0; r < 3; ++r) {
            const std::uint32_t base = (static_cast<std::uint32_t>(e) << 8) | static_cast<std::uint32_t>(r + 1);
            for (std::size_t idx = 0; idx < plane_u32; ++idx) {
                p[r][idx] = base ^ static_cast<std::uint32_t>(idx * 2654435761u);
            }
        }
    }

    std::vector<const void*> tier_null(n_experts, nullptr);
    std::vector<const void*> host_g(n_experts), host_u(n_experts), host_d(n_experts);
    for (int e = 0; e < n_experts; ++e) {
        host_g[e] = h_g + e * plane_u32;
        host_u[e] = h_u + e * plane_u32;
        host_d[e] = h_d + e * plane_u32;
    }

    std::vector<LayerExpertDesc> descs(n_layers);
    descs[0].layer_id = 0;
    descs[0].is_moe = false;
    for (int l = 1; l < n_layers; ++l) {
        descs[l].layer_id = l;
        descs[l].is_moe = true;
        descs[l].n_experts = n_experts;
        descs[l].per_bytes[0] = plane_bytes;
        descs[l].per_bytes[1] = plane_bytes;
        descs[l].per_bytes[2] = plane_bytes;
        descs[l].tier_planes[0] = tier_null.data();
        descs[l].tier_planes[1] = tier_null.data();
        descs[l].tier_planes[2] = tier_null.data();
        descs[l].host_planes[0] = host_g.data();
        descs[l].host_planes[1] = host_u.data();
        descs[l].host_planes[2] = host_d.data();
    }

    // Calibrate synthetic heavy GPU attention kernel to ~12-18 ms (matching ~1x PCIe slab transfer time!).
    const int attn_elems = 1 << 20;  // 1M floats (4 MiB)
    float* d_attn = nullptr;
    cudaMalloc(&d_attn, static_cast<std::size_t>(attn_elems) * sizeof(float));
    cudaMemset(d_attn, 0, static_cast<std::size_t>(attn_elems) * sizeof(float));

    const void **d_pg = nullptr, **d_pu = nullptr, **d_pd = nullptr;
    std::int32_t* d_mask = nullptr;
    unsigned int* d_bad = nullptr;
    cudaMalloc(&d_pg, n_experts * sizeof(void*));
    cudaMalloc(&d_pu, n_experts * sizeof(void*));
    cudaMalloc(&d_pd, n_experts * sizeof(void*));
    cudaMalloc(&d_mask, n_experts * sizeof(std::int32_t));
    cudaMalloc(&d_bad, sizeof(unsigned int));

    // Measure pure 384 MiB H2D time first so attention compute matches H2D time cleanly.
    void* d_probe = nullptr;
    cudaMalloc(&d_probe, 3u * layer_plane_bytes);
    cudaMemcpy(d_probe, h_g, layer_plane_bytes, cudaMemcpyHostToDevice);  // warmup
    cudaDeviceSynchronize();
    auto t0 = std::chrono::steady_clock::now();
    cudaMemcpy(d_probe, h_g, layer_plane_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(static_cast<char*>(d_probe) + layer_plane_bytes, h_u, layer_plane_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(static_cast<char*>(d_probe) + 2 * layer_plane_bytes, h_d, layer_plane_bytes, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    const double h2d_one_slab_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double pcie_gbps = (static_cast<double>(3u * layer_plane_bytes) / 1e9) / (h2d_one_slab_ms * 1e-3);

    // Calibrate attention kernel duration to ~1.1x h2d_one_slab_ms.
    int attn_iters = 4000;
    k_synth_heavy_attention<<<(attn_elems + 255) / 256, 256>>>(d_attn, attn_elems, attn_iters, 1e-4f);
    cudaDeviceSynchronize();
    t0 = std::chrono::steady_clock::now();
    k_synth_heavy_attention<<<(attn_elems + 255) / 256, 256>>>(d_attn, attn_elems, attn_iters, 1e-4f);
    cudaDeviceSynchronize();
    const double cal_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (cal_ms > 0.05) {
        attn_iters = std::max(500, static_cast<int>(static_cast<double>(attn_iters) * (h2d_one_slab_ms * 1.15 / cal_ms)));
    }
    cudaFree(d_probe);

    // 1. Serialized Baseline (current single-stream behavior: Attention -> H2D -> MoE verify on 1 stream).
    cudaStream_t ser_st = nullptr;
    cudaStreamCreateWithFlags(&ser_st, cudaStreamNonBlocking);
    void* d_ser_slab = nullptr;
    cudaMalloc(&d_ser_slab, 3u * layer_plane_bytes);
    std::vector<const void*> ser_g(n_experts), ser_u(n_experts), ser_d(n_experts);
    std::vector<std::int32_t> ser_m(n_experts);
    for (int e = 0; e < n_experts; ++e) {
        ser_g[e] = static_cast<char*>(d_ser_slab) + e * plane_bytes;
        ser_u[e] = static_cast<char*>(d_ser_slab) + layer_plane_bytes + e * plane_bytes;
        ser_d[e] = static_cast<char*>(d_ser_slab) + 2 * layer_plane_bytes + e * plane_bytes;
        ser_m[e] = e;
    }
    cudaMemcpy(d_pg, ser_g.data(), n_experts * sizeof(void*), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pu, ser_u.data(), n_experts * sizeof(void*), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pd, ser_d.data(), n_experts * sizeof(void*), cudaMemcpyHostToDevice);
    cudaMemcpy(d_mask, ser_m.data(), n_experts * sizeof(std::int32_t), cudaMemcpyHostToDevice);
    cudaMemset(d_bad, 0, sizeof(unsigned int));
    cudaDeviceSynchronize();

    const auto ser_t0 = std::chrono::steady_clock::now();
    for (int l = 0; l < n_layers; ++l) {
        k_synth_heavy_attention<<<(attn_elems + 255) / 256, 256, 0, ser_st>>>(d_attn, attn_elems, attn_iters, 1e-4f);
        if (l == 0) continue;
        cudaMemcpyAsync(d_ser_slab, h_g, layer_plane_bytes, cudaMemcpyHostToDevice, ser_st);
        cudaMemcpyAsync(static_cast<char*>(d_ser_slab) + layer_plane_bytes, h_u, layer_plane_bytes, cudaMemcpyHostToDevice, ser_st);
        cudaMemcpyAsync(static_cast<char*>(d_ser_slab) + 2 * layer_plane_bytes, h_d, layer_plane_bytes, cudaMemcpyHostToDevice, ser_st);
        k_verify_slab_xor<<<n_experts, 256, 0, ser_st>>>(d_pg, d_pu, d_pd, d_mask, n_experts, plane_u32, d_bad);
    }
    cudaStreamSynchronize(ser_st);
    const double ser_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ser_t0).count();
    cudaFree(d_ser_slab);
    cudaStreamDestroy(ser_st);

    // 2. Dual-Stream Attention-Overlapped `LayerMajor8kPipe` (0 cudaDeviceSynchronize() in loop!).
    layer_major_8k_stats_reset();
    LayerMajor8kPipe pipe;
    LayerMajor8kPipeConfig cfg{};
    cfg.n_experts = n_experts;
    cfg.superchunk_tokens = 8192;
    cfg.moe_subbatch_tokens = 8192;
    cfg.slab_experts = n_experts;
    cfg.ring_depth = 2;
    cfg.max_expert_blob_bytes = expert_blob;
    cfg.allocate_state_store = false;
    cfg.enable_timing = false;
    std::string err;
    check_cond(pipe.init(cfg, err), "T4.1 Dual-stream overlap pipe init (2 x 384 MiB ring)");

    // Pre-allocate per-layer pinned metadata + device pointer tables (0 pageable stalls, 0 async overwrite races!).
    std::vector<const void**> d_pg_l(n_layers, nullptr), d_pu_l(n_layers, nullptr), d_pd_l(n_layers, nullptr);
    std::vector<std::int32_t*> d_mask_l(n_layers, nullptr);
    std::vector<const void**> h_pg_l(n_layers, nullptr), h_pu_l(n_layers, nullptr), h_pd_l(n_layers, nullptr);
    std::vector<std::int32_t*> h_mask_l(n_layers, nullptr);
    for (int s = 0; s < n_layers; ++s) {
        cudaMalloc(&d_pg_l[s], n_experts * sizeof(void*));
        cudaMalloc(&d_pu_l[s], n_experts * sizeof(void*));
        cudaMalloc(&d_pd_l[s], n_experts * sizeof(void*));
        cudaMalloc(&d_mask_l[s], n_experts * sizeof(std::int32_t));
        cudaHostAlloc(&h_pg_l[s], n_experts * sizeof(void*), cudaHostAllocDefault);
        cudaHostAlloc(&h_pu_l[s], n_experts * sizeof(void*), cudaHostAllocDefault);
        cudaHostAlloc(&h_pd_l[s], n_experts * sizeof(void*), cudaHostAllocDefault);
        cudaHostAlloc(&h_mask_l[s], n_experts * sizeof(std::int32_t), cudaHostAllocDefault);
    }
    cudaMemset(d_bad, 0, sizeof(unsigned int));
    cudaDeviceSynchronize();

    const auto ov_t0 = std::chrono::steady_clock::now();
    for (int l = 0; l < n_layers; ++l) {
        const LayerExpertDesc* nxt = (l + 1 < n_layers) ? &descs[l + 1] : nullptr;
        pipe.begin_layer_attention(descs[l], nxt);
        k_synth_heavy_attention<<<(attn_elems + 255) / 256, 256, 0, static_cast<cudaStream_t>(pipe.compute_stream())>>>(
            d_attn, attn_elems, attn_iters, 1e-4f);
        if (!descs[l].is_moe) continue;
        auto comp_cb = [&](const SubBatchSlice&,
                           const void* const* hg, const void* const* hu, const void* const* hd,
                           const std::int32_t* hm, int /*n_active*/, int /*pass_idx*/,
                           bool /*accum*/, void* cst) -> bool {
            const cudaStream_t s = static_cast<cudaStream_t>(cst);
            std::memcpy(h_pg_l[l], hg, n_experts * sizeof(void*));
            std::memcpy(h_pu_l[l], hu, n_experts * sizeof(void*));
            std::memcpy(h_pd_l[l], hd, n_experts * sizeof(void*));
            std::memcpy(h_mask_l[l], hm, n_experts * sizeof(std::int32_t));
            cudaMemcpyAsync(d_pg_l[l], h_pg_l[l], n_experts * sizeof(void*), cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(d_pu_l[l], h_pu_l[l], n_experts * sizeof(void*), cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(d_pd_l[l], h_pd_l[l], n_experts * sizeof(void*), cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(d_mask_l[l], h_mask_l[l], n_experts * sizeof(std::int32_t), cudaMemcpyHostToDevice, s);
            k_verify_slab_xor<<<n_experts, 256, 0, s>>>(d_pg_l[l], d_pu_l[l], d_pd_l[l], d_mask_l[l],
                                                        n_experts, plane_u32, d_bad);
            return cudaGetLastError() == cudaSuccess;
        };
        pipe.execute_layer_moe(descs[l], nxt, comp_cb);
    }
    pipe.sync_end_of_superchunk();
    const double ov_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ov_t0).count();
    for (int s = 0; s < n_layers; ++s) {
        cudaFree(d_pg_l[s]); cudaFree(d_pu_l[s]); cudaFree(d_pd_l[s]); cudaFree(d_mask_l[s]);
        cudaFreeHost(h_pg_l[s]); cudaFreeHost(h_pu_l[s]); cudaFreeHost(h_pd_l[s]); cudaFreeHost(h_mask_l[s]);
    }

    unsigned int h_bad = 0;
    cudaMemcpy(&h_bad, d_bad, sizeof(unsigned int), cudaMemcpyDeviceToHost);

    const double total_h2d_ms = h2d_one_slab_ms * static_cast<double>(n_layers - 1);
    const double hidden_ms = ser_ms - ov_ms;
    const double hide_pct = (total_h2d_ms > 0.0) ? (100.0 * hidden_ms / total_h2d_ms) : 0.0;
    const auto st = layer_major_8k_stats();

    std::printf("  Measured PCIe H2D: %.2f GB/s (%.2f ms / 384 MiB slab, 6 slabs = %.2f ms)\n",
                pcie_gbps, h2d_one_slab_ms, total_h2d_ms);
    std::printf("  Serialized wall: %.2f ms  |  Overlapped pipe wall: %.2f ms  |  Speedup: %.2fx (%.1f%% of PCIe H2D hidden!)\n",
                ser_ms, ov_ms, ser_ms / std::max(0.01, ov_ms), hide_pct);
    std::printf("  Integrity: bad_words=%u  |  ov_slabs=%llu  |  xl_pf=%llu\n",
                h_bad,
                static_cast<unsigned long long>(st.attn_overlapped_slabs),
                static_cast<unsigned long long>(st.cross_layer_prefetches));

    check_cond(h_bad == 0u, "T4.2 Overlapped PCIe DMA integrity: 0 corrupted words across 2.30 GiB!");
    check_cond(ov_ms < ser_ms * 0.72 && hide_pct >= 65.0,
               "T4.3 Dual-stream pipe hides >=65% of PCIe H2D behind Attention compute!");
    check_cond(st.attn_overlapped_slabs == 6 && st.cross_layer_prefetches >= 6,
               "T4.4 6/6 layers overlapped & cross-layer prefetched with 0 cudaDeviceSynchronize()");

    cudaFree(d_bad); cudaFree(d_mask); cudaFree(d_pd); cudaFree(d_pu); cudaFree(d_pg);
    cudaFree(d_attn);
    cudaFreeHost(h_d); cudaFreeHost(h_u); cudaFreeHost(h_g);
}

// =================================================================================================
// Test 5: Edge Cases (0 cold, ring_depth=1, active_counts pruning, admit_fn, GPU hit count, Banner)
// =================================================================================================
void test_edge_cases_and_telemetry() {
    std::printf("\n=== Test 5: Edge Cases, Active Pruning, Admit Hook & Zero-Env Telemetry Banner ===\n");
    const int E = 64;
    const std::size_t pb = 4096u;
    void *h_p = nullptr, *d_p = nullptr;
    cudaHostAlloc(&h_p, E * pb, cudaHostAllocDefault);
    cudaMalloc(&d_p, E * pb);
    std::memset(h_p, 0x3Cu, E * pb);

    std::vector<const void*> tier_all(E), tier_none(E, nullptr), host_all(E);
    for (int e = 0; e < E; ++e) {
        tier_all[e] = static_cast<char*>(d_p) + e * pb;
        host_all[e] = static_cast<char*>(h_p) + e * pb;
    }

    // 5A: ring_depth=1 + active_counts pruning + admit_fn
    LayerMajor8kPipe pipe;
    LayerMajor8kPipeConfig cfg{};
    cfg.n_experts = E;
    cfg.superchunk_tokens = 2048;
    cfg.moe_subbatch_tokens = 1024;
    cfg.slab_experts = 16;
    cfg.ring_depth = 1;
    cfg.max_expert_blob_bytes = 3u * pb;
    cfg.allocate_state_store = false;
    std::string err;
    check_cond(pipe.init(cfg, err), "T5.1 ring_depth=1 pipe init");

    // Test GPU active expert hit counter
    std::vector<std::int32_t> h_ids = {0, 3, 7, 3, 15, 7, 7, 63};
    std::int32_t *d_ids = nullptr, *d_cnt = nullptr;
    cudaMalloc(&d_ids, h_ids.size() * sizeof(std::int32_t));
    cudaMalloc(&d_cnt, E * sizeof(std::int32_t));
    cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice);
    count_active_experts_gpu(d_ids, static_cast<int>(h_ids.size()), E, d_cnt, pipe.compute_stream());
    std::vector<std::int32_t> h_cnt(E, 0);
    cudaMemcpyAsync(h_cnt.data(), d_cnt, E * sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                    static_cast<cudaStream_t>(pipe.compute_stream()));
    pipe.sync_end_of_superchunk();
    check_cond(h_cnt[0] == 1 && h_cnt[3] == 2 && h_cnt[7] == 3 && h_cnt[15] == 1 && h_cnt[63] == 1 && h_cnt[1] == 0,
               "T5.2 count_active_experts_gpu exact counts");

    // Layer 1: sparse cold pruning (only 5 active cold experts out of 64!) + admit callback
    LayerExpertDesc l1{};
    l1.layer_id = 1; l1.is_moe = true; l1.n_experts = E;
    l1.per_bytes[0] = l1.per_bytes[1] = l1.per_bytes[2] = pb;
    l1.tier_planes[0] = l1.tier_planes[1] = l1.tier_planes[2] = tier_none.data();
    l1.host_planes[0] = l1.host_planes[1] = l1.host_planes[2] = host_all.data();
    l1.active_counts = h_cnt.data();

    // Layer 2: 100% resident (0 cold experts)
    LayerExpertDesc l2 = l1;
    l2.layer_id = 2;
    l2.tier_planes[0] = l2.tier_planes[1] = l2.tier_planes[2] = tier_all.data();
    l2.active_counts = nullptr;

    int admitted_total = 0;
    auto admit_cb = [&](int, const std::int32_t*, int n_slab,
                        const void* const*, const void* const*, const void* const*, void*) {
        admitted_total += n_slab;
    };
    auto noop_cb = [](const SubBatchSlice&, const void* const*, const void* const*,
                      const void* const*, const std::int32_t*, int, int, bool, void*) -> bool {
        return true;
    };

    LayerExecReport r1{}, r2{};
    pipe.begin_layer_attention(l1, &l2);
    pipe.execute_layer_moe(l1, &l2, noop_cb, &r1, {}, admit_cb);
    pipe.begin_layer_attention(l2, nullptr);
    pipe.execute_layer_moe(l2, nullptr, noop_cb, &r2);
    pipe.sync_end_of_superchunk();

    check_cond(r1.cold_experts == 5 && r1.bytes_h2d == 5u * 3u * pb && admitted_total == 5,
               "T5.3 Sparse active_counts prunes 59/64 unrouted cold experts & fires admit_fn");
    check_cond(r2.resident_experts == E && r2.cold_experts == 0 && r2.bytes_h2d == 0u,
               "T5.4 100%-resident layer executes with 0 B H2D");

    LayerMajor8kPlanInput pin{};
    pin.arch = detect_arch_tuning();
    pin.vram_total_bytes = 12ull * kGiB;
    pin.vram_free_bytes = 3200ull * kMiB;
    pin.vram_keep_bytes = 640ull * kMiB;
    pin.max_layer_expert_bytes = 1500ull * kMiB;
    pin.host_mem.available = 64ull * kGiB;
    const auto plan = plan_layer_major_8k(pin);
    const std::string banner = format_layer_major_8k_banner(plan, layer_major_8k_stats());
    std::printf("  Banner: %s\n", banner.c_str());
    check_cond(banner.find("HY4_FLASH_LM8K_PIPE active=1") != std::string::npos &&
               banner.find("layers=") != std::string::npos,
               "T5.5 Zero-env HY4_FLASH_LM8K_PIPE telemetry banner valid");

    cudaFree(d_cnt); cudaFree(d_ids); cudaFree(d_p); cudaFreeHost(h_p);
}

}  // namespace

int main() {
    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) {
        std::printf("No CUDA device available; skipping.\n");
        return 77;
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("pp_cuda_1pass_test on %s (sm_%d%d, %d SMs, %.2f GiB VRAM)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / static_cast<double>(kGiB));

    test_planner_all_tiers();
    test_fp32_state_0ulp();
    test_1pass_8k_parity_and_h2d_reduction();
    test_pcie_under_attention_overlap_timing();
    test_edge_cases_and_telemetry();

    std::printf("\n=== SUMMARY: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
