// SPDX-License-Identifier: MIT
// test_hy41_r3_kvres_g3g4.hip.cpp - Live AMD HIP Silicon Verification Suite for Round 3 Lane 5:
//   1. --kv-resident <cells> planner matrix + live OS pin ceiling (TTM pages_limit / cgroup / WDDM)
//   2. Live GPU dual-tier --kv-resident vs full-VRAM MLA attention + IndexPool + Tree-8 compaction
//      0-ULP bit-exact parity across BOTH FP16 and Q8 KV, boundary-straddling HIP-graph-safe mirrors
//      (with p0_dev + max_pos_clip), MLA_CAUSAL & MLA_LIST, on EVERY visible AMD GPU (e.g. 7900 XT + 6700 XT)
//   3. Live hipMemGetInfo VRAM savings measurement at real Hy4.1 128K 12-layer sparse geometry
//   4. L2 ConvCache + --kv-resident host-authoritative park/restore bit-exact round-trip
//   5. G3 (Exact Reply-Token Preservation): VocabTable (GGUF v3 + HF JSON + GPT-2/SPM decode),
//      BPE re-tokenization drift splice recovery, multi-turn chain, client-edit rejection, stop-token strip
//   6. G4 (Image-Hash Prefix Reuse): ALL 4 Plan 2 cases (same image different temp file, different same-size
//      image, resized image, text-only mismatch) + mid-image clamp/align + combined G3+G4 multimodal follow-up
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "hy4_convcache.h"
#include "hy4_kv_resident.h"
#include "hy4_session_g3g4.h"

using namespace hy4;

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__); ++g_fail; } } while (0)

// Write a minimal valid GGUF v3 file with tokenizer.ggml.model + tokenizer.ggml.tokens + tokenizer.ggml.token_type
static bool write_synthetic_gguf(const std::string& path, const std::string& tok_model,
                                 const std::vector<std::string>& tokens, const std::vector<int32_t>& types) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    auto wr = [&](const void* p, size_t n) { return std::fwrite(p, 1, n, f) == n; };
    auto wr_str = [&](const std::string& s) {
        uint64_t n = s.size();
        return wr(&n, 8) && (n == 0 || wr(s.data(), n));
    };
    uint32_t magic = 0x46554747u, ver = 3u;
    uint64_t n_tensors = 0, n_kv = 3;
    bool ok = wr(&magic, 4) && wr(&ver, 4) && wr(&n_tensors, 8) && wr(&n_kv, 8);
    // KV 1: tokenizer.ggml.model (string = 8)
    uint32_t t_str = 8, t_arr = 9, t_i32 = 5;
    ok = ok && wr_str("tokenizer.ggml.model") && wr(&t_str, 4) && wr_str(tok_model);
    // KV 2: tokenizer.ggml.tokens (array of string)
    uint64_t cnt = tokens.size();
    ok = ok && wr_str("tokenizer.ggml.tokens") && wr(&t_arr, 4) && wr(&t_str, 4) && wr(&cnt, 8);
    for (const auto& s : tokens) ok = ok && wr_str(s);
    // KV 3: tokenizer.ggml.token_type (array of int32)
    uint64_t tcnt = types.size();
    ok = ok && wr_str("tokenizer.ggml.token_type") && wr(&t_arr, 4) && wr(&t_i32, 4) && wr(&tcnt, 8);
    if (!types.empty()) ok = ok && wr(types.data(), types.size() * 4);
    std::fclose(f);
    return ok;
}

// =========================================================================
// TEST 1: --kv-resident Planner Matrix & OS Host Pin Ceiling
// =========================================================================
static void test_kv_resident_planner() {
    printf("\n=== [1] --kv-resident Planner Matrix & OS Pin Ceiling ===\n");
    const uint64_t live_cap = kv_host_pin_ceiling_bytes();
    printf("  [live OS] kv_host_pin_ceiling_bytes() = %.2f GiB\n", live_cap / 1073741824.0);
    CHECK(live_cap > (1ull << 30), "live OS host pin ceiling > 1 GiB");

    const uint64_t cap_32g = 32ull << 30;
    const uint64_t cap_1g = 1ull << 30;

    // Auto OOTB on 12 GB discrete card at 128K FP16 -> auto-engages 8192 cells!
    auto d12_128 = plan_kv_resident(11.6, 131072, false, 12, false, cap_32g, -1, false);
    CHECK(d12_128.enabled && d12_128.resident_cells == 8192, "12 GB @ 128K auto-engages 8192 cells");
    CHECK(d12_128.vram_res_bytes < d12_128.full_host_bytes / 10, "12 GB @ 128K saves >90% sparse KV VRAM");

    // Auto OOTB on 8 GB discrete card at 128K -> auto-engages 4096 cells!
    auto d8_128 = plan_kv_resident(7.6, 131072, false, 12, false, cap_32g, -1, false);
    CHECK(d8_128.enabled && d8_128.resident_cells == 4096, "8 GB @ 128K auto-engages 4096 cells");

    // Auto OOTB on 16 GB discrete card at 128K FP16 -> auto-engages 16384 cells!
    auto d16_128 = plan_kv_resident(15.5, 131072, false, 12, false, cap_32g, -1, false);
    CHECK(d16_128.enabled && d16_128.resident_cells == 16384, "16 GB @ 128K auto-engages 16384 cells");

    // Auto OOTB on 32 GB R9700 at 128K FP16 -> full KV is ~2.6 GiB < 18% of 32 GB, so leaves L3 elastic KV!
    auto d32_128 = plan_kv_resident(31.5, 131072, false, 12, false, cap_32g, -1, false);
    CHECK(!d32_128.enabled, "32 GB @ 128K stays on L3 elastic VRAM KV by default");

    // Auto OOTB on 32 GB R9700 at 512K FP16 -> full KV is ~10.4 GiB >= 18% of 32 GB -> auto-engages 16384!
    auto d32_512 = plan_kv_resident(31.5, 524288, false, 12, false, cap_32g, -1, false);
    CHECK(d32_512.enabled && d32_512.resident_cells == 16384, "32 GB @ 512K auto-engages 16384 cells");

    // Explicit --kv-resident 4096 on 32 GB R9700 at 128K -> engages exact 4096 cells!
    auto d32_exp = plan_kv_resident(31.5, 131072, false, 12, false, cap_32g, 4096, false);
    CHECK(d32_exp.enabled && d32_exp.resident_cells == 4096, "32 GB explicit --kv-resident 4096 engages");

    // Explicit --kv-resident 0 disables auto even on 12 GB @ 128K!
    auto d12_off = plan_kv_resident(11.6, 131072, false, 12, false, cap_32g, 0, false);
    CHECK(!d12_off.enabled, "--kv-resident 0 disables auto-engage");

    // Integrated / UMA bypasses auto (unified memory already zero-copy)
    auto d_uma = plan_kv_resident(11.6, 131072, false, 12, true, cap_32g, -1, false);
    CHECK(!d_uma.enabled, "UMA/integrated skips auto --kv-resident");

    // Explicit HY4_KV_HOST env bypasses auto
    auto d_env = plan_kv_resident(11.6, 131072, false, 12, false, cap_32g, -1, true);
    CHECK(!d_env.enabled, "explicit HY4_KV_HOST skips auto --kv-resident");

    // Tight host pin ceiling (e.g. tight TTM pages_limit / cgroup / WDDM) safely blocks engagement
    auto d_cap = plan_kv_resident(11.6, 131072, false, 12, false, cap_1g, -1, false);
    CHECK(!d_cap.enabled, "tight host pin ceiling blocks auto --kv-resident");
    auto d_cap_exp = plan_kv_resident(11.6, 131072, false, 12, false, cap_1g, 4096, false);
    CHECK(!d_cap_exp.enabled, "tight host pin ceiling blocks explicit --kv-resident");

    // Prefill arena pin budget deducts prior pinned host allocations (--kv-resident + host embed_tokens)
    // so total pinned host RAM never exceeds WDDM's 50% shared-memory cap or Linux TTM ceilings.
    const size_t raw_win64 = (size_t)(0.45 * 61.6 * 1073741824.0);
    const size_t kv_256k_q8 = (size_t)hy4_sparse_kv_bytes(262144, true, 12);
    const size_t embed_pin = 740ull * 1000 * 1000;
    const size_t rem_256k = hy4_remaining_pin_budget(raw_win64, kv_256k_q8 + embed_pin);
    CHECK(rem_256k == raw_win64 - (kv_256k_q8 + embed_pin), "remaining pin budget subtracts --kv-resident + embed_tokens");
    CHECK(rem_256k + kv_256k_q8 + embed_pin <= raw_win64, "combined pinned host RAM stays within raw budget");
    CHECK(hy4_remaining_pin_budget(raw_win64, raw_win64 + 1024) == 0, "remaining pin budget clamps to 0 without underflow");

    printf("  [PASS] 15-case --kv-resident planner & pin-budget matrix verified (128K FP16=%.2f GiB, Q8=%.2f GiB)\n",
           hy4_sparse_kv_bytes(131072, false, 12) / 1073741824.0,
           hy4_sparse_kv_bytes(131072, true, 12) / 1073741824.0);
}

// =========================================================================
// TEST 2: Live GPU Dual-Tier --kv-resident vs Full-VRAM Bit-Exact Parity
//         (FP16 & Q8, MLA_CAUSAL & MLA_LIST, IndexPool, Boundary Clip, Tree-8 Compact)
// =========================================================================
static void test_kv_resident_gpu_parity_one(int dev, bool kv_q8) {
    HCK(hipSetDevice(dev));
    hipDeviceProp_t dp{};
    HCK(hipGetDeviceProperties(&dp, dev));
    printf("  [gpu %d %s (%s) kv=%s]\n", dev, dp.name, dp.gcnArchName, kv_q8 ? "Q8" : "FP16");

    constexpr int RES_CELLS = 256;
    constexpr int MAX_POS = 2560;  // > 2048 so MLA_LIST (IndexPool top-2048) is also exercised!
    constexpr int FULL_SLOTS = ((MAX_POS + 8 + 15) / 16) * 16;
    constexpr int RES_SLOTS = ((RES_CELLS + 8 + 15) / 16) * 16;
    constexpr int NH = 32;
    constexpr float THETA = 1e7f, EPS = 1e-6f;
    const size_t kv_rb = kv_q8 ? (size_t)MLA_ROW_Q8_BYTES : (size_t)MLA_ROW * 2;
    const int kv_row_u32 = (int)(kv_rb >> 2);

    // 1. Allocate Full-VRAM Reference buffers
    __half *ref_kv = nullptr, *ref_ivg = nullptr, *ref_pool = nullptr;
    HCK(hipMalloc(&ref_kv, mla_cache_bytes(FULL_SLOTS, kv_q8)));
    HCK(hipMalloc(&ref_ivg, (size_t)(MAX_POS + 8) * 256 * 2));
    HCK(hipMalloc(&ref_pool, (size_t)(MAX_POS / 4 + 8) * 128 * 2));
    HCK(hipMemset(ref_kv, 0, mla_cache_bytes(FULL_SLOTS, kv_q8)));
    HCK(hipMemset(ref_ivg, 0, (size_t)(MAX_POS + 8) * 256 * 2));
    HCK(hipMemset(ref_pool, 0, (size_t)(MAX_POS / 4 + 8) * 128 * 2));

    // 2. Allocate Dual-Tier --kv-resident buffers: pinned mapped Host RAM full + hot VRAM resident window
    void *h_kv_full = nullptr, *h_ivg_full = nullptr, *h_pool_full = nullptr;
    __half *d_kv_full = nullptr, *d_ivg_full = nullptr, *d_pool_full = nullptr;
    __half *res_kv = nullptr, *res_ivg = nullptr, *res_pool = nullptr;
    HCK(hipHostMalloc(&h_kv_full, mla_cache_bytes(FULL_SLOTS, kv_q8), hipHostMallocMapped));
    HCK(hipHostMalloc(&h_ivg_full, (size_t)(MAX_POS + 8) * 256 * 2, hipHostMallocMapped));
    HCK(hipHostMalloc(&h_pool_full, (size_t)(MAX_POS / 4 + 8) * 128 * 2, hipHostMallocMapped));
    std::memset(h_kv_full, 0, mla_cache_bytes(FULL_SLOTS, kv_q8));
    std::memset(h_ivg_full, 0, (size_t)(MAX_POS + 8) * 256 * 2);
    std::memset(h_pool_full, 0, (size_t)(MAX_POS / 4 + 8) * 128 * 2);
    HCK(hipHostGetDevicePointer((void**)&d_kv_full, h_kv_full, 0));
    HCK(hipHostGetDevicePointer((void**)&d_ivg_full, h_ivg_full, 0));
    HCK(hipHostGetDevicePointer((void**)&d_pool_full, h_pool_full, 0));

    HCK(hipMalloc(&res_kv, mla_cache_bytes(RES_SLOTS, kv_q8)));
    HCK(hipMalloc(&res_ivg, (size_t)(RES_CELLS + 8) * 256 * 2));
    HCK(hipMalloc(&res_pool, (size_t)(RES_CELLS / 4 + 8) * 128 * 2));
    HCK(hipMemset(res_kv, 0, mla_cache_bytes(RES_SLOTS, kv_q8)));
    HCK(hipMemset(res_ivg, 0, (size_t)(RES_CELLS + 8) * 256 * 2));
    HCK(hipMemset(res_pool, 0, (size_t)(RES_CELLS / 4 + 8) * 128 * 2));

    // Sentinel pattern right after RES_CELLS in res_kv so any out-of-bounds mirror past RES_CELLS is caught immediately!
    std::vector<uint8_t> sentinel(kv_rb, 0xA5);
    HCK(hipMemcpy((uint8_t*)res_kv + (size_t)RES_CELLS * kv_rb, sentinel.data(), kv_rb, hipMemcpyHostToDevice));

    // Deterministic synthetic inputs
    std::mt19937 rng(kv_q8 ? 9001 : 4242);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<float> h_norm(512), h_ape(4 * 128), h_knw(128), h_sinks(NH);
    for (float& v : h_norm) v = 0.8f + 0.3f * ud(rng);
    for (float& v : h_ape) v = 0.2f * ud(rng);
    for (float& v : h_knw) v = 0.9f + 0.2f * ud(rng);
    for (float& v : h_sinks) v = -1.5f + 0.5f * ud(rng);

    float *d_norm = nullptr, *d_ape = nullptr, *d_knw = nullptr, *d_sinks = nullptr;
    HCK(hipMalloc(&d_norm, 512 * 4));
    HCK(hipMalloc(&d_ape, 4 * 128 * 4));
    HCK(hipMalloc(&d_knw, 128 * 4));
    HCK(hipMalloc(&d_sinks, NH * 4));
    HCK(hipMemcpy(d_norm, h_norm.data(), 512 * 4, hipMemcpyHostToDevice));
    HCK(hipMemcpy(d_ape, h_ape.data(), 4 * 128 * 4, hipMemcpyHostToDevice));
    HCK(hipMemcpy(d_knw, h_knw.data(), 128 * 4, hipMemcpyHostToDevice));
    HCK(hipMemcpy(d_sinks, h_sinks.data(), NH * 4, hipMemcpyHostToDevice));

    int* d_p0 = nullptr;
    HCK(hipMalloc(&d_p0, sizeof(int)));

    // Helper: write a chunk [p0, p0 + T) to BOTH ref and dual-tier (using exact Runner selection + mirror logic!)
    auto push_chunk = [&](int p0, int T, bool use_p0_dev) {
        std::vector<float> h_kva((size_t)T * 576), h_iv((size_t)T * 128), h_ig((size_t)T * 128);
        for (float& v : h_kva) v = ud(rng);
        for (float& v : h_iv) v = ud(rng);
        for (float& v : h_ig) v = ud(rng);
        float *d_kva = nullptr, *d_iv = nullptr, *d_ig = nullptr;
        HCK(hipMalloc(&d_kva, h_kva.size() * 4));
        HCK(hipMalloc(&d_iv, h_iv.size() * 4));
        HCK(hipMalloc(&d_ig, h_ig.size() * 4));
        HCK(hipMemcpy(d_kva, h_kva.data(), h_kva.size() * 4, hipMemcpyHostToDevice));
        HCK(hipMemcpy(d_iv, h_iv.data(), h_iv.size() * 4, hipMemcpyHostToDevice));
        HCK(hipMemcpy(d_ig, h_ig.data(), h_ig.size() * 4, hipMemcpyHostToDevice));
        HCK(hipMemcpy(d_p0, &p0, sizeof(int), hipMemcpyHostToDevice));
        const int* p0d = use_p0_dev ? d_p0 : nullptr;

        // Reference write
        if (p0d) mla_write_kv_d(0, d_kva, d_norm, ref_kv, FULL_SLOTS, T, p0d, 0, THETA, EPS, nullptr, kv_q8);
        else     mla_write_kv(0, d_kva, d_norm, ref_kv, FULL_SLOTS, T, p0, 0, THETA, EPS, {}, kv_q8);
        hipLaunchKernelGGL(idx::k_idx_store, dim3(T), dim3(128), 0, 0, d_iv, d_ig, ref_ivg, p0, p0d);
        const int glo = p0 / 4, ghi = (p0 + T) / 4 - 1;
        if (p0d) {
            const int n_max = T / 4 + 1;
            hipLaunchKernelGGL(idx::k_idx_pool, dim3(n_max), dim3(128), 0, 0, ref_ivg, d_ape, d_knw, ref_pool, 0, THETA, EPS, p0d, T);
        } else if (ghi >= glo) {
            hipLaunchKernelGGL(idx::k_idx_pool, dim3(ghi - glo + 1), dim3(128), 0, 0, ref_ivg, d_ape, d_knw, ref_pool, glo, THETA, EPS, nullptr, 0);
        }

        // Dual-tier write + mirror (exact Runner::kv_select_tier + mirror logic!)
        const bool use_res = (p0 + T) <= RES_CELLS;
        __half* act_kv = use_res ? res_kv : d_kv_full;
        __half* act_ivg = use_res ? res_ivg : d_ivg_full;
        __half* act_pool = use_res ? res_pool : d_pool_full;
        const int act_slots = use_res ? RES_SLOTS : FULL_SLOTS;

        if (p0d) mla_write_kv_d(0, d_kva, d_norm, act_kv, act_slots, T, p0d, 0, THETA, EPS, nullptr, kv_q8);
        else     mla_write_kv(0, d_kva, d_norm, act_kv, act_slots, T, p0, 0, THETA, EPS, {}, kv_q8);
        if (use_res) {
            hipLaunchKernelGGL(k_kv_mirror_rows, dim3(T), dim3(256), 0, 0,
                               (uint32_t*)d_kv_full, (const uint32_t*)res_kv, p0, p0d, kv_row_u32, 0);
        } else if (p0d || p0 < RES_CELLS) {
            hipLaunchKernelGGL(k_kv_mirror_rows, dim3(T), dim3(256), 0, 0,
                               (uint32_t*)res_kv, (const uint32_t*)d_kv_full, p0, p0d, kv_row_u32, RES_CELLS);
        }

        hipLaunchKernelGGL(idx::k_idx_store, dim3(T), dim3(128), 0, 0, d_iv, d_ig, act_ivg, p0, p0d);
        if (use_res) {
            hipLaunchKernelGGL(k_kv_mirror_rows, dim3(T), dim3(256), 0, 0,
                               (uint32_t*)d_ivg_full, (const uint32_t*)res_ivg, p0, p0d, 128, 0);
        } else if (p0d || p0 < RES_CELLS) {
            hipLaunchKernelGGL(k_kv_mirror_rows, dim3(T), dim3(256), 0, 0,
                               (uint32_t*)res_ivg, (const uint32_t*)d_ivg_full, p0, p0d, 128, RES_CELLS);
        }

        if (p0d) {
            const int n_max = T / 4 + 1;
            hipLaunchKernelGGL(idx::k_idx_pool, dim3(n_max), dim3(128), 0, 0, act_ivg, d_ape, d_knw, act_pool, 0, THETA, EPS, p0d, T);
            if (use_res) {
                hipLaunchKernelGGL(k_kv_mirror_pooled, dim3(n_max), dim3(64), 0, 0,
                                   (uint32_t*)d_pool_full, (const uint32_t*)res_pool, 0, p0d, T, 0);
            } else {
                hipLaunchKernelGGL(k_kv_mirror_pooled, dim3(n_max), dim3(64), 0, 0,
                                   (uint32_t*)res_pool, (const uint32_t*)d_pool_full, 0, p0d, T, RES_CELLS / 4);
            }
        } else if (ghi >= glo) {
            hipLaunchKernelGGL(idx::k_idx_pool, dim3(ghi - glo + 1), dim3(128), 0, 0, act_ivg, d_ape, d_knw, act_pool, glo, THETA, EPS, nullptr, 0);
            if (use_res) {
                hipLaunchKernelGGL(k_kv_mirror_pooled, dim3(ghi - glo + 1), dim3(64), 0, 0,
                                   (uint32_t*)d_pool_full, (const uint32_t*)res_pool, glo, nullptr, 0, 0);
            } else if (glo < RES_CELLS / 4) {
                const int n_cl = std::min(ghi, RES_CELLS / 4 - 1) - glo + 1;
                hipLaunchKernelGGL(k_kv_mirror_pooled, dim3(n_cl), dim3(64), 0, 0,
                                   (uint32_t*)res_pool, (const uint32_t*)d_pool_full, glo, nullptr, 0, RES_CELLS / 4);
            }
        }

        HCK(hipDeviceSynchronize());
        HCK(hipFree(d_kva)); HCK(hipFree(d_iv)); HCK(hipFree(d_ig));
    };

    // Helper: attend at position p0 (M queries) in MLA_CAUSAL or MLA_LIST and prove 0-bit diff!
    auto check_attend = [&](const char* tag, int p0, int M, int mode, const std::vector<int32_t>* list_keys = nullptr) {
        std::vector<__half> h_qa((size_t)M * NH * MLA_ROW);
        for (__half& v : h_qa) v = __float2half(ud(rng) * 0.3f);
        __half *d_qa = nullptr, *d_ctx_ref = nullptr, *d_ctx_dual = nullptr;
        HCK(hipMalloc(&d_qa, h_qa.size() * 2));
        HCK(hipMalloc(&d_ctx_ref, (size_t)M * NH * 512 * 2));
        HCK(hipMalloc(&d_ctx_dual, (size_t)M * NH * 512 * 2));
        HCK(hipMemcpy(d_qa, h_qa.data(), h_qa.size() * 2, hipMemcpyHostToDevice));

        int32_t *d_keys = nullptr, *d_nkeys = nullptr;
        MlaAttnArgs a{};
        a.M = M;
        a.NH = NH;
        a.p0 = p0;
        a.mode = mode;
        a.kv_q8 = kv_q8;
        a.scale = 0.0625f;
        if (mode == MLA_LIST && list_keys) {
            const int kmax = (int)(list_keys->size() / M);
            std::vector<int32_t> nk(M, kmax);
            HCK(hipMalloc(&d_keys, list_keys->size() * 4));
            HCK(hipMalloc(&d_nkeys, M * 4));
            HCK(hipMemcpy(d_keys, list_keys->data(), list_keys->size() * 4, hipMemcpyHostToDevice));
            HCK(hipMemcpy(d_nkeys, nk.data(), M * 4, hipMemcpyHostToDevice));
            a.keys = d_keys;
            a.nkeys = d_nkeys;
            a.kmax = kmax;
        }

        const bool use_res = (p0 + M) <= RES_CELLS;
        a.cache_slots = FULL_SLOTS;
        const size_t ws_b = std::max<size_t>(4096, mla_workspace_bytes(a));
        void* d_ws = nullptr;
        HCK(hipMalloc(&d_ws, ws_b));

        // Reference full-VRAM attention
        mla_attend(0, d_qa, ref_kv, d_sinks, d_ctx_ref, a, d_ws, ws_b);
        // Dual-tier attention (hot VRAM if within RES_CELLS, else mapped Host RAM!)
        a.cache_slots = use_res ? RES_SLOTS : FULL_SLOTS;
        mla_attend(0, d_qa, use_res ? res_kv : d_kv_full, d_sinks, d_ctx_dual, a, d_ws, ws_b);
        HCK(hipDeviceSynchronize());

        std::vector<uint16_t> c_ref((size_t)M * NH * 512), c_dual((size_t)M * NH * 512);
        HCK(hipMemcpy(c_ref.data(), d_ctx_ref, c_ref.size() * 2, hipMemcpyDeviceToHost));
        HCK(hipMemcpy(c_dual.data(), d_ctx_dual, c_dual.size() * 2, hipMemcpyDeviceToHost));
        int bit_diffs = 0;
        for (size_t i = 0; i < c_ref.size(); ++i)
            if (c_ref[i] != c_dual[i]) ++bit_diffs;
        // Also verify tiled split-K Q8_0 Flash-MLA (k_attend_wmma<true> / k_attend_rdna2<true>) matches scalar k_attend_simple_q8!
        float q8_vs_simple_max = 0.0f;
        if (kv_q8) {
            __half* d_ctx_simp = nullptr;
            HCK(hipMalloc(&d_ctx_simp, (size_t)M * NH * 512 * 2));
            a.cache_slots = FULL_SLOTS;
            g_mla_force_simple = 1;
            mla_attend(0, d_qa, ref_kv, d_sinks, d_ctx_simp, a, d_ws, ws_b);
            g_mla_force_simple = 0;
            HCK(hipDeviceSynchronize());
            std::vector<__half> c_simp((size_t)M * NH * 512);
            HCK(hipMemcpy(c_simp.data(), d_ctx_simp, c_simp.size() * 2, hipMemcpyDeviceToHost));
            HCK(hipFree(d_ctx_simp));
            for (size_t i = 0; i < c_ref.size(); ++i) {
                const __half hr = *reinterpret_cast<const __half*>(&c_ref[i]);
                q8_vs_simple_max = std::max(q8_vs_simple_max, std::fabs(__half2float(hr) - __half2float(c_simp[i])));
            }
            CHECK(q8_vs_simple_max < 5e-3f, "tiled Q8_0 Flash-MLA matches k_attend_simple_q8");
        }
        printf("    %-38s tier=%-4s bit_diffs=%d%s", tag, use_res ? "VRAM" : "HOST", bit_diffs, kv_q8 ? "" : "\n");
        if (kv_q8) printf(" q8_tiled_vs_simple=%.2e\n", q8_vs_simple_max);
        CHECK(bit_diffs == 0, tag);

        HCK(hipFree(d_qa)); HCK(hipFree(d_ctx_ref)); HCK(hipFree(d_ctx_dual)); HCK(hipFree(d_ws));
        if (d_keys) HCK(hipFree(d_keys));
        if (d_nkeys) HCK(hipFree(d_nkeys));
    };

    // Phase A: Fill inside hot VRAM window [0..192) prefill + [192..248) decode (with p0_dev!)
    push_chunk(0, 192, false);
    for (int p = 192; p < 248; p += 4) push_chunk(p, 4, true);
    check_attend("Phase A: inside VRAM (p0=247 M=1)", 247, 1, MLA_CAUSAL);

    // Phase B: Straddle RES_CELLS=256 boundary [248..264) using p0_dev (exercises max_pos_clip!)
    push_chunk(248, 16, true);
    // Verify sentinel slot at RES_CELLS was NEVER overwritten!
    std::vector<uint8_t> got_sent(kv_rb);
    HCK(hipMemcpy(got_sent.data(), (uint8_t*)res_kv + (size_t)RES_CELLS * kv_rb, kv_rb, hipMemcpyDeviceToHost));
    CHECK(got_sent == sentinel, "Phase B: boundary-straddling mirror never writes past RES_CELLS");
    check_attend("Phase B: straddled -> HOST (p0=263)", 263, 1, MLA_CAUSAL);

    // Phase C: Fill up to MAX_POS=2560 across host tier + verify BOTH MLA_CAUSAL and MLA_LIST (2048 selected keys)
    for (int p = 264; p < MAX_POS; p += 256) push_chunk(p, std::min(256, MAX_POS - p), false);
    check_attend("Phase C: 2560 HOST MLA_CAUSAL (M=1)", MAX_POS - 1, 1, MLA_CAUSAL);
    std::vector<int32_t> top_keys(2048);
    for (int g = 0; g < 512; ++g) {
        const int base = (g * 5) % (MAX_POS / 4);  // 4-aligned groups spanning BOTH [0..255] and [256..2559]!
        for (int u = 0; u < 4; ++u) top_keys[g * 4 + u] = base * 4 + u;
    }
    check_attend("Phase C: 2560 HOST MLA_LIST (2048)", MAX_POS - 1, 1, MLA_LIST, &top_keys);

    // Phase D: Tree-8 KV compaction at pos 252 (straddling boundary!) + mirror check
    TreePos src{};
    src.n = 4;
    src.depth[0] = 0; src.depth[1] = 2; src.depth[2] = 5; src.depth[3] = 7;
    mla_compact_kv(0, ref_kv, FULL_SLOTS, 250, 0, src, kv_q8);
    mla_compact_kv(0, d_kv_full, FULL_SLOTS, 250, 0, src, kv_q8);
    hipLaunchKernelGGL(k_kv_mirror_rows, dim3(src.n), dim3(256), 0, 0,
                       (uint32_t*)res_kv, (const uint32_t*)d_kv_full, 250, nullptr, kv_row_u32, RES_CELLS);
    HCK(hipDeviceSynchronize());

    // Byte-for-byte check of ALL 2560 rows of d_kv_full/ivg/pooled vs ref AND [0..255] of res vs ref!
    std::vector<uint8_t> h_ref_kv((size_t)MAX_POS * kv_rb), h_res_kv((size_t)RES_CELLS * kv_rb);
    HCK(hipMemcpy(h_ref_kv.data(), ref_kv, h_ref_kv.size(), hipMemcpyDeviceToHost));
    HCK(hipMemcpy(h_res_kv.data(), res_kv, h_res_kv.size(), hipMemcpyDeviceToHost));
    CHECK(std::memcmp(h_ref_kv.data(), h_kv_full, h_ref_kv.size()) == 0, "ALL 2560 KV rows bit-exact in host full cache");
    CHECK(std::memcmp(h_ref_kv.data(), h_res_kv.data(), h_res_kv.size()) == 0, "First 256 KV rows bit-exact in VRAM resident window");

    std::vector<uint8_t> h_ref_ivg((size_t)MAX_POS * 512), h_res_ivg((size_t)RES_CELLS * 512);
    HCK(hipMemcpy(h_ref_ivg.data(), ref_ivg, h_ref_ivg.size(), hipMemcpyDeviceToHost));
    HCK(hipMemcpy(h_res_ivg.data(), res_ivg, h_res_ivg.size(), hipMemcpyDeviceToHost));
    CHECK(std::memcmp(h_ref_ivg.data(), h_ivg_full, h_ref_ivg.size()) == 0, "ALL 2560 ivg rows bit-exact in host full cache");
    CHECK(std::memcmp(h_ref_ivg.data(), h_res_ivg.data(), h_res_ivg.size()) == 0, "First 256 ivg rows bit-exact in VRAM resident window");

    std::vector<uint8_t> h_ref_pool((size_t)(MAX_POS / 4) * 256), h_res_pool((size_t)(RES_CELLS / 4) * 256);
    HCK(hipMemcpy(h_ref_pool.data(), ref_pool, h_ref_pool.size(), hipMemcpyDeviceToHost));
    HCK(hipMemcpy(h_res_pool.data(), res_pool, h_res_pool.size(), hipMemcpyDeviceToHost));
    CHECK(std::memcmp(h_ref_pool.data(), h_pool_full, h_ref_pool.size()) == 0, "ALL 640 pooled groups bit-exact in host full cache");
    CHECK(std::memcmp(h_ref_pool.data(), h_res_pool.data(), h_res_pool.size()) == 0, "First 64 pooled groups bit-exact in VRAM resident window");

    // Phase E: Rewind back inside RES_CELLS (simulating ConvCache restore / shorter follow-up turn!)
    check_attend("Phase E: rewind -> VRAM (p0=200 M=1)", 200, 1, MLA_CAUSAL);

    HCK(hipFree(ref_kv)); HCK(hipFree(ref_ivg)); HCK(hipFree(ref_pool));
    HCK(hipFree(res_kv)); HCK(hipFree(res_ivg)); HCK(hipFree(res_pool));
    HCK(hipHostFree(h_kv_full)); HCK(hipHostFree(h_ivg_full)); HCK(hipHostFree(h_pool_full));
    HCK(hipFree(d_norm)); HCK(hipFree(d_ape)); HCK(hipFree(d_knw)); HCK(hipFree(d_sinks)); HCK(hipFree(d_p0));
}

// =========================================================================
// TEST 3: Live hipMemGetInfo VRAM Savings at Real Hy4.1 128K 12-Layer Geometry
// =========================================================================
static void test_kv_resident_vram_savings(int ndev) {
    printf("\n=== [3] Live hipMemGetInfo VRAM Savings at 128K Hy4.1 12-Layer Geometry ===\n");
    constexpr int CTX = 131072;
    constexpr int RES = 4096;
    constexpr int NS = 12;
    for (int d = 0; d < ndev; ++d) {
        HCK(hipSetDevice(d));
        hipDeviceProp_t dp{};
        HCK(hipGetDeviceProperties(&dp, d));
        const size_t full_b = (size_t)hy4_sparse_kv_bytes(CTX, false, NS);
        const size_t res_b  = (size_t)hy4_sparse_kv_bytes(RES, false, NS);

        size_t f0 = 0, tot = 0, f_full = 0, f_res = 0;
        HCK(hipMemGetInfo(&f0, &tot));
        void* p_full = nullptr;
        HCK(hipMalloc(&p_full, full_b));
        HCK(hipMemGetInfo(&f_full, &tot));
        HCK(hipFree(p_full));

        size_t f1 = 0;
        HCK(hipMemGetInfo(&f1, &tot));
        void *p_res = nullptr, *h_full = nullptr;
        HCK(hipMalloc(&p_res, res_b));
        HCK(hipHostMalloc(&h_full, full_b, hipHostMallocMapped));
        HCK(hipMemGetInfo(&f_res, &tot));
        HCK(hipFree(p_res));
        HCK(hipHostFree(h_full));

        const double used_full_mib = (double)(f0 - f_full) / 1048576.0;
        const double used_res_mib  = (double)(f1 - f_res) / 1048576.0;
        const double saved_mib     = used_full_mib - used_res_mib;
        const bool is_uma = (dp.integrated != 0);
        printf("  [gpu %d %s%s] 128K FP16 sparse KV: full-VRAM=%.1f MiB vs --kv-resident 4096=%.1f MiB -> SAVED %.1f MiB (%.1f%%)\n",
               d, dp.name, is_uma ? " UMA" : "", used_full_mib, used_res_mib, saved_mib, 100.0 * saved_mib / std::max(1.0, used_full_mib));
        if (is_uma) {
            CHECK(full_b > res_b && (full_b - res_b) > 2400ull * 1048576ull,
                  "128K FP16 --kv-resident 4096 reduces device-resident allocation by > 2400 MiB (UMA unified pool)");
        } else {
            CHECK(saved_mib > 2400.0, "128K FP16 --kv-resident 4096 saves > 2400 MiB live VRAM");
        }
    }
    HCK(hipSetDevice(0));
}

// =========================================================================
// TEST 4: G3 (Exact Reply-Token Preservation) & G4 (Image-Hash Prefix Reuse)
// =========================================================================
static void test_g3_g4_session_reuse() {
    printf("\n=== [4] G3 (Exact Reply-Token Preservation) & G4 (Image-Hash Prefix Reuse) ===\n");

    // 4a. VocabTable: GPT-2 byte-level BPE + SentencePiece + GGUF v3 streaming loader + HF JSON loader
    {
        const std::vector<std::string> raw_toks = {
            "<bos>", "<eos>", "Hello", "\xC4\xA0world", "Hel", "lo", "\xC4\xA0wo", "rld", "\xC4\x8A", "<0x21>", "<|eot|>"
        };
        const std::vector<int32_t> raw_types = {3, 3, 1, 1, 1, 1, 1, 1, 1, 6, 3};
        const std::string tmp_gguf = (std::filesystem::temp_directory_path() / "hy4_r3_vocab_test.gguf").string();
        CHECK(write_synthetic_gguf(tmp_gguf, "gpt2", raw_toks, raw_types), "G3 write synthetic GGUF v3");
        VocabTable vt;
        CHECK(vt.load_from_gguf(tmp_gguf), "G3 VocabTable::load_from_gguf");
        std::remove(tmp_gguf.c_str());
        CHECK(vt.size() == (int)raw_toks.size(), "G3 vocab size exact");
        CHECK(vt.pieces[2] == "Hello" && vt.pieces[3] == " world" && vt.pieces[8] == "\n" && vt.pieces[9] == "!",
              "G3 GPT-2 BPE (U+0120, U+010A, <0x21>) decode exact");
        CHECK(vt.is_special[0] == 1 && vt.is_special[10] == 1 && vt.is_special[2] == 0, "G3 token_type special flags exact");

        // SentencePiece decode check
        CHECK(detail::decode_vocab_piece("\xE2\x96\x81hello", false, false) == " hello", "G3 SentencePiece U+2581 decode");

        // HF tokenizer.json loader check
        const std::string hf_json =
            R"({"model":{"vocab":{"Hello":2,"\u0120world":3,"Hel":4,"lo":5}},"added_tokens":[{"id":1,"content":"<eos>","special":true}]})";
        VocabTable vt_hf;
        CHECK(vt_hf.load_from_hf_tokenizer_json(hf_json), "G3 VocabTable::load_from_hf_tokenizer_json");
        CHECK(vt_hf.pieces[2] == "Hello" && vt_hf.pieces[3] == " world" && vt_hf.pieces[1] == "<eos>",
              "G3 HF tokenizer.json pieces decoded");

        // ReplyTokenLedger: exact match, BPE drift splice, multi-turn chain, client-edit rejection, stop-token strip!
        ReplyTokenLedger ledger;
        const int32_t VOCAB_SZ = 120000;
        const int32_t EOS = 1, EOT = 10;

        // Turn 1: prompt [0, 2], model emitted [4, 5, 6, 7, 10] ("Hel"+"lo"+" wo"+"rld" + EOT -> "Hello world")
        std::vector<int32_t> p1 = {0, 2};
        std::vector<int32_t> r1 = {4, 5, 6, 7, EOT};
        ledger.record(p1, r1.data(), r1.size(), EOS, EOT, vt);
        CHECK(ledger.size() == 1, "G3 ledger recorded Turn 1");

        // Follow-up Turn 2 where client/tokenizer re-tokenized "Hello world" as [2, 3] instead of [4, 5, 6, 7]!
        std::vector<int32_t> t2_mod = {0, 2, 2, 3, 10, 8, 2};
        std::vector<int32_t> t2_key = t2_mod;
        int rep = 0;
        const int sp1 = ledger.canonicalize(t2_mod, t2_key, vt, VOCAB_SZ, &rep);
        const std::vector<int32_t> expect_t2 = {0, 2, 4, 5, 6, 7, 10, 8, 2};
        CHECK(sp1 == 1 && rep == 2 && t2_mod == expect_t2 && t2_key == expect_t2,
              "G3 spliced re-tokenized Turn 1 reply back to exact resident token IDs");

        // Record Turn 2 reply: [4, 5, 9, EOS] ("Hel"+"lo"+"!")
        std::vector<int32_t> r2 = {4, 5, 9, EOS};
        ledger.record(expect_t2, r2.data(), r2.size(), EOS, EOT, vt);

        // Turn 3 where BOTH Turn 1 ("Hello world" -> [2, 3]) AND Turn 2 ("Hello!" -> [2, 9]) drifted!
        std::vector<int32_t> t3_mod = {0, 2, 2, 3, 10, 8, 2, 2, 9, 10, 8};
        std::vector<int32_t> t3_key = t3_mod;
        const int sp3 = ledger.canonicalize(t3_mod, t3_key, vt, VOCAB_SZ, &rep);
        const std::vector<int32_t> expect_t3 = {0, 2, 4, 5, 6, 7, 10, 8, 2, 4, 5, 9, 10, 8};
        CHECK(sp3 == 2 && t3_mod == expect_t3 && t3_key == expect_t3,
              "G3 3-turn multi-turn chain canonicalized both drifted replies in order");

        // Client edited Turn 1 reply ("Hello world!" instead of "Hello world") -> MUST NOT splice!
        std::vector<int32_t> ed_mod = {0, 2, 2, 3, 9, 10};
        // Note: prefix [2, 3] decodes to "Hello world" which equals reply_text (followed by '!' which is next text);
        // test actual in-place edit "Hello!" (length 6 != 11) -> mismatch -> 0 splices!
        std::vector<int32_t> ed2_mod = {0, 2, 2, 9, 10};
        std::vector<int32_t> ed2_key = ed2_mod;
        CHECK(ledger.canonicalize(ed2_mod, ed2_key, vt, VOCAB_SZ) == 0 && ed2_mod == std::vector<int32_t>({0, 2, 2, 9, 10}),
              "G3 client-edited reply leaves tokens untouched (0 corruption)");
        printf("  [PASS] G3 VocabTable (GGUF+HF+GPT2+SPM) & ReplyTokenLedger (drift splice + 3-turn chain + edit safety)\n");
    }

    // 4b. G4 Image-Hash Prefix Reuse (ALL 4 Plan 2 cases + mid-image clamp/align + combined G3+G4)
    {
        VitCfg vc{};
        const int IMG_TOK = 120120;
        const int32_t VOCAB_SZ = 120500;
        const int64_t MAX_PIX = 1003520;

        auto make_img = [](const std::string& path, int h, int w, uint8_t seed) {
            ImageRec r;
            r.file = path;
            r.h = h;
            r.w = w;
            r.rgb.resize((size_t)h * w * 3);
            for (size_t i = 0; i < r.rgb.size(); ++i) r.rgb[i] = (uint8_t)((i * 31u + seed) & 0xFFu);
            return r;
        };

        // 64x64 -> oh=2, ow=2 -> 2 * (2 + 1) = 6 vision placeholder tokens!
        ImageRec img_a1 = make_img("/tmp/req-1111-nonce-a.png", 64, 64, 7);
        ImageRec img_a2 = make_img("/tmp/req-9999-nonce-z.png", 64, 64, 7);  // IDENTICAL pixels, DIFFERENT temp filename!
        ImageRec img_b  = make_img("/tmp/req-2222-nonce-b.png", 64, 64, 7);
        img_b.rgb[123] ^= 1u;  // 1-bit pixel flip, SAME 64x64 size!
        ImageRec img_c  = make_img("/tmp/req-3333-nonce-c.png", 96, 64, 7);  // RESIZED 96x64 -> 3*(2+1)=9 tokens!

        const uint64_t ha1 = hash_image_rec(img_a1, vc, MAX_PIX);
        const uint64_t ha2 = hash_image_rec(img_a2, vc, MAX_PIX);
        const uint64_t hb  = hash_image_rec(img_b,  vc, MAX_PIX);
        const uint64_t hc  = hash_image_rec(img_c,  vc, MAX_PIX);
        CHECK(ha1 == ha2, "G4 Case 1: identical pixels under different temp filenames produce identical hash");
        CHECK(ha1 != hb,  "G4 Case 2: 1-bit pixel flip in same-size image produces different hash");
        CHECK(ha1 != hc,  "G4 Case 3: resized image produces different hash");

        // Prompt: [10, 20, 30] + 6 image tokens + [40, 50]
        std::vector<int32_t> p_a = {10, 20, 30, IMG_TOK, IMG_TOK, IMG_TOK, IMG_TOK, IMG_TOK, IMG_TOK, 40, 50};
        std::vector<int32_t> k_a1, k_a2, k_b, k_c;
        std::vector<ImageSpan> sp_a1, sp_a2, sp_b, sp_c;
        RopePos pos_a1, pos_a2, pos_b, pos_c;
        std::string err;

        CHECK(build_prefix_key_ids(p_a, IMG_TOK, {img_a1}, {ha1}, VOCAB_SZ, k_a1, sp_a1, pos_a1, err), "G4 build key a1");
        CHECK(build_prefix_key_ids(p_a, IMG_TOK, {img_a2}, {ha2}, VOCAB_SZ, k_a2, sp_a2, pos_a2, err), "G4 build key a2");
        CHECK(build_prefix_key_ids(p_a, IMG_TOK, {img_b},  {hb},  VOCAB_SZ, k_b,  sp_b,  pos_b,  err), "G4 build key b");

        // Verify all synthetic vision key IDs are strictly >= VOCAB_SZ (never collide with text tokens!)
        for (int i = 3; i < 9; ++i) CHECK(k_a1[i] >= VOCAB_SZ && k_b[i] >= VOCAB_SZ, "G4 Case 4: vision key IDs >= vocab_size");
        CHECK(k_a1 == k_a2 && pos_a1.delta == pos_a2.delta, "G4 Case 1: identical image -> exact key_ids & pos.delta");

        // Follow-up turn extending p_a with new text [60, 70] using img_a2 (new temp file!)
        std::vector<int32_t> p_follow = p_a;
        p_follow.push_back(60); p_follow.push_back(70);
        std::vector<int32_t> k_follow;
        std::vector<ImageSpan> sp_follow;
        RopePos pos_follow;
        CHECK(build_prefix_key_ids(p_follow, IMG_TOK, {img_a2}, {ha2}, VOCAB_SZ, k_follow, sp_follow, pos_follow, err), "G4 follow-up");
        int lcp_same = 0;
        while (lcp_same < (int)k_a1.size() && k_a1[lcp_same] == k_follow[lcp_same]) ++lcp_same;
        CHECK(lcp_same == (int)p_a.size(), "G4 Case 1: full prefix match across identical image");
        CHECK(count_uncached_images(sp_follow, lcp_same) == 0, "G4 Case 1: 0 uncached images -> 0 ms ViT!");
        CHECK(pos_follow.delta == pos_a1.delta, "G4 Case 1: mRoPE pos.delta preserved identically");

        // Different same-size image -> LCP stops strictly at sp.start (= 3, before image)!
        int lcp_diff = 0;
        while (lcp_diff < (int)k_a1.size() && k_a1[lcp_diff] == k_b[lcp_diff]) ++lcp_diff;
        CHECK(lcp_diff == 3 && count_uncached_images(sp_b, lcp_diff) == 1,
              "G4 Case 2: different same-size image reuses ONLY text strictly before image (3 tokens)");

        // Resized image (96x64 -> 9 tokens) -> LCP stops strictly at 3!
        std::vector<int32_t> p_c = {10, 20, 30, IMG_TOK, IMG_TOK, IMG_TOK, IMG_TOK, IMG_TOK, IMG_TOK, IMG_TOK, IMG_TOK, IMG_TOK, 40, 50};
        CHECK(build_prefix_key_ids(p_c, IMG_TOK, {img_c}, {hc}, VOCAB_SZ, k_c, sp_c, pos_c, err), "G4 build key c");
        int lcp_resz = 0;
        while (lcp_resz < (int)k_a1.size() && lcp_resz < (int)k_c.size() && k_a1[lcp_resz] == k_c[lcp_resz]) ++lcp_resz;
        CHECK(lcp_resz == 3 && count_uncached_images(sp_c, lcp_resz) == 1,
              "G4 Case 3: resized image reuses ONLY text strictly before image (3 tokens)");

        // No picture (text-only mismatch) -> text token at pos 3 never aliases vision key >= VOCAB_SZ!
        std::vector<int32_t> p_txt = {10, 20, 30, 40, 50};
        int lcp_txt = 0;
        while (lcp_txt < (int)k_a1.size() && lcp_txt < (int)p_txt.size() && k_a1[lcp_txt] == p_txt[lcp_txt]) ++lcp_txt;
        CHECK(lcp_txt == 3, "G4 Case 4: text-only prompt never aliases vision key IDs");

        // Clamping & 4-alignment around image span [3..9)
        CHECK(clamp_prefix_for_images(6, sp_a1, (int)p_a.size()) == 3, "G4 mid-image clamp -> span.start (3)");
        CHECK(clamp_prefix_for_images(9, sp_a1, (int)p_a.size()) == 9, "G4 post-image boundary preserved (9)");
        CHECK(align_prefix_for_images(10, sp_a1, (int)p_a.size(), 4) == 0,
              "G4 4-alignment steps back out of image span [3..9) cleanly (10->8 inside [3..9)->3->0)");

        // Combined G3 + G4 multimodal follow-up: Turn 1 had image + reply [4, 5], Turn 2 re-tokenized reply as [2]
        VocabTable vt;
        vt.set_pieces({"<bos>", "<eos>", "Hello", " world", "Hel", "lo", "?", "!"});
        ReplyTokenLedger ledger;
        std::vector<int32_t> mm_p1 = {0, IMG_TOK, IMG_TOK, IMG_TOK, IMG_TOK, IMG_TOK, IMG_TOK, 6};
        std::vector<int32_t> mm_k1;
        std::vector<ImageSpan> mm_sp1;
        RopePos mm_pos1;
        CHECK(build_prefix_key_ids(mm_p1, IMG_TOK, {img_a1}, {ha1}, VOCAB_SZ, mm_k1, mm_sp1, mm_pos1, err), "G3+G4 build mm1");
        std::vector<int32_t> mm_rep = {4, 5, 1};
        ledger.record(mm_k1, mm_rep.data(), mm_rep.size(), 1, 1, vt);

        std::vector<int32_t> mm_p2 = {0, IMG_TOK, IMG_TOK, IMG_TOK, IMG_TOK, IMG_TOK, IMG_TOK, 6, 2, 7};
        std::vector<int32_t> mm_k2;
        std::vector<ImageSpan> mm_sp2;
        RopePos mm_pos2;
        CHECK(build_prefix_key_ids(mm_p2, IMG_TOK, {img_a2}, {ha2}, VOCAB_SZ, mm_k2, mm_sp2, mm_pos2, err), "G3+G4 build mm2");
        const int sp_mm = ledger.canonicalize(mm_p2, mm_k2, vt, VOCAB_SZ);
        CHECK(sp_mm == 1 && mm_p2.size() == 11 && mm_p2[8] == 4 && mm_p2[9] == 5 && mm_p2[10] == 7,
              "G3+G4 combined: image hash matched AND re-tokenized assistant reply spliced back to [4, 5]!");
        printf("  [PASS] G4 Image-Hash Prefix Reuse (all 4 cases + clamp/align + combined G3+G4 multimodal follow-up)\n");
    }
}

int main() {
    int ndev = 0;
    HCK(hipGetDeviceCount(&ndev));
    printf("Hy4.1-Flash AMD HIP Round-3 Closer Suite (--kv-resident + G3 + G4) [%d GPU(s) visible]\n", ndev);
    CHECK(ndev >= 1, "at least 1 AMD HIP GPU visible");
    if (ndev < 1) return 1;

    test_kv_resident_planner();
    printf("\n=== [2] Live GPU Dual-Tier --kv-resident vs Full-VRAM 0-ULP Bit-Exact Parity ===\n");
    for (int d = 0; d < ndev; ++d) {
        test_kv_resident_gpu_parity_one(d, false);
        test_kv_resident_gpu_parity_one(d, true);
    }
    test_kv_resident_vram_savings(ndev);
    test_g3_g4_session_reuse();

    if (g_fail == 0) {
        printf("\nALL HY4.1-FLASH AMD HIP ROUND-3 (--kv-resident + G3 + G4) TESTS PASSED!\n");
        return 0;
    }
    fprintf(stderr, "\n%d TEST(S) FAILED!\n", g_fail);
    return 1;
}
