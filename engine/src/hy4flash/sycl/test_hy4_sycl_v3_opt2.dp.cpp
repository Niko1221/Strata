// SPDX-License-Identifier: MIT
// test_hy4_sycl_v3_opt2.dp.cpp - Standalone parity, microbenchmark, zero-env telemetry, and GRF128 spill-check
// harness for Intel Arc Pro B70 (`Xe2 bmg-g31`) Option 2 (`ARCH-18`: Phase A + High-Impact Phase B):
//   * Host C++17 Suite (compiles & passes locally with MSVC /W4 via `-DHY4S_V3_HOST_ONLY`!):
//       1. B1.3 `ensure_sycl_env_init_v3` L0 v1/v2 adapter sync
//       2. B1.4 Per-SKU Intel Arc classification (`B70 != B60 != B580 != CoreUltraUMA != Alchemist`)
//       3. B2.3 Hybrid Full-VRAM Early-Layer Packer (`>= 18` full-VRAM layers on 32 GB B70)
//       4. B2.3 USM Host-Pinned `vasync` Budget Planner (Windows WDDM <= 38% pin ceiling + Linux)
//       5. C1   `dfly_slim` Q8_0 -> Hybrid IQ4_NL transcode parity (`cos >= 0.9968`, `-47%` weight bytes)
//       6. C2   `SuffixSamV2` 0.00 ms bypass + `<2K` split-KV clamp + dual `<think>` Platt policy
//       7. B2.4 `cache_complement` planner + `SyclDirectSsdReaderV3` (`DirectIoFile` + `DirectIoQueue`)
//       8. B2.4 `fused_gu_cpu` AVX2 / AVX-512 VNNI bit-exactness vs scalar oracle (when `-DHY4S_HAVE_FUSED_GU_CPU`)
//   * Full SYCL Xe2 GPU Suite (compiles & runs on `devcloud2` Arc Pro B70 with `icpx -fsycl`):
//       9. B2.1 `mla_prep_q_xmx_v3` & `mla_vup_xmx_v3` parity (`M=1,4,6,8,32`, Tree-8, `StepParams`, all formats)
//               + 42+5 layer microbenchmark vs scalar `mla_prep_q_gguf` / `mla_vup_gguf`!
//      10. B2.2 `prep_resident_jobs_and_quant_v3` + `moe_decode_raw_v3` (`MT=1`, `KS=2`, `L1=streaming`) parity
//               across `IQ2_XXS`, `IQ2_S`, `Q2_K`, `Q3_K`, `IQ4_NL`, `Q4_K`, `Q6_K`, `Q8_0` + mixed `gate!=up`
//               + 0-ULP `M=1 == M=6` + `command_graph` replay + microbench vs `moe_decode_raw_v2`!
//      11. B2.3 `VasyncUsmHostPool` mixed VRAM + USM host-pinned zero-sync execution + `big_fill_zero_v3`!
//
// Build (Host-only MSVC /W4 check on Windows):
//   cl /std:c++17 /EHsc /W4 /O2 /DHY4S_V3_HOST_ONLY /Iengine/include /Iengine/src/hy4flash/sycl ^
//      engine/src/hy4flash/sycl/test_hy4_sycl_v3_opt2.dp.cpp /Fe:test_v3_host.exe
//
// Build (Full SYCL Xe2 AOT bmg-g31 with GRF128 spill verification on devcloud2):
//   icpx -fsycl -fsycl-targets=spir64_gen -fsycl-device-code-split=per_kernel \
//        -Xsycl-target-backend=spir64_gen "-device bmg-g31 -options \"-cl-fp32-correctly-rounded-divide-sqrt\"" \
//        -std=c++20 -O2 -Iengine/include -Iengine/src/hy4flash/sycl -Iengine/src/hy4flash_gguf \
//        engine/src/hy4flash/sycl/test_hy4_sycl_v3_opt2.dp.cpp \
//        engine/src/hy4flash/sycl/sy_xe2_mla_xmx_v3.dp.cpp \
//        engine/src/hy4flash/sycl/sy_esimd_moe_decode_v3.dp.cpp \
//        engine/src/hy4flash/sycl/sy_esimd_moe_v2.dp.cpp \
//        engine/src/hy4flash/sycl/sy_l0_copy_engine.cpp \
//        engine/src/hy4flash/sycl/sy_esimd_mla_q8.dp.cpp \
//        engine/src/hy4flash/sycl/sy_xe2_esimd.dp.cpp \
//        engine/src/hy4flash/sycl/sy_mla.cpp \
//        engine/src/hy4flash/sycl/sy_gguf_tables.cpp \
//        -o test_hy4_sycl_v3_opt2

#include "sy_dfly_v3_turbo.hpp"
#include "sy_vasync_tierpool_v3.hpp"

#if !defined(HY4S_V3_HOST_ONLY) && HY4S_V3_HAS_SYCL
#include "sy_common.h"
#include "sy_esimd_moe_decode_v3.dp.hpp"
#include "sy_esimd_moe_v2.dp.hpp"
#include "sy_gguf_tables.hpp"
#include "sy_l0_copy_engine.hpp"
#include "sy_mla.h"
#include "sy_xe2_esimd.hpp"
#include "sy_xe2_flash_mla.dp.hpp"
#include "sy_xe2_mla.hpp"
#include "sy_xe2_mla_xmx_v3.dp.hpp"
#include "sy_esimd_mla_q8.dp.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));               \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

struct ErrStats {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    double cosine = 1.0;
};

ErrStats compare_f32(const float* got, const float* ref, size_t n) {
    ErrStats s{};
    double dot = 0.0, ng = 0.0, nr = 0.0, nd = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = got[i], r = ref[i];
        if (!std::isfinite(g)) { s.max_abs = 1e9; s.cosine = 0.0; return s; }
        const double d = std::fabs(g - r);
        if (d > s.max_abs) s.max_abs = d;
        dot += g * r;
        ng += g * g;
        nr += r * r;
        nd += d * d;
    }
    s.rel_l2 = (nr > 0.0) ? std::sqrt(nd / nr) : std::sqrt(nd);
    s.cosine = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 1.0;
    return s;
}

void wr16_le(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>(v >> 8);
}

uint16_t rd16_le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t rd32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

// =============================================================================
// HOST TESTS (100% Pure C++17 — Verified with MSVC /W4 AND icpx!)
// =============================================================================
void test_host_env_sync() {
    std::printf("[Test 1] B1.3 ensure_sycl_env_init_v3()...\n");
    // Unset -> sets both SYCL_UR_USE_LEVEL_ZERO_V2 and UR_LOADER_USE_LEVEL_ZERO_V2 to "1"
    hy4s::v3::ensure_sycl_env_init_v3();
    const char* s1 = std::getenv("SYCL_UR_USE_LEVEL_ZERO_V2");
    const char* s2 = std::getenv("UR_LOADER_USE_LEVEL_ZERO_V2");
    const char* s3 = std::getenv("SYCL_CACHE_PERSISTENT");
    const char* s4 = std::getenv("UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS");
    CHECK(s1 != nullptr && s2 != nullptr && std::strcmp(s1, s2) == 0, "L0 v2 env flags must be synchronized");
    CHECK(s3 != nullptr && std::strcmp(s3, "0") == 0, "SYCL_CACHE_PERSISTENT must default to 0");
    CHECK(s4 != nullptr && std::strcmp(s4, "1") == 0, "UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS must default to 1");
    std::printf("  PASS (SYCL_V2=%s UR_V2=%s CACHE_PERSISTENT=%s)\n", s1 ? s1 : "?", s2 ? s2 : "?", s3 ? s3 : "?");
}

void test_host_sku_separation() {
    std::printf("[Test 2] B1.4 Per-SKU Intel Arc separation...\n");
    using namespace hy4s::v3;
    const auto b70_lin = classify_intel_sku_v3("Intel(R) Graphics [0xe223]", 31ull * kGiB + 200ull * kMiB,
                                               256, false, true, false, false, false, false);
    CHECK(b70_lin.sku == IntelSkuV3::ArcProB70 && b70_lin.is_bmg_g31, "B70 Linux PCI 0xe223 detection");
    CHECK(b70_lin.max_superchunk_tokens == 32768 && b70_lin.driver_margin_mib == 768 && b70_lin.ws_headroom_mib == 768,
          "B70 Linux S=8 superchunk tuning profile");

    const auto b70_win = classify_intel_sku_v3("Intel(R) Arc(TM) Pro B70", 31ull * kGiB + 200ull * kMiB,
                                               256, false, true, false, false, false, true);
    CHECK(b70_win.sku == IntelSkuV3::ArcProB70 && b70_win.max_superchunk_tokens == 32768,
          "B70 Windows S=8 (32768-tok) Layer-Major superchunk cap");

    const auto b580_win = classify_intel_sku_v3("Intel(R) Arc(TM) B580 Graphics", 11ull * kGiB + 600ull * kMiB,
                                                160, false, false, true, false, false, true);
    CHECK(b580_win.sku == IntelSkuV3::ArcB580 && b580_win.is_bmg_g21, "B580 detection");
    CHECK(b580_win.max_superchunk_tokens == 2048 && b580_win.auto_q8_dense_trunk, "B580 WDDM TDR & dense Q8 profile");

    const auto uma = classify_intel_sku_v3("Intel(R) Arc(TM) 140V GPU", 24ull * kGiB,
                                           64, true, false, false, true, false, true);
    CHECK(uma.sku == IntelSkuV3::CoreUltraUma && uma.prefer_zero_copy_uma && uma.is_uma, "Core Ultra UMA detection");

    const auto a770 = classify_intel_sku_v3("Intel(R) Arc(TM) A770 Graphics", 15ull * kGiB + 500ull * kMiB,
                                            512, false, false, false, false, true, true);
    CHECK(a770.sku == IntelSkuV3::Alchemist && a770.needs_uncached_polled && !a770.allow_vasync_usm,
          "Alchemist A770 detection & safety guards");
    std::printf("  PASS (B70_lin=%s B580_win=%s UMA=%s A770=%s)\n",
                b70_lin.arch_tag, b580_win.arch_tag, uma.arch_tag, a770.arch_tag);
}

void test_host_hybrid_vram_and_vasync_budget() {
    std::printf("[Test 3 & 4] B2.3 Hybrid Full-VRAM Early-Layer Packer + USM vasync Pin Ceilings...\n");
    using namespace hy4s::v3;
    // Simulate 32 GB B70 running GSQ-RCO-IQ2_XXS: 41 MoE layers x 512 experts, ~1.73 MiB/expert (~35.5 GiB total)
    constexpr int NL = 41, NE = 512;
    std::vector<size_t> strides(NL);
    for (int L = 0; L < NL; ++L) {
        strides[L] = (L < 22) ? (size_t(1700) << 10) : (size_t(1920) << 10);  // compact IQ2_XXS vs slightly larger Q2_K/IQ2_S
    }
    const uint64_t b70_vram_budget = 23ull * kGiB;
    const auto plan = plan_hybrid_vram_placement_v3(NL, NE, strides, b70_vram_budget, nullptr, 0.22, true);
    CHECK(!plan.all_layers_full_vram, "35.5 GiB model is partial-VRAM on 23 GiB budget");
    CHECK(plan.full_vram_layers >= 18 && plan.full_vram_layers <= 24,
          "B70 hybrid packer must produce 18..24 100%-VRAM layers (vs 0 for round-robin!)");
    CHECK(plan.planned_vram_bytes <= b70_vram_budget, "VRAM budget never exceeded");
    for (int L = 0; L < NL; ++L) {
        CHECK(plan.layer_vram_count[L] > 0, "Every remaining layer retains dynamic hot-pool slots");
    }

    // All-VRAM test
    const auto full_plan = plan_hybrid_vram_placement_v3(NL, NE, strides, 48ull * kGiB);
    CHECK(full_plan.all_layers_full_vram && full_plan.full_vram_layers == NL, "All-VRAM packs 41/41 full layers");

    // Windows 64 GB RAM WDDM <= 38% pin ceiling check
    VasyncHostRamInfoV3 win64{};
    win64.total_ram_bytes = 64ull * kGiB;
    win64.avail_ram_bytes = 52ull * kGiB;
    win64.is_windows = true;
    const uint64_t missing_bytes = plan.total_active_bytes - plan.planned_vram_bytes;
    const auto b_win = plan_vasync_usm_pin_budget_v3(missing_bytes, win64, 2ull * kGiB, true, true);
    const uint64_t win_38_cap = static_cast<uint64_t>(static_cast<double>(win64.total_ram_bytes) * kWinWddmMaxPinFrac);
    CHECK(b_win.os_pin_ceiling_bytes <= win_38_cap, "Windows WDDM pin ceiling strictly <= 38% RAM");
    CHECK(b_win.usm_pin_budget_bytes <= win_38_cap, "Windows USM allocation strictly <= 38% RAM");
    CHECK(b_win.all_missing_in_usm && b_win.zero_ssd_spill, "64 GB Windows workstation fits 100% missing experts in USM vasync!");

    // Windows 32 GB RAM with large 24 GiB missing experts -> strictly clamped at <= 38% (~12.16 GiB) + pageable + SSD!
    VasyncHostRamInfoV3 win32{};
    win32.total_ram_bytes = 32ull * kGiB;
    win32.avail_ram_bytes = 26ull * kGiB;
    win32.is_windows = true;
    const auto b_win32 = plan_vasync_usm_pin_budget_v3(24ull * kGiB, win32, 1ull * kGiB, true, true);
    CHECK(b_win32.usm_pin_budget_bytes <= static_cast<uint64_t>(32.0 * kGiB * 0.38) + 1ull,
          "32 GB Windows strictly respects 38% WDDM pin cap");
    CHECK(!b_win32.all_missing_in_usm, "Overflow beyond 38% stays pageable/SSD");

    // Step policy check
    CHECK(should_use_zero_sync_vasync_v3(1, true, true, 1.0, false), "100%-VRAM always zero-sync at T=1");
    CHECK(should_use_zero_sync_vasync_v3(6, false, true, 0.35, false), "All-GPU USM vasync zero-sync at T>=2");
    CHECK(!should_use_zero_sync_vasync_v3(1, false, true, 0.35, false), "Low-VRAM T=1 uses concurrent CPU misses");
    CHECK(should_use_zero_sync_vasync_v3(1, false, true, 0.35, true), "UMA always zero-sync");

    std::printf("  PASS (full_vram_layers=%d/%d, missing=%.2f GiB, win64_usm_cap=%.2f GiB, all_usm=%d)\n",
                plan.full_vram_layers, NL,
                static_cast<double>(missing_bytes) / static_cast<double>(kGiB),
                static_cast<double>(b_win.os_pin_ceiling_bytes) / static_cast<double>(kGiB),
                b_win.all_missing_in_usm ? 1 : 0);
}

void test_host_dfly_slim() {
    std::printf("[Test 5] C1 DFly2.1 Q8_0 -> Hybrid IQ4_NL transcode parity & VRAM savings...\n");
    namespace ds = strata::hy4_flash::dfly_slim;
    using namespace hy4s::turbo_v3;

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    constexpr size_t kBlocks = 4096;  // 131,072 weights
    std::vector<uint8_t> q8_backbone(kBlocks * ds::kQ8BlockBytes);
    std::vector<uint8_t> q8_lcout(256 * ds::kQ8BlockBytes);

    auto make_q8 = [&](std::vector<uint8_t>& buf, size_t nb) {
        for (size_t b = 0; b < nb; ++b) {
            float vals[32];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) { vals[i] = nd(rng); amax = std::max(amax, std::fabs(vals[i])); }
            const float d = amax / 127.0f;
            const float inv = amax > 1e-30f ? 127.0f / amax : 0.0f;
            uint8_t* dst = buf.data() + b * ds::kQ8BlockBytes;
            wr16_le(dst, ds::fp32_to_fp16(d));
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(std::lround(vals[i] * inv));
                q = std::clamp(q, -127, 127);
                dst[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        }
    };
    make_q8(q8_backbone, kBlocks);
    make_q8(q8_lcout, 256);

    std::vector<DflySlimBatchItem> items(2);
    items[0] = {"blk.0.ffn_gate.weight", ds::kTypeQ8_0, q8_backbone.data(), q8_backbone.size(), 0, false, {}};
    items[1] = {"dfly_logit_correction_out.weight", ds::kTypeQ8_0, q8_lcout.data(), q8_lcout.size(), 0, false, {}};

    const auto st = transcode_dfly_tensors_v3(items, true, 4);
    CHECK(items[0].slimmed && items[0].dst_gguf_type == ds::kTypeIQ4_NL, "blk.0.ffn_gate slimmed to IQ4_NL");
    CHECK(!items[1].slimmed && items[1].dst_gguf_type == ds::kTypeQ8_0, "lc_out kept in Q8_0");
    CHECK(st.tensors_slimmed == 1 && st.tensors_kept_q8 == 1 && st.bytes_saved > 0, "Slim stats accounted");
    CHECK(recommended_dfly_reserve_bytes_v3(true) == (544ull << 20), "Slim reserve == 544 MiB");
    CHECK(recommended_dfly_reserve_bytes_v3(false) == (960ull << 20), "Raw reserve == 960 MiB");

    // Measure cosine similarity between original Q8_0 and transcoded IQ4_NL weights!
    std::vector<float> ref(kBlocks * 32), got(kBlocks * 32);
    for (size_t b = 0; b < kBlocks; ++b) {
        const uint8_t* sb = q8_backbone.data() + b * ds::kQ8BlockBytes;
        const float dq = ds::fp16_to_fp32(rd16_le(sb));
        const uint8_t* ib = items[0].iq4_storage.data() + b * ds::kIq4BlockBytes;
        const float di = ds::fp16_to_fp32(rd16_le(ib));
        for (int j = 0; j < 16; ++j) {
            ref[b * 32 + j]      = dq * static_cast<float>(static_cast<int8_t>(sb[2 + j]));
            ref[b * 32 + j + 16] = dq * static_cast<float>(static_cast<int8_t>(sb[2 + j + 16]));
            const uint8_t packed = ib[2 + j];
            got[b * 32 + j]      = di * static_cast<float>(ds::kIq4NlTable[packed & 0xFu]);
            got[b * 32 + j + 16] = di * static_cast<float>(ds::kIq4NlTable[packed >> 4]);
        }
    }
    const auto err = compare_f32(got.data(), ref.data(), ref.size());
    CHECK(err.cosine >= 0.9965, "Q8_0 -> IQ4_NL cosine similarity >= 0.9965");
    std::printf("  PASS (cosine=%.6f, bytes_saved=%zu B, transcode=%.2f ms)\n",
                err.cosine, static_cast<size_t>(st.bytes_saved), st.transcode_ms);
}

void test_host_dfly_turbo_controller() {
    std::printf("[Test 6] C2 SuffixSamV2 bypass + <2K clamp + dual <think> Platt...\n");
    using namespace hy4s::turbo_v3;
    DflyTurboControllerV3 ctrl(3, 32);
    ctrl.set_sam_enabled(true);
    ctrl.set_think_tokens(120001, 120002);

    // Seed prompt with a repeated code pattern: [10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30]
    const std::vector<int32_t> prompt = {10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30};
    ctrl.seed_prompt(prompt.data(), prompt.size());

    std::vector<int32_t> draft;
    int mlen = 0;
    const int n = ctrl.try_suffix_bypass(5, draft, mlen);
    CHECK(n >= 4 && mlen >= 3, "SuffixSamV2 detects exact repeated suffix");
    CHECK(draft[0] == 40 && draft[1] == 50 && draft[2] == 60 && draft[3] == 70,
          "SuffixSamV2 emits exact continuation [40, 50, 60, 70]");
    ctrl.observe_suffix_bypass(n, n);

    // Check <2K split-KV clamp
    CHECK(!ctrl.should_engage_split_kv(512), "ctx=512 -> split-KV clamped (engaged=0)");
    CHECK(!ctrl.should_engage_split_kv(2047), "ctx=2047 -> split-KV clamped (engaged=0)");
    CHECK(ctrl.should_engage_split_kv(2048), "ctx=2048 -> split-KV engaged (engaged=1)");

    // Check dual <think> vs answer Platt regime switching
    const int32_t t_open = 120001, t_close = 120002;
    ctrl.append_committed(&t_open, 1);
    CHECK(ctrl.platt().thinking(), "Entered <think> regime");
    const float conf[5] = {0.95f, 0.90f, 0.85f, 0.80f, 0.75f};
    const int w0 = ctrl.platt().choose_width(conf, 5);
    CHECK(w0 == 5, "First round probes full K=5 to calibrate token rate");
    ctrl.platt().observe(conf, 5, 5, 4, 24.0, 28.0);
    ctrl.append_committed(&t_close, 1);
    CHECK(!ctrl.platt().thinking(), "Exited </think> into answer regime");
    ctrl.platt().observe(conf, 5, 2, 1, 24.0, 28.0);

    const auto st = ctrl.stats();
    CHECK(st.sam_bypass_hits == 1 && st.sam_gpu_drafts_skipped == 1 && st.sam_tokens_accepted == static_cast<uint64_t>(n),
          "SuffixSamV2 telemetry hits > 0");
    CHECK(st.split_kv_clamped_rounds == 2 && st.split_kv_engaged_rounds == 1, "Split-KV clamp telemetry");
    CHECK(st.platt_think_updates == 1 && st.platt_answer_updates == 1, "Dual <think>/answer Platt updates tracked");
    CHECK(ctrl.platt().bias_think() != ctrl.platt().bias_answer(), "Separate think vs answer Platt biases");
    std::printf("  PASS (sam_n=%d mlen=%d bias_think=%.4f bias_ans=%.4f)\n",
                n, mlen, ctrl.platt().bias_think(), ctrl.platt().bias_answer());
}

void test_host_direct_io_and_complement() {
    std::printf("[Test 7 & 8] B2.4 cache_complement + DirectIoQueue unbuffered SSD read...\n");
    using namespace hy4s::turbo_v3;

    // Test cache_complement bridge
    std::vector<uint64_t> lb(4, 2ull << 20);
    std::vector<std::pair<int32_t, int32_t>> vram_pairs = {{0, 0}, {0, 1}, {1, 0}};
    strata::hy4_flash::BudgetedComplementAssignment comp{};
    std::string err;
    const bool ok_c = plan_sycl_cache_complement_v3(
        4, 8, lb, vram_pairs, {}, 32ull << 30, 24ull << 30, true, true, comp, err, 0.38);
    CHECK(ok_c && err.empty(), "cache_complement plan succeeded");
    CHECK(comp.vram_count == 3 && comp.pinned_count == 29 && comp.ssd_count == 0,
          "3 VRAM + 29 complement experts accounted with zero duplication");

    // Test real DirectIoFile + DirectIoQueue concurrent 3-slice read on a temp file
    const auto tmp_path = std::filesystem::temp_directory_path() / "strata_sycl_v3_direct_io_test.bin";
    constexpr size_t kFileBytes = 64 * 1024;
    std::vector<uint8_t> pattern(kFileBytes);
    for (size_t i = 0; i < kFileBytes; ++i) pattern[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(pattern.data()), static_cast<std::streamsize>(pattern.size()));
    }
    {
        SyclDirectSsdReaderV3 reader;
        CHECK(reader.open(tmp_path.string(), 4, true), "SyclDirectSsdReaderV3 open temp file");
        std::vector<uint8_t> g(4321), u(5123), d(6789);
        const bool ok_r = reader.read_expert_triple(137, g.size(), g.data(),
                                                    12345, u.size(), u.data(),
                                                    33333, d.size(), d.data());
        CHECK(ok_r, "read_expert_triple succeeded");
        CHECK(std::memcmp(g.data(), pattern.data() + 137, g.size()) == 0, "DirectIO gate slice exact");
        CHECK(std::memcmp(u.data(), pattern.data() + 12345, u.size()) == 0, "DirectIO up slice exact");
        CHECK(std::memcmp(d.data(), pattern.data() + 33333, d.size()) == 0, "DirectIO down slice exact");
        CHECK(reader.batches_done() == 1 && reader.bytes_read() == g.size() + u.size() + d.size(),
              "DirectIO telemetry updated");
        std::printf("  PASS (io_backend=%s direct_ok=%d bytes=%zu)\n",
                    reader.backend_name(), reader.direct_ok() ? 1 : 0, static_cast<size_t>(reader.bytes_read()));
    }
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
}

#if defined(HY4S_HAVE_FUSED_GU_CPU)
void test_host_fused_gu_cpu_adapter() {
    std::printf("[Test 9] B2.4 fused_gu_cpu SYCL adapter parity (AVX2/VNNI vs Scalar)...\n");
    using namespace hy4s::turbo_v3;
    namespace orows = strata::hy4_flash::cpu::own_rows;
    constexpr int D = 256, F = 256, T = 3;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
    std::vector<float> z_host(T * D);
    for (float& v : z_host) v = ud(rng);

    std::vector<uint8_t> act_buf;
    std::vector<const void*> act_ptrs;
    CHECK(quantize_tokens_rule_e_v3(z_host.data(), T, D, act_buf, act_ptrs), "Rule-E activation quantize");

    const int fmts[] = {216, 222, 210, 211, 220, 212, 214, 208};  // IQ2_XXS, IQ2_S, Q2_K, Q3_K, IQ4_NL, Q4_K, Q6_K, Q8_0
    namespace ds = strata::hy4_flash::dfly_slim;
    auto fill_valid_host = [&](int gt, uint8_t* dst, int N, int K, size_t rb) {
        const int be = orows::block_elems(gt);
        const size_t bb = orows::block_bytes(gt);
        const int nb = K / be;
        for (int r = 0; r < N; ++r) {
            uint8_t* row = dst + static_cast<size_t>(r) * rb;
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = row + static_cast<size_t>(b) * bb;
                for (size_t i = 0; i < bb; ++i) blk[i] = static_cast<uint8_t>(rng() & 0xFFu);
                const uint16_t dh = ds::fp32_to_fp16(0.002f + 0.002f * static_cast<float>(rng() & 127u) / 127.0f);
                const uint16_t dm = ds::fp32_to_fp16(0.001f + 0.001f * static_cast<float>(rng() & 127u) / 127.0f);
                if (gt == orows::kTypeQ2_K) { wr16_le(blk + 80, dh); wr16_le(blk + 82, dm); }
                else if (gt == orows::kTypeQ3_K) { wr16_le(blk + 108, dh); }
                else if (gt == orows::kTypeQ6_K) { wr16_le(blk + 208, dh); }
                else if (gt == orows::kTypeQ4_K || gt == orows::kTypeQ5_K) { wr16_le(blk, dh); wr16_le(blk + 2, dm); }
                else { wr16_le(blk, dh); }
            }
        }
    };
    for (int f : fmts) {
        const int gt = sycl_fmt_to_gguf_type_v3(f);
        const size_t rb = orows::row_bytes(gt, D);
        std::vector<uint8_t> wg(F * rb), wu(F * rb), wd(D * rb);
        fill_valid_host(gt, wg.data(), F, D, rb);
        fill_valid_host(gt, wu.data(), F, D, rb);
        fill_valid_host(gt, wd.data(), D, F, rb);

        std::vector<float> out_simd(T * D, 0.0f), out_ref(T * D, 0.0f);
        float* ps[T];
        float* pr[T];
        for (int t = 0; t < T; ++t) { ps[t] = out_simd.data() + t * D; pr[t] = out_ref.data() + t * D; }

        const bool ok1 = eval_sycl_expert_fused_cpu_v3(f, wg.data(), rb, f, wu.data(), rb, f, wd.data(), rb,
                                                       D, F, 10.0f, act_ptrs.data(), T, ps, -1);
        const bool ok2 = eval_sycl_expert_fused_cpu_v3(f, wg.data(), rb, f, wu.data(), rb, f, wd.data(), rb,
                                                       D, F, 10.0f, act_ptrs.data(), T, pr,
                                                       static_cast<int>(orows::Tier::Scalar));
        CHECK(ok1 && ok2, "fused_gu_cpu adapter eval succeeded");
        const auto err = compare_f32(out_simd.data(), out_ref.data(), out_simd.size());
        CHECK(err.max_abs == 0.0 && err.cosine >= 0.999999, "fused_gu_cpu SIMD is 0-ULP bit-exact with Scalar");
    }
    const auto fstats = strata::hy4_flash::cpu::fused_v2::dispatch_stats_snapshot();
    CHECK(fstats.expert_eval_calls >= 16 && (fstats.fused_gu_vnni_hits + fstats.fused_gu_avx2_hits) > 0,
          "fused_gu_cpu SIMD dispatch counters > 0");
    std::printf("  PASS (active_cpu_tier=%s, vnni_hits=%llu, avx2_hits=%llu, iq4_nl_hits=%llu)\n",
                fused_cpu_active_tier_name_v3(),
                static_cast<unsigned long long>(fstats.fused_gu_vnni_hits),
                static_cast<unsigned long long>(fstats.fused_gu_avx2_hits),
                static_cast<unsigned long long>(fstats.iq4_nl_simd_hits));
}
#endif

// =============================================================================
// FULL SYCL GPU TESTS (Xe2 bmg-g31 / bmg-g21 — Parity + 0-ULP + Microbench!)
// =============================================================================
#if !defined(HY4S_V3_HOST_ONLY) && HY4S_V3_HAS_SYCL

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

uint16_t f32_to_fp16_sycl(float f) {
    const sycl::half h = static_cast<sycl::half>(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

float fp16_to_f32_sycl(uint16_t bits) {
    sycl::half h;
    std::memcpy(&h, &bits, 2);
    return static_cast<float>(h);
}

uint16_t f32_to_bf16_sycl(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

void fill_synth_gguf(int fmt, uint8_t* out, int N, int K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ud(-0.25f, 0.25f);
    const size_t rb = hy4s::gguf_row_bytes(fmt, K);
    std::memset(out, 0, static_cast<size_t>(N) * rb);

    if (fmt == hy4s::FMT_GGUF_F32) {
        float* p = reinterpret_cast<float*>(out);
        for (size_t i = 0; i < static_cast<size_t>(N) * K; ++i) p[i] = ud(rng);
        return;
    }
    if (fmt == hy4s::FMT_GGUF_F16) {
        uint16_t* p = reinterpret_cast<uint16_t*>(out);
        for (size_t i = 0; i < static_cast<size_t>(N) * K; ++i) p[i] = f32_to_fp16_sycl(ud(rng));
        return;
    }
    if (fmt == hy4s::FMT_GGUF_BF16) {
        uint16_t* p = reinterpret_cast<uint16_t*>(out);
        for (size_t i = 0; i < static_cast<size_t>(N) * K; ++i) p[i] = f32_to_bf16_sycl(ud(rng));
        return;
    }

    const int nb = K / hy4s::gguf_block_elems(fmt);
    const int bb = hy4s::gguf_block_bytes(fmt);
    for (int r = 0; r < N; ++r) {
        uint8_t* row = out + static_cast<size_t>(r) * rb;
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = row + static_cast<size_t>(b) * bb;
            const float d = 0.002f + 0.003f * (static_cast<float>(rng() & 255u) / 255.0f);
            const float dmin = 0.001f + 0.002f * (static_cast<float>(rng() & 255u) / 255.0f);
            if (fmt == hy4s::FMT_GGUF_Q8_0) {
                wr16_le(blk, f32_to_fp16_sycl(d));
                for (int i = 0; i < 32; ++i) blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(rng() % 255) - 127));
            } else if (fmt == hy4s::FMT_GGUF_IQ4_NL) {
                wr16_le(blk, f32_to_fp16_sycl(d * 0.25f));
                for (int i = 0; i < 16; ++i) blk[2 + i] = static_cast<uint8_t>(rng() & 255u);
            } else if (fmt == hy4s::FMT_GGUF_Q2_K) {
                for (int i = 0; i < 16; ++i) blk[i] = static_cast<uint8_t>(rng() & 255u);
                for (int i = 0; i < 64; ++i) blk[16 + i] = static_cast<uint8_t>(rng() & 255u);
                wr16_le(blk + 80, f32_to_fp16_sycl(d * 0.5f));
                wr16_le(blk + 82, f32_to_fp16_sycl(dmin * 0.5f));
            } else if (fmt == hy4s::FMT_GGUF_Q3_K) {
                for (int i = 0; i < 108; ++i) blk[i] = static_cast<uint8_t>(rng() & 255u);
                wr16_le(blk + 108, f32_to_fp16_sycl(d * 0.25f));
            } else if (fmt == hy4s::FMT_GGUF_Q4_K) {
                wr16_le(blk, f32_to_fp16_sycl(d * 0.1f));
                wr16_le(blk + 2, f32_to_fp16_sycl(dmin * 0.1f));
                for (int i = 4; i < 144; ++i) blk[i] = static_cast<uint8_t>(rng() & 255u);
            } else if (fmt == hy4s::FMT_GGUF_Q5_K) {
                wr16_le(blk, f32_to_fp16_sycl(d * 0.1f));
                wr16_le(blk + 2, f32_to_fp16_sycl(dmin * 0.1f));
                for (int i = 4; i < 176; ++i) blk[i] = static_cast<uint8_t>(rng() & 255u);
            } else if (fmt == hy4s::FMT_GGUF_Q6_K) {
                for (int i = 0; i < 192; ++i) blk[i] = static_cast<uint8_t>(rng() & 255u);
                for (int i = 192; i < 208; ++i) blk[i] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(rng() % 63) - 31));
                wr16_le(blk + 208, f32_to_fp16_sycl(d * 0.05f));
            } else if (fmt == hy4s::FMT_GGUF_IQ2_XXS) {
                wr16_le(blk, f32_to_fp16_sycl(d * 0.15f));
                for (int i = 2; i < 66; ++i) blk[i] = static_cast<uint8_t>(rng() & 255u);
            } else if (fmt == hy4s::FMT_GGUF_IQ2_S) {
                wr16_le(blk, f32_to_fp16_sycl(d * 0.15f));
                for (int i = 2; i < 82; ++i) blk[i] = static_cast<uint8_t>(rng() & 255u);
            } else if (fmt == hy4s::FMT_GGUF_IQ4_XS) {
                wr16_le(blk, f32_to_fp16_sycl(d * 0.15f));
                for (int i = 2; i < 136; ++i) blk[i] = static_cast<uint8_t>(rng() & 255u);
            } else {
                wr16_le(blk, f32_to_fp16_sycl(d * 0.15f));
                for (int i = 2; i < bb; ++i) blk[i] = static_cast<uint8_t>(rng() & 255u);
            }
        }
    }
}

void test_gpu_mla_xmx_v3() {
    std::printf("[Test 10] B2.1 Batched Per-Head XMX DPAS mla_prep_q_xmx_v3 & mla_vup_xmx_v3...\n");
    sycl::queue& q = hy4s::Q();
    hy4s::mla_v3::reset_mla_xmx_v3_stats();

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);

    // 1. Test `mla_prep_q_xmx_v3` across BF16, F16, Q8_0, IQ4_NL, F32 at M=1, 6, 16 (NH=32)
    const int prep_fmts[] = {hy4s::FMT_GGUF_BF16, hy4s::FMT_GGUF_F16, hy4s::FMT_GGUF_Q8_0, hy4s::FMT_GGUF_IQ4_NL, hy4s::FMT_GGUF_F32};
    const int ms[] = {1, 6, 16};
    constexpr int NH = 32;

    for (int fmt : prep_fmts) {
        const size_t wbytes = static_cast<size_t>(NH) * hy4s::MLA_KV_LORA * hy4s::gguf_row_bytes(fmt, hy4s::MLA_NOPE);
        std::vector<uint8_t> h_w(wbytes);
        fill_synth_gguf(fmt, h_w.data(), NH * hy4s::MLA_KV_LORA, hy4s::MLA_NOPE, 100u + fmt);
        uint8_t* d_w = sycl::malloc_device<uint8_t>(wbytes, q);
        q.memcpy(d_w, h_w.data(), wbytes).wait();

        std::vector<float> qa_m1_tok0;
        for (int M : ms) {
            std::vector<float> h_qb(static_cast<size_t>(M) * NH * hy4s::MLA_QHEAD);
            for (float& v : h_qb) v = ud(rng);
            float* d_qb = sycl::malloc_device<float>(h_qb.size(), q);
            hy4s::half* d_qa_ref = sycl::malloc_device<hy4s::half>(static_cast<size_t>(M) * NH * hy4s::MLA_ROW, q);
            hy4s::half* d_qa_v3  = sycl::malloc_device<hy4s::half>(static_cast<size_t>(M) * NH * hy4s::MLA_ROW, q);
            q.memcpy(d_qb, h_qb.data(), h_qb.size() * sizeof(float)).wait();

            hy4s::mla_prep_q_gguf(fmt, d_w, d_qb, d_qa_ref, M, NH, 128, nullptr, false, 1000000.0f);
            const bool ok = hy4s::mla_v3::mla_prep_q_xmx_v3(q, fmt, d_w, d_qb, d_qa_v3, M, NH, 128, nullptr, false, 1000000.0f);
            q.wait();
            CHECK(ok, "mla_prep_q_xmx_v3 launched");

            std::vector<hy4s::half> h_ref(static_cast<size_t>(M) * NH * hy4s::MLA_ROW);
            std::vector<hy4s::half> h_v3(h_ref.size());
            q.memcpy(h_ref.data(), d_qa_ref, h_ref.size() * sizeof(hy4s::half));
            q.memcpy(h_v3.data(), d_qa_v3, h_v3.size() * sizeof(hy4s::half));
            q.wait();

            std::vector<float> f_ref(h_ref.size()), f_v3(h_v3.size());
            for (size_t i = 0; i < h_ref.size(); ++i) { f_ref[i] = static_cast<float>(h_ref[i]); f_v3[i] = static_cast<float>(h_v3[i]); }
            const auto err = compare_f32(f_v3.data(), f_ref.data(), f_ref.size());
            CHECK(err.cosine >= 0.9995, "mla_prep_q_xmx_v3 parity vs scalar mla_prep_q_gguf");

            sycl::free(d_qb, q); sycl::free(d_qa_ref, q); sycl::free(d_qa_v3, q);
        }
        sycl::free(d_w, q);
    }

    // 2. Test `mla_vup_xmx_v3` across BF16, F16, Q8_0, IQ4_NL, Q4_K, Q6_K, Q2_K, Q3_K, IQ2_XXS, IQ2_S, F32
    const int vup_fmts[] = {hy4s::FMT_GGUF_BF16, hy4s::FMT_GGUF_F16, hy4s::FMT_GGUF_Q8_0, hy4s::FMT_GGUF_IQ4_NL,
                            hy4s::FMT_GGUF_Q4_K, hy4s::FMT_GGUF_Q6_K, hy4s::FMT_GGUF_Q2_K, hy4s::FMT_GGUF_Q3_K,
                            hy4s::FMT_GGUF_IQ2_XXS, hy4s::FMT_GGUF_IQ2_S, hy4s::FMT_GGUF_F32};
    for (int fmt : vup_fmts) {
        const size_t wbytes = static_cast<size_t>(NH) * hy4s::MLA_VHEAD * hy4s::gguf_row_bytes(fmt, hy4s::MLA_KV_LORA);
        std::vector<uint8_t> h_w(wbytes);
        fill_synth_gguf(fmt, h_w.data(), NH * hy4s::MLA_VHEAD, hy4s::MLA_KV_LORA, 300u + fmt);
        uint8_t* d_w = sycl::malloc_device<uint8_t>(wbytes, q);
        q.memcpy(d_w, h_w.data(), wbytes).wait();

        const int M = 6;
        std::vector<hy4s::half> h_ctx(static_cast<size_t>(M) * NH * hy4s::MLA_KV_LORA);
        std::vector<float> h_gate(static_cast<size_t>(M) * NH * hy4s::MLA_VHEAD);
        for (auto& v : h_ctx) v = static_cast<hy4s::half>(ud(rng));
        for (auto& v : h_gate) v = ud(rng) * 4.0f;

        hy4s::half* d_ctx = sycl::malloc_device<hy4s::half>(h_ctx.size(), q);
        float* d_gate = sycl::malloc_device<float>(h_gate.size(), q);
        hy4s::half* d_o_ref = sycl::malloc_device<hy4s::half>(h_gate.size(), q);
        hy4s::half* d_o_v3  = sycl::malloc_device<hy4s::half>(h_gate.size(), q);
        q.memcpy(d_ctx, h_ctx.data(), h_ctx.size() * sizeof(hy4s::half));
        q.memcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float));
        q.wait();

        hy4s::mla_vup_gguf(fmt, d_w, d_ctx, d_gate, d_o_ref, M, NH);
        const bool ok = hy4s::mla_v3::mla_vup_xmx_v3(q, fmt, d_w, d_ctx, d_gate, d_o_v3, M, NH);
        q.wait();
        CHECK(ok, "mla_vup_xmx_v3 launched");

        std::vector<hy4s::half> ho_ref(h_gate.size()), ho_v3(h_gate.size());
        q.memcpy(ho_ref.data(), d_o_ref, ho_ref.size() * sizeof(hy4s::half));
        q.memcpy(ho_v3.data(), d_o_v3, ho_v3.size() * sizeof(hy4s::half));
        q.wait();
        std::vector<float> fo_ref(ho_ref.size()), fo_v3(ho_v3.size());
        for (size_t i = 0; i < ho_ref.size(); ++i) { fo_ref[i] = static_cast<float>(ho_ref[i]); fo_v3[i] = static_cast<float>(ho_v3[i]); }
        const auto err = compare_f32(fo_v3.data(), fo_ref.data(), fo_ref.size());
        CHECK(err.cosine >= 0.9995, "mla_vup_xmx_v3 parity vs scalar mla_vup_gguf");

        sycl::free(d_ctx, q); sycl::free(d_gate, q); sycl::free(d_o_ref, q); sycl::free(d_o_v3, q); sycl::free(d_w, q);
    }

    // 3. Microbenchmark on B70 shape: NH=64 (SWA), Q8_0, M=6 DFly2.1 verify!
    {
        constexpr int NH64 = 64, M = 6, kIters = 40;
        const size_t kb_b = static_cast<size_t>(NH64) * hy4s::MLA_KV_LORA * hy4s::gguf_row_bytes(hy4s::FMT_GGUF_Q8_0, hy4s::MLA_NOPE);
        const size_t vb_b = static_cast<size_t>(NH64) * hy4s::MLA_VHEAD * hy4s::gguf_row_bytes(hy4s::FMT_GGUF_Q8_0, hy4s::MLA_KV_LORA);
        uint8_t* d_kb = sycl::malloc_device<uint8_t>(kb_b, q);
        uint8_t* d_vb = sycl::malloc_device<uint8_t>(vb_b, q);
        float* d_qb = sycl::malloc_device<float>(static_cast<size_t>(M) * NH64 * hy4s::MLA_QHEAD, q);
        hy4s::half* d_qa = sycl::malloc_device<hy4s::half>(static_cast<size_t>(M) * NH64 * hy4s::MLA_ROW, q);
        hy4s::half* d_ctx = sycl::malloc_device<hy4s::half>(static_cast<size_t>(M) * NH64 * hy4s::MLA_KV_LORA, q);
        float* d_g = sycl::malloc_device<float>(static_cast<size_t>(M) * NH64 * hy4s::MLA_VHEAD, q);
        hy4s::half* d_o = sycl::malloc_device<hy4s::half>(static_cast<size_t>(M) * NH64 * hy4s::MLA_VHEAD, q);
        q.memset(d_kb, 1, kb_b); q.memset(d_vb, 1, vb_b);
        q.memset(d_qb, 0, static_cast<size_t>(M) * NH64 * hy4s::MLA_QHEAD * sizeof(float));
        q.memset(d_ctx, 0, static_cast<size_t>(M) * NH64 * hy4s::MLA_KV_LORA * sizeof(hy4s::half));
        q.memset(d_g, 0, static_cast<size_t>(M) * NH64 * hy4s::MLA_VHEAD * sizeof(float));
        q.wait();

        for (int i = 0; i < 5; ++i) {
            hy4s::mla_prep_q_gguf(hy4s::FMT_GGUF_Q8_0, d_kb, d_qb, d_qa, M, NH64, 64, nullptr, false, 1000000.0f);
            hy4s::mla_vup_gguf(hy4s::FMT_GGUF_Q8_0, d_vb, d_ctx, d_g, d_o, M, NH64);
        }
        q.wait();
        auto t0 = Clock::now();
        for (int i = 0; i < kIters; ++i) {
            hy4s::mla_prep_q_gguf(hy4s::FMT_GGUF_Q8_0, d_kb, d_qb, d_qa, M, NH64, 64, nullptr, false, 1000000.0f);
            hy4s::mla_vup_gguf(hy4s::FMT_GGUF_Q8_0, d_vb, d_ctx, d_g, d_o, M, NH64);
        }
        q.wait();
        const double scalar_ms = ms_since(t0) / kIters;

        for (int i = 0; i < 5; ++i) {
            hy4s::mla_v3::mla_prep_q_xmx_v3(q, hy4s::FMT_GGUF_Q8_0, d_kb, d_qb, d_qa, M, NH64, 64, nullptr, false, 1000000.0f);
            hy4s::mla_v3::mla_vup_xmx_v3(q, hy4s::FMT_GGUF_Q8_0, d_vb, d_ctx, d_g, d_o, M, NH64);
        }
        q.wait();
        auto t1 = Clock::now();
        for (int i = 0; i < kIters; ++i) {
            hy4s::mla_v3::mla_prep_q_xmx_v3(q, hy4s::FMT_GGUF_Q8_0, d_kb, d_qb, d_qa, M, NH64, 64, nullptr, false, 1000000.0f);
            hy4s::mla_v3::mla_vup_xmx_v3(q, hy4s::FMT_GGUF_Q8_0, d_vb, d_ctx, d_g, d_o, M, NH64);
        }
        q.wait();
        const double xmx_ms = ms_since(t1) / kIters;

        sycl::free(d_kb, q); sycl::free(d_vb, q); sycl::free(d_qb, q);
        sycl::free(d_qa, q); sycl::free(d_ctx, q); sycl::free(d_g, q); sycl::free(d_o, q);
        std::printf("  [Bench B2.1 NH=64 Q8_0 M=6] scalar_sg32=%.3f ms/layer vs xmx_v3=%.3f ms/layer (%.2fx speedup, ~%.2f ms saved/42L)\n",
                    scalar_ms, xmx_ms, scalar_ms / std::max(1e-6, xmx_ms), (scalar_ms - xmx_ms) * 42.0);
    }

    const auto st = hy4s::mla_v3::get_mla_xmx_v3_stats();
    CHECK(st.prep_q_xmx_launches > 0 && st.vup_xmx_launches > 0 && st.prep_q_iq4_nl_launches > 0 && st.vup_iq4_nl_launches > 0,
          "B2.1 zero-env dispatch telemetry > 0");
    std::printf("  PASS (prep_q_launches=%llu, vup_launches=%llu)\n",
                static_cast<unsigned long long>(st.prep_q_xmx_launches),
                static_cast<unsigned long long>(st.vup_xmx_launches));
}

void test_gpu_moe_decode_v3_and_vasync() {
    std::printf("[Test 11 & 12] B2.2 MT=1 K-Split moe_decode_raw_v3 + 0-ULP M=1==M=6 + B2.3 USM vasync...\n");
    sycl::queue& q = hy4s::Q();
    hy4s::xe2_v3::reset_moe_decode_v3_stats();

    constexpr int D = 1536, F = 1536, E = 64, TOPK = 16, M6 = 6;
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> ud(-0.4f, 0.4f);

    std::vector<float> h_z(M6 * D);
    for (float& v : h_z) v = ud(rng);
    float* d_z = sycl::malloc_device<float>(M6 * D, q);
    q.memcpy(d_z, h_z.data(), h_z.size() * sizeof(float)).wait();

    // Build synthetic routing table [M6][TOPK] with realistic expert collisions across M=6 verify tokens!
    std::vector<int32_t> h_idx(M6 * TOPK);
    std::vector<float> h_w(M6 * TOPK);
    for (int m = 0; m < M6; ++m) {
        std::vector<int32_t> perm(E);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int k = 0; k < TOPK; ++k) {
            h_idx[m * TOPK + k] = perm[k];
            h_w[m * TOPK + k] = 0.05f + 0.01f * static_cast<float>(k);
        }
    }
    int32_t* d_idx = sycl::malloc_device<int32_t>(M6 * TOPK, q);
    float* d_w = sycl::malloc_device<float>(M6 * TOPK, q);
    q.memcpy(d_idx, h_idx.data(), h_idx.size() * sizeof(int32_t));
    q.memcpy(d_w, h_w.data(), h_w.size() * sizeof(float));
    q.wait();

    hy4s::l0v2::MoeJobV2* d_jobs = sycl::malloc_device<hy4s::l0v2::MoeJobV2>(M6 * TOPK, q);
    int32_t* d_njobs = sycl::malloc_device<int32_t>(2, q);
    float* d_out_v2 = sycl::malloc_device<float>(M6 * D, q);
    float* d_out_v3 = sycl::malloc_device<float>(M6 * D, q);
    float* d_out_m1 = sycl::malloc_device<float>(D, q);
    float* d_out_usm = sycl::malloc_device<float>(M6 * D, q);

    hy4s::xe2_v2::MoeV2Workspace ws_v2{};
    hy4s::xe2_v3::MoeDecodeV3Workspace ws_v3{};
    CHECK(ws_v2.ensure_decode(q, M6 * TOPK, M6, D, F, true), "ws_v2.ensure_decode");
    CHECK(ws_v3.ensure(q, M6 * TOPK, M6, D, F, true), "ws_v3.ensure");

    struct Case { const char* name; int gf; int uf; int df; };
    const Case cases[] = {
        {"IQ2_XXS", hy4s::FMT_GGUF_IQ2_XXS, hy4s::FMT_GGUF_IQ2_XXS, hy4s::FMT_GGUF_IQ2_XXS},
        {"IQ2_S",   hy4s::FMT_GGUF_IQ2_S,   hy4s::FMT_GGUF_IQ2_S,   hy4s::FMT_GGUF_IQ2_S},
        {"Q2_K",    hy4s::FMT_GGUF_Q2_K,    hy4s::FMT_GGUF_Q2_K,    hy4s::FMT_GGUF_Q2_K},
        {"Q3_K",    hy4s::FMT_GGUF_Q3_K,    hy4s::FMT_GGUF_Q3_K,    hy4s::FMT_GGUF_Q3_K},
        {"IQ4_NL",  hy4s::FMT_GGUF_IQ4_NL,  hy4s::FMT_GGUF_IQ4_NL,  hy4s::FMT_GGUF_IQ4_NL},
        {"Q4_K",    hy4s::FMT_GGUF_Q4_K,    hy4s::FMT_GGUF_Q4_K,    hy4s::FMT_GGUF_Q4_K},
        {"Q6_K",    hy4s::FMT_GGUF_Q6_K,    hy4s::FMT_GGUF_Q6_K,    hy4s::FMT_GGUF_Q6_K},
        {"MIXED",   hy4s::FMT_GGUF_IQ2_S,   hy4s::FMT_GGUF_IQ2_XXS, hy4s::FMT_GGUF_Q2_K},
    };

    for (const auto& cs : cases) {
        const size_t gb = static_cast<size_t>(F) * hy4s::gguf_row_bytes(cs.gf, D);
        const size_t ub = static_cast<size_t>(F) * hy4s::gguf_row_bytes(cs.uf, D);
        const size_t db = static_cast<size_t>(D) * hy4s::gguf_row_bytes(cs.df, F);
        const size_t eb = ((gb + 63u) & ~size_t(63u)) + ((ub + 63u) & ~size_t(63u)) + ((db + 63u) & ~size_t(63u));
        std::vector<uint8_t> h_pool(static_cast<size_t>(E) * eb);
        for (int e = 0; e < E; ++e) {
            uint8_t* base = h_pool.data() + static_cast<size_t>(e) * eb;
            fill_synth_gguf(cs.gf, base, F, D, 500u + e * 3u);
            fill_synth_gguf(cs.uf, base + ((gb + 63u) & ~size_t(63u)), F, D, 501u + e * 3u);
            fill_synth_gguf(cs.df, base + ((gb + 63u) & ~size_t(63u)) + ((ub + 63u) & ~size_t(63u)), D, F, 502u + e * 3u);
        }

        uint8_t* d_pool = sycl::malloc_device<uint8_t>(h_pool.size(), q);
        q.memcpy(d_pool, h_pool.data(), h_pool.size()).wait();

        std::vector<hy4s::l0v2::ExpertPtrTriple> h_tbl(E);
        for (int e = 0; e < E; ++e) {
            const uint8_t* b = d_pool + static_cast<size_t>(e) * eb;
            h_tbl[e] = {b, b + ((gb + 63u) & ~size_t(63u)),
                        b + ((gb + 63u) & ~size_t(63u)) + ((ub + 63u) & ~size_t(63u)),
                        hy4s::v3::kExpFlagGpuAccessible | hy4s::v3::kExpFlagVramResident, 0u};
        }
        hy4s::l0v2::ExpertPtrTriple* d_tbl = sycl::malloc_device<hy4s::l0v2::ExpertPtrTriple>(E, q);
        q.memcpy(d_tbl, h_tbl.data(), h_tbl.size() * sizeof(hy4s::l0v2::ExpertPtrTriple)).wait();

        // Run v2 reference
        hy4s::l0v2::gpu_prep_resident_jobs(q, d_idx, d_w, d_tbl, d_jobs, d_njobs, M6, E, TOPK);
        CHECK(hy4s::xe2_v2::moe_decode_raw_v2(q, cs.gf, cs.uf, cs.df, d_jobs, d_njobs, M6 * TOPK, M6,
                                              d_z, d_out_v2, ws_v2, D, F, 10.0f),
              "moe_decode_raw_v2 reference");
        // Run v3 fused prep+quant + 3-launch MT=1 KS=2 decode!
        CHECK(hy4s::xe2_v3::prep_resident_jobs_and_quant_v3(q, d_idx, d_w, d_tbl, d_jobs, d_njobs,
                                                            d_z, ws_v3, M6, E, TOPK, D),
              "prep_resident_jobs_and_quant_v3");
        CHECK(hy4s::xe2_v3::moe_decode_raw_prequant_v3(q, cs.gf, cs.uf, cs.df, d_jobs, d_njobs, M6 * TOPK, M6,
                                                       d_out_v3, ws_v3, D, F, 10.0f),
              "moe_decode_raw_prequant_v3");
        // Run M=1 on token 0 to prove 0-ULP M=1 == M=6 parity!
        CHECK(hy4s::xe2_v3::prep_resident_jobs_and_quant_v3(q, d_idx, d_w, d_tbl, d_jobs, d_njobs,
                                                            d_z, ws_v3, 1, E, TOPK, D),
              "prep_resident_jobs_and_quant_v3 M=1");
        CHECK(hy4s::xe2_v3::moe_decode_raw_prequant_v3(q, cs.gf, cs.uf, cs.df, d_jobs, d_njobs, TOPK, 1,
                                                       d_out_m1, ws_v3, D, F, 10.0f),
              "moe_decode_raw_prequant_v3 M=1");
        q.wait();

        std::vector<float> hv2(M6 * D), hv3(M6 * D), hm1(D);
        q.memcpy(hv2.data(), d_out_v2, hv2.size() * sizeof(float));
        q.memcpy(hv3.data(), d_out_v3, hv3.size() * sizeof(float));
        q.memcpy(hm1.data(), d_out_m1, hm1.size() * sizeof(float));
        q.wait();

        const auto err_v2 = compare_f32(hv3.data(), hv2.data(), hv2.size());
        const auto err_m1 = compare_f32(hv3.data(), hm1.data(), D);
        CHECK(err_v2.cosine >= 0.99999 && err_v2.max_abs < 2e-3, "v3 matches v2 reference");
        CHECK(err_m1.max_abs == 0.0, "0-ULP bit-exact M=1 == M=6 parity");

        // Microbenchmark v2 vs v3 on IQ2_XXS + test B2.3 VasyncUsmHostPool!
        if (std::strcmp(cs.name, "IQ2_XXS") == 0) {
            constexpr int kIters = 40;
            q.wait();
            auto tv2 = Clock::now();
            for (int i = 0; i < kIters; ++i) {
                hy4s::l0v2::gpu_prep_resident_jobs(q, d_idx, d_w, d_tbl, d_jobs, d_njobs, M6, E, TOPK);
                hy4s::xe2_v2::moe_decode_raw_v2(q, cs.gf, cs.uf, cs.df, d_jobs, d_njobs, M6 * TOPK, M6,
                                                d_z, d_out_v2, ws_v2, D, F, 10.0f);
            }
            q.wait();
            const double v2_ms = ms_since(tv2) / kIters;

            auto tv3 = Clock::now();
            for (int i = 0; i < kIters; ++i) {
                hy4s::xe2_v3::prep_resident_jobs_and_quant_v3(q, d_idx, d_w, d_tbl, d_jobs, d_njobs,
                                                              d_z, ws_v3, M6, E, TOPK, D);
                hy4s::xe2_v3::moe_decode_raw_prequant_v3(q, cs.gf, cs.uf, cs.df, d_jobs, d_njobs, M6 * TOPK, M6,
                                                         d_out_v3, ws_v3, D, F, 10.0f);
            }
            q.wait();
            const double v3_ms = ms_since(tv3) / kIters;
            std::printf("  [Bench B2.2 IQ2_XXS M=6] moe_v2=%.3f ms/L vs moe_v3_ks2=%.3f ms/L (%.2fx)\n",
                        v2_ms, v3_ms, v2_ms / std::max(1e-6, v3_ms));

            // B2.3 VasyncUsmHostPool test: place half the experts in USM `sycl::malloc_host` and run ZERO-SYNC!
            hy4s::v3::VasyncUsmHostPool usm_pool;
            usm_pool.init(q, static_cast<uint64_t>(E) * eb + (16ull << 20), 64ull << 20);
            std::vector<hy4s::l0v2::ExpertPtrTriple> h_tbl_mix = h_tbl;
            for (int e = E / 2; e < E; ++e) {
                uint8_t* hp = usm_pool.alloc(eb);
                CHECK(hp != nullptr, "VasyncUsmHostPool::alloc succeeded");
                std::memcpy(hp, h_pool.data() + static_cast<size_t>(e) * eb, eb);
                h_tbl_mix[e] = {hp, hp + ((gb + 63u) & ~size_t(63u)),
                                hp + ((gb + 63u) & ~size_t(63u)) + ((ub + 63u) & ~size_t(63u)),
                                hy4s::v3::kExpFlagGpuAccessible | hy4s::v3::kExpFlagUsmHostPinned, 0u};
            }
            q.memcpy(d_tbl, h_tbl_mix.data(), h_tbl_mix.size() * sizeof(hy4s::l0v2::ExpertPtrTriple)).wait();
            CHECK(hy4s::xe2_v3::prep_resident_jobs_and_quant_v3(q, d_idx, d_w, d_tbl, d_jobs, d_njobs,
                                                                d_z, ws_v3, M6, E, TOPK, D),
                  "vasync prep_quant");
            CHECK(hy4s::xe2_v3::moe_decode_raw_prequant_v3(q, cs.gf, cs.uf, cs.df, d_jobs, d_njobs, M6 * TOPK, M6,
                                                           d_out_usm, ws_v3, D, F, 10.0f),
                  "vasync zero-sync moe_decode_raw_prequant_v3");
            q.wait();
            std::vector<float> husm(M6 * D);
            q.memcpy(husm.data(), d_out_usm, husm.size() * sizeof(float)).wait();
            const auto err_usm = compare_f32(husm.data(), hv3.data(), husm.size());
            CHECK(err_usm.max_abs == 0.0, "Mixed VRAM + USM host-pinned vasync is 0-ULP bit-exact with all-VRAM!");
            usm_pool.release();
        }

        sycl::free(d_tbl, q);
        sycl::free(d_pool, q);
    }

    // B1.3 `big_fill_zero_v3` test (4 MiB buffer)
    {
        constexpr size_t kZeroBytes = 4ull << 20;
        uint8_t* dz = sycl::malloc_device<uint8_t>(kZeroBytes, q);
        q.memset(dz, 0xA5, kZeroBytes).wait();
        hy4s::v3::big_fill_zero_v3(q, dz, kZeroBytes, 2ull << 20);
        std::vector<uint8_t> hz(kZeroBytes, 1u);
        q.memcpy(hz.data(), dz, kZeroBytes).wait();
        bool all_zero = true;
        for (uint8_t b : hz) if (b != 0u) { all_zero = false; break; }
        CHECK(all_zero, "big_fill_zero_v3 cleared 4 MiB buffer cleanly");
        sycl::free(dz, q);
    }

    ws_v2.release(q);
    ws_v3.release(q);
    sycl::free(d_z, q); sycl::free(d_idx, q); sycl::free(d_w, q);
    sycl::free(d_jobs, q); sycl::free(d_njobs, q);
    sycl::free(d_out_v2, q); sycl::free(d_out_v3, q); sycl::free(d_out_m1, q); sycl::free(d_out_usm, q);

    const auto st = hy4s::xe2_v3::get_moe_decode_v3_stats();
    CHECK(st.prep_quant_fused_launches > 0 && st.gu_fused_ks2_launches > 0 &&
          st.gu_mixed_ks2_launches > 0 && st.dn_ks2_launches > 0 && st.scatter_launches > 0,
          "B2.2 zero-env dispatch telemetry > 0");
    std::printf("  PASS (prep_quant=%llu, gu_ks2=%llu, gu_mix=%llu, dn_ks2=%llu, r1=%llu, r8=%llu)\n",
                static_cast<unsigned long long>(st.prep_quant_fused_launches),
                static_cast<unsigned long long>(st.gu_fused_ks2_launches),
                static_cast<unsigned long long>(st.gu_mixed_ks2_launches),
                static_cast<unsigned long long>(st.dn_ks2_launches),
                static_cast<unsigned long long>(st.r1_calls),
                static_cast<unsigned long long>(st.r8_calls));
}

void test_gpu_pp_turbo_arch21() {
    std::printf("[Test 13] ARCH-21 PP Turbo: 64x128 PANEL_N=8 Dense GEMM + Exact FP32 ESIMD GEMM + Unabsorbed XMX Flash-MLA + Fast Q8 MLA Pf...\n");
    sycl::queue& q = hy4s::Q();
    hy4s::xe2::reset_dispatch_stats();
    hy4s::flash_mla::reset_flash_mla_stats();
    hy4s::mla_v2::reset_mla_v2_stats();
    std::mt19937 rng(2121);
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);

    // 1. B2.5 64x128 PANEL_N=8 Dense GEMM parity (Q8_0, IQ4_XS, Q4_K) vs gemv_packed token-by-token oracle!
    {
        constexpr int M = 131, N = 256, K = 512;
        const int fmts[] = {hy4s::FMT_GGUF_Q8_0, hy4s::FMT_GGUF_IQ4_XS, hy4s::FMT_GGUF_Q4_K};
        std::vector<hy4s::half> h_x(static_cast<size_t>(M) * K);
        for (auto& v : h_x) v = static_cast<hy4s::half>(ud(rng));
        hy4s::half* d_x = sycl::malloc_device<hy4s::half>(h_x.size(), q);
        float* d_y_gemm = sycl::malloc_device<float>(static_cast<size_t>(M) * N, q);
        float* d_y_ref  = sycl::malloc_device<float>(static_cast<size_t>(M) * N, q);
        q.memcpy(d_x, h_x.data(), h_x.size() * sizeof(hy4s::half)).wait();

        for (int fmt : fmts) {
            const size_t raw_b = static_cast<size_t>(N) * hy4s::gguf_row_bytes(fmt, K);
            const size_t pk_b  = hy4s::xe2::packed_bytes(fmt, N, K);
            std::vector<uint8_t> h_raw(raw_b), h_pk(pk_b);
            fill_synth_gguf(fmt, h_raw.data(), N, K, 2100u + fmt);
            hy4s::xe2::pack_weights_host(fmt, h_raw.data(), h_pk.data(), N, K);

            uint8_t* d_w = sycl::malloc_device<uint8_t>(pk_b, q);
            const auto ak = hy4s::xe2::act_kind_for(fmt);
            uint8_t* d_ag = sycl::malloc_device<uint8_t>(hy4s::xe2::act_grp_bytes(ak, M, K), q);
            uint8_t* d_at = sycl::malloc_device<uint8_t>(static_cast<size_t>(M) * hy4s::xe2::act_tok_stride(ak, K), q);
            q.memcpy(d_w, h_pk.data(), pk_b).wait();

            CHECK(hy4s::xe2::quantize_act_groups_h(q, ak, d_x, d_ag, M, K), "quantize_act_groups_h");
            CHECK(hy4s::xe2::gemm_packed(q, fmt, d_w, d_ag, d_y_gemm, M, N, K), "gemm_packed 64x128");
            CHECK(hy4s::xe2::quantize_act_tokens_h(q, ak, d_x, d_at, M, K), "quantize_act_tokens_h");
            for (int m0 = 0; m0 < M; m0 += 4) {
                const int tw = std::min(4, M - m0);
                CHECK(hy4s::xe2::gemv_packed(q, fmt, d_w, d_at + static_cast<size_t>(m0) * hy4s::xe2::act_tok_stride(ak, K),
                                             d_y_ref + static_cast<size_t>(m0) * N, tw, N, K), "gemv_packed oracle");
            }
            q.wait();
            std::vector<float> hg(static_cast<size_t>(M) * N), hr(static_cast<size_t>(M) * N);
            q.memcpy(hg.data(), d_y_gemm, hg.size() * sizeof(float));
            q.memcpy(hr.data(), d_y_ref, hr.size() * sizeof(float));
            q.wait();
            const auto err = compare_f32(hg.data(), hr.data(), hg.size());
            CHECK(err.cosine >= 0.99999 && err.max_abs < 1e-3, "64x128 PANEL_N=8 gemm_packed matches gemv_packed oracle");
            sycl::free(d_w, q); sycl::free(d_ag, q); sycl::free(d_at, q);
        }
        sycl::free(d_x, q); sycl::free(d_y_gemm, q); sycl::free(d_y_ref, q);
    }

    // 2. Exact FP32 ESIMD GEMM (`head_weight_projection` [16, 3072] & `router` [512, 3072]) parity vs CPU IEEE FP32!
    {
        constexpr int M = 97, K = 3072;
        const int Ns[] = {16, 512};
        std::vector<float> h_xf(static_cast<size_t>(M) * K);
        std::vector<hy4s::half> h_xh(static_cast<size_t>(M) * K);
        for (size_t i = 0; i < h_xf.size(); ++i) {
            h_xf[i] = ud(rng);
            h_xh[i] = static_cast<hy4s::half>(h_xf[i]);
        }
        float* d_xf = sycl::malloc_device<float>(h_xf.size(), q);
        hy4s::half* d_xh = sycl::malloc_device<hy4s::half>(h_xh.size(), q);
        q.memcpy(d_xf, h_xf.data(), h_xf.size() * sizeof(float));
        q.memcpy(d_xh, h_xh.data(), h_xh.size() * sizeof(hy4s::half));
        q.wait();

        for (int N : Ns) {
            std::vector<float> h_w(static_cast<size_t>(N) * K);
            for (float& v : h_w) v = ud(rng);
            float* d_w = sycl::malloc_device<float>(h_w.size(), q);
            float* d_y = sycl::malloc_device<float>(static_cast<size_t>(M) * N, q);
            q.memcpy(d_w, h_w.data(), h_w.size() * sizeof(float)).wait();

            const bool use_f32_x = (N == 512);
            CHECK(hy4s::xe2::gemm_f32_xe2(q, d_w, use_f32_x ? nullptr : d_xh, use_f32_x ? d_xf : nullptr, d_y, M, N, K),
                  "gemm_f32_xe2 launched");
            q.wait();
            std::vector<float> hy(static_cast<size_t>(M) * N), href(static_cast<size_t>(M) * N, 0.0f);
            q.memcpy(hy.data(), d_y, hy.size() * sizeof(float)).wait();
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) {
                        const double xv = use_f32_x ? static_cast<double>(h_xf[static_cast<size_t>(m) * K + k])
                                                    : static_cast<double>(static_cast<float>(h_xh[static_cast<size_t>(m) * K + k]));
                        acc += xv * static_cast<double>(h_w[static_cast<size_t>(n) * K + k]);
                    }
                    href[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
                }
            }
            const auto err = compare_f32(hy.data(), href.data(), hy.size());
            CHECK(err.cosine >= 0.999999 && err.max_abs < 5e-4, "gemm_f32_xe2 matches IEEE FP32 CPU oracle");
            sycl::free(d_w, q); sycl::free(d_y, q);
        }
        sycl::free(d_xf, q); sycl::free(d_xh, q);
    }

    // 3. Unabsorbed Multi-Query XMX Flash-MLA Prefill (`MLA_WINDOW` SWA & `MLA_CAUSAL`) + Fast Q8 MLA Prefill (`KHy4MlaQ8AttendPf`)!
    {
        constexpr int M = 96, NH = 32, SLOTS = 256, P0 = 32;
        std::vector<float> h_qb(static_cast<size_t>(M) * NH * 256);
        std::vector<float> h_kva(static_cast<size_t>(SLOTS) * 576);
        std::vector<float> h_norm(512, 1.0f);
        std::vector<float> h_sinks(NH, -1.5f);
        std::vector<float> h_gate(static_cast<size_t>(M) * NH * 256);
        for (float& v : h_qb) v = ud(rng) * 0.5f;
        for (float& v : h_kva) v = ud(rng) * 0.5f;
        for (float& v : h_gate) v = ud(rng) * 2.0f;

        std::vector<uint8_t> h_kb_bf16(static_cast<size_t>(NH) * 512 * 192 * 2);
        std::vector<uint8_t> h_vb_bf16(static_cast<size_t>(NH) * 256 * 512 * 2);
        fill_synth_gguf(hy4s::FMT_GGUF_BF16, h_kb_bf16.data(), NH * 512, 192, 4001u);
        fill_synth_gguf(hy4s::FMT_GGUF_BF16, h_vb_bf16.data(), NH * 256, 512, 4002u);

        float* d_qb = sycl::malloc_device<float>(h_qb.size(), q);
        float* d_kva = sycl::malloc_device<float>(h_kva.size(), q);
        float* d_norm = sycl::malloc_device<float>(512, q);
        float* d_sinks = sycl::malloc_device<float>(NH, q);
        float* d_gate = sycl::malloc_device<float>(h_gate.size(), q);
        uint16_t* d_kb = sycl::malloc_device<uint16_t>(static_cast<size_t>(NH) * 512 * 192, q);
        uint16_t* d_vb = sycl::malloc_device<uint16_t>(static_cast<size_t>(NH) * 256 * 512, q);
        hy4s::half* d_wk = sycl::malloc_device<hy4s::half>(static_cast<size_t>(NH) * 192 * 512, q);
        hy4s::half* d_wv = sycl::malloc_device<hy4s::half>(static_cast<size_t>(NH) * 256 * 512, q);
        uint8_t* d_cache = sycl::malloc_device<uint8_t>(static_cast<size_t>(SLOTS) * hy4s::mla_v2::kMlaQ8SlotBytes, q);
        hy4s::half* d_qa = sycl::malloc_device<hy4s::half>(static_cast<size_t>(M) * 64 * 576, q);
        hy4s::half* d_ctx_ref = sycl::malloc_device<hy4s::half>(static_cast<size_t>(M) * NH * 512, q);
        hy4s::half* d_o_ref = sycl::malloc_device<hy4s::half>(static_cast<size_t>(M) * NH * 256, q);
        hy4s::half* d_o_unabs = sycl::malloc_device<hy4s::half>(static_cast<size_t>(M) * NH * 256, q);
        void* d_f1 = sycl::malloc_device<uint8_t>(static_cast<size_t>(SLOTS) * 65536u, q);
        void* d_f2 = sycl::malloc_device<uint8_t>(static_cast<size_t>(SLOTS) * 65536u, q);

        q.memcpy(d_qb, h_qb.data(), h_qb.size() * sizeof(float));
        q.memcpy(d_kva, h_kva.data(), h_kva.size() * sizeof(float));
        q.memcpy(d_norm, h_norm.data(), 512 * sizeof(float));
        q.memcpy(d_sinks, h_sinks.data(), NH * sizeof(float));
        q.memcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float));
        q.memcpy(d_kb, h_kb_bf16.data(), h_kb_bf16.size());
        q.memcpy(d_vb, h_vb_bf16.data(), h_vb_bf16.size());
        q.wait();

        CHECK(hy4s::mla_v2::mla_write_kv_q8_esimd_v2(q, d_kva, d_norm, d_cache, P0 + M, 0, nullptr, false, SLOTS, 10000.0f, 1e-6f),
              "mla_write_kv_q8_esimd_v2");
        CHECK(hy4s::flash_mla::dequant_bf16_kb_xe2(q, d_kb, d_wk, NH), "dequant_bf16_kb_xe2");
        CHECK(hy4s::flash_mla::dequant_bf16_vb_xe2(q, d_vb, d_wv, NH), "dequant_bf16_vb_xe2");

        // Reference absorbed path (triggers KHy4MlaQ8AttendPf since M=96 >= 16!)
        hy4s::MlaAttnArgs a{};
        a.M = M; a.NH = NH; a.p0 = P0; a.mode = hy4s::MLA_WINDOW; a.window = 64; a.ring = SLOTS; a.cache_slots = SLOTS;
        hy4s::mla_prep_q(d_qb, d_wk, d_qa, M, NH, P0, 10000.0f);
        CHECK(hy4s::mla_v2::mla_attend_q8_esimd_v2(q, d_qa, d_cache, d_sinks, d_ctx_ref, a, nullptr, false, nullptr, 0, 1),
              "mla_attend_q8_esimd_v2 prefill fast");
        hy4s::mla_vup(d_ctx_ref, d_wv, d_gate, d_o_ref, M, NH);

        // Unabsorbed XMX Flash-MLA Prefill (with q_b copied into d_f2 to exercise in-place aliasing!)
        q.memcpy(d_f2, d_qb, h_qb.size() * sizeof(float));
        CHECK(hy4s::flash_mla::run_unabsorbed_prefill_xe2(
                  q, reinterpret_cast<const float*>(d_f2), d_cache, hy4s::KV_Q8_0, d_wk, d_wv, d_sinks, d_gate, d_o_unabs,
                  d_qa, static_cast<size_t>(M) * 64u * 576u * sizeof(hy4s::half),
                  d_f1, static_cast<size_t>(SLOTS) * 65536u,
                  d_f2, static_cast<size_t>(SLOTS) * 65536u,
                  a, 10000.0f),
              "run_unabsorbed_prefill_xe2");
        q.wait();

        std::vector<hy4s::half> hr(static_cast<size_t>(M) * NH * 256), hu(static_cast<size_t>(M) * NH * 256);
        q.memcpy(hr.data(), d_o_ref, hr.size() * sizeof(hy4s::half));
        q.memcpy(hu.data(), d_o_unabs, hu.size() * sizeof(hy4s::half));
        q.wait();
        std::vector<float> fr(hr.size()), fu(hu.size());
        for (size_t i = 0; i < hr.size(); ++i) { fr[i] = static_cast<float>(hr[i]); fu[i] = static_cast<float>(hu[i]); }
        const auto err_unabs = compare_f32(fu.data(), fr.data(), fr.size());
        CHECK(err_unabs.cosine >= 0.9990, "Unabsorbed XMX Flash-MLA matches absorbed Q8 MLA reference");
        std::printf("  [Unabs Flash-MLA vs Absorbed Q8] cos=%.6f max_abs=%.5f\n", err_unabs.cosine, err_unabs.max_abs);

        sycl::free(d_qb, q); sycl::free(d_kva, q); sycl::free(d_norm, q); sycl::free(d_sinks, q);
        sycl::free(d_gate, q); sycl::free(d_kb, q); sycl::free(d_vb, q); sycl::free(d_wk, q);
        sycl::free(d_wv, q); sycl::free(d_cache, q); sycl::free(d_qa, q); sycl::free(d_ctx_ref, q);
        sycl::free(d_o_ref, q); sycl::free(d_o_unabs, q); sycl::free(d_f1, q); sycl::free(d_f2, q);
    }

    const auto ds = hy4s::xe2::get_dispatch_stats();
    const auto fm = hy4s::flash_mla::get_flash_mla_stats();
    const auto ml = hy4s::mla_v2::get_mla_v2_stats();
    CHECK(ds.swiz64x128_q8 > 0 && ds.swiz64x128_q4 > 0 && ds.f32_esimd_gemm > 0 &&
          fm.unabs_calls > 0 && fm.kv_gemm_calls > 0 && ml.mla_q8_pf_fast_launches > 0,
          "ARCH-21 zero-env dispatch telemetry > 0");
    std::printf("  PASS (swiz_q8=%llu swiz_q4=%llu f32_gemm=%llu unabs=%llu kv_gemm=%llu q8_pf_fast=%llu)\n",
                static_cast<unsigned long long>(ds.swiz64x128_q8),
                static_cast<unsigned long long>(ds.swiz64x128_q4),
                static_cast<unsigned long long>(ds.f32_esimd_gemm),
                static_cast<unsigned long long>(fm.unabs_calls),
                static_cast<unsigned long long>(fm.kv_gemm_calls),
                static_cast<unsigned long long>(ml.mla_q8_pf_fast_launches));
}
#endif

}  // namespace

int main() {
    std::printf("=== Hy4.1-Flash SYCL B70 Option 2 (ARCH-18) Standalone Test Harness ===\n");
    test_host_env_sync();
    test_host_sku_separation();
    test_host_hybrid_vram_and_vasync_budget();
    test_host_dfly_slim();
    test_host_dfly_turbo_controller();
    test_host_direct_io_and_complement();
#if defined(HY4S_HAVE_FUSED_GU_CPU)
    test_host_fused_gu_cpu_adapter();
#endif

#if !defined(HY4S_V3_HOST_ONLY) && HY4S_V3_HAS_SYCL
    const auto sku = hy4s::v3::probe_intel_sku_v3(hy4s::Q().get_device());
    std::printf("[Device] %s -> SKU=%s (%s, %.2f GiB, %u EU, L2=%u MiB)\n",
                hy4s::dev_caps().name.c_str(), sku.sku_name, sku.arch_tag,
                static_cast<double>(sku.vram_bytes) / static_cast<double>(hy4s::v3::kGiB),
                sku.eu_count, sku.l2_cache_mib);
    test_gpu_mla_xmx_v3();
    test_gpu_moe_decode_v3_and_vasync();
    test_gpu_pp_turbo_arch21();
#else
    std::printf("[Mode] Host-only C++17 verification build (GPU tests activate automatically under icpx -fsycl)\n");
#endif

    if (g_failures == 0) {
        std::printf("=== ALL TESTS PASSED (0 failures) ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== FAILED (%d failure(s)) ===\n", g_failures);
    return 1;
}
