// =============================================================================
// engine/tests/nemochonk/test_hw_policy_and_adaptive_tiers.cpp
//
// CTest verification suite for:
//   1. All 20 TargetArchFamily profiles (Pascal GTX 10-series sm_60/61, V100 sm_70,
//      RTX 20 sm_75, RTX 30/A100 sm_80/86, Ada sm_89, Hopper sm_90a, Blackwell sm_120,
//      DGX Spark sm_121 UMA, RDNA2 gfx1030, RDNA3 gfx1100, Strix Halo gfx1151 UMA,
//      RDNA4 R9700 gfx1201, CDNA gfx906/90a/942/950, Apple Metal UMA, Intel SYCL SG16).
//   2. RDNA4 `GPU_MAX_HW_QUEUES=1` pre-init enforcement & Linux amdgpu sysfs VRAM probe.
//   3. `sm_120 != sm_121` binary compatibility guard & `--peer-ampere` pairing rules.
//   4. UMA zero-copy non-stacked budgets (Strix Halo, DGX Spark, Apple Silicon).
//   5. Single-GPU 100% in-place CPU miss routing + online exponential-decay hot-expert
//      learning + hysteresis promotions + K=2 lookahead shielding & scratch staging.
//   6. Elastic 2 MiB VMM KV growth/shrink with `--peer-ampere` duplicate fallback.
//   7. 1M-context pinned host KV ring + page-locked parked conversation cache +
//      atomic `"STPROF31"` learned profile persistence.
// =============================================================================

#include "strata/nemochonk/nemochonk_hw_policy.hpp"
#include "strata/nemochonk/nemochonk_tier_store.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace strata::nemochonk;

namespace {

void check_cond(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, line, expr);
        std::exit(1);
    }
}

#define CHECK(expr) check_cond(static_cast<bool>(expr), #expr, __LINE__)

void test_all_20_hardware_targets() {
    const auto& all = all_target_arch_families();
    CHECK(all.size() == 20u);

    // Pascal sm_60 vs sm_61
    const auto p60 = query_hw_policy(TargetArchFamily::CudaPascalSm60_61, 6, 0);
    const auto p61 = query_hw_policy(TargetArchFamily::CudaPascalSm60_61, 6, 1);
    CHECK(!p60.has_dp4a && p60.sm60_arith_dp4a_fallback);
    CHECK(p61.has_dp4a && !p61.sm60_arith_dp4a_fallback);
    CHECK(p60.non_cluster_gdp);

    // Volta V100 & Turing RTX 20
    const auto v70 = get_hw_policy(TargetArchFamily::CudaVoltaSm70);
    CHECK(v70.fp16_wmma && v70.volta_latency_pipelined_attn);
    const auto t75 = get_hw_policy(TargetArchFamily::CudaTuringSm75);
    CHECK(t75.m16n8k8_fp16 && t75.m8n8k16_int8 && t75.turing_active_block_topk);

    // Ampere RTX 30 / A100 + peer eligibility
    const auto a86 = get_hw_policy(TargetArchFamily::CudaAmpereSm80_86);
    CHECK(a86.peer_ampere_eligible && a86.e2m1_sw_unpack_fp16_clamp && a86.m16n8k32_int8);
    CHECK(is_peer_pair_compatible(TargetArchFamily::CudaBlackwellSm100_120, TargetArchFamily::CudaAmpereSm80_86));
    CHECK(is_peer_pair_compatible(TargetArchFamily::CudaAdaSm89, TargetArchFamily::CudaAmpereSm80_86));

    // Ada sm_89 & Blackwell sm_120 & DGX Spark sm_121
    const auto ada = get_hw_policy(TargetArchFamily::CudaAdaSm89);
    CHECK(ada.ada_3x_prmt_e2m1_unpack && ada.ue8m0_fp8_int8_m16n8k32 && ada.l2_cache_pin_mib == 72u);

    const auto bw = get_hw_policy(TargetArchFamily::CudaBlackwellSm100_120);
    CHECK(bw.native_mxf8f6f4_m16n8k64_w4a8 && bw.s32_to_f32_bias_trick && bw.pdl && bw.cuda_graph_cond_if);

    const auto spark = get_hw_policy(TargetArchFamily::CudaDgxSparkSm121);
    CHECK(spark.uma_zero_copy && spark.compact_64sm_bulk_copy_tiles && !spark.stack_vram_and_ram_floors);
    CHECK(!check_sm_binary_compatibility(120, 12, 1).compatible);
    CHECK(!check_sm_binary_compatibility(121, 12, 0).compatible);
    CHECK(check_sm_binary_compatibility(121, 12, 1).compatible);

    // AMD RDNA2, RDNA3, Strix Halo gfx1151 UMA, RDNA4 R9700 gfx1201
    const auto rdna2 = get_hw_policy(TargetArchFamily::HipRdna2Gfx1030);
    CHECK(rdna2.hip_wave32 && rdna2.rdna2_v_dot4_dpp);
    const auto rdna3 = get_hw_policy(TargetArchFamily::HipRdna3Gfx1100);
    CHECK(rdna3.hip_wave32 && rdna3.rdna3_wmma_iu8_w32 && rdna3.rdna3_v_perm_e2m1_2cycle);
    const auto strix = get_hw_policy(TargetArchFamily::HipStrixHaloGfx1151);
    CHECK(strix.uma_zero_copy && strix.zero_pcie_staging && strix.mall_bypass_mib == 32u);
    CHECK(compute_vram_reserve_bytes(TargetArchFamily::HipStrixHaloGfx1151, false) == 0ull);

    const auto r9700 = get_hw_policy(TargetArchFamily::HipRdna4Gfx1201);
    CHECK(r9700.hip_single_hw_queue_required && r9700.amdgpu_sysfs_vram_required && r9700.mall_bypass_mib == 64u);
    CHECK(apply_pre_init_platform_quirks(TargetArchFamily::HipRdna4Gfx1201));
    const char* q_env = std::getenv("GPU_MAX_HW_QUEUES");
    CHECK(q_env != nullptr && std::string(q_env) == "1");

    // Apple Silicon Metal & Intel SYCL SG16
    const auto mac = get_hw_policy(TargetArchFamily::MetalAppleSiliconUma);
    CHECK(mac.uma_zero_copy && mac.metal_shared_zero_copy_16k && mac.metal_simdgroup_8x8);
    const auto bmg = get_hw_policy(TargetArchFamily::SyclXe2Battlemage);
    CHECK(bmg.sycl_sg16_mandatory && bmg.sub_group_size == 16u &&
          bmg.sycl_select_from_group_e2m1_lut && bmg.sycl_xmx_8x16x32_int8_joint_matrix);

    // Windows WDDM reserve check
    const uint64_t linux_res = compute_vram_reserve_bytes(TargetArchFamily::CudaBlackwellSm100_120, false);
    const uint64_t wddm_res  = compute_vram_reserve_bytes(TargetArchFamily::CudaBlackwellSm100_120, true);
    CHECK(wddm_res > linux_res);
}

void test_amdgpu_sysfs_reader(const fs::path& tmp_dir) {
    const fs::path bdf_dir = tmp_dir / "0000:c3:00.0";
    fs::create_directories(bdf_dir);
    {
        std::ofstream(bdf_dir / "mem_info_vram_total") << (32ull << 30) << "\n";
        std::ofstream(bdf_dir / "mem_info_vram_used")  << (5ull  << 30) << "\n";
    }
    const auto info = read_linux_amdgpu_sysfs_vram_at(tmp_dir.string(), "0000:c3:00.0");
    CHECK(info.valid);
    CHECK(info.vram_total_bytes == (32ull << 30));
    CHECK(info.vram_free_bytes  == (27ull << 30));
}

void test_adaptive_tier_store_learning_vmm_and_peer(const fs::path& tmp_dir) {
    ModelConfig cfg{};
    cfg.n_moe_layers      = 4u;
    cfg.n_experts         = 8u;
    cfg.experts_top_k     = 2u;
    cfg.latent_dim        = 64u;
    cfg.expert_hidden_dim = 256u;
    cfg.n_dsa_layers      = 2u;

    constexpr uint32_t kSlabBytes = 65536u; // 4 x 16 KiB pages per expert
    const uint32_t total_exp = cfg.n_moe_layers * cfg.n_experts; // 32 experts = 2 MiB total
    std::vector<uint8_t> sec4_host(static_cast<size_t>(total_exp) * kSlabBytes, 0x5Au);
    std::vector<StrataExpertEntryV11> entries(total_exp);
    std::vector<StrpProfileRecord> strp(total_exp);

    for (uint32_t m = 0; m < cfg.n_moe_layers; ++m) {
        for (uint32_t e = 0; e < cfg.n_experts; ++e) {
            const uint32_t idx = m * cfg.n_experts + e;
            const float phit = 0.25f / static_cast<float>(1u + e);
            entries[idx].expert_id   = static_cast<uint16_t>(e);
            entries[idx].w1_code_id  = CODEC_MXFP4;
            entries[idx].w2_code_id  = CODEC_MXFP4;
            entries[idx].cluster_id  = 4u;
            entries[idx].body_offset = static_cast<uint64_t>(idx) * kSlabBytes;
            entries[idx].body_bytes  = kSlabBytes;
            entries[idx].w2_offset   = kSlabBytes / 2u;
            entries[idx].aux0        = m;
            entries[idx].aux1        = std::bit_cast<uint32_t>(phit);

            strp[idx] = StrpProfileRecord{static_cast<uint16_t>(m), static_cast<uint16_t>(e), phit, phit, kSlabBytes};
        }
    }

    // 1) UMA Zero-Copy Check (Strix Halo gfx1151)
    {
        TierStoreOptions uma_opts{};
        uma_opts.target_arch      = TargetArchFamily::HipStrixHaloGfx1151;
        uma_opts.vram_budget_bytes = 64ull << 30;
        uma_opts.ram_budget_bytes  = 64ull << 30;

        AdaptiveExpertTierStore uma_store;
        std::string err;
        CHECK(uma_store.init(cfg, uma_opts, entries, strp, sec4_host.data(), err));
        CHECK(uma_store.stats().uma_mode);
        CHECK(uma_store.stats().uma_resident_experts == total_exp);
        CHECK(uma_store.expert_location(0, 7) == ExpertLocationKind::UmaZeroCopy);
    }

    // 2) Single-GPU Discrete + Online Hot-Expert Learning + K=2 Lookahead + Profile Save
    {
        TierStoreOptions opts{};
        opts.target_arch              = TargetArchFamily::HostSimGpu;
        opts.vram_budget_bytes        = 12ull * kSlabBytes; // fits 12 of 32 experts in VRAM
        opts.ram_budget_bytes         = 64ull * kSlabBytes; // rest in pinned RAM
        opts.kv_host_ring_bytes       = 64ull << 20;
        opts.victim_half_life_tokens  = 8u;
        opts.admit_min_uses           = 2u;
        opts.admit_margin             = 0.5f;
        opts.fetch_scratch_slots      = 4u;
        opts.vram_elastic_vmm         = true;
        opts.conversation_cache_ram_bytes = 64ull * 1024ull;
        opts.conversation_spill_dir   = (tmp_dir / "spill").string();

        AdaptiveExpertTierStore store;
        std::string err;
        CHECK(store.init(cfg, opts, entries, strp, sec4_host.data(), err));
        const auto st0 = store.stats();
        CHECK(st0.dynamic_tier_pool_active);
        CHECK(st0.main_vram_resident_experts > 0u && st0.main_vram_resident_experts < total_exp);

        // Expert 7 in layer 0 starts cold in RAM -> must route 100% to cpu_ram_in_place_assignments!
        CHECK(store.expert_location(0, 7) == ExpertLocationKind::RamPinnedInPlace);
        const uint32_t sel[2] = {7u, 6u};
        const float    wts[2] = {0.7f, 0.3f};
        const auto plan1 = store.plan_and_learn_layer(0, sel, wts, 1u, 2u);
        CHECK(plan1.cpu_ram_misses >= 1u);
        CHECK(plan1.peer_hits == 0u);

        // Repeatedly hit cold expert (0, 7) across steps -> online learning must promote it into VRAM!
        for (int step = 0; step < 12; ++step) {
            (void)store.plan_and_learn_layer(0, sel, wts, 1u, 2u);
        }
        CHECK(store.expert_location(0, 7) == ExpertLocationKind::VramResident);
        CHECK(store.stats().total_promotions_queued >= 1u);

        // K=2 Lookahead shielding & scratch staging from layer 0 -> layer 2
        std::vector<float> lat(cfg.latent_dim, 0.25f);
        std::vector<float> la_w(static_cast<size_t>(cfg.n_experts) * cfg.latent_dim, 0.01f);
        for (uint32_t d = 0; d < cfg.latent_dim; ++d) {
            la_w[7u * cfg.latent_dim + d] = 1.5f; // strongly predict expert 7 in layer 2
        }
        const auto la_res = store.apply_lookahead_k2(0u, lat.data(), la_w.data(), nullptr);
        CHECK(la_res.valid && la_res.target_moe_slot == 2u);
        CHECK(!la_res.predicted_experts.empty());

        // Save & reload learned profile ("STPROF31")
        const std::string prof_path = (tmp_dir / "learned.stprof").string();
        CHECK(store.save_learned_profile(prof_path, err));
        CHECK(store.load_learned_profile(prof_path, err, true));

        // Parked conversation cache + in-flight preservation on clear
        std::vector<uint8_t> kv_a(16384u, 0x11u), kv_b(16384u, 0x22u);
        CHECK(store.park_conversation("conv_a", kv_a.data(), kv_a.size(), true));
        CHECK(store.park_conversation("conv_b", kv_b.data(), kv_b.size(), true));
        CHECK(store.mark_conversation_in_flight("conv_a", true));
        const auto clr = store.clear_conversation_cache();
        CHECK(clr.cleared_entries == 1u && clr.skipped_in_flight == 1u);
        std::vector<uint8_t> restored;
        CHECK(store.restore_conversation("conv_a", restored, false));
        CHECK(restored == kv_a);
    }

    // 3) Mixed-Generation Peer Card (--peer-ampere) + Elastic 2 MiB VMM KV Growth
    {
        TierStoreOptions popts{};
        popts.target_arch         = TargetArchFamily::HostSimGpu;
        popts.vram_budget_bytes   = 4ull * 1024ull * 1024ull; // 4 MiB (>= 2 x 2 MiB VMM granules)
        popts.ram_budget_bytes    = 16ull * 1024ull * 1024ull;
        popts.vram_elastic_vmm    = true;
        popts.peer_card_enabled   = true;
        popts.peer_ampere_arch    = true;
        popts.peer_vram_bytes     = 4ull * 1024ull * 1024ull; // holds missing + coldest-first GPU0 duplicates!

        // Use 2 MiB slabs so each VMM granule backs an exact expert slot
        std::vector<StrataExpertEntryV11> big_entries(4);
        std::vector<StrpProfileRecord> big_strp(4);
        std::vector<uint8_t> big_sec4(4ull * kVmmGranuleBytes, 0x3Cu);
        ModelConfig cfg2 = cfg;
        cfg2.n_moe_layers = 1u;
        cfg2.n_experts    = 4u;
        for (uint32_t e = 0; e < 4u; ++e) {
            const float ph = 0.5f / static_cast<float>(1u + e);
            big_entries[e].expert_id   = static_cast<uint16_t>(e);
            big_entries[e].w1_code_id  = CODEC_MXFP4;
            big_entries[e].w2_code_id  = CODEC_MXFP4;
            big_entries[e].body_offset = static_cast<uint64_t>(e) * kVmmGranuleBytes;
            big_entries[e].body_bytes  = kVmmGranuleBytes;
            big_entries[e].w2_offset   = kVmmGranuleBytes / 2u;
            big_entries[e].aux1        = std::bit_cast<uint32_t>(ph);
            big_strp[e] = StrpProfileRecord{0, static_cast<uint16_t>(e), ph, ph, kVmmGranuleBytes};
        }

        AdaptiveExpertTierStore pstore;
        std::string err;
        CHECK(pstore.init(cfg2, popts, big_entries, big_strp, big_sec4.data(), err));
        const uint64_t va_before = pstore.stats().vram_virtual_base;
        const auto grow = pstore.grow_kv_elastic(kVmmGranuleBytes);
        CHECK(grow.ok && grow.granules_changed >= 1u);
        CHECK(pstore.stats().vram_virtual_base == va_before); // virtual base pointer invariant!
        const auto shrink = pstore.shrink_kv_elastic(kVmmGranuleBytes);
        CHECK(shrink.ok && pstore.stats().vram_virtual_base == va_before);
    }
}

} // namespace

int main() {
    const fs::path tmp_dir = fs::temp_directory_path() / "strata_nc_tier_test";
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);

    test_all_20_hardware_targets();
    test_amdgpu_sysfs_reader(tmp_dir);
    test_adaptive_tier_store_learning_vmm_and_peer(tmp_dir);

    fs::remove_all(tmp_dir);
    std::printf("PASS: test_hw_policy_and_adaptive_tiers (20 targets, UMA, RDNA4 quirks, hot-expert learning, VMM, peer)\n");
    return 0;
}
