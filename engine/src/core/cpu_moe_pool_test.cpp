// src/core/cpu_moe_pool_test.cpp - Unit tests for universal concurrent CPU-miss MoE policy & calibrator.
#include "strata/core/cpu_moe_pool.hpp"

#include <cmath>
#include <cstdio>

namespace {

int fails = 0;

void check(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, msg);
        ++fails;
    }
}

#define CHECK(c) check((c), #c, __LINE__)

bool near(double a, double b, double eps = 1e-6) {
    return std::fabs(a - b) <= eps;
}

}  // namespace

int main() {
    using namespace strata::core;

    // 1. STRATA_CPU_EXPERTS parser
    {
        auto c0 = parse_cpu_experts_env(nullptr);
        CHECK(c0.mode == CpuExpertsMode::Auto && c0.forced_threads == 0);
        auto c1 = parse_cpu_experts_env("auto");
        CHECK(c1.mode == CpuExpertsMode::Auto);
        auto c2 = parse_cpu_experts_env("AUTO");
        CHECK(c2.mode == CpuExpertsMode::Auto);
        auto c3 = parse_cpu_experts_env("0");
        CHECK(c3.mode == CpuExpertsMode::Off && c3.forced_threads == 0);
        auto c4 = parse_cpu_experts_env("off");
        CHECK(c4.mode == CpuExpertsMode::Off);
        auto c5 = parse_cpu_experts_env("12");
        CHECK(c5.mode == CpuExpertsMode::Fixed && c5.forced_threads == 12);
        auto c6 = parse_cpu_experts_env(" 8 ");
        CHECK(c6.mode == CpuExpertsMode::Fixed && c6.forced_threads == 8);
        auto c7 = parse_cpu_experts_env("bogus");
        CHECK(c7.mode == CpuExpertsMode::Auto);
        CHECK(default_auto_cpu_miss_workers(6) == 0);
        CHECK(default_auto_cpu_miss_workers(16) == 0);
        CHECK(default_auto_cpu_miss_workers(32) == 16);
        CHECK(default_auto_cpu_miss_workers(44) == 16);
    }

    // 2. Zero-overhead dormant mode when 100% resident (pool_frac >= 0.99)
    {
        CpuMoeActivationInput in;
        in.pool_frac = 1.0;
        in.link_gbs = 28.0;
        in.cpu_workers = 16;
        in.auto_device_hits = true;
        auto p = plan_cpu_moe_activation(in);
        CHECK(p.dormant);
        CHECK(!p.cpu_miss_enabled);
        CHECK(!p.self_calibrate);
        CHECK(!p.override_auto_devhits);

        in.pool_frac = 0.992;
        p = plan_cpu_moe_activation(in);
        CHECK(p.dormant);
        CHECK(!p.cpu_miss_enabled);

        // --vram-elastic can take experts out of VRAM later: a full cache is planned like a spill, so that the misses get a measured share
        in.pool_frac = 1.0;
        in.vram_elastic = true;
        p = plan_cpu_moe_activation(in);
        CHECK(!p.dormant);
        CHECK(p.cpu_miss_enabled);
        CHECK(p.self_calibrate);
        CHECK(p.initial_pcie_frac >= 0.10 && p.initial_pcie_frac <= 0.95);
    }

    // 3. 24-32 GB card spilling (e.g. RTX 5090 / 4090 / 3090 under UD-Q8_K_XL or C8/C32)
    {
        CpuMoeActivationInput in;
        in.pool_frac = 0.40;
        in.link_gbs = 52.0;        // PCIe 5.0 x16
        in.cpu_workers = 16;
        in.auto_device_hits = true;
        in.user_device_hits = false;
        in.pcie_capable = true;
        auto p = plan_cpu_moe_activation(in);
        CHECK(!p.dormant);
        CHECK(p.cpu_miss_enabled);
        CHECK(p.self_calibrate);
        CHECK(p.override_auto_devhits);   // fixes the >16 GiB auto-DEVICE_HITS spill bug
        CHECK(p.initial_pcie_frac >= 0.10 && p.initial_pcie_frac <= 0.95);

        // Explicit user STRATA_VERIFY_DEVICE_HITS=1 must still be respected at C1
        in.user_device_hits = true;
        auto p_user = plan_cpu_moe_activation(in);
        CHECK(!p_user.dormant);
        CHECK(p_user.cpu_miss_enabled);
        CHECK(!p_user.self_calibrate);
        CHECK(!p_user.override_auto_devhits);
        CHECK(near(p_user.initial_pcie_frac, 0.0));
    }

    // 4. Universal C8/C16/C32 batch spill activation (CUDA, HIP R9700, SYCL Arc Pro B70)
    {
        CpuMoeActivationInput in;
        in.pool_frac = 0.55;
        in.link_gbs = 27.5;
        in.cpu_workers = 12;
        in.batch_slots = 16;
        in.sycl_build = true;
        auto p = plan_cpu_moe_activation(in);
        CHECK(!p.dormant);
        CHECK(p.cpu_miss_enabled);
        CHECK(p.self_calibrate);
        CHECK(p.initial_pcie_frac >= 0.10 && p.initial_pcie_frac < 0.95);
    }

    // 5. Unpinned / SYCL xe without --stream-experts: 100% concurrent CPU-miss, zero PCIe faults
    {
        CpuMoeActivationInput in;
        in.pool_frac = 0.45;
        in.link_gbs = 26.0;
        in.cpu_workers = 16;
        in.pcie_capable = false;
        in.sycl_build = true;
        auto p = plan_cpu_moe_activation(in);
        CHECK(!p.dormant);
        CHECK(p.cpu_miss_enabled);
        CHECK(!p.self_calibrate);
        CHECK(near(p.initial_pcie_frac, 0.0));
    }

    // 6. Explicit STRATA_CPU_EXPERTS=0 -> GPU PCIe DMA (1.0)
    {
        CpuMoeActivationInput in;
        in.cfg = parse_cpu_experts_env("0");
        in.pool_frac = 0.30;
        in.link_gbs = 12.0;
        in.cpu_workers = 16;
        in.auto_device_hits = true;
        auto p = plan_cpu_moe_activation(in);
        CHECK(!p.dormant);
        CHECK(!p.cpu_miss_enabled);
        CHECK(!p.self_calibrate);
        CHECK(p.override_auto_devhits);
        CHECK(near(p.initial_pcie_frac, 1.0));
    }

    // 7. Online self-calibration: fast PCIe 5.0 link + weak CPU at C1 -> DMA copy wins (pcie_frac -> 1.0)
    {
        CpuMoeActivationInput in;
        in.pool_frac = 0.40;
        in.link_gbs = 52.0;
        in.cpu_workers = 4;
        auto plan = plan_cpu_moe_activation(in);
        CpuMoeMissPool pool;
        pool.configure(plan, 52.0, 2.0e6, /*batch_slots=*/0, /*staging_cap=*/16,
                       /*discrete=*/true, /*defaults_026=*/false, /*k_rule_on=*/true, /*force_cpu_on=*/false);
        CHECK(pool.calibrating());
        double tc = 0.0, rate = 0.0;
        bool dma_won = false;
        double nf = -1.0;
        // 24 windows (2 consecutive 12-window slow readings, A10 / #11311): 2 MB / 140 us = 14.3 GB/s CPU vs 52 GB/s PCIe 5.0 -> DMA wins!
        for (int w = 1; w <= 24; ++w) {
            nf = pool.on_window(w * 40 * 0.140, w * 40, pool.current_pcie_frac(), &tc, &rate, &dma_won, 1);
        }
        CHECK(near(nf, 1.0));
        CHECK(dma_won);
        CHECK(pool.calibrating());  // A10 (#11311): periodic 256..1024-window re-probe stays active
    }

    // 8. Online self-calibration: SAME fast PCIe 5.0 link + weak CPU under C16 batch -> keeps hybrid CPU+PCIe!
    //    (because 16-slot batch misses exceed staging_cap, concurrent CPU-miss adds throughput!)
    {
        CpuMoeActivationInput in;
        in.pool_frac = 0.40;
        in.link_gbs = 52.0;
        in.cpu_workers = 4;
        in.batch_slots = 16;
        auto plan = plan_cpu_moe_activation(in);
        CpuMoeMissPool pool;
        pool.configure(plan, 52.0, 2.0e6, /*batch_slots=*/16, /*staging_cap=*/16,
                       /*discrete=*/true, /*defaults_026=*/false, /*k_rule_on=*/true, /*force_cpu_on=*/false);
        double tc = 0.0, rate = 0.0;
        bool dma_won = false;
        double nf = -1.0;
        for (int w = 1; w <= 8; ++w) {
            nf = pool.on_window(w * 80 * 0.140, w * 80, pool.current_pcie_frac(), &tc, &rate, &dma_won, 16);
        }
        CHECK(!dma_won);
        CHECK(pool.current_pcie_frac() <= 0.95);
        CHECK(pool.current_pcie_frac() >= 0.50);
    }

    // 9. Online self-calibration: slow PCIe 3.0 link (12 GB/s) + strong CPU (45 GB/s) -> favors CPU-miss!
    {
        CpuMoeActivationInput in;
        in.pool_frac = 0.30;
        in.link_gbs = 12.0;
        in.cpu_workers = 12;
        auto plan = plan_cpu_moe_activation(in);
        CpuMoeMissPool pool;
        pool.configure(plan, 12.0, 2.0e6, /*batch_slots=*/0, /*staging_cap=*/16,
                       /*discrete=*/true, /*defaults_026=*/false, /*k_rule_on=*/true, /*force_cpu_on=*/false);
        double tc = 0.0, rate = 0.0;
        bool dma_won = false;
        // 2 MB / 44 us = 45.5 GB/s CPU vs 12 GB/s PCIe -> 12 / (12 + 1.85*45.5) = 0.125 -> 0.15
        for (int w = 1; w <= 12; ++w) {
            (void) pool.on_window(w * 40 * 0.044, w * 40, pool.current_pcie_frac(), &tc, &rate, &dma_won, 1);
        }
        CHECK(!dma_won);
        CHECK(pool.current_pcie_frac() >= 0.10 && pool.current_pcie_frac() <= 0.20);
    }

    // 10. #10761: PCIe 3.0/4.0 link (13.5 GB/s) + slow CPU pool (6.8 GB/s) -> DMA wins (pcie_frac -> 1.0)
    {
        CpuMoeActivationInput in;
        in.pool_frac = 0.354;
        in.link_gbs = 13.5;
        in.cpu_workers = 8;
        in.hip_build = true;
        auto plan = plan_cpu_moe_activation(in);
        CpuMoeMissPool pool;
        const double blob = 6.8e9 * 308e-6;
        pool.configure(plan, 13.5, blob, /*batch_slots=*/0, /*staging_cap=*/16,
                       /*discrete=*/true, /*defaults_026=*/false, /*k_rule_on=*/true, /*force_cpu_on=*/false);
        double tc = 0.0, rate = 0.0;
        bool dma_won = false;
        double nf = -1.0;
        // 24 windows (2 consecutive slow readings, A10 / #11311): 6.8 GB/s CPU vs 13.5 GB/s PCIe -> DMA wins
        for (int w = 1; w <= 24; ++w) {
            nf = pool.on_window(w * 30 * 0.308, w * 30, pool.current_pcie_frac(), &tc, &rate, &dma_won, 1);
        }
        CHECK(near(nf, 1.0));
        CHECK(dma_won);
        CHECK(pool.calibrating());  // A10 (#11311): periodic 256..1024-window re-probe stays active
    }

    // 11. PCIe 3.0 link (12.0 GB/s) + faster CPU (14.5 GB/s) -> keeps hybrid CPU+PCIe
    {
        CpuMoeActivationInput in;
        in.pool_frac = 0.35;
        in.link_gbs = 12.0;
        in.cpu_workers = 8;
        auto plan = plan_cpu_moe_activation(in);
        CpuMoeMissPool pool;
        pool.configure(plan, 12.0, 2.0e6, /*batch_slots=*/0, /*staging_cap=*/16,
                       /*discrete=*/true, /*defaults_026=*/false, /*k_rule_on=*/true, /*force_cpu_on=*/false);
        double tc = 0.0, rate = 0.0;
        bool dma_won = false;
        for (int w = 1; w <= 12; ++w) {
            (void) pool.on_window(w * 30 * 0.138, w * 30, pool.current_pcie_frac(), &tc, &rate, &dma_won, 1);
        }
        CHECK(!dma_won);
        CHECK(pool.current_pcie_frac() < 1.0);
    }

    // 12. PCIe 4.0 x8 / 3.0 x16 link (12.7 GB/s) + competitive CPU (10.3 GB/s, ratio 1.23 < 1.50)
    //     -> keeps concurrent hybrid CPU+PCIe (~23 GB/s combined) instead of dropping to pure DMA
    {
        CpuMoeActivationInput in;
        in.pool_frac = 0.261;
        in.link_gbs = 12.7;
        in.cpu_workers = 10;
        auto plan = plan_cpu_moe_activation(in);
        CpuMoeMissPool pool;
        const double blob = 10.3e9 * 115e-6;
        pool.configure(plan, 12.7, blob, /*batch_slots=*/0, /*staging_cap=*/16,
                       /*discrete=*/true, /*defaults_026=*/false, /*k_rule_on=*/true, /*force_cpu_on=*/false);
        double tc = 0.0, rate = 0.0;
        bool dma_won = false;
        for (int w = 1; w <= 12; ++w) {
            (void) pool.on_window(w * 30 * 0.115, w * 30, pool.current_pcie_frac(), &tc, &rate, &dma_won, 1);
        }
        CHECK(!dma_won);
        CHECK(pool.current_pcie_frac() >= 0.40 && pool.current_pcie_frac() <= 0.75);
    }

    // 13. #11304: Severe CPU miss stall (e.g. 2.6 tok/s on RX 6800 XT, ~500 ms/win) triggers fast DMA switch
    //     after 3 windows (~1.5 s) instead of waiting 12 windows / 240 jobs (~48 s).
    {
        CpuMoeActivationInput in;
        in.pool_frac = 0.85;
        in.link_gbs = 22.0;
        in.cpu_workers = 16;
        in.hip_build = true;
        auto plan = plan_cpu_moe_activation(in);
        CpuMoeMissPool pool;
        pool.configure(plan, 22.0, 2.0e6, /*batch_slots=*/0, /*staging_cap=*/16,
                       /*discrete=*/true, /*defaults_026=*/false, /*k_rule_on=*/true, /*force_cpu_on=*/false);
        double tc = 0.0, rate = 0.0;
        bool dma_won = false;
        double nf = -1.0;
        for (int w = 1; w <= 3; ++w) {
            nf = pool.on_window(w * 600.0, w * 12, pool.current_pcie_frac(), &tc, &rate, &dma_won, 1);
        }
        CHECK(near(nf, 1.0));
        CHECK(dma_won);
        CHECK(pool.calibrating());  // A10 (#11311): periodic 256..1024-window re-probe stays active
    }

    // 14. 3D V-Cache / large L3 detection, warm-L3 budget, WarmL3Tracker (T0 vs NTA), and startup share heuristic
    {
        // Budget math: 96 MiB 3D V-Cache (9800X3D) @ 75% = 72 MiB; 2 MiB experts -> 36 warm L3 slots.
        const uint64_t l3_96m = 96ull << 20;
        CHECK(warm_l3_expert_budget(l3_96m, 2ull << 20) == 36);
        CHECK(warm_l3_expert_budget(0, 2ull << 20) == 0);
        CHECK(warm_l3_expert_budget(l3_96m, 0) == 0);
        CHECK(warm_l3_expert_budget(32ull << 20, 64ull << 20) == 0);  // single expert > 75% L3 -> 0 warm slots

        // WarmL3Tracker separates hot Zipf experts (T0) from cold streaming experts (NTA).
        WarmL3Tracker tr;
        tr.configure(/*n_layers=*/2, /*n_experts=*/64, /*l3_bytes=*/16ull << 20, /*avg_expert_bytes=*/2ull << 20);
        CHECK(tr.enabled());
        CHECK(tr.budget() == 6);  // 75% of 16 MiB = 12 MiB -> 6 warm slots across 128 total experts
        // Skewed traffic: 6 hot experts hit 50x each; 40 cold experts hit 1x each.
        for (int rep = 0; rep < 50; ++rep) {
            for (int e = 0; e < 6; ++e) tr.record_hit(0, e);
        }
        for (int e = 6; e < 46; ++e) tr.record_hit(0, e);
        tr.refresh();
        for (int e = 0; e < 6; ++e) CHECK(tr.is_warm(0, e));
        for (int e = 6; e < 46; ++e) CHECK(!tr.is_warm(0, e));
        CHECK(!tr.is_warm(1, 0));

        // When single expert exceeds usable L3, nothing stays warm (all stream NTA).
        WarmL3Tracker tr_huge;
        tr_huge.configure(1, 16, 32ull << 20, 64ull << 20);
        CHECK(!tr_huge.is_warm(0, 0));

        // Unconfigured tracker (e.g. L3 unavailable) must stay no-op (T0) even for cold experts.
        WarmL3Tracker tr_off;
        tr_off.configure(1, 8, 0, 2ull << 20);
        CHECK(!tr_off.enabled());
        CHECK(!tr_off.classify_nta(0, 0, /*is_cold_nvme=*/true));
        CHECK(!tr_off.classify_nta(0, 0, /*is_cold_nvme=*/false));

        // Cache size parser and fail-closed THP defrag policy classifier.
        CHECK(parse_cache_size_bytes("98304K\n") == (96ull << 20));
        CHECK(parse_cache_size_bytes("32M") == (32ull << 20));
        CHECK(parse_cache_size_bytes("1G") == (1ull << 30));
        CHECK(parse_cache_size_bytes("") == 0 && parse_cache_size_bytes(nullptr) == 0);
        CHECK(thp_defrag_policy_safe("always [defer] defer+madvise madvise never"));
        CHECK(thp_defrag_policy_safe("always defer defer+madvise madvise [never]"));
        CHECK(!thp_defrag_policy_safe("always defer [defer+madvise] madvise never"));
        CHECK(!thp_defrag_policy_safe("always defer defer+madvise [madvise] never"));
        CHECK(!thp_defrag_policy_safe("[always] defer defer+madvise madvise never"));
        CHECK(!thp_defrag_policy_safe("") && !thp_defrag_policy_safe(nullptr));

        // When all experts fit in L3, every expert stays warm (T0).
        WarmL3Tracker tr_fit;
        tr_fit.configure(1, 8, 96ull << 20, 2ull << 20);
        CHECK(tr_fit.is_warm(0, 7));

        // Mixed RAM/SSD cold-store case: a hot cold-store slot hit (always NTA) must not steal the warm-L3
        // budget from a resident RAM expert (24 MiB L3 @ 75% = 18 MiB, 10 MiB avg -> 1 warm slot).
        WarmL3Tracker tr_mixed;
        tr_mixed.configure(/*n_layers=*/1, /*n_experts=*/4, /*l3_bytes=*/24ull << 20, /*avg_expert_bytes=*/10ull << 20);
        CHECK(tr_mixed.budget() == 1);
        for (int rep = 0; rep < 64; ++rep) {
            CHECK(tr_mixed.classify_nta(0, 1, /*is_cold_nvme=*/true));
            CHECK(tr_mixed.classify_nta(0, 1, /*is_cold_nvme=*/true));
            CHECK(tr_mixed.classify_nta(0, 1, /*is_cold_nvme=*/true));
            CHECK(!tr_mixed.classify_nta(0, 0, /*is_cold_nvme=*/false));
        }
        tr_mixed.refresh();
        CHECK(!tr_mixed.classify_nta(0, 0, /*is_cold_nvme=*/false));  // resident expert 0 stays warm (T0)
        CHECK(tr_mixed.classify_nta(0, 1, /*is_cold_nvme=*/true));    // cold-store expert 1 stays NTA

        // Control: when both experts are resident, the 3x hotter expert 1 wins the warm slot after refresh.
        WarmL3Tracker tr_both_res;
        tr_both_res.configure(/*n_layers=*/1, /*n_experts=*/4, /*l3_bytes=*/24ull << 20, /*avg_expert_bytes=*/10ull << 20);
        CHECK(tr_both_res.budget() == 1);
        for (int rep = 0; rep < 64; ++rep) {
            (void) tr_both_res.classify_nta(0, 1, /*is_cold_nvme=*/false);
            (void) tr_both_res.classify_nta(0, 1, /*is_cold_nvme=*/false);
            (void) tr_both_res.classify_nta(0, 1, /*is_cold_nvme=*/false);
            (void) tr_both_res.classify_nta(0, 0, /*is_cold_nvme=*/false);
        }
        CHECK(!tr_both_res.classify_nta(0, 1, /*is_cold_nvme=*/false));  // resident expert 1 wins warm (T0)
        CHECK(tr_both_res.classify_nta(0, 0, /*is_cold_nvme=*/false));   // cooler resident expert 0 gets NTA

        // 9800X3D 96 MiB L3 raises initial CPU throughput estimate -> lower initial pcie_frac than 32 MiB CPU.
        CpuMoeActivationInput base_in;
        base_in.pool_frac = 0.40;
        base_in.link_gbs = 52.0;
        base_in.cpu_workers = 8;
        base_in.l3_cache_bytes = 32ull << 20;
        auto p32 = plan_cpu_moe_activation(base_in);

        CpuMoeActivationInput vcache_in = base_in;
        vcache_in.l3_cache_bytes = 96ull << 20;
        auto p96 = plan_cpu_moe_activation(vcache_in);
        CHECK(p96.initial_pcie_frac < p32.initial_pcie_frac);

        // Smoke-check runtime host probes (never crash).
        (void) detect_l3_cache_bytes();
        (void) thp_defrag_safe();
    }

    if (fails == 0) std::printf("cpu_moe_pool_test: ok\n");
    return fails == 0 ? 0 : 1;
}
