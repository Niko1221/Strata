// src/core/cpu_moe_pool_test.cpp - Unit tests for universal concurrent CPU-miss MoE policy & calibrator.
#include "strata/core/cpu_moe_pool.hpp"

#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <limits>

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
        // 12 windows, 40 misses/win = 480 jobs; 2 MB / 140 us = 14.3 GB/s CPU vs 52 GB/s PCIe 5.0 -> DMA wins!
        for (int w = 1; w <= 12; ++w) {
            nf = pool.on_window(w * 40 * 0.140, w * 40, pool.current_pcie_frac(), &tc, &rate, &dma_won, 1);
        }
        CHECK(near(nf, 1.0));
        CHECK(dma_won);
        CHECK(!pool.calibrating());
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
        for (int w = 1; w <= 12; ++w) {
            nf = pool.on_window(w * 30 * 0.308, w * 30, pool.current_pcie_frac(), &tc, &rate, &dma_won, 1);
        }
        CHECK(near(nf, 1.0));
        CHECK(dma_won);
        CHECK(!pool.calibrating());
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

    // 12. A B B A with synthetic times. A trial never becomes the incumbent until the final A completes.
    {
        CpuMoeSplitSearch s(128, 26, 243);
        for (int i = 0; i < 32; ++i) {
            const bool trial = i >= 8 && i < 24;
            CHECK(s.best() == 128);
            CHECK(s.next() == (trial ? 160 : 128));
            const int gpu = s.next() / 8;
            CHECK(s.observe(trial ? 9.0 : 10.0, 32 - gpu, gpu) == (i == 31));
        }
        CHECK(s.best() == 160);
        for (int i = 0; i < 16; ++i) {
            CHECK(s.next() == 160);
            CHECK(!s.observe(10.0, 12, 20));
        }
    }

    // 13. Follow a change in the bottleneck in either direction, within the configured hybrid bounds.
    {
        CpuMoeSplitSearch s(128, 64, 192);
        for (int target : {192, 64, 128}) {
            for (int i = 0; i < 600; ++i) {
                const int n = s.next();
                CHECK(n >= 64 && n <= 192);
                const int gpu = n / 8;
                s.observe(10.0 + std::abs(n - target) / 16.0, 32 - gpu, gpu);
            }
            CHECK(s.best() == target);
        }
    }

    // 14. Do not reward noise, monotonic warmup, fewer total misses or a split that did not move work.
    for (int scenario = 0; scenario < 6; ++scenario) {
        CpuMoeSplitSearch s(128, 26, 243);
        for (int i = 0; i < 32; ++i) {
            const bool trial = s.next() != s.best();
            double ms = trial ? 8.0 : 10.0;
            int total = 32, gpu = s.next() / 8;
            if (scenario == 0) ms = trial ? 9.9 : 10.0;
            if (scenario == 1) ms = 12.0 - 0.1 * i;
            if (scenario == 2 && trial) total = 24;
            if (scenario == 3) gpu = 16;
            if (scenario == 4) { total = 2; gpu = trial ? 1 : 0; }
            if (scenario == 5 && trial) { total = 30; ms = 9.5; }  // 5% faster with 6.25% less work
            CHECK(!s.observe(ms, total - gpu, gpu));
        }
        CHECK(s.best() == 128);
    }

    // 15. An interrupted experiment cannot combine timings from different window shapes.
    for (int interruption = 0; interruption < 4; ++interruption) {
        CpuMoeSplitSearch s(128, 26, 243);
        for (int i = 0; i < 8; ++i) s.observe(10.0, 16, 16);
        CHECK(s.next() == 160);
        if (interruption == 0) s.pause();
        if (interruption == 1) s.observe(std::numeric_limits<double>::quiet_NaN(), 12, 20);
        if (interruption == 2) s.observe(0.0, 12, 20);
        if (interruption == 3) s.observe(8.0, 0, 0);
        CHECK(s.next() == 128);
        for (int i = 0; i < 24; ++i) CHECK(!s.observe(8.0, 12, 20));
        CHECK(s.best() == 128);
    }

    // 16. Two misses per layer round to zero GPU work at both 80/256 and 112/256. Widen the next probe.
    {
        CpuMoeSplitSearch s(80, 26, 243);
        for (int i = 0; i < 192; ++i) {
            const int gpu = 32 * ((2 * s.next()) >> 8);
            s.observe(gpu ? 8.0 : 10.0, 64 - gpu, gpu);
        }
        CHECK(s.best() == 144);
    }

    // 17. A user ceiling at the floor leaves no trial to run, even if the routing changes.
    {
        CpuMoeSplitSearch s(26, 26, 26);
        for (int i = 0; i < 32; ++i) {
            const bool middle = i >= 8 && i < 24;
            CHECK(s.next() == 26);
            CHECK(!s.observe(middle ? 8.0 : 10.0, middle ? 30 : 28, middle ? 2 : 4));
        }
    }

    if (fails == 0) std::printf("cpu_moe_pool_test: ok\n");
    return fails == 0 ? 0 : 1;
}
