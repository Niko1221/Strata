// src/core/cpu_moe_pool_test.cpp - Unit tests for universal concurrent CPU-miss MoE policy & calibrator.
#include "strata/core/cpu_moe_pool.hpp"
#include "strata/core/kqp_switches.hpp"
#include "strata/core/pcie_share_rule.hpp"

#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <vector>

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
        for (int w = 1; w <= 8; ++w) {
            (void) pool.on_window(w * 80 * 0.140, w * 80, pool.current_pcie_frac(), &tc, &rate, &dma_won, 16);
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

    // A request can pin the current share. Skip its windows and exclude its counters from the next reading.
    {
        CpuMoeActivationInput in;
        in.pool_frac = 0.4;
        in.link_gbs = 28.8;
        in.cpu_workers = 12;
        const auto plan = plan_cpu_moe_activation(in);
        CHECK(near(plan.initial_pcie_frac, 0.25));
        CpuMoeMissPool pool;
        pool.configure(plan, in.link_gbs, 2.0e6, 0, 16, true, false, true, false);
        for (int w = 1; w <= 11; ++w)
            pool.on_window(w * 2.0, w * 34, 0.25, nullptr, nullptr);
        for (int w = 1; w <= 12; ++w)
            CHECK(pool.on_window(22.0 + w * 500.0, (11 + w) * 34, 0.25, nullptr, nullptr, nullptr,
                                 1, /*request_override=*/true) < 0.0);
        CHECK(pool.updates() == 0 && near(pool.current_pcie_frac(), 0.25));
        double rate = 0.0;
        CHECK(near(pool.on_window(6024.0, 24 * 34, 0.25, nullptr, &rate), 0.30));
        CHECK(near(rate, 34.0));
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

    // At 28.8 GB/s a small timing change can round 30% up to 35% between two admissions.
    // One warmup and three batches, each with four admissions followed by 15 four-row windows.
    {
        CpuMoeActivationInput in;
        in.pool_frac = 0.40;
        in.link_gbs = 28.8;
        in.cpu_workers = 16;
        in.batch_slots = 4;
        const auto plan = plan_cpu_moe_activation(in);
        CHECK(near(plan.initial_pcie_frac, 0.20));
        CpuMoeMissPool pool;
        auto replay = [&](bool confirm, double second, double third, double at40, double at72) {
            CpuMoePolicyThresholds thr;
            thr.confirm_hybrid_step = confirm;
            pool.configure(plan, in.link_gbs, 2.0e6, 4, 16, true, false, true, false, thr);
            double ms = 0.0, share = plan.initial_pcie_frac;
            int64_t jobs = 0;
            for (int w = 1; w <= 76; ++w) {
                const int rows = (w - 1) % 19 < 4 ? 1 : 4;
                const double rate = w <= 8 ? 37.6 : w <= 40 ? second : third;
                jobs += 32 * rows;
                ms += 32 * rows * 2.0 / rate;
                const double next = pool.on_window(ms, jobs, share, nullptr, nullptr, nullptr, rows);
                if (next >= 0.0) share = next;
                CHECK(near(share, w < 8 ? 0.20 : w < 40 ? 0.30 : w < 72 ? at40 : at72));
                CHECK(near(pool.current_pcie_frac(), share));
            }
            CHECK(pool.updates() == 3 && !pool.calibrating());
        };
        replay(false, 32.2, 33.5, 0.35, 0.30);  // existing automatic policy
        replay(true,  32.2, 33.5, 0.30, 0.30);  // isolated slow sample
        replay(true,  31.0, 32.2, 0.30, 0.35);  // sustained change
        replay(true,  33.5, 31.0, 0.30, 0.30);  // last reading alone
        replay(true,  42.0, 43.0, 0.30, 0.25);  // one step down
        replay(true,  31.0, 42.0, 0.30, 0.30);  // conflicting steps
        replay(true,  25.0, 25.0, 0.45, 0.45);  // larger corrections still take effect immediately

        // A stall must still switch to DMA, then re-probe and recover without a second confirmation.
        CpuMoePolicyThresholds thr;
        thr.confirm_hybrid_step = true;
        pool.configure(plan, in.link_gbs, 2.0e6, 4, 16, true, false, true, false, thr);
        for (int w = 1; w <= 3; ++w)
            pool.on_window(600.0 * w, 12 * w, pool.current_pcie_frac(), nullptr, nullptr);
        CHECK(near(pool.current_pcie_frac(), 1.0));
        for (int w = 1; w <= 256; ++w)
            pool.on_window(1800.0, 36, 1.0, nullptr, nullptr);
        CHECK(near(pool.current_pcie_frac(), 0.20));
        for (int w = 1; w <= 12; ++w)
            pool.on_window(1800.0 + w * 2.0, 36 + w * 42, pool.current_pcie_frac(), nullptr, nullptr);
        CHECK(near(pool.current_pcie_frac(), 0.25));
    }

    // A pinned request must leave the automatic calibrator's pending step intact
    // on failed admission, cancellation and normal completion.
    {
        CpuMoeActivationInput in;
        in.pool_frac = 0.40;
        in.link_gbs = 28.8;
        in.cpu_workers = 16;
        in.batch_slots = 8;
        const auto plan = plan_cpu_moe_activation(in);
        CHECK(near(plan.initial_pcie_frac, 0.20));

        constexpr int staging_cap = 64;
        CpuMoePolicyThresholds thr;
        thr.confirm_hybrid_step = strata::pcie_confirm_hybrid_step("confirm");
        CHECK(thr.confirm_hybrid_step);

        CpuMoeMissPool pool;
        pool.configure(plan, in.link_gbs, 2.0e6, /*batch_slots=*/8, staging_cap,
                       /*discrete=*/true, /*defaults_026=*/false, /*k_rule_on=*/true, /*force_cpu_on=*/false, thr);

        double ms = 0.0, share = plan.initial_pcie_frac;
        int64_t jobs = 0;
        // 1) Warmup (8 windows at 37.6 GB/s) -> settles at 0.30 (updates == 1).
        for (int w = 1; w <= 8; ++w) {
            jobs += 32 * 4;
            ms += 32 * 4 * 2.0 / 37.6;
            const double nf = pool.on_window(ms, jobs, share, nullptr, nullptr, nullptr, 4, false);
            if (nf >= 0.0) share = nf;
        }
        CHECK(pool.updates() == 1 && near(share, 0.30) && near(pool.current_pcie_frac(), 0.30));

        // 2) Second reading (32 windows at 31.0 GB/s -> 0.35 candidate) latches pending_hybrid_frac_=0.35
        //    under #12492 confirm_hybrid_step while holding share at 0.30.
        for (int w = 1; w <= 32; ++w) {
            jobs += 32 * 4;
            ms += 32 * 4 * 2.0 / 31.0;
            const double nf = pool.on_window(ms, jobs, share, nullptr, nullptr, nullptr, 4, false);
            if (nf >= 0.0) share = nf;
        }
        CHECK(pool.updates() == 2 && near(share, 0.30) && pool.calibrating());

        // 3) Interleave explicit request_override (#12494 ScopedPcieOverride) with cancellation,
        //    failed admission, and normal exit. Track both the route and the calibration counters.
        bool request_override = false;
        int primary = pool.current_pcie_num();  // 77 (0.30)
        std::vector<int> stages{primary, 115}, pipeline{primary, 90};
        const int saved_primary = primary;

        enum class ReqOutcome { CancelMidFlight, FailAdmission, Complete };
        auto run_pinned_request = [&](ReqOutcome outcome) {
            strata::ScopedPcieOverride scope(request_override, primary, stages, pipeline);
            CHECK(request_override);
            if (outcome == ReqOutcome::FailAdmission) return;
            primary = 256;
            stages.assign(2, 256);
            pipeline.assign(2, 256);
            const int n_win = (outcome == ReqOutcome::CancelMidFlight) ? 12 : 6;
            for (int w = 0; w < n_win; ++w) {
                jobs += 34;
                ms += 500.0;  // severe synthetic stall during override must not pollute automatic calibration
                bool dma_won = false;
                CHECK(pool.on_window(ms, jobs, share, nullptr, nullptr, &dma_won, 1, request_override) < 0.0);
                CHECK(!dma_won);
            }
            if (outcome == ReqOutcome::CancelMidFlight) return;
        };

        for (ReqOutcome oc : {ReqOutcome::FailAdmission, ReqOutcome::CancelMidFlight, ReqOutcome::Complete}) {
            run_pinned_request(oc);
            CHECK(!request_override);
            CHECK(primary == saved_primary);
            CHECK(stages.size() == 2 && stages[0] == saved_primary && stages[1] == 115);
            CHECK(pipeline.size() == 2 && pipeline[0] == saved_primary && pipeline[1] == 90);
            CHECK(pool.updates() == 2 && near(pool.current_pcie_frac(), 0.30) && pool.calibrating());
        }

        // 4) Resume oversubscribed wide-batch (#13100, 10 active slots, win_cap=8 > batch_dma_max_rows=4):
        //    KQP cohort scheduler selects 8 rows/window without starving overdue slots, wide rows suppress
        //    pure-DMA jump, and #12492 confirms the preserved pending 0.35 step cleanly on update 3.
        KqpCohortScheduler cohort;
        const std::vector<int> active_all{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        const std::vector<int64_t> positions{128, 130, 140, 150, 512, 520, 530, 540, 1024, 1030};
        std::vector<int> wait(10, 0);
        int max_wait_seen = 0;
        for (int w = 1; w <= 32; ++w) {
            const auto cplan = cohort.plan(active_all, positions, wait, /*win_cap=*/8);
            CHECK(cplan.valid && cplan.oversubscribed && (int) cplan.cohort_pool.size() == 8 && (int) cplan.order.size() == 10);
            const int active_rows = 8;  // 8 > batch_dma_max_rows (4)
            kqp_spill_update_wait(wait, 10, active_all, cplan.order.data(), active_rows, true);
            cohort.commit(cplan, cplan.order.data(), active_rows);
            for (int wt : wait) max_wait_seen = (std::max)(max_wait_seen, wt);

            jobs += 32 * active_rows;
            ms += 32 * active_rows * 2.0 / 32.2;  // confirms 0.35
            bool dma_won = false;
            const double nf = pool.on_window(ms, jobs, share, nullptr, nullptr, &dma_won, active_rows, request_override);
            CHECK(!dma_won);
            if (nf >= 0.0) share = nf;
        }
        CHECK(max_wait_seen <= 2);
        CHECK(pool.updates() == 3 && !pool.calibrating());
        CHECK(near(share, 0.35) && near(pool.current_pcie_frac(), 0.35));

        // 5) #11311 dma_reprobe_wait_ countdown immunity to cancelled #12494 request_override windows.
        CpuMoeMissPool reprobe_pool;
        reprobe_pool.configure(plan, in.link_gbs, 2.0e6, 4, 16, true, false, true, false, thr);
        for (int w = 1; w <= 3; ++w)
            reprobe_pool.on_window(600.0 * w, 12 * w, reprobe_pool.current_pcie_frac(), nullptr, nullptr);
        CHECK(near(reprobe_pool.current_pcie_frac(), 1.0));
        double rms = 1800.0;
        int64_t rjobs = 36;
        for (int w = 0; w < 20; ++w) {
            strata::ScopedPcieOverride scope(request_override, primary, stages, pipeline);
            rms += 250.0;
            rjobs += 20;
            CHECK(reprobe_pool.on_window(rms, rjobs, 1.0, nullptr, nullptr, nullptr, 1, request_override) < 0.0);
        }
        CHECK(!request_override && near(reprobe_pool.current_pcie_frac(), 1.0));
        for (int w = 1; w <= 255; ++w)
            CHECK(reprobe_pool.on_window(rms, rjobs, 1.0, nullptr, nullptr, nullptr, 1, false) < 0.0);
        CHECK(near(reprobe_pool.current_pcie_frac(), 1.0));
        CHECK(near(reprobe_pool.on_window(rms, rjobs, 1.0, nullptr, nullptr, nullptr, 1, false), 0.20));
    }

    if (fails == 0) std::printf("cpu_moe_pool_test: ok\n");
    return fails == 0 ? 0 : 1;
}
