#include <cassert>
#include <cmath>
#include <iostream>

#include "strata/opt/expert_cache_manager.hpp"
#include "strata/opt/hardware_cost_model.hpp"
#include "strata/opt/prefetch_controller.hpp"
#include "strata/opt/speculative_controller.hpp"
#include "strata/opt/telemetry_tracer.hpp"

using namespace strata::opt;

int main() {
    // 1. HardwareCostCalibrator
    {
        HardwareCostCalibrator cal(HardwareCostCalibrator::preset_rtx4070ti());
        const double cf1 = HardwareCostCalibrator::contention_factor(cal.model(), 0, 4, 8);
        const double cf2 = HardwareCostCalibrator::contention_factor(cal.model(), 2, 4, 8);
        assert(cf1 == 1.0);
        assert(cf2 > 1.0);

        TelemetryRecord rec;
        rec.pcie_streamed = 4;
        rec.pcie_time_us = 300.0;
        rec.cpu_executed = 4;
        rec.cpu_drain_us = 180.0;
        cal.update_from_telemetry(rec);
        assert(cal.observation_count() == 1);
        std::cout << "[PASS] test_hardware_cost_calibrator\n";
    }

    // 2. ExpertCacheManager
    {
        ExpertCacheManager cache(2, 0.90);
        ExpertKey k0{0, 1}, k1{0, 2}, k2{0, 3};
        cache.preload({k0, k1});
        assert(cache.is_resident(k0));
        assert(cache.size() == 2);
        cache.touch(k0, 1);
        cache.decay_all();
        auto victim = cache.select_eviction_candidate();
        assert(victim.has_value() && *victim == k1);

        CacheSwapAction sw{k1, k2, 50.0};
        assert(cache.apply_swap(sw, 2));
        assert(cache.is_resident(k2) && !cache.is_resident(k1));
        std::cout << "[PASS] test_expert_cache_manager\n";
    }

    // 3. PrefetchController
    {
        PrefetchController pf;
        std::vector<ExpertKey> r0 = {{0, 1}, {0, 2}};
        std::vector<ExpertKey> r1 = {{0, 3}, {0, 4}};
        for (int i = 0; i < 5; ++i) {
            pf.observe_routing(0, r0);
            pf.observe_routing(0, r1);
        }
        auto probs = pf.predict_future_probs(0, r0, 3);
        assert(probs.size() == 3);
        const double p_next = probs[0][ExpertKey{0, 3}];
        assert(p_next > 0.3);
        std::cout << "[PASS] test_prefetch_controller\n";
    }

    // 4. SpeculativeController
    {
        SpeculativeController sc;
        sc.observe_acceptance(0.85);
        RuntimeState st;
        st.recent_vram_hit_rate = 0.75;
        ExpertRequest req;
        req.draft_confidence = 0.85;
        auto dec = sc.recommend(st, req, HardwareCostCalibrator::preset_rtx4070ti());
        assert(dec.draft_len >= 1 && dec.draft_len <= 8);
        assert(dec.spec_min_p >= 0.35 && dec.spec_min_p <= 0.90);
        std::cout << "[PASS] test_speculative_controller\n";
    }

    // 5. TelemetryTracer JSONL roundtrip
    {
        TelemetryTracer tr;
        TelemetryRecord r;
        r.step_index = 0;
        r.layer_id = 0;
        r.routed_count = 2;
        r.vram_hits = 1;
        r.pcie_streamed = 1;
        r.wall_time_us = 250.0;
        r.routed_experts = {{0, 5}, {0, 9}};
        tr.record(r);
        const std::string tmp = "/tmp/strata_opt_test_trace.jsonl";
        assert(tr.export_jsonl(tmp));
        auto loaded = TelemetryTracer::load_oracle_trace_jsonl(tmp);
        assert(loaded.size() == 1 && loaded[0].size() == 2);
        assert(loaded[0][0] == (ExpertKey{0, 5}));
        assert(loaded[0][1] == (ExpertKey{0, 9}));
        std::cout << "[PASS] test_telemetry_tracer_roundtrip\n";
    }

    std::cout << "Summary: 5/5 core tests passed.\n";
    return 0;
}
