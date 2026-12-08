#include <cassert>
#include <iostream>
#include <vector>

#include "strata/opt/execution_policy.hpp"
#include "strata/opt/hardware_cost_model.hpp"
#include "strata/opt/strata_bridge.hpp"

using namespace strata::opt;

int main() {
    const HardwareCostModel hw = HardwareCostCalibrator::preset_rtx4070ti();
    const uint32_t steps = 24;
    const uint32_t layers = 4;

    // 局所性の高い繰り返しワークロードを構築
    std::vector<std::vector<ExpertRequest>> wl(steps);
    for (uint32_t s = 0; s < steps; ++s) {
        for (uint32_t l = 0; l < layers; ++l) {
            ExpertRequest req;
            req.step_index = s;
            req.layer_id = static_cast<uint16_t>(l);
            req.num_tokens = 1;
            const uint16_t base = (s < 12) ? 0 : 12;
            for (uint16_t k = 0; k < 8; ++k) {
                req.routed_experts.push_back(
                    RoutedExpert{ExpertKey{static_cast<uint16_t>(l), static_cast<uint16_t>(base + k)},
                                 0.125f, hw.avg_expert_bytes});
            }
            wl[s].push_back(std::move(req));
        }
    }

    std::vector<ExpertKey> init_cache;
    for (uint16_t l = 0; l < layers; ++l) {
        for (uint16_t e = 0; e < 6; ++e) init_cache.push_back(ExpertKey{l, e});
    }

    auto run_policy = [&](PolicyType pt) {
        StrataRuntimeBridge bridge(create_policy(pt), hw, 24, 6);
        bridge.preload_cache(init_cache);
        for (uint32_t s = 0; s < steps; ++s) {
            for (uint32_t l = 0; l < layers; ++l) {
                if (pt == PolicyType::ORACLE) {
                    std::vector<std::vector<ExpertKey>> fut;
                    for (uint32_t d = 1; d <= 6 && s + d < steps; ++d) {
                        std::vector<ExpertKey> row;
                        for (const auto& re : wl[s + d][l].routed_experts) row.push_back(re.key);
                        fut.push_back(std::move(row));
                    }
                    bridge.set_oracle_trace(std::move(fut));
                }
                bridge.execute_step(wl[s][l]);
            }
        }
        return bridge.tracer().summarize();
    };

    const auto s_base = run_policy(PolicyType::STRATA_ORIGINAL);
    const auto s_mpc = run_policy(PolicyType::MPC);
    const auto s_hybrid = run_policy(PolicyType::HYBRID);
    const auto s_oracle = run_policy(PolicyType::ORACLE);

    assert(s_oracle.avg_wall_us_per_step <= s_base.avg_wall_us_per_step);
    assert(s_mpc.avg_wall_us_per_step < s_base.avg_wall_us_per_step);
    assert(s_hybrid.avg_wall_us_per_step < s_base.avg_wall_us_per_step);
    assert(s_mpc.total_prefetched > 0);

    std::cout << "[PASS] test_bridge_end_to_end (base=" << s_base.avg_wall_us_per_step
              << "us, mpc=" << s_mpc.avg_wall_us_per_step
              << "us, oracle=" << s_oracle.avg_wall_us_per_step << "us)\n";
    std::cout << "Summary: 1/1 integration test passed.\n";
    return 0;
}
