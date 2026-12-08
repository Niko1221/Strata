#include <cassert>
#include <iostream>
#include <vector>

#include "strata/opt/execution_policy.hpp"
#include "strata/opt/hardware_cost_model.hpp"

using namespace strata::opt;

int main() {
    const HardwareCostModel hw = HardwareCostCalibrator::preset_rtx4070ti();
    const std::vector<PolicyType> all_types = {
        PolicyType::STRATA_ORIGINAL, PolicyType::GREEDY, PolicyType::MILP,
        PolicyType::MPC, PolicyType::HYBRID, PolicyType::ORACLE
    };

    // 1. Factory creation & assignment completeness & GPU_RESIDENT guarantee
    RuntimeState st;
    st.step_index = 16;
    st.resident_experts.insert(ExpertKey{0, 1});
    st.resident_experts.insert(ExpertKey{0, 2});
    st.cache_metadata[ExpertKey{0, 1}] = CacheSlotInfo{ExpertKey{0, 1}, 2.0, 10, 5, false};
    st.cache_metadata[ExpertKey{0, 2}] = CacheSlotInfo{ExpertKey{0, 2}, 0.1, 1, 1, false};
    st.future_horizon_probs.resize(4);
    st.future_horizon_probs[0][ExpertKey{0, 3}] = 0.90;
    st.future_horizon_probs[0][ExpertKey{0, 9}] = 0.85;
    st.oracle_future_trace = {{{0, 3}, {0, 9}}, {{0, 3}, {0, 9}}, {{0, 3}, {0, 9}}};

    ExpertRequest req;
    req.step_index = 16;
    req.layer_id = 0;
    req.num_tokens = 1;
    for (uint16_t e : {1, 2, 3, 4, 5, 6, 7, 8}) {
        req.routed_experts.push_back(RoutedExpert{ExpertKey{0, e}, 0.125f, hw.avg_expert_bytes});
    }

    for (PolicyType pt : all_types) {
        auto pol = create_policy(pt);
        auto pol2 = create_policy_by_name(policy_type_name(pt));
        assert(pol && pol2 && pol->type() == pt && pol2->type() == pt);

        ExecutionPlan plan = pol->optimize(st, req, hw);
        assert(plan.assignments.size() == req.routed_experts.size());
        assert(plan.predicted_total_latency_us > 0.0);
        assert(plan.solver_overhead_us >= 0.0);

        for (const auto& a : plan.assignments) {
            if (st.resident_experts.count(a.key) > 0) {
                assert(a.target == ExecutionTarget::GPU_RESIDENT);
            }
        }
        pol->reset();
    }
    std::cout << "[PASS] test_all_6_policies_invariants\n";

    // 2. MPC generates prefetch queue when horizon probs are provided
    {
        auto mpc = create_policy(PolicyType::MPC);
        ExecutionPlan plan = mpc->optimize(st, req, hw);
        assert(!plan.prefetch_queue.empty());
        std::cout << "[PASS] test_mpc_prefetch_generation\n";
    }

    // 3. Oracle generates prefetch queue from known future trace
    {
        auto oracle = create_policy(PolicyType::ORACLE);
        ExecutionPlan plan = oracle->optimize(st, req, hw);
        assert(!plan.prefetch_queue.empty());
        std::cout << "[PASS] test_oracle_prefetch_generation\n";
    }

    std::cout << "Summary: 3/3 policy tests passed.\n";
    return 0;
}
