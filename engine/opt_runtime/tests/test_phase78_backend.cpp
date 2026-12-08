#include <cassert>
#include <iostream>
#include <vector>

#include "strata/opt/hardware_cost_model.hpp"
#include "strata/opt/runtime_backend.hpp"
#include "strata/opt/strata_engine_hooks.hpp"

using namespace strata::opt;

int main() {
    // 1. CLI parser: 既存Strata互換フラグ + 新規 --opt-* フラグ分離
    {
        std::vector<std::string> argv = {
            "--model", "qwen3.8", "--pcie-frac", "0.40", "--pool-workers", "12",
            "--spec-min-p", "0.65", "--adapt-every", "8", "--adapt-swaps", "3",
            "--adapt-decay", "0.92", "--opt-policy", "mpc", "--opt-horizon", "10",
            "--opt-trace-out", "/tmp/t.jsonl", "--opt-async-overlap"
        };
        auto res = parse_opt_cli_args(argv);
        assert(res.ok);
        assert(res.options.policy == PolicyType::MPC);
        assert(res.options.policy_config.pcie_frac == 0.40);
        assert(res.options.policy_config.pool_workers == 12);
        assert(res.options.policy_config.mpc_horizon == 10);
        assert(res.options.enable_async_overlap);
        assert(res.options.trace_out_path == "/tmp/t.jsonl");
        // --opt-* は passthrough_args から除外され、既存フラグは残ること
        for (const auto& a : res.passthrough_args) {
            assert(a.rfind("--opt-", 0) != 0);
        }
        std::cout << "[PASS] test_cli_hook_parser\n";
    }

    // 2. StrataLayerHookInput <-> ExecutionPlan <-> StrataLayerHookOutput 変換
    {
        uint16_t ids[4] = {1, 2, 3, 4};
        float wts[4] = {0.25f, 0.25f, 0.25f, 0.25f};
        StrataLayerHookInput in;
        in.step_index = 5;
        in.layer_id = 2;
        in.routed_expert_ids = ids;
        in.router_weights = wts;
        in.top_k = 4;

        ExpertRequest req = to_expert_request(in);
        assert(req.routed_experts.size() == 4);
        assert(req.routed_experts[2].key == (ExpertKey{2, 3}));

        ExecutionPlan plan;
        plan.assignments = {
            {ExpertKey{2, 1}, ExecutionTarget::GPU_RESIDENT, 15.0},
            {ExpertKey{2, 2}, ExecutionTarget::GPU_PCIE_STREAM, 80.0},
            {ExpertKey{2, 3}, ExecutionTarget::CPU_POOL, 60.0},
            {ExpertKey{2, 4}, ExecutionTarget::CPU_POOL, 60.0},
        };
        auto out = to_layer_hook_output(plan);
        assert(out.gpu_resident_ids.size() == 1 && out.gpu_resident_ids[0] == 1);
        assert(out.gpu_pcie_stream_ids.size() == 1 && out.gpu_pcie_stream_ids[0] == 2);
        assert(out.cpu_pool_ids.size() == 2);
        std::cout << "[PASS] test_layer_hook_conversion\n";
    }

    // 3. Phase 7-8: AsyncOverlapBackend が同期スワップコストを隠蔽して高速化すること
    {
        const HardwareCostModel hw = HardwareCostCalibrator::preset_rtx4070ti();
        ExecutionPlan plan;
        plan.recommended_pool_workers = 8;
        plan.assignments = {
            {ExpertKey{0, 1}, ExecutionTarget::GPU_RESIDENT, 15.0},
            {ExpertKey{0, 2}, ExecutionTarget::GPU_PCIE_STREAM, 80.0},
            {ExpertKey{0, 3}, ExecutionTarget::CPU_POOL, 60.0},
            {ExpertKey{0, 4}, ExecutionTarget::CPU_POOL, 60.0},
        };
        plan.cache_swaps = {{ExpertKey{0, 9}, ExpertKey{0, 2}, 40.0}};

        auto legacy = create_runtime_backend(false);
        auto async_be = create_runtime_backend(true);
        const auto t_leg = legacy->execute_plan(plan, hw, 1);
        const auto t_asy = async_be->execute_plan(plan, hw, 1);
        assert(t_asy.overlapped_swap_hidden);
        assert(t_asy.wall_us < t_leg.wall_us);
        std::cout << "[PASS] test_phase78_async_overlap_backend (legacy=" << t_leg.wall_us
                  << "us -> async=" << t_asy.wall_us << "us)\n";
    }

    std::cout << "Summary: 3/3 phase 1/7/8 tests passed.\n";
    return 0;
}
