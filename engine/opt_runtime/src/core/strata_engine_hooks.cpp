#include "strata/opt/strata_engine_hooks.hpp"

#include <algorithm>
#include <stdexcept>

namespace strata::opt {

namespace {

bool parse_policy_str(const std::string& s, PolicyType& out) {
    if (s == "strata_original" || s == "original") { out = PolicyType::STRATA_ORIGINAL; return true; }
    if (s == "greedy") { out = PolicyType::GREEDY; return true; }
    if (s == "milp") { out = PolicyType::MILP; return true; }
    if (s == "mpc") { out = PolicyType::MPC; return true; }
    if (s == "hybrid") { out = PolicyType::HYBRID; return true; }
    if (s == "oracle") { out = PolicyType::ORACLE; return true; }
    return false;
}

}  // namespace

CliParseResult parse_opt_cli_args(const std::vector<std::string>& args) {
    CliParseResult res;
    auto require_val = [&](std::size_t& i, const std::string& flag, std::string& val) -> bool {
        if (i + 1 >= args.size()) {
            res.ok = false;
            res.error = "Missing value for " + flag;
            return false;
        }
        val = args[++i];
        return true;
    };

    try {
        for (std::size_t i = 0; i < args.size(); ++i) {
            const std::string& a = args[i];
            std::string val;

            // 新規最適化ランタイムフラグ（消費してStrata本体には渡さない）
            if (a == "--opt-policy") {
                if (!require_val(i, a, val)) return res;
                if (!parse_policy_str(val, res.options.policy)) {
                    res.ok = false;
                    res.error = "Unknown --opt-policy value: " + val;
                    return res;
                }
            } else if (a == "--opt-trace-out") {
                if (!require_val(i, a, val)) return res;
                res.options.trace_out_path = val;
            } else if (a == "--opt-oracle-trace") {
                if (!require_val(i, a, val)) return res;
                res.options.oracle_trace_path = val;
            } else if (a == "--opt-preset") {
                if (!require_val(i, a, val)) return res;
                res.options.hw_preset = val;
            } else if (a == "--opt-horizon") {
                if (!require_val(i, a, val)) return res;
                res.options.policy_config.mpc_horizon = static_cast<uint32_t>(std::stoul(val));
            } else if (a == "--opt-budget-us") {
                if (!require_val(i, a, val)) return res;
                res.options.policy_config.solver_time_budget_us = std::stod(val);
            } else if (a == "--opt-async-overlap") {
                res.options.enable_async_overlap = true;
            }
            // 既存Strata互換フラグ（PolicyConfigへ同期しつつ passthrough にも保持）
            else if (a == "--pcie-frac") {
                res.passthrough_args.push_back(a);
                if (!require_val(i, a, val)) return res;
                res.passthrough_args.push_back(val);
                res.options.policy_config.pcie_frac = std::clamp(std::stod(val), 0.0, 1.0);
            } else if (a == "--spec-min-p") {
                res.passthrough_args.push_back(a);
                if (!require_val(i, a, val)) return res;
                res.passthrough_args.push_back(val);
                res.options.policy_config.spec_min_p = std::clamp(std::stod(val), 0.0, 1.0);
            } else if (a == "--pool-workers") {
                res.passthrough_args.push_back(a);
                if (!require_val(i, a, val)) return res;
                res.passthrough_args.push_back(val);
                res.options.policy_config.pool_workers = static_cast<uint32_t>(std::stoul(val));
            } else if (a == "--adapt-every") {
                res.passthrough_args.push_back(a);
                if (!require_val(i, a, val)) return res;
                res.passthrough_args.push_back(val);
                res.options.policy_config.adapt_every = static_cast<uint32_t>(std::stoul(val));
            } else if (a == "--adapt-swaps") {
                res.passthrough_args.push_back(a);
                if (!require_val(i, a, val)) return res;
                res.passthrough_args.push_back(val);
                res.options.policy_config.adapt_swaps = static_cast<uint32_t>(std::stoul(val));
            } else if (a == "--adapt-decay") {
                res.passthrough_args.push_back(a);
                if (!require_val(i, a, val)) return res;
                res.passthrough_args.push_back(val);
                res.options.policy_config.adapt_decay = std::clamp(std::stod(val), 0.5, 0.9999);
            } else {
                res.passthrough_args.push_back(a);
            }
        }
    } catch (const std::exception& ex) {
        res.ok = false;
        res.error = ex.what();
    }
    return res;
}

ExpertRequest to_expert_request(const StrataLayerHookInput& in) {
    ExpertRequest req;
    req.step_index = in.step_index;
    req.layer_id = in.layer_id;
    req.num_tokens = in.verify_window_tokens;
    req.draft_confidence = in.draft_confidence;
    if (in.routed_expert_ids != nullptr && in.top_k > 0) {
        req.routed_experts.reserve(in.top_k);
        for (uint32_t i = 0; i < in.top_k; ++i) {
            RoutedExpert re;
            re.key = ExpertKey{in.layer_id, in.routed_expert_ids[i]};
            re.router_weight = (in.router_weights != nullptr) ? in.router_weights[i] : (1.0f / static_cast<float>(in.top_k));
            re.weight_bytes = in.expert_blob_bytes;
            req.routed_experts.push_back(re);
        }
    }
    return req;
}

StrataLayerHookOutput to_layer_hook_output(const ExecutionPlan& plan) {
    StrataLayerHookOutput out;
    for (const auto& a : plan.assignments) {
        if (a.target == ExecutionTarget::GPU_RESIDENT) {
            out.gpu_resident_ids.push_back(a.key.expert_id);
        } else if (a.target == ExecutionTarget::GPU_PCIE_STREAM) {
            out.gpu_pcie_stream_ids.push_back(a.key.expert_id);
        } else {
            out.cpu_pool_ids.push_back(a.key.expert_id);
        }
    }
    out.cache_swaps = plan.cache_swaps;
    out.prefetch_queue = plan.prefetch_queue;
    out.next_pcie_frac = plan.recommended_pcie_frac;
    out.next_pool_workers = plan.recommended_pool_workers;
    out.next_spec_min_p = plan.recommended_spec_min_p;
    out.next_spec_draft_len = plan.recommended_spec_draft_len;
    return out;
}

}  // namespace strata::opt
