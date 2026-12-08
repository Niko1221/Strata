#include <algorithm>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

#include "strata/opt/execution_policy.hpp"
#include "strata/opt/hardware_cost_model.hpp"
#include "strata/opt/runtime_backend.hpp"
#include "strata/opt/strata_bridge.hpp"
#include "strata/opt/telemetry_tracer.hpp"
#include "strata/opt/types.hpp"

using namespace strata::opt;

namespace {

struct ReplayOptions {
    std::string trace_in;
    std::string trace_out_dir;
    std::string preset = "rtx4070ti";
    uint32_t cache_slots = 512;
    bool compare_async_backend = true;
};

ReplayOptions parse_args(int argc, char** argv) {
    ReplayOptions opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--trace-in" && i + 1 < argc) opt.trace_in = argv[++i];
        else if (a == "--trace-out" && i + 1 < argc) opt.trace_out_dir = argv[++i];
        else if (a == "--preset" && i + 1 < argc) opt.preset = argv[++i];
        else if (a == "--cache-slots" && i + 1 < argc) opt.cache_slots = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--no-async-compare") opt.compare_async_backend = false;
    }
    return opt;
}

}  // namespace

int main(int argc, char** argv) {
    const ReplayOptions opt = parse_args(argc, argv);
    if (opt.trace_in.empty()) {
        std::cerr << "Usage: strata_oracle_replay --trace-in <recorded.jsonl> [--preset rtx4070ti] [--cache-slots 512] [--trace-out <dir>]\n";
        return 1;
    }

    const auto raw_trace = TelemetryTracer::load_oracle_trace_jsonl(opt.trace_in);
    if (raw_trace.empty()) {
        std::cerr << "Error: No routed_experts records found in " << opt.trace_in << "\n";
        return 1;
    }

    const HardwareCostModel hw = HardwareCostCalibrator::preset_by_name(opt.preset);

    // トレース全体からレイヤー数を推定し、(step, layer) 単位へ再構成
    uint16_t max_layer = 0;
    std::unordered_map<ExpertKey, uint32_t, ExpertKeyHash> global_freq;
    for (const auto& row : raw_trace) {
        for (const auto& k : row) {
            max_layer = std::max(max_layer, k.layer_id);
            ++global_freq[k];
        }
    }
    const uint32_t n_layers = static_cast<uint32_t>(max_layer) + 1;

    // 初期プロファイル（上位頻度順）
    std::vector<std::pair<uint32_t, ExpertKey>> ranked;
    ranked.reserve(global_freq.size());
    for (const auto& [k, c] : global_freq) ranked.emplace_back(c, k);
    std::sort(ranked.begin(), ranked.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<ExpertKey> init_cache;
    for (std::size_t i = 0; i < ranked.size() && i < opt.cache_slots; ++i) {
        init_cache.push_back(ranked[i].second);
    }

    // レコード列をステップ順 ExpertRequest 列に変換
    std::vector<ExpertRequest> requests;
    requests.reserve(raw_trace.size());
    for (std::size_t idx = 0; idx < raw_trace.size(); ++idx) {
        ExpertRequest req;
        req.step_index = idx / n_layers;
        req.layer_id = raw_trace[idx].empty() ? static_cast<uint16_t>(idx % n_layers) : raw_trace[idx][0].layer_id;
        req.num_tokens = 1;
        for (const auto& k : raw_trace[idx]) {
            req.routed_experts.push_back(RoutedExpert{k, 1.0f / static_cast<float>(raw_trace[idx].size()), hw.avg_expert_bytes});
        }
        requests.push_back(std::move(req));
    }

    if (!opt.trace_out_dir.empty()) {
        std::filesystem::create_directories(opt.trace_out_dir);
    }

    const std::vector<PolicyType> policies = {
        PolicyType::STRATA_ORIGINAL, PolicyType::GREEDY, PolicyType::MILP,
        PolicyType::MPC, PolicyType::HYBRID, PolicyType::ORACLE
    };

    std::cout << "Strata Phase 2/3 Offline Trace Replay & Oracle Gap Analysis\n"
              << "  Input Trace : " << opt.trace_in << " (" << requests.size() << " layer-steps, "
              << (requests.size() / std::max<uint32_t>(1, n_layers)) << " decode steps)\n"
              << "  Preset      : " << opt.preset << ", cache_slots=" << opt.cache_slots << "\n\n";

    std::cout << std::left << std::setw(22) << "Policy"
              << std::right << std::setw(11) << "Step[ms]"
              << std::setw(11) << "Est tok/s"
              << std::setw(10) << "VRAM[%]"
              << std::setw(8) << "Swaps"
              << std::setw(10) << "Prefetch"
              << std::setw(10) << "Speedup"
              << std::setw(11) << "OracleGap" << "\n";
    std::cout << std::string(93, '-') << "\n";

    struct Row { std::string label; TraceSummary sum; };
    std::vector<Row> rows;

    for (PolicyType pt : policies) {
        PolicyConfig cfg;
        cfg.mpc_horizon = 6;
        StrataRuntimeBridge bridge(create_policy(pt, cfg), hw, opt.cache_slots, cfg.mpc_horizon);
        bridge.preload_cache(init_cache);

        for (std::size_t idx = 0; idx < requests.size(); ++idx) {
            if (pt == PolicyType::ORACLE) {
                std::vector<std::vector<ExpertKey>> fut;
                const uint16_t cur_l = requests[idx].layer_id;
                for (std::size_t j = idx + 1; j < requests.size() && fut.size() < 20; ++j) {
                    if (requests[j].layer_id == cur_l) {
                        std::vector<ExpertKey> row;
                        for (const auto& re : requests[j].routed_experts) row.push_back(re.key);
                        fut.push_back(std::move(row));
                    }
                }
                bridge.set_oracle_trace(std::move(fut));
            }
            bridge.execute_step(requests[idx]);
        }

        if (!opt.trace_out_dir.empty()) {
            bridge.tracer().export_jsonl(opt.trace_out_dir + "/" + policy_type_name(pt) + ".jsonl");
        }
        rows.push_back(Row{policy_type_name(pt), bridge.tracer().summarize()});
    }

    // Phase 7 比較: MPC + AsyncOverlapBackend による非同期スワップ隠蔽のシミュレーション評価
    if (opt.compare_async_backend) {
        AsyncOverlapBackend async_be(0.78);
        PolicyConfig cfg;
        cfg.mpc_horizon = 6;
        auto mpc = create_policy(PolicyType::MPC, cfg);
        ExpertCacheManager cache(opt.cache_slots);
        cache.preload(init_cache);
        PrefetchController pf;
        RuntimeState st;
        double total_wall = 0.0;
        uint64_t total_hits = 0, total_routed = 0, total_swaps = 0, total_pf = 0;
        for (const auto& req : requests) {
            st.step_index = req.step_index;
            cache.sync_to_state(st);
            std::vector<ExpertKey> rkeys;
            for (const auto& re : req.routed_experts) rkeys.push_back(re.key);
            st.future_horizon_probs = pf.predict_future_probs(req.layer_id, rkeys, cfg.mpc_horizon);
            ExecutionPlan plan = mpc->optimize(st, req, hw);
            const auto timing = async_be.execute_plan(plan, hw, req.num_tokens);
            total_wall += timing.wall_us;
            total_routed += req.routed_experts.size();
            for (const auto& a : plan.assignments) {
                if (a.target == ExecutionTarget::GPU_RESIDENT) {
                    ++total_hits;
                    cache.touch(a.key, req.step_index);
                }
            }
            for (const auto& sw : plan.cache_swaps) {
                if (cache.apply_swap(sw, req.step_index)) ++total_swaps;
            }
            for (const auto& pk : plan.prefetch_queue) {
                auto v = cache.select_eviction_candidate();
                CacheSwapAction sw;
                sw.admit_key = pk;
                if (v.has_value()) sw.evict_key = *v;
                if (cache.apply_swap(sw, req.step_index)) ++total_pf;
            }
            if (req.layer_id == 0) cache.decay_all();
            pf.observe_routing(req.layer_id, rkeys);
        }
        TraceSummary s;
        s.unique_steps = std::max<uint64_t>(1, requests.size() / std::max<uint32_t>(1, n_layers));
        s.avg_wall_us_per_step = total_wall / static_cast<double>(s.unique_steps);
        s.est_tokens_per_sec = 1e6 / s.avg_wall_us_per_step;
        s.vram_hit_rate = total_routed > 0 ? static_cast<double>(total_hits) / static_cast<double>(total_routed) : 0.0;
        s.total_swaps = total_swaps;
        s.total_prefetched = total_pf;
        rows.push_back(Row{"mpc+async_be(P7)", s});
    }

    const double base_ms = rows.front().sum.avg_wall_us_per_step / 1000.0;
    const double oracle_ms = rows[5].sum.avg_wall_us_per_step / 1000.0;
    std::cout << std::fixed;
    for (const auto& r : rows) {
        const double ms = r.sum.avg_wall_us_per_step / 1000.0;
        const double sp = base_ms / ms;
        const double gap = (ms - oracle_ms) / oracle_ms * 100.0;
        std::cout << std::left << std::setw(22) << r.label
                  << std::right << std::setprecision(3) << std::setw(11) << ms
                  << std::setprecision(2) << std::setw(11) << r.sum.est_tokens_per_sec
                  << std::setw(10) << (r.sum.vram_hit_rate * 100.0)
                  << std::setw(8) << r.sum.total_swaps
                  << std::setw(10) << r.sum.total_prefetched
                  << std::setw(9) << sp << "x"
                  << std::setw(10) << (gap >= 0.0 ? "+" : "") << gap << "%\n";
    }
    return 0;
}
