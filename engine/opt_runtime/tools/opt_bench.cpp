#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

#include "strata/opt/execution_policy.hpp"
#include "strata/opt/hardware_cost_model.hpp"
#include "strata/opt/strata_bridge.hpp"
#include "strata/opt/telemetry_tracer.hpp"
#include "strata/opt/types.hpp"

using namespace strata::opt;

namespace {

struct BenchOptions {
    uint32_t steps = 64;
    uint32_t layers = 16;
    uint32_t experts_per_layer = 128;
    uint32_t top_k = 8;
    uint32_t cache_slots = 512;
    uint32_t seed = 42;
    std::string preset = "rtx4070ti";
    std::string trace_out_dir;
};

BenchOptions parse_args(int argc, char** argv) {
    BenchOptions opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next_u32 = [&](uint32_t& dst) {
            if (i + 1 < argc) dst = static_cast<uint32_t>(std::stoul(argv[++i]));
        };
        if (arg == "--steps") next_u32(opt.steps);
        else if (arg == "--layers") next_u32(opt.layers);
        else if (arg == "--experts") next_u32(opt.experts_per_layer);
        else if (arg == "--top-k") next_u32(opt.top_k);
        else if (arg == "--cache-slots") next_u32(opt.cache_slots);
        else if (arg == "--seed") next_u32(opt.seed);
        else if (arg == "--preset" && i + 1 < argc) opt.preset = argv[++i];
        else if (arg == "--trace-out" && i + 1 < argc) opt.trace_out_dir = argv[++i];
    }
    return opt;
}

// Zipf分布 + ステップ間マルコフ局所性 + フェーズ切替を持つMoEルーターワークロード生成
std::vector<std::vector<ExpertRequest>> generate_workload(const BenchOptions& opt,
                                                          uint64_t avg_bytes) {
    std::mt19937 rng(opt.seed);
    std::vector<double> zipf_weights(opt.experts_per_layer);
    for (uint32_t e = 0; e < opt.experts_per_layer; ++e) {
        zipf_weights[e] = 1.0 / std::pow(static_cast<double>(e + 1), 1.15);
    }
    std::discrete_distribution<uint32_t> zipf_dist(zipf_weights.begin(), zipf_weights.end());
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    std::vector<std::vector<ExpertKey>> prev_layer_keys(opt.layers);
    std::vector<std::vector<ExpertRequest>> workload(opt.steps);

    for (uint32_t s = 0; s < opt.steps; ++s) {
        // ステップ半分でトピック/フェーズ切替（ホットExpert群がシフト）
        const uint32_t phase_shift = (s >= opt.steps / 2) ? (opt.experts_per_layer / 4) : 0;
        workload[s].reserve(opt.layers);

        for (uint32_t l = 0; l < opt.layers; ++l) {
            ExpertRequest req;
            req.step_index = s;
            req.layer_id = static_cast<uint16_t>(l);
            req.num_tokens = 1;
            req.draft_confidence = 0.78;

            std::unordered_set<uint16_t> chosen;
            // 65% の確率で前ステップ同レイヤーのExpertからマルコフ継続
            if (!prev_layer_keys[l].empty()) {
                for (const auto& pk : prev_layer_keys[l]) {
                    if (chosen.size() >= opt.top_k) break;
                    if (uni(rng) < 0.65) {
                        const uint16_t eid = static_cast<uint16_t>((pk.expert_id + (s == opt.steps / 2 ? phase_shift : 0)) % opt.experts_per_layer);
                        chosen.insert(eid);
                    }
                }
            }
            while (chosen.size() < opt.top_k) {
                const uint16_t eid = static_cast<uint16_t>((zipf_dist(rng) + phase_shift) % opt.experts_per_layer);
                chosen.insert(eid);
            }

            std::vector<ExpertKey> cur_keys;
            for (uint16_t eid : chosen) {
                RoutedExpert re;
                re.key = ExpertKey{static_cast<uint16_t>(l), eid};
                re.router_weight = 1.0f / static_cast<float>(opt.top_k);
                re.weight_bytes = avg_bytes;
                req.routed_experts.push_back(re);
                cur_keys.push_back(re.key);
            }
            prev_layer_keys[l] = std::move(cur_keys);
            workload[s].push_back(std::move(req));
        }
    }
    return workload;
}

}  // namespace

int main(int argc, char** argv) {
    const BenchOptions opt = parse_args(argc, argv);
    const HardwareCostModel hw = HardwareCostCalibrator::preset_by_name(opt.preset);
    const auto workload = generate_workload(opt, hw.avg_expert_bytes);

    // 初期キャッシュ（プロファイル相当: 各レイヤー上位ホットExpertを均等プリロード）
    std::vector<ExpertKey> initial_cache;
    initial_cache.reserve(opt.cache_slots);
    const uint32_t per_layer_init = std::max<uint32_t>(1, opt.cache_slots / std::max<uint32_t>(1, opt.layers));
    for (uint32_t l = 0; l < opt.layers; ++l) {
        for (uint32_t e = 0; e < per_layer_init && e < opt.experts_per_layer; ++e) {
            if (initial_cache.size() < opt.cache_slots) {
                initial_cache.push_back(ExpertKey{static_cast<uint16_t>(l), static_cast<uint16_t>(e)});
            }
        }
    }

    if (!opt.trace_out_dir.empty()) {
        std::filesystem::create_directories(opt.trace_out_dir);
    }

    const std::vector<PolicyType> policies = {
        PolicyType::STRATA_ORIGINAL,
        PolicyType::GREEDY,
        PolicyType::MILP,
        PolicyType::MPC,
        PolicyType::HYBRID,
        PolicyType::ORACLE
    };

    struct Row {
        PolicyType type;
        TraceSummary summary;
    };
    std::vector<Row> results;

    for (PolicyType pt : policies) {
        PolicyConfig cfg;
        cfg.mpc_horizon = 6;
        StrataRuntimeBridge bridge(create_policy(pt, cfg), hw, opt.cache_slots, cfg.mpc_horizon);
        bridge.preload_cache(initial_cache);

        for (uint32_t s = 0; s < opt.steps; ++s) {
            for (uint32_t l = 0; l < opt.layers; ++l) {
                if (pt == PolicyType::ORACLE) {
                    std::vector<std::vector<ExpertKey>> future;
                    const uint32_t look = std::min<uint32_t>(opt.steps - s - 1, 20);
                    future.reserve(look);
                    for (uint32_t d = 1; d <= look; ++d) {
                        std::vector<ExpertKey> fk;
                        for (const auto& re : workload[s + d][l].routed_experts) {
                            fk.push_back(re.key);
                        }
                        future.push_back(std::move(fk));
                    }
                    bridge.set_oracle_trace(std::move(future));
                }
                bridge.execute_step(workload[s][l]);
            }
        }

        if (!opt.trace_out_dir.empty()) {
            const std::string out_path = opt.trace_out_dir + "/" + policy_type_name(pt) + ".jsonl";
            bridge.tracer().export_jsonl(out_path);
        }
        results.push_back(Row{pt, bridge.tracer().summarize()});
    }

    const double base_ms = results.front().summary.avg_wall_us_per_step / 1000.0;
    const double oracle_ms = results.back().summary.avg_wall_us_per_step / 1000.0;

    std::cout << "Strata Optimization Runtime Benchmark (v0.2)\n"
              << "  Preset   : " << opt.preset << " (PCIe=" << hw.pcie_h2d_gbps
              << " GB/s, VRAM=" << hw.vram_bandwidth_gbps << " GB/s, CPU workers=" << hw.max_cpu_workers << ")\n"
              << "  Workload : steps=" << opt.steps << ", layers=" << opt.layers
              << ", experts/layer=" << opt.experts_per_layer << ", top-k=" << opt.top_k
              << ", cache-slots=" << opt.cache_slots << "\n\n";

    std::cout << std::left << std::setw(18) << "Policy"
              << std::right << std::setw(10) << "Step[ms]"
              << std::setw(11) << "Est tok/s"
              << std::setw(10) << "VRAM[%]"
              << std::setw(9) << "PCIe[%]"
              << std::setw(9) << "CPU[%]"
              << std::setw(8) << "Swaps"
              << std::setw(10) << "Prefetch"
              << std::setw(11) << "Solver[us]"
              << std::setw(10) << "Speedup"
              << std::setw(11) << "OracleGap" << "\n";
    std::cout << std::string(117, '-') << "\n";

    std::cout << std::fixed;
    for (const auto& r : results) {
        const double step_ms = r.summary.avg_wall_us_per_step / 1000.0;
        const double speedup = (step_ms > 0.0) ? (base_ms / step_ms) : 1.0;
        const double gap_pct = (oracle_ms > 0.0) ? ((step_ms - oracle_ms) / oracle_ms * 100.0) : 0.0;
        std::cout << std::left << std::setw(18) << policy_type_name(r.type)
                  << std::right << std::setprecision(3) << std::setw(10) << step_ms
                  << std::setprecision(2) << std::setw(11) << r.summary.est_tokens_per_sec
                  << std::setw(10) << (r.summary.vram_hit_rate * 100.0)
                  << std::setw(9) << (r.summary.pcie_share * 100.0)
                  << std::setw(9) << (r.summary.cpu_share * 100.0)
                  << std::setw(8) << r.summary.total_swaps
                  << std::setw(10) << r.summary.total_prefetched
                  << std::setw(11) << r.summary.avg_solver_us
                  << std::setw(9) << speedup << "x"
                  << std::setw(10) << (gap_pct >= 0.0 ? "+" : "") << std::setprecision(2) << gap_pct << "%\n";
    }
    return 0;
}
