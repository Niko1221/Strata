#include "strata/opt/telemetry_tracer.hpp"

#include <fstream>
#include <iomanip>
#include <sstream>
#include <unordered_set>

namespace strata::opt {

void TelemetryTracer::record(const TelemetryRecord& rec) {
    records_.push_back(rec);
}

bool TelemetryTracer::export_jsonl(const std::string& path) const {
    std::ofstream ofs(path);
    if (!ofs.is_open()) return false;

    ofs << std::fixed << std::setprecision(4);
    for (const auto& r : records_) {
        ofs << "{"
            << "\"step\":" << r.step_index
            << ",\"layer\":" << r.layer_id
            << ",\"tokens\":" << r.num_tokens
            << ",\"policy\":\"" << policy_type_name(r.policy) << "\""
            << ",\"routed\":" << r.routed_count
            << ",\"vram_hits\":" << r.vram_hits
            << ",\"pcie\":" << r.pcie_streamed
            << ",\"cpu\":" << r.cpu_executed
            << ",\"swaps\":" << r.cache_swaps
            << ",\"prefetched\":" << r.prefetched
            << ",\"gpu_us\":" << r.gpu_time_us
            << ",\"cpu_us\":" << (r.cpu_drain_us + r.cpu_repark_us)
            << ",\"pcie_us\":" << r.pcie_time_us
            << ",\"swap_us\":" << r.swap_time_us
            << ",\"solver_us\":" << r.solver_time_us
            << ",\"wall_us\":" << r.wall_time_us
            << ",\"routed_experts\":[";
        for (std::size_t i = 0; i < r.routed_experts.size(); ++i) {
            if (i > 0) ofs << ",";
            ofs << "[" << r.routed_experts[i].layer_id << "," << r.routed_experts[i].expert_id << "]";
        }
        ofs << "]}\n";
    }
    return ofs.good();
}

std::vector<std::vector<ExpertKey>> TelemetryTracer::load_oracle_trace_jsonl(const std::string& path) {
    std::vector<std::vector<ExpertKey>> trace;
    std::ifstream ifs(path);
    if (!ifs.is_open()) return trace;

    std::string line;
    const std::string key_token = "\"routed_experts\":[";
    while (std::getline(ifs, line)) {
        const std::size_t pos = line.find(key_token);
        if (pos == std::string::npos) continue;
        std::vector<ExpertKey> row;
        std::size_t i = pos + key_token.size();
        while (i < line.size()) {
            if (line[i] == ']') break;
            if (line[i] == '[') {
                ++i;
                std::size_t comma = line.find(',', i);
                std::size_t close = line.find(']', comma == std::string::npos ? i : comma);
                if (comma == std::string::npos || close == std::string::npos) break;
                try {
                    ExpertKey k;
                    k.layer_id = static_cast<uint16_t>(std::stoul(line.substr(i, comma - i)));
                    k.expert_id = static_cast<uint16_t>(std::stoul(line.substr(comma + 1, close - comma - 1)));
                    row.push_back(k);
                } catch (...) {
                    break;
                }
                i = close + 1;
            } else {
                ++i;
            }
        }
        trace.push_back(std::move(row));
    }
    return trace;
}

TraceSummary TelemetryTracer::summarize() const {
    TraceSummary s;
    s.total_records = records_.size();
    if (records_.empty()) return s;

    std::unordered_set<uint64_t> steps;
    double sum_wall = 0.0;
    double sum_solver = 0.0;
    for (const auto& r : records_) {
        steps.insert(r.step_index);
        s.total_routed += r.routed_count;
        s.total_vram_hits += r.vram_hits;
        s.total_pcie += r.pcie_streamed;
        s.total_cpu += r.cpu_executed;
        s.total_swaps += r.cache_swaps;
        s.total_prefetched += r.prefetched;
        sum_wall += r.wall_time_us;
        sum_solver += r.solver_time_us;
        s.total_swap_us += r.swap_time_us;
    }

    s.unique_steps = std::max<uint64_t>(1, steps.size());
    s.avg_wall_us_per_step = sum_wall / static_cast<double>(s.unique_steps);
    if (s.avg_wall_us_per_step > 0.0) {
        s.est_tokens_per_sec = 1e6 / s.avg_wall_us_per_step;
    }
    if (s.total_routed > 0) {
        const double denom = static_cast<double>(s.total_routed);
        s.vram_hit_rate = static_cast<double>(s.total_vram_hits) / denom;
        s.pcie_share = static_cast<double>(s.total_pcie) / denom;
        s.cpu_share = static_cast<double>(s.total_cpu) / denom;
    }
    s.avg_solver_us = sum_solver / static_cast<double>(records_.size());
    return s;
}

}  // namespace strata::opt
