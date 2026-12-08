#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "strata/opt/types.hpp"

namespace strata::opt {

struct TraceSummary {
    uint64_t total_records = 0;
    uint64_t unique_steps = 0;
    uint64_t total_routed = 0;
    uint64_t total_vram_hits = 0;
    uint64_t total_pcie = 0;
    uint64_t total_cpu = 0;
    uint64_t total_swaps = 0;
    uint64_t total_prefetched = 0;

    double avg_wall_us_per_step = 0.0;
    double est_tokens_per_sec = 0.0;
    double vram_hit_rate = 0.0;
    double pcie_share = 0.0;
    double cpu_share = 0.0;
    double avg_solver_us = 0.0;
    double total_swap_us = 0.0;
};

class TelemetryTracer {
public:
    void record(const TelemetryRecord& rec);
    const std::vector<TelemetryRecord>& records() const noexcept { return records_; }
    void clear() noexcept { records_.clear(); }

    bool export_jsonl(const std::string& path) const;

    // Phase 2 Oracle実験用: JSONLトレースからステップごとの未来Router出力を読み込む
    static std::vector<std::vector<ExpertKey>> load_oracle_trace_jsonl(const std::string& path);

    TraceSummary summarize() const;

private:
    std::vector<TelemetryRecord> records_;
};

}  // namespace strata::opt
