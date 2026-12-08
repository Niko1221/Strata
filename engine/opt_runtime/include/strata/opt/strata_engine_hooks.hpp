#pragma once

#include <string>
#include <vector>

#include "strata/opt/execution_policy.hpp"
#include "strata/opt/types.hpp"

namespace strata::opt {

// Phase 0-1: 既存Strata CLI互換 + 最適化ランタイム拡張フラグ
struct OptRuntimeOptions {
    PolicyType policy = PolicyType::STRATA_ORIGINAL;
    std::string trace_out_path;      // --opt-trace-out <file.jsonl>
    std::string oracle_trace_path;   // --opt-oracle-trace <file.jsonl>
    std::string hw_preset = "rtx4070ti";
    PolicyConfig policy_config;
    bool enable_async_overlap = false;  // Phase 7: 非同期オーバーラップ実行の有効化
};

struct CliParseResult {
    OptRuntimeOptions options;
    std::vector<std::string> passthrough_args;  // 既存Strata本体へそのまま渡す引数
    bool ok = true;
    std::string error;
};

// argv から最適化ランタイム関連オプションを抽出し、既存Strataフラグも PolicyConfig へ同期する
CliParseResult parse_opt_cli_args(const std::vector<std::string>& args);

// 既存Strata (engine/src/program/generate.cpp / verify.cpp / expert_cache.cpp) 用の軽量フック構造体
struct StrataLayerHookInput {
    uint64_t step_index = 0;
    uint16_t layer_id = 0;
    uint32_t verify_window_tokens = 1;
    const uint16_t* routed_expert_ids = nullptr;
    const float* router_weights = nullptr;
    uint32_t top_k = 0;
    uint64_t expert_blob_bytes = 1'382'400;
    double draft_confidence = 0.80;
};

struct StrataLayerHookOutput {
    std::vector<uint16_t> gpu_resident_ids;
    std::vector<uint16_t> gpu_pcie_stream_ids;
    std::vector<uint16_t> cpu_pool_ids;
    std::vector<CacheSwapAction> cache_swaps;
    std::vector<ExpertKey> prefetch_queue;
    double next_pcie_frac = 0.55;
    uint32_t next_pool_workers = 8;
    double next_spec_min_p = 0.70;
    uint32_t next_spec_draft_len = 4;
};

// StrataLayerHookInput -> ExpertRequest 変換ヘルパー
ExpertRequest to_expert_request(const StrataLayerHookInput& in);

// ExecutionPlan -> StrataLayerHookOutput 変換ヘルパー
StrataLayerHookOutput to_layer_hook_output(const ExecutionPlan& plan);

}  // namespace strata::opt
