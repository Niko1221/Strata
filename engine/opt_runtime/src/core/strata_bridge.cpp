#include "strata/opt/strata_bridge.hpp"

#include <algorithm>
#include <cmath>

namespace strata::opt {

StrataRuntimeBridge::StrataRuntimeBridge(std::unique_ptr<ExecutionPolicy> policy,
                                         HardwareCostModel cost_model,
                                         uint32_t cache_capacity_slots,
                                         uint32_t mpc_horizon)
    : policy_(std::move(policy)),
      calibrator_(cost_model),
      cache_(cache_capacity_slots),
      mpc_horizon_(mpc_horizon) {
    state_.vram_cache_capacity_slots = cache_capacity_slots;
}

void StrataRuntimeBridge::set_policy(std::unique_ptr<ExecutionPolicy> policy) {
    policy_ = std::move(policy);
}

void StrataRuntimeBridge::preload_cache(const std::vector<ExpertKey>& initial_experts, bool pinned) {
    cache_.preload(initial_experts, pinned);
    cache_.sync_to_state(state_);
}

void StrataRuntimeBridge::set_oracle_trace(std::vector<std::vector<ExpertKey>> future_trace) {
    state_.oracle_future_trace = std::move(future_trace);
}

TelemetryRecord StrataRuntimeBridge::execute_step(const ExpertRequest& request) {
    state_.step_index = request.step_index;
    state_.active_batch_tokens = request.num_tokens;
    cache_.sync_to_state(state_);

    // 現在のルーティング一覧を抽出
    std::vector<ExpertKey> routed_keys;
    routed_keys.reserve(request.routed_experts.size());
    for (const auto& re : request.routed_experts) {
        routed_keys.push_back(re.key);
    }

    // Phase 5: マルコフ先読み予測器から将来ホライズン確率を state へ供給
    if (policy_ && policy_->type() != PolicyType::STRATA_ORIGINAL &&
        policy_->type() != PolicyType::ORACLE) {
        state_.future_horizon_probs =
            prefetch_.predict_future_probs(request.layer_id, routed_keys, mpc_horizon_);
    } else {
        state_.future_horizon_probs.clear();
    }

    const HardwareCostModel& cost = calibrator_.model();
    ExecutionPlan plan = policy_->optimize(state_, request, cost);

    // 投機的デコード制御の統合推奨
    const auto spec_dec = spec_.recommend(state_, request, cost);
    if (plan.recommended_spec_min_p <= 0.0) {
        plan.recommended_spec_min_p = spec_dec.spec_min_p;
        plan.recommended_spec_draft_len = spec_dec.draft_len;
    }

    // 実測相当テレメトリ生成（実Strata接続時はカーネル計測値を注入）
    TelemetryRecord rec;
    rec.step_index = request.step_index;
    rec.layer_id = request.layer_id;
    rec.num_tokens = request.num_tokens;
    rec.policy = policy_->type();
    rec.routed_count = static_cast<uint32_t>(request.routed_experts.size());
    rec.routed_experts = routed_keys;
    rec.solver_time_us = plan.solver_overhead_us;

    uint32_t gpu_cnt = 0;
    uint32_t pcie_cnt = 0;
    uint32_t cpu_cnt = 0;
    for (const auto& a : plan.assignments) {
        if (a.target == ExecutionTarget::GPU_RESIDENT) {
            ++gpu_cnt;
            cache_.touch(a.key, request.step_index);
        } else if (a.target == ExecutionTarget::GPU_PCIE_STREAM) {
            ++pcie_cnt;
        } else {
            ++cpu_cnt;
        }
    }
    rec.vram_hits = gpu_cnt;
    rec.pcie_streamed = pcie_cnt;
    rec.cpu_executed = cpu_cnt;

    const uint32_t workers = std::max<uint32_t>(1, plan.recommended_pool_workers);
    const double cf = HardwareCostCalibrator::contention_factor(cost, pcie_cnt, cpu_cnt, workers);
    rec.gpu_time_us = static_cast<double>(gpu_cnt) *
                      cost.estimate_gpu_resident_us(cost.avg_expert_bytes, request.num_tokens);
    rec.pcie_time_us = static_cast<double>(pcie_cnt) *
                       cost.estimate_pcie_stream_us(cost.avg_expert_bytes, cf);
    if (cpu_cnt > 0) {
        rec.cpu_drain_us = cost.cpu_pool_dispatch_us +
                           static_cast<double>(cpu_cnt) *
                               cost.estimate_cpu_pool_us(cost.avg_expert_bytes, workers, cf);
        rec.cpu_repark_us = cost.cpu_pool_repark_us;
    }

    // キャッシュスワップ実行
    uint32_t actual_swaps = 0;
    for (const auto& sw : plan.cache_swaps) {
        if (cache_.apply_swap(sw, request.step_index)) {
            ++actual_swaps;
        }
    }
    rec.cache_swaps = actual_swaps;
    rec.swap_time_us = static_cast<double>(actual_swaps) * cost.estimate_cache_swap_us(cost.avg_expert_bytes);

    // 非同期Prefetch実行: GPU+PCIeがCPUより早く終わる余剰時間内なら壁時計追加コストゼロで先読み
    const double cpu_total_us = rec.cpu_drain_us + rec.cpu_repark_us;
    const double idle_pcie_us = std::max(0.0, cpu_total_us - (rec.gpu_time_us + rec.pcie_time_us));
    const double single_pf_us = cost.estimate_pcie_stream_us(cost.avg_expert_bytes, 1.0);
    uint32_t actual_pf = 0;
    double pf_spill_us = 0.0;
    double used_pf_us = 0.0;
    for (const auto& pf_key : plan.prefetch_queue) {
        if (cache_.is_resident(pf_key)) continue;
        auto victim = cache_.select_eviction_candidate();
        CacheSwapAction sw;
        sw.admit_key = pf_key;
        if (victim.has_value()) sw.evict_key = *victim;
        if (cache_.apply_swap(sw, request.step_index)) {
            ++actual_pf;
            used_pf_us += single_pf_us;
        }
    }
    if (used_pf_us > idle_pcie_us) {
        pf_spill_us = (used_pf_us - idle_pcie_us) * 0.35;
    }
    rec.prefetched = actual_pf;

    rec.wall_time_us =
        std::max(rec.gpu_time_us + rec.pcie_time_us, cpu_total_us) + rec.swap_time_us + pf_spill_us +
        rec.solver_time_us;

    // 減衰・状態更新・オンライン学習
    if (request.layer_id == 0) {
        cache_.decay_all();
    }
    prefetch_.observe_routing(request.layer_id, routed_keys);
    calibrator_.update_from_telemetry(rec);

    state_.current_pcie_frac = plan.recommended_pcie_frac;
    state_.current_pool_workers = workers;
    state_.current_spec_min_p = plan.recommended_spec_min_p;
    state_.recent_gpu_busy_us = rec.gpu_time_us;
    state_.recent_cpu_drain_us = rec.cpu_drain_us;
    state_.recent_pcie_busy_us = rec.pcie_time_us;
    state_.recent_step_latency_us = rec.wall_time_us;
    if (rec.routed_count > 0) {
        const double hit = static_cast<double>(rec.vram_hits) / static_cast<double>(rec.routed_count);
        state_.recent_vram_hit_rate = 0.85 * state_.recent_vram_hit_rate + 0.15 * hit;
    }

    policy_->observe(rec);
    tracer_.record(rec);
    return rec;
}

}  // namespace strata::opt
