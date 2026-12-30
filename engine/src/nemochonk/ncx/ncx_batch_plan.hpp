#pragma once

#include "strata/execution/engine_builder.hpp"
#include "strata/models/nemochonk/descriptor.hpp"

namespace ncx {

inline constexpr int max_request_slots = 4;
inline constexpr int min_expert_pool_slots = 8;

// A pool can hold every expert at startup and still lend its tail to growing KV.
// Only FULL placement guarantees that every expert stays resident.
struct ExpertPlacement {
    std::int64_t total;
    bool full;
    std::int64_t pool_slots;  // remaining after every requested context fills
};

inline constexpr bool full_fits(double available_gib, double experts_gib, double growth_gib) {
    return experts_gib + 0.0625 <= available_gib && experts_gib + growth_gib <= available_gib;
}

// Convert only after clamping. A negative balance cannot fund a pool.
inline constexpr int pool_capacity(double available_gib, std::uint32_t slab_bytes, int total) {
    if (!slab_bytes || available_gib <= 0) return 0;
    return static_cast<int>(std::min<double>(total, available_gib * (1ull << 30) / slab_bytes));
}

inline constexpr double reserve_gib(double default_gib, double user_mib, double cap_gib) {
    // An explicit cap is already net of the user's reserve.
    return user_mib >= 0 && cap_gib <= 0 ? user_mib / 1024.0 : default_gib;
}

inline constexpr int logits_rows(int tmax, bool golden, bool large_card) {
    return golden ? std::min(tmax, 128) : (large_card && tmax >= 16 ? 16 : 8);
}

// Serial GEN owns the whole engine. Only the indexed loop can yield between prompts.
inline strata::execution::ExecutionCapabilities text_capabilities(bool indexed, bool growing_kv) {
    using namespace strata::execution;
    ExecutionCapabilities caps{};
    caps.backend = Backend::cuda;
    caps.max_sequences = caps.max_decode_rows = indexed ? max_request_slots : 1;
    caps.kv = strata::memory::KvFormat::Bf16;
    caps.features.private_state = indexed;
    caps.features.grow_kv = growing_kv;
    caps.features.yield_prefill = indexed;
    caps.features.cancel = true;
    caps.features.resume = true;
    caps.features.sampling = true;
    return caps;
}

inline strata::execution::BuildResult build_bf16_plan(
    int requests, strata::execution::ExecutionBudget budget, ExpertPlacement experts, bool growing_kv) {
    using namespace strata::execution;
    if (requests < 1 || requests > max_request_slots)
        return {BuildError::invalid_contract, "expected one to four request slots", {}};
    if (experts.total <= 0 || experts.pool_slots < 0 || experts.pool_slots > experts.total ||
        (experts.full && experts.pool_slots))
        return {BuildError::invalid_runtime_policy, "invalid NCX expert placement", {}};
    if (!experts.full && experts.pool_slots < min_expert_pool_slots)
        return {BuildError::budget_exhausted, "NCX needs at least eight expert slots at full context", {}};

    const bool indexed = requests > 1;
    ExecutionContract contract{};
    contract.numerical.profile.backend = Backend::cuda;
    contract.acceptance.indexed_slots = indexed;
    contract.acceptance.max_slots = requests;
    contract.acceptance.max_verify_rows = requests;

    auto& required = contract.features.emplace();
    required.grow_kv = indexed || growing_kv;
    required.yield_prefill = indexed;
    required.cancel = true;
    required.resume = true;
    required.sampling = true;

    const auto caps = text_capabilities(indexed, growing_kv);
    SchedulerConfig cfg{};
    cfg.backend_caps = {caps.backend, caps.max_decode_rows, caps.max_sequences, indexed, true, alignof(float)};
    cfg.budget = budget;
    cfg.placement_facts.batch = requests;
    cfg.placement_facts.native = true;
    // A cache slot is replaceable. No particular expert in a pool is pinned.
    cfg.placement_facts.slots = experts.full ? experts.total : 0;
    cfg.placement_facts.total_slots = cfg.memory_policy.total_slots = experts.total;
    cfg.placement_facts.kv = cfg.memory_policy.kv = cfg.prepared.kv = strata::memory::KvFormat::Bf16;

    return EngineBuilder{}.with_model(strata::models::nemochonk::kDescriptor)
                          .with_capabilities(caps)
                          .with_contract(contract)
                          .with_scheduler(cfg)
                          .build();
}

} // namespace ncx
